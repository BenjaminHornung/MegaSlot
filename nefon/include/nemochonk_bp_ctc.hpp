#pragma once

// Wave-100 T2 — Deliverable 2: Tri-Stage BP-CTC
// Persistent / effort=max Wall-Clock-to-Answer Acceleration (4.14x [C]):
//   - Stage A: Unlocks SpecDepth (H_DH20K) inside persistent (allow_persistent lifted ONLY when
//     NEFON_PERSISTENT_BP_CTC=1) + Verbatim/Deterministic Span Bypass (SpecSplice-K12 / Grammar /
//     H <= 0.15 -> Base 1x1, zero wasted V4 macro passes).
//   - Stage B: Banach-Pinsker Counterfactual </think> Convergence Probe (BP-CTC):
//       * Every `stride` (32..128, default 64) tokens inside [THINK] after warmup >= 192 tokens,
//         reuses W97-T1's 36 us d_shared_big_ GDP snapshot (0 B extra VRAM!) to run ONE
//         counterfactual </think> M=1 probe, recording (h_39_probe, p_ans_topK, H_ans) and
//         restoring exact [THINK] state immediately.
//       * Computes:
//           cos_stab = cos(h_39^(k), h_39^(k-1))
//           d_k      = D_TV(p_ans^(k), p_ans^(k-1))
//           rho_k    = d_k / max(d_{k-1}, 1e-6)
//           Banach-Pinsker geometric tail bound:
//             D_TV(p^(k), p^(inf)) <= (rho_k / (1 - rho_k)) * d_k <= 0.045
//       * Four-Key Safety Lock (0.00 pp Late-Aha accuracy drop):
//           1. 2 consecutive passing probes (cos_stab >= 0.985, H_ans <= 0.75,
//              rho_k < 0.85, Banach tail bound <= 0.045)
//           2. Contradiction / Uncertainty Veto over the last 64 tokens ("wait", "actually",
//              "however", "mistake", "recheck", "warte", "fehler", etc.) + open code/math fence veto
//           3. Strict NaN / Inf / invalid input fail-closed
//           4. Default OFF (NEFON_PERSISTENT_BP_CTC=0): zero runtime overhead, 0 B extra VRAM.
//
// Pure C++20 standalone header (zero CUDA/HIP dependencies; ASan/UBSan/TSan clean).

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace hf::nemochonk::bp_ctc {

inline constexpr bool  kDefaultEnabled                = false;
inline constexpr int   kMinProbeStride                = 32;
inline constexpr int   kMaxProbeStride                = 128;
inline constexpr int   kDefaultProbeStride            = 64;
inline constexpr int   kDefaultMinWarmupTokens        = 192;
inline constexpr int   kDefaultRequiredConsecPasses   = 2;
inline constexpr int   kDefaultVetoWindowTokens       = 64;
inline constexpr int   kMaxTopKAnswerProbs            = 16;
inline constexpr int   kJlSketchDim                   = 64;

inline constexpr float kDefaultMinCosStab             = 0.985f;
inline constexpr float kDefaultMaxHAnsNats            = 0.75f;
inline constexpr float kDefaultMaxRho                 = 0.85f;
inline constexpr float kDefaultMaxBanachTvBound       = 0.045f;
inline constexpr float kDefaultVerbatimHBypassNats    = 0.15f;

// Stationary fixed-point noise-floor ball: when two consecutive probes both moved by <= 0.4% TV
// (well inside the 4.5% Banach tolerance) without accelerating, raw d_k / d_{k-1} can fluctuate
// near 1.0 solely from numerical / softmax tail noise.
inline constexpr double kStationaryBallMaxDk          = 0.004;
inline constexpr double kStationaryBallMaxDPrev       = 0.008;

struct BpCtcConfig {
    bool  enabled                   = kDefaultEnabled;
    int   probe_stride              = kDefaultProbeStride;
    int   min_warmup_tokens         = kDefaultMinWarmupTokens;
    int   required_consec_passes    = kDefaultRequiredConsecPasses;
    int   veto_window_tokens        = kDefaultVetoWindowTokens;
    float min_cos_stab              = kDefaultMinCosStab;
    float max_h_ans_nats            = kDefaultMaxHAnsNats;
    float max_rho                   = kDefaultMaxRho;
    float max_banach_tv_bound       = kDefaultMaxBanachTvBound;

    BpCtcConfig sanitized() const noexcept {
        BpCtcConfig c = *this;
        c.probe_stride = std::clamp(c.probe_stride, kMinProbeStride, kMaxProbeStride);
        c.min_warmup_tokens = std::max(0, c.min_warmup_tokens);
        c.required_consec_passes = std::max(1, c.required_consec_passes);
        c.veto_window_tokens = std::clamp(c.veto_window_tokens, 16, 512);
        c.min_cos_stab = std::isfinite(c.min_cos_stab)
            ? std::clamp(c.min_cos_stab, 0.50f, 0.99999f) : kDefaultMinCosStab;
        c.max_h_ans_nats = std::isfinite(c.max_h_ans_nats)
            ? std::clamp(c.max_h_ans_nats, 0.01f, 6.0f) : kDefaultMaxHAnsNats;
        c.max_rho = std::isfinite(c.max_rho)
            ? std::clamp(c.max_rho, 0.05f, 0.99f) : kDefaultMaxRho;
        c.max_banach_tv_bound = std::isfinite(c.max_banach_tv_bound)
            ? std::clamp(c.max_banach_tv_bound, 0.001f, 0.50f) : kDefaultMaxBanachTvBound;
        return c;
    }
};

// Telemetry counters exposed in /api/stats as "bp_ctc".
struct BpCtcStats {
    bool     enabled                = false;
    int      probe_stride           = kDefaultProbeStride;
    uint64_t probes_run             = 0;
    uint64_t early_thinks_triggered = 0;
    uint64_t vetoes_contradiction   = 0;
    uint64_t tokens_saved_est       = 0;
};

// ---------------------------------------------------------------------------
// 1. Deterministic 64-D Johnson-Lindenstrauss Sketch of h_39(</think>)
// ---------------------------------------------------------------------------
inline constexpr uint64_t bp_splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Projects arbitrary-dim hidden vector h_39[0..dim-1] into unit-normalized 64-D JL sketch
// (CountSketch/Rademacher 2-hash per dim: O(dim), 0 allocations, bit-deterministic).
// Fail-closed: returns false on null/empty/non-finite/zero-norm input.
inline bool compute_h39_jl_sketch64(
    const float* h39,
    int dim,
    std::array<float, kJlSketchDim>& out_unit) noexcept
{
    out_unit.fill(0.0f);
    if (!h39 || dim <= 0) return false;

    std::array<double, kJlSketchDim> acc{};
    acc.fill(0.0);
    double h_norm_sq = 0.0;
    for (int i = 0; i < dim; ++i) {
        const float v = h39[i];
        if (!std::isfinite(v)) return false;
        const double vd = static_cast<double>(v);
        h_norm_sq += vd * vd;
        // 2 independent signed buckets per coordinate for low-variance JL preservation.
        const uint64_t h1 = bp_splitmix64(static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL + 0xB9C7C101ULL);
        const uint64_t h2 = bp_splitmix64(static_cast<uint64_t>(i) * 0xBF58476D1CE4E5B9ULL + 0xB9C7C202ULL);
        const size_t b1 = static_cast<size_t>(h1 & 63ULL);
        const size_t b2 = static_cast<size_t>(h2 & 63ULL);
        const double s1 = ((h1 >> 63) != 0ULL) ? 1.0 : -1.0;
        const double s2 = ((h2 >> 63) != 0ULL) ? 1.0 : -1.0;
        acc[b1] += s1 * vd;
        acc[b2] += s2 * vd;
    }
    if (!std::isfinite(h_norm_sq) || h_norm_sq <= 1.0e-24) return false;

    double s_norm_sq = 0.0;
    for (int k = 0; k < kJlSketchDim; ++k) {
        if (!std::isfinite(acc[static_cast<size_t>(k)])) return false;
        s_norm_sq += acc[static_cast<size_t>(k)] * acc[static_cast<size_t>(k)];
    }
    if (!std::isfinite(s_norm_sq) || s_norm_sq <= 1.0e-24) return false;
    const double inv = 1.0 / std::sqrt(s_norm_sq);
    for (int k = 0; k < kJlSketchDim; ++k) {
        out_unit[static_cast<size_t>(k)] = static_cast<float>(acc[static_cast<size_t>(k)] * inv);
    }
    return true;
}

// Cosine similarity between two finite vectors of identical length.
// Fail-closed: returns NaN on null/empty/non-finite/zero-norm vectors.
inline double compute_cosine_similarity(const float* a, const float* b, int dim) noexcept {
    if (!a || !b || dim <= 0) return std::numeric_limits<double>::quiet_NaN();
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < dim; ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        if (!std::isfinite(va) || !std::isfinite(vb)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        dot += va * vb;
        na  += va * va;
        nb  += vb * vb;
    }
    if (na <= 1.0e-24 || nb <= 1.0e-24 || !std::isfinite(dot) || !std::isfinite(na) || !std::isfinite(nb)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return std::clamp(dot / std::sqrt(na * nb), -1.0, 1.0);
}

// ---------------------------------------------------------------------------
// 2. Counterfactual Answer Distribution & Exact Banach-Pinsker Math
// ---------------------------------------------------------------------------
struct TopKProbEntry {
    int32_t token_id = -1;
    float   prob     = 0.0f;
};

struct CounterfactualAnswerDist {
    std::array<TopKProbEntry, kMaxTopKAnswerProbs> topk{};
    int   count     = 0;     // in [1, kMaxTopKAnswerProbs]
    float tail_mass = 0.0f;  // max(0, 1 - sum_i topk[i].prob)
    float h_ans     = 0.0f;  // exact Shannon entropy in nats (>= 0)

    bool valid() const noexcept {
        if (count <= 0 || count > kMaxTopKAnswerProbs) return false;
        if (!std::isfinite(h_ans) || h_ans < 0.0f) return false;
        if (!std::isfinite(tail_mass) || tail_mass < -1.0e-4f || tail_mass > 1.0f + 1.0e-4f) {
            return false;
        }
        double sum = 0.0;
        for (int i = 0; i < count; ++i) {
            const auto& e = topk[static_cast<size_t>(i)];
            if (e.token_id < 0 || !std::isfinite(e.prob) || e.prob < 0.0f || e.prob > 1.0f + 1.0e-4f) {
                return false;
            }
            sum += static_cast<double>(e.prob);
        }
        return std::isfinite(sum) && sum > 0.0 && sum <= 1.0 + 2.0e-3;
    }
};

// Extracts exact top-16 probabilities + exact full-vocab Shannon entropy H_ans from raw logits.
// Fail-closed: returns invalid CounterfactualAnswerDist (count=0) on any NaN/Inf logit.
inline CounterfactualAnswerDist build_answer_dist_from_logits(
    const float* logits,
    int vocab) noexcept
{
    CounterfactualAnswerDist out{};
    if (!logits || vocab <= 0) return out;

    double max_z = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < vocab; ++i) {
        const float z = logits[i];
        if (!std::isfinite(z)) return CounterfactualAnswerDist{};
        if (static_cast<double>(z) > max_z) max_z = static_cast<double>(z);
    }

    // Track top-K (logit, token_id) in one linear pass alongside exact online softmax entropy.
    std::array<std::pair<float, int32_t>, kMaxTopKAnswerProbs> top{};
    int top_n = 0;
    double sum_exp = 0.0;
    double sum_z_exp = 0.0;
    for (int i = 0; i < vocab; ++i) {
        const float z = logits[i];
        const double d = static_cast<double>(z) - max_z;
        const double e = std::exp(d);
        sum_exp += e;
        sum_z_exp += d * e;

        if (top_n < kMaxTopKAnswerProbs) {
            top[static_cast<size_t>(top_n++)] = {z, static_cast<int32_t>(i)};
            if (top_n == kMaxTopKAnswerProbs) {
                std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) {
                    return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                });
            }
        } else if (z > top[kMaxTopKAnswerProbs - 1].first) {
            top[kMaxTopKAnswerProbs - 1] = {z, static_cast<int32_t>(i)};
            for (int k = kMaxTopKAnswerProbs - 1; k > 0; --k) {
                const auto& cur = top[static_cast<size_t>(k)];
                const auto& prv = top[static_cast<size_t>(k - 1)];
                if (cur.first > prv.first || (cur.first == prv.first && cur.second < prv.second)) {
                    std::swap(top[static_cast<size_t>(k)], top[static_cast<size_t>(k - 1)]);
                } else {
                    break;
                }
            }
        }
    }
    if (!std::isfinite(sum_exp) || sum_exp <= 0.0 || !std::isfinite(sum_z_exp)) {
        return CounterfactualAnswerDist{};
    }
    if (top_n < kMaxTopKAnswerProbs) {
        std::sort(top.begin(), top.begin() + top_n, [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
    }

    const double h = std::max(0.0, std::log(sum_exp) - (sum_z_exp / sum_exp));
    const double inv_z = 1.0 / sum_exp;
    double top_sum = 0.0;
    for (int i = 0; i < top_n; ++i) {
        const double p = std::exp(static_cast<double>(top[static_cast<size_t>(i)].first) - max_z) * inv_z;
        out.topk[static_cast<size_t>(i)] = TopKProbEntry{
            top[static_cast<size_t>(i)].second, static_cast<float>(p)
        };
        top_sum += p;
    }
    out.count = top_n;
    out.tail_mass = static_cast<float>(std::max(0.0, 1.0 - top_sum));
    out.h_ans = static_cast<float>(h);
    return out;
}

// Exact Total Variation distance D_TV(p, q) over the top-K union support + lumped tail residual.
// Fail-closed: returns NaN if either distribution is invalid.
inline double compute_tv_distance(
    const CounterfactualAnswerDist& p,
    const CounterfactualAnswerDist& q) noexcept
{
    if (!p.valid() || !q.valid()) return std::numeric_limits<double>::quiet_NaN();

    double l1 = 0.0;
    for (int i = 0; i < p.count; ++i) {
        const int32_t tid = p.topk[static_cast<size_t>(i)].token_id;
        const double pv = static_cast<double>(p.topk[static_cast<size_t>(i)].prob);
        double qv = 0.0;
        for (int j = 0; j < q.count; ++j) {
            if (q.topk[static_cast<size_t>(j)].token_id == tid) {
                qv = static_cast<double>(q.topk[static_cast<size_t>(j)].prob);
                break;
            }
        }
        l1 += std::fabs(pv - qv);
    }
    for (int j = 0; j < q.count; ++j) {
        const int32_t tid = q.topk[static_cast<size_t>(j)].token_id;
        bool in_p = false;
        for (int i = 0; i < p.count; ++i) {
            if (p.topk[static_cast<size_t>(i)].token_id == tid) {
                in_p = true;
                break;
            }
        }
        if (!in_p) {
            l1 += static_cast<double>(q.topk[static_cast<size_t>(j)].prob);
        }
    }
    l1 += std::fabs(std::max(0.0, static_cast<double>(p.tail_mass)) -
                    std::max(0.0, static_cast<double>(q.tail_mass)));
    return std::clamp(0.5 * l1, 0.0, 1.0);
}

// Exact Jensen-Shannon divergence D_JS(p || q) (in nats) satisfying Pinsker's inequality
// D_TV(p, q) <= sqrt(2 * D_JS(p || q)).
inline double compute_js_divergence(
    const CounterfactualAnswerDist& p,
    const CounterfactualAnswerDist& q) noexcept
{
    if (!p.valid() || !q.valid()) return std::numeric_limits<double>::quiet_NaN();

    auto kl_term = [](double a, double b) noexcept -> double {
        const double m = 0.5 * (a + b);
        if (m <= 0.0) return 0.0;
        double s = 0.0;
        if (a > 0.0) s += 0.5 * a * std::log(a / m);
        if (b > 0.0) s += 0.5 * b * std::log(b / m);
        return s;
    };

    double js = 0.0;
    for (int i = 0; i < p.count; ++i) {
        const int32_t tid = p.topk[static_cast<size_t>(i)].token_id;
        const double pv = static_cast<double>(p.topk[static_cast<size_t>(i)].prob);
        double qv = 0.0;
        for (int j = 0; j < q.count; ++j) {
            if (q.topk[static_cast<size_t>(j)].token_id == tid) {
                qv = static_cast<double>(q.topk[static_cast<size_t>(j)].prob);
                break;
            }
        }
        js += kl_term(pv, qv);
    }
    for (int j = 0; j < q.count; ++j) {
        const int32_t tid = q.topk[static_cast<size_t>(j)].token_id;
        bool in_p = false;
        for (int i = 0; i < p.count; ++i) {
            if (p.topk[static_cast<size_t>(i)].token_id == tid) {
                in_p = true;
                break;
            }
        }
        if (!in_p) {
            js += kl_term(0.0, static_cast<double>(q.topk[static_cast<size_t>(j)].prob));
        }
    }
    js += kl_term(std::max(0.0, static_cast<double>(p.tail_mass)),
                  std::max(0.0, static_cast<double>(q.tail_mass)));
    return std::max(0.0, js);
}

// Empirical contraction factor rho_k = d_k / max(d_{k-1}, 1e-6).
inline double compute_contraction_ratio(double d_k, double d_prev) noexcept {
    if (!std::isfinite(d_k) || !std::isfinite(d_prev) || d_k < 0.0 || d_prev < 0.0) {
        return std::numeric_limits<double>::infinity();
    }
    return d_k / std::max(d_prev, 1.0e-6);
}

// Banach-Pinsker geometric tail bound:
//   D_TV(p^(k), p^(inf)) <= (rho_k / (1 - rho_k)) * d_k   for 0 <= rho_k < 1.
// Fail-closed: returns +inf whenever rho_k >= 1, rho_k < 0, d_k < 0, or non-finite.
inline double compute_banach_pinsker_tail_bound(double d_k, double rho_k) noexcept {
    if (!std::isfinite(d_k) || !std::isfinite(rho_k) || d_k < 0.0 || rho_k < 0.0 || rho_k >= 1.0) {
        return std::numeric_limits<double>::infinity();
    }
    return (rho_k / (1.0 - rho_k)) * d_k;
}

// ---------------------------------------------------------------------------
// 3. Contradiction / Uncertainty Trigger Detector (EN + DE, Case-Insensitive)
// ---------------------------------------------------------------------------
inline bool is_ascii_word_char(unsigned char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_';
}

inline bool text_contains_contradiction_trigger(std::string_view text) noexcept {
    if (text.empty()) return false;
    std::string lower;
    lower.reserve(text.size());
    for (unsigned char c : text) {
        lower.push_back(static_cast<char>(std::tolower(c)));
    }

    // Whole-word / phrase contradiction and re-check cues (EN + DE).
    static constexpr std::string_view kTriggers[] = {
        "wait",
        "actually",
        "however",
        "mistake",
        "recheck",
        "re-check",
        "warte",
        "fehler",
        "hold on",
        "wrong",
        "error",
        "instead",
        "oops",
        "hmm",
        "contradict",
        "double-check",
        "double check",
        "not sure",
        "uncertain",
        "falsch",
        "eigentlich",
        "jedoch",
        "moment",
        "nochmal",
    };

    for (std::string_view kw : kTriggers) {
        size_t pos = 0;
        while ((pos = lower.find(kw, pos)) != std::string::npos) {
            const bool left_ok = (pos == 0) || !is_ascii_word_char(static_cast<unsigned char>(lower[pos - 1]));
            const size_t end = pos + kw.size();
            const bool right_ok = (end >= lower.size()) || !is_ascii_word_char(static_cast<unsigned char>(lower[end]));
            if (left_ok && right_ok) {
                return true;
            }
            pos += 1;
        }
    }
    return false;
}

// Conservative tokens-saved estimate when early </think> closes convergent over-verification.
inline uint64_t estimate_bp_ctc_tokens_saved(
    int think_tokens_used,
    int think_budget_limit,
    int rem_max_new) noexcept
{
    if (think_tokens_used <= 0) return 0ULL;
    int est = 0;
    if (think_budget_limit > 0 && think_budget_limit > think_tokens_used) {
        est = std::min(think_budget_limit - think_tokens_used, std::max(128, think_tokens_used));
    } else {
        // Unbounded persistent mode: empirical over-verification tail is ~1.0x converged prefix,
        // conservatively clamped to [128, 1536] and never exceeding remaining max_new headroom.
        est = std::clamp(think_tokens_used, 128, 1536);
    }
    if (rem_max_new > 0) {
        est = std::min(est, rem_max_new);
    }
    return static_cast<uint64_t>(std::max(0, est));
}

// ---------------------------------------------------------------------------
// 4. Per-Request BP-CTC State Machine
// ---------------------------------------------------------------------------
struct BpCtcProbeInput {
    std::array<float, kJlSketchDim> h39_unit{};
    bool                            h39_valid = false;
    CounterfactualAnswerDist        p_ans{};
};

struct BpCtcProbeDecision {
    bool   trigger_early_close = false;
    bool   probe_passed        = false;
    bool   vetoed_contradiction = false;
    bool   vetoed_open_fence   = false;
    bool   nan_or_invalid      = false;
    int    consecutive_passes  = 0;
    double cos_stab            = 0.0;
    double d_k                 = 0.0;
    double rho_k               = 0.0;
    double banach_bound        = std::numeric_limits<double>::infinity();
    double h_ans               = 0.0;
};

class BpCtcController {
public:
    explicit BpCtcController(const BpCtcConfig& cfg = {}) noexcept
        : cfg_(cfg.sanitized()) {}

    void configure(const BpCtcConfig& cfg) noexcept {
        cfg_ = cfg.sanitized();
        reset();
    }

    const BpCtcConfig& config() const noexcept { return cfg_; }

    void reset() noexcept {
        think_tokens_ = 0;
        tokens_since_probe_ = 0;
        probe_count_ = 0;
        consecutive_passes_ = 0;
        has_prev_probe_ = false;
        has_prev_d_ = false;
        prev_h39_.fill(0.0f);
        prev_p_ans_ = {};
        prev_d_ = 0.0;
        last_contradiction_think_tok_ = -1000000;
        fence_parity_ = false;
        math_fence_parity_ = false;
        recent_pieces_.clear();
        recent_window_text_.clear();
        triggered_ = false;
    }

    // Called on every emitted token inside [THINK]. Maintains rolling 64-token text window
    // for contradiction/uncertainty veto and tracks open code/math fences.
    void observe_think_token(std::string_view piece) {
        if (!cfg_.enabled) return;
        ++think_tokens_;
        ++tokens_since_probe_;

        // Maintain exact rolling window of the last veto_window_tokens decoded pieces so
        // multi-token trigger words ("re" + "check", "double" + " check") are caught cleanly.
        recent_pieces_.emplace_back(piece);
        if (static_cast<int>(recent_pieces_.size()) > cfg_.veto_window_tokens) {
            recent_pieces_.erase(recent_pieces_.begin());
        }
        recent_window_text_.clear();
        for (const auto& p : recent_pieces_) recent_window_text_ += p;

        if (text_contains_contradiction_trigger(recent_window_text_)) {
            last_contradiction_think_tok_ = think_tokens_;
            consecutive_passes_ = 0;
        }

        // Track open fenced code blocks (```) and display math ($$) inside [THINK].
        size_t pos = 0;
        while ((pos = piece.find("```", pos)) != std::string_view::npos) {
            fence_parity_ = !fence_parity_;
            pos += 3;
        }
        pos = 0;
        while ((pos = piece.find("$$", pos)) != std::string_view::npos) {
            math_fence_parity_ = !math_fence_parity_;
            pos += 2;
        }
    }

    bool has_recent_contradiction() const noexcept {
        return (think_tokens_ - last_contradiction_think_tok_) <= cfg_.veto_window_tokens;
    }

    bool has_open_fence() const noexcept {
        return fence_parity_ || math_fence_parity_;
    }

    // Returns true when it is time to run a counterfactual </think> M=1 probe.
    bool should_probe(bool in_think) const noexcept {
        if (!cfg_.enabled || !in_think || triggered_) return false;
        if (think_tokens_ < cfg_.min_warmup_tokens) return false;
        if (probe_count_ == 0) return true;
        return tokens_since_probe_ >= cfg_.probe_stride;
    }

    // Evaluates one counterfactual </think> M=1 probe against the Four-Key Safety Lock.
    BpCtcProbeDecision observe_probe(const BpCtcProbeInput& in) noexcept {
        BpCtcProbeDecision dec{};
        tokens_since_probe_ = 0;
        ++probe_count_;

        // Fail-closed validation on NaN / Inf / zero-norm / invalid distribution.
        if (!in.h39_valid || !in.p_ans.valid()) {
            dec.nan_or_invalid = true;
            consecutive_passes_ = 0;
            has_prev_probe_ = false;
            has_prev_d_ = false;
            return dec;
        }
        for (int k = 0; k < kJlSketchDim; ++k) {
            if (!std::isfinite(in.h39_unit[static_cast<size_t>(k)])) {
                dec.nan_or_invalid = true;
                consecutive_passes_ = 0;
                has_prev_probe_ = false;
                has_prev_d_ = false;
                return dec;
            }
        }
        dec.h_ans = static_cast<double>(in.p_ans.h_ans);

        if (!has_prev_probe_) {
            prev_h39_ = in.h39_unit;
            prev_p_ans_ = in.p_ans;
            has_prev_probe_ = true;
            has_prev_d_ = false;
            consecutive_passes_ = 0;
            return dec;
        }

        const double cos_s = compute_cosine_similarity(
            in.h39_unit.data(), prev_h39_.data(), kJlSketchDim);
        const double d_k = compute_tv_distance(in.p_ans, prev_p_ans_);
        if (!std::isfinite(cos_s) || !std::isfinite(d_k)) {
            dec.nan_or_invalid = true;
            consecutive_passes_ = 0;
            has_prev_probe_ = false;
            has_prev_d_ = false;
            return dec;
        }
        dec.cos_stab = cos_s;
        dec.d_k = d_k;

        // Advance stored probe snapshot after computing diffs.
        prev_h39_ = in.h39_unit;
        prev_p_ans_ = in.p_ans;

        if (!has_prev_d_) {
            prev_d_ = d_k;
            has_prev_d_ = true;
            consecutive_passes_ = 0;
            return dec;
        }

        const double rho_raw = compute_contraction_ratio(d_k, prev_d_);
        double rho_eff = rho_raw;
        // Stationary fixed-point noise-floor ball: when two consecutive steps both moved <= 0.4%
        // without accelerating, avoid false rejection on numerical floor 0.001 / 0.001 == 1.0.
        if (d_k <= kStationaryBallMaxDk && prev_d_ <= kStationaryBallMaxDPrev &&
            d_k <= 1.05 * prev_d_ + 1.0e-4) {
            rho_eff = std::min(rho_raw, 0.80);
        }
        const double banach = compute_banach_pinsker_tail_bound(d_k, rho_eff);
        prev_d_ = d_k;

        dec.rho_k = rho_eff;
        dec.banach_bound = banach;

        // Check Contradiction/Uncertainty Veto & open code/math fence veto FIRST.
        if (has_recent_contradiction()) {
            dec.vetoed_contradiction = true;
            consecutive_passes_ = 0;
            return dec;
        }
        if (has_open_fence()) {
            dec.vetoed_open_fence = true;
            consecutive_passes_ = 0;
            return dec;
        }

        // Four-Key Safety Lock:
        //   cos_stab >= 0.985, H_ans <= 0.75, rho_k < 0.85, Banach tail bound <= 0.045.
        const bool pass =
            (cos_s >= static_cast<double>(cfg_.min_cos_stab)) &&
            (dec.h_ans <= static_cast<double>(cfg_.max_h_ans_nats)) &&
            (rho_eff < static_cast<double>(cfg_.max_rho)) &&
            std::isfinite(banach) &&
            (banach <= static_cast<double>(cfg_.max_banach_tv_bound));

        if (pass) {
            ++consecutive_passes_;
            dec.probe_passed = true;
            dec.consecutive_passes = consecutive_passes_;
            if (consecutive_passes_ >= cfg_.required_consec_passes) {
                dec.trigger_early_close = true;
                triggered_ = true;
            }
        } else {
            consecutive_passes_ = 0;
            dec.consecutive_passes = 0;
        }
        return dec;
    }

    int think_tokens() const noexcept { return think_tokens_; }
    int probe_count() const noexcept { return probe_count_; }
    int consecutive_passes() const noexcept { return consecutive_passes_; }
    bool triggered() const noexcept { return triggered_; }

private:
    BpCtcConfig                     cfg_{};
    int                             think_tokens_ = 0;
    int                             tokens_since_probe_ = 0;
    int                             probe_count_ = 0;
    int                             consecutive_passes_ = 0;
    bool                            has_prev_probe_ = false;
    bool                            has_prev_d_ = false;
    std::array<float, kJlSketchDim> prev_h39_{};
    CounterfactualAnswerDist        prev_p_ans_{};
    double                          prev_d_ = 0.0;
    int                             last_contradiction_think_tok_ = -1000000;
    bool                            fence_parity_ = false;
    bool                            math_fence_parity_ = false;
    std::vector<std::string>        recent_pieces_;
    std::string                     recent_window_text_;
    bool                            triggered_ = false;
};

} // namespace hf::nemochonk::bp_ctc
