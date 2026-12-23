#pragma once

// ============================================================================
// W4-B3: Ghost Looper (GESR) Hybrid Safety Gate
//        + n+1 Wave Frontier Verification Controller
//        + Scientific Control-Check Harness
//
// Converged design (Opus P2 + Model #3 P2 + Verify-Triad):
//   1. BayesGammaMixture: 6-weight log-space Bayes mixture over
//      gamma_k in {0.0, 0.05, 0.10, 0.25, 0.50, 1.00} with exact online regret
//      bound mix_nll <= min_k nll[k] + ln(6) (1.7918 nats) and generation
//      freeze once leaving labeled prompt tokens.
//   2. GhostGenerateGate: Two-stage hybrid gate using Stage 1 margin/entropy
//      (+ Bayes gamma==0 collapse) pre-trigger at 0 extra FLOPs, Stage 2
//      full-step (gamma_eval = 1.0 or Bayes-selected gamma_eff) Top-64
//      finite-difference entropy-drop + cosine + logit-norm-ratio guard, and
//      Pass-3 Lyapunov contraction stop rule (hard cap K_max = 3).
//   3. verify_ghost_frontier: Exact speculative rejection sampler for the n+1
//      wave frontier position (yields exact p^(2) marginal with zero cycle
//      and zero prefix poisoning).
//   4. evaluate_ghost_controls: Scientific control-check harness comparing
//      Pass-2 Delta = z^(2) - z^(1) gold-logprob gain against (a) pure
//      temperature scaling matching ||z^(2)|| / ||z^(1)|| and (b) random
//      orthogonal perturbations of equal norm ||Delta||_2.
//
// Standalone, zero-dependency, pure C++20 header (CPU-only / host-safe).
// ============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

namespace hf {
namespace nemochonk {
namespace ghost_looper {

// ----------------------------------------------------------------------------
// Constants & Shared Helpers
// ----------------------------------------------------------------------------
inline constexpr size_t kNumGammas = 6;
inline constexpr std::array<double, kNumGammas> kGammaGrid = {
    0.0, 0.05, 0.10, 0.25, 0.50, 1.00
};
inline constexpr double kRegretBoundNats = 1.79175946922805500081;  // ln(6)
inline constexpr size_t kDefaultTopK = 64;
inline constexpr uint32_t kDefaultPassCap = 3;
inline constexpr double kPmfSumTolerance = 1e-4;
inline constexpr double kControlLcbZ95 = 1.96;
inline constexpr double kPi = 3.1415926535897932384626433832795;

namespace detail {

// Deterministic SplitMix64 PRNG (portable across standard libraries).
struct SplitMix64 {
    uint64_t state = 0;

    explicit constexpr SplitMix64(uint64_t seed) noexcept : state(seed) {}

    constexpr uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    // Uniform in (0, 1) strictly open enough for Box-Muller log(u).
    double next_open_unit() noexcept {
        const uint64_t r = next_u64() >> 11;  // 53-bit integer in [0, 2^53)
        return (static_cast<double>(r) + 0.5) * (1.0 / 9007199254740992.0);
    }

    double next_normal(bool& has_spare, double& spare) noexcept {
        if (has_spare) {
            has_spare = false;
            return spare;
        }
        const double u1 = next_open_unit();
        const double u2 = next_open_unit();
        const double mag = std::sqrt(-2.0 * std::log(u1));
        const double angle = 2.0 * kPi * u2;
        spare = mag * std::sin(angle);
        has_spare = true;
        return mag * std::cos(angle);
    }
};

template <size_t N>
inline double logsumexp_array(const std::array<double, N>& xs) noexcept {
    double max_val = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < N; ++i) {
        if (std::isnan(xs[i])) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        if (xs[i] > max_val) {
            max_val = xs[i];
        }
    }
    if (!std::isfinite(max_val)) {
        return max_val;
    }
    double sum = 0.0;
    for (size_t i = 0; i < N; ++i) {
        if (std::isfinite(xs[i])) {
            sum += std::exp(xs[i] - max_val);
        }
    }
    return max_val + std::log(sum);
}

template <typename T>
inline double logsumexp_ptr(const T* xs, size_t n) noexcept {
    static_assert(std::is_floating_point_v<T>);
    if (xs == nullptr || n == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    double max_val = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(xs[i]);
        if (std::isnan(v)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        if (v > max_val) {
            max_val = v;
        }
    }
    if (!std::isfinite(max_val)) {
        return max_val;
    }
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(xs[i]);
        if (std::isfinite(v)) {
            sum += std::exp(v - max_val);
        }
    }
    return max_val + std::log(sum);
}

// Compute Shannon entropy (in nats) of softmax(logits[0..n)).
template <typename T>
inline double entropy_from_logits(const T* logits, size_t n) noexcept {
    static_assert(std::is_floating_point_v<T>);
    if (logits == nullptr || n == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (n == 1) {
        return std::isfinite(static_cast<double>(logits[0]))
                   ? 0.0
                   : std::numeric_limits<double>::quiet_NaN();
    }
    double max_val = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(logits[i]);
        if (!std::isfinite(v)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        if (v > max_val) {
            max_val = v;
        }
    }
    double sum_exp = 0.0;
    double weighted = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double shifted = static_cast<double>(logits[i]) - max_val;
        const double e = std::exp(shifted);
        sum_exp += e;
        weighted += e * shifted;
    }
    if (!std::isfinite(sum_exp) || sum_exp <= 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    // H = log(sum_exp) - (sum e_i * shifted_i) / sum_exp
    const double h = std::log(sum_exp) - (weighted / sum_exp);
    return (h < 0.0) ? 0.0 : h;
}

template <typename T>
inline double log_softmax_at(const T* logits, size_t n, size_t idx) noexcept {
    static_assert(std::is_floating_point_v<T>);
    if (logits == nullptr || n == 0 || idx >= n) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double target = static_cast<double>(logits[idx]);
    if (!std::isfinite(target)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double lse = logsumexp_ptr(logits, n);
    if (!std::isfinite(lse)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return target - lse;
}

// Overflow/underflow-safe max-abs-scaled Euclidean norm.
template <typename T>
inline double stable_norm2(const T* x, size_t n) noexcept {
    static_assert(std::is_floating_point_v<T>);
    if (x == nullptr || n == 0) {
        return 0.0;
    }
    double max_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(x[i]);
        if (!std::isfinite(v)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        const double a = std::abs(v);
        if (a > max_abs) {
            max_abs = a;
        }
    }
    if (max_abs == 0.0) {
        return 0.0;
    }
    double sum_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double s = static_cast<double>(x[i]) / max_abs;
        sum_sq += s * s;
    }
    return max_abs * std::sqrt(sum_sq);
}

// Overflow/underflow-safe cosine similarity (uncentered raw logit cosine).
template <typename T>
inline double stable_cosine(const T* a, const T* b, size_t n,
                            double* out_norm_a = nullptr,
                            double* out_norm_b = nullptr) noexcept {
    static_assert(std::is_floating_point_v<T>);
    if (a == nullptr || b == nullptr || n == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    double max_a = 0.0;
    double max_b = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        if (!std::isfinite(va) || !std::isfinite(vb)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        max_a = std::max(max_a, std::abs(va));
        max_b = std::max(max_b, std::abs(vb));
    }
    if (max_a == 0.0 || max_b == 0.0) {
        if (out_norm_a != nullptr) {
            *out_norm_a = 0.0;
        }
        if (out_norm_b != nullptr) {
            *out_norm_b = 0.0;
        }
        return std::numeric_limits<double>::quiet_NaN();
    }
    double aa = 0.0;
    double bb = 0.0;
    double ab = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double sa = static_cast<double>(a[i]) / max_a;
        const double sb = static_cast<double>(b[i]) / max_b;
        aa += sa * sa;
        bb += sb * sb;
        ab += sa * sb;
    }
    const double sqrt_aa = std::sqrt(aa);
    const double sqrt_bb = std::sqrt(bb);
    if (out_norm_a != nullptr) {
        *out_norm_a = max_a * sqrt_aa;
    }
    if (out_norm_b != nullptr) {
        *out_norm_b = max_b * sqrt_bb;
    }
    const double denom = sqrt_aa * sqrt_bb;
    if (!std::isfinite(denom) || denom <= 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return std::clamp(ab / denom, -1.0, 1.0);
}

template <typename T>
inline double dot_product(const T* a, const T* b, size_t n) noexcept {
    static_assert(std::is_floating_point_v<T>);
    double acc = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        if (!std::isfinite(va) || !std::isfinite(vb)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        acc += va * vb;
    }
    return acc;
}

template <typename T>
inline bool all_finite(const T* x, size_t n) noexcept {
    static_assert(std::is_floating_point_v<T>);
    if (x == nullptr || n == 0) {
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(static_cast<double>(x[i]))) {
            return false;
        }
    }
    return true;
}

enum class LogitValidity : uint8_t {
    AllFinite = 0,
    MaskedNegInfFallback,  // No NaN/+inf, >= 1 -inf, >= 1 finite logit
    Invalid,               // Null, empty, NaN, +inf, or all -inf
};

template <typename T>
inline LogitValidity classify_logits(const T* x, size_t n) noexcept {
    static_assert(std::is_floating_point_v<T>);
    if (x == nullptr || n == 0) {
        return LogitValidity::Invalid;
    }
    bool saw_neg_inf = false;
    bool saw_finite = false;
    for (size_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(x[i]);
        if (std::isnan(v) || (std::isinf(v) && v > 0.0)) {
            return LogitValidity::Invalid;
        }
        if (std::isinf(v)) {
            saw_neg_inf = true;
        } else {
            saw_finite = true;
        }
    }
    if (!saw_finite) {
        return LogitValidity::Invalid;
    }
    return saw_neg_inf ? LogitValidity::MaskedNegInfFallback
                       : LogitValidity::AllFinite;
}

template <typename T>
inline LogitValidity classify_logits_pair(const T* a, const T* b,
                                          size_t n) noexcept {
    static_assert(std::is_floating_point_v<T>);
    const LogitValidity va = classify_logits(a, n);
    if (va == LogitValidity::Invalid) {
        return LogitValidity::Invalid;
    }
    const LogitValidity vb = classify_logits(b, n);
    if (vb == LogitValidity::Invalid) {
        return LogitValidity::Invalid;
    }
    if (va == LogitValidity::MaskedNegInfFallback ||
        vb == LogitValidity::MaskedNegInfFallback) {
        return LogitValidity::MaskedNegInfFallback;
    }
    return LogitValidity::AllFinite;
}

// Shift-invariant centering: out_c[i] = x[i] - mean(x).
// Subtracts x[0] first and uses Neumaier compensated summation so large
// constant offsets (e.g. +100, -500, +1e6) cancel without precision loss.
inline bool center_vector(const double* x, size_t n,
                          std::vector<double>& out_c) {
    if (x == nullptr || n == 0 || !std::isfinite(x[0])) {
        return false;
    }
    const double ref = x[0];
    out_c.resize(n);
    double sum_d = 0.0;
    double comp = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double v = x[i];
        if (!std::isfinite(v)) {
            return false;
        }
        const double d = v - ref;
        if (!std::isfinite(d)) {
            return false;
        }
        out_c[i] = d;
        const double t = sum_d + d;
        if (std::abs(sum_d) >= std::abs(d)) {
            comp += (sum_d - t) + d;
        } else {
            comp += (d - t) + sum_d;
        }
        sum_d = t;
    }
    const double total = sum_d + comp;
    if (!std::isfinite(total)) {
        return false;
    }
    const double mean_d = total / static_cast<double>(n);
    for (size_t i = 0; i < n; ++i) {
        out_c[i] -= mean_d;
        if (!std::isfinite(out_c[i])) {
            return false;
        }
    }
    return true;
}

struct ValIdx {
    double val = 0.0;
    size_t idx = 0;
};

struct TopKMinHeap {
    size_t eff_k = 0;
    std::vector<ValIdx> heap;

    explicit TopKMinHeap(size_t k) : eff_k(k) { heap.reserve(k); }

    static bool is_better(const ValIdx& a, const ValIdx& b) noexcept {
        if (a.val != b.val) {
            return a.val > b.val;
        }
        return a.idx < b.idx;
    }

    void push(double val, size_t idx) {
        if (eff_k == 0) {
            return;
        }
        const ValIdx cand{val, idx};
        if (heap.size() < eff_k) {
            heap.push_back(cand);
            std::push_heap(heap.begin(), heap.end(), is_better);
        } else if (is_better(cand, heap.front())) {
            std::pop_heap(heap.begin(), heap.end(), is_better);
            heap.back() = cand;
            std::push_heap(heap.begin(), heap.end(), is_better);
        }
    }

    std::vector<size_t> extract_sorted_desc() {
        std::sort(heap.begin(), heap.end(), is_better);
        std::vector<size_t> out(heap.size());
        for (size_t i = 0; i < heap.size(); ++i) {
            out[i] = heap[i].idx;
        }
        return out;
    }
};

// Deterministic Top-K indices of logits[0..n) ordered descending by value.
// Runs in O(K) memory via bounded min-heap.
template <typename T>
inline std::vector<size_t> select_top_k_indices(const T* logits, size_t n,
                                                size_t k) {
    const size_t eff_k = std::min(n, k);
    TopKMinHeap tracker(eff_k);
    for (size_t i = 0; i < n; ++i) {
        tracker.push(static_cast<double>(logits[i]), i);
    }
    return tracker.extract_sorted_desc();
}

}  // namespace detail

// ============================================================================
// 1. Opus's 6-Weight Bayes Mixture Gate (BayesGammaMixture)
// ============================================================================
class BayesGammaMixture {
public:
    BayesGammaMixture() noexcept { reset(); }

    void reset() noexcept {
        const double log_prior = -std::log(static_cast<double>(kNumGammas));
        log_w_.fill(log_prior);
        expert_nll_.fill(0.0);
        mix_nll_ = 0.0;
        tokens_seen_ = 0;
        frozen_ = false;
    }

    // Freeze posterior once entering unlabeled generation tokens.
    void freeze_for_generation() noexcept { frozen_ = true; }
    bool is_frozen() const noexcept { return frozen_; }
    uint64_t tokens_seen() const noexcept { return tokens_seen_; }

    static constexpr double regret_bound() noexcept { return kRegretBoundNats; }
    static constexpr const std::array<double, kNumGammas>& gamma_grid() noexcept {
        return kGammaGrid;
    }

    // Exact log-space Bayes update given log p_{gamma_k}(y_t) for k = 0..5.
    // Returns false without mutating state if frozen or if inputs are invalid
    // (NaN, +inf, or all -inf).
    bool update(const std::array<double, kNumGammas>& log_p_target) noexcept {
        if (frozen_) {
            return false;
        }
        std::array<double, kNumGammas> log_unnorm{};
        bool any_finite = false;
        for (size_t k = 0; k < kNumGammas; ++k) {
            const double lp = log_p_target[k];
            if (std::isnan(lp) || (std::isinf(lp) && lp > 0.0)) {
                return false;
            }
            if (std::isfinite(lp)) {
                any_finite = true;
            }
            // -inf stays -inf (never NaN since +inf is rejected above).
            if (std::isfinite(log_w_[k]) && std::isfinite(lp)) {
                log_unnorm[k] = log_w_[k] + lp;
            } else {
                log_unnorm[k] = -std::numeric_limits<double>::infinity();
            }
        }
        if (!any_finite) {
            return false;
        }
        const double log_p_mix = detail::logsumexp_array(log_unnorm);
        if (!std::isfinite(log_p_mix)) {
            return false;
        }

        // Normalize posterior in log-space (overflow/underflow safe).
        for (size_t k = 0; k < kNumGammas; ++k) {
            if (std::isfinite(log_unnorm[k])) {
                log_w_[k] = log_unnorm[k] - log_p_mix;
            } else {
                log_w_[k] = -std::numeric_limits<double>::infinity();
            }
            if (std::isfinite(log_p_target[k])) {
                expert_nll_[k] -= log_p_target[k];
            } else {
                expert_nll_[k] = std::numeric_limits<double>::infinity();
            }
        }
        mix_nll_ -= log_p_mix;
        ++tokens_seen_;
        return true;
    }

    // Convenience update directly from Pass-1/Pass-2 logits and target index.
    template <typename T>
    bool update_from_logits(const T* z1, const T* z2, size_t vocab_size,
                            size_t target_idx) {
        static_assert(std::is_floating_point_v<T>);
        if (frozen_ || z1 == nullptr || z2 == nullptr || vocab_size == 0 ||
            target_idx >= vocab_size) {
            return false;
        }
        if (!detail::all_finite(z1, vocab_size) ||
            !detail::all_finite(z2, vocab_size)) {
            return false;
        }
        std::array<double, kNumGammas> log_p{};
        std::vector<double> z_mix(vocab_size);
        for (size_t k = 0; k < kNumGammas; ++k) {
            const double g = kGammaGrid[k];
            for (size_t i = 0; i < vocab_size; ++i) {
                const double v1 = static_cast<double>(z1[i]);
                const double v2 = static_cast<double>(z2[i]);
                z_mix[i] = v1 + g * (v2 - v1);
            }
            log_p[k] = detail::log_softmax_at(z_mix.data(), vocab_size, target_idx);
            if (!std::isfinite(log_p[k])) {
                return false;
            }
        }
        return update(log_p);
    }

    std::array<double, kNumGammas> log_weights() const noexcept { return log_w_; }

    std::array<double, kNumGammas> weights() const noexcept {
        std::array<double, kNumGammas> w{};
        for (size_t k = 0; k < kNumGammas; ++k) {
            w[k] = std::isfinite(log_w_[k]) ? std::exp(log_w_[k]) : 0.0;
        }
        return w;
    }

    // Ties break conservatively toward smaller gamma (k = 0 first).
    size_t best_index() const noexcept {
        size_t best_k = 0;
        double best_lw = log_w_[0];
        for (size_t k = 1; k < kNumGammas; ++k) {
            if (log_w_[k] > best_lw) {
                best_lw = log_w_[k];
                best_k = k;
            }
        }
        return best_k;
    }

    double best_gamma() const noexcept { return kGammaGrid[best_index()]; }

    double expected_gamma() const noexcept {
        const auto w = weights();
        double eg = 0.0;
        for (size_t k = 0; k < kNumGammas; ++k) {
            eg += w[k] * kGammaGrid[k];
        }
        return eg;
    }

    // True when at least one labeled token was observed, gamma = 0 is the MAP
    // choice, and w[0] meets min_zero_weight (default 0.5 avoids premature
    // collapse on a single noisy token).
    bool is_collapsed_to_zero(double min_zero_weight = 0.5) const noexcept {
        if (tokens_seen_ == 0 || best_index() != 0) {
            return false;
        }
        const double w0 = std::isfinite(log_w_[0]) ? std::exp(log_w_[0]) : 0.0;
        return w0 >= min_zero_weight;
    }

    double mix_nll() const noexcept { return mix_nll_; }
    const std::array<double, kNumGammas>& expert_nll() const noexcept {
        return expert_nll_;
    }

    double best_expert_nll() const noexcept {
        double best = expert_nll_[0];
        for (size_t k = 1; k < kNumGammas; ++k) {
            if (expert_nll_[k] < best) {
                best = expert_nll_[k];
            }
        }
        return best;
    }

    double regret() const noexcept { return mix_nll_ - best_expert_nll(); }

    // Exact regret theorem: mix_nll <= min_k nll[k] + ln(6) ALWAYS.
    bool check_regret_theorem(double tol = 1e-9) const noexcept {
        const double best = best_expert_nll();
        if (!std::isfinite(mix_nll_) || !std::isfinite(best)) {
            return false;
        }
        return mix_nll_ <= best + kRegretBoundNats + tol;
    }

private:
    std::array<double, kNumGammas> log_w_{};
    std::array<double, kNumGammas> expert_nll_{};
    double mix_nll_ = 0.0;
    uint64_t tokens_seen_ = 0;
    bool frozen_ = false;
};

// ============================================================================
// 2. Full-Step Top-64 Finite-Difference Entropy-Drop + Cosine Guard
//    + Pass-3 Lyapunov Stop Rule (GhostGenerateGate)
// ============================================================================
struct GhostGenerateConfig {
    double margin_thresh = 2.0;              // Stage 1 & Pass-3 margin (nats)
    double entropy_thresh = 0.8;             // Stage 1 entropy ceiling (nats)
    double min_cosine = 0.990;               // Stage 2 centered logit cosine floor
    double norm_ratio_min = 0.85;            // Stage 2 ||z_eval_c|| / ||z1_c|| min
    double norm_ratio_max = 1.15;            // Stage 2 ||z_eval_c|| / ||z1_c|| max
    double gamma_eval_default = 1.0;         // Stage 2 full-step evaluation
    size_t top_k = kDefaultTopK;             // Stage 2 Top-K (64)
    uint32_t k_max = kDefaultPassCap;        // Hard pass cap (clamped <= 3)
    double lyapunov_l_max = 0.85;            // ||Delta_2|| / ||Delta_1|| < 0.85
    double lyapunov_min_entropy_drop = 0.15; // H_1 - H_2 > 0.15 nats
    double bayes_zero_weight_thresh = 0.5;   // Collapse threshold on w[0]
};

enum class Stage1Status : uint8_t {
    RunPass2 = 0,
    SkipConfident,
    SkipBayesZero,
    SkipInvalidInput,
};

struct Stage1Decision {
    Stage1Status status = Stage1Status::SkipInvalidInput;
    bool run_pass2 = false;
    bool masked_inf_fallback = false;
    double margin_1 = std::numeric_limits<double>::quiet_NaN();
    double entropy_1 = std::numeric_limits<double>::quiet_NaN();
};

enum class Stage2Status : uint8_t {
    Accept = 0,
    RejectEntropyNotReduced,
    RejectCosineLow,
    RejectNormRatioOutOfRange,
    RejectZeroOrInvalidGamma,
    RejectInvalidInput,
};

struct Stage2Decision {
    Stage2Status status = Stage2Status::RejectInvalidInput;
    bool accepted = false;
    bool masked_inf_fallback = false;
    double gamma_eval = 0.0;
    double gamma_accepted = 0.0;
    double entropy_1 = std::numeric_limits<double>::quiet_NaN();
    double entropy_2 = std::numeric_limits<double>::quiet_NaN();
    double entropy_drop = std::numeric_limits<double>::quiet_NaN();
    double cos_z_top64 = std::numeric_limits<double>::quiet_NaN();
    double norm_ratio = std::numeric_limits<double>::quiet_NaN();
    double full_norm_ratio = std::numeric_limits<double>::quiet_NaN();
};

enum class Pass3Status : uint8_t {
    AllowPass3 = 0,
    StopHardCap,
    StopNotContractive,
    StopNonAlignedDelta,
    StopEntropyDropTooSmall,
    StopMarginConfident,
    StopInvalidInput,
};

struct Pass3Decision {
    Pass3Status status = Pass3Status::StopInvalidInput;
    bool allow_pass3 = false;
    uint32_t completed_passes = 0;
    double l_hat = std::numeric_limits<double>::quiet_NaN();
    double dot_d1_d2 = std::numeric_limits<double>::quiet_NaN();
    double entropy_drop = std::numeric_limits<double>::quiet_NaN();
    double margin_2 = std::numeric_limits<double>::quiet_NaN();
};

struct TopKLogitStats {
    bool valid = false;
    std::vector<size_t> indices;
    double margin = std::numeric_limits<double>::quiet_NaN();
    double entropy = std::numeric_limits<double>::quiet_NaN();
};

template <typename T>
inline TopKLogitStats compute_top_k_stats(const T* logits, size_t vocab_size,
                                          size_t top_k = kDefaultTopK) {
    static_assert(std::is_floating_point_v<T>);
    TopKLogitStats stats{};
    if (logits == nullptr || vocab_size == 0 || top_k == 0) {
        return stats;
    }
    if (!detail::all_finite(logits, vocab_size)) {
        return stats;
    }
    stats.indices = detail::select_top_k_indices(logits, vocab_size, top_k);
    const size_t k = stats.indices.size();
    std::vector<double> vals(k);
    for (size_t i = 0; i < k; ++i) {
        vals[i] = static_cast<double>(logits[stats.indices[i]]);
    }
    stats.margin = (k >= 2) ? (vals[0] - vals[1])
                            : std::numeric_limits<double>::infinity();
    stats.entropy = detail::entropy_from_logits(vals.data(), k);
    stats.valid = std::isfinite(stats.entropy);
    return stats;
}

class GhostGenerateGate {
public:
    explicit GhostGenerateGate(const GhostGenerateConfig& cfg = {}) noexcept
        : cfg_(cfg) {}

    GhostGenerateGate(const GhostGenerateGate& other) noexcept
        : cfg_(other.cfg_),
          masked_inf_fallbacks_(
              other.masked_inf_fallbacks_.load(std::memory_order_relaxed)) {}

    GhostGenerateGate& operator=(const GhostGenerateGate& other) noexcept {
        if (this != &other) {
            cfg_ = other.cfg_;
            masked_inf_fallbacks_.store(
                other.masked_inf_fallbacks_.load(std::memory_order_relaxed),
                std::memory_order_relaxed);
        }
        return *this;
    }

    GhostGenerateGate(GhostGenerateGate&& other) noexcept
        : cfg_(other.cfg_),
          masked_inf_fallbacks_(
              other.masked_inf_fallbacks_.load(std::memory_order_relaxed)) {}

    GhostGenerateGate& operator=(GhostGenerateGate&& other) noexcept {
        if (this != &other) {
            cfg_ = other.cfg_;
            masked_inf_fallbacks_.store(
                other.masked_inf_fallbacks_.load(std::memory_order_relaxed),
                std::memory_order_relaxed);
        }
        return *this;
    }

    const GhostGenerateConfig& config() const noexcept { return cfg_; }
    uint64_t masked_inf_fallbacks() const noexcept {
        return masked_inf_fallbacks_.load(std::memory_order_relaxed);
    }
    void reset_masked_inf_fallbacks() noexcept {
        masked_inf_fallbacks_.store(0, std::memory_order_relaxed);
    }

    // Stage 1 pre-trigger (0 extra FLOPs).
    Stage1Decision evaluate_stage1(
        double margin_1, double entropy_1,
        const BayesGammaMixture* mixture = nullptr) const noexcept {
        Stage1Decision out{};
        out.margin_1 = margin_1;
        out.entropy_1 = entropy_1;

        if (std::isnan(margin_1) || std::isnan(entropy_1) ||
            !std::isfinite(entropy_1) || (margin_1 < 0.0 && !std::isinf(margin_1))) {
            out.status = Stage1Status::SkipInvalidInput;
            out.run_pass2 = false;
            return out;
        }
        if (mixture != nullptr &&
            mixture->is_collapsed_to_zero(cfg_.bayes_zero_weight_thresh)) {
            out.status = Stage1Status::SkipBayesZero;
            out.run_pass2 = false;
            return out;
        }
        if (margin_1 >= cfg_.margin_thresh && entropy_1 <= cfg_.entropy_thresh) {
            out.status = Stage1Status::SkipConfident;
            out.run_pass2 = false;
            return out;
        }
        out.status = Stage1Status::RunPass2;
        out.run_pass2 = true;
        return out;
    }

    template <typename T>
    Stage1Decision evaluate_stage1_logits(
        const T* z1, size_t vocab_size,
        const BayesGammaMixture* mixture = nullptr) const {
        const detail::LogitValidity validity =
            detail::classify_logits(z1, vocab_size);
        if (validity != detail::LogitValidity::AllFinite) {
            Stage1Decision out{};
            out.status = Stage1Status::SkipInvalidInput;
            out.run_pass2 = false;
            if (validity == detail::LogitValidity::MaskedNegInfFallback) {
                out.masked_inf_fallback = true;
                masked_inf_fallbacks_.fetch_add(1, std::memory_order_relaxed);
            }
            return out;
        }
        const TopKLogitStats stats = compute_top_k_stats(z1, vocab_size, cfg_.top_k);
        if (!stats.valid) {
            Stage1Decision out{};
            out.status = Stage1Status::SkipInvalidInput;
            out.run_pass2 = false;
            return out;
        }
        return evaluate_stage1(stats.margin, stats.entropy, mixture);
    }

    // Stage 2 directly on pre-gathered Top-64 logits (matches GPU readout).
    // Uses shift-invariant centered logits (z_c = z - mean(z)) for cosine
    // similarity and norm ratio so constant offsets (+100, -500) cannot bypass
    // safety guards.
    template <typename T>
    Stage2Decision evaluate_stage2_top64(const T* z1_top, const T* z2_top,
                                         size_t k, double gamma_eval) const {
        static_assert(std::is_floating_point_v<T>);
        Stage2Decision out{};
        out.gamma_eval = gamma_eval;

        if (!std::isfinite(gamma_eval) || gamma_eval <= 0.0 ||
            gamma_eval > 1.0) {
            out.status = Stage2Status::RejectZeroOrInvalidGamma;
            return out;
        }
        const detail::LogitValidity validity =
            detail::classify_logits_pair(z1_top, z2_top, k);
        if (validity != detail::LogitValidity::AllFinite) {
            out.status = Stage2Status::RejectInvalidInput;
            if (validity == detail::LogitValidity::MaskedNegInfFallback) {
                out.masked_inf_fallback = true;
                masked_inf_fallbacks_.fetch_add(1, std::memory_order_relaxed);
            }
            return out;
        }

        std::vector<double> z1_d(k);
        std::vector<double> z_eval_d(k);
        for (size_t i = 0; i < k; ++i) {
            const double v1 = static_cast<double>(z1_top[i]);
            const double v2 = static_cast<double>(z2_top[i]);
            z1_d[i] = v1;
            z_eval_d[i] =
                (gamma_eval == 1.0) ? v2 : (v1 + gamma_eval * (v2 - v1));
            if (!std::isfinite(z_eval_d[i])) {
                out.status = Stage2Status::RejectInvalidInput;
                return out;
            }
        }

        std::vector<double> z1_c;
        std::vector<double> z_eval_c;
        if (!detail::center_vector(z1_d.data(), k, z1_c) ||
            !detail::center_vector(z_eval_d.data(), k, z_eval_c)) {
            out.status = Stage2Status::RejectInvalidInput;
            return out;
        }

        double norm1 = 0.0;
        double norm_eval = 0.0;
        const double cos_z = detail::stable_cosine(
            z1_c.data(), z_eval_c.data(), k, &norm1, &norm_eval);
        const double h1 = detail::entropy_from_logits(z1_d.data(), k);
        const double h2 = detail::entropy_from_logits(z_eval_d.data(), k);

        out.entropy_1 = h1;
        out.entropy_2 = h2;
        out.entropy_drop = h1 - h2;
        out.cos_z_top64 = cos_z;

        if (!std::isfinite(norm1) || !std::isfinite(norm_eval) || norm1 <= 0.0 ||
            norm_eval <= 0.0 || !std::isfinite(cos_z) || !std::isfinite(h1) ||
            !std::isfinite(h2)) {
            out.status = Stage2Status::RejectInvalidInput;
            return out;
        }
        out.norm_ratio = norm_eval / norm1;
        return finalize_stage2(out);
    }

    template <typename T>
    Stage2Decision evaluate_stage2_top64(const T* z1_top, const T* z2_top,
                                         size_t k) const {
        return evaluate_stage2_top64(z1_top, z2_top, k, cfg_.gamma_eval_default);
    }

    // Stage 2 on full logits:
    //   - Builds union support U = Top-K(z1) U Top-K(z_eval) (at most 2*K
    //     indices) so any out-of-Top-K positive spike enters U and is caught.
    //   - Computes H_1, H_2, shift-invariant centered cos(z1_c, z_eval_c), and
    //     centered norm_ratio ||z_eval_c|| / ||z1_c|| on U.
    //   - Also validates centered full-vocab norm ratio (catches extreme
    //     negative blowouts outside U).
    template <typename T>
    Stage2Decision evaluate_stage2(const T* z1, const T* z2, size_t vocab_size,
                                   double gamma_eval) const {
        static_assert(std::is_floating_point_v<T>);
        Stage2Decision out{};
        out.gamma_eval = gamma_eval;

        if (!std::isfinite(gamma_eval) || gamma_eval <= 0.0 ||
            gamma_eval > 1.0) {
            out.status = Stage2Status::RejectZeroOrInvalidGamma;
            return out;
        }
        if (z1 == nullptr || z2 == nullptr || vocab_size == 0 || cfg_.top_k == 0) {
            out.status = Stage2Status::RejectInvalidInput;
            return out;
        }
        const detail::LogitValidity validity =
            detail::classify_logits_pair(z1, z2, vocab_size);
        if (validity != detail::LogitValidity::AllFinite) {
            out.status = Stage2Status::RejectInvalidInput;
            if (validity == detail::LogitValidity::MaskedNegInfFallback) {
                out.masked_inf_fallback = true;
                masked_inf_fallbacks_.fetch_add(1, std::memory_order_relaxed);
            }
            return out;
        }

        const size_t eff_k = std::min(vocab_size, cfg_.top_k);
        detail::TopKMinHeap top1_heap(eff_k);
        detail::TopKMinHeap tope_heap(eff_k);

        const double ref1 = static_cast<double>(z1[0]);
        const double ref2 = static_cast<double>(z2[0]);
        const double refe =
            (gamma_eval == 1.0) ? ref2 : (ref1 + gamma_eval * (ref2 - ref1));
        if (!std::isfinite(refe)) {
            out.status = Stage2Status::RejectInvalidInput;
            return out;
        }
        double sum_d1 = 0.0;
        double comp_d1 = 0.0;
        double sum_de = 0.0;
        double comp_de = 0.0;

        for (size_t i = 0; i < vocab_size; ++i) {
            const double v1 = static_cast<double>(z1[i]);
            const double v2 = static_cast<double>(z2[i]);
            const double ve =
                (gamma_eval == 1.0) ? v2 : (v1 + gamma_eval * (v2 - v1));
            const double d1 = v1 - ref1;
            const double de = ve - refe;
            if (!std::isfinite(ve) || !std::isfinite(d1) || !std::isfinite(de)) {
                out.status = Stage2Status::RejectInvalidInput;
                return out;
            }
            top1_heap.push(v1, i);
            tope_heap.push(ve, i);

            const double t1 = sum_d1 + d1;
            if (std::abs(sum_d1) >= std::abs(d1)) {
                comp_d1 += (sum_d1 - t1) + d1;
            } else {
                comp_d1 += (d1 - t1) + sum_d1;
            }
            sum_d1 = t1;

            const double te = sum_de + de;
            if (std::abs(sum_de) >= std::abs(de)) {
                comp_de += (sum_de - te) + de;
            } else {
                comp_de += (de - te) + sum_de;
            }
            sum_de = te;
        }

        const double total_d1 = sum_d1 + comp_d1;
        const double total_de = sum_de + comp_de;
        if (!std::isfinite(total_d1) || !std::isfinite(total_de)) {
            out.status = Stage2Status::RejectInvalidInput;
            return out;
        }
        const double mean_d1 = total_d1 / static_cast<double>(vocab_size);
        const double mean_de = total_de / static_cast<double>(vocab_size);

        // Overflow-safe full-vocab centered L2 norms (2 passes, O(1) memory).
        double max_abs1 = 0.0;
        double max_abse = 0.0;
        for (size_t i = 0; i < vocab_size; ++i) {
            const double v1 = static_cast<double>(z1[i]);
            const double v2 = static_cast<double>(z2[i]);
            const double ve =
                (gamma_eval == 1.0) ? v2 : (v1 + gamma_eval * (v2 - v1));
            const double c1 = (v1 - ref1) - mean_d1;
            const double ce = (ve - refe) - mean_de;
            max_abs1 = std::max(max_abs1, std::abs(c1));
            max_abse = std::max(max_abse, std::abs(ce));
        }
        if (!std::isfinite(max_abs1) || !std::isfinite(max_abse) ||
            max_abs1 <= 0.0 || max_abse <= 0.0) {
            out.status = Stage2Status::RejectInvalidInput;
            return out;
        }
        double sq1 = 0.0;
        double sqe = 0.0;
        for (size_t i = 0; i < vocab_size; ++i) {
            const double v1 = static_cast<double>(z1[i]);
            const double v2 = static_cast<double>(z2[i]);
            const double ve =
                (gamma_eval == 1.0) ? v2 : (v1 + gamma_eval * (v2 - v1));
            const double s1 = ((v1 - ref1) - mean_d1) / max_abs1;
            const double se = ((ve - refe) - mean_de) / max_abse;
            sq1 += s1 * s1;
            sqe += se * se;
        }
        const double full_norm1 = max_abs1 * std::sqrt(sq1);
        const double full_norme = max_abse * std::sqrt(sqe);
        if (!std::isfinite(full_norm1) || !std::isfinite(full_norme) ||
            full_norm1 <= 0.0 || full_norme <= 0.0) {
            out.status = Stage2Status::RejectInvalidInput;
            return out;
        }
        out.full_norm_ratio = full_norme / full_norm1;

        // Union support U = Top-K(z1) U Top-K(z_eval) (at most 2*K indices).
        std::vector<size_t> union_idx = top1_heap.extract_sorted_desc();
        const std::vector<size_t> tope_idx = tope_heap.extract_sorted_desc();
        union_idx.insert(union_idx.end(), tope_idx.begin(), tope_idx.end());
        std::sort(union_idx.begin(), union_idx.end());
        union_idx.erase(std::unique(union_idx.begin(), union_idx.end()),
                        union_idx.end());

        const size_t u_len = union_idx.size();
        std::vector<double> z1_u(u_len);
        std::vector<double> z_eval_u(u_len);
        for (size_t i = 0; i < u_len; ++i) {
            const size_t idx = union_idx[i];
            const double v1 = static_cast<double>(z1[idx]);
            const double v2 = static_cast<double>(z2[idx]);
            z1_u[i] = v1;
            z_eval_u[i] =
                (gamma_eval == 1.0) ? v2 : (v1 + gamma_eval * (v2 - v1));
        }

        std::vector<double> z1_uc;
        std::vector<double> z_eval_uc;
        if (!detail::center_vector(z1_u.data(), u_len, z1_uc) ||
            !detail::center_vector(z_eval_u.data(), u_len, z_eval_uc)) {
            out.status = Stage2Status::RejectInvalidInput;
            return out;
        }

        double norm1_u = 0.0;
        double norm_eval_u = 0.0;
        const double cos_z = detail::stable_cosine(
            z1_uc.data(), z_eval_uc.data(), u_len, &norm1_u, &norm_eval_u);
        const double h1 = detail::entropy_from_logits(z1_u.data(), u_len);
        const double h2 = detail::entropy_from_logits(z_eval_u.data(), u_len);

        out.entropy_1 = h1;
        out.entropy_2 = h2;
        out.entropy_drop = h1 - h2;
        out.cos_z_top64 = cos_z;

        if (!std::isfinite(norm1_u) || !std::isfinite(norm_eval_u) ||
            norm1_u <= 0.0 || norm_eval_u <= 0.0 || !std::isfinite(cos_z) ||
            !std::isfinite(h1) || !std::isfinite(h2)) {
            out.status = Stage2Status::RejectInvalidInput;
            return out;
        }
        out.norm_ratio = norm_eval_u / norm1_u;
        return finalize_stage2(out);
    }

    template <typename T>
    Stage2Decision evaluate_stage2(const T* z1, const T* z2,
                                   size_t vocab_size) const {
        return evaluate_stage2(z1, z2, vocab_size, cfg_.gamma_eval_default);
    }

    // Pass-3 Lyapunov contraction stop rule (hard cap K_max = 3).
    Pass3Decision evaluate_pass3(double norm_d1, double norm_d2,
                                 double dot_d1_d2, double entropy_1,
                                 double entropy_2, double margin_2,
                                 uint32_t completed_passes = 2) const noexcept {
        Pass3Decision out{};
        out.completed_passes = completed_passes;
        out.dot_d1_d2 = dot_d1_d2;
        out.entropy_drop = entropy_1 - entropy_2;
        out.margin_2 = margin_2;

        const uint32_t effective_k_max = std::min(cfg_.k_max, kDefaultPassCap);
        if (completed_passes >= effective_k_max) {
            out.status = Pass3Status::StopHardCap;
            out.allow_pass3 = false;
            return out;
        }
        if (!std::isfinite(norm_d1) || !std::isfinite(norm_d2) ||
            !std::isfinite(dot_d1_d2) || !std::isfinite(entropy_1) ||
            !std::isfinite(entropy_2) || std::isnan(margin_2) ||
            norm_d1 <= 0.0 || norm_d2 < 0.0) {
            out.status = Pass3Status::StopInvalidInput;
            out.allow_pass3 = false;
            return out;
        }

        out.l_hat = norm_d2 / norm_d1;
        if (!std::isfinite(out.l_hat)) {
            out.status = Pass3Status::StopInvalidInput;
            out.allow_pass3 = false;
            return out;
        }
        if (!(out.l_hat < cfg_.lyapunov_l_max)) {
            out.status = Pass3Status::StopNotContractive;
            out.allow_pass3 = false;
            return out;
        }
        if (!(dot_d1_d2 > 0.0)) {
            out.status = Pass3Status::StopNonAlignedDelta;
            out.allow_pass3 = false;
            return out;
        }
        if (!(out.entropy_drop > cfg_.lyapunov_min_entropy_drop)) {
            out.status = Pass3Status::StopEntropyDropTooSmall;
            out.allow_pass3 = false;
            return out;
        }
        if (!(margin_2 < cfg_.margin_thresh)) {
            out.status = Pass3Status::StopMarginConfident;
            out.allow_pass3 = false;
            return out;
        }
        out.status = Pass3Status::AllowPass3;
        out.allow_pass3 = true;
        return out;
    }

    template <typename T>
    Pass3Decision evaluate_pass3_vectors(
        const T* delta_1, const T* delta_2, size_t n, double entropy_1,
        double entropy_2, double margin_2,
        uint32_t completed_passes = 2) const noexcept {
        static_assert(std::is_floating_point_v<T>);
        const uint32_t effective_k_max = std::min(cfg_.k_max, kDefaultPassCap);
        if (completed_passes >= effective_k_max) {
            Pass3Decision out{};
            out.completed_passes = completed_passes;
            out.status = Pass3Status::StopHardCap;
            out.allow_pass3 = false;
            return out;
        }
        if (delta_1 == nullptr || delta_2 == nullptr || n == 0) {
            Pass3Decision out{};
            out.completed_passes = completed_passes;
            out.status = Pass3Status::StopInvalidInput;
            out.allow_pass3 = false;
            return out;
        }
        const double n1 = detail::stable_norm2(delta_1, n);
        const double n2 = detail::stable_norm2(delta_2, n);
        const double dp = detail::dot_product(delta_1, delta_2, n);
        return evaluate_pass3(n1, n2, dp, entropy_1, entropy_2, margin_2,
                              completed_passes);
    }

private:
    Stage2Decision finalize_stage2(Stage2Decision out) const noexcept {
        if (!(out.entropy_2 < out.entropy_1)) {
            out.status = Stage2Status::RejectEntropyNotReduced;
            out.accepted = false;
            out.gamma_accepted = 0.0;
            return out;
        }
        if (!(out.cos_z_top64 >= cfg_.min_cosine)) {
            out.status = Stage2Status::RejectCosineLow;
            out.accepted = false;
            out.gamma_accepted = 0.0;
            return out;
        }
        if (!(out.norm_ratio >= cfg_.norm_ratio_min &&
              out.norm_ratio <= cfg_.norm_ratio_max)) {
            out.status = Stage2Status::RejectNormRatioOutOfRange;
            out.accepted = false;
            out.gamma_accepted = 0.0;
            return out;
        }
        if (std::isfinite(out.full_norm_ratio) &&
            !(out.full_norm_ratio >= cfg_.norm_ratio_min &&
              out.full_norm_ratio <= cfg_.norm_ratio_max)) {
            out.status = Stage2Status::RejectNormRatioOutOfRange;
            out.accepted = false;
            out.gamma_accepted = 0.0;
            return out;
        }
        out.status = Stage2Status::Accept;
        out.accepted = true;
        out.gamma_accepted = out.gamma_eval;
        return out;
    }

    GhostGenerateConfig cfg_{};
    mutable std::atomic<uint64_t> masked_inf_fallbacks_{0};
};

// ============================================================================
// 3. Exact n+1 Wave Frontier Acceptance Sampler (verify_ghost_frontier)
// ============================================================================
struct FrontierVerifyResult {
    bool valid = false;
    bool accepted = false;
    bool discard_wave_n_plus_1 = false;
    size_t emitted_token = 0;
    double alpha = 0.0;
    double residual_mass = 0.0;
};

namespace detail {

template <typename T>
inline bool validate_and_copy_pmf(const T* p, size_t n,
                                  std::vector<double>& out) {
    static_assert(std::is_floating_point_v<T>);
    if (p == nullptr || n == 0) {
        return false;
    }
    out.resize(n);
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(p[i]);
        if (!std::isfinite(v) || v < 0.0) {
            return false;
        }
        out[i] = v;
        sum += v;
    }
    if (!std::isfinite(sum) || sum <= 0.0 ||
        std::abs(sum - 1.0) > kPmfSumTolerance) {
        return false;
    }
    if (sum != 1.0) {
        for (size_t i = 0; i < n; ++i) {
            out[i] /= sum;
        }
    }
    return true;
}

}  // namespace detail

// Exact frontier verification using explicit uniforms u_accept, u_resample in [0, 1).
// Guarantees exact marginal distribution p^(2) over all tokens:
//   - Accept frontier_token with alpha = min(1.0, p2[x] / p1[x]).
//   - On reject, resample from normalized max(0, p2 - p1) and signal
//     discard_wave_n_plus_1 = true.
template <typename T>
inline FrontierVerifyResult verify_ghost_frontier(
    const T* p1, const T* p2, size_t vocab_size, size_t frontier_token,
    double u_accept, double u_resample) {
    static_assert(std::is_floating_point_v<T>);
    FrontierVerifyResult res{};
    if (frontier_token >= vocab_size || !std::isfinite(u_accept) ||
        !std::isfinite(u_resample) || u_accept < 0.0 || u_accept >= 1.0 ||
        u_resample < 0.0 || u_resample >= 1.0) {
        return res;
    }

    std::vector<double> q1;
    std::vector<double> q2;
    if (!detail::validate_and_copy_pmf(p1, vocab_size, q1) ||
        !detail::validate_and_copy_pmf(p2, vocab_size, q2)) {
        return res;
    }

    // Compute residual distribution max(0, p2 - p1).
    std::vector<double> residual(vocab_size, 0.0);
    double r_mass = 0.0;
    size_t last_nonzero_res = vocab_size;
    for (size_t i = 0; i < vocab_size; ++i) {
        const double diff = q2[i] - q1[i];
        if (diff > 0.0) {
            residual[i] = diff;
            r_mass += diff;
            last_nonzero_res = i;
        }
    }
    res.residual_mass = r_mass;

    const double px1 = q1[frontier_token];
    if (px1 <= 0.0) {
        // Zero-support frontier token cannot legitimately come from p1.
        return res;
    }
    const double px2 = q2[frontier_token];
    const double alpha = std::min(1.0, px2 / px1);
    res.alpha = alpha;
    res.valid = true;

    if (u_accept < alpha) {
        res.accepted = true;
        res.discard_wave_n_plus_1 = false;
        res.emitted_token = frontier_token;
        return res;
    }

    // Rejected: resample from normalized max(0, p2 - p1).
    res.accepted = false;
    res.discard_wave_n_plus_1 = true;

    if (r_mass > 0.0 && last_nonzero_res < vocab_size) {
        const double target = u_resample * r_mass;
        double cdf = 0.0;
        for (size_t i = 0; i < vocab_size; ++i) {
            if (residual[i] > 0.0) {
                cdf += residual[i];
                if (target < cdf) {
                    res.emitted_token = i;
                    return res;
                }
            }
        }
        res.emitted_token = last_nonzero_res;
        return res;
    }

    // Degenerate fallback (only reachable if r_mass == 0 and alpha < 1 via
    // zero-support input frontier_token or floating-point rounding): sample q2.
    double cdf = 0.0;
    size_t last_nonzero_q2 = 0;
    for (size_t i = 0; i < vocab_size; ++i) {
        if (q2[i] > 0.0) {
            last_nonzero_q2 = i;
            cdf += q2[i];
            if (u_resample < cdf) {
                res.emitted_token = i;
                return res;
            }
        }
    }
    res.emitted_token = last_nonzero_q2;
    return res;
}

// Analytical exact marginal PMF of verify_ghost_frontier over all branches.
template <typename T>
inline std::vector<double> ghost_frontier_exact_pmf(const T* p1, const T* p2,
                                                    size_t vocab_size) {
    std::vector<double> q1;
    std::vector<double> q2;
    if (!detail::validate_and_copy_pmf(p1, vocab_size, q1) ||
        !detail::validate_and_copy_pmf(p2, vocab_size, q2)) {
        return {};
    }
    std::vector<double> residual(vocab_size, 0.0);
    double r_mass = 0.0;
    for (size_t i = 0; i < vocab_size; ++i) {
        if (q2[i] > q1[i]) {
            residual[i] = q2[i] - q1[i];
            r_mass += residual[i];
        }
    }
    double total_reject = 0.0;
    std::vector<double> out(vocab_size, 0.0);
    for (size_t x = 0; x < vocab_size; ++x) {
        if (q1[x] > 0.0) {
            const double alpha = std::min(1.0, q2[x] / q1[x]);
            out[x] += q1[x] * alpha;
            total_reject += q1[x] * (1.0 - alpha);
        }
    }
    if (r_mass > 0.0 && total_reject > 0.0) {
        for (size_t y = 0; y < vocab_size; ++y) {
            if (residual[y] > 0.0) {
                out[y] += total_reject * (residual[y] / r_mass);
            }
        }
    }
    return out;
}

template <typename T>
inline double total_variation_distance(const T* p, const T* q,
                                       size_t n) noexcept {
    static_assert(std::is_floating_point_v<T>);
    if (p == nullptr || q == nullptr || n == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    double sum_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double vp = static_cast<double>(p[i]);
        const double vq = static_cast<double>(q[i]);
        if (!std::isfinite(vp) || !std::isfinite(vq)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        sum_abs += std::abs(vp - vq);
    }
    return 0.5 * sum_abs;
}

// ============================================================================
// 4. Opus's Mandatory Scientific Control-Check Harness
//    (evaluate_ghost_controls)
// ============================================================================
struct GhostControlConfig {
    size_t num_orth_samples = 64;
    uint64_t seed = 0x51A7C0DECAFEBABEULL;
    // When vocab_size >= 4 and Delta_c has non-zero component orthogonal to
    // span(1, z1_c), orthogonalize control vectors against 1, z1_c, and Delta_c.
    bool orthogonalize_against_delta = true;
    // Guard against 1-ULP rounding turning mathematically zero net gain into a
    // spurious win on pure affine scalings z2 = c + alpha * (z1 - c).
    double min_net_gain_eps = 1e-12;
};

struct GhostControlResult {
    bool valid = false;
    bool orth_valid = false;
    bool beats_both_controls = false;
    double norm_z1 = std::numeric_limits<double>::quiet_NaN();      // ||z1_c||
    double norm_z2 = std::numeric_limits<double>::quiet_NaN();      // ||z2_c||
    double norm_ratio = std::numeric_limits<double>::quiet_NaN();   // ||z2_c||/||z1_c||
    double effective_temp = std::numeric_limits<double>::quiet_NaN();  // ||z1_c||/||z2_c||
    double delta_norm = std::numeric_limits<double>::quiet_NaN();   // ||Delta_c||
    double cos_z = std::numeric_limits<double>::quiet_NaN();        // cos(z1_c, z2_c)
    double lp_pass1 = std::numeric_limits<double>::quiet_NaN();
    double lp_pass2 = std::numeric_limits<double>::quiet_NaN();
    double lp_temp_ctrl = std::numeric_limits<double>::quiet_NaN();
    double mean_lp_orth_ctrl = std::numeric_limits<double>::quiet_NaN();
    double gain_pass2 = std::numeric_limits<double>::quiet_NaN();
    double gain_temp_ctrl = std::numeric_limits<double>::quiet_NaN();
    double mean_gain_orth_ctrl = std::numeric_limits<double>::quiet_NaN();
    double std_gain_orth_ctrl = std::numeric_limits<double>::quiet_NaN();
    double p95_gain_orth_ctrl = std::numeric_limits<double>::quiet_NaN();
    double net_gain_vs_temp = std::numeric_limits<double>::quiet_NaN();
    double net_gain_vs_orth = std::numeric_limits<double>::quiet_NaN();
    double net_gain_vs_orth_p95 = std::numeric_limits<double>::quiet_NaN();
    double max_orth_cos_z1 = std::numeric_limits<double>::quiet_NaN();
    double max_orth_cos_delta = std::numeric_limits<double>::quiet_NaN();
    double max_orth_mean_abs = std::numeric_limits<double>::quiet_NaN();
    double max_temp_norm_err = std::numeric_limits<double>::quiet_NaN();
    double max_orth_norm_err = std::numeric_limits<double>::quiet_NaN();
};

namespace detail {

inline double percentile_linear(std::vector<double>& vals, double q) noexcept {
    if (vals.empty()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    std::sort(vals.begin(), vals.end());
    if (vals.size() == 1) {
        return vals[0];
    }
    const double clamped_q = std::clamp(q, 0.0, 1.0);
    const double pos = clamped_q * static_cast<double>(vals.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = static_cast<size_t>(std::ceil(pos));
    const double frac = pos - static_cast<double>(lo);
    return vals[lo] + frac * (vals[hi] - vals[lo]);
}

struct OnlineStats {
    size_t n = 0;
    double mean = 0.0;
    double m2 = 0.0;

    void push(double x) noexcept {
        ++n;
        const double diff = x - mean;
        mean += diff / static_cast<double>(n);
        m2 += diff * (x - mean);
    }

    double se() const noexcept {
        if (n < 2) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        const double var = m2 / static_cast<double>(n - 1);
        return std::sqrt(std::max(0.0, var) / static_cast<double>(n));
    }

    // Two-sided 95% Student-t critical values t_{0.975, df} for n = 2..30
    // (df = 1..29), converging to kControlLcbZ95 (1.96) for n > 30.
    static double t_crit_95(size_t n) noexcept {
        static constexpr std::array<double, 29> kT975 = {
            12.706205, 4.302653, 3.182446, 2.776445, 2.570582,
            2.446912,  2.364624, 2.306004, 2.262157, 2.228139,
            2.200985,  2.178813, 2.160369, 2.144787, 2.131450,
            2.119905,  2.109816, 2.100922, 2.093024, 2.085963,
            2.079614,  2.073873, 2.068658, 2.063899, 2.059539,
            2.055529,  2.051831, 2.048407, 2.045230,
        };
        if (n >= 2 && n <= 30) {
            return kT975[n - 2];
        }
        return kControlLcbZ95;
    }

    double lcb95() const noexcept {
        const double s = se();
        if (!std::isfinite(s)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return mean - t_crit_95(n) * s;
    }
};

}  // namespace detail

template <typename T>
inline GhostControlResult evaluate_ghost_controls(
    const T* z1, const T* z2, size_t vocab_size, size_t gold_idx,
    const GhostControlConfig& cfg = {}) {
    static_assert(std::is_floating_point_v<T>);
    GhostControlResult res{};
    if (z1 == nullptr || z2 == nullptr || vocab_size == 0 ||
        gold_idx >= vocab_size || cfg.num_orth_samples == 0) {
        return res;
    }
    if (!detail::all_finite(z1, vocab_size) ||
        !detail::all_finite(z2, vocab_size)) {
        return res;
    }

    std::vector<double> v1(vocab_size);
    std::vector<double> v2(vocab_size);
    double max_abs = 0.0;
    for (size_t i = 0; i < vocab_size; ++i) {
        v1[i] = static_cast<double>(z1[i]);
        v2[i] = static_cast<double>(z2[i]);
        max_abs = std::max(max_abs, std::max(std::abs(v1[i]), std::abs(v2[i])));
    }
    const double ulp_tol =
        (std::is_same_v<T, float> ? 1e-4 : 1e-11) * std::max(1.0, max_abs);
    const double eff_eps = std::max(cfg.min_net_gain_eps, ulp_tol);
    const double collinear_tol = std::is_same_v<T, float> ? 1e-6 : 1e-12;

    // Center both vectors so controls are 100% invariant to constant offsets.
    std::vector<double> v1_c;
    std::vector<double> v2_c;
    if (!detail::center_vector(v1.data(), vocab_size, v1_c) ||
        !detail::center_vector(v2.data(), vocab_size, v2_c)) {
        return res;
    }
    std::vector<double> delta_c(vocab_size);
    for (size_t i = 0; i < vocab_size; ++i) {
        delta_c[i] = v2_c[i] - v1_c[i];
        if (!std::isfinite(delta_c[i])) {
            return res;
        }
    }

    double norm1 = 0.0;
    double norm2 = 0.0;
    const double cos_z = detail::stable_cosine(v1_c.data(), v2_c.data(),
                                               vocab_size, &norm1, &norm2);
    if (!std::isfinite(norm1) || !std::isfinite(norm2) || norm1 <= 0.0 ||
        norm2 <= 0.0 || !std::isfinite(cos_z)) {
        return res;
    }

    const double delta_norm = detail::stable_norm2(delta_c.data(), vocab_size);
    if (!std::isfinite(delta_norm)) {
        return res;
    }
    const bool pure_temp_scaling = (cos_z >= 1.0 - collinear_tol);

    const double alpha_temp = norm2 / norm1;
    const double eff_temp = norm1 / norm2;
    const double lp1 = detail::log_softmax_at(v1_c.data(), vocab_size, gold_idx);
    const double lp2 = detail::log_softmax_at(v2_c.data(), vocab_size, gold_idx);

    // Control (a): Pure temperature scaling on centered logits matching
    // exact ||z2_c|| / ||z1_c||.
    std::vector<double> z_temp(vocab_size);
    for (size_t i = 0; i < vocab_size; ++i) {
        z_temp[i] = alpha_temp * v1_c[i];
    }
    const double norm_temp = detail::stable_norm2(z_temp.data(), vocab_size);
    const double lp_temp =
        detail::log_softmax_at(z_temp.data(), vocab_size, gold_idx);

    res.valid = true;
    res.norm_z1 = norm1;
    res.norm_z2 = norm2;
    res.norm_ratio = alpha_temp;
    res.effective_temp = eff_temp;
    res.delta_norm = delta_norm;
    res.cos_z = cos_z;
    res.lp_pass1 = lp1;
    res.lp_pass2 = lp2;
    res.lp_temp_ctrl = lp_temp;
    res.gain_pass2 = lp2 - lp1;
    res.gain_temp_ctrl = lp_temp - lp1;
    res.net_gain_vs_temp = res.gain_pass2 - res.gain_temp_ctrl;
    res.max_temp_norm_err = std::abs(norm_temp - norm2);

    // Control (b): Centered random orthogonal direction(s) of equal centered
    // norm ||Delta_c||_2. The zero-mean hyperplane orthogonal to z1_c has
    // dimension V - 2, so V >= 3 is required for a non-zero orthogonal draw.
    if (vocab_size < 3) {
        res.orth_valid = false;
        res.beats_both_controls = false;
        return res;
    }

    // Degenerate zero centered Delta: orthogonal control equals z1_c.
    if (delta_norm == 0.0) {
        res.orth_valid = true;
        res.mean_lp_orth_ctrl = lp1;
        res.mean_gain_orth_ctrl = 0.0;
        res.std_gain_orth_ctrl = 0.0;
        res.p95_gain_orth_ctrl = 0.0;
        res.net_gain_vs_orth = res.gain_pass2;
        res.net_gain_vs_orth_p95 = res.gain_pass2;
        res.max_orth_cos_z1 = 0.0;
        res.max_orth_cos_delta = 0.0;
        res.max_orth_mean_abs = 0.0;
        res.max_orth_norm_err = 0.0;
        res.beats_both_controls = false;
        return res;
    }

    // Orthonormal basis spanning constant vector u0 = 1/sqrt(V), centered
    // direction u1 = v1_c/||v1_c||, and (when V >= 4 and non-collinear)
    // residual direction u2 from delta_c.
    const double u0_val = 1.0 / std::sqrt(static_cast<double>(vocab_size));
    std::vector<double> u1(vocab_size);
    for (size_t i = 0; i < vocab_size; ++i) {
        u1[i] = v1_c[i] / norm1;
    }
    bool have_u2 = false;
    std::vector<double> u2(vocab_size, 0.0);
    if (cfg.orthogonalize_against_delta && vocab_size >= 4) {
        for (size_t i = 0; i < vocab_size; ++i) {
            u2[i] = delta_c[i] / delta_norm;
        }
        for (int pass = 0; pass < 2; ++pass) {
            double p0 = 0.0;
            for (size_t i = 0; i < vocab_size; ++i) {
                p0 += u2[i] * u0_val;
            }
            for (size_t i = 0; i < vocab_size; ++i) {
                u2[i] -= p0 * u0_val;
            }
            const double p1 =
                detail::dot_product(u2.data(), u1.data(), vocab_size);
            for (size_t i = 0; i < vocab_size; ++i) {
                u2[i] -= p1 * u1[i];
            }
        }
        const double u2_norm = detail::stable_norm2(u2.data(), vocab_size);
        if (std::isfinite(u2_norm) && u2_norm > 1e-10) {
            for (size_t i = 0; i < vocab_size; ++i) {
                u2[i] /= u2_norm;
            }
            have_u2 = true;
        }
    }

    detail::SplitMix64 rng(cfg.seed);
    bool has_spare = false;
    double spare = 0.0;
    std::vector<double> r(vocab_size);
    std::vector<double> z_orth(vocab_size);
    std::vector<double> orth_gains;
    orth_gains.reserve(cfg.num_orth_samples);

    double sum_lp_orth = 0.0;
    detail::OnlineStats gain_stats;
    double max_cos_z1 = 0.0;
    double max_cos_delta = 0.0;
    double max_mean_abs = 0.0;
    double max_norm_err = 0.0;

    for (size_t s = 0; s < cfg.num_orth_samples; ++s) {
        double r_norm = 0.0;
        for (int attempt = 0; attempt < 8; ++attempt) {
            for (size_t i = 0; i < vocab_size; ++i) {
                r[i] = rng.next_normal(has_spare, spare);
            }
            // Two-pass modified Gram-Schmidt against {u0, u1[, u2]}.
            for (int pass = 0; pass < 2; ++pass) {
                double p0 = 0.0;
                for (size_t i = 0; i < vocab_size; ++i) {
                    p0 += r[i] * u0_val;
                }
                for (size_t i = 0; i < vocab_size; ++i) {
                    r[i] -= p0 * u0_val;
                }
                const double p1 =
                    detail::dot_product(r.data(), u1.data(), vocab_size);
                for (size_t i = 0; i < vocab_size; ++i) {
                    r[i] -= p1 * u1[i];
                }
                if (have_u2) {
                    const double p2 =
                        detail::dot_product(r.data(), u2.data(), vocab_size);
                    for (size_t i = 0; i < vocab_size; ++i) {
                        r[i] -= p2 * u2[i];
                    }
                }
            }
            r_norm = detail::stable_norm2(r.data(), vocab_size);
            if (std::isfinite(r_norm) && r_norm > 1e-12) {
                break;
            }
        }
        if (!std::isfinite(r_norm) || r_norm <= 1e-12) {
            continue;
        }
        const double scale = delta_norm / r_norm;
        double r_sum = 0.0;
        for (size_t i = 0; i < vocab_size; ++i) {
            r[i] *= scale;
            r_sum += r[i];
            z_orth[i] = v1_c[i] + r[i];
        }
        const double actual_r_norm = detail::stable_norm2(r.data(), vocab_size);
        const double c_z1 =
            std::abs(detail::stable_cosine(r.data(), v1_c.data(), vocab_size));
        const double c_d =
            std::abs(detail::stable_cosine(r.data(), delta_c.data(), vocab_size));
        const double lp_orth =
            detail::log_softmax_at(z_orth.data(), vocab_size, gold_idx);
        const double g_orth = lp_orth - lp1;

        max_norm_err = std::max(max_norm_err, std::abs(actual_r_norm - delta_norm));
        max_cos_z1 = std::max(max_cos_z1, c_z1);
        max_cos_delta = std::max(max_cos_delta, c_d);
        max_mean_abs =
            std::max(max_mean_abs, std::abs(r_sum / static_cast<double>(vocab_size)));

        sum_lp_orth += lp_orth;
        gain_stats.push(g_orth);
        orth_gains.push_back(g_orth);
    }

    if (orth_gains.empty()) {
        res.orth_valid = false;
        res.beats_both_controls = false;
        return res;
    }

    const size_t completed = orth_gains.size();
    res.orth_valid = true;
    res.mean_lp_orth_ctrl = sum_lp_orth / static_cast<double>(completed);
    res.mean_gain_orth_ctrl = gain_stats.mean;
    res.std_gain_orth_ctrl =
        (completed > 1)
            ? std::sqrt(std::max(0.0, gain_stats.m2) /
                        static_cast<double>(completed - 1))
            : 0.0;
    res.p95_gain_orth_ctrl = detail::percentile_linear(orth_gains, 0.95);
    res.net_gain_vs_orth = res.gain_pass2 - res.mean_gain_orth_ctrl;
    res.net_gain_vs_orth_p95 = res.gain_pass2 - res.p95_gain_orth_ctrl;
    res.max_orth_cos_z1 = max_cos_z1;
    res.max_orth_cos_delta = max_cos_delta;
    res.max_orth_mean_abs = max_mean_abs;
    res.max_orth_norm_err = max_norm_err;
    // Because log-sum-exp is convex, E[gain_orth] <= 0 is easy to beat; require
    // non-collinear centered logits and beating BOTH centered temperature scaling
    // AND the 95th percentile of centered orthogonal perturbations beyond
    // precision/scale-aware epsilon.
    res.beats_both_controls =
        !pure_temp_scaling &&
        (res.net_gain_vs_temp > eff_eps) &&
        (res.net_gain_vs_orth_p95 > eff_eps);
    return res;
}

template <typename T>
struct GhostControlSample {
    const T* z1 = nullptr;
    const T* z2 = nullptr;
    size_t vocab_size = 0;
    size_t gold_idx = 0;
};

struct GhostControlBatchSummary {
    size_t count = 0;
    size_t orth_count = 0;
    bool beats_both_controls = false;
    double mean_norm_ratio = std::numeric_limits<double>::quiet_NaN();
    double mean_gain_pass2 = std::numeric_limits<double>::quiet_NaN();
    double mean_gain_temp_ctrl = std::numeric_limits<double>::quiet_NaN();
    double mean_gain_orth_ctrl = std::numeric_limits<double>::quiet_NaN();
    double mean_p95_gain_orth_ctrl = std::numeric_limits<double>::quiet_NaN();
    double mean_net_gain_vs_temp = std::numeric_limits<double>::quiet_NaN();
    double se_net_gain_vs_temp = std::numeric_limits<double>::quiet_NaN();
    double lcb_net_gain_vs_temp = std::numeric_limits<double>::quiet_NaN();
    double mean_net_gain_vs_orth = std::numeric_limits<double>::quiet_NaN();
    double se_net_gain_vs_orth = std::numeric_limits<double>::quiet_NaN();
    double lcb_net_gain_vs_orth = std::numeric_limits<double>::quiet_NaN();
    double mean_net_gain_vs_orth_p95 = std::numeric_limits<double>::quiet_NaN();
    double se_net_gain_vs_orth_p95 = std::numeric_limits<double>::quiet_NaN();
    double lcb_net_gain_vs_orth_p95 = std::numeric_limits<double>::quiet_NaN();
};

template <typename T>
inline GhostControlBatchSummary evaluate_ghost_controls_batch(
    const std::vector<GhostControlSample<T>>& samples,
    const GhostControlConfig& cfg = {}) {
    GhostControlBatchSummary sum{};
    double acc_norm_ratio = 0.0;
    double acc_g_pass2 = 0.0;
    double acc_g_temp = 0.0;
    double acc_g_orth = 0.0;
    double acc_p95_orth = 0.0;
    detail::OnlineStats diff_temp_stats;
    detail::OnlineStats diff_orth_stats;
    detail::OnlineStats diff_orth_p95_stats;
    const double collinear_tol = std::is_same_v<T, float> ? 1e-6 : 1e-12;
    double max_eff_eps = cfg.min_net_gain_eps;
    bool any_non_collinear = false;

    for (size_t i = 0; i < samples.size(); ++i) {
        GhostControlConfig scfg = cfg;
        scfg.seed = cfg.seed + 0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(i + 1);
        const GhostControlResult r = evaluate_ghost_controls(
            samples[i].z1, samples[i].z2, samples[i].vocab_size,
            samples[i].gold_idx, scfg);
        if (!r.valid) {
            continue;
        }
        double sample_max_abs = 0.0;
        for (size_t j = 0; j < samples[i].vocab_size; ++j) {
            sample_max_abs = std::max(
                sample_max_abs,
                std::max(std::abs(static_cast<double>(samples[i].z1[j])),
                         std::abs(static_cast<double>(samples[i].z2[j]))));
        }
        const double sample_ulp_tol =
            (std::is_same_v<T, float> ? 1e-4 : 1e-11) *
            std::max(1.0, sample_max_abs);
        max_eff_eps = std::max(max_eff_eps, sample_ulp_tol);
        if (r.cos_z < 1.0 - collinear_tol) {
            any_non_collinear = true;
        }
        ++sum.count;
        acc_norm_ratio += r.norm_ratio;
        acc_g_pass2 += r.gain_pass2;
        acc_g_temp += r.gain_temp_ctrl;
        diff_temp_stats.push(r.net_gain_vs_temp);
        if (r.orth_valid) {
            ++sum.orth_count;
            acc_g_orth += r.mean_gain_orth_ctrl;
            acc_p95_orth += r.p95_gain_orth_ctrl;
            diff_orth_stats.push(r.net_gain_vs_orth);
            diff_orth_p95_stats.push(r.net_gain_vs_orth_p95);
        }
    }

    if (sum.count > 0) {
        const double inv = 1.0 / static_cast<double>(sum.count);
        sum.mean_norm_ratio = acc_norm_ratio * inv;
        sum.mean_gain_pass2 = acc_g_pass2 * inv;
        sum.mean_gain_temp_ctrl = acc_g_temp * inv;
        sum.mean_net_gain_vs_temp = diff_temp_stats.mean;
        sum.se_net_gain_vs_temp = diff_temp_stats.se();
        sum.lcb_net_gain_vs_temp = diff_temp_stats.lcb95();
    }
    if (sum.orth_count > 0) {
        const double inv = 1.0 / static_cast<double>(sum.orth_count);
        sum.mean_gain_orth_ctrl = acc_g_orth * inv;
        sum.mean_p95_gain_orth_ctrl = acc_p95_orth * inv;
        sum.mean_net_gain_vs_orth = diff_orth_stats.mean;
        sum.se_net_gain_vs_orth = diff_orth_stats.se();
        sum.lcb_net_gain_vs_orth = diff_orth_stats.lcb95();
        sum.mean_net_gain_vs_orth_p95 = diff_orth_p95_stats.mean;
        sum.se_net_gain_vs_orth_p95 = diff_orth_p95_stats.se();
        sum.lcb_net_gain_vs_orth_p95 = diff_orth_p95_stats.lcb95();
    }
    if (sum.count >= 2 && sum.orth_count >= 2) {
        sum.beats_both_controls =
            any_non_collinear &&
            (sum.lcb_net_gain_vs_temp > max_eff_eps) &&
            (sum.lcb_net_gain_vs_orth > max_eff_eps) &&
            (sum.lcb_net_gain_vs_orth_p95 > max_eff_eps);
    }
    return sum;
}

}  // namespace ghost_looper
}  // namespace nemochonk
}  // namespace hf
