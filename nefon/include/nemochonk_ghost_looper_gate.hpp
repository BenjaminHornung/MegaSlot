#pragma once

// ============================================================================
// W4-B3 / W4C-3: Ghost Looper (GESR) Hybrid Safety Gate
//        + n+1 Wave Frontier Verification Controller
//        + Scientific Control-Check Harness
//        + Fixed-Share(1/T) Adaptive Mixture (Opus Paket #3 §5.4)
//        + Ville E-Value Anytime-Valid Loop Gate (Opus Packet #7)
//        + 5.7% 4-Block Compound Per-Site Delta Clamp (Opus Packet #7)
//        + L=32 Zero-Heap Speculative Gate-Buffer-Rollback (Opus Packet #7)
//        + Session-Level-Only Ville E-Value over EXTERNAL observations
//          (Opus Packet #8: KILL decode-time streaming E-value on
//          self-generated tokens — zero power since E[log lr] = -KL <= 0)
//        + Running-Product-Clamp M_cur <= 1.25 over looped blocks
//          {17, 22, 27, 32}, non-hard blocks capped at 3% (Opus Packet #8:
//          equal-share reservation prevents block-32 starvation)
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
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

namespace hf {
namespace nemochonk {
namespace ghost_looper {

namespace detail {

// Forward declaration needed by GhostGenerateGate FixedShareMixture overloads.
}  // namespace detail

class FixedShareMixture;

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

    // Overload accepting FixedShareMixture (by const ref to avoid nullptr
    // overload ambiguity with BayesGammaMixture*).
    Stage1Decision evaluate_stage1(
        double margin_1, double entropy_1,
        const FixedShareMixture& mixture) const noexcept;

    template <typename T>
    Stage1Decision evaluate_stage1_logits(
        const T* z1, size_t vocab_size,
        const FixedShareMixture& mixture) const;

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

// ============================================================================
// 5. Fixed-Share(1/T) Adaptive Mixture (Opus Paket #3 §5.4)
//
// Herbster & Warmuth (1998) Fixed-Share switching prior in exact log-space:
//   Step 1 (Bayes loss update):
//     log w_k_post = log w_k + log p_k(y_t) - logsumexp_j(log w_j + log p_j(y_t))
//   Step 2 (Fixed-Share mixing with rate alpha_share = 1/T):
//     w_k' = (1 - alpha) * w_k_post + (alpha / (K - 1)) * (1 - w_k_post)
//
// Evaluated with zero catastrophic cancellation via:
//   log(1 - w_k_post) = logsumexp_{j != k}(log w_j_post)
//   log w_k' = logaddexp(log1p(-alpha) + log w_k_post,
//                        log(alpha / (K - 1)) + logsumexp_{j != k}(log w_j_post))
//
// Guarantees 1-switch regret <= ln K + ln(K - 1) + ln T + (T - 2)/(T - 1)
//                             < 2 ln K + ln T + 1
// (e.g. ~12.3 nats vs 1,942 nats for static Bayes on a 20,000-step shift).
// Zero-heap, trivially copyable, zero-padding layout for bit-exact rollback.
// ============================================================================
inline constexpr size_t kMaxFixedShareExperts = 64;
inline constexpr uint64_t kDefaultFixedShareHorizon = 20000;
inline constexpr double kDefaultFixedShareAlpha =
    1.0 / static_cast<double>(kDefaultFixedShareHorizon);

namespace detail {

inline double logaddexp(double a, double b) noexcept {
    if (std::isnan(a) || std::isnan(b)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (a == -std::numeric_limits<double>::infinity()) {
        return b;
    }
    if (b == -std::numeric_limits<double>::infinity()) {
        return a;
    }
    if (a < b) {
        std::swap(a, b);
    }
    if (!std::isfinite(a)) {
        return a;
    }
    return a + std::log1p(std::exp(b - a));
}

inline double logsumexp_slice(const double* xs, size_t n) noexcept {
    if (xs == nullptr || n == 0) {
        return -std::numeric_limits<double>::infinity();
    }
    double max_val = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < n; ++i) {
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
    for (size_t i = 0; i < n; ++i) {
        if (std::isfinite(xs[i])) {
            sum += std::exp(xs[i] - max_val);
        }
    }
    return max_val + std::log(sum);
}

inline double logsumexp_except(const double* xs, size_t n,
                               size_t skip_idx) noexcept {
    double max_val = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < n; ++i) {
        if (i == skip_idx) {
            continue;
        }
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
    for (size_t i = 0; i < n; ++i) {
        if (i != skip_idx && std::isfinite(xs[i])) {
            sum += std::exp(xs[i] - max_val);
        }
    }
    return max_val + std::log(sum);
}

inline double sanitize_alpha_share(double alpha) noexcept {
    if (!std::isfinite(alpha)) {
        return 0.0;
    }
    return std::clamp(alpha, 0.0, 1.0);
}

inline uint32_t sanitize_num_experts(size_t k) noexcept {
    if (k < 2) {
        return 2;
    }
    if (k > kMaxFixedShareExperts) {
        return static_cast<uint32_t>(kMaxFixedShareExperts);
    }
    return static_cast<uint32_t>(k);
}

}  // namespace detail

class FixedShareMixture {
public:
    explicit FixedShareMixture(
        size_t num_experts = kNumGammas,
        double alpha_share = kDefaultFixedShareAlpha) noexcept {
        reset(num_experts, alpha_share);
    }

    FixedShareMixture(const FixedShareMixture&) noexcept = default;
    FixedShareMixture& operator=(const FixedShareMixture&) noexcept = default;
    FixedShareMixture(FixedShareMixture&&) noexcept = default;
    FixedShareMixture& operator=(FixedShareMixture&&) noexcept = default;
    ~FixedShareMixture() noexcept = default;

    static FixedShareMixture from_horizon(
        uint64_t horizon_T, size_t num_experts = kNumGammas) noexcept {
        return FixedShareMixture(num_experts,
                                 default_alpha_for_horizon(horizon_T));
    }

    static double default_alpha_for_horizon(uint64_t horizon_T) noexcept {
        if (horizon_T < 2) {
            return 0.0;
        }
        return 1.0 / static_cast<double>(horizon_T);
    }

    // Upper bound on 1-switch regret for Fixed-Share(1/T): 2 ln K + ln T + 1.
    static double one_switch_regret_bound(size_t num_experts,
                                          uint64_t horizon_T) noexcept {
        if (num_experts < 2 || horizon_T == 0) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return 2.0 * std::log(static_cast<double>(num_experts)) +
               std::log(static_cast<double>(horizon_T)) + 1.0;
    }

    // Exact Herbster-Warmuth m-switch regret bound for arbitrary alpha in (0, 1).
    static double exact_m_switch_regret_bound(size_t num_experts,
                                              uint64_t horizon_T,
                                              uint64_t num_switches,
                                              double alpha) noexcept {
        if (num_experts < 2 || horizon_T == 0 || num_switches >= horizon_T) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        if (!std::isfinite(alpha) || alpha < 0.0 || alpha > 1.0) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        const double ln_k = std::log(static_cast<double>(num_experts));
        if (num_switches == 0) {
            if (alpha == 1.0) {
                return (horizon_T <= 1)
                           ? ln_k
                           : std::numeric_limits<double>::infinity();
            }
            return ln_k -
                   static_cast<double>(horizon_T - 1) * std::log1p(-alpha);
        }
        if (alpha <= 0.0 || alpha >= 1.0) {
            return std::numeric_limits<double>::infinity();
        }
        const double ln_km1 = std::log(static_cast<double>(num_experts - 1));
        const double stays =
            static_cast<double>(horizon_T - 1 - num_switches);
        return ln_k +
               static_cast<double>(num_switches) * (ln_km1 - std::log(alpha)) -
               stays * std::log1p(-alpha);
    }

    void reset() noexcept { reset(num_experts_, alpha_share_); }

    void reset(size_t num_experts, double alpha_share) noexcept {
        const uint32_t k = detail::sanitize_num_experts(num_experts);
        const double a = detail::sanitize_alpha_share(alpha_share);
        log_w_.fill(-std::numeric_limits<double>::infinity());
        expert_nll_.fill(0.0);
        const double log_prior = -std::log(static_cast<double>(k));
        for (uint32_t i = 0; i < k; ++i) {
            log_w_[i] = log_prior;
        }
        alpha_share_ = a;
        mix_nll_ = 0.0;
        tokens_seen_ = 0;
        num_experts_ = k;
        flags_ = 0;
    }

    void set_alpha_share(double alpha_share) noexcept {
        alpha_share_ = detail::sanitize_alpha_share(alpha_share);
    }

    double alpha_share() const noexcept { return alpha_share_; }
    size_t num_experts() const noexcept { return num_experts_; }
    uint64_t tokens_seen() const noexcept { return tokens_seen_; }

    void freeze_for_generation() noexcept { flags_ |= kFlagFrozen; }
    void unfreeze() noexcept { flags_ &= ~kFlagFrozen; }
    bool is_frozen() const noexcept { return (flags_ & kFlagFrozen) != 0; }

    // Exact log-space Fixed-Share update from raw pointer (float or double).
    // Returns false without mutating state if frozen or if inputs are invalid
    // (null, mismatched length, NaN, +inf, or zero total mixture probability).
    template <typename T>
    bool update(const T* log_p_target, size_t n) noexcept {
        static_assert(std::is_floating_point_v<T>);
        if (is_frozen() || log_p_target == nullptr || n != num_experts_) {
            return false;
        }
        const size_t k = num_experts_;
        std::array<double, kMaxFixedShareExperts> lp{};
        std::array<double, kMaxFixedShareExperts> log_unnorm{};
        bool any_finite_lp = false;
        for (size_t i = 0; i < k; ++i) {
            const double v = static_cast<double>(log_p_target[i]);
            if (std::isnan(v) || (std::isinf(v) && v > 0.0)) {
                return false;
            }
            lp[i] = v;
            if (std::isfinite(v)) {
                any_finite_lp = true;
            }
            if (std::isfinite(log_w_[i]) && std::isfinite(v)) {
                log_unnorm[i] = log_w_[i] + v;
            } else {
                log_unnorm[i] = -std::numeric_limits<double>::infinity();
            }
        }
        if (!any_finite_lp) {
            return false;
        }
        const double log_p_mix = detail::logsumexp_slice(log_unnorm.data(), k);
        if (!std::isfinite(log_p_mix)) {
            return false;
        }

        // Step 1: Exact Bayes posterior in log-space.
        std::array<double, kMaxFixedShareExperts> log_w_post{};
        for (size_t i = 0; i < k; ++i) {
            if (std::isfinite(log_unnorm[i])) {
                log_w_post[i] = log_unnorm[i] - log_p_mix;
            } else {
                log_w_post[i] = -std::numeric_limits<double>::infinity();
            }
        }

        // Step 2: Exact Fixed-Share mixing in log-space:
        //   w_i' = (1 - alpha) * w_i_post + (alpha / (K - 1)) * sum_{j != i} w_j_post
        std::array<double, kMaxFixedShareExperts> log_w_next{};
        const double alpha = alpha_share_;
        if (alpha <= 0.0) {
            for (size_t i = 0; i < k; ++i) {
                log_w_next[i] = log_w_post[i];
            }
        } else {
            const double log_stay =
                (alpha < 1.0) ? std::log1p(-alpha)
                              : -std::numeric_limits<double>::infinity();
            const double log_switch =
                std::log(alpha / static_cast<double>(k - 1));
            for (size_t i = 0; i < k; ++i) {
                const double term_stay =
                    (std::isfinite(log_stay) && std::isfinite(log_w_post[i]))
                        ? (log_stay + log_w_post[i])
                        : -std::numeric_limits<double>::infinity();
                const double log_other =
                    detail::logsumexp_except(log_w_post.data(), k, i);
                const double term_switch =
                    std::isfinite(log_other)
                        ? (log_switch + log_other)
                        : -std::numeric_limits<double>::infinity();
                log_w_next[i] = detail::logaddexp(term_stay, term_switch);
            }
            // Eliminate sub-ULP normalization drift across long horizons.
            const double norm_lse =
                detail::logsumexp_slice(log_w_next.data(), k);
            if (!std::isfinite(norm_lse)) {
                return false;
            }
            for (size_t i = 0; i < k; ++i) {
                if (std::isfinite(log_w_next[i])) {
                    log_w_next[i] -= norm_lse;
                }
            }
        }

        // Commit state atomically.
        for (size_t i = 0; i < k; ++i) {
            log_w_[i] = log_w_next[i];
            if (std::isfinite(lp[i])) {
                expert_nll_[i] -= lp[i];
            } else {
                expert_nll_[i] = std::numeric_limits<double>::infinity();
            }
        }
        mix_nll_ -= log_p_mix;
        ++tokens_seen_;
        return true;
    }

    template <typename T, size_t N>
    bool update(const std::array<T, N>& log_p_target) noexcept {
        return update(log_p_target.data(), N);
    }

    template <typename T>
    bool update(const std::vector<T>& log_p_target) noexcept {
        return update(log_p_target.data(), log_p_target.size());
    }

    // Convenience update directly from Pass-1/Pass-2 logits when K == kNumGammas.
    template <typename T>
    bool update_from_logits(const T* z1, const T* z2, size_t vocab_size,
                            size_t target_idx) {
        static_assert(std::is_floating_point_v<T>);
        if (is_frozen() || num_experts_ != kNumGammas || z1 == nullptr ||
            z2 == nullptr || vocab_size == 0 || target_idx >= vocab_size) {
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
            log_p[k] =
                detail::log_softmax_at(z_mix.data(), vocab_size, target_idx);
            if (!std::isfinite(log_p[k])) {
                return false;
            }
        }
        return update(log_p);
    }

    double log_weight(size_t idx) const noexcept {
        if (idx >= num_experts_) {
            return -std::numeric_limits<double>::infinity();
        }
        return log_w_[idx];
    }

    double weight(size_t idx) const noexcept {
        const double lw = log_weight(idx);
        return std::isfinite(lw) ? std::exp(lw) : 0.0;
    }

    std::vector<double> log_weights_vec() const {
        return std::vector<double>(log_w_.begin(),
                                   log_w_.begin() + num_experts_);
    }

    std::vector<double> weights_vec() const {
        std::vector<double> w(num_experts_, 0.0);
        for (size_t i = 0; i < num_experts_; ++i) {
            w[i] = weight(i);
        }
        return w;
    }

    // Fixed 6-expert convenience view (matches BayesGammaMixture API).
    std::array<double, kNumGammas> weights() const noexcept {
        std::array<double, kNumGammas> w{};
        for (size_t i = 0; i < kNumGammas; ++i) {
            w[i] = weight(i);
        }
        return w;
    }

    // Ties break conservatively toward smaller index (k = 0 first).
    size_t best_index() const noexcept {
        size_t best_k = 0;
        double best_lw = log_w_[0];
        for (size_t i = 1; i < num_experts_; ++i) {
            if (log_w_[i] > best_lw) {
                best_lw = log_w_[i];
                best_k = i;
            }
        }
        return best_k;
    }

    double best_gamma() const noexcept {
        const size_t idx = best_index();
        return (idx < kNumGammas) ? kGammaGrid[idx] : 0.0;
    }

    double expected_gamma() const noexcept {
        const size_t lim = std::min(static_cast<size_t>(num_experts_), kNumGammas);
        double eg = 0.0;
        for (size_t i = 0; i < lim; ++i) {
            eg += weight(i) * kGammaGrid[i];
        }
        return eg;
    }

    bool is_collapsed_to_zero(double min_zero_weight = 0.5) const noexcept {
        if (tokens_seen_ == 0 || best_index() != 0) {
            return false;
        }
        return weight(0) >= min_zero_weight;
    }

    double mix_nll() const noexcept { return mix_nll_; }

    double expert_nll(size_t idx) const noexcept {
        if (idx >= num_experts_) {
            return std::numeric_limits<double>::infinity();
        }
        return expert_nll_[idx];
    }

    double best_expert_nll() const noexcept {
        double best = expert_nll_[0];
        for (size_t i = 1; i < num_experts_; ++i) {
            if (expert_nll_[i] < best) {
                best = expert_nll_[i];
            }
        }
        return best;
    }

    double regret() const noexcept { return mix_nll_ - best_expert_nll(); }

    bool operator==(const FixedShareMixture& other) const noexcept {
        return log_w_ == other.log_w_ &&
               expert_nll_ == other.expert_nll_ &&
               alpha_share_ == other.alpha_share_ &&
               mix_nll_ == other.mix_nll_ &&
               tokens_seen_ == other.tokens_seen_ &&
               num_experts_ == other.num_experts_ &&
               flags_ == other.flags_;
    }

    bool operator!=(const FixedShareMixture& other) const noexcept {
        return !(*this == other);
    }

private:
    static constexpr uint32_t kFlagFrozen = 1u;

    std::array<double, kMaxFixedShareExperts> log_w_{};
    std::array<double, kMaxFixedShareExperts> expert_nll_{};
    double alpha_share_ = kDefaultFixedShareAlpha;
    double mix_nll_ = 0.0;
    uint64_t tokens_seen_ = 0;
    uint32_t num_experts_ = static_cast<uint32_t>(kNumGammas);
    uint32_t flags_ = 0;
};

static_assert(std::is_trivially_copyable_v<FixedShareMixture>);
static_assert(sizeof(FixedShareMixture) ==
              sizeof(double) * (2 * kMaxFixedShareExperts + 2) +
                  sizeof(uint64_t) + 2 * sizeof(uint32_t));

inline Stage1Decision GhostGenerateGate::evaluate_stage1(
    double margin_1, double entropy_1,
    const FixedShareMixture& mixture) const noexcept {
    Stage1Decision out{};
    out.margin_1 = margin_1;
    out.entropy_1 = entropy_1;

    if (std::isnan(margin_1) || std::isnan(entropy_1) ||
        !std::isfinite(entropy_1) || (margin_1 < 0.0 && !std::isinf(margin_1))) {
        out.status = Stage1Status::SkipInvalidInput;
        out.run_pass2 = false;
        return out;
    }
    if (mixture.is_collapsed_to_zero(cfg_.bayes_zero_weight_thresh)) {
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
inline Stage1Decision GhostGenerateGate::evaluate_stage1_logits(
    const T* z1, size_t vocab_size,
    const FixedShareMixture& mixture) const {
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

// ============================================================================
// 6. Ville E-Value Anytime-Valid Loop Gate (Opus Packet #7; session-level
//    contract tightened by Opus Packet #8)
//
// Maintains nonnegative test supermartingale E_t = clamp(E_{t-1} * lr_t)
// with E_0 = 1.0. For any valid e-variable sequence satisfying E[lr_t | H0] <= 1:
//   P(exists t >= 1 : E_t >= threshold | H0) <= 1 / threshold
// Default threshold = 20.0 => <= 5% anytime-valid false-trigger guarantee
// (vs 42.5% false triggers for naive MAP gating).
//
// SESSION-LEVEL CONTRACT (Opus Packet #8): this is a session-level E-value
// gate over EXTERNAL observations only (user text + tool outputs). On
// self-generated decode tokens E[log(p_g / p_0)] = -KL <= 0, so a decode-time
// streaming E-value has zero power by construction.
// KILL: decode-time streaming E-value on self-generated tokens (Opus Packet #8).
// Feed external observations via observe_external() / observe_user_text() /
// observe_tool_output(); observe_decode_self_generated() is a strict counted
// no-op. Empirical session-level power: 87% Turn 1, 100% Turn 3, 3.7% FPR.
// Opus Window #1 P2 (C2): update()/update_log_lr() are PRIVATE —
// observe_external() (with an explicit VilleObservationSource) is the only
// public route that can move E_t, so no caller can bypass the source check.
//
// Input safety: any non-finite (NaN / +-inf) or negative lr_t is clamped to
// 1.0 (exact safe no-op) and counted in invalid_lr_count().
// Zero-heap, trivially copyable, zero-padding layout for bit-exact rollback.
// ============================================================================
inline constexpr double kDefaultVilleThreshold = 20.0;
inline constexpr double kDefaultVilleMinE = 0.0;
inline constexpr double kDefaultVilleMaxE = 1e12;

// Observation source for the session-level Ville E-value gate (Opus Packet #8).
// Only EXTERNAL observations (user text / tool outputs) may update E_t;
// decode-time self-generated tokens carry zero power (E[log lr] = -KL <= 0)
// and are rejected. Any unknown source value is also rejected (never updates E).
enum class VilleObservationSource : uint8_t {
    kUserText = 0,
    kToolOutput = 1,
    kDecodeSelfGenerated = 2,
};

struct VilleGateDecision {
    bool triggered = false;        // true iff E_t >= threshold
    bool ever_triggered = false;   // true iff exists s <= t : E_s >= threshold
    bool newly_triggered = false;  // true iff crossed threshold on this step
    bool lr_sanitized = false;     // true iff non-finite or negative lr_t -> 1.0
    double lr_applied = 1.0;       // effective likelihood ratio applied
    double e_value = 1.0;          // updated E_t
    double log_e_value = 0.0;      // log(E_t)
    double alpha_bound = 0.05;     // Ville Type-I bound 1 / threshold
    uint64_t step = 0;             // step count after update
};

class VilleEValueGate {
public:
    explicit VilleEValueGate(double threshold = kDefaultVilleThreshold,
                             double max_e_value = kDefaultVilleMaxE,
                             double min_e_value = kDefaultVilleMinE) noexcept {
        configure(threshold, max_e_value, min_e_value);
        reset();
    }

    VilleEValueGate(const VilleEValueGate&) noexcept = default;
    VilleEValueGate& operator=(const VilleEValueGate&) noexcept = default;
    VilleEValueGate(VilleEValueGate&&) noexcept = default;
    VilleEValueGate& operator=(VilleEValueGate&&) noexcept = default;
    ~VilleEValueGate() noexcept = default;

    // Exact Gaussian likelihood ratio exp((mu1*x - 0.5*mu1^2) / sigma^2),
    // which satisfies E[lr | X ~ N(0, sigma^2)] == 1 identically.
    static double gaussian_mean_lr(double x, double mu1,
                                   double sigma = 1.0) noexcept {
        if (!std::isfinite(x) || !std::isfinite(mu1) || !std::isfinite(sigma) ||
            sigma <= 0.0) {
            return 1.0;
        }
        const double inv_var = 1.0 / (sigma * sigma);
        const double log_lr = (mu1 * x - 0.5 * mu1 * mu1) * inv_var;
        if (!std::isfinite(log_lr)) {
            return 1.0;
        }
        if (log_lr > 700.0) {
            return std::exp(700.0);
        }
        if (log_lr < -745.0) {
            return 0.0;
        }
        return std::exp(log_lr);
    }

    // Convert log-likelihood ratio log(p_H1 / p_H0) safely into lr_t >= 0.
    // NaN or +inf returns 1.0 (safe no-op); -inf returns 0.0.
    static double safe_lr_from_log_lr(double log_lr) noexcept {
        if (std::isnan(log_lr) || (std::isinf(log_lr) && log_lr > 0.0)) {
            return 1.0;
        }
        if (std::isinf(log_lr) && log_lr < 0.0) {
            return 0.0;
        }
        if (log_lr > 700.0) {
            return std::exp(700.0);
        }
        if (log_lr < -745.0) {
            return 0.0;
        }
        const double lr = std::exp(log_lr);
        return (std::isfinite(lr) && lr >= 0.0) ? lr : 1.0;
    }

    static double alpha_bound_for_threshold(double threshold) noexcept {
        if (!std::isfinite(threshold) || threshold <= 1.0) {
            return 1.0;
        }
        return 1.0 / threshold;
    }

    void configure(double threshold,
                   double max_e_value = kDefaultVilleMaxE,
                   double min_e_value = kDefaultVilleMinE) noexcept {
        threshold_ = (std::isfinite(threshold) && threshold > 1.0)
                         ? threshold
                         : kDefaultVilleThreshold;
        max_e_value_ = (std::isfinite(max_e_value) && max_e_value >= threshold_)
                           ? max_e_value
                           : std::max(kDefaultVilleMaxE, threshold_);
        min_e_value_ = (std::isfinite(min_e_value) && min_e_value >= 0.0 &&
                        min_e_value <= 1.0)
                           ? min_e_value
                           : kDefaultVilleMinE;
    }

    void reset() noexcept {
        e_value_ = 1.0;
        log_e_value_ = 0.0;
        steps_ = 0;
        trigger_count_ = 0;
        invalid_lr_count_ = 0;
        rejected_self_generated_updates_ = 0;
        flags_ = 0;
    }

    // Start a fresh e-process epoch at a regime boundary while keeping
    // cumulative counters (steps_, trigger_count_, invalid_lr_count_,
    // rejected_self_generated_updates_).
    //
    // TYPE-I BUDGET NOTE (Opus Window #1 P2, C1): reset_epoch() starts a NEW
    // epoch and therefore spends a FRESH 5% Type-I budget per epoch — the
    // anytime-valid bound P(ever trigger | H0) <= 1/threshold holds PER EPOCH,
    // not across the whole session. Over N epochs the session-level false-
    // trigger rate can grow up to 1 - (1 - 1/threshold)^N. Callers that need
    // a single session-level bound must not reset epochs (use
    // decay_on_regime_boundary() tempering instead, which never raises E and
    // preserves the supermartingale property across boundaries), or must
    // Bonferroni-split alpha across epochs themselves.
    void reset_epoch() noexcept {
        e_value_ = 1.0;
        log_e_value_ = 0.0;
        flags_ = 0;
    }

    // Regime-boundary power tempering: E <- min(E, E^lambda) for lambda in
    // [0, 1].
    //
    // Opus Window #1 P2 (C1): plain E <- E^lambda tempering RAISES E whenever
    // E < 1 (e.g. E = 0.01, lambda = 0.5 -> 0.1; E = 0 -> exp(lambda*log_e) > 0
    // in log space), so across regime boundaries the process is no longer a
    // supermartingale — simulated H0 false-trigger rates of 10.3% / 25.8% vs
    // the 5% bound for 50x5 / 200x2 epoch cycles. The fix tempers with
    // min(E, E^lambda): in log space
    //     log(E_new) = min(log E, lambda * log E) <= log E,
    // so decay can only ever LOWER E (never raise it, not even by 1 ULP of
    // exp/log roundtrip). min(E, E^lambda) <= E pointwise, hence the stitched
    // process remains a nonnegative supermartingale under H0 and Ville's
    // bound P(sup_t E_t >= threshold) <= 1/threshold holds across boundaries.
    // For E >= 1 this is identical to the old E^lambda tempering; for E < 1
    // (including the absorbing E == 0 state) it is an exact no-op.
    //
    // lambda == 0.0 performs an exact epoch reset to E = 1.0 (reset_epoch() —
    // see the fresh-per-epoch Type-I budget note there).
    // lambda == 1.0 is an exact no-op.
    void decay_on_regime_boundary(double exponent_lambda = 0.5) noexcept {
        const double lam = std::isfinite(exponent_lambda)
                               ? std::clamp(exponent_lambda, 0.0, 1.0)
                               : 0.0;
        if (lam == 0.0) {
            reset_epoch();
            return;
        }
        if (lam == 1.0) {
            return;
        }
        if (!std::isfinite(log_e_value_)) {
            // Absorbing zero state (E == 0, log E == -inf): 0^lam == 0 and
            // min(0, 0) == 0, so decay is an exact no-op here and can never
            // raise E out of the zero state.
            e_value_ = std::min(e_value_, max_e_value_);
            log_e_value_ = (e_value_ > 0.0)
                               ? std::log(e_value_)
                               : -std::numeric_limits<double>::infinity();
        } else {
            const double old_e = e_value_;
            const double old_log = log_e_value_;
            // Log-space min: log(E_new) = min(log E, lam * log E) <= log E.
            const double next_log = std::min(old_log, lam * old_log);
            const double raw_e =
                (next_log > -745.0) ? std::exp(next_log) : 0.0;
            double new_e = std::clamp(raw_e, min_e_value_, max_e_value_);
            if (new_e > old_e) {
                new_e = old_e;  // hard guarantee: decay never raises E
            }
            double new_log = next_log;
            if (new_e == max_e_value_) {
                new_log = std::log(max_e_value_);
            } else if (min_e_value_ > 0.0 && new_e == min_e_value_ &&
                       next_log > std::log(min_e_value_)) {
                new_log = std::log(min_e_value_);
            }
            if (new_log > old_log) {
                new_log = old_log;  // never raise log E either
            }
            e_value_ = new_e;
            log_e_value_ = new_log;
        }
        if (e_value_ >= threshold_) {
            flags_ |= kFlagTriggered;
        } else {
            flags_ &= ~kFlagTriggered;
        }
    }

    // Multiplicative regime-boundary dampening: E <- factor * E for factor in
    // (0, 1]. Preserves E_H0[factor * E] <= factor <= 1.
    void scale_on_regime_boundary(double factor) noexcept {
        if (!std::isfinite(factor) || factor <= 0.0) {
            reset_epoch();
            return;
        }
        const double f = std::clamp(factor, 0.0, 1.0);
        const double next_e =
            std::clamp(e_value_ * f, min_e_value_, max_e_value_);
        e_value_ = next_e;
        log_e_value_ = (next_e > 0.0)
                           ? std::log(next_e)
                           : -std::numeric_limits<double>::infinity();
        if (e_value_ >= threshold_) {
            flags_ |= kFlagTriggered;
        } else {
            flags_ &= ~kFlagTriggered;
        }
    }

private:
    // INTERNAL raw likelihood-ratio update (Opus Window #1 P2, C2): PRIVATE
    // since the source-check audit — the ONLY public update route is
    // observe_external() / observe_user_text() / observe_tool_output(), which
    // enforce the VilleObservationSource check required by the Opus Packet #8
    // session-level contract (external observations only; decode-time
    // self-generated tokens carry zero power: E[log lr] = -KL <= 0).
    // Updates with likelihood ratio lr_t (requiring E[lr_t | H0] <= 1).
    // Any non-finite (NaN, +-inf) or negative lr_t is clamped to 1.0 safe no-op!
    template <typename T>
    VilleGateDecision update(T lr_raw) noexcept {
        static_assert(std::is_floating_point_v<T>);
        const double lr_in = static_cast<double>(lr_raw);
        bool sanitized = false;
        double lr = lr_in;
        if (!std::isfinite(lr) || lr < 0.0) {
            lr = 1.0;
            sanitized = true;
            ++invalid_lr_count_;
        }

        const bool was_triggered = is_triggered();
        if (lr == 0.0) {
            e_value_ = min_e_value_;
            log_e_value_ = (e_value_ > 0.0)
                               ? std::log(e_value_)
                               : -std::numeric_limits<double>::infinity();
        } else if (!std::isfinite(log_e_value_)) {
            // True absorbing zero state (reached only via lr_t == 0.0).
            e_value_ = min_e_value_;
            log_e_value_ = (e_value_ > 0.0)
                               ? std::log(e_value_)
                               : -std::numeric_limits<double>::infinity();
        } else {
            // Hybrid exact-normal / log-underflow-safe product:
            // Avoids 1-ULP log/exp drift in the normal range while preventing
            // subnormal underflow from trapping E_t permanently at 0.0.
            const double log_max = std::log(max_e_value_);
            const double next_log = log_e_value_ + std::log(lr);
            if (next_log >= log_max) {
                e_value_ = max_e_value_;
                log_e_value_ = log_max;
            } else if (min_e_value_ > 0.0 &&
                       next_log <= std::log(min_e_value_)) {
                e_value_ = min_e_value_;
                log_e_value_ = std::log(min_e_value_);
            } else if (e_value_ > 1e-290 && lr > 1e-290 &&
                       (lr <= 1.0 || e_value_ <= max_e_value_ / lr)) {
                const double prod = e_value_ * lr;
                e_value_ = std::clamp(prod, min_e_value_, max_e_value_);
                log_e_value_ = (e_value_ > 0.0) ? std::log(e_value_) : next_log;
            } else {
                log_e_value_ = next_log;
                const double raw_e =
                    (next_log > -745.0) ? std::exp(next_log) : 0.0;
                e_value_ = std::clamp(raw_e, min_e_value_, max_e_value_);
            }
        }

        ++steps_;
        const bool now_triggered = (e_value_ >= threshold_);
        if (now_triggered) {
            flags_ |= (kFlagTriggered | kFlagEverTriggered);
            ++trigger_count_;
        } else {
            flags_ &= ~kFlagTriggered;
        }

        VilleGateDecision dec{};
        dec.triggered = now_triggered;
        dec.ever_triggered = ever_triggered();
        dec.newly_triggered = now_triggered && !was_triggered;
        dec.lr_sanitized = sanitized;
        dec.lr_applied = lr;
        dec.e_value = e_value_;
        dec.log_e_value = log_e_value_;
        dec.alpha_bound = alpha_bound();
        dec.step = steps_;
        return dec;
    }

    // INTERNAL convenience log-likelihood-ratio update (NaN / +inf -> 1.0
    // safe no-op). PRIVATE (Opus Window #1 P2, C2): external callers must go
    // through observe_external() with an explicit VilleObservationSource.
    template <typename T>
    VilleGateDecision update_log_lr(T log_lr_raw) noexcept {
        static_assert(std::is_floating_point_v<T>);
        const double llr = static_cast<double>(log_lr_raw);
        if (std::isnan(llr) || (std::isinf(llr) && llr > 0.0)) {
            return update(std::numeric_limits<double>::quiet_NaN());
        }
        return update(safe_lr_from_log_lr(llr));
    }

public:
    // Session-level external-observation update (Opus Packet #8).
    // Applies update_log_lr(log_lr) ONLY for external sources (user text /
    // tool output). Decode-time self-generated tokens — and any unknown
    // source value — are a strict no-op: E_t and the step counter stay
    // unchanged, lr_applied == 1.0, lr_sanitized == false, the returned
    // triggered/ever_triggered flags reflect the unchanged state, and the
    // rejection is counted in rejected_self_generated_updates().
    VilleGateDecision observe_external(double log_lr,
                                       VilleObservationSource source) noexcept {
        if (source == VilleObservationSource::kUserText ||
            source == VilleObservationSource::kToolOutput) {
            return update_log_lr(log_lr);
        }
        ++rejected_self_generated_updates_;
        VilleGateDecision dec{};
        dec.triggered = is_triggered();
        dec.ever_triggered = ever_triggered();
        dec.newly_triggered = false;
        dec.lr_sanitized = false;
        dec.lr_applied = 1.0;
        dec.e_value = e_value_;
        dec.log_e_value = log_e_value_;
        dec.alpha_bound = alpha_bound();
        dec.step = steps_;
        return dec;
    }

    // Convenience wrappers (Opus Packet #8).
    VilleGateDecision observe_user_text(double log_lr) noexcept {
        return observe_external(log_lr, VilleObservationSource::kUserText);
    }
    VilleGateDecision observe_tool_output(double log_lr) noexcept {
        return observe_external(log_lr, VilleObservationSource::kToolOutput);
    }
    VilleGateDecision observe_decode_self_generated(double log_lr) noexcept {
        return observe_external(log_lr,
                                VilleObservationSource::kDecodeSelfGenerated);
    }

    double e_value() const noexcept { return e_value_; }
    double log_e_value() const noexcept { return log_e_value_; }
    double threshold() const noexcept { return threshold_; }
    double max_e_value() const noexcept { return max_e_value_; }
    double min_e_value() const noexcept { return min_e_value_; }
    double alpha_bound() const noexcept {
        return alpha_bound_for_threshold(threshold_);
    }
    uint64_t steps() const noexcept { return steps_; }
    uint64_t trigger_count() const noexcept { return trigger_count_; }
    uint64_t invalid_lr_count() const noexcept { return invalid_lr_count_; }
    uint64_t rejected_self_generated_updates() const noexcept {
        return rejected_self_generated_updates_;
    }
    bool is_triggered() const noexcept { return (flags_ & kFlagTriggered) != 0; }
    bool ever_triggered() const noexcept {
        return (flags_ & kFlagEverTriggered) != 0;
    }

    bool operator==(const VilleEValueGate& other) const noexcept {
        return e_value_ == other.e_value_ &&
               log_e_value_ == other.log_e_value_ &&
               threshold_ == other.threshold_ &&
               max_e_value_ == other.max_e_value_ &&
               min_e_value_ == other.min_e_value_ &&
               steps_ == other.steps_ &&
               trigger_count_ == other.trigger_count_ &&
               invalid_lr_count_ == other.invalid_lr_count_ &&
               rejected_self_generated_updates_ ==
                   other.rejected_self_generated_updates_ &&
               flags_ == other.flags_ &&
               reserved_ == other.reserved_;
    }

    bool operator!=(const VilleEValueGate& other) const noexcept {
        return !(*this == other);
    }

private:
    static constexpr uint32_t kFlagTriggered = 1u;
    static constexpr uint32_t kFlagEverTriggered = 2u;

    double e_value_ = 1.0;
    double log_e_value_ = 0.0;
    double threshold_ = kDefaultVilleThreshold;
    double max_e_value_ = kDefaultVilleMaxE;
    double min_e_value_ = kDefaultVilleMinE;
    uint64_t steps_ = 0;
    uint64_t trigger_count_ = 0;
    uint64_t invalid_lr_count_ = 0;
    uint64_t rejected_self_generated_updates_ = 0;
    uint32_t flags_ = 0;
    uint32_t reserved_ = 0;
};

static_assert(std::is_trivially_copyable_v<VilleEValueGate>);
static_assert(sizeof(VilleEValueGate) ==
              5 * sizeof(double) + 4 * sizeof(uint64_t) + 2 * sizeof(uint32_t));

// ============================================================================
// 7. Tighter Per-Site Delta Clamp across 4 Looped NoPE-DSA Blocks
//    (Opus Packet #7: [17, 22, 27, 32])
//
// Old 19.9% per-site clamp compounded to 1.199^4 = 2.067x across 4 looped
// blocks. Tightening to kSafePerSiteDeltaClamp = 0.057f bounds total 4-block
// compound gain to (1 + 0.057)^4 = 1.2482 <= 1.25.
//
// Opus Packet #8: Running-Product-Clamp over blocks 17,22,27,32 (section 7b
// below); non-hard blocks capped at 3%; equal-share reservation prevents
// block-32 starvation when earlier blocks saturate.
// ============================================================================
inline constexpr float kSafePerSiteDeltaClamp = 0.057f;
inline constexpr uint32_t kDefaultLoopedDsaBlocks = 4;
inline constexpr std::array<uint32_t, kDefaultLoopedDsaBlocks>
    kLoopedNoPeDsaLayers = {17, 22, 27, 32};
inline constexpr float kDefaultMaxTotalCompoundGain = 1.25f;

inline constexpr double max_4block_compound_gain(
    double per_site_delta = static_cast<double>(kSafePerSiteDeltaClamp)) noexcept {
    const double g = 1.0 + per_site_delta;
    const double g2 = g * g;
    return g2 * g2;
}

inline double compound_gain_for_blocks(
    double per_site_delta, uint32_t n_blocks = kDefaultLoopedDsaBlocks) noexcept {
    if (!std::isfinite(per_site_delta) || per_site_delta < -1.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (n_blocks == 0) {
        return 1.0;
    }
    return std::pow(1.0 + per_site_delta, static_cast<double>(n_blocks));
}

// Exact per-site delta ceiling: (max_total_gain)^(1 / n_blocks) - 1.
inline double per_site_delta_limit(
    uint32_t n_blocks = kDefaultLoopedDsaBlocks,
    double max_total_gain =
        static_cast<double>(kDefaultMaxTotalCompoundGain)) noexcept {
    if (n_blocks == 0 || !std::isfinite(max_total_gain) ||
        max_total_gain <= 1.0) {
        return 0.0;
    }
    const double lim =
        std::expm1(std::log(max_total_gain) / static_cast<double>(n_blocks));
    return (std::isfinite(lim) && lim > 0.0) ? lim : 0.0;
}

// Symmetrically clamp a per-site delta scalar to [-lim, +lim] where
// lim = (max_total_gain)^(1/n_blocks) - 1, ensuring (1 + |clamped|)^n_blocks
// <= max_total_gain even after float rounding. Non-finite inputs clamp to 0.
template <typename T>
inline T clamp_per_site_delta(
    T delta, uint32_t n_blocks = kDefaultLoopedDsaBlocks,
    T max_total_gain = static_cast<T>(kDefaultMaxTotalCompoundGain)) noexcept {
    static_assert(std::is_floating_point_v<T>);
    const double d = static_cast<double>(delta);
    const double g = static_cast<double>(max_total_gain);
    if (!std::isfinite(d) || !std::isfinite(g) || n_blocks == 0 || g <= 1.0) {
        return static_cast<T>(0);
    }
    const double exact_lim = per_site_delta_limit(n_blocks, g);
    T lim_t = static_cast<T>(exact_lim);
    // Guarantee strict (1 + lim_t)^n_blocks <= max_total_gain under T rounding.
    if (lim_t > static_cast<T>(0) &&
        std::pow(1.0 + static_cast<double>(lim_t),
                 static_cast<double>(n_blocks)) > g) {
        lim_t = std::nextafter(lim_t, static_cast<T>(0));
    }
    return std::clamp(delta, -lim_t, lim_t);
}

// In-place L2-norm clamp for a site residual delta vector so
// ||delta||_2 <= per_site_delta_limit(n_blocks, max_total_gain) * base_norm.
// Returns the multiplicative scale factor applied in [0, 1] (0 on invalid input).
template <typename T>
inline double clamp_site_delta_vector(
    T* delta, size_t n, double base_norm,
    uint32_t n_blocks = kDefaultLoopedDsaBlocks,
    double max_total_gain =
        static_cast<double>(kDefaultMaxTotalCompoundGain)) noexcept {
    static_assert(std::is_floating_point_v<T>);
    if (delta == nullptr || n == 0 || !std::isfinite(base_norm) ||
        base_norm < 0.0) {
        return 0.0;
    }
    const double delta_norm = detail::stable_norm2(delta, n);
    if (!std::isfinite(delta_norm)) {
        for (size_t i = 0; i < n; ++i) {
            delta[i] = static_cast<T>(0);
        }
        return 0.0;
    }
    const double max_norm =
        per_site_delta_limit(n_blocks, max_total_gain) * base_norm;
    if (delta_norm <= max_norm) {
        return 1.0;
    }
    if (max_norm <= 0.0) {
        for (size_t i = 0; i < n; ++i) {
            delta[i] = static_cast<T>(0);
        }
        return 0.0;
    }
    const double scale = max_norm / delta_norm;
    for (size_t i = 0; i < n; ++i) {
        delta[i] = static_cast<T>(static_cast<double>(delta[i]) * scale);
    }
    return scale;
}

// ============================================================================
// 7b. Running-Product-Clamp (Opus Packet #8)
//
//     Running product clamp M_cur <= kDefaultMaxTotalCompoundGain (1.25) over
//     the looped hard blocks {17, 22, 27, 32} (= kLoopedNoPeDsaLayers); every
//     non-hard block is symmetrically capped at kNonHardBlockDeltaCap (3%).
//
//     The uniform per-site clamp of section 7 assumes all 4 hard blocks hit
//     the cap, which can starve block 32 when earlier blocks saturate. This
//     clamp instead reserves an equal share of the remaining compound-gain
//     budget for each hard block at or after the current one:
//       remaining = #{hard blocks >= block_idx}  (17->4, 22->3, 27->2, 32->1)
//       lim_pos = min(kSafePerSiteDeltaClamp,
//                 (kDefaultMaxTotalCompoundGain / M_cur)^(1/remaining) - 1) >= 0
//     applied float-rounding-safe (nextafter) so that
//     M_cur * (1 + lim_pos)^remaining <= 1.25 strictly. With saturating positive
//     inputs all 4 hard blocks receive the SAME limit (~5.7%), so block 32 is
//     never starved. Invariant: for ANY input sequence (huge / negative /
//     NaN / Inf / out-of-order / repeated indices), 0 < M_cur <= 1.25 always.
//     Zero-heap, trivially copyable state for bit-exact rollback.
//
//     Opus Window #1 P2 (C3) semantics:
//     - POSITIVE vs NEGATIVE deltas are clamped asymmetrically:
//       delta in [-lim_neg, +lim_pos] with lim_pos from the remaining
//       headroom above (0 at the cap) and lim_neg = kSafePerSiteDeltaClamp
//       (negative deltas SHRINK the product, so they stay allowed even at
//       M_cur == 1.25 where lim_pos == 0; the old symmetric clamp wrongly
//       zeroed them at the cap). The absolute gain floor -0.9999 still
//       guarantees M_cur > 0.
//     - INVALID M_cur (NaN / <= 0 / > cap) is treated as EXHAUSTED
//       (M_cur = max_total), never reset to 1.0 — the old fallback handed
//       back the full budget on corrupted state.
//     - STATE LIFETIME: M_cur accumulates over the hard blocks of ONE
//       forward pass. Call reset_for_new_forward_pass() at the start of each
//       new forward pass; without it a saturated previous pass starves the
//       next one (2nd pass allows only ~0.00035/block, 3rd pass 0).
//     - NON-HARD BLOCKS: the +/-3% cap is PER BLOCK and is NOT compounded
//       into M_cur (Packet #8 spec keeps M_cur <= 1.25 over the hard blocks
//       only). 24 non-hard blocks at +3% would compound to 1.03^24 = 2.03x —
//       callers must bound the non-hard block count or track that compound
//       separately (see nonhard_compound_gain()).
// ============================================================================
inline constexpr float kNonHardBlockDeltaCap = 0.03f;

// Compound gain of n non-hard blocks each at +kNonHardBlockDeltaCap — NOT
// tracked inside M_cur (see the 7b header). 1.03^24 = 2.03x, so at most
// floor(log(1.25)/log(1.03)) = 7 non-hard blocks at +3% stay within a 1.25
// total budget if the caller wants them covered by the same cap.
inline double nonhard_compound_gain(
    uint32_t n_blocks,
    double per_block_delta = static_cast<double>(kNonHardBlockDeltaCap)) noexcept {
    if (!std::isfinite(per_block_delta) || per_block_delta <= -1.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (n_blocks == 0) {
        return 1.0;
    }
    return std::pow(1.0 + per_block_delta, static_cast<double>(n_blocks));
}

struct RunningProductClampState {
    double m_cur = 1.0;  // cumulative compound gain over hard blocks
    uint32_t hard_blocks_applied = 0;

    bool operator==(const RunningProductClampState& other) const noexcept {
        return m_cur == other.m_cur &&
               hard_blocks_applied == other.hard_blocks_applied;
    }
    bool operator!=(const RunningProductClampState& other) const noexcept {
        return !(*this == other);
    }
};

static_assert(std::is_trivially_copyable_v<RunningProductClampState>);

// One reset per forward pass (Opus Window #1 P2, C3): clears M_cur to 1.0
// and hard_blocks_applied to 0 so a saturated previous forward pass cannot
// starve the next one (without it, a 2nd saturated pass allows only
// ~0.00035/block and a 3rd pass 0).
inline void reset_running_product_clamp_for_new_forward_pass(
    RunningProductClampState& st) noexcept {
    st = RunningProductClampState{};
}

namespace detail {

// True iff block_idx is one of the looped hard blocks {17, 22, 27, 32}.
inline bool is_looped_hard_block(uint32_t block_idx) noexcept {
    for (const uint32_t hard : kLoopedNoPeDsaLayers) {
        if (block_idx == hard) {
            return true;
        }
    }
    return false;
}

// Number of hard blocks at or after block_idx (17->4, 22->3, 27->2, 32->1).
inline uint32_t remaining_hard_blocks(uint32_t block_idx) noexcept {
    uint32_t n = 0;
    for (const uint32_t hard : kLoopedNoPeDsaLayers) {
        if (hard >= block_idx) {
            ++n;
        }
    }
    return n;
}

}  // namespace detail

// Running-product clamp for one block's per-site delta (Opus Packet #8,
// tightened by Opus Window #1 P2 C3 — see the 7b header for full semantics).
//
// Non-hard block: delta is symmetrically clamped to
// [-kNonHardBlockDeltaCap, +kNonHardBlockDeltaCap] (3%, PER BLOCK — not
// compounded into M_cur) and the state is left unchanged.
// Hard block {17, 22, 27, 32}: delta is clamped to [-lim_neg, +lim_pos]
//   - lim_pos: equal-share positive headroom from the current M_cur
//     (0 when M_cur >= cap), float-rounding-safe via nextafter;
//   - lim_neg = kSafePerSiteDeltaClamp: negative deltas shrink the product,
//     so they remain allowed even at the cap (C3: the old symmetric clamp
//     wrongly zeroed them there).
// Invalid M_cur (NaN / <= 0 / > cap) is treated as EXHAUSTED (m = max_total;
// C3: the old code reset it to 1.0 and handed back the full budget).
// Then M_cur *= (1 + clamped) with M_cur floored strictly above 0 (absolute
// gain floor -0.9999) and capped at kDefaultMaxTotalCompoundGain, and
// hard_blocks_applied is incremented. Non-finite delta clamps to 0.
// Returns the clamped delta actually applied.
inline float apply_running_product_clamp(RunningProductClampState& st,
                                         float delta,
                                         uint32_t block_idx) noexcept {
    const float d = std::isfinite(delta) ? delta : 0.0f;
    if (!detail::is_looped_hard_block(block_idx)) {
        return std::clamp(d, -kNonHardBlockDeltaCap, kNonHardBlockDeltaCap);
    }

    const uint32_t remaining = detail::remaining_hard_blocks(block_idx);
    const double max_total = static_cast<double>(kDefaultMaxTotalCompoundGain);
    // C3a: invalid M_cur (NaN / <= 0) or M_cur above the cap must NOT hand
    // back budget — treat the state as exhausted (m = max_total) instead of
    // the old fallback m = 1.0.
    const double m = (std::isfinite(st.m_cur) && st.m_cur > 0.0)
                         ? std::min(st.m_cur, max_total)
                         : max_total;
    double lim_pos_d = 0.0;
    if (remaining > 0 && m < max_total) {
        const double share = std::expm1(std::log(max_total / m) /
                                        static_cast<double>(remaining));
        lim_pos_d = std::min(static_cast<double>(kSafePerSiteDeltaClamp), share);
    }
    if (!std::isfinite(lim_pos_d) || lim_pos_d < 0.0) {
        lim_pos_d = 0.0;
    }
    float lim_pos = static_cast<float>(lim_pos_d);
    // Float-rounding-safe: guarantee M_cur * (1 + lim_pos)^remaining <=
    // max_total strictly (bounded nextafter walk; double->float rounding
    // overshoots by at most a couple of ULPs).
    for (int i = 0;
         i < 8 && lim_pos > 0.0f &&
         m * std::pow(1.0 + static_cast<double>(lim_pos),
                      static_cast<double>(remaining)) > max_total;
         ++i) {
        lim_pos = std::nextafter(lim_pos, 0.0f);
    }
    // C3b: negative deltas shrink the product, so they are bounded by the
    // constant per-site safe clamp (not by the positive headroom) and stay
    // allowed even at M_cur == cap where lim_pos == 0.
    const float lim_neg = kSafePerSiteDeltaClamp;

    const float clamped = std::clamp(d, -lim_neg, lim_pos);
    const double gain = std::max(static_cast<double>(clamped), -0.9999);
    double next = m * (1.0 + gain);
    if (std::isnan(next)) {
        next = max_total;  // corrupted state stays exhausted, never resets
    } else if (next == std::numeric_limits<double>::infinity()) {
        next = max_total;
    }
    if (!(next > 0.0)) {
        next = std::numeric_limits<double>::min();  // M_cur never <= 0
    }
    st.m_cur = std::min(next, max_total);
    ++st.hard_blocks_applied;
    return clamped;
}

// Zero-heap owner wrapper around RunningProductClampState (Opus Packet #8).
// State lifetime (Opus Window #1 P2, C3): M_cur accumulates over the hard
// blocks of ONE forward pass — call reset_for_new_forward_pass() at the
// start of every new forward pass.
class RunningProductClamp {
public:
    RunningProductClamp() noexcept = default;

    float apply(float delta, uint32_t block_idx) noexcept {
        return apply_running_product_clamp(state_, delta, block_idx);
    }

    double running_m_cur() const noexcept { return state_.m_cur; }
    uint32_t hard_blocks_applied() const noexcept {
        return state_.hard_blocks_applied;
    }
    const RunningProductClampState& state() const noexcept { return state_; }

    void reset() noexcept { state_ = RunningProductClampState{}; }

    // Opus Window #1 P2 (C3): one reset per forward pass. Without it a
    // saturated previous pass starves the next (2nd pass ~0.00035/block,
    // 3rd pass 0).
    void reset_for_new_forward_pass() noexcept {
        reset_running_product_clamp_for_new_forward_pass(state_);
    }

    bool operator==(const RunningProductClamp& other) const noexcept {
        return state_ == other.state_;
    }
    bool operator!=(const RunningProductClamp& other) const noexcept {
        return !(*this == other);
    }

private:
    RunningProductClampState state_{};
};

static_assert(std::is_trivially_copyable_v<RunningProductClamp>);

// ============================================================================
// 8. Zero-Heap L=32 Speculative Gate-Buffer-Rollback (Opus Packet #7)
//
// Guarantees 0-ULP bit-exact parity between M=8 speculative verification
// (with arbitrary accepted prefix n_acc in [0..M]) and M=1 sequential
// execution by snapshotting the complete gate state (FixedShareMixture +
// VilleEValueGate + step_counter) in a fixed-capacity zero-heap buffer.
// ============================================================================
inline constexpr size_t kDefaultSpecRollbackDepth = 32;

struct SpecGateState {
    FixedShareMixture mixture{};
    VilleEValueGate ville_gate{};
    uint64_t step_counter = 0;

    bool operator==(const SpecGateState& other) const noexcept {
        return mixture == other.mixture &&
               ville_gate == other.ville_gate &&
               step_counter == other.step_counter;
    }

    bool operator!=(const SpecGateState& other) const noexcept {
        return !(*this == other);
    }
};

static_assert(std::is_trivially_copyable_v<SpecGateState>);
static_assert(sizeof(SpecGateState) ==
              sizeof(FixedShareMixture) + sizeof(VilleEValueGate) +
                  sizeof(uint64_t));

struct SpecStepResult {
    bool ok = false;
    bool mixture_updated = false;
    size_t spec_depth = 0;
    VilleGateDecision ville{};
};

template <size_t L = kDefaultSpecRollbackDepth>
class SpecGateRollbackBuffer {
    static_assert(L >= 1, "SpecGateRollbackBuffer capacity L must be >= 1");

public:
    SpecGateRollbackBuffer() noexcept { reset(); }

    explicit SpecGateRollbackBuffer(const SpecGateState& initial_state) noexcept {
        reset(initial_state);
    }

    SpecGateRollbackBuffer(const FixedShareMixture& mixture,
                           const VilleEValueGate& ville_gate,
                           uint64_t step_counter = 0) noexcept {
        SpecGateState init{};
        init.mixture = mixture;
        init.ville_gate = ville_gate;
        init.step_counter = step_counter;
        reset(init);
    }

    static constexpr size_t capacity() noexcept { return L; }

    void reset() noexcept {
        SpecGateState fresh{};
        reset(fresh);
    }

    void reset(const SpecGateState& state) noexcept {
        committed_state_ = state;
        working_state_ = state;
        snapshots_[0] = state;
        spec_depth_ = 0;
        wave_active_ = false;
        total_commits_ = 0;
        total_rollbacks_ = 0;
        total_discarded_steps_ = 0;
    }

    // Canonical single-step state transition shared identically by both
    // M=1 sequential execution and M>1 speculative wave execution.
    //
    // Opus Window #1 P2 (C2): the Ville update is routed through
    // observe_external(log(lr_t), source) — VilleEValueGate::update() is
    // private, so every E_t mutation now carries an explicit
    // VilleObservationSource instead of bypassing the source check.
    // Default kUserText treats the step as an external observation (a
    // speculative rollback snapshot replays an external observation step);
    // callers processing self-generated decode tokens MUST pass
    // kDecodeSelfGenerated, which is a strict counted no-op on E_t.
    // std::log(lr_t) maps non-positive lr_t to NaN / -inf, which
    // observe_external sanitizes identically to the old direct update() call
    // (negative / NaN -> 1.0 safe no-op; zero -> absorbing E = 0); positive
    // finite lr_t round-trips through exp(log(lr_t)) within 1 ULP.
    template <typename T>
    static SpecStepResult apply_step(SpecGateState& state,
                                     const T* log_p_target, size_t n_experts,
                                     double lr_t,
                                     VilleObservationSource source =
                                         VilleObservationSource::kUserText) noexcept {
        static_assert(std::is_floating_point_v<T>);
        SpecStepResult res{};
        res.ok = true;
        if (log_p_target != nullptr && n_experts > 0) {
            res.mixture_updated = state.mixture.update(log_p_target, n_experts);
        }
        res.ville = state.ville_gate.observe_external(std::log(lr_t), source);
        ++state.step_counter;
        return res;
    }

    // M=1 sequential step directly on committed state (requires no active wave).
    template <typename T>
    SpecStepResult step_committed(const T* log_p_target, size_t n_experts,
                                  double lr_t,
                                  VilleObservationSource source =
                                      VilleObservationSource::kUserText) noexcept {
        if (wave_active_) {
            return SpecStepResult{};
        }
        SpecStepResult res =
            apply_step(committed_state_, log_p_target, n_experts, lr_t, source);
        working_state_ = committed_state_;
        res.spec_depth = 0;
        return res;
    }

    template <typename T, size_t N>
    SpecStepResult step_committed(const std::array<T, N>& log_p_target,
                                  double lr_t,
                                  VilleObservationSource source =
                                      VilleObservationSource::kUserText) noexcept {
        return step_committed(log_p_target.data(), N, lr_t, source);
    }

    SpecStepResult step_committed_lr_only(
        double lr_t, VilleObservationSource source =
                         VilleObservationSource::kUserText) noexcept {
        return step_committed(static_cast<const double*>(nullptr), 0, lr_t,
                              source);
    }

    // Begin a speculative wave (snapshots committed state at depth 0).
    // Returns false if a wave is already active.
    bool begin_spec_wave() noexcept {
        if (wave_active_) {
            return false;
        }
        snapshots_[0] = committed_state_;
        working_state_ = committed_state_;
        spec_depth_ = 0;
        wave_active_ = true;
        return true;
    }

    // Advance one speculative token inside the active wave and snapshot
    // the resulting state at snapshots_[spec_depth_ + 1].
    // `source` is forwarded to apply_step (see the C2 note there): pass
    // kDecodeSelfGenerated for self-generated draft tokens so they never
    // move the session-level Ville E-value.
    template <typename T>
    SpecStepResult step_spec(const T* log_p_target, size_t n_experts,
                             double lr_t,
                             VilleObservationSource source =
                                 VilleObservationSource::kUserText) noexcept {
        if (!wave_active_ || spec_depth_ >= L) {
            return SpecStepResult{};
        }
        SpecStepResult res =
            apply_step(working_state_, log_p_target, n_experts, lr_t, source);
        ++spec_depth_;
        snapshots_[spec_depth_] = working_state_;
        res.spec_depth = spec_depth_;
        return res;
    }

    template <typename T, size_t N>
    SpecStepResult step_spec(const std::array<T, N>& log_p_target,
                             double lr_t,
                             VilleObservationSource source =
                                 VilleObservationSource::kUserText) noexcept {
        return step_spec(log_p_target.data(), N, lr_t, source);
    }

    SpecStepResult step_spec_lr_only(
        double lr_t, VilleObservationSource source =
                         VilleObservationSource::kUserText) noexcept {
        return step_spec(static_cast<const double*>(nullptr), 0, lr_t, source);
    }

    // Commit exactly n_acc in [0..spec_depth_] accepted speculative steps,
    // deterministically rolling back steps [n_acc + 1 .. spec_depth_].
    bool commit_accepted(size_t n_acc) noexcept {
        if (!wave_active_ || n_acc > spec_depth_) {
            return false;
        }
        const size_t discarded = spec_depth_ - n_acc;
        committed_state_ = snapshots_[n_acc];
        working_state_ = committed_state_;
        spec_depth_ = 0;
        wave_active_ = false;
        ++total_commits_;
        total_discarded_steps_ += static_cast<uint64_t>(discarded);
        return true;
    }

    // Roll back the entire active speculative wave to snapshots_[0].
    // Idempotent when called with no active wave.
    void rollback_all() noexcept {
        if (wave_active_) {
            total_discarded_steps_ += static_cast<uint64_t>(spec_depth_);
            committed_state_ = snapshots_[0];
            working_state_ = committed_state_;
            spec_depth_ = 0;
            wave_active_ = false;
            ++total_rollbacks_;
        } else {
            working_state_ = committed_state_;
        }
    }

    // Convenience: freeze/unfreeze mixture on committed state (no active wave).
    bool freeze_mixture_for_generation() noexcept {
        if (wave_active_) {
            return false;
        }
        committed_state_.mixture.freeze_for_generation();
        working_state_ = committed_state_;
        return true;
    }

    // Convenience: apply regime-boundary decay/reset on committed Ville gate.
    bool reset_ville_epoch() noexcept {
        if (wave_active_) {
            return false;
        }
        committed_state_.ville_gate.reset_epoch();
        working_state_ = committed_state_;
        return true;
    }

    bool wave_active() const noexcept { return wave_active_; }
    size_t spec_depth() const noexcept { return spec_depth_; }

    const SpecGateState& committed_state() const noexcept {
        return committed_state_;
    }

    const SpecGateState& active_state() const noexcept {
        return wave_active_ ? working_state_ : committed_state_;
    }

    const SpecGateState& snapshot(size_t depth) const noexcept {
        const size_t clamped = std::min(depth, spec_depth_);
        return snapshots_[clamped];
    }

    uint64_t total_commits() const noexcept { return total_commits_; }
    uint64_t total_rollbacks() const noexcept { return total_rollbacks_; }
    uint64_t total_discarded_steps() const noexcept {
        return total_discarded_steps_;
    }

private:
    SpecGateState committed_state_{};
    SpecGateState working_state_{};
    std::array<SpecGateState, L + 1> snapshots_{};
    size_t spec_depth_ = 0;
    bool wave_active_ = false;
    uint64_t total_commits_ = 0;
    uint64_t total_rollbacks_ = 0;
    uint64_t total_discarded_steps_ = 0;
};

}  // namespace ghost_looper
}  // namespace nemochonk
}  // namespace hf
