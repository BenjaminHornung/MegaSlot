#pragma once

// Wave-147-C:
//   Pillar 1 — ZOOM24-3 Exact Hawkes Self-Exciting Avalanche Governor (1D & 2D, O(1) zero-alloc)
//   Pillar 2 — V22-C Vector-Valued Blackwell Approachability 4D Multi-SLA :4481 Controller (zero-alloc)
//   Pillar 3 — Lock-free opt-in telemetry state for /api/stats (NEFON_B4_HAWKES_BLACKWELL_GOV, default "0")
//
// Hygiene:
//   - Flat header under nefon/include/, namespace hf::nemochonk::w147c
//   - Strict C++20 (-Wall -Wextra -Werror -Wpedantic), zero GPU/HIP dependencies, zero <regex>
//   - Zero heap allocations on all online hot paths (Hawkes step, gate, Blackwell 6x4 LP solver)

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace hf::nemochonk::w147c {

// ============================================================================
// Deterministic SplitMix64 PRNG (header-local, zero global state)
// ============================================================================
struct SplitMix64 {
    uint64_t state = 0x9E3779B97F4A7C15ULL;

    explicit constexpr SplitMix64(uint64_t seed) noexcept : state(seed) {}

    constexpr uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    double next_uniform() noexcept {
        // Uniform in [0, 1) with 53-bit mantissa precision.
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    double next_exp(double rate) noexcept {
        const double u = std::max(1e-15, next_uniform());
        return -std::log(u) / std::max(1e-15, rate);
    }

    template <std::size_t N>
    std::size_t next_choice(const std::array<double, N>& probs) noexcept {
        const double u = next_uniform();
        double acc = 0.0;
        for (std::size_t i = 0; i + 1 < N; ++i) {
            acc += probs[i];
            if (u <= acc) return i;
        }
        return N - 1;
    }
};

// ============================================================================
// Pillar 1 — ZOOM24-3 Exact Hawkes Self-Exciting Avalanche Governor
// ============================================================================

inline constexpr double kHawkesSupercriticalCap = 0.99;
inline constexpr double kHawkesMaxBurstSentinel = 1.0e6;
inline constexpr double kHawkesMinDt = 0.0;
inline constexpr double kHawkesDefaultMu = 4.0;
inline constexpr double kHawkesDefaultBeta = 4.0;
inline constexpr double kHawkesDefaultAlpha = 3.2;          // 0.80 * beta
inline constexpr double kHawkesDefaultServiceRate = 7.5;    // events/s
inline constexpr double kHawkesDefaultQCrit = 12.0;         // ~2,534.7 MiB B=4 headroom
inline constexpr double kHawkesDefaultLamThresh = 13.5;     // < 2% Poisson FP @ lam_avg=4.0
inline constexpr double kHawkesDefaultNThresh = 0.72;
inline constexpr double kHawkesDefaultEwmaAlpha = 0.08;

struct HawkesParams1D {
    double mu = kHawkesDefaultMu;
    double alpha = kHawkesDefaultAlpha;
    double beta = kHawkesDefaultBeta;

    constexpr double branching_ratio() const noexcept {
        return (beta > 0.0) ? (alpha / beta) : 0.0;
    }

    constexpr bool is_subcritical() const noexcept {
        return mu > 0.0 && alpha >= 0.0 && beta > 0.0 && branching_ratio() < 1.0;
    }
};

struct HawkesStep1D {
    double a_pre = 0.0;            // A(t_k^-) = exp(-beta*dt) * (A(t_{k-1}^-) + 1)
    double lambda_pre = 0.0;       // lambda(t_k^-) = mu + alpha * A(t_k^-)
    double d_compensator = 0.0;    // Lambda(t_k) - Lambda(t_{k-1})
    double cum_compensator = 0.0;  // Lambda(t_k)
    double branching_inst = 0.0;   // instantaneous self-excitation share (alpha*A)/lambda
    double branching_ewma = 0.0;   // EWMA branching ratio estimate n_hat
};

class HawkesOnline1D {
public:
    explicit constexpr HawkesOnline1D(HawkesParams1D p = {},
                                      double ewma_alpha = kHawkesDefaultEwmaAlpha) noexcept
        : params_(p), ewma_alpha_(ewma_alpha) {}

    void reset(double t0 = 0.0) noexcept {
        last_t_ = t0;
        a_post_ = 0.0;
        cum_lambda_ = 0.0;
        last_lambda_ = params_.mu;
        n_ewma_ = 0.0;
        count_ = 0;
    }

    void set_params(HawkesParams1D p) noexcept { params_ = p; }
    constexpr const HawkesParams1D& params() const noexcept { return params_; }
    constexpr double last_time() const noexcept { return last_t_; }
    constexpr double last_intensity() const noexcept { return last_lambda_; }
    constexpr double a_post_state() const noexcept { return a_post_; }
    constexpr double cumulative_compensator() const noexcept { return cum_lambda_; }
    constexpr double branching_ewma() const noexcept { return n_ewma_; }
    constexpr uint64_t event_count() const noexcept { return count_; }

    // Pure query of intensity at t >= last_t_ without mutating state.
    double intensity_at(double t) const noexcept {
        const double dt = std::max(kHawkesMinDt, t - last_t_);
        const double a_pre = (params_.beta > 0.0) ? (a_post_ * std::exp(-params_.beta * dt)) : a_post_;
        return params_.mu + params_.alpha * a_pre;
    }

    // Exact O(1) zero-alloc update on arrival at timestamp t (seconds).
    // Invariant: A(t_k^-) = exp(-beta * (t_k - t_{k-1})) * (A(t_{k-1}^-) + 1).
    HawkesStep1D observe(double t) noexcept {
        const double dt = std::max(kHawkesMinDt, t - last_t_);
        const double beta = params_.beta;
        const double alpha = params_.alpha;
        const double mu = params_.mu;

        double a_pre = 0.0;
        double d_comp = mu * dt;
        if (alpha > 0.0 && beta > 0.0 && dt > 0.0) {
            const double decay = std::exp(-beta * dt);
            const double one_minus_decay = -std::expm1(-beta * dt);
            a_pre = a_post_ * decay;
            d_comp += (alpha / beta) * a_post_ * one_minus_decay;
        } else {
            a_pre = a_post_;
        }

        const double lam_pre = mu + alpha * a_pre;
        const double p_exc = (lam_pre > 1e-15) ? ((alpha * a_pre) / lam_pre) : 0.0;
        n_ewma_ = (1.0 - ewma_alpha_) * n_ewma_ + ewma_alpha_ * p_exc;
        cum_lambda_ += d_comp;
        a_post_ = a_pre + 1.0;
        last_t_ = t;
        last_lambda_ = lam_pre;
        ++count_;

        return HawkesStep1D{a_pre, lam_pre, d_comp, cum_lambda_, p_exc, n_ewma_};
    }

private:
    HawkesParams1D params_{};
    double ewma_alpha_ = kHawkesDefaultEwmaAlpha;
    double last_t_ = 0.0;
    double a_post_ = 0.0;
    double cum_lambda_ = 0.0;
    double last_lambda_ = kHawkesDefaultMu;
    double n_ewma_ = 0.0;
    uint64_t count_ = 0;
};

// 2D mutually exciting exponential Hawkes: channel 0 = prefill, channel 1 = tool_retry.
struct HawkesParams2D {
    std::array<double, 2> mu{{0.6, 0.4}};
    std::array<std::array<double, 2>, 2> alpha{{{{1.2, 0.9}}, {{1.0, 1.0}}}};
    std::array<std::array<double, 2>, 2> beta{{{{3.0, 2.5}}, {{2.5, 3.0}}}};
};

struct HawkesSpectral2D {
    double spectral_radius = 0.0;
    std::array<std::array<double, 2>, 2> gamma{{{{0.0, 0.0}}, {{0.0, 0.0}}}};
    bool supercritical = false;
};

inline HawkesSpectral2D hawkes_spectral_radius_2d(const HawkesParams2D& p) noexcept {
    HawkesSpectral2D out{};
    for (std::size_t m = 0; m < 2; ++m) {
        for (std::size_t j = 0; j < 2; ++j) {
            out.gamma[m][j] = (p.beta[m][j] > 0.0) ? (p.alpha[m][j] / p.beta[m][j]) : 0.0;
        }
    }
    const double g00 = out.gamma[0][0];
    const double g01 = out.gamma[0][1];
    const double g10 = out.gamma[1][0];
    const double g11 = out.gamma[1][1];
    const double tr = g00 + g11;
    const double disc = (g00 - g11) * (g00 - g11) + 4.0 * g01 * g10;
    out.spectral_radius = 0.5 * (tr + std::sqrt(std::max(0.0, disc)));
    out.supercritical = (out.spectral_radius >= 1.0);
    return out;
}

inline bool hawkes_theoretical_mean_2d(const HawkesParams2D& p,
                                       std::array<double, 2>& out_mean) noexcept {
    const auto sp = hawkes_spectral_radius_2d(p);
    const double a = 1.0 - sp.gamma[0][0];
    const double b = -sp.gamma[0][1];
    const double c = -sp.gamma[1][0];
    const double d = 1.0 - sp.gamma[1][1];
    const double det = a * d - b * c;
    if (std::abs(det) < 1e-12 || sp.supercritical) return false;
    out_mean[0] = (d * p.mu[0] - b * p.mu[1]) / det;
    out_mean[1] = (-c * p.mu[0] + a * p.mu[1]) / det;
    return true;
}

struct HawkesStep2D {
    std::array<double, 2> lambda_pre{{0.0, 0.0}};
    std::array<double, 2> d_compensator{{0.0, 0.0}};
    double total_lambda_pre = 0.0;
    double branching_ewma = 0.0;
};

class HawkesOnline2D {
public:
    explicit constexpr HawkesOnline2D(HawkesParams2D p = {},
                                      double ewma_alpha = kHawkesDefaultEwmaAlpha) noexcept
        : params_(p), ewma_alpha_(ewma_alpha) {}

    void reset(double t0 = 0.0) noexcept {
        last_t_ = t0;
        a_post_ = {{{{0.0, 0.0}}, {{0.0, 0.0}}}};
        cum_lambda_ = {{0.0, 0.0}};
        n_ewma_ = 0.0;
        count_ = 0;
    }

    constexpr double last_time() const noexcept { return last_t_; }
    constexpr const std::array<double, 2>& cumulative_compensator() const noexcept { return cum_lambda_; }
    constexpr double branching_ewma() const noexcept { return n_ewma_; }
    constexpr uint64_t event_count() const noexcept { return count_; }

    // Exact O(1) zero-alloc 2D update on arrival (t, ch in {0, 1}).
    HawkesStep2D observe(double t, uint8_t ch) noexcept {
        const std::size_t k = (ch == 0) ? 0u : 1u;
        const double dt = std::max(kHawkesMinDt, t - last_t_);
        HawkesStep2D res{};
        double exc_sum = 0.0;
        for (std::size_t m = 0; m < 2; ++m) {
            double lam_m = params_.mu[m];
            double d_comp_m = params_.mu[m] * dt;
            for (std::size_t j = 0; j < 2; ++j) {
                const double beta = params_.beta[m][j];
                const double alpha = params_.alpha[m][j];
                if (beta > 0.0 && dt > 0.0) {
                    const double decay = std::exp(-beta * dt);
                    const double one_minus_decay = -std::expm1(-beta * dt);
                    if (alpha > 0.0) {
                        d_comp_m += (alpha / beta) * a_post_[m][j] * one_minus_decay;
                    }
                    a_post_[m][j] *= decay;
                }
                const double term = alpha * a_post_[m][j];
                lam_m += term;
                exc_sum += term;
            }
            res.lambda_pre[m] = lam_m;
            res.d_compensator[m] = d_comp_m;
            cum_lambda_[m] += d_comp_m;
        }
        res.total_lambda_pre = res.lambda_pre[0] + res.lambda_pre[1];
        const double p_exc = (res.total_lambda_pre > 1e-15) ? (exc_sum / res.total_lambda_pre) : 0.0;
        n_ewma_ = (1.0 - ewma_alpha_) * n_ewma_ + ewma_alpha_ * p_exc;
        res.branching_ewma = n_ewma_;

        // Excitation jump from channel k into both target channels.
        a_post_[0][k] += 1.0;
        a_post_[1][k] += 1.0;
        last_t_ = t;
        ++count_;
        return res;
    }

private:
    HawkesParams2D params_{};
    double ewma_alpha_ = kHawkesDefaultEwmaAlpha;
    double last_t_ = 0.0;
    std::array<std::array<double, 2>, 2> a_post_{{{{0.0, 0.0}}, {{0.0, 0.0}}}};
    std::array<double, 2> cum_lambda_{{0.0, 0.0}};
    double n_ewma_ = 0.0;
    uint64_t count_ = 0;
};

// Exact O(N) log-likelihood and analytic gradient (dL/dmu, dL/dalpha, dL/dbeta).
struct HawkesLogLikGrad1D {
    double loglik = -1e30;
    double g_mu = 0.0;
    double g_alpha = 0.0;
    double g_beta = 0.0;
};

inline HawkesLogLikGrad1D hawkes_loglik_and_grad_1d(const std::vector<double>& events,
                                                    double horizon,
                                                    double mu,
                                                    double alpha,
                                                    double beta) noexcept {
    if (mu <= 0.0 || alpha < 0.0 || beta <= 0.0 || horizon <= 0.0) {
        return HawkesLogLikGrad1D{};
    }
    double a = 0.0;
    double b = 0.0;  // dA/dbeta = -b
    double ll = -mu * horizon;
    double g_mu = -horizon;
    double g_alpha = 0.0;
    double g_beta = 0.0;
    double prev_t = 0.0;
    const double ab = alpha / beta;
    const double ab2 = alpha / (beta * beta);
    for (std::size_t i = 0; i < events.size(); ++i) {
        const double ti = events[i];
        if (i > 0) {
            const double dt = ti - prev_t;
            const double e = std::exp(-beta * dt);
            const double ap1 = 1.0 + a;
            a = e * ap1;
            b = e * (b + dt * ap1);
        }
        const double lam = mu + alpha * a;
        ll += std::log(lam);
        const double inv_lam = 1.0 / lam;
        g_mu += inv_lam;
        g_alpha += a * inv_lam;
        g_beta += (-alpha * b) * inv_lam;
        const double rem = horizon - ti;
        const double er = std::exp(-beta * rem);
        const double one_minus_er = 1.0 - er;
        ll -= ab * one_minus_er;
        g_alpha -= one_minus_er / beta;
        g_beta += ab2 * one_minus_er - ab * rem * er;
        prev_t = ti;
    }
    return HawkesLogLikGrad1D{ll, g_mu, g_alpha, g_beta};
}

// Exact O(N^2) brute-force reference log-likelihood for verification.
inline double hawkes_loglik_brute_1d(const std::vector<double>& events,
                                     double horizon,
                                     double mu,
                                     double alpha,
                                     double beta) noexcept {
    double ll = -mu * horizon;
    const double ab = alpha / beta;
    for (std::size_t i = 0; i < events.size(); ++i) {
        const double ti = events[i];
        double s = 0.0;
        for (std::size_t j = 0; j < i; ++j) {
            s += std::exp(-beta * (ti - events[j]));
        }
        ll += std::log(mu + alpha * s);
        ll -= ab * (1.0 - std::exp(-beta * (horizon - ti)));
    }
    return ll;
}

// Exact O(N) Time-Rescaling compensator increments dLambda_i = Lambda(t_i) - Lambda(t_{i-1}).
inline std::vector<double> hawkes_time_rescaling_increments(const std::vector<double>& events,
                                                            double mu,
                                                            double alpha,
                                                            double beta) {
    std::vector<double> out;
    out.reserve(events.size());
    double prev_t = 0.0;
    double a_post = 0.0;
    const double ab = (beta > 0.0) ? (alpha / beta) : 0.0;
    for (double ti : events) {
        const double dt = ti - prev_t;
        double dl = mu * dt;
        if (alpha > 0.0 && beta > 0.0) {
            const double one_minus_e = -std::expm1(-beta * dt);
            dl += ab * a_post * one_minus_e;
            a_post = a_post * std::exp(-beta * dt) + 1.0;
        }
        out.push_back(dl);
        prev_t = ti;
    }
    return out;
}

// Exact brute-force compensator Lambda(t) for verification.
inline double hawkes_compensator_brute(const std::vector<double>& events,
                                       double t,
                                       double mu,
                                       double alpha,
                                       double beta) noexcept {
    double val = mu * t;
    if (alpha > 0.0 && beta > 0.0) {
        const double ab = alpha / beta;
        for (double ti : events) {
            if (ti < t) {
                val += ab * (1.0 - std::exp(-beta * (t - ti)));
            }
        }
    }
    return val;
}

struct KsTestResult {
    double d_stat = 1.0;
    double p_value = 0.0;
};

inline KsTestResult ks_uniform_test(std::vector<double> samples) {
    const std::size_t n = samples.size();
    if (n == 0) return KsTestResult{};
    std::sort(samples.begin(), samples.end());
    double d = 0.0;
    const double inv_n = 1.0 / static_cast<double>(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double dp = static_cast<double>(i + 1) * inv_n - samples[i];
        const double dm = samples[i] - static_cast<double>(i) * inv_n;
        if (dp > d) d = dp;
        if (dm > d) d = dm;
    }
    const double en = std::sqrt(static_cast<double>(n));
    const double lam = (en + 0.12 + 0.11 / en) * d;
    double p = 1.0;
    if (lam > 0.1) {
        double s = 0.0;
        for (int k = 1; k <= 100; ++k) {
            const double term = std::exp(-2.0 * static_cast<double>(k * k) * lam * lam);
            s += (k % 2 == 1) ? term : -term;
            if (term < 1e-12) break;
        }
        p = std::clamp(2.0 * s, 0.0, 1.0);
    }
    return KsTestResult{d, p};
}

// Offline 1D MLE using log/sigmoid parameterization (mu > 0, beta > 0, 0 < n < 1).
inline HawkesParams1D hawkes_mle_1d(const std::vector<double>& events, double horizon) {
    const std::size_t n_ev = events.size();
    if (n_ev < 5 || horizon <= 0.0) {
        return HawkesParams1D{std::max(1e-4, static_cast<double>(n_ev) / std::max(1e-9, horizon)), 0.0, 1.0};
    }
    const double rate = static_cast<double>(n_ev) / horizon;
    double u = std::log(std::max(1e-4, 0.5 * rate));
    double v = 0.0;
    double w = std::log(2.0);

    auto unpack = [](double u_, double v_, double w_) -> HawkesParams1D {
        const double mu_ = std::exp(std::clamp(u_, -12.0, 12.0));
        const double vc = std::clamp(v_, -12.0, 12.0);
        double n_ = 1.0 / (1.0 + std::exp(-vc));
        n_ = std::clamp(n_, 1e-5, 0.995);
        const double beta_ = std::exp(std::clamp(w_, -8.0, 8.0));
        return HawkesParams1D{mu_, n_ * beta_, beta_};
    };

    double m1 = 0.0, m2 = 0.0, m3 = 0.0;
    double s1 = 0.0, s2 = 0.0, s3 = 0.0;
    constexpr double b1 = 0.9;
    constexpr double b2 = 0.999;
    constexpr double eps = 1e-8;
    double best_ll = -1e30;
    double bu = u, bv = v, bw = w;
    double b1p = 1.0, b2p = 1.0;

    for (int it = 1; it <= 220; ++it) {
        const HawkesParams1D p = unpack(u, v, w);
        const double n_ = p.branching_ratio();
        const HawkesLogLikGrad1D lg = hawkes_loglik_and_grad_1d(events, horizon, p.mu, p.alpha, p.beta);
        if (lg.loglik > best_ll) {
            best_ll = lg.loglik;
            bu = u;
            bv = v;
            bw = w;
        }
        const double gu = lg.g_mu * p.mu;
        const double gv = lg.g_alpha * p.beta * n_ * (1.0 - n_);
        const double gw = (lg.g_beta + lg.g_alpha * n_) * p.beta;
        const double gn = std::sqrt(gu * gu + gv * gv + gw * gw);
        if (gn < 1e-5) break;

        m1 = b1 * m1 + (1.0 - b1) * gu;
        m2 = b1 * m2 + (1.0 - b1) * gv;
        m3 = b1 * m3 + (1.0 - b1) * gw;
        s1 = b2 * s1 + (1.0 - b2) * gu * gu;
        s2 = b2 * s2 + (1.0 - b2) * gv * gv;
        s3 = b2 * s3 + (1.0 - b2) * gw * gw;
        b1p *= b1;
        b2p *= b2;
        const double bc1 = 1.0 - b1p;
        const double bc2 = 1.0 - b2p;
        const double lr = (it <= 80) ? 0.12 : 0.04;
        u += lr * (m1 / bc1) / (std::sqrt(s1 / bc2) + eps);
        v += lr * (m2 / bc1) / (std::sqrt(s2 / bc2) + eps);
        w += lr * (m3 / bc1) / (std::sqrt(s3 / bc2) + eps);
    }
    return unpack(bu, bv, bw);
}

// Ogata modified thinning simulators (offline verification / benchmark helpers).
inline std::vector<double> hawkes_simulate_1d(SplitMix64& rng,
                                              double mu,
                                              double alpha,
                                              double beta,
                                              double horizon) {
    std::vector<double> events;
    double t = 0.0;
    double a_state = 0.0;
    while (true) {
        const double lam_bar = mu + alpha * a_state;
        if (lam_bar <= 0.0) break;
        const double w = rng.next_exp(lam_bar);
        const double t_cand = t + w;
        if (t_cand > horizon) break;
        const double a_cand = a_state * std::exp(-beta * w);
        const double lam_cand = mu + alpha * a_cand;
        if (rng.next_uniform() * lam_bar <= lam_cand) {
            events.push_back(t_cand);
            a_state = a_cand + 1.0;
        } else {
            a_state = a_cand;
        }
        t = t_cand;
    }
    return events;
}

struct Event2D {
    double t = 0.0;
    uint8_t ch = 0;
};

inline std::vector<Event2D> hawkes_simulate_2d(SplitMix64& rng,
                                               const HawkesParams2D& p,
                                               double horizon) {
    std::vector<Event2D> events;
    double t = 0.0;
    std::array<std::array<double, 2>, 2> a_mat{{{{0.0, 0.0}}, {{0.0, 0.0}}}};
    while (true) {
        const double l0 = p.mu[0] + p.alpha[0][0] * a_mat[0][0] + p.alpha[0][1] * a_mat[0][1];
        const double l1 = p.mu[1] + p.alpha[1][0] * a_mat[1][0] + p.alpha[1][1] * a_mat[1][1];
        const double lam_bar = l0 + l1;
        if (lam_bar <= 0.0) break;
        const double w = rng.next_exp(lam_bar);
        const double t_cand = t + w;
        if (t_cand > horizon) break;
        std::array<std::array<double, 2>, 2> a_cand{};
        for (std::size_t m = 0; m < 2; ++m) {
            for (std::size_t j = 0; j < 2; ++j) {
                a_cand[m][j] = a_mat[m][j] * std::exp(-p.beta[m][j] * w);
            }
        }
        const double lc0 = p.mu[0] + p.alpha[0][0] * a_cand[0][0] + p.alpha[0][1] * a_cand[0][1];
        const double lc1 = p.mu[1] + p.alpha[1][0] * a_cand[1][0] + p.alpha[1][1] * a_cand[1][1];
        const double u = rng.next_uniform() * lam_bar;
        if (u <= lc0) {
            events.push_back(Event2D{t_cand, 0});
            a_cand[0][0] += 1.0;
            a_cand[1][0] += 1.0;
        } else if (u <= lc0 + lc1) {
            events.push_back(Event2D{t_cand, 1});
            a_cand[0][1] += 1.0;
            a_cand[1][1] += 1.0;
        }
        a_mat = a_cand;
        t = t_cand;
    }
    return events;
}

// Predictive Avalanche Pacing Gate (zero-alloc O(1) hot path).
enum class GateAction : uint8_t {
    Admit = 0,
    PaceDefer = 1,
};

struct GateConfig {
    double mu_ref = kHawkesDefaultMu;
    double alpha_gov = kHawkesDefaultAlpha;
    double beta_gov = kHawkesDefaultBeta;
    double service_rate = kHawkesDefaultServiceRate;
    double q_crit = kHawkesDefaultQCrit;
    double lam_thresh = kHawkesDefaultLamThresh;
    double n_thresh = kHawkesDefaultNThresh;
    double ewma_alpha = kHawkesDefaultEwmaAlpha;
};

struct GateDecision {
    GateAction action = GateAction::Admit;
    double lambda_t = 0.0;
    double n_hat = 0.0;
    double expected_burst = 0.0;  // E[N_burst] = lambda_t / (1 - n_hat), clamped if supercritical
    double admit_frac = 1.0;      // [0, 1] immediate work fraction
    double wait_ms = 0.0;         // deferral wait (ms) when PaceDefer
    double queue_after = 0.0;     // tracked queue depth after admission
    bool supercritical_fail_closed = false;
};

class HawkesAvalancheGovernor {
public:
    explicit constexpr HawkesAvalancheGovernor(GateConfig cfg = {}) noexcept
        : cfg_(cfg), online_(HawkesParams1D{cfg.mu_ref, cfg.alpha_gov, cfg.beta_gov}, cfg.ewma_alpha) {}

    void reset(double t0 = 0.0) noexcept {
        online_.reset(t0);
        queue_ = 0.0;
        last_t_ = t0;
        throttles_ = 0;
        overflows_ = 0;
        admitted_work_ = 0.0;
        has_time_ = false;
    }

    constexpr const GateConfig& config() const noexcept { return cfg_; }
    constexpr double queue_depth() const noexcept { return queue_; }
    constexpr uint64_t throttle_count() const noexcept { return throttles_; }
    constexpr uint64_t overflow_count() const noexcept { return overflows_; }
    constexpr uint64_t event_count() const noexcept { return online_.event_count(); }
    constexpr double admitted_work() const noexcept { return admitted_work_; }
    constexpr double last_intensity() const noexcept { return online_.last_intensity(); }
    constexpr double branching_ratio_hat() const noexcept { return online_.branching_ewma(); }

    // Evaluate predictive cluster demand & pacing gate on event arrival at timestamp t.
    // Zero heap allocations, strictly O(1).
    GateDecision admit_or_defer(double t, double work_units = 1.0, double override_n_hat = -1.0) noexcept {
        const double dt = has_time_ ? std::max(0.0, t - last_t_) : 0.0;
        queue_ = std::max(0.0, queue_ - cfg_.service_rate * dt);

        // Compute pre-jump intensity and update exact O(1) recursion.
        const HawkesStep1D step = online_.observe(t);
        const double lam_hat = step.lambda_pre;
        const double n_hat = (override_n_hat >= 0.0) ? override_n_hat : step.branching_ewma;

        last_t_ = t;
        has_time_ = true;

        GateDecision dec{};
        dec.lambda_t = lam_hat;
        dec.n_hat = n_hat;

        // Fail-closed guard when estimated branching ratio approaches supercriticality (n >= 0.99).
        if (n_hat >= kHawkesSupercriticalCap || !std::isfinite(n_hat)) {
            dec.supercritical_fail_closed = true;
            dec.expected_burst = kHawkesMaxBurstSentinel;
            dec.action = GateAction::PaceDefer;
            dec.admit_frac = 0.0;
            dec.wait_ms = std::max(250.0, 1000.0 * work_units / std::max(1e-6, cfg_.service_rate));
            dec.queue_after = queue_;
            ++throttles_;
            return dec;
        }

        const double denom = std::max(1.0 - n_hat, 1.0 - kHawkesSupercriticalCap);
        dec.expected_burst = std::min(kHawkesMaxBurstSentinel, lam_hat / denom);

        const bool triggered =
            (lam_hat > cfg_.lam_thresh) ||
            (n_hat > cfg_.n_thresh && lam_hat > 0.65 * cfg_.lam_thresh);

        if (triggered) {
            ++throttles_;
            double frac = std::min(0.30, (0.65 * cfg_.service_rate) / std::max(cfg_.service_rate, lam_hat));
            // Enforce queue safety ceiling if close to Q_crit.
            const double headroom = std::max(0.0, cfg_.q_crit - queue_);
            if (frac * work_units > headroom) {
                frac = (work_units > 0.0) ? (headroom / work_units) : 0.0;
            }
            const double admitted = frac * work_units;
            queue_ += admitted;
            admitted_work_ += admitted;
            dec.action = GateAction::PaceDefer;
            dec.admit_frac = frac;
            dec.wait_ms = 1000.0 * (work_units - admitted) / std::max(1e-6, cfg_.service_rate);
        } else {
            // Even when untriggered, protect Q_crit against extreme instantaneous spikes.
            if (queue_ + work_units > cfg_.q_crit) {
                ++throttles_;
                const double headroom = std::max(0.0, cfg_.q_crit - queue_);
                const double frac = (work_units > 0.0) ? std::clamp(headroom / work_units, 0.0, 1.0) : 0.0;
                const double admitted = frac * work_units;
                queue_ += admitted;
                admitted_work_ += admitted;
                dec.action = GateAction::PaceDefer;
                dec.admit_frac = frac;
                dec.wait_ms = 1000.0 * (work_units - admitted) / std::max(1e-6, cfg_.service_rate);
            } else {
                queue_ += work_units;
                admitted_work_ += work_units;
                dec.action = GateAction::Admit;
                dec.admit_frac = 1.0;
                dec.wait_ms = 0.0;
            }
        }
        dec.queue_after = queue_;
        if (queue_ > cfg_.q_crit + 1e-12) ++overflows_;
        return dec;
    }

private:
    GateConfig cfg_{};
    HawkesOnline1D online_{};
    double queue_ = 0.0;
    double last_t_ = 0.0;
    double admitted_work_ = 0.0;
    uint64_t throttles_ = 0;
    uint64_t overflows_ = 0;
    bool has_time_ = false;
};

// ============================================================================
// Pillar 2 — V22-C Vector-Valued Blackwell Approachability 4D Multi-SLA Controller
// ============================================================================

inline constexpr std::size_t kBwNumActions = 6;
inline constexpr std::size_t kBwNumRegimes = 4;
inline constexpr std::size_t kBwDim = 4;
inline constexpr double kBwDefaultSafetyDelta = 0.04;

// 4D Core v8 :4481 SLA Target Polytope S = {g in R^4 : g_i <= 0}:
//   coord 0: TTFT <= 120.0 ms         -> g0 = (TTFT - 120.0) / 40.0
//   coord 1: agg_tps >= 161.44 tok/s  -> g1 = (161.44 - tps) / 40.0
//   coord 2: T_junc <= 85.0 C         -> g2 = (T_junc - 85.0) / 10.0
//   coord 3: cache_hit >= 60.0 %      -> g3 = (60.0 - hit) / 20.0
inline constexpr std::array<double, kBwDim> kSlaTargets{{120.0, 161.44, 85.0, 60.0}};
inline constexpr std::array<double, kBwDim> kSlaScales{{40.0, 40.0, 10.0, 20.0}};

inline constexpr std::array<const char*, kBwNumActions> kBwActionNames{{
    "A0_FAST_PREFILL_PREEMPT",
    "A1_MAX_BATCH4_TURBO",
    "A2_THERMAL_POWERCAP_ECO",
    "A3_PREFIX_RING_PIN_PRO7",
    "A4_BALANCED_B4_COALESCE",
    "A5_SPILL_SHIELD_HYBRID",
}};

inline constexpr std::array<const char*, kBwNumRegimes> kBwRegimeNames{{
    "Y0_128K_REASONING_BURST",
    "Y1_COLD_PROMPT_FLOOD",
    "Y2_THERMAL_SPIKE",
    "Y3_PRO7_SPILL_STORM",
}};

inline constexpr const char* action_name(int idx) noexcept {
    if (idx < 0 || static_cast<std::size_t>(idx) >= kBwNumActions) return "UNKNOWN";
    return kBwActionNames[static_cast<std::size_t>(idx)];
}

// Physical payoff table (TTFT_ms, agg_tps, T_junc_C, cache_hit_pct) anchored to W143 silicon.
inline constexpr std::array<std::array<std::array<double, kBwDim>, kBwNumRegimes>, kBwNumActions>
    kPhysicalPayoffs{{
        // A0_FAST_PREFILL_PREEMPT
        {{
            {{92.0, 152.0, 81.5, 68.0}},
            {{96.0, 156.0, 80.0, 63.0}},
            {{88.0, 154.0, 83.5, 70.0}},
            {{98.0, 150.0, 81.0, 66.0}},
        }},
        // A1_MAX_BATCH4_TURBO
        {{
            {{156.0, 186.0, 88.5, 64.0}},
            {{142.0, 190.0, 87.0, 56.0}},
            {{138.0, 182.0, 92.5, 66.0}},
            {{162.0, 178.0, 89.0, 58.0}},
        }},
        // A2_THERMAL_POWERCAP_ECO
        {{
            {{108.0, 146.0, 75.5, 66.0}},
            {{104.0, 150.0, 74.5, 62.0}},
            {{110.0, 144.0, 77.5, 65.0}},
            {{114.0, 145.0, 76.0, 64.0}},
        }},
        // A3_PREFIX_RING_PIN_PRO7
        {{
            {{134.0, 164.0, 81.5, 82.0}},
            {{118.0, 166.0, 80.5, 76.0}},
            {{122.0, 162.0, 83.5, 80.0}},
            {{140.0, 158.0, 82.0, 78.0}},
        }},
        // A4_BALANCED_B4_COALESCE
        {{
            {{134.0, 163.0, 84.5, 62.0}},
            {{114.0, 166.0, 83.5, 49.0}},
            {{116.0, 164.0, 88.8, 63.0}},
            {{128.0, 152.0, 85.2, 56.0}},
        }},
        // A5_SPILL_SHIELD_HYBRID
        {{
            {{106.0, 170.0, 82.5, 58.0}},
            {{104.0, 174.0, 81.5, 45.0}},
            {{108.0, 168.0, 84.0, 60.0}},
            {{110.0, 166.0, 82.5, 59.0}},
        }},
    }};

inline constexpr std::array<double, kBwDim> phys_to_norm(
    const std::array<double, kBwDim>& phys) noexcept {
    return {{
        (phys[0] - kSlaTargets[0]) / kSlaScales[0],
        (kSlaTargets[1] - phys[1]) / kSlaScales[1],
        (phys[2] - kSlaTargets[2]) / kSlaScales[2],
        (kSlaTargets[3] - phys[3]) / kSlaScales[3],
    }};
}

inline constexpr std::array<std::array<std::array<double, kBwDim>, kBwNumRegimes>, kBwNumActions>
build_norm_payoffs() noexcept {
    std::array<std::array<std::array<double, kBwDim>, kBwNumRegimes>, kBwNumActions> out{};
    for (std::size_t a = 0; a < kBwNumActions; ++a) {
        for (std::size_t y = 0; y < kBwNumRegimes; ++y) {
            out[a][y] = phys_to_norm(kPhysicalPayoffs[a][y]);
        }
    }
    return out;
}

inline constexpr auto kNormPayoffs = build_norm_payoffs();

inline constexpr std::array<double, kBwDim> project_polytope_S(
    const std::array<double, kBwDim>& g,
    double margin = 0.0) noexcept {
    const double cap = -margin;
    return {{
        (g[0] < cap) ? g[0] : cap,
        (g[1] < cap) ? g[1] : cap,
        (g[2] < cap) ? g[2] : cap,
        (g[3] < cap) ? g[3] : cap,
    }};
}

inline double dist_to_S(const std::array<double, kBwDim>& g, double margin = 0.0) noexcept {
    const auto p = project_polytope_S(g, margin);
    double s = 0.0;
    for (std::size_t i = 0; i < kBwDim; ++i) {
        const double d = g[i] - p[i];
        s += d * d;
    }
    return std::sqrt(s);
}

inline double max_payoff_norm_D() noexcept {
    double best = 0.0;
    for (std::size_t a = 0; a < kBwNumActions; ++a) {
        for (std::size_t y = 0; y < kBwNumRegimes; ++y) {
            double s = 0.0;
            for (std::size_t i = 0; i < kBwDim; ++i) {
                s += kNormPayoffs[a][y][i] * kNormPayoffs[a][y][i];
            }
            if (s > best) best = s;
        }
    }
    return std::sqrt(best);
}

struct MinimaxResult6x4 {
    std::array<double, kBwNumActions> p{};
    std::array<double, kBwNumRegimes> q_dual{};
    double value = 0.0;
    double duality_gap = 0.0;
    int pivots = 0;
};

// Exact zero-heap 6x4 minimax simplex solver (5 x 11 fixed stack tableau, ZERO artificial vars).
// Uses Dantzig entering rule with Bland fallback after 8 pivots to guarantee both <= 6 typical
// pivots and strict anti-cycling termination with duality gap < 1e-12.
inline MinimaxResult6x4 solve_minimax_zero_sum_6x4(
    const std::array<std::array<double, kBwNumRegimes>, kBwNumActions>& M) noexcept {
    constexpr std::size_t n_a = kBwNumActions;   // 6
    constexpr std::size_t n_y = kBwNumRegimes;   // 4
    constexpr std::size_t n_vars = n_a + n_y;    // 10
    constexpr std::size_t n_cols = n_vars + 1;   // 11
    constexpr std::size_t n_rows = n_y + 1;      // 5

    double min_m = M[0][0];
    for (std::size_t a = 0; a < n_a; ++a) {
        for (std::size_t y = 0; y < n_y; ++y) {
            if (M[a][y] < min_m) min_m = M[a][y];
        }
    }
    const double shift = -min_m + 1.0;  // guarantees M[a][y] + shift >= 1.0 > 0

    std::array<std::array<double, n_cols>, n_rows> tab{};
    for (std::size_t y = 0; y < n_y; ++y) {
        for (std::size_t a = 0; a < n_a; ++a) {
            tab[y][a] = M[a][y] + shift;
        }
        tab[y][n_a + y] = 1.0;
        tab[y][n_vars] = 1.0;
    }
    for (std::size_t a = 0; a < n_a; ++a) {
        tab[n_y][a] = -1.0;
    }

    std::array<std::size_t, n_y> basis{};
    for (std::size_t y = 0; y < n_y; ++y) basis[y] = n_a + y;

    int pivots = 0;
    for (int iter = 0; iter < 64; ++iter) {
        std::size_t enter = n_vars;
        if (iter < 8) {
            // Steepest reduced cost (Dantzig) for minimal pivot count (typically <= 4-6).
            double best_rc = -1e-12;
            for (std::size_t c = 0; c < n_vars; ++c) {
                if (tab[n_y][c] < best_rc) {
                    best_rc = tab[n_y][c];
                    enter = c;
                }
            }
        } else {
            // Bland's rule anti-cycling fallback.
            for (std::size_t c = 0; c < n_vars; ++c) {
                if (tab[n_y][c] < -1e-12) {
                    enter = c;
                    break;
                }
            }
        }
        if (enter == n_vars) break;

        std::size_t leave = n_y;
        double min_ratio = std::numeric_limits<double>::infinity();
        for (std::size_t r = 0; r < n_y; ++r) {
            const double a_re = tab[r][enter];
            if (a_re > 1e-12) {
                const double ratio = tab[r][n_vars] / a_re;
                if (leave == n_y ||
                    ratio < min_ratio - 1e-14 ||
                    (std::abs(ratio - min_ratio) <= 1e-14 && basis[r] < basis[leave])) {
                    min_ratio = ratio;
                    leave = r;
                }
            }
        }
        if (leave == n_y) break;

        const double inv_p = 1.0 / tab[leave][enter];
        auto& t_leave = tab[leave];
        for (std::size_t c = 0; c < n_cols; ++c) t_leave[c] *= inv_p;
        for (std::size_t r = 0; r < n_rows; ++r) {
            if (r == leave) continue;
            const double fac = tab[r][enter];
            if (fac != 0.0) {
                auto& t_r = tab[r];
                for (std::size_t c = 0; c < n_cols; ++c) {
                    t_r[c] -= fac * t_leave[c];
                }
            }
        }
        basis[leave] = enter;
        ++pivots;
    }

    std::array<double, n_a> q{};
    for (std::size_t r = 0; r < n_y; ++r) {
        if (basis[r] < n_a) {
            q[basis[r]] = std::max(0.0, tab[r][n_vars]);
        }
    }
    double sum_q = 0.0;
    for (std::size_t a = 0; a < n_a; ++a) sum_q += q[a];

    MinimaxResult6x4 res{};
    res.pivots = pivots;
    if (sum_q > 0.0) {
        const double inv_sq = 1.0 / sum_q;
        for (std::size_t a = 0; a < n_a; ++a) res.p[a] = q[a] * inv_sq;
        res.value = inv_sq - shift;
    } else {
        res.p[0] = 1.0;
        res.value = 0.0;
    }

    double sum_d = 0.0;
    for (std::size_t y = 0; y < n_y; ++y) {
        res.q_dual[y] = std::max(0.0, tab[n_y][n_a + y]);
        sum_d += res.q_dual[y];
    }
    if (sum_d > 0.0) {
        const double inv_sd = 1.0 / sum_d;
        for (std::size_t y = 0; y < n_y; ++y) res.q_dual[y] *= inv_sd;
    } else {
        res.q_dual.fill(0.25);
    }

    // Independent primal/dual gap check (zero-alloc).
    double primal_max = -std::numeric_limits<double>::infinity();
    for (std::size_t y = 0; y < n_y; ++y) {
        double ev = 0.0;
        for (std::size_t a = 0; a < n_a; ++a) ev += res.p[a] * M[a][y];
        if (ev > primal_max) primal_max = ev;
    }
    double dual_min = std::numeric_limits<double>::infinity();
    for (std::size_t a = 0; a < n_a; ++a) {
        double ev = 0.0;
        for (std::size_t y = 0; y < n_y; ++y) ev += res.q_dual[y] * M[a][y];
        if (ev < dual_min) dual_min = ev;
    }
    res.duality_gap = std::abs(primal_max - dual_min);
    return res;
}

inline MinimaxResult6x4 blackwell_direction_solve(
    const std::array<double, kBwDim>& w) noexcept {
    std::array<std::array<double, kBwNumRegimes>, kBwNumActions> M{};
    for (std::size_t a = 0; a < kBwNumActions; ++a) {
        for (std::size_t y = 0; y < kBwNumRegimes; ++y) {
            double s = 0.0;
            for (std::size_t i = 0; i < kBwDim; ++i) {
                s += w[i] * kNormPayoffs[a][y][i];
            }
            M[a][y] = s;
        }
    }
    return solve_minimax_zero_sum_6x4(M);
}

struct BlackwellStepDecision {
    std::array<double, kBwNumActions> p{};
    std::array<double, kBwDim> g_prev{};
    std::array<double, kBwDim> theta{};  // g_prev - proj_{S_delta}(g_prev)
    double theta_norm = 0.0;
    double dist_to_S = 0.0;
    double dist_to_Sdelta = 0.0;
    double worst_sla_margin = 0.0;
    double minimax_value = 0.0;
    double duality_gap = 0.0;
    int recommended_profile = 0;
    int pivots = 0;
};

class BlackwellController4D {
public:
    explicit constexpr BlackwellController4D(double safety_delta = kBwDefaultSafetyDelta) noexcept
        : safety_delta_(safety_delta) {}

    void reset() noexcept {
        g_sum_.fill(0.0);
        phys_sum_.fill(0.0);
        steps_ = 0;
        last_decision_ = {};
    }

    constexpr double safety_delta() const noexcept { return safety_delta_; }
    constexpr uint64_t steps() const noexcept { return steps_; }
    constexpr const std::array<double, kBwDim>& g_sum() const noexcept { return g_sum_; }
    constexpr const std::array<double, kBwDim>& phys_sum() const noexcept { return phys_sum_; }
    constexpr const BlackwellStepDecision& last_decision() const noexcept { return last_decision_; }

    std::array<double, kBwDim> current_g_avg() const noexcept {
        if (steps_ == 0) return {{0.0, 0.0, 0.0, 0.0}};
        const double inv_t = 1.0 / static_cast<double>(steps_);
        return {{g_sum_[0] * inv_t, g_sum_[1] * inv_t, g_sum_[2] * inv_t, g_sum_[3] * inv_t}};
    }

    std::array<double, kBwDim> current_phys_avg() const noexcept {
        if (steps_ == 0) return {{0.0, 0.0, 0.0, 0.0}};
        const double inv_t = 1.0 / static_cast<double>(steps_);
        return {{
            phys_sum_[0] * inv_t,
            phys_sum_[1] * inv_t,
            phys_sum_[2] * inv_t,
            phys_sum_[3] * inv_t,
        }};
    }

    // Zero-alloc Blackwell steering step: solves exact 6x4 minimax LP along outward normal theta_t.
    BlackwellStepDecision decide() noexcept {
        const auto g_prev = current_g_avg();
        const auto proj = project_polytope_S(g_prev, safety_delta_);
        std::array<double, kBwDim> theta{};
        double norm_sq = 0.0;
        for (std::size_t i = 0; i < kBwDim; ++i) {
            theta[i] = g_prev[i] - proj[i];
            norm_sq += theta[i] * theta[i];
        }
        const double w_norm = std::sqrt(norm_sq);

        MinimaxResult6x4 sol{};
        if (w_norm <= 1e-12) {
            // Strictly inside S_delta: protect the coordinate with smallest headroom.
            std::size_t idx_max = 0;
            for (std::size_t i = 1; i < kBwDim; ++i) {
                if (g_prev[i] > g_prev[idx_max]) idx_max = i;
            }
            std::array<double, kBwDim> w_soft{{0.05, 0.05, 0.05, 0.05}};
            w_soft[idx_max] = 0.85;
            sol = blackwell_direction_solve(w_soft);
        } else {
            const double inv_w = 1.0 / w_norm;
            std::array<double, kBwDim> w_unit{{
                theta[0] * inv_w,
                theta[1] * inv_w,
                theta[2] * inv_w,
                theta[3] * inv_w,
            }};
            sol = blackwell_direction_solve(w_unit);
        }

        int best_a = 0;
        for (std::size_t a = 1; a < kBwNumActions; ++a) {
            if (sol.p[a] > sol.p[static_cast<std::size_t>(best_a)]) {
                best_a = static_cast<int>(a);
            }
        }
        double worst_margin = -g_prev[0];
        for (std::size_t i = 1; i < kBwDim; ++i) {
            worst_margin = std::min(worst_margin, -g_prev[i]);
        }

        last_decision_ = BlackwellStepDecision{
            sol.p,
            g_prev,
            theta,
            w_norm,
            dist_to_S(g_prev, 0.0),
            w_norm,
            worst_margin,
            sol.value,
            sol.duality_gap,
            best_a,
            sol.pivots,
        };
        return last_decision_;
    }

    void observe(const std::array<double, kBwDim>& phys_obs,
                 const std::array<double, kBwDim>& norm_obs) noexcept {
        for (std::size_t i = 0; i < kBwDim; ++i) {
            phys_sum_[i] += phys_obs[i];
            g_sum_[i] += norm_obs[i];
        }
        ++steps_;
    }

    void observe_physical(const std::array<double, kBwDim>& phys_obs) noexcept {
        observe(phys_obs, phys_to_norm(phys_obs));
    }

private:
    double safety_delta_ = kBwDefaultSafetyDelta;
    std::array<double, kBwDim> g_sum_{};
    std::array<double, kBwDim> phys_sum_{};
    uint64_t steps_ = 0;
    BlackwellStepDecision last_decision_{};
};

// ============================================================================
// Pillar 3 — Opt-In Lock-Free Advisory Telemetry Snapshot for /api/stats
// ============================================================================

struct LiveGovSnapshot {
    bool enabled = false;
    double lambda_t = 0.0;
    double branching_ratio_hat = 0.0;
    uint64_t avalanche_throttles = 0;
    uint64_t events_seen = 0;
    bool supercritical_fail_closed = false;
    double dist_to_sla = 0.0;
    int recommended_profile = 0;
    double worst_sla_margin = 0.0;
};

struct LiveGovState {
    std::atomic<bool> enabled{false};
    std::atomic<double> lambda_t{0.0};
    std::atomic<double> branching_ratio_hat{0.0};
    std::atomic<uint64_t> avalanche_throttles{0};
    std::atomic<uint64_t> events_seen{0};
    std::atomic<bool> supercritical_fail_closed{false};
    std::atomic<double> dist_to_sla{0.0};
    std::atomic<int> recommended_profile{0};
    std::atomic<double> worst_sla_margin{0.0};

    void set_enabled(bool on) noexcept {
        enabled.store(on, std::memory_order_relaxed);
    }

    void publish_hawkes(const GateDecision& dec, uint64_t total_events, uint64_t total_throttles) noexcept {
        lambda_t.store(dec.lambda_t, std::memory_order_relaxed);
        branching_ratio_hat.store(dec.n_hat, std::memory_order_relaxed);
        avalanche_throttles.store(total_throttles, std::memory_order_relaxed);
        events_seen.store(total_events, std::memory_order_relaxed);
        supercritical_fail_closed.store(dec.supercritical_fail_closed, std::memory_order_relaxed);
    }

    void publish_blackwell(const BlackwellStepDecision& dec) noexcept {
        dist_to_sla.store(dec.dist_to_S, std::memory_order_relaxed);
        recommended_profile.store(dec.recommended_profile, std::memory_order_relaxed);
        worst_sla_margin.store(dec.worst_sla_margin, std::memory_order_relaxed);
    }

    LiveGovSnapshot snapshot() const noexcept {
        return LiveGovSnapshot{
            enabled.load(std::memory_order_relaxed),
            lambda_t.load(std::memory_order_relaxed),
            branching_ratio_hat.load(std::memory_order_relaxed),
            avalanche_throttles.load(std::memory_order_relaxed),
            events_seen.load(std::memory_order_relaxed),
            supercritical_fail_closed.load(std::memory_order_relaxed),
            dist_to_sla.load(std::memory_order_relaxed),
            recommended_profile.load(std::memory_order_relaxed),
            worst_sla_margin.load(std::memory_order_relaxed),
        };
    }
};

inline LiveGovState& live_gov_state() noexcept {
    static LiveGovState s{};
    return s;
}

}  // namespace hf::nemochonk::w147c
