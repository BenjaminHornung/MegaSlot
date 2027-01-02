#pragma once

// Wave-151-C ([Helium #32]) — Header-only ISO C++20, zero-dependency, 0% GPU.
//
// Three pillars:
//   1. N112-Z36 GP_MATERN52_EI: Exact isotropic/ARD Matérn-5/2 3D Gaussian
//      Process Bayesian online auto-tuner for (M, global_cap, T_reset) with
//      Cholesky LL^T + adaptive jitter, exact Expected Improvement EI(x) with
//      sigma->0 guard, and hardware-safety feasibility mask (Zero-TTM-Cliff
//      T_reset >= 32 MiB, global_cap <= 64, M in [8, 16]).
//   2. N112-Z36 SYS_RESAMPLE_PF(256): Fixed-size 256-particle state-space
//      filter tracking bimodal OCuLink regime {nominal_330us, glitch_2400us}
//      + continuous latency with log-space weight updates, ESS < N/2 trigger,
//      exact Kitagawa (1996) O(N) systematic resampling, zero heap allocs in
//      hot step(), plus LinearKalman1D baseline & degeneracy diagnostics.
//   3. N113-H213 RCU_CAPPED_128C_256H: Bounded-DMA 2-tier SPLIT(1.00, 0.90) +
//      adaptive spike-downshift SPLIT_AW(0.90, 0.50) HotPerm swapper over
//      28x512 = 14,336 experts, zero-<regex> JSON loader, hard per-epoch caps
//      (<=128 cold + <=256 hot -> <=19.29 ms DDR5 / <=84.18 ms NVMe), fail-
//      closed uncapped SLA check, and epoch-tagged double-buffered RCU table
//      proving 0 RAW / 0 UAF across concurrent readers.
//
// Strictly ISO C++20: zero <regex>, zero __int128, zero HIP/CUDA deps.

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace w151c {

// =============================================================================
// Shared deterministic PRNG (SplitMix64) & math helpers
// =============================================================================

struct SplitMix64 {
    uint64_t state;

    explicit constexpr SplitMix64(uint64_t seed = 0x9E3779B97F4A7C15ULL) noexcept
        : state(seed) {}

    constexpr uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    // Uniform in [0, 1).
    double uniform01() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    // Paired Box-Muller standard normal N(0, 1) without extra heap state.
    double normal01() noexcept {
        if (has_spare) {
            has_spare = false;
            return spare;
        }
        double u1 = uniform01();
        if (u1 < 1e-15) u1 = 1e-15;
        const double u2 = uniform01();
        const double r = std::sqrt(-2.0 * std::log(u1));
        const double theta = 2.0 * kPi * u2;
        spare = r * std::sin(theta);
        has_spare = true;
        return r * std::cos(theta);
    }

    static constexpr double kPi = 3.14159265358979323846;

private:
    bool has_spare = false;
    double spare = 0.0;
};

inline constexpr double kSqrt2 = 1.41421356237309504880;
inline constexpr double kSqrt5 = 2.23606797749978969641;
inline constexpr double kInvSqrt2Pi = 0.39894228040143267794;

inline double normal_pdf(double z) noexcept {
    return kInvSqrt2Pi * std::exp(-0.5 * z * z);
}

inline double normal_cdf(double z) noexcept {
    return 0.5 * std::erfc(-z / kSqrt2);
}

// =============================================================================
// Pillar 1: N112-Z36 Exact GP_MATERN52_EI 3D Bayesian Online Auto-Tuner
// =============================================================================

struct TunerConfig3D {
    double M = 12.0;           // Speculation / batch tuning knob [8, 16]
    double global_cap = 32.0;  // Global cap [16, 64]
    double T_reset = 44.0;     // Reset threshold in MiB [32, 64] (Zero-TTM-Cliff >= 32)
};

struct DomainBounds3D {
    double m_lo = 8.0;
    double m_hi = 16.0;
    double cap_lo = 16.0;
    double cap_hi = 64.0;
    double treset_lo = 32.0;
    double treset_hi = 64.0;

    // Hardware safety limits (may be tighter or equal to domain bounds).
    double min_safe_treset_mib = 32.0;
    double max_safe_global_cap = 64.0;

    bool is_feasible(const TunerConfig3D& c) const noexcept {
        if (!std::isfinite(c.M) || !std::isfinite(c.global_cap) || !std::isfinite(c.T_reset)) {
            return false;
        }
        if (c.T_reset < min_safe_treset_mib) return false;
        if (c.global_cap > max_safe_global_cap) return false;
        if (c.M < m_lo || c.M > m_hi) return false;
        if (c.global_cap < cap_lo || c.global_cap > cap_hi) return false;
        if (c.T_reset < treset_lo || c.T_reset > treset_hi) return false;
        return true;
    }

    std::array<double, 3> to_unit(const TunerConfig3D& c) const noexcept {
        return {
            (c.M - m_lo) / (m_hi - m_lo),
            (c.global_cap - cap_lo) / (cap_hi - cap_lo),
            (c.T_reset - treset_lo) / (treset_hi - treset_lo),
        };
    }

    TunerConfig3D from_unit(const std::array<double, 3>& u) const noexcept {
        return {
            m_lo + u[0] * (m_hi - m_lo),
            cap_lo + u[1] * (cap_hi - cap_lo),
            treset_lo + u[2] * (treset_hi - treset_lo),
        };
    }
};

enum class KernelKind : uint8_t {
    Matern52 = 0,
    Rbf = 1,
};

struct GpHyperparams3D {
    std::array<double, 3> lengthscales = {0.35, 0.35, 0.35};  // ARD lengthscales in unit cube
    double signal_var = 1.0;                                  // sigma_f^2
    double noise_var = 1e-6;                                  // sigma_n^2
    KernelKind kernel = KernelKind::Matern52;
};

struct GpPrediction {
    double mean = 0.0;
    double variance = 0.0;
    double stddev = 0.0;
};

struct EiProposal {
    TunerConfig3D config{};
    std::array<double, 3> unit{};
    GpPrediction pred{};
    double ei = 0.0;
    bool feasible = false;
};

inline double kernel_eval_3d(
    const std::array<double, 3>& a,
    const std::array<double, 3>& b,
    const GpHyperparams3D& hp) noexcept
{
    double r2 = 0.0;
    for (std::size_t d = 0; d < 3; ++d) {
        const double inv_l = 1.0 / std::max(hp.lengthscales[d], 1e-9);
        const double diff = (a[d] - b[d]) * inv_l;
        r2 += diff * diff;
    }
    if (hp.kernel == KernelKind::Rbf) {
        return hp.signal_var * std::exp(-0.5 * r2);
    }
    const double r = std::sqrt(r2);
    const double s5r = kSqrt5 * r;
    return hp.signal_var * (1.0 + s5r + (5.0 / 3.0) * r2) * std::exp(-s5r);
}

// Exact Expected Improvement for maximization with sigma -> 0 safety guard.
inline double expected_improvement(double mu, double sigma, double f_best, double xi = 0.01) noexcept {
    if (!std::isfinite(mu) || !std::isfinite(sigma) || !std::isfinite(f_best)) {
        return 0.0;
    }
    const double delta = mu - f_best - xi;
    if (sigma <= 1e-12) {
        return delta > 0.0 ? delta : 0.0;
    }
    const double z = delta / sigma;
    if (z < -38.0) return 0.0;
    if (z > 38.0) return delta;
    const double ei = delta * normal_cdf(z) + sigma * normal_pdf(z);
    return ei > 0.0 ? ei : 0.0;
}

template <std::size_t MaxObs = 64>
class GpMatern52AutoTuner {
public:
    static constexpr std::size_t kMaxObs = MaxObs;

    explicit GpMatern52AutoTuner(
        DomainBounds3D bounds = {},
        GpHyperparams3D hp = {},
        double xi = 0.01,
        uint64_t seed = 0xC0FFEE52151CULL) noexcept
        : bounds_(bounds), hp_(hp), xi_(xi), rng_(seed) {}

    void reset(uint64_t seed = 0xC0FFEE52151CULL) noexcept {
        n_ = 0;
        fitted_ = false;
        y_mean_ = 0.0;
        y_std_ = 1.0;
        best_y_ = -std::numeric_limits<double>::infinity();
        best_cfg_ = {};
        last_jitter_ = 0.0;
        log_marginal_lik_ = -std::numeric_limits<double>::infinity();
        rng_ = SplitMix64(seed);
    }

    const DomainBounds3D& bounds() const noexcept { return bounds_; }
    const GpHyperparams3D& hyperparams() const noexcept { return hp_; }
    std::size_t num_obs() const noexcept { return n_; }
    double best_y() const noexcept { return best_y_; }
    const TunerConfig3D& best_config() const noexcept { return best_cfg_; }
    double last_jitter() const noexcept { return last_jitter_; }
    double log_marginal_likelihood() const noexcept { return log_marginal_lik_; }

    void set_hyperparams(const GpHyperparams3D& hp) noexcept {
        hp_ = hp;
        fitted_ = false;
    }

    bool is_feasible(const TunerConfig3D& cfg) const noexcept {
        return bounds_.is_feasible(cfg);
    }

    // Fail-closed: rejects infeasible or capacity-exceeding observations.
    bool observe(const TunerConfig3D& cfg, double y) noexcept {
        if (n_ >= kMaxObs || !bounds_.is_feasible(cfg) || !std::isfinite(y)) {
            return false;
        }
        x_[n_] = bounds_.to_unit(cfg);
        y_[n_] = y;
        if (y > best_y_) {
            best_y_ = y;
            best_cfg_ = cfg;
        }
        ++n_;
        fitted_ = false;
        return true;
    }

    // Exact GP fit on raw (unstandardized) y values; ideal for direct algebraic
    // verification against dense Gaussian elimination.
    bool fit_raw() noexcept {
        return fit_impl(false);
    }

    // Exact GP fit on standardized z = (y - mean) / std for optimal BO conditioning.
    bool fit_standardized() noexcept {
        return fit_impl(true);
    }

    // Lightweight empirical-Bayes hyperparameter optimization using exact
    // closed-form profile MLE for signal variance sigma_f^2 = (z^T K^-1 z) / n
    // over a fixed deterministic isotropic + ARD coordinate sweep, regularized
    // by a weak log-normal lengthscale prior that prevents small-sample collapse.
    bool fit_mle_fast() noexcept {
        if (n_ < 3) {
            return fit_standardized();
        }
        standardized_ = true;
        compute_y_stats();

        static constexpr std::array<double, 7> kEllGrid = {
            0.22, 0.32, 0.45, 0.62, 0.85, 1.15, 1.55
        };
        static constexpr std::array<double, 2> kNuggetGrid = {1e-6, 1e-4};

        GpHyperparams3D best_hp = hp_;
        double best_score = -std::numeric_limits<double>::infinity();

        auto eval_cand = [&](GpHyperparams3D cand) noexcept {
            // Evaluate unit-signal kernel matrix K_unit + nugget * I, then solve
            // exact closed-form profile MLE: sigma_f^2 = (z^T K_unit^-1 z) / n.
            cand.signal_var = 1.0;
            std::array<std::array<double, kMaxObs>, kMaxObs> L{};
            double jitter = 0.0;
            if (!cholesky_with_jitter(cand, L, jitter)) return;

            std::array<double, kMaxObs> tmp{};
            double log_det_half = 0.0;
            double data_fit = 0.0;
            for (std::size_t i = 0; i < n_; ++i) {
                double s = (y_[i] - y_mean_) / y_std_;
                for (std::size_t j = 0; j < i; ++j) s -= L[i][j] * tmp[j];
                const double ti = s / L[i][i];
                tmp[i] = ti;
                data_fit += ti * ti;
                log_det_half += std::log(L[i][i]);
            }
            const double dn = static_cast<double>(n_);
            const double sf_mle = std::clamp(data_fit / dn, 0.05, 16.0);
            const double lml = -0.5 * (data_fit / sf_mle)
                             - 0.5 * dn * std::log(sf_mle)
                             - log_det_half
                             - 0.5 * dn * std::log(2.0 * SplitMix64::kPi);
            // Weak MAP prior preventing lengthscale collapse when n is small.
            double prior = 0.0;
            for (std::size_t d = 0; d < 3; ++d) {
                const double lp = std::log(cand.lengthscales[d] / 0.55);
                prior -= 0.5 * (lp * lp) / (0.65 * 0.65);
            }
            const double score = lml + prior;
            if (std::isfinite(score) && score > best_score) {
                best_score = score;
                cand.signal_var = sf_mle;
                cand.noise_var = cand.noise_var * sf_mle;
                best_hp = cand;
            }
        };

        // Isotropic coarse search.
        for (double ell : kEllGrid) {
            for (double nug : kNuggetGrid) {
                GpHyperparams3D cand = hp_;
                cand.lengthscales = {ell, ell, ell};
                cand.noise_var = nug;
                eval_cand(cand);
            }
        }

        // Single ARD coordinate refinement pass around best isotropic point.
        const double base_nug = std::clamp(best_hp.noise_var / std::max(best_hp.signal_var, 1e-6), 1e-7, 1e-3);
        for (std::size_t d = 0; d < 3; ++d) {
            const double base = best_hp.lengthscales[d];
            static constexpr std::array<double, 2> kMult = {0.72, 1.38};
            for (double m : kMult) {
                GpHyperparams3D cand = best_hp;
                cand.lengthscales[d] = std::clamp(base * m, 0.18, 2.5);
                cand.noise_var = base_nug;
                eval_cand(cand);
            }
        }

        hp_ = best_hp;
        return fit_impl(true);
    }

    GpPrediction predict_unit(const std::array<double, 3>& u) const noexcept {
        GpPrediction out{};
        if (!fitted_ || n_ == 0) {
            out.mean = y_mean_;
            const double raw_var = hp_.signal_var * (standardized_ ? y_std_ * y_std_ : 1.0);
            out.variance = std::max(0.0, raw_var);
            out.stddev = std::sqrt(out.variance);
            return out;
        }

        std::array<double, kMaxObs> kstar{};
        for (std::size_t i = 0; i < n_; ++i) {
            kstar[i] = kernel_eval_3d(x_[i], u, hp_);
        }

        double mu_norm = 0.0;
        for (std::size_t i = 0; i < n_; ++i) {
            mu_norm += kstar[i] * alpha_[i];
        }

        // Solve L * v = kstar
        std::array<double, kMaxObs> v{};
        double v_norm2 = 0.0;
        for (std::size_t i = 0; i < n_; ++i) {
            double s = kstar[i];
            for (std::size_t j = 0; j < i; ++j) {
                s -= L_[i][j] * v[j];
            }
            const double vi = s / L_[i][i];
            v[i] = vi;
            v_norm2 += vi * vi;
        }

        const double kss = kernel_eval_3d(u, u, hp_);
        const double var_norm = std::max(0.0, kss - v_norm2);

        if (standardized_) {
            out.mean = y_mean_ + y_std_ * mu_norm;
            out.variance = (y_std_ * y_std_) * var_norm;
        } else {
            out.mean = mu_norm;
            out.variance = var_norm;
        }
        out.stddev = std::sqrt(std::max(0.0, out.variance));
        return out;
    }

    GpPrediction predict(const TunerConfig3D& cfg) const noexcept {
        return predict_unit(bounds_.to_unit(cfg));
    }

    EiProposal evaluate_ei(const TunerConfig3D& cfg) const noexcept {
        EiProposal p{};
        p.config = cfg;
        p.feasible = bounds_.is_feasible(cfg);
        if (!p.feasible) {
            p.ei = -std::numeric_limits<double>::infinity();
            return p;
        }
        p.unit = bounds_.to_unit(cfg);
        p.pred = predict_unit(p.unit);
        const double xi_scaled = standardized_ ? (xi_ * y_std_) : xi_;
        p.ei = expected_improvement(p.pred.mean, p.pred.stddev, best_y_, xi_scaled);
        return p;
    }

    // Suggest next feasible 3D configuration maximizing exact EI(x).
    // Combines Halton low-discrepancy global candidates + local trust-region
    // perturbations around current best, then runs a tiny coordinate polish.
    EiProposal suggest_next(std::size_t n_global = 256, std::size_t n_local = 64) noexcept {
        if (n_ == 0) {
            EiProposal p{};
            p.unit = {0.5, 0.5, 0.5};
            p.config = bounds_.from_unit(p.unit);
            p.feasible = bounds_.is_feasible(p.config);
            p.ei = 1.0;
            return p;
        }
        if (!fitted_) {
            fit_mle_fast();
        }

        const std::array<double, 3> best_u = bounds_.to_unit(best_cfg_);
        EiProposal best{};
        best.ei = -1.0;
        best.feasible = false;

        auto consider_unit = [&](const std::array<double, 3>& u) noexcept {
            const TunerConfig3D cfg = bounds_.from_unit(u);
            if (!bounds_.is_feasible(cfg)) return;
            const GpPrediction pred = predict_unit(u);
            const double xi_scaled = standardized_ ? (xi_ * y_std_) : xi_;
            const double ei = expected_improvement(pred.mean, pred.stddev, best_y_, xi_scaled);
            if (!best.feasible || ei > best.ei) {
                best.config = cfg;
                best.unit = u;
                best.pred = pred;
                best.ei = ei;
                best.feasible = true;
            }
        };

        // Low-discrepancy Halton sequence (bases 2, 3, 5) shifted by rng offset.
        const std::size_t offset = static_cast<std::size_t>(rng_.next_u64() & 0x3FFU) + 1;
        for (std::size_t i = 0; i < n_global; ++i) {
            const std::size_t idx = offset + i;
            std::array<double, 3> u = {
                halton(idx, 2),
                halton(idx, 3),
                halton(idx, 5),
            };
            consider_unit(u);
        }

        // Local Gaussian perturbations around incumbent best across two scales.
        for (std::size_t i = 0; i < n_local; ++i) {
            const double scale = (i < n_local / 2) ? 0.14 : 0.04;
            std::array<double, 3> u{};
            for (std::size_t d = 0; d < 3; ++d) {
                u[d] = std::clamp(best_u[d] + scale * rng_.normal01(), 0.0, 1.0);
            }
            consider_unit(u);
        }

        // Exact multi-scale coordinate polish around top EI candidate.
        if (best.feasible) {
            std::array<double, 3> cur_u = best.unit;
            static constexpr std::array<double, 4> kSteps = {0.06, 0.02, 0.007, 0.002};
            for (double step : kSteps) {
                for (std::size_t d = 0; d < 3; ++d) {
                    for (int dir : {-1, 1}) {
                        std::array<double, 3> cand = cur_u;
                        cand[d] = std::clamp(cand[d] + dir * step, 0.0, 1.0);
                        const double prev_ei = best.ei;
                        consider_unit(cand);
                        if (best.ei > prev_ei) {
                            cur_u = best.unit;
                        }
                    }
                }
            }
        }

        return best;
    }

    // Exact linear solve check helper: returns K + noise_var * I for testing.
    std::array<std::array<double, kMaxObs>, kMaxObs> build_kernel_matrix() const noexcept {
        std::array<std::array<double, kMaxObs>, kMaxObs> K{};
        for (std::size_t i = 0; i < n_; ++i) {
            for (std::size_t j = 0; j < n_; ++j) {
                K[i][j] = kernel_eval_3d(x_[i], x_[j], hp_);
            }
            K[i][i] += hp_.noise_var + last_jitter_;
        }
        return K;
    }

private:
    static double halton(std::size_t index, std::size_t base) noexcept {
        double f = 1.0;
        double r = 0.0;
        while (index > 0) {
            f /= static_cast<double>(base);
            r += f * static_cast<double>(index % base);
            index /= base;
        }
        return r;
    }

    void compute_y_stats() noexcept {
        if (n_ == 0) {
            y_mean_ = 0.0;
            y_std_ = 1.0;
            return;
        }
        double sum = 0.0;
        for (std::size_t i = 0; i < n_; ++i) sum += y_[i];
        y_mean_ = sum / static_cast<double>(n_);
        double var = 0.0;
        for (std::size_t i = 0; i < n_; ++i) {
            const double d = y_[i] - y_mean_;
            var += d * d;
        }
        var /= static_cast<double>(n_);
        const double sd = std::sqrt(var);
        y_std_ = (sd > 1e-9) ? sd : 1.0;
    }

    bool cholesky_with_jitter(
        const GpHyperparams3D& hp,
        std::array<std::array<double, kMaxObs>, kMaxObs>& L,
        double& used_jitter) const noexcept
    {
        static constexpr std::array<double, 8> kJitters = {
            0.0, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4
        };
        for (double jitter : kJitters) {
            bool ok = true;
            for (std::size_t i = 0; i < n_ && ok; ++i) {
                for (std::size_t j = 0; j <= i; ++j) {
                    double s = kernel_eval_3d(x_[i], x_[j], hp);
                    if (i == j) s += hp.noise_var + jitter;
                    for (std::size_t k = 0; k < j; ++k) {
                        s -= L[i][k] * L[j][k];
                    }
                    if (i == j) {
                        if (!(s > 1e-15)) {
                            ok = false;
                            break;
                        }
                        L[i][j] = std::sqrt(s);
                    } else {
                        L[i][j] = s / L[j][j];
                    }
                }
            }
            if (ok) {
                used_jitter = jitter;
                return true;
            }
        }
        return false;
    }

    bool fit_impl(bool standardize) noexcept {
        if (n_ == 0) return false;
        standardized_ = standardize;
        if (standardized_) {
            compute_y_stats();
        } else {
            y_mean_ = 0.0;
            y_std_ = 1.0;
        }
        if (!cholesky_with_jitter(hp_, L_, last_jitter_)) {
            fitted_ = false;
            return false;
        }

        // Solve L * tmp = y_target
        std::array<double, kMaxObs> tmp{};
        double log_det_half = 0.0;
        for (std::size_t i = 0; i < n_; ++i) {
            double s = standardized_ ? ((y_[i] - y_mean_) / y_std_) : y_[i];
            for (std::size_t j = 0; j < i; ++j) {
                s -= L_[i][j] * tmp[j];
            }
            tmp[i] = s / L_[i][i];
            log_det_half += std::log(L_[i][i]);
        }

        // Solve L^T * alpha = tmp
        double data_fit = 0.0;
        for (std::size_t ii = n_; ii > 0; --ii) {
            const std::size_t i = ii - 1;
            double s = tmp[i];
            for (std::size_t j = i + 1; j < n_; ++j) {
                s -= L_[j][i] * alpha_[j];
            }
            alpha_[i] = s / L_[i][i];
            data_fit += tmp[i] * tmp[i];
        }
        log_marginal_lik_ = -0.5 * data_fit - log_det_half
                          - 0.5 * static_cast<double>(n_) * std::log(2.0 * SplitMix64::kPi);
        fitted_ = true;
        return true;
    }

    DomainBounds3D bounds_{};
    GpHyperparams3D hp_{};
    double xi_ = 0.01;
    SplitMix64 rng_{};

    std::size_t n_ = 0;
    bool fitted_ = false;
    bool standardized_ = true;
    double y_mean_ = 0.0;
    double y_std_ = 1.0;
    double best_y_ = -std::numeric_limits<double>::infinity();
    TunerConfig3D best_cfg_{};
    double last_jitter_ = 0.0;
    double log_marginal_lik_ = -std::numeric_limits<double>::infinity();

    std::array<std::array<double, 3>, kMaxObs> x_{};
    std::array<double, kMaxObs> y_{};
    std::array<std::array<double, kMaxObs>, kMaxObs> L_{};
    std::array<double, kMaxObs> alpha_{};
};

// =============================================================================
// Pillar 2: N112-Z36 SYS_RESAMPLE_PF(256) OCuLink Bimodal-Glitch Particle Filter
// =============================================================================

struct LinearKalman1D {
    double F = 0.92;
    double Q = 1.0;
    double H = 1.0;
    double R = 1.0;
    double x = 0.0;
    double P = 1.0;

    void reset(double x0, double P0) noexcept {
        x = x0;
        P = P0;
    }

    double step(double z) noexcept {
        // Predict
        const double x_pred = F * x;
        const double P_pred = F * P * F + Q;
        // Update
        const double y_innov = z - H * x_pred;
        const double S = H * P_pred * H + R;
        const double K = (P_pred * H) / S;
        x = x_pred + K * y_innov;
        const double kh = 1.0 - K * H;
        P = kh * P_pred * kh + K * R * K;  // Joseph form
        return x;
    }
};

struct ParticleFilterConfig {
    // Hidden OCuLink regimes:
    //   mode 0 = nominal_330us
    //   mode 1 = pcie_contention_glitch_2400us
    double mu_nominal_us = 330.0;
    double mu_glitch_us = 2400.0;

    // Markov regime switching probabilities (stationary glitch ~ 0.08 / (0.08 + 0.45) = 15.1%).
    double p_nom_to_glitch = 0.08;
    double p_glitch_to_nom = 0.45;

    // Regime-conditioned AR(1) mean-reversion + process std.
    double alpha_nominal = 0.35;
    double alpha_glitch = 0.20;
    double proc_std_nominal = 22.0;
    double proc_std_glitch = 160.0;

    // Observation likelihood (Student-t heavy-tail by default; Gaussian if use_gaussian_obs=true).
    double obs_scale_nominal = 28.0;
    double obs_scale_glitch = 180.0;
    double obs_nu = 4.0;
    bool use_gaussian_obs = false;

    // Initial prior probability of glitch mode.
    double init_p_glitch = 0.10;
    double init_std_nominal = 30.0;
    double init_std_glitch = 200.0;

    // Resampling threshold fraction (default ESS < N / 2).
    double ess_resample_ratio = 0.5;
};

struct ParticleFilterEstimate {
    double mean_us = 0.0;
    double std_us = 0.0;
    double p_glitch = 0.0;
    uint8_t map_mode = 0;  // 0 = nominal, 1 = glitch
    double ess = 0.0;
    double weight_sum = 0.0;
    std::size_t unique_active = 0;
    double ess_unique = 0.0;
    bool resampled = false;
};

// Zero-allocation Kitagawa (1996) O(N) systematic resampling.
template <std::size_t N>
inline void systematic_resample_indices(
    const std::array<double, N>& weights,
    double u0_unit,  // in [0, 1)
    std::array<std::size_t, N>& out_indices) noexcept
{
    const double inv_n = 1.0 / static_cast<double>(N);
    const double u_base = std::clamp(u0_unit, 0.0, 1.0 - 1e-15) * inv_n;
    double cdf = weights[0];
    std::size_t i = 0;
    for (std::size_t j = 0; j < N; ++j) {
        const double u = u_base + static_cast<double>(j) * inv_n;
        while (u > cdf && i + 1 < N) {
            ++i;
            cdf += weights[i];
        }
        out_indices[j] = i;
    }
}

// Multinomial resampling helper (O(N log N) or O(N) sorted) for variance comparison.
template <std::size_t N>
inline void multinomial_resample_indices(
    const std::array<double, N>& weights,
    SplitMix64& rng,
    std::array<std::size_t, N>& out_indices) noexcept
{
    for (std::size_t j = 0; j < N; ++j) {
        const double u = rng.uniform01();
        double cdf = weights[0];
        std::size_t i = 0;
        while (u > cdf && i + 1 < N) {
            ++i;
            cdf += weights[i];
        }
        out_indices[j] = i;
    }
}

template <std::size_t N = 256>
class OcuLinkParticleFilter {
public:
    static constexpr std::size_t kNumParticles = N;

    explicit OcuLinkParticleFilter(
        ParticleFilterConfig cfg = {},
        uint64_t seed = 0x5752323536ULL) noexcept
        : cfg_(cfg), rng_(seed)
    {
        reset(seed);
    }

    void reset(uint64_t seed = 0x5752323536ULL) noexcept {
        rng_ = SplitMix64(seed);
        const double inv_n = 1.0 / static_cast<double>(kNumParticles);
        const double log_inv_n = std::log(inv_n);
        for (std::size_t i = 0; i < kNumParticles; ++i) {
            const uint8_t m = (rng_.uniform01() < cfg_.init_p_glitch) ? 1U : 0U;
            mode_[i] = m;
            if (m == 0U) {
                x_[i] = cfg_.mu_nominal_us + cfg_.init_std_nominal * rng_.normal01();
            } else {
                x_[i] = cfg_.mu_glitch_us + cfg_.init_std_glitch * rng_.normal01();
            }
            w_[i] = inv_n;
            log_w_[i] = log_inv_n;
        }
        resample_count_ = 0;
    }

    const ParticleFilterConfig& config() const noexcept { return cfg_; }
    std::size_t resample_count() const noexcept { return resample_count_; }
    const std::array<double, kNumParticles>& weights() const noexcept { return w_; }
    const std::array<double, kNumParticles>& states() const noexcept { return x_; }
    const std::array<uint8_t, kNumParticles>& modes() const noexcept { return mode_; }

    // Hot step(): STRICTLY ZERO heap allocations!
    // Pass compute_diag=true only when monitoring clone degeneracy (adds O(N log N) sort).
    ParticleFilterEstimate step(double observed_latency_us, bool compute_diag = false) noexcept {
        double max_log_w = -std::numeric_limits<double>::infinity();
        const double inv_nu = 1.0 / std::max(cfg_.obs_nu, 1e-6);
        const double t_coef = -0.5 * (cfg_.obs_nu + 1.0);
        const double log_s0 = std::log(std::max(cfg_.obs_scale_nominal, 1e-9));
        const double log_s1 = std::log(std::max(cfg_.obs_scale_glitch, 1e-9));

        // 1. Propagate hidden regime + continuous state, then log-space weight update.
        for (std::size_t i = 0; i < kNumParticles; ++i) {
            const double u_sw = rng_.uniform01();
            const uint8_t prev_m = mode_[i];
            uint8_t m = prev_m;
            if (m == 0U) {
                if (u_sw < cfg_.p_nom_to_glitch) m = 1U;
            } else {
                if (u_sw < cfg_.p_glitch_to_nom) m = 0U;
            }
            mode_[i] = m;

            const double eps = rng_.normal01();
            if (m != prev_m) {
                // On discrete regime switch, reset continuous state to new regime's baseline
                // (prevents spurious blend at 1054 us on glitch->nominal or 1986 us on nominal->glitch).
                x_[i] = (m == 0U)
                      ? (cfg_.mu_nominal_us + cfg_.proc_std_nominal * eps)
                      : (cfg_.mu_glitch_us + cfg_.proc_std_glitch * eps);
            } else if (m == 0U) {
                x_[i] = cfg_.alpha_nominal * x_[i]
                      + (1.0 - cfg_.alpha_nominal) * cfg_.mu_nominal_us
                      + cfg_.proc_std_nominal * eps;
            } else {
                x_[i] = cfg_.alpha_glitch * x_[i]
                      + (1.0 - cfg_.alpha_glitch) * cfg_.mu_glitch_us
                      + cfg_.proc_std_glitch * eps;
            }

            const double s = (m == 0U) ? cfg_.obs_scale_nominal : cfg_.obs_scale_glitch;
            const double log_s = (m == 0U) ? log_s0 : log_s1;
            const double z = (observed_latency_us - x_[i]) / std::max(s, 1e-9);
            const double ll = cfg_.use_gaussian_obs
                            ? (-0.5 * z * z - log_s)
                            : (t_coef * std::log1p(z * z * inv_nu) - log_s);
            const double lw = log_w_[i] + ll;
            log_w_[i] = lw;
            if (lw > max_log_w) max_log_w = lw;
        }

        // 2. Numerically stable log-sum-exp normalization (zero underflow).
        double w_sum = 0.0;
        if (!std::isfinite(max_log_w)) {
            const double inv_n = 1.0 / static_cast<double>(kNumParticles);
            const double log_inv_n = std::log(inv_n);
            for (std::size_t i = 0; i < kNumParticles; ++i) {
                w_[i] = inv_n;
                log_w_[i] = log_inv_n;
            }
            w_sum = 1.0;
        } else {
            for (std::size_t i = 0; i < kNumParticles; ++i) {
                const double wi = std::exp(log_w_[i] - max_log_w);
                w_[i] = wi;
                w_sum += wi;
            }
            if (!(w_sum > 0.0) || !std::isfinite(w_sum)) {
                const double inv_n = 1.0 / static_cast<double>(kNumParticles);
                const double log_inv_n = std::log(inv_n);
                for (std::size_t i = 0; i < kNumParticles; ++i) {
                    w_[i] = inv_n;
                    log_w_[i] = log_inv_n;
                }
            } else {
                const double inv_sum = 1.0 / w_sum;
                const double log_norm = max_log_w + std::log(w_sum);
                for (std::size_t i = 0; i < kNumParticles; ++i) {
                    w_[i] *= inv_sum;
                    log_w_[i] -= log_norm;
                }
            }
        }

        // 3. Posterior moments, ESS, and mode probability.
        ParticleFilterEstimate est{};
        double sum_w = 0.0;
        double sum_w2 = 0.0;
        double mean = 0.0;
        double p_glitch = 0.0;
        for (std::size_t i = 0; i < kNumParticles; ++i) {
            const double wi = w_[i];
            sum_w += wi;
            sum_w2 += wi * wi;
            mean += wi * x_[i];
            if (mode_[i] != 0U) p_glitch += wi;
        }
        double var = 0.0;
        for (std::size_t i = 0; i < kNumParticles; ++i) {
            const double d = x_[i] - mean;
            var += w_[i] * d * d;
        }
        est.mean_us = mean;
        est.std_us = std::sqrt(std::max(0.0, var));
        est.p_glitch = p_glitch;
        est.map_mode = (p_glitch >= 0.5) ? 1U : 0U;
        est.ess = (sum_w2 > 0.0) ? (1.0 / sum_w2) : 0.0;
        est.weight_sum = sum_w;

        // 4. Low-variance O(N) Kitagawa systematic resampling when ESS < N/2.
        if (est.ess < cfg_.ess_resample_ratio * static_cast<double>(kNumParticles)) {
            systematic_resample_indices<kNumParticles>(w_, rng_.uniform01(), idx_scratch_);
            for (std::size_t i = 0; i < kNumParticles; ++i) {
                const std::size_t src = idx_scratch_[i];
                x_scratch_[i] = x_[src];
                mode_scratch_[i] = mode_[src];
            }
            const double inv_n = 1.0 / static_cast<double>(kNumParticles);
            const double log_inv_n = std::log(inv_n);
            double rsum = 0.0;
            for (std::size_t i = 0; i < kNumParticles; ++i) {
                x_[i] = x_scratch_[i];
                mode_[i] = mode_scratch_[i];
                w_[i] = inv_n;
                log_w_[i] = log_inv_n;
                rsum += inv_n;
            }
            est.weight_sum = rsum;
            est.resampled = true;
            ++resample_count_;
        }

        // 5. Optional degeneracy diagnostics (unique active states, zero heap allocs).
        if (compute_diag) {
            compute_unique_diagnostics(est.unique_active, est.ess_unique);
        }
        return est;
    }

    void unique_diagnostics(std::size_t& out_unique, double& out_ess_unique) const noexcept {
        compute_unique_diagnostics(out_unique, out_ess_unique);
    }

    // Exact linear-Gaussian step for PF -> KF convergence verification.
    ParticleFilterEstimate step_linear_gaussian(double z, double F, double q_std, double r_std) noexcept {
        double max_log_w = -std::numeric_limits<double>::infinity();
        const double inv_r = 1.0 / std::max(r_std, 1e-9);
        const double log_r = std::log(std::max(r_std, 1e-9));
        for (std::size_t i = 0; i < kNumParticles; ++i) {
            x_[i] = F * x_[i] + q_std * rng_.normal01();
            const double d = (z - x_[i]) * inv_r;
            const double lw = log_w_[i] - 0.5 * d * d - log_r;
            log_w_[i] = lw;
            if (lw > max_log_w) max_log_w = lw;
        }
        double w_sum = 0.0;
        for (std::size_t i = 0; i < kNumParticles; ++i) {
            w_[i] = std::exp(log_w_[i] - max_log_w);
            w_sum += w_[i];
        }
        const double inv_sum = 1.0 / w_sum;
        const double log_norm = max_log_w + std::log(w_sum);
        double mean = 0.0;
        double sum_w2 = 0.0;
        for (std::size_t i = 0; i < kNumParticles; ++i) {
            w_[i] *= inv_sum;
            log_w_[i] -= log_norm;
            mean += w_[i] * x_[i];
            sum_w2 += w_[i] * w_[i];
        }
        double var = 0.0;
        for (std::size_t i = 0; i < kNumParticles; ++i) {
            const double d = x_[i] - mean;
            var += w_[i] * d * d;
        }
        ParticleFilterEstimate est{};
        est.mean_us = mean;
        est.std_us = std::sqrt(std::max(0.0, var));
        est.ess = 1.0 / sum_w2;
        est.weight_sum = 1.0;

        if (est.ess < cfg_.ess_resample_ratio * static_cast<double>(kNumParticles)) {
            systematic_resample_indices<kNumParticles>(w_, rng_.uniform01(), idx_scratch_);
            for (std::size_t i = 0; i < kNumParticles; ++i) {
                x_scratch_[i] = x_[idx_scratch_[i]];
            }
            const double inv_n = 1.0 / static_cast<double>(kNumParticles);
            const double log_inv_n = std::log(inv_n);
            for (std::size_t i = 0; i < kNumParticles; ++i) {
                x_[i] = x_scratch_[i];
                w_[i] = inv_n;
                log_w_[i] = log_inv_n;
            }
            est.resampled = true;
            ++resample_count_;
        }
        return est;
    }

    // Helper for static-parameter degeneracy control (zero jitter).
    void init_constant_grid(double lo, double hi) noexcept {
        const double inv_n = 1.0 / static_cast<double>(kNumParticles);
        const double log_inv_n = std::log(inv_n);
        for (std::size_t i = 0; i < kNumParticles; ++i) {
            const double t = (static_cast<double>(i) + 0.5) * inv_n;
            x_[i] = lo + t * (hi - lo);
            mode_[i] = 0U;
            w_[i] = inv_n;
            log_w_[i] = log_inv_n;
        }
        resample_count_ = 0;
    }

private:
    void compute_unique_diagnostics(std::size_t& out_unique, double& out_ess_unique) const noexcept {
        std::array<std::size_t, kNumParticles> order{};
        for (std::size_t i = 0; i < kNumParticles; ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) noexcept {
            if (mode_[a] != mode_[b]) return mode_[a] < mode_[b];
            return x_[a] < x_[b];
        });
        std::size_t uniq = 0;
        double sum_u2 = 0.0;
        std::size_t i = 0;
        while (i < kNumParticles) {
            const double xv = x_[order[i]];
            const uint8_t mv = mode_[order[i]];
            double gw = w_[order[i]];
            ++i;
            while (i < kNumParticles && mode_[order[i]] == mv && x_[order[i]] == xv) {
                gw += w_[order[i]];
                ++i;
            }
            if (gw > 1e-12) {
                ++uniq;
                sum_u2 += gw * gw;
            }
        }
        out_unique = uniq;
        out_ess_unique = (sum_u2 > 0.0) ? (1.0 / sum_u2) : 0.0;
    }

    ParticleFilterConfig cfg_{};
    SplitMix64 rng_{};
    std::size_t resample_count_ = 0;

    std::array<double, kNumParticles> x_{};
    std::array<double, kNumParticles> w_{};
    std::array<double, kNumParticles> log_w_{};
    std::array<uint8_t, kNumParticles> mode_{};

    // Scratch arrays so hot step() performs zero heap allocations.
    std::array<double, kNumParticles> x_scratch_{};
    std::array<uint8_t, kNumParticles> mode_scratch_{};
    std::array<std::size_t, kNumParticles> idx_scratch_{};
};

// =============================================================================
// Pillar 3: N113-H213 RCU_CAPPED_128C_256H Bounded-DMA 2-Tier HotPerm Swapper
// =============================================================================

inline constexpr std::size_t kNumLayers = 28;
inline constexpr std::size_t kExpertsPerLayer = 512;
inline constexpr std::size_t kTotalExperts = kNumLayers * kExpertsPerLayer;  // 14,336
inline constexpr std::size_t kHotPerLayer = 64;
inline constexpr std::size_t kColdPerLayer = kExpertsPerLayer - kHotPerLayer;  // 448

// Verified Wave-N113-H213C DMA cost model constants:
//   Hot tier expert:  1.500 MiB/E
//   Cold tier expert: 0.704 MiB/E
//   DDR5 bandwidth:   24.0 GB/s * 1.024 = 24.576 MiB/ms
//   NVMe bandwidth:   5.50 GB/s * 1.024 = 5.632 MiB/ms
//   128C + 256H -> 474.112 MiB -> 19.2917 ms DDR5 (<= 25 ms), 84.1818 ms NVMe (<= 100 ms)
inline constexpr double kHotExpertMiB = 1.500;
inline constexpr double kColdExpertMiB = 0.704;
inline constexpr double kDdr5MiBPerMs = 24.0 * 1.024;
inline constexpr double kNvmeMiBPerMs = 5.50 * 1.024;
inline constexpr double kDdr5SlaMs = 25.0;
inline constexpr double kNvmeSlaMs = 100.0;
inline constexpr std::size_t kRcuCapColdPerEpoch = 128;
inline constexpr std::size_t kRcuCapHotPerEpoch = 256;

struct DmaCostEstimate {
    std::size_t cold_swaps = 0;
    std::size_t hot_swaps = 0;
    double total_mib = 0.0;
    double ddr5_ms = 0.0;
    double nvme_ms = 0.0;
    bool within_sla = false;
};

inline DmaCostEstimate estimate_dma_cost(std::size_t cold_swaps, std::size_t hot_swaps) noexcept {
    DmaCostEstimate est{};
    est.cold_swaps = cold_swaps;
    est.hot_swaps = hot_swaps;
    est.total_mib = static_cast<double>(hot_swaps) * kHotExpertMiB
                  + static_cast<double>(cold_swaps) * kColdExpertMiB;
    est.ddr5_ms = est.total_mib / kDdr5MiBPerMs;
    est.nvme_ms = est.total_mib / kNvmeMiBPerMs;
    est.within_sla = (est.ddr5_ms <= kDdr5SlaMs) && (est.nvme_ms <= kNvmeSlaMs);
    return est;
}

struct ExpertCounts28x512 {
    std::array<std::array<uint64_t, kExpertsPerLayer>, kNumLayers> counts{};
    uint64_t total_hits = 0;
    std::size_t zero_hit_experts = 0;
};

// Zero-<regex> JSON loader for MegaSlot /api/expert-hits snapshots (28 x 512).
inline bool parse_expert_hits_json_string(const std::string& json, ExpertCounts28x512& out) noexcept {
    out = {};
    const std::string key = "\"counts\"";
    std::size_t pos = json.find(key);
    if (pos == std::string::npos) return false;
    pos += key.size();

    auto skip_ws = [&]() noexcept {
        while (pos < json.size() && std::isspace(static_cast<unsigned char>(json[pos]))) {
            ++pos;
        }
    };

    skip_ws();
    if (pos >= json.size() || json[pos] != ':') return false;
    ++pos;
    skip_ws();
    if (pos >= json.size() || json[pos] != '[') return false;
    ++pos;

    for (std::size_t l = 0; l < kNumLayers; ++l) {
        skip_ws();
        if (pos >= json.size() || json[pos] != '[') return false;
        ++pos;

        for (std::size_t e = 0; e < kExpertsPerLayer; ++e) {
            skip_ws();
            if (pos >= json.size() || !std::isdigit(static_cast<unsigned char>(json[pos]))) {
                return false;
            }
            uint64_t val = 0;
            while (pos < json.size() && std::isdigit(static_cast<unsigned char>(json[pos]))) {
                const uint64_t digit = static_cast<uint64_t>(json[pos] - '0');
                if (val > (std::numeric_limits<uint64_t>::max() - digit) / 10ULL) {
                    return false;
                }
                val = val * 10ULL + digit;
                ++pos;
            }
            out.counts[l][e] = val;
            if (out.total_hits > std::numeric_limits<uint64_t>::max() - val) {
                return false;
            }
            out.total_hits += val;
            if (val == 0) ++out.zero_hit_experts;

            skip_ws();
            if (e + 1 < kExpertsPerLayer) {
                if (pos >= json.size() || json[pos] != ',') return false;
                ++pos;
            } else {
                if (pos >= json.size() || json[pos] != ']') return false;
                ++pos;
            }
        }

        skip_ws();
        if (l + 1 < kNumLayers) {
            if (pos >= json.size() || json[pos] != ',') return false;
            ++pos;
        } else {
            if (pos >= json.size() || json[pos] != ']') return false;
            ++pos;
        }
    }
    return true;
}

inline bool load_expert_hits_json_file(const std::string& path, ExpertCounts28x512& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;
    std::string data((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (data.empty()) return false;
    return parse_expert_hits_json_string(data, out);
}

inline std::array<std::array<double, kExpertsPerLayer>, kNumLayers> normalize_expert_counts(
    const ExpertCounts28x512& c) noexcept
{
    std::array<std::array<double, kExpertsPerLayer>, kNumLayers> p{};
    for (std::size_t l = 0; l < kNumLayers; ++l) {
        double sum = 0.0;
        for (std::size_t e = 0; e < kExpertsPerLayer; ++e) {
            sum += static_cast<double>(c.counts[l][e]);
        }
        if (sum > 0.0) {
            const double inv = 1.0 / sum;
            for (std::size_t e = 0; e < kExpertsPerLayer; ++e) {
                p[l][e] = static_cast<double>(c.counts[l][e]) * inv;
            }
        } else {
            const double uni = 1.0 / static_cast<double>(kExpertsPerLayer);
            p[l].fill(uni);
        }
    }
    return p;
}

// Mean per-layer Jensen-Shannon divergence (natural log) between two 28x512 distributions.
inline double mean_layer_jsd(
    const std::array<std::array<double, kExpertsPerLayer>, kNumLayers>& p,
    const std::array<std::array<double, kExpertsPerLayer>, kNumLayers>& q) noexcept
{
    double total = 0.0;
    for (std::size_t l = 0; l < kNumLayers; ++l) {
        double jsd = 0.0;
        for (std::size_t e = 0; e < kExpertsPerLayer; ++e) {
            const double pa = p[l][e];
            const double qb = q[l][e];
            const double m = 0.5 * (pa + qb);
            if (pa > 0.0) jsd += 0.5 * pa * std::log(pa / m);
            if (qb > 0.0) jsd += 0.5 * qb * std::log(qb / m);
        }
        total += jsd;
    }
    return total / static_cast<double>(kNumLayers);
}

struct HotPermTable {
    uint64_t epoch = 0;
    // perm[l][slot] = original expert_id (0..511); slots [0..63] = hot tier, [64..511] = cold tier.
    std::array<std::array<uint16_t, kExpertsPerLayer>, kNumLayers> perm{};
    std::array<std::array<uint16_t, kExpertsPerLayer>, kNumLayers> inv_perm{};
    uint64_t checksum = 0;

    void init_identity(uint64_t ep = 0) noexcept {
        epoch = ep;
        for (std::size_t l = 0; l < kNumLayers; ++l) {
            for (std::size_t e = 0; e < kExpertsPerLayer; ++e) {
                perm[l][e] = static_cast<uint16_t>(e);
                inv_perm[l][e] = static_cast<uint16_t>(e);
            }
        }
        recompute_checksum();
    }

    void recompute_checksum() noexcept {
        uint64_t h = 0xCBF29CE484222325ULL ^ epoch;
        for (std::size_t l = 0; l < kNumLayers; ++l) {
            for (std::size_t e = 0; e < kExpertsPerLayer; ++e) {
                h ^= static_cast<uint64_t>(perm[l][e]);
                h *= 0x100000001B3ULL;
            }
        }
        checksum = h;
    }

    bool verify_bijection() const noexcept {
        std::array<uint8_t, kExpertsPerLayer> seen{};
        for (std::size_t l = 0; l < kNumLayers; ++l) {
            seen.fill(0U);
            for (std::size_t slot = 0; slot < kExpertsPerLayer; ++slot) {
                const uint16_t eid = perm[l][slot];
                if (eid >= kExpertsPerLayer) return false;
                if (seen[eid] != 0U) return false;
                seen[eid] = 1U;
                if (inv_perm[l][eid] != static_cast<uint16_t>(slot)) return false;
            }
        }
        return true;
    }
};

enum class SwapStatus : uint8_t {
    Committed = 0,
    RejectedDmaSlaExceeded = 1,
    RejectedInvalidTable = 2,
};

struct SwapEpochReport {
    SwapStatus status = SwapStatus::Committed;
    uint64_t epoch = 0;
    double jsd_from_prev = 0.0;
    bool adaptive_window_active = false;  // true => SPLIT_AW(0.90, 0.50), false => SPLIT(1.00, 0.90)
    double alpha_cold_used = 1.00;
    double alpha_hot_used = 0.90;
    std::size_t requested_cold_swaps = 0;
    std::size_t requested_hot_swaps = 0;
    DmaCostEstimate dma_cost{};
    double hot_hit_share = 0.0;           // fraction of observed mass inside active hot-64 tier
    double cold_boundary_miss_rate = 0.0; // fraction of mass outside top-(64+64)=128 warm/hot zone
};

struct HotPermSwapperConfig {
    double alpha_cold_steady = 1.00;
    double alpha_hot_steady = 0.90;
    double alpha_cold_spike = 0.90;
    double alpha_hot_spike = 0.50;
    double jsd_spike_threshold = 0.18;
    std::size_t max_cold_swaps_per_epoch = kRcuCapColdPerEpoch;
    std::size_t max_hot_swaps_per_epoch = kRcuCapHotPerEpoch;
    bool enforce_dma_caps = true;
};

template <std::size_t MaxReaders = 8>
class RcuHotPermSwapper {
public:
    static constexpr std::size_t kMaxReaders = MaxReaders;
    static constexpr uint64_t kQuiescentEpoch = std::numeric_limits<uint64_t>::max();

    explicit RcuHotPermSwapper(HotPermSwapperConfig cfg = {}) noexcept
        : cfg_(cfg)
    {
        reset();
    }

    void reset() noexcept {
        buffers_[0].init_identity(0);
        buffers_[1].init_identity(0);
        active_state_.store(0ULL, std::memory_order_release);
        for (auto& r : reader_epochs_) {
            r.store(kQuiescentEpoch, std::memory_order_release);
        }
        has_prev_dist_ = false;
        initialized_scores_ = false;
        raw_violations_.store(0ULL, std::memory_order_relaxed);
        uaf_violations_.store(0ULL, std::memory_order_relaxed);
        slot_in_use_epoch_[0].store(0ULL, std::memory_order_release);
        slot_in_use_epoch_[1].store(0ULL, std::memory_order_release);
        prev_dist_ = {};
        score_cold_ = {};
        score_hot_ = {};
    }

    const HotPermSwapperConfig& config() const noexcept { return cfg_; }
    uint64_t active_epoch() const noexcept { return active_state_.load(std::memory_order_acquire) >> 1; }
    uint64_t raw_violations() const noexcept { return raw_violations_.load(std::memory_order_relaxed); }
    uint64_t uaf_violations() const noexcept { return uaf_violations_.load(std::memory_order_relaxed); }

    // Read-side RCU guard for concurrent readers (epoch-tagged, lock-free).
    struct ReadHandle {
        uint32_t slot = 0;
        uint64_t epoch = 0;
        const HotPermTable* table = nullptr;
    };

    ReadHandle rcu_read_lock(std::size_t reader_id) noexcept {
        const std::size_t rid = reader_id % kMaxReaders;
        // Double-checked seq_cst publication guarantees reader_epochs_[rid] <= slot's epoch
        // before returning, preventing the writer from reclaiming this slot until unlock.
        for (;;) {
            const uint64_t st1 = active_state_.load(std::memory_order_acquire);
            const uint32_t slot = static_cast<uint32_t>(st1 & 1ULL);
            const uint64_t ep = st1 >> 1;
            reader_epochs_[rid].store(ep, std::memory_order_seq_cst);
            const uint64_t st2 = active_state_.load(std::memory_order_seq_cst);
            if (st1 == st2 && buffers_[slot].epoch == ep) {
                return ReadHandle{slot, ep, &buffers_[slot]};
            }
        }
    }

    void rcu_read_unlock(std::size_t reader_id, const ReadHandle& h) noexcept {
        // Verify zero torn read / RAW across the critical section.
        if (h.table->epoch != h.epoch) {
            raw_violations_.fetch_add(1ULL, std::memory_order_relaxed);
        }
        reader_epochs_[reader_id % kMaxReaders].store(kQuiescentEpoch, std::memory_order_release);
    }

    const HotPermTable& current_table() const noexcept {
        const uint32_t slot = static_cast<uint32_t>(active_state_.load(std::memory_order_acquire) & 1ULL);
        return buffers_[slot];
    }

    // Plan and atomically publish the next epoch permutation via double-buffered RCU.
    // Returns SwapStatus::RejectedDmaSlaExceeded (fail-closed) when enforce_dma_caps=false
    // and requested swaps breach DDR5 <= 25 ms or NVMe <= 100 ms SLAs.
    SwapEpochReport update_epoch(const ExpertCounts28x512& counts) {
        SwapEpochReport rep{};
        const auto curr_dist = normalize_expert_counts(counts);

        double jsd = 0.0;
        if (has_prev_dist_) {
            jsd = mean_layer_jsd(prev_dist_, curr_dist);
        }
        prev_dist_ = curr_dist;
        has_prev_dist_ = true;

        const bool spike = (jsd > cfg_.jsd_spike_threshold);
        const double alpha_c = spike ? cfg_.alpha_cold_spike : cfg_.alpha_cold_steady;
        const double alpha_h = spike ? cfg_.alpha_hot_spike : cfg_.alpha_hot_steady;
        rep.jsd_from_prev = jsd;
        rep.adaptive_window_active = spike;
        rep.alpha_cold_used = alpha_c;
        rep.alpha_hot_used = alpha_h;

        if (!initialized_scores_) {
            score_cold_ = curr_dist;
            score_hot_ = curr_dist;
            initialized_scores_ = true;
        } else {
            for (std::size_t l = 0; l < kNumLayers; ++l) {
                for (std::size_t e = 0; e < kExpertsPerLayer; ++e) {
                    score_cold_[l][e] = (1.0 - alpha_c) * score_cold_[l][e] + alpha_c * curr_dist[l][e];
                    score_hot_[l][e]  = (1.0 - alpha_h) * score_hot_[l][e]  + alpha_h * curr_dist[l][e];
                }
            }
        }

        const uint32_t cur_slot = static_cast<uint32_t>(active_state_.load(std::memory_order_acquire) & 1ULL);
        const uint32_t next_slot = cur_slot ^ 1U;
        const HotPermTable& prev_tbl = buffers_[cur_slot];
        const uint64_t next_ep = prev_tbl.epoch + 1ULL;
        rep.epoch = next_ep;

        // Wait for RCU quiescence on readers that might still hold the standby slot's old epoch.
        wait_standby_quiescent(slot_in_use_epoch_[next_slot].load(std::memory_order_acquire));

        // Double-check no active reader still pins next_slot's previous epoch.
        const uint64_t standby_ep = slot_in_use_epoch_[next_slot].load(std::memory_order_acquire);
        for (std::size_t r = 0; r < kMaxReaders; ++r) {
            const uint64_t rep_ep = reader_epochs_[r].load(std::memory_order_seq_cst);
            if (rep_ep != kQuiescentEpoch && rep_ep == standby_ep && standby_ep != 0ULL && standby_ep != prev_tbl.epoch) {
                uaf_violations_.fetch_add(1ULL, std::memory_order_relaxed);
            }
        }

        // Compute ideal target permutation & measure raw (uncapped) swap demand.
        struct SwapCand {
            std::size_t layer = 0;
            uint16_t in_eid = 0;
            uint16_t out_eid = 0;
            double gain = 0.0;
        };

        std::vector<SwapCand> hot_cands;
        std::vector<SwapCand> cold_cands;
        hot_cands.reserve(kNumLayers * kHotPerLayer);
        cold_cands.reserve(kNumLayers * kHotPerLayer);

        std::size_t total_req_hot = 0;
        std::size_t total_req_cold = 0;

        for (std::size_t l = 0; l < kNumLayers; ++l) {
            std::array<uint16_t, kExpertsPerLayer> rank_hot{};
            for (std::size_t i = 0; i < kExpertsPerLayer; ++i) rank_hot[i] = static_cast<uint16_t>(i);
            std::sort(rank_hot.begin(), rank_hot.end(), [&](uint16_t a, uint16_t b) noexcept {
                if (score_hot_[l][a] != score_hot_[l][b]) return score_hot_[l][a] > score_hot_[l][b];
                return a < b;
            });

            std::array<uint8_t, kExpertsPerLayer> was_hot{};
            std::array<uint8_t, kExpertsPerLayer> want_hot{};
            for (std::size_t s = 0; s < kHotPerLayer; ++s) {
                was_hot[prev_tbl.perm[l][s]] = 1U;
                want_hot[rank_hot[s]] = 1U;
            }

            // Collect unmatched hot promotions & demotions in this layer.
            std::vector<uint16_t> hot_in;
            std::vector<uint16_t> hot_out;
            for (std::size_t s = 0; s < kHotPerLayer; ++s) {
                const uint16_t e_want = rank_hot[s];
                if (!was_hot[e_want]) hot_in.push_back(e_want);
            }
            for (std::size_t s = 0; s < kHotPerLayer; ++s) {
                const uint16_t e_was = prev_tbl.perm[l][s];
                if (!want_hot[e_was]) hot_out.push_back(e_was);
            }
            std::sort(hot_out.begin(), hot_out.end(), [&](uint16_t a, uint16_t b) noexcept {
                if (score_hot_[l][a] != score_hot_[l][b]) return score_hot_[l][a] < score_hot_[l][b];
                return a < b;
            });

            const std::size_t nh = std::min(hot_in.size(), hot_out.size());
            total_req_hot += nh;
            for (std::size_t k = 0; k < nh; ++k) {
                hot_cands.push_back(SwapCand{
                    l, hot_in[k], hot_out[k],
                    score_hot_[l][hot_in[k]] - score_hot_[l][hot_out[k]]
                });
            }

            // Cold tier warm-window (slots 64..127) ranking using cold timescale score.
            std::array<uint16_t, kColdPerLayer> cold_pool{};
            for (std::size_t i = 0; i < kColdPerLayer; ++i) {
                cold_pool[i] = prev_tbl.perm[l][kHotPerLayer + i];
            }
            std::array<uint16_t, kColdPerLayer> cold_want = cold_pool;
            std::sort(cold_want.begin(), cold_want.end(), [&](uint16_t a, uint16_t b) noexcept {
                if (score_cold_[l][a] != score_cold_[l][b]) return score_cold_[l][a] > score_cold_[l][b];
                return a < b;
            });

            std::array<uint8_t, kExpertsPerLayer> was_warm_cold{};
            std::array<uint8_t, kExpertsPerLayer> want_warm_cold{};
            for (std::size_t s = 0; s < kHotPerLayer; ++s) {
                was_warm_cold[cold_pool[s]] = 1U;
                want_warm_cold[cold_want[s]] = 1U;
            }
            std::vector<uint16_t> cold_in;
            std::vector<uint16_t> cold_out;
            for (std::size_t s = 0; s < kHotPerLayer; ++s) {
                if (!was_warm_cold[cold_want[s]]) cold_in.push_back(cold_want[s]);
                if (!want_warm_cold[cold_pool[s]]) cold_out.push_back(cold_pool[s]);
            }
            std::sort(cold_out.begin(), cold_out.end(), [&](uint16_t a, uint16_t b) noexcept {
                if (score_cold_[l][a] != score_cold_[l][b]) return score_cold_[l][a] < score_cold_[l][b];
                return a < b;
            });
            const std::size_t nc = std::min(cold_in.size(), cold_out.size());
            total_req_cold += nc;
            for (std::size_t k = 0; k < nc; ++k) {
                cold_cands.push_back(SwapCand{
                    l, cold_in[k], cold_out[k],
                    score_cold_[l][cold_in[k]] - score_cold_[l][cold_out[k]]
                });
            }
        }

        rep.requested_hot_swaps = total_req_hot;
        rep.requested_cold_swaps = total_req_cold;

        if (!cfg_.enforce_dma_caps) {
            const DmaCostEstimate raw_cost = estimate_dma_cost(total_req_cold, total_req_hot);
            rep.dma_cost = raw_cost;
            if (!raw_cost.within_sla) {
                rep.status = SwapStatus::RejectedDmaSlaExceeded;
                return rep;  // Fail-closed: do NOT mutate active_slot_ or active_epoch_!
            }
        }

        // Start next standby buffer from previous permutation.
        HotPermTable& next_tbl = buffers_[next_slot];
        next_tbl.perm = prev_tbl.perm;
        next_tbl.inv_perm = prev_tbl.inv_perm;
        next_tbl.epoch = next_ep;

        auto apply_swap = [&](std::size_t l, uint16_t a, uint16_t b) noexcept {
            const uint16_t slot_a = next_tbl.inv_perm[l][a];
            const uint16_t slot_b = next_tbl.inv_perm[l][b];
            next_tbl.perm[l][slot_a] = b;
            next_tbl.perm[l][slot_b] = a;
            next_tbl.inv_perm[l][a] = slot_b;
            next_tbl.inv_perm[l][b] = slot_a;
        };

        // Rank swap candidates by descending utility gain.
        std::sort(hot_cands.begin(), hot_cands.end(), [](const SwapCand& x, const SwapCand& y) noexcept {
            if (x.gain != y.gain) return x.gain > y.gain;
            if (x.layer != y.layer) return x.layer < y.layer;
            return x.in_eid < y.in_eid;
        });
        std::sort(cold_cands.begin(), cold_cands.end(), [](const SwapCand& x, const SwapCand& y) noexcept {
            if (x.gain != y.gain) return x.gain > y.gain;
            if (x.layer != y.layer) return x.layer < y.layer;
            return x.in_eid < y.in_eid;
        });

        const std::size_t applied_hot = cfg_.enforce_dma_caps
            ? std::min(hot_cands.size(), cfg_.max_hot_swaps_per_epoch)
            : hot_cands.size();
        for (std::size_t i = 0; i < applied_hot; ++i) {
            apply_swap(hot_cands[i].layer, hot_cands[i].in_eid, hot_cands[i].out_eid);
        }

        // Apply cold-tier swaps strictly within remaining cold region (never disturb hot tier!).
        std::size_t applied_cold = 0;
        const std::size_t cold_limit = cfg_.enforce_dma_caps
            ? cfg_.max_cold_swaps_per_epoch
            : cold_cands.size();
        for (std::size_t i = 0; i < cold_cands.size() && applied_cold < cold_limit; ++i) {
            const auto& c = cold_cands[i];
            if (next_tbl.inv_perm[c.layer][c.in_eid] >= kHotPerLayer
                && next_tbl.inv_perm[c.layer][c.out_eid] >= kHotPerLayer) {
                apply_swap(c.layer, c.in_eid, c.out_eid);
                ++applied_cold;
            }
        }

        next_tbl.recompute_checksum();
        if (!next_tbl.verify_bijection()) {
            rep.status = SwapStatus::RejectedInvalidTable;
            return rep;
        }

        rep.dma_cost = estimate_dma_cost(applied_cold, applied_hot);

        // Compute observed mass captured in hot-64 & cold-boundary miss rate.
        double hot_mass = 0.0;
        double cold_tail_mass = 0.0;
        for (std::size_t l = 0; l < kNumLayers; ++l) {
            for (std::size_t s = 0; s < kHotPerLayer; ++s) {
                hot_mass += curr_dist[l][next_tbl.perm[l][s]];
            }
            for (std::size_t s = 2 * kHotPerLayer; s < kExpertsPerLayer; ++s) {
                cold_tail_mass += curr_dist[l][next_tbl.perm[l][s]];
            }
        }
        rep.hot_hit_share = hot_mass / static_cast<double>(kNumLayers);
        rep.cold_boundary_miss_rate = cold_tail_mass / static_cast<double>(kNumLayers);

        // Atomic RCU pointer publication (packed epoch + slot, seq_cst).
        slot_in_use_epoch_[next_slot].store(next_ep, std::memory_order_release);
        active_state_.store((next_ep << 1) | static_cast<uint64_t>(next_slot), std::memory_order_seq_cst);
        rep.status = SwapStatus::Committed;
        return rep;
    }

    // Direct uncapped random-permutation SLA check helper (for fail-closed verification).
    static DmaCostEstimate evaluate_uncapped_full_reshuffle_cost() noexcept {
        return estimate_dma_cost(kNumLayers * 20, kNumLayers * 40);
    }

private:
    void wait_standby_quiescent(uint64_t standby_ep) const noexcept {
        for (std::size_t r = 0; r < kMaxReaders; ++r) {
            std::size_t spins = 0;
            while (reader_epochs_[r].load(std::memory_order_seq_cst) == standby_ep) {
                ++spins;
                if ((spins & 0xFFU) == 0U) {
                    std::this_thread::yield();
                }
            }
        }
    }

    HotPermSwapperConfig cfg_{};
    std::array<HotPermTable, 2> buffers_{};
    std::array<std::atomic<uint64_t>, 2> slot_in_use_epoch_{};
    std::atomic<uint64_t> active_state_{0ULL};  // (epoch << 1) | slot
    std::array<std::atomic<uint64_t>, kMaxReaders> reader_epochs_{};
    std::atomic<uint64_t> raw_violations_{0ULL};
    std::atomic<uint64_t> uaf_violations_{0ULL};

    bool has_prev_dist_ = false;
    bool initialized_scores_ = false;
    std::array<std::array<double, kExpertsPerLayer>, kNumLayers> prev_dist_{};
    std::array<std::array<double, kExpertsPerLayer>, kNumLayers> score_cold_{};
    std::array<std::array<double, kExpertsPerLayer>, kNumLayers> score_hot_{};
};

}  // namespace w151c
}  // namespace nemochonk
}  // namespace hf
