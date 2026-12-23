#include "nemochonk_ghost_looper_gate.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <type_traits>
#include <vector>

namespace gl = hf::nemochonk::ghost_looper;

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__,     \
                         #cond);                                               \
            ++g_failed;                                                        \
        } else {                                                               \
            ++g_passed;                                                        \
        }                                                                      \
    } while (0)

namespace {

// Deterministic test PRNG (local copy so tests do not rely on internal detail).
struct TestRng {
    uint64_t state = 0;
    explicit TestRng(uint64_t s) : state(s) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double uniform(double lo = 0.0, double hi = 1.0) {
        const double u =
            static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return lo + (hi - lo) * u;
    }
    double normal() {
        const double u1 = std::max(1e-15, uniform(0.0, 1.0));
        const double u2 = uniform(0.0, 1.0);
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * gl::kPi * u2);
    }
};

double ref_entropy(const std::vector<double>& logits) {
    double mx = logits[0];
    for (double v : logits) {
        mx = std::max(mx, v);
    }
    double s = 0.0;
    for (double v : logits) {
        s += std::exp(v - mx);
    }
    double h = 0.0;
    for (double v : logits) {
        const double p = std::exp(v - mx) / s;
        if (p > 0.0) {
            h -= p * std::log(p);
        }
    }
    return h;
}

double ref_log_softmax_at(const std::vector<double>& logits, size_t idx) {
    double mx = logits[0];
    for (double v : logits) {
        mx = std::max(mx, v);
    }
    double s = 0.0;
    for (double v : logits) {
        s += std::exp(v - mx);
    }
    return logits[idx] - (mx + std::log(s));
}

double ref_norm2(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) {
        s += x * x;
    }
    return std::sqrt(s);
}

// ============================================================================
// Suite 1: BayesGammaMixture (1,000 adversarial prompt sequences + edge cases)
// ============================================================================
void test_bayes_gamma_mixture() {
    gl::BayesGammaMixture mix;
    const auto& grid = gl::BayesGammaMixture::gamma_grid();
    CHECK(grid.size() == 6);
    CHECK(grid[0] == 0.0 && grid[1] == 0.05 && grid[2] == 0.10 &&
          grid[3] == 0.25 && grid[4] == 0.50 && grid[5] == 1.00);
    CHECK(std::abs(gl::BayesGammaMixture::regret_bound() - std::log(6.0)) < 1e-15);

    const auto w0 = mix.weights();
    for (size_t k = 0; k < gl::kNumGammas; ++k) {
        CHECK(std::abs(w0[k] - (1.0 / 6.0)) < 1e-15);
    }
    CHECK(!mix.is_collapsed_to_zero());
    CHECK(mix.tokens_seen() == 0);
    CHECK(mix.check_regret_theorem());

    // 1,000 random adversarial prompt sequences
    TestRng rng(0xB47E56A11A000001ULL);
    double max_observed_regret = -1e9;
    int regret_violations = 0;
    int harmful_collapsed = 0;
    int harmful_total = 0;
    int helpful_gamma1 = 0;
    int helpful_total = 0;

    for (int seq = 0; seq < 1000; ++seq) {
        mix.reset();
        const int mode = seq % 5;
        const int len = 1 + static_cast<int>(rng.next_u64() % 200);
        for (int t = 0; t < len; ++t) {
            std::array<double, gl::kNumGammas> lp{};
            if (mode == 0) {
                // Helpful Pass-2: gamma=1.0 dominates
                for (size_t k = 0; k < gl::kNumGammas; ++k) {
                    lp[k] = -3.0 + 2.5 * grid[k] + rng.uniform(-0.2, 0.2);
                }
            } else if (mode == 1) {
                // Harmful SmolLM2-like Pass-2: gamma=0.0 dominates strongly
                for (size_t k = 0; k < gl::kNumGammas; ++k) {
                    lp[k] = -0.8 - 4.0 * grid[k] + rng.uniform(-0.15, 0.15);
                }
            } else if (mode == 2) {
                // Intermediate optimum around gamma=0.25
                for (size_t k = 0; k < gl::kNumGammas; ++k) {
                    const double d = grid[k] - 0.25;
                    lp[k] = -1.2 - 8.0 * d * d + rng.uniform(-0.25, 0.25);
                }
            } else if (mode == 3) {
                // Adversarial regime switch mid-sequence (helpful -> toxic!)
                if (t < len / 2) {
                    for (size_t k = 0; k < gl::kNumGammas; ++k) {
                        lp[k] = -2.5 + 2.2 * grid[k] + rng.uniform(-0.3, 0.3);
                    }
                } else {
                    for (size_t k = 0; k < gl::kNumGammas; ++k) {
                        lp[k] = -0.4 - 6.0 * grid[k] + rng.uniform(-0.3, 0.3);
                    }
                }
            } else {
                // Wild adversarial log-probs including occasional -inf expert
                for (size_t k = 0; k < gl::kNumGammas; ++k) {
                    lp[k] = rng.uniform(-35.0, -0.01);
                }
                if (t % 17 == 0) {
                    // Keep at least expert 0 alive in the random stream so the
                    // sequence remains well-defined; all-dead -inf is tested
                    // explicitly below.
                    const size_t dead_k = 1 + static_cast<size_t>(rng.next_u64() % 5);
                    lp[dead_k] = -std::numeric_limits<double>::infinity();
                    lp[0] = rng.uniform(-5.0, -0.1);
                }
            }
            CHECK(mix.update(lp));
            if (!mix.check_regret_theorem(1e-9)) {
                ++regret_violations;
            }
            max_observed_regret = std::max(max_observed_regret, mix.regret());
        }
        const auto w = mix.weights();
        double wsum = 0.0;
        for (double wk : w) {
            CHECK(std::isfinite(wk) && wk >= 0.0);
            wsum += wk;
        }
        CHECK(std::abs(wsum - 1.0) < 1e-12);

        if (mode == 1 && len >= 30) {
            ++harmful_total;
            if (mix.best_gamma() == 0.0 && mix.is_collapsed_to_zero() &&
                w[0] > 0.99) {
                ++harmful_collapsed;
            }
        }
        if (mode == 0 && len >= 30) {
            ++helpful_total;
            if (mix.best_gamma() == 1.0 && !mix.is_collapsed_to_zero() &&
                w[5] > 0.99) {
                ++helpful_gamma1;
            }
        }
    }

    CHECK(regret_violations == 0);
    CHECK(max_observed_regret <= std::log(6.0) + 1e-9);
    CHECK(harmful_total > 0 && harmful_collapsed == harmful_total);
    CHECK(helpful_total > 0 && helpful_gamma1 == helpful_total);

    // Extreme SmolLM2 collapse & freeze_for_generation() check
    mix.reset();
    for (int t = 0; t < 64; ++t) {
        const std::array<double, 6> lp = {-0.5, -1.0, -1.5, -2.5, -4.0, -7.0};
        CHECK(mix.update(lp));
    }
    CHECK(mix.best_gamma() == 0.0);
    CHECK(mix.weights()[0] > 0.999999);
    CHECK(mix.expected_gamma() < 1e-6);
    CHECK(mix.is_collapsed_to_zero());

    const auto frozen_w = mix.weights();
    const double frozen_nll = mix.mix_nll();
    const auto frozen_enll = mix.expert_nll();
    const uint64_t frozen_tok = mix.tokens_seen();
    mix.freeze_for_generation();
    CHECK(mix.is_frozen());
    for (int t = 0; t < 50; ++t) {
        const std::array<double, 6> lp = {-20.0, -15.0, -10.0, -5.0, -1.0, -0.01};
        CHECK(!mix.update(lp));
    }
    CHECK(mix.tokens_seen() == frozen_tok);
    CHECK(mix.mix_nll() == frozen_nll);
    CHECK(mix.weights() == frozen_w);
    CHECK(mix.expert_nll() == frozen_enll);

    // Overflow/underflow safety: very negative log-probs & update_from_logits
    mix.reset();
    for (int t = 0; t < 500; ++t) {
        const std::array<double, 6> lp = {-1000.0, -1000.2, -1000.5,
                                          -1001.0, -1002.0, -1005.0};
        CHECK(mix.update(lp));
    }
    CHECK(mix.check_regret_theorem(1e-9));
    CHECK(mix.best_gamma() == 0.0);
    CHECK(std::isfinite(mix.mix_nll()));

    // Invalid inputs rejected without mutating state
    const uint64_t before_tok = mix.tokens_seen();
    CHECK(!mix.update({std::numeric_limits<double>::quiet_NaN(), -1.0, -1.0,
                       -1.0, -1.0, -1.0}));
    CHECK(!mix.update({std::numeric_limits<double>::infinity(), -1.0, -1.0,
                       -1.0, -1.0, -1.0}));
    const double ninf = -std::numeric_limits<double>::infinity();
    CHECK(!mix.update({ninf, ninf, ninf, ninf, ninf, ninf}));
    CHECK(mix.tokens_seen() == before_tok);

    // If all 6 experts are permanently eliminated via -inf, subsequent updates
    // must fail cleanly without producing NaN.
    {
        gl::BayesGammaMixture dead_mix;
        CHECK(dead_mix.update({0.0, ninf, ninf, ninf, ninf, ninf}));
        CHECK(dead_mix.weights()[0] == 1.0);
        CHECK(!dead_mix.update({ninf, -1.0, -1.0, -1.0, -1.0, -1.0}));
        CHECK(dead_mix.tokens_seen() == 1);
        CHECK(std::isfinite(dead_mix.mix_nll()));
    }

    // update_from_logits check (float + double)
    mix.reset();
    const std::vector<double> z1 = {2.0, 1.0, 0.0, -1.0};
    const std::vector<double> z2 = {0.5, 4.0, 0.0, -1.0};
    CHECK(mix.update_from_logits(z1.data(), z2.data(), z1.size(), 1));
    CHECK(mix.best_gamma() == 1.0);
    CHECK(mix.check_regret_theorem(1e-9));

    const std::vector<float> z1f = {2.0f, 1.0f, 0.0f, -1.0f};
    const std::vector<float> z2f = {0.5f, 4.0f, 0.0f, -1.0f};
    CHECK(mix.update_from_logits(z1f.data(), z2f.data(), z1f.size(), 1));
    CHECK(mix.tokens_seen() == 2);
    CHECK(!mix.update_from_logits(z1f.data(), z2f.data(), z1f.size(), 99));

    std::printf("[BayesGammaMixture] max_regret=%.12f (bound=%.12f) "
                "harmful_collapsed=%d/%d helpful_gamma1=%d/%d\n",
                max_observed_regret, std::log(6.0), harmful_collapsed,
                harmful_total, helpful_gamma1, helpful_total);
}

// ============================================================================
// Suite 2: GhostGenerateGate (Regimes A, B, C, D)
// ============================================================================
void test_ghost_generate_gate() {
    gl::GhostGenerateGate gate;
    constexpr size_t V = 128;
    constexpr size_t K = 64;
    TestRng rng(0x640576A7E0000002ULL);

    // --- Regime A: Corrective flip crossing entropy hill (100% accept at FD) ---
    int a_total = 200;
    int a_stage1_run = 0;
    int a_stage2_accept = 0;
    int a_deriv_would_accept = 0;

    for (int i = 0; i < a_total; ++i) {
        std::vector<double> z1(V, 0.0);
        // Realistic centered logit spectrum (tail spans ~[-6, 8], top-4 near 12)
        // so single-token flip has genuinely high centered cosine >= 0.990 and
        // centered norm ratio inside [0.85, 1.15] without relying on DC offset.
        for (size_t j = 4; j < V; ++j) {
            z1[j] = 8.0 - 0.14 * static_cast<double>(j) + rng.uniform(-0.15, 0.15);
        }
        // Top-1 slightly ahead of Top-2, Top-3/4 close -> uncertain & moderate entropy
        z1[0] = 12.1 + rng.uniform(0.0, 0.15);
        z1[1] = 11.75 + rng.uniform(0.0, 0.10);
        z1[2] = 11.45 + rng.uniform(0.0, 0.10);
        z1[3] = 11.20 + rng.uniform(0.0, 0.10);

        // Pass-2 corrects token 1 above token 0 cleanly (crossing the tie hill
        // at small gamma where H(gamma) initially rises!).
        std::vector<double> z2 = z1;
        z2[0] = z1[0] - 0.50;
        z2[1] = z1[1] + 0.85;
        z2[2] = z1[2] - 0.15;
        z2[3] = z1[3] - 0.15;

        // Verify dH/dgamma|_0 > 0 on Top-64 (naive derivative gate rejects!)
        const auto stats = gl::compute_top_k_stats(z1.data(), V, K);
        CHECK(stats.valid);
        std::vector<double> t0(K), teps(K);
        const double eps = 1e-4;
        for (size_t m = 0; m < K; ++m) {
            const size_t idx = stats.indices[m];
            t0[m] = z1[idx];
            teps[m] = z1[idx] + eps * (z2[idx] - z1[idx]);
        }
        const double dH0 = (ref_entropy(teps) - ref_entropy(t0)) / eps;
        if (dH0 < 0.0) {
            ++a_deriv_would_accept;
        }

        const auto s1 = gate.evaluate_stage1_logits(z1.data(), V);
        if (s1.run_pass2) {
            ++a_stage1_run;
        }
        const auto s2 = gate.evaluate_stage2(z1.data(), z2.data(), V);
        if (s2.accepted && s2.gamma_accepted == 1.0 &&
            s2.status == gl::Stage2Status::Accept) {
            ++a_stage2_accept;
        }

        // Shift-invariance check on Regime A (+100 offset must yield identical metrics).
        if (i == 0) {
            std::vector<double> z1_off(V), z2_off(V);
            for (size_t j = 0; j < V; ++j) {
                z1_off[j] = z1[j] + 100.0;
                z2_off[j] = z2[j] + 100.0;
            }
            const auto s2_off = gate.evaluate_stage2(z1_off.data(), z2_off.data(), V);
            CHECK(s2_off.accepted == s2.accepted);
            CHECK(std::abs(s2_off.cos_z_top64 - s2.cos_z_top64) < 1e-12);
            CHECK(std::abs(s2_off.norm_ratio - s2.norm_ratio) < 1e-12);
            CHECK(std::abs(s2_off.full_norm_ratio - s2.full_norm_ratio) < 1e-12);
            CHECK(std::abs(s2_off.entropy_drop - s2.entropy_drop) < 1e-12);
        }
    }
    CHECK(a_stage1_run == a_total);
    CHECK(a_stage2_accept == a_total);
    CHECK(a_deriv_would_accept == 0);

    // Also test float overload parity on Regime A sample + damped gamma_eval=0.18
    {
        std::vector<float> z1f(V, 0.0f);
        for (size_t j = 4; j < V; ++j) {
            z1f[j] = 8.0f - 0.14f * static_cast<float>(j);
        }
        z1f[0] = 12.15f;
        z1f[1] = 11.75f;
        z1f[2] = 11.45f;
        z1f[3] = 11.20f;
        std::vector<float> z2f = z1f;
        z2f[0] = z1f[0] - 0.50f;
        z2f[1] = z1f[1] + 0.85f;
        z2f[2] = z1f[2] - 0.15f;
        z2f[3] = z1f[3] - 0.15f;
        const auto s2f = gate.evaluate_stage2(z1f.data(), z2f.data(), V);
        CHECK(s2f.accepted && s2f.gamma_accepted == 1.0);
        // Damped gamma_eval=0.18 sits on the entropy hill (top-1/top-2 near tie)
        // and rejects cleanly.
        const auto s2d = gate.evaluate_stage2(z1f.data(), z2f.data(), V, 0.18);
        CHECK(!s2d.accepted &&
              s2d.status == gl::Stage2Status::RejectEntropyNotReduced);
        // Zero gamma rejects cleanly.
        const auto s2z = gate.evaluate_stage2(z1f.data(), z2f.data(), V, 0.0);
        CHECK(!s2z.accepted &&
              s2z.status == gl::Stage2Status::RejectZeroOrInvalidGamma);
    }

    // --- Regime B: Easy confident tokens (100% skipped in Stage 1) ---
    int b_total = 200;
    int b_skipped = 0;
    for (int i = 0; i < b_total; ++i) {
        std::vector<double> z1(V, 0.0);
        z1[0] = 12.0 + rng.uniform(0.0, 4.0);
        z1[1] = z1[0] - rng.uniform(2.05, 5.0);
        for (size_t j = 2; j < V; ++j) {
            // Tail tokens well below top-1 so H_1 <= 0.8 nats (true confident token).
            z1[j] = z1[0] - rng.uniform(7.5, 14.0);
        }
        const auto s1 = gate.evaluate_stage1_logits(z1.data(), V);
        if (!s1.run_pass2 && s1.status == gl::Stage1Status::SkipConfident) {
            ++b_skipped;
        }
    }
    CHECK(b_skipped == b_total);

    // Exact Stage 1 boundary conditions (AND semantics + Bayes collapse)
    CHECK(!gate.evaluate_stage1(2.0, 0.8).run_pass2);
    CHECK(gate.evaluate_stage1(1.999, 0.5).run_pass2);
    CHECK(gate.evaluate_stage1(3.0, 0.801).run_pass2);
    gl::BayesGammaMixture collapsed_mix;
    for (int t = 0; t < 20; ++t) {
        collapsed_mix.update({-0.5, -1.5, -2.5, -3.5, -4.5, -6.5});
    }
    CHECK(collapsed_mix.is_collapsed_to_zero());
    const auto s1_bayes = gate.evaluate_stage1(0.1, 3.5, &collapsed_mix);
    CHECK(!s1_bayes.run_pass2 &&
          s1_bayes.status == gl::Stage1Status::SkipBayesZero);
    gl::BayesGammaMixture fresh_mix;
    CHECK(gate.evaluate_stage1(0.1, 3.5, &fresh_mix).run_pass2);

    // --- Regime C: OOD entropy explosion & guard violations (0% accept) ---
    int c_total = 0;
    int c_accepted = 0;
    auto record_c = [&](const gl::Stage2Decision& d, gl::Stage2Status expected) {
        ++c_total;
        if (d.accepted) {
            ++c_accepted;
        }
        CHECK(!d.accepted);
        CHECK(d.gamma_accepted == 0.0);
        CHECK(d.status == expected);
    };

    // (i) Entropy explosion (good cosine & norm ratio)
    for (int i = 0; i < 40; ++i) {
        std::vector<double> z1(V, 10.0);
        z1[0] = 13.0 + rng.uniform(0.0, 0.5);
        z1[1] = 11.5;
        std::vector<double> z2 = z1;
        z2[0] = 10.5;
        z2[1] = 10.4;
        z2[2] = 10.3;
        record_c(gate.evaluate_stage2(z1.data(), z2.data(), V),
                 gl::Stage2Status::RejectEntropyNotReduced);
    }
    // (ii) Equal entropy (H_2 == H_1)
    {
        std::vector<double> z1(K, 5.0);
        z1[0] = 7.0;
        z1[1] = 6.0;
        record_c(gate.evaluate_stage2_top64(z1.data(), z1.data(), K),
                 gl::Stage2Status::RejectEntropyNotReduced);
    }
    // (iii) Cosine collapse (< 0.990) even when entropy drops, AND verify
    // adding +100 / -500 constant offsets CANNOT bypass centered cosine guard.
    for (int i = 0; i < 40; ++i) {
        std::vector<double> z1(K, 0.0);
        z1[0] = 1.5;
        z1[1] = 1.3;
        z1[2] = 1.1;
        std::vector<double> z2(K, 0.0);
        z2[10] = 2.2;
        z2[11] = 0.4;
        // Match centered norms so norm_ratio == 1.0 while centered cos is low.
        double m1 = 0.0, m2 = 0.0;
        for (size_t j = 0; j < K; ++j) {
            m1 += z1[j];
            m2 += z2[j];
        }
        m1 /= static_cast<double>(K);
        m2 /= static_cast<double>(K);
        std::vector<double> c1(K), c2(K);
        for (size_t j = 0; j < K; ++j) {
            c1[j] = z1[j] - m1;
            c2[j] = z2[j] - m2;
        }
        const double scale = ref_norm2(c1) / ref_norm2(c2);
        for (size_t j = 0; j < K; ++j) {
            z2[j] = c2[j] * scale;
        }
        const auto d_base = gate.evaluate_stage2_top64(z1.data(), z2.data(), K);
        record_c(d_base, gl::Stage2Status::RejectCosineLow);

        // Regression test (Opus P1-4): +100 and -500 offset MUST still reject!
        std::vector<double> z1_p100(K), z2_p100(K), z1_m500(K), z2_m500(K);
        for (size_t j = 0; j < K; ++j) {
            z1_p100[j] = z1[j] + 100.0;
            z2_p100[j] = z2[j] + 100.0;
            z1_m500[j] = z1[j] - 500.0;
            z2_m500[j] = z2[j] - 500.0;
        }
        const auto d_p100 =
            gate.evaluate_stage2_top64(z1_p100.data(), z2_p100.data(), K);
        const auto d_m500 =
            gate.evaluate_stage2_top64(z1_m500.data(), z2_m500.data(), K);
        record_c(d_p100, gl::Stage2Status::RejectCosineLow);
        record_c(d_m500, gl::Stage2Status::RejectCosineLow);
        CHECK(std::abs(d_p100.cos_z_top64 - d_base.cos_z_top64) < 1e-12);
        CHECK(std::abs(d_m500.cos_z_top64 - d_base.cos_z_top64) < 1e-12);
        CHECK(std::abs(d_p100.norm_ratio - d_base.norm_ratio) < 1e-12);
        const auto d_full_p100 =
            gate.evaluate_stage2(z1_p100.data(), z2_p100.data(), K);
        record_c(d_full_p100, gl::Stage2Status::RejectCosineLow);
    }
    // (iv) Centered norm shrinkage below 0.85 (with H2 < H1 and cos_c >= 0.990)
    {
        std::vector<double> z1(K, -12.0);
        z1[0] = 3.0;
        z1[1] = 2.7;
        std::vector<double> z2(K, -9.0);
        z2[0] = 3.0;
        z2[1] = 1.5;  // sharper top-1/top-2 (H2 < H1), cos_c > 0.995, norm_ratio ~ 0.75
        const auto d_shr = gate.evaluate_stage2_top64(z1.data(), z2.data(), K);
        record_c(d_shr, gl::Stage2Status::RejectNormRatioOutOfRange);
        CHECK(d_shr.cos_z_top64 >= 0.990 && d_shr.norm_ratio < 0.85);
    }
    // (v) Centered norm blowup above 1.15 (cos_c == 1.0 and H2 < H1), +100 offset
    {
        std::vector<double> z1(K, 10.0);
        z1[0] = 11.5;
        z1[1] = 10.5;
        std::vector<double> z2(K);
        for (size_t j = 0; j < K; ++j) {
            z2[j] = 1.25 * z1[j];
        }
        record_c(gate.evaluate_stage2_top64(z1.data(), z2.data(), K),
                 gl::Stage2Status::RejectNormRatioOutOfRange);
        std::vector<double> z1_off(K), z2_off(K);
        for (size_t j = 0; j < K; ++j) {
            z1_off[j] = z1[j] + 100.0;
            z2_off[j] = z2[j] + 100.0;
        }
        record_c(gate.evaluate_stage2_top64(z1_off.data(), z2_off.data(), K),
                 gl::Stage2Status::RejectNormRatioOutOfRange);
    }
    // (vi) NaN / Inf / Zero-norm / Constant vector
    {
        std::vector<double> z1(K, 1.0);
        std::vector<double> z2 = z1;
        z2[3] = std::numeric_limits<double>::quiet_NaN();
        record_c(gate.evaluate_stage2_top64(z1.data(), z2.data(), K),
                 gl::Stage2Status::RejectInvalidInput);
        std::vector<double> z0(K, 0.0);
        record_c(gate.evaluate_stage2_top64(z0.data(), z1.data(), K),
                 gl::Stage2Status::RejectInvalidInput);
        std::vector<double> z_const(K, 100.0);
        record_c(gate.evaluate_stage2_top64(z_const.data(), z_const.data(), K),
                 gl::Stage2Status::RejectInvalidInput);
    }
    // (vii) Out-of-Top-64 negative blowout caught by centered full-vocab norm ratio
    {
        std::vector<double> z1(V, 0.0);
        for (size_t j = 4; j < V; ++j) {
            z1[j] = 8.0 - 0.14 * static_cast<double>(j);
        }
        z1[0] = 12.15;
        z1[1] = 11.75;
        z1[2] = 11.45;
        z1[3] = 11.20;
        std::vector<double> z2 = z1;
        z2[0] = z1[0] - 0.50;
        z2[1] = z1[1] + 0.85;
        z2[2] = z1[2] - 0.15;
        z2[3] = z1[3] - 0.15;
        z2[V - 1] = -200.0;  // outside Top-64 of both z1 and z2!
        const auto d_neg = gate.evaluate_stage2(z1.data(), z2.data(), V);
        record_c(d_neg, gl::Stage2Status::RejectNormRatioOutOfRange);
        CHECK(d_neg.cos_z_top64 >= 0.990 && d_neg.full_norm_ratio > 1.15);
    }
    // (viii) Regression test (Opus P1-4): positive spike outside Top-64 at
    // large vocab (V = 147,456): body near 10, one outside token jumps to 30!
    {
        constexpr size_t kBigV = 147456;
        std::vector<double> z1(kBigV, 10.0);
        z1[0] = 12.2;
        z1[1] = 11.8;
        z1[2] = 11.5;
        std::vector<double> z2 = z1;
        z2[kBigV - 1] = 30.0;  // enters Top-64(z_eval), NOT Top-64(z1)!
        const auto d_spk = gate.evaluate_stage2(z1.data(), z2.data(), kBigV);
        record_c(d_spk, gl::Stage2Status::RejectCosineLow);
        CHECK(d_spk.norm_ratio > 1.15 && d_spk.cos_z_top64 < 0.990);

        // Same spike shifted by +100 (body 110, spike 130) MUST still reject identically.
        for (size_t j = 0; j < kBigV; ++j) {
            z1[j] += 100.0;
            z2[j] += 100.0;
        }
        const auto d_spk_off = gate.evaluate_stage2(z1.data(), z2.data(), kBigV);
        record_c(d_spk_off, gl::Stage2Status::RejectCosineLow);
        CHECK(std::abs(d_spk_off.cos_z_top64 - d_spk.cos_z_top64) < 1e-12);
        CHECK(std::abs(d_spk_off.norm_ratio - d_spk.norm_ratio) < 1e-12);

        // Even with noisy body so full-vocab norm_ratio stays near 1.0, union
        // support Top-64(z1) U Top-64(z_eval) STILL catches the +20 spike!
        for (size_t j = 3; j < kBigV; ++j) {
            z1[j] = 10.0 + ((j & 1) ? 0.5 : -0.5);
            z2[j] = z1[j];
        }
        z1[0] = 12.2;
        z1[1] = 11.8;
        z1[2] = 11.5;
        z2[0] = 12.2;
        z2[1] = 11.8;
        z2[2] = 11.5;
        z2[kBigV - 1] = 30.0;
        const auto d_spk_noisy = gate.evaluate_stage2(z1.data(), z2.data(), kBigV);
        record_c(d_spk_noisy, gl::Stage2Status::RejectCosineLow);
        CHECK(d_spk_noisy.full_norm_ratio >= 0.85 &&
              d_spk_noisy.full_norm_ratio <= 1.15);
        CHECK(d_spk_noisy.norm_ratio > 1.15 && d_spk_noisy.cos_z_top64 < 0.990);
    }
    // (ix) Regression test (Opus P2): -inf masked logits trigger safe Pass-1
    // fallback with masked_inf_fallback == true and counter increment.
    {
        gl::GhostGenerateGate mask_gate;
        CHECK(mask_gate.masked_inf_fallbacks() == 0);
        const double ninf = -std::numeric_limits<double>::infinity();
        std::vector<double> z1_m(K, 1.0);
        std::vector<double> z2_m(K, 1.0);
        z1_m[0] = 3.0;
        z1_m[1] = 2.0;
        z2_m[0] = 3.5;
        z2_m[1] = 1.5;
        z1_m[5] = ninf;
        z2_m[5] = ninf;

        const auto ms1 = mask_gate.evaluate_stage1_logits(z1_m.data(), K);
        CHECK(!ms1.run_pass2 && ms1.masked_inf_fallback);
        CHECK(mask_gate.masked_inf_fallbacks() == 1);

        const auto ms2_top =
            mask_gate.evaluate_stage2_top64(z1_m.data(), z2_m.data(), K);
        CHECK(!ms2_top.accepted && ms2_top.gamma_accepted == 0.0 &&
              ms2_top.masked_inf_fallback);
        CHECK(mask_gate.masked_inf_fallbacks() == 2);

        const auto ms2_full =
            mask_gate.evaluate_stage2(z1_m.data(), z2_m.data(), K);
        CHECK(!ms2_full.accepted && ms2_full.gamma_accepted == 0.0 &&
              ms2_full.masked_inf_fallback);
        CHECK(mask_gate.masked_inf_fallbacks() == 3);

        // NaN, +inf, and all -inf must NOT increment masked_inf_fallbacks.
        std::vector<double> z_bad = z1_m;
        z_bad[0] = std::numeric_limits<double>::quiet_NaN();
        const auto ms_nan = mask_gate.evaluate_stage2(z_bad.data(), z2_m.data(), K);
        CHECK(!ms_nan.accepted && !ms_nan.masked_inf_fallback);
        z_bad[0] = std::numeric_limits<double>::infinity();
        const auto ms_pinf = mask_gate.evaluate_stage2(z_bad.data(), z2_m.data(), K);
        CHECK(!ms_pinf.accepted && !ms_pinf.masked_inf_fallback);
        std::vector<double> z_all_ninf(K, ninf);
        const auto ms_all =
            mask_gate.evaluate_stage2(z_all_ninf.data(), z2_m.data(), K);
        CHECK(!ms_all.accepted && !ms_all.masked_inf_fallback);
        CHECK(mask_gate.masked_inf_fallbacks() == 3);

        mask_gate.reset_masked_inf_fallbacks();
        CHECK(mask_gate.masked_inf_fallbacks() == 0);

        // Regression test (ReReview P2-1): atomic counter stays copy/move-able.
        static_assert(std::is_copy_constructible_v<gl::GhostGenerateGate>);
        static_assert(std::is_copy_assignable_v<gl::GhostGenerateGate>);
        static_assert(std::is_move_constructible_v<gl::GhostGenerateGate>);
        static_assert(std::is_move_assignable_v<gl::GhostGenerateGate>);
        const auto ms_bump = mask_gate.evaluate_stage1_logits(z1_m.data(), K);
        CHECK(ms_bump.masked_inf_fallback && mask_gate.masked_inf_fallbacks() == 1);
        gl::GhostGenerateGate copied_ctor(mask_gate);
        CHECK(copied_ctor.masked_inf_fallbacks() == 1);
        gl::GhostGenerateGate copied_assign;
        copied_assign = copied_ctor;
        CHECK(copied_assign.masked_inf_fallbacks() == 1);
        gl::GhostGenerateGate moved_ctor(std::move(copied_assign));
        CHECK(moved_ctor.masked_inf_fallbacks() == 1);
        gl::GhostGenerateGate moved_assign;
        moved_assign = std::move(moved_ctor);
        CHECK(moved_assign.masked_inf_fallbacks() == 1);
    }
    CHECK(c_accepted == 0);

    // --- Regime D: Pass-3 Lyapunov stop rule (hard cap K_max = 3) ---
    {
        const std::vector<double> d1 = {1.0, 0.0, 0.0, 0.0};
        const std::vector<double> d2_ok = {0.7, 0.1, 0.0, 0.0};  // ||d2||=0.707 < 0.85
        const auto p_ok = gate.evaluate_pass3_vectors(
            d1.data(), d2_ok.data(), d1.size(), 1.5, 1.2, 1.2, 2);
        CHECK(p_ok.allow_pass3 && p_ok.status == gl::Pass3Status::AllowPass3);
        CHECK(p_ok.l_hat < 0.85 && p_ok.dot_d1_d2 > 0.0);

        // Hard cap at K_max = 3 (completed_passes = 3 or 4 never allowed)
        const auto p_cap3 = gate.evaluate_pass3_vectors(
            d1.data(), d2_ok.data(), d1.size(), 1.5, 1.2, 1.2, 3);
        CHECK(!p_cap3.allow_pass3 && p_cap3.status == gl::Pass3Status::StopHardCap);
        const auto p_cap4 = gate.evaluate_pass3(1.0, 0.5, 0.5, 1.5, 1.0, 0.5, 4);
        CHECK(!p_cap4.allow_pass3 && p_cap4.status == gl::Pass3Status::StopHardCap);

        // Non-contractive boundary (L_hat == 0.85 and > 0.85)
        const auto p_l_eq = gate.evaluate_pass3(1.0, 0.85, 0.5, 1.5, 1.0, 0.5, 2);
        CHECK(!p_l_eq.allow_pass3 &&
              p_l_eq.status == gl::Pass3Status::StopNotContractive);
        const auto p_l_hi = gate.evaluate_pass3(1.0, 1.1, 0.5, 1.5, 1.0, 0.5, 2);
        CHECK(!p_l_hi.allow_pass3 &&
              p_l_hi.status == gl::Pass3Status::StopNotContractive);

        // Non-aligned / oscillating delta
        const auto p_dot0 = gate.evaluate_pass3(1.0, 0.5, 0.0, 1.5, 1.0, 0.5, 2);
        CHECK(!p_dot0.allow_pass3 &&
              p_dot0.status == gl::Pass3Status::StopNonAlignedDelta);
        const auto p_dotn = gate.evaluate_pass3(1.0, 0.5, -0.2, 1.5, 1.0, 0.5, 2);
        CHECK(!p_dotn.allow_pass3 &&
              p_dotn.status == gl::Pass3Status::StopNonAlignedDelta);

        // Entropy drop too small (boundary 0.15)
        const auto p_heq = gate.evaluate_pass3(1.0, 0.5, 0.4, 1.5, 1.35, 0.5, 2);
        CHECK(!p_heq.allow_pass3 &&
              p_heq.status == gl::Pass3Status::StopEntropyDropTooSmall);

        // Margin already confident (boundary 2.0)
        const auto p_meq = gate.evaluate_pass3(1.0, 0.5, 0.4, 1.5, 1.0, 2.0, 2);
        CHECK(!p_meq.allow_pass3 &&
              p_meq.status == gl::Pass3Status::StopMarginConfident);

        // Zero Delta_1 rejected cleanly
        const auto p_z1 = gate.evaluate_pass3(0.0, 0.5, 0.0, 1.5, 1.0, 0.5, 2);
        CHECK(!p_z1.allow_pass3 &&
              p_z1.status == gl::Pass3Status::StopInvalidInput);

        // Regression test (Opus P2): k_max = 10 MUST still hard-cap at 3!
        gl::GhostGenerateConfig hi_cfg;
        hi_cfg.k_max = 10;
        gl::GhostGenerateGate hi_gate(hi_cfg);
        const auto p_hi_2 = hi_gate.evaluate_pass3_vectors(
            d1.data(), d2_ok.data(), d1.size(), 1.5, 1.2, 1.2, 2);
        CHECK(p_hi_2.allow_pass3 &&
              p_hi_2.status == gl::Pass3Status::AllowPass3);
        const auto p_hi_3 = hi_gate.evaluate_pass3_vectors(
            d1.data(), d2_ok.data(), d1.size(), 1.5, 1.2, 1.2, 3);
        CHECK(!p_hi_3.allow_pass3 &&
              p_hi_3.status == gl::Pass3Status::StopHardCap);
        const auto p_hi_9 = hi_gate.evaluate_pass3(1.0, 0.5, 0.5, 1.5, 1.0, 0.5, 9);
        CHECK(!p_hi_9.allow_pass3 &&
              p_hi_9.status == gl::Pass3Status::StopHardCap);

        // Stricter k_max = 2 stops at completed_passes = 2.
        gl::GhostGenerateConfig lo_cfg;
        lo_cfg.k_max = 2;
        gl::GhostGenerateGate lo_gate(lo_cfg);
        const auto p_lo_2 = lo_gate.evaluate_pass3(1.0, 0.5, 0.5, 1.5, 1.0, 0.5, 2);
        CHECK(!p_lo_2.allow_pass3 &&
              p_lo_2.status == gl::Pass3Status::StopHardCap);
    }

    std::printf("[GhostGenerateGate] A_accept=%d/%d (deriv_accept=%d) "
                "B_skip=%d/%d C_accept=%d/%d\n",
                a_stage2_accept, a_total, a_deriv_would_accept, b_skipped,
                b_total, c_accepted, c_total);
}

// ============================================================================
// Suite 3: verify_ghost_frontier exact distribution enumeration (TVD < 1e-15)
// ============================================================================
double enumerate_exact_tvd(const std::vector<double>& p1,
                           const std::vector<double>& p2) {
    const size_t n = p1.size();
    std::vector<double> out_pmf(n, 0.0);

    // Build exact residual CDF breakpoints matching max(0, p2 - p1).
    std::vector<double> res(n, 0.0);
    double r_mass = 0.0;
    for (size_t y = 0; y < n; ++y) {
        if (p2[y] > p1[y]) {
            res[y] = p2[y] - p1[y];
            r_mass += res[y];
        }
    }

    for (size_t x = 0; x < n; ++x) {
        if (p1[x] <= 0.0) {
            continue;
        }
        const double alpha = std::min(1.0, p2[x] / p1[x]);
        if (alpha > 0.0) {
            const auto acc =
                gl::verify_ghost_frontier(p1.data(), p2.data(), n, x, 0.0, 0.0);
            CHECK(acc.valid && acc.accepted && !acc.discard_wave_n_plus_1 &&
                  acc.emitted_token == x);
            out_pmf[x] += p1[x] * alpha;
        }
        if (alpha < 1.0 && r_mass > 0.0) {
            const double u_rej = std::nextafter(1.0, 0.0);
            double cdf_prev = 0.0;
            for (size_t y = 0; y < n; ++y) {
                if (res[y] <= 0.0) {
                    continue;
                }
                const double cdf_curr = cdf_prev + res[y] / r_mass;
                const double u_mid = 0.5 * (cdf_prev + cdf_curr);
                const auto rej = gl::verify_ghost_frontier(
                    p1.data(), p2.data(), n, x, u_rej,
                    std::min(u_mid, u_rej));
                CHECK(rej.valid && !rej.accepted && rej.discard_wave_n_plus_1);
                CHECK(rej.emitted_token == y);
                out_pmf[rej.emitted_token] += p1[x] * (1.0 - alpha) * (res[y] / r_mass);
                cdf_prev = cdf_curr;
            }
        }
    }
    return gl::total_variation_distance(out_pmf.data(), p2.data(), n);
}

void test_verify_ghost_frontier() {
    double max_tvd = 0.0;
    double max_analytic_tvd = 0.0;

    // Deterministic edge cases including zero-support entries & disjoint supports
    const std::vector<std::pair<std::vector<double>, std::vector<double>>> cases = {
        // Identical
        {{0.25, 0.25, 0.5, 0.0}, {0.25, 0.25, 0.5, 0.0}},
        // Disjoint supports
        {{1.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.4, 0.6}},
        // Interior + trailing zero supports
        {{0.0, 0.7, 0.0, 0.3, 0.0}, {0.2, 0.1, 0.0, 0.7, 0.0}},
        // Mixed zero supports + tiny mass
        {{0.5, 0.0, 0.5 - 1e-12, 1e-12, 0.0}, {0.1, 0.4, 0.0, 0.5, 0.0}},
        // Single support shifted
        {{0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}},
        // General asymmetric 5-way
        {{0.4, 0.3, 0.15, 0.1, 0.05}, {0.05, 0.5, 0.25, 0.0, 0.2}},
    };

    for (const auto& [p1, p2] : cases) {
        const double tvd = enumerate_exact_tvd(p1, p2);
        max_tvd = std::max(max_tvd, tvd);
        CHECK(tvd < 1e-15);

        const auto analytic =
            gl::ghost_frontier_exact_pmf(p1.data(), p2.data(), p1.size());
        const double atvd =
            gl::total_variation_distance(analytic.data(), p2.data(), p2.size());
        max_analytic_tvd = std::max(max_analytic_tvd, atvd);
        CHECK(atvd < 1e-15);
    }

    // 100 random distributions (some sparse with zero-support entries)
    TestRng rng(0xF80471E800000003ULL);
    for (int c = 0; c < 100; ++c) {
        const size_t n = 2 + static_cast<size_t>(rng.next_u64() % 15);
        std::vector<double> p1(n, 0.0), p2(n, 0.0);
        double s1 = 0.0, s2 = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if (c % 3 != 0 || rng.uniform() > 0.3) {
                p1[i] = -std::log(std::max(1e-12, rng.uniform()));
            }
            if (c % 3 != 0 || rng.uniform() > 0.3) {
                p2[i] = -std::log(std::max(1e-12, rng.uniform()));
            }
            s1 += p1[i];
            s2 += p2[i];
        }
        if (s1 <= 0.0) {
            p1[0] = 1.0;
            s1 = 1.0;
        }
        if (s2 <= 0.0) {
            p2[n - 1] = 1.0;
            s2 = 1.0;
        }
        for (size_t i = 0; i < n; ++i) {
            p1[i] /= s1;
            p2[i] /= s2;
        }
        const double tvd = enumerate_exact_tvd(p1, p2);
        max_tvd = std::max(max_tvd, tvd);
        CHECK(tvd < 1e-15);
    }

    // Trailing zero-support guard at u_resample = nextafter(1.0, 0.0)
    {
        const std::vector<double> p1 = {1.0, 0.0, 0.0, 0.0};
        const std::vector<double> p2 = {0.0, 0.3, 0.7, 0.0};
        const double u_max = std::nextafter(1.0, 0.0);
        const auto r = gl::verify_ghost_frontier(p1.data(), p2.data(), p1.size(),
                                                 0, u_max, u_max);
        CHECK(r.valid && !r.accepted && r.discard_wave_n_plus_1);
        CHECK(r.emitted_token == 2);  // NEVER index 3 (zero support)!

        // Regression test (Opus P2): Zero-support frontier_token (p1[x] == 0)
        // MUST return valid == false (wrong p1 passed).
        const auto rz = gl::verify_ghost_frontier(p1.data(), p2.data(), p1.size(),
                                                  2, 0.0, 0.5);
        CHECK(!rz.valid);

        // Regression test (Opus P2): Unnormalized PMF (|sum - 1| > 1e-4) rejected.
        const std::vector<double> unnorm_5 = {1.0, 2.0, 2.0, 0.0};
        CHECK(!gl::verify_ghost_frontier(unnorm_5.data(), p2.data(),
                                         unnorm_5.size(), 1, 0.1, 0.1)
                   .valid);
        CHECK(!gl::verify_ghost_frontier(p1.data(), unnorm_5.data(), p1.size(),
                                         0, 0.1, 0.1)
                   .valid);
        CHECK(gl::ghost_frontier_exact_pmf(unnorm_5.data(), p2.data(),
                                           unnorm_5.size())
                  .empty());
        const std::vector<double> drift_hi = {0.5002, 0.5, 0.0, 0.0};
        const std::vector<double> drift_lo = {0.4998, 0.5, 0.0, 0.0};
        const std::vector<double> drift_ok = {0.50005, 0.5, 0.0, 0.0};
        CHECK(!gl::verify_ghost_frontier(drift_hi.data(), p2.data(), 4, 0, 0.1,
                                         0.1)
                   .valid);
        CHECK(!gl::verify_ghost_frontier(drift_lo.data(), p2.data(), 4, 0, 0.1,
                                         0.1)
                   .valid);
        CHECK(gl::verify_ghost_frontier(drift_ok.data(), p2.data(), 4, 0, 0.1,
                                        0.1)
                  .valid);

        // Invalid inputs
        CHECK(!gl::verify_ghost_frontier(p1.data(), p2.data(), p1.size(), 9, 0.1,
                                         0.1)
                   .valid);
        CHECK(!gl::verify_ghost_frontier(p1.data(), p2.data(), p1.size(), 0, 1.0,
                                         0.1)
                   .valid);
        const std::vector<double> bad = {-0.1, 1.1, 0.0, 0.0};
        CHECK(!gl::verify_ghost_frontier(bad.data(), p2.data(), bad.size(), 1,
                                         0.1, 0.1)
                   .valid);
    }

    std::printf("[verify_ghost_frontier] max_enum_TVD=%.3e max_analytic_TVD=%.3e\n",
                max_tvd, max_analytic_tvd);
}

// ============================================================================
// Suite 4: evaluate_ghost_controls (Opus's Mandatory Control-Check Harness)
// ============================================================================
void test_evaluate_ghost_controls() {
    constexpr size_t V = 64;
    TestRng rng(0xC047801500000004ULL);

    // (a) Fake temperature-shrinkage gain (norm_z = 0.9989 check!)
    std::vector<double> z1(V, 0.0);
    for (size_t i = 0; i < V; ++i) {
        z1[i] = rng.normal() * 3.0;
    }
    // Pass-1 is wrong & overconfident on token 0; gold is token 1.
    z1[0] = 10.0;
    z1[1] = 7.5;
    std::vector<double> z2_fake(V);
    constexpr double kShrink = 0.9989;
    for (size_t i = 0; i < V; ++i) {
        z2_fake[i] = kShrink * z1[i];
    }

    const auto r_fake = gl::evaluate_ghost_controls(z1.data(), z2_fake.data(), V, 1);
    CHECK(r_fake.valid && r_fake.orth_valid);
    CHECK(std::abs(r_fake.norm_ratio - kShrink) < 1e-13);
    CHECK(std::abs(r_fake.effective_temp - (1.0 / kShrink)) < 1e-13);
    CHECK(r_fake.gain_pass2 > 0.0);       // naive gain looks positive!
    CHECK(r_fake.gain_temp_ctrl > 0.0);   // control catches it!
    CHECK(std::abs(r_fake.net_gain_vs_temp) < 1e-12);
    CHECK(!r_fake.beats_both_controls);
    CHECK(r_fake.max_temp_norm_err < 1e-12);
    CHECK(r_fake.max_orth_norm_err < 1e-12);
    CHECK(r_fake.max_orth_cos_z1 < 1e-12);
    CHECK(r_fake.max_orth_mean_abs < 1e-12);

    // (a2) Regression test (Opus P1-5): +100 offset fake temperature scaling
    // z2 = 100 + 0.8 * (z1 - 100) MUST yield net_gain_vs_temp ~ 0 and fail!
    std::vector<double> z1_off(V), z2_off(V);
    for (size_t i = 0; i < V; ++i) {
        z1_off[i] = 100.0 + z1[i];
        z2_off[i] = 100.0 + 0.8 * (z1_off[i] - 100.0);
    }
    const auto r_off =
        gl::evaluate_ghost_controls(z1_off.data(), z2_off.data(), V, 1);
    CHECK(r_off.valid && r_off.orth_valid);
    CHECK(std::abs(r_off.norm_ratio - 0.8) < 1e-12);
    CHECK(std::abs(r_off.effective_temp - 1.25) < 1e-12);
    CHECK(r_off.gain_pass2 > 0.0);
    CHECK(std::abs(r_off.net_gain_vs_temp) < 1e-12);
    CHECK(!r_off.beats_both_controls);
    CHECK(r_off.max_temp_norm_err < 1e-12);
    CHECK(r_off.max_orth_norm_err < 1e-12);
    CHECK(r_off.max_orth_cos_z1 < 1e-12);
    CHECK(r_off.max_orth_mean_abs < 1e-12);

    // (a3) Regression test (ReReview P1-5): exact float counterexample
    // V=64, z1={100.0f, 104.0f x32, 105.0f x31}, gold_idx=0,
    // z2[i] = 100.0f + 0.8f * (z1[i] - 100.0f) MUST reject!
    {
        std::vector<float> z1_fc(V, 104.0f);
        z1_fc[0] = 100.0f;
        for (size_t i = 33; i < V; ++i) {
            z1_fc[i] = 105.0f;
        }
        std::vector<float> z2_fc(V);
        for (size_t i = 0; i < V; ++i) {
            z2_fc[i] = 100.0f + 0.8f * (z1_fc[i] - 100.0f);
        }
        const auto r_fc =
            gl::evaluate_ghost_controls(z1_fc.data(), z2_fc.data(), V, 0);
        CHECK(r_fc.valid && r_fc.orth_valid);
        CHECK(r_fc.gain_pass2 > 0.0);
        CHECK(!r_fc.beats_both_controls);

        std::vector<gl::GhostControlSample<float>> s_fc(4, {z1_fc.data(), z2_fc.data(), V, 0});
        const auto sum_fc = gl::evaluate_ghost_controls_batch(s_fc);
        CHECK(sum_fc.count == 4 && !sum_fc.beats_both_controls);
    }

    // (a4) Regression test (ReReview P1-5): high-offset double (+1e6) pure scaling!
    {
        std::vector<double> z1_hi(V, 1e6 + 4.0);
        z1_hi[0] = 1e6;
        for (size_t i = 33; i < V; ++i) {
            z1_hi[i] = 1e6 + 5.0;
        }
        std::vector<double> z2_hi(V);
        for (size_t i = 0; i < V; ++i) {
            z2_hi[i] = 1e6 + 0.8 * (z1_hi[i] - 1e6);
        }
        const auto r_hi =
            gl::evaluate_ghost_controls(z1_hi.data(), z2_hi.data(), V, 0);
        CHECK(r_hi.valid && r_hi.orth_valid);
        CHECK(r_hi.gain_pass2 > 0.0);
        CHECK(!r_hi.beats_both_controls);

        std::vector<gl::GhostControlSample<double>> s_hi(4, {z1_hi.data(), z2_hi.data(), V, 0});
        const auto sum_hi = gl::evaluate_ghost_controls_batch(s_hi);
        CHECK(sum_hi.count == 4 && !sum_hi.beats_both_controls);
    }

    // (b) Real directional multi-hop gain (even WITH exact centered 0.9989 norm ratio!)
    std::vector<double> z1_c(V), z2_real(V);
    double z1_mean = 0.0;
    for (double v : z1) {
        z1_mean += v;
    }
    z1_mean /= static_cast<double>(V);
    for (size_t i = 0; i < V; ++i) {
        z1_c[i] = z1[i] - z1_mean;
    }
    z2_real = z1_c;
    z2_real[0] -= 1.2;
    z2_real[1] += 2.6;
    double z2_mean = 0.0;
    for (double v : z2_real) {
        z2_mean += v;
    }
    z2_mean /= static_cast<double>(V);
    for (double& v : z2_real) {
        v -= z2_mean;
    }
    const double target_norm = kShrink * ref_norm2(z1_c);
    const double cur_norm = ref_norm2(z2_real);
    for (double& v : z2_real) {
        v *= (target_norm / cur_norm);
    }

    const auto r_real = gl::evaluate_ghost_controls(z1.data(), z2_real.data(), V, 1);
    CHECK(r_real.valid && r_real.orth_valid);
    CHECK(std::abs(r_real.norm_ratio - kShrink) < 1e-12);
    CHECK(r_real.net_gain_vs_temp > 1.0);
    CHECK(r_real.net_gain_vs_orth > 1.0);
    CHECK(r_real.net_gain_vs_orth_p95 > 1.0);
    CHECK(r_real.beats_both_controls);
    CHECK(r_real.max_orth_cos_z1 < 1e-12);
    CHECK(r_real.max_orth_cos_delta < 1e-12);
    CHECK(r_real.max_orth_mean_abs < 1e-12);
    CHECK(r_real.max_orth_norm_err < 1e-12);
    CHECK(r_real.max_temp_norm_err < 1e-12);

    // (c) Verify offset fake shrinkage & random orthogonal perturbation batches
    // BOTH fail paired LCB controls while real directional batch passes!
    std::vector<std::vector<double>> z1_batch(32, std::vector<double>(V));
    std::vector<std::vector<double>> z2_rand_batch(32, std::vector<double>(V));
    std::vector<std::vector<double>> z2_fake_batch(32, std::vector<double>(V));
    std::vector<std::vector<double>> z1_off_batch(32, std::vector<double>(V));
    std::vector<std::vector<double>> z2_off_batch(32, std::vector<double>(V));
    std::vector<std::vector<double>> z2_real_batch(32, std::vector<double>(V));
    std::vector<gl::GhostControlSample<double>> s_rand(32), s_fake(32),
        s_off(32), s_real(32);

    for (size_t b = 0; b < 32; ++b) {
        for (size_t i = 0; i < V; ++i) {
            z1_batch[b][i] = rng.normal() * 2.5;
        }
        z1_batch[b][0] = 9.0;
        z1_batch[b][1] = 7.0;

        double bm = 0.0;
        for (double v : z1_batch[b]) {
            bm += v;
        }
        bm /= static_cast<double>(V);
        std::vector<double> bc(V);
        for (size_t i = 0; i < V; ++i) {
            bc[i] = z1_batch[b][i] - bm;
        }

        // Fake shrinkage (both unshifted and +100 shifted with alpha=0.8)
        for (size_t i = 0; i < V; ++i) {
            z2_fake_batch[b][i] = kShrink * z1_batch[b][i];
            z1_off_batch[b][i] = 100.0 + z1_batch[b][i];
            z2_off_batch[b][i] = 100.0 + 0.8 * (z1_off_batch[b][i] - 100.0);
        }

        // Centered random orthogonal perturbation of norm 1.5
        std::vector<double> r(V);
        double rm = 0.0;
        for (size_t i = 0; i < V; ++i) {
            r[i] = rng.normal();
            rm += r[i];
        }
        rm /= static_cast<double>(V);
        double dot = 0.0;
        double n1sq = 0.0;
        for (size_t i = 0; i < V; ++i) {
            r[i] -= rm;
            dot += r[i] * bc[i];
            n1sq += bc[i] * bc[i];
        }
        for (size_t i = 0; i < V; ++i) {
            r[i] -= (dot / n1sq) * bc[i];
        }
        const double rn = ref_norm2(r);
        for (size_t i = 0; i < V; ++i) {
            z2_rand_batch[b][i] = bc[i] + r[i] * (1.5 / rn);
        }

        // Real directional gain
        z2_real_batch[b] = z1_batch[b];
        z2_real_batch[b][0] -= 0.8;
        z2_real_batch[b][1] += 2.2;

        s_fake[b] = {z1_batch[b].data(), z2_fake_batch[b].data(), V, 1};
        s_off[b] = {z1_off_batch[b].data(), z2_off_batch[b].data(), V, 1};
        s_rand[b] = {z1_batch[b].data(), z2_rand_batch[b].data(), V, 1};
        s_real[b] = {z1_batch[b].data(), z2_real_batch[b].data(), V, 1};
    }

    const auto sum_fake = gl::evaluate_ghost_controls_batch(s_fake);
    const auto sum_off = gl::evaluate_ghost_controls_batch(s_off);
    const auto sum_rand = gl::evaluate_ghost_controls_batch(s_rand);
    const auto sum_real = gl::evaluate_ghost_controls_batch(s_real);

    CHECK(sum_fake.count == 32 && !sum_fake.beats_both_controls);
    CHECK(std::abs(sum_fake.mean_norm_ratio - kShrink) < 1e-13);
    CHECK(std::abs(sum_fake.mean_net_gain_vs_temp) < 1e-12);
    CHECK(sum_fake.lcb_net_gain_vs_temp < 1e-12);
    CHECK(sum_off.count == 32 && !sum_off.beats_both_controls);
    CHECK(std::abs(sum_off.mean_norm_ratio - 0.8) < 1e-12);
    CHECK(std::abs(sum_off.mean_net_gain_vs_temp) < 1e-12);
    CHECK(sum_off.lcb_net_gain_vs_temp < 1e-12);
    CHECK(sum_rand.count == 32 && !sum_rand.beats_both_controls);
    CHECK(std::abs(sum_rand.mean_net_gain_vs_orth) < 0.15);
    CHECK(sum_rand.lcb_net_gain_vs_orth_p95 < 0.0);
    CHECK(sum_real.count == 32 && sum_real.beats_both_controls);
    CHECK(sum_real.lcb_net_gain_vs_temp > 1.0 &&
          sum_real.lcb_net_gain_vs_orth > 1.0 &&
          sum_real.lcb_net_gain_vs_orth_p95 > 1.0);

    // (c2) Regression test (ReReview P2-6): Student-t critical values for n = 2..30.
    {
        std::vector<gl::GhostControlSample<double>> s2(s_real.begin(), s_real.begin() + 2);
        std::vector<gl::GhostControlSample<double>> s3(s_real.begin(), s_real.begin() + 3);
        std::vector<gl::GhostControlSample<double>> s5(s_real.begin(), s_real.begin() + 5);
        const auto sum2 = gl::evaluate_ghost_controls_batch(s2);
        const auto sum3 = gl::evaluate_ghost_controls_batch(s3);
        const auto sum5 = gl::evaluate_ghost_controls_batch(s5);
        CHECK(std::abs(sum2.lcb_net_gain_vs_temp -
                       (sum2.mean_net_gain_vs_temp - 12.706205 * sum2.se_net_gain_vs_temp)) < 1e-9);
        CHECK(std::abs(sum3.lcb_net_gain_vs_temp -
                       (sum3.mean_net_gain_vs_temp - 4.302653 * sum3.se_net_gain_vs_temp)) < 1e-9);
        CHECK(std::abs(sum5.lcb_net_gain_vs_temp -
                       (sum5.mean_net_gain_vs_temp - 2.776445 * sum5.se_net_gain_vs_temp)) < 1e-9);
        CHECK(std::abs(sum_real.lcb_net_gain_vs_temp -
                       (sum_real.mean_net_gain_vs_temp - 1.96 * sum_real.se_net_gain_vs_temp)) < 1e-9);
        // On a noisy n=2 pair where z=1.96 would falsely pass (>0) while t=12.706 rejects (<0).
        gl::detail::OnlineStats tiny;
        tiny.push(1.0);
        tiny.push(2.0);
        CHECK(tiny.mean - 1.96 * tiny.se() > 0.0);
        CHECK(tiny.lcb95() < 0.0);
    }

    // (d) Direct reference cross-check & edge cases (Delta=0, V=3, V=2, V=1, NaN)
    const double ref_g_real =
        ref_log_softmax_at(z2_real, 1) - ref_log_softmax_at(z1, 1);
    CHECK(std::abs(r_real.gain_pass2 - ref_g_real) < 1e-13);

    const auto r_zero_d = gl::evaluate_ghost_controls(z1.data(), z1.data(), V, 1);
    CHECK(r_zero_d.valid && r_zero_d.orth_valid && !r_zero_d.beats_both_controls);
    CHECK(r_zero_d.net_gain_vs_temp == 0.0 && r_zero_d.net_gain_vs_orth == 0.0 &&
          r_zero_d.net_gain_vs_orth_p95 == 0.0);

    const std::vector<double> v3_1 = {3.0, 1.0, -1.0};
    const std::vector<double> v3_2 = {2.0, 3.0, 0.0};
    const auto r_v3 = gl::evaluate_ghost_controls(v3_1.data(), v3_2.data(), 3, 1);
    CHECK(r_v3.valid && r_v3.orth_valid && r_v3.max_orth_cos_z1 < 1e-12 &&
          r_v3.max_orth_mean_abs < 1e-12);

    // After centering, V = 2 has 0 orthogonal dimensions (V - 2 == 0).
    const std::vector<double> v2_1 = {3.0, 1.0};
    const std::vector<double> v2_2 = {2.0, 3.0};
    const auto r_v2 = gl::evaluate_ghost_controls(v2_1.data(), v2_2.data(), 2, 1);
    CHECK(r_v2.valid && !r_v2.orth_valid && !r_v2.beats_both_controls);

    const std::vector<double> v1_1 = {3.0};
    const std::vector<double> v1_2 = {2.0};
    const auto r_v1 = gl::evaluate_ghost_controls(v1_1.data(), v1_2.data(), 1, 0);
    CHECK(!r_v1.valid && !r_v1.orth_valid && !r_v1.beats_both_controls);

    std::vector<double> z_nan = z1;
    z_nan[0] = std::numeric_limits<double>::quiet_NaN();
    CHECK(!gl::evaluate_ghost_controls(z_nan.data(), z1.data(), V, 1).valid);

    std::printf("[evaluate_ghost_controls] fake(gain=%.6f, temp=%.6f, net_temp=%.3e) "
                "off100_0.8(gain=%.6f, net_temp=%.3e) "
                "real(net_temp=%.6f, orth_p95=%.6f, net_orth_p95=%.6f, "
                "norm_ratio=%.4f) batch_real(lcb_temp=%.6f, lcb_orth_p95=%.6f) "
                "batch_rand(lcb_orth_p95=%.6f)\n",
                r_fake.gain_pass2, r_fake.gain_temp_ctrl, r_fake.net_gain_vs_temp,
                r_off.gain_pass2, r_off.net_gain_vs_temp,
                r_real.net_gain_vs_temp, r_real.p95_gain_orth_ctrl,
                r_real.net_gain_vs_orth_p95, r_real.norm_ratio,
                sum_real.lcb_net_gain_vs_temp, sum_real.lcb_net_gain_vs_orth_p95,
                sum_rand.lcb_net_gain_vs_orth_p95);
}

}  // namespace

int main() {
    test_bayes_gamma_mixture();
    test_ghost_generate_gate();
    test_verify_ghost_frontier();
    test_evaluate_ghost_controls();

    std::printf("SUMMARY: passed=%d failed=%d\n", g_passed, g_failed);
    return (g_failed == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
