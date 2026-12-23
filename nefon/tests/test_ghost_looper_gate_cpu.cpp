#include "nemochonk_ghost_looper_gate.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

// ============================================================================
// Suite 5: FixedShareMixture (Opus Paket #3 §5.4 — 20,000-step Regime Shift)
// ============================================================================
void test_fixed_share_mixture() {
    static_assert(std::is_trivially_copyable_v<gl::FixedShareMixture>);

    // 1. Exact formula verification against direct double-precision computation
    //    including extreme probability near 1.0 where naive 1 - exp(lw) fails.
    {
        constexpr size_t K = 6;
        const double alpha = 1e-4;
        gl::FixedShareMixture fs(K, alpha);
        CHECK(fs.num_experts() == K);
        CHECK(std::abs(fs.alpha_share() - alpha) < 1e-18);
        CHECK(fs.tokens_seen() == 0);
        for (size_t k = 0; k < K; ++k) {
            CHECK(std::abs(fs.weight(k) - (1.0 / 6.0)) < 1e-15);
        }

        // Single step: compare exact log-space update vs direct formula.
        const std::array<double, K> lp = {-0.2, -1.5, -2.0, -3.0, -4.0, -5.0};
        std::array<double, K> unnorm{};
        double s = 0.0;
        for (size_t k = 0; k < K; ++k) {
            unnorm[k] = (1.0 / 6.0) * std::exp(lp[k]);
            s += unnorm[k];
        }
        std::array<double, K> w_expected{};
        for (size_t k = 0; k < K; ++k) {
            const double w_post = unnorm[k] / s;
            w_expected[k] = (1.0 - alpha) * w_post +
                            (alpha / static_cast<double>(K - 1)) * (1.0 - w_post);
        }
        CHECK(fs.update(lp));
        for (size_t k = 0; k < K; ++k) {
            CHECK(std::abs(fs.weight(k) - w_expected[k]) < 1e-14);
        }
        CHECK(std::abs(fs.mix_nll() - (-std::log(s))) < 1e-14);

        // Extreme domination where log_w_post[0] ~ -1e-20: verify no -inf/NaN
        // collapse on non-dominant experts and exact switching floor alpha/(K-1).
        gl::FixedShareMixture extreme(K, 1.0 / 20000.0);
        for (int t = 0; t < 200; ++t) {
            const std::array<double, K> lp_dom = {-0.1, -50.0, -50.0,
                                                  -50.0, -50.0, -50.0};
            CHECK(extreme.update(lp_dom));
        }
        const double expected_floor = (1.0 / 20000.0) / 5.0;
        CHECK(extreme.best_index() == 0);
        CHECK(extreme.weight(0) > 0.9999);
        for (size_t k = 1; k < K; ++k) {
            CHECK(std::isfinite(extreme.log_weight(k)));
            CHECK(std::abs(extreme.weight(k) - expected_floor) / expected_floor <
                  1e-6);
        }
    }

    // 2. 20,000-step mid-session regime shift (Opus Paket #3 43_gate.py check):
    //    Static Bayes suffers ~1,900+ nats regret; Fixed-Share(1/T) achieves
    //    <= 2 ln K + ln T + 1 (<= 14.487 nats, ~12.3 nats empirically!).
    {
        constexpr uint64_t T = 20000;
        constexpr uint64_t kSwitchAt = 10000;
        constexpr size_t K = gl::kNumGammas;

        gl::BayesGammaMixture static_bayes;
        gl::FixedShareMixture fixed_share =
            gl::FixedShareMixture::from_horizon(T, K);
        CHECK(std::abs(fixed_share.alpha_share() - (1.0 / 20000.0)) < 1e-18);

        TestRng rng(0xF1CED54A8E000005ULL);
        double oracle_nll = 0.0;
        uint64_t recovery_steps = T;
        bool recovered = false;

        for (uint64_t t = 0; t < T; ++t) {
            std::array<double, K> lp{};
            if (t < kSwitchAt) {
                // Regime 1: gamma=1.0 (k=5) beats gamma=0.0 (k=0) by ~0.20 nats/tok
                const double noise = rng.uniform(-0.04, 0.04);
                for (size_t k = 0; k < K; ++k) {
                    const double g = gl::kGammaGrid[k];
                    lp[k] = -1.20 + 0.20 * g + noise;
                }
                oracle_nll -= lp[5];
            } else {
                // Regime 2 (mid-session shift!): gamma=0.0 (k=0) beats gamma=1.0 by ~0.30 nats/tok
                const double noise = rng.uniform(-0.04, 0.04);
                for (size_t k = 0; k < K; ++k) {
                    const double g = gl::kGammaGrid[k];
                    lp[k] = -1.00 - 0.30 * g + noise;
                }
                oracle_nll -= lp[0];
            }
            CHECK(static_bayes.update(lp));
            CHECK(fixed_share.update(lp));

            if (t >= kSwitchAt && !recovered && fixed_share.best_index() == 0) {
                recovery_steps = (t - kSwitchAt) + 1;
                recovered = true;
            }
        }

        const double static_switch_regret = static_bayes.mix_nll() - oracle_nll;
        const double fs_switch_regret = fixed_share.mix_nll() - oracle_nll;
        const double loose_bound =
            gl::FixedShareMixture::one_switch_regret_bound(K, T);
        const double exact_bound =
            gl::FixedShareMixture::exact_m_switch_regret_bound(
                K, T, 1, fixed_share.alpha_share());

        CHECK(std::abs(loose_bound - (2.0 * std::log(6.0) + std::log(20000.0) + 1.0)) <
              1e-12);
        CHECK(static_switch_regret > 1500.0);  // Static Bayes collapses under shift!
        CHECK(fs_switch_regret <= loose_bound + 1e-9);
        CHECK(fs_switch_regret <= exact_bound + 1e-9);
        CHECK(fs_switch_regret < 15.0);
        CHECK(recovered && recovery_steps <= 60);
        CHECK(fixed_share.best_index() == 0 && fixed_share.best_gamma() == 0.0);
        CHECK(fixed_share.is_collapsed_to_zero());

        double wsum = 0.0;
        for (size_t k = 0; k < K; ++k) {
            wsum += fixed_share.weight(k);
        }
        CHECK(std::abs(wsum - 1.0) < 1e-12);

        std::printf("[FixedShareMixture] T=%llu shift: static_regret=%.2f nats, "
                    "fixed_share_regret=%.4f nats (bound=%.4f, exact=%.4f), "
                    "recovery=%llu steps\n",
                    static_cast<unsigned long long>(T), static_switch_regret,
                    fs_switch_regret, loose_bound, exact_bound,
                    static_cast<unsigned long long>(recovery_steps));
    }

    // 3. Multi-K (K=2, 16, 64) + multi-switch bound + alpha=0 equivalence to
    //    static Bayes + alpha=1 full switch + float/double/logits/NaN/Inf safety.
    {
        for (size_t K : {size_t{2}, size_t{16}, size_t{64}}) {
            constexpr uint64_t T = 600;
            const double alpha = 3.0 / static_cast<double>(T);
            gl::FixedShareMixture fs(K, alpha);
            CHECK(fs.num_experts() == K);
            double oracle_nll = 0.0;
            std::vector<float> lpf(K, -3.0f);
            for (uint64_t t = 0; t < T; ++t) {
                const size_t best =
                    (t < 150) ? 0 : ((t < 300) ? (K - 1) : ((t < 450) ? (K / 2) : 0));
                std::fill(lpf.begin(), lpf.end(), -3.0f);
                lpf[best] = -0.5f;
                oracle_nll -= static_cast<double>(lpf[best]);
                CHECK(fs.update(lpf));
            }
            const double bound =
                gl::FixedShareMixture::exact_m_switch_regret_bound(K, T, 3, alpha);
            CHECK((fs.mix_nll() - oracle_nll) <= bound + 1e-7);
            const auto wv = fs.weights_vec();
            double sum = 0.0;
            for (double wk : wv) {
                CHECK(std::isfinite(wk) && wk >= 0.0);
                sum += wk;
            }
            CHECK(std::abs(sum - 1.0) < 1e-12);
        }

        // alpha = 0 matches BayesGammaMixture bit-tightly.
        gl::BayesGammaMixture bm;
        gl::FixedShareMixture fs0(gl::kNumGammas, 0.0);
        TestRng rng(0xA1F0A00000000001ULL);
        for (int t = 0; t < 100; ++t) {
            std::array<double, gl::kNumGammas> lp{};
            for (size_t k = 0; k < gl::kNumGammas; ++k) {
                lp[k] = rng.uniform(-8.0, -0.05);
            }
            CHECK(bm.update(lp));
            CHECK(fs0.update(lp));
        }
        CHECK(std::abs(bm.mix_nll() - fs0.mix_nll()) < 1e-12);
        for (size_t k = 0; k < gl::kNumGammas; ++k) {
            CHECK(std::abs(bm.weights()[k] - fs0.weight(k)) < 1e-13);
        }

        // alpha = 1.0 shifts all mass away from posterior winner without NaN.
        gl::FixedShareMixture fs1(4, 1.0);
        const double ninf = -std::numeric_limits<double>::infinity();
        CHECK(fs1.update(std::array<double, 4>{-0.1, ninf, ninf, ninf}));
        CHECK(fs1.weight(0) == 0.0);
        for (size_t k = 1; k < 4; ++k) {
            CHECK(std::abs(fs1.weight(k) - (1.0 / 3.0)) < 1e-13);
        }

        // -inf expert gets revived on next step when alpha > 0.
        gl::FixedShareMixture revive(4, 0.01);
        CHECK(revive.update(std::array<double, 4>{-0.2, ninf, -1.0, -2.0}));
        CHECK(revive.weight(1) > 0.0 && std::isfinite(revive.log_weight(1)));
        CHECK(revive.update(std::array<double, 4>{-5.0, -0.01, -5.0, -5.0}));
        CHECK(std::isfinite(revive.mix_nll()));

        // Invalid inputs rejected atomically without mutating state.
        const auto snap = revive;
        CHECK(!revive.update(std::array<double, 4>{
            std::numeric_limits<double>::quiet_NaN(), -1.0, -1.0, -1.0}));
        CHECK(!revive.update(std::array<double, 4>{
            std::numeric_limits<double>::infinity(), -1.0, -1.0, -1.0}));
        CHECK(!revive.update(std::array<double, 4>{ninf, ninf, ninf, ninf}));
        CHECK(!revive.update(std::array<double, 3>{-1.0, -1.0, -1.0}));
        CHECK(!revive.update(static_cast<const double*>(nullptr), 4));
        CHECK(revive == snap);

        // Freeze & unfreeze + update_from_logits (float + double).
        gl::FixedShareMixture fsl;
        const std::vector<float> z1f = {2.0f, 1.0f, 0.0f, -1.0f};
        const std::vector<float> z2f = {0.5f, 4.0f, 0.0f, -1.0f};
        CHECK(fsl.update_from_logits(z1f.data(), z2f.data(), z1f.size(), 1));
        CHECK(fsl.best_gamma() == 1.0);
        fsl.freeze_for_generation();
        CHECK(fsl.is_frozen());
        const auto frozen_snap = fsl;
        CHECK(!fsl.update_from_logits(z1f.data(), z2f.data(), z1f.size(), 0));
        CHECK(fsl == frozen_snap);
        fsl.unfreeze();
        CHECK(!fsl.is_frozen());
        CHECK(fsl.update_from_logits(z1f.data(), z2f.data(), z1f.size(), 0));
        CHECK(fsl.tokens_seen() == 2);

        // GhostGenerateGate Stage-1 integration with FixedShareMixture.
        gl::GhostGenerateGate ggate;
        gl::FixedShareMixture fs_zero = gl::FixedShareMixture::from_horizon(20000);
        for (int t = 0; t < 20; ++t) {
            CHECK(fs_zero.update(std::array<double, 6>{
                -0.4, -1.4, -2.4, -3.4, -4.4, -6.4}));
        }
        CHECK(fs_zero.is_collapsed_to_zero());
        const auto s1_fs_skip = ggate.evaluate_stage1(0.1, 3.0, fs_zero);
        CHECK(!s1_fs_skip.run_pass2 &&
              s1_fs_skip.status == gl::Stage1Status::SkipBayesZero);
        const auto s1_fs_run = ggate.evaluate_stage1(0.1, 3.0, fsl);
        CHECK(s1_fs_run.run_pass2 &&
              s1_fs_run.status == gl::Stage1Status::RunPass2);
    }
}

// ============================================================================
// Suite 6: VilleEValueGate (Opus Packet #7 — Anytime-Valid <= 5% False Trigger)
// ============================================================================
void test_ville_evalue_gate() {
    static_assert(std::is_trivially_copyable_v<gl::VilleEValueGate>);

    // 1. Anytime-valid H0 test (Gaussian LR, E[lr | H0] == 1 exactly):
    //    4,000 trials x 500 steps -> empirical P(exists t: E_t >= 20 | H0) <= 5%
    //    while naive MAP (> 1.0) suffers massive false-trigger rate (~40%+).
    {
        constexpr int kTrials = 4000;
        constexpr int kSteps = 500;
        constexpr double kMu1 = 0.25;
        TestRng rng(0x5111E00000000006ULL);

        int ville_false_triggers = 0;
        int map_false_triggers = 0;
        for (int tr = 0; tr < kTrials; ++tr) {
            gl::VilleEValueGate gate(20.0);
            bool map_fired = false;
            for (int t = 0; t < kSteps; ++t) {
                const double x = rng.normal();  // H0: N(0, 1)
                const double lr = gl::VilleEValueGate::gaussian_mean_lr(x, kMu1, 1.0);
                // Opus Window #1 P2 (C2): update() is private — the public
                // route is observe_user_text(log_lr) (external source check).
                const auto dec = gate.observe_user_text(std::log(lr));
                if (dec.e_value > 1.0) {
                    map_fired = true;
                }
            }
            if (gate.ever_triggered()) {
                ++ville_false_triggers;
            }
            if (map_fired) {
                ++map_false_triggers;
            }
        }
        const double ville_fpr =
            static_cast<double>(ville_false_triggers) / static_cast<double>(kTrials);
        const double map_fpr =
            static_cast<double>(map_false_triggers) / static_cast<double>(kTrials);

        CHECK(ville_fpr <= 0.05);
        CHECK(map_fpr > 0.30);  // Naive MAP triggers way too often under H0!

        // Also test bounded discrete martingale LR in {0.5, 1.5} (E[lr] == 1.0).
        int disc_false_triggers = 0;
        for (int tr = 0; tr < 2000; ++tr) {
            gl::VilleEValueGate gate(20.0);
            for (int t = 0; t < 400; ++t) {
                const double lr = (rng.next_u64() & 1ULL) ? 1.5 : 0.5;
                gate.observe_user_text(std::log(lr));
            }
            if (gate.ever_triggered()) {
                ++disc_false_triggers;
            }
        }
        const double disc_fpr = static_cast<double>(disc_false_triggers) / 2000.0;
        CHECK(disc_fpr <= 0.05);

        // 2. Rapid detection under H1 (X ~ N(0.5, 1), mu1 = 0.5).
        int h1_detected = 0;
        std::vector<int> detect_steps;
        detect_steps.reserve(500);
        for (int tr = 0; tr < 500; ++tr) {
            gl::VilleEValueGate gate(20.0);
            int first_hit = -1;
            for (int t = 1; t <= 300; ++t) {
                const double x = 0.5 + rng.normal();  // H1
                const double lr = gl::VilleEValueGate::gaussian_mean_lr(x, 0.5, 1.0);
                const auto dec = gate.observe_user_text(std::log(lr));
                if (dec.triggered && first_hit < 0) {
                    first_hit = t;
                }
            }
            if (first_hit > 0) {
                ++h1_detected;
                detect_steps.push_back(first_hit);
            }
        }
        std::sort(detect_steps.begin(), detect_steps.end());
        const int median_detect = detect_steps[detect_steps.size() / 2];
        CHECK(h1_detected >= 495);  // >= 99% power under H1
        CHECK(median_detect <= 45);

        std::printf("[VilleEValueGate] H0_gauss_FPR=%.4f (bound<=0.05, map_FPR=%.4f) "
                    "H0_disc_FPR=%.4f H1_power=%d/500 median_detect=%d steps\n",
                    ville_fpr, map_fpr, disc_fpr, h1_detected, median_detect);
    }

    // 3. Input validation via the PUBLIC observe_* routes (Opus Window #1
    //    P2 C2: update()/update_log_lr() are private now). NaN / +-inf /
    //    negative log_lr clamp to 1.0 safe no-op. NOTE: observe_* takes
    //    log-lr, so raw lr values round-trip through exp(log(lr)) — test
    //    values below were chosen whose round-trip is exact (2.5, 0.5, 40.0)
    //    or whose 1-ULP error cannot flip a threshold comparison.
    {
        gl::VilleEValueGate gate(20.0);
        CHECK(gate.e_value() == 1.0);
        CHECK(std::abs(gate.alpha_bound() - 0.05) < 1e-15);

        auto d1 = gate.observe_user_text(std::log(2.5));  // exp(log(2.5)) == 2.5 exact
        CHECK(!d1.triggered && !d1.lr_sanitized && std::abs(d1.e_value - 2.5) < 1e-15);

        // Non-finite & negative values must NOT mutate e_value!
        const std::array<double, 5> bad_lrs = {
            std::numeric_limits<double>::quiet_NaN(),
            std::numeric_limits<double>::infinity(),
            -std::numeric_limits<double>::infinity(),
            -0.0001,
            -1e9,
        };
        for (size_t i = 0; i < bad_lrs.size(); ++i) {
            // log(NaN)=NaN, log(+inf)=+inf, log(negative)=NaN — all sanitize.
            const auto d = gate.observe_user_text(std::log(bad_lrs[i]));
            CHECK(d.lr_sanitized);
            CHECK(d.lr_applied == 1.0);
            CHECK(std::abs(d.e_value - 2.5) < 1e-15);
            CHECK(!d.triggered);
            CHECK(gate.invalid_lr_count() == i + 1);
        }
        // negative log_lr (log of a negative raw lr) -> NaN -> sanitized
        const auto df_bad = gate.observe_user_text(std::log(-3.0));
        CHECK(df_bad.lr_sanitized && df_bad.lr_applied == 1.0 &&
              std::abs(df_bad.e_value - 2.5) < 1e-15);

        // Exact-threshold boundary crossing through the public route:
        // exp(log(0.5)) == 0.5 and exp(log(40.0)) == 40.0 exactly, so
        // E = 0.5 * 40.0 = 20.0 == threshold triggers exactly.
        {
            gl::VilleEValueGate bg(20.0);
            const auto b1 = bg.observe_user_text(std::log(0.5));
            CHECK(std::abs(b1.e_value - 0.5) < 1e-15 && !b1.triggered);
            const auto b2 = bg.observe_tool_output(std::log(40.0));
            CHECK(b2.triggered && b2.newly_triggered && b2.ever_triggered);
            CHECK(b2.e_value == 20.0);  // exact boundary crossing
        }

        // Trigger crossing + overflow clamp to max_e_value (1e12, never +inf/NaN).
        const auto d_trig = gate.observe_tool_output(std::log(40.0));  // E = 2.5 * 40 = 100
        CHECK(d_trig.triggered && d_trig.newly_triggered && d_trig.ever_triggered);
        CHECK(std::abs(d_trig.e_value - 100.0) < 1e-12);

        const auto d_clamp = gate.observe_user_text(std::log(1e100));
        CHECK(std::isfinite(d_clamp.e_value));
        CHECK(d_clamp.e_value == gate.max_e_value());
        CHECK(d_clamp.triggered && !d_clamp.newly_triggered);

        // Regime-boundary decay at E > 1: min(E, E^0.5) == E^0.5 = sqrt(E)
        // (identical to the old tempering for E >= 1) & multiplicative scale
        // & epoch reset.
        gate.decay_on_regime_boundary(0.5);
        CHECK(std::abs(gate.e_value() - std::sqrt(gate.max_e_value())) /
                  std::sqrt(gate.max_e_value()) <
              1e-12);
        const double before_scale = gate.e_value();
        gate.scale_on_regime_boundary(0.5);
        CHECK(std::abs(gate.e_value() - 0.5 * before_scale) / before_scale < 1e-12);

        const uint64_t steps_before_epoch = gate.steps();
        gate.reset_epoch();
        CHECK(gate.e_value() == 1.0 && gate.log_e_value() == 0.0);
        CHECK(!gate.is_triggered() && !gate.ever_triggered());
        CHECK(gate.steps() == steps_before_epoch);

        // Zero lr_t cleanly sets E_t = 0.0; log_lr NaN/+inf sanitized.
        const auto d_llr_bad = gate.observe_user_text(
            std::numeric_limits<double>::infinity());
        CHECK(d_llr_bad.lr_sanitized && d_llr_bad.e_value == 1.0);
        const auto d_zero = gate.observe_user_text(std::log(0.0));  // log(0) = -inf
        CHECK(!d_zero.lr_sanitized && d_zero.e_value == 0.0 && !d_zero.triggered);
        const auto d_after_zero = gate.observe_user_text(std::log(1e10));
        CHECK(d_after_zero.e_value == 0.0);

        // Deep subnormal underflow: log-space keeps log_e finite while E
        // underflows to exactly 0. Opus Window #1 P2 (C1): decay must NOT
        // resurrect E — the old E^lambda tempering raised E from 0 to
        // exp(-460.5) > 0 here, breaking the supermartingale property across
        // regime boundaries. min(E, E^lambda) keeps E == 0 (exact no-op).
        gl::VilleEValueGate deep(20.0);
        for (int i = 0; i < 400; ++i) {
            deep.observe_user_text(
                std::log(0.1));  // log_e -> 400 * ln(0.1) = -921.03 (< -745!)
        }
        CHECK(deep.e_value() == 0.0);
        CHECK(std::isfinite(deep.log_e_value()) && deep.log_e_value() < -900.0);
        const double deep_log_before = deep.log_e_value();
        deep.decay_on_regime_boundary(0.5);
        CHECK(deep.e_value() == 0.0);  // never raised out of the zero state
        CHECK(deep.log_e_value() == deep_log_before);
    }
}

// ============================================================================
// Suite 6b: Regime-Boundary Decay min(E, E^lambda) — Opus Window #1 P2 (C1)
// ============================================================================
// Simulates one H0 session with regime-boundary tempering every epoch.
// use_fixed_gate = true  -> real VilleEValueGate with the C1 fix
//                            (decay_on_regime_boundary = min(E, E^lambda)).
// use_fixed_gate = false -> reference implementation of the PRE-FIX semantics
//                            (log_e *= lambda, i.e. E <- E^lambda), which
//                            RAISES E whenever E < 1 and breaks the
//                            supermartingale property across boundaries.
static double sim_boundary_fpr(int epochs, int steps_per_epoch, double mu1,
                               double lambda, int trials, uint64_t seed,
                               bool use_fixed_gate, double threshold = 20.0) {
    TestRng rng(seed);
    int triggered_sessions = 0;
    const double log_thr = std::log(threshold);
    for (int t = 0; t < trials; ++t) {
        bool ever = false;
        if (use_fixed_gate) {
            gl::VilleEValueGate gate(threshold);
            for (int ep = 0; ep < epochs && !ever; ++ep) {
                for (int s = 0; s < steps_per_epoch; ++s) {
                    const double x = rng.normal();  // H0: N(0, 1)
                    const double lr =
                        gl::VilleEValueGate::gaussian_mean_lr(x, mu1, 1.0);
                    gate.observe_user_text(std::log(lr));
                    if (gate.is_triggered()) {
                        ever = true;
                        break;
                    }
                }
                if (!ever && ep + 1 < epochs) {
                    gate.decay_on_regime_boundary(lambda);
                    if (gate.is_triggered()) {
                        ever = true;
                    }
                }
            }
            if (gate.ever_triggered()) {
                ever = true;
            }
        } else {
            // PRE-FIX reference: log-space product + E^lambda boundaries.
            double log_e = 0.0;
            for (int ep = 0; ep < epochs && !ever; ++ep) {
                for (int s = 0; s < steps_per_epoch; ++s) {
                    const double x = rng.normal();  // H0: N(0, 1)
                    log_e += mu1 * x - 0.5 * mu1 * mu1;
                    if (log_e >= log_thr) {
                        ever = true;
                        break;
                    }
                }
                if (!ever && ep + 1 < epochs) {
                    log_e *= lambda;  // PRE-FIX BUG: raises E when E < 1!
                    if (log_e >= log_thr) {
                        ever = true;
                    }
                }
            }
        }
        if (ever) {
            ++triggered_sessions;
        }
    }
    return static_cast<double>(triggered_sessions) /
           static_cast<double>(trials);
}

void test_ville_regime_boundary_decay() {
    // 1. Unit semantics: min(E, E^lambda) NEVER increases E.
    {
        // E < 1: decay is an exact no-op (old code raised E: 0.25 -> 0.5).
        gl::VilleEValueGate g_low(20.0);
        g_low.observe_user_text(std::log(0.25));  // E = 0.25 exact
        CHECK(g_low.e_value() == 0.25);
        const double log_low_before = g_low.log_e_value();
        g_low.decay_on_regime_boundary(0.5);
        CHECK(g_low.e_value() == 0.25);
        CHECK(g_low.log_e_value() == log_low_before);

        // E > 1: min(E, E^lambda) == E^lambda (old tempering preserved).
        gl::VilleEValueGate g_high(20.0);
        g_high.observe_user_text(std::log(16.0));  // E ~ 16
        const double e_high_before = g_high.e_value();
        g_high.decay_on_regime_boundary(0.5);
        CHECK(g_high.e_value() < e_high_before);
        CHECK(std::abs(g_high.e_value() - std::sqrt(e_high_before)) /
                  std::sqrt(e_high_before) <
              1e-12);

        // E == 1: exact no-op.
        gl::VilleEValueGate g_one(20.0);
        g_one.decay_on_regime_boundary(0.5);
        CHECK(g_one.e_value() == 1.0 && g_one.log_e_value() == 0.0);

        // E == 0 absorbing (via lr = 0): stays 0, log stays -inf.
        gl::VilleEValueGate g_zero(20.0);
        g_zero.observe_user_text(std::log(0.0));  // -inf -> lr 0 -> E = 0
        CHECK(g_zero.e_value() == 0.0);
        g_zero.decay_on_regime_boundary(0.5);
        CHECK(g_zero.e_value() == 0.0);
        CHECK(g_zero.log_e_value() ==
              -std::numeric_limits<double>::infinity());

        // lambda edge cases: 0 -> epoch reset (fresh budget, documented),
        // 1 -> no-op, >1 clamps to 1, <0 clamps to 0, NaN -> 0 (reset).
        gl::VilleEValueGate g_lam(20.0);
        g_lam.observe_user_text(std::log(4.0));  // E = 4 exact
        g_lam.decay_on_regime_boundary(1.0);
        CHECK(g_lam.e_value() == 4.0);
        g_lam.decay_on_regime_boundary(2.5);  // clamps to 1.0 -> no-op
        CHECK(g_lam.e_value() == 4.0);
        g_lam.decay_on_regime_boundary(0.0);  // exact epoch reset
        CHECK(g_lam.e_value() == 1.0 && g_lam.log_e_value() == 0.0);
        g_lam.observe_user_text(std::log(4.0));
        g_lam.decay_on_regime_boundary(-1.0);  // clamps to 0 -> reset
        CHECK(g_lam.e_value() == 1.0);
        g_lam.observe_user_text(std::log(4.0));
        g_lam.decay_on_regime_boundary(
            std::numeric_limits<double>::quiet_NaN());  // -> 0 -> reset
        CHECK(g_lam.e_value() == 1.0);
    }

    // 2. Randomized never-raise sweep: for random E and lambda in (0, 1],
    //    decay must never increase E (not even by 1 ULP) nor log E.
    //    (lambda <= 0 is an exact epoch RESET — raises E to 1.0 by design,
    //    see the fresh-budget note — and is covered in block 1 above.)
    {
        TestRng rng(0xC1DECA7000000001ULL);
        for (int i = 0; i < 3000; ++i) {
            gl::VilleEValueGate g(20.0);
            // Random E in [1e-300, 1e12] via an external observation.
            const double target_log_e = rng.uniform(-690.0, 27.0);
            g.observe_user_text(target_log_e);
            const double e_before = g.e_value();
            const double log_before = g.log_e_value();
            const double lam = rng.uniform(0.001, 1.0);  // decay range only
            g.decay_on_regime_boundary(lam);
            CHECK(g.e_value() <= e_before);
            CHECK(g.log_e_value() <= log_before);
            CHECK(g.e_value() >= 0.0 && std::isfinite(g.e_value()));
        }
    }

    // 3. Session-level H0 simulation across many temper cycles
    //    (Opus audit: pre-fix FPR 10.3% / 25.8% vs 5% bound for 50x5 / 200x2).
    //    Gaussian lr with mu1 = 1.0: lr = exp(x - 0.5), E[lr | H0] == 1 exactly.
    {
        constexpr double kMu1 = 1.0;
        constexpr double kLam = 0.5;
        constexpr int kTrials = 4000;
        struct Cfg {
            int epochs;
            int steps;
        };
        for (const Cfg cfg : {Cfg{50, 5}, Cfg{200, 2}}) {
            const double fpr_fixed = sim_boundary_fpr(
                cfg.epochs, cfg.steps, kMu1, kLam, kTrials,
                0xC1F1CED0000000FULL + static_cast<uint64_t>(cfg.epochs),
                /*use_fixed_gate=*/true);
            const double fpr_prefix = sim_boundary_fpr(
                cfg.epochs, cfg.steps, kMu1, kLam, kTrials,
                0xC1F1CED0000000FULL + static_cast<uint64_t>(cfg.epochs),
                /*use_fixed_gate=*/false);
            // C1 fix: session-level FPR stays within the 5% Ville bound.
            CHECK(fpr_fixed <= 0.05);
            // Demonstrates the audited bug: pre-fix E^lambda semantics
            // exceed the bound across boundary cycles.
            CHECK(fpr_prefix > 0.05);
            CHECK(fpr_prefix > fpr_fixed);
            std::printf(
                "[VilleRegimeDecay] %dx%d epochs: fixed_FPR=%.4f (<=0.05) "
                "pre_fix_FPR=%.4f (>0.05, audited bug)\n",
                cfg.epochs, cfg.steps, fpr_fixed, fpr_prefix);
        }
    }

    // 4. reset_epoch() fresh-budget caveat (documented in the header):
    //    per-epoch FPR stays <= 5% (each epoch is a fresh anytime-valid
    //    test), but the SESSION-level rate compounds across epochs.
    {
        constexpr double kMu1 = 1.0;
        constexpr int kEpochs = 200;
        constexpr int kSteps = 5;
        constexpr int kTrials = 2000;
        TestRng rng(0xC1E50D000000000FULL);
        uint64_t epoch_triggers = 0;
        uint64_t total_epochs = 0;
        int session_triggers = 0;
        for (int t = 0; t < kTrials; ++t) {
            gl::VilleEValueGate gate(20.0);
            bool session_ever = false;
            for (int ep = 0; ep < kEpochs; ++ep) {
                if (ep > 0) {
                    gate.reset_epoch();  // fresh 5% budget per epoch
                }
                bool epoch_ever = false;
                for (int s = 0; s < kSteps; ++s) {
                    const double x = rng.normal();
                    const double lr =
                        gl::VilleEValueGate::gaussian_mean_lr(x, kMu1, 1.0);
                    const auto d = gate.observe_user_text(std::log(lr));
                    if (d.triggered) {
                        epoch_ever = true;
                    }
                }
                ++total_epochs;
                if (epoch_ever) {
                    ++epoch_triggers;
                    session_ever = true;
                }
            }
            if (session_ever) {
                ++session_triggers;
            }
        }
        const double per_epoch_fpr =
            static_cast<double>(epoch_triggers) /
            static_cast<double>(total_epochs);
        const double session_fpr =
            static_cast<double>(session_triggers) /
            static_cast<double>(kTrials);
        CHECK(per_epoch_fpr <= 0.05);   // fresh budget holds per epoch
        CHECK(session_fpr > 0.5);        // ...but compounds across epochs
        std::printf(
            "[VilleRegimeDecay] reset_epoch %dx%d: per_epoch_FPR=%.4f "
            "(<=0.05) session_FPR=%.4f (fresh-budget compounding)\n",
            kEpochs, kSteps, per_epoch_fpr, session_fpr);
    }
}

// ============================================================================
// Suite 7: Per-Site Delta Clamp (5.7% across 4 Looped NoPE-DSA Blocks)
// ============================================================================
void test_per_site_delta_clamp() {
    CHECK(gl::kSafePerSiteDeltaClamp == 0.057f);
    CHECK(gl::kDefaultLoopedDsaBlocks == 4);
    CHECK(gl::kLoopedNoPeDsaLayers == (std::array<uint32_t, 4>{17, 22, 27, 32}));

    constexpr double g4_safe = gl::max_4block_compound_gain();
    CHECK(g4_safe <= 1.25);
    CHECK(g4_safe > 1.248 && g4_safe < 1.249);

    // Old 19.9% per-site clamp compounded to ~2.067x!
    const double g4_old = gl::compound_gain_for_blocks(0.199, 4);
    CHECK(g4_old > 2.06 && g4_old < 2.07);

    // Exact 4-block limit = 1.25^(1/4) - 1 = 0.05737126...
    const double lim4 = gl::per_site_delta_limit(4, 1.25);
    CHECK(std::abs(lim4 - (std::pow(1.25, 0.25) - 1.0)) < 1e-15);
    CHECK(std::abs(std::pow(1.0 + lim4, 4.0) - 1.25) < 1e-14);

    // float & double clamp_per_site_delta guarantees (1 + |clamped|)^n <= gain.
    const float cf_hi = gl::clamp_per_site_delta(0.199f, 4, 1.25f);
    const float cf_lo = gl::clamp_per_site_delta(-0.199f, 4, 1.25f);
    const float cf_in = gl::clamp_per_site_delta(0.03f, 4, 1.25f);
    CHECK(cf_hi > 0.057f && cf_hi < 0.0574f);
    CHECK(cf_lo == -cf_hi);
    CHECK(cf_in == 0.03f);
    CHECK(std::pow(1.0 + static_cast<double>(cf_hi), 4.0) <= 1.25);

    for (uint32_t nb : {1u, 2u, 4u, 8u, 16u}) {
        for (double max_g : {1.10, 1.25, 1.50, 2.00}) {
            const double cd = gl::clamp_per_site_delta(10.0, nb, max_g);
            const double comp = std::pow(1.0 + cd, static_cast<double>(nb));
            CHECK(comp <= max_g + 1e-14);
            CHECK(std::abs(comp - max_g) < 1e-12);

            const float cf = gl::clamp_per_site_delta(
                10.0f, nb, static_cast<float>(max_g));
            CHECK(std::pow(1.0 + static_cast<double>(cf),
                           static_cast<double>(nb)) <=
                  static_cast<double>(static_cast<float>(max_g)));
        }
    }

    // Invalid inputs clamp safely to 0.
    CHECK(gl::clamp_per_site_delta(std::numeric_limits<float>::quiet_NaN()) == 0.0f);
    CHECK(gl::clamp_per_site_delta(std::numeric_limits<double>::infinity()) == 0.0);
    CHECK(gl::clamp_per_site_delta(0.5f, 0, 1.25f) == 0.0f);
    CHECK(gl::clamp_per_site_delta(0.5f, 4, 1.0f) == 0.0f);
    CHECK(gl::clamp_per_site_delta(0.5f, 4, 0.9f) == 0.0f);

    // Vector L2 norm clamp preserves direction and enforces compound bound.
    std::vector<float> vec = {3.0f, 4.0f, 0.0f, 0.0f};  // norm = 5.0
    const double base_norm = 10.0;  // 5.0 / 10.0 = 50% > 5.737%
    const double scale =
        gl::clamp_site_delta_vector(vec.data(), vec.size(), base_norm, 4, 1.25);
    CHECK(scale > 0.0 && scale < 1.0);
    const double new_norm = std::sqrt(static_cast<double>(vec[0]) * vec[0] +
                                      static_cast<double>(vec[1]) * vec[1]);
    CHECK(new_norm <= lim4 * base_norm + 1e-5);
    CHECK(std::abs(vec[0] / vec[1] - 0.75f) < 1e-6f);
    // Already within budget -> untouched (scale == 1.0).
    CHECK(gl::clamp_site_delta_vector(vec.data(), vec.size(), base_norm, 4, 1.25) ==
          1.0);

    std::printf("[PerSiteDeltaClamp] safe_4blk=%.6f (<=1.25), old_19.9%%_4blk=%.4fx, "
                "exact_lim4=%.6f\n",
                g4_safe, g4_old, lim4);
}

// ============================================================================
// Suite 8: SpecGateRollbackBuffer<32> (0-ULP Bit-Exact M=8 vs M=1 Parity)
// ============================================================================
void test_spec_gate_rollback_buffer() {
    static_assert(gl::SpecGateRollbackBuffer<32>::capacity() == 32);
    static_assert(std::is_trivially_copyable_v<gl::SpecGateState>);

    TestRng rng(0x5FEC8011BAC00008ULL);

    // 1. 200 randomized sessions x 40 M=8 spec waves (64,000 spec steps)
    //    with arbitrary n_acc in [0..8] + occasional full rollback_all() +
    //    regime shifts + Ville triggers + NaN/negative lr_t on rejected tokens!
    constexpr int kSessions = 200;
    constexpr int kWavesPerSession = 40;
    constexpr size_t kDraftM = 8;
    std::array<uint64_t, kDraftM + 1> n_acc_hist{};
    uint64_t total_waves_verified = 0;
    uint64_t total_bit_exact_matches = 0;

    for (int sess = 0; sess < kSessions; ++sess) {
        gl::FixedShareMixture init_fs =
            gl::FixedShareMixture::from_horizon(20000, gl::kNumGammas);
        gl::VilleEValueGate init_ville(20.0);
        gl::SpecGateRollbackBuffer<32> seq_buf(init_fs, init_ville, 0);
        gl::SpecGateRollbackBuffer<32> spec_buf(init_fs, init_ville, 0);

        // Initial states must be bit-identical via memcmp.
        CHECK(std::memcmp(&seq_buf.committed_state(),
                          &spec_buf.committed_state(),
                          sizeof(gl::SpecGateState)) == 0);

        for (int w = 0; w < kWavesPerSession; ++w) {
            // Switch to frozen generation phase midway in half the sessions.
            if (w == kWavesPerSession / 2 && (sess % 2 == 1)) {
                CHECK(seq_buf.freeze_mixture_for_generation());
                CHECK(spec_buf.freeze_mixture_for_generation());
            }

            // Generate M=8 speculative token inputs (including occasional
            // hostile NaN/negative lr_t, large Ville triggers, and -inf expert).
            std::array<std::array<double, gl::kNumGammas>, kDraftM> wave_lp{};
            std::array<double, kDraftM> wave_lr{};
            const bool shifted_regime = (w >= kWavesPerSession / 3);
            for (size_t m = 0; m < kDraftM; ++m) {
                for (size_t k = 0; k < gl::kNumGammas; ++k) {
                    const double g = gl::kGammaGrid[k];
                    wave_lp[m][k] = shifted_regime
                                        ? (-0.8 - 2.5 * g + rng.uniform(-0.3, 0.3))
                                        : (-2.2 + 1.8 * g + rng.uniform(-0.3, 0.3));
                }
                const uint64_t coin = rng.next_u64() % 20;
                if (coin == 0) {
                    wave_lr[m] = std::numeric_limits<double>::quiet_NaN();
                } else if (coin == 1) {
                    wave_lr[m] = -2.5;
                } else if (coin == 2) {
                    wave_lr[m] = 35.0;  // Strong spike that triggers Ville gate!
                } else {
                    const double x = rng.normal() + (shifted_regime ? 0.3 : 0.0);
                    wave_lr[m] =
                        gl::VilleEValueGate::gaussian_mean_lr(x, 0.3, 1.0);
                }
            }

            // Choose n_acc uniformly in [0..8], with explicit full rollback cases.
            const bool do_full_rollback = ((w + sess) % 19 == 0);
            const size_t n_acc =
                do_full_rollback ? 0 : static_cast<size_t>(rng.next_u64() % (kDraftM + 1));
            ++n_acc_hist[n_acc];

            // Execute M=8 speculative wave on spec_buf.
            CHECK(spec_buf.begin_spec_wave());
            CHECK(!spec_buf.begin_spec_wave());  // double-begin rejected
            // Execute M=8 speculative wave on spec_buf. B-1.x: explicit
            // source at every call site (no silent kUserText default); these
            // simulated wave steps keep the pre-fix external-observation
            // semantics so the hostile Ville-trigger inputs still exercise
            // the E-value path identically on both buffers.
            for (size_t m = 0; m < kDraftM; ++m) {
                const auto sr =
                    spec_buf.committed_state().mixture.is_frozen()
                        ? spec_buf.step_spec_lr_only(
                              wave_lr[m], gl::VilleObservationSource::kUserText)
                        : spec_buf.step_spec(wave_lp[m], wave_lr[m],
                                             gl::VilleObservationSource::kUserText);
                CHECK(sr.ok && sr.spec_depth == m + 1);
            }
            CHECK(spec_buf.spec_depth() == kDraftM);

            if (do_full_rollback) {
                spec_buf.rollback_all();
                CHECK(!spec_buf.wave_active() && spec_buf.spec_depth() == 0);
            } else {
                CHECK(!spec_buf.commit_accepted(kDraftM + 1));  // OOB commit rejected
                CHECK(spec_buf.commit_accepted(n_acc));
                CHECK(!spec_buf.wave_active() && spec_buf.spec_depth() == 0);
            }

            // Execute M=1 sequential steps ONLY for the n_acc accepted tokens!
            for (size_t m = 0; m < n_acc; ++m) {
                const auto sr =
                    seq_buf.committed_state().mixture.is_frozen()
                        ? seq_buf.step_committed_lr_only(
                              wave_lr[m], gl::VilleObservationSource::kUserText)
                        : seq_buf.step_committed(wave_lp[m], wave_lr[m],
                                                 gl::VilleObservationSource::kUserText);
                CHECK(sr.ok && sr.spec_depth == 0);
            }

            // Verify 0-ULP bit-exact parity (both == AND raw memcmp on EVERY byte!).
            const bool eq_op =
                (spec_buf.committed_state() == seq_buf.committed_state());
            const bool eq_bytes =
                (std::memcmp(&spec_buf.committed_state(),
                             &seq_buf.committed_state(),
                             sizeof(gl::SpecGateState)) == 0);
            CHECK(eq_op);
            CHECK(eq_bytes);
            ++total_waves_verified;
            if (eq_op && eq_bytes) {
                ++total_bit_exact_matches;
            }
        }
    }
    for (size_t k = 0; k <= kDraftM; ++k) {
        CHECK(n_acc_hist[k] > 0);  // Every n_acc in [0..8] was exercised!
    }

    // 2. Full L=32 capacity, overflow rejection, and mid-depth commit parity.
    {
        gl::SpecGateRollbackBuffer<32> seq32;
        gl::SpecGateRollbackBuffer<32> spec32;
        CHECK(spec32.begin_spec_wave());
        for (size_t i = 0; i < 32; ++i) {
            const std::array<double, gl::kNumGammas> lp = {
                -1.0, -1.2, -1.4, -1.6, -1.8, -0.5 - 0.01 * static_cast<double>(i)};
            const double lr = 1.0 + 0.05 * static_cast<double>(i);
            const auto r = spec32.step_spec(lp, lr,
                                            gl::VilleObservationSource::kUserText);
            CHECK(r.ok && r.spec_depth == i + 1);
            if (i < 17) {
                CHECK(seq32.step_committed(lp, lr,
                                           gl::VilleObservationSource::kUserText).ok);
            }
        }
        // 33rd step exceeds L=32 capacity -> cleanly rejected!
        const std::array<double, gl::kNumGammas> extra_lp = {-1.0, -1.0, -1.0,
                                                             -1.0, -1.0, -1.0};
        CHECK(!spec32.step_spec(extra_lp, 1.0,
                                gl::VilleObservationSource::kUserText).ok);
        CHECK(spec32.spec_depth() == 32);

        // step_committed rejected while wave active.
        CHECK(!spec32.step_committed(extra_lp, 1.0,
                                     gl::VilleObservationSource::kUserText).ok);

        CHECK(spec32.commit_accepted(17));
        CHECK(spec32.committed_state().step_counter == 17);
        CHECK(std::memcmp(&spec32.committed_state(),
                          &seq32.committed_state(),
                          sizeof(gl::SpecGateState)) == 0);
        CHECK(spec32.total_commits() == 1);
        CHECK(spec32.total_discarded_steps() == 15);

        // Idempotent rollback_all when no wave is active.
        const auto saved = spec32.committed_state();
        spec32.rollback_all();
        CHECK(std::memcmp(&spec32.committed_state(), &saved,
                          sizeof(gl::SpecGateState)) == 0);
    }

    std::printf("[SpecGateRollbackBuffer<32>] waves_verified=%llu "
                "bit_exact_memcmp=%llu/%llu\n",
                static_cast<unsigned long long>(total_waves_verified),
                static_cast<unsigned long long>(total_bit_exact_matches),
                static_cast<unsigned long long>(total_waves_verified));
}

// ============================================================================
// Suite 9: Session-Level-Only Ville E-Value Gate (Opus Packet #8)
// ============================================================================
void test_ville_session_level_observation() {
    static_assert(std::is_trivially_copyable_v<gl::VilleEValueGate>);
    static_assert(sizeof(gl::VilleEValueGate) ==
                  5 * sizeof(double) + 4 * sizeof(uint64_t) +
                      2 * sizeof(uint32_t));

    // 1. External observations (user text / tool output) update E and can trigger.
    {
        gl::VilleEValueGate gate(20.0);
        CHECK(gate.rejected_self_generated_updates() == 0);

        const auto d1 = gate.observe_user_text(std::log(4.0));
        CHECK(!d1.triggered && !d1.lr_sanitized);
        CHECK(std::abs(d1.lr_applied - 4.0) < 1e-12);
        CHECK(std::abs(d1.e_value - 4.0) < 1e-12);
        CHECK(d1.step == 1 && gate.steps() == 1);
        CHECK(gate.rejected_self_generated_updates() == 0);

        const auto d2 = gate.observe_tool_output(std::log(8.0));  // E ~ 32 >= 20
        CHECK(d2.triggered && d2.newly_triggered && d2.ever_triggered);
        CHECK(std::abs(d2.e_value - 32.0) < 1e-9);
        CHECK(d2.step == 2 && gate.steps() == 2);

        // observe_external with explicit sources matches the wrappers.
        gl::VilleEValueGate g2(20.0);
        const auto e1 = g2.observe_external(
            std::log(4.0), gl::VilleObservationSource::kUserText);
        const auto e2 = g2.observe_external(
            std::log(8.0), gl::VilleObservationSource::kToolOutput);
        CHECK(e1.e_value == d1.e_value && e1.step == d1.step);
        CHECK(e2.e_value == d2.e_value && e2.triggered == d2.triggered);
        CHECK(g2.rejected_self_generated_updates() == 0);
    }

    // 2. Decode-time self-generated tokens: strict no-op, counted.
    {
        gl::VilleEValueGate gate(20.0);
        gate.observe_user_text(std::log(4.0));  // E ~ 4, step = 1
        const double e_before = gate.e_value();
        const double log_e_before = gate.log_e_value();
        const uint64_t steps_before = gate.steps();
        CHECK(gate.rejected_self_generated_updates() == 0);

        // Huge lr must not move E one bit.
        const auto d = gate.observe_decode_self_generated(std::log(1e100));
        CHECK(d.lr_applied == 1.0);
        CHECK(!d.lr_sanitized);
        CHECK(!d.newly_triggered && !d.triggered && !d.ever_triggered);
        CHECK(d.e_value == e_before);
        CHECK(d.log_e_value == log_e_before);
        CHECK(d.step == steps_before);
        CHECK(gate.e_value() == e_before);
        CHECK(gate.log_e_value() == log_e_before);
        CHECK(gate.steps() == steps_before);
        CHECK(gate.rejected_self_generated_updates() == 1);

        // Same via observe_external with the self-generated source.
        const auto d2 = gate.observe_external(
            700.0, gl::VilleObservationSource::kDecodeSelfGenerated);
        CHECK(d2.e_value == e_before && d2.step == steps_before);
        CHECK(d2.lr_applied == 1.0 && !d2.lr_sanitized);
        CHECK(gate.rejected_self_generated_updates() == 2);
        CHECK(gate.e_value() == e_before && gate.steps() == steps_before);

        // NaN log_lr on a self-generated token is a plain rejection,
        // NOT an invalid-lr sanitation.
        const auto d3 = gate.observe_decode_self_generated(
            std::numeric_limits<double>::quiet_NaN());
        CHECK(!d3.lr_sanitized && d3.lr_applied == 1.0);
        CHECK(d3.e_value == e_before);
        CHECK(gate.rejected_self_generated_updates() == 3);
        CHECK(gate.invalid_lr_count() == 0);

        // A triggered gate stays triggered; rejection changes nothing.
        gl::VilleEValueGate hot(20.0);
        hot.observe_user_text(std::log(64.0));  // E ~ 64 >= 20 -> triggered
        CHECK(hot.is_triggered());
        const auto dh = hot.observe_decode_self_generated(std::log(1e100));
        CHECK(dh.triggered && dh.ever_triggered && !dh.newly_triggered);
        CHECK(dh.e_value == hot.e_value());
        CHECK(hot.rejected_self_generated_updates() == 1);
    }

    // 3. Unknown enum source values are rejected and counted, never update E.
    {
        gl::VilleEValueGate gate(20.0);
        for (const uint8_t raw : {3u, 77u, 255u}) {
            const auto src = static_cast<gl::VilleObservationSource>(raw);
            const auto d = gate.observe_external(std::log(5.0), src);
            CHECK(d.lr_applied == 1.0 && !d.lr_sanitized && !d.newly_triggered);
            CHECK(d.e_value == 1.0 && d.step == 0);
        }
        CHECK(gate.e_value() == 1.0 && gate.steps() == 0);
        CHECK(gate.rejected_self_generated_updates() == 3);
        CHECK(gate.invalid_lr_count() == 0);
    }

    // 4. reset() clears the rejected counter; reset_epoch() keeps it.
    {
        gl::VilleEValueGate gate(20.0);
        gate.observe_decode_self_generated(0.5);
        gate.observe_decode_self_generated(0.5);
        CHECK(gate.rejected_self_generated_updates() == 2);
        gate.reset_epoch();
        CHECK(gate.rejected_self_generated_updates() == 2);
        CHECK(gate.e_value() == 1.0);
        gate.reset();
        CHECK(gate.rejected_self_generated_updates() == 0);
        CHECK(gate.e_value() == 1.0 && gate.steps() == 0);
    }

    // 5. operator== covers the new counter; SpecGateState stays bit-exact.
    {
        gl::VilleEValueGate a(20.0), b(20.0);
        CHECK(a == b);
        a.observe_decode_self_generated(1.0);
        CHECK(a != b);
        b.observe_decode_self_generated(1.0);
        CHECK(a == b);

        gl::SpecGateState s1{}, s2{};
        CHECK(s1 == s2);
        s1.ville_gate.observe_user_text(std::log(3.0));
        CHECK(s1 != s2);
        s2.ville_gate.observe_user_text(std::log(3.0));
        CHECK(s1 == s2);
        gl::SpecGateState s3 = s1;  // bit-exact copy incl. new field
        CHECK(s3 == s1);
        s3.ville_gate.observe_decode_self_generated(2.0);
        CHECK(s3 != s1);
        CHECK(s3.ville_gate.rejected_self_generated_updates() == 1);
        CHECK(s1.ville_gate.rejected_self_generated_updates() == 0);
    }

    // 6. Opus Window #1 P2 (C2): update()/update_log_lr() are PRIVATE — the
    //    only public update route is observe_external() with an explicit
    //    VilleObservationSource. SpecGateRollbackBuffer steps route through
    //    the same source check. Re-audit B-1.x: the buffer steps have NO
    //    default source anymore — every call below passes one explicitly
    //    (kUserText = external observation; kDecodeSelfGenerated / unknown
    //    sources = strict counted no-op on E while the SpecGateState
    //    step_counter still advances).
    {
        gl::VilleEValueGate gate(20.0);
        const auto d1 = gate.observe_user_text(std::log(2.0));
        CHECK(std::abs(d1.e_value - 2.0) < 1e-15 && d1.step == 1);
        const auto d2 = gate.observe_tool_output(std::log(3.0));
        CHECK(std::abs(d2.e_value - 6.0) < 1e-12 && d2.step == 2);
        CHECK(gate.rejected_self_generated_updates() == 0);

        // Spec buffer, explicit kUserText source: raw lr 2.0 updates E like an
        // external user-text observation (exp(log(2.0)) == 2.0 exact).
        gl::SpecGateRollbackBuffer<32> buf;
        const auto s1 = buf.step_committed_lr_only(
            2.0, gl::VilleObservationSource::kUserText);
        CHECK(s1.ok);
        CHECK(std::abs(buf.committed_state().ville_gate.e_value() - 2.0) < 1e-12);
        CHECK(buf.committed_state().step_counter == 1);
        CHECK(buf.committed_state().ville_gate.rejected_self_generated_updates() == 0);

        // Self-generated source: strict counted no-op on E, step_counter moves.
        const double e_before = buf.committed_state().ville_gate.e_value();
        const auto s2 = buf.step_committed_lr_only(
            1e100, gl::VilleObservationSource::kDecodeSelfGenerated);
        CHECK(s2.ok);
        CHECK(s2.ville.lr_applied == 1.0 && !s2.ville.lr_sanitized);
        CHECK(buf.committed_state().ville_gate.e_value() == e_before);
        CHECK(buf.committed_state().ville_gate.rejected_self_generated_updates() == 1);
        CHECK(buf.committed_state().step_counter == 2);

        // Unknown source value through the buffer: also rejected + counted.
        const auto s3 = buf.step_committed_lr_only(
            5.0, static_cast<gl::VilleObservationSource>(77));
        CHECK(s3.ok && s3.ville.lr_applied == 1.0 && !s3.ville.lr_sanitized);
        CHECK(buf.committed_state().ville_gate.e_value() == e_before);
        CHECK(buf.committed_state().ville_gate.rejected_self_generated_updates() == 2);
        CHECK(buf.committed_state().step_counter == 3);

        // Spec-wave vs sequential parity with the self-generated source:
        // E never moves in either buffer, states stay bit-exact.
        gl::SpecGateRollbackBuffer<32> seq_buf, spec_buf;
        CHECK(spec_buf.begin_spec_wave());
        for (int i = 0; i < 4; ++i) {
            CHECK(spec_buf.step_spec_lr_only(
                      50.0, gl::VilleObservationSource::kDecodeSelfGenerated)
                      .ok);
        }
        CHECK(spec_buf.commit_accepted(4));
        for (int i = 0; i < 4; ++i) {
            CHECK(seq_buf.step_committed_lr_only(
                      50.0, gl::VilleObservationSource::kDecodeSelfGenerated)
                      .ok);
        }
        CHECK(spec_buf.committed_state() == seq_buf.committed_state());
        CHECK(spec_buf.committed_state().ville_gate.e_value() == 1.0);
        CHECK(spec_buf.committed_state().ville_gate.rejected_self_generated_updates() == 4);
        CHECK(spec_buf.committed_state().step_counter == 4);
    }

    std::printf("[VilleSessionLevel] external-only observe contract OK "
                "(Opus Packet #8)\n");
}

// ============================================================================
// Suite 10: Running-Product-Clamp M_cur <= 1.25 over blocks {17,22,27,32}
//           (Opus Packet #8)
// ============================================================================
void test_running_product_clamp() {
    static_assert(std::is_trivially_copyable_v<gl::RunningProductClampState>);
    static_assert(std::is_trivially_copyable_v<gl::RunningProductClamp>);
    CHECK(gl::kNonHardBlockDeltaCap == 0.03f);
    CHECK(gl::kDefaultMaxTotalCompoundGain == 1.25f);
    CHECK(gl::kLoopedNoPeDsaLayers == (std::array<uint32_t, 4>{17, 22, 27, 32}));

    // Numeric claims documented in the comments still hold exactly.
    CHECK(gl::max_4block_compound_gain() <= 1.25);
    const double lim4 = gl::per_site_delta_limit(4, 1.25);
    CHECK(std::abs(lim4 - 0.05737126) < 1e-6);
    CHECK(std::abs(std::pow(1.0 + lim4, 4.0) - 1.25) < 1e-14);

    // 1. Saturating positive delta on all 4 hard blocks in order: identical
    //    per-block limit, block 32 NOT starved, M_cur <= 1.25 strictly.
    {
        gl::RunningProductClamp clamp;
        const uint32_t hard[4] = {17, 22, 27, 32};
        float limits[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        double m_prev = clamp.running_m_cur();
        for (int i = 0; i < 4; ++i) {
            limits[i] = clamp.apply(1e30f, hard[i]);
            const double m_now = clamp.running_m_cur();
            CHECK(m_now > 0.0 && m_now <= 1.25);
            CHECK(m_now >= m_prev);  // monotone non-decreasing on positive gain
            m_prev = m_now;
        }
        CHECK(clamp.hard_blocks_applied() == 4);
        CHECK(limits[0] == limits[1] && limits[1] == limits[2] &&
              limits[2] == limits[3]);  // identical per-block limit
        CHECK(limits[3] > 0.05f);       // block 32 not starved
        CHECK(limits[0] > 0.056f && limits[0] < 0.058f);  // ~5.7%
        const double m_final = clamp.running_m_cur();
        CHECK(m_final <= 1.25 && m_final > 1.24);
        double compound = 1.0;
        for (int i = 0; i < 4; ++i) {
            compound *= 1.0 + static_cast<double>(limits[i]);
        }
        CHECK(compound <= 1.25);  // no rounding overrun
    }

    // 2. Non-hard blocks clamp to exactly +/-3%; state untouched.
    {
        gl::RunningProductClamp clamp;
        for (const uint32_t idx : {0u, 3u, 5u, 16u, 18u, 31u, 33u}) {
            const double m_before = clamp.running_m_cur();
            CHECK(clamp.apply(0.5f, idx) == 0.03f);
            CHECK(clamp.apply(-0.5f, idx) == -0.03f);
            CHECK(clamp.apply(0.01f, idx) == 0.01f);
            CHECK(clamp.apply(-0.01f, idx) == -0.01f);
            CHECK(clamp.running_m_cur() == m_before);
            CHECK(clamp.hard_blocks_applied() == 0);
        }
    }

    // 3. Non-finite delta -> 0 (hard and non-hard blocks).
    {
        gl::RunningProductClamp clamp;
        CHECK(clamp.apply(std::numeric_limits<float>::quiet_NaN(), 17) == 0.0f);
        CHECK(clamp.apply(std::numeric_limits<float>::infinity(), 22) == 0.0f);
        CHECK(clamp.apply(-std::numeric_limits<float>::infinity(), 5) == 0.0f);
        CHECK(clamp.apply(std::numeric_limits<float>::quiet_NaN(), 32) == 0.0f);
        CHECK(clamp.running_m_cur() == 1.0);  // zero gain leaves M_cur at 1.0
        CHECK(clamp.running_m_cur() > 0.0);
    }

    // 4. Negative deltas shrink M_cur properly and never go <= 0.
    {
        gl::RunningProductClamp clamp;
        double m_prev = clamp.running_m_cur();
        for (int i = 0; i < 200; ++i) {
            clamp.apply(-1e30f, 17);
            const double m_now = clamp.running_m_cur();
            CHECK(m_now > 0.0 && m_now <= 1.25);
            CHECK(m_now < m_prev);  // strictly shrinking
            m_prev = m_now;
        }
        CHECK(clamp.running_m_cur() < 1e-3);
        CHECK(clamp.running_m_cur() > 0.0);
    }

    // 5. Out-of-order / repeated hard blocks keep M_cur <= 1.25 always.
    {
        gl::RunningProductClamp clamp;
        for (int i = 0; i < 10; ++i) {  // repeat block 32 ten times
            clamp.apply(1e30f, 32);
            CHECK(clamp.running_m_cur() > 0.0 &&
                  clamp.running_m_cur() <= 1.25);
        }
        CHECK(clamp.hard_blocks_applied() == 10);

        gl::RunningProductClamp clamp2;  // out-of-order sequence
        for (const uint32_t idx : {32u, 17u, 27u, 22u, 32u, 17u, 22u, 27u}) {
            clamp2.apply(1e30f, idx);
            CHECK(clamp2.running_m_cur() > 0.0 &&
                  clamp2.running_m_cur() <= 1.25);
        }

        // Randomized stress: any index 0..40, huge/negative/NaN/Inf deltas.
        gl::RunningProductClamp clamp3;
        TestRng rng(0xB3B3B3B3B3B3B3B3ULL);
        const float deltas[6] = {
            1e30f, -1e30f, 0.5f, -0.5f,
            std::numeric_limits<float>::quiet_NaN(),
            std::numeric_limits<float>::infinity(),
        };
        for (int i = 0; i < 20000; ++i) {
            const uint32_t idx = static_cast<uint32_t>(rng.next_u64() % 41u);
            const float d = deltas[rng.next_u64() % 6u];
            clamp3.apply(d, idx);
            const double m = clamp3.running_m_cur();
            CHECK(m > 0.0 && m <= 1.25);
        }
    }

    // 6. reset() and operator== (class and state level).
    {
        gl::RunningProductClamp a, b;
        CHECK(a == b);
        CHECK(a.running_m_cur() == 1.0 && a.hard_blocks_applied() == 0);
        a.apply(0.5f, 17);
        CHECK(a != b);
        b.apply(0.5f, 17);
        CHECK(a == b);
        a.reset();
        CHECK(a.running_m_cur() == 1.0 && a.hard_blocks_applied() == 0);
        CHECK(a != b);
        b.reset();
        CHECK(a == b);

        gl::RunningProductClampState s1{}, s2{};
        CHECK(s1 == s2);
        gl::apply_running_product_clamp(s1, 0.5f, 22);
        CHECK(s1 != s2);
        CHECK(s1.hard_blocks_applied == 1);
        CHECK(s1.m_cur > 1.0 && s1.m_cur <= 1.25);
        s1 = gl::RunningProductClampState{};
        CHECK(s1 == s2);
    }

    // 7. Opus Window #1 P2 (C3a): invalid M_cur (NaN / <= 0 / > cap) is
    //    EXHAUSTED — the old code reset it to 1.0 and handed back the full
    //    budget. Positive deltas must be fully blocked and the state heals
    //    to the cap, never to 1.0.
    {
        for (const double bad_m :
             {std::numeric_limits<double>::quiet_NaN(), 0.0, -1.0, 1e300}) {
            gl::RunningProductClampState st{};
            st.m_cur = bad_m;
            const float applied = gl::apply_running_product_clamp(st, 0.5f, 17);
            CHECK(applied == 0.0f);  // lim_pos == 0 at the cap
            CHECK(st.m_cur == 1.25);  // healed to exhausted cap
            CHECK(st.hard_blocks_applied == 1);
            const float applied2 = gl::apply_running_product_clamp(st, 0.5f, 22);
            CHECK(applied2 == 0.0f);  // still exhausted, no budget restore
            CHECK(st.m_cur == 1.25);
        }
    }

    // 8. C3b: negative deltas stay ALLOWED at the cap and shrink M_cur (the
    //    old symmetric clamp wrongly zeroed them at M_cur == 1.25); positive
    //    deltas at the cap remain blocked.
    {
        gl::RunningProductClampState st{};
        st.m_cur = 1.25;  // exactly at cap (exhausted)
        const float pos = gl::apply_running_product_clamp(st, 0.05f, 17);
        CHECK(pos == 0.0f);
        CHECK(st.m_cur == 1.25);
        const float neg = gl::apply_running_product_clamp(st, -0.05f, 17);
        CHECK(neg == -0.05f);  // NOT clamped to 0
        CHECK(st.m_cur == 1.25 * (1.0 + static_cast<double>(neg)));
        CHECK(st.m_cur < 1.25 && st.m_cur > 0.0);
        // Huge negative delta is bounded by the per-site safe clamp.
        const float neg_big = gl::apply_running_product_clamp(st, -1e30f, 22);
        CHECK(neg_big == -gl::kSafePerSiteDeltaClamp);
        CHECK(st.m_cur > 0.0 && st.m_cur <= 1.25);
        // Invariant over a mixed huge-delta sequence at/near the cap.
        gl::RunningProductClampState st2{};
        st2.m_cur = 1.25;
        for (int i = 0; i < 500; ++i) {
            gl::apply_running_product_clamp(
                st2, (i % 2 == 0) ? 1e30f : -1e30f,
                17u + static_cast<uint32_t>(i % 4) * 5u);
            CHECK(st2.m_cur > 0.0 && st2.m_cur <= 1.25);
        }
    }

    // 9. C3b: one reset per forward pass. Without it a saturated pass
    //    starves the next (~0.00035/block, then 0); reset_for_new_forward_pass()
    //    makes the next pass behave identically to the first.
    {
        gl::RunningProductClamp clamp;
        const uint32_t hard[4] = {17, 22, 27, 32};
        float first_pass[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int i = 0; i < 4; ++i) {
            first_pass[i] = clamp.apply(1e30f, hard[i]);
        }
        const double m_after_pass1 = clamp.running_m_cur();
        CHECK(m_after_pass1 > 1.24 && m_after_pass1 <= 1.25);
        // 2nd pass WITHOUT reset: starved.
        const float starved = clamp.apply(1e30f, 17);
        CHECK(starved >= 0.0f && starved < 0.001f);
        // Reset for a new forward pass -> identical limits to pass 1.
        clamp.reset_for_new_forward_pass();
        CHECK(clamp.running_m_cur() == 1.0 && clamp.hard_blocks_applied() == 0);
        for (int i = 0; i < 4; ++i) {
            CHECK(clamp.apply(1e30f, hard[i]) == first_pass[i]);
        }
        CHECK(clamp.running_m_cur() == m_after_pass1);
        // Free-function reset works at state level too.
        gl::RunningProductClampState st{};
        gl::apply_running_product_clamp(st, 1e30f, 17);
        CHECK(st.m_cur > 1.0);
        gl::reset_running_product_clamp_for_new_forward_pass(st);
        CHECK(st.m_cur == 1.0 && st.hard_blocks_applied == 0);
    }

    // 10. C3c: the non-hard +/-3% cap is PER BLOCK and is NOT compounded
    //     into M_cur (documented Packet-#8 limitation) — the helper exposes
    //     the compound exposure so callers can bound the non-hard count.
    {
        CHECK(gl::kNonHardBlockDeltaCap == 0.03f);
        CHECK(std::abs(gl::nonhard_compound_gain(0) - 1.0) < 1e-15);
        CHECK(std::abs(gl::nonhard_compound_gain(1) -
                       (1.0 + static_cast<double>(gl::kNonHardBlockDeltaCap))) <
              1e-15);
        const double g24 = gl::nonhard_compound_gain(24);
        CHECK(g24 > 2.0 && g24 < 2.06);  // 1.03^24 = 2.03x — outside M_cur!
        CHECK(gl::nonhard_compound_gain(7) <= 1.25);
        CHECK(gl::nonhard_compound_gain(8) > 1.25);
        CHECK(std::isnan(gl::nonhard_compound_gain(4, -2.0)));
        gl::RunningProductClamp clamp;
        clamp.apply(0.5f, 17);  // hard block moves M_cur
        const double m_before = clamp.running_m_cur();
        CHECK(clamp.apply(0.5f, 3) == 0.03f);    // non-hard capped at +3%
        CHECK(clamp.apply(-0.5f, 3) == -0.03f);  // non-hard capped at -3%
        CHECK(clamp.running_m_cur() == m_before);  // NOT compounded into M_cur
    }

    std::printf("[RunningProductClamp] M_cur<=1.25 invariant OK over blocks "
                "17/22/27/32, non-hard 3%% (Opus Packet #8 + Window#1 P2 C3)\n");
}

}  // namespace

int main() {
    test_bayes_gamma_mixture();
    test_ghost_generate_gate();
    test_verify_ghost_frontier();
    test_evaluate_ghost_controls();
    test_fixed_share_mixture();
    test_ville_evalue_gate();
    test_ville_regime_boundary_decay();
    test_per_site_delta_clamp();
    test_spec_gate_rollback_buffer();
    test_ville_session_level_observation();
    test_running_product_clamp();

    std::printf("SUMMARY: passed=%d failed=%d\n", g_passed, g_failed);
    return (g_failed == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
