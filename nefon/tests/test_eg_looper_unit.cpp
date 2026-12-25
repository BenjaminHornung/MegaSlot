// ============================================================================
// W29-6: CPU unit tests for nefon/include/nemochonk_eg_looper.hpp
//
// Covers:
//   1. Topology constants & zero-matmul signal formulas
//      (512E top-10 router entropy norm, GDP-H3 prediction residual surprise,
//       bounded surprise compression, unnormalized & degenerate weights)
//   2. Scale-invariant halt convergence across norms 1e-2 .. 1e4
//      (explicitly reproducing and proving immunity to Helium-Lean-57's
//       116.4 vs 0.001 raw-L2 norm trap + extreme overflow safety)
//   3. Frozen GDP-H3 write mask invariant across ALL pass counts 1..4
//      (gdp_write_mask == 0 on all intermediate passes, == 1 ONLY on the
//       single final committed pass, plus early halting & max-pass paths)
//   4. Adaptive quantile/EMA trigger-rate convergence (8-10% target budget)
//      on a heavy-tailed entropy + surprise stream, verifying +4.8..+6.0%
//      projected overhead vs +60% unconditional S=4 (10x-12.5x reduction)
//   5. Fail-closed NaN / Inf / negative / null / out-of-domain safety
//      (including verifying poisoned tokens do NOT corrupt threshold state)
//   6. Constant-stream anti-saturation check (0% spurious triggers when all
//      scores tie identically) & telemetry accounting invariants
//
// Deterministic, zero-allocation hot path, 0% GPU required.
// ============================================================================

#include "nemochonk_eg_looper.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace eg = hf::nemochonk::eg_looper;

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

#define CHECK_NEAR(a, b, tol)                                                  \
    do {                                                                       \
        const double _na = static_cast<double>(a);                             \
        const double _nb = static_cast<double>(b);                             \
        const double _nt = static_cast<double>(tol);                           \
        if (!(std::isfinite(_na) && std::isfinite(_nb) &&                      \
              std::abs(_na - _nb) <= _nt)) {                                   \
            std::fprintf(stderr,                                               \
                         "FAIL [%s:%d]: %s=%.12g vs %s=%.12g (tol %.3g)\n",    \
                         __FILE__, __LINE__, #a, _na, #b, _nb, _nt);           \
            ++g_failed;                                                        \
        } else {                                                               \
            ++g_passed;                                                        \
        }                                                                      \
    } while (0)

namespace {

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr float kPosInf = std::numeric_limits<float>::infinity();
constexpr float kNegInf = -std::numeric_limits<float>::infinity();

// Deterministic SplitMix64 PRNG.
struct TestRng {
    uint64_t state = 0;

    explicit TestRng(uint64_t seed) : state(seed) {}

    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    float uniform(float lo = 0.0f, float hi = 1.0f) {
        const double u =
            static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return lo + (hi - lo) * static_cast<float>(u);
    }

    // Heavy-tailed Pareto-like score compressed into [0, 1].
    float heavy_tail_unit() {
        const float u = std::max(uniform(0.0f, 1.0f), 1e-6f);
        // Pareto(alpha=2.2, x_m=0.05) shifted to 0 and soft-saturated.
        const float raw = 0.05f * (std::pow(u, -1.0f / 2.2f) - 1.0f);
        return raw / (raw + 0.35f);
    }
};

float l2_norm(const std::vector<float>& v) {
    double s = 0.0;
    for (float x : v) {
        s += static_cast<double>(x) * static_cast<double>(x);
    }
    return static_cast<float>(std::sqrt(s));
}

float l2_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(b[i]) - static_cast<double>(a[i]);
        s += d * d;
    }
    return static_cast<float>(std::sqrt(s));
}

std::vector<float> make_unit_vec(int dim, TestRng& rng) {
    std::vector<float> v(static_cast<size_t>(dim));
    for (int i = 0; i < dim; ++i) {
        v[static_cast<size_t>(i)] = rng.uniform(-1.0f, 1.0f);
    }
    const float n = l2_norm(v);
    for (float& x : v) {
        x /= n;
    }
    return v;
}

// ============================================================================
// Suite 1: Topology constants & zero-matmul signal formulas
// ============================================================================
void test_signals_and_topology() {
    // Core v7 blocks[16..23] topology: 8 blocks (6 GDP + 2 DSA).
    int loop_cnt = 0;
    int gdp_cnt = 0;
    int dsa_cnt = 0;
    for (int b = 0; b < eg::kNumModelBlocks; ++b) {
        if (eg::is_loop_block(b)) {
            ++loop_cnt;
        }
        if (eg::is_loop_gdp_block(b)) {
            ++gdp_cnt;
        }
        if (eg::is_loop_dsa_block(b)) {
            ++dsa_cnt;
        }
    }
    CHECK(loop_cnt == eg::kLoopBlockCount);
    CHECK(loop_cnt == 8);
    CHECK(gdp_cnt == eg::kLoopGdpBlockCount);
    CHECK(gdp_cnt == 6);
    CHECK(dsa_cnt == eg::kLoopDsaBlockCount);
    CHECK(dsa_cnt == 2);
    CHECK(eg::is_loop_dsa_block(17) && eg::is_loop_dsa_block(22));
    CHECK(!eg::is_loop_block(15) && !eg::is_loop_block(24));
    CHECK_NEAR(eg::kPassOverheadFraction, 0.20f, 1e-6f);
    CHECK_NEAR(eg::kUnconditionalS4Overhead, 0.60f, 1e-6f);

    // Uniform top-10 -> normalized entropy == 1.0.
    std::array<float, 10> uniform10{};
    uniform10.fill(0.1f);
    CHECK_NEAR(eg::compute_router_entropy_norm(uniform10.data(), 10), 1.0f,
               1e-5f);

    // Unnormalized uniform top-10 scaled by 1e12 -> still 1.0.
    std::array<float, 10> scaled10{};
    scaled10.fill(1e12f);
    CHECK_NEAR(eg::compute_router_entropy_norm(scaled10.data(), 10), 1.0f,
               1e-5f);

    // Tiny sub-unity weights 1e-18 -> still 1.0.
    std::array<float, 10> tiny10{};
    tiny10.fill(1e-18f);
    CHECK_NEAR(eg::compute_router_entropy_norm(tiny10.data(), 10), 1.0f, 1e-5f);

    // One-hot top-10 -> normalized entropy == 0.0.
    std::array<float, 10> onehot10{};
    onehot10[0] = 1.0f;
    CHECK_NEAR(eg::compute_router_entropy_norm(onehot10.data(), 10), 0.0f,
               1e-6f);

    // Two equal experts out of 10 -> log(2) / log(10).
    std::array<float, 10> two10{};
    two10[3] = 0.5f;
    two10[7] = 0.5f;
    CHECK_NEAR(eg::compute_router_entropy_norm(two10.data(), 10),
               std::log(2.0f) / std::log(10.0f), 1e-5f);

    // Single-expert k=1 -> 0.0.
    const float one = 0.42f;
    CHECK_NEAR(eg::compute_router_entropy_norm(&one, 1), 0.0f, 1e-6f);

    // GDP-H3 prediction residual surprise: ||v - S k||_2 / (||v||_2 + eps).
    CHECK_NEAR(eg::compute_gdp_surprise(0.0f, 10.0f), 0.0f, 1e-7f);
    CHECK_NEAR(eg::compute_gdp_surprise(2.5f, 10.0f), 2.5f / (10.0f + 1e-6f),
               1e-6f);
    CHECK_NEAR(eg::compute_gdp_surprise(15.0f, 10.0f), 15.0f / (10.0f + 1e-6f),
               1e-6f);
    CHECK_NEAR(eg::normalize_gdp_surprise(0.0f), 0.0f, 1e-6f);
    CHECK_NEAR(eg::normalize_gdp_surprise(1.0f), 0.5f, 1e-6f);
    CHECK(eg::normalize_gdp_surprise(100.0f) > 0.99f &&
          eg::normalize_gdp_surprise(100.0f) < 1.0f);

    std::printf("[Suite 1] topology + zero-matmul signals OK\n");
}

// ============================================================================
// Suite 2: Scale-invariant halt across norms 1e-2 .. 1e4 (116.4 trap proof!)
// ============================================================================
void test_scale_invariant_halt_and_116_trap() {
    TestRng rng(0x5CA1E11640000057ULL);
    constexpr int kDim = 256;
    const std::vector<float> base_dir = make_unit_vec(kDim, rng);
    const std::vector<float> delta_dir = make_unit_vec(kDim, rng);

    // Reproduce Modell's Helium-Lean-57 bug at ||h||_2 = 116.4:
    // A tiny 0.5% relative step (0.005) produces raw L2 diff ~= 0.582, which
    // FAILS raw `||h_p - h_{p-1}||_2 < 0.001` by 582x (never halts!).
    {
        constexpr float kTrapNorm = 116.4f;
        constexpr float kRawHaltEps = 0.001f;
        constexpr float kRelStep = 0.005f;
        constexpr float kHaltEpsRel = 0.02f;

        std::vector<float> h_prev(kDim), h_curr(kDim);
        for (int i = 0; i < kDim; ++i) {
            h_curr[static_cast<size_t>(i)] =
                kTrapNorm * base_dir[static_cast<size_t>(i)];
            h_prev[static_cast<size_t>(i)] =
                h_curr[static_cast<size_t>(i)] -
                (kTrapNorm * kRelStep) * delta_dir[static_cast<size_t>(i)];
        }
        const float raw_l2 = l2_diff(h_prev, h_curr);
        const float rel_err = eg::compute_scale_invariant_halt_err(
            h_prev.data(), h_curr.data(), kDim);

        // Raw check falsely refuses to halt; scale-invariant check halts cleanly.
        CHECK(raw_l2 > kRawHaltEps * 500.0f);
        CHECK_NEAR(rel_err, kRelStep, 1e-4f);
        CHECK(rel_err < kHaltEpsRel);

        const eg::EgLoopPassDecision dec = eg::evaluate_pass(
            1, 4, h_prev.data(), h_curr.data(), kDim, kHaltEpsRel);
        CHECK(dec.run_pass);
        CHECK(dec.should_halt);
        CHECK(dec.gdp_write_mask);
        CHECK(!dec.fail_closed);
        CHECK(dec.status == eg::EgLoopPassStatus::LoopCommitHalted);
    }

    // Sweep norms from 1e-2 up to 1e4 (including 116.4): identical relative
    // step must yield identical rel_err and identical halt decisions.
    const std::array<float, 8> norms = {1e-2f, 1e-1f, 1.0f,  10.0f,
                                        116.4f, 500.0f, 1e3f, 1e4f};
    const float kSmallRel = 0.005f;  // should halt (< 0.02)
    const float kLargeRel = 0.150f;  // should continue (>= 0.02)

    for (float norm : norms) {
        std::vector<float> h_curr(kDim), h_prev_small(kDim), h_prev_large(kDim);
        for (int i = 0; i < kDim; ++i) {
            const float c = norm * base_dir[static_cast<size_t>(i)];
            h_curr[static_cast<size_t>(i)] = c;
            h_prev_small[static_cast<size_t>(i)] =
                c - (norm * kSmallRel) * delta_dir[static_cast<size_t>(i)];
            h_prev_large[static_cast<size_t>(i)] =
                c - (norm * kLargeRel) * delta_dir[static_cast<size_t>(i)];
        }

        const float err_small = eg::compute_scale_invariant_halt_err(
            h_prev_small.data(), h_curr.data(), kDim);
        const float err_large = eg::compute_scale_invariant_halt_err(
            h_prev_large.data(), h_curr.data(), kDim);
        CHECK_NEAR(err_small, kSmallRel, 1e-4f);
        CHECK_NEAR(err_large, kLargeRel, 1e-4f);

        const auto dec_halt = eg::evaluate_pass(
            1, 4, h_prev_small.data(), h_curr.data(), kDim, 0.02f);
        CHECK(dec_halt.should_halt && dec_halt.gdp_write_mask &&
              dec_halt.status == eg::EgLoopPassStatus::LoopCommitHalted);

        const auto dec_cont = eg::evaluate_pass(
            1, 4, h_prev_large.data(), h_curr.data(), kDim, 0.02f);
        CHECK(!dec_cont.should_halt && !dec_cont.gdp_write_mask &&
              dec_cont.status == eg::EgLoopPassStatus::LoopContinue);
    }

    // Identical states -> exact 0.0 error; all-zero states -> exact 0.0 error.
    std::vector<float> zeros(kDim, 0.0f);
    CHECK_NEAR(
        eg::compute_scale_invariant_halt_err(zeros.data(), zeros.data(), kDim),
        0.0f, 0.0f);
    CHECK_NEAR(eg::compute_scale_invariant_halt_err(base_dir.data(),
                                                    base_dir.data(), kDim),
               0.0f, 1e-7f);

    // Extreme scale overflow safety (1e25 norm would overflow naive sum-of-sq).
    std::vector<float> huge_curr(kDim), huge_prev(kDim);
    for (int i = 0; i < kDim; ++i) {
        huge_curr[static_cast<size_t>(i)] =
            1e25f * base_dir[static_cast<size_t>(i)];
        huge_prev[static_cast<size_t>(i)] =
            huge_curr[static_cast<size_t>(i)] -
            (1e25f * 0.01f) * delta_dir[static_cast<size_t>(i)];
    }
    const float huge_err = eg::compute_scale_invariant_halt_err(
        huge_prev.data(), huge_curr.data(), kDim);
    CHECK(std::isfinite(huge_err));
    CHECK_NEAR(huge_err, 0.01f, 1e-4f);

    // Extreme opposite-sign 1e38f vectors must not overflow intermediate diff.
    const float ext_a[2] = {1e38f, -1e38f};
    const float ext_b[2] = {-1e38f, 1e38f};
    const float ext_err = eg::compute_scale_invariant_halt_err(ext_a, ext_b, 2);
    CHECK(std::isfinite(ext_err));
    CHECK_NEAR(ext_err, 2.0f, 1e-5f);

    std::printf("[Suite 2] scale-invariant halt (1e-2..1e4 + 116.4 trap) OK\n");
}

// ============================================================================
// Suite 3: Frozen GDP-H3 write mask invariant across pass counts 1..4
// ============================================================================
void test_gdp_write_mask_invariant() {
    // Part A: pre-pass static plans for ALL pass counts total_passes in 1..4.
    for (int max_passes = 1; max_passes <= eg::kHardMaxPasses; ++max_passes) {
        for (int total_passes = 1; total_passes <= max_passes; ++total_passes) {
            std::array<eg::EgLoopPassDecision, eg::kHardMaxPasses> plan{};
            CHECK(eg::build_pass_plan(total_passes, max_passes, plan.data()));

            int write_count = 0;
            int run_count = 0;
            for (int p = 0; p < max_passes; ++p) {
                const auto& d = plan[static_cast<size_t>(p)];
                const int final_idx = total_passes - 1;
                if (p < final_idx) {
                    CHECK(d.run_pass);
                    CHECK(!d.gdp_write_mask);  // intermediate MUST be 0!
                    CHECK(!d.should_halt);
                    ++run_count;
                } else if (p == final_idx) {
                    CHECK(d.run_pass);
                    CHECK(d.gdp_write_mask);   // commit pass MUST be 1!
                    CHECK(d.should_halt);
                    ++run_count;
                    ++write_count;
                } else {
                    CHECK(!d.run_pass);
                    CHECK(!d.gdp_write_mask);  // post-commit MUST be 0!
                    CHECK(d.should_halt);
                }
            }
            CHECK(run_count == total_passes);
            CHECK(write_count == 1);  // EXACTLY ONE GDP-H3 state write!
        }
    }

    // Part B: dynamic step evaluation across all max_passes in 1..4 and every
    // possible halt pass (1..max_passes, plus never-halting max-pass exit).
    eg::EgLooperConfig cfg{};
    cfg.halt_eps_rel = 0.02f;
    for (int max_passes = 1; max_passes <= eg::kHardMaxPasses; ++max_passes) {
        for (int halt_at = 0; halt_at <= max_passes; ++halt_at) {
            // halt_at == 0 means never below eps_rel -> commit at max_passes-1.
            cfg.max_passes = max_passes;
            eg::EgLooperController ctrl(cfg);

            int writes = 0;
            int executed = 0;
            int commit_idx = -1;
            for (int p = 0; p < max_passes; ++p) {
                const float err =
                    (p == 0) ? kNaN : ((p == halt_at) ? 0.004f : 0.25f);
                const auto d = eg::evaluate_pass_err(p, max_passes, err,
                                                     cfg.halt_eps_rel);
                CHECK(d.run_pass);
                ctrl.record_pass_decision(d);
                ++executed;
                if (d.gdp_write_mask) {
                    ++writes;
                    commit_idx = p;
                }
                if (d.should_halt) {
                    break;
                }
                CHECK(!d.gdp_write_mask);
            }
            const int expected_commit =
                (max_passes == 1)
                    ? 0
                    : ((halt_at >= 1 && halt_at < max_passes)
                           ? halt_at
                           : (max_passes - 1));
            CHECK(writes == 1);
            CHECK(commit_idx == expected_commit);
            CHECK(executed == expected_commit + 1);
            CHECK(ctrl.telemetry().gdp_write_invariant_ok());
            CHECK(ctrl.telemetry().gdp_write_commits == 1u);
            CHECK(ctrl.telemetry().gdp_intermediate_frozen_passes ==
                  static_cast<uint64_t>(expected_commit));
        }
    }

    std::printf("[Suite 3] frozen GDP-H3 write mask (passes 1..4) OK\n");
}

// ============================================================================
// Suite 4: Adaptive trigger-rate convergence on heavy-tailed stream (8-10%)
// ============================================================================
void test_adaptive_trigger_rate_heavy_tail() {
    TestRng rng(0xE61009E77A110001ULL);

    for (float target : {0.08f, 0.09f, 0.10f}) {
        eg::EgLooperConfig cfg{};
        cfg.target_loop_rate = target;
        cfg.max_passes = 4;  // S=4 ceiling -> (0.08..0.10) * 60% = +4.8..+6.0%
        cfg.entropy_weight = 0.5f;
        cfg.surprise_scale = 1.0f;
        cfg.warmup_tokens = 64;
        cfg.update_interval = 16;
        cfg.window_size = 512;
        cfg.ema_alpha = 0.25f;

        eg::EgLooperController ctrl(cfg);

        constexpr int kTotalTokens = 10000;
        for (int t = 0; t < kTotalTokens; ++t) {
            const float h_router = rng.heavy_tail_unit();
            // Independent heavy-tailed GDP residual surprise.
            const float u = std::max(rng.uniform(0.0f, 1.0f), 1e-6f);
            const float gdp_r = 0.08f * (std::pow(u, -1.0f / 2.0f) - 1.0f);

            const auto dec = ctrl.decide_token(h_router, gdp_r);
            CHECK(!dec.fail_closed);
            CHECK(dec.composite_score >= 0.0f && dec.composite_score <= 1.0f);

            // Simulate pass loop honoring exact frozen GDP write mask.
            int writes = 0;
            for (int p = 0; p < dec.planned_passes; ++p) {
                const auto pd = eg::plan_pass(p, dec.planned_passes);
                ctrl.record_pass_decision(pd);
                if (pd.gdp_write_mask) {
                    ++writes;
                }
            }
            CHECK(writes == 1);
        }

        const auto& tel = ctrl.telemetry();
        CHECK(tel.fail_closed_tokens == 0u);
        CHECK(tel.gdp_write_invariant_ok());
        CHECK(tel.warmup_tokens == cfg.warmup_tokens);

        const float rate = tel.trigger_rate();
        const float overhead = tel.estimated_overhead_fraction();
        const float expected_overhead = target * eg::kUnconditionalS4Overhead;

        std::printf(
            "[Suite 4] target=%.1f%% -> measured=%.2f%%, overhead=+%.2f%% "
            "(vs +60.0%% uncond S=4 => %.1fx cheaper)\n",
            target * 100.0f, rate * 100.0f, overhead * 100.0f,
            eg::kUnconditionalS4Overhead / std::max(overhead, 1e-6f));

        // Tight convergence band around target on heavy-tailed stream.
        CHECK(std::abs(rate - target) <= 0.015f);
        CHECK(std::abs(overhead - expected_overhead) <= 0.010f);
        CHECK(overhead < 0.07f);
    }

    // Also verify constant-score stream never spuriously saturates looping.
    {
        eg::EgLooperConfig cfg{};
        cfg.target_loop_rate = 0.09f;
        cfg.max_passes = 3;
        eg::EgLooperController ctrl(cfg);
        for (int t = 0; t < 1000; ++t) {
            const auto d = ctrl.decide_token(0.25f, 0.1f);
            CHECK(!d.trigger_loop);
            CHECK(d.planned_passes == 1);
        }
        CHECK(ctrl.telemetry().triggered_tokens == 0u);
    }

    std::printf("[Suite 4] adaptive heavy-tail convergence OK\n");
}

// ============================================================================
// Suite 5: Fail-closed NaN / Inf / null / out-of-domain safety
// ============================================================================
void test_fail_closed_nan_inf_safety() {
    // Raw helper guards.
    const std::array<float, 4> valid_w = {0.25f, 0.25f, 0.25f, 0.25f};
    std::array<float, 4> neg_w = {0.5f, -0.1f, 0.4f, 0.2f};
    std::array<float, 4> nan_w = {0.5f, kNaN, 0.25f, 0.25f};
    std::array<float, 4> inf_w = {kPosInf, 0.5f, 0.25f, 0.25f};
    std::array<float, 4> zero_w = {0.0f, 0.0f, 0.0f, 0.0f};

    CHECK(std::isnan(eg::compute_router_entropy_norm(nullptr, 4)));
    CHECK(std::isnan(eg::compute_router_entropy_norm(valid_w.data(), 0)));
    CHECK(std::isnan(eg::compute_router_entropy_norm(valid_w.data(), -2)));
    CHECK(std::isnan(eg::compute_router_entropy_norm(neg_w.data(), 4)));
    CHECK(std::isnan(eg::compute_router_entropy_norm(nan_w.data(), 4)));
    CHECK(std::isnan(eg::compute_router_entropy_norm(inf_w.data(), 4)));
    CHECK(std::isnan(eg::compute_router_entropy_norm(zero_w.data(), 4)));

    CHECK(std::isnan(eg::compute_gdp_surprise(kNaN, 1.0f)));
    CHECK(std::isnan(eg::compute_gdp_surprise(1.0f, kNaN)));
    CHECK(std::isnan(eg::compute_gdp_surprise(kPosInf, 1.0f)));
    CHECK(std::isnan(eg::compute_gdp_surprise(1.0f, kPosInf)));
    CHECK(std::isnan(eg::compute_gdp_surprise(-0.1f, 1.0f)));
    CHECK(std::isnan(eg::compute_gdp_surprise(1.0f, -0.1f)));
    CHECK(std::isnan(eg::compute_gdp_surprise(1.0f, 1.0f, 0.0f)));
    CHECK(std::isnan(eg::compute_gdp_surprise(1.0f, 1.0f, -1e-6f)));

    const float ok_a[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float bad_nan[4] = {1.0f, kNaN, 3.0f, 4.0f};
    const float bad_inf[4] = {1.0f, 2.0f, kPosInf, 4.0f};
    const float bad_ninf[4] = {kNegInf, 2.0f, 3.0f, 4.0f};

    CHECK(std::isnan(eg::compute_scale_invariant_halt_err(nullptr, ok_a, 4)));
    CHECK(std::isnan(eg::compute_scale_invariant_halt_err(ok_a, nullptr, 4)));
    CHECK(std::isnan(eg::compute_scale_invariant_halt_err(ok_a, ok_a, 0)));
    CHECK(std::isnan(eg::compute_scale_invariant_halt_err(ok_a, ok_a, -1)));
    CHECK(std::isnan(eg::compute_scale_invariant_halt_err(bad_nan, ok_a, 4)));
    CHECK(std::isnan(eg::compute_scale_invariant_halt_err(ok_a, bad_nan, 4)));
    CHECK(std::isnan(eg::compute_scale_invariant_halt_err(bad_inf, ok_a, 4)));
    CHECK(std::isnan(eg::compute_scale_invariant_halt_err(ok_a, bad_ninf, 4)));
    CHECK(std::isnan(eg::compute_scale_invariant_halt_err(ok_a, ok_a, 4, 0.0f)));

    // Dynamic pass evaluation fails closed (halts & commits safely ONCE).
    for (float bad_err : {kNaN, kPosInf, kNegInf, -0.01f}) {
        const auto d = eg::evaluate_pass_err(1, 3, bad_err, 0.02f);
        CHECK(d.run_pass);
        CHECK(d.fail_closed);
        CHECK(d.should_halt);
        CHECK(d.gdp_write_mask);
        CHECK(d.status == eg::EgLoopPassStatus::FailClosedGuard);
    }

    // Invalid pass indices / bounds.
    CHECK(eg::plan_pass(-1, 3).fail_closed);
    CHECK(eg::plan_pass(0, 0).fail_closed);
    CHECK(eg::plan_pass(0, 5).fail_closed);
    CHECK(!eg::build_pass_plan(2, 0, nullptr));
    CHECK(!eg::build_pass_plan(2, 5, nullptr));

    // Controller NaN/Inf/out-of-domain must fail closed WITHOUT poisoning tau.
    TestRng rng(0xBADFA11C105ED001ULL);
    eg::EgLooperConfig cfg{};
    cfg.warmup_tokens = 32;
    cfg.window_size = 128;
    cfg.max_passes = 3;
    eg::EgLooperController ctrl(cfg);

    for (int i = 0; i < 64; ++i) {
        const auto d = ctrl.decide_token(rng.heavy_tail_unit(),
                                         rng.uniform(0.0f, 1.0f));
        CHECK(!d.fail_closed);
    }
    const float tau_before = ctrl.current_threshold();
    CHECK(std::isfinite(tau_before));

    const struct {
        float h;
        float r;
    } bad_inputs[] = {
        {kNaN, 0.2f},     {0.5f, kNaN},     {kPosInf, 0.2f},
        {0.5f, kPosInf},  {kNegInf, 0.2f},  {0.5f, kNegInf},
        {-0.01f, 0.2f},   {1.5f, 0.2f},     {0.5f, -0.01f},
    };
    for (const auto& bi : bad_inputs) {
        const auto d = ctrl.decide_token(bi.h, bi.r);
        CHECK(d.fail_closed);
        CHECK(!d.trigger_loop);
        CHECK(d.planned_passes == 1);
        CHECK(d.initial_pass.run_pass);
        CHECK(d.initial_pass.gdp_write_mask);
        CHECK(d.initial_pass.should_halt);
        CHECK(d.initial_pass.status == eg::EgLoopPassStatus::FailClosedGuard);
        CHECK(ctrl.current_threshold() == tau_before);
    }
    CHECK(ctrl.telemetry().fail_closed_tokens == 9u);

    // decide_token_from_raw with poisoned weights.
    const auto d_raw_bad =
        ctrl.decide_token_from_raw(nan_w.data(), 4, 1.0f, 2.0f);
    CHECK(d_raw_bad.fail_closed && !d_raw_bad.trigger_loop);
    CHECK(ctrl.current_threshold() == tau_before);
    CHECK(ctrl.telemetry().fail_closed_tokens == 10u);

    // evaluate_step with NaN hidden state vector fails closed cleanly.
    const auto d_step_bad = ctrl.evaluate_step(1, 3, ok_a, bad_nan, 4);
    CHECK(d_step_bad.fail_closed && d_step_bad.should_halt &&
          d_step_bad.gdp_write_mask &&
          d_step_bad.status == eg::EgLoopPassStatus::FailClosedGuard);

    // Config sanitization clamps invalid config values safely.
    eg::EgLooperConfig wild{};
    wild.target_loop_rate = kNaN;
    wild.entropy_weight = 5.0f;
    wild.surprise_scale = -2.0f;
    wild.halt_eps_rel = 0.0f;
    wild.eps = kNegInf;
    wild.max_passes = 99;
    wild.ema_alpha = kPosInf;
    wild.window_size = 999999;
    wild.warmup_tokens = 0;
    wild.update_interval = 0;
    wild.pass_overhead_fraction = -1.0f;
    const auto san = eg::EgLooperController::sanitize_config(wild);
    CHECK_NEAR(san.target_loop_rate, eg::kDefaultTargetLoopRate, 1e-6f);
    CHECK_NEAR(san.entropy_weight, 1.0f, 1e-6f);
    CHECK_NEAR(san.surprise_scale, eg::kDefaultSurpriseScale, 1e-6f);
    CHECK_NEAR(san.halt_eps_rel, eg::kDefaultHaltEpsRel, 1e-6f);
    CHECK_NEAR(san.eps, eg::kDefaultEps, 1e-9f);
    CHECK(san.max_passes == eg::kHardMaxPasses);
    CHECK_NEAR(san.ema_alpha, eg::kDefaultEmaAlpha, 1e-6f);
    CHECK(san.window_size == eg::kWindowCapacity);
    CHECK(san.warmup_tokens == 1u);
    CHECK(san.update_interval == 1u);
    CHECK_NEAR(san.pass_overhead_fraction, eg::kPassOverheadFraction, 1e-6f);

    std::printf("[Suite 5] fail-closed NaN/Inf/bounds safety OK\n");
}

}  // namespace

int main() {
    test_signals_and_topology();
    test_scale_invariant_halt_and_116_trap();
    test_gdp_write_mask_invariant();
    test_adaptive_trigger_rate_heavy_tail();
    test_fail_closed_nan_inf_safety();

    std::printf("\nEG-Looper unit tests: %d passed, %d failed\n", g_passed,
                g_failed);
    return (g_failed == 0) ? 0 : 1;
}
