// ============================================================================
// W28-2: CPU unit tests for nefon/include/nemochonk_deepconf.hpp
//
// Covers:
//   1. Peaked vs flat distribution ordering + hand-checked formulas
//      (DeepConf token confidence, Self-Certainty KL(U || p), Shannon entropy)
//   2. Residual tail mass numerical stability (p_tail -> 0, k=1, k=20, V=131072,
//      p_tail sum > 1 guard, NaN/Inf/empty guards, k clamping)
//   3. Sliding-window tracker exact match against O(N*W) naive reference over
//      1,000 steps across multiple W / tail_n / min_tokens configurations
//   4. Snapshot / restore round-trip + invalid snapshot rejection + refork copy
//   5. Online pruning of a collapsing trace while preserving high-confidence
//      traces + best live refork donor selection
//   6. Online DeepConf-low / DeepConf-high warmup threshold calibration
//   7. Confidence-weighted Best-of-4 consensus voting vs naive majority +
//      confidence filtering + deterministic tie-breaks
//   8. Direct GPU TopKLogprobRowOut consumption + 176 B ABI assertions
//
// Deterministic, allocation-light, no GPU required.
// ============================================================================

#include "nemochonk_deepconf.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <span>
#include <type_traits>
#include <vector>

namespace dc = hf::nemochonk::deepconf;
using hf::nemochonk::TopKLogprobRowOut;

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
        const double _near_a = (a);                                            \
        const double _near_b = (b);                                            \
        const double _near_tol = static_cast<double>(tol);                     \
        if (!(std::isfinite(_near_a) && std::isfinite(_near_b) &&              \
              std::abs(_near_a - _near_b) <= _near_tol)) {                     \
            std::fprintf(stderr,                                               \
                         "FAIL [%s:%d]: %s=%.17g vs %s=%.17g (tol %.3g)\n",    \
                         __FILE__, __LINE__, #a, _near_a, #b, _near_b,         \
                         _near_tol);                                           \
            ++g_failed;                                                        \
        } else {                                                               \
            ++g_passed;                                                        \
        }                                                                      \
    } while (0)

#define CHECK_METRIC(got, ref, tol)                                            \
    do {                                                                       \
        const double _cm_g = (got);                                            \
        const double _cm_r = (ref);                                            \
        if (std::isnan(_cm_r)) {                                               \
            CHECK(std::isnan(_cm_g));                                          \
        } else {                                                               \
            CHECK_NEAR(_cm_g, _cm_r, (tol));                                   \
        }                                                                      \
    } while (0)

namespace {

constexpr int kTestV = 131072;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

// Deterministic SplitMix64 PRNG (portable across standard libraries).
struct TestRng {
    uint64_t state = 0;

    explicit TestRng(uint64_t seed) : state(seed) {}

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
};

// ----------------------------------------------------------------------------
// Independent long-double reference implementation of the Top-K metrics
// ----------------------------------------------------------------------------
struct RefMetrics {
    bool valid = false;
    int n = 0;
    double token_conf = kNaN;
    double self_cert = kNaN;
    double entropy = kNaN;
    double tail_mass = kNaN;
};

RefMetrics ref_metrics(const float* lp, int k, int V) {
    RefMetrics out{};
    if (lp == nullptr || k <= 0) {
        return out;
    }
    int limit = std::min(k, dc::kDeepConfMaxTopK);
    if (V > 0 && V < limit) {
        limit = V;
    }
    long double lps[dc::kDeepConfMaxTopK];
    long double probs[dc::kDeepConfMaxTopK];
    int n = 0;
    for (int i = 0; i < limit; ++i) {
        const double raw = static_cast<double>(lp[i]);
        if (!std::isfinite(raw)) {
            continue;
        }
        const long double l = (raw > 0.0) ? 0.0L : static_cast<long double>(raw);
        lps[n] = l;
        probs[n] = std::exp(l);
        ++n;
    }
    if (n == 0) {
        return out;
    }
    out.valid = true;
    out.n = n;

    long double sum_lp = 0.0L;
    long double sum_p = 0.0L;
    long double weighted_lp = 0.0L;
    for (int i = 0; i < n; ++i) {
        sum_lp += lps[i];
        sum_p += probs[i];
        weighted_lp += probs[i] * lps[i];
    }
    out.token_conf = static_cast<double>(-sum_lp / static_cast<long double>(n));
    if (V <= 0) {
        return out;
    }

    const long double vocab = static_cast<long double>(V);
    const long double log_v = std::log(vocab);
    const int tail_count_int = V - n;
    const long double tail_count = static_cast<long double>(tail_count_int);

    long double rem_raw = 1.0L - sum_p;
    if (rem_raw < 0.0L) {
        rem_raw = 0.0L;
    }
    out.tail_mass = static_cast<double>(rem_raw);

    long double h = -weighted_lp;
    if (tail_count_int > 0 && rem_raw > 0.0L) {
        h -= rem_raw * std::log(rem_raw / tail_count);
    }
    if (h < 0.0L) {
        h = 0.0L;
    }
    if (h > log_v) {
        h = log_v;
    }
    out.entropy = static_cast<double>(h);

    const long double eps = static_cast<long double>(dc::kDeepConfTailMassEps);
    const long double rem = (rem_raw > eps) ? rem_raw : eps;
    const long double top_term = static_cast<long double>(n) * log_v + sum_lp;
    long double tail_term = 0.0L;
    if (tail_count_int > 0) {
        tail_term = tail_count * (log_v + std::log(rem / tail_count));
    }
    long double sc = -(top_term + tail_term) / vocab;
    if (sc < 0.0L) {
        sc = 0.0L;
    }
    out.self_cert = static_cast<double>(sc);
    return out;
}

double rel_tol(double v) {
    return 1e-9 * (1.0 + std::abs(v));
}

// ----------------------------------------------------------------------------
// Synthetic Top-K logprob row builders
// ----------------------------------------------------------------------------
std::array<float, dc::kDeepConfMaxTopK> flat_logprobs(double vocab) {
    std::array<float, dc::kDeepConfMaxTopK> out{};
    out.fill(static_cast<float>(-std::log(vocab)));
    return out;
}

// Peaked token: top-1 ~0.99, remaining top-19 at -25 (high DeepConf confidence
// and high Self-Certainty under the tail-smoothed KL).
std::array<float, dc::kDeepConfMaxTopK> peaked_logprobs() {
    std::array<float, dc::kDeepConfMaxTopK> out{};
    out.fill(-25.0f);
    out[0] = -0.01f;
    return out;
}

// Constant DeepConf token confidence == c (requires c >= ln(20) so the top-k
// probabilities form a valid sub-distribution).
std::array<float, dc::kDeepConfMaxTopK> const_conf_logprobs(double c) {
    std::array<float, dc::kDeepConfMaxTopK> out{};
    out.fill(static_cast<float>(-c));
    return out;
}

std::array<float, dc::kDeepConfMaxTopK> blended_logprobs(TestRng& rng, int step,
                                                         double log_vocab) {
    const double phase = 0.37 * static_cast<double>(step);
    double q = 0.5 + 0.35 * std::sin(phase) + 0.3 * (rng.uniform() - 0.5) +
               0.1 * std::sin(0.011 * static_cast<double>(step * step));
    q = std::clamp(q, 0.0, 1.0);
    std::array<float, dc::kDeepConfMaxTopK> out{};
    for (int j = 0; j < dc::kDeepConfMaxTopK; ++j) {
        const double hi = (j == 0) ? -0.01 : -25.0;
        const double lo = -log_vocab;
        double lp = (1.0 - q) * lo + q * hi;
        lp -= 0.05 * rng.uniform();
        if (lp > 0.0) {
            lp = 0.0;
        }
        out[static_cast<size_t>(j)] = static_cast<float>(lp);
    }
    return out;
}

TopKLogprobRowOut make_row(const std::array<float, dc::kDeepConfMaxTopK>& lp) {
    TopKLogprobRowOut row{};
    row.target_id = 7;
    row.target_logprob = lp[0];
    for (int i = 0; i < dc::kDeepConfMaxTopK; ++i) {
        const size_t idx = static_cast<size_t>(i);
        row.top_ids[i] = std::isfinite(lp[idx]) ? i : -1;
        row.top_logprobs[i] = lp[idx];
    }
    return row;
}

void push_constant_conf(dc::DeepConfSlotTracker& tr, int count, double token_conf,
                        int vocab) {
    const auto lp = const_conf_logprobs(token_conf);
    for (int i = 0; i < count; ++i) {
        CHECK(tr.push_token(lp.data(), dc::kDeepConfMaxTopK, vocab));
    }
}

template <size_t N>
void push_constant_conf_coord(dc::DeepConfBatchCoordinator<N>& coord, int slot,
                              int count, double token_conf, int vocab) {
    const auto lp = const_conf_logprobs(token_conf);
    for (int i = 0; i < count; ++i) {
        CHECK(coord.push_token(slot, lp.data(), dc::kDeepConfMaxTopK, vocab));
    }
}

bool same_value(double a, double b) {
    return (std::isnan(a) && std::isnan(b)) || (a == b);
}

bool same_ring(const std::array<double, dc::kDeepConfMaxWindow>& a,
               const std::array<double, dc::kDeepConfMaxWindow>& b) {
    for (size_t i = 0; i < dc::kDeepConfMaxWindow; ++i) {
        if (!same_value(a[i], b[i])) {
            return false;
        }
    }
    return true;
}

template <size_t N>
int32_t naive_majority(const std::array<int32_t, N>& answers) {
    int32_t best = -1;
    int best_count = 0;
    for (size_t i = 0; i < N; ++i) {
        if (answers[i] < 0) {
            continue;
        }
        int count = 0;
        for (size_t j = 0; j < N; ++j) {
            if (answers[j] == answers[i]) {
                ++count;
            }
        }
        if (count > best_count || (count == best_count && answers[i] < best)) {
            best_count = count;
            best = answers[i];
        }
    }
    return best;
}

// ============================================================================
// Suite 1: per-token metric formulas + peaked vs flat ordering
// ============================================================================
void test_metric_formulas_and_ordering() {
    const double log_v = std::log(static_cast<double>(kTestV));

    // --- Hand-checkable V=4, k=2 distribution: p = [0.5, 0.25], tail = 0.25
    //     spread over 2 tokens -> q = [0.5, 0.25, 0.125, 0.125].
    std::array<float, dc::kDeepConfMaxTopK> lp4{};
    lp4.fill(-std::numeric_limits<float>::infinity());
    lp4[0] = static_cast<float>(std::log(0.5));
    lp4[1] = static_cast<float>(std::log(0.25));

    const dc::TokenMetrics m4 = dc::token_metrics_from_topk(lp4.data(), 2, 4);
    CHECK(m4.valid);
    CHECK(m4.valid_k == 2);
    CHECK(m4.requested_k == 2);
    CHECK_NEAR(m4.token_confidence, (std::log(2.0) + std::log(4.0)) * 0.5, 1e-6);
    CHECK_NEAR(m4.tail_mass, 0.25, 1e-6);
    // H(q) = -0.5 ln 0.5 - 0.25 ln 0.25 - 2 * 0.125 ln 0.125
    const double exp_h4 = -0.5 * std::log(0.5) - 0.25 * std::log(0.25) -
                          0.25 * std::log(0.125);
    CHECK_NEAR(m4.shannon_entropy, exp_h4, 1e-5);
    // KL(U||q) = -(1/4)[ln 2 + ln 1 + 2 ln 0.5] = ln 2 / 4
    CHECK_NEAR(m4.self_certainty, std::log(2.0) * 0.25, 1e-5);

    const RefMetrics r4 = ref_metrics(lp4.data(), 2, 4);
    CHECK(r4.valid);
    CHECK_NEAR(m4.token_confidence, r4.token_conf, rel_tol(r4.token_conf));
    CHECK_NEAR(m4.self_certainty, r4.self_cert, rel_tol(r4.self_cert));
    CHECK_NEAR(m4.shannon_entropy, r4.entropy, rel_tol(r4.entropy));

    // --- Full-vocab edge: V=4, k=4, p = [0.7, 0.2, 0.05, 0.05]
    std::array<float, dc::kDeepConfMaxTopK> lp_full{};
    lp_full.fill(-std::numeric_limits<float>::infinity());
    lp_full[0] = static_cast<float>(std::log(0.7));
    lp_full[1] = static_cast<float>(std::log(0.2));
    lp_full[2] = static_cast<float>(std::log(0.05));
    lp_full[3] = static_cast<float>(std::log(0.05));
    const dc::TokenMetrics mf = dc::token_metrics_from_topk(lp_full.data(), 4, 4);
    CHECK(mf.valid && mf.valid_k == 4);
    CHECK(std::abs(mf.tail_mass) < 1e-6);
    const RefMetrics rf = ref_metrics(lp_full.data(), 4, 4);
    CHECK_NEAR(mf.self_certainty, rf.self_cert, rel_tol(rf.self_cert));
    CHECK_NEAR(mf.shannon_entropy, rf.entropy, rel_tol(rf.entropy));
    CHECK_NEAR(mf.token_confidence, rf.token_conf, rel_tol(rf.token_conf));
    // Exact direct evaluation with normalized q (float rounding tolerance).
    double kl_exact = 0.0;
    double h_exact = 0.0;
    const double qv[4] = {0.7, 0.2, 0.05, 0.05};
    for (double q : qv) {
        kl_exact -= std::log(4.0 * q) / 4.0;
        h_exact -= q * std::log(q);
    }
    CHECK_NEAR(mf.self_certainty, kl_exact, 1e-4);
    CHECK_NEAR(mf.shannon_entropy, h_exact, 1e-4);

    // --- Peaked vs medium vs flat ordering at V=131072, k=20.
    std::array<float, dc::kDeepConfMaxTopK> peaked = peaked_logprobs();
    std::array<float, dc::kDeepConfMaxTopK> medium{};
    medium.fill(-12.0f);
    medium[0] = -0.5f;
    std::array<float, dc::kDeepConfMaxTopK> flat = flat_logprobs(kTestV);

    const dc::TokenMetrics mp = dc::token_metrics_from_topk(peaked.data(), 20, kTestV);
    const dc::TokenMetrics mm = dc::token_metrics_from_topk(medium.data(), 20, kTestV);
    const dc::TokenMetrics mfl = dc::token_metrics_from_topk(flat.data(), 20, kTestV);
    CHECK(mp.valid && mm.valid && mfl.valid);

    // DeepConf token confidence: peaked > flat (and > medium).
    CHECK(mp.token_confidence > mfl.token_confidence);
    CHECK(mp.token_confidence > mm.token_confidence);
    CHECK_NEAR(mfl.token_confidence, log_v, 1e-3);

    // Self-Certainty: strictly peaked > medium > flat (~0).
    CHECK(mp.self_certainty > mm.self_certainty);
    CHECK(mm.self_certainty > mfl.self_certainty);
    CHECK(mfl.self_certainty >= 0.0);
    CHECK(mfl.self_certainty < 1e-3);
    CHECK(mp.self_certainty > 3.0);

    // Entropy: peaked < medium < flat (~log V).
    CHECK(mp.shannon_entropy < mm.shannon_entropy);
    CHECK(mm.shannon_entropy < mfl.shannon_entropy);
    CHECK_NEAR(mfl.shannon_entropy, log_v, 1e-3);

    // Reference agreement for all three.
    for (const auto* lp : {&peaked, &medium, &flat}) {
        const RefMetrics rr = ref_metrics(lp->data(), 20, kTestV);
        const dc::TokenMetrics got = dc::token_metrics_from_topk(lp->data(), 20, kTestV);
        CHECK_NEAR(got.token_confidence, rr.token_conf, rel_tol(rr.token_conf));
        CHECK_NEAR(got.self_certainty, rr.self_cert, rel_tol(rr.self_cert));
        CHECK_NEAR(got.shannon_entropy, rr.entropy, rel_tol(rr.entropy));
    }

    // --- Shifting every logprob down by delta raises token confidence by delta.
    const auto c5 = const_conf_logprobs(5.0);
    const auto c65 = const_conf_logprobs(6.5);
    CHECK_NEAR(dc::token_confidence_from_topk(c65.data(), 20) -
                   dc::token_confidence_from_topk(c5.data(), 20),
               1.5, 1e-6);

    // --- k clamping: k > 20 behaves exactly like k == 20.
    CHECK(dc::token_confidence_from_topk(flat.data(), 200) ==
          dc::token_confidence_from_topk(flat.data(), 20));
    CHECK(dc::self_certainty_from_topk(flat.data(), 200, kTestV) ==
          dc::self_certainty_from_topk(flat.data(), 20, kTestV));
    // V clamps effective top-k for Self-Certainty / entropy (k=20, V=4 == k=4).
    CHECK(dc::self_certainty_from_topk(lp_full.data(), 20, 4) ==
          dc::self_certainty_from_topk(lp_full.data(), 4, 4));
    CHECK(dc::shannon_entropy_from_topk(lp_full.data(), 20, 4) ==
          dc::shannon_entropy_from_topk(lp_full.data(), 4, 4));

    std::printf("[Suite 1] metric formulas + peaked/flat ordering OK\n");
}

// ============================================================================
// Suite 2: residual tail mass stability + guards
// ============================================================================
void test_residual_tail_stability_and_guards() {
    const double log_v = std::log(static_cast<double>(kTestV));

    // --- k=1 direct long-double formula at V=32000.
    const int vk1 = 32000;
    std::array<float, dc::kDeepConfMaxTopK> lp_k1{};
    lp_k1.fill(-std::numeric_limits<float>::infinity());
    lp_k1[0] = static_cast<float>(std::log(0.8));
    const dc::TokenMetrics mk1 = dc::token_metrics_from_topk(lp_k1.data(), 1, vk1);
    CHECK(mk1.valid && mk1.valid_k == 1);
    const long double V1 = static_cast<long double>(vk1);
    const long double p1 = std::exp(static_cast<long double>(lp_k1[0]));
    const long double rem1 = 1.0L - p1;
    const long double ptail1 = rem1 / (V1 - 1.0L);
    const long double sc1_exp =
        -(std::log(V1 * p1) + (V1 - 1.0L) * std::log(V1 * ptail1)) / V1;
    const long double h1_exp = -p1 * std::log(p1) - rem1 * std::log(ptail1);
    CHECK_NEAR(mk1.tail_mass, static_cast<double>(rem1), 1e-6);
    CHECK_NEAR(mk1.token_confidence, -static_cast<double>(lp_k1[0]), 1e-12);
    CHECK_NEAR(mk1.self_certainty, static_cast<double>(sc1_exp),
               rel_tol(static_cast<double>(sc1_exp)));
    CHECK_NEAR(mk1.shannon_entropy, static_cast<double>(h1_exp),
               rel_tol(static_cast<double>(h1_exp)));

    // --- k=20, V=131072, flat distribution: SC ~ 0, H ~ log V.
    const auto flat = flat_logprobs(kTestV);
    const dc::TokenMetrics mflat = dc::token_metrics_from_topk(flat.data(), 20, kTestV);
    CHECK_NEAR(mflat.self_certainty, 0.0, 1e-3);
    CHECK_NEAR(mflat.shannon_entropy, log_v, 1e-3);
    CHECK_NEAR(mflat.token_confidence, log_v, 1e-3);
    const RefMetrics rflat = ref_metrics(flat.data(), 20, kTestV);
    CHECK_NEAR(mflat.self_certainty, rflat.self_cert, rel_tol(rflat.self_cert));
    CHECK_NEAR(mflat.shannon_entropy, rflat.entropy, rel_tol(rflat.entropy));

    // --- p_tail -> 0: one-hot row with 19 effectively-zero top entries.
    std::array<float, dc::kDeepConfMaxTopK> onehot{};
    onehot.fill(-1000.0f);
    onehot[0] = 0.0f;
    const dc::TokenMetrics mhot = dc::token_metrics_from_topk(onehot.data(), 20, kTestV);
    CHECK(mhot.valid);
    CHECK(std::isfinite(mhot.self_certainty));
    CHECK(mhot.self_certainty > 25.0);
    CHECK(mhot.self_certainty < 35.0);
    CHECK(std::isfinite(mhot.shannon_entropy));
    CHECK(mhot.shannon_entropy >= 0.0 && mhot.shannon_entropy <= log_v);
    const RefMetrics rhot = ref_metrics(onehot.data(), 20, kTestV);
    CHECK_NEAR(mhot.self_certainty, rhot.self_cert, rel_tol(rhot.self_cert));
    CHECK_NEAR(mhot.shannon_entropy, rhot.entropy, rel_tol(rhot.entropy));

    // --- Residual mass negative (sum p_i > 1): must remain finite and safe.
    std::array<float, dc::kDeepConfMaxTopK> all_zero{};
    all_zero.fill(0.0f);
    const dc::TokenMetrics mover = dc::token_metrics_from_topk(all_zero.data(), 20, kTestV);
    CHECK(mover.valid);
    CHECK(std::isfinite(mover.self_certainty));
    CHECK(mover.self_certainty > 20.0);
    CHECK_NEAR(mover.tail_mass, 0.0, 0.0);
    CHECK(std::isfinite(mover.shannon_entropy));
    CHECK(mover.shannon_entropy >= 0.0 && mover.shannon_entropy <= log_v);
    const RefMetrics rover = ref_metrics(all_zero.data(), 20, kTestV);
    CHECK_NEAR(mover.self_certainty, rover.self_cert, rel_tol(rover.self_cert));

    // --- Extreme finite float logprob must not overflow/NaN the double path.
    std::array<float, dc::kDeepConfMaxTopK> extreme{};
    extreme.fill(-1.0e30f);
    const dc::TokenMetrics mex = dc::token_metrics_from_topk(extreme.data(), 20, kTestV);
    CHECK(mex.valid);
    CHECK(std::isfinite(mex.token_confidence));
    CHECK(std::isfinite(mex.self_certainty));
    CHECK(std::isfinite(mex.shannon_entropy));

    // --- V == k (20): no tail term; uniform-over-20 gives SC 0 and H log 20.
    const double log20 = std::log(20.0);
    auto lp20 = const_conf_logprobs(log20);
    const dc::TokenMetrics mv20 = dc::token_metrics_from_topk(lp20.data(), 20, 20);
    CHECK_NEAR(mv20.self_certainty, 0.0, 1e-4);
    CHECK_NEAR(mv20.shannon_entropy, log20, 1e-4);
    CHECK_NEAR(mv20.token_confidence, log20, 1e-4);

    // --- V=20 with 10 finite entries + 10 padded -inf: tail uniform over the
    //     remaining 10 tokens at p=0.05 each -> SC 0, H log 20 exactly.
    std::array<float, dc::kDeepConfMaxTopK> half20{};
    half20.fill(-std::numeric_limits<float>::infinity());
    for (int i = 0; i < 10; ++i) {
        half20[static_cast<size_t>(i)] = static_cast<float>(-log20);
    }
    const dc::TokenMetrics mh20 = dc::token_metrics_from_topk(half20.data(), 20, 20);
    CHECK(mh20.valid_k == 10);
    CHECK_NEAR(mh20.self_certainty, 0.0, 1e-4);
    CHECK_NEAR(mh20.shannon_entropy, log20, 1e-4);

    // --- NaN / +Inf / -Inf / empty / null guards.
    CHECK(std::isnan(dc::token_confidence_from_topk(nullptr, 20)));
    CHECK(std::isnan(dc::self_certainty_from_topk(nullptr, 20, kTestV)));
    CHECK(std::isnan(dc::shannon_entropy_from_topk(nullptr, 20, kTestV)));
    CHECK(std::isnan(dc::token_confidence_from_topk(flat.data(), 0)));
    CHECK(std::isnan(dc::token_confidence_from_topk(flat.data(), -3)));
    CHECK(std::isnan(dc::self_certainty_from_topk(flat.data(), 20, 0)));
    CHECK(std::isnan(dc::self_certainty_from_topk(flat.data(), 20, -7)));
    CHECK(std::isnan(dc::shannon_entropy_from_topk(flat.data(), 20, 0)));

    std::array<float, dc::kDeepConfMaxTopK> all_nan{};
    all_nan.fill(std::numeric_limits<float>::quiet_NaN());
    CHECK(std::isnan(dc::token_confidence_from_topk(all_nan.data(), 20)));
    CHECK(std::isnan(dc::self_certainty_from_topk(all_nan.data(), 20, kTestV)));
    CHECK(std::isnan(dc::shannon_entropy_from_topk(all_nan.data(), 20, kTestV)));

    std::array<float, dc::kDeepConfMaxTopK> all_neg_inf{};
    all_neg_inf.fill(-std::numeric_limits<float>::infinity());
    CHECK(std::isnan(dc::token_confidence_from_topk(all_neg_inf.data(), 20)));
    CHECK(std::isnan(dc::self_certainty_from_topk(all_neg_inf.data(), 20, kTestV)));

    // Non-finite entries are skipped; surviving entries match the clean row.
    std::array<float, dc::kDeepConfMaxTopK> mixed{};
    mixed.fill(-std::numeric_limits<float>::infinity());
    mixed[0] = static_cast<float>(std::log(0.5));
    mixed[1] = std::numeric_limits<float>::quiet_NaN();
    mixed[2] = static_cast<float>(std::log(0.25));
    mixed[3] = std::numeric_limits<float>::infinity();
    const dc::TokenMetrics mmix = dc::token_metrics_from_topk(mixed.data(), 20, 4);
    CHECK(mmix.valid && mmix.valid_k == 2);
    CHECK_NEAR(mmix.token_confidence, (std::log(2.0) + std::log(4.0)) * 0.5, 1e-6);
    CHECK_NEAR(mmix.self_certainty, std::log(2.0) * 0.25, 1e-5);
    CHECK_NEAR(mmix.shannon_entropy,
               -0.5 * std::log(0.5) - 0.25 * std::log(0.25) -
                   0.25 * std::log(0.125),
               1e-5);

    // --- V=1: single token is the whole vocabulary -> zero confidence cost.
    std::array<float, dc::kDeepConfMaxTopK> single{};
    single.fill(-std::numeric_limits<float>::infinity());
    single[0] = 0.0f;
    const dc::TokenMetrics m1 = dc::token_metrics_from_topk(single.data(), 1, 1);
    CHECK(m1.valid && m1.valid_k == 1);
    CHECK(std::abs(m1.token_confidence) < 1e-12);
    CHECK(std::abs(m1.self_certainty) < 1e-12);
    CHECK(std::abs(m1.shannon_entropy) < 1e-12);

    std::printf("[Suite 2] residual tail stability + guards OK\n");
}

// ============================================================================
// Suite 3: sliding-window tracker exact match vs O(N*W) naive reference
// ============================================================================
struct NaiveTracker {
    size_t window = 0;
    size_t tail_n = 0;
    std::vector<double> confs;
    std::vector<double> scs;
    std::vector<double> win_means;  // fresh window means once full

    NaiveTracker(size_t w, size_t t) : window(w), tail_n(t) {}

    void push(double c, double sc) {
        confs.push_back(c);
        scs.push_back(sc);
        if (confs.size() >= window) {
            double sum = 0.0;
            for (size_t i = confs.size() - window; i < confs.size(); ++i) {
                sum += confs[i];
            }
            win_means.push_back(sum / static_cast<double>(window));
        }
    }

    double group_conf() const {
        if (confs.empty()) {
            return kNaN;
        }
        const size_t n = std::min(window, confs.size());
        double sum = 0.0;
        for (size_t i = confs.size() - n; i < confs.size(); ++i) {
            sum += confs[i];
        }
        return sum / static_cast<double>(n);
    }

    double lowest() const {
        if (win_means.empty()) {
            return kNaN;
        }
        double best = kInf;
        for (double v : win_means) {
            best = std::min(best, v);
        }
        return best;
    }

    double tail_conf() const {
        if (confs.empty()) {
            return kNaN;
        }
        const size_t n = std::min(tail_n, confs.size());
        double sum = 0.0;
        for (size_t i = confs.size() - n; i < confs.size(); ++i) {
            sum += confs[i];
        }
        return sum / static_cast<double>(n);
    }

    double mean_conf() const {
        if (confs.empty()) {
            return kNaN;
        }
        double sum = 0.0;
        for (double v : confs) {
            sum += v;
        }
        return sum / static_cast<double>(confs.size());
    }

    double mean_sc() const {
        if (scs.empty()) {
            return kNaN;
        }
        double sum = 0.0;
        for (size_t i = 0; i < scs.size(); ++i) {
            const double v = scs[i];
            if (std::isfinite(v)) {
                sum += v;
            }
        }
        return sum / static_cast<double>(scs.size());
    }

    double tail_sc() const {
        if (scs.empty()) {
            return kNaN;
        }
        const size_t n = std::min(tail_n, scs.size());
        double sum = 0.0;
        for (size_t i = scs.size() - n; i < scs.size(); ++i) {
            sum += scs[i];
        }
        return sum / static_cast<double>(n);
    }
};

void run_window_exact_config(size_t window, size_t tail_n, uint32_t min_tokens) {
    dc::DeepConfTrackerConfig cfg{};
    cfg.window = static_cast<uint32_t>(window);
    cfg.tail_n = static_cast<uint32_t>(tail_n);
    cfg.min_tokens = min_tokens;
    dc::DeepConfSlotTracker tr(cfg);
    NaiveTracker ref(window, tail_n);

    const double log_v = std::log(static_cast<double>(kTestV));
    TestRng rng(0xD370C0F000000000ULL + window * 131u + tail_n * 17u + min_tokens);

    // Empty-state observers.
    CHECK(tr.token_count() == 0);
    CHECK(!tr.has_tokens());
    CHECK(!tr.has_full_window());
    CHECK(!tr.warmed_up());
    CHECK(!tr.has_lowest_group_conf());
    CHECK(std::isnan(tr.group_conf()));
    CHECK(std::isnan(tr.lowest_group_conf()));
    CHECK(std::isnan(tr.tail_conf()));
    CHECK(std::isnan(tr.mean_conf()));
    CHECK(std::isnan(tr.mean_self_certainty()));
    CHECK(std::isnan(tr.tail_self_certainty()));

    for (int step = 0; step < 1000; ++step) {
        const auto lp = blended_logprobs(rng, step, log_v);
        CHECK(tr.push_token(lp.data(), dc::kDeepConfMaxTopK, kTestV));

        const RefMetrics rm = ref_metrics(lp.data(), dc::kDeepConfMaxTopK, kTestV);
        CHECK(rm.valid);
        ref.push(rm.token_conf, rm.self_cert);

        const uint64_t expected_count = static_cast<uint64_t>(step) + 1u;
        CHECK(tr.token_count() == expected_count);
        CHECK(tr.has_full_window() == (expected_count >= window));
        CHECK(tr.warmed_up() == (expected_count >= min_tokens));
        CHECK(tr.has_lowest_group_conf() == (expected_count >= window));

        CHECK_METRIC(tr.group_conf(), ref.group_conf(), 1e-8);
        CHECK_METRIC(tr.lowest_group_conf(), ref.lowest(), 1e-8);
        CHECK_METRIC(tr.tail_conf(), ref.tail_conf(), 1e-8);
        CHECK_METRIC(tr.mean_conf(), ref.mean_conf(), 1e-8);
        CHECK_METRIC(tr.mean_self_certainty(), ref.mean_sc(), 1e-8);
        CHECK_METRIC(tr.tail_self_certainty(), ref.tail_sc(), 1e-8);
    }

    CHECK(tr.token_count() == 1000u);
    CHECK(tr.has_full_window());
    CHECK(tr.warmed_up() == (1000u >= min_tokens));
    CHECK(tr.lowest_group_conf() <= tr.group_conf() + 1e-12);
}

void test_sliding_window_exact_vs_naive_1000_steps() {
    run_window_exact_config(64, 32, 32);
    run_window_exact_config(128, 64, 64);
    run_window_exact_config(48, 96, 300);   // tail_n > window, warmup beyond W
    run_window_exact_config(256, 256, 256); // max capped capacity / full tail
    std::printf("[Suite 3] 1,000-step sliding-window exact match OK\n");
}

// ============================================================================
// Suite 4: snapshot / restore / refork copy
// ============================================================================
void test_snapshot_restore_refork() {
    dc::DeepConfTrackerConfig cfg{};
    cfg.window = 16;
    cfg.tail_n = 8;
    cfg.min_tokens = 16;
    dc::DeepConfSlotTracker donor(cfg);
    const double log_v = std::log(static_cast<double>(kTestV));
    TestRng rng(0x5A057A7E00000001ULL);

    std::vector<std::array<float, dc::kDeepConfMaxTopK>> rows;
    rows.reserve(40);
    for (int i = 0; i < 40; ++i) {
        rows.push_back(blended_logprobs(rng, i, log_v));
    }

    // Advance the donor 35 tokens, snapshot, then advance 5 more.
    for (int i = 0; i < 35; ++i) {
        CHECK(donor.push_token(rows[static_cast<size_t>(i)].data(),
                               dc::kDeepConfMaxTopK, kTestV));
    }
    const dc::DeepConfSlotState snap = donor.snapshot_state();
    CHECK(snap.cap == 16u);
    CHECK(snap.window == 16u);
    CHECK(snap.tail_n == 8u);
    CHECK(snap.min_tokens == 16u);
    CHECK(snap.token_count == 35u);
    CHECK(snap.has_lowest);

    for (int i = 35; i < 40; ++i) {
        CHECK(donor.push_token(rows[static_cast<size_t>(i)].data(),
                               dc::kDeepConfMaxTopK, kTestV));
    }

    // Fresh tracker restored from the mid-trace snapshot must reproduce the
    // exact same continuation as the donor.
    dc::DeepConfSlotTracker fork;
    CHECK(fork.restore_state(snap));
    CHECK(fork.token_count() == 35u);
    CHECK(fork.config().window == 16u);
    CHECK(fork.config().tail_n == 8u);
    CHECK(fork.config().min_tokens == 16u);
    for (int i = 35; i < 40; ++i) {
        CHECK(fork.push_token(rows[static_cast<size_t>(i)].data(),
                              dc::kDeepConfMaxTopK, kTestV));
    }
    CHECK(fork.group_conf() == donor.group_conf());
    CHECK(fork.lowest_group_conf() == donor.lowest_group_conf());
    CHECK(fork.tail_conf() == donor.tail_conf());
    CHECK(fork.mean_conf() == donor.mean_conf());
    CHECK(fork.mean_self_certainty() == donor.mean_self_certainty());
    CHECK(fork.tail_self_certainty() == donor.tail_self_certainty());

    const dc::DeepConfSlotState s_donor = donor.snapshot_state();
    const dc::DeepConfSlotState s_fork = fork.snapshot_state();
    CHECK(s_donor.cap == s_fork.cap);
    CHECK(s_donor.window == s_fork.window);
    CHECK(s_donor.tail_n == s_fork.tail_n);
    CHECK(s_donor.min_tokens == s_fork.min_tokens);
    CHECK(s_donor.token_count == s_fork.token_count);
    CHECK(s_donor.sc_count == s_fork.sc_count);
    CHECK(s_donor.window_sum == s_fork.window_sum);
    CHECK(s_donor.tail_sum == s_fork.tail_sum);
    CHECK(s_donor.all_conf_sum == s_fork.all_conf_sum);
    CHECK(s_donor.sc_sum == s_fork.sc_sum);
    CHECK(s_donor.lowest_group_conf == s_fork.lowest_group_conf);
    CHECK(s_donor.has_lowest == s_fork.has_lowest);
    CHECK(s_donor.ring_conf == s_fork.ring_conf);
    CHECK(same_ring(s_donor.ring_sc, s_fork.ring_sc));

    // Invalid snapshots are rejected without mutating the target tracker.
    dc::DeepConfSlotTracker untouched(cfg);
    CHECK(untouched.token_count() == 0u);
    dc::DeepConfSlotState bad = snap;
    bad.cap = 99u;
    CHECK(!untouched.restore_state(bad));
    CHECK(untouched.token_count() == 0u);
    bad = snap;
    bad.window = 0u;
    CHECK(!untouched.restore_state(bad));
    bad = snap;
    bad.tail_n = static_cast<uint32_t>(dc::kDeepConfMaxWindow) + 1u;
    CHECK(!untouched.restore_state(bad));
    bad = snap;
    bad.sc_count = bad.token_count + 1u;
    CHECK(!untouched.restore_state(bad));
    CHECK(untouched.token_count() == 0u);

    // Refork flow inside the coordinator: restore donor snapshot into a freed
    // slot and confirm identical behavior plus clean reset.
    dc::DeepConfCoordinatorConfig ccfg{};
    ccfg.tracker = cfg;
    ccfg.explicit_tau = 15.0;
    dc::DeepConfBatchCoordinator<4> coord(ccfg);
    for (int i = 0; i < 20; ++i) {
        CHECK(coord.push_token(0, rows[static_cast<size_t>(i)].data(),
                               dc::kDeepConfMaxTopK, kTestV));
    }
    const dc::DeepConfSlotState refork_snap = coord.tracker(0).snapshot_state();
    coord.reset_slot(1);
    CHECK(coord.tracker(1).token_count() == 0u);
    CHECK(coord.tracker(1).restore_state(refork_snap));
    CHECK(coord.tracker(1).token_count() == coord.tracker(0).token_count());
    CHECK(coord.tracker(1).group_conf() == coord.tracker(0).group_conf());
    CHECK(coord.tracker(1).lowest_group_conf() ==
          coord.tracker(0).lowest_group_conf());
    CHECK(coord.tracker(1).tail_conf() == coord.tracker(0).tail_conf());
    CHECK(coord.tracker(1).mean_self_certainty() ==
          coord.tracker(0).mean_self_certainty());
    // Identical future token -> identical state evolution.
    for (int i = 20; i < 28; ++i) {
        CHECK(coord.push_token(0, rows[static_cast<size_t>(i)].data(),
                               dc::kDeepConfMaxTopK, kTestV));
        CHECK(coord.push_token(1, rows[static_cast<size_t>(i)].data(),
                               dc::kDeepConfMaxTopK, kTestV));
        CHECK(coord.tracker(0).group_conf() == coord.tracker(1).group_conf());
        CHECK(coord.tracker(0).lowest_group_conf() ==
              coord.tracker(1).lowest_group_conf());
    }
    coord.reset_slot(1);
    CHECK(coord.tracker(1).token_count() == 0u);
    CHECK(std::isnan(coord.tracker(1).group_conf()));
    CHECK(coord.tracker(0).token_count() == 28u);

    std::printf("[Suite 4] snapshot/restore/refork copy OK\n");
}

// ============================================================================
// Suite 5: online pruning + refork donor selection
// ============================================================================
void test_online_pruning_and_donor_selection() {
    dc::DeepConfCoordinatorConfig cfg{};
    cfg.tracker.window = 16;
    cfg.tracker.tail_n = 8;
    cfg.tracker.min_tokens = 16;
    cfg.explicit_tau = 15.0;
    dc::DeepConfBatchCoordinator<8> coord(cfg);
    CHECK(coord.has_threshold());
    CHECK(coord.threshold_is_explicit());
    CHECK_NEAR(coord.threshold(), 15.0, 0.0);
    CHECK(coord.calibrated_variant() == dc::DeepConfVariant::Low);
    CHECK(coord.max_slots() == 8u);
    CHECK(coord.all_slots_mask() == 0xFFu);

    const auto lo = flat_logprobs(static_cast<double>(kTestV)); // token conf ~ 11.78
    const auto hi = peaked_logprobs();                          // token conf ~ 23.75

    // slot 0: warmed high-confidence trace (const token conf 20.0).
    push_constant_conf_coord(coord, 0, 20, 20.0, kTestV);
    CHECK(coord.tracker(0).token_count() == 20u);
    CHECK(coord.tracker(0).has_full_window());
    CHECK(coord.tracker(0).warmed_up());
    CHECK_NEAR(coord.tracker(0).group_conf(), 20.0, 1e-5);
    CHECK(!coord.should_prune(0));

    // slot 1: starts high (8 tokens) then collapses (12 flat tokens).
    for (int i = 0; i < 8; ++i) {
        CHECK(coord.push_token(1, hi.data(), 20, kTestV));
    }
    for (int i = 0; i < 8; ++i) {
        CHECK(coord.push_token(1, lo.data(), 20, kTestV));
    }
    CHECK(coord.tracker(1).token_count() == 16u);
    CHECK(coord.tracker(1).has_full_window());
    CHECK(coord.tracker(1).warmed_up());
    CHECK(coord.tracker(1).group_conf() > 15.0);
    CHECK(!coord.should_prune(1));
    for (int i = 0; i < 4; ++i) {
        CHECK(coord.push_token(1, lo.data(), 20, kTestV));
    }
    CHECK(coord.tracker(1).token_count() == 20u);
    CHECK(coord.tracker(1).group_conf() < 15.0);
    CHECK(coord.tracker(1).lowest_group_conf() < 15.0);
    CHECK(coord.should_prune(1));

    // slot 2: flat/low from the start; warmup + full-window gating at token 16.
    for (int i = 0; i < 15; ++i) {
        CHECK(coord.push_token(2, lo.data(), 20, kTestV));
    }
    CHECK(!coord.tracker(2).has_full_window());
    CHECK(coord.tracker(2).group_conf() < 15.0);
    CHECK(!coord.should_prune(2)); // warmup/full-window gate
    CHECK(coord.push_token(2, lo.data(), 20, kTestV));
    CHECK(coord.tracker(2).has_full_window());
    CHECK(coord.should_prune(2));

    // slot 3: medium trace (const token conf 17.0) survives tau = 15.
    push_constant_conf_coord(coord, 3, 18, 17.0, kTestV);
    CHECK(!coord.should_prune(3));

    // slot 4: one very confident token, but not warmed up.
    CHECK(coord.push_token(4, hi.data(), 20, kTestV));
    CHECK(coord.tracker(4).group_conf() > coord.tracker(0).group_conf());
    CHECK(!coord.tracker(4).warmed_up());
    CHECK(!coord.should_prune(4));

    // Prune mask covers exactly the collapsing / low traces among active bits.
    CHECK(coord.prune_mask(0x0Fu) == ((1u << 1) | (1u << 2)));
    CHECK(coord.prune_mask(0x1Fu) == ((1u << 1) | (1u << 2)));
    CHECK(coord.prune_mask(0x00u) == 0u);

    // Donor selection: highest group_conf among active slots.
    CHECK(coord.select_refork_donor(0u) == -1);
    CHECK(coord.select_refork_donor(1u << 1) == 1);
    CHECK(coord.select_refork_donor(1u << 2) == 2);
    CHECK(coord.select_refork_donor(1u << 3) == 3);
    CHECK(coord.select_refork_donor(1u << 4) == 4);
    CHECK(coord.select_refork_donor(0x0Fu) == 0);
    // Warmed slot 0 preferred over unwarmed slot 4 despite lower instant mean.
    CHECK(coord.select_refork_donor((1u << 0) | (1u << 4)) == 0);
    // Only unwarmed active -> fall back to best available.
    CHECK(coord.select_refork_donor(1u << 4) == 4);
    // Empty / out-of-range masks.
    CHECK(coord.select_refork_donor(1u << 7) == -1);
    CHECK(coord.select_refork_donor(0xFFFFFF00u) == -1);

    // Invalid slot / invalid token guards.
    CHECK(!coord.should_prune(-1));
    CHECK(!coord.should_prune(8));
    CHECK(!coord.push_token(-1, hi.data(), 20, kTestV));
    CHECK(!coord.push_token(8, hi.data(), 20, kTestV));
    const uint64_t count_before = coord.tracker(0).token_count();
    CHECK(!coord.push_token(0, nullptr, 20, kTestV));
    std::array<float, 20> nan_lp{};
    nan_lp.fill(std::numeric_limits<float>::quiet_NaN());
    CHECK(!coord.push_token(0, nan_lp.data(), 20, kTestV));
    const auto nan_row = make_row(nan_lp);
    CHECK(!coord.push_token_row(0, nan_row, 20, kTestV));
    CHECK(coord.tracker(0).token_count() == count_before);
    CHECK(coord.tracker_ptr(-1) == nullptr);
    CHECK(coord.tracker_ptr(8) == nullptr);
    CHECK(coord.tracker_ptr(0) != nullptr);

    // Refork: clone donor slot 0 into freed slot 1; the clone collapses when
    // fed low-confidence tokens and is pruned again while slot 0 stays alive.
    coord.reset_slot(1);
    CHECK(coord.tracker(1).token_count() == 0u);
    CHECK(coord.tracker(1).restore_state(coord.tracker(0).snapshot_state()));
    CHECK(coord.tracker(1).group_conf() == coord.tracker(0).group_conf());
    for (int i = 0; i < 16; ++i) {
        CHECK(coord.push_token(1, lo.data(), 20, kTestV));
    }
    CHECK(coord.tracker(1).lowest_group_conf() < 15.0);
    CHECK(coord.should_prune(1));
    CHECK(!coord.should_prune(0));
    CHECK(coord.select_refork_donor(0x0Fu) == 0);

    // reset_all resets every tracker and re-applies cfg.explicit_tau.
    coord.reset_all();
    CHECK(coord.tracker(0).token_count() == 0u);
    CHECK(coord.tracker(1).token_count() == 0u);
    CHECK(coord.tracker(3).token_count() == 0u);
    CHECK(coord.has_threshold());
    CHECK(coord.threshold_is_explicit());
    CHECK_NEAR(coord.threshold(), 15.0, 0.0);

    std::printf("[Suite 5] online pruning + refork donor selection OK\n");
}

// ============================================================================
// Suite 6: online DeepConf-low / -high warmup threshold calibration
// ============================================================================
void test_warmup_threshold_calibration() {
    // --- percentile_linear hand checks (numpy linear method).
    {
        std::array<double, 8> scores = {10, 20, 30, 40, 50, 60, 70, 80};
        CHECK_NEAR(dc::percentile_linear(scores, 90.0), 73.0, 1e-12);
        CHECK_NEAR(dc::percentile_linear(scores, 10.0), 17.0, 1e-12);
        CHECK_NEAR(dc::percentile_linear(scores, 50.0), 45.0, 1e-12);
        CHECK_NEAR(dc::percentile_linear(scores, 0.0), 10.0, 1e-12);
        CHECK_NEAR(dc::percentile_linear(scores, 100.0), 80.0, 1e-12);
    }
    {
        std::array<double, 1> one = {42.0};
        CHECK_NEAR(dc::percentile_linear(one, 90.0), 42.0, 0.0);
        std::array<double, 4> with_nan = {kNaN, 10.0, 80.0, kNaN};
        CHECK_NEAR(dc::percentile_linear(with_nan, 50.0), 45.0, 1e-12);
        std::array<double, 3> all_bad = {kNaN, kNaN, kInf};
        CHECK(std::isnan(dc::percentile_linear(all_bad, 50.0)));
        CHECK(std::isnan(dc::percentile_linear(std::span<const double>(), 50.0)));
    }

    // --- Variant constants: DeepConf-low keeps top 10% (90th percentile),
    //     DeepConf-high keeps top 90% (10th percentile).
    CHECK_NEAR(dc::variant_keep_ratio(dc::DeepConfVariant::Low), 0.10, 1e-15);
    CHECK_NEAR(dc::variant_keep_ratio(dc::DeepConfVariant::High), 0.90, 1e-15);
    CHECK_NEAR(dc::variant_threshold_percentile(dc::DeepConfVariant::Low), 90.0, 1e-12);
    CHECK_NEAR(dc::variant_threshold_percentile(dc::DeepConfVariant::High), 10.0, 1e-12);

    // --- Coordinator calibration API behavior.
    dc::DeepConfCoordinatorConfig cfg{};
    cfg.tracker.window = 16;
    cfg.tracker.tail_n = 8;
    cfg.tracker.min_tokens = 16;
    cfg.variant = dc::DeepConfVariant::Low;
    dc::DeepConfBatchCoordinator<8> coord(cfg);
    CHECK(!coord.has_threshold());
    CHECK(!coord.threshold_is_explicit());
    CHECK(std::isnan(coord.threshold()));
    CHECK(!coord.should_prune(0));

    const std::array<double, 8> scores = {10, 20, 30, 40, 50, 60, 70, 80};
    const std::array<double, 3> bad_scores = {kNaN, kNaN, kInf};
    CHECK(!coord.calibrate_from_warmup(bad_scores, dc::DeepConfVariant::Low));
    CHECK(!coord.has_threshold());
    CHECK(coord.calibrate_from_warmup(scores, dc::DeepConfVariant::Low));
    CHECK(coord.has_threshold());
    CHECK(!coord.threshold_is_explicit());
    CHECK_NEAR(coord.threshold(), 73.0, 1e-12);
    CHECK(coord.calibrated_variant() == dc::DeepConfVariant::Low);
    CHECK(coord.warmup_samples() == 8u);
    CHECK(coord.calibrate_from_warmup(scores, dc::DeepConfVariant::High));
    CHECK_NEAR(coord.threshold(), 17.0, 1e-12);
    CHECK(coord.calibrated_variant() == dc::DeepConfVariant::High);
    // Default-variant overload uses cfg_.variant (Low -> 90th percentile).
    CHECK(coord.calibrate_from_warmup(scores));
    CHECK_NEAR(coord.threshold(), 73.0, 1e-12);
    CHECK(coord.calibrated_variant() == dc::DeepConfVariant::Low);
    CHECK(coord.calibrate_threshold_percentile(scores, 50.0));
    CHECK_NEAR(coord.threshold(), 45.0, 1e-12);
    CHECK(coord.set_explicit_threshold(15.5));
    CHECK(coord.threshold_is_explicit());
    CHECK_NEAR(coord.threshold(), 15.5, 0.0);
    CHECK(!coord.set_explicit_threshold(kNaN));
    CHECK_NEAR(coord.threshold(), 15.5, 0.0);
    coord.clear_threshold();
    CHECK(!coord.has_threshold());
    CHECK(!coord.should_prune(0));

    // --- Warmup traces -> thresholds -> online prune decisions.
    std::array<dc::DeepConfSlotTracker, 8> warmup{};
    std::array<double, 8> warm_scores{};
    for (int i = 0; i < 8; ++i) {
        dc::DeepConfTrackerConfig tcfg{};
        tcfg.window = 16;
        tcfg.tail_n = 8;
        tcfg.min_tokens = 16;
        warmup[static_cast<size_t>(i)] = dc::DeepConfSlotTracker(tcfg);
        const double level = 8.0 + 2.0 * static_cast<double>(i); // 8..22
        push_constant_conf(warmup[static_cast<size_t>(i)], 24, level, kTestV);
        warm_scores[static_cast<size_t>(i)] =
            warmup[static_cast<size_t>(i)].effective_lowest_group_conf();
        CHECK_NEAR(warm_scores[static_cast<size_t>(i)], level, 1e-4);
    }
    std::array<const dc::DeepConfSlotTracker*, 8> warm_ptrs{};
    for (size_t i = 0; i < 8; ++i) {
        warm_ptrs[i] = &warmup[i];
    }
    const std::span<const dc::DeepConfSlotTracker* const> warm_span(warm_ptrs.data(),
                                                                    warm_ptrs.size());

    dc::DeepConfBatchCoordinator<8> low_coord(cfg);
    dc::DeepConfBatchCoordinator<8> high_coord(cfg);
    CHECK(low_coord.calibrate_from_trackers(warm_span, dc::DeepConfVariant::Low));
    CHECK(high_coord.calibrate_from_trackers(warm_span, dc::DeepConfVariant::High));
    // p90 of {8,10,12,14,16,18,20,22} = 20 + 0.3*2 = 20.6; p10 = 8 + 0.7*2 = 9.4.
    CHECK_NEAR(low_coord.threshold(), 20.6, 1e-4);
    CHECK_NEAR(high_coord.threshold(), 9.4, 1e-4);
    CHECK(low_coord.threshold() > high_coord.threshold());
    CHECK(low_coord.warmup_samples() == 8u);
    CHECK(high_coord.warmup_samples() == 8u);
    CHECK(low_coord.threshold() == dc::percentile_linear(warm_scores, 90.0));
    CHECK(high_coord.threshold() == dc::percentile_linear(warm_scores, 10.0));

    // Medium trace (conf 16.0): pruned under DeepConf-low, survives DeepConf-high.
    push_constant_conf_coord(low_coord, 0, 16, 16.0, kTestV);
    push_constant_conf_coord(high_coord, 0, 16, 16.0, kTestV);
    CHECK(low_coord.should_prune(0));
    CHECK(!high_coord.should_prune(0));
    // Under low, a 14.0 trace is pruned and 22.0 survives.
    push_constant_conf_coord(low_coord, 1, 16, 14.0, kTestV);
    push_constant_conf_coord(low_coord, 2, 16, 22.0, kTestV);
    CHECK(low_coord.should_prune(1));
    CHECK(!low_coord.should_prune(2));
    // Under high, the weakest warmup level (8.0) is below 9.4 -> pruned,
    // while 10.0 survives.
    push_constant_conf_coord(high_coord, 1, 16, 8.0, kTestV);
    push_constant_conf_coord(high_coord, 2, 16, 10.0, kTestV);
    CHECK(high_coord.should_prune(1));
    CHECK(!high_coord.should_prune(2));

    // Warmup gate: 15 tokens (below W=16/min_tokens=16) never prunes.
    dc::DeepConfBatchCoordinator<8> early(cfg);
    CHECK(early.calibrate_from_warmup(scores, dc::DeepConfVariant::Low));
    push_constant_conf_coord(early, 0, 15, 12.0, kTestV);
    CHECK(early.tracker(0).group_conf() < early.threshold());
    CHECK(!early.should_prune(0));
    const auto lp12 = const_conf_logprobs(12.0);
    CHECK(early.push_token(0, lp12.data(), 20, kTestV));
    CHECK(early.should_prune(0));

    // Config explicit_tau takes effect at construction, marked explicit.
    dc::DeepConfCoordinatorConfig ecfg = cfg;
    ecfg.explicit_tau = 12.25;
    dc::DeepConfBatchCoordinator<8> ecoord(ecfg);
    CHECK(ecoord.has_threshold());
    CHECK(ecoord.threshold_is_explicit());
    CHECK_NEAR(ecoord.threshold(), 12.25, 0.0);
    // calibrate_from_trackers with empty span fails and keeps prior threshold.
    const std::span<const dc::DeepConfSlotTracker* const> no_trackers;
    CHECK(!ecoord.calibrate_from_trackers(no_trackers, dc::DeepConfVariant::Low));
    CHECK_NEAR(ecoord.threshold(), 12.25, 0.0);

    // Percentile robustness: single probe score calibrates to that value.
    std::array<double, 1> one_score = {12.5};
    dc::DeepConfBatchCoordinator<4> single_coord(cfg);
    CHECK(single_coord.calibrate_from_warmup(one_score, dc::DeepConfVariant::Low));
    CHECK_NEAR(single_coord.threshold(), 12.5, 1e-12);

    std::printf("[Suite 6] warmup threshold calibration (DeepConf-low/high) OK\n");
}

// ============================================================================
// Suite 7: confidence-weighted Best-of-N / consensus voting
// ============================================================================
void test_confidence_weighted_best_of_n_voting() {
    auto make_cfg = [](double gamma, double keep_ratio) {
        dc::DeepConfCoordinatorConfig cfg{};
        cfg.tracker.window = 16;
        cfg.tracker.tail_n = 16;
        cfg.tracker.min_tokens = 16;
        cfg.vote_gamma = gamma;
        cfg.vote_keep_ratio = keep_ratio;
        return cfg;
    };
    const auto low_lp = flat_logprobs(static_cast<double>(kTestV));
    const auto high_lp = peaked_logprobs();

    const std::array<dc::DeepConfScoreMode, 5> all_modes = {
        dc::DeepConfScoreMode::LowestGroupConf,
        dc::DeepConfScoreMode::TailConf,
        dc::DeepConfScoreMode::SelfCertainty,
        dc::DeepConfScoreMode::MeanConf,
        dc::DeepConfScoreMode::Composite,
    };

    auto feed = [&](dc::DeepConfBatchCoordinator<4>& coord, int slot, int count,
                    const std::array<float, dc::kDeepConfMaxTopK>& lp) {
        for (int i = 0; i < count; ++i) {
            CHECK(coord.push_token(slot, lp.data(), dc::kDeepConfMaxTopK, kTestV));
        }
    };

    // Scenario A: 2 low-confidence wrong traces (answer 7) vs 1 high-confidence
    // correct trace (answer 42). Naive majority picks 7; weighted vote picks 42.
    {
        dc::DeepConfBatchCoordinator<4> coord(make_cfg(2.0, 1.0));
        feed(coord, 0, 32, low_lp);
        feed(coord, 1, 32, low_lp);
        feed(coord, 2, 32, high_lp);
        CHECK(coord.tracker(0).mean_self_certainty() < 1e-3);
        CHECK(coord.tracker(2).mean_self_certainty() > 4.0);
        CHECK(coord.tracker(0).lowest_group_conf() < 12.5);
        CHECK(coord.tracker(2).lowest_group_conf() > 20.0);
        std::array<int32_t, 3> answers = {7, 7, 42};
        CHECK(naive_majority(answers) == 7); // naive majority is wrong here
        const dc::DeepConfVoteResult r = coord.weighted_vote(answers);
        CHECK(r.valid);
        CHECK(r.answer == 42);
        CHECK(r.voters == 3);
        CHECK(r.winning_voters == 1);
        CHECK(r.best_slot == 2);
        CHECK(r.total_weight > 0.0);
        CHECK(r.weight > 0.0);
        CHECK(r.consensus > 0.5);
        CHECK_NEAR(r.consensus, std::exp(2.0) / (std::exp(2.0) + 2.0), 1e-9);

        // Every single-metric mode also prefers the high-confidence trace.
        for (dc::DeepConfScoreMode mode : all_modes) {
            const dc::DeepConfVoteResult rm =
                coord.weighted_vote(answers, coord.all_slots_mask(), mode);
            CHECK(rm.valid);
            CHECK(rm.answer == 42);
            CHECK(coord.select_best_slot(0x07u, mode) == 2);
        }
        std::array<const dc::DeepConfSlotTracker*, 3> ptrs = {
            &coord.tracker(0), &coord.tracker(1), &coord.tracker(2)};
        const std::span<const dc::DeepConfSlotTracker* const> ptr_span(ptrs.data(),
                                                                       ptrs.size());
        for (dc::DeepConfScoreMode mode : all_modes) {
            CHECK(coord.select_best_of_n(ptr_span, mode) == 2);
        }
        const std::span<const int32_t> ans_span(answers.data(), answers.size());
        const dc::DeepConfVoteResult ext =
            coord.weighted_vote(ptr_span, ans_span, dc::DeepConfScoreMode::Composite);
        CHECK(ext.valid);
        CHECK(ext.answer == 42);
        CHECK(ext.best_slot == 2);
        // trace_metric exposes raw single-trace scores (Composite is NaN).
        CHECK_NEAR(dc::trace_metric(coord.tracker(2), dc::DeepConfScoreMode::SelfCertainty),
                   coord.tracker(2).mean_self_certainty(), 0.0);
        CHECK(std::isnan(
            dc::trace_metric(coord.tracker(2), dc::DeepConfScoreMode::Composite)));
    }

    // Scenario B: 2 low wrong (answer 3) vs 2 high correct (answer 9).
    {
        dc::DeepConfBatchCoordinator<4> coord(make_cfg(2.0, 1.0));
        feed(coord, 0, 32, low_lp);
        feed(coord, 1, 32, low_lp);
        feed(coord, 2, 32, high_lp);
        feed(coord, 3, 32, high_lp);
        std::array<int32_t, 4> answers = {3, 3, 9, 9};
        const dc::DeepConfVoteResult r = coord.weighted_vote(answers);
        CHECK(r.valid);
        CHECK(r.answer == 9);
        CHECK(r.voters == 4);
        CHECK(r.winning_voters == 2);
        CHECK(r.best_slot == 2);
        CHECK(r.consensus > 0.8);
        CHECK_NEAR(r.consensus,
                   2.0 * std::exp(2.0) / (2.0 * std::exp(2.0) + 2.0), 1e-9);
        std::array<const dc::DeepConfSlotTracker*, 4> ptrs = {
            &coord.tracker(0), &coord.tracker(1), &coord.tracker(2),
            &coord.tracker(3)};
        CHECK(coord.select_best_of_n(
                  std::span<const dc::DeepConfSlotTracker* const>(ptrs.data(),
                                                                 ptrs.size())) == 2);
        CHECK(coord.select_best_slot(0x0Fu) == 2);
        // Active mask restricts voting to the two high-confidence slots.
        const dc::DeepConfVoteResult sub = coord.weighted_vote(answers, 0x0Cu);
        CHECK(sub.valid);
        CHECK(sub.answer == 9);
        CHECK(sub.voters == 2);
        CHECK(sub.winning_voters == 2);
        CHECK_NEAR(sub.consensus, 1.0, 1e-12);
    }

    // Scenario C: offline confidence filtering via vote_keep_ratio.
    {
        dc::DeepConfBatchCoordinator<4> coord(make_cfg(2.0, 0.5));
        feed(coord, 0, 32, low_lp);
        feed(coord, 1, 32, low_lp);
        feed(coord, 2, 32, high_lp);
        feed(coord, 3, 32, high_lp);
        std::array<int32_t, 4> answers = {3, 3, 9, 9};
        const dc::DeepConfVoteResult r = coord.weighted_vote(answers);
        CHECK(r.valid);
        CHECK(r.answer == 9);
        CHECK(r.voters == 2); // low-confidence voters filtered out
        CHECK(r.winning_voters == 2);
        CHECK_NEAR(r.consensus, 1.0, 1e-12);
    }
    {
        dc::DeepConfBatchCoordinator<4> coord(make_cfg(2.0, 0.25));
        feed(coord, 0, 32, low_lp);
        feed(coord, 1, 32, low_lp);
        feed(coord, 2, 32, high_lp);
        feed(coord, 3, 32, high_lp);
        std::array<int32_t, 4> answers = {3, 3, 9, 11};
        const dc::DeepConfVoteResult r = coord.weighted_vote(answers);
        CHECK(r.valid);
        CHECK(r.voters == 1); // top-1 retained: slot 2 (answer 9)
        CHECK(r.answer == 9);
        CHECK(r.best_slot == 2);
        CHECK_NEAR(r.consensus, 1.0, 1e-12);
    }

    // Scenario D: equal-confidence traces reduce to count majority and
    // deterministic tie-breaks (smaller answer id).
    {
        dc::DeepConfBatchCoordinator<4> coord(make_cfg(2.0, 1.0));
        for (int s = 0; s < 4; ++s) {
            feed(coord, s, 24, high_lp);
        }
        std::array<int32_t, 4> tie = {5, 5, 6, 6};
        const dc::DeepConfVoteResult r1 = coord.weighted_vote(tie);
        CHECK(r1.valid);
        CHECK(r1.answer == 5);
        CHECK(r1.winning_voters == 2);
        CHECK_NEAR(r1.consensus, 0.5, 1e-12);
        std::array<int32_t, 4> maj = {5, 5, 5, 6};
        const dc::DeepConfVoteResult r2 = coord.weighted_vote(maj);
        CHECK(r2.valid);
        CHECK(r2.answer == 5);
        CHECK(r2.winning_voters == 3);
        CHECK_NEAR(r2.consensus, 0.75, 1e-12);
    }

    // Scenario E: degenerate inputs / guards.
    {
        dc::DeepConfBatchCoordinator<4> coord(make_cfg(2.0, 1.0));
        CHECK(coord.select_best_slot(0u) == -1);
        CHECK(coord.select_best_slot(0x0Fu) == -1);
        std::array<const dc::DeepConfSlotTracker*, 3> empties = {
            &coord.tracker(0), &coord.tracker(1), &coord.tracker(2)};
        CHECK(coord.select_best_of_n(
                  std::span<const dc::DeepConfSlotTracker* const>(empties.data(),
                                                                  empties.size())) == -1);
        CHECK(coord.select_best_of_n(
                  std::span<const dc::DeepConfSlotTracker* const>()) == -1);
        std::array<int32_t, 4> no_answers = {-1, -1, -1, -1};
        const dc::DeepConfVoteResult r0 = coord.weighted_vote(no_answers);
        CHECK(!r0.valid);
        feed(coord, 0, 24, high_lp);
        std::array<int32_t, 4> one_answer = {11, -1, -1, -1};
        const dc::DeepConfVoteResult r1 = coord.weighted_vote(one_answer);
        CHECK(r1.valid);
        CHECK(r1.answer == 11);
        CHECK(r1.voters == 1);
        CHECK(r1.best_slot == 0);
        CHECK_NEAR(r1.consensus, 1.0, 1e-12);
        std::array<const dc::DeepConfSlotTracker*, 2> ptr2 = {&coord.tracker(0),
                                                             &coord.tracker(0)};
        std::array<int32_t, 3> ans3 = {1, 2, 3};
        const dc::DeepConfVoteResult mismatch = coord.weighted_vote(
            std::span<const dc::DeepConfSlotTracker* const>(ptr2.data(), ptr2.size()),
            std::span<const int32_t>(ans3.data(), ans3.size()));
        CHECK(!mismatch.valid);
    }

    std::printf("[Suite 7] confidence-weighted Best-of-N voting OK\n");
}

// ============================================================================
// Suite 8: TopKLogprobRowOut ABI + direct row consumption
// ============================================================================
void test_row_abi_and_direct_consumption() {
    static_assert(sizeof(TopKLogprobRowOut) == 176u, "TopKLogprobRowOut must be 176 B");
    static_assert(alignof(TopKLogprobRowOut) == 16u, "TopKLogprobRowOut align 16");
    static_assert(std::is_trivially_copyable_v<TopKLogprobRowOut>);
    static_assert(offsetof(TopKLogprobRowOut, target_id) == 0u);
    static_assert(offsetof(TopKLogprobRowOut, target_logprob) == 4u);
    static_assert(offsetof(TopKLogprobRowOut, top_ids) == 8u);
    static_assert(offsetof(TopKLogprobRowOut, top_logprobs) == 88u);
    static_assert(dc::kDeepConfMaxTopK == 20);
    CHECK(sizeof(TopKLogprobRowOut) == 176u);
    CHECK(sizeof(dc::DeepConfSlotState) > 0u);

    const auto lp = peaked_logprobs();
    const TopKLogprobRowOut row = make_row(lp);
    CHECK(row.target_id == 7);
    CHECK(row.target_logprob == lp[0]);
    CHECK(row.top_ids[0] == 0);

    // Row accessors exactly match pointer accessors.
    CHECK(dc::token_confidence_from_row(row, 20) ==
          dc::token_confidence_from_topk(lp.data(), 20));
    CHECK(dc::self_certainty_from_row(row, 20, kTestV) ==
          dc::self_certainty_from_topk(lp.data(), 20, kTestV));
    CHECK(dc::shannon_entropy_from_row(row, 20, kTestV) ==
          dc::shannon_entropy_from_topk(lp.data(), 20, kTestV));
    const dc::TokenMetrics mr = dc::token_metrics_from_row(row, 20, kTestV);
    const dc::TokenMetrics mp = dc::token_metrics_from_topk(lp.data(), 20, kTestV);
    CHECK(mr.valid && mp.valid);
    CHECK(mr.valid_k == mp.valid_k);
    CHECK(mr.requested_k == mp.requested_k);
    CHECK(mr.token_confidence == mp.token_confidence);
    CHECK(mr.self_certainty == mp.self_certainty);
    CHECK(mr.shannon_entropy == mp.shannon_entropy);
    CHECK(mr.tail_mass == mp.tail_mass);

    // Tracker fed through the 176 B row matches tracker fed raw pointers and
    // precomputed metrics bit-for-bit.
    dc::DeepConfTrackerConfig cfg{};
    cfg.window = 16;
    cfg.tail_n = 8;
    cfg.min_tokens = 16;
    dc::DeepConfSlotTracker via_row(cfg);
    dc::DeepConfSlotTracker via_ptr(cfg);
    dc::DeepConfSlotTracker via_metrics(cfg);
    TestRng rng(0xAB1F000000000001ULL);
    const double log_v = std::log(static_cast<double>(kTestV));
    for (int step = 0; step < 40; ++step) {
        const auto frame = blended_logprobs(rng, step, log_v);
        const TopKLogprobRowOut r = make_row(frame);
        CHECK(via_row.push_token(r, 20, kTestV));
        CHECK(via_ptr.push_token(frame.data(), 20, kTestV));
        const dc::TokenMetrics m = dc::token_metrics_from_topk(frame.data(), 20, kTestV);
        CHECK(via_metrics.push_metrics(m.token_confidence, m.self_certainty));
        CHECK(via_row.group_conf() == via_ptr.group_conf());
        CHECK(same_value(via_row.lowest_group_conf(), via_ptr.lowest_group_conf()));
        CHECK(via_row.tail_conf() == via_ptr.tail_conf());
        CHECK(via_row.mean_self_certainty() == via_ptr.mean_self_certainty());
        CHECK(via_row.group_conf() == via_metrics.group_conf());
        CHECK(same_value(via_row.lowest_group_conf(), via_metrics.lowest_group_conf()));
        CHECK(via_row.tail_conf() == via_metrics.tail_conf());
        CHECK(via_row.mean_self_certainty() == via_metrics.mean_self_certainty());
    }
    CHECK(via_row.token_count() == 40u);

    // Coordinator row-push path matches pointer-push path on a fresh pair.
    dc::DeepConfCoordinatorConfig ccfg{};
    ccfg.tracker = cfg;
    ccfg.explicit_tau = 15.0;
    dc::DeepConfBatchCoordinator<4> ca(ccfg);
    dc::DeepConfBatchCoordinator<4> cb(ccfg);
    TestRng rng2(0xAB1F000000000002ULL);
    for (int step = 0; step < 32; ++step) {
        const auto frame = blended_logprobs(rng2, step, log_v);
        const TopKLogprobRowOut r = make_row(frame);
        CHECK(ca.push_token_row(0, r, 20, kTestV));
        CHECK(cb.push_token(0, frame.data(), 20, kTestV));
    }
    CHECK(ca.tracker(0).group_conf() == cb.tracker(0).group_conf());
    CHECK(ca.tracker(0).lowest_group_conf() == cb.tracker(0).lowest_group_conf());
    CHECK(ca.tracker(0).tail_conf() == cb.tracker(0).tail_conf());
    CHECK(ca.tracker(0).mean_self_certainty() ==
          cb.tracker(0).mean_self_certainty());
    CHECK(ca.should_prune(0) == cb.should_prune(0));
    CHECK(ca.select_refork_donor(0x01u) == cb.select_refork_donor(0x01u));

    // push_metrics guards: NaN token confidence rejected; NaN SC accepted but
    // not counted toward mean_self_certainty.
    dc::DeepConfSlotTracker guarded(cfg);
    CHECK(!guarded.push_metrics(kNaN, 1.0));
    CHECK(guarded.token_count() == 0u);
    CHECK(guarded.push_metrics(12.0, kNaN));
    CHECK(guarded.token_count() == 1u);
    CHECK(guarded.sc_token_count() == 0u);
    CHECK(std::isnan(guarded.mean_self_certainty()));
    CHECK(guarded.push_metrics(12.0, 0.5));
    CHECK(guarded.sc_token_count() == 1u);
    CHECK_NEAR(guarded.mean_self_certainty(), 0.5, 0.0);
    guarded.reset();
    CHECK(guarded.token_count() == 0u);
    CHECK(guarded.sc_token_count() == 0u);
    CHECK(std::isnan(guarded.mean_self_certainty()));

    // Tracker config sanitize clamps W/tail into [1, 256].
    dc::DeepConfTrackerConfig wild{};
    wild.window = 0;
    wild.tail_n = 100000;
    wild.min_tokens = 7;
    const auto clean = dc::DeepConfSlotTracker::sanitize_config(wild);
    CHECK(clean.window == 1u);
    CHECK(clean.tail_n == static_cast<uint32_t>(dc::kDeepConfMaxWindow));
    CHECK(clean.min_tokens == 7u);

    // Reconfigure resets state and applies new config.
    via_row.reconfigure(wild);
    CHECK(via_row.token_count() == 0u);
    CHECK(via_row.config().window == 1u);
    CHECK(via_row.ring_capacity() ==
          static_cast<uint32_t>(dc::kDeepConfMaxWindow));

    std::printf("[Suite 8] TopKLogprobRowOut ABI + direct consumption OK\n");
}

}  // namespace

int main() {
    test_metric_formulas_and_ordering();
    test_residual_tail_stability_and_guards();
    test_sliding_window_exact_vs_naive_1000_steps();
    test_snapshot_restore_refork();
    test_online_pruning_and_donor_selection();
    test_warmup_threshold_calibration();
    test_confidence_weighted_best_of_n_voting();
    test_row_abi_and_direct_consumption();

    std::printf("SUMMARY: passed=%d failed=%d\n", g_passed, g_failed);
    return (g_failed == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
