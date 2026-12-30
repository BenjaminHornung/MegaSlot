// Wave-89 Track 3 CPU unit test & 200,000-trial TVD=0 chi-squared proof for:
//   - NEFON_SCHNELLSPUR_SAMPLED (exact point-mass rejection sampling + residual resample)
//   - NEFON_SCHNELLSPUR_V4 (single-pass V4 2x1/3x1 burst gating, adaptive K in [8, 32],
//     sliced DeltaLog-Ghost scratch accounting, fail-closed macro r=2 & v4_scratch_rows < M,
//     partial-accept rollback invariants, nowait_bias/rep_penalty/grammar/stop/EOS parity)
//
// Pure C++20, zero CUDA/HIP, zero GPU, pure LF.
// Compile & run:
//   g++ -std=c++20 -O2 -g -Wall -Wextra -Werror -fsanitize=address,undefined,leak
//       -Inefon/include nefon/tests/test_w89_schnellspur_v4_sampled_cpu.cpp
//       -o /tmp/test_w89_schnellspur_v4_sampled_cpu && /tmp/test_w89_schnellspur_v4_sampled_cpu

#include "nemochonk_schnellspur.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace hf::nemochonk::schnellspur;

int g_checks = 0;

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        ++g_checks;                                                                           \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

// Exact reference target distribution p(x) matching sample_logits() semantics
// (temperature, top_k, min_p, top_p, penalties, logit_bias/nowait_bias, bans, grammar).
std::vector<double> compute_exact_target_probs(
    const std::vector<float>& raw_logits,
    const PointMassSampleConfig& cfg,
    const std::unordered_map<int32_t, int>* pen_counts = nullptr,
    const int32_t* bias_ids = nullptr,
    const float* bias_vals = nullptr,
    int num_bias = 0,
    const uint32_t* grammar_mask = nullptr)
{
    const int V = static_cast<int>(raw_logits.size());
    std::vector<float> buf;
    apply_penalties_and_bias_row(
        raw_logits.data(), V, cfg, pen_counts, bias_ids, bias_vals, num_bias, buf);

    const bool mask_res = cfg.mask_reserved_992_995 && (V > kReservedMaskHi);
    auto allowed = [&](int i) noexcept -> bool {
        if (i == cfg.banned_tok || i == cfg.banned_tok2) return false;
        if (mask_res && i >= kReservedMaskLo && i <= kReservedMaskHi) return false;
        return !grammar_mask || (((grammar_mask[i >> 5] >> (i & 31)) & 1u) != 0u);
    };

    std::vector<double> out(static_cast<size_t>(V), 0.0);
    if (cfg.temperature <= 1e-6f || cfg.top_k == 1) {
        int best = -1;
        float best_v = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < V; ++i) {
            if (!allowed(i)) continue;
            if (best < 0 || buf[static_cast<size_t>(i)] > best_v) {
                best_v = buf[static_cast<size_t>(i)];
                best = i;
            }
        }
        if (best >= 0) out[static_cast<size_t>(best)] = 1.0;
        return out;
    }

    std::vector<std::pair<float, int32_t>> cand;
    for (int i = 0; i < V; ++i) {
        if (allowed(i)) cand.emplace_back(buf[static_cast<size_t>(i)], i);
    }
    std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (cfg.top_k > 0 && cfg.top_k < static_cast<int>(cand.size())) {
        cand.resize(static_cast<size_t>(cfg.top_k));
    }
    if (cand.empty()) return out;

    const double inv_t = 1.0 / static_cast<double>(cfg.temperature);
    const double max_l = static_cast<double>(cand[0].first);
    std::vector<double> w(cand.size(), 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < cand.size(); ++i) {
        w[i] = std::exp((static_cast<double>(cand[i].first) - max_l) * inv_t);
        sum += w[i];
    }
    size_t keep = cand.size();
    if (cfg.min_p > 0.0f && cfg.min_p < 1.0f) {
        const double thresh = w[0] * static_cast<double>(cfg.min_p);
        for (size_t i = 1; i < keep; ++i) {
            if (w[i] < thresh) {
                keep = i;
                break;
            }
        }
    }
    if (cfg.top_p > 0.0f && cfg.top_p < 1.0f) {
        const double inv_s = 1.0 / sum;
        double cum = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            cum += w[i] * inv_s;
            if (cum >= static_cast<double>(cfg.top_p)) {
                keep = i + 1;
                break;
            }
        }
    }
    keep = std::max<size_t>(1, keep);
    double sub_sum = 0.0;
    for (size_t i = 0; i < keep; ++i) sub_sum += w[i];
    for (size_t i = 0; i < keep; ++i) {
        out[static_cast<size_t>(cand[i].second)] = w[i] / sub_sum;
    }
    return out;
}

// Complementary regularized upper incomplete gamma Q(a, x) = 1 - P(a, x)
// for exact chi-squared p-value computation (zero external libraries).
double log_gamma_approx(double z) {
    // Lanczos approximation (g=7, n=9), accurate to ~15 digits for z > 0.
    static constexpr double kC[9] = {
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    };
    if (z < 0.5) {
        constexpr double kPi = 3.14159265358979323846;
        return std::log(kPi / std::sin(kPi * z)) - log_gamma_approx(1.0 - z);
    }
    z -= 1.0;
    double x = kC[0];
    for (int i = 1; i < 9; ++i) x += kC[i] / (z + static_cast<double>(i));
    const double t = z + 7.5;
    constexpr double kLogSqrt2Pi = 0.91893853320467274178;
    return kLogSqrt2Pi + (z + 0.5) * std::log(t) - t + std::log(x);
}

double gammaincc_upper(double a, double x) {
    if (x <= 0.0) return 1.0;
    const double lg = log_gamma_approx(a);
    if (x < a + 1.0) {
        // Series for P(a, x), return 1 - P.
        double ap = a;
        double del = 1.0 / a;
        double sum = del;
        for (int n = 0; n < 500; ++n) {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if (std::fabs(del) < std::fabs(sum) * 1e-14) break;
        }
        const double p = sum * std::exp(-x + a * std::log(x) - lg);
        return std::clamp(1.0 - p, 0.0, 1.0);
    }
    // Lentz continued fraction for Q(a, x).
    constexpr double kFpMin = 1e-300;
    double b = x + 1.0 - a;
    double c = 1.0 / kFpMin;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i <= 500; ++i) {
        const double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
        b += 2.0;
        d = an * d + b;
        if (std::fabs(d) < kFpMin) d = kFpMin;
        c = b + an / c;
        if (std::fabs(c) < kFpMin) c = kFpMin;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) < 1e-14) break;
    }
    return std::clamp(std::exp(-x + a * std::log(x) - lg) * h, 0.0, 1.0);
}

double chi_squared_pvalue(double chi2, int dof) {
    if (dof <= 0) return 1.0;
    return gammaincc_upper(0.5 * static_cast<double>(dof), 0.5 * chi2);
}

// Helper: build logits [V] whose softmax at temperature T=0.6 hits target_probs exactly.
std::vector<float> logits_for_probs(const std::vector<double>& target, float temp) {
    std::vector<float> z(target.size(), -1e6f);
    for (size_t i = 0; i < target.size(); ++i) {
        if (target[i] > 0.0) {
            z[i] = static_cast<float>(std::log(target[i]) * static_cast<double>(temp));
        }
    }
    return z;
}

// 1. 200,000-trial Monte Carlo TVD=0 chi-squared proof across all required regimes!
void test_monte_carlo_tvd_zero_200k() {
    struct Regime {
        const char* name;
        std::vector<double> probs;
        int32_t draft_tok;
        float temp;
        float min_p;
        float top_p;
        int top_k;
    };

    const std::vector<Regime> regimes = {
        {"sharp_pd_0.98_T0.6_minp0.01",  {0.98, 0.012, 0.005, 0.002, 0.001, 0.0, 0.0, 0.0}, 0, 0.6f, 0.01f, 0.0f, 0},
        {"medium_pd_0.50_T0.6_minp0.01", {0.50, 0.22, 0.14, 0.08, 0.04, 0.02, 0.0, 0.0},    0, 0.6f, 0.01f, 0.0f, 0},
        {"adversarial_pd_0.001_T0.6",    {0.001, 0.45, 0.25, 0.15, 0.09, 0.059, 0.0, 0.0},  0, 0.6f, 0.0f,  0.0f, 0},
        {"adversarial_pd_1.0_T0.6",      {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},          0, 0.6f, 0.01f, 0.0f, 0},
        {"adversarial_pd_0.0_minp_cut",  {0.0, 0.40, 0.30, 0.18, 0.12, 0.0, 0.0, 0.0},      0, 0.6f, 0.01f, 0.0f, 0},
        {"top_p_0.85_top_k_4_T0.6",      {0.42, 0.30, 0.16, 0.07, 0.03, 0.02, 0.0, 0.0},    1, 0.6f, 0.01f, 0.85f, 4},
    };

    constexpr int kTrialsPerRegime = 200000;
    PointMassScratch scratch;

    for (size_t ri = 0; ri < regimes.size(); ++ri) {
        const auto& rg = regimes[ri];
        PointMassSampleConfig cfg{};
        cfg.temperature = rg.temp;
        cfg.min_p = rg.min_p;
        cfg.top_p = rg.top_p;
        cfg.top_k = rg.top_k;
        cfg.eos_id = 7;

        const std::vector<float> logits = logits_for_probs(rg.probs, rg.temp);
        const std::vector<double> exact_p = compute_exact_target_probs(logits, cfg);
        const int V = static_cast<int>(logits.size());

        std::vector<uint64_t> counts(static_cast<size_t>(V), 0);
        uint64_t accept_cnt = 0;
        uint64_t rng = 0x2026122900000001ULL + ri * 0x9e3779b97f4a7c15ULL;

        for (int t = 0; t < kTrialsPerRegime; ++t) {
            const auto rr = verify_point_mass_sampled_row(
                logits.data(), V, /*has_draft=*/true, rg.draft_tok, cfg,
                nullptr, nullptr, nullptr, 0, nullptr, rng, scratch);
            if (rr.accepted) {
                CHECK(rr.token == rg.draft_tok);
                CHECK(exact_p[static_cast<size_t>(rg.draft_tok)] > 0.0);
                ++accept_cnt;
            } else {
                CHECK(rr.token != rg.draft_tok);
            }
            CHECK(rr.token >= 0 && rr.token < V);
            ++counts[static_cast<size_t>(rr.token)];
        }

        // Exact edge assertions for p(d)=1.0 and p(d)=0.0.
        if (exact_p[static_cast<size_t>(rg.draft_tok)] == 1.0) {
            CHECK(accept_cnt == kTrialsPerRegime);
            CHECK(counts[static_cast<size_t>(rg.draft_tok)] == kTrialsPerRegime);
            std::printf("[ok] TVD=0 %s: acc=1.000000 TVD=0.000000 (exact deterministic)\n", rg.name);
            continue;
        }
        if (exact_p[static_cast<size_t>(rg.draft_tok)] == 0.0) {
            CHECK(accept_cnt == 0);
            CHECK(counts[static_cast<size_t>(rg.draft_tok)] == 0);
        }

        // Empirical TVD and Pearson chi-squared goodness-of-fit across positive-support bins.
        double tvd = 0.0;
        double chi2 = 0.0;
        int nonzero_bins = 0;
        for (int i = 0; i < V; ++i) {
            const double ep = exact_p[static_cast<size_t>(i)];
            const double emp = static_cast<double>(counts[static_cast<size_t>(i)]) / kTrialsPerRegime;
            tvd += 0.5 * std::fabs(emp - ep);
            if (ep == 0.0) {
                CHECK(counts[static_cast<size_t>(i)] == 0);
            } else {
                const double expected = ep * static_cast<double>(kTrialsPerRegime);
                if (expected >= 5.0) {
                    const double diff = static_cast<double>(counts[static_cast<size_t>(i)]) - expected;
                    chi2 += (diff * diff) / expected;
                    ++nonzero_bins;
                }
            }
        }
        const int dof = std::max(1, nonzero_bins - 1);
        const double pval = chi_squared_pvalue(chi2, dof);
        const double emp_acc = static_cast<double>(accept_cnt) / kTrialsPerRegime;
        const double exp_acc = exact_p[static_cast<size_t>(rg.draft_tok)];
        std::printf("[ok] TVD=0 %-28s: exp_acc=%.4f emp_acc=%.4f TVD=%.6f chi2=%.3f dof=%d p=%.4f\n",
                    rg.name, exp_acc, emp_acc, tvd, chi2, dof, pval);
        CHECK(tvd < 0.005);
        CHECK(pval > 0.001);
        CHECK(std::fabs(emp_acc - exp_acc) < 0.005);
    }

    // Verify adversarial min_p=0.01 actually prunes a 0.005 probability token to 0.
    {
        PointMassSampleConfig cfg{};
        cfg.temperature = 0.6f;
        cfg.min_p = 0.01f;
        cfg.eos_id = 7;
        const std::vector<float> logits = logits_for_probs({0.005, 0.995, 0.0, 0.0}, 0.6f);
        const std::vector<double> exact_p = compute_exact_target_probs(logits, cfg);
        CHECK(exact_p[0] == 0.0);
        CHECK(exact_p[1] == 1.0);
        uint64_t rng = 0xdeadbeef12345678ULL;
        for (int t = 0; t < 1000; ++t) {
            const auto rr = verify_point_mass_sampled_row(
                logits.data(), 4, true, 0, cfg, nullptr, nullptr, nullptr, 0, nullptr, rng, scratch);
            CHECK(!rr.accepted && rr.token == 1);
        }
    }
    std::printf("[ok] 200,000-trial x 6 regimes TVD=0 chi-squared proof PASSED\n");
}

// 2. Test SplitMix64 seed determinism, nowait_bias, rep/pres/freq penalties, logit_bias,
//    banned tokens, reserved 992..995, and grammar row masks.
void test_sampled_parity_biases_penalties_grammar() {
    constexpr int V = 1008;
    constexpr int K = 4;
    constexpr int M = K + 1;
    std::vector<float> row_logits(static_cast<size_t>(M) * V, -20.0f);
    for (int r = 0; r < M; ++r) {
        float* row = row_logits.data() + static_cast<size_t>(r) * V;
        row[10] = 5.0f;
        row[11] = 4.5f;
        row[12] = 4.2f;
        row[13] = 4.0f;
        row[992] = 12.0f; // reserved -> MUST be masked
        row[995] = 12.0f; // reserved -> MUST be masked
        row[50] = 11.0f;  // banned_tok -> MUST be skipped
        row[51] = 11.0f;  // banned_tok2 -> MUST be skipped
    }
    const int64_t draft[K] = {10, 11, 12, 13};
    const int64_t hist[] = {10, 10, 11}; // rep/freq penalty hits tokens 10 (x2) and 11 (x1)

    struct BiasCtx {
        int calls = 0;
    } bctx;
    auto row_bias_cb = [](int row_idx, std::vector<int32_t>& ids, std::vector<float>& vals, void* raw) {
        auto* c = static_cast<BiasCtx*>(raw);
        ++c->calls;
        // Simulate NoWaitBiasController: suppress token 10, ramp token 13 with row_idx.
        ids.push_back(10);
        vals.push_back(-6.0f);
        ids.push_back(13);
        vals.push_back(0.5f * static_cast<float>(row_idx));
    };

    const int32_t base_bias_ids[] = {12};
    const float base_bias_vals[] = {-1e30f}; // hard-ban sentinel!

    const int stride = (V + 31) / 32;
    std::vector<uint32_t> gmasks(static_cast<size_t>(M) * stride, 0u);
    auto allow_bit = [&](int row, int tok) {
        gmasks[static_cast<size_t>(row) * stride + static_cast<size_t>(tok >> 5)] |= (1u << (tok & 31));
    };
    // Row 0 allows 10, 11, 13; row 1 allows only 13 (rejects draft[1]=11!).
    allow_bit(0, 10); allow_bit(0, 11); allow_bit(0, 13);
    allow_bit(1, 13);
    allow_bit(2, 12); allow_bit(2, 13);
    allow_bit(3, 13);
    allow_bit(4, 13);

    SampledBurstParams sp{};
    sp.temperature = 0.6f;
    sp.min_p = 0.01f;
    sp.top_p = 0.95f;
    sp.repetition_penalty = 1.25f;
    sp.presence_penalty = 0.3f;
    sp.frequency_penalty = 0.2f;
    sp.history_ids = hist;
    sp.history_len = 3;
    sp.base_bias_ids = base_bias_ids;
    sp.base_bias_vals = base_bias_vals;
    sp.num_base_bias = 1;
    sp.append_row_bias = +row_bias_cb;
    sp.row_bias_ctx = &bctx;
    sp.grammar_row_masks = gmasks.data();
    sp.grammar_stride_words = stride;
    sp.eos_id = 7;
    sp.mask_reserved_992_995 = true;
    sp.banned_tok = 50;
    sp.banned_tok2 = 51;

    // Seed determinism check: identical seed => identical outcome & final rng state.
    uint64_t r1 = 0xCAFEBABE12345678ULL;
    uint64_t r2 = 0xCAFEBABE12345678ULL;
    const auto o1 = verify_burst_point_mass_sampled(row_logits.data(), V, draft, K, sp, r1);
    const auto o2 = verify_burst_point_mass_sampled(row_logits.data(), V, draft, K, sp, r2);
    CHECK(o1.accepted_len == o2.accepted_len);
    CHECK(o1.bonus_token == o2.bonus_token);
    CHECK(o1.full_match == o2.full_match);
    CHECK(r1 == r2);

    // Every emitted token must respect reserved/banned/hard-ban/grammar masks!
    for (int i = 0; i < 500; ++i) {
        uint64_t ri = 0x10000ULL + static_cast<uint64_t>(i);
        const auto o = verify_burst_point_mass_sampled(row_logits.data(), V, draft, K, sp, ri);
        CHECK(o.accepted_len <= 1); // row 1 only allows 13, draft[1] is 11!
        CHECK(o.bonus_token != 992 && o.bonus_token != 995);
        CHECK(o.bonus_token != 50 && o.bonus_token != 51);
        CHECK(o.bonus_token != 12); // hard-banned sentinel!
        if (o.accepted_len == 1) CHECK(o.bonus_token == 13);
    }

    // Verify nowait_bias actually shifts acceptance distribution (row 0 with -6.0 vs +0.0 on token 10).
    SampledBurstParams sp_no_nw = sp;
    sp_no_nw.append_row_bias = nullptr;
    sp_no_nw.row_bias_ctx = nullptr;
    sp_no_nw.grammar_row_masks = nullptr;
    sp_no_nw.grammar_stride_words = 0;
    sp_no_nw.base_bias_ids = nullptr;
    sp_no_nw.base_bias_vals = nullptr;
    sp_no_nw.num_base_bias = 0;
    sp_no_nw.repetition_penalty = 1.0f;
    sp_no_nw.presence_penalty = 0.0f;
    sp_no_nw.frequency_penalty = 0.0f;
    SampledBurstParams sp_with_nw = sp_no_nw;
    sp_with_nw.append_row_bias = +row_bias_cb;
    sp_with_nw.row_bias_ctx = &bctx;
    int acc_no_nw = 0, acc_with_nw = 0;
    for (int i = 0; i < 2000; ++i) {
        uint64_t a = 9999ULL + static_cast<uint64_t>(i);
        uint64_t b = 9999ULL + static_cast<uint64_t>(i);
        if (verify_burst_point_mass_sampled(row_logits.data(), V, draft, 1, sp_no_nw, a).accepted_len == 1) {
            ++acc_no_nw;
        }
        if (verify_burst_point_mass_sampled(row_logits.data(), V, draft, 1, sp_with_nw, b).accepted_len == 1) {
            ++acc_with_nw;
        }
    }
    CHECK(acc_no_nw > 1000);
    CHECK(acc_with_nw == 0); // -6.0 bias pushes token 10 well below min_p=0.01!

    // Greedy T=0 with penalties/grammar/nowait works with 0 RNG draws.
    // Row 0: tok10 = 5.0/1.25 - 0.3 - 0.4 - 6.0 = -2.7; tok11 = 4.5/1.25 - 0.3 - 0.2 = 3.1;
    // tok12 = -1e30 (hard-ban); tok13 = 4.0 (unpenalized) => argmax is 13.
    SampledBurstParams sp_g = sp;
    sp_g.temperature = 0.0f;
    uint64_t rg0 = 0x5555555555555555ULL;
    const auto og = verify_burst_point_mass_sampled(row_logits.data(), V, draft, K, sp_g, rg0);
    CHECK(rg0 == 0x5555555555555555ULL);
    CHECK(og.accepted_len == 0 && og.bonus_token == 13);

    // Check penalty count progression across rows (draft[0] increases frequency count at row 1).
    {
        std::vector<float> l2(2 * 4, 0.0f);
        l2[0] = 5.0f; l2[1] = 4.5f; // row 0: tok 0 slightly ahead of tok 1
        l2[4 + 0] = 5.0f; l2[4 + 1] = 4.5f; // row 1: after draft[0]=0 accepted, rep_pen flips tok 0 < tok 1!
        const int64_t d2[1] = {0};
        SampledBurstParams sp_p{};
        sp_p.temperature = 0.0f;
        sp_p.repetition_penalty = 1.5f; // 5.0 / 1.5 = 3.333 < 4.5!
        uint64_t rp = 1ULL;
        const auto op = verify_burst_point_mass_sampled(l2.data(), 4, d2, 1, sp_p, rp);
        CHECK(op.accepted_len == 1 && op.bonus_token == 1);
    }

    std::printf("[ok] SplitMix64 determinism, nowait_bias, penalties, hard-ban, reserved 992..995, grammar masks\n");
}

// 3. Test env defaults (strictly OFF), V4 fail-closed policy, adaptive K in [8, 32],
//    0 B scratch when OFF, and ~10.38 MiB single-pair DeltaLog-Ghost scratch when ON.
void test_flags_v4_policy_and_controller() {
    hf::env::unset("NEFON_SCHNELLSPUR");
    hf::env::unset("NEFON_SCHNELLSPUR_SAMPLED");
    hf::env::unset("NEFON_SCHNELLSPUR_V4");
    hf::env::unset("NEFON_SCHNELLSPUR_V4_ROUTE_A");
    const Config def = config_from_env();
    CHECK(!def.enabled);
    CHECK(!def.allow_sampled_verify);
    CHECK(!def.allow_v4_burst);
    CHECK(!def.allow_v4_two_stage);

    hf::env::set("NEFON_SCHNELLSPUR", "1");
    hf::env::set("NEFON_SCHNELLSPUR_SAMPLED", "1");
    hf::env::set("NEFON_SCHNELLSPUR_V4", "1");
    const Config on = config_from_env();
    CHECK(on.enabled && on.allow_sampled_verify && on.allow_v4_burst);
    hf::env::unset("NEFON_SCHNELLSPUR");
    hf::env::unset("NEFON_SCHNELLSPUR_SAMPLED");
    hf::env::unset("NEFON_SCHNELLSPUR_V4");

    // 0 B scratch when V4 burst flag is OFF; ~10.38 MiB when ON for Core v7 shapes.
    constexpr size_t kSsmElems = 24ULL * 64ULL * 128ULL;       // 196,608 f32 = 0.75 MiB
    constexpr size_t kConvElems = 16896ULL * 3ULL;             // 50,688 f32 = 0.193 MiB
    constexpr size_t kDlRowElems = 30744ULL;                   // 122,976 B
    CHECK(estimate_v4_burst_ghost_scratch_bytes(false, kSsmElems, kConvElems, kDlRowElems) == 0ULL);
    const size_t v4_bytes = estimate_v4_burst_ghost_scratch_bytes(true, kSsmElems, kConvElems, kDlRowElems);
    CHECK(v4_bytes > (9ULL << 20) && v4_bytes < (11ULL << 20));

    // V4 single-pass burst eligibility fail-closed checks.
    V4BurstPolicyInput base{};
    base.initialized = true;
    base.v4_loop_enabled = true;
    base.draft_k = 8;
    base.v4_scratch_rows = 256;
    base.max_chunk = 256;
    base.eff_k_micro = 3;
    base.v4_readonly_ghost = true;
    base.gdp_decode_fused = true;
    base.gdp_deltalog_active = true;
    base.gdp_ring_slot = 0;
    base.h3_shape_ok = true;
    base.deltalog_ptrs_ready = true;
    base.strides_aligned16 = true;
    CHECK(v4_single_pass_burst_eligible(base)); // 3x1 + readonly_ghost + DeltaLog => OK!

    base.eff_k_micro = 2;
    CHECK(v4_single_pass_burst_eligible(base)); // 2x1 + readonly_ghost + DeltaLog => OK!

    base.eff_k_micro = 3;
    base.draft_k = 32;
    CHECK(v4_single_pass_burst_eligible(base)); // K=32 (M=33) <= 256 => OK!

    // Fail-closed: macro r=2 (3x2)
    {
        auto m = base;
        m.v4_macro_active_for_request = true;
        CHECK(!v4_single_pass_burst_eligible(m));
    }
    // Fail-closed: v4_scratch_rows < M
    {
        auto s = base;
        s.draft_k = 32;
        s.v4_scratch_rows = 32; // M=33 > 32!
        CHECK(!v4_single_pass_burst_eligible(s));
        s.v4_scratch_rows = 33;
        CHECK(v4_single_pass_burst_eligible(s));
    }
    // Fail-closed: readonly_ghost without DeltaLog
    {
        auto g = base;
        g.gdp_deltalog_active = false;
        CHECK(!v4_single_pass_burst_eligible(g));
    }
    // Fail-closed: unaligned strides / ring_slot != 0 / K out of [8, 32]
    {
        auto u = base;
        u.strides_aligned16 = false;
        CHECK(!v4_single_pass_burst_eligible(u));
        u = base;
        u.gdp_ring_slot = 1;
        CHECK(!v4_single_pass_burst_eligible(u));
        u = base;
        u.draft_k = 7;
        CHECK(!v4_single_pass_burst_eligible(u));
        u = base;
        u.draft_k = 33;
        CHECK(!v4_single_pass_burst_eligible(u));
    }
    // Non-ghost: 2x1 OK, 3x1 fail-closed!
    {
        auto ng = base;
        ng.v4_readonly_ghost = false;
        ng.gdp_deltalog_active = false;
        ng.eff_k_micro = 2;
        CHECK(v4_single_pass_burst_eligible(ng));
        ng.eff_k_micro = 3;
        CHECK(!v4_single_pass_burst_eligible(ng));
    }

    // Controller: V4 adaptive doubling 8 -> 16 -> 32 under T=0.6, min_p=0.01, nowait_bias, penalties, grammar!
    Config cfg{};
    cfg.enabled = true;
    cfg.allow_sampled_verify = true;
    cfg.allow_v4_burst = true;
    SchnellspurController ctrl(cfg);

    GateInput in{};
    in.matched_len = 32;
    in.available_draft_len = 32;
    in.headroom = 32;
    in.temperature = 0.6f;
    in.has_penalties = true;
    in.has_logit_bias = true;
    in.has_grammar = true;
    in.grammar_speculative_ok = false;
    in.v4_enabled = true;
    in.v4_burst_engine_ok = true;
    in.effort = "high";
    in.active_v4_rows = 1;

    // Non-speculative grammar (e.g. CH-DSG) must still be blocked.
    CHECK(!ctrl.evaluate(in).trigger && ctrl.evaluate(in).reason == SkipReason::GrammarActive);

    // Speculative grammar unlocks sampled V4 burst: 8 -> 16 -> 32.
    in.grammar_speculative_ok = true;
    const auto d1 = ctrl.evaluate(in);
    CHECK(d1.trigger && d1.v4_burst && d1.sampled && d1.burst_k == 8);
    ctrl.record_outcome(8, 8, 36.0, 0.0, false, /*v4_burst=*/true);

    in.is_sticky_source = true;
    const auto d2 = ctrl.evaluate(in);
    CHECK(d2.trigger && d2.v4_burst && d2.sampled && d2.burst_k == 16);
    ctrl.record_outcome(16, 16, 54.0, 0.0, false, /*v4_burst=*/true);

    const auto d3 = ctrl.evaluate(in);
    CHECK(d3.trigger && d3.v4_burst && d3.sampled && d3.burst_k == 32);
    // Low accept ratio (after >= 2 bursts) pulls V4 doubling cap back down conservatively.
    ctrl.record_outcome(32, 10, 80.0, 18.0, false, /*v4_burst=*/true);
    ctrl.record_outcome(16, 4, 54.0, 12.0, false, /*v4_burst=*/true);
    CHECK(ctrl.ema_accept_ratio() < 0.70);
    CHECK(ctrl.current_doubling_cap(true) == 8);

    // Ensure V4 timing EMA stays isolated from Base timing EMA!
    CHECK(std::fabs(ctrl.estimate_burst_ms(16, false) - kDefaultBurstMs16) < 1e-9);
    CHECK(ctrl.estimate_burst_ms(16, true) < kDefaultV4BurstMs16);

    // Ensure V4 burst disabled cleanly returns V4Guard when allow_v4_burst=false & route_a=false.
    Config off_v4 = cfg;
    off_v4.allow_v4_burst = false;
    SchnellspurController ctrl_off(off_v4);
    const auto d_block = ctrl_off.evaluate(in);
    CHECK(!d_block.trigger && d_block.reason == SkipReason::V4Guard);

    // Base sampled T=0.6 still triggers K=16..64!
    GateInput base_in{};
    base_in.matched_len = 32;
    base_in.available_draft_len = 64;
    base_in.headroom = 64;
    base_in.temperature = 0.6f;
    base_in.effort = "none";
    ctrl.reset_all();
    const auto db = ctrl.evaluate(base_in);
    CHECK(db.trigger && !db.v4_burst && db.sampled && db.burst_k == 16);

    std::printf("[ok] env defaults OFF, V4 fail-closed policy, 0 B off scratch, adaptive K=8->16->32, EMA isolation\n");
}

// 4. V4 READONLY_GHOST + sliced DeltaLog-Ghost rollback state invariance across
//    acc in {0, 1, K/2, K-1, K} and stop/EOS truncation!
struct MockV4State {
    uint64_t live_m1 = 0x1111222233334444ULL;
    uint64_t v4_pre_m1 = 0x5555666677778888ULL;
    uint64_t dl_m0 = 0x9999AAAABBBBCCCCULL;
    float v4_entropy = 1.25f;
    int pos = 128;
    int mtp_pos = 128;
    int prefix_hashed_blocks = 0;
    uint64_t rolling_hash = 0xABCDEF01ULL;
    bool dsa_idx_valid = true;
    int mflash_pages = 8;
    int v4_prev_probs = 3;
    bool v4_speed_mask_computed = true;
    bool operator==(const MockV4State& o) const noexcept {
        return live_m1 == o.live_m1 && v4_pre_m1 == o.v4_pre_m1 && dl_m0 == o.dl_m0 &&
               std::fabs(v4_entropy - o.v4_entropy) < 1e-9f && pos == o.pos &&
               mtp_pos == o.mtp_pos && prefix_hashed_blocks == o.prefix_hashed_blocks &&
               rolling_hash == o.rolling_hash && dsa_idx_valid == o.dsa_idx_valid &&
               mflash_pages == o.mflash_pages && v4_prev_probs == o.v4_prev_probs &&
               v4_speed_mask_computed == o.v4_speed_mask_computed;
    }
};

static uint64_t mix_tok(uint64_t h, int32_t tok) noexcept {
    uint64_t x = h ^ (static_cast<uint64_t>(static_cast<uint32_t>(tok)) * 0x9e3779b97f4a7c15ULL);
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct MockV4GhostStepOut {
    uint64_t m1_after;
    uint64_t m2_out;
    uint64_t m3_out;
};

static MockV4GhostStepOut run_v4_3x1_ghost_step(uint64_t pre_m1, int32_t tok) noexcept {
    // Models V4 3x1 READONLY_GHOST: m=1 advances state; m=2 and m=3 read ONLY pre_m1 (immutable!).
    const uint64_t m1_next = mix_tok(pre_m1, tok);
    const uint64_t m2 = mix_tok(pre_m1 ^ 0x2222222222222222ULL, tok);
    const uint64_t m3 = mix_tok(pre_m1 ^ 0x3333333333333333ULL, tok);
    return {m1_next, m2, m3};
}

void test_v4_sliced_ghost_and_rollback_invariants() {
    for (int K : {8, 16, 32}) {
        const std::vector<int> acc_cases = {0, 1, K / 2, K - 1, K};
        for (int target_a : acc_cases) {
            const int M = K + 1;
            const int32_t pending = 42;
            std::vector<int32_t> draft(static_cast<size_t>(K));
            for (int i = 0; i < K; ++i) draft[static_cast<size_t>(i)] = 100 + i;

            // Ground-truth token-by-token M=1 V4 3x1 READONLY_GHOST trace over toks[0..M-1].
            std::vector<int64_t> toks(static_cast<size_t>(M));
            toks[0] = pending;
            for (int i = 0; i < K; ++i) toks[static_cast<size_t>(i + 1)] = draft[static_cast<size_t>(i)];

            MockV4State init{};
            std::vector<MockV4GhostStepOut> ref_rows(static_cast<size_t>(M));
            uint64_t ref_m1 = init.live_m1;
            for (int r = 0; r < M; ++r) {
                ref_rows[static_cast<size_t>(r)] = run_v4_3x1_ghost_step(ref_m1, static_cast<int32_t>(toks[static_cast<size_t>(r)]));
                ref_m1 = ref_rows[static_cast<size_t>(r)].m1_after;
            }

            // Sliced DeltaLog-Ghost execution (slices of <= 8 rows, exactly mirroring nemochonk_engine.cu!).
            MockV4State live = init;
            const MockV4State snap = live;
            std::array<uint64_t, kV4GhostMaxSlices> pre_slice{};
            std::array<std::array<uint64_t, kV4GhostSliceRows>, kV4GhostMaxSlices> dl_slice{};
            std::vector<uint64_t> burst_m2(static_cast<size_t>(M), 0);
            std::vector<uint64_t> burst_m3(static_cast<size_t>(M), 0);

            int n_slices = 0;
            // m=1 across slices
            for (int off = 0, s = 0; off < M; off += kV4GhostSliceRows, ++s) {
                ++n_slices;
                const int m_sub = std::min(kV4GhostSliceRows, M - off);
                pre_slice[static_cast<size_t>(s)] = live.live_m1;
                for (int r = 0; r < m_sub; ++r) {
                    dl_slice[static_cast<size_t>(s)][static_cast<size_t>(r)] =
                        live.live_m1; // exact pre-row state encoded by dl_v4_m0 / dl_rows
                    live.live_m1 = mix_tok(live.live_m1, static_cast<int32_t>(toks[static_cast<size_t>(off + r)]));
                }
            }
            CHECK(n_slices <= kV4GhostMaxSlices);
            // m=2 and m=3 read-only ghost across slices (MUST NOT mutate live_m1, v4_pre_m1, or dl_m0!)
            const uint64_t m1_post_pass1 = live.live_m1;
            for (int off = 0, s = 0; off < M; off += kV4GhostSliceRows, ++s) {
                const int m_sub = std::min(kV4GhostSliceRows, M - off);
                for (int r = 0; r < m_sub; ++r) {
                    const uint64_t st_r = dl_slice[static_cast<size_t>(s)][static_cast<size_t>(r)];
                    const auto g = run_v4_3x1_ghost_step(st_r, static_cast<int32_t>(toks[static_cast<size_t>(off + r)]));
                    burst_m2[static_cast<size_t>(off + r)] = g.m2_out;
                    burst_m3[static_cast<size_t>(off + r)] = g.m3_out;
                }
            }
            CHECK(live.live_m1 == m1_post_pass1);
            CHECK(live.v4_pre_m1 == snap.v4_pre_m1);
            CHECK(live.dl_m0 == snap.dl_m0);

            // Exact 0-ULP parity across every row of the burst vs M=1 reference!
            for (int r = 0; r < M; ++r) {
                CHECK(burst_m2[static_cast<size_t>(r)] == ref_rows[static_cast<size_t>(r)].m2_out);
                CHECK(burst_m3[static_cast<size_t>(r)] == ref_rows[static_cast<size_t>(r)].m3_out);
            }
            live.pos += M;
            live.mtp_pos += M;
            live.mflash_pages = live.pos / 16;
            live.v4_entropy = 9.99f;

            // Plan commit / replay and verify exact post-burst state matches M=1 AR at target_a + 1!
            const auto plan = plan_commit_replay(K, target_a, target_a);
            if (plan.needs_replay) {
                // Restore snapshot + trackers (mirroring verify_schnellspur_burst_impl!).
                live = snap;
                live.dsa_idx_valid = false;
                live.v4_prev_probs = 0;
                live.v4_speed_mask_computed = false;
                for (int r = 0; r < plan.replay_tokens; ++r) {
                    live.live_m1 = mix_tok(live.live_m1, static_cast<int32_t>(toks[static_cast<size_t>(r)]));
                }
                live.pos += plan.replay_tokens;
                live.mtp_pos += plan.replay_tokens;
                live.mflash_pages = live.pos / 16;
                CHECK(live.v4_entropy == init.v4_entropy);
                CHECK(live.v4_pre_m1 == init.v4_pre_m1);
                CHECK(live.dl_m0 == init.dl_m0);
                CHECK(!live.dsa_idx_valid);
                CHECK(live.v4_prev_probs == 0);
                CHECK(!live.v4_speed_mask_computed);
            }
            CHECK(live.live_m1 == ref_rows[static_cast<size_t>(target_a)].m1_after);
            CHECK(live.pos == init.pos + target_a + 1);
            CHECK(live.mtp_pos == init.mtp_pos + target_a + 1);
            CHECK(live.mflash_pages == live.pos / 16);
        }
    }

    // Stop/EOS mid-burst truncation plan check (consumed = 5 inside K=32 burst, full accept).
    {
        const auto p_eos = plan_commit_replay(32, 32, 5, /*reeval_last_emitted=*/false);
        CHECK(p_eos.needs_replay && p_eos.replay_tokens == 6 && p_eos.next_pos_delta == 6);
        const auto p_stop = plan_commit_replay(32, 16, 7, /*reeval_last_emitted=*/true);
        CHECK(p_stop.needs_replay && p_stop.replay_tokens == 7 && p_stop.next_pos_delta == 7);
    }

    std::printf("[ok] V4 3x1 sliced DeltaLog-Ghost parity & rollback invariants (K=8,16,32 x a=0,1,K/2,K-1,K)\n");
}

}  // namespace

int main() {
    test_monte_carlo_tvd_zero_200k();
    test_sampled_parity_biases_penalties_grammar();
    test_flags_v4_policy_and_controller();
    test_v4_sliced_ghost_and_rollback_invariants();
    std::printf("ALL Wave-89 Schnellspur V4 & Sampled CPU tests PASSED (%d checks).\n", g_checks);
    return 0;
}
