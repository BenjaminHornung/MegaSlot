#include "nemochonk_schnellspur.hpp"
#include "nemochonk_w153_e_block_verify_tool_copy_follow.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace hf::nemochonk::w153e;

int g_tests_passed = 0;

void pass(const char* name) {
    ++g_tests_passed;
    std::printf("[PASS] %s\n", name);
}

bool near(double a, double b, double tol = 1e-12) {
    return std::fabs(a - b) <= tol;
}

int sample_from_row(const double* row, int V, double u) {
    double acc = 0.0;
    for (int v = 0; v < V; ++v) {
        acc += row[v];
        if (u < acc) return v;
    }
    return V - 1;
}

void test_settings_registry_defaults() {
    const char* flags[] = {
        "NEFON_B4_BLOCK_VERIFY_2403",
        "NEFON_B4_TOOL_TEXT_UNESCAPE_COPY",
        "NEFON_B4_MTP_COPY_FOLLOW",
        "NEFON_SCHNELLSPUR_V2_WIDE_256",
    };
    for (const char* name : flags) {
        const auto* spec = hf::settings::find_spec(name);
        assert(spec != nullptr);
        assert(spec->type == hf::settings::Type::Bool);
        assert(std::string(spec->default_value) == "0");
    }
    // Check default env helpers return false when unset.
    assert(!parse_env_bool_default_false(nullptr));
    assert(!parse_env_bool_default_false(""));
    assert(!parse_env_bool_default_false("0"));
    assert(parse_env_bool_default_false("1"));
    pass("settings_registry_defaults_all_0");
}

void test_sun_block_point_mass_algebraic_identity() {
    uint64_t rng = 0x123456789abcdef0ULL;
    for (int k = 1; k <= 8; ++k) {
        constexpr int V = 6;
        std::vector<double> p_rows(static_cast<size_t>((k + 1) * V), 0.0);
        std::vector<double> q_rows(static_cast<size_t>(k * V), 0.0);
        std::vector<int32_t> draft(static_cast<size_t>(k), 0);

        for (int i = 0; i <= k; ++i) {
            double s = 0.0;
            for (int v = 0; v < V; ++v) {
                const double w = 0.05 + uniform01_splitmix64(rng);
                p_rows[static_cast<size_t>(i * V + v)] = w;
                s += w;
            }
            for (int v = 0; v < V; ++v) p_rows[static_cast<size_t>(i * V + v)] /= s;
        }
        for (int i = 0; i < k; ++i) {
            const int32_t d = static_cast<int32_t>(splitmix64_next(rng) % V);
            draft[static_cast<size_t>(i)] = d;
            q_rows[static_cast<size_t>(i * V + d)] = 1.0;  // point mass delta_{d_i}
        }

        std::vector<double> u_stop(static_cast<size_t>(k), 0.0);
        for (int i = 0; i < k; ++i) u_stop[static_cast<size_t>(i)] = uniform01_splitmix64(rng);
        const double u_corr = uniform01_splitmix64(rng);

        BlockVerifyTrace tr_dense{}, tr_pm{};
        uint64_t r1 = 42, r2 = 42;
        const auto res_dense = SunBlockVerifier::verify_block_dense(
            p_rows.data(), q_rows.data(), V, draft.data(), k, r1, -1,
            u_stop.data(), &u_corr, &tr_dense);
        const auto res_pm = SunBlockVerifier::verify_block_point_mass_dense(
            p_rows.data(), V, draft.data(), k, r2, -1,
            u_stop.data(), &u_corr, &tr_pm);

        assert(res_dense.kept == res_pm.kept);
        assert(res_dense.next_token == res_pm.next_token);
        assert(res_dense.full_match == res_pm.full_match);
        assert(res_pm.used_point_mass_fast);
        assert(near(res_dense.final_reach, res_pm.final_reach));
        for (int i = 0; i < k; ++i) {
            const size_t si = static_cast<size_t>(i);
            assert(near(tr_pm.cummax_pos[si], 0.0));
            assert(near(tr_dense.cummax_pos[si], 0.0));
            assert(near(tr_dense.reach[si], tr_pm.reach[si]));
            assert(near(tr_dense.before[si], tr_pm.before[si]));
            assert(near(tr_dense.mass[si], tr_pm.mass[si]));
            assert(near(tr_dense.ends[si], tr_pm.ends[si]));
            assert(near(tr_dense.total[si], tr_pm.total[si]));
            assert(tr_dense.stops[si] == tr_pm.stops[si]);
        }
    }
    pass("sun_block_point_mass_algebraic_identity");
}

void test_sun_block_guards_and_limit() {
    constexpr int V = 3;
    constexpr int K = 3;
    const double p_rows[(K + 1) * V] = {
        0.5, 0.3, 0.2,
        0.2, 0.7, 0.1,
        0.4, 0.4, 0.2,
        0.1, 0.2, 0.7,
    };
    const double q_bad[K * V] = {
        0.5, 0.5, 0.0,
        0.0, 0.5, 0.5,  // q_at(draft[1]=0) == 0 -> must tighten limit to 1!
        0.3, 0.3, 0.4,
    };
    const int32_t draft[K] = {0, 0, 1};
    uint64_t rng = 99;
    const auto r_guard = SunBlockVerifier::verify_block_dense(p_rows, q_bad, V, draft, K, rng);
    assert(r_guard.guarded_q_zero);
    assert(r_guard.effective_limit == 1);
    assert(r_guard.kept <= 1);

    // Zero p_at at slot 0 forces reach == 0 and kept == 0.
    const double p_zero[(K + 1) * V] = {
        0.0, 0.6, 0.4,
        0.5, 0.5, 0.0,
        0.3, 0.3, 0.4,
        0.1, 0.1, 0.8,
    };
    const double q_ok[K * V] = {
        0.5, 0.3, 0.2,
        0.4, 0.4, 0.2,
        0.3, 0.3, 0.4,
    };
    BlockVerifyTrace tr_z{};
    const auto r_z = SunBlockVerifier::verify_block_dense(p_zero, q_ok, V, draft, K, rng, -1, nullptr, nullptr, &tr_z);
    assert(r_z.kept == 0);
    assert(r_z.next_token != 0);
    assert(tr_z.reach[0] == 0.0 && tr_z.reach[1] == 0.0 && tr_z.reach[2] == 0.0);

    // Explicit limit = 0 samples directly from p[0].
    const double u0 = 0.75;
    const auto r_lim0 = SunBlockVerifier::verify_block_dense(p_rows, q_ok, V, draft, K, rng, 0, nullptr, &u0);
    assert(r_lim0.kept == 0 && r_lim0.effective_limit == 0 && r_lim0.hit_limit);
    assert(r_lim0.next_token == 1);  // CDF: [0.5, 0.8, 1.0]

    // Explicit limit = 2 caps kept <= 2.
    const auto r_lim2 = SunBlockVerifier::verify_block_dense(p_rows, q_ok, V, draft, K, rng, 2);
    assert(r_lim2.effective_limit == 2 && r_lim2.kept <= 2);

    pass("sun_block_guards_and_limit");
}

void test_sun_block_mc_tvd_general_and_point_mass() {
    constexpr int K = 3;
    constexpr int V = 2;
    constexpr int kOutcomes = 1 << K;  // 8 joint sequences
    constexpr int kDraws = 200000;

    // Non-trivial oscillating p/q chain (non-flat margins).
    const double p_rows[(K + 1) * V] = {
        0.28, 0.72,  // p0
        0.72, 0.28,  // p1
        0.32, 0.68,  // p2
        0.50, 0.50,  // p3 (bonus unused for length-3 joint check)
    };
    const double q_rows[K * V] = {
        0.40, 0.60,  // p0(0)/q0(0) = 0.70
        0.40, 0.60,  // p1(0)/q1(0) = 1.80
        0.40, 0.60,  // p2(0)/q2(0) = 0.80
    };

    std::array<double, kOutcomes> exact_p{};
    for (int mask = 0; mask < kOutcomes; ++mask) {
        double pr = 1.0;
        for (int i = 0; i < K; ++i) {
            const int tok = (mask >> i) & 1;
            pr *= p_rows[i * V + tok];
        }
        exact_p[static_cast<size_t>(mask)] = pr;
    }

    // (a) General q distribution over 200,000 draws.
    std::array<uint64_t, kOutcomes> counts_gen{};
    uint64_t rng = 0xCAFEBABE12345678ULL;
    for (int draw = 0; draw < kDraws; ++draw) {
        int32_t d[K] = {};
        for (int i = 0; i < K; ++i) {
            d[i] = sample_from_row(&q_rows[i * V], V, uniform01_splitmix64(rng));
        }
        const auto res = SunBlockVerifier::verify_block_dense(p_rows, q_rows, V, d, K, rng);
        int seq[K] = {};
        for (int i = 0; i < res.kept; ++i) seq[i] = d[i];
        if (res.kept < K) {
            seq[res.kept] = res.next_token;
            for (int i = res.kept + 1; i < K; ++i) {
                seq[i] = sample_from_row(&p_rows[i * V], V, uniform01_splitmix64(rng));
            }
        }
        int mask = 0;
        for (int i = 0; i < K; ++i) mask |= (seq[i] << i);
        ++counts_gen[static_cast<size_t>(mask)];
    }
    double tvd_gen = 0.0;
    for (int mask = 0; mask < kOutcomes; ++mask) {
        const double emp = static_cast<double>(counts_gen[static_cast<size_t>(mask)]) / static_cast<double>(kDraws);
        tvd_gen += std::fabs(emp - exact_p[static_cast<size_t>(mask)]);
    }
    tvd_gen *= 0.5;
    std::printf("  [SIM] SunBlockVerifier general-q 200k MC TVD = %.6f\n", tvd_gen);
    assert(tvd_gen < 0.01);

    // (b) Point-mass copy q = delta_d over 200,000 draws.
    const int32_t copy_d[K] = {0, 1, 0};
    std::array<uint64_t, kOutcomes> counts_pm{};
    rng = 0xDEADBEEF87654321ULL;
    for (int draw = 0; draw < kDraws; ++draw) {
        const auto res = SunBlockVerifier::verify_block_point_mass_dense(p_rows, V, copy_d, K, rng);
        int seq[K] = {};
        for (int i = 0; i < res.kept; ++i) seq[i] = copy_d[i];
        if (res.kept < K) {
            seq[res.kept] = res.next_token;
            for (int i = res.kept + 1; i < K; ++i) {
                seq[i] = sample_from_row(&p_rows[i * V], V, uniform01_splitmix64(rng));
            }
        }
        int mask = 0;
        for (int i = 0; i < K; ++i) mask |= (seq[i] << i);
        ++counts_pm[static_cast<size_t>(mask)];
    }
    double tvd_pm = 0.0;
    for (int mask = 0; mask < kOutcomes; ++mask) {
        const double emp = static_cast<double>(counts_pm[static_cast<size_t>(mask)]) / static_cast<double>(kDraws);
        tvd_pm += std::fabs(emp - exact_p[static_cast<size_t>(mask)]);
    }
    tvd_pm *= 0.5;
    std::printf("  [SIM] SunBlockVerifier point-mass 200k MC TVD = %.6f\n", tvd_pm);
    assert(tvd_pm < 0.01);

    pass("sun_block_mc_tvd_general_and_point_mass");
}

void test_sun_block_beats_token_by_token_on_oscillating_ratios() {
    // Oscillating p/q = [0.7, 1.8, 0.8, 1.6] on draft token 0.
    constexpr int K = 4;
    constexpr int V = 2;
    constexpr int kDraws = 200000;
    const double q_rows[K * V] = {
        0.50, 0.50,
        0.50, 0.50,
        0.50, 0.50,
        0.50, 0.50,
    };
    const double p_rows[(K + 1) * V] = {
        0.35, 0.65,  // 0.35/0.50 = 0.70
        0.90, 0.10,  // 0.90/0.50 = 1.80
        0.40, 0.60,  // 0.40/0.50 = 0.80
        0.80, 0.20,  // 0.80/0.50 = 1.60
        0.50, 0.50,
    };
    const int32_t d[K] = {0, 0, 0, 0};

    uint64_t rng_b = 0x1111222233334444ULL;
    uint64_t rng_t = 0x5555666677778888ULL;
    uint64_t sum_block = 0;
    uint64_t sum_token = 0;
    for (int draw = 0; draw < kDraws; ++draw) {
        // Block verify on the oscillating chain [0.7, 1.8, 0.8, 1.6]
        const auto res = SunBlockVerifier::verify_block_dense(p_rows, q_rows, V, d, K, rng_b);
        sum_block += static_cast<uint64_t>(res.kept);

        // Token-by-token Leviathan/Chen rejection on the exact same chain
        int tok_kept = 0;
        for (int i = 0; i < K; ++i) {
            const double alpha = std::min(1.0, p_rows[i * V + d[i]] / q_rows[i * V + d[i]]);
            if (uniform01_splitmix64(rng_t) < alpha) {
                ++tok_kept;
            } else {
                break;
            }
        }
        sum_token += static_cast<uint64_t>(tok_kept);
    }
    const double mean_block = static_cast<double>(sum_block) / static_cast<double>(kDraws);
    const double mean_token = static_cast<double>(sum_token) / static_cast<double>(kDraws);
    std::printf("  [SIM] Oscillating [0.7,1.8,0.8,1.6]: E[kept]_block=%.4f vs E[kept]_token=%.4f\n",
                mean_block, mean_token);
    assert(mean_block > mean_token + 0.15);
    pass("sun_block_beats_token_by_token_oscillating");
}

void test_schnellspur_block_verify_integration() {
    using namespace hf::nemochonk::schnellspur;
    constexpr int K = 2;
    constexpr int V = 3;
    constexpr int kDraws = 100000;
    const float logits[(K + 1) * V] = {
        0.5f, 1.1f, -0.3f,
        1.0f, 0.2f, 0.4f,
        0.0f, 0.8f, 0.1f,
    };
    const int64_t draft[K] = {1, 0};

    auto softmax_row = [](const float* l, int v, std::vector<double>& p) {
        p.assign(static_cast<size_t>(v), 0.0);
        double m = l[0];
        for (int i = 1; i < v; ++i) m = std::max(m, static_cast<double>(l[i]));
        double s = 0.0;
        for (int i = 0; i < v; ++i) { p[static_cast<size_t>(i)] = std::exp(static_cast<double>(l[i]) - m); s += p[static_cast<size_t>(i)]; }
        for (int i = 0; i < v; ++i) p[static_cast<size_t>(i)] /= s;
    };
    std::vector<double> p0, p1;
    softmax_row(logits, V, p0);
    softmax_row(logits + V, V, p1);

    SampledBurstParams sp{};
    sp.temperature = 1.0f;
    sp.use_block_verify_2403 = true;

    const uint64_t calls_before = telemetry().block_verify_calls.load();
    uint64_t rng = 0xabcdef0123456789ULL;
    PointMassScratch scratch;
    std::array<uint64_t, V * V> counts{};
    for (int i = 0; i < kDraws; ++i) {
        const auto out = verify_burst_block_2403_sampled(logits, V, draft, K, sp, rng, &scratch);
        int x0 = 0, x1 = 0;
        if (out.accepted_len == 0) {
            x0 = out.bonus_token;
            x1 = sample_from_row(p1.data(), V, hf::nemochonk::w153e::uniform01_splitmix64(rng));
        } else if (out.accepted_len == 1) {
            x0 = static_cast<int>(draft[0]);
            x1 = out.bonus_token;
        } else {
            x0 = static_cast<int>(draft[0]);
            x1 = static_cast<int>(draft[1]);
        }
        ++counts[static_cast<size_t>(x0 * V + x1)];
    }
    double tvd = 0.0;
    for (int a = 0; a < V; ++a) {
        for (int b = 0; b < V; ++b) {
            const double exact = p0[static_cast<size_t>(a)] * p1[static_cast<size_t>(b)];
            const double emp = static_cast<double>(counts[static_cast<size_t>(a * V + b)]) / static_cast<double>(kDraws);
            tvd += std::fabs(emp - exact);
        }
    }
    tvd *= 0.5;
    std::printf("  [SIM] Schnellspur use_block_verify_2403 100k MC TVD = %.6f\n", tvd);
    assert(tvd < 0.01);
    assert(telemetry().block_verify_calls.load() == calls_before + kDraws);
    pass("schnellspur_block_verify_integration");
}

void test_lazy_tool_text_normalizer_and_scheduler() {
    std::string out;
    // JSON escapes + UTF-8 \uXXXX
    assert(normalize_tool_text(R"(a\"b\\c\/d\be\ff\ng\rh\ti\u0041\u00e9\u4e2d)", out));
    assert(out == std::string("a\"b\\c/d\be\ff\ng\rh\tiA\xC3\xA9\xE4\xB8\xAD"));

    // Preserve UTF-16 surrogates verbatim and invalid \uXXXX verbatim.
    assert(!normalize_tool_text(R"(\uD83D\uDE00\u123g\)", out));
    assert(out == R"(\uD83D\uDE00\u123g\)");

    // Strip tool line-number prefixes after JSON unescape.
    assert(normalize_tool_text(R"(  42: int x = 1;\n123|int y = 2;\n 7 | return x + y;\n12\t// end)", out));
    assert(out == "int x = 1;\nint y = 2;\nreturn x + y;\n// end");

    // Must NOT strip normal code numbers without exact tool delimiter.
    const char* unchanged_cases[] = {
        "int x = 123 + 456;\n",
        "2026-01-02\n",
        "42:no_space\n",
        "foo 42: bar\n",
        "plain code without escapes\n",
    };
    for (const char* s : unchanged_cases) {
        const bool ch = normalize_tool_text(s, out);
        assert(!ch);
        assert(out == s);
    }

    // LazyToolBlockScheduler: 8192-tok blocks, bitset cache, budget=16, 0-re-encode on unchanged.
    static_assert(LazyToolBlockScheduler::kBlockTokens == 8192);
    static_assert(LazyToolBlockScheduler::kMaxBlocks == 256);
    static_assert(LazyToolBlockScheduler::kDefaultMaxBlocksPerReq == 16);

    // Build 18 blocks of tokens: block 17 has tool prefix, block 16 is clean.
    const size_t total_toks = 18u * LazyToolBlockScheduler::kBlockTokens;
    std::vector<int64_t> prompt(total_toks, 1);  // token 1 -> "x"
    prompt[17u * LazyToolBlockScheduler::kBlockTokens] = 2;  // token 2 -> "  42: code\n"

    size_t encode_calls = 0;
    size_t publish_calls = 0;
    auto decode_fn = [](int64_t tid) -> std::string {
        return (tid == 2) ? std::string("  42: code\n") : std::string("a");
    };
    auto encode_fn = [&](const std::string& txt) -> std::vector<int64_t> {
        ++encode_calls;
        return std::vector<int64_t>(txt.size(), 9);
    };
    auto publish_fn = [&](int slot, const std::vector<int64_t>& toks) {
        assert(slot == 3);
        assert(!toks.empty());
        ++publish_calls;
    };

    LazyToolBlockScheduler sched;
    assert(sched.normalize_and_publish_block(3, prompt, 17, decode_fn, encode_fn, publish_fn));
    assert(encode_calls == 1 && publish_calls == 1);
    // Repeat block 17 -> cached skip!
    assert(!sched.normalize_and_publish_block(3, prompt, 17, decode_fn, encode_fn, publish_fn));
    assert(sched.stats().blocks_skipped_cached == 1);
    // Unchanged block 16 -> zero re-tokenization!
    assert(!sched.normalize_and_publish_block(3, prompt, 16, decode_fn, encode_fn, publish_fn));
    assert(encode_calls == 1 && publish_calls == 1);
    assert(sched.stats().blocks_unchanged == 1);
    // Exhaust budget (remaining 14 blocks of 16).
    for (size_t b = 2; b < 16; ++b) {
        (void)sched.normalize_and_publish_block(3, prompt, b, decode_fn, encode_fn, publish_fn);
    }
    assert(sched.blocks_processed() == 16);
    assert(!sched.normalize_and_publish_block(3, prompt, 0, decode_fn, encode_fn, publish_fn));
    assert(sched.stats().blocks_skipped_budget == 1);

    pass("lazy_tool_text_normalizer_and_scheduler");
}

void test_mtp_copy_follow_chainer() {
    assert(MtpCopyFollowChainer::max_follow_for_anchor(3) == 0);
    assert(MtpCopyFollowChainer::max_follow_for_anchor(4) == 3);
    assert(MtpCopyFollowChainer::max_follow_for_anchor(7) == 3);
    assert(MtpCopyFollowChainer::max_follow_for_anchor(8) == 5);
    assert(MtpCopyFollowChainer::max_follow_for_anchor(15) == 5);
    assert(MtpCopyFollowChainer::max_follow_for_anchor(16) == 10);

    // Build history containing an 18-token pattern followed by 12 tokens (including barrier at +7).
    std::vector<int64_t> hist;
    for (int i = 0; i < 18; ++i) hist.push_back(100 + i);
    for (int i = 0; i < 7; ++i) hist.push_back(500 + i);
    hist.push_back(35);  // [/THINK] barrier
    hist.push_back(999);
    // Append a live tail that shares the first 16 tokens [100..115].
    for (int i = 0; i < 16; ++i) hist.push_back(100 + i);

    const int32_t mtp[2] = {116, 117};
    int32_t out[12] = {};
    auto is_barrier = [](int64_t t) { return t == 2 || t == 34 || t == 35; };

    // k0 = 2, k_max = 12 (rem = 10, anchor = 18 -> cap 10), stops at barrier 35 after 7 tokens!
    const auto r1 = MtpCopyFollowChainer::chain_follow(
        hist.data(), hist.size(), mtp, 2, 12, is_barrier, out);
    assert(r1.anchor_len == 18);
    assert(r1.follow_k == 7);
    assert(r1.total_k == 9);
    assert(out[0] == 116 && out[1] == 117);
    for (int i = 0; i < 7; ++i) assert(out[2 + i] == 500 + i);

    // Clamped to rem = 2 (k_max = 4).
    const auto r2 = MtpCopyFollowChainer::chain_follow(
        hist.data(), hist.size(), mtp, 2, 4, is_barrier, out);
    assert(r2.follow_k == 2 && r2.total_k == 4);

    // Short 4-token anchor tier -> at most 3 follow tokens.
    const std::vector<int64_t> h4 = {10, 11, 12, 13, 20, 21, 22, 23, 24, 99, 10, 11};
    const int32_t mtp4[2] = {12, 13};
    const auto r3 = MtpCopyFollowChainer::chain_follow(
        h4.data(), h4.size(), mtp4, 2, 12, is_barrier, out);
    assert(r3.anchor_len == 4 && r3.follow_k == 3 && r3.total_k == 5);
    assert(out[2] == 20 && out[3] == 21 && out[4] == 22);

    // RCU fallback when history misses (< 4).
    const std::vector<int64_t> h_miss = {1, 2, 3};
    const int32_t mtp_m[1] = {77};
    auto rcu_cb = [](int32_t* buf, int kc, int km) -> int {
        int n = kc;
        if (n < km) buf[n++] = 88;
        if (n < km) buf[n++] = 35;  // barrier!
        if (n < km) buf[n++] = 99;
        return n;
    };
    const auto r4 = MtpCopyFollowChainer::chain_follow(
        h_miss.data(), h_miss.size(), mtp_m, 1, 6, is_barrier, out, rcu_cb);
    assert(r4.used_rcu && r4.follow_k == 1 && r4.total_k == 2 && out[1] == 88);

    pass("mtp_copy_follow_chainer");
}

void test_schnellspur_v2_wide_copy_controller() {
    SchnellspurV2WideCopyController ctrl(false);
    WideCopyInput in{};
    in.batch_size = 1;
    in.is_sampled = true;
    in.match_len = 96;
    in.available_draft_len = 300;
    in.headroom = 300;
    in.free_vram_mib = 1024.0;
    in.required_gdp_snapshot_mib = SchnellspurV2WideCopyController::estimate_gdp32_snapshot_mib(3u * 1024u * 1024u);
    in.safety_floor_mib = 256.0;
    in.no_macro_loop_r2 = true;
    in.no_grammar_conflict = true;
    in.expected_token_survival = 0.99;
    in.decode_step_ms = 2.9;
    in.prefill_tok_s = 3200.0;
    in.snapshot_ms = 0.8;

    assert(near(in.required_gdp_snapshot_mib, 96.0));
    assert(ctrl.evaluate(in).reject == WideCopyReject::Disabled);

    ctrl.set_enabled(true);
    // Strict fail-closed gates:
    auto bad = in; bad.batch_size = 2;
    assert(ctrl.evaluate(bad).reject == WideCopyReject::NotSoloBatch);
    bad = in; bad.is_sampled = false;
    assert(ctrl.evaluate(bad).reject == WideCopyReject::NotSampled);
    bad = in; bad.free_vram_mib = 200.0;
    assert(ctrl.evaluate(bad).reject == WideCopyReject::InsufficientVram);
    bad = in; bad.no_macro_loop_r2 = false;
    assert(ctrl.evaluate(bad).reject == WideCopyReject::MacroLoopR2Active);
    bad = in; bad.no_grammar_conflict = false;
    assert(ctrl.evaluate(bad).reject == WideCopyReject::GrammarConflict);
    // Needs >= 2 consecutive whole accepts first.
    assert(ctrl.evaluate(in).reject == WideCopyReject::InsufficientConsecAccepts);

    // Step through 5-state FSM twice with whole accepts to unlock K=127.
    assert(ctrl.state() == WideCopyState::Idle);
    assert(ctrl.begin_wide_burst(31));
    assert(ctrl.state() == WideCopyState::SnapshotGdp);
    assert(!ctrl.mark_prefill_verify_done());  // out-of-order rejected
    assert(ctrl.mark_snapshot_done());
    assert(ctrl.state() == WideCopyState::PrefillVerify);
    assert(ctrl.mark_prefill_verify_done());
    assert(ctrl.state() == WideCopyState::BlockVerify);
    const auto a1 = ctrl.record_block_verify_outcome(31, 31);
    assert(a1.full_match && !a1.needs_restore && ctrl.state() == WideCopyState::Idle);

    assert(ctrl.begin_wide_burst(63));
    assert(ctrl.mark_snapshot_done());
    assert(ctrl.mark_prefill_verify_done());
    const auto a2 = ctrl.record_block_verify_outcome(63, 63);
    assert(a2.full_match && ctrl.consecutive_whole_accepts() == 2);

    // Break-even rejection when expected survival is too low.
    auto low_q = in; low_q.expected_token_survival = 0.50;
    assert(ctrl.evaluate(low_q).reject == WideCopyReject::BelowBreakEven);

    // K=127 unlocked!
    auto d127 = ctrl.evaluate(in);
    assert(d127.allow_wide && d127.chosen_k == 127 && d127.expected_net_speedup > 1.0);

    // One more whole accept unlocks K=255!
    assert(ctrl.begin_wide_burst(127));
    assert(ctrl.mark_snapshot_done());
    assert(ctrl.mark_prefill_verify_done());
    (void)ctrl.record_block_verify_outcome(127, 127);
    auto d255 = ctrl.evaluate(in);
    assert(d255.allow_wide && d255.chosen_k == 255 && d255.expected_net_speedup > 1.0);

    // Single early miss backs off to K <= 63 and triggers restore+reprefill!
    assert(ctrl.begin_wide_burst(255));
    assert(ctrl.mark_snapshot_done());
    assert(ctrl.mark_prefill_verify_done());
    const auto miss = ctrl.record_block_verify_outcome(255, 19);
    assert(!miss.full_match && miss.needs_restore && miss.needs_reprefill);
    assert(miss.reprefill_tokens == 20);
    assert(miss.new_ladder_cap <= 63);
    assert(ctrl.consecutive_whole_accepts() == 0);
    assert(ctrl.state() == WideCopyState::Idle);

    // Controller hook on SchnellspurController defaults OFF.
    hf::nemochonk::schnellspur::SchnellspurController ss_ctrl{};
    assert(!ss_ctrl.wide_copy_ctrl().enabled());

    pass("schnellspur_v2_wide_copy_controller");
}

}  // namespace

int main() {
    test_settings_registry_defaults();
    test_sun_block_point_mass_algebraic_identity();
    test_sun_block_guards_and_limit();
    test_sun_block_mc_tvd_general_and_point_mass();
    test_sun_block_beats_token_by_token_on_oscillating_ratios();
    test_schnellspur_block_verify_integration();
    test_lazy_tool_text_normalizer_and_scheduler();
    test_mtp_copy_follow_chainer();
    test_schnellspur_v2_wide_copy_controller();
    std::printf("\nALL %d W153-E CPU TESTS PASSED.\n", g_tests_passed);
    return 0;
}
