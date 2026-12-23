// Standalone CPU unit & stress test for Block-5:
//   - Component 5A: Homothetic + Layer-Allocated k
//   - Component 5B: External-Carbon-Amended RELAY Multi-Hop Evidence Replay
// Zero GPU dependency.

#include "nemochonk_relay_k_alloc.hpp"

#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

using namespace hf::nemochonk;

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

bool near(float a, float b, float tol = 1e-4f) {
    return std::fabs(a - b) <= tol * std::max(1.0f, std::max(std::fabs(a), std::fabs(b)));
}

void set_raw_env(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val);
#else
    setenv(name, val, 1);
#endif
}

void unset_raw_env(const char* name) {
#if defined(_WIN32)
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

void test_env_flags() {
    // Pure parser checks
    CHECK(parse_block5_bool_flag(nullptr, false) == false);
    CHECK(parse_block5_bool_flag(nullptr, true) == true);
    CHECK(parse_block5_bool_flag("", false) == false);
    CHECK(parse_block5_bool_flag("   \t\n", false) == false);
    CHECK(parse_block5_bool_flag("0", true) == false);
    CHECK(parse_block5_bool_flag("false", true) == false);
    CHECK(parse_block5_bool_flag("FALSE", true) == false);
    CHECK(parse_block5_bool_flag("no", true) == false);
    CHECK(parse_block5_bool_flag("off", true) == false);
    CHECK(parse_block5_bool_flag("00", true) == false);
    CHECK(parse_block5_bool_flag("1", false) == true);
    CHECK(parse_block5_bool_flag(" 1 ", false) == true);
    CHECK(parse_block5_bool_flag("true", false) == true);
    CHECK(parse_block5_bool_flag("TrUe", false) == true);
    CHECK(parse_block5_bool_flag("yes", false) == true);
    CHECK(parse_block5_bool_flag("on", false) == true);
    CHECK(parse_block5_bool_flag("2", false) == true);
    CHECK(parse_block5_bool_flag("garbage", false) == false);
    CHECK(parse_block5_bool_flag("garbage", true) == true);

    // Defaults must be 0 (opt-in)
    hf::env::unset("NEFON_DSA_HOMOTHETIC_K");
    hf::env::unset("NEFON_DSA_LAYER_ALLOC_K");
    hf::env::unset("NEFON_DSA_RELAY");
    CHECK(!homothetic_k_env_enabled_uncached());
    CHECK(!layer_alloc_k_env_enabled_uncached());
    CHECK(!relay_env_enabled_uncached());
    CHECK(!homothetic_k_env_enabled());
    CHECK(!layer_alloc_k_env_enabled());
    CHECK(!relay_env_enabled());

    // MEGASLOT_* precedence over NEFON_*
    auto check_precedence = [](const char* legacy, const char* primary, bool (*fn)()) {
        unset_raw_env(primary);
        unset_raw_env(legacy);
        CHECK(!fn());

        set_raw_env(legacy, "1");
        CHECK(fn()); // legacy fallback works

        set_raw_env(primary, "0");
        CHECK(!fn()); // MEGASLOT=0 overrides NEFON=1

        set_raw_env(legacy, "0");
        set_raw_env(primary, "1");
        CHECK(fn()); // MEGASLOT=1 overrides NEFON=0

        unset_raw_env(primary);
        unset_raw_env(legacy);
    };

    check_precedence("NEFON_DSA_HOMOTHETIC_K",  "MEGASLOT_DSA_HOMOTHETIC_K",  homothetic_k_env_enabled_uncached);
    check_precedence("NEFON_DSA_LAYER_ALLOC_K", "MEGASLOT_DSA_LAYER_ALLOC_K", layer_alloc_k_env_enabled_uncached);
    check_precedence("NEFON_DSA_RELAY",         "MEGASLOT_DSA_RELAY",         relay_env_enabled_uncached);
}

void test_homothetic_k() {
    // Exact anchors
    CHECK(compute_homothetic_base_k(kRelayAnchorCtx256K, true, true) == 2048);
    CHECK(compute_homothetic_base_k(524288ULL,           true, true) == 2880);
    CHECK(compute_homothetic_base_k(kRelayAnchorCtx1M,   true, true) == 4096);
    CHECK(compute_homothetic_base_k(2097152ULL,          true, true) == 5824);
    CHECK(compute_homothetic_base_k(kRelayAnchorCtx4M,   true, true) == 8192);
    CHECK(compute_homothetic_base_k(16777216ULL,         true, true) == 8192);
    CHECK(compute_homothetic_base_k(std::numeric_limits<size_t>::max(), true, true) == 8192);

    // Zero extra document prefill cost!
    CHECK(compute_homothetic_base_k(kRelayAnchorCtx256K, false, true) == 2048);
    CHECK(compute_homothetic_base_k(kRelayAnchorCtx1M,   false, true) == 2048);
    CHECK(compute_homothetic_base_k(kRelayAnchorCtx4M,   false, true) == 2048);
    CHECK(compute_homothetic_base_k(16777216ULL,         false, true) == 2048);

    // Opt-in gate off preserves baseline 2048
    CHECK(compute_homothetic_base_k(kRelayAnchorCtx1M, true, false) == 2048);
    CHECK(compute_homothetic_base_k(kRelayAnchorCtx4M, true, false) == 2048);

    // Clamping <= L for tiny contexts
    CHECK(compute_homothetic_base_k(0ULL,    true, true) == 0);
    CHECK(compute_homothetic_base_k(1ULL,    true, true) == 1);
    CHECK(compute_homothetic_base_k(37ULL,   true, true) == 37);
    CHECK(compute_homothetic_base_k(1000ULL, true, true) == 1000);
    CHECK(compute_homothetic_base_k(2048ULL, true, true) == 2048);
    CHECK(compute_homothetic_base_k(1000ULL, false, true) == 1000);

    // Dense monotonicity sweep across [0, 8M]
    int prev_k = 0;
    for (size_t i = 0; i <= 20000; ++i) {
        const size_t L = i * 400ULL;
        const int k = compute_homothetic_base_k(L, true, true);
        CHECK(k >= prev_k);
        CHECK(static_cast<size_t>(k) <= L);
        if (L >= 2048ULL) {
            CHECK(k >= 2048 && k <= 8192);
            CHECK((k % 64) == 0);
        }
        prev_k = k;
    }

    // RDNA3 32 KiB LDS sweet spot & K4V2 read bandwidth identities
    CHECK(dsa_lds_bytes(4096, DsaLdsLayout::ValIdxPairs) == 32768ULL);
    CHECK(recommended_lds_layout(4096) == DsaLdsLayout::ValIdxPairs);
    CHECK(recommended_lds_layout(4160) == DsaLdsLayout::IndexOnly);
    CHECK(dsa_lds_bytes(8192, DsaLdsLayout::IndexOnly) == 32768ULL);
    CHECK(lds_fits_rdna3_sweet_spot(4096, DsaLdsLayout::ValIdxPairs));
    CHECK(!lds_fits_rdna3_sweet_spot(8192, DsaLdsLayout::ValIdxPairs));
    CHECK(lds_fits_rdna3_sweet_spot(8192, DsaLdsLayout::IndexOnly));

    const auto p256 = plan_dsa_k(kRelayAnchorCtx256K, true, nullptr, true, false);
    const auto p1m  = plan_dsa_k(kRelayAnchorCtx1M,   true, nullptr, true, false);
    const auto p4m  = plan_dsa_k(kRelayAnchorCtx4M,   true, nullptr, true, false);
    CHECK(p256.exact_conservation && p256.total_k == 16384ULL && p256.total_kv_read_bytes == 3932160ULL);
    CHECK(p1m.exact_conservation  && p1m.total_k  == 32768ULL && p1m.total_kv_read_bytes  == 7864320ULL);
    CHECK(p4m.exact_conservation  && p4m.total_k  == 65536ULL && p4m.total_kv_read_bytes  == 15728640ULL);
    CHECK(p256.lds_sweet_spot_ok && p256.max_lds_bytes == 16384ULL);
    CHECK(p1m.lds_sweet_spot_ok  && p1m.max_lds_bytes  == 32768ULL);
    CHECK(p4m.lds_sweet_spot_ok  && p4m.max_lds_bytes  == 32768ULL);
}

void test_layer_alloc_stress_10k() {
    // Core v6 cold-start profile check (mid layers get strictly more k than edge layers)
    {
        const auto plan256 = plan_dsa_k(kRelayAnchorCtx256K, true, nullptr, true, true);
        CHECK(plan256.exact_conservation);
        CHECK(plan256.all_aligned_64);
        CHECK(plan256.all_within_bounds);
        CHECK(plan256.lds_sweet_spot_ok);
        CHECK(plan256.total_k == 8ULL * 2048ULL);
        CHECK(plan256.k_per_layer[3] > plan256.k_per_layer[0]);
        CHECK(plan256.k_per_layer[3] > plan256.k_per_layer[7]);

        const auto plan1m = plan_dsa_k(kRelayAnchorCtx1M, true, nullptr, true, true);
        CHECK(plan1m.exact_conservation);
        CHECK(plan1m.all_aligned_64);
        CHECK(plan1m.all_within_bounds);
        CHECK(plan1m.lds_sweet_spot_ok);
        CHECK(plan1m.total_k == 8ULL * 4096ULL);
        CHECK(plan1m.k_per_layer[3] > plan1m.k_per_layer[0]);
        CHECK(plan1m.max_lds_bytes <= kRelayRdna3LdsSweetSpotBytes);

        // Prefill ignores layer alloc and homothetic scaling
        const auto prefill4m = plan_dsa_k(kRelayAnchorCtx4M, false, nullptr, true, true);
        CHECK(!prefill4m.homothetic_active && !prefill4m.layer_alloc_active);
        CHECK(prefill4m.k_base == 2048 && prefill4m.total_k == 16384ULL);
        for (int kl : prefill4m.k_per_layer) CHECK(kl == 2048);
    }

    // Helper tests: concentration -> demand & EMA update
    {
        CHECK(near(demand_score_from_concentration(1.0f), 0.0f));
        CHECK(near(demand_score_from_concentration(0.25f), 0.75f));
        CHECK(near(demand_score_from_concentration(0.0f), 1.0f));
        CHECK(near(demand_score_from_concentration(std::numeric_limits<float>::quiet_NaN()), 0.0f));

        std::array<float, 8> ema{};
        std::array<float, 8> obs = {1, 2, 3, 4, 5, 6, 7, 8};
        update_layer_score_ema(ema, obs, 0.5f);
        for (size_t i = 0; i < 8; ++i) CHECK(near(ema[i], 0.5f * obs[i]));
        obs[0] = std::numeric_limits<float>::quiet_NaN();
        obs[1] = -99.0f;
        update_layer_score_ema(ema, obs, 0.5f);
        CHECK(near(ema[0], 0.25f));
        CHECK(near(ema[1], 0.50f));
    }

    // 10,000 randomized stress trials across all regimes & pathological weights
    std::mt19937_64 rng(0xB5A110C5EED1234ULL);
    std::uniform_int_distribution<int> regime_dist(0, 5);
    std::uniform_int_distribution<int> ctx_mode_dist(0, 6);
    std::uniform_int_distribution<int> kbase_u_dist(8, 128);
    std::uniform_int_distribution<int> kbase_any_dist(0, 8192);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_real_distribution<double> log_exp(-16.0, 16.0);

    size_t exact_eq_verified = 0;
    for (int trial = 0; trial < 10000; ++trial) {
        size_t L = 0;
        switch (ctx_mode_dist(rng)) {
            case 0: L = static_cast<size_t>(rng() % 64ULL); break;
            case 1: L = 64ULL + static_cast<size_t>(rng() % 512ULL); break;
            case 2: L = 512ULL + static_cast<size_t>(rng() % 8192ULL); break;
            case 3: L = kRelayAnchorCtx256K; break;
            case 4: L = kRelayAnchorCtx1M; break;
            case 5: L = kRelayAnchorCtx4M; break;
            default: L = 8192ULL + static_cast<size_t>(rng() % 16000000ULL); break;
        }

        const int k_base = (trial % 3 == 0)
            ? kbase_any_dist(rng)
            : kbase_u_dist(rng) * 64;

        std::array<float, 8> w{};
        const int r = regime_dist(rng);
        bool clean_monotone = false;
        if (r == 0) {
            w.fill(0.0f);
            clean_monotone = true;
        } else if (r == 1) {
            w.fill(1.0f);
            clean_monotone = true;
        } else if (r == 2) {
            for (int i = 0; i < 8; ++i) w[i] = static_cast<float>(u01(rng) * u01(rng) * 10.0);
            clean_monotone = true;
        } else if (r == 3) {
            // Sparse: some exact zeros + heavy positive weights
            for (int i = 0; i < 8; ++i) {
                w[i] = (u01(rng) < 0.5) ? 0.0f : static_cast<float>(std::pow(10.0, 2.0 * u01(rng)));
            }
            clean_monotone = true;
        } else if (r == 4) {
            // Extreme dynamic range
            for (int i = 0; i < 8; ++i) {
                w[i] = static_cast<float>(std::pow(10.0, log_exp(rng)));
            }
        } else {
            // Adversarial non-finite & negative values
            for (int i = 0; i < 8; ++i) {
                const int m = static_cast<int>(rng() % 5ULL);
                if (m == 0) w[i] = std::numeric_limits<float>::quiet_NaN();
                else if (m == 1) w[i] = std::numeric_limits<float>::infinity();
                else if (m == 2) w[i] = -std::numeric_limits<float>::infinity();
                else if (m == 3) w[i] = -static_cast<float>(u01(rng) * 100.0);
                else w[i] = static_cast<float>(u01(rng) * 10.0);
            }
        }

        const auto ks = allocate_layer_k_quanta(L, k_base, w, kRelayMinK, kRelayMaxK);
        size_t sum_k = 0;
        for (int i = 0; i < 8; ++i) {
            const int kl = ks[i];
            CHECK(kl >= 0);
            CHECK(static_cast<size_t>(kl) <= L);
            CHECK(kl <= kRelayMaxK);
            if (L >= 64ULL) {
                CHECK((kl % 64) == 0);
            }
            if (L >= 512ULL && k_base >= 512) {
                CHECK(kl >= 512);
            }
            const DsaLdsLayout lay = recommended_lds_layout(kl);
            CHECK(dsa_lds_bytes(kl, lay) <= kRelayRdna3LdsSweetSpotBytes);
            sum_k += static_cast<size_t>(kl);
        }
        CHECK(sum_k <= 8ULL * static_cast<size_t>(k_base));

        const size_t hi_aligned = std::min<size_t>(L, size_t(kRelayMaxK)) / 64ULL * 64ULL;
        if (L >= 512ULL && k_base >= 512 && static_cast<size_t>(k_base) <= hi_aligned && (k_base % 64) == 0) {
            CHECK(sum_k == 8ULL * static_cast<size_t>(k_base));
            ++exact_eq_verified;
        }

        if (clean_monotone) {
            for (int i = 0; i < 8; ++i) {
                for (int j = 0; j < 8; ++j) {
                    if (w[i] > w[j] * 1.0001f + 1e-6f) {
                        CHECK(ks[i] >= ks[j]);
                    }
                }
            }
        }
    }
    CHECK(exact_eq_verified > 1000);
    std::printf("[5A] 10,000 Layer-Alloc stress trials PASSED (exact_eq_cases=%zu)\n", exact_eq_verified);
}

void test_relay_math_and_gates() {
    // Classifier checks
    CHECK(classify_self_sink_token("[BOS]") == RelayTokenKind::StructuralControl);
    CHECK(classify_self_sink_token("[INST]") == RelayTokenKind::StructuralControl);
    CHECK(classify_self_sink_token("[/INST]") == RelayTokenKind::StructuralControl);
    CHECK(classify_self_sink_token("[THINK]") == RelayTokenKind::StructuralControl);
    CHECK(classify_self_sink_token("[/THINK]") == RelayTokenKind::StructuralControl);
    CHECK(classify_self_sink_token("\n") == RelayTokenKind::PunctOrDelim);
    CHECK(classify_self_sink_token(".") == RelayTokenKind::PunctOrDelim);
    CHECK(classify_self_sink_token(",") == RelayTokenKind::PunctOrDelim);
    CHECK(classify_self_sink_token(":") == RelayTokenKind::PunctOrDelim);
    CHECK(classify_self_sink_token(";") == RelayTokenKind::PunctOrDelim);
    CHECK(classify_self_sink_token("PIN4829") == RelayTokenKind::Document);

    // Exact SNR theorems vs mean-64, sum-64, and 1-token spike
    const float M = 1.0f;
    std::array<float, 64> diffuse{};
    diffuse.fill(M / 64.0f);
    float sc_diff = 0, m4_diff = 0, t8_diff = 0;
    score_relay_span_values(diffuse.data(), 64, sc_diff, m4_diff, t8_diff);
    const float sum64_diff = score_span_sum64_baseline(diffuse.data(), 64);

    for (int k : {1, 2, 3, 4}) {
        std::array<float, 64> sharp{};
        for (int t = 0; t < k; ++t) sharp[16 + t] = M / static_cast<float>(k);
        float sc_s = 0, m4_s = 0, t8_s = 0;
        score_relay_span_values(sharp.data(), 64, sc_s, m4_s, t8_s);
        const float sum64_s = score_span_sum64_baseline(sharp.data(), 64);
        CHECK(near(sc_s / sc_diff, 14.4f, 1e-4f));
        CHECK(near(sum64_s / sum64_diff, 1.0f, 1e-4f));
        CHECK(near(sc_s / (sum64_s / 64.0f), 18.0f, 1e-4f));

        // 2.5x heavier diffuse distractor: sum-64 fails 2.5:1, max-4+0.25*Top-8 wins 5.76x!
        std::array<float, 64> distractor{};
        distractor.fill(2.5f * M / 64.0f);
        float sc_d = 0, m4_d = 0, t8_d = 0;
        score_relay_span_values(distractor.data(), 64, sc_d, m4_d, t8_d);
        CHECK(score_span_sum64_baseline(distractor.data(), 64) > 2.49f * sum64_s);
        CHECK(near(sc_s / sc_d, 5.76f, 1e-4f));
    }

    // 1-token spike damping: equal height a
    const float a = 0.2f;
    std::array<float, 64> spike1{};
    spike1[30] = a;
    std::array<float, 64> fact3{};
    fact3[30] = a; fact3[31] = a; fact3[32] = a;
    std::array<float, 64> fact4{};
    fact4[30] = a; fact4[31] = a; fact4[32] = a; fact4[33] = a;
    float s1 = 0, s3 = 0, s4 = 0, d1 = 0, d2 = 0;
    score_relay_span_values(spike1.data(), 64, s1, d1, d2);
    score_relay_span_values(fact3.data(),  64, s3, d1, d2);
    score_relay_span_values(fact4.data(),  64, s4, d1, d2);
    CHECK(near(s4 / s1, 4.0f, 1e-4f));
    CHECK(near(s3 / s1, 3.0f, 1e-4f));

    // Non-sink head weighting exact ratio: s_ret=0.05 vs s_sink=0.95 -> 361x
    {
        RelayConfig cfg{};
        cfg.enabled = true;
        cfg.num_layers = 1;
        cfg.num_heads = 2;
        RelaySessionState st{};
        std::vector<RelayAttnEntry> ents;
        ents.push_back({0, 0, 0, 0.05f, RelayTokenKind::StructuralControl});
        ents.push_back({0, 0, 100, 0.95f, RelayTokenKind::Document});
        ents.push_back({0, 1, 0, 0.95f, RelayTokenKind::StructuralControl});
        ents.push_back({0, 1, 100, 0.05f, RelayTokenKind::Document});
        const auto res = run_relay_hop(ents, 10, 500, 500, cfg, st);
        CHECK(res.executed);
        CHECK(near(res.head_weights[0][0] / res.head_weights[0][1], 361.0f, 1e-3f));
    }

    // Feature gate disabled
    {
        RelayConfig cfg{};
        cfg.enabled = false;
        RelaySessionState st{};
        const auto res = run_relay_hop({}, 0, 1000, 1000, cfg, st);
        CHECK(!res.executed && res.stop_reason == RelayStopReason::DisabledByFlag);
    }

    // All-sink heads & NaN/Inf/negative resilience
    {
        RelayConfig cfg{};
        cfg.enabled = true;
        cfg.num_layers = 2;
        cfg.num_heads = 4;
        RelaySessionState st{};
        std::vector<RelayAttnEntry> ents = {
            {0, 0, 0, 1.0f, RelayTokenKind::StructuralControl},
            {0, 1, 1, std::numeric_limits<float>::quiet_NaN(), RelayTokenKind::Document},
            {0, 2, 2, std::numeric_limits<float>::infinity(), RelayTokenKind::Document},
            {0, 3, 3, -5.0f, RelayTokenKind::Document},
        };
        const auto res = run_relay_hop(ents, 10, 1000, 1000, cfg, st);
        CHECK(!res.executed && res.stop_reason == RelayStopReason::NoPositiveSignal);
    }

    // Hard caps: R <= 8, replay budget <= 512 tokens
    {
        RelayConfig cfg{};
        cfg.enabled = true;
        cfg.num_layers = 1;
        cfg.num_heads = 1;
        cfg.max_spans_per_hop = 32;     // must clamp to 8
        cfg.max_total_spans = 32;       // must clamp to 8
        cfg.max_total_replay_tok = 4096; // must clamp to 512
        RelaySessionState st{};
        std::vector<RelayAttnEntry> ents;
        ents.push_back({0, 0, 0, 0.01f, RelayTokenKind::StructuralControl});
        for (int s = 0; s < 15; ++s) {
            const uint32_t p = static_cast<uint32_t>(1000 + s * 256);
            ents.push_back({0, 0, p,     0.20f, RelayTokenKind::Document});
            ents.push_back({0, 0, p + 1, 0.20f, RelayTokenKind::Document});
            ents.push_back({0, 0, p + 2, 0.20f, RelayTokenKind::Document});
        }
        const auto res = run_relay_hop(ents, 100, 10000, 10000, cfg, st);
        CHECK(res.executed);
        CHECK(res.selected_spans.size() == 8ULL);
        CHECK(res.selected_tokens == 512u);
        // Next hop must stop due to ReplayBudgetExhausted
        const auto res2 = run_relay_hop(ents, 100, 10000, 10000, cfg, st);
        CHECK(!res2.executed && res2.stop_reason == RelayStopReason::ReplayBudgetExhausted);
    }

    // Novelty stopping criterion
    {
        RelayConfig cfg{};
        cfg.enabled = true;
        cfg.num_layers = 1;
        cfg.num_heads = 1;
        cfg.max_spans_per_hop = 1;
        cfg.min_novelty_ratio = 0.15f;
        RelaySessionState st{};
        std::vector<RelayAttnEntry> e1 = {
            {0, 0, 0, 0.01f, RelayTokenKind::StructuralControl},
            {0, 0, 200, 0.25f, RelayTokenKind::Document},
            {0, 0, 201, 0.25f, RelayTokenKind::Document},
            {0, 0, 202, 0.25f, RelayTokenKind::Document},
        };
        const auto r1 = run_relay_hop(e1, 100, 2000, 2000, cfg, st);
        CHECK(r1.executed);
        // Hop 2 only has weak residual signal (< 15% of Hop 1)
        std::vector<RelayAttnEntry> e2 = {
            {0, 0, 0, 0.01f, RelayTokenKind::StructuralControl},
            {0, 0, 800, 0.025f, RelayTokenKind::Document},
            {0, 0, 801, 0.025f, RelayTokenKind::Document},
            {0, 0, 802, 0.025f, RelayTokenKind::Document},
        };
        const auto r2 = run_relay_hop(e2, 100, 2000, 2000, cfg, st);
        CHECK(!r2.executed && r2.stop_reason == RelayStopReason::BelowNoveltyThreshold);
    }
}

void run_3hop_simulation(size_t ctx_len, int expected_k_base, const char* label) {
    const uint32_t doc_start = 128u;
    const uint32_t doc_end   = static_cast<uint32_t>(ctx_len - 1024ULL);
    const uint32_t doc_len   = doc_end - doc_start;

    // 3 buried 3-token bridge needles at ~12%, ~49%, ~87% of document
    const std::array<uint32_t, 3> needle_pos = {
        doc_start + (static_cast<uint32_t>((static_cast<uint64_t>(doc_len) * 12ULL) / 100ULL) & ~31u),
        doc_start + (static_cast<uint32_t>((static_cast<uint64_t>(doc_len) * 49ULL) / 100ULL) & ~31u),
        doc_start + (static_cast<uint32_t>((static_cast<uint64_t>(doc_len) * 87ULL) / 100ULL) & ~31u),
    };
    const uint32_t distractor_pos  = doc_start + (static_cast<uint32_t>((static_cast<uint64_t>(doc_len) * 30ULL) / 100ULL) & ~63u);
    const uint32_t punct_spike_pos = doc_start + (static_cast<uint32_t>((static_cast<uint64_t>(doc_len) * 65ULL) / 100ULL) & ~63u);

    auto build_hop_entries = [&](int hop_idx, const std::vector<RelayInterval>& echoes,
                                 const std::vector<RelayInterval>& bufs,
                                 float& out_naive_sum64_needle,
                                 float& out_naive_sum64_distractor) {
        std::vector<RelayAttnEntry> ents;
        ents.reserve(40000);
        out_naive_sum64_needle = 0.0f;
        out_naive_sum64_distractor = 0.0f;

        // Core v6: 8 trunk DSA layers, 16 heads (6 sink heads, 6 diffuse noise heads, 4 retrieval heads)
        for (uint32_t l = 0; l < 8; ++l) {
            for (uint32_t h = 0; h < 16; ++h) {
                if (h < 6) {
                    // Heavy sink head (sink_ratio ~ 0.94 -> w_h crushed >250x!)
                    ents.push_back({l, h, 0u,  0.60f, RelayTokenKind::StructuralControl});
                    ents.push_back({l, h, 10u, 0.14f, RelayTokenKind::StructuralControl});
                    ents.push_back({l, h, 20u, 0.10f, RelayTokenKind::StructuralControl});
                    ents.push_back({l, h, 30u, 0.05f, RelayTokenKind::StructuralControl});
                    ents.push_back({l, h, 40u, 0.05f, RelayTokenKind::StructuralControl});
                    // Rogue false pull on punctuation spike from sink head
                    ents.push_back({l, h, punct_spike_pos + 16u, 0.06f, RelayTokenKind::PunctOrDelim});
                } else if (h < 12) {
                    // Noisy moderate-sink head with diffuse distractor
                    ents.push_back({l, h, 0u,  0.22f, RelayTokenKind::StructuralControl});
                    ents.push_back({l, h, 10u, 0.08f, RelayTokenKind::StructuralControl});
                    ents.push_back({l, h, 20u, 0.06f, RelayTokenKind::StructuralControl});
                    for (uint32_t t = 0; t < 64; ++t) {
                        const float dw = 0.64f / 64.0f; // 0.01 per token
                        ents.push_back({l, h, distractor_pos + t, dw, RelayTokenKind::Document});
                    }
                } else {
                    // Sharp retrieval heads (sink_ratio ~ 0.07 -> high w_h!)
                    ents.push_back({l, h, 0u,  0.020f, RelayTokenKind::StructuralControl});
                    ents.push_back({l, h, 10u, 0.015f, RelayTokenKind::StructuralControl});
                    ents.push_back({l, h, 20u, 0.010f, RelayTokenKind::StructuralControl});
                    ents.push_back({l, h, 30u, 0.008f, RelayTokenKind::StructuralControl});
                    ents.push_back({l, h, 40u, 0.007f, RelayTokenKind::StructuralControl});
                    // Background doc punctuation (32 tokens)
                    for (uint32_t k = 0; k < 32; ++k) {
                        const uint32_t pp = doc_start + 500u + k * 4096u;
                        if (pp < doc_end && pp != punct_spike_pos + 16u) {
                            ents.push_back({l, h, pp, 0.001f, RelayTokenKind::PunctOrDelim});
                        }
                    }

                    // Active 3-token bridge needle (total mass M = 0.18 -> 0.06/token)
                    const uint32_t np = needle_pos[hop_idx] + 16u;
                    for (uint32_t t = 0; t < 3; ++t) {
                        ents.push_back({l, h, np + t, 0.060f, RelayTokenKind::Document});
                    }
                    // 2.5x heavier diffuse 64-token distractor (total mass 0.45 -> beats needle in sum-64!)
                    for (uint32_t t = 0; t < 64; ++t) {
                        ents.push_back({l, h, distractor_pos + t, 0.45f / 64.0f, RelayTokenKind::Document});
                    }
                    // Taller lone 1-token punctuation sink spike (0.095 > 0.060 needle height!)
                    ents.push_back({l, h, punct_spike_pos + 16u, 0.095f, RelayTokenKind::PunctOrDelim});

                    if (l == 0 && h == 12) {
                        out_naive_sum64_needle += 0.18f;
                        out_naive_sum64_distractor += 0.45f;
                    }

                    // Adversarial Hop >= 2 echoes: 3x stronger than the real needle!
                    for (const auto& ec : echoes) {
                        for (uint32_t t = 0; t < 3; ++t) {
                            ents.push_back({l, h, ec.start + 16u + t, 0.18f, RelayTokenKind::Document});
                        }
                    }
                    for (const auto& bf : bufs) {
                        for (uint32_t t = 0; t < 3; ++t) {
                            ents.push_back({l, h, bf.start + t, 0.18f, RelayTokenKind::RelayBuffer});
                        }
                    }
                }
            }
        }
        return ents;
    };

    RelayConfig cfg{};
    cfg.enabled = true;
    cfg.num_layers = 8;
    cfg.num_heads = 16;
    cfg.span_len = 64;
    cfg.stride = 32;
    cfg.max_spans_per_hop = 1; // Select sharpest evidence bridge per hop
    cfg.max_total_spans = 8;
    cfg.max_total_replay_tok = 512;
    cfg.max_hops = 3;
    cfg.min_novelty_ratio = 0.15f;

    RelaySessionState state{};
    uint32_t next_buf_pos = doc_end + 64u;
    std::vector<RelayInterval> echoes_injected;
    std::vector<RelayInterval> bufs_injected;

    const auto t0 = std::chrono::steady_clock::now();
    for (int hop = 0; hop < 3; ++hop) {
        float naive_n = 0.0f, naive_d = 0.0f;
        const auto ents = build_hop_entries(hop, echoes_injected, bufs_injected, naive_n, naive_d);
        if (hop == 0) {
            // Confirm naive sum-64 fails Hop 1 (2.5x diffuse distractor beats sharp 3-token needle!)
            CHECK(naive_d > 2.4f * naive_n);
        }

        const auto res = run_relay_hop(ents, doc_start, doc_end, ctx_len, cfg, state,
                                       /*homothetic_enabled_on_replay=*/true,
                                       /*layer_alloc_enabled_on_replay=*/true);
        CHECK(res.executed);
        CHECK(res.hop_index == static_cast<uint32_t>(hop + 1));
        CHECK(res.activate_homothetic_k_on_replay);
        CHECK(res.selected_spans.size() == 1ULL);
        CHECK(res.recommended_k_plan.k_base == expected_k_base);
        CHECK(res.recommended_k_plan.exact_conservation);
        CHECK(res.recommended_k_plan.lds_sweet_spot_ok);
        CHECK(res.recommended_k_plan.max_lds_bytes <= kRelayRdna3LdsSweetSpotBytes);

        if (hop > 0) {
            CHECK(res.masked_echo_spans > 0u); // Anti-echo masking actively blocked echoes!
        }

        const RelayScoredSpan sel = res.selected_spans[0];
        // Verify selected span strictly contains all 3 needle tokens
        const uint32_t np = needle_pos[hop] + 16u;
        CHECK(sel.start <= np && (np + 3u) <= sel.end);
        // Verify NOT the distractor and NOT the punctuation spike!
        const RelayInterval sel_iv{sel.start, sel.end};
        CHECK(!sel_iv.overlaps(RelayInterval{distractor_pos, distractor_pos + 64u}));
        CHECK(!sel_iv.overlaps(RelayInterval{punct_spike_pos, punct_spike_pos + 64u}));

        // Register appended [RELAY_EVIDENCE] buffer range for next hop masking
        const uint32_t b_start = next_buf_pos;
        const uint32_t b_end   = b_start + sel_iv.length();
        state.register_relay_buffer(b_start, b_end);
        bufs_injected.push_back(RelayInterval{b_start, b_end});
        echoes_injected.push_back(sel_iv);
        next_buf_pos = b_end + 16u;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // Strict pairwise disjointness across all hops AND disjointness from [RELAY_EVIDENCE] buffers
    CHECK(state.replayed_intervals.size() == 3ULL);
    CHECK(state.total_replayed_tokens <= 512u);
    for (size_t i = 0; i < state.replayed_intervals.size(); ++i) {
        for (size_t j = i + 1; j < state.replayed_intervals.size(); ++j) {
            CHECK(!state.replayed_intervals[i].overlaps(state.replayed_intervals[j]));
        }
        for (const auto& bf : state.relay_buffer_ranges) {
            CHECK(!state.replayed_intervals[i].overlaps(bf));
        }
    }

    // Hop 4 must strictly terminate
    float dummy1 = 0, dummy2 = 0;
    const auto e4 = build_hop_entries(0, echoes_injected, bufs_injected, dummy1, dummy2);
    const auto r4 = run_relay_hop(e4, doc_start, doc_end, ctx_len, cfg, state);
    CHECK(!r4.executed && r4.stop_reason == RelayStopReason::MaxHopsReached);

    std::printf("[5B] 3-hop %s sim PASSED: recall=3/3 (100%%), echo_loops=0, punct_fp=0, k_base=%d, time=%.2f ms\n",
                label, expected_k_base, ms);
}

}  // namespace

int main() {
    test_env_flags();
    test_homothetic_k();
    test_layer_alloc_stress_10k();
    test_relay_math_and_gates();
    run_3hop_simulation(kRelayAnchorCtx256K, 2048, "256K");
    run_3hop_simulation(kRelayAnchorCtx1M,   4096, "1M");
    run_3hop_simulation(kRelayAnchorCtx4M,   8192, "4M");

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d assertion(s) failed.\n", g_failures);
        return 1;
    }
    std::printf("ALL Block-5 tests PASSED (0 failures).\n");
    return 0;
}
