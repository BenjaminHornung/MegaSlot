// Wave-95 (Invention X): CPU + ASan/UBSan unit & invariant verification for
// OpticPak-Patch-Prune-RD Post-Prefill NoPE-DSA Weighted-LogM +ln(m) KV Merge.
//
// Strictly 0% GPU. Verifies:
//   1. Compile-time & runtime fail-closed config validation (NaiveDrop, PreTrunkGlobal,
//      VitRopeInternal, un-opted Row-RLE, out-of-range/NaN delta, max_merge_run == 0).
//   2. settings_registry.hpp registers NEFON_OPTICPAK_LOGM_KV_MERGE (default "0")
//      and NEFON_OPTICPAK_LOGM_DELTA (float [0.0, 0.25], default "0.05") + env clamp.
//   3. compute_gdp_beta_eff(beta, m) = -expm1(m * log1p(-beta)) precision down to 1e-16.
//   4. Exact +ln(m) attention equivalence at delta=0.0: max_abs <= 1e-6 vs full unmerged
//      softmax attention over duplicate UI background patches (both raw FP32 & K4V2/EDEN).
//   5. Exact non-zero V averaging (X2) and centroid K (X3) properties.
//   6. Realistic Playwright 756x476 (27x17 = 459 [IMG] tokens, ~65% flat UI chrome/whitespace)
//      synthetic grid: measures token reduction (45..65%), net visual KV byte reduction,
//      visual self-attention FLOP reduction, and softmax output error (max_abs <= 1e-3 at delta=0.05).
//   7. Overflow guards (num_tokens * d_k / d_v), null pointers, invalid shapes, NaN/Inf inputs.
//   8. Text/special token isolation ([IMG_BREAK]=12, [IMG_END]=13, text tokens untouched with
//      bias=0.0f & canon=-1) and contiguous [IMG] run extraction.
//   9. Multi-turn multi-screenshot boundary preservation (Turn 1 ImgA + Turn 2 ImgB merged
//      independently per frame, zero cross-frame merge, causal anchor_pos <= dup_pos).
//  10. K4V2 uniform & EDEN-K4V2 256-byte row pack/unpack round-trip & in-place span merger
//      including sparse Top-K canonical deduplication equivalence (simulating dsa_logm_canon_dedup_topk).

#include "nemochonk_opticpak_logm_merge.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace hf::nemochonk::opticpak_logm;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* name, const char* detail = "") {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s %s\n", name, detail);
    }
}

// Compile-time fail-closed validation checks (e8fda8a Theorem X1/X4 parity).
static_assert(LogMMergeConfig{}.fail_closed_validate() == MergeStatus::Ok);
static_assert(LogMMergeConfig{0.0, 4096u, false, MergeMode::PostPrefillNoPeLogM}.fail_closed_validate() == MergeStatus::Ok);
static_assert(LogMMergeConfig{0.05, 1u, false, MergeMode::PostPrefillNoPeLogM}.fail_closed_validate() == MergeStatus::Ok);
static_assert(LogMMergeConfig{0.051, 4096u, false, MergeMode::PostPrefillNoPeLogM}.fail_closed_validate() == MergeStatus::ErrInvalidDelta);
static_assert(LogMMergeConfig{-0.01, 4096u, false, MergeMode::PostPrefillNoPeLogM}.fail_closed_validate() == MergeStatus::ErrInvalidDelta);
static_assert(LogMMergeConfig{std::numeric_limits<double>::quiet_NaN(), 4096u, false, MergeMode::PostPrefillNoPeLogM}.fail_closed_validate() == MergeStatus::ErrInvalidDelta);
static_assert(LogMMergeConfig{std::numeric_limits<double>::infinity(), 4096u, false, MergeMode::PostPrefillNoPeLogM}.fail_closed_validate() == MergeStatus::ErrInvalidDelta);
static_assert(LogMMergeConfig{0.03, 0u, false, MergeMode::PostPrefillNoPeLogM}.fail_closed_validate() == MergeStatus::ErrInvalidMaxMergeRun);
static_assert(LogMMergeConfig{0.03, 4096u, false, MergeMode::NaiveDrop}.fail_closed_validate() == MergeStatus::ErrKilledNaiveDrop);
static_assert(LogMMergeConfig{0.03, 4096u, false, MergeMode::PreTrunkGlobal}.fail_closed_validate() == MergeStatus::ErrKilledPreTrunkGlobal);
static_assert(LogMMergeConfig{0.03, 4096u, false, MergeMode::VitRopeInternal}.fail_closed_validate() == MergeStatus::ErrKilledVitRopeInternal);
static_assert(LogMMergeConfig{0.03, 4096u, false, MergeMode::RowRleNoPeGdpH3}.fail_closed_validate() == MergeStatus::ErrRowRleNotEnabled);
static_assert(LogMMergeConfig{0.03, 4096u, true, MergeMode::RowRleNoPeGdpH3}.fail_closed_validate() == MergeStatus::Ok);
static_assert(clamp_env_delta_to_safe(0.0) == 0.0);
static_assert(clamp_env_delta_to_safe(0.05) == 0.05);
static_assert(clamp_env_delta_to_safe(0.25) == 0.05);
static_assert(clamp_env_delta_to_safe(-0.1) == 0.0);
static_assert(clamp_env_delta_to_safe(std::numeric_limits<double>::quiet_NaN()) == 0.05);

// Reference FP64 softmax attention over KV list with optional per-token logit bias.
std::vector<double> softmax_attention_f64(
    const float* q,
    const float* keys,
    const float* vals,
    const float* biases,
    std::size_t n_tokens,
    std::size_t d_k,
    std::size_t d_v,
    double scale) {
    std::vector<double> logits(n_tokens, -std::numeric_limits<double>::infinity());
    double max_logit = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0u; i < n_tokens; ++i) {
        const double b = (biases != nullptr) ? static_cast<double>(biases[i]) : 0.0;
        if (!std::isfinite(b) || b <= -1.0e29) continue;
        double dot = 0.0;
        for (std::size_t j = 0u; j < d_k; ++j) {
            dot += static_cast<double>(q[j]) * static_cast<double>(keys[i * d_k + j]);
        }
        logits[i] = dot * scale + b;
        if (logits[i] > max_logit) max_logit = logits[i];
    }
    double denom = 0.0;
    std::vector<double> weights(n_tokens, 0.0);
    for (std::size_t i = 0u; i < n_tokens; ++i) {
        if (!std::isfinite(logits[i])) continue;
        weights[i] = std::exp(logits[i] - max_logit);
        denom += weights[i];
    }
    std::vector<double> out(d_v, 0.0);
    if (!(denom > 0.0)) return out;
    for (std::size_t i = 0u; i < n_tokens; ++i) {
        if (weights[i] == 0.0) continue;
        const double w = weights[i] / denom;
        for (std::size_t j = 0u; j < d_v; ++j) {
            out[j] += w * static_cast<double>(vals[i * d_v + j]);
        }
    }
    return out;
}

double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
    double mx = 0.0;
    for (std::size_t i = 0u; i < a.size(); ++i) {
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

void test_settings_registry() {
    bool found_enable = false;
    bool found_delta = false;
    for (const auto& s : hf::settings::registry()) {
        if (std::strcmp(s.name, "NEFON_OPTICPAK_LOGM_KV_MERGE") == 0) {
            found_enable = true;
            check(s.type == hf::settings::Type::Bool, "registry_enable_type");
            check(std::strcmp(s.default_value, "0") == 0, "registry_enable_default_off");
            check(!s.reserved, "registry_enable_not_reserved");
        } else if (std::strcmp(s.name, "NEFON_OPTICPAK_LOGM_DELTA") == 0) {
            found_delta = true;
            check(s.type == hf::settings::Type::Float, "registry_delta_type");
            check(std::strcmp(s.default_value, "0.05") == 0, "registry_delta_default");
            check(s.has_range && s.min_value == 0.0 && s.max_value == 0.25, "registry_delta_range");
            check(!s.reserved, "registry_delta_not_reserved");
        }
    }
    check(found_enable, "registry_has_enable");
    check(found_delta, "registry_has_delta");

    bool clamped = false;
    check(clamp_env_delta_to_safe(0.0, &clamped) == 0.0 && !clamped, "clamp_0_exact");
    check(clamp_env_delta_to_safe(0.05, &clamped) == 0.05 && !clamped, "clamp_005_exact");
    check(clamp_env_delta_to_safe(0.15, &clamped) == 0.05 && clamped, "clamp_015_clamped");
    check(clamp_env_delta_to_safe(-0.2, &clamped) == 0.0 && clamped, "clamp_neg_clamped");
    check(clamp_env_delta_to_safe(std::numeric_limits<double>::infinity(), &clamped) == 0.05 && clamped,
          "clamp_inf_fail_closed");
}

void test_gdp_beta_eff() {
    check(compute_gdp_beta_eff(0.0, 10u) == 0.0, "beta_eff_zero_beta");
    check(compute_gdp_beta_eff(0.5, 0u) == 0.0, "beta_eff_zero_m");
    check(compute_gdp_beta_eff(0.25, 1u) == 0.25, "beta_eff_m1");
    check(compute_gdp_beta_eff(1.0, 5u) == 1.0, "beta_eff_one");
    check(std::isnan(compute_gdp_beta_eff(-0.01, 2u)), "beta_eff_neg_nan");
    check(std::isnan(compute_gdp_beta_eff(1.01, 2u)), "beta_eff_gt1_nan");
    check(std::isnan(compute_gdp_beta_eff(std::numeric_limits<double>::quiet_NaN(), 2u)), "beta_eff_nan");

    // Tiny beta where naive 1 - (1 - beta)^m suffers catastrophic cancellation.
    const double tiny_beta = 1.0e-12;
    const uint32_t m = 17u;
    const double eff = compute_gdp_beta_eff(tiny_beta, m);
    const double expected = static_cast<double>(m) * tiny_beta -
                            0.5 * static_cast<double>(m) * static_cast<double>(m - 1u) * tiny_beta * tiny_beta;
    const double rel_err = std::fabs(eff - expected) / expected;
    check(rel_err < 1.0e-11, "beta_eff_tiny_precision");

    // Moderate beta exact match vs FP64 pow.
    const double b2 = 0.07;
    const double eff2 = compute_gdp_beta_eff(b2, 9u);
    const double ref2 = 1.0 - std::pow(1.0 - b2, 9.0);
    check(std::fabs(eff2 - ref2) < 1.0e-15, "beta_eff_moderate_exact");
}

void test_exact_logm_equivalence_delta0() {
    constexpr std::size_t D = kNoPeDsaHeadDim;
    constexpr std::size_t N = 459u;  // 27 x 17 Playwright screenshot patches
    std::mt19937 rng(42u);
    std::normal_distribution<float> dist(0.0f, 0.06f);
    std::normal_distribution<float> vdist(0.0f, 1.0f);

    // Build 12 unique UI palette/icon prototypes; duplicate ~65% across background chrome.
    constexpr std::size_t kProtos = 160u;
    std::vector<float> proto_k(kProtos * D), proto_v(kProtos * D);
    for (auto& x : proto_k) x = dist(rng);
    for (auto& x : proto_v) x = vdist(rng);

    std::vector<float> keys(N * D), vals(N * D);
    for (std::size_t i = 0u; i < N; ++i) {
        std::size_t p = 0u;
        if (i < 160u) p = 0u;               // flat white page background
        else if (i < 245u) p = 1u;          // flat toolbar chrome
        else if (i < 300u) p = 2u;          // flat sidebar surface
        else p = 3u + ((i - 300u) % (kProtos - 3u));
        std::memcpy(keys.data() + i * D, proto_k.data() + p * D, D * sizeof(float));
        std::memcpy(vals.data() + i * D, proto_v.data() + p * D, D * sizeof(float));
    }

    // Inject differing V values on identical-K background patches to test exact X2 mean-V identity!
    vals[1 * D + 0] += 3.5f;
    vals[2 * D + 7] -= 2.25f;

    LogMMergeConfig cfg{};
    cfg.delta_max = 0.0;
    cfg.mode = MergeMode::PostPrefillNoPeLogM;
    MergedNoPeDsaKv merged;
    check(merge_nope_dsa_kv_post_prefill(keys.data(), vals.data(), N, D, D, cfg, merged) == MergeStatus::Ok,
          "delta0_merge_ok");
    check(merged.num_merged_tokens == kProtos, "delta0_exact_cluster_count");
    check(merged.multiplicities[0] == 160u, "delta0_bg_multiplicity");
    check(std::fabs(merged.log_m_bias[0] - std::log(160.0f)) < 1.0e-7f, "delta0_logm_bias_exact");

    const double scale = 1.0 / std::sqrt(static_cast<double>(D));
    double worst_err = 0.0;
    double naive_drop_err = 0.0;
    for (int qi = 0; qi < 16; ++qi) {
        std::vector<float> q(D);
        for (auto& x : q) x = dist(rng) * 16.0f;
        const auto ref = softmax_attention_f64(q.data(), keys.data(), vals.data(), nullptr, N, D, D, scale);
        const auto got = softmax_attention_f64(
            q.data(), merged.keys.data(), merged.values.data(),
            merged.log_m_bias.data(), merged.num_merged_tokens, D, D, scale);
        const auto naive = softmax_attention_f64(
            q.data(), merged.keys.data(), merged.values.data(),
            nullptr, merged.num_merged_tokens, D, D, scale);
        worst_err = std::max(worst_err, max_abs_diff(ref, got));
        naive_drop_err = std::max(naive_drop_err, max_abs_diff(ref, naive));
    }
    std::printf("  [delta=0.0] tokens=%zu->%zu (-%.1f%%), max_abs=%.3e (naive_drop_err=%.3e)\n",
                N, merged.num_merged_tokens,
                100.0 * double(N - merged.num_merged_tokens) / double(N),
                worst_err, naive_drop_err);
    check(worst_err <= 1.0e-6, "delta0_exact_attention_eq");
    check(naive_drop_err > 1.0e-2, "delta0_naive_drop_badly_wrong");
}

void test_playwright_756x476_synthetic_grid() {
    constexpr std::size_t D = kNoPeDsaHeadDim;
    constexpr uint32_t kW = 27u;
    constexpr uint32_t kH = 17u;
    constexpr std::size_t N = kW * kH;  // 459 [IMG] tokens

    std::mt19937 rng(20261230u);
    std::normal_distribution<float> proto_dist(0.0f, 1.0f / std::sqrt(static_cast<float>(D)));
    std::normal_distribution<float> noise_dist(0.0f, 0.0018f);  // ||eps||_2 ~= 0.029 < 0.05
    std::normal_distribution<float> v_dist(0.0f, 0.5f);
    std::normal_distribution<float> v_noise(0.0f, 0.01f);

    // 4 flat UI chrome surfaces + 162 content/text/button patches (~64.7% flat UI chrome).
    auto make_unit_vec = [&]() {
        std::vector<float> vec(D);
        double norm2 = 0.0;
        for (auto& x : vec) {
            x = proto_dist(rng);
            norm2 += static_cast<double>(x) * static_cast<double>(x);
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(norm2));
        for (auto& x : vec) x *= inv;
        return vec;
    };

    const std::vector<float> k_page = make_unit_vec();
    const std::vector<float> k_bar  = make_unit_vec();
    const std::vector<float> k_side = make_unit_vec();
    const std::vector<float> k_foot = make_unit_vec();

    std::vector<float> v_page(D), v_bar(D), v_side(D), v_foot(D);
    for (std::size_t d = 0u; d < D; ++d) {
        v_page[d] = v_dist(rng);
        v_bar[d]  = v_dist(rng);
        v_side[d] = v_dist(rng);
        v_foot[d] = v_dist(rng);
    }

    std::vector<float> keys(N * D), vals(N * D);
    for (uint32_t y = 0u; y < kH; ++y) {
        for (uint32_t x = 0u; x < kW; ++x) {
            const std::size_t i = static_cast<std::size_t>(y) * kW + x;
            const std::vector<float>* kp = nullptr;
            const std::vector<float>* vp = nullptr;
            std::vector<float> k_unique;
            std::vector<float> v_unique;
            bool is_flat = false;

            if (y <= 1u) { kp = &k_bar; vp = &v_bar; is_flat = true; }         // 54 top bar
            else if (y == 16u) { kp = &k_foot; vp = &v_foot; is_flat = true; } // 27 footer
            else if (x <= 3u) { kp = &k_side; vp = &v_side; is_flat = true; }  // 56 sidebar
            else if (y >= 4u && y <= 13u && x >= 11u) {                        // 160 whitespace
                kp = &k_page; vp = &v_page; is_flat = true;
            } else {
                k_unique = make_unit_vec();
                v_unique.resize(D);
                for (std::size_t d = 0u; d < D; ++d) v_unique[d] = v_dist(rng);
                kp = &k_unique; vp = &v_unique;
            }
            for (std::size_t d = 0u; d < D; ++d) {
                keys[i * D + d] = (*kp)[d] + (is_flat ? noise_dist(rng) : 0.0f);
                vals[i * D + d] = (*vp)[d] + (is_flat ? v_noise(rng) : 0.0f);
            }
        }
    }

    LogMMergeConfig cfg{};
    cfg.delta_max = 0.05;
    cfg.mode = MergeMode::PostPrefillNoPeLogM;
    MergedNoPeDsaKv merged;
    check(merge_nope_dsa_kv_post_prefill(keys.data(), vals.data(), N, D, D, cfg, merged) == MergeStatus::Ok,
          "ui_grid_merge_ok");

    const double tok_red_pct = 100.0 * double(N - merged.num_merged_tokens) / double(N);
    const std::size_t in_kv_bytes = N * kTotalBytesPerTok;
    const std::size_t out_kv_bytes = merged.num_merged_tokens * (kTotalBytesPerTok + kNoPeDsaLayers * sizeof(float));
    const double kv_red_pct = 100.0 * double(in_kv_bytes - out_kv_bytes) / double(in_kv_bytes);
    const double flop_red_pct = 100.0 * (1.0 - double(merged.num_merged_tokens * merged.num_merged_tokens) / double(N * N));

    const double scale = 1.0 / std::sqrt(static_cast<double>(D));
    double worst_err = 0.0;
    for (int qi = 0; qi < 16; ++qi) {
        const std::vector<float> q = make_unit_vec();
        const auto ref = softmax_attention_f64(q.data(), keys.data(), vals.data(), nullptr, N, D, D, scale);
        const auto got = softmax_attention_f64(
            q.data(), merged.keys.data(), merged.values.data(),
            merged.log_m_bias.data(), merged.num_merged_tokens, D, D, scale);
        worst_err = std::max(worst_err, max_abs_diff(ref, got));
    }

    std::printf("  [Playwright 756x476 delta=0.05] tokens=%zu->%zu (-%.1f%%), net_kv=%zu->%zu B (-%.1f%%), attn_flops=-%.1f%%, max_abs=%.3e\n",
                N, merged.num_merged_tokens, tok_red_pct, in_kv_bytes, out_kv_bytes, kv_red_pct, flop_red_pct, worst_err);
    check(tok_red_pct >= 45.0 && tok_red_pct <= 65.0, "ui_grid_token_reduction_band");
    check(kv_red_pct >= 44.0 && kv_red_pct <= 65.0, "ui_grid_kv_reduction_band");
    check(flop_red_pct >= 70.0, "ui_grid_flop_reduction");
    check(worst_err <= 1.0e-3, "ui_grid_softmax_err_le_1e3");
}

void test_overflow_and_fail_closed_guards() {
    float dummy = 0.0f;
    double dscratch = 0.0;
    uint32_t mult = 0u;
    std::size_t out_n = 999u;
    LogMMergeConfig cfg{};
    cfg.delta_max = 0.03;
    cfg.mode = MergeMode::PostPrefillNoPeLogM;

    // num_tokens * d_k overflow
    const std::size_t huge_tokens = (std::numeric_limits<std::size_t>::max() / 256u) + 1u;
    check(merge_nope_dsa_kv_post_prefill_raw(
              &dummy, &dummy, huge_tokens, 256u, 256u, cfg,
              &dummy, &dummy, &mult, &dummy, nullptr, &dummy, &dscratch, &dscratch, &out_n) ==
              MergeStatus::ErrInsufficientCapacity,
          "overflow_dk_guard");
    check(out_n == 999u, "overflow_leaves_out_untouched");

    // num_tokens * d_v overflow
    check(merge_nope_dsa_kv_post_prefill_raw(
              &dummy, &dummy, (std::numeric_limits<std::size_t>::max() / 16u) + 1u, 1u, 16u, cfg,
              &dummy, &dummy, &mult, &dummy, nullptr, &dummy, &dscratch, &dscratch, &out_n) ==
              MergeStatus::ErrInsufficientCapacity,
          "overflow_dv_guard");

    // Host wrapper overflow
    MergedNoPeDsaKv res;
    check(merge_nope_dsa_kv_post_prefill(&dummy, &dummy, huge_tokens, 256u, 256u, cfg, res) ==
              MergeStatus::ErrInsufficientCapacity,
          "wrapper_overflow_guard");

    // Null & zero shape & NaN/Inf fail-closed
    check(merge_nope_dsa_kv_post_prefill_raw(
              nullptr, &dummy, 1u, 4u, 4u, cfg,
              &dummy, &dummy, &mult, &dummy, nullptr, &dummy, &dscratch, &dscratch, &out_n) ==
              MergeStatus::ErrNullPointer,
          "null_keys_guard");
    check(merge_nope_dsa_kv_post_prefill_raw(
              &dummy, &dummy, 1u, 0u, 4u, cfg,
              &dummy, &dummy, &mult, &dummy, nullptr, &dummy, &dscratch, &dscratch, &out_n) ==
              MergeStatus::ErrInvalidShape,
          "zero_dk_guard");
    check(merge_nope_dsa_kv_post_prefill_raw(
              &dummy, &dummy, 0u, 4u, 4u, cfg,
              nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &out_n) ==
              MergeStatus::Ok && out_n == 0u,
          "zero_tokens_ok");

    float bad_k[4] = {0.0f, std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f};
    float good_v[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    check(merge_nope_dsa_kv_post_prefill(bad_k, good_v, 1u, 4u, 4u, cfg, res) == MergeStatus::ErrNonFiniteInput,
          "nan_key_guard");
    float bad_v[4] = {1.0f, std::numeric_limits<float>::infinity(), 3.0f, 4.0f};
    float good_k[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    check(merge_nope_dsa_kv_post_prefill(good_k, bad_v, 1u, 4u, 4u, cfg, res) == MergeStatus::ErrNonFiniteInput,
          "inf_val_guard");

    // Killed modes return exact error status.
    LogMMergeConfig bad_cfg = cfg;
    bad_cfg.mode = MergeMode::NaiveDrop;
    check(merge_nope_dsa_kv_post_prefill(good_k, good_v, 1u, 4u, 4u, bad_cfg, res) == MergeStatus::ErrKilledNaiveDrop,
          "naive_drop_killed");
    bad_cfg.mode = MergeMode::PreTrunkGlobal;
    check(merge_nope_dsa_kv_post_prefill(good_k, good_v, 1u, 4u, 4u, bad_cfg, res) == MergeStatus::ErrKilledPreTrunkGlobal,
          "pre_trunk_global_killed");
    bad_cfg.mode = MergeMode::VitRopeInternal;
    check(merge_nope_dsa_kv_post_prefill(good_k, good_v, 1u, 4u, 4u, bad_cfg, res) == MergeStatus::ErrKilledVitRopeInternal,
          "vit_rope_internal_killed");
    bad_cfg.mode = MergeMode::RowRleNoPeGdpH3;
    bad_cfg.enable_row_rle = false;
    check(merge_nope_dsa_kv_post_prefill(good_k, good_v, 1u, 4u, 4u, bad_cfg, res) == MergeStatus::ErrRowRleNotEnabled,
          "row_rle_gate_blocked");
    bad_cfg.enable_row_rle = true;
    check(merge_nope_dsa_kv_post_prefill(good_k, good_v, 1u, 4u, 4u, bad_cfg, res) == MergeStatus::ErrModeMismatch,
          "row_rle_mode_mismatch");
}

void test_k4v2_codec_and_multiturn_isolation() {
    constexpr std::size_t D = kNoPeDsaHeadDim;
    std::mt19937 rng(777u);
    std::normal_distribution<float> dist(0.0f, 0.25f);

    // Build a 2-turn conversation:
    //   [text: 5 tokens] [ImgA: 3x4 grid w/ IMG_BREAK & IMG_END] [text: 4 tokens]
    //   [ImgB: 3x4 grid w/ IMG_BREAK & IMG_END] [text: 3 tokens]
    std::vector<int64_t> tokens;
    std::vector<int32_t> override_pos;
    auto push_text = [&](int n, int64_t base_id) {
        for (int i = 0; i < n; ++i) tokens.push_back(base_id + i);
    };
    auto push_img = [&](int rows, int cols, int32_t& out_start, int32_t& out_len) {
        out_start = static_cast<int32_t>(tokens.size());
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                override_pos.push_back(static_cast<int32_t>(tokens.size()));
                tokens.push_back(static_cast<int64_t>(kImgTokenId));
            }
            tokens.push_back(static_cast<int64_t>(r + 1 < rows ? kImgBreakTokenId : kImgEndTokenId));
        }
        out_len = static_cast<int32_t>(tokens.size()) - out_start;
    };

    int32_t a_start = 0, a_len = 0, b_start = 0, b_len = 0;
    push_text(5, 100);
    push_img(3, 4, a_start, a_len);
    push_text(4, 200);
    push_img(3, 4, b_start, b_len);
    push_text(3, 300);
    const int n_tok = static_cast<int>(tokens.size());

    // Check contiguous run extraction never includes IMG_BREAK/IMG_END/text.
    std::vector<ImgTokenRun> runs;
    extract_contiguous_img_runs(tokens.data(), n_tok, a_start, a_len, runs);
    check(runs.size() == 3u, "img_runs_count_3");
    for (const auto& r : runs) {
        check(r.len == 4, "img_run_len_4");
        for (int32_t p = r.start; p < r.start + r.len; ++p) {
            check(tokens[static_cast<std::size_t>(p)] == static_cast<int64_t>(kImgTokenId),
                  "img_run_only_img_tok");
        }
    }

    // Test both uniform K4V2 and EDEN-K4V2 paths.
    for (int eden = 0; eden <= 1; ++eden) {
        const bool is_eden = (eden == 1);
        std::vector<uint8_t> kv(static_cast<std::size_t>(n_tok) * kK4V2RowStrideBytes, 0u);
        std::vector<float> bias(static_cast<std::size_t>(n_tok), 0.0f);
        std::vector<int32_t> canon(static_cast<std::size_t>(n_tok), kLogmCanonKeep);

        // Create identical flat background prototype shared by ImgA and ImgB to verify
        // cross-frame isolation (ImgA and ImgB MUST NOT merge into each other!).
        float k_bg[D], v_bg[D], k_uniq[D], v_uniq[D];
        for (std::size_t d = 0u; d < D; ++d) {
            k_bg[d] = dist(rng);
            v_bg[d] = dist(rng);
        }
        uint8_t row_bg[kK4V2RowStrideBytes];
        check(is_eden ? pack_k4v2_eden_row_256(k_bg, v_bg, row_bg)
                      : pack_k4v2_uniform_row_256(k_bg, v_bg, row_bg),
              "pack_bg_ok");

        // Populate every token row; text/special tokens get unique rows.
        for (int p = 0; p < n_tok; ++p) {
            if (tokens[static_cast<std::size_t>(p)] == static_cast<int64_t>(kImgTokenId)) {
                const bool in_a = (p >= a_start && p < a_start + a_len);
                const int local = in_a ? (p - a_start) : (p - b_start);
                if (local < 9) {
                    std::memcpy(kv.data() + static_cast<std::size_t>(p) * kK4V2RowStrideBytes,
                                row_bg, kK4V2RowStrideBytes);
                } else {
                    for (std::size_t d = 0u; d < D; ++d) {
                        k_uniq[d] = dist(rng) + 0.5f * static_cast<float>(local);
                        v_uniq[d] = dist(rng);
                    }
                    uint8_t* dst = kv.data() + static_cast<std::size_t>(p) * kK4V2RowStrideBytes;
                    check(is_eden ? pack_k4v2_eden_row_256(k_uniq, v_uniq, dst)
                                  : pack_k4v2_uniform_row_256(k_uniq, v_uniq, dst),
                          "pack_uniq_ok");
                }
            } else {
                for (std::size_t d = 0u; d < D; ++d) {
                    k_uniq[d] = dist(rng) + 0.1f * static_cast<float>(p + 1);
                    v_uniq[d] = dist(rng) - 0.1f * static_cast<float>(p + 1);
                }
                uint8_t* dst = kv.data() + static_cast<std::size_t>(p) * kK4V2RowStrideBytes;
                check(is_eden ? pack_k4v2_eden_row_256(k_uniq, v_uniq, dst)
                              : pack_k4v2_uniform_row_256(k_uniq, v_uniq, dst),
                      "pack_text_ok");
            }
        }
        const auto kv_orig = kv;

        std::vector<int32_t> pos_a, pos_b;
        check(extract_frame_img_positions(tokens.data(), n_tok, a_start, a_len, &override_pos, pos_a), "extract_a_ok");
        check(extract_frame_img_positions(tokens.data(), n_tok, b_start, b_len, &override_pos, pos_b), "extract_b_ok");
        check(pos_a.size() == 12u && pos_b.size() == 12u, "extract_sizes_12");

        LogMMergeConfig cfg{};
        cfg.delta_max = 0.0;
        cfg.mode = MergeMode::PostPrefillNoPeLogM;
        LogmSpanMergeStats st_a{}, st_b{};
        check(merge_span_kv_k4v2_host(
                  kv.data() + static_cast<std::size_t>(pos_a.front()) * kK4V2RowStrideBytes,
                  bias.data() + pos_a.front(), canon.data() + pos_a.front(),
                  pos_a.front(), pos_a.back() - pos_a.front() + 1, pos_a, is_eden, cfg, &st_a) == MergeStatus::Ok,
              "merge_span_a_ok");
        check(merge_span_kv_k4v2_host(
                  kv.data() + static_cast<std::size_t>(pos_b.front()) * kK4V2RowStrideBytes,
                  bias.data() + pos_b.front(), canon.data() + pos_b.front(),
                  pos_b.front(), pos_b.back() - pos_b.front() + 1, pos_b, is_eden, cfg, &st_b) == MergeStatus::Ok,
              "merge_span_b_ok");

        // All text, IMG_BREAK, and IMG_END tokens MUST be untouched (raw bytes, bias=0, canon=-1).
        for (int p = 0; p < n_tok; ++p) {
            if (tokens[static_cast<std::size_t>(p)] != static_cast<int64_t>(kImgTokenId)) {
                check(bias[static_cast<std::size_t>(p)] == 0.0f, "non_img_bias_zero");
                check(canon[static_cast<std::size_t>(p)] == kLogmCanonKeep, "non_img_canon_keep");
                check(std::memcmp(kv.data() + static_cast<std::size_t>(p) * kK4V2RowStrideBytes,
                                  kv_orig.data() + static_cast<std::size_t>(p) * kK4V2RowStrideBytes,
                                  kK4V2RowStrideBytes) == 0,
                      "non_img_kv_bytes_untouched");
            } else {
                // Causality: every absorbed duplicate points to an earlier anchor in its OWN frame!
                const int32_t c = canon[static_cast<std::size_t>(p)];
                if (c >= 0) {
                    const bool p_in_a = (p >= a_start && p < a_start + a_len);
                    const bool c_in_a = (c >= a_start && c < a_start + a_len);
                    check(p_in_a == c_in_a, "no_cross_frame_merge");
                    check(c < p, "causal_anchor_lt_dup");
                    check(std::isinf(bias[static_cast<std::size_t>(p)]) &&
                              bias[static_cast<std::size_t>(p)] < 0.0f,
                          "dup_tombstone_neginf");
                }
            }
        }
        // Raw anchor row bytes must be preserved 0-ULP verbatim at delta=0.0 on exact duplicates.
        check(std::memcmp(kv.data() + static_cast<std::size_t>(pos_a.front()) * kK4V2RowStrideBytes,
                          kv_orig.data() + static_cast<std::size_t>(pos_a.front()) * kK4V2RowStrideBytes,
                          kK4V2RowStrideBytes) == 0,
              "delta0_anchor_bytes_verbatim");
        check(st_a.dropped_img_tokens > 0u && st_b.dropped_img_tokens > 0u, "both_frames_merged");

        // Verify exact softmax equivalence over the unpacked K4V2/EDEN rows with +ln(m) / -inf tombstones!
        std::vector<float> orig_k(static_cast<std::size_t>(n_tok) * D), orig_v(static_cast<std::size_t>(n_tok) * D);
        std::vector<float> mrg_k(static_cast<std::size_t>(n_tok) * D), mrg_v(static_cast<std::size_t>(n_tok) * D);
        for (int p = 0; p < n_tok; ++p) {
            const uint8_t* ro = kv_orig.data() + static_cast<std::size_t>(p) * kK4V2RowStrideBytes;
            const uint8_t* rm = kv.data() + static_cast<std::size_t>(p) * kK4V2RowStrideBytes;
            check(is_eden ? unpack_k4v2_eden_row_256(ro, orig_k.data() + p * D, orig_v.data() + p * D)
                          : unpack_k4v2_uniform_row_256(ro, orig_k.data() + p * D, orig_v.data() + p * D),
                  "unpack_orig_ok");
            check(is_eden ? unpack_k4v2_eden_row_256(rm, mrg_k.data() + p * D, mrg_v.data() + p * D)
                          : unpack_k4v2_uniform_row_256(rm, mrg_k.data() + p * D, mrg_v.data() + p * D),
                  "unpack_merged_ok");
        }
        std::vector<float> q(D);
        for (auto& x : q) x = dist(rng);
        const double scale = 1.0 / std::sqrt(static_cast<double>(D));
        const auto ref = softmax_attention_f64(q.data(), orig_k.data(), orig_v.data(), nullptr, n_tok, D, D, scale);
        const auto got = softmax_attention_f64(q.data(), mrg_k.data(), mrg_v.data(), bias.data(), n_tok, D, D, scale);
        const double err = max_abs_diff(ref, got);
        check(err <= 1.0e-6, "k4v2_delta0_exact_softmax_eq");

        // Simulate sparse Top-K canonical deduplication (matching dsa_logm_canon_dedup_topk_kernel):
        // selecting only dup slots + non-image tokens must STILL recover every cluster anchor once!
        std::vector<int32_t> sparse_sel;
        for (int p = 0; p < n_tok; ++p) {
            if (tokens[static_cast<std::size_t>(p)] != static_cast<int64_t>(kImgTokenId) ||
                canon[static_cast<std::size_t>(p)] >= 0 || p >= a_start + 9) {
                sparse_sel.push_back(p);
            }
        }
        // Apply two-pass canonical dedup.
        std::set<int32_t> seen;
        for (int32_t& p : sparse_sel) {
            if (canon[static_cast<std::size_t>(p)] < 0) {
                if (!seen.insert(p).second) p = -1;
            }
        }
        for (int32_t& p : sparse_sel) {
            if (p >= 0 && canon[static_cast<std::size_t>(p)] >= 0) {
                const int32_t c = canon[static_cast<std::size_t>(p)];
                p = seen.insert(c).second ? c : -1;
            }
        }
        std::vector<float> sp_k, sp_v, sp_b;
        for (int32_t p : sparse_sel) {
            if (p < 0) continue;
            sp_k.insert(sp_k.end(), mrg_k.begin() + p * D, mrg_k.begin() + (p + 1) * D);
            sp_v.insert(sp_v.end(), mrg_v.begin() + p * D, mrg_v.begin() + (p + 1) * D);
            sp_b.push_back(bias[static_cast<std::size_t>(p)]);
        }
        const auto got_sp = softmax_attention_f64(q.data(), sp_k.data(), sp_v.data(), sp_b.data(), sp_b.size(), D, D, scale);
        check(max_abs_diff(ref, got_sp) <= 1.0e-6, "sparse_canon_dedup_exact_eq");
        std::printf("  [%s] ImgA dropped=%zu ImgB dropped=%zu full_err=%.3e sparse_dedup_err=%.3e\n",
                    is_eden ? "EDEN-K4V2" : "K4V2",
                    st_a.dropped_img_tokens, st_b.dropped_img_tokens, err, max_abs_diff(ref, got_sp));
    }
}

void test_delta0_same_k_diff_v_repacks_exact_mean() {
    constexpr std::size_t D = kNoPeDsaHeadDim;
    float k[D], v0[D], v1[D];
    for (std::size_t d = 0u; d < D; ++d) {
        k[d] = 0.1f * static_cast<float>((static_cast<int>(d) % 7) - 3);
        v0[d] = 0.0f;
        v1[d] = 1.0f;
    }
    std::vector<uint8_t> kv(2u * kK4V2RowStrideBytes, 0u);
    std::vector<float> bias(2u, 0.0f);
    std::vector<int32_t> canon(2u, kLogmCanonKeep);
    check(pack_k4v2_uniform_row_256(k, v0, kv.data()), "pack_v0");
    check(pack_k4v2_uniform_row_256(k, v1, kv.data() + kK4V2RowStrideBytes), "pack_v1");

    LogMMergeConfig cfg{};
    cfg.delta_max = 0.0;
    cfg.mode = MergeMode::PostPrefillNoPeLogM;
    LogmSpanMergeStats st{};
    check(merge_span_kv_k4v2_host(
              kv.data(), bias.data(), canon.data(), 0, 2, {0, 1}, false, cfg, &st) == MergeStatus::Ok,
          "same_k_diff_v_ok");
    check(st.merged_img_tokens == 1u && st.dropped_img_tokens == 1u, "same_k_diff_v_merged");
    float k_out[D], v_out[D];
    check(unpack_k4v2_uniform_row_256(kv.data(), k_out, v_out), "unpack_mean_v");
    check(std::fabs(v_out[0] - 0.5f) < 0.2f, "same_k_diff_v_mean_updated");
    check(std::fabs(bias[0] - std::log(2.0f)) < 1.0e-7f, "same_k_diff_v_bias_ln2");
    check(std::isinf(bias[1]) && bias[1] < 0.0f && canon[1] == 0, "same_k_diff_v_tombstone");
}

}  // namespace

int main() {
    std::puts("test_w95_opticpak_logm_kv_merge_cpu:");
    test_settings_registry();
    test_gdp_beta_eff();
    test_exact_logm_equivalence_delta0();
    test_playwright_756x476_synthetic_grid();
    test_overflow_and_fail_closed_guards();
    test_k4v2_codec_and_multiturn_isolation();
    test_delta0_same_k_diff_v_repacks_exact_mean();
    std::printf("Summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
