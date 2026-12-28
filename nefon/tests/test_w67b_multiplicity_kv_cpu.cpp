// Wave-67B Track 1 CPU unit tests for Opus #19 Invention 5B (Multiplicity KV +ln(m_j)).
// Compiles cleanly on MSVC (/std:c++20 /O2 /EHsc /W4 /WX) and GCC 13/Clang.

#include "nemochonk_multiplicity_kv.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace mkv = hf::nemochonk::mult_kv;

namespace {

int g_checks_passed = 0;
int g_checks_failed = 0;

void check(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_checks_passed;
    } else {
        ++g_checks_failed;
        std::cerr << "[FAIL] line " << line << ": " << expr << "\n";
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return std::numeric_limits<float>::infinity();
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

void set_env_var(const char* name, const char* value) {
#if defined(_MSC_VER)
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

// Test 1: merge_exact theorem + LogMultiplicityLut accuracy + zero-slot mask.
void test_merge_exact_and_lut() {
    std::cout << "[Test 1] merge_exact theorem + LogMultiplicityLut\n";

    // LUT check across all 256 values.
    CHECK(std::isinf(mkv::kLogMultLut[0]) && mkv::kLogMultLut[0] < 0.0f);
    CHECK(mkv::kLogMultLut[1] == 0.0f);
    float max_lut_err = 0.0f;
    for (uint32_t m = 1u; m <= 255u; ++m) {
        const float got = mkv::kLogMultLut[static_cast<uint8_t>(m)];
        const float ref = std::log(static_cast<float>(m));
        const float err = std::fabs(got - ref);
        if (err > max_lut_err) max_lut_err = err;
    }
    CHECK(max_lut_err <= 1e-6f);

    constexpr size_t kDim = 16;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kDim));
    std::mt19937 rng(42u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> q(kDim);
    for (float& x : q) x = nd(rng);

    // 4 distinct base tokens with multiplicities {1, 5, 3, 2} => 11 unmerged slots.
    const std::vector<uint8_t> mults = {1u, 5u, 3u, 2u};
    std::vector<float> K_merged(4 * kDim);
    std::vector<float> V_merged(4 * kDim);
    for (size_t s = 0; s < 4; ++s) {
        for (size_t d = 0; d < kDim; ++d) {
            K_merged[s * kDim + d] = nd(rng);
            V_merged[s * kDim + d] = nd(rng);
        }
    }

    std::vector<float> K_full;
    std::vector<float> V_full;
    for (size_t s = 0; s < 4; ++s) {
        for (uint8_t c = 0; c < mults[s]; ++c) {
            K_full.insert(K_full.end(), K_merged.begin() + static_cast<std::ptrdiff_t>(s * kDim),
                          K_merged.begin() + static_cast<std::ptrdiff_t>((s + 1) * kDim));
            V_full.insert(V_full.end(), V_merged.begin() + static_cast<std::ptrdiff_t>(s * kDim),
                          V_merged.begin() + static_cast<std::ptrdiff_t>((s + 1) * kDim));
        }
    }

    std::vector<float> out_full(kDim), out_merged(kDim), out_dropped(kDim);
    CHECK(mkv::attention_with_multiplicity(q.data(), K_full.data(), V_full.data(), nullptr,
                                           11u, kDim, scale, out_full.data(), true));
    CHECK(mkv::attention_with_multiplicity(q.data(), K_merged.data(), V_merged.data(), mults.data(),
                                           4u, kDim, scale, out_merged.data(), true));
    CHECK(mkv::attention_with_multiplicity(q.data(), K_merged.data(), V_merged.data(), mults.data(),
                                           4u, kDim, scale, out_dropped.data(), false));

    const float err_with_ln = max_abs_diff(out_full, out_merged);
    const float err_no_ln   = max_abs_diff(out_full, out_dropped);
    std::cout << "  max_lut_err=" << max_lut_err
              << " err_with_ln=" << err_with_ln
              << " err_no_ln=" << err_no_ln << "\n";
    CHECK(err_with_ln <= 1e-6f);
    CHECK(err_no_ln > 1e-2f);

    // Zero-multiplicity slot must be masked completely.
    std::vector<float> K_pad = K_merged;
    std::vector<float> V_pad = V_merged;
    std::vector<uint8_t> mults_pad = mults;
    K_pad.insert(K_pad.end(), kDim, 100.0f);
    V_pad.insert(V_pad.end(), kDim, -999.0f);
    mults_pad.push_back(0u);
    std::vector<float> out_padded(kDim);
    CHECK(mkv::attention_with_multiplicity(q.data(), K_pad.data(), V_pad.data(), mults_pad.data(),
                                           5u, kDim, scale, out_padded.data(), true));
    CHECK(max_abs_diff(out_full, out_padded) <= 1e-6f);

    // All-zero mult fails closed.
    std::vector<uint8_t> zero_mult(4u, 0u);
    CHECK(!mkv::attention_with_multiplicity(q.data(), K_merged.data(), V_merged.data(),
                                            zero_mult.data(), 4u, kDim, scale, out_padded.data()));
}

// Test 2: mean_merge_second_order theorem + Kidx running-mean update.
void test_mean_merge_second_order() {
    std::cout << "[Test 2] mean_merge_second_order theorem + Kidx running mean\n";

    constexpr size_t kDim     = 16;
    constexpr size_t kKidxDim = 8;
    constexpr size_t kBaseTok = 8;
    constexpr size_t kCopies  = 2;  // symmetric pair: K_0 = mu - eps, K_1 = mu + eps
    const float scale = 1.0f / std::sqrt(static_cast<float>(kDim));

    std::mt19937 rng(1337u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::normal_distribution<float> eps_d(0.0f, 0.25f);

    std::vector<float> q(kDim);
    for (float& x : q) x = nd(rng);

    std::vector<float> K_base(kBaseTok * kDim), V_base(kBaseTok * kDim);
    for (size_t i = 0; i < K_base.size(); ++i) {
        K_base[i] = nd(rng);
        V_base[i] = nd(rng);
    }
    const float k_var = mkv::compute_vector_spread(K_base.data(), kBaseTok, kDim);
    const float v_var = mkv::compute_vector_spread(V_base.data(), kBaseTok, kDim);
    CHECK(k_var > 0.0f && v_var > 0.0f);

    // Verify independent draws yield ~2.0 expected normalized distance per vector.
    double dist_sum = 0.0;
    constexpr int kTrials = 200;
    std::vector<float> ka(kDim), kb(kDim), va(kDim), vb(kDim);
    for (int t = 0; t < kTrials; ++t) {
        for (size_t d = 0; d < kDim; ++d) {
            ka[d] = nd(rng);
            kb[d] = nd(rng);
            va[d] = nd(rng);
            vb[d] = nd(rng);
        }
        dist_sum += static_cast<double>(
            mkv::normalized_kv_dist_sq(ka.data(), kb.data(), va.data(), vb.data(),
                                       kDim, static_cast<float>(kDim), static_cast<float>(kDim)));
    }
    const double avg_unrel = dist_sum / static_cast<double>(kTrials);
    std::cout << "  avg_unrelated_kv_dist=" << avg_unrel << " (expected ~4.0 = 2.0 + 2.0)\n";
    CHECK(avg_unrel > 3.0 && avg_unrel < 5.0);

    // Build repeated target slot with perturbed copies (dist < 0.5).
    std::vector<float> k_mu(kDim), v_mu(kDim), dk(kDim), dv(kDim);
    std::vector<float> kidx0(kKidxDim), kidx1(kKidxDim);
    for (size_t d = 0; d < kDim; ++d) {
        k_mu[d] = nd(rng);
        v_mu[d] = nd(rng);
        dk[d]   = eps_d(rng);
        dv[d]   = eps_d(rng);
    }
    for (size_t d = 0; d < kKidxDim; ++d) {
        kidx0[d] = nd(rng);
        kidx1[d] = kidx0[d] + 0.1f;
    }

    // Scale perturbation so dist_sq is clearly < 0.5 but non-trivial (~0.25).
    std::vector<float> k0(kDim), k1(kDim), v0(kDim), v1(kDim);
    for (size_t d = 0; d < kDim; ++d) {
        k0[d] = k_mu[d] - dk[d];
        k1[d] = k_mu[d] + dk[d];
        v0[d] = v_mu[d] - dv[d];
        v1[d] = v_mu[d] + dv[d];
    }
    const float raw_d = mkv::normalized_kv_dist_sq(k1.data(), k0.data(), v1.data(), v0.data(),
                                                   kDim, k_var, v_var);
    if (raw_d >= 0.45f) {
        const float shrink = std::sqrt(0.30f / raw_d);
        for (size_t d = 0; d < kDim; ++d) {
            k0[d] = k_mu[d] - dk[d] * shrink;
            k1[d] = k_mu[d] + dk[d] * shrink;
            v0[d] = v_mu[d] - dv[d] * shrink;
            v1[d] = v_mu[d] + dv[d] * shrink;
        }
    }
    const float pair_d = mkv::normalized_kv_dist_sq(k1.data(), k0.data(), v1.data(), v0.data(),
                                                    kDim, k_var, v_var);
    CHECK(pair_d > 0.0f && pair_d < 0.5f);

    // Full unmerged: kBaseTok base tokens + k0 + k1.
    std::vector<float> K_full = K_base;
    std::vector<float> V_full = V_base;
    K_full.insert(K_full.end(), k0.begin(), k0.end());
    K_full.insert(K_full.end(), k1.begin(), k1.end());
    V_full.insert(V_full.end(), v0.begin(), v0.end());
    V_full.insert(V_full.end(), v1.begin(), v1.end());

    // Keep-one: kBaseTok base tokens + k0 with mult=2.
    std::vector<float> K_keep = K_base;
    std::vector<float> V_keep = V_base;
    K_keep.insert(K_keep.end(), k0.begin(), k0.end());
    V_keep.insert(V_keep.end(), v0.begin(), v0.end());
    std::vector<uint8_t> mult_keep(kBaseTok + 1u, 1u);
    mult_keep[kBaseTok] = static_cast<uint8_t>(kCopies);

    // Running mean via MultiplicityLayerTable in Active mode.
    mkv::MultiplicityKvConfig cfg;
    cfg.mode = mkv::MultiplicityKvMode::Active;
    mkv::MultiplicityLayerTable tbl(cfg, kBaseTok + 4u);
    tbl.init_committed_slots(kBaseTok + 1u);

    std::vector<float> K_mean = K_keep;
    std::vector<float> V_mean = V_keep;
    std::vector<float> kidx_s = kidx0;

    mkv::CommitEvalInput in;
    in.layer         = 0u;
    in.is_committed  = true;
    in.is_draft      = false;
    in.match_len     = 20;
    in.src_slot      = kBaseTok;
    in.committed_len = kBaseTok + 1u;
    in.k_t           = k1.data();
    in.k_s           = K_mean.data() + kBaseTok * kDim;
    in.v_t           = v1.data();
    in.v_s           = V_mean.data() + kBaseTok * kDim;
    in.dim           = kDim;
    in.k_var         = k_var;
    in.v_var         = v_var;
    in.kidx_t        = kidx1.data();
    in.kidx_s        = kidx_s.data();
    in.kidx_dim      = kKidxDim;

    const mkv::CommitResult res = tbl.evaluate_commit_token(in);
    CHECK(res.decision == mkv::MergeDecision::Merged);
    CHECK(res.mean_updated);
    CHECK(!res.mean_frozen);
    CHECK(res.old_mult == 1u);
    CHECK(res.new_mult == 2u);
    CHECK(tbl.get_mult(0u, kBaseTok) == 2u);

    // Verify Kidx updated identically to exact mean.
    for (size_t d = 0; d < kKidxDim; ++d) {
        const float expected = 0.5f * (kidx0[d] + kidx1[d]);
        CHECK(std::fabs(kidx_s[d] - expected) <= 1e-6f);
    }

    std::vector<float> out_full(kDim), out_mean(kDim), out_keep(kDim), out_drop(kDim);
    CHECK(mkv::attention_with_multiplicity(q.data(), K_full.data(), V_full.data(), nullptr,
                                           kBaseTok + 2u, kDim, scale, out_full.data(), true));
    CHECK(mkv::attention_with_multiplicity(q.data(), K_mean.data(), V_mean.data(),
                                           tbl.layer_mult_data(0u), kBaseTok + 1u, kDim, scale,
                                           out_mean.data(), true));
    CHECK(mkv::attention_with_multiplicity(q.data(), K_keep.data(), V_keep.data(), mult_keep.data(),
                                           kBaseTok + 1u, kDim, scale, out_keep.data(), true));
    CHECK(mkv::attention_with_multiplicity(q.data(), K_keep.data(), V_keep.data(), mult_keep.data(),
                                           kBaseTok + 1u, kDim, scale, out_drop.data(), false));

    const float err_mean = max_abs_diff(out_full, out_mean);
    const float err_keep = max_abs_diff(out_full, out_keep);
    const float err_drop = max_abs_diff(out_full, out_drop);
    std::cout << "  pair_d=" << pair_d
              << " err_mean=" << err_mean
              << " err_keep_one=" << err_keep
              << " err_drop=" << err_drop << "\n";
    CHECK(err_mean < err_keep);
    CHECK(err_mean < err_drop);
}

// Test 3: max_mean_update_copies = 4 freeze + m_s == 255 saturation.
void test_mean_freeze_and_saturation() {
    std::cout << "[Test 3] max_mean_update_copies=4 freeze + m_s==255 saturation\n";

    constexpr size_t kDim = 8;
    constexpr size_t kKidxDim = 4;
    mkv::MultiplicityKvConfig cfg;
    cfg.mode = mkv::MultiplicityKvMode::Active;
    cfg.max_mean_update_copies = 4u;
    cfg.max_multiplicity       = 255u;
    mkv::MultiplicityLayerTable tbl(cfg, 8u);
    tbl.init_committed_slots(4u);

    std::vector<float> k_s(kDim, 1.0f), v_s(kDim, 2.0f), kidx_s(kKidxDim, 0.5f);
    std::vector<float> k_sum = k_s, v_sum = v_s, kidx_sum = kidx_s;

    // Copies 2, 3, 4 update the running mean.
    for (uint32_t copy = 2u; copy <= 4u; ++copy) {
        const float delta = 0.05f * static_cast<float>(copy);
        std::vector<float> k_t(kDim, 1.0f + delta);
        std::vector<float> v_t(kDim, 2.0f - delta);
        std::vector<float> kidx_t(kKidxDim, 0.5f + delta);
        for (size_t d = 0; d < kDim; ++d) {
            k_sum[d] += k_t[d];
            v_sum[d] += v_t[d];
        }
        for (size_t d = 0; d < kKidxDim; ++d) kidx_sum[d] += kidx_t[d];

        mkv::CommitEvalInput in;
        in.layer = 0u;
        in.match_len = 16;
        in.src_slot = 0u;
        in.committed_len = 4u;
        in.k_t = k_t.data();
        in.k_s = k_s.data();
        in.v_t = v_t.data();
        in.v_s = v_s.data();
        in.dim = kDim;
        in.k_var = 10.0f;
        in.v_var = 10.0f;
        in.kidx_t = kidx_t.data();
        in.kidx_s = kidx_s.data();
        in.kidx_dim = kKidxDim;

        const mkv::CommitResult r = tbl.evaluate_commit_token(in);
        CHECK(r.decision == mkv::MergeDecision::Merged);
        CHECK(r.mean_updated);
        CHECK(!r.mean_frozen);
        CHECK(r.new_mult == static_cast<uint8_t>(copy));
        CHECK(std::fabs(k_s[0] - k_sum[0] / static_cast<float>(copy)) <= 1e-6f);
        CHECK(std::fabs(v_s[0] - v_sum[0] / static_cast<float>(copy)) <= 1e-6f);
        CHECK(std::fabs(kidx_s[0] - kidx_sum[0] / static_cast<float>(copy)) <= 1e-6f);
    }

    const std::vector<float> k_frozen    = k_s;
    const std::vector<float> v_frozen    = v_s;
    const std::vector<float> kidx_frozen = kidx_s;

    // Copies 5..20 increment m_s ONLY; K_s, V_s, Kidx_s remain bit-identical.
    for (uint32_t copy = 5u; copy <= 20u; ++copy) {
        std::vector<float> k_t(kDim, k_frozen[0] + 0.15f);
        std::vector<float> v_t(kDim, v_frozen[0] - 0.15f);
        std::vector<float> kidx_t(kKidxDim, kidx_frozen[0] + 0.25f);

        mkv::CommitEvalInput in;
        in.layer = 0u;
        in.match_len = 24;
        in.src_slot = 0u;
        in.committed_len = 4u;
        in.k_t = k_t.data();
        in.k_s = k_s.data();
        in.v_t = v_t.data();
        in.v_s = v_s.data();
        in.dim = kDim;
        in.k_var = 10.0f;
        in.v_var = 10.0f;
        in.kidx_t = kidx_t.data();
        in.kidx_s = kidx_s.data();
        in.kidx_dim = kKidxDim;

        const mkv::CommitResult r = tbl.evaluate_commit_token(in);
        CHECK(r.decision == mkv::MergeDecision::Merged);
        CHECK(!r.mean_updated);
        CHECK(r.mean_frozen);
        CHECK(r.new_mult == static_cast<uint8_t>(copy));
        CHECK(std::memcmp(k_s.data(), k_frozen.data(), kDim * sizeof(float)) == 0);
        CHECK(std::memcmp(v_s.data(), v_frozen.data(), kDim * sizeof(float)) == 0);
        CHECK(std::memcmp(kidx_s.data(), kidx_frozen.data(), kKidxDim * sizeof(float)) == 0);
    }

    // Advance to 254 -> 255 succeeds (frozen), then 255 -> Append (saturated).
    tbl.set_mult(0u, 0u, 254u);
    std::vector<float> k_t(kDim, k_frozen[0] + 0.05f);
    std::vector<float> v_t(kDim, v_frozen[0] - 0.05f);
    mkv::CommitEvalInput in;
    in.layer = 0u;
    in.match_len = 24;
    in.src_slot = 0u;
    in.committed_len = 4u;
    in.k_t = k_t.data();
    in.k_s = k_s.data();
    in.v_t = v_t.data();
    in.v_s = v_s.data();
    in.dim = kDim;
    in.k_var = 10.0f;
    in.v_var = 10.0f;

    const mkv::CommitResult r255 = tbl.evaluate_commit_token(in);
    CHECK(r255.decision == mkv::MergeDecision::Merged);
    CHECK(r255.old_mult == 254u);
    CHECK(r255.new_mult == 255u);
    CHECK(r255.mean_frozen);
    CHECK(std::memcmp(k_s.data(), k_frozen.data(), kDim * sizeof(float)) == 0);
    CHECK(std::memcmp(v_s.data(), v_frozen.data(), kDim * sizeof(float)) == 0);

    const mkv::CommitResult rsat = tbl.evaluate_commit_token(in);
    CHECK(rsat.decision == mkv::MergeDecision::Append);
    CHECK(rsat.reason == mkv::RejectReason::MultiplicitySaturated);
    CHECK(tbl.get_mult(0u, 0u) == 255u);
    CHECK(std::memcmp(k_s.data(), k_frozen.data(), kDim * sizeof(float)) == 0);
    CHECK(std::memcmp(v_s.data(), v_frozen.data(), kDim * sizeof(float)) == 0);
}

// Test 4: Safety rules, COW, NaN/Inf fail-closed, Shadow mode, falsifiers, env & cache keys.
void test_safety_cow_shadow_and_env() {
    std::cout << "[Test 4] Safety rules, COW, NaN/Inf, Shadow mode, falsifiers, env & keys\n";

    constexpr size_t kDim = 8;
    std::vector<float> k_t(kDim, 1.0f), k_s(kDim, 1.0f);
    std::vector<float> v_t(kDim, 2.0f), v_s(kDim, 2.0f);

    // 4a. Unverified draft rows rejected.
    {
        mkv::MultiplicityKvConfig cfg;
        cfg.mode = mkv::MultiplicityKvMode::Active;
        mkv::MultiplicityLayerTable tbl(cfg, 1024u);
        tbl.init_committed_slots(600u);

        mkv::CommitEvalInput in;
        in.layer = 0u;
        in.is_draft = true;
        in.is_committed = true;
        in.match_len = 32;
        in.src_slot = 5u;
        in.committed_len = 600u;
        in.k_t = k_t.data();
        in.k_s = k_s.data();
        in.v_t = v_t.data();
        in.v_s = v_s.data();
        in.dim = kDim;
        in.k_var = 1.0f;
        in.v_var = 1.0f;

        const auto rd1 = tbl.evaluate_commit_token(in);
        CHECK(rd1.decision == mkv::MergeDecision::Append);
        CHECK(rd1.reason == mkv::RejectReason::UnverifiedDraft);
        CHECK(tbl.get_mult(0u, 5u) == 1u);

        in.is_draft = false;
        in.is_committed = false;
        const auto rd2 = tbl.evaluate_commit_token(in);
        CHECK(rd2.decision == mkv::MergeDecision::Append);
        CHECK(rd2.reason == mkv::RejectReason::UnverifiedDraft);
        CHECK(tbl.stats().total_committed == 0u);
        CHECK(tbl.stats().rejected_drafts == 2u);

        // 4b. Edited line resets match_len < 16 -> appends next 16 tokens (0..15).
        in.is_committed = true;
        for (int32_t ml = 0; ml < 16; ++ml) {
            in.match_len = ml;
            const auto rm = tbl.evaluate_commit_token(in);
            CHECK(rm.decision == mkv::MergeDecision::Append);
            CHECK(rm.reason == mkv::RejectReason::MatchTooShort);
        }
        in.match_len = 16;
        const auto rok = tbl.evaluate_commit_token(in);
        CHECK(rok.decision == mkv::MergeDecision::Merged);
        CHECK(tbl.get_mult(0u, 5u) == 2u);

        // 4c. Source out of range / uninitialized slot rejected.
        in.src_slot = 600u;
        CHECK(tbl.evaluate_commit_token(in).reason == mkv::RejectReason::SourceOutOfRange);
        in.src_slot = 650u;
        in.committed_len = 700u;
        CHECK(tbl.evaluate_commit_token(in).reason == mkv::RejectReason::SourceOutOfRange);

        // 4d. Shared prefix page COW safety (pages 0 and 1 shared for 300-token prefix; page 2 free).
        tbl.mark_prefix_pages_shared(300u);
        CHECK(tbl.is_page_shared(0u));
        CHECK(tbl.is_page_shared(1u));
        CHECK(!tbl.is_page_shared(2u));

        std::vector<float> k_shared(kDim, 1.0f), k_new(kDim, 1.2f);
        const std::vector<float> k_shared_orig = k_shared;
        in.committed_len = 600u;
        in.src_slot = 260u;  // page 1
        in.k_t = k_new.data();
        in.k_s = k_shared.data();
        in.v_t = v_t.data();
        in.v_s = v_s.data();
        in.k_var = 10.0f;
        in.v_var = 10.0f;
        const auto rcow = tbl.evaluate_commit_token(in);
        CHECK(rcow.decision == mkv::MergeDecision::Append);
        CHECK(rcow.reason == mkv::RejectReason::CowCopyRequired);
        CHECK(rcow.needs_cow_copy);
        CHECK(rcow.cow_page_id == 1u);
        CHECK(tbl.get_mult(0u, 260u) == 1u);
        CHECK(std::memcmp(k_shared.data(), k_shared_orig.data(), kDim * sizeof(float)) == 0);

        // After COW copy is completed, merge proceeds safely.
        tbl.complete_page_cow_copy(1u);
        CHECK(!tbl.is_page_shared(1u));
        const auto rafter = tbl.evaluate_commit_token(in);
        CHECK(rafter.decision == mkv::MergeDecision::Merged);
        CHECK(!rafter.needs_cow_copy);
        CHECK(tbl.get_mult(0u, 260u) == 2u);

        // Private page 2 merges immediately without COW.
        in.src_slot = 520u;
        const auto rpriv = tbl.evaluate_commit_token(in);
        CHECK(rpriv.decision == mkv::MergeDecision::Merged);
        CHECK(!rpriv.needs_cow_copy);
        CHECK(tbl.get_mult(0u, 520u) == 2u);

        // Metadata overhead check: 8 B / token across 8 DSA layers (0.4% of 2000 B / token).
        CHECK(tbl.overhead_bytes_per_token() == 8u);
        CHECK(tbl.mult_storage().size() == 8u * 1024u);
    }

    // 4e. Zero-variance, NaN, Inf, null fail closed with zero partial mutation.
    {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float pinf = std::numeric_limits<float>::infinity();
        std::vector<float> k_nan = k_t;
        k_nan[2] = qnan;
        std::vector<float> v_inf = v_t;
        v_inf[3] = pinf;

        CHECK(std::isinf(mkv::normalized_kv_dist_sq(k_nan.data(), k_s.data(), v_t.data(), v_s.data(), kDim, 1.0f, 1.0f)));
        CHECK(std::isinf(mkv::normalized_kv_dist_sq(k_t.data(), k_s.data(), v_t.data(), v_inf.data(), kDim, 1.0f, 1.0f)));
        CHECK(std::isinf(mkv::normalized_kv_dist_sq(k_t.data(), k_s.data(), v_t.data(), v_s.data(), kDim, 0.0f, 1.0f)));
        CHECK(std::isinf(mkv::normalized_kv_dist_sq(k_t.data(), k_s.data(), v_t.data(), v_s.data(), kDim, 1.0f, -1.0f)));
        CHECK(std::isinf(mkv::normalized_kv_dist_sq(k_t.data(), k_s.data(), v_t.data(), v_s.data(), kDim, qnan, 1.0f)));
        CHECK(std::isinf(mkv::normalized_kv_dist_sq(nullptr, k_s.data(), v_t.data(), v_s.data(), kDim, 1.0f, 1.0f)));
        CHECK(std::isinf(mkv::normalized_kv_dist_sq(k_t.data(), k_s.data(), v_t.data(), v_s.data(), 0u, 1.0f, 1.0f)));

        mkv::MultiplicityKvConfig cfg;
        cfg.mode = mkv::MultiplicityKvMode::Active;
        mkv::MultiplicityLayerTable tbl(cfg, 16u);
        tbl.init_committed_slots(4u);

        std::vector<float> k_mut(kDim, 1.0f), v_mut(kDim, 2.0f), kidx_mut(4u, 0.5f);
        std::vector<float> kidx_nan(4u, 0.5f);
        kidx_nan[1] = qnan;

        mkv::CommitEvalInput in;
        in.layer = 0u;
        in.match_len = 20;
        in.src_slot = 1u;
        in.committed_len = 4u;
        in.k_t = k_t.data();
        in.k_s = k_mut.data();
        in.v_t = v_t.data();
        in.v_s = v_mut.data();
        in.dim = kDim;
        in.k_var = 1.0f;
        in.v_var = 1.0f;
        in.kidx_t = kidx_nan.data();
        in.kidx_s = kidx_mut.data();
        in.kidx_dim = 4u;
        const auto rk = tbl.evaluate_commit_token(in);
        CHECK(rk.decision == mkv::MergeDecision::Append);
        CHECK(rk.reason == mkv::RejectReason::NonFiniteOrZeroVar);
        CHECK(tbl.get_mult(0u, 1u) == 1u);
        CHECK(std::memcmp(k_mut.data(), k_t.data(), kDim * sizeof(float)) == 0);
        CHECK(std::memcmp(v_mut.data(), v_t.data(), kDim * sizeof(float)) == 0);
    }

    // 4f. Shadow mode: zero mutation + exact Opus #19 falsifier reporting.
    {
        mkv::MultiplicityKvConfig cfg;
        cfg.mode = mkv::MultiplicityKvMode::Shadow;
        mkv::MultiplicityLayerTable tbl(cfg, 128u);
        tbl.init_committed_slots(100u);
        const std::vector<uint8_t> mult_before = tbl.mult_storage();

        std::vector<float> k_far(kDim, 5.0f);
        // 100 tokens across 8 layers: 20 have match_len >= 16 (20% >= 15%).
        // Layers 0..4 pass 15/20 (75% >= 60%), layers 5..7 pass 10/20 (50% < 60%) => 5/8 majority PASS.
        for (uint32_t t = 0; t < 100u; ++t) {
            const int32_t ml = (t < 20u) ? 20 : 4;
            for (uint32_t l = 0; l < 8u; ++l) {
                const bool pass = (l < 5u) ? (t < 15u) : (t < 10u);
                mkv::ShadowEvalInput sin;
                sin.layer = l;
                sin.match_len = ml;
                sin.src_slot = 0u;
                sin.committed_len = 100u;
                sin.k_t = pass ? k_t.data() : k_far.data();
                sin.k_s = k_s.data();
                sin.v_t = v_t.data();
                sin.v_s = v_s.data();
                sin.dim = kDim;
                sin.k_var = 1.0f;
                sin.v_var = 1.0f;
                const auto sr = tbl.evaluate_shadow_token(sin);
                CHECK(sr.decision == mkv::MergeDecision::Append);
                CHECK(sr.reason == (ml >= 16 ? (pass ? mkv::RejectReason::ModeShadow
                                                     : mkv::RejectReason::DistanceExceeded)
                                             : mkv::RejectReason::MatchTooShort));
            }
        }
        CHECK(tbl.mult_storage() == mult_before);
        CHECK(tbl.stats().total_committed == 100u);
        CHECK(tbl.stats().match_ge_16 == 20u);
        for (uint32_t l = 0; l < 5u; ++l) {
            CHECK(tbl.stats().dist_pass_per_layer[l] == 15u);
            CHECK(tbl.stats().would_merge_per_layer[l] == 15u);
        }
        for (uint32_t l = 5u; l < 8u; ++l) {
            CHECK(tbl.stats().dist_pass_per_layer[l] == 10u);
            CHECK(tbl.stats().would_merge_per_layer[l] == 10u);
        }
        const uint64_t expected_saved = (5u * 15u + 3u * 10u) * cfg.bytes_per_slot_kv_est;
        CHECK(tbl.stats().bytes_saved_est == expected_saved);
        CHECK(tbl.passes_opus19_falsifiers());
        const std::string report = tbl.format_shadow_report();
        CHECK(report.find("overall=PASS") != std::string::npos);
        CHECK(report.find("layers_passing=5/8") != std::string::npos);
        CHECK(report.find("match_rate=20.0000%") != std::string::npos);

        // Failing case 1: 4/8 layers passing (NOT strict majority).
        tbl.reset_stats();
        for (uint32_t t = 0; t < 100u; ++t) {
            const int32_t ml = (t < 20u) ? 20 : 0;
            for (uint32_t l = 0; l < 8u; ++l) {
                const bool pass = (l < 4u) ? (t < 15u) : (t < 10u);
                mkv::ShadowEvalInput sin;
                sin.layer = l;
                sin.match_len = ml;
                sin.src_slot = 0u;
                sin.committed_len = 100u;
                sin.k_t = pass ? k_t.data() : k_far.data();
                sin.k_s = k_s.data();
                sin.v_t = v_t.data();
                sin.v_s = v_s.data();
                sin.dim = kDim;
                sin.k_var = 1.0f;
                sin.v_var = 1.0f;
                (void)tbl.evaluate_shadow_token(sin);
            }
        }
        CHECK(!tbl.passes_opus19_falsifiers());
        CHECK(tbl.format_shadow_report().find("overall=FAIL") != std::string::npos);

        // Failing case 2: match_ge_16 < 15% (14 / 100).
        tbl.reset_stats();
        for (uint32_t t = 0; t < 100u; ++t) {
            const int32_t ml = (t < 14u) ? 20 : 0;
            for (uint32_t l = 0; l < 8u; ++l) {
                mkv::ShadowEvalInput sin;
                sin.layer = l;
                sin.match_len = ml;
                sin.src_slot = 0u;
                sin.committed_len = 100u;
                sin.k_t = k_t.data();
                sin.k_s = k_s.data();
                sin.v_t = v_t.data();
                sin.v_s = v_s.data();
                sin.dim = kDim;
                sin.k_var = 1.0f;
                sin.v_var = 1.0f;
                (void)tbl.evaluate_shadow_token(sin);
            }
        }
        CHECK(!tbl.passes_opus19_falsifiers());

        // Failing case 3: empty stats.
        tbl.reset_stats();
        CHECK(!tbl.passes_opus19_falsifiers());
    }

    // 4g. Prefix-cache key isolation + mode env parser.
    {
        mkv::MultiplicityKvConfig c_off, c_shd, c_a05, c_a015, c_m8, c_neg0;
        c_off.mode  = mkv::MultiplicityKvMode::Off;
        c_shd.mode  = mkv::MultiplicityKvMode::Shadow;
        c_a05.mode  = mkv::MultiplicityKvMode::Active;
        c_a015.mode = mkv::MultiplicityKvMode::Active;
        c_a015.dist_threshold = 0.15f;
        c_m8.mode   = mkv::MultiplicityKvMode::Active;
        c_m8.min_match_len = 8u;
        c_neg0.mode = mkv::MultiplicityKvMode::Active;
        c_a05.dist_threshold = 0.0f;
        c_neg0.dist_threshold = -0.0f;

        const uint64_t b_off  = mkv::prefix_cache_key_bit(c_off);
        const uint64_t b_shd  = mkv::prefix_cache_key_bit(c_shd);
        const uint64_t b_neg0 = mkv::prefix_cache_key_bit(c_neg0);
        const uint64_t b_a0   = mkv::prefix_cache_key_bit(c_a05);
        c_a05.dist_threshold = 0.5f;
        const uint64_t b_a05  = mkv::prefix_cache_key_bit(c_a05);
        const uint64_t b_a015 = mkv::prefix_cache_key_bit(c_a015);
        const uint64_t b_m8   = mkv::prefix_cache_key_bit(c_m8);

        CHECK(b_off == 0ULL);
        CHECK(b_shd != 0ULL && b_shd != b_a05);
        CHECK(b_a05 != b_a015 && b_a05 != b_m8);
        CHECK(b_a0 == b_neg0);
        CHECK(mkv::mix_prefix_cache_key(0x123456789ABCDEF0ULL, c_off) == 0x123456789ABCDEF0ULL);
        CHECK(mkv::mix_prefix_cache_key(0x123456789ABCDEF0ULL, c_a05) != 0x123456789ABCDEF0ULL);

        CHECK(mkv::parse_mult_kv_mode("") == mkv::MultiplicityKvMode::Off);
        CHECK(mkv::parse_mult_kv_mode("0") == mkv::MultiplicityKvMode::Off);
        CHECK(mkv::parse_mult_kv_mode("OFF") == mkv::MultiplicityKvMode::Off);
        CHECK(mkv::parse_mult_kv_mode("1") == mkv::MultiplicityKvMode::Shadow);
        CHECK(mkv::parse_mult_kv_mode("Shadow") == mkv::MultiplicityKvMode::Shadow);
        CHECK(mkv::parse_mult_kv_mode("2") == mkv::MultiplicityKvMode::Active);
        CHECK(mkv::parse_mult_kv_mode("active") == mkv::MultiplicityKvMode::Active);
        CHECK(mkv::parse_mult_kv_mode("garbage") == mkv::MultiplicityKvMode::Off);

        set_env_var("MEGASLOT_MULT_KV_MODE", nullptr);
        set_env_var("NEFON_MULT_KV_MODE", nullptr);
        CHECK(mkv::parse_mult_kv_mode_env() == mkv::MultiplicityKvMode::Off);
        set_env_var("NEFON_MULT_KV_MODE", "shadow");
        CHECK(mkv::parse_mult_kv_mode_env() == mkv::MultiplicityKvMode::Shadow);
        set_env_var("MEGASLOT_MULT_KV_MODE", "active");
        CHECK(mkv::parse_mult_kv_mode_env() == mkv::MultiplicityKvMode::Active);
        set_env_var("MEGASLOT_MULT_KV_MODE", nullptr);
        set_env_var("NEFON_MULT_KV_MODE", nullptr);
    }
}

}  // namespace

int main() {
    test_merge_exact_and_lut();
    test_mean_merge_second_order();
    test_mean_freeze_and_saturation();
    test_safety_cow_shadow_and_env();

    std::cout << "\nSummary: " << g_checks_passed << " passed, " << g_checks_failed << " failed.\n";
    return (g_checks_failed == 0) ? 0 : 1;
}
