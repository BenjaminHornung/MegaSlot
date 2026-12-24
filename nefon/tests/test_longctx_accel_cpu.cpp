#include "nemochonk_longctx_accel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <unordered_set>
#include <vector>

using namespace hf::nemochonk::longctx_accel;

namespace {

int g_checks_passed = 0;
int g_checks_failed = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_checks_passed;
    } else {
        ++g_checks_failed;
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

double dot_f32(const std::array<float, 128>& a, const std::array<float, 128>& b) {
    double s = 0.0;
    for (size_t i = 0; i < 128; ++i) {
        s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return s;
}

double norm_f32(const std::array<float, 128>& a) {
    double s = 0.0;
    for (size_t i = 0; i < 128; ++i) {
        s += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    }
    return std::sqrt(s);
}

double norm_slice(const std::array<float, 128>& a, size_t lo, size_t hi) {
    double s = 0.0;
    for (size_t i = lo; i < hi; ++i) {
        s += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    }
    return std::sqrt(s);
}

double relu(double x) { return x > 0.0 ? x : 0.0; }

// ============================================================================
// Test A: SuccessorInjectionTracker
// ============================================================================
void test_successor_injection_tracker() {
    std::printf("--- Component A: SuccessorInjectionTracker ---\n");

    // 1. recall_mono subset invariant + deduplication + causal boundary clamping
    {
        SuccessorInjectionTracker tracker;
        tracker.record_wave_peaks(0, 0, {10, 50, 998});
        std::vector<uint32_t> existing = {5, 10, 5, 200, 999};
        std::vector<uint32_t> merged;
        tracker.inject_candidates(0, /*wave_m=*/4, /*window_w=*/4, /*seq_len=*/1000, existing, merged);

        std::unordered_set<uint32_t> merged_set(merged.begin(), merged.end());
        CHECK(merged_set.size() == merged.size()); // zero duplicates
        for (uint32_t c : existing) {
            CHECK(merged_set.contains(c)); // recall_mono
        }
        // Causal bounds: no candidate >= seq_len
        for (uint32_t c : merged) {
            CHECK(c < 1000);
        }
        // Expected injected range for 998 with W=4 clamped to 999: {998, 999}
        CHECK(merged_set.contains(10) && merged_set.contains(14));
        CHECK(merged_set.contains(50) && merged_set.contains(54));
        CHECK(merged_set.contains(998) && merged_set.contains(999));
        CHECK(!merged_set.contains(9));   // strictly causal: no backward injection
        CHECK(!merged_set.contains(49));
        CHECK(tracker.stats().dead_reckon_steps == 1);
        CHECK(tracker.stats().injected_unique > 0);
    }

    // 2. Bidirectional mode injects both sides and clamps at 0 and seq_len - 1
    {
        SuccessorInjectionTracker tracker;
        tracker.record_wave_peaks(1, 2, {2, 98});
        std::vector<uint32_t> merged;
        tracker.inject_candidates(1, 4, 4, 100, {}, merged, /*bidirectional=*/true);
        std::unordered_set<uint32_t> s(merged.begin(), merged.end());
        CHECK(s.size() == merged.size());
        CHECK(s.contains(0) && s.contains(6));
        CHECK(s.contains(94) && s.contains(99));
        CHECK(!s.contains(7) && !s.contains(93));
    }

    // 3. Verbatim copy-chain benchmark: M=4, W=4 and M=7, W=7
    // Sketch-only only hits ~10% of the ground-truth chain; tracker hits 100%.
    for (uint32_t mw : {4u, 7u}) {
        SuccessorInjectionTracker tracker;
        constexpr uint32_t kChainStart = 1000;
        constexpr uint32_t kNumSteps = 20;
        constexpr uint32_t kSeqLen = 50000;

        uint32_t sketch_hits = 0;
        uint32_t total_gt = 0;
        uint32_t tracker_hits = 0;

        // Seed initial anchor peak at chain start
        tracker.record_wave_peaks(0, 0, {kChainStart});

        for (uint32_t step = 0; step < kNumSteps; ++step) {
            const uint32_t wave_base = kChainStart + step * mw;
            std::vector<uint32_t> gt_positions;
            for (uint32_t j = 0; j < mw; ++j) {
                gt_positions.push_back(wave_base + j);
            }

            // Sketch misses 90% of verbatim copy positions (hits only 1 out of every 10)
            std::vector<uint32_t> sketch;
            for (uint32_t j = 0; j < mw; ++j) {
                if ((step * mw + j) % 10 == 0) {
                    sketch.push_back(gt_positions[j]);
                }
            }

            std::vector<uint32_t> merged;
            tracker.inject_candidates(0, mw, mw, kSeqLen, sketch, merged);

            std::unordered_set<uint32_t> sketch_set(sketch.begin(), sketch.end());
            std::unordered_set<uint32_t> merged_set(merged.begin(), merged.end());

            for (uint32_t g : gt_positions) {
                ++total_gt;
                if (sketch_set.contains(g)) ++sketch_hits;
                if (merged_set.contains(g)) ++tracker_hits;
            }

            // Record last ground-truth token of the wave as the next peak
            tracker.record_wave_peaks(0, 0, {gt_positions.back()});
        }

        const double sketch_recall = static_cast<double>(sketch_hits) / static_cast<double>(total_gt);
        const double tracker_recall = static_cast<double>(tracker_hits) / static_cast<double>(total_gt);
        std::printf("  Copy-chain M=W=%u: sketch_recall=%.2f -> tracker_recall=%.2f (hits=%llu, steps=%llu)\n",
                    mw,
                    sketch_recall,
                    tracker_recall,
                    static_cast<unsigned long long>(tracker.stats().hit_count),
                    static_cast<unsigned long long>(tracker.stats().dead_reckon_steps));
        CHECK(sketch_recall <= 0.15);
        CHECK(tracker_recall == 1.0);
        CHECK(tracker.stats().hit_count > 0);
    }

    // 4. Max pointer cap (kMaxPointers = 12)
    {
        SuccessorInjectionTracker tracker;
        std::vector<uint32_t> many;
        for (uint32_t i = 0; i < 30; ++i) many.push_back(i * 10);
        tracker.record_wave_peaks(2, 5, many);
        CHECK(tracker.tracked_peaks(2, 5).size() == SuccessorInjectionTracker::kMaxPointers);
        CHECK(tracker.tracked_peaks(2, 5).front() == 180);
        CHECK(tracker.tracked_peaks(2, 5).back() == 290);
    }
}

// ============================================================================
// Test B: SidCacheWorkingSet
// ============================================================================
void test_sid_cache_working_set() {
    std::printf("--- Component B: SidCacheWorkingSet ---\n");

    std::mt19937 rng(0xC0FFEE11u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);

    constexpr size_t kNumTrials = 10000;
    constexpr size_t kOutsideKeys = 32;
    int false_negatives = 0;
    int skips_accepted = 0;

    for (size_t t = 0; t < kNumTrials; ++t) {
        SidCacheWorkingSet::QueryVec q0{};
        SidCacheWorkingSet::WeightVec w0{};
        for (size_t h = 0; h < 4; ++h) {
            w0[h] = ud(rng);
            for (size_t d = 0; d < 128; ++d) {
                q0[h][d] = nd(rng) * 0.1f;
            }
        }

        // Generate outside keys (with adversarial 10x norm outlier on every 20th trial)
        std::vector<std::array<float, 128>> keys(kOutsideKeys);
        float r_max_outside = 0.0f;
        float tau_ext = -std::numeric_limits<float>::infinity();

        for (size_t k = 0; k < kOutsideKeys; ++k) {
            const float scale = ((t % 20 == 0) && (k == 0)) ? 10.0f : 1.0f;
            for (size_t d = 0; d < 128; ++d) {
                keys[k][d] = nd(rng) * 0.1f * scale;
            }
            const float kn = static_cast<float>(norm_f32(keys[k]));
            r_max_outside = std::max(r_max_outside, kn);

            double score0 = 0.0;
            for (size_t h = 0; h < 4; ++h) {
                score0 += static_cast<double>(w0[h]) * dot_f32(q0[h], keys[k]);
            }
            tau_ext = std::max(tau_ext, static_cast<float>(score0));
        }

        // Ensure r_max_outside is rounded upward to float so test keys strictly satisfy ||k|| <= r_max_outside
        r_max_outside = std::nextafter(r_max_outside, std::numeric_limits<float>::infinity());
        tau_ext = std::nextafter(tau_ext, std::numeric_limits<float>::infinity());

        SidCacheWorkingSet ws;
        ws.configure({}, {}, tau_ext, r_max_outside, q0, w0);

        // Perturb query/weights: mix of smooth, adversarial negative w_h flip, and antipodal -q
        SidCacheWorkingSet::QueryVec qm = q0;
        SidCacheWorkingSet::WeightVec wm = w0;
        if (t % 30 == 1) {
            // Negative w_h flip
            for (size_t h = 0; h < 4; ++h) wm[h] = -w0[h];
        } else if (t % 30 == 2) {
            // Antipodal -q
            for (size_t h = 0; h < 4; ++h) {
                for (size_t d = 0; d < 128; ++d) qm[h][d] = -q0[h][d];
            }
        } else if (t % 30 == 3) {
            // Large random query
            for (size_t h = 0; h < 4; ++h) {
                wm[h] = ud(rng) * 3.0f;
                for (size_t d = 0; d < 128; ++d) qm[h][d] = nd(rng) * 0.5f;
            }
        } else {
            // Small perturbation
            for (size_t h = 0; h < 4; ++h) {
                wm[h] = w0[h] + nd(rng) * 0.01f;
                for (size_t d = 0; d < 128; ++d) qm[h][d] = q0[h][d] + nd(rng) * 0.005f;
            }
        }

        // True max score outside W_t at (qm, wm)
        double true_max_outside = -std::numeric_limits<double>::infinity();
        for (size_t k = 0; k < kOutsideKeys; ++k) {
            double sc = 0.0;
            for (size_t h = 0; h < 4; ++h) {
                sc += static_cast<double>(wm[h]) * dot_f32(qm[h], keys[k]);
            }
            true_max_outside = std::max(true_max_outside, sc);
        }

        // Pick tau_2048_in_W near the boundary to stress-test the gate
        const double L_m = ws.compute_lipschitz_L(qm, wm);
        const float tau_in_w = static_cast<float>(tau_ext + L_m * r_max_outside + 0.01);
        const bool skip = ws.can_skip_full_scan(tau_in_w, qm, wm);
        if (skip) {
            ++skips_accepted;
            if (true_max_outside > static_cast<double>(tau_in_w)) {
                ++false_negatives;
            }
        }
    }

    std::printf("  1-Lipschitz 0-FN gate: trials=%zu, skips=%d, false_negatives=%d\n",
                kNumTrials, skips_accepted, false_negatives);
    CHECK(false_negatives == 0);
    CHECK(skips_accepted > 0);

    // Smooth-query cos ~= 0.995 skip == true
    {
        SidCacheWorkingSet::QueryVec q0{};
        SidCacheWorkingSet::WeightVec w0 = {1.0f, 0.5f, -0.5f, 0.25f};
        for (size_t h = 0; h < 4; ++h) {
            q0[h][0] = 1.0f; // unit norm
        }
        SidCacheWorkingSet::QueryVec qm = q0;
        // Rotate by angle with cos(theta) = 0.995 -> sin(theta) = sqrt(1 - 0.995^2)
        const float c = 0.995f;
        const float s = std::sqrt(1.0f - c * c);
        for (size_t h = 0; h < 4; ++h) {
            qm[h][0] = c;
            qm[h][1] = s;
        }
        SidCacheWorkingSet ws;
        ws.configure({}, {}, /*tau_ext=*/1.0f, /*r_max_outside=*/1.0f, q0, w0);
        const double L = ws.compute_lipschitz_L(qm, w0);
        CHECK(L < 0.25);
        CHECK(ws.can_skip_full_scan(/*tau_2048_in_W=*/2.0f, qm, w0) == true);
        // Fail-closed on NaN
        CHECK(ws.can_skip_full_scan(std::numeric_limits<float>::quiet_NaN(), qm, w0) == false);
    }

    // M=4 wave KV dedup: >= 60% PCIe reduction on overlapping waves
    {
        std::vector<std::vector<uint32_t>> wave(4);
        for (uint32_t i = 0; i < 1000; ++i) {
            // 90% overlap + 10% unique per token
            wave[0].push_back(i);
            wave[1].push_back(i < 900 ? i : 1000 + i);
            wave[2].push_back(i < 900 ? i : 2000 + i);
            wave[3].push_back(i < 900 ? i : 3000 + i);
        }
        std::vector<uint32_t> unique_ids;
        double reuse_ratio = 0.0;
        SidCacheWorkingSet::plan_wave_kv_dedup(wave, unique_ids, reuse_ratio);

        std::printf("  M=4 wave KV dedup: total=4000, unique=%zu, reuse_ratio=%.3f (%.1f%% PCIe saved)\n",
                    unique_ids.size(), reuse_ratio, reuse_ratio * 100.0);
        CHECK(unique_ids.size() == 1300);
        CHECK(reuse_ratio >= 0.60);
        CHECK(std::is_sorted(unique_ids.begin(), unique_ids.end()));
    }
}

// ============================================================================
// Test C: SplitOrvqCertPruner
// ============================================================================
void test_split_orvq_cert_pruner() {
    std::printf("--- Component C: SplitOrvqCertPruner ---\n");

    // 1. Exact 8M VRAM budget <= 512 MiB (504.7 MiB)
    constexpr size_t total_bpt = SplitOrvqCertPruner::total_bytes_per_token();
    const double vram_8m = SplitOrvqCertPruner::vram_mib_at_tokens(SplitOrvqCertPruner::k8MTokens);
    std::printf("  8M VRAM budget: %zu B/tok + %.2f MiB codebooks = %.2f MiB (limit %.1f MiB)\n",
                total_bpt, SplitOrvqCertPruner::kCodebookMiB, vram_8m, SplitOrvqCertPruner::kMaxVramBudgetMiB);
    CHECK(total_bpt == 63);
    CHECK(SplitOrvqCertPruner::fits_8m_budget());
    CHECK(vram_8m <= 512.0);
    CHECK(vram_8m > 504.6 && vram_8m < 504.8);

    // 2. fp8_ceil_bound(r) >= r across 10,000 values
    {
        std::mt19937 rng(0xFEEDFACEu);
        std::uniform_real_distribution<float> log_u(-12.0f, 9.0f);
        int violations = 0;
        for (int i = 0; i < 10000; ++i) {
            const float r = std::pow(2.0f, log_u(rng));
            const float c = SplitOrvqCertPruner::fp8_ceil_bound(r);
            if (!(c >= r)) {
                ++violations;
            }
        }
        CHECK(violations == 0);
        CHECK(SplitOrvqCertPruner::fp8_ceil_bound(0.0f) == 0.0f);
        CHECK(std::isinf(SplitOrvqCertPruner::fp8_ceil_bound(500.0f)));
        CHECK(std::isinf(SplitOrvqCertPruner::fp8_ceil_bound(std::numeric_limits<float>::quiet_NaN())));
    }

    // 3. 20,000 random signed-w_h 4-head ReLU-DSA trials: EXACT 0 / 20,000 false negatives
    {
        std::mt19937 rng(0x12345678u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::uniform_real_distribution<float> wd(-2.0f, 2.0f);

        constexpr int kTrials = 20000;
        int false_negatives = 0;
        int pruned_count = 0;

        for (int t = 0; t < kTrials; ++t) {
            SplitOrvqCertPruner::QueryVec q{};
            SplitOrvqCertPruner::WeightVec w{};
            std::array<float, 128> k_hat{};
            std::array<float, 128> k_res{};
            std::array<float, 128> k_true{};

            for (size_t d = 0; d < 128; ++d) {
                k_hat[d] = nd(rng) * 0.2f;
                k_res[d] = nd(rng) * 0.05f;
                k_true[d] = k_hat[d] + k_res[d];
            }

            SplitOrvqCertPruner::BandResidualVec r_ceil{};
            for (size_t b = 0; b < SplitOrvqCertPruner::kNumBands; ++b) {
                const float r_exact = static_cast<float>(
                    norm_slice(k_res, SplitOrvqCertPruner::kBandBounds[b], SplitOrvqCertPruner::kBandBounds[b + 1]));
                r_ceil[b] = SplitOrvqCertPruner::fp8_ceil_bound(r_exact);
            }

            SplitOrvqCertPruner::ScoreVec d_hat{};
            double s_true = 0.0;
            for (size_t h = 0; h < 4; ++h) {
                w[h] = wd(rng); // signed! ~50% negative
                for (size_t d = 0; d < 128; ++d) {
                    q[h][d] = nd(rng) * 0.2f;
                }
                d_hat[h] = static_cast<float>(dot_f32(q[h], k_hat));
                const double d_true = dot_f32(q[h], k_true);
                s_true += static_cast<double>(w[h]) * relu(d_true);
            }

            const float k_hat_norm = static_cast<float>(norm_f32(k_hat));
            const double s_ub = SplitOrvqCertPruner::compute_certified_upper_bound(q, w, d_hat, r_ceil, k_hat_norm);

            if (s_ub < s_true) {
                ++false_negatives;
            }

            // Test pruning threshold just above s_true and just above s_ub
            const double tau_tight = s_ub + 1e-6;
            if (SplitOrvqCertPruner::can_safely_prune(s_ub, tau_tight)) {
                ++pruned_count;
                if (s_true >= tau_tight) {
                    ++false_negatives;
                }
            }
        }

        std::printf("  Signed-w_h 4-head ReLU-DSA cert prune: %d trials, pruned=%d, false_negatives=%d\n",
                    kTrials, pruned_count, false_negatives);
        CHECK(false_negatives == 0);
        CHECK(pruned_count == kTrials);
        // Fail-closed checks
        CHECK(!SplitOrvqCertPruner::can_safely_prune(std::numeric_limits<double>::infinity(), 1.0));
        CHECK(!SplitOrvqCertPruner::can_safely_prune(std::numeric_limits<double>::quiet_NaN(), 1.0));
    }
}

// ============================================================================
// Test D (W7-22 Upgrade A): B*=4 Spectral DP Layout {3,9,28,88}
// ============================================================================
void test_spectral_band4_layout() {
    std::printf("--- Upgrade A: SpectralBand4Layout {3,9,28,88} ---\n");

    using B4 = SplitOrvqCertPruner::SpectralBand4Layout;
    CHECK(B4::is_valid());
    CHECK(B4::kBandWidths[0] == 3);
    CHECK(B4::kBandWidths[1] == 9);
    CHECK(B4::kBandWidths[2] == 28);
    CHECK(B4::kBandWidths[3] == 88);
    CHECK(B4::kBandWidths[0] + B4::kBandWidths[1] + B4::kBandWidths[2] + B4::kBandWidths[3] == 128);

    // Power-law singular-value spectrum for D=128, kappa=150.0 (Paket #7 P2.1)
    std::array<double, 128> sv{};
    const double alpha = std::log(150.0) / std::log(128.0);
    for (size_t i = 0; i < 128; ++i) {
        sv[i] = std::pow(static_cast<double>(i + 1), -alpha);
    }

    const double kappa_b3 = SplitOrvqCertPruner::max_band_condition_number_b3(sv);
    const double kappa_b4 = SplitOrvqCertPruner::max_band_condition_number_b4(sv);
    const double speedup = kappa_b3 / kappa_b4;
    std::printf("  D=128, kappa=150: B=3 {16,32,80} max_kappa=%.2f -> B*=4 {3,9,28,88} max_kappa=%.2f (%.2fx tighter)\n",
                kappa_b3, kappa_b4, speedup);
    CHECK(kappa_b3 > 17.4 && kappa_b3 < 17.6);
    CHECK(kappa_b4 > 3.2 && kappa_b4 < 3.3);
    CHECK(speedup >= 5.0);

    // Fail-closed checks for invalid spectra / bounds
    auto bad_sv = sv;
    bad_sv[10] = 0.0;
    CHECK(std::isinf(SplitOrvqCertPruner::max_band_condition_number_b4(bad_sv)));
    std::array<size_t, 5> bad_bounds = {0, 3, 12, 40, 127};
    CHECK(std::isinf(SplitOrvqCertPruner::max_band_condition_number<4>(sv, bad_bounds)));

    // 10,000 signed-w_h 4-head trials verifying 0 FN for 4-band residual accumulation
    std::mt19937 rng(0xB4D00001u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> wd(-2.0f, 2.0f);
    constexpr int kTrials = 10000;
    int fn_fp8 = 0;
    int fn_raw = 0;
    for (int t = 0; t < kTrials; ++t) {
        SplitOrvqCertPruner::QueryVec q{};
        SplitOrvqCertPruner::WeightVec w{};
        std::array<float, 128> k_hat{};
        std::array<float, 128> k_res{};
        std::array<float, 128> k_true{};
        for (size_t d = 0; d < 128; ++d) {
            const float scale = static_cast<float>(sv[d]);
            k_hat[d] = nd(rng) * scale;
            k_res[d] = nd(rng) * scale * 0.25f;
            k_true[d] = k_hat[d] + k_res[d];
        }
        const auto r_fp8 = B4::compute_band_residual_norms(k_res, /*apply_fp8_ceil=*/true);
        const auto r_raw = B4::compute_band_residual_norms(k_res, /*apply_fp8_ceil=*/false);

        SplitOrvqCertPruner::ScoreVec d_hat{};
        double s_true = 0.0;
        for (size_t h = 0; h < 4; ++h) {
            w[h] = wd(rng);
            for (size_t d = 0; d < 128; ++d) {
                q[h][d] = nd(rng) * 0.25f;
            }
            d_hat[h] = static_cast<float>(dot_f32(q[h], k_hat));
            s_true += static_cast<double>(w[h]) * relu(dot_f32(q[h], k_true));
        }
        const float khat_norm = static_cast<float>(norm_f32(k_hat));
        const double ub_fp8 = B4::compute_certified_upper_bound(q, w, d_hat, r_fp8, khat_norm);
        const double ub_raw = B4::compute_certified_upper_bound(q, w, d_hat, r_raw, khat_norm);
        if (ub_fp8 < s_true) ++fn_fp8;
        if (ub_raw < s_true) ++fn_raw;
    }
    std::printf("  4-band certified UB (%d trials): FN_fp8=%d, FN_raw=%d\n",
                kTrials, fn_fp8, fn_raw);
    CHECK(fn_fp8 == 0);
    CHECK(fn_raw == 0);
}

// ============================================================================
// Test E (W7-22 Upgrade B): Feasible-Pruned 16-Pattern Joint Signed-ReLU Bound
// ============================================================================
void test_signed_relu_joint_feasible() {
    std::printf("--- Upgrade B: Feasible-Pruned 16-Pattern Signed-ReLU Bound ---\n");

    std::mt19937 rng(0x7022B002u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> wd(-2.0f, 2.0f);
    std::uniform_real_distribution<float> rd(0.05f, 1.2f);
    std::uniform_real_distribution<float> bias_d(-0.6f, 0.6f);

    constexpr int kTrials = 10000;
    int fn_joint = 0;
    int fn_naive = 0;
    int le_naive_count = 0;
    int strictly_tighter_count = 0;
    int64_t total_feasible_masks = 0;
    double sum_ratio_when_pos = 0.0;
    int count_pos_naive = 0;

    for (int t = 0; t < kTrials; ++t) {
        float q_vecs[4][128]{};
        float q_norm[4]{};
        float w[4]{};
        float d[4]{};
        std::array<float, 128> k_hat{};
        std::array<float, 128> k_res{};
        std::array<float, 128> k_true{};

        // Mix correlated queries (realistic attention heads) and independent queries
        std::array<float, 128> shared_dir{};
        for (size_t i = 0; i < 128; ++i) {
            shared_dir[i] = nd(rng) * 0.1f;
            k_hat[i] = nd(rng) * 0.15f;
            k_res[i] = nd(rng) * 0.05f;
        }
        // Rescale k_res to random exact norm <= r_bound
        const float r_target = rd(rng);
        const double res_raw_norm = norm_f32(k_res);
        const double res_scale = (res_raw_norm > 0.0) ? (static_cast<double>(r_target) / res_raw_norm) : 0.0;
        for (size_t i = 0; i < 128; ++i) {
            k_res[i] = static_cast<float>(static_cast<double>(k_res[i]) * res_scale);
            k_true[i] = k_hat[i] + k_res[i];
        }
        // Ensure r_bound >= true float norm of (k_true - k_hat)
        std::array<float, 128> diff_res{};
        for (size_t i = 0; i < 128; ++i) diff_res[i] = k_true[i] - k_hat[i];
        const float r_bound = std::nextafter(static_cast<float>(norm_f32(diff_res)),
                                             std::numeric_limits<float>::infinity());

        const bool use_corr = (t % 2 == 0);
        const float corr = use_corr ? 0.85f : 0.0f;
        const float indep = std::sqrt(1.0f - corr * corr);
        const float b = bias_d(rng);

        // Enforce mixed-sign weights across heads
        for (size_t h = 0; h < 4; ++h) {
            w[h] = wd(rng);
            if (h == 0 && w[h] <= 0.0f) w[h] = std::abs(w[h]) + 0.25f;
            if (h == 1 && w[h] >= 0.0f) w[h] = -(std::abs(w[h]) + 0.25f);

            double q_sq = 0.0;
            for (size_t i = 0; i < 128; ++i) {
                q_vecs[h][i] = corr * shared_dir[i] + indep * (nd(rng) * 0.1f) + (i == 0 ? b * 0.05f : 0.0f);
                q_sq += static_cast<double>(q_vecs[h][i]) * static_cast<double>(q_vecs[h][i]);
            }
            const double qn_exact = std::sqrt(q_sq);
            float qn_f32 = static_cast<float>(qn_exact);
            if (static_cast<double>(qn_f32) < qn_exact) {
                qn_f32 = std::nextafter(qn_f32, std::numeric_limits<float>::infinity());
            }
            q_norm[h] = qn_f32;
        }

        double s_true = 0.0;
        for (size_t h = 0; h < 4; ++h) {
            double dh = 0.0;
            double dt = 0.0;
            for (size_t i = 0; i < 128; ++i) {
                dh += static_cast<double>(q_vecs[h][i]) * static_cast<double>(k_hat[i]);
                dt += static_cast<double>(q_vecs[h][i]) * static_cast<double>(k_true[i]);
            }
            d[h] = static_cast<float>(dh);
            s_true += static_cast<double>(w[h]) * relu(dt);
        }

        const float khat_norm = std::nextafter(static_cast<float>(norm_f32(k_hat)),
                                               std::numeric_limits<float>::infinity());
        int feasible_masks = 0;
        const double ub_naive = SplitOrvqCertPruner::signed_relu_naive_upper_bound(
            d, q_norm, w, r_bound, khat_norm);
        const double ub_joint = SplitOrvqCertPruner::signed_relu_joint_upper_bound_feasible(
            d, q_norm, w, r_bound, q_vecs, khat_norm, &feasible_masks);

        total_feasible_masks += feasible_masks;
        if (ub_joint < s_true) ++fn_joint;
        if (ub_naive < s_true) ++fn_naive;
        if (ub_joint <= ub_naive) ++le_naive_count;
        if (ub_joint < ub_naive) ++strictly_tighter_count;
        if (ub_naive > 1e-6) {
            sum_ratio_when_pos += ub_joint / ub_naive;
            ++count_pos_naive;
        }
    }

    const double pct_strict = 100.0 * static_cast<double>(strictly_tighter_count) / static_cast<double>(kTrials);
    const double avg_masks = static_cast<double>(total_feasible_masks) / static_cast<double>(kTrials);
    const double avg_ratio = (count_pos_naive > 0) ? (sum_ratio_when_pos / count_pos_naive) : 1.0;

    std::printf("  %d trials: FN_joint=%d, FN_naive=%d, UB_joint<=UB_naive=%d/%d (%.1f%%), strictly_tighter=%d (%.1f%%), avg_masks=%.2f/16, avg_ratio=%.3fx\n",
                kTrials, fn_joint, fn_naive, le_naive_count, kTrials,
                100.0 * le_naive_count / kTrials,
                strictly_tighter_count, pct_strict, avg_masks, avg_ratio);

    CHECK(fn_joint == 0);
    CHECK(fn_naive == 0);
    CHECK(le_naive_count == kTrials);
    CHECK(strictly_tighter_count >= 4000); // >= 40%
    CHECK(avg_masks < 16.0);

    // Fail-closed checks
    {
        float d[4] = {0, 0, 0, 0};
        float qn[4] = {1, 1, 1, 1};
        float w[4] = {1, -1, 1, -1};
        float qv[4][128]{};
        CHECK(std::isinf(SplitOrvqCertPruner::signed_relu_joint_upper_bound_feasible(
            d, qn, w, -0.1f, qv)));
        CHECK(std::isinf(SplitOrvqCertPruner::signed_relu_joint_upper_bound_feasible(
            d, qn, w, std::numeric_limits<float>::quiet_NaN(), qv)));
        CHECK(std::isinf(SplitOrvqCertPruner::signed_relu_joint_upper_bound_feasible(
            d, qn, w, 1.0f, nullptr)));
    }
}

// ============================================================================
// Test F (W7-22 Upgrade C): CausalContentBucketScreener (P6, 4096 tok / 64 bkt)
// ============================================================================
void test_causal_content_bucket_screener() {
    std::printf("--- Upgrade C: CausalContentBucketScreener (4096 tok / 64 buckets) ---\n");

    constexpr size_t kNumTokens = 4096;
    constexpr size_t kNumBuckets = 64;
    constexpr size_t kTopK = 16;

    CHECK(CausalContentBucketScreener::recommended_bucket_count(kNumTokens) == kNumBuckets);

    std::mt19937 rng(0xC0006464u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> wd(-1.5f, 1.5f);

    // Build 64 well-separated content cluster centers
    std::vector<CausalContentBucketScreener::KeyVec> centers(kNumBuckets);
    for (size_t c = 0; c < kNumBuckets; ++c) {
        for (size_t d = 0; d < 128; ++d) {
            centers[c][d] = nd(rng) * 0.6f;
        }
    }

    // Generate 4096 tokens cycling across clusters so early prefixes cover all clusters
    std::vector<CausalContentBucketScreener::KeyVec> keys(kNumTokens);
    for (size_t t = 0; t < kNumTokens; ++t) {
        const auto& ctr = centers[t % kNumBuckets];
        for (size_t d = 0; d < 128; ++d) {
            keys[t][d] = ctr[d] + nd(rng) * 0.025f;
        }
    }

    // Screener 1: Online causal seeding (zero future knowledge even in centroids)
    CausalContentBucketScreener screener(kNumBuckets);
    // Screener 2: Explicit pre-initialized centroids
    CausalContentBucketScreener screener_fixed(kNumBuckets);
    screener_fixed.init_centroids(centers);

    const std::vector<uint32_t> query_ts = {64u, 512u, 1024u, 2048u, 4095u};
    int fn_total = 0;
    int future_leaks = 0;
    int mutability_leaks = 0;
    double skip_sum = 0.0;
    int query_count = 0;

    // Insert progressively and verify future invariance at each checkpoint!
    size_t inserted_up_to = 0;
    for (uint32_t t_q : query_ts) {
        while (inserted_up_to <= static_cast<size_t>(t_q)) {
            screener.insert(static_cast<uint32_t>(inserted_up_to), keys[inserted_up_to]);
            screener_fixed.insert(static_cast<uint32_t>(inserted_up_to), keys[inserted_up_to]);
            ++inserted_up_to;
        }

        // Test 5 mixed-sign queries at this t_q
        for (int qi = 0; qi < 5; ++qi) {
            CausalContentBucketScreener::QueryVec q{};
            CausalContentBucketScreener::WeightVec w{};
            const auto& target_ctr = centers[(t_q + qi * 13) % kNumBuckets];
            for (size_t h = 0; h < 4; ++h) {
                w[h] = wd(rng);
                if (h == 0) w[h] = std::abs(w[h]) + 0.5f;
                if (h == 1) w[h] = -(std::abs(w[h]) + 0.5f);
                const float sign = (h == 1) ? -0.5f : 0.8f;
                for (size_t d = 0; d < 128; ++d) {
                    q[h][d] = sign * target_ctr[d] + nd(rng) * 0.08f;
                }
            }

            // Brute-force exact causal Top-K over [0, t_q]
            std::vector<CausalContentBucketScreener::ScoredToken> bf;
            bf.reserve(static_cast<size_t>(t_q) + 1);
            for (uint32_t t = 0; t <= t_q; ++t) {
                bf.push_back({t, CausalContentBucketScreener::exact_relu_score(q, w, keys[t])});
            }
            std::sort(bf.begin(), bf.end(), [](const auto& a, const auto& b) {
                return (a.score != b.score) ? (a.score > b.score) : (a.token_id < b.token_id);
            });
            if (bf.size() > kTopK) bf.resize(kTopK);

            std::vector<CausalContentBucketScreener::ScoredToken> got;
            CausalContentBucketScreener::QueryStats st{};
            screener.query_topk(t_q, kTopK, q, w, got, &st);

            // Check 0 future leakage
            for (const auto& item : got) {
                if (item.token_id > t_q) ++future_leaks;
            }
            // Check 0 FN vs brute force
            CHECK(got.size() == bf.size());
            std::unordered_set<uint32_t> got_ids;
            for (const auto& item : got) got_ids.insert(item.token_id);
            for (const auto& ref : bf) {
                if (!got_ids.contains(ref.token_id)) {
                    ++fn_total;
                }
            }

            // Also verify fixed-centroid screener parity
            std::vector<CausalContentBucketScreener::ScoredToken> got_fixed;
            screener_fixed.query_topk(t_q, kTopK, q, w, got_fixed, nullptr);
            CHECK(got_fixed.size() == bf.size());
            for (size_t k = 0; k < bf.size(); ++k) {
                if (got_fixed[k].token_id != bf[k].token_id) ++fn_total;
            }

            skip_sum += st.bucket_skip_ratio();
            ++query_count;
        }
    }

    // Verify strictly zero future leakage under future insertion:
    // Query t_q=600 BEFORE and AFTER inserting 3495 extra future tokens.
    {
        CausalContentBucketScreener s_past(kNumBuckets);
        for (uint32_t t = 0; t <= 600; ++t) {
            s_past.insert(t, keys[t]);
        }
        CausalContentBucketScreener::QueryVec q{};
        CausalContentBucketScreener::WeightVec w = {1.2f, -0.7f, 0.5f, -0.4f};
        for (size_t h = 0; h < 4; ++h) {
            for (size_t d = 0; d < 128; ++d) {
                q[h][d] = centers[(h * 7) % kNumBuckets][d] + nd(rng) * 0.05f;
            }
        }
        std::vector<CausalContentBucketScreener::ScoredToken> before, after;
        CausalContentBucketScreener::QueryStats st_before{}, st_after{};
        s_past.query_topk(600u, kTopK, q, w, before, &st_before);

        for (uint32_t t = 601; t < kNumTokens; ++t) {
            s_past.insert(t, keys[t]);
        }
        s_past.query_topk(600u, kTopK, q, w, after, &st_after);

        if (before.size() != after.size() ||
            st_before.buckets_skipped != st_after.buckets_skipped ||
            st_before.keys_scanned != st_after.keys_scanned) {
            ++mutability_leaks;
        } else {
            for (size_t i = 0; i < before.size(); ++i) {
                if (before[i].token_id != after[i].token_id ||
                    before[i].score != after[i].score) {
                    ++mutability_leaks;
                    break;
                }
            }
        }
    }

    // Verify out-of-order insertion matches brute-force causal Top-K
    {
        CausalContentBucketScreener s_ooo(16);
        std::vector<uint32_t> order;
        for (uint32_t t = 0; t < 256; ++t) order.push_back(t);
        std::shuffle(order.begin(), order.end(), rng);
        for (uint32_t t : order) s_ooo.insert(t, keys[t]);

        CausalContentBucketScreener::QueryVec q{};
        CausalContentBucketScreener::WeightVec w = {1.0f, -1.0f, 0.5f, -0.3f};
        for (size_t h = 0; h < 4; ++h) {
            for (size_t d = 0; d < 128; ++d) q[h][d] = nd(rng) * 0.2f;
        }
        std::vector<CausalContentBucketScreener::ScoredToken> got;
        s_ooo.query_topk(127u, 8, q, w, got, nullptr);
        for (const auto& item : got) {
            if (item.token_id > 127u) ++future_leaks;
        }
        std::vector<CausalContentBucketScreener::ScoredToken> bf;
        for (uint32_t t = 0; t <= 127u; ++t) {
            bf.push_back({t, CausalContentBucketScreener::exact_relu_score(q, w, keys[t])});
        }
        std::sort(bf.begin(), bf.end(), [](const auto& a, const auto& b) {
            return (a.score != b.score) ? (a.score > b.score) : (a.token_id < b.token_id);
        });
        bf.resize(8);
        CHECK(got.size() == bf.size());
        for (size_t i = 0; i < bf.size(); ++i) {
            if (got[i].token_id != bf[i].token_id) ++fn_total;
        }
    }

    const double avg_skip = skip_sum / static_cast<double>(query_count);
    std::printf("  Causal screener (4096 tok / 64 bkt, %d queries): FN=%d, future_leaks=%d, mutability_leaks=%d, avg_bucket_skip=%.1f%%\n",
                query_count, fn_total, future_leaks, mutability_leaks, avg_skip * 100.0);

    CHECK(fn_total == 0);
    CHECK(future_leaks == 0);
    CHECK(mutability_leaks == 0);
    CHECK(avg_skip >= 0.50);
}

// ============================================================================
// Test G (R12-1 Opus 5.6 GO #1): Feasible Band Max-Min Joint Signed-ReLU Bound
// ============================================================================
void test_feasible_band_max_min() {
    std::printf("--- R12-1 GO #1: Feasible Band Max-Min Signed-ReLU Bound ---\n");

    // Helper: legacy max-over-all-feasible-masks bound (for strict <= comparison).
    auto legacy_max_ub = [](const float d[4], const float q_norm[4], const float w[4],
                            float r_bound, const float q_vecs[4][128], float k_hat_norm) -> double {
        constexpr double kGuard = 1.0 + 1e-13;
        uint32_t forced = 0u;
        std::array<uint32_t, 4> ambig{};
        size_t n_ambig = 0;
        std::array<double, 4> eps_h{};
        for (size_t h = 0; h < 4; ++h) {
            eps_h[h] = SplitOrvqCertPruner::kGamma128 * static_cast<double>(q_norm[h]) * static_cast<double>(k_hat_norm);
            const double dh = (static_cast<double>(r_bound) * static_cast<double>(q_norm[h]) + eps_h[h]) * kGuard;
            if (static_cast<double>(d[h]) + dh <= 0.0) {
                // forced 0
            } else if (static_cast<double>(d[h]) - dh >= 0.0) {
                forced |= (1u << h);
            } else {
                ambig[n_ambig++] = static_cast<uint32_t>(h);
            }
        }
        double best = -std::numeric_limits<double>::infinity();
        const uint32_t n_masks = 1u << n_ambig;
        for (uint32_t c = 0; c < n_masks; ++c) {
            uint32_t mask = forced;
            for (size_t i = 0; i < n_ambig; ++i) {
                if ((c >> i) & 1u) mask |= (1u << ambig[i]);
            }
            double lin = 0.0, abs_lin = 0.0, eps = 0.0;
            std::array<double, 128> wq{};
            for (size_t h = 0; h < 4; ++h) {
                if (!((mask >> h) & 1u)) continue;
                const double t = static_cast<double>(w[h]) * static_cast<double>(d[h]);
                lin += t;
                abs_lin += std::abs(t);
                eps += std::abs(static_cast<double>(w[h])) * eps_h[h];
                for (size_t i = 0; i < 128; ++i) wq[i] += static_cast<double>(w[h]) * static_cast<double>(q_vecs[h][i]);
            }
            double wq2 = 0.0;
            for (size_t i = 0; i < 128; ++i) wq2 += wq[i] * wq[i];
            const double ub = lin + (static_cast<double>(r_bound) * std::sqrt(wq2) + eps) * kGuard + abs_lin * 1e-14;
            if (ub > best) best = ub;
        }
        if (std::isfinite(best)) best = std::nextafter(best, std::numeric_limits<double>::infinity());
        return best;
    };

    std::mt19937 rng(0x1201A001u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> wd(-2.0f, 2.0f);
    std::uniform_real_distribution<float> rd(0.05f, 1.2f);

    using B4 = SplitOrvqCertPruner::SpectralBand4Layout;
    constexpr int kTrials = 10000;
    int fn_scalar = 0, fn_band = 0;
    int le_legacy = 0, strictly_tighter_legacy = 0;
    int le_band_per_head = 0, eval_over_16 = 0;
    int all_neg_ok = 0, all_neg_count = 0;
    int band_tighter_than_scalar = 0;

    for (int t = 0; t < kTrials; ++t) {
        float q_vecs[4][128]{};
        float q_norm[4]{};
        float w[4]{};
        float d[4]{};
        std::array<float, 128> k_hat{}, k_res{}, k_true{};
        for (size_t i = 0; i < 128; ++i) {
            k_hat[i] = (t % 50 == 0) ? 0.0f : (nd(rng) * 0.15f);
            // Anisotropic residuals on odd trials (band 0 large, band 3 tiny)
            const float band_scale = (t % 2 == 1)
                ? (i < 3 ? 0.8f : (i < 12 ? 0.2f : (i < 40 ? 0.05f : 0.005f)))
                : 0.05f;
            k_res[i] = nd(rng) * band_scale;
            k_true[i] = k_hat[i] + k_res[i];
        }
        std::array<float, 128> res{};
        for (size_t i = 0; i < 128; ++i) res[i] = k_true[i] - k_hat[i];
        const auto r_b4 = B4::compute_band_residual_norms(res, /*apply_fp8_ceil=*/true);
        double r_sq = 0.0;
        for (size_t b = 0; b < 4; ++b) r_sq += static_cast<double>(r_b4[b]) * static_cast<double>(r_b4[b]);
        const float r_bound = std::nextafter(static_cast<float>(std::sqrt(r_sq)),
                                             std::numeric_limits<float>::infinity());

        const bool force_all_neg = (t % 25 == 0);
        for (size_t h = 0; h < 4; ++h) {
            w[h] = force_all_neg ? -std::abs(wd(rng)) - 0.1f : wd(rng);
            double q2 = 0.0;
            for (size_t i = 0; i < 128; ++i) {
                q_vecs[h][i] = nd(rng) * 0.15f;
                q2 += static_cast<double>(q_vecs[h][i]) * static_cast<double>(q_vecs[h][i]);
            }
            float qn = static_cast<float>(std::sqrt(q2));
            if (static_cast<double>(qn) < std::sqrt(q2)) qn = std::nextafter(qn, std::numeric_limits<float>::infinity());
            q_norm[h] = qn;
        }

        double s_true = 0.0;
        SplitOrvqCertPruner::QueryVec q_arr{};
        SplitOrvqCertPruner::WeightVec w_arr{};
        SplitOrvqCertPruner::ScoreVec d_arr{};
        for (size_t h = 0; h < 4; ++h) {
            double dh = 0.0, dt = 0.0;
            for (size_t i = 0; i < 128; ++i) {
                q_arr[h][i] = q_vecs[h][i];
                dh += static_cast<double>(q_vecs[h][i]) * static_cast<double>(k_hat[i]);
                dt += static_cast<double>(q_vecs[h][i]) * static_cast<double>(k_true[i]);
            }
            d[h] = static_cast<float>(dh);
            d_arr[h] = d[h];
            w_arr[h] = w[h];
            s_true += static_cast<double>(w[h]) * relu(dt);
        }
        const float khat_n = std::nextafter(static_cast<float>(norm_f32(k_hat)),
                                            std::numeric_limits<float>::infinity());

        int eval_s = 0, eval_b = 0;
        const double ub_mm = SplitOrvqCertPruner::signed_relu_joint_upper_bound_feasible(
            d, q_norm, w, r_bound, q_vecs, khat_n, &eval_s);
        const double ub_leg = legacy_max_ub(d, q_norm, w, r_bound, q_vecs, khat_n);
        const double ub_band_mm = SplitOrvqCertPruner::signed_relu_joint_band_upper_bound_feasible<4>(
            d, q_norm, w, r_b4, B4::kBandBounds, q_vecs, khat_n, &eval_b);
        const double ub_b4_ph = B4::compute_certified_upper_bound(q_arr, w_arr, d_arr, r_b4, khat_n);

        if (ub_mm < s_true) ++fn_scalar;
        if (ub_band_mm < s_true) ++fn_band;
        if (ub_mm <= ub_leg) ++le_legacy;
        if (ub_mm < ub_leg) ++strictly_tighter_legacy;
        if (ub_band_mm <= ub_b4_ph) ++le_band_per_head;
        if (eval_s > 16 || eval_b > 16) ++eval_over_16;
        if (ub_band_mm < ub_mm) ++band_tighter_than_scalar;
        if (force_all_neg) {
            ++all_neg_count;
            if (ub_mm <= 1e-12 && ub_band_mm <= 1e-12) ++all_neg_ok;
        }
    }

    std::printf("  %d trials: FN_scalar=%d, FN_band=%d, UB_mm<=legacy=%d/%d, strictly_tighter=%d, "
                "band<=per_head=%d/%d, band<scalar=%d, eval>16=%d, all_neg<=0=%d/%d\n",
                kTrials, fn_scalar, fn_band, le_legacy, kTrials, strictly_tighter_legacy,
                le_band_per_head, kTrials, band_tighter_than_scalar, eval_over_16,
                all_neg_ok, all_neg_count);

    CHECK(fn_scalar == 0);
    CHECK(fn_band == 0);
    CHECK(le_legacy == kTrials);
    CHECK(strictly_tighter_legacy > 2000);
    CHECK(le_band_per_head == kTrials);
    CHECK(band_tighter_than_scalar > 1000);
    CHECK(eval_over_16 == 0);
    CHECK(all_neg_ok == all_neg_count);

    // Fail-closed checks for band overload
    {
        float d[4]{}, qn[4] = {1, 1, 1, 1}, w[4] = {1, -1, 1, -1}, qv[4][128]{};
        std::array<float, 4> bad_r = {0.1f, -0.1f, 0.1f, 0.1f};
        std::array<float, 4> ok_r = {0.1f, 0.1f, 0.1f, 0.1f};
        std::array<size_t, 5> bad_bounds = {0, 3, 12, 40, 127};
        CHECK(std::isinf(SplitOrvqCertPruner::signed_relu_joint_band_upper_bound_feasible<4>(
            d, qn, w, bad_r, B4::kBandBounds, qv)));
        CHECK(std::isinf(SplitOrvqCertPruner::signed_relu_joint_band_upper_bound_feasible<4>(
            d, qn, w, ok_r, bad_bounds, qv)));
        CHECK(std::isinf(SplitOrvqCertPruner::signed_relu_joint_band_upper_bound_feasible<4>(
            d, qn, w, ok_r, B4::kBandBounds, nullptr)));
    }
}

// ============================================================================
// Test H (R12-1 Opus 5.6 GO #2): SpectralBand3Layout {16,8,104} Exact 63b
// ============================================================================
void test_spectral_band3_63b_layout() {
    std::printf("--- R12-1 GO #2: SpectralBand3Layout {16,8,104} exact 63-bit ---\n");
    using B3 = SplitOrvqCertPruner::SpectralBand3Layout;
    CHECK(B3::is_valid());
    CHECK(B3::kBandWidths == (std::array<size_t, 3>{16, 8, 104}));
    CHECK(B3::kBandBounds == (std::array<size_t, 4>{0, 16, 24, 128}));
    CHECK(B3::kNumCodebooks == 6);
    CHECK(B3::kBitsPerCodebook == 8);
    CHECK(B3::kCodebookIndexBits == 48);
    CHECK(B3::kMetaBits == 15);
    CHECK(B3::kTotalBits == 63);
    // Legacy B=3 layout untouched
    CHECK(SplitOrvqCertPruner::kBandBounds == (std::array<size_t, 4>{0, 16, 48, 128}));

    std::mt19937 rng(0xB30063B0u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> wd(-2.0f, 2.0f);
    constexpr int kTrials = 5000;
    int fn_fp8 = 0, fn_raw = 0, fn_mm = 0;
    for (int t = 0; t < kTrials; ++t) {
        SplitOrvqCertPruner::QueryVec q{};
        SplitOrvqCertPruner::WeightVec w{};
        std::array<float, 128> k_hat{}, k_res{}, k_true{};
        for (size_t d = 0; d < 128; ++d) {
            k_hat[d] = nd(rng) * 0.2f;
            k_res[d] = nd(rng) * 0.04f;
            k_true[d] = k_hat[d] + k_res[d];
        }
        const auto r_fp8 = B3::compute_band_residual_norms(k_res, true);
        const auto r_raw = B3::compute_band_residual_norms(k_res, false);
        SplitOrvqCertPruner::ScoreVec d_hat{};
        float q_norm[4]{}, q_raw[4][128]{}, w_raw[4]{};
        double s_true = 0.0;
        for (size_t h = 0; h < 4; ++h) {
            w[h] = wd(rng);
            w_raw[h] = w[h];
            for (size_t d = 0; d < 128; ++d) {
                q[h][d] = nd(rng) * 0.2f;
                q_raw[h][d] = q[h][d];
            }
            q_norm[h] = std::nextafter(static_cast<float>(norm_f32(q[h])),
                                       std::numeric_limits<float>::infinity());
            d_hat[h] = static_cast<float>(dot_f32(q[h], k_hat));
            s_true += static_cast<double>(w[h]) * relu(dot_f32(q[h], k_true));
        }
        const float khat_n = std::nextafter(static_cast<float>(norm_f32(k_hat)),
                                            std::numeric_limits<float>::infinity());
        if (B3::compute_certified_upper_bound(q, w, d_hat, r_fp8, khat_n) < s_true) ++fn_fp8;
        if (B3::compute_certified_upper_bound(q, w, d_hat, r_raw, khat_n) < s_true) ++fn_raw;
        if (SplitOrvqCertPruner::signed_relu_joint_band_upper_bound_feasible<3>(
                d_hat.data(), q_norm, w_raw, r_fp8, B3::kBandBounds, q_raw, khat_n) < s_true) {
            ++fn_mm;
        }
    }
    std::printf("  3-band 63b UB (%d trials): FN_fp8=%d, FN_raw=%d, FN_maxmin=%d\n",
                kTrials, fn_fp8, fn_raw, fn_mm);
    CHECK(fn_fp8 == 0);
    CHECK(fn_raw == 0);
    CHECK(fn_mm == 0);
}

// ============================================================================
// Test I (R12-1 Opus 5.6): BetaBinomialEValue (legacy a=0.5 & early-stop a=0.2)
// ============================================================================
void test_beta_binomial_e_value() {
    std::printf("--- R12-1: BetaBinomialEValue (a=0.5 legacy vs a=0.2 6:0 early stop) ---\n");
    CHECK(BetaBinomialEValue::kDefaultAlpha == 0.5);
    CHECK(BetaBinomialEValue::kEarlyStopAlpha == 0.2);

    const double e60_legacy = BetaBinomialEValue::compute_e_value(6, 0); // default a=0.5
    const double e60_fast   = BetaBinomialEValue::compute_e_value(6, 0, BetaBinomialEValue::kEarlyStopAlpha);
    const double e50_fast   = BetaBinomialEValue::compute_e_value(5, 0, BetaBinomialEValue::kEarlyStopAlpha);
    std::printf("  6:0 E(a=0.5)=%.4f (<20), 6:0 E(a=0.2)=%.4f (>=20), 5:0 E(a=0.2)=%.4f (<20)\n",
                e60_legacy, e60_fast, e50_fast);

    CHECK(std::abs(e60_legacy - 14.4375) < 1e-4);
    CHECK(e60_legacy < 20.0);
    CHECK(!BetaBinomialEValue::should_early_stop(6, 0));

    CHECK(std::abs(e60_fast - 21.7516339869) < 1e-4);
    CHECK(e60_fast >= 20.0);
    CHECK(BetaBinomialEValue::should_early_stop(6, 0, 0.2));
    CHECK(e50_fast < 20.0);
    CHECK(!BetaBinomialEValue::should_early_stop(5, 0, 0.2));

    // Stateful observe() check
    BetaBinomialEValue gate_legacy;
    BetaBinomialEValue gate_fast(BetaBinomialEValue::kEarlyStopAlpha);
    for (int i = 0; i < 5; ++i) {
        CHECK(!gate_legacy.observe(true));
        CHECK(!gate_fast.observe(true));
    }
    CHECK(!gate_legacy.observe(true));
    CHECK(gate_fast.observe(true)); // exact 6th win triggers early stop
    CHECK(gate_fast.early_stopped() && gate_fast.wins() == 6 && gate_fast.losses() == 0);
    gate_fast.reset();
    CHECK(!gate_fast.early_stopped() && gate_fast.wins() == 0 && gate_fast.e_value() == 1.0);

    // Fail-closed invalid parameters
    CHECK(!BetaBinomialEValue::should_early_stop(10, 0, 0.0));
    CHECK(!BetaBinomialEValue::should_early_stop(10, 0, -0.2));
    CHECK(!BetaBinomialEValue::should_early_stop(10, 0, 0.2, 0.0));
    CHECK(!BetaBinomialEValue::should_early_stop(10, 0, 0.2, 20.0, 0.0));
    CHECK(!BetaBinomialEValue::should_early_stop(10, 0, 0.2, 20.0, 1.0));
    CHECK(BetaBinomialEValue::compute_e_value(6, 0, std::numeric_limits<double>::quiet_NaN()) == 0.0);
}

} // namespace

int main() {
    test_successor_injection_tracker();
    test_sid_cache_working_set();
    test_split_orvq_cert_pruner();
    test_spectral_band4_layout();
    test_signed_relu_joint_feasible();
    test_causal_content_bucket_screener();
    test_feasible_band_max_min();
    test_spectral_band3_63b_layout();
    test_beta_binomial_e_value();

    std::printf("\nSUMMARY: %d passed, %d failed\n", g_checks_passed, g_checks_failed);
    return (g_checks_failed == 0) ? 0 : 1;
}
