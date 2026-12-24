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

} // namespace

int main() {
    test_successor_injection_tracker();
    test_sid_cache_working_set();
    test_split_orvq_cert_pruner();

    std::printf("\nSUMMARY: %d passed, %d failed\n", g_checks_passed, g_checks_failed);
    return (g_checks_failed == 0) ? 0 : 1;
}
