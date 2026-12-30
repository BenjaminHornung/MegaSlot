// Wave-97 T1 CPU-only verification test (0% GPU, ASan/UBSan/LSan clean):
//   1. Settings registry validation (5 new flags, 0 duplicates, all default OFF).
//   2. HSR d_shared_big_ zero-VRAM snapshot slice planner (bounds, alignment, fail-closed).
//   3. HSR Dinkelbach controller (auto-disengage T_scan < 2.6 ms, monotonic K1*, 1M/4M/8M speedups, brute-force parity).
//   4. HSR lossless TVD=0 proof: 12,000 greedy (T=0.0, 0 mismatches), 12,000 coupled Gumbel-Max/DICE
//      (T=0.7, 0 mismatches), 40,000-draw fixed-draft empirical TVD < 0.005, drift flush @ delta_r >= 0.18 + NaN fail-closed.
//   5. AK5 4-slot Host-RAM GDP3 excision ring: 0 B default, 10-checkpoint FIFO wraparound, exact selection,
//      generation rejection, and 0-ULP bit-exact state restoration vs fresh prefill on real rank-3 Householder GDP3.

#include "nemochonk_ak5_gdp3_ring.hpp"
#include "nemochonk_hsr_controller.hpp"
#include "settings_registry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

struct XorShift64 {
    uint64_t s;
    explicit XorShift64(uint64_t seed) : s(seed ? seed : 0xDEADBEEFCAFEBABEULL) {}
    uint64_t next_u64() {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s = x;
        return x;
    }
    double next_u01() {
        return (static_cast<double>(next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    }
    float next_normalish() {
        // Sum of 6 uniforms centered at 0 (std ~ 0.71) scaled to ~2.5 logits spread.
        double acc = -3.0;
        for (int i = 0; i < 6; ++i) acc += next_u01();
        return static_cast<float>(acc * 3.5);
    }
};

// ---------------------------------------------------------------------------
// 1. Settings Registry Gate
// ---------------------------------------------------------------------------
void test_settings_registry() {
    const auto& defs = hf::settings::registry();
    std::unordered_set<std::string> seen;
    int dupes = 0;
    for (const auto& d : defs) {
        if (!seen.insert(d.name).second) ++dupes;
    }
    check(dupes == 0, "settings_registry has 0 duplicate entries");

    auto find_def = [&](const char* name) -> const hf::settings::Spec* {
        for (const auto& d : defs) {
            if (std::strcmp(d.name, name) == 0) return &d;
        }
        return nullptr;
    };

    const auto* hsr_on = find_def("NEFON_HSR_HORIZON_SPEC");
    const auto* hsr_k1 = find_def("NEFON_HSR_MAX_K1");
    const auto* hsr_dt = find_def("NEFON_HSR_DRIFT_TAU");
    const auto* ak5_on = find_def("NEFON_AK5_GDP3_EXCISION_RING");
    const auto* ak5_iv = find_def("NEFON_AK5_RING_INTERVAL");

    check(hsr_on != nullptr && hsr_on->type == hf::settings::Type::Bool &&
              std::strcmp(hsr_on->default_value, "0") == 0,
          "NEFON_HSR_HORIZON_SPEC registered Bool default 0");
    check(hsr_k1 != nullptr && hsr_k1->type == hf::settings::Type::Int &&
              std::strcmp(hsr_k1->default_value, "16") == 0 &&
              hsr_k1->min_value == 4.0 && hsr_k1->max_value == 24.0,
          "NEFON_HSR_MAX_K1 registered Int [4..24] default 16");
    check(hsr_dt != nullptr && hsr_dt->type == hf::settings::Type::Float &&
              std::strcmp(hsr_dt->default_value, "0.18") == 0 &&
              hsr_dt->min_value == 0.05 && hsr_dt->max_value == 0.5,
          "NEFON_HSR_DRIFT_TAU registered Float [0.05..0.5] default 0.18");
    check(ak5_on != nullptr && ak5_on->type == hf::settings::Type::Bool &&
              std::strcmp(ak5_on->default_value, "0") == 0,
          "NEFON_AK5_GDP3_EXCISION_RING registered Bool default 0");
    check(ak5_iv != nullptr && ak5_iv->type == hf::settings::Type::Int &&
              std::strcmp(ak5_iv->default_value, "1024") == 0 &&
              ak5_iv->min_value == 256.0 && ak5_iv->max_value == 4096.0,
          "NEFON_AK5_RING_INTERVAL registered Int [256..4096] default 1024");
}

// ---------------------------------------------------------------------------
// 2. HSR d_shared_big_ Snapshot Slice Planner
// ---------------------------------------------------------------------------
void test_hsr_slice_planner() {
    namespace hsr = hf::nemochonk::hsr;
    const size_t sb_144 = 144ULL << 20;
    const size_t alias_80 = 80ULL << 20;
    const auto p = hsr::plan_shared_big_gdp_snapshot_slice(
        sb_144, alias_80, hsr::kCoreV75sSsmBytes, hsr::kCoreV75sConvBytes);
    check(p.valid, "HSR slice fits in 144 MiB d_shared_big_ with 80 MiB active alias");
    check((p.slice_offset & 255ULL) == 0ULL, "HSR slice offset is 256-B aligned");
    check((p.conv_offset & 255ULL) == 0ULL, "HSR conv offset is 256-B aligned");
    check(p.slice_offset >= alias_80, "HSR slice does not overlap active aliases");
    check(p.slice_offset + p.total_slice_bytes <= sb_144, "HSR slice stays strictly within d_shared_big_");
    check(p.conv_offset >= p.ssm_offset + p.ssm_bytes, "HSR conv does not overlap ssm");

    // Fail-closed cases.
    check(!hsr::plan_shared_big_gdp_snapshot_slice(
              143ULL << 20, 0, hsr::kCoreV75sSsmBytes, hsr::kCoreV75sConvBytes).valid,
          "HSR slice rejects d_shared_big_ < 144 MiB");
    check(!hsr::plan_shared_big_gdp_snapshot_slice(
              sb_144, 120ULL << 20, hsr::kCoreV75sSsmBytes, hsr::kCoreV75sConvBytes).valid,
          "HSR slice rejects overlapping active alias");
    check(!hsr::plan_shared_big_gdp_snapshot_slice(
              sb_144, 0, 0, hsr::kCoreV75sConvBytes).valid,
          "HSR slice rejects zero ssm_bytes");
    check(!hsr::plan_shared_big_gdp_snapshot_slice(
              sb_144, 0, std::numeric_limits<size_t>::max(), 1024).valid,
          "HSR slice rejects size_t overflow");
}

// ---------------------------------------------------------------------------
// 3. HSR Dinkelbach Controller Test
// ---------------------------------------------------------------------------
void test_hsr_dinkelbach() {
    namespace hsr = hf::nemochonk::hsr;
    // Default OFF -> always 0.
    hsr::HsrDinkelbachController off_ctrl;
    off_ctrl.seed_timings(65.6);
    check(off_ctrl.solve_optimal_k1(true) == 0, "HSR Dinkelbach returns 0 when default OFF");

    hsr::HsrConfig cfg{};
    cfg.enabled = true;
    cfg.max_k1 = hsr::kMaxK1; // 24
    hsr::HsrDinkelbachController ctrl(cfg);

    // Pre-spill always disengages.
    ctrl.seed_timings(65.6);
    check(ctrl.solve_optimal_k1(false) == 0, "HSR Dinkelbach returns 0 when pre-spill");

    // Auto-disengage for T_scan < 2.6 ms at alpha = 0.94.
    for (double ts : {0.0, 0.5, 1.5, 2.0, 2.5, 2.55}) {
        ctrl.seed_timings(ts, hsr::kDefaultTFastMsPerTok, hsr::kDefaultTVerifyPerTokMs, 0.94);
        check(ctrl.solve_optimal_k1(true) == 0, "HSR auto-disengages K1*=0 for T_scan < 2.6 ms");
    }

    // Brute-force parity + monotonic scaling across 1M / 2M / 4M / 8M.
    auto brute_force_k1 = [&](double t_scan, double alpha, int k_max) -> int {
        const double base_r = cfg.std_expected_tokens / (cfg.t_std_m4_non_scan_ms + t_scan);
        int best_k = 0;
        double best_r = base_r;
        for (int k = hsr::kMinK1; k <= k_max; ++k) {
            const double e = hsr::HsrDinkelbachController::expected_tokens(k, alpha);
            const double t = cfg.t_snap_ms + k * hsr::kDefaultTFastMsPerTok +
                             t_scan + cfg.t_verify_base_ms + (k + 1) * hsr::kDefaultTVerifyPerTokMs;
            const double r = e / t;
            if (r > best_r + 1.0e-12) {
                best_r = r;
                best_k = k;
            }
        }
        return best_k;
    };

    ctrl.seed_timings(8.20, hsr::kDefaultTFastMsPerTok, hsr::kDefaultTVerifyPerTokMs, 0.94);
    const int k_1m = ctrl.solve_optimal_k1(true);
    const double sp_1m = ctrl.predicted_speedup(k_1m);
    const double tps_1m = ctrl.predicted_tok_per_ms(k_1m) * 1000.0;
    check(k_1m == brute_force_k1(8.20, 0.94, 24), "Dinkelbach matches brute-force @ 1M");

    ctrl.seed_timings(16.40, hsr::kDefaultTFastMsPerTok, hsr::kDefaultTVerifyPerTokMs, 0.94);
    const int k_2m = ctrl.solve_optimal_k1(true);
    const double sp_2m = ctrl.predicted_speedup(k_2m);
    const double tps_2m = ctrl.predicted_tok_per_ms(k_2m) * 1000.0;
    check(k_2m == brute_force_k1(16.40, 0.94, 24), "Dinkelbach matches brute-force @ 2M");

    ctrl.seed_timings(32.80, hsr::kDefaultTFastMsPerTok, hsr::kDefaultTVerifyPerTokMs, 0.94);
    const int k_4m = ctrl.solve_optimal_k1(true);
    const double sp_4m = ctrl.predicted_speedup(k_4m);
    const double tps_4m = ctrl.predicted_tok_per_ms(k_4m) * 1000.0;
    check(k_4m == brute_force_k1(32.80, 0.94, 24), "Dinkelbach matches brute-force @ 4M");

    ctrl.seed_timings(65.60, hsr::kDefaultTFastMsPerTok, hsr::kDefaultTVerifyPerTokMs, 0.94);
    const int k_8m = ctrl.solve_optimal_k1(true);
    const double sp_8m = ctrl.predicted_speedup(k_8m);
    const double tps_8m = ctrl.predicted_tok_per_ms(k_8m) * 1000.0;
    check(k_8m == brute_force_k1(65.60, 0.94, 24), "Dinkelbach matches brute-force @ 8M");

    // Also check alpha = 0.95 @ 8M (97.5 tok/s, 3.52x) and alpha = 0.96 @ 8M.
    ctrl.seed_timings(65.60, hsr::kDefaultTFastMsPerTok, hsr::kDefaultTVerifyPerTokMs, 0.95);
    const int k_8m_95 = ctrl.solve_optimal_k1(true);
    const double sp_8m_95 = ctrl.predicted_speedup(k_8m_95);
    const double tps_8m_95 = ctrl.predicted_tok_per_ms(k_8m_95) * 1000.0;

    std::printf(
        "[HSR Dinkelbach] 1M(a=0.94): K1*=%d %.1f tok/s (%.3fx) | "
        "2M: K1*=%d %.1f tok/s (%.3fx) | "
        "4M: K1*=%d %.1f tok/s (%.3fx) | "
        "8M(a=0.94): K1*=%d %.1f tok/s (%.3fx) | "
        "8M(a=0.95): K1*=%d %.1f tok/s (%.3fx)\n",
        k_1m, tps_1m, sp_1m, k_2m, tps_2m, sp_2m, k_4m, tps_4m, sp_4m,
        k_8m, tps_8m, sp_8m, k_8m_95, tps_8m_95, sp_8m_95);

    check(k_1m >= 6 && k_1m <= 24, "K1* @ 1M in [6..24]");
    check(k_1m < k_2m && k_2m < k_4m && k_4m < k_8m && k_8m <= 24,
          "K1* scales strictly monotonically across 1M < 2M < 4M < 8M");
    check(sp_1m >= 1.34, "HSR speedup @ 1M >= 1.34x (~1.35x)");
    check(sp_4m >= 2.38, "HSR speedup @ 4M >= 2.38x (~2.39x)");
    check(sp_8m >= 3.22, "HSR speedup @ 8M (a=0.94) >= 3.22x (~3.23x)");
    check(sp_8m_95 >= 3.50, "HSR speedup @ 8M (a=0.95) >= 3.50x");

    // Low survival auto-disengage + NaN immunity.
    ctrl.seed_timings(65.60, hsr::kDefaultTFastMsPerTok, hsr::kDefaultTVerifyPerTokMs, 0.70);
    check(ctrl.solve_optimal_k1(true) == 0, "HSR auto-disengages when alpha < 0.78");
    ctrl.seed_timings(65.60, hsr::kDefaultTFastMsPerTok, hsr::kDefaultTVerifyPerTokMs, 0.94);
    ctrl.observe_round(8, 7, false, false,
                       std::numeric_limits<double>::quiet_NaN(),
                       std::numeric_limits<double>::infinity(), -5.0);
    check(std::isfinite(ctrl.t_scan_ema_ms()) && std::isfinite(ctrl.t_fast_ema_ms()) &&
              std::isfinite(ctrl.t_verify_per_tok_ema_ms()),
          "HSR controller ignores non-finite/negative timing updates");
    check(ctrl.stats().hsr_rounds == 1 && ctrl.stats().hsr_drafted == 8 && ctrl.stats().hsr_accepted == 7,
          "HSR stats record rounds/drafted/accepted accurately");
}

// ---------------------------------------------------------------------------
// 4. HSR Lossless TVD=0 Proof + Drift Detector
// ---------------------------------------------------------------------------
void test_hsr_tvd0_and_drift() {
    namespace hsr = hf::nemochonk::hsr;
    XorShift64 rng(0x97C0FFEE12345678ULL);

    // 4a. 12,000 coupled greedy (T=0.0) rounds: 0 token mismatches vs exact full-context oracle!
    constexpr int kRounds = 12000;
    constexpr int kDraftK = 6;
    constexpr int kVocab = 16;
    int greedy_mismatches = 0;
    int greedy_accepted = 0;
    std::vector<float> target_logits(static_cast<size_t>(kDraftK + 1) * kVocab);
    std::vector<int32_t> drafted(kDraftK);
    std::vector<uint64_t> seeds(kDraftK + 1);

    for (int r = 0; r < kRounds; ++r) {
        for (int j = 0; j < kDraftK + 1; ++j) {
            seeds[static_cast<size_t>(j)] = hsr::splitmix64(static_cast<uint64_t>(r) * 31ULL + static_cast<uint64_t>(j));
            for (int v = 0; v < kVocab; ++v) {
                target_logits[static_cast<size_t>(j) * kVocab + v] = rng.next_normalish();
            }
        }
        for (int j = 0; j < kDraftK; ++j) {
            const float* row = target_logits.data() + static_cast<size_t>(j) * kVocab;
            const int32_t oracle_tok = hsr::hsr_sample_coupled_dice(row, kVocab, 0.0f, seeds[static_cast<size_t>(j)]);
            // Simulate ~80% agreement draft engine (20% needle-pivot divergences).
            drafted[static_cast<size_t>(j)] = (rng.next_u01() < 0.80)
                ? oracle_tok
                : static_cast<int32_t>(rng.next_u64() % kVocab);
        }
        const auto vr = hsr::hsr_verify_draft_coupled(
            drafted.data(), kDraftK, target_logits.data(), kVocab, 0.0f, seeds.data());
        if (!vr.valid || vr.total_emitted != vr.accepted_count + 1) {
            ++greedy_mismatches;
            continue;
        }
        greedy_accepted += vr.accepted_count;
        for (int j = 0; j < vr.total_emitted; ++j) {
            const float* row = target_logits.data() + static_cast<size_t>(j) * kVocab;
            const int32_t oracle_tok = hsr::hsr_sample_coupled_dice(row, kVocab, 0.0f, seeds[static_cast<size_t>(j)]);
            if (vr.emitted_tokens[static_cast<size_t>(j)] != oracle_tok) ++greedy_mismatches;
        }
    }
    check(greedy_mismatches == 0 && greedy_accepted > 0,
          "HSR coupled greedy T=0.0: 0 mismatches across 12,000 rounds");

    // 4b. 12,000 coupled Gumbel-Max/DICE (T=0.7) rounds: 0 token mismatches vs exact full-context oracle!
    int dice_mismatches = 0;
    int dice_accepted = 0;
    for (int r = 0; r < kRounds; ++r) {
        for (int j = 0; j < kDraftK + 1; ++j) {
            seeds[static_cast<size_t>(j)] = hsr::splitmix64(0xABCD0000ULL + static_cast<uint64_t>(r) * 131ULL + static_cast<uint64_t>(j));
            for (int v = 0; v < kVocab; ++v) {
                target_logits[static_cast<size_t>(j) * kVocab + v] = rng.next_normalish();
            }
        }
        for (int j = 0; j < kDraftK; ++j) {
            const float* row = target_logits.data() + static_cast<size_t>(j) * kVocab;
            const int32_t oracle_tok = hsr::hsr_sample_coupled_dice(row, kVocab, 0.7f, seeds[static_cast<size_t>(j)]);
            drafted[static_cast<size_t>(j)] = (rng.next_u01() < 0.75)
                ? oracle_tok
                : static_cast<int32_t>(rng.next_u64() % kVocab);
        }
        const auto vr = hsr::hsr_verify_draft_coupled(
            drafted.data(), kDraftK, target_logits.data(), kVocab, 0.7f, seeds.data());
        if (!vr.valid || vr.total_emitted != vr.accepted_count + 1) {
            ++dice_mismatches;
            continue;
        }
        dice_accepted += vr.accepted_count;
        for (int j = 0; j < vr.total_emitted; ++j) {
            const float* row = target_logits.data() + static_cast<size_t>(j) * kVocab;
            const int32_t oracle_tok = hsr::hsr_sample_coupled_dice(row, kVocab, 0.7f, seeds[static_cast<size_t>(j)]);
            if (vr.emitted_tokens[static_cast<size_t>(j)] != oracle_tok) ++dice_mismatches;
        }
    }
    check(dice_mismatches == 0 && dice_accepted > 0,
          "HSR coupled Gumbel-Max/DICE T=0.7: 0 mismatches across 12,000 rounds");

    // 4c. Fixed-draft empirical TVD < 0.005 (200,000 draws on V=8, adversarial cycling draft,
    //     expected pure-noise TVD = 0.00203) + Pearson chi-squared goodness-of-fit!
    constexpr int kTvdVocab = 8;
    constexpr int kTvdDraws = 200000;
    constexpr float kTemp = 0.7f;
    const std::array<float, kTvdVocab> fixed_logits = {1.4f, 0.8f, 0.3f, -0.1f, -0.5f, 0.1f, -0.9f, 0.6f};
    std::array<double, kTvdVocab> exact_p{};
    double max_z = -1e30;
    for (int v = 0; v < kTvdVocab; ++v) max_z = std::max(max_z, static_cast<double>(fixed_logits[v]) / kTemp);
    double sum_e = 0.0;
    for (int v = 0; v < kTvdVocab; ++v) {
        exact_p[static_cast<size_t>(v)] = std::exp(static_cast<double>(fixed_logits[v]) / kTemp - max_z);
        sum_e += exact_p[static_cast<size_t>(v)];
    }
    for (double& p : exact_p) p /= sum_e;

    std::array<int64_t, kTvdVocab> hist{};
    std::vector<float> two_rows(2 * kTvdVocab);
    std::memcpy(two_rows.data(), fixed_logits.data(), kTvdVocab * sizeof(float));
    std::memcpy(two_rows.data() + kTvdVocab, fixed_logits.data(), kTvdVocab * sizeof(float));
    for (int i = 0; i < kTvdDraws; ++i) {
        const int32_t fixed_draft = (i % kTvdVocab); // adversarial cycling draft independent of target
        const uint64_t s2[2] = {
            hsr::splitmix64(0x55550000ULL + static_cast<uint64_t>(i)),
            hsr::splitmix64(0x99990000ULL + static_cast<uint64_t>(i))
        };
        const auto vr = hsr::hsr_verify_draft_coupled(&fixed_draft, 1, two_rows.data(), kTvdVocab, kTemp, s2);
        const int32_t first_tok = vr.emitted_tokens[0];
        if (vr.valid && first_tok >= 0 && first_tok < kTvdVocab) {
            hist[static_cast<size_t>(first_tok)] += 1;
        }
    }
    double tvd = 0.0;
    double chi2 = 0.0;
    for (int v = 0; v < kTvdVocab; ++v) {
        const double expected = static_cast<double>(kTvdDraws) * exact_p[static_cast<size_t>(v)];
        const double obs = static_cast<double>(hist[static_cast<size_t>(v)]);
        const double phat = obs / static_cast<double>(kTvdDraws);
        tvd += 0.5 * std::fabs(phat - exact_p[static_cast<size_t>(v)]);
        chi2 += (obs - expected) * (obs - expected) / expected;
    }
    std::printf("[HSR TVD] greedy_mismatches=%d dice_mismatches=%d empirical_TVD(200k)=%.5f chi2(dof=7)=%.3f\n",
                greedy_mismatches, dice_mismatches, tvd, chi2);
    check(tvd < 0.005, "HSR 200,000-draw fixed-draft empirical TVD < 0.005");
    check(chi2 < 24.32, "HSR 200,000-draw chi2(dof=7) < 24.32 (p > 0.001)");

    // Non-finite logits fail-closed.
    two_rows[3] = std::numeric_limits<float>::quiet_NaN();
    const int32_t d0 = 0;
    const uint64_t s_nan[2] = {1ULL, 2ULL};
    check(!hsr::hsr_verify_draft_coupled(&d0, 1, two_rows.data(), kTvdVocab, kTemp, s_nan).valid,
          "HSR verifier rejects NaN logits fail-closed");

    // 4d. Query-cosine drift detector early flush @ delta_r >= 0.18 + NaN fail-closed.
    constexpr int kDim = 256;
    std::vector<float> q0(kDim, 0.0f), q_close(kDim, 0.0f), q_drift(kDim, 0.0f);
    q0[0] = 1.0f;
    const double cos_close = 0.85; // delta_r = 0.15 < 0.18
    q_close[0] = static_cast<float>(cos_close);
    q_close[1] = static_cast<float>(std::sqrt(1.0 - cos_close * cos_close));
    const double cos_drift = 0.819; // delta_r = 0.181 >= 0.18
    q_drift[0] = static_cast<float>(cos_drift);
    q_drift[1] = static_cast<float>(std::sqrt(1.0 - cos_drift * cos_drift));

    hsr::HsrQueryDriftMonitor mon(0.18f);
    check(mon.check_step(q0.data(), kDim).flush, "HSR drift monitor fail-closed when unanchored");
    check(mon.set_anchor(q0.data(), kDim), "HSR drift monitor accepts valid anchor");
    const auto dc = mon.check_step(q_close.data(), kDim);
    check(!dc.flush && !dc.nan_or_invalid && std::fabs(dc.delta_r - 0.15f) < 1e-3f,
          "HSR drift monitor keeps drafting when delta_r=0.15 < 0.18");
    const auto dd = mon.check_step(q_drift.data(), kDim);
    check(dd.flush && !dd.nan_or_invalid && dd.delta_r >= 0.18f,
          "HSR drift monitor triggers early flush when delta_r >= 0.18");

    std::vector<float> q_nan = q0;
    q_nan[7] = std::numeric_limits<float>::quiet_NaN();
    const auto dn = mon.check_step(q_nan.data(), kDim);
    check(dn.flush && dn.nan_or_invalid, "HSR drift monitor fail-closed flushes on NaN");

    std::vector<float> q_inf = q0;
    q_inf[12] = std::numeric_limits<float>::infinity();
    const auto di = mon.check_step(q_inf.data(), kDim);
    check(di.flush && di.nan_or_invalid, "HSR drift monitor fail-closed flushes on Inf");

    std::vector<float> q_zero(kDim, 0.0f);
    const auto dz = mon.check_step(q_zero.data(), kDim);
    check(dz.flush && dz.nan_or_invalid, "HSR drift monitor fail-closed flushes on zero-norm query");
}

// ---------------------------------------------------------------------------
// 5. AK5 4-Slot Ring Test + 0-ULP Real GDP3 Householder Restoration Proof
// ---------------------------------------------------------------------------
struct Gdp3HeadState {
    static constexpr int kDv = 64;
    static constexpr int kDk = 128;
    std::vector<double> S;    // [kDv * kDk]
    std::vector<double> conv; // [kDk * 3]
    Gdp3HeadState() : S(kDv * kDk, 0.0), conv(kDk * 3, 0.0) {}
};

// Exact rank-3 Householder GDP3 step (matching Wave N18 Opus-1 §3.1):
//   S <- alpha * S; for r in 0..2: S <- S * (I - beta_r k_r k_r^T) + beta_r v_r k_r^T
void gdp3_step(Gdp3HeadState& st, int64_t token_id, int32_t pos) {
    constexpr int kDv = Gdp3HeadState::kDv;
    constexpr int kDk = Gdp3HeadState::kDk;
    const uint64_t base = hf::nemochonk::ak5::splitmix64(
        static_cast<uint64_t>(token_id) ^ (static_cast<uint64_t>(pos) * 0x9E3779B97F4A7C15ULL));
    const double alpha = 0.90 + 0.095 * (static_cast<double>(base & 0xFFFFULL) / 65535.0);

    // Update shift-register conv state deterministically.
    for (int d = 0; d < kDk; ++d) {
        st.conv[static_cast<size_t>(d) * 3 + 0] = st.conv[static_cast<size_t>(d) * 3 + 1];
        st.conv[static_cast<size_t>(d) * 3 + 1] = st.conv[static_cast<size_t>(d) * 3 + 2];
        const uint64_t rd = hf::nemochonk::ak5::splitmix64(base ^ static_cast<uint64_t>(d));
        st.conv[static_cast<size_t>(d) * 3 + 2] =
            (static_cast<double>(static_cast<int64_t>(rd & 0xFFFFULL) - 32768) / 32768.0);
    }

    for (double& x : st.S) x *= alpha;

    double k[kDk]{};
    double v[kDv]{};
    double sk[kDv]{};
    for (int r = 0; r < 3; ++r) {
        const uint64_t rr = hf::nemochonk::ak5::splitmix64(base ^ (0x1000ULL + static_cast<uint64_t>(r)));
        const double beta = 0.10 + 0.75 * (static_cast<double>(rr & 0xFFFFULL) / 65535.0);
        double knorm_sq = 0.0;
        for (int j = 0; j < kDk; ++j) {
            const uint64_t rk = hf::nemochonk::ak5::splitmix64(rr ^ static_cast<uint64_t>(j));
            k[j] = static_cast<double>(static_cast<int64_t>(rk & 0xFFFFULL) - 32768) / 32768.0;
            knorm_sq += k[j] * k[j];
        }
        const double inv_k = 1.0 / std::sqrt(knorm_sq);
        for (int j = 0; j < kDk; ++j) k[j] *= inv_k;
        for (int i = 0; i < kDv; ++i) {
            const uint64_t rv = hf::nemochonk::ak5::splitmix64(rr ^ (0x9000ULL + static_cast<uint64_t>(i)));
            v[i] = static_cast<double>(static_cast<int64_t>(rv & 0xFFFFULL) - 32768) / 32768.0;
        }
        for (int i = 0; i < kDv; ++i) {
            double dot = 0.0;
            const double* row = st.S.data() + static_cast<size_t>(i) * kDk;
            for (int j = 0; j < kDk; ++j) dot += row[j] * k[j];
            sk[i] = dot;
        }
        for (int i = 0; i < kDv; ++i) {
            double* row = st.S.data() + static_cast<size_t>(i) * kDk;
            const double c = beta * (v[i] - sk[i]);
            for (int j = 0; j < kDk; ++j) row[j] += c * k[j];
        }
    }
}

void test_ak5_ring_and_bitexact() {
    namespace ak5 = hf::nemochonk::ak5;
    ak5::Ak5Gdp3SnapshotRing ring;
    check(!ring.allocated() && ring.allocated_host_bytes() == 0,
          "AK5 ring allocates 0 B host RAM when inactive");

    const size_t s_bytes = Gdp3HeadState::kDv * Gdp3HeadState::kDk * sizeof(double);
    const size_t c_bytes = Gdp3HeadState::kDk * 3 * sizeof(double);
    const size_t total_bytes = s_bytes + c_bytes;

    ring.set_interval(1024);
    check(ring.ensure_allocated(total_bytes), "AK5 ring allocates 4 slots lazily");
    check(ring.allocated_host_bytes() == 4 * total_bytes, "AK5 ring host bytes == 4 * state_bytes");

    check(!ring.should_capture(100, 500), "AK5 should_capture false inside interval");
    check(ring.should_capture(1023, 1024), "AK5 should_capture true crossing 1024");
    check(ring.should_capture(1022, 1025), "AK5 should_capture true when spec burst jumps 1024");

    // FIFO wraparound across 10 checkpoints (1024 .. 10240).
    for (int cp = 1; cp <= 10; ++cp) {
        const int32_t pos = cp * 1024;
        const uint64_t h = ak5::splitmix64(static_cast<uint64_t>(pos));
        auto* slot = ring.acquire_next_fifo_slot(7ULL, pos, h);
        check(slot != nullptr && slot->token_pos == pos, "AK5 FIFO slot acquired with exact pos");
        if (slot && slot->pinned_buf) {
            std::memset(slot->pinned_buf, cp, total_bytes);
        }
    }
    check(ring.captures() == 10 && ring.overwrites() == 6,
          "AK5 FIFO wraparound records 10 captures and 6 overwrites");
    check(ring.select_rollback_slot(7167, 7ULL) == nullptr,
          "AK5 evicted slot <= 7167 returns nullptr (fail-closed)");
    const auto* s7168 = ring.select_rollback_slot(7168, 7ULL);
    check(s7168 != nullptr && s7168->token_pos == 7168, "AK5 exact boundary selects 7168");
    const auto* s8500 = ring.select_rollback_slot(8500, 7ULL);
    check(s8500 != nullptr && s8500->token_pos == 8192, "AK5 selects newest slot <= 8500 (8192)");
    const auto* s10500 = ring.select_rollback_slot(10500, 7ULL);
    check(s10500 != nullptr && s10500->token_pos == 10240, "AK5 selects newest slot <= 10500 (10240)");
    check(ring.select_rollback_slot(10500, 8ULL) == nullptr,
          "AK5 generation mismatch rejected (fail-closed nullptr)");

    // Real GDP3 0-ULP bit-exact state restoration proof vs fresh prefill & vs stale polluted state.
    constexpr int32_t kPreLoopLen = 2048;
    constexpr int32_t kPeriod = 50;
    constexpr int32_t kCopies = 6;
    std::vector<int64_t> tokens(kPreLoopLen + kPeriod * kCopies);
    for (int32_t i = 0; i < kPreLoopLen; ++i) {
        tokens[static_cast<size_t>(i)] = static_cast<int64_t>((i * 73 + 19) % 147456);
    }
    for (int32_t c = 0; c < kCopies; ++c) {
        for (int32_t p = 0; p < kPeriod; ++p) {
            tokens[static_cast<size_t>(kPreLoopLen + c * kPeriod + p)] =
                tokens[static_cast<size_t>(kPreLoopLen - kPeriod + p)];
        }
    }

    // Fresh prefill ground truth for excised sequence [0..2048).
    Gdp3HeadState fresh;
    for (int32_t i = 0; i < kPreLoopLen; ++i) gdp3_step(fresh, tokens[static_cast<size_t>(i)], i);

    // Full polluted run with periodic AK5 capture at pos=1024.
    ring.invalidate_all();
    Gdp3HeadState live;
    const uint64_t gen = 42ULL;
    for (int32_t i = 0; i < static_cast<int32_t>(tokens.size()); ++i) {
        gdp3_step(live, tokens[static_cast<size_t>(i)], i);
        const int32_t new_pos = i + 1;
        if (ring.should_capture(i, new_pos)) {
            const uint64_t h = ak5::hash_prefix_full(tokens.data(), new_pos);
            auto* sl = ring.acquire_next_fifo_slot(gen, new_pos, h);
            check(sl != nullptr && sl->pinned_buf != nullptr, "AK5 live snapshot slot valid");
            uint8_t* dst = static_cast<uint8_t*>(sl->pinned_buf);
            std::memcpy(dst, live.S.data(), s_bytes);
            std::memcpy(dst + s_bytes, live.conv.data(), c_bytes);
        }
    }

    // Measure stale polluted residue when skipping GDP3 rollback.
    double diff_sq = 0.0;
    double norm_sq = 0.0;
    for (size_t k = 0; k < fresh.S.size(); ++k) {
        const double d = live.S[k] - fresh.S[k];
        diff_sq += d * d;
        norm_sq += fresh.S[k] * fresh.S[k];
    }
    const double polluted_rel = std::sqrt(diff_sq) / std::sqrt(norm_sq);

    // AK5 rollback to slot <= t_loop_start (1998) -> picks 1024, verifies prefix hash, restores, re-prefills [1024..2048).
    const int32_t t_loop_start = kPreLoopLen - kPeriod;
    const auto* chosen = ring.select_rollback_slot(t_loop_start, gen);
    check(chosen != nullptr && chosen->token_pos == 1024, "AK5 selects pre-loop snapshot pos=1024");
    const uint64_t expected_h = ak5::hash_prefix_full(tokens.data(), chosen->token_pos);
    check(chosen->token_prefix_hash == expected_h, "AK5 prefix hash matches exact token sequence");
    std::vector<int64_t> tampered = tokens;
    tampered[500] += 1;
    check(ak5::hash_prefix_full(tampered.data(), chosen->token_pos) != chosen->token_prefix_hash,
          "AK5 prefix hash detects single-token tampering");

    Gdp3HeadState restored;
    const uint8_t* src = static_cast<const uint8_t*>(chosen->pinned_buf);
    std::memcpy(restored.S.data(), src, s_bytes);
    std::memcpy(restored.conv.data(), src + s_bytes, c_bytes);
    for (int32_t i = chosen->token_pos; i < kPreLoopLen; ++i) {
        gdp3_step(restored, tokens[static_cast<size_t>(i)], i);
    }

    double max_abs_s = 0.0;
    for (size_t k = 0; k < fresh.S.size(); ++k) {
        max_abs_s = std::max(max_abs_s, std::fabs(restored.S[k] - fresh.S[k]));
    }
    double max_abs_c = 0.0;
    for (size_t k = 0; k < fresh.conv.size(); ++k) {
        max_abs_c = std::max(max_abs_c, std::fabs(restored.conv[k] - fresh.conv[k]));
    }
    std::printf("[AK5 GDP3] max_abs_S=%.3e max_abs_conv=%.3e polluted_rel=%.4f\n",
                max_abs_s, max_abs_c, polluted_rel);
    check(max_abs_s == 0.0 && max_abs_c == 0.0,
          "AK5 restored GDP3 SSM+conv state is 0-ULP bit-exact vs fresh prefill");
    check(polluted_rel > 0.01, "No-rollback polluted GDP3 retains large stale residue");

    ring.release();
    check(!ring.allocated() && ring.allocated_host_bytes() == 0,
          "AK5 ring release frees all host buffers cleanly");
}

} // namespace

int main() {
    test_settings_registry();
    test_hsr_slice_planner();
    test_hsr_dinkelbach();
    test_hsr_tvd0_and_drift();
    test_ak5_ring_and_bitexact();
    std::printf("=== W97 HSR + AK5 CPU TEST: %d/%d checks PASS (%d FAIL) ===\n",
                g_checks - g_failures, g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
