// ============================================================================
// WAVE-148-C Exhaustive CPU Verification Suite:
//   1. ZOOM30-1 Exact FastCDC (Gear + Dual-Mask Normalized avg=1024, nc=2)
//      + GDP-H3 boundary re-anchoring guard + MTok/s throughput benchmark.
//   2. ZOOM30-3 Exact Savitzky-Golay (MGS QR) + Huber-IRLS + RANSAC_300
//      spike-proof thermal/latency telemetry + µs latency benchmark.
//
// Compiled under BOTH:
//   - g++ -O1 -g -UNDEBUG -Wall -Wextra -Werror -Wpedantic -fsanitize=address,undefined
//   - clang++ -O3 -UNDEBUG -Wall -Wextra -Werror -Wpedantic
// under systemd-run --user --scope -p MemoryMax=4G (0% GPU).
// ============================================================================

#include "nemochonk_w148_c_fastcdc_and_sgransac.hpp"
#include "settings_registry.hpp"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace w148c = hf::nemochonk::w148c;

namespace {

volatile uint64_t g_sink_u64 = 0ULL;
volatile double g_sink_f64 = 0.0;

std::vector<uint32_t> gen_base_prompt(w148c::SplitMix64& rng, size_t len = 131072u, uint32_t vocab = 50000u) {
    std::vector<uint32_t> out(len);
    for (size_t i = 0u; i < len; ++i) {
        out[i] = static_cast<uint32_t>(rng.randrange(vocab));
    }
    return out;
}

std::vector<uint32_t> perturb_prompt(
    const std::vector<uint32_t>& base, const char* mode, w148c::SplitMix64& rng) {
    const size_t n = base.size();
    std::vector<uint32_t> out;
    const std::string sm(mode);
    if (sm == "prepend_1") {
        out.reserve(n + 1u);
        out.push_back(50001u + static_cast<uint32_t>(rng.randrange(1000u)));
        out.insert(out.end(), base.begin(), base.end());
        return out;
    }
    if (sm == "insert_17_mid") {
        const size_t mid = n / 2u;
        out.reserve(n + 17u);
        out.insert(out.end(), base.begin(), base.begin() + static_cast<std::ptrdiff_t>(mid));
        for (size_t k = 0u; k < 17u; ++k) {
            out.push_back(51001u + static_cast<uint32_t>(rng.randrange(1000u)));
        }
        out.insert(out.end(), base.begin() + static_cast<std::ptrdiff_t>(mid), base.end());
        return out;
    }
    if (sm == "git_diff_5hunk") {
        const double fracs[5] = {0.12, 0.30, 0.50, 0.71, 0.88};
        out.reserve(n + 128u);
        size_t prev = 0u;
        for (size_t h = 0u; h < 5u; ++h) {
            const size_t off = static_cast<size_t>(static_cast<double>(n) * fracs[h]);
            out.insert(out.end(),
                       base.begin() + static_cast<std::ptrdiff_t>(prev),
                       base.begin() + static_cast<std::ptrdiff_t>(off));
            const size_t del_len = 12u + (h % 3u) * 4u;
            const size_t ins_len = 14u + ((h + 1u) % 4u) * 4u;
            for (size_t k = 0u; k < ins_len; ++k) {
                out.push_back(52000u + static_cast<uint32_t>(h * 1000u) +
                              static_cast<uint32_t>(rng.randrange(500u)));
            }
            prev = std::min(n, off + del_len);
        }
        out.insert(out.end(), base.begin() + static_cast<std::ptrdiff_t>(prev), base.end());
        return out;
    }
    if (sm == "append_256") {
        out.reserve(n + 256u);
        out.insert(out.end(), base.begin(), base.end());
        for (size_t k = 0u; k < 256u; ++k) {
            out.push_back(58000u + static_cast<uint32_t>(rng.randrange(1000u)));
        }
        return out;
    }
    assert(false && "unknown perturbation mode");
    return out;
}

void test_settings_registry_flags_default_off() {
    const auto* f1 = hf::settings::find_spec("NEFON_PREFIX_FASTCDC_CHUNK1K");
    const auto* f2 = hf::settings::find_spec("NEFON_TELEMETRY_SG_RANSAC_FILTER");
    assert(f1 != nullptr);
    assert(f2 != nullptr);
    assert(f1->type == hf::settings::Type::Bool);
    assert(f2->type == hf::settings::Type::Bool);
    assert(std::string(f1->default_value) == "0");
    assert(std::string(f2->default_value) == "0");
    assert(!f1->reserved && !f2->reserved);
    std::printf("[PASS] settings_registry flags verified default \"0\" (%s, %s)\n",
                f1->name, f2->name);
}

void test_gear_equivalence_and_full_u32_mixing() {
    w148c::SplitMix64 rng(0x148C000011112222ULL);
    uint64_t fp_naive = 0ULL;
    uint64_t fp_fast = 0ULL;
    for (int i = 0; i < 4096; ++i) {
        const uint32_t tok = static_cast<uint32_t>(rng.next_u64());
        fp_naive = w148c::roll_token_u32_naive(fp_naive, tok, w148c::kDefaultGearTable);
        fp_fast = w148c::roll_token_u32(fp_fast, tok, w148c::kDefaultGearTable);
        assert(fp_naive == fp_fast);
    }

    // Verify full 32-bit mixing distinguishes upper bytes (bits 16..31).
    const uint64_t h_lo = w148c::roll_token_u32(0x12345678ULL, 0x00000042u, w148c::kDefaultGearTable);
    const uint64_t h_b2 = w148c::roll_token_u32(0x12345678ULL, 0x00010042u, w148c::kDefaultGearTable);
    const uint64_t h_b3 = w148c::roll_token_u32(0x12345678ULL, 0x01000042u, w148c::kDefaultGearTable);
    assert(h_lo != h_b2);
    assert(h_lo != h_b3);
    assert(h_b2 != h_b3);

    // Distributed mask popcount verification.
    assert(__builtin_popcountll(w148c::make_distributed_gear_mask(0u)) == 0);
    assert(__builtin_popcountll(w148c::make_distributed_gear_mask(8u)) == 8);
    assert(__builtin_popcountll(w148c::make_distributed_gear_mask(10u)) == 10);
    assert(__builtin_popcountll(w148c::make_distributed_gear_mask(12u)) == 12);
    std::printf("[PASS] Gear 4-byte full-u32 equivalence & distributed mask popcount exact\n");
}

void test_gdph3_guard_and_tiny_chunk_collapse() {
    // Hard-reject avg_chunk < 512.
    w148c::FastCdcConfig tiny;
    tiny.avg_chunk = 256u;
    tiny.min_chunk = 64u;
    tiny.max_chunk = 1024u;
    assert(w148c::validate_fastcdc_config(tiny) == w148c::FastCdcStatus::RejectTinyAvgChunk);
    tiny.avg_chunk = 64u;
    tiny.min_chunk = 16u;
    tiny.max_chunk = 256u;
    assert(w148c::validate_fastcdc_config(tiny) == w148c::FastCdcStatus::RejectTinyAvgChunk);
    tiny.avg_chunk = 511u;
    tiny.min_chunk = 128u;
    tiny.max_chunk = 2048u;
    assert(w148c::validate_fastcdc_config(tiny) == w148c::FastCdcStatus::RejectTinyAvgChunk);

    // Reject outside [1024, 2048] operating band when guard is ON.
    w148c::FastCdcConfig low_band;
    low_band.avg_chunk = 512u;
    low_band.min_chunk = 128u;
    low_band.max_chunk = 2048u;
    assert(w148c::validate_fastcdc_config(low_band) == w148c::FastCdcStatus::RejectOutOfOperatingBand);

    w148c::FastCdcConfig hi_band;
    hi_band.avg_chunk = 4096u;
    hi_band.min_chunk = 1024u;
    hi_band.max_chunk = 16384u;
    assert(w148c::validate_fastcdc_config(hi_band) == w148c::FastCdcStatus::RejectOutOfOperatingBand);

    // Operating band [1024, 2048] accepted.
    w148c::FastCdcConfig ok1024;
    ok1024.avg_chunk = 1024u;
    assert(w148c::validate_fastcdc_config(ok1024) == w148c::FastCdcStatus::Ok);
    w148c::FastCdcConfig ok2048;
    ok2048.avg_chunk = 2048u;
    ok2048.min_chunk = 512u;
    ok2048.max_chunk = 8192u;
    assert(w148c::validate_fastcdc_config(ok2048) == w148c::FastCdcStatus::Ok);

    // Diagnostic: prove tiny avg=64 collapses to 0.00% net_pc @ k_b=256 and k_b=512!
    w148c::SplitMix64 rng(0x3001AAAABBBBCCCCULL);
    const auto base = gen_base_prompt(rng, 131072u);
    const auto pert = perturb_prompt(base, "git_diff_5hunk", rng);
    w148c::FastCdcConfig diag64;
    diag64.min_chunk = 16u;
    diag64.avg_chunk = 64u;
    diag64.max_chunk = 256u;
    diag64.enforce_gdph3_guard = false;
    const auto bc64 = w148c::fastcdc_chunk_tokens(base.data(), base.size(), diag64);
    const auto pc64 = w148c::fastcdc_chunk_tokens(pert.data(), pert.size(), diag64);
    assert(bc64.ok() && pc64.ok());
    const auto m256 = w148c::eval_chunk_reuse(
        base.data(), base.size(), bc64.chunks, pert.data(), pert.size(), pc64.chunks, 256u, 16u);
    const auto m512 = w148c::eval_chunk_reuse(
        base.data(), base.size(), bc64.chunks, pert.data(), pert.size(), pc64.chunks, 512u, 16u);
    assert(m256.net_per_chunk_pct == 0.0);
    assert(m512.net_per_chunk_pct == 0.0);

    // Empty / tiny stream edge cases.
    const auto empty_res = w148c::fastcdc_chunk_tokens(nullptr, 0u);
    assert(empty_res.ok() && empty_res.chunks.empty());
    std::vector<uint32_t> tiny_tok(100u, 7u);
    const auto small_res = w148c::fastcdc_chunk_tokens(tiny_tok.data(), tiny_tok.size());
    assert(small_res.ok() && small_res.chunks.size() == 1u &&
           small_res.chunks[0].start == 0u && small_res.chunks[0].end == 100u);

    std::printf("[PASS] GDP-H3 guard rejects avg<512 & out-of-band; diag avg=64 net_pc256=%.2f%% net_pc512=%.2f%%\n",
                m256.net_per_chunk_pct, m512.net_per_chunk_pct);
}

void test_fastcdc_zoom30_1_reuse_cv_and_throughput() {
    w148c::SplitMix64 rng(0x3001BEEFCAFE1234ULL);
    constexpr size_t kNTraj = 20u;
    constexpr size_t kBaseLen = 131072u;
    const char* modes[4] = {"prepend_1", "insert_17_mid", "git_diff_5hunk", "append_256"};

    w148c::FastCdcConfig cfg_unnorm;
    cfg_unnorm.normalized = false;
    w148c::FastCdcConfig cfg_norm;
    cfg_norm.normalized = true;

    struct Agg {
        double raw = 0.0;
        double net_pc = 0.0;
        double net_coal = 0.0;
        double resync = 0.0;
    };
    Agg agg_fixed[4]{}, agg_unnorm[4]{}, agg_norm[4]{};
    double unnorm_mean = 0.0, unnorm_std = 0.0, unnorm_cv = 0.0;
    double norm_mean = 0.0, norm_std = 0.0, norm_cv = 0.0;

    std::vector<uint32_t> bench_stream;
    bench_stream.reserve(kBaseLen);

    for (size_t t = 0u; t < kNTraj; ++t) {
        const auto base = gen_base_prompt(rng, kBaseLen);
        if (t == 0u) bench_stream = base;

        const auto b_fix = w148c::fixed_chunk_tokens(base.size(), 64u);
        const auto b_unn = w148c::fastcdc_chunk_tokens(base.data(), base.size(), cfg_unnorm);
        const auto b_nrm = w148c::fastcdc_chunk_tokens(base.data(), base.size(), cfg_norm);
        assert(b_unn.ok() && b_nrm.ok());

        // Check chunk-boundary invariants: full contiguous partition, min/max bounds (except tail).
        size_t pos_chk = 0u;
        for (size_t i = 0u; i < b_nrm.chunks.size(); ++i) {
            const auto c = b_nrm.chunks[i];
            assert(c.start == pos_chk && c.end > c.start && c.end <= base.size());
            assert(c.length() <= cfg_norm.max_chunk);
            if (i + 1u < b_nrm.chunks.size()) {
                assert(c.length() >= cfg_norm.min_chunk);
            }
            pos_chk = c.end;
        }
        assert(pos_chk == base.size());

        const auto su = w148c::compute_chunk_size_stats(b_unn.chunks);
        const auto sn = w148c::compute_chunk_size_stats(b_nrm.chunks);
        unnorm_mean += su.mean; unnorm_std += su.stddev; unnorm_cv += su.cv;
        norm_mean += sn.mean; norm_std += sn.stddev; norm_cv += sn.cv;

        for (size_t mi = 0u; mi < 4u; ++mi) {
            const auto pert = perturb_prompt(base, modes[mi], rng);
            const auto p_fix = w148c::fixed_chunk_tokens(pert.size(), 64u);
            const auto p_unn = w148c::fastcdc_chunk_tokens(pert.data(), pert.size(), cfg_unnorm);
            const auto p_nrm = w148c::fastcdc_chunk_tokens(pert.data(), pert.size(), cfg_norm);

            const auto rf = w148c::eval_chunk_reuse(
                base.data(), base.size(), b_fix, pert.data(), pert.size(), p_fix, 256u, 16u);
            const auto ru = w148c::eval_chunk_reuse(
                base.data(), base.size(), b_unn.chunks, pert.data(), pert.size(), p_unn.chunks, 256u, 16u);
            const auto rn = w148c::eval_chunk_reuse(
                base.data(), base.size(), b_nrm.chunks, pert.data(), pert.size(), p_nrm.chunks, 256u, 16u);

            assert(rf.hash_collisions_resolved == 0u);
            assert(ru.hash_collisions_resolved == 0u);
            assert(rn.hash_collisions_resolved == 0u);

            agg_fixed[mi].raw += rf.raw_hit_pct;
            agg_fixed[mi].net_pc += rf.net_per_chunk_pct;
            agg_fixed[mi].net_coal += rf.net_coalesced_pct;
            agg_fixed[mi].resync += static_cast<double>(rf.resync_events);

            agg_unnorm[mi].raw += ru.raw_hit_pct;
            agg_unnorm[mi].net_pc += ru.net_per_chunk_pct;
            agg_unnorm[mi].net_coal += ru.net_coalesced_pct;
            agg_unnorm[mi].resync += static_cast<double>(ru.resync_events);

            agg_norm[mi].raw += rn.raw_hit_pct;
            agg_norm[mi].net_pc += rn.net_per_chunk_pct;
            agg_norm[mi].net_coal += rn.net_coalesced_pct;
            agg_norm[mi].resync += static_cast<double>(rn.resync_events);
        }
    }

    const double inv_t = 1.0 / static_cast<double>(kNTraj);
    unnorm_mean *= inv_t; unnorm_std *= inv_t; unnorm_cv *= inv_t;
    norm_mean *= inv_t; norm_std *= inv_t; norm_cv *= inv_t;
    const double cv_ratio = unnorm_cv / norm_cv;

    std::printf("\n=== ZOOM30-1 FastCDC (N=%zu x 128K tok, k_b=256, meta=16) ===\n", kNTraj);
    std::printf("Chunk-size CV: UNNORM_1024 mean=%.2f std=%.2f CV=%.4f | NORM_1024 mean=%.2f std=%.2f CV=%.4f (%.2fx tighter)\n",
                unnorm_mean, unnorm_std, unnorm_cv, norm_mean, norm_std, norm_cv, cv_ratio);
    for (size_t mi = 0u; mi < 4u; ++mi) {
        std::printf("  %-14s | FIXED_64: %6.2f/%6.2f/%6.2f%% | UNNORM_1024: %6.2f/%6.2f/%6.2f%% | NORM_1024: %6.2f/%6.2f/%6.2f%% (resync=%.2f)\n",
                    modes[mi],
                    agg_fixed[mi].raw * inv_t, agg_fixed[mi].net_pc * inv_t, agg_fixed[mi].net_coal * inv_t,
                    agg_unnorm[mi].raw * inv_t, agg_unnorm[mi].net_pc * inv_t, agg_unnorm[mi].net_coal * inv_t,
                    agg_norm[mi].raw * inv_t, agg_norm[mi].net_pc * inv_t, agg_norm[mi].net_coal * inv_t,
                    agg_norm[mi].resync * inv_t);
    }

    // Core ZOOM30-1 assertions.
    assert(unnorm_cv >= 0.70);
    assert(norm_cv <= 0.35);
    assert(cv_ratio >= 2.0);

    // prepend_1
    assert(agg_fixed[0].raw * inv_t == 0.0);
    assert(agg_norm[0].raw * inv_t >= 98.0);
    assert(agg_norm[0].net_coal * inv_t >= 95.0);
    // insert_17_mid
    assert(agg_fixed[1].raw * inv_t >= 49.0 && agg_fixed[1].raw * inv_t <= 51.0);
    assert(agg_norm[1].raw * inv_t >= 97.0);
    // git_diff_5hunk
    assert(agg_fixed[2].raw * inv_t <= 15.0);
    assert(agg_norm[2].raw * inv_t >= 90.0);
    assert(agg_norm[2].net_coal * inv_t >= 88.0);
    // append_256
    assert(agg_norm[3].raw * inv_t >= 98.0);

    // Also test full 32-bit Tekken-range tokens (> 65535) reuse!
    {
        w148c::SplitMix64 trng(0x3001CAFE99887766ULL);
        std::vector<uint32_t> tek(131072u);
        for (size_t i = 0u; i < tek.size(); ++i) {
            tek[i] = static_cast<uint32_t>(trng.randrange(131072u));
        }
        auto tek_pert = perturb_prompt(tek, "prepend_1", trng);
        const auto tb = w148c::fastcdc_chunk_tokens(tek.data(), tek.size(), cfg_norm);
        const auto tp = w148c::fastcdc_chunk_tokens(tek_pert.data(), tek_pert.size(), cfg_norm);
        const auto tr = w148c::eval_chunk_reuse(
            tek.data(), tek.size(), tb.chunks, tek_pert.data(), tek_pert.size(), tp.chunks, 256u, 16u);
        assert(tr.raw_hit_pct >= 98.0);
        std::printf("[PASS] Tekken 131K-vocab uint32 prepend_1 raw_hit=%.2f%%\n", tr.raw_hit_pct);
    }

    // Throughput benchmark (warm cache).
    constexpr size_t kBenchReps = 200u;
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t chk_acc = 0ULL;
    for (size_t r = 0u; r < kBenchReps; ++r) {
        const auto res = w148c::fastcdc_chunk_tokens(bench_stream.data(), bench_stream.size(), cfg_norm);
        chk_acc += static_cast<uint64_t>(res.chunks.size());
    }
    const auto t1 = std::chrono::steady_clock::now();
    g_sink_u64 = chk_acc;
    const double secs = std::chrono::duration<double>(t1 - t0).count();
    const double mtok_s = (static_cast<double>(kBenchReps) * static_cast<double>(bench_stream.size())) / (secs * 1e6);
    std::printf("[BENCH] FASTCDC_NORM_1024 throughput: %.2f MTok/s (%zu x 128K tok in %.3f ms)\n",
                mtok_s, kBenchReps, secs * 1e3);
#if defined(NDEBUG)
#error "CPU tests must compile with -UNDEBUG"
#endif
#if !defined(__SANITIZE_ADDRESS__)
    // Under optimized non-ASAN builds, strictly assert >= 100 MTok/s.
    assert(mtok_s >= 100.0);
#endif
    std::printf("[PASS] ZOOM30-1 FastCDC assertions all passed\n");
}

void test_savgol_exact_moments_textbook_and_peak_fidelity() {
    // 1. Exact textbook coefficients.
    const auto c7_2_0 = w148c::savgol_coeffs(7u, 2u, 0u);
    const double exp7[7] = {-2.0, 3.0, 6.0, 7.0, 6.0, 3.0, -2.0};
    assert(c7_2_0.size() == 7u);
    for (size_t i = 0u; i < 7u; ++i) {
        assert(std::fabs(c7_2_0[i] - exp7[i] / 21.0) < 1e-14);
    }

    const auto c9_2_1 = w148c::savgol_coeffs(9u, 2u, 1u);
    const double exp9[9] = {-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0};
    assert(c9_2_1.size() == 9u);
    for (size_t i = 0u; i < 9u; ++i) {
        assert(std::fabs(c9_2_1[i] - exp9[i] / 60.0) < 1e-14);
    }

    // Invalid parameter rejection.
    assert(w148c::savgol_coeffs(6u, 2u, 0u).empty());
    assert(w148c::savgol_coeffs(1u, 0u, 0u).empty());
    assert(w148c::savgol_coeffs(7u, 7u, 0u).empty());
    assert(w148c::savgol_coeffs(7u, 2u, 3u).empty());

    // 2. Exact moment preservation & polynomial derivative reproduction across W in {7,9,11,15}, p in {2,3}, m in {0,1,2}.
    const size_t windows[4] = {7u, 9u, 11u, 15u};
    double max_moment_err = 0.0;
    double max_poly_err = 0.0;
    for (size_t wi = 0u; wi < 4u; ++wi) {
        const size_t w = windows[wi];
        const size_t h = w / 2u;
        for (size_t p = 2u; p <= 3u; ++p) {
            for (size_t m = 0u; m <= 2u; ++m) {
                const w148c::SavGolFilter filt(w, p, m);
                assert(filt.valid());
                const auto& c = filt.coeffs();
                for (size_t j = 0u; j <= p; ++j) {
                    double lhs = 0.0;
                    for (size_t i = 0u; i < w; ++i) {
                        const double x = static_cast<double>(static_cast<int64_t>(i) - static_cast<int64_t>(h));
                        double xj = 1.0;
                        for (size_t e = 0u; e < j; ++e) xj *= x;
                        lhs += xj * c[i];
                    }
                    const double rhs = (j == m) ? w148c::factorial_double(m) : 0.0;
                    max_moment_err = std::max(max_moment_err, std::fabs(lhs - rhs));
                }

                // Polynomial reproduction on f(t) = 1.5 - 0.3t + 0.05t^2 (+ 0.002t^3 if p==3).
                constexpr size_t kN = 40u;
                std::vector<double> ys(kN), true_d(kN);
                for (size_t i = 0u; i < kN; ++i) {
                    const double t = static_cast<double>(i);
                    if (p == 2u) {
                        ys[i] = 1.5 - 0.3 * t + 0.05 * t * t;
                        true_d[i] = (m == 0u) ? ys[i] : ((m == 1u) ? (-0.3 + 0.1 * t) : 0.1);
                    } else {
                        ys[i] = 1.5 - 0.3 * t + 0.05 * t * t + 0.002 * t * t * t;
                        if (m == 0u) true_d[i] = ys[i];
                        else if (m == 1u) true_d[i] = -0.3 + 0.1 * t + 0.006 * t * t;
                        else true_d[i] = 0.1 + 0.012 * t;
                    }
                }
                const auto est = filt.apply_vec(ys);
                assert(est.size() == kN - w + 1u);
                for (size_t k = 0u; k < est.size(); ++k) {
                    max_poly_err = std::max(max_poly_err, std::fabs(est[k] - true_d[k + h]));
                }
            }
        }
    }
    assert(max_moment_err < 1e-12);
    assert(max_poly_err < 1e-10);

    // 3. Peak-preserving fidelity on Gaussian thermal spike (62 C + 16 C burst, sigma=0.6 C).
    w148c::SplitMix64 prng(0x3003F00DCAFE9999ULL);
    constexpr size_t kNSig = 120u;
    std::vector<double> clean(kNSig), noisy(kNSig);
    for (size_t i = 0u; i < kNSig; ++i) {
        const double t = static_cast<double>(i);
        const double z = (t - 60.0) / 5.5;
        clean[i] = 62.0 + 16.0 * std::exp(-0.5 * z * z);
        noisy[i] = clean[i] + 0.6 * prng.normal();
    }

    std::printf("\n=== ZOOM30-3 Savitzky-Golay Moment & Peak Fidelity ===\n");
    std::printf("max_moment_err=%.3e (< 1e-12) | max_poly_err=%.3e (< 1e-10)\n",
                max_moment_err, max_poly_err);

    const size_t peak_ws[3] = {7u, 11u, 15u};
    for (size_t wi = 0u; wi < 3u; ++wi) {
        const size_t w = peak_ws[wi];
        const size_t h = w / 2u;
        const w148c::SavGolFilter sg2(w, 2u, 0u);
        const w148c::SavGolFilter sg1(w, 3u, 1u);
        std::vector<double> out_sg2(kNSig - w + 1u), out_ma(kNSig - w + 1u), out_d1(kNSig - w + 1u);
        assert(sg2.apply(noisy.data(), kNSig, out_sg2.data()) == out_sg2.size());
        assert(w148c::moving_average_apply(noisy.data(), kNSig, w, out_ma.data()) == out_ma.size());
        assert(sg1.apply(noisy.data(), kNSig, out_d1.data()) == out_d1.size());

        const size_t pidx = 60u - h;
        const double true_peak = clean[60u];
        const double ma_drop = true_peak - out_ma[pidx];
        const double sg_drop = true_peak - out_sg2[pidx];
        const double ratio = ma_drop / std::fabs(sg_drop);

        double ma_sq = 0.0, sg_sq = 0.0, d1_sq = 0.0;
        for (size_t k = 0u; k < out_sg2.size(); ++k) {
            const double em = out_ma[k] - clean[k + h];
            const double es = out_sg2[k] - clean[k + h];
            const double t = static_cast<double>(k + h);
            const double z = (t - 60.0) / 5.5;
            const double td1 = 16.0 * std::exp(-0.5 * z * z) * (-(t - 60.0) / (5.5 * 5.5));
            const double ed1 = out_d1[k] - td1;
            ma_sq += em * em;
            sg_sq += es * es;
            d1_sq += ed1 * ed1;
        }
        const double inv_m = 1.0 / static_cast<double>(out_sg2.size());
        std::printf("  W=%2zu | MA drop=%.3f C vs SG drop=%.3f C (%.2fx better) | RMSE %.3f -> %.3f | d1 RMSE=%.3f\n",
                    w, ma_drop, sg_drop, ratio,
                    std::sqrt(ma_sq * inv_m), std::sqrt(sg_sq * inv_m), std::sqrt(d1_sq * inv_m));
        assert(ratio >= 8.0);
    }

    // SG(W=11) latency benchmark on 120 points.
    const w148c::SavGolFilter sg11(11u, 3u, 1u);
    std::vector<double> out11(kNSig - 11u + 1u);
    constexpr size_t kSgReps = 20000u;
    const auto t0 = std::chrono::steady_clock::now();
    double sg_acc = 0.0;
    for (size_t r = 0u; r < kSgReps; ++r) {
        (void)sg11.apply(noisy.data(), kNSig, out11.data());
        sg_acc += out11[0];
    }
    const auto t1 = std::chrono::steady_clock::now();
    g_sink_f64 = sg_acc;
    const double sg_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(kSgReps);
    std::printf("[BENCH] SG(W=11, 120 pt) latency: %.3f us\n", sg_us);
#if !defined(__SANITIZE_ADDRESS__)
    assert(sg_us < 2.0);
#endif
    std::printf("[PASS] ZOOM30-3 Savitzky-Golay exactness & peak fidelity passed\n");
}

void test_ols_vs_huber_vs_ransac_300() {
    constexpr size_t kN = 200u;
    constexpr double kTrueB = 68.0;
    constexpr double kTrueM = 0.08;
    constexpr double kCliff = 85.0;
    constexpr size_t kMc = 20u;
    const double fracs[4] = {0.0, 0.10, 0.25, 0.40};

    std::vector<double> xs(kN), ys(kN);
    for (size_t i = 0u; i < kN; ++i) xs[i] = static_cast<double>(i);

    std::printf("\n=== ZOOM30-3 OLS vs Huber-IRLS vs RANSAC_300 (N=200, T=68+0.08t, cliff=85 C, 20 MC) ===\n");
    double t_ols_us = 0.0, t_hub_us = 0.0, t_ran_us = 0.0;
    size_t t_cnt = 0u;

    double ols_err_pct[4]{}, hub_err_pct[4]{}, ran_err_pct[4]{};
    double ols_trip_pct[4]{}, hub_trip_pct[4]{}, ran_trip_pct[4]{};

    for (size_t fi = 0u; fi < 4u; ++fi) {
        const double frac = fracs[fi];
        const size_t n_spikes = static_cast<size_t>(std::llround(frac * static_cast<double>(kN)));
        double e_o = 0.0, e_h = 0.0, e_r = 0.0;
        size_t tr_o = 0u, tr_h = 0u, tr_r = 0u;

        for (size_t mc = 0u; mc < kMc; ++mc) {
            const uint64_t seed = 0x3003111100000000ULL +
                                  static_cast<uint64_t>(frac * 100.0) * 1000ULL + mc;
            w148c::SplitMix64 mrng(seed);
            for (size_t i = 0u; i < kN; ++i) {
                ys[i] = kTrueB + kTrueM * xs[i] + 0.4 * mrng.normal();
            }
            if (n_spikes > 0u) {
                const size_t hi_start = kN / 3u;
                std::vector<uint8_t> used(kN, 0u);
                size_t placed = 0u;
                while (placed < n_spikes) {
                    const size_t idx = hi_start + mrng.randrange(kN - hi_start);
                    if (!used[idx]) {
                        used[idx] = 1u;
                        ys[idx] += 20.0 + 2.0 * mrng.normal();
                        ++placed;
                    }
                }
            }

            const auto a0 = std::chrono::steady_clock::now();
            const auto fo = w148c::ols_linear_fit(xs.data(), ys.data(), kN);
            const auto a1 = std::chrono::steady_clock::now();
            const auto fh = w148c::huber_irls_fit(xs.data(), ys.data(), kN, 1.345);
            const auto a2 = std::chrono::steady_clock::now();
            const uint64_t rseed = 0x3003555500000000ULL + mc + static_cast<uint64_t>(frac * 10000.0);
            const auto fr = w148c::ransac_linear_fit(xs.data(), ys.data(), kN, 1.2, 300u, rseed);
            const auto a3 = std::chrono::steady_clock::now();

            assert(fo.valid && fh.valid && fr.valid);
            t_ols_us += std::chrono::duration<double, std::micro>(a1 - a0).count();
            t_hub_us += std::chrono::duration<double, std::micro>(a2 - a1).count();
            t_ran_us += std::chrono::duration<double, std::micro>(a3 - a2).count();
            ++t_cnt;

            e_o += std::fabs(fo.slope - kTrueM) / kTrueM;
            e_h += std::fabs(fh.slope - kTrueM) / kTrueM;
            e_r += std::fabs(fr.slope - kTrueM) / kTrueM;
            if (fo.would_trip_cliff(199.0, kCliff)) ++tr_o;
            if (fh.would_trip_cliff(199.0, kCliff)) ++tr_h;
            if (fr.would_trip_cliff(199.0, kCliff)) ++tr_r;
        }

        const double inv_mc = 100.0 / static_cast<double>(kMc);
        ols_err_pct[fi] = e_o * inv_mc;
        hub_err_pct[fi] = e_h * inv_mc;
        ran_err_pct[fi] = e_r * inv_mc;
        ols_trip_pct[fi] = static_cast<double>(tr_o) * inv_mc;
        hub_trip_pct[fi] = static_cast<double>(tr_h) * inv_mc;
        ran_trip_pct[fi] = static_cast<double>(tr_r) * inv_mc;

        std::printf("  spike=%2.0f%% | OLS=%6.2f%% (%5.1f%% trips) | Huber=%6.2f%% (%5.1f%% trips) | RANSAC_300=%5.2f%% (%5.1f%% trips)\n",
                    frac * 100.0,
                    ols_err_pct[fi], ols_trip_pct[fi],
                    hub_err_pct[fi], hub_trip_pct[fi],
                    ran_err_pct[fi], ran_trip_pct[fi]);
    }

    const double mean_ols_us = t_ols_us / static_cast<double>(t_cnt);
    const double mean_hub_us = t_hub_us / static_cast<double>(t_cnt);
    const double mean_ran_us = t_ran_us / static_cast<double>(t_cnt);
    std::printf("[BENCH] OLS=%.3f us | Huber-IRLS=%.3f us | RANSAC_300=%.3f us\n",
                mean_ols_us, mean_hub_us, mean_ran_us);

    // Core ZOOM30-3 assertions.
    assert(ols_err_pct[1] > 20.0 && ols_trip_pct[1] == 100.0);
    assert(ols_err_pct[2] > 50.0 && ols_trip_pct[2] == 100.0);
    assert(hub_err_pct[3] > 50.0 && hub_trip_pct[3] == 100.0);
    assert(ran_err_pct[3] < 2.0 && ran_trip_pct[3] == 0.0);
    assert(ran_trip_pct[0] == 0.0 && ran_trip_pct[1] == 0.0 && ran_trip_pct[2] == 0.0);

    // Fail-closed NaN / degenerate guard checks.
    double nan_x[3] = {0.0, 1.0, 2.0};
    double nan_y[3] = {1.0, std::numeric_limits<double>::quiet_NaN(), 3.0};
    assert(!w148c::ols_linear_fit(nan_x, nan_y, 3u).valid);
    assert(!w148c::huber_irls_fit(nan_x, nan_y, 3u).valid);
    assert(!w148c::ransac_linear_fit(nan_x, nan_y, 1u).valid);

    // Dedicated warm-cache RANSAC_300 latency microbenchmark.
    constexpr size_t kRanReps = 2000u;
    const auto b0 = std::chrono::steady_clock::now();
    double r_acc = 0.0;
    for (size_t r = 0u; r < kRanReps; ++r) {
        const auto fr = w148c::ransac_linear_fit(xs.data(), ys.data(), kN, 1.2, 300u, 0x3003AA115AC00001ULL);
        r_acc += fr.slope;
    }
    const auto b1 = std::chrono::steady_clock::now();
    g_sink_f64 = r_acc;
    const double ran_warm_us =
        std::chrono::duration<double, std::micro>(b1 - b0).count() / static_cast<double>(kRanReps);
    std::printf("[BENCH] RANSAC_300 warm-cache latency: %.3f us\n", ran_warm_us);
#if !defined(__SANITIZE_ADDRESS__)
    assert(ran_warm_us < 50.0);
#endif
    std::printf("[PASS] ZOOM30-3 OLS/Huber/RANSAC_300 assertions all passed\n");
}

} // namespace

int main() {
    test_settings_registry_flags_default_off();
    test_gear_equivalence_and_full_u32_mixing();
    test_gdph3_guard_and_tiny_chunk_collapse();
    test_fastcdc_zoom30_1_reuse_cv_and_throughput();
    test_savgol_exact_moments_textbook_and_peak_fidelity();
    test_ols_vs_huber_vs_ransac_300();
    std::printf("\nALL WAVE-148-C TESTS PASSED\n");
    return 0;
}
