#pragma once

// Wave-97 T1 — Deliverable 1: Horizon-Speculative Retrieval (HSR) Controller
// Pure C++20 header (zero CUDA/HIP dependencies; ASan/UBSan clean).
//
// Two-timescale exact TVD=0 long-context self-speculation (ZOOMOUT_NEON2 §5):
//   - Outer: full 1M..8M NoPE-DSA retrieval verification pass (parallel over K_1 + 1 tokens).
//   - Inner: 95B trunk attending strictly to VRAM-resident mFlashKV-GPU hot cache + local tail
//     (T_scan = 0 ms, ~350 tok/s Base), guarded by query-cosine drift detector (delta_r >= 0.18).
//   - Zero new permanent VRAM: GDP3 SSM+conv snapshot (~30.19 MiB) borrows an unused aligned tail
//     slice of existing d_shared_big_ (>= 144 MiB), strictly fail-closed on overlap or size checks.
//   - Exact lossless verification: T=0 greedy bit-exact AND T>0 coupled Gumbel-Max/DICE (TVD=0.0).
//   - Default OFF (NEFON_HSR_HORIZON_SPEC=0): zero overhead, zero allocations, 0-ULP unchanged.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace hf::nemochonk::hsr {

inline constexpr bool     kDefaultEnabled             = false;
inline constexpr int      kMinK1                      = 4;
inline constexpr int      kMaxK1                      = 24;
inline constexpr int      kDefaultMaxK1               = 16;
inline constexpr float    kMinDriftTau                = 0.05f;
inline constexpr float    kMaxDriftTau                = 0.50f;
inline constexpr float    kDefaultDriftTau            = 0.18f;

inline constexpr size_t   kSharedBigMinBytesForHsr    = 144ULL << 20; // 144 MiB runtime minimum
inline constexpr size_t   kCoreV75sSsmBytes           = 25165824ULL;  // 32 * 24 * 64 * 128 * 4
inline constexpr size_t   kCoreV75sConvBytes          = 6488064ULL;   // 32 * 16896 * 3 * 4
inline constexpr size_t   kCoreV75sTotalGdpStateBytes = kCoreV75sSsmBytes + kCoreV75sConvBytes;
inline constexpr size_t   kCoreV75sV4SsmBytes         = 6291456ULL;   // 8 * 24 * 64 * 128 * 4 (6.00 MiB)
inline constexpr size_t   kCoreV75sV4ConvBytes        = 1622016ULL;   // 8 * 16896 * 3 * 4 (~1.55 MiB)
inline constexpr size_t   kCoreV75sTotalV4GdpBytes    = kCoreV75sV4SsmBytes + kCoreV75sV4ConvBytes;
inline constexpr size_t   kCoreV75sTotalWithV4Bytes   = kCoreV75sTotalGdpStateBytes + kCoreV75sTotalV4GdpBytes;

static_assert(kSharedBigMinBytesForHsr >= (144ULL << 20), "HSR requires >= 144 MiB d_shared_big_");
static_assert(kCoreV75sTotalGdpStateBytes == 31653888ULL, "Core v7.5-S GDP3 state size mismatch");
static_assert(kCoreV75sTotalV4GdpBytes == 7913472ULL, "Core v7.5-S V4 m=2 GDP3 state size mismatch");
static_assert(kCoreV75sTotalWithV4Bytes == 39567360ULL, "Core v7.5-S Base+V4 GDP3 state size mismatch");
static_assert(kMinK1 >= 1 && kDefaultMaxK1 >= kMinK1 && kDefaultMaxK1 <= kMaxK1, "Invalid HSR K1 bounds");

// Grounded Core v7.5-S Base M=4 / Box64-30% defaults (ZOOMOUT_NEON2 §5.2).
inline constexpr double   kDefaultTSnapMs             = 0.072;        // 2 * 30.19 MiB / 850 GB/s
inline constexpr double   kDefaultTFastMsPerTok       = 1.0 / 0.350;  // 350 tok/s inner mFlashKV rate
inline constexpr double   kDefaultTVerifyBaseMs       = 4.72;         // M=4 -> 6.25 ms, M=17 -> 11.22 ms
inline constexpr double   kDefaultTVerifyPerTokMs     = 0.3825;
inline constexpr double   kDefaultStdM4NonScanMs      = 6.692;        // 6.25 trunk + 0.442 draft
inline constexpr double   kDefaultStdM4ExpectedToks   = 2.0;
inline constexpr double   kDefaultInitialAlpha        = 0.94;
inline constexpr double   kMinAlphaEngage             = 0.78;
inline constexpr double   kMaxAlpha                   = 0.999;
inline constexpr double   kMinAlpha                   = 0.50;

inline constexpr uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline constexpr size_t align_up_256(size_t n) noexcept {
    return (n + 255ULL) & ~255ULL;
}

inline constexpr size_t align_down_256(size_t n) noexcept {
    return n & ~255ULL;
}

// ---------------------------------------------------------------------------
// Zero-New-VRAM GDP Snapshot Slice Planner inside idle d_shared_big_ tail
// ---------------------------------------------------------------------------
struct HsrSnapshotSlicePlan {
    bool   valid             = false;
    // Wave-110: true when the slice lives in caller-owned host memory (plan_host_gdp_snapshot) because
    // d_shared_big_ is too small for the VRAM tail slice. Offsets then index the host buffer.
    bool   host_backed       = false;
    size_t slice_offset      = 0;
    size_t ssm_offset        = 0;
    size_t ssm_bytes         = 0;
    size_t conv_offset       = 0;
    size_t conv_bytes        = 0;
    size_t v4_ssm_offset     = 0;
    size_t v4_ssm_bytes      = 0;
    size_t v4_conv_offset    = 0;
    size_t v4_conv_bytes     = 0;
    size_t total_slice_bytes = 0;
};

// Places [ssm | conv | optional v4_ssm | optional v4_conv] (each 256-B aligned) at the top tail
// of d_shared_big_, strictly verifying capacity >= 144 MiB and zero overlap with any active alias
// [0, max_active_alias_end_bytes). Fail-closed on overflow, undersized pool, partial V4 pair, or overlap.
inline constexpr HsrSnapshotSlicePlan plan_shared_big_gdp_snapshot_slice(
    size_t shared_big_bytes,
    size_t max_active_alias_end_bytes,
    size_t ssm_bytes,
    size_t conv_bytes,
    size_t v4_ssm_bytes = 0,
    size_t v4_conv_bytes = 0) noexcept
{
    HsrSnapshotSlicePlan p{};
    if (shared_big_bytes < kSharedBigMinBytesForHsr) return p;
    if (ssm_bytes == 0 || conv_bytes == 0) return p;
    if ((v4_ssm_bytes == 0) != (v4_conv_bytes == 0)) return p;
    constexpr size_t kMaxSz = ~size_t(0);
    if (ssm_bytes > kMaxSz - 255ULL || conv_bytes > kMaxSz - 255ULL ||
        v4_ssm_bytes > kMaxSz - 255ULL || v4_conv_bytes > kMaxSz - 255ULL) {
        return p;
    }
    const size_t ssm_aligned = align_up_256(ssm_bytes);
    const size_t conv_aligned = align_up_256(conv_bytes);
    const size_t v4_ssm_aligned = (v4_ssm_bytes > 0) ? align_up_256(v4_ssm_bytes) : 0ULL;
    const size_t v4_conv_aligned = (v4_conv_bytes > 0) ? align_up_256(v4_conv_bytes) : 0ULL;
    if (ssm_aligned > kMaxSz - conv_aligned) return p;
    size_t total = ssm_aligned + conv_aligned;
    if (v4_ssm_aligned > kMaxSz - total) return p;
    total += v4_ssm_aligned;
    if (v4_conv_aligned > kMaxSz - total) return p;
    total += v4_conv_aligned;
    const size_t end_aligned = align_down_256(shared_big_bytes);
    if (total > end_aligned) return p;
    const size_t slice_off = end_aligned - total;
    if (slice_off < max_active_alias_end_bytes) return p;
    p.valid = true;
    p.slice_offset = slice_off;
    p.ssm_offset = slice_off;
    p.ssm_bytes = ssm_bytes;
    p.conv_offset = slice_off + ssm_aligned;
    p.conv_bytes = conv_bytes;
    if (v4_ssm_bytes > 0) {
        p.v4_ssm_offset = p.conv_offset + conv_aligned;
        p.v4_ssm_bytes = v4_ssm_bytes;
        p.v4_conv_offset = p.v4_ssm_offset + v4_ssm_aligned;
        p.v4_conv_bytes = v4_conv_bytes;
    }
    p.total_slice_bytes = total;
    return p;
}

// Wave-110 Track D: host-memory fallback for the same [ssm | conv | optional v4_ssm | optional v4_conv]
// snapshot when d_shared_big_ cannot host the VRAM tail slice. With NEFON_DSA_STREAM_KEY_BLOCK=65536 and
// chunk=1024 the pool is only 56 MiB (16 MiB above d_idx_scores_), i.e. below the 144 MiB floor, and
// d_scratch_bf16_ is the live EXL3/MoE workspace of the peek's own forward passes, so no VRAM alias is
// safe. Offsets index a caller-owned host buffer: 0 B VRAM and disjoint from every GPU scratch alias.
inline constexpr HsrSnapshotSlicePlan plan_host_gdp_snapshot(
    size_t ssm_bytes,
    size_t conv_bytes,
    size_t v4_ssm_bytes = 0,
    size_t v4_conv_bytes = 0) noexcept
{
    HsrSnapshotSlicePlan p{};
    if (ssm_bytes == 0 || conv_bytes == 0) return p;
    if ((v4_ssm_bytes == 0) != (v4_conv_bytes == 0)) return p;
    constexpr size_t kMaxSz = ~size_t(0);
    if (ssm_bytes > kMaxSz - 255ULL || conv_bytes > kMaxSz - 255ULL ||
        v4_ssm_bytes > kMaxSz - 255ULL || v4_conv_bytes > kMaxSz - 255ULL) {
        return p;
    }
    const size_t ssm_aligned = align_up_256(ssm_bytes);
    const size_t conv_aligned = align_up_256(conv_bytes);
    const size_t v4_ssm_aligned = (v4_ssm_bytes > 0) ? align_up_256(v4_ssm_bytes) : 0ULL;
    const size_t v4_conv_aligned = (v4_conv_bytes > 0) ? align_up_256(v4_conv_bytes) : 0ULL;
    if (ssm_aligned > kMaxSz - conv_aligned) return p;
    size_t total = ssm_aligned + conv_aligned;
    if (v4_ssm_aligned > kMaxSz - total) return p;
    total += v4_ssm_aligned;
    if (v4_conv_aligned > kMaxSz - total) return p;
    total += v4_conv_aligned;
    p.valid        = true;
    p.host_backed  = true;
    p.slice_offset = 0;
    p.ssm_offset   = 0;
    p.ssm_bytes    = ssm_bytes;
    p.conv_offset  = ssm_aligned;
    p.conv_bytes   = conv_bytes;
    if (v4_ssm_bytes > 0) {
        p.v4_ssm_offset = p.conv_offset + conv_aligned;
        p.v4_ssm_bytes  = v4_ssm_bytes;
        p.v4_conv_offset = p.v4_ssm_offset + v4_ssm_aligned;
        p.v4_conv_bytes  = v4_conv_bytes;
    }
    p.total_slice_bytes = total;
    return p;
}

// ---------------------------------------------------------------------------
// Configuration & Telemetry
// ---------------------------------------------------------------------------
struct HsrConfig {
    bool   enabled              = kDefaultEnabled;
    int    max_k1               = kDefaultMaxK1;
    float  drift_tau            = kDefaultDriftTau;
    double ema_decay            = 0.15;
    double t_snap_ms            = kDefaultTSnapMs;
    double t_verify_base_ms     = kDefaultTVerifyBaseMs;
    double t_std_m4_non_scan_ms = kDefaultStdM4NonScanMs;
    double std_expected_tokens  = kDefaultStdM4ExpectedToks;
    double min_alpha_engage     = kMinAlphaEngage;

    HsrConfig sanitized() const noexcept {
        HsrConfig c = *this;
        c.max_k1 = std::clamp(c.max_k1, kMinK1, kMaxK1);
        c.drift_tau = std::isfinite(c.drift_tau)
            ? std::clamp(c.drift_tau, kMinDriftTau, kMaxDriftTau)
            : kDefaultDriftTau;
        c.ema_decay = std::isfinite(c.ema_decay)
            ? std::clamp(c.ema_decay, 0.01, 0.90)
            : 0.15;
        if (!std::isfinite(c.t_snap_ms) || c.t_snap_ms < 0.0) c.t_snap_ms = kDefaultTSnapMs;
        if (!std::isfinite(c.t_verify_base_ms) || c.t_verify_base_ms < 0.0) {
            c.t_verify_base_ms = kDefaultTVerifyBaseMs;
        }
        if (!std::isfinite(c.t_std_m4_non_scan_ms) || c.t_std_m4_non_scan_ms <= 0.0) {
            c.t_std_m4_non_scan_ms = kDefaultStdM4NonScanMs;
        }
        if (!std::isfinite(c.std_expected_tokens) || c.std_expected_tokens <= 0.0) {
            c.std_expected_tokens = kDefaultStdM4ExpectedToks;
        }
        if (!std::isfinite(c.min_alpha_engage)) c.min_alpha_engage = kMinAlphaEngage;
        c.min_alpha_engage = std::clamp(c.min_alpha_engage, kMinAlpha, kMaxAlpha);
        return c;
    }
};

struct HsrStats {
    uint64_t hsr_rounds              = 0;
    uint64_t hsr_drafted             = 0;
    uint64_t hsr_accepted            = 0;
    uint64_t hsr_early_flushes       = 0;
    uint64_t hsr_nan_flushes         = 0;
    int      hsr_k1_star             = 0;
    double   alpha_ema               = kDefaultInitialAlpha;
    double   t_scan_ema_ms           = 0.0;
    double   t_fast_ema_ms           = kDefaultTFastMsPerTok;
    double   t_verify_per_tok_ema_ms = kDefaultTVerifyPerTokMs;
    double   best_rate_tok_per_ms    = 0.0;
    double   baseline_rate_tok_per_ms = 0.0;
};

// ---------------------------------------------------------------------------
// Exact Online Dinkelbach Horizon Controller
// ---------------------------------------------------------------------------
class HsrDinkelbachController {
public:
    explicit HsrDinkelbachController(const HsrConfig& cfg = {}) noexcept
        : cfg_(cfg.sanitized()) {}

    void configure(const HsrConfig& cfg) noexcept {
        cfg_ = cfg.sanitized();
        last_k1_star_ = 0;
        last_best_rate_ = 0.0;
        last_base_rate_ = 0.0;
    }

    void reset_stats() noexcept {
        hsr_rounds_ = 0;
        hsr_drafted_ = 0;
        hsr_accepted_ = 0;
        hsr_early_flushes_ = 0;
        hsr_nan_flushes_ = 0;
        last_k1_star_ = 0;
        alpha_ema_ = kDefaultInitialAlpha;
        t_scan_ema_ms_ = 0.0;
        t_fast_ema_ms_ = kDefaultTFastMsPerTok;
        t_verify_per_tok_ema_ms_ = kDefaultTVerifyPerTokMs;
        last_best_rate_ = 0.0;
        last_base_rate_ = 0.0;
    }

    void seed_timings(
        double t_scan_ms,
        double t_fast_ms = kDefaultTFastMsPerTok,
        double t_verify_per_tok_ms = kDefaultTVerifyPerTokMs,
        double alpha = kDefaultInitialAlpha) noexcept
    {
        if (std::isfinite(t_scan_ms) && t_scan_ms >= 0.0) t_scan_ema_ms_ = t_scan_ms;
        if (std::isfinite(t_fast_ms) && t_fast_ms > 0.0) t_fast_ema_ms_ = t_fast_ms;
        if (std::isfinite(t_verify_per_tok_ms) && t_verify_per_tok_ms >= 0.0) {
            t_verify_per_tok_ema_ms_ = t_verify_per_tok_ms;
        }
        if (std::isfinite(alpha)) {
            alpha_ema_ = std::clamp(alpha, kMinAlpha, kMaxAlpha);
        }
    }

    const HsrConfig& config() const noexcept { return cfg_; }
    double alpha_ema() const noexcept { return alpha_ema_; }
    double t_scan_ema_ms() const noexcept { return t_scan_ema_ms_; }
    double t_fast_ema_ms() const noexcept { return t_fast_ema_ms_; }
    double t_verify_per_tok_ema_ms() const noexcept { return t_verify_per_tok_ema_ms_; }
    int last_k1_star() const noexcept { return last_k1_star_; }

    // E[L(K_1)] = 1 + sum_{j=1}^{K_1} alpha^j = (1 - alpha^{K_1 + 1}) / (1 - alpha)
    static double expected_tokens(int k1, double alpha) noexcept {
        if (k1 <= 0) return 1.0;
        const double a = std::clamp(alpha, 0.0, 1.0);
        if (1.0 - a < 1.0e-12) return static_cast<double>(k1 + 1);
        return (1.0 - std::pow(a, static_cast<double>(k1 + 1))) / (1.0 - a);
    }

    double verify_pass_ms(int k1) const noexcept {
        return t_scan_ema_ms_ + cfg_.t_verify_base_ms +
               static_cast<double>(k1 + 1) * t_verify_per_tok_ema_ms_;
    }

    double predicted_round_ms(int k1) const noexcept {
        if (k1 <= 0) return cfg_.t_std_m4_non_scan_ms + t_scan_ema_ms_;
        return cfg_.t_snap_ms + static_cast<double>(k1) * t_fast_ema_ms_ + verify_pass_ms(k1);
    }

    double predicted_tok_per_ms(int k1) const noexcept {
        if (k1 <= 0) return baseline_rate_tok_per_ms();
        const double t = predicted_round_ms(k1);
        if (t <= 0.0 || !std::isfinite(t)) return 0.0;
        return expected_tokens(k1, alpha_ema_) / t;
    }

    double baseline_rate_tok_per_ms() const noexcept {
        const double t = cfg_.t_std_m4_non_scan_ms + t_scan_ema_ms_;
        if (t <= 0.0 || !std::isfinite(t)) return 0.0;
        return cfg_.std_expected_tokens / t;
    }

    double predicted_speedup(int k1) const noexcept {
        const double base = baseline_rate_tok_per_ms();
        if (base <= 0.0) return 1.0;
        const double r = predicted_tok_per_ms(k1);
        return (r > base) ? (r / base) : 1.0;
    }

    // Exact Dinkelbach fractional-programming solver over K_1 in {0} U [4, max_k1].
    // Returns 0 (auto-disengage, 0.00 ms overhead) when disabled, pre-spill, non-finite,
    // alpha < min_alpha_engage, or when no K_1 in [4, max_k1] strictly beats standard M=4.
    int solve_optimal_k1(bool post_spill) noexcept {
        last_base_rate_ = baseline_rate_tok_per_ms();
        last_best_rate_ = last_base_rate_;
        last_k1_star_ = 0;

        if (!cfg_.enabled || !post_spill) return 0;
        if (!std::isfinite(t_scan_ema_ms_) || !std::isfinite(t_fast_ema_ms_) ||
            !std::isfinite(t_verify_per_tok_ema_ms_) || !std::isfinite(alpha_ema_)) {
            return 0;
        }
        if (t_scan_ema_ms_ <= 0.0 || t_fast_ema_ms_ <= 0.0 || last_base_rate_ <= 0.0) {
            return 0;
        }
        if (alpha_ema_ < cfg_.min_alpha_engage) {
            return 0;
        }

        // Exact Dinkelbach iteration: lambda_{r+1} = max_K E[L(K)] / T(K)
        // maximizing linearized surrogate phi(K; lambda) = E[L(K)] - lambda * T(K).
        double lambda = last_base_rate_;
        int best_k = 0;
        double best_rate = last_base_rate_;
        for (int iter = 0; iter < 16; ++iter) {
            int argmax_k = 0;
            double best_phi = 0.0; // K_1 = 0 baseline sits at phi = 0 when lambda == base_rate
            for (int k = kMinK1; k <= cfg_.max_k1; ++k) {
                const double e = expected_tokens(k, alpha_ema_);
                const double t = predicted_round_ms(k);
                if (t <= 0.0 || !std::isfinite(e) || !std::isfinite(t)) continue;
                const double phi = e - lambda * t;
                if (phi > best_phi + 1.0e-12) {
                    best_phi = phi;
                    argmax_k = k;
                }
            }
            if (argmax_k == 0) {
                break;
            }
            const double cand_rate = predicted_tok_per_ms(argmax_k);
            if (!std::isfinite(cand_rate) || cand_rate <= lambda + 1.0e-12) {
                if (cand_rate > best_rate) {
                    best_rate = cand_rate;
                    best_k = argmax_k;
                }
                break;
            }
            lambda = cand_rate;
            best_rate = cand_rate;
            best_k = argmax_k;
        }

        last_k1_star_ = best_k;
        last_best_rate_ = best_rate;
        return best_k;
    }

    // Updates EMAs and counters after a macro-verify round. Non-finite/negative inputs ignored.
    void observe_round(
        int drafted,
        int accepted,
        bool early_flushed,
        bool nan_flushed,
        double t_scan_ms,
        double t_fast_per_tok_ms,
        double t_verify_per_tok_ms) noexcept
    {
        ++hsr_rounds_;
        if (drafted > 0) hsr_drafted_ += static_cast<uint64_t>(drafted);
        if (accepted > 0) hsr_accepted_ += static_cast<uint64_t>(accepted);
        if (early_flushed) ++hsr_early_flushes_;
        if (nan_flushed) ++hsr_nan_flushes_;

        const double w = cfg_.ema_decay;
        if (std::isfinite(t_scan_ms) && t_scan_ms >= 0.0) {
            t_scan_ema_ms_ = (t_scan_ema_ms_ <= 0.0)
                ? t_scan_ms
                : (1.0 - w) * t_scan_ema_ms_ + w * t_scan_ms;
        }
        if (std::isfinite(t_fast_per_tok_ms) && t_fast_per_tok_ms > 0.0) {
            t_fast_ema_ms_ = (1.0 - w) * t_fast_ema_ms_ + w * t_fast_per_tok_ms;
        }
        if (std::isfinite(t_verify_per_tok_ms) && t_verify_per_tok_ms >= 0.0) {
            t_verify_per_tok_ema_ms_ = (1.0 - w) * t_verify_per_tok_ema_ms_ + w * t_verify_per_tok_ms;
        }
        if (drafted > 0 && accepted >= 0 && accepted <= drafted) {
            // Maximum-likelihood geometric survival estimate from censored burst length:
            // accepted successes + (1 failure if accepted < drafted).
            const double failures = (accepted < drafted) ? 1.0 : 0.0;
            const double obs_alpha = std::clamp(
                static_cast<double>(accepted) / (static_cast<double>(accepted) + failures + 1.0e-9),
                kMinAlpha, kMaxAlpha);
            alpha_ema_ = std::clamp((1.0 - w) * alpha_ema_ + w * obs_alpha, kMinAlpha, kMaxAlpha);
        }
    }

    HsrStats stats() const noexcept {
        HsrStats s{};
        s.hsr_rounds = hsr_rounds_;
        s.hsr_drafted = hsr_drafted_;
        s.hsr_accepted = hsr_accepted_;
        s.hsr_early_flushes = hsr_early_flushes_;
        s.hsr_nan_flushes = hsr_nan_flushes_;
        s.hsr_k1_star = last_k1_star_;
        s.alpha_ema = alpha_ema_;
        s.t_scan_ema_ms = t_scan_ema_ms_;
        s.t_fast_ema_ms = t_fast_ema_ms_;
        s.t_verify_per_tok_ema_ms = t_verify_per_tok_ema_ms_;
        s.best_rate_tok_per_ms = last_best_rate_;
        s.baseline_rate_tok_per_ms = last_base_rate_;
        return s;
    }

private:
    HsrConfig cfg_{};
    uint64_t  hsr_rounds_ = 0;
    uint64_t  hsr_drafted_ = 0;
    uint64_t  hsr_accepted_ = 0;
    uint64_t  hsr_early_flushes_ = 0;
    uint64_t  hsr_nan_flushes_ = 0;
    int       last_k1_star_ = 0;
    double    alpha_ema_ = kDefaultInitialAlpha;
    double    t_scan_ema_ms_ = 0.0;
    double    t_fast_ema_ms_ = kDefaultTFastMsPerTok;
    double    t_verify_per_tok_ema_ms_ = kDefaultTVerifyPerTokMs;
    double    last_best_rate_ = 0.0;
    double    last_base_rate_ = 0.0;
};

// ---------------------------------------------------------------------------
// DSA Query-Cosine Drift Detector (early flush at delta_r >= 0.18 or NaN)
// ---------------------------------------------------------------------------
struct HsrDriftResult {
    bool  flush          = false;
    bool  nan_or_invalid = false;
    float cosine         = 1.0f;
    float delta_r        = 0.0f;
};

class HsrQueryDriftMonitor {
public:
    explicit HsrQueryDriftMonitor(float drift_tau = kDefaultDriftTau) noexcept {
        set_drift_tau(drift_tau);
    }

    void set_drift_tau(float drift_tau) noexcept {
        drift_tau_ = std::isfinite(drift_tau)
            ? std::clamp(drift_tau, kMinDriftTau, kMaxDriftTau)
            : kDefaultDriftTau;
    }

    float drift_tau() const noexcept { return drift_tau_; }
    bool anchored() const noexcept { return anchored_; }
    int dim() const noexcept { return dim_; }

    void reset() noexcept {
        q_anchor_unit_.clear();
        dim_ = 0;
        anchored_ = false;
    }

    // Stores unit-normalized q_anchor. Returns false on null/empty/zero/non-finite vector.
    bool set_anchor(const float* q_anchor, int dim) {
        reset();
        if (!q_anchor || dim <= 0) return false;
        double norm_sq = 0.0;
        for (int i = 0; i < dim; ++i) {
            const float v = q_anchor[i];
            if (!std::isfinite(v)) return false;
            norm_sq += static_cast<double>(v) * static_cast<double>(v);
        }
        if (norm_sq <= 1.0e-24 || !std::isfinite(norm_sq)) return false;
        const double inv_norm = 1.0 / std::sqrt(norm_sq);
        q_anchor_unit_.resize(static_cast<size_t>(dim));
        for (int i = 0; i < dim; ++i) {
            q_anchor_unit_[static_cast<size_t>(i)] = static_cast<float>(static_cast<double>(q_anchor[i]) * inv_norm);
        }
        dim_ = dim;
        anchored_ = true;
        return true;
    }

    // Computes delta_r = 1 - cos(q_cur, q_anchor); fail-closed flush on NaN/Inf/zero/unanchored.
    HsrDriftResult check_step(const float* q_cur, int dim) const noexcept {
        HsrDriftResult res{};
        if (!anchored_ || !q_cur || dim != dim_ || dim <= 0) {
            res.flush = true;
            res.nan_or_invalid = true;
            res.cosine = 0.0f;
            res.delta_r = 1.0f;
            return res;
        }
        double dot = 0.0;
        double norm_sq = 0.0;
        for (int i = 0; i < dim; ++i) {
            const float c = q_cur[i];
            if (!std::isfinite(c)) {
                res.flush = true;
                res.nan_or_invalid = true;
                res.cosine = 0.0f;
                res.delta_r = 1.0f;
                return res;
            }
            const double cd = static_cast<double>(c);
            dot += static_cast<double>(q_anchor_unit_[static_cast<size_t>(i)]) * cd;
            norm_sq += cd * cd;
        }
        if (norm_sq <= 1.0e-24 || !std::isfinite(norm_sq) || !std::isfinite(dot)) {
            res.flush = true;
            res.nan_or_invalid = true;
            res.cosine = 0.0f;
            res.delta_r = 1.0f;
            return res;
        }
        const double cos_val = std::clamp(dot / std::sqrt(norm_sq), -1.0, 1.0);
        res.cosine = static_cast<float>(cos_val);
        res.delta_r = static_cast<float>(1.0 - cos_val);
        res.flush = !std::isfinite(res.delta_r) || (res.delta_r >= drift_tau_);
        return res;
    }

private:
    float              drift_tau_ = kDefaultDriftTau;
    std::vector<float> q_anchor_unit_;
    int                dim_ = 0;
    bool               anchored_ = false;
};

// ---------------------------------------------------------------------------
// Coupled Lossless Verifier (Exact T=0 greedy + Exact T>0 Gumbel-Max / DICE, TVD = 0.0)
// ---------------------------------------------------------------------------
inline double hsr_uniform_open01(uint64_t step_seed, int token_id) noexcept {
    const uint64_t r = splitmix64(step_seed ^ (static_cast<uint64_t>(static_cast<uint32_t>(token_id)) * 0x9E3779B97F4A7C15ULL));
    // Strictly inside (0, 1): 53-bit mantissa mapped to [0.5 * 2^-53, 1 - 0.5 * 2^-53].
    const uint64_t mant = r >> 11; // [0, 2^53)
    return (static_cast<double>(mant) + 0.5) * (1.0 / 9007199254740992.0);
}

inline double hsr_gumbel_noise(uint64_t step_seed, int token_id) noexcept {
    const double u = hsr_uniform_open01(step_seed, token_id);
    return -std::log(-std::log(u));
}

// Samples exact argmax (temperature <= 0) or exact coupled Gumbel-Max/DICE draw (temperature > 0).
// Returns -1 if logits are null, vocab <= 0, temperature invalid, or any logit is non-finite.
inline int32_t hsr_sample_coupled_dice(
    const float* logits,
    int vocab,
    float temperature,
    uint64_t step_seed) noexcept
{
    if (!logits || vocab <= 0 || !std::isfinite(temperature)) return -1;
    const bool greedy = (temperature <= 0.0f);
    const double inv_t = greedy ? 1.0 : (1.0 / static_cast<double>(temperature));
    if (!std::isfinite(inv_t)) return -1;

    int32_t best_id = 0;
    double best_score = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < vocab; ++i) {
        const float z = logits[i];
        if (!std::isfinite(z)) return -1;
        const double score = greedy
            ? static_cast<double>(z)
            : (static_cast<double>(z) * inv_t + hsr_gumbel_noise(step_seed, i));
        if (score > best_score) {
            best_score = score;
            best_id = static_cast<int32_t>(i);
        }
    }
    return best_id;
}

struct HsrVerifyResult {
    bool                 valid            = false;
    int                  accepted_count   = 0;   // in [0, drafted_count]
    int32_t              next_token       = -1;  // exact verify replacement or bonus token
    int                  total_emitted    = 0;   // accepted_count + 1 when valid
    std::vector<int32_t> emitted_tokens;         // exact committed sequence [accepted..., next_token]
};

// Verifies drafted_tokens[0..drafted_count-1] against exact full-context verify logits
// verify_logits_rows[0..drafted_count] (each length vocab, contiguous row-major) using
// identical per-step seed step_seeds[j] = S_{t+j} for draft step j and verify position j.
//
// Proof of exactness (TVD = 0.0):
//   - At T = 0: hsr_sample_coupled_dice returns exact argmax(verify_logits[j]).
//   - At T > 0: hsr_sample_coupled_dice returns exact Gumbel-Max draw ~ softmax(verify_logits[j] / T)
//     under seed S_{t+j}. Accepting iff drafted[j] == target[j] and emitting target[j] on first
//     mismatch (or target[drafted_count] as bonus) produces sample-by-sample identical output
//     to unaccelerated Full-8M decoding with the same seeds S_{t+j} — exact TVD = 0.0!
inline HsrVerifyResult hsr_verify_draft_coupled(
    const int32_t* drafted_tokens,
    int drafted_count,
    const float* verify_logits_rows,
    int vocab,
    float temperature,
    const uint64_t* step_seeds) noexcept
{
    HsrVerifyResult out{};
    if (drafted_count < 0 || vocab <= 0 || !verify_logits_rows || !step_seeds) return out;
    if (drafted_count > 0 && !drafted_tokens) return out;

    out.emitted_tokens.reserve(static_cast<size_t>(drafted_count) + 1u);
    int n_acc = 0;
    for (int j = 0; j < drafted_count; ++j) {
        const float* row = verify_logits_rows + static_cast<size_t>(j) * static_cast<size_t>(vocab);
        const int32_t target_tok = hsr_sample_coupled_dice(row, vocab, temperature, step_seeds[j]);
        if (target_tok < 0) return HsrVerifyResult{};
        if (drafted_tokens[j] == target_tok) {
            out.emitted_tokens.push_back(target_tok);
            ++n_acc;
        } else {
            out.accepted_count = n_acc;
            out.next_token = target_tok;
            out.emitted_tokens.push_back(target_tok);
            out.total_emitted = n_acc + 1;
            out.valid = true;
            return out;
        }
    }

    const float* bonus_row =
        verify_logits_rows + static_cast<size_t>(drafted_count) * static_cast<size_t>(vocab);
    const int32_t bonus_tok = hsr_sample_coupled_dice(bonus_row, vocab, temperature, step_seeds[drafted_count]);
    if (bonus_tok < 0) return HsrVerifyResult{};
    out.accepted_count = n_acc;
    out.next_token = bonus_tok;
    out.emitted_tokens.push_back(bonus_tok);
    out.total_emitted = n_acc + 1;
    out.valid = true;
    return out;
}

} // namespace hf::nemochonk::hsr
