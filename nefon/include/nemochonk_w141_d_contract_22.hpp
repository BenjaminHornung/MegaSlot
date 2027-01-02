#pragma once

// ---------------------------------------------------------------------------
// Wave-141-D / CONTRACT_22 — C++20 foundation (DEFAULT OFF, 0 B VRAM, 0% GPU).
//
//   Pillar 1  W139-E SYSFS KFD-drift forensics + pool-reset guard
//             (analyze_sysfs_drift / project_sysfs_headroom /
//              evaluate_sysfs_trigger / evaluate_drift_fix_policy /
//              verify_compaction_ab)
//   Pillar 2  ST06 $18.20 exact tail-bucket sparse Top-K QAD calculator + K gate
//             (softmax / sparse_topk_kl / tail_mass_gate / zipf_tail_mass /
//              peaked_tail_mass / iid_gaussian_tail_mass / sparse_teacher_bytes /
//              full_teacher_bytes / sparse_footprint / parse_multiplier_claim /
//              evaluate_step_multiplier_claim / enforce_step_multiplier /
//              finite_difference_gradient)
//   Pillar 3  token focusing + anti-forgetting replay mix + Spot-vs-OD
//             (token_focusing / evaluate_focusing_claim / replay_drift_pp /
//              optimize_replay_mix / validate_replay_mix / spot_vs_od /
//              spot_breakeven_mtbf_s / st06_reference_ledger /
//              evaluate_st06_ledger)
//   Pillar 4  W139 B=4 roofline + PCIe x4 wire cap
//             (evaluate_w139_roofline / w139_fallback_rate /
//              pcie_wire_bytes_per_token / kv_sidecar_bound /
//              kv_full_read_cap_tok_s / prefix_load_link_fraction)
//
// Python parity reference (read-only, not a build dependency):
//   /home/hornung/AI/nemochonk-lab/nemochonk_torch/
//     core_v8_st06_sparse_qad_and_sysfs_drift_guard.py
// Contract: /home/hornung/AI/scratch/CONTRACT_22_N80_W139E_SYSFS_DRIFT_AND_ST06_QAD.md
//
// Pure C++20, zero external deps, host-only (no HIP/CUDA headers). Fail-closed:
// every numeric input is validated (finite, in range, above the 1e-300
// underflow floor) before use, and every derived value is re-checked for
// finiteness. Deliberately no <regex>: the multiplier-claim grammar is parsed by
// hand so the header stays clean under GCC-15 -Wmaybe-uninitialized.
//
// Intentional deltas vs. the Python reference module (both are Python-only
// process hardening, not contract semantics; see w141_d_contract_22.md):
//   * the canonical-JSON SHA-256 result digests (result_sha256 / grad_sha256 /
//     audit_sha256) and the frozen-record tamper guard are not reproduced;
//   * the CWE-532 secret-canary scanner (needs <regex>) is not reproduced, so a
//     canary-looking multiplier claim is rejected as "not a numeric form"
//     instead of raising SecretCanaryError.
// Both are reject-only layers: omitting them cannot make a KILL pass.
// ---------------------------------------------------------------------------

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace hf::nemochonk::w141d {

// ---------------------------------------------------------------------------
// Pillar 1 constants — W139-E SYSFS vs hipMemGetInfo KFD drift [M-mission].
// ---------------------------------------------------------------------------
inline constexpr double kSysfsAlertMib = 10.0;          // alert when sysfs_free <= 10 MiB
inline constexpr double kBlindSpotMinMarginMib = 140.0; // hip overstates free by 140.6 MiB @ t=37.51
inline constexpr double kKibPerReqRatioTol = 0.10;      // compaction A/B: |ratio - 1| <= 10 %
inline constexpr double kPoolResetMinCooldownMin = 10.0;
inline constexpr double kKfdPageMib = 2.0;              // 158 MiB = 79 x 2 MiB KFD pages
inline constexpr double kSysfsPoolFullMib = 50.0;       // XTX VRAM sysfs free at t=0
inline constexpr double kHipPostFillFreeMib = 158.0;    // pegged 7.45..37.51 min
inline constexpr double kGttFreeMib = 46.0;             // flat
inline constexpr double kPro7FreeMib = 184.0;           // flat

// Snapshot order: (t_min, sysfs_free_mib, hip_free_mib, evictions,
//                  requests, captures, decode_tok)
inline constexpr std::array<double, 4> kSoakTMin = {0.0, 7.45, 22.44, 37.51};
inline constexpr std::array<double, 4> kSoakSysfsFreeMib = {50.0, 32.8, 24.2, 17.4};
inline constexpr std::array<double, 4> kSoakHipFreeMib = {232.0, 158.0, 158.0, 158.0};
inline constexpr std::array<std::int64_t, 4> kSoakEvictions = {0, 20, 78, 97};
inline constexpr std::array<std::int64_t, 4> kSoakRequests = {4, 73, 241, 418};
inline constexpr std::array<std::int64_t, 4> kSoakCaptures = {18, 85, 145, 164};
inline constexpr std::array<std::int64_t, 4> kSoakDecodeTok = {0, 46297, 137463, 234670};

inline constexpr std::array<std::string_view, 4> kDriverNames = {
    "evictions", "captures", "requests", "decode_tok"};
inline constexpr std::array<std::string_view, 3> kTriggerSources = {
    "hip_mem_get_info", "sysfs_free", "min_hip_sysfs"};

inline constexpr std::string_view kDecisionOk = "OK";
inline constexpr std::string_view kDecisionAlertCooldown = "ALERT_COOLDOWN";
inline constexpr std::string_view kDecisionAlertWaitWindow = "ALERT_WAIT_WINDOW";
inline constexpr std::string_view kDecisionPoolReset = "POOL_RESET";

inline constexpr std::size_t kMaxSnapshots = 4096;
inline constexpr double kMaxFreeMib = 1.0e6;
inline constexpr std::int64_t kMaxCounter = 1LL << 53;

// Closed verdict / reason vocabulary (never caller text).
inline constexpr std::string_view kGo = "GO";
inline constexpr std::string_view kCondGo = "COND_GO";
inline constexpr std::string_view kKill = "KILL";
inline constexpr std::string_view kInconclusive = "INCONCLUSIVE";

inline constexpr std::string_view kRB4Mask = "B4_HARD_MASK_NO_CAUSAL_PATH_TO_KFD";
inline constexpr std::string_view kRHipBlind = "HIP_MEM_GET_INFO_BLIND_TO_KFD_DRIFT";
inline constexpr std::string_view kREvictions = "EVICTIONS_COST_JUMPED_2_41X_NOT_PROPORTIONAL";
inline constexpr std::string_view kRCaptures = "CAPTURES_COLLINEAR_WITH_EVICTIONS_2_50X";
inline constexpr std::string_view kRZeroIdle = "ZERO_IDLE_DISCIPLINE_VIOLATION";
inline constexpr std::string_view kRCooldown = "RESET_THRASH_COOLDOWN_BELOW_FLOOR";
inline constexpr std::string_view kRMargin = "BLIND_SPOT_MARGIN_BELOW_140_MIB";
inline constexpr std::string_view kRAlertAbove = "ALERT_THRESHOLD_ABOVE_10_MIB";
inline constexpr std::string_view kRRequests = "REQUESTS_SUBLINEAR_LEADING_HYPOTHESIS";
inline constexpr std::string_view kRDecode = "DECODE_TOK_COLLINEAR_WITH_REQUESTS";
inline constexpr std::string_view kRMonitor = "MONITOR_ONLY_NO_PROPORTIONAL_CLAIM";
inline constexpr std::string_view kRSysfsOk = "SYSFS_TRIGGER_COMPLIANT";
inline constexpr std::string_view kRAbInconclusive = "KIB_PER_REQ_RATIO_OUTSIDE_TOL_OR_UNDEFINED";
inline constexpr std::string_view kRAbGo = "COMPACTION_REDUCES_REQ_DRIFT_RATIO_HOLDS";
inline constexpr std::string_view kRAbKill = "COMPACTION_DOES_NOT_REDUCE_REQ_DRIFT";

// ---------------------------------------------------------------------------
// Pillar 2 constants — ST06 sparse Top-K + tail-bucket QAD [M-mission]/[H].
// ---------------------------------------------------------------------------
inline constexpr int kVocab = 131072;
inline constexpr int kSeqLen = 4096;
inline constexpr int kSparseEntryBytes = 6;      // bf16 logit + fp32 gradient
inline constexpr double kTeacherFraction = 0.25;
inline constexpr double kTeacherStepMultiplier = 1.0 / (1.0 - kTeacherFraction); // 4/3
inline constexpr double kTailGoMax = 0.02;
inline constexpr double kTailCondGoMax = 0.12;
inline constexpr std::array<int, 3> kTopkKAudited = {32, 64, 128};
inline constexpr double kMaxLogitAbs = 1.0e6;
inline constexpr int kMaxVocab = 1 << 20;
inline constexpr int kMinVocab = 2;

inline constexpr std::string_view kRTailGo = "TAIL_LE_2PCT_K_ALLOWED";
inline constexpr std::string_view kRTailKLow = "K_BELOW_64_REQUIRES_TAIL_LE_2PCT";
inline constexpr std::string_view kRTailCond = "MODERATE_TAIL_K_64_TO_128_COND_GO";
inline constexpr std::string_view kRTailKHigh = "K_ABOVE_128_OUTSIDE_AUDITED_ENVELOPE";
inline constexpr std::string_view kRTailKill = "FLAT_HEAVY_TAIL_ABOVE_12PCT";
inline constexpr std::string_view kRStepOk = "WITHIN_OFFLINE_TEACHER_CEILING_4_3";
inline constexpr std::string_view kRStepKill = "EXCEEDS_OFFLINE_TEACHER_CEILING_4_3";

// ---------------------------------------------------------------------------
// Pillar 3 constants — focusing / replay / Spot Young-Daly.
// ---------------------------------------------------------------------------
inline constexpr double kSt06LedgerUsd = 18.20;
inline constexpr double kH100OdUsdPerHr = 4.29;
inline constexpr double kH100SpotUsdPerHr = 2.145;
inline constexpr double kSt06OdHours = 4.24;
inline constexpr double kSt06SpotHours = 8.48;
inline constexpr double kTCkptMaxS = 45.0;
inline constexpr double kOdReferenceMtbfS = 3.0 * 3600.0; // 3 h T_opt SSOT
inline constexpr double kSpotBreakevenMtbfS = 329.25;     // exact closed form below
inline constexpr double kHardTokenFraction = 0.20;
inline constexpr double kEasyShareFloor = 0.60;
inline constexpr double kFocusingGammaFloor = 0.5;
inline constexpr double kFocusingMCap = 1.90;
inline constexpr double kReplayDriftMaxPp = 3.0;
inline constexpr double kReplayDriftCapPp = 0.30;
inline constexpr double kReplayProseFloor = 0.20;

inline constexpr std::array<std::string_view, 3> kReplayDomains = {
    "coding", "lean_math", "tool_agentic"};
inline constexpr std::array<double, 3> kReplayV = {1.0, 0.7, 0.5};
inline constexpr std::array<double, 3> kReplayK = {3.0, 4.0, 5.0};

inline constexpr std::string_view kRFocusCap = "EXCEEDS_1_90_CAP_2_5X_KILL";
inline constexpr std::string_view kRFocusFeasible = "EXCEEDS_FEASIBLE_M_AT_GAMMA_CRIT";
inline constexpr std::string_view kRFocusRange = "GAMMA_RANGE_EMPTY_BELOW_AUDITED_FLOOR";
inline constexpr std::string_view kRFocusGo = "GAMMA_IN_RANGE_HARD_TOKEN_SNR_GAIN_COND_GO";
inline constexpr std::string_view kRReplayNoProse = "NO_REPLAY_3PP_10X_DRIFT_CAP";
inline constexpr std::string_view kRReplayDrift = "PROSE_BELOW_20PCT_DRIFT_EXCEEDS_0_3PP";
inline constexpr std::string_view kRReplayOk = "PROSE_GE_20PCT_DRIFT_WITHIN_CAP";
inline constexpr std::string_view kRReplayNotDist = "MIX_IS_NOT_A_DISTRIBUTION";
inline constexpr std::string_view kRReplayNeg = "NEGATIVE_SHARE";
inline constexpr std::string_view kRReplaySubopt = "FEASIBLE_BUT_SUBOPTIMAL_MIX";
inline constexpr std::string_view kRSpotGo = "SPOT_BEATS_OD_STRICTLY";
inline constexpr std::string_view kRSpotOd = "OD_BEATS_SPOT_BELOW_BREAKEVEN_MTBF";
inline constexpr std::string_view kRSpotCkpt = "T_CKPT_ABOVE_45_S";
inline constexpr std::string_view kRLedgerOk = "WITHIN_ST06_BUDGET_SPOT_2X_WALL";
inline constexpr std::string_view kRLedgerOver = "OVER_ST06_BUDGET";
inline constexpr std::string_view kRLedgerWall = "SPOT_WALL_MULTIPLE_NOT_2X";

// ---------------------------------------------------------------------------
// Pillar 4 constants — Wave-139 B=4 roofline + PCIe x4 wire cap.
// ---------------------------------------------------------------------------
inline constexpr double kW139BaseAggTokS = 156.02;
inline constexpr std::int64_t kW139Calls = 8416;
inline constexpr std::int64_t kW139Fallbacks = 5826;
inline constexpr double kW139TargetMin = 180.0;
inline constexpr double kW139TargetMax = 200.0;
inline constexpr double kW139KillAbove = 250.0;
inline constexpr std::array<double, 3> kW139Deltas = {0.25, 0.5, 1.0};
inline constexpr std::array<double, 3> kW139DedupShares = {0.05, 0.10, 0.20};
inline constexpr double kW138GSpeedupDefault = 8.0;
inline constexpr double kW138CSpeedup = 10.0;
inline constexpr double kW138CShareDefault = 0.01;
inline constexpr double kPcieX4GbS = 6.2;
inline constexpr double kKvSidecarTokens = 6.20e6;
inline constexpr double kKvSidecarGib = 16.0;
inline constexpr std::uint64_t kKvCompactBPerToken = 2771; // ceil(16 GiB / 6.20M tok)

inline constexpr std::string_view kRW139Go = "COMBINED_PROJECTION_IN_180_TO_250_COND_GO";
inline constexpr std::string_view kRW139Kill250 = "SUSTAINED_250_PLUS_ONLY_EXTREME_CORNER_KILL";
inline constexpr std::string_view kRW139Unsupported = "CLAIM_EXCEEDS_COMBINED_PROJECTION";
inline constexpr std::string_view kRW139Miss = "COMBINED_BELOW_180_TARGET";

// ---------------------------------------------------------------------------
// Fail-closed error hierarchy (mirrors the Python ValueError subclasses).
// ---------------------------------------------------------------------------
struct W141DError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct InvalidInputError : W141DError {
    using W141DError::W141DError;
};

namespace detail {

[[nodiscard]] inline double require_number(double value, const char* name,
                                           std::optional<double> lo = std::nullopt,
                                           bool lo_open = false,
                                           std::optional<double> hi = std::nullopt,
                                           bool hi_open = false) {
    if (!std::isfinite(value)) {
        throw InvalidInputError(std::string(name) + " must be finite (NaN and +-Inf are rejected)");
    }
    if (std::fabs(value) >= 1e308) {
        throw InvalidInputError(std::string(name) + " overflows the finite numeric envelope");
    }
    if (value != 0.0 && std::fabs(value) < 1e-300) {
        throw InvalidInputError(std::string(name) + " is below the finite numeric floor");
    }
    if (lo.has_value()) {
        if (lo_open ? !(value > *lo) : !(value >= *lo)) {
            throw InvalidInputError(std::string(name) + " out of range (low)");
        }
    }
    if (hi.has_value()) {
        if (hi_open ? !(value < *hi) : !(value <= *hi)) {
            throw InvalidInputError(std::string(name) + " out of range (high)");
        }
    }
    return value;
}

[[nodiscard]] inline double require_finite(double value, const char* name) {
    return require_number(value, name);
}

[[nodiscard]] inline double require_lo(double value, double lo, const char* name) {
    return require_number(value, name, lo, false, std::nullopt, false);
}

[[nodiscard]] inline double require_lo_hi(double value, double lo, double hi, const char* name) {
    return require_number(value, name, lo, false, hi, false);
}

[[nodiscard]] inline double require_derived_finite(double value, const char* name) {
    if (!std::isfinite(value)) {
        throw InvalidInputError(std::string(name) + " derived value is not finite");
    }
    if (value != 0.0 && std::fabs(value) < 1e-300) {
        throw InvalidInputError(std::string(name) + " derived value is below the numeric floor");
    }
    return value;
}

[[nodiscard]] inline std::int64_t require_i64(std::int64_t value, std::int64_t lo,
                                              std::int64_t hi, const char* name) {
    if (value < lo || value > hi) {
        throw InvalidInputError(std::string(name) + " out of range");
    }
    return value;
}

[[nodiscard]] inline bool is_driver_name(std::string_view name) noexcept {
    return std::find(kDriverNames.begin(), kDriverNames.end(), name) != kDriverNames.end();
}

[[nodiscard]] inline bool is_trigger_source(std::string_view source) noexcept {
    return std::find(kTriggerSources.begin(), kTriggerSources.end(), source) !=
           kTriggerSources.end();
}

// Driver name -> driver column index (evictions, requests, captures, decode_tok).
[[nodiscard]] inline std::size_t driver_column(std::string_view name) {
    if (name == "evictions") return 0;
    if (name == "requests") return 1;
    if (name == "captures") return 2;
    if (name == "decode_tok") return 3;
    throw InvalidInputError("unknown driver name");
}

} // namespace detail

// ---------------------------------------------------------------------------
// Snapshot series (Pillar 1 input).
// ---------------------------------------------------------------------------
struct Snapshot {
    double t_min = 0.0;
    double sysfs_free_mib = 0.0;
    double hip_free_mib = 0.0;
    double evictions = 0.0;
    double requests = 0.0;
    double captures = 0.0;
    double decode_tok = 0.0;
};

struct SnapshotInput {
    double t_min = 0.0;
    double sysfs_free_mib = 0.0;
    double hip_free_mib = 0.0;
    std::int64_t evictions = 0;
    std::int64_t requests = 0;
    std::int64_t captures = 0;
    std::int64_t decode_tok = 0;
};

// The pinned W139-E soak ac22eaa series as validated inputs.
[[nodiscard]] inline std::vector<SnapshotInput> soak_series() {
    std::vector<SnapshotInput> out;
    out.reserve(kSoakTMin.size());
    for (std::size_t i = 0; i < kSoakTMin.size(); ++i) {
        SnapshotInput s;
        s.t_min = kSoakTMin[i];
        s.sysfs_free_mib = kSoakSysfsFreeMib[i];
        s.hip_free_mib = kSoakHipFreeMib[i];
        s.evictions = kSoakEvictions[i];
        s.requests = kSoakRequests[i];
        s.captures = kSoakCaptures[i];
        s.decode_tok = kSoakDecodeTok[i];
        out.push_back(s);
    }
    return out;
}

namespace detail {

[[nodiscard]] inline std::vector<Snapshot> require_snapshot_series(
        const std::vector<SnapshotInput>& snapshots, const char* name, int fill_intervals) {
    const std::size_t n = snapshots.size();
    if (n < 4 || n > kMaxSnapshots) {
        throw InvalidInputError(std::string(name) + " must contain between 4 and 4096 snapshots");
    }
    const long long fill_hi = static_cast<long long>(n) - 3;
    (void)require_i64(static_cast<std::int64_t>(fill_intervals), 0, fill_hi, "fill_intervals");

    std::vector<Snapshot> pts;
    pts.reserve(n);
    bool have_prev = false;
    Snapshot prev;
    for (const SnapshotInput& snap : snapshots) {
        Snapshot p;
        p.t_min = require_lo_hi(snap.t_min, 0.0, 1.0e6, "snapshot t_min");
        p.sysfs_free_mib = require_lo_hi(snap.sysfs_free_mib, 0.0, kMaxFreeMib, "snapshot sysfs_free_mib");
        p.hip_free_mib = require_lo_hi(snap.hip_free_mib, 0.0, kMaxFreeMib, "snapshot hip_free_mib");
        p.evictions = static_cast<double>(require_i64(snap.evictions, 0, kMaxCounter, "snapshot evictions"));
        p.requests = static_cast<double>(require_i64(snap.requests, 0, kMaxCounter, "snapshot requests"));
        p.captures = static_cast<double>(require_i64(snap.captures, 0, kMaxCounter, "snapshot captures"));
        p.decode_tok = static_cast<double>(require_i64(snap.decode_tok, 0, kMaxCounter, "snapshot decode_tok"));
        if (have_prev) {
            if (!(p.t_min > prev.t_min)) {
                throw InvalidInputError(std::string(name) + " t_min must be strictly increasing");
            }
            if (p.evictions < prev.evictions || p.requests < prev.requests ||
                p.captures < prev.captures || p.decode_tok < prev.decode_tok) {
                throw InvalidInputError(std::string(name) + " cumulative counters must be non-decreasing");
            }
        }
        pts.push_back(p);
        prev = p;
        have_prev = true;
    }
    return pts;
}

[[nodiscard]] inline int require_fill(const std::vector<SnapshotInput>& snapshots, int fill_intervals) {
    const long long fill_hi = static_cast<long long>(snapshots.size()) - 3;
    return static_cast<int>(require_i64(static_cast<std::int64_t>(fill_intervals), 0, fill_hi, "fill_intervals"));
}

struct Interval {
    double t0 = 0.0;
    double t1 = 0.0;
    double dt = 0.0;
    double d_free = 0.0;
    double d_hip = 0.0;
    std::array<double, 4> deltas = {0.0, 0.0, 0.0, 0.0};
    std::array<std::optional<double>, 4> kib = {std::nullopt, std::nullopt, std::nullopt, std::nullopt};
};

// Per-interval deltas and KiB per driver unit (nullopt when the driver did not move).
[[nodiscard]] inline std::vector<Interval> intervals(const std::vector<Snapshot>& pts) {
    std::vector<Interval> out;
    if (pts.empty()) return out;
    out.reserve(pts.size() - 1);
    for (std::size_t i = 1; i < pts.size(); ++i) {
        const Snapshot& a = pts[i - 1];
        const Snapshot& b = pts[i];
        Interval iv;
        const double lost_kib = (a.sysfs_free_mib - b.sysfs_free_mib) * 1024.0;
        iv.t0 = a.t_min;
        iv.t1 = b.t_min;
        iv.dt = b.t_min - a.t_min;
        iv.d_free = b.sysfs_free_mib - a.sysfs_free_mib;
        iv.d_hip = b.hip_free_mib - a.hip_free_mib;
        iv.deltas = {b.evictions - a.evictions, b.requests - a.requests,
                     b.captures - a.captures, b.decode_tok - a.decode_tok};
        for (std::size_t d = 0; d < 4; ++d) {
            iv.kib[d] = (iv.deltas[d] > 0.0) ? std::optional<double>(lost_kib / iv.deltas[d])
                                             : std::nullopt;
        }
        out.push_back(iv);
    }
    return out;
}

[[nodiscard]] inline std::vector<std::optional<double>> ratios(
        const std::vector<std::optional<double>>& series) {
    std::vector<std::optional<double>> out;
    if (series.size() < 2) return out;
    out.reserve(series.size() - 1);
    for (std::size_t i = 1; i < series.size(); ++i) {
        const std::optional<double> a = series[i - 1];
        const std::optional<double> b = series[i];
        if (a.has_value() && b.has_value() && *a != 0.0) {
            out.push_back(*b / *a);
        } else {
            out.push_back(std::nullopt);
        }
    }
    return out;
}

[[nodiscard]] inline bool ratio_holds(const std::vector<std::optional<double>>& rs, double tol) {
    bool any = false;
    for (const std::optional<double>& r : rs) {
        if (!r.has_value()) continue;
        any = true;
        if (!(std::fabs(*r - 1.0) <= tol + 1e-12)) return false;
    }
    return any;
}

struct Ols {
    double a = 0.0;  // intercept
    double b = 0.0;  // slope
    double r2 = 0.0;
};

// Ordinary least squares y = a + b*x -> (a, b, R^2).
[[nodiscard]] inline Ols ols(const std::vector<double>& xs, const std::vector<double>& ys) {
    Ols out;
    const std::size_t n = xs.size();
    if (n == 0 || ys.size() != n) {
        throw InvalidInputError("ols requires equally sized non-empty series");
    }
    const double fn = static_cast<double>(n);
    const double mx = std::accumulate(xs.begin(), xs.end(), 0.0) / fn;
    const double my = std::accumulate(ys.begin(), ys.end(), 0.0) / fn;
    double sxx = 0.0;
    double sxy = 0.0;
    double sst = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double dx = xs[i] - mx;
        const double dy = ys[i] - my;
        sxx += dx * dx;
        sxy += dx * dy;
        sst += dy * dy;
    }
    if (sxx <= 0.0 || sst <= 0.0) {
        out.a = my;
        out.b = 0.0;
        out.r2 = 0.0;
        return out;
    }
    out.b = sxy / sxx;
    out.a = my - out.b * mx;
    double sse = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double resid = ys[i] - (out.a + out.b * xs[i]);
        sse += resid * resid;
    }
    out.r2 = 1.0 - sse / sst;
    return out;
}

[[nodiscard]] inline double pearson(const std::vector<double>& x, const std::vector<double>& y) {
    const std::size_t n = x.size();
    if (n == 0 || y.size() != n) {
        throw InvalidInputError("pearson requires equally sized non-empty series");
    }
    const double fn = static_cast<double>(n);
    const double mx = std::accumulate(x.begin(), x.end(), 0.0) / fn;
    const double my = std::accumulate(y.begin(), y.end(), 0.0) / fn;
    double sxy = 0.0;
    double sxx = 0.0;
    double syy = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double dx = x[i] - mx;
        const double dy = y[i] - my;
        sxy += dx * dy;
        sxx += dx * dx;
        syy += dy * dy;
    }
    if (sxx <= 0.0 || syy <= 0.0) return 0.0;
    return sxy / std::sqrt(sxx * syy);
}

} // namespace detail

// ---------------------------------------------------------------------------
// Pillar 1a — time-to-zero-SYSFS headroom projection.
// ---------------------------------------------------------------------------
struct HeadroomProjection {
    double t_last_min = 0.0;
    double free_last_mib = 0.0;
    double ols_rate_mib_per_min = 0.0;
    double ols_r2 = 0.0;
    std::optional<double> last_interval_rate_mib_per_min;
    std::optional<double> linear_cliff_t_min;
    std::optional<double> last_interval_cliff_t_min;
    std::optional<double> linear_headroom_min;
    std::optional<double> last_interval_headroom_min;
    std::optional<double> min_headroom_min;
};

namespace detail {

struct HeadroomTerms {
    double t_last = 0.0;
    double f_last = 0.0;
    double rate_ols = 0.0;
    double r2 = 0.0;
    std::optional<double> rate_last;
    std::optional<double> linear_cliff;
    std::optional<double> last_cliff;
    std::optional<double> lin_hr;
    std::optional<double> last_hr;
    std::optional<double> min_hr;
};

[[nodiscard]] inline HeadroomTerms headroom_terms(const std::vector<Snapshot>& pts, int fill) {
    HeadroomTerms out;
    std::vector<double> ts;
    std::vector<double> fs;
    for (std::size_t i = static_cast<std::size_t>(fill); i < pts.size(); ++i) {
        ts.push_back(pts[i].t_min);
        fs.push_back(pts[i].sysfs_free_mib);
    }
    const Ols fit = ols(ts, fs);
    const Snapshot& last = pts.back();
    const Snapshot& prev = pts[pts.size() - 2];
    out.t_last = last.t_min;
    out.f_last = last.sysfs_free_mib;
    const double dt_last = last.t_min - prev.t_min;
    out.rate_last = (dt_last > 0.0)
                        ? std::optional<double>((prev.sysfs_free_mib - last.sysfs_free_mib) / dt_last)
                        : std::nullopt;
    out.rate_ols = -fit.b;
    out.r2 = fit.r2;
    if (out.rate_ols > 0.0) {
        out.linear_cliff = out.t_last + out.f_last / out.rate_ols;
    }
    if (out.rate_last.has_value() && *out.rate_last > 0.0) {
        out.last_cliff = out.t_last + out.f_last / *out.rate_last;
    }
    if (out.linear_cliff.has_value()) out.lin_hr = *out.linear_cliff - out.t_last;
    if (out.last_cliff.has_value()) out.last_hr = *out.last_cliff - out.t_last;
    std::optional<double> best;
    if (out.lin_hr.has_value()) best = out.lin_hr;
    if (out.last_hr.has_value() && (!best.has_value() || *out.last_hr < *best)) best = out.last_hr;
    out.min_hr = best;
    return out;
}

[[nodiscard]] inline HeadroomProjection headroom_dict(const HeadroomTerms& terms) {
    HeadroomProjection out;
    out.t_last_min = terms.t_last;
    out.free_last_mib = terms.f_last;
    out.ols_rate_mib_per_min = terms.rate_ols;
    out.ols_r2 = terms.r2;
    out.last_interval_rate_mib_per_min = terms.rate_last;
    out.linear_cliff_t_min = terms.linear_cliff;
    out.last_interval_cliff_t_min = terms.last_cliff;
    out.linear_headroom_min = terms.lin_hr;
    out.last_interval_headroom_min = terms.last_hr;
    out.min_headroom_min = terms.min_hr;
    return out;
}

} // namespace detail

// Time-to-zero-SYSFS projection (linear + last-interval rates).
[[nodiscard]] inline HeadroomProjection project_sysfs_headroom(
        const std::vector<SnapshotInput>& snapshots, int fill_intervals = 1) {
    const std::vector<Snapshot> pts = detail::require_snapshot_series(snapshots, "snapshots", fill_intervals);
    const int fill = detail::require_fill(snapshots, fill_intervals);
    return detail::headroom_dict(detail::headroom_terms(pts, fill));
}

// ---------------------------------------------------------------------------
// Pillar 1b — interval-proportionality forensics.
// ---------------------------------------------------------------------------
struct SysfsDriftForensics {
    std::int64_t n_snapshots = 0;
    std::int64_t fill_intervals = 0;
    std::vector<double> t_min;
    std::vector<double> sysfs_free_mib;
    std::vector<double> hip_free_mib;
    std::vector<double> blind_spot_mib;
    std::vector<double> effective_free_mib;
    std::vector<double> interval_dt_min;
    std::vector<double> lost_mib;
    std::vector<std::optional<double>> kib_per_eviction;
    std::vector<std::optional<double>> kib_per_request;
    std::vector<std::optional<double>> kib_per_capture;
    std::vector<std::optional<double>> kib_per_decode_tok;
    std::vector<std::optional<double>> soak_kib_per_request;
    std::vector<std::optional<double>> soak_ratio_requests;
    std::vector<std::optional<double>> soak_ratio_evictions;
    std::vector<std::optional<double>> soak_ratio_captures;
    bool requests_ratio_within_tol = false;
    double ratio_tol = 0.0;
    HeadroomProjection headroom;
    std::vector<std::pair<std::string, double>> driver_r2;
    std::string best_driver;
    double min_pairwise_collinearity = 0.0;
    double last_blind_spot_mib = 0.0;
    std::int64_t last_hip_pages = 0;
    double kfd_page_mib = 0.0;
};

// Interval-proportionality forensics + headroom over a soak snapshot series.
[[nodiscard]] inline SysfsDriftForensics analyze_sysfs_drift(
        const std::vector<SnapshotInput>& snapshots, int fill_intervals = 1) {
    const double ratio_tol = kKibPerReqRatioTol;
    const double kfd_page_mib = kKfdPageMib;
    const std::vector<Snapshot> pts = detail::require_snapshot_series(snapshots, "snapshots", fill_intervals);
    const int fill = detail::require_fill(snapshots, fill_intervals);
    const std::vector<detail::Interval> ivs = detail::intervals(pts);

    SysfsDriftForensics out;
    out.n_snapshots = static_cast<std::int64_t>(pts.size());
    out.fill_intervals = fill;
    for (const Snapshot& p : pts) {
        out.t_min.push_back(p.t_min);
        out.sysfs_free_mib.push_back(p.sysfs_free_mib);
        out.hip_free_mib.push_back(p.hip_free_mib);
        out.blind_spot_mib.push_back(p.hip_free_mib - p.sysfs_free_mib);
        out.effective_free_mib.push_back(std::min(p.hip_free_mib, p.sysfs_free_mib));
    }
    for (const detail::Interval& iv : ivs) {
        out.interval_dt_min.push_back(iv.dt);
        out.lost_mib.push_back(-iv.d_free);
        out.kib_per_eviction.push_back(iv.kib[0]);
        out.kib_per_request.push_back(iv.kib[1]);
        out.kib_per_capture.push_back(iv.kib[2]);
        out.kib_per_decode_tok.push_back(iv.kib[3]);
    }
    std::vector<std::optional<double>> soak_ev;
    std::vector<std::optional<double>> soak_cp;
    for (std::size_t i = static_cast<std::size_t>(fill); i < ivs.size(); ++i) {
        out.soak_kib_per_request.push_back(ivs[i].kib[1]);
        soak_ev.push_back(ivs[i].kib[0]);
        soak_cp.push_back(ivs[i].kib[2]);
    }
    out.soak_ratio_requests = detail::ratios(out.soak_kib_per_request);
    out.soak_ratio_evictions = detail::ratios(soak_ev);
    out.soak_ratio_captures = detail::ratios(soak_cp);

    const std::vector<Snapshot> post(pts.begin() + fill, pts.end());
    std::vector<double> used;
    used.reserve(post.size());
    for (const Snapshot& p : post) used.push_back(post.front().sysfs_free_mib - p.sysfs_free_mib);

    for (std::string_view name : kDriverNames) {
        const std::size_t col = detail::driver_column(name);
        std::vector<double> xs;
        xs.reserve(post.size());
        for (const Snapshot& p : post) {
            const double cols[4] = {p.evictions, p.requests, p.captures, p.decode_tok};
            xs.push_back(cols[col]);
        }
        out.driver_r2.emplace_back(std::string(name), detail::ols(xs, used).r2);
    }
    // Deterministic argmax over (r2, driver declaration order).
    std::size_t best = 0;
    for (std::size_t i = 1; i < out.driver_r2.size(); ++i) {
        if (out.driver_r2[i].second > out.driver_r2[best].second) best = i;
    }
    out.best_driver = out.driver_r2[best].first;

    double min_coll = 0.0;
    bool have_coll = false;
    for (std::size_t a = 0; a + 1 < kDriverNames.size(); ++a) {
        for (std::size_t b = a + 1; b < kDriverNames.size(); ++b) {
            const std::size_t ca = detail::driver_column(kDriverNames[a]);
            const std::size_t cb = detail::driver_column(kDriverNames[b]);
            std::vector<double> xa;
            std::vector<double> xb;
            xa.reserve(pts.size());
            xb.reserve(pts.size());
            for (const Snapshot& p : pts) {
                const double cols[4] = {p.evictions, p.requests, p.captures, p.decode_tok};
                xa.push_back(cols[ca]);
                xb.push_back(cols[cb]);
            }
            const double r = detail::pearson(xa, xb);
            if (!have_coll || r < min_coll) min_coll = r;
            have_coll = true;
        }
    }
    out.min_pairwise_collinearity = have_coll ? min_coll : 0.0;
    out.headroom = detail::headroom_dict(detail::headroom_terms(pts, fill));
    out.requests_ratio_within_tol = detail::ratio_holds(out.soak_ratio_requests, ratio_tol);
    out.ratio_tol = ratio_tol;
    out.last_blind_spot_mib = out.blind_spot_mib.back();
    out.last_hip_pages =
        (kfd_page_mib > 0.0) ? static_cast<std::int64_t>(out.hip_free_mib.back() / kfd_page_mib) : 0;
    out.kfd_page_mib = kfd_page_mib;
    return out;
}

// ---------------------------------------------------------------------------
// Pillar 1c — fail-closed SYSFS trigger decision.
// ---------------------------------------------------------------------------
struct SysfsTriggerDecision {
    double sysfs_free_mib = 0.0;
    double hip_free_mib = 0.0;
    double effective_free_mib = 0.0;
    double blind_spot_mib = 0.0;
    double alert_mib = 0.0;
    double min_margin_mib = 0.0;
    double cooldown_min = 0.0;
    bool cooldown_elapsed = false;
    bool zero_idle_window_open = false;
    bool alert = false;
    bool pool_reset = false;
    bool hip_would_miss = false;
    bool blind_spot_exceeds_margin = false;
    std::string decision;
};

// effective_free = min(hip, sysfs); a pool reset fires only when
// sysfs_free <= alert_mib AND the cooldown elapsed AND a Zero-Idle window is open.
[[nodiscard]] inline SysfsTriggerDecision evaluate_sysfs_trigger(
        double sysfs_free_mib, double hip_free_mib, std::optional<double> last_reset_t_min,
        double now_t_min, double cooldown_min, bool zero_idle_window_open) {
    const double sfree = detail::require_lo_hi(sysfs_free_mib, 0.0, kMaxFreeMib, "sysfs_free_mib");
    const double hfree = detail::require_lo_hi(hip_free_mib, 0.0, kMaxFreeMib, "hip_free_mib");
    const double now = detail::require_lo_hi(now_t_min, 0.0, 1.0e6, "now_t_min");
    const double cool = detail::require_lo_hi(cooldown_min, 0.0, 1.0e4, "cooldown_min");
    std::optional<double> elapsed;
    if (last_reset_t_min.has_value()) {
        const double last =
            detail::require_number(*last_reset_t_min, "last_reset_t_min", 0.0, false, now, false);
        elapsed = now - last;
    }
    const bool cool_elapsed = !elapsed.has_value() || (*elapsed + 1e-12 >= cool);
    const bool alert = sfree <= kSysfsAlertMib;
    const bool reset = alert && cool_elapsed && zero_idle_window_open;

    std::string word;
    if (!alert) {
        word = std::string(kDecisionOk);
    } else if (reset) {
        word = std::string(kDecisionPoolReset);
    } else if (!cool_elapsed) {
        word = std::string(kDecisionAlertCooldown);
    } else {
        word = std::string(kDecisionAlertWaitWindow);
    }

    SysfsTriggerDecision out;
    out.sysfs_free_mib = sfree;
    out.hip_free_mib = hfree;
    out.effective_free_mib = std::min(hfree, sfree);
    out.blind_spot_mib = hfree - sfree;
    out.alert_mib = kSysfsAlertMib;
    out.min_margin_mib = kBlindSpotMinMarginMib;
    out.cooldown_min = cool;
    out.cooldown_elapsed = cool_elapsed;
    out.zero_idle_window_open = zero_idle_window_open;
    out.alert = alert;
    out.pool_reset = reset;
    out.hip_would_miss = alert && !(hfree <= kSysfsAlertMib);
    out.blind_spot_exceeds_margin = (hfree - sfree) >= kBlindSpotMinMarginMib;
    out.decision = word;
    return out;
}

// ---------------------------------------------------------------------------
// Pillar 1d — KILL / COND_GO / GO ruling on a proposed KFD-drift fix policy.
// ---------------------------------------------------------------------------
// All nine policy keys are REQUIRED (mirrors the Python dict contract): an unset
// optional is a hard InvalidInputError, never a silent default, so an omitted
// alert_mib/blind-spot margin cannot slip a policy past a KILL gate.
struct DriftFixPolicyInput {
    std::optional<std::string> driver;         // kDriverNames
    bool proportional_driver = false;
    std::optional<std::string> trigger_source; // kTriggerSources
    bool claims_b4_hard_mask_fixes_memory = false;
    bool pool_reset_enabled = false;
    std::optional<double> cooldown_min;
    bool honors_zero_idle = false;
    std::optional<double> blind_spot_margin_mib;
    std::optional<double> alert_mib;
};

struct DriftFixPolicyResult {
    std::string verdict;
    std::string reason;
    std::string driver;
    bool proportional_driver = false;
    std::string trigger_source;
    bool claims_b4_hard_mask_fixes_memory = false;
    bool pool_reset_enabled = false;
    double cooldown_min = 0.0;
    bool honors_zero_idle = false;
    double blind_spot_margin_mib = 0.0;
    double alert_mib = 0.0;
    double min_cooldown_min = 0.0;
    double min_margin_mib = 0.0;
    double max_alert_mib = 0.0;
};

namespace detail {

[[nodiscard]] inline std::pair<std::string, std::string> policy_verdict(
        std::string_view driver, bool proportional, std::string_view trigger_source, bool b4_mask,
        bool reset_enabled, double cooldown, bool zero_idle, double margin, double alert,
        double min_cooldown, double min_margin, double max_alert) {
    if (b4_mask) return {std::string(kKill), std::string(kRB4Mask)};
    if (trigger_source == "hip_mem_get_info") return {std::string(kKill), std::string(kRHipBlind)};
    if (driver == "evictions" && proportional) return {std::string(kKill), std::string(kREvictions)};
    if (driver == "captures" && proportional) return {std::string(kKill), std::string(kRCaptures)};
    if (reset_enabled) {
        if (!zero_idle) return {std::string(kKill), std::string(kRZeroIdle)};
        if (cooldown + 1e-12 < min_cooldown) return {std::string(kKill), std::string(kRCooldown)};
        if (margin + 1e-12 < min_margin) return {std::string(kKill), std::string(kRMargin)};
        if (alert > max_alert + 1e-12) return {std::string(kKill), std::string(kRAlertAbove)};
    }
    if (proportional) {
        if (driver == "requests") return {std::string(kCondGo), std::string(kRRequests)};
        if (driver == "decode_tok") return {std::string(kCondGo), std::string(kRDecode)};
    }
    if (reset_enabled) return {std::string(kCondGo), std::string(kRSysfsOk)};
    return {std::string(kGo), std::string(kRMonitor)};
}

} // namespace detail

// KILL / COND_GO / GO ruling on a proposed KFD-drift fix policy.
[[nodiscard]] inline DriftFixPolicyResult evaluate_drift_fix_policy(const DriftFixPolicyInput& policy) {
    if (!policy.driver.has_value() || !policy.trigger_source.has_value() ||
        !policy.cooldown_min.has_value() || !policy.blind_spot_margin_mib.has_value() ||
        !policy.alert_mib.has_value()) {
        throw InvalidInputError("policy is missing a required key");
    }
    if (!detail::is_driver_name(*policy.driver)) {
        throw InvalidInputError("policy driver must be one of the closed vocabulary");
    }
    if (!detail::is_trigger_source(*policy.trigger_source)) {
        throw InvalidInputError("policy trigger_source must be one of the closed vocabulary");
    }
    const double cooldown = detail::require_lo_hi(*policy.cooldown_min, 0.0, 1.0e4, "policy cooldown_min");
    const double margin = detail::require_lo_hi(*policy.blind_spot_margin_mib, 0.0, kMaxFreeMib,
                                                "policy blind_spot_margin_mib");
    const double alert = detail::require_lo_hi(*policy.alert_mib, 0.0, kMaxFreeMib, "policy alert_mib");

    const std::pair<std::string, std::string> vr = detail::policy_verdict(
        *policy.driver, policy.proportional_driver, *policy.trigger_source,
        policy.claims_b4_hard_mask_fixes_memory, policy.pool_reset_enabled, cooldown,
        policy.honors_zero_idle, margin, alert, kPoolResetMinCooldownMin, kBlindSpotMinMarginMib,
        kSysfsAlertMib);

    DriftFixPolicyResult out;
    out.verdict = vr.first;
    out.reason = vr.second;
    out.driver = *policy.driver;
    out.proportional_driver = policy.proportional_driver;
    out.trigger_source = *policy.trigger_source;
    out.claims_b4_hard_mask_fixes_memory = policy.claims_b4_hard_mask_fixes_memory;
    out.pool_reset_enabled = policy.pool_reset_enabled;
    out.cooldown_min = cooldown;
    out.honors_zero_idle = policy.honors_zero_idle;
    out.blind_spot_margin_mib = margin;
    out.alert_mib = alert;
    out.min_cooldown_min = kPoolResetMinCooldownMin;
    out.min_margin_mib = kBlindSpotMinMarginMib;
    out.max_alert_mib = kSysfsAlertMib;
    return out;
}

// ---------------------------------------------------------------------------
// Pillar 1e — prefix-checkpoint compaction A/B acceptance.
// ---------------------------------------------------------------------------
struct CompactionAbResult {
    std::optional<double> baseline_last_kib_per_request;
    std::optional<double> candidate_last_kib_per_request;
    std::optional<double> reduction_fraction;
    std::vector<std::optional<double>> baseline_ratios;
    std::vector<std::optional<double>> candidate_ratios;
    bool baseline_ratio_holds = false;
    bool candidate_ratio_holds = false;
    double ratio_tol = 0.0;
    bool ab_accepted = false;
    std::string verdict;
    std::string reason;
};

namespace detail {

struct CompactionVerdict {
    bool accepted = false;
    std::string verdict;
    std::string reason;
    std::optional<double> reduction;
};

[[nodiscard]] inline CompactionVerdict compaction_verdict(
        const std::optional<double>& base_last, const std::optional<double>& cand_last,
        bool cand_holds) {
    CompactionVerdict out;
    if (!cand_holds || !cand_last.has_value() || !base_last.has_value() || *base_last <= 0.0) {
        out.accepted = false;
        out.verdict = std::string(kInconclusive);
        out.reason = std::string(kRAbInconclusive);
        out.reduction = std::nullopt;
        return out;
    }
    const double reduction = 1.0 - *cand_last / *base_last;
    out.reduction = reduction;
    if (reduction > 0.0) {
        out.accepted = true;
        out.verdict = std::string(kCondGo);
        out.reason = std::string(kRAbGo);
    } else {
        out.accepted = false;
        out.verdict = std::string(kKill);
        out.reason = std::string(kRAbKill);
    }
    return out;
}

} // namespace detail

// Prefix-checkpoint compaction A/B acceptance (candidate soak KiB/req ratio within
// +/- ratio_tol AND candidate last soak KiB/req below the baseline arm).
[[nodiscard]] inline CompactionAbResult verify_compaction_ab(
        const std::vector<SnapshotInput>& baseline_snapshots,
        const std::vector<SnapshotInput>& candidate_snapshots, int fill_intervals = 1) {
    const double ratio_tol = kKibPerReqRatioTol;
    const std::vector<Snapshot> base_pts =
        detail::require_snapshot_series(baseline_snapshots, "baseline_snapshots", fill_intervals);
    const std::vector<Snapshot> cand_pts =
        detail::require_snapshot_series(candidate_snapshots, "candidate_snapshots", fill_intervals);
    const int fill = detail::require_fill(baseline_snapshots, fill_intervals);
    if (fill != detail::require_fill(candidate_snapshots, fill_intervals)) {
        throw InvalidInputError("both arms must share the same fill_intervals");
    }

    const auto arm = [fill](const std::vector<Snapshot>& pts) {
        const std::vector<detail::Interval> ivs = detail::intervals(pts);
        std::vector<std::optional<double>> series;
        for (std::size_t i = static_cast<std::size_t>(fill); i < ivs.size(); ++i) {
            series.push_back(ivs[i].kib[1]);
        }
        std::optional<double> last;
        if (!series.empty()) last = series.back();
        return std::make_pair(last, detail::ratios(series));
    };

    const std::pair<std::optional<double>, std::vector<std::optional<double>>> base = arm(base_pts);
    const std::pair<std::optional<double>, std::vector<std::optional<double>>> cand = arm(cand_pts);
    const bool cand_holds = detail::ratio_holds(cand.second, ratio_tol);
    const detail::CompactionVerdict v = detail::compaction_verdict(base.first, cand.first, cand_holds);

    CompactionAbResult out;
    out.baseline_last_kib_per_request = base.first;
    out.candidate_last_kib_per_request = cand.first;
    out.reduction_fraction = v.reduction;
    out.baseline_ratios = base.second;
    out.candidate_ratios = cand.second;
    out.baseline_ratio_holds = detail::ratio_holds(base.second, ratio_tol);
    out.candidate_ratio_holds = cand_holds;
    out.ratio_tol = ratio_tol;
    out.ab_accepted = v.accepted;
    out.verdict = v.verdict;
    out.reason = v.reason;
    return out;
}

// ---------------------------------------------------------------------------
// Pillar 3 constant that needs libm: REPLAY_LAMBDA = ln(3.0/0.30)/0.20.
// std::log is not constexpr in C++20, so this is load-time initialized.
// ---------------------------------------------------------------------------
inline const double kReplayLambda = std::log(kReplayDriftMaxPp / kReplayDriftCapPp) / kReplayProseFloor;

// ---------------------------------------------------------------------------
// Pillar 2 — ST06 exact tail-bucket sparse Top-K QAD.
//
// Teacher full bf16 logits + fp32 grad = 3.000 GiB/seq at L=4096, V=131,072.
// Top-K + ONE tail bucket costs (K+1)*6 B/token. On the top-K the bucketed loss
// gradient is EXACTLY the full-vocabulary KL gradient q_i - p_i; on the tail it
// is q_j*(1-rho) with rho = (1-M)/(1-M_q) (zero-sum residual). Without the
// bucket the top-K gradient is biased by -(1-M)*q_j; the L1 tail bias is bounded
// by exactly 2*(1-M_K).
// ---------------------------------------------------------------------------
struct SparseKLResult {
    std::int64_t K = 0;
    std::int64_t V = 0;
    std::vector<std::int64_t> topk;
    double M = 0.0;
    double M_q = 0.0;
    double rho = 0.0;
    double tail_mass = 0.0;
    double loss = 0.0;
    double full_kl = 0.0;
    double tail_l1_bias = 0.0;
    double tail_l1_bias_bound = 0.0;
    double truncated_top_bias_max = 0.0;
    std::vector<double> grad;
};

namespace detail {

[[nodiscard]] inline std::vector<double> require_number_list(
        const std::vector<double>& values, const char* name, double max_abs, std::size_t min_len,
        std::size_t max_len) {
    const std::size_t n = values.size();
    if (n < min_len || n > max_len) {
        throw InvalidInputError(std::string(name) + " must contain between the min and max values");
    }
    std::vector<double> out;
    out.reserve(n);
    for (double v : values) {
        const double checked = require_finite(v, "logits element");
        if (std::fabs(checked) > max_abs) {
            throw InvalidInputError(std::string(name) + " element exceeds the magnitude cap");
        }
        out.push_back(checked);
    }
    return out;
}

[[nodiscard]] inline std::vector<double> softmax_impl(const std::vector<double>& logits, double max_abs) {
    const std::vector<double> xs =
        require_number_list(logits, "logits", max_abs, 1, static_cast<std::size_t>(kMaxVocab));
    const double m = *std::max_element(xs.begin(), xs.end());
    std::vector<double> out;
    out.reserve(xs.size());
    double s = 0.0;
    for (double x : xs) {
        const double e = std::exp(x - m);
        out.push_back(e);
        s += e;
    }
    for (double& e : out) e = e / s;
    return out;
}

// Descending-probability order with the ascending index as deterministic tiebreak.
[[nodiscard]] inline std::vector<std::int64_t> topk_order(const std::vector<double>& p) {
    std::vector<std::int64_t> order(p.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&p](std::int64_t a, std::int64_t b) {
        const double pa = p[static_cast<std::size_t>(a)];
        const double pb = p[static_cast<std::size_t>(b)];
        if (pa != pb) return pa > pb;
        return a < b;
    });
    return order;
}

} // namespace detail

// Numerically stable softmax over exact finite plain logits.
[[nodiscard]] inline std::vector<double> softmax(const std::vector<double>& logits) {
    return detail::softmax_impl(logits, kMaxLogitAbs);
}

// Exact sparse Top-K + 1 tail-bucket KL loss and full-vocabulary gradient.
[[nodiscard]] inline SparseKLResult sparse_topk_kl(const std::vector<double>& teacher_logits,
                                                   const std::vector<double>& student_logits,
                                                   std::int64_t K) {
    const std::vector<double> p = detail::softmax_impl(teacher_logits, kMaxLogitAbs);
    const std::vector<double> q = detail::softmax_impl(student_logits, kMaxLogitAbs);
    const std::int64_t V = static_cast<std::int64_t>(p.size());
    if (static_cast<std::int64_t>(q.size()) != V) {
        throw InvalidInputError("teacher and student vocabularies must have the same size");
    }
    const std::int64_t k = detail::require_i64(K, 1, V - 1, "K");

    const std::vector<std::int64_t> order = detail::topk_order(p);
    std::vector<std::int64_t> topk(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k));
    std::sort(topk.begin(), topk.end());

    std::vector<char> in_top(static_cast<std::size_t>(V), 0);
    double M = 0.0;
    double Mq = 0.0;
    for (std::int64_t i : topk) {
        M += p[static_cast<std::size_t>(i)];
        Mq += q[static_cast<std::size_t>(i)];
        in_top[static_cast<std::size_t>(i)] = 1;
    }
    const double tail_p = 1.0 - M;
    const double tail_q = 1.0 - Mq;
    if (tail_p > 0.0 && tail_q <= 0.0) {
        throw InvalidInputError("student assigns zero mass to the teacher tail; KL is infinite");
    }
    const double rho = (tail_q > 0.0) ? (tail_p / tail_q) : 0.0;

    double loss = 0.0;
    for (std::int64_t i : topk) {
        const double pi = p[static_cast<std::size_t>(i)];
        const double qi = q[static_cast<std::size_t>(i)];
        if (pi > 0.0) {
            if (qi <= 0.0) {
                throw InvalidInputError(
                    "student assigns zero mass to a teacher top-K class; KL is infinite");
            }
            loss += pi * std::log(pi / qi);
        }
    }
    if (tail_p > 0.0) {
        loss += tail_p * std::log(tail_p / tail_q);
    }

    double full = 0.0;
    for (std::int64_t j = 0; j < V; ++j) {
        const double pj = p[static_cast<std::size_t>(j)];
        const double qj = q[static_cast<std::size_t>(j)];
        if (pj > 0.0) {
            if (qj <= 0.0) {
                throw InvalidInputError("student assigns zero mass to a teacher class; KL is infinite");
            }
            full += pj * std::log(pj / qj);
        }
    }

    std::vector<double> grad(static_cast<std::size_t>(V));
    for (std::int64_t j = 0; j < V; ++j) {
        grad[static_cast<std::size_t>(j)] = q[static_cast<std::size_t>(j)] * (1.0 - rho);
    }
    for (std::int64_t i : topk) {
        grad[static_cast<std::size_t>(i)] =
            q[static_cast<std::size_t>(i)] - p[static_cast<std::size_t>(i)];
    }

    double tail_l1 = 0.0;
    for (std::int64_t j = 0; j < V; ++j) {
        if (in_top[static_cast<std::size_t>(j)] != 0) continue;
        tail_l1 += std::fabs(p[static_cast<std::size_t>(j)] - rho * q[static_cast<std::size_t>(j)]);
    }
    double trunc_bias = 0.0;
    bool first = true;
    for (std::int64_t i : topk) {
        const double candidate = (1.0 - M) * q[static_cast<std::size_t>(i)];
        if (first || candidate > trunc_bias) trunc_bias = candidate;
        first = false;
    }

    SparseKLResult out;
    out.K = k;
    out.V = V;
    out.topk = topk;
    out.M = M;
    out.M_q = Mq;
    out.rho = rho;
    out.tail_mass = tail_p;
    out.loss = detail::require_derived_finite(loss, "loss");
    out.full_kl = detail::require_derived_finite(full, "full_kl");
    out.tail_l1_bias = tail_l1;
    out.tail_l1_bias_bound = 2.0 * tail_p;
    out.truncated_top_bias_max = trunc_bias;
    out.grad = std::move(grad);
    return out;
}

// ---------------------------------------------------------------------------
// Pillar 2b — K selection gate on the measured teacher tail mass.
// ---------------------------------------------------------------------------
struct TopkGateResult {
    std::int64_t K = 0;
    double tail_mass = 0.0;
    double l1_bias_bound = 0.0;
    double go_max = 0.0;
    double cond_go_max = 0.0;
    std::string verdict;
    std::string reason;
};

namespace detail {

[[nodiscard]] inline std::pair<std::string, std::string> tail_gate_verdict(
        std::int64_t K, double tail, double go_max, double cond_go_max) {
    if (tail <= go_max + 1e-12) return {std::string(kGo), std::string(kRTailGo)};
    if (tail > cond_go_max + 1e-12) return {std::string(kKill), std::string(kRTailKill)};
    if (K < 64) return {std::string(kKill), std::string(kRTailKLow)};
    if (K > 128) return {std::string(kKill), std::string(kRTailKHigh)};
    return {std::string(kCondGo), std::string(kRTailCond)};
}

} // namespace detail

// K selection gate on the measured teacher tail mass 1-M_K.
[[nodiscard]] inline TopkGateResult tail_mass_gate(std::int64_t K, double tail_mass) {
    const std::int64_t k = detail::require_i64(K, 1, kMaxVocab - 1, "K");
    const double t = detail::require_lo_hi(tail_mass, 0.0, 1.0, "tail_mass");
    const std::pair<std::string, std::string> vr =
        detail::tail_gate_verdict(k, t, kTailGoMax, kTailCondGoMax);
    TopkGateResult out;
    out.K = k;
    out.tail_mass = t;
    out.l1_bias_bound = 2.0 * t;
    out.go_max = kTailGoMax;
    out.cond_go_max = kTailCondGoMax;
    out.verdict = vr.first;
    out.reason = vr.second;
    return out;
}

namespace detail {

[[nodiscard]] inline std::pair<std::int64_t, std::int64_t> require_vocab(std::int64_t K,
                                                                        std::int64_t vocab) {
    const std::int64_t v = require_i64(vocab, kMinVocab, kMaxVocab, "vocab");
    const std::int64_t k = require_i64(K, 1, v - 1, "K");
    return {k, v};
}

// CPython-compatible MT19937 (random.Random seeded with an int = init_by_array
// over 32-bit little-endian words), plus random() (genrand_res53) and gauss().
class PyRandom {
public:
    static constexpr int kN = 624;
    static constexpr int kM = 397;
    static constexpr std::uint32_t kMatrixA = 0x9908b0dfUL;
    static constexpr std::uint32_t kUpperMask = 0x80000000UL;
    static constexpr std::uint32_t kLowerMask = 0x7fffffffUL;

    explicit PyRandom(std::uint32_t seed) { seed_from_u32(seed); }

    [[nodiscard]] double random() {
        const std::uint32_t a = genrand_uint32() >> 5;
        const std::uint32_t b = genrand_uint32() >> 6;
        return (static_cast<double>(a) * 67108864.0 + static_cast<double>(b)) *
               (1.0 / 9007199254740992.0);
    }

    // CPython random.gauss: Box-Muller with the sine half cached in gauss_next.
    [[nodiscard]] double gauss(double mu, double sigma) {
        if (!have_next_) {
            const double x2pi = random() * 6.283185307179586;
            const double g2rad = std::sqrt(-2.0 * std::log(1.0 - random()));
            const double z = std::cos(x2pi) * g2rad;
            next_ = std::sin(x2pi) * g2rad;
            have_next_ = true;
            return mu + z * sigma;
        }
        have_next_ = false;
        const double z = next_;
        return mu + z * sigma;
    }

private:
    std::uint32_t mt_[kN] = {};
    int mti_ = kN + 1;
    bool have_next_ = false;
    double next_ = 0.0;

    void init_genrand(std::uint32_t s) {
        mt_[0] = s;
        for (int i = 1; i < kN; ++i) {
            const std::uint32_t prev = mt_[i - 1];
            mt_[i] = 1812433253UL * (prev ^ (prev >> 30)) + static_cast<std::uint32_t>(i);
        }
        mti_ = kN;
    }

    void init_by_array(const std::uint32_t* init_key, int key_length) {
        init_genrand(19650218UL);
        int i = 1;
        int j = 0;
        int k = (kN > key_length) ? kN : key_length;
        for (; k > 0; --k) {
            const std::uint32_t prev = mt_[i - 1];
            mt_[i] = ((mt_[i] ^ ((prev ^ (prev >> 30)) * 1664525UL)) + init_key[j] +
                      static_cast<std::uint32_t>(j));
            ++i;
            ++j;
            if (i >= kN) {
                mt_[0] = mt_[kN - 1];
                i = 1;
            }
            if (j >= key_length) j = 0;
        }
        for (k = kN - 1; k > 0; --k) {
            const std::uint32_t prev = mt_[i - 1];
            mt_[i] = (mt_[i] ^ ((prev ^ (prev >> 30)) * 1566083941UL)) - static_cast<std::uint32_t>(i);
            ++i;
            if (i >= kN) {
                mt_[0] = mt_[kN - 1];
                i = 1;
            }
        }
        mt_[0] = 0x80000000UL;
    }

    void seed_from_u32(std::uint32_t seed) {
        const std::uint32_t key[1] = {seed};
        init_by_array(key, 1);
    }

    [[nodiscard]] std::uint32_t genrand_uint32() {
        static const std::uint32_t mag01[2] = {0x0UL, kMatrixA};
        std::uint32_t y = 0;
        if (mti_ >= kN) {
            int kk = 0;
            for (kk = 0; kk < kN - kM; ++kk) {
                y = (mt_[kk] & kUpperMask) | (mt_[kk + 1] & kLowerMask);
                mt_[kk] = mt_[kk + kM] ^ (y >> 1) ^ mag01[y & 0x1UL];
            }
            for (; kk < kN - 1; ++kk) {
                y = (mt_[kk] & kUpperMask) | (mt_[kk + 1] & kLowerMask);
                mt_[kk] = mt_[kk + (kM - kN)] ^ (y >> 1) ^ mag01[y & 0x1UL];
            }
            y = (mt_[kN - 1] & kUpperMask) | (mt_[0] & kLowerMask);
            mt_[kN - 1] = mt_[kM - 1] ^ (y >> 1) ^ mag01[y & 0x1UL];
            mti_ = 0;
        }
        y = mt_[mti_++];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9d2c5680UL;
        y ^= (y << 15) & 0xefc60000UL;
        y ^= (y >> 18);
        return y;
    }
};

} // namespace detail

// Exact Zipf(s) teacher tail mass 1-M_K over vocab (the top-K are the first K ranks).
[[nodiscard]] inline double zipf_tail_mass(double s, std::int64_t K, std::int64_t vocab = kVocab) {
    const double exponent = detail::require_lo_hi(s, 1e-9, 10.0, "s");
    const std::pair<std::int64_t, std::int64_t> kv = detail::require_vocab(K, vocab);
    double z = 0.0;
    for (std::int64_t i = 0; i < kv.second; ++i) {
        z += std::pow(static_cast<double>(i) + 1.0, -exponent);
    }
    double top = 0.0;
    for (std::int64_t i = 0; i < kv.first; ++i) {
        top += std::pow(static_cast<double>(i) + 1.0, -exponent);
    }
    return detail::require_derived_finite(1.0 - top / z, "tail_mass");
}

// p1 mass on one token + Zipf(s) over the remaining vocab-1.
[[nodiscard]] inline double peaked_tail_mass(double p1, double s, std::int64_t K,
                                             std::int64_t vocab = kVocab) {
    const double peak = detail::require_number(p1, "p1", 0.0, false, 1.0, true);
    const double exponent = detail::require_lo_hi(s, 1e-9, 10.0, "s");
    const std::pair<std::int64_t, std::int64_t> kv = detail::require_vocab(K, vocab);
    if (kv.second - 1 <= kv.first) {
        throw InvalidInputError("vocab must exceed K+1 for the peaked mixture");
    }
    return detail::require_derived_finite(
        (1.0 - peak) * zipf_tail_mass(exponent, kv.first, kv.second - 1), "tail_mass");
}

// Seeded i.i.d. N(0, sigma) logits — a NON-realistic LLM prior (heavy tails).
[[nodiscard]] inline double iid_gaussian_tail_mass(double sigma, std::int64_t K,
                                                   std::int64_t seed = 777,
                                                   std::int64_t vocab = kVocab) {
    const double sd = detail::require_lo_hi(sigma, 1e-9, 100.0, "sigma");
    const std::pair<std::int64_t, std::int64_t> kv = detail::require_vocab(K, vocab);
    const std::int64_t sd_seed = detail::require_i64(seed, 0, (1LL << 32) - 1, "seed");
    detail::PyRandom rng(static_cast<std::uint32_t>(sd_seed));
    const std::size_t v = static_cast<std::size_t>(kv.second);
    std::vector<double> logits(v);
    double top_logit = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < v; ++i) {
        logits[i] = rng.gauss(0.0, sd);
        if (logits[i] > top_logit) top_logit = logits[i];
    }
    double total = 0.0;
    for (std::size_t i = 0; i < v; ++i) {
        logits[i] = std::exp(logits[i] - top_logit);
        total += logits[i];
    }
    std::vector<double> p(v);
    for (std::size_t i = 0; i < v; ++i) p[i] = logits[i] / total;

    const std::vector<std::int64_t> order = detail::topk_order(p);
    double top = 0.0;
    for (std::int64_t i = 0; i < kv.first; ++i) {
        top += p[static_cast<std::size_t>(order[static_cast<std::size_t>(i)])];
    }
    return detail::require_derived_finite(1.0 - top, "tail_mass");
}

// ---------------------------------------------------------------------------
// Pillar 2c — sparse teacher footprint.
// ---------------------------------------------------------------------------
// (K+1) * bytes_per_entry per token over seq_len tokens.
[[nodiscard]] inline std::int64_t sparse_teacher_bytes(std::int64_t K, std::int64_t seq_len = kSeqLen,
                                                       std::int64_t bytes_per_entry = kSparseEntryBytes) {
    const std::int64_t k = detail::require_i64(K, 1, 1LL << 20, "K");
    const std::int64_t n = detail::require_i64(seq_len, 1, 1LL << 24, "seq_len");
    const std::int64_t b = detail::require_i64(bytes_per_entry, 1, 1LL << 16, "bytes_per_entry");
    return n * (k + 1) * b;
}

[[nodiscard]] inline std::int64_t full_teacher_bytes(std::int64_t seq_len = kSeqLen,
                                                     std::int64_t vocab = kVocab,
                                                     std::int64_t bytes_per_entry = kSparseEntryBytes) {
    const std::int64_t n = detail::require_i64(seq_len, 1, 1LL << 24, "seq_len");
    const std::int64_t v = detail::require_i64(vocab, kMinVocab, kMaxVocab, "vocab");
    const std::int64_t b = detail::require_i64(bytes_per_entry, 1, 1LL << 16, "bytes_per_entry");
    return n * v * b;
}

struct SparseFootprint {
    std::int64_t K = 0;
    std::int64_t seq_len = 0;
    std::int64_t bytes = 0;
    double kib = 0.0;
    double mib = 0.0;
    std::int64_t full_bytes = 0;
    double reduction = 0.0;
    std::int64_t bytes_per_entry = 0;
};

// Sparse teacher-logit byte footprint for one sequence.
[[nodiscard]] inline SparseFootprint sparse_footprint(std::int64_t K, std::int64_t seq_len = kSeqLen,
                                                      std::int64_t vocab = kVocab) {
    const std::int64_t k = detail::require_i64(K, 1, 1LL << 20, "K");
    const std::int64_t n = detail::require_i64(seq_len, 1, 1LL << 24, "seq_len");
    const std::int64_t v = detail::require_i64(vocab, kMinVocab, kMaxVocab, "vocab");
    const std::int64_t nb = sparse_teacher_bytes(k, n);
    const std::int64_t full = full_teacher_bytes(n, v);
    SparseFootprint out;
    out.K = k;
    out.seq_len = n;
    out.bytes = nb;
    out.kib = static_cast<double>(nb) / 1024.0;
    out.mib = static_cast<double>(nb) / static_cast<double>(1LL << 20);
    out.full_bytes = full;
    out.reduction = static_cast<double>(full) / static_cast<double>(nb);
    out.bytes_per_entry = kSparseEntryBytes;
    return out;
}

// ---------------------------------------------------------------------------
// Pillar 2d — teacher-offline step-multiplier claim (ceiling 4/3, K-independent).
// The claim grammar is parsed by hand: \s* NUM ( / DEN )? X? ( DASH NUM X? )? \s*
// where NUM = \d+(\.\d+)?, X = [xX] or U+00D7, DASH = '-' or U+2013/U+2014.
// ---------------------------------------------------------------------------
namespace detail {

[[nodiscard]] inline bool is_space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

[[nodiscard]] inline bool is_digit(char c) noexcept { return c >= '0' && c <= '9'; }

// [x] / [X] / MULTIPLICATION SIGN (U+00D7 = C3 97).
[[nodiscard]] inline bool consume_x(std::string_view text, std::size_t& i) noexcept {
    if (i < text.size() && (text[i] == 'x' || text[i] == 'X')) {
        ++i;
        return true;
    }
    if (i + 1 < text.size() && static_cast<unsigned char>(text[i]) == 0xC3 &&
        static_cast<unsigned char>(text[i + 1]) == 0x97) {
        i += 2;
        return true;
    }
    return false;
}

// '-' / EN DASH (U+2013) / EM DASH (U+2014).
[[nodiscard]] inline bool consume_dash(std::string_view text, std::size_t& i) noexcept {
    if (i < text.size() && text[i] == '-') {
        ++i;
        return true;
    }
    if (i + 2 < text.size() && static_cast<unsigned char>(text[i]) == 0xE2 &&
        static_cast<unsigned char>(text[i + 1]) == 0x80) {
        const unsigned char third = static_cast<unsigned char>(text[i + 2]);
        if (third == 0x93 || third == 0x94) {
            i += 3;
            return true;
        }
    }
    return false;
}

// \d+(\.\d+)? -> value; advances i past the token.
[[nodiscard]] inline double consume_unsigned_decimal(std::string_view text, std::size_t& i) {
    const std::size_t start = i;
    while (i < text.size() && is_digit(text[i])) ++i;
    if (i == start) throw InvalidInputError("multiplier claim is not a recognized numeric form");
    if (i + 1 < text.size() && text[i] == '.' && is_digit(text[i + 1])) {
        ++i;
        while (i < text.size() && is_digit(text[i])) ++i;
    }
    const std::string token(text.substr(start, i - start));
    std::size_t used = 0;
    const double value = std::stod(token, &used);
    if (used != token.size()) {
        throw InvalidInputError("multiplier claim is not a recognized numeric form");
    }
    return value;
}

} // namespace detail

// Strictly parse "1.333x", "4/3", "2x-3x", "2.5x" (MULTIPLICATION SIGN) into (lo, hi).
[[nodiscard]] inline std::pair<double, double> parse_multiplier_claim(std::string_view text) {
    if (text.size() > 64) {
        throw InvalidInputError("multiplier claim exceeds the length cap");
    }
    std::size_t i = 0;
    while (i < text.size() && detail::is_space(text[i])) ++i;
    if (i >= text.size()) {
        throw InvalidInputError("multiplier claim is not a recognized numeric form");
    }

    double lo = detail::consume_unsigned_decimal(text, i);
    while (i < text.size() && detail::is_space(text[i])) ++i;
    if (i < text.size() && text[i] == '/') {
        ++i;
        while (i < text.size() && detail::is_space(text[i])) ++i;
        const std::size_t den_start = i;
        while (i < text.size() && detail::is_digit(text[i])) ++i;
        if (i == den_start) {
            throw InvalidInputError("multiplier claim is not a recognized numeric form");
        }
        const std::string denom_text(text.substr(den_start, i - den_start));
        std::size_t used = 0;
        const long long den = std::stoll(denom_text, &used);
        if (used != denom_text.size()) {
            throw InvalidInputError("multiplier claim is not a recognized numeric form");
        }
        if (den <= 0) {
            throw InvalidInputError("multiplier claim denominator must be positive");
        }
        lo = lo / static_cast<double>(den);
        while (i < text.size() && detail::is_space(text[i])) ++i;
    }
    (void)detail::consume_x(text, i);
    while (i < text.size() && detail::is_space(text[i])) ++i;

    double hi = lo;
    if (i < text.size() && detail::consume_dash(text, i)) {
        while (i < text.size() && detail::is_space(text[i])) ++i;
        hi = detail::consume_unsigned_decimal(text, i);
        (void)detail::consume_x(text, i);
    }
    while (i < text.size() && detail::is_space(text[i])) ++i;
    if (i != text.size()) {
        throw InvalidInputError("multiplier claim is not a recognized numeric form");
    }
    if (!(std::isfinite(lo) && std::isfinite(hi)) || lo > 1.0e6 || hi > 1.0e6) {
        throw InvalidInputError("multiplier claim is outside the finite range");
    }
    if (hi < lo) {
        throw InvalidInputError("multiplier claim range is inverted");
    }
    return {lo, hi};
}

struct StepMultiplierClaimResult {
    double claim_lo = 0.0;
    double claim_hi = 0.0;
    double ceiling = 0.0;
    double teacher_fraction = 0.0;
    std::string verdict;
    std::string reason;
};

namespace detail {

[[nodiscard]] inline std::pair<std::string, std::string> step_verdict(double claim_hi,
                                                                     double ceiling) {
    if (claim_hi <= ceiling + 1e-9) return {std::string(kGo), std::string(kRStepOk)};
    return {std::string(kKill), std::string(kRStepKill)};
}

} // namespace detail

// "2x-3x" -> KILL; "1.333x" / "4/3" -> GO.
[[nodiscard]] inline StepMultiplierClaimResult evaluate_step_multiplier_claim(std::string_view claim) {
    const std::pair<double, double> range = parse_multiplier_claim(claim);
    const std::pair<std::string, std::string> vr =
        detail::step_verdict(range.second, kTeacherStepMultiplier);
    StepMultiplierClaimResult out;
    out.claim_lo = range.first;
    out.claim_hi = range.second;
    out.ceiling = kTeacherStepMultiplier;
    out.teacher_fraction = kTeacherFraction;
    out.verdict = vr.first;
    out.reason = vr.second;
    return out;
}

// Fail-closed: reject any teacher step multiplier above the exact 4/3 ceiling.
[[nodiscard]] inline double enforce_step_multiplier(double multiplier) {
    const double v = detail::require_lo_hi(multiplier, 0.0, 1.0e6, "teacher_step_multiplier");
    if (v > kTeacherStepMultiplier + 1e-9) {
        throw InvalidInputError("teacher_step_multiplier exceeds the offline-teacher ceiling 4/3");
    }
    return v;
}

// 4th-order central finite differences of loss_fn at z (truncation ~h^4).
template <typename LossFn>
[[nodiscard]] std::vector<double> finite_difference_gradient(LossFn&& loss_fn,
                                                             const std::vector<double>& z,
                                                             double h = 1e-3) {
    const std::vector<double> xs =
        detail::require_number_list(z, "z", 1.0e6, 1, static_cast<std::size_t>(kMaxVocab));
    const double step = detail::require_lo_hi(h, 1e-9, 1.0, "h");
    std::vector<double> out;
    out.reserve(xs.size());
    std::vector<double> probe(xs);
    const auto f = [&](std::size_t idx, double delta) {
        probe[idx] = xs[idx] + delta;
        const double v =
            detail::require_lo_hi(static_cast<double>(loss_fn(probe)), -1.0e300, 1.0e300, "loss_fn output");
        probe[idx] = xs[idx];
        return v;
    };
    for (std::size_t i = 0; i < xs.size(); ++i) {
        const double g =
            (-f(i, 2.0 * step) + 8.0 * f(i, step) - 8.0 * f(i, -step) + f(i, -2.0 * step)) /
            (12.0 * step);
        out.push_back(g);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Pillar 3a — quant-error token focusing w_t = 1 + gamma*e_t.
// 2-point mixture: hard_fraction of the tokens carry hard_share of the KL, so
// e_h = hard_share/hard_fraction, e_e = (1-hard_share)/(1-hard_fraction) and
// mean(e) = 1. M(gamma) = S_h*sqrt(n_eff/n); the fluency proxy
// (easy-token gradient share >= easy_floor) binds at
// gamma_crit = ((1-f)-easy_floor)/(hard_share-(1-easy_floor)) and M(gamma_crit)
// is 1.789 for the audited 60 % mixture; the cap is 1.90.
// ---------------------------------------------------------------------------
struct FocusingResult {
    double hard_share = 0.0;
    double gamma = 0.0;
    double hard_fraction = 0.0;
    double easy_floor = 0.0;
    double m_cap = 0.0;
    double e_h = 0.0;
    double e_e = 0.0;
    double var_e = 0.0;
    double hard_weight_share = 0.0;
    double n_eff_ratio = 0.0;
    double M = 0.0;
    double easy_share = 0.0;
    bool fluency_ok = false;
    std::optional<double> gamma_crit;
    std::optional<double> M_at_gamma_crit;
    double sup_M = 0.0;
    std::optional<double> variance_gamma_crit;
    bool within_cap = false;
};

namespace detail {

struct FocusingTerms {
    double h = 0.0;
    double e_h = 0.0;
    double e_e = 0.0;
    double var_e = 0.0;
};

[[nodiscard]] inline FocusingTerms focusing_terms(double hard_share, double hard_fraction) {
    FocusingTerms out;
    out.h = require_number(hard_share, "hard_share", 1e-9, false, 1.0, true);
    out.e_h = out.h / hard_fraction;
    out.e_e = (1.0 - out.h) / (1.0 - hard_fraction);
    out.var_e = hard_fraction * out.e_h * out.e_h + (1.0 - hard_fraction) * out.e_e * out.e_e - 1.0;
    return out;
}

[[nodiscard]] inline double focusing_M(double e_h, double var_e, double gamma) {
    const double s_h = (1.0 + e_h * gamma) / (1.0 + gamma);
    const double denom = (1.0 + gamma) * (1.0 + gamma) + var_e * gamma * gamma;
    const double n_eff = (1.0 + gamma) * (1.0 + gamma) / denom;
    return s_h * std::sqrt(n_eff);
}

[[nodiscard]] inline double easy_share_of(double e_e, double gamma, double hard_fraction) {
    return (1.0 - hard_fraction) * (1.0 + e_e * gamma) / (1.0 + gamma);
}

[[nodiscard]] inline std::optional<double> gamma_crit_of(double h, double hard_fraction,
                                                         double easy_floor) {
    const double denom = h - (1.0 - easy_floor);
    if (denom <= 0.0) return std::nullopt;
    return ((1.0 - hard_fraction) - easy_floor) / denom;
}

[[nodiscard]] inline std::optional<double> variance_gamma_crit_of(double var_e) {
    const double root = std::sqrt(var_e);
    if (root > 1.0) return 1.0 / (root - 1.0);
    return std::nullopt;
}

} // namespace detail

// Hard-token SNR multiplier M(gamma) and fluency view for one mixture.
[[nodiscard]] inline FocusingResult token_focusing(double hard_share, double gamma) {
    const double hard_fraction = kHardTokenFraction;
    const double easy_floor = kEasyShareFloor;
    const double m_cap = kFocusingMCap;
    const detail::FocusingTerms terms = detail::focusing_terms(hard_share, hard_fraction);
    const double g = detail::require_lo_hi(gamma, 0.0, 1.0e6, "gamma");
    const double m = detail::require_derived_finite(detail::focusing_M(terms.e_h, terms.var_e, g), "M");
    const double easy = detail::easy_share_of(terms.e_e, g, hard_fraction);
    const std::optional<double> gc = detail::gamma_crit_of(terms.h, hard_fraction, easy_floor);

    FocusingResult out;
    out.hard_share = terms.h;
    out.gamma = g;
    out.hard_fraction = hard_fraction;
    out.easy_floor = easy_floor;
    out.m_cap = m_cap;
    out.e_h = terms.e_h;
    out.e_e = terms.e_e;
    out.var_e = terms.var_e;
    out.hard_weight_share = (1.0 + terms.e_h * g) / (1.0 + g);
    out.n_eff_ratio =
        (1.0 + g) * (1.0 + g) / ((1.0 + g) * (1.0 + g) + terms.var_e * g * g);
    out.M = m;
    out.easy_share = easy;
    out.fluency_ok = easy >= easy_floor;
    out.gamma_crit = gc;
    out.M_at_gamma_crit = gc.has_value()
                              ? std::optional<double>(detail::focusing_M(terms.e_h, terms.var_e, *gc))
                              : std::nullopt;
    out.sup_M = terms.e_h / std::sqrt(1.0 + terms.var_e);
    out.variance_gamma_crit = detail::variance_gamma_crit_of(terms.var_e);
    out.within_cap = m <= m_cap + 1e-12;
    return out;
}

struct FocusingClaimResult {
    double hard_share = 0.0;
    double claimed_multiplier = 0.0;
    double gamma_floor = 0.0;
    double gamma_lo = 0.0;
    std::optional<double> gamma_hi;
    double feasible_M = 0.0;
    double m_cap = 0.0;
    std::string verdict;
    std::string reason;
};

namespace detail {

[[nodiscard]] inline std::pair<std::string, std::string> focusing_claim_verdict(
        const std::optional<double>& gc, double gamma_floor, double claimed, double feasible_M,
        double m_cap) {
    if (gc.has_value() && *gc < gamma_floor) return {std::string(kKill), std::string(kRFocusRange)};
    if (claimed > m_cap + 1e-9) return {std::string(kKill), std::string(kRFocusCap)};
    if (claimed > feasible_M + 1e-9) return {std::string(kKill), std::string(kRFocusFeasible)};
    return {std::string(kCondGo), std::string(kRFocusGo)};
}

} // namespace detail

// Ruling on a claimed hard-token SNR multiplier against the 1.90 cap.
[[nodiscard]] inline FocusingClaimResult evaluate_focusing_claim(double hard_share,
                                                                 double claimed_multiplier) {
    const double gamma_floor = kFocusingGammaFloor;
    const double m_cap = kFocusingMCap;
    const detail::FocusingTerms terms = detail::focusing_terms(hard_share, kHardTokenFraction);
    const double claimed =
        detail::require_lo_hi(claimed_multiplier, 0.0, 1.0e6, "claimed_multiplier");
    const std::optional<double> gc =
        detail::gamma_crit_of(terms.h, kHardTokenFraction, kEasyShareFloor);
    const double feas = !gc.has_value()
                            ? std::min(terms.e_h / std::sqrt(1.0 + terms.var_e), m_cap)
                            : detail::focusing_M(terms.e_h, terms.var_e, *gc);
    const std::pair<std::string, std::string> vr =
        detail::focusing_claim_verdict(gc, gamma_floor, claimed, feas, m_cap);

    FocusingClaimResult out;
    out.hard_share = terms.h;
    out.claimed_multiplier = claimed;
    out.gamma_floor = gamma_floor;
    out.gamma_lo = gamma_floor;
    out.gamma_hi = gc;
    out.feasible_M = feas;
    out.m_cap = m_cap;
    out.verdict = vr.first;
    out.reason = vr.second;
    return out;
}

// ---------------------------------------------------------------------------
// Pillar 3b — anti-forgetting replay mix.
// drift(p) = 3.0*exp(-lambda*p) pp with lambda = ln(3.0/0.30)/0.20.
// ---------------------------------------------------------------------------
[[nodiscard]] inline double replay_drift_pp(double prose, double drift_max_pp = kReplayDriftMaxPp,
                                            double prose_floor = kReplayProseFloor) {
    const double peak = detail::require_lo_hi(drift_max_pp, 1e-9, 1.0e3, "drift_max_pp");
    const double floor = detail::require_lo_hi(prose_floor, 1e-9, 1.0, "prose_floor");
    const double p = detail::require_lo_hi(prose, 0.0, 1.0, "prose");
    const double lam = std::log(peak / kReplayDriftCapPp) / floor;
    return detail::require_derived_finite(peak * std::exp(-lam * p), "drift_pp");
}

namespace detail {

[[nodiscard]] inline double replay_value(const std::array<double, 3>& x) {
    double out = 0.0;
    for (std::size_t i = 0; i < 3; ++i) {
        out += kReplayV[i] * (1.0 - std::exp(-kReplayK[i] * x[i]));
    }
    return out;
}

// KKT optimum of max sum v_i(1-e^{-k_i x_i}) s.t. sum x_i = budget, x >= 0:
// x_i = ln(v_i k_i / mu)/k_i with mu from bisection; negative coordinates leave
// the active set (x_i = 0) and the remaining set is re-solved.
[[nodiscard]] inline std::array<double, 3> lagrange_mix(double budget) {
    std::array<double, 3> out = {0.0, 0.0, 0.0};
    if (budget <= 0.0) return out;
    std::vector<std::size_t> active = {0, 1, 2};
    std::array<double, 3> xs = {0.0, 0.0, 0.0};
    while (true) {
        double lo = 1e-9;
        double hi = 1e3;
        for (int iter = 0; iter < 200; ++iter) {
            const double mu = std::sqrt(lo * hi);
            double total = 0.0;
            for (std::size_t idx : active) {
                xs[idx] = std::log(kReplayV[idx] * kReplayK[idx] / mu) / kReplayK[idx];
                total += xs[idx];
            }
            if (total > budget) {
                lo = mu;
            } else {
                hi = mu;
            }
        }
        const double mu = std::sqrt(lo * hi);
        for (std::size_t idx : active) {
            xs[idx] = std::log(kReplayV[idx] * kReplayK[idx] / mu) / kReplayK[idx];
        }
        std::size_t worst = active.size();
        for (std::size_t idx : active) {
            if (xs[idx] < 0.0 && (worst == active.size() || xs[idx] < xs[worst])) worst = idx;
        }
        if (worst == active.size() || active.size() == 1) break;
        active.erase(std::find(active.begin(), active.end(), worst));
        xs[worst] = 0.0;
    }
    for (std::size_t idx : active) out[idx] = xs[idx];
    return out;
}

[[nodiscard]] inline std::pair<std::string, std::string> replay_verdict(double prose, double floor,
                                                                       double drift, double cap) {
    if (prose <= 0.0) return {std::string(kKill), std::string(kRReplayNoProse)};
    if (prose + 1e-12 < floor || drift > cap + 1e-12) {
        return {std::string(kKill), std::string(kRReplayDrift)};
    }
    return {std::string(kCondGo), std::string(kRReplayOk)};
}

} // namespace detail

struct ReplayMixResult {
    double prose = 0.0;
    double coding = 0.0;
    double lean_math = 0.0;
    double tool_agentic = 0.0;
    double budget = 0.0;
    double drift_pp = 0.0;
    double R = 0.0;
    double prose_floor = 0.0;
    double drift_cap_pp = 0.0;
    double drift_max_pp = 0.0;
    std::string verdict;
    std::string reason;
};

// KKT-optimal 4-domain replay mix for a fixed prose share.
[[nodiscard]] inline ReplayMixResult optimize_replay_mix(double prose) {
    const double p = detail::require_lo_hi(prose, 0.0, 1.0, "prose");
    const double budget = 1.0 - p;
    const std::array<double, 3> mix = detail::lagrange_mix(budget);
    const double drift =
        kReplayDriftMaxPp *
        std::exp(-(std::log(kReplayDriftMaxPp / kReplayDriftCapPp) / kReplayProseFloor) * p);
    const double value = detail::replay_value(mix);
    const std::pair<std::string, std::string> vr =
        detail::replay_verdict(p, kReplayProseFloor, drift, kReplayDriftCapPp);

    ReplayMixResult out;
    out.prose = p;
    out.coding = mix[0];
    out.lean_math = mix[1];
    out.tool_agentic = mix[2];
    out.budget = budget;
    out.drift_pp = drift;
    out.R = value;
    out.prose_floor = kReplayProseFloor;
    out.drift_cap_pp = kReplayDriftCapPp;
    out.drift_max_pp = kReplayDriftMaxPp;
    out.verdict = vr.first;
    out.reason = vr.second;
    return out;
}

struct ReplayMixInput {
    double coding = 0.0;
    double lean_math = 0.0;
    double tool_agentic = 0.0;
    double prose = 0.0;
};

struct ReplayValidationResult {
    double prose = 0.0;
    double coding = 0.0;
    double lean_math = 0.0;
    double tool_agentic = 0.0;
    double drift_pp = 0.0;
    double R = 0.0;
    double optimal_R = 0.0;
    double optimality_gap = 0.0;
    bool feasible = false;
    bool near_optimal = false;
    double prose_floor = 0.0;
    double drift_cap_pp = 0.0;
    std::string verdict;
    std::string reason;
};

namespace detail {

struct ReplayValidationVerdict {
    std::string verdict;
    std::string reason;
    bool feasible = false;
};

[[nodiscard]] inline ReplayValidationVerdict replay_validation_verdict(
        double prose, double coding, double lean, double tool, double drift, double floor, double cap,
        bool near_opt) {
    ReplayValidationVerdict out;
    const double total = coding + lean + tool + prose;
    if (coding < 0.0 || lean < 0.0 || tool < 0.0 || prose < 0.0) {
        out.verdict = std::string(kKill);
        out.reason = std::string(kRReplayNeg);
        out.feasible = false;
        return out;
    }
    if (std::fabs(total - 1.0) > 1e-9) {
        out.verdict = std::string(kKill);
        out.reason = std::string(kRReplayNotDist);
        out.feasible = false;
        return out;
    }
    if (prose <= 0.0) {
        out.verdict = std::string(kKill);
        out.reason = std::string(kRReplayNoProse);
        out.feasible = false;
        return out;
    }
    if (prose + 1e-12 < floor || drift > cap + 1e-12) {
        out.verdict = std::string(kKill);
        out.reason = std::string(kRReplayDrift);
        out.feasible = false;
        return out;
    }
    out.verdict = std::string(kCondGo);
    out.feasible = true;
    out.reason = near_opt ? std::string(kRReplayOk) : std::string(kRReplaySubopt);
    return out;
}

} // namespace detail

// Feasibility + optimality audit of a proposed replay mix.
[[nodiscard]] inline ReplayValidationResult validate_replay_mix(const ReplayMixInput& mix) {
    const double prose = detail::require_finite(mix.prose, "mix prose");
    const double coding = detail::require_finite(mix.coding, "mix coding");
    const double lean = detail::require_finite(mix.lean_math, "mix lean_math");
    const double tool = detail::require_finite(mix.tool_agentic, "mix tool_agentic");
    const double drift =
        kReplayDriftMaxPp *
        std::exp(-(std::log(kReplayDriftMaxPp / kReplayDriftCapPp) / kReplayProseFloor) * prose);
    const std::array<double, 3> given = {coding, lean, tool};
    const double value = detail::replay_value(given);
    const std::array<double, 3> best = detail::lagrange_mix(1.0 - prose);
    const double best_value = detail::replay_value(best);
    const double gap = best_value - value;
    const bool near = gap <= 1e-6;
    const detail::ReplayValidationVerdict vr = detail::replay_validation_verdict(
        prose, coding, lean, tool, drift, kReplayProseFloor, kReplayDriftCapPp, near);

    ReplayValidationResult out;
    out.prose = prose;
    out.coding = coding;
    out.lean_math = lean;
    out.tool_agentic = tool;
    out.drift_pp = drift;
    out.R = value;
    out.optimal_R = best_value;
    out.optimality_gap = gap;
    out.feasible = vr.feasible;
    out.near_optimal = near;
    out.prose_floor = kReplayProseFloor;
    out.drift_cap_pp = kReplayDriftCapPp;
    out.verdict = vr.verdict;
    out.reason = vr.reason;
    return out;
}

// ---------------------------------------------------------------------------
// Pillar 3c — Spot vs OD Young/Daly effective throughput at one MTBF.
// Spot runs 2.00x wall per dollar but pays the Daly overhead at
// T_opt = sqrt(2*C*MTBF); OD is costed with checkpoint-only overhead at the
// 3 h reference cadence ([H] SSOT model).
// ---------------------------------------------------------------------------
struct SpotVsOdResult {
    double mtbf_s = 0.0;
    double t_ckpt_s = 0.0;
    double t_opt_s = 0.0;
    double overhead_spot = 0.0;
    double od_reference_cadence_s = 0.0;
    double overhead_od = 0.0;
    double effective_spot = 0.0;
    double effective_od = 0.0;
    bool spot_beats_od = false;
    double breakeven_mtbf_s = 0.0;
    double t_ckpt_max_s = 0.0;
    std::string verdict;
    std::string reason;
};

namespace detail {

struct SpotTerms {
    double t_opt = 0.0;
    double ov_spot = 0.0;
    double cadence = 0.0;
    double ov_od = 0.0;
    double eff_s = 0.0;
    double eff_o = 0.0;
    double breakeven = 0.0;
};

[[nodiscard]] inline SpotTerms spot_terms(double c, double m, double ref_mtbf) {
    SpotTerms out;
    out.t_opt = std::sqrt(2.0 * c * m);
    out.ov_spot = 2.0 * std::sqrt(c / (2.0 * m));
    out.cadence = std::sqrt(2.0 * c * ref_mtbf);
    out.ov_od = c / out.cadence;
    out.eff_s = 2.0 * (1.0 - out.ov_spot);
    out.eff_o = 1.0 - out.ov_od;
    out.breakeven = 8.0 * c / ((1.0 + out.ov_od) * (1.0 + out.ov_od));
    return out;
}

[[nodiscard]] inline std::pair<std::string, std::string> spot_verdict(double c, double c_max,
                                                                     double eff_s, double eff_o) {
    if (c > c_max + 1e-12) return {std::string(kKill), std::string(kRSpotCkpt)};
    if (eff_s > eff_o) return {std::string(kGo), std::string(kRSpotGo)};
    return {std::string(kKill), std::string(kRSpotOd)};
}

} // namespace detail

// Young/Daly spot-vs-on-demand effective throughput at one MTBF.
[[nodiscard]] inline SpotVsOdResult spot_vs_od(double mtbf_s, double t_ckpt_s = kTCkptMaxS) {
    const double m = detail::require_lo_hi(mtbf_s, 1e-9, 1.0e9, "mtbf_s");
    const double c = detail::require_lo_hi(t_ckpt_s, 1e-9, 1.0e6, "t_ckpt_s");
    const detail::SpotTerms t = detail::spot_terms(c, m, kOdReferenceMtbfS);
    const std::pair<std::string, std::string> vr = detail::spot_verdict(c, kTCkptMaxS, t.eff_s, t.eff_o);

    SpotVsOdResult out;
    out.mtbf_s = m;
    out.t_ckpt_s = c;
    out.t_opt_s = t.t_opt;
    out.overhead_spot = t.ov_spot;
    out.od_reference_cadence_s = t.cadence;
    out.overhead_od = t.ov_od;
    out.effective_spot = t.eff_s;
    out.effective_od = t.eff_o;
    out.spot_beats_od = t.eff_s > t.eff_o;
    out.breakeven_mtbf_s = t.breakeven;
    out.t_ckpt_max_s = kTCkptMaxS;
    out.verdict = vr.first;
    out.reason = vr.second;
    return out;
}

// Closed form: 2*(1-ov_spot(M)) = 1-ov_OD <=> M = 8C/(1+ov_OD)^2 (329.25 s at C=45 s).
[[nodiscard]] inline double spot_breakeven_mtbf_s(double t_ckpt_s = kTCkptMaxS) {
    const double c = detail::require_lo_hi(t_ckpt_s, 1e-9, 1.0e6, "t_ckpt_s");
    const double ov_od = c / std::sqrt(2.0 * c * kOdReferenceMtbfS);
    return detail::require_derived_finite(8.0 * c / ((1.0 + ov_od) * (1.0 + ov_od)),
                                          "breakeven_mtbf_s");
}

// All five ledger keys are REQUIRED (mirrors the Python dict contract).
struct St06Ledger {
    std::optional<double> budget_usd;
    std::optional<double> od_hours;
    std::optional<double> od_rate;
    std::optional<double> spot_hours;
    std::optional<double> spot_rate;
};

// The canonical ST06 ledger: 4.24 h x $4.29 = 8.48 h x $2.145 = $18.1896.
[[nodiscard]] inline St06Ledger st06_reference_ledger() {
    St06Ledger out;
    out.budget_usd = kSt06LedgerUsd;
    out.od_hours = kSt06OdHours;
    out.od_rate = kH100OdUsdPerHr;
    out.spot_hours = kSt06SpotHours;
    out.spot_rate = kH100SpotUsdPerHr;
    return out;
}

struct St06LedgerResult {
    double budget_usd = 0.0;
    double od_hours = 0.0;
    double od_rate = 0.0;
    double spot_hours = 0.0;
    double spot_rate = 0.0;
    double od_cost = 0.0;
    double spot_cost = 0.0;
    std::optional<double> spot_wall_multiple;
    bool within_budget = false;
    std::string verdict;
    std::string reason;
};

namespace detail {

[[nodiscard]] inline std::pair<std::string, std::string> ledger_verdict(
        bool within, const std::optional<double>& wall) {
    if (!within) return {std::string(kKill), std::string(kRLedgerOver)};
    if (!wall.has_value() || std::fabs(*wall - 2.0) > 1e-9) {
        return {std::string(kKill), std::string(kRLedgerWall)};
    }
    return {std::string(kGo), std::string(kRLedgerOk)};
}

} // namespace detail

// Budget / 2x-wall audit of an ST06 ledger (hours x rate).
[[nodiscard]] inline St06LedgerResult evaluate_st06_ledger(const St06Ledger& ledger) {
    if (!ledger.budget_usd.has_value() || !ledger.od_hours.has_value() ||
        !ledger.od_rate.has_value() || !ledger.spot_hours.has_value() ||
        !ledger.spot_rate.has_value()) {
        throw InvalidInputError("ledger is missing a required key");
    }
    const double budget = detail::require_lo_hi(*ledger.budget_usd, 0.0, 1.0e9, "ledger budget_usd");
    const double od_hours = detail::require_lo_hi(*ledger.od_hours, 0.0, 1.0e9, "ledger od_hours");
    const double od_rate = detail::require_lo_hi(*ledger.od_rate, 0.0, 1.0e9, "ledger od_rate");
    const double spot_hours = detail::require_lo_hi(*ledger.spot_hours, 0.0, 1.0e9, "ledger spot_hours");
    const double spot_rate = detail::require_lo_hi(*ledger.spot_rate, 0.0, 1.0e9, "ledger spot_rate");
    const double od_cost = od_hours * od_rate;
    const double spot_cost = spot_hours * spot_rate;
    const std::optional<double> wall =
        (od_hours > 0.0) ? std::optional<double>(spot_hours / od_hours) : std::nullopt;
    const bool within = od_cost <= budget + 1e-9 && spot_cost <= budget + 1e-9;
    const std::pair<std::string, std::string> vr = detail::ledger_verdict(within, wall);

    St06LedgerResult out;
    out.budget_usd = budget;
    out.od_hours = od_hours;
    out.od_rate = od_rate;
    out.spot_hours = spot_hours;
    out.spot_rate = spot_rate;
    out.od_cost = od_cost;
    out.spot_cost = spot_cost;
    out.spot_wall_multiple = wall;
    out.within_budget = within;
    out.verdict = vr.first;
    out.reason = vr.second;
    return out;
}

// ---------------------------------------------------------------------------
// Pillar 4 — Wave-139 B=4 roofline from 156.02 agg tok/s + PCIe x4 wire cap.
//
// Fallback rate = 5826 / (8416 + 5826) = 40.91 %. W139-A d_early_stop lift
// 1 + r_fb*delta ; W138-G KV-dedup lift 1/((1-f)+f/s) ; W138-C b4_hard_mask
// popcount <= +2 % (micro-op, not a throughput lever). Combined 9-point grid:
// min 181.5 / central 207.8 / max 268.9 ; 180 in 9/9, 200 in 6/9, 250 in 1/9.
// PCIe x4 6.2 GB/s caps on-wire bytes at 39.74/34.44/31.00/24.80 MB per token
// for 156/180/200/250 tok/s ; sidecar KV <= 2,771 B/token.
// ---------------------------------------------------------------------------
// fallbacks / (calls + fallbacks) — attempts as the denominator.
[[nodiscard]] inline double w139_fallback_rate(std::int64_t calls, std::int64_t fallbacks) {
    const std::int64_t c = detail::require_i64(calls, 0, kMaxCounter, "calls");
    const std::int64_t f = detail::require_i64(fallbacks, 0, kMaxCounter, "fallbacks");
    if (c + f <= 0) {
        throw InvalidInputError("calls + fallbacks must be positive");
    }
    return static_cast<double>(f) / static_cast<double>(c + f);
}

// delta and f_dedup are REQUIRED (mirrors the Python config contract); the rest
// keep the audited defaults and claimed_agg_tok_s means "no claim" when unset.
struct W139RooflineInput {
    std::optional<double> delta;
    std::optional<double> f_dedup;
    double s_dedup = kW138GSpeedupDefault;
    double f_mask = kW138CShareDefault;
    double s_mask = kW138CSpeedup;
    std::optional<double> claimed_agg_tok_s;
};

struct W139RooflineResult {
    double delta = 0.0;
    double f_dedup = 0.0;
    double s_dedup = 0.0;
    double f_mask = 0.0;
    double s_mask = 0.0;
    double fallback_rate = 0.0;
    double lift_a = 0.0;
    double lift_g = 0.0;
    double lift_c = 0.0;
    double base_agg_tok_s = 0.0;
    double combined_agg_tok_s = 0.0;
    std::optional<double> claimed_agg_tok_s;
    double delta_required_180 = 0.0;
    double delta_required_200 = 0.0;
    double delta_required_250 = 0.0;
    double target_min = 0.0;
    double target_max = 0.0;
    double kill_above = 0.0;
    std::string verdict;
    std::string reason;
};

namespace detail {

[[nodiscard]] inline double amdahl(double f, double s) { return 1.0 / ((1.0 - f) + f / s); }

[[nodiscard]] inline std::pair<std::string, std::string> w139_verdict(
        double combined, const std::optional<double>& claimed, double target_min,
        double kill_above) {
    if (!claimed.has_value()) {
        if (combined >= kill_above) return {std::string(kKill), std::string(kRW139Kill250)};
        if (combined >= target_min) return {std::string(kCondGo), std::string(kRW139Go)};
        return {std::string(kKill), std::string(kRW139Miss)};
    }
    if (*claimed >= kill_above) return {std::string(kKill), std::string(kRW139Kill250)};
    if (*claimed > combined + 1e-9) return {std::string(kKill), std::string(kRW139Unsupported)};
    return {std::string(kCondGo), std::string(kRW139Go)};
}

} // namespace detail

// Combined W139-A x W138-G x W138-C Amdahl projection from 156.02 agg tok/s.
[[nodiscard]] inline W139RooflineResult evaluate_w139_roofline(const W139RooflineInput& config) {
    if (!config.delta.has_value() || !config.f_dedup.has_value()) {
        throw InvalidInputError("config is missing a required key");
    }
    const double delta = detail::require_lo_hi(*config.delta, 0.0, 10.0, "config delta");
    const double f_dedup =
        detail::require_number(*config.f_dedup, "config f_dedup", 0.0, false, 1.0, true);
    const double s_dedup =
        detail::require_lo_hi(config.s_dedup, 1.0 + 1e-9, 1.0e3, "config s_dedup");
    const double f_mask =
        detail::require_number(config.f_mask, "config f_mask", 0.0, false, 1.0, true);
    const double s_mask = detail::require_lo_hi(config.s_mask, 1.0 + 1e-9, 1.0e3, "config s_mask");
    std::optional<double> claimed;
    if (config.claimed_agg_tok_s.has_value()) {
        claimed = detail::require_lo_hi(*config.claimed_agg_tok_s, 1e-9, 1.0e6,
                                        "config claimed_agg_tok_s");
    }

    const double r_fb = w139_fallback_rate(kW139Calls, kW139Fallbacks);
    const double lift_a = 1.0 + r_fb * delta;
    const double lift_g = detail::amdahl(f_dedup, s_dedup);
    const double lift_c = detail::amdahl(f_mask, s_mask);
    const double combined = kW139BaseAggTokS * lift_a * lift_g * lift_c;
    const std::pair<std::string, std::string> vr =
        detail::w139_verdict(combined, claimed, kW139TargetMin, kW139KillAbove);

    W139RooflineResult out;
    out.delta = delta;
    out.f_dedup = f_dedup;
    out.s_dedup = s_dedup;
    out.f_mask = f_mask;
    out.s_mask = s_mask;
    out.fallback_rate = r_fb;
    out.lift_a = lift_a;
    out.lift_g = lift_g;
    out.lift_c = lift_c;
    out.base_agg_tok_s = kW139BaseAggTokS;
    out.combined_agg_tok_s = combined;
    out.claimed_agg_tok_s = claimed;
    out.delta_required_180 = (180.0 / kW139BaseAggTokS - 1.0) / r_fb;
    out.delta_required_200 = (200.0 / kW139BaseAggTokS - 1.0) / r_fb;
    out.delta_required_250 = (250.0 / kW139BaseAggTokS - 1.0) / r_fb;
    out.target_min = kW139TargetMin;
    out.target_max = kW139TargetMax;
    out.kill_above = kW139KillAbove;
    out.verdict = vr.first;
    out.reason = vr.second;
    return out;
}

// On-wire byte ceiling per decoded token at agg_tok_s (MB/token = this / 1e6).
[[nodiscard]] inline double pcie_wire_bytes_per_token(double agg_tok_s) {
    const double tok = detail::require_lo_hi(agg_tok_s, 1e-9, 1.0e9, "agg_tok_s");
    return detail::require_derived_finite(kPcieX4GbS * 1.0e9 / tok, "bytes_per_token");
}

// Compact-possible sidecar KV bound in bytes/token (ceil of GiB / tokens).
[[nodiscard]] inline std::int64_t kv_sidecar_bound(double kv_tokens = kKvSidecarTokens,
                                                   double kv_gib = kKvSidecarGib) {
    const double tokens = detail::require_lo_hi(kv_tokens, 1.0, 1.0e15, "kv_tokens");
    const double gib = detail::require_lo_hi(kv_gib, 1e-9, 1.0e6, "kv_gib");
    return static_cast<std::int64_t>(std::ceil(gib * static_cast<double>(1LL << 30) / tokens));
}

// Throughput cap if a full ctx_tokens KV read crossed the link per step.
[[nodiscard]] inline double kv_full_read_cap_tok_s(double ctx_tokens) {
    const double ctx = detail::require_lo_hi(ctx_tokens, 1.0, 1.0e12, "ctx_tokens");
    const std::int64_t per_tok = kv_sidecar_bound();
    if (per_tok <= 0) {
        throw InvalidInputError("sidecar KV bound is zero; check kv_tokens/kv_gib");
    }
    return detail::require_derived_finite(
        kPcieX4GbS * 1.0e9 / (ctx * static_cast<double>(per_tok)), "cap_tok_s");
}

// Fraction of the PCIe link consumed by n_reqs prefix loads of ctx_tokens over
// window_min minutes (418 reqs @ 200K over 37.51 min = 1.66 %).
[[nodiscard]] inline double prefix_load_link_fraction(double n_reqs, double window_min,
                                                      double ctx_tokens) {
    const double n = detail::require_lo_hi(n_reqs, 0.0, 1.0e12, "n_reqs");
    const double w = detail::require_lo_hi(window_min, 1e-9, 1.0e9, "window_min");
    const double ctx = detail::require_lo_hi(ctx_tokens, 0.0, 1.0e12, "ctx_tokens");
    const std::int64_t per_tok = kv_sidecar_bound();
    return detail::require_derived_finite(
        n * ctx * static_cast<double>(per_tok) / (w * 60.0) / (kPcieX4GbS * 1.0e9),
        "link_fraction");
}

} // namespace hf::nemochonk::w141d
