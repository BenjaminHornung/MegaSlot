#pragma once

// Wave-67B Track 2: Opus #19 Invention 5A
//   - Lazy Norms: power-of-2 prescaling (2^-e, `norm_commutes`) and
//     deterministic order-free int64 fixed-point square accumulator (`norm_order_free`).
//   - Numbered Stages DP Region Partitioner (`plan_numbered_regions`) and
//     deadlock verifier (`simulate_numbered_progress`, `numbered_progress`,
//     `progress_with_overtaking`, `reversed_numbering_deadlocks`).
//
// Pure header-only standard C++20, zero CUDA/HIP/platform dependencies, pure LF.
// Portable across GCC 13+, Clang 16+, and MSVC 2022 (/std:c++20 /W4 /WX).
// Namespace: hf::nemochonk::lazy_norm.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace hf::nemochonk::lazy_norm {

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

inline constexpr int kDefaultTileWidth = 128;
inline constexpr int kDefaultDim = 3072;
inline constexpr int kMaxSafeFixedDim = 8192;

// Fixed-point fractional bit choices for int64_t square accumulator:
//   - Q39.24 (scale = 2^24): max sum_sq ~ 5.5e11, step ~ 5.96e-8. Safe even when
//     rms(y) = 64 at dim = 8192 (total sum_sq ~ 3.36e7 << 5.5e11).
//   - Q20.43 (scale = 2^43): max sum_sq ~ 1.05e6, step ~ 1.14e-13. Ultra-fine
//     precision when rms(y) is tightly normalized near [1/64, 4] for dim <= 8192.
inline constexpr int kFixedFracBitsQ24 = 24;
inline constexpr int kFixedFracBitsQ43 = 43;
inline constexpr int kDefaultFixedFracBits = kFixedFracBitsQ24;

inline constexpr int kMinPrescaleExp = -120;
inline constexpr int kMaxPrescaleExp = 120;
inline constexpr float kSafeFp16RangeLo = 1.0f / 64.0f;  // 2^-6
inline constexpr float kSafeFp16RangeHi = 64.0f;          // 2^+6

// ---------------------------------------------------------------------------
// Part A: Power-of-2 Prescaling (2^-e) & `norm_commutes`
// ---------------------------------------------------------------------------

// Chooses integer exponent e so that multiplying by 2^-e keeps values with
// magnitude/RMS estimate `prev_rms_est` safely inside [1/64, 64] with zero
// mantissa-bit loss (pure IEEE-754 exponent shift while normal).
// Returns 0 for non-positive, non-finite, or already in-range inputs.
inline int choose_prescale_exp(float prev_rms_est) noexcept {
    if (!std::isfinite(prev_rms_est) || prev_rms_est <= 0.0f) {
        return 0;
    }
    if (prev_rms_est >= kSafeFp16RangeLo && prev_rms_est <= kSafeFp16RangeHi) {
        return 0;
    }
    // ilogb returns p such that prev_rms_est = m * 2^p with 1 <= m < 2.
    // Choosing e = p maps the RMS into [1, 2), centered inside [1/64, 64]
    // with > 15 bits of FP16 headroom above (65504) and below (6.1e-5).
    const int p = std::ilogb(prev_rms_est);
    return (std::clamp)(p, kMinPrescaleExp, kMaxPrescaleExp);
}

// Returns the exact power-of-2 prescale factor 2^-e.
inline float prescale_factor(int e) noexcept {
    return std::ldexp(1.0f, -e);
}

// Returns the exact power-of-2 inverse factor 2^e.
inline float unscale_factor(int e) noexcept {
    return std::ldexp(1.0f, e);
}

// Recovers rms(x) = sqrt(sum(x^2)/dim + eps) from sum_sq_scaled = sum((2^-e * x)^2).
// Computed in FP64 without overflowing/underflowing intermediate 2^(2e) terms.
inline double rms_from_scaled_sum_sq(double sum_sq_scaled, int e, int dim, float eps) noexcept {
    if (dim <= 0 || !std::isfinite(sum_sq_scaled) || sum_sq_scaled < 0.0 ||
        !std::isfinite(eps) || eps < 0.0f) {
        return 0.0;
    }
    const double mean_sq_scaled = sum_sq_scaled / static_cast<double>(dim);
    const double eps_scaled = std::ldexp(static_cast<double>(eps), -2 * e);
    const double rms_scaled = std::sqrt(mean_sq_scaled + eps_scaled);
    return std::ldexp(rms_scaled, e);
}

// Computes the scalar post-projection multiplier:
//   2^e / rms(x) = 1 / sqrt(sum_sq_scaled / dim + eps * 2^(-2e))
// which satisfies W(2^-e * x) * (2^e / rms(x)) = W(x / rms(x)) (`norm_commutes`).
inline double lazy_norm_postscale_factor(int e, double sum_sq_scaled, int dim, float eps) noexcept {
    if (dim <= 0 || !std::isfinite(sum_sq_scaled) || sum_sq_scaled < 0.0 ||
        !std::isfinite(eps) || eps < 0.0f) {
        return 0.0;
    }
    const double mean_sq_scaled = sum_sq_scaled / static_cast<double>(dim);
    const double eps_scaled = std::ldexp(static_cast<double>(eps), -2 * e);
    const double denom = std::sqrt(mean_sq_scaled + eps_scaled);
    if (!std::isfinite(denom) || denom <= 0.0) {
        return 0.0;
    }
    return 1.0 / denom;
}

// Applies LazyNorm postscale to a raw pre-normalized projection output:
//   W(2^-e * x) * (2^e / rms(x))
inline float lazy_norm_postscale(float raw_proj, int e, double sum_sq_scaled, int dim, float eps) noexcept {
    if (!std::isfinite(raw_proj)) {
        return 0.0f;
    }
    const double scale = lazy_norm_postscale_factor(e, sum_sq_scaled, dim, eps);
    const double result = static_cast<double>(raw_proj) * scale;
    if (!std::isfinite(result)) {
        return 0.0f;
    }
    return static_cast<float>(result);
}

// ---------------------------------------------------------------------------
// Part B: Deterministic Order-Free int64_t Fixed-Point Accumulator
// ---------------------------------------------------------------------------

struct FixedTileQuant {
    int64_t fixed = 0;
    bool clamped = false;
    bool invalid = false;
};

// Computes the FP32 local sum of squares for a single tile (typically 128-wide).
inline float compute_tile_ss_fp32(const float* y, size_t count) noexcept {
    if (y == nullptr || count == 0) {
        return 0.0f;
    }
    float acc = 0.0f;
    for (size_t i = 0; i < count; ++i) {
        acc += y[i] * y[i];
    }
    return acc;
}

// Quantizes a non-negative tile sum-of-squares value into exact fixed-point int64_t
// with scale 2^frac_bits. Strictly guards against NaN, Inf, negative values, and
// signed int64_t overflow (never triggers UB).
inline FixedTileQuant quantize_tile_ss(double tile_ss, int frac_bits = kDefaultFixedFracBits) noexcept {
    FixedTileQuant out{};
    if (frac_bits < 0 || frac_bits > 60) {
        out.invalid = true;
        return out;
    }
    if (!std::isfinite(tile_ss) || tile_ss < 0.0) {
        out.invalid = true;
        return out;
    }
    constexpr int64_t kMaxI64 = (std::numeric_limits<int64_t>::max)();
    // Use 2^62 (exact power of two) as a strictly safe ceiling strictly below 2^63 - 1
    // to avoid double-rounding past INT64_MAX (since double(INT64_MAX) rounds UP to 2^63).
    constexpr double kSafeMaxDouble = 4611686018427387904.0;  // 2^62
    const double scaled = std::ldexp(tile_ss, frac_bits);
    if (!std::isfinite(scaled)) {
        out.fixed = kMaxI64;
        out.clamped = true;
        return out;
    }
    if (scaled >= kSafeMaxDouble) {
        out.fixed = kMaxI64;
        out.clamped = true;
        return out;
    }
    const double rounded = std::round(scaled);
    if (rounded >= static_cast<double>(1LL << 62)) {
        out.fixed = kMaxI64;
        out.clamped = true;
        return out;
    }
    out.fixed = static_cast<int64_t>(rounded);
    return out;
}

// Saturating, overflow-checked, order-free int64_t accumulator simulating GPU
// integer atomicAdd across tiles. For any permutation of non-negative tiles:
//   - exact sums are bit-identical (integer addition is associative & commutative);
//   - saturating non-negative addition is also associative & commutative;
//   - invalid flag (logical OR) is associative & commutative.
struct FixedNormAccumulator {
    int64_t sum = 0;
    uint32_t tiles_added = 0;
    bool overflow = false;
    bool invalid = false;
    int frac_bits = kDefaultFixedFracBits;

    explicit FixedNormAccumulator(int frac = kDefaultFixedFracBits) noexcept
        : frac_bits(frac) {
        if (frac_bits < 0 || frac_bits > 60) {
            invalid = true;
            frac_bits = kDefaultFixedFracBits;
        }
    }

    void reset() noexcept {
        sum = 0;
        tiles_added = 0;
        overflow = false;
        invalid = false;
    }

    void add_fixed(int64_t q, bool clamped = false, bool bad = false) noexcept {
        ++tiles_added;
        if (bad || q < 0) {
            invalid = true;
            return;
        }
        if (clamped) {
            overflow = true;
        }
        constexpr int64_t kMaxI64 = (std::numeric_limits<int64_t>::max)();
        if (sum > kMaxI64 - q) {
            sum = kMaxI64;
            overflow = true;
        } else {
            sum += q;
        }
    }

    void add_tile_ss(double tile_ss) noexcept {
        const FixedTileQuant qt = quantize_tile_ss(tile_ss, frac_bits);
        add_fixed(qt.fixed, qt.clamped, qt.invalid);
    }

    void add_tile_elements(const float* y, size_t count) noexcept {
        const float tile_ss = compute_tile_ss_fp32(y, count);
        add_tile_ss(static_cast<double>(tile_ss));
    }

    // Returns true if the accumulated sum has no overflow or invalid inputs.
    bool is_exact_and_valid() const noexcept {
        return !overflow && !invalid;
    }

    // Converts the accumulated fixed-point sum back to double.
    double to_double() const noexcept {
        return std::ldexp(static_cast<double>(sum), -frac_bits);
    }

    // Recovers rms(x) for the accumulated scaled tiles.
    double to_rms(int e, int dim, float eps) const noexcept {
        if (invalid) {
            return 0.0;
        }
        return rms_from_scaled_sum_sq(to_double(), e, dim, eps);
    }
};

// ---------------------------------------------------------------------------
// Part C: Numbered Stages DP Region Partitioner (`numbered_progress`)
// ---------------------------------------------------------------------------

struct StageSpec {
    std::string name;
    int grid_wgs = 1;
    int vgpr = 64;
    int lds_bytes = 0;
    double base_us = 0.0;
    std::vector<int> deps;  // producer stage indices; must satisfy dep < stage_id
};

struct PartitionConfig {
    double boundary_us = 3.0;          // dispatch launch boundary cost (Linux ~3.0 us)
    double intra_wait_us = 1.0;        // in-kernel counter-wait cost inside a fused region
    double occ_sensitivity = 0.5;      // runtime sensitivity to occupancy drop
    int max_region_vgpr = 144;         // hard cap on fused region VGPR footprint
    int max_region_lds = 65536;        // hard cap on fused region LDS bytes (64 KiB)
    int hw_overtaking_bound_w = 16;    // max hardware workgroup overtaking bound w
    int resident_slots_per_gpu = 192;  // resident workgroup slots on GPU
};

// RDNA3 waves-per-SIMD occupancy step function from Packet #19 (§5A.5).
constexpr int waves_per_simd_rdna3(int vgpr) noexcept {
    if (vgpr <= 96) return 16;
    if (vgpr <= 120) return 12;
    if (vgpr <= 144) return 10;
    if (vgpr <= 168) return 9;
    if (vgpr <= 192) return 8;
    if (vgpr <= 216) return 7;
    return 6;
}

struct RegionCost {
    bool feasible = false;
    int max_vgpr = 0;
    int max_lds_bytes = 0;
    int total_grid_wgs = 0;
    double cost_us = 0.0;
    double reg_penalty_us = 0.0;
};

// Evaluates the cost and hardware feasibility of fusing stages [i, j) into one dispatch.
inline RegionCost compute_region_cost(
    const std::vector<StageSpec>& stages,
    int i,
    int j,
    const PartitionConfig& cfg,
    bool enforce_caps = true) noexcept {
    RegionCost out{};
    const int n = static_cast<int>(stages.size());
    if (i < 0 || j <= i || j > n) {
        return out;
    }

    int max_vgpr = 0;
    int max_lds = 0;
    int64_t total_wgs = 0;
    for (int k = i; k < j; ++k) {
        if (stages[static_cast<size_t>(k)].vgpr > max_vgpr) {
            max_vgpr = stages[static_cast<size_t>(k)].vgpr;
        }
        if (stages[static_cast<size_t>(k)].lds_bytes > max_lds) {
            max_lds = stages[static_cast<size_t>(k)].lds_bytes;
        }
        total_wgs += static_cast<int64_t>(stages[static_cast<size_t>(k)].grid_wgs);
    }

    out.max_vgpr = max_vgpr;
    out.max_lds_bytes = max_lds;
    out.total_grid_wgs = static_cast<int>(
        (std::min)(total_wgs, static_cast<int64_t>((std::numeric_limits<int>::max)())));

    if (enforce_caps) {
        if (max_vgpr > cfg.max_region_vgpr) {
            return out;
        }
        if (max_lds > cfg.max_region_lds) {
            return out;
        }
        if (cfg.resident_slots_per_gpu <= cfg.hw_overtaking_bound_w) {
            return out;
        }
    }

    const int reg_waves = waves_per_simd_rdna3(max_vgpr);
    double sum_stage_us = 0.0;
    double sum_penalty_us = 0.0;
    for (int k = i; k < j; ++k) {
        const StageSpec& st = stages[static_cast<size_t>(k)];
        const int st_waves = waves_per_simd_rdna3(st.vgpr);
        const double occ_ratio_minus_1 =
            (static_cast<double>(st_waves) / static_cast<double>(reg_waves)) - 1.0;
        const double penalty = st.base_us * cfg.occ_sensitivity * occ_ratio_minus_1;
        sum_stage_us += st.base_us;
        sum_penalty_us += penalty;
    }

    out.feasible = true;
    out.reg_penalty_us = sum_penalty_us;
    out.cost_us = cfg.boundary_us + static_cast<double>(j - i - 1) * cfg.intra_wait_us +
                  sum_stage_us + sum_penalty_us;
    return out;
}

struct RegionPlan {
    int start_stage = 0;   // inclusive
    int end_stage = 0;     // exclusive
    int max_vgpr = 0;
    int max_lds_bytes = 0;
    int total_grid_wgs = 0;
    double cost_us = 0.0;
    double reg_penalty_us = 0.0;
};

struct PartitionPlan {
    bool valid = false;
    bool topo_monotonic = false;
    std::string error;
    std::vector<RegionPlan> regions;
    double total_cost_us = 0.0;
    double separate_cost_us = 0.0;
    double single_dispatch_us = 0.0;
    bool single_dispatch_feasible = false;
};

// Checks that all dependency indices are in range and strictly lower than their consumer ID
// (Lean: `numbered_progress`).
inline bool check_topo_monotonic(const std::vector<StageSpec>& stages, std::string* err = nullptr) {
    const int n = static_cast<int>(stages.size());
    for (int s = 0; s < n; ++s) {
        for (int dep : stages[static_cast<size_t>(s)].deps) {
            if (dep < 0 || dep >= n) {
                if (err != nullptr) {
                    *err = "stage " + std::to_string(s) + " has out-of-range dependency " +
                           std::to_string(dep);
                }
                return false;
            }
            if (dep >= s) {
                if (err != nullptr) {
                    *err = "dependency monotonicity violated: stage " + std::to_string(s) +
                           " depends on stage " + std::to_string(dep) + " (>= " +
                           std::to_string(s) + ")";
                }
                return false;
            }
        }
    }
    return true;
}

// Exact O(N^2) dynamic program selecting dispatch cut boundaries minimizing total latency:
//   sum(stage_cost(region_vgpr)) + num_dispatches * boundary_us + num_internal_waits * intra_wait_us
// Rejects non-monotonic dependencies, regions exceeding max_region_vgpr or max_region_lds,
// and configurations failing resident_slots_per_gpu > hw_overtaking_bound_w.
inline PartitionPlan plan_numbered_regions(
    const std::vector<StageSpec>& stages,
    const PartitionConfig& cfg = PartitionConfig{}) {
    PartitionPlan plan{};

    if (!std::isfinite(cfg.boundary_us) || cfg.boundary_us < 0.0 ||
        !std::isfinite(cfg.intra_wait_us) || cfg.intra_wait_us < 0.0 ||
        !std::isfinite(cfg.occ_sensitivity) || cfg.occ_sensitivity < 0.0) {
        plan.error = "invalid negative or non-finite timing/sensitivity config";
        return plan;
    }
    if (cfg.max_region_vgpr <= 0 || cfg.max_region_lds < 0) {
        plan.error = "invalid region VGPR or LDS limit";
        return plan;
    }
    if (cfg.hw_overtaking_bound_w < 0) {
        plan.error = "invalid negative hw_overtaking_bound_w";
        return plan;
    }
    if (cfg.resident_slots_per_gpu <= cfg.hw_overtaking_bound_w) {
        plan.error = "resident_slots_per_gpu (" + std::to_string(cfg.resident_slots_per_gpu) +
                     ") must be strictly greater than hw_overtaking_bound_w (" +
                     std::to_string(cfg.hw_overtaking_bound_w) + ")";
        return plan;
    }

    const int n = static_cast<int>(stages.size());
    for (int s = 0; s < n; ++s) {
        const StageSpec& st = stages[static_cast<size_t>(s)];
        if (st.grid_wgs <= 0 || st.vgpr < 0 || st.lds_bytes < 0 ||
            !std::isfinite(st.base_us) || st.base_us < 0.0) {
            plan.error = "invalid stage parameters at stage " + std::to_string(s);
            return plan;
        }
    }

    std::string topo_err;
    if (!check_topo_monotonic(stages, &topo_err)) {
        plan.topo_monotonic = false;
        plan.error = std::move(topo_err);
        return plan;
    }
    plan.topo_monotonic = true;

    if (n == 0) {
        plan.valid = true;
        plan.single_dispatch_feasible = true;
        return plan;
    }

    // Reference baselines for comparison.
    double sep_us = 0.0;
    for (int i = 0; i < n; ++i) {
        sep_us += cfg.boundary_us + stages[static_cast<size_t>(i)].base_us;
    }
    plan.separate_cost_us = sep_us;

    const RegionCost single_rc_uncapped = compute_region_cost(stages, 0, n, cfg, false);
    const RegionCost single_rc_capped = compute_region_cost(stages, 0, n, cfg, true);
    plan.single_dispatch_us = single_rc_uncapped.cost_us;
    plan.single_dispatch_feasible = single_rc_capped.feasible;

    constexpr double kInf = 1e300;
    std::vector<double> dp(static_cast<size_t>(n + 1), kInf);
    std::vector<int> cut(static_cast<size_t>(n + 1), -1);
    std::vector<RegionCost> best_rc(static_cast<size_t>(n + 1));
    dp[0] = 0.0;

    for (int j = 1; j <= n; ++j) {
        for (int i = 0; i < j; ++i) {
            if (dp[static_cast<size_t>(i)] >= kInf * 0.5) {
                continue;
            }
            const RegionCost rc = compute_region_cost(stages, i, j, cfg, true);
            if (!rc.feasible) {
                continue;
            }
            const double cand = dp[static_cast<size_t>(i)] + rc.cost_us;
            if (cand < dp[static_cast<size_t>(j)] - 1e-12) {
                dp[static_cast<size_t>(j)] = cand;
                cut[static_cast<size_t>(j)] = i;
                best_rc[static_cast<size_t>(j)] = rc;
            }
        }
    }

    if (dp[static_cast<size_t>(n)] >= kInf * 0.5 || cut[static_cast<size_t>(n)] < 0) {
        plan.valid = false;
        plan.error = "no feasible partition satisfies max_region_vgpr/max_region_lds constraints";
        return plan;
    }

    // Reconstruct regions in forward stage order.
    std::vector<RegionPlan> rev;
    int cur = n;
    while (cur > 0) {
        const int prev = cut[static_cast<size_t>(cur)];
        const RegionCost& rc = best_rc[static_cast<size_t>(cur)];
        RegionPlan rp{};
        rp.start_stage = prev;
        rp.end_stage = cur;
        rp.max_vgpr = rc.max_vgpr;
        rp.max_lds_bytes = rc.max_lds_bytes;
        rp.total_grid_wgs = rc.total_grid_wgs;
        rp.cost_us = rc.cost_us;
        rp.reg_penalty_us = rc.reg_penalty_us;
        rev.push_back(rp);
        cur = prev;
    }
    std::reverse(rev.begin(), rev.end());

    plan.regions = std::move(rev);
    plan.total_cost_us = dp[static_cast<size_t>(n)];
    plan.valid = true;
    return plan;
}

// ---------------------------------------------------------------------------
// Deadlock Verifier (`numbered_progress` & `progress_with_overtaking`)
// ---------------------------------------------------------------------------

struct ProgressSimResult {
    bool completed = false;
    bool deadlocked = false;
    int steps = 0;
    int completed_count = 0;
    int total_groups = 0;
    int max_resident = 0;
};

// Generates a launch order where at most `overtaking_w` higher-ID groups can precede
// any given ID `g`: key(g) = g + U[0, overtaking_w] * 0.999.
// When `overtaking_w == 0`, returns strict ascending ID order [0, 1, ..., n-1].
template <typename Rng>
inline std::vector<int> make_overtaking_launch_order(int n, int overtaking_w, Rng& rng) {
    std::vector<int> order(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        order[static_cast<size_t>(i)] = i;
    }
    if (n <= 1 || overtaking_w <= 0) {
        return order;
    }
    std::uniform_int_distribution<int> dist(0, overtaking_w);
    std::vector<double> keys(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        keys[static_cast<size_t>(i)] = static_cast<double>(i) +
                                       static_cast<double>(dist(rng)) * 0.999;
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return keys[static_cast<size_t>(a)] < keys[static_cast<size_t>(b)];
    });
    return order;
}

// Simulates launching groups in `launch_order` onto `resident_slots` hardware slots.
// Each resident group holds its slot while spinning until all its dependencies complete.
// Returns `deadlocked = true` if no resident group is ready and no slot is free.
template <typename Rng>
inline ProgressSimResult simulate_dependency_graph(
    const std::vector<std::vector<int>>& deps,
    const std::vector<int>& launch_order,
    int resident_slots,
    Rng& rng) {
    ProgressSimResult res{};
    const int n = static_cast<int>(deps.size());
    res.total_groups = n;
    if (n == 0) {
        res.completed = true;
        return res;
    }
    if (resident_slots <= 0 || static_cast<int>(launch_order.size()) != n) {
        res.deadlocked = true;
        return res;
    }

    std::vector<uint8_t> done(static_cast<size_t>(n), 0);
    std::vector<int> resident;
    resident.reserve(static_cast<size_t>((std::min)(n, resident_slots)));
    std::vector<int> ready_indices;
    ready_indices.reserve(static_cast<size_t>((std::min)(n, resident_slots)));

    int next_launch = 0;
    while (res.completed_count < n) {
        while (static_cast<int>(resident.size()) < resident_slots && next_launch < n) {
            resident.push_back(launch_order[static_cast<size_t>(next_launch++)]);
        }
        if (static_cast<int>(resident.size()) > res.max_resident) {
            res.max_resident = static_cast<int>(resident.size());
        }

        ready_indices.clear();
        for (int ri = 0; ri < static_cast<int>(resident.size()); ++ri) {
            const int g = resident[static_cast<size_t>(ri)];
            if (g < 0 || g >= n) {
                res.deadlocked = true;
                return res;
            }
            bool all_ready = true;
            for (int d : deps[static_cast<size_t>(g)]) {
                if (d < 0 || d >= n || done[static_cast<size_t>(d)] == 0) {
                    all_ready = false;
                    break;
                }
            }
            if (all_ready) {
                ready_indices.push_back(ri);
            }
        }

        if (ready_indices.empty()) {
            res.deadlocked = true;
            return res;
        }

        std::uniform_int_distribution<size_t> pick(0, ready_indices.size() - 1);
        const int chosen_ri = ready_indices[pick(rng)];
        const int chosen_g = resident[static_cast<size_t>(chosen_ri)];
        resident.erase(resident.begin() + chosen_ri);
        done[static_cast<size_t>(chosen_g)] = 1;
        ++res.completed_count;
        ++res.steps;
    }

    res.completed = true;
    return res;
}

// Simulates numbered progress across every region in `plan` (dispatching regions in
// order; stages in earlier regions are guaranteed complete before later regions start).
// Within each region, stages are launched in ID order perturbed by `overtaking_w`
// (or strictly reversed if `reverse_order` is true to verify deadlock detection).
template <typename Rng>
inline ProgressSimResult simulate_numbered_progress(
    const PartitionPlan& plan,
    const std::vector<StageSpec>& stages,
    int overtaking_w,
    int resident_slots,
    Rng& rng,
    bool reverse_order = false) {
    ProgressSimResult total{};
    total.total_groups = static_cast<int>(stages.size());
    if (!plan.valid) {
        total.deadlocked = true;
        return total;
    }
    if (stages.empty()) {
        total.completed = true;
        return total;
    }

    for (const RegionPlan& rp : plan.regions) {
        const int reg_n = rp.end_stage - rp.start_stage;
        if (reg_n <= 0) {
            continue;
        }
        // Restrict dependencies to intra-region edges (prior regions already finished).
        std::vector<std::vector<int>> local_deps(static_cast<size_t>(reg_n));
        for (int k = 0; k < reg_n; ++k) {
            const int global_s = rp.start_stage + k;
            for (int d : stages[static_cast<size_t>(global_s)].deps) {
                if (d >= rp.start_stage && d < rp.end_stage) {
                    local_deps[static_cast<size_t>(k)].push_back(d - rp.start_stage);
                } else if (d >= rp.end_stage) {
                    // Forward/reversed dependency inside or beyond the region.
                    total.deadlocked = true;
                    return total;
                }
            }
        }

        std::vector<int> order;
        if (reverse_order) {
            order.resize(static_cast<size_t>(reg_n));
            for (int k = 0; k < reg_n; ++k) {
                order[static_cast<size_t>(k)] = reg_n - 1 - k;
            }
        } else {
            order = make_overtaking_launch_order(reg_n, overtaking_w, rng);
        }

        const ProgressSimResult r =
            simulate_dependency_graph(local_deps, order, resident_slots, rng);
        total.steps += r.steps;
        total.completed_count += r.completed_count;
        if (r.max_resident > total.max_resident) {
            total.max_resident = r.max_resident;
        }
        if (r.deadlocked || !r.completed) {
            total.deadlocked = true;
            total.completed = false;
            return total;
        }
    }

    total.completed = true;
    return total;
}

// Convenience overload simulating a raw dependency graph with overtaking `overtaking_w`.
template <typename Rng>
inline ProgressSimResult simulate_numbered_progress(
    const std::vector<std::vector<int>>& deps,
    int overtaking_w,
    int resident_slots,
    Rng& rng,
    bool reverse_order = false) {
    const int n = static_cast<int>(deps.size());
    std::vector<int> order;
    if (reverse_order) {
        order.resize(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            order[static_cast<size_t>(i)] = n - 1 - i;
        }
    } else {
        order = make_overtaking_launch_order(n, overtaking_w, rng);
    }
    return simulate_dependency_graph(deps, order, resident_slots, rng);
}

}  // namespace hf::nemochonk::lazy_norm
