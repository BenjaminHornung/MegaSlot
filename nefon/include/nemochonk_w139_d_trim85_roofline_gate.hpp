#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace hf::nemochonk::w139d {

// ---------------------------------------------------------------------------
// Wave-139-D / CONTRACT_19 (default OFF, 0 B XTX VRAM, 0% GPU).
// Foundation: W138-F trim-85% / <0.5% overhead gate + B=4 6.2 GB/s PCIe x4
// roofline + Cloud Spot Young/Daly fault-tree gate.
// Pure C++20, zero external deps, fail-closed on NaN/Inf/out-of-range.
// Python parity reference:
//   /home/hornung/AI/nemochonk-lab/nemochonk_torch/
//     core_v8_spot_faulttree_youngdaly_and_spine_guard.py
// ---------------------------------------------------------------------------

inline constexpr std::uint64_t kMiB = 1ull << 20;

// ---- Pillar 1 (spot / Young-Daly) constants [C]/[M] ----
inline constexpr int JAN1_CAP_CENTS = 3000;
inline constexpr int JAN17_CAP_CENTS = 4590;
inline constexpr int SAFE_BOX_S1_CENTS = 2200;
inline constexpr int SAFE_BOX_S2_CENTS = 3800;
inline constexpr double P_BOTH_GATE = 0.95;
inline constexpr double H100_USD_PER_HR = 4.29;
inline constexpr double SPOT_MULT_DEFAULT = 0.50;
inline constexpr double SPOT_USD_PER_HR = H100_USD_PER_HR * SPOT_MULT_DEFAULT; // 2.145
inline constexpr int ST06_LEDGER_CENTS = 1820;
inline constexpr int ST06_DAG_CENTS = 1620;
inline constexpr int MAX_ATTEMPTS = 3;
inline constexpr double LAMBDA_CRIT_BOUNDARY_ONLY = 0.0074;
inline constexpr double LAMBDA_CRIT_INTRASTAGE = 0.8047;
inline constexpr double LAMBDA_CRIT_ONDEMAND_ST06 = 1.9844;
inline constexpr double T_CKPT_SAFE_MAX_S = 45.0;
inline constexpr double HIGH_HAZARD_LAMBDA_PER_HR = 0.40;
inline constexpr double BOUNDARY_ONLY_KILL_LAMBDA = 0.01;
inline constexpr double SPOT_BOX_WORK_FRACTION = 0.82;
inline constexpr std::string_view MODE_BOUNDARY_ONLY = "boundary_only";
inline constexpr std::string_view MODE_INTRA_STAGE_YOUNG_DALY = "intra_stage_young_daly";
inline constexpr std::string_view MODE_INTRA_STAGE_ONDEMAND_ST06 = "intra_stage_ondemand_st06";
inline constexpr double LAMBDA_MAX_PER_HR = 100.0;
inline constexpr double T_CKPT_MIN_S = 0.1;
inline constexpr double T_CKPT_MAX_S = 86400.0;
inline constexpr double STAGE_WALL_MAX_HR = 87600.0;
inline constexpr int MAX_SIM_ITERATIONS = 50000;

// ---- Pillar 2 (W138-C/F cliff gate + B=4 roofline) constants [C]/[M]/[H] ----
inline constexpr double EVICT_PER_MIN = 25.69;
inline constexpr double KIB_PER_EVICT = 38.76;
inline constexpr double DRIFT_MIB_PER_MIN = 0.9725;
inline constexpr double F_CLEAN_MIB = 51.5;
inline constexpr double HORIZON_MIN = 1440.0;
inline constexpr double R_EVICT_DEFAULT = 4.0;
inline constexpr double R_EVICT_CONSERVATIVE = 1.0;
inline constexpr double ETA_TRIM_GATE = 0.853;
inline constexpr double TRIM_OVERHEAD_GATE = 0.005;
inline constexpr std::uint64_t ROUTED_BYTES = 20373946368ULL; // 20,373,946,368
inline constexpr double ROUTED_GIB = 18.97;
inline constexpr std::uint64_t NON_ROUTED_BYTES = 4257562720ULL;
inline constexpr int N_EXPERTS = 512;
inline constexpr int SHARED_EXPERT_COUNT = 1;
inline constexpr int TOP_K_DEFAULT = 10;
inline constexpr int B_BATCH = 4;
inline constexpr int K_MTP_DEFAULT = 2;
inline constexpr double ALPHA_MTP_DEFAULT = 0.85;
inline constexpr double L3_TOP62_HIT_DEFAULT = 0.4764;
inline constexpr double GDDR6_GB_S = 960.0;
inline constexpr double MALL_GB_S = 1920.0;
inline constexpr double XTX_TFLOPS = 61.6;
inline constexpr double COMPUTE_UTIL = 0.5;
inline constexpr double ACTIVE_PARAMS = 7.0e9;
inline constexpr int LAUNCHES_PER_STEP = 898;
inline constexpr double LAUNCH_US = 3.0;
inline constexpr double PCIE_REPO_GB_S = 6.2;
inline constexpr double PCIE_MISSION_GB_S = 25.0;
inline constexpr double KV_B_PER_POS_SOLVER = 656.0;
inline constexpr double KV_B_PER_POS_AGENTS = 2624.0;
inline constexpr double AGG_TOK_S_GATE = 220.0;
inline constexpr int CTX_MAX_INPUT = 1000000000;

struct W139DError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct InvalidInputError : W139DError {
    using W139DError::W139DError;
};

namespace detail {

[[nodiscard]] inline bool is_finite_number(double v) noexcept {
    return std::isfinite(v) != 0;
}

[[nodiscard]] inline double require_finite_number(
        double value, const char* name,
        bool has_lo, double lo,
        bool has_hi, double hi) {
    if (!is_finite_number(value)) {
        throw InvalidInputError(std::string(name) + " must be a finite number");
    }
    if (has_lo && value < lo) {
        throw InvalidInputError(std::string(name) + " out of range (low)");
    }
    if (has_hi && value > hi) {
        throw InvalidInputError(std::string(name) + " out of range (high)");
    }
    return value;
}

[[nodiscard]] inline double require_finite(double value, const char* name) {
    return require_finite_number(value, name, false, 0.0, false, 0.0);
}

[[nodiscard]] inline double require_finite_lo(double value, const char* name, double lo) {
    return require_finite_number(value, name, true, lo, false, 0.0);
}

[[nodiscard]] inline double require_finite_lo_hi(double value, const char* name, double lo, double hi) {
    return require_finite_number(value, name, true, lo, true, hi);
}

[[nodiscard]] inline int require_int_range(int value, const char* name, int lo, int hi) {
    if (value < lo || value > hi) {
        throw InvalidInputError(std::string(name) + " out of range");
    }
    return value;
}

[[nodiscard]] inline std::int64_t require_i64_range(std::int64_t value, const char* name,
                                                     std::int64_t lo, std::int64_t hi) {
    if (value < lo || value > hi) {
        throw InvalidInputError(std::string(name) + " out of range");
    }
    return value;
}

[[nodiscard]] inline std::uint64_t require_u64_range(std::uint64_t value, const char* name,
                                                      std::uint64_t lo, std::uint64_t hi) {
    if (value < lo || value > hi) {
        throw InvalidInputError(std::string(name) + " out of range");
    }
    return value;
}

[[nodiscard]] inline double require_derived_finite(double value, const char* name) {
    if (!std::isfinite(value)) {
        throw InvalidInputError(std::string(name) + " derived non-finite");
    }
    return value;
}

[[nodiscard]] inline bool is_known_spot_mode(std::string_view mode) noexcept {
    return mode == MODE_BOUNDARY_ONLY ||
           mode == MODE_INTRA_STAGE_YOUNG_DALY ||
           mode == MODE_INTRA_STAGE_ONDEMAND_ST06;
}

[[nodiscard]] inline bool is_known_claimed_verdict(std::string_view v) noexcept {
    return v == "GO" || v == "COND_GO" || v == "PROVEN_24H_STABLE" || v == "KILL";
}

} // namespace detail
namespace detail {

// Python-compatible MT19937 (matches CPython random.Random for integer seeds).
// CPython seeds integer seeds via init_by_array over 32-bit little-endian words.
class PyRandom {
public:
    static constexpr int N = 624;
    static constexpr int M = 397;
    static constexpr std::uint32_t MATRIX_A = 0x9908b0dfUL;
    static constexpr std::uint32_t UPPER_MASK = 0x80000000UL;
    static constexpr std::uint32_t LOWER_MASK = 0x7fffffffUL;

    explicit PyRandom(std::uint64_t seed) {
        seed_from_u64(seed);
    }

    // CPython random() -> [0,1) 53-bit precision (genrand_res53).
    double random() {
        const std::uint32_t a = genrand_uint32() >> 5;
        const std::uint32_t b = genrand_uint32() >> 6;
        return (static_cast<double>(a) * 67108864.0 + static_cast<double>(b))
               * (1.0 / 9007199254740992.0);
    }

    // CPython expovariate(lambd) = -log(1.0 - random()) / lambd.
    double expovariate(double lambd) {
        const double u = random();
        return -std::log(1.0 - u) / lambd;
    }

private:
    std::uint32_t mt_[N];
    int mti_ = N + 1;

    void init_genrand(std::uint32_t s) {
        mt_[0] = s;
        for (int i = 1; i < N; ++i) {
            const std::uint32_t prev = mt_[i - 1];
            mt_[i] = (1812433253UL * (prev ^ (prev >> 30)) + static_cast<std::uint32_t>(i));
        }
        mti_ = N;
    }

    void init_by_array(const std::uint32_t* init_key, int key_length) {
        init_genrand(19650218UL);
        int i = 1;
        int j = 0;
        int k = (N > key_length ? N : key_length);
        for (; k > 0; --k) {
            const std::uint32_t prev = mt_[i - 1];
            mt_[i] = ((mt_[i] ^ ((prev ^ (prev >> 30)) * 1664525UL))
                      + init_key[j] + static_cast<std::uint32_t>(j));
            // mt_[i] is already 32-bit (uint32_t arithmetic wraps in C++).
            ++i;
            ++j;
            if (i >= N) {
                mt_[0] = mt_[N - 1];
                i = 1;
            }
            if (j >= key_length) {
                j = 0;
            }
        }
        for (k = N - 1; k > 0; --k) {
            const std::uint32_t prev = mt_[i - 1];
            mt_[i] = ((mt_[i] ^ ((prev ^ (prev >> 30)) * 1566083941UL))
                      - static_cast<std::uint32_t>(i));
            ++i;
            if (i >= N) {
                mt_[0] = mt_[N - 1];
                i = 1;
            }
        }
        mt_[0] = 0x80000000UL;
    }

    void seed_from_u64(std::uint64_t seed) {
        // CPython: integer seed -> abs value, then 32-bit little-endian words.
        // keyused = max(1, (bit_length + 31) / 32)
        if (seed == 0) {
            const std::uint32_t key[1] = {0U};
            init_by_array(key, 1);
            return;
        }
        std::uint32_t words[2] = {0U, 0U};
        int key_length = 0;
        std::uint64_t tmp = seed;
        while (tmp != 0 && key_length < 2) {
            words[key_length] = static_cast<std::uint32_t>(tmp & 0xFFFFFFFFULL);
            tmp >>= 32;
            ++key_length;
        }
        if (key_length <= 0) key_length = 1;
        init_by_array(words, key_length);
    }

    std::uint32_t genrand_uint32() {
        std::uint32_t y;
        static const std::uint32_t mag01[2] = {0x0UL, MATRIX_A};
        if (mti_ >= N) {
            int kk = 0;
            for (kk = 0; kk < N - M; ++kk) {
                y = (mt_[kk] & UPPER_MASK) | (mt_[kk + 1] & LOWER_MASK);
                mt_[kk] = mt_[kk + M] ^ (y >> 1) ^ mag01[y & 0x1UL];
            }
            for (; kk < N - 1; ++kk) {
                y = (mt_[kk] & UPPER_MASK) | (mt_[kk + 1] & LOWER_MASK);
                mt_[kk] = mt_[kk + (M - N)] ^ (y >> 1) ^ mag01[y & 0x1UL];
            }
            y = (mt_[N - 1] & UPPER_MASK) | (mt_[0] & LOWER_MASK);
            mt_[N - 1] = mt_[M - 1] ^ (y >> 1) ^ mag01[y & 0x1UL];
            mti_ = 0;
        }
        y = mt_[mti_++];
        // Tempering
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9d2c5680UL;
        y ^= (y << 15) & 0xefc60000UL;
        y ^= (y >> 18);
        return y;
    }
};

} // namespace detail

// ---------------------------------------------------------------------------
// Pillar 2a — W138-C GraphKey collapse + W138-F 24h zero-cliff gate.
// ---------------------------------------------------------------------------

struct W138CliffGateInput {
    // Required by Python contract.
    bool has_trim_enabled = false;
    bool trim_enabled = false;
    bool has_eta_trim = false;
    double eta_trim = 0.0;

    // Optional with Python defaults.
    double r_evict = R_EVICT_DEFAULT;
    double c_trim_s = 0.010;
    double interval_min = 5.0;
    bool hardware_24h_soak_measured = false;
    std::string claimed_verdict = "COND_GO";
    double f_clean_mib = F_CLEAN_MIB;
    double drift_mib_per_min = DRIFT_MIB_PER_MIN;
    double horizon_min = HORIZON_MIN;
};

struct W138CliffGateResult {
    bool trim_enabled = false;
    double eta_trim = 0.0;
    double r_evict = 0.0;
    double c_trim_s = 0.0;
    double interval_min = 0.0;
    bool hardware_24h_soak_measured = false;
    std::string claimed_verdict;
    double f_clean_mib = 0.0;
    double drift_mib_per_min = 0.0;
    double horizon_min = 0.0;
    double effective_drift_mib_per_min = 0.0;
    double cliff_min_no_trim = 0.0;
    double drift_24h_no_trim_mib = 0.0;
    double residual_24h_mib = 0.0;
    double margin_mib = 0.0;
    double eta_trim_required = 0.0;
    double eta_trim_gate = 0.0;
    double overhead_fraction = 0.0;
    double overhead_gate = 0.0;
    bool gates_passed = false;
    std::string verdict;
    std::string reason;
};

namespace detail {

[[nodiscard]] inline std::pair<std::string, std::string> cliff_verdict(
        bool trim_enabled,
        double eta_trim,
        double residual_mib,
        double f_clean_mib,
        double overhead_fraction,
        std::string_view claimed_verdict,
        bool soak_measured,
        double r_evict = R_EVICT_DEFAULT,
        double horizon_min = HORIZON_MIN) {
    if (!trim_enabled) {
        return {"KILL", "W138F_TRIM_DISABLED_CLIFF_N76_INV16"};
    }
    if (eta_trim < ETA_TRIM_GATE) {
        return {"KILL", "W138F_ETA_TRIM_BELOW_85_3_GATE_N76_INV16"};
    }
    if (r_evict > R_EVICT_DEFAULT) {
        return {"KILL", "W138F_R_EVICT_ABOVE_PHYSICAL_MAX_N76_INV16"};
    }
    if (f_clean_mib > F_CLEAN_MIB) {
        return {"KILL", "W138F_F_CLEAN_ABOVE_PHYSICAL_MAX_N76_INV16"};
    }
    if (horizon_min < HORIZON_MIN) {
        return {"KILL", "W138F_HORIZON_BELOW_24H_GATE_N76_INV16"};
    }
    if (residual_mib > f_clean_mib) {
        return {"KILL", "W138F_24H_RESIDUAL_EXCEEDS_F_CLEAN_N76_INV16"};
    }
    if (overhead_fraction >= TRIM_OVERHEAD_GATE) {
        return {"KILL", "W138F_TRIM_OVERHEAD_GE_0_5_PCT_N76_INV16"};
    }
    const bool claimed_go_or_proven =
        (claimed_verdict == "GO" || claimed_verdict == "PROVEN_24H_STABLE");
    if (claimed_go_or_proven && !soak_measured) {
        return {"KILL", "W138_24H_SOAK_HONESTY_GATE_N76_INV16"};
    }
    if (claimed_verdict == "KILL") {
        return {"KILL", "W138F_CALLER_CLAIMED_KILL_HONORED_N76_INV16"};
    }
    if (soak_measured) {
        return {"GO", "W138_24H_SOAK_MEASURED_GO_N76_INV16"};
    }
    return {"COND_GO", "W138_COND_GO_PENDING_24H_HARDWARE_SOAK_N76_INV16"};
}

} // namespace detail

[[nodiscard]] inline W138CliffGateResult evaluate_w138_24h_cliff_gate(
        const W138CliffGateInput& input) {
    if (!input.has_trim_enabled) {
        throw InvalidInputError("config requires trim_enabled");
    }
    if (!input.has_eta_trim) {
        throw InvalidInputError("config requires eta_trim");
    }

    const bool trim_enabled = input.trim_enabled;
    const double eta_trim =
        detail::require_finite_lo_hi(input.eta_trim, "eta_trim", 0.0, 1.0);
    const double r_evict =
        detail::require_finite_lo_hi(input.r_evict, "r_evict", 1e-9, 1e6);
    const double c_trim_s =
        detail::require_finite_lo_hi(input.c_trim_s, "c_trim_s", 0.0, 86400.0);
    const double interval_min =
        detail::require_finite_lo_hi(input.interval_min, "interval_min", 1e-9, 1e6);
    const bool soak = input.hardware_24h_soak_measured;
    const std::string claimed = input.claimed_verdict;
    if (!detail::is_known_claimed_verdict(claimed)) {
        throw InvalidInputError("unknown claimed_verdict");
    }
    const double f_clean =
        detail::require_finite_lo_hi(input.f_clean_mib, "f_clean_mib", 1e-9, 1e6);
    const double drift =
        detail::require_finite_lo_hi(input.drift_mib_per_min, "drift_mib_per_min", 1e-12, 1e6);
    const double horizon =
        detail::require_finite_lo_hi(input.horizon_min, "horizon_min", 1e-9, 1e9);

    const double eff_drift = detail::require_derived_finite(drift / r_evict, "effective_drift");
    const double cliff_min = detail::require_derived_finite(f_clean / eff_drift, "cliff_min_no_trim");
    const double drift_24h = detail::require_derived_finite(eff_drift * horizon, "drift_24h_no_trim_mib");
    const double residual = detail::require_derived_finite(drift_24h * (1.0 - eta_trim), "residual_24h_mib");
    const double margin = detail::require_derived_finite(f_clean - residual, "margin_mib");
    const double eta_required = detail::require_derived_finite(1.0 - f_clean / drift_24h, "eta_trim_required");
    const double overhead = detail::require_derived_finite(c_trim_s / (60.0 * interval_min), "overhead_fraction");

    const auto [verdict, reason] = detail::cliff_verdict(
        trim_enabled, eta_trim, residual, f_clean, overhead, claimed, soak, r_evict, horizon);

    W138CliffGateResult out;
    out.trim_enabled = trim_enabled;
    out.eta_trim = eta_trim;
    out.r_evict = r_evict;
    out.c_trim_s = c_trim_s;
    out.interval_min = interval_min;
    out.hardware_24h_soak_measured = soak;
    out.claimed_verdict = claimed;
    out.f_clean_mib = f_clean;
    out.drift_mib_per_min = drift;
    out.horizon_min = horizon;
    out.effective_drift_mib_per_min = eff_drift;
    out.cliff_min_no_trim = cliff_min;
    out.drift_24h_no_trim_mib = drift_24h;
    out.residual_24h_mib = residual;
    out.margin_mib = margin;
    out.eta_trim_required = eta_required;
    out.eta_trim_gate = ETA_TRIM_GATE;
    out.overhead_fraction = overhead;
    out.overhead_gate = TRIM_OVERHEAD_GATE;
    out.gates_passed = (verdict != "KILL");
    out.verdict = verdict;
    out.reason = reason;
    return out;
}

// ---------------------------------------------------------------------------
// Pillar 2b — W138 B=4 roofline (exact step-time breakdown).
// ---------------------------------------------------------------------------

struct W138RooflineResult {
    int ctx_tokens = 0;
    double pcie_gb_s = 0.0;
    double kv_bytes_per_pos = 0.0;
    int k_mtp = 0;
    int top_k = 0;
    double alpha_mtp = 0.0;
    double l3_top62_hit = 0.0;
    int batch_size = 0;
    double routed_gib = 0.0;
    double weight_bytes_per_step = 0.0;
    double gddr6_ms = 0.0;
    double mall_ms = 0.0;
    double compute_ms = 0.0;
    double pcie_kv_ms = 0.0;
    double launch_ms = 0.0;
    double t_step_ms = 0.0;
    double agg_tok_s = 0.0;
    double agg_tok_s_gate = 0.0;
    bool gate_passed = false;
    std::string bottleneck;
    int ctx_max_tokens_for_gate = 0;
    double pcie_repo_default_gb_s = 0.0;
    bool uses_mission_pcie = false;
    std::string kv_reading;
    std::string verdict;
    std::string reason;
};

[[nodiscard]] inline W138RooflineResult evaluate_w138_b4_roofline(
        int ctx_tokens,
        double pcie_gb_s,
        double kv_bytes_per_pos,
        int k_mtp = K_MTP_DEFAULT,
        int top_k = TOP_K_DEFAULT,
        double alpha_mtp = ALPHA_MTP_DEFAULT,
        double l3_top62_hit = L3_TOP62_HIT_DEFAULT) {
    const int ctx = detail::require_int_range(ctx_tokens, "ctx_tokens", 1, CTX_MAX_INPUT);
    const double pcie = detail::require_finite_lo_hi(pcie_gb_s, "pcie_gb_s", 1e-9, 1e6);
    const double kv = detail::require_finite_lo_hi(kv_bytes_per_pos, "kv_bytes_per_pos", 1e-9, 1e9);
    const int k_mtp_v = detail::require_int_range(k_mtp, "k_mtp", 0, 16);
    const int top_k_v = detail::require_int_range(top_k, "top_k", 1, N_EXPERTS);
    const double alpha = detail::require_finite_lo_hi(alpha_mtp, "alpha_mtp", 0.0, 1.0);
    const double l3 = detail::require_finite_lo_hi(l3_top62_hit, "l3_top62_hit", 0.0, 1.0);

    const int batch = B_BATCH;
    const int tokens_per_step = batch * (1 + k_mtp_v);
    const int experts_read = top_k_v + SHARED_EXPERT_COUNT;
    const double weight_bytes = detail::require_derived_finite(
        static_cast<double>(ROUTED_BYTES) * (static_cast<double>(experts_read) / static_cast<double>(N_EXPERTS))
        * static_cast<double>(batch) * static_cast<double>(1 + k_mtp_v),
        "weight_bytes_per_step");
    const double gddr6_ms = detail::require_derived_finite(
        weight_bytes / (GDDR6_GB_S * 1e9) * 1000.0, "gddr6_ms");
    const double mall_ms = detail::require_derived_finite(
        weight_bytes * l3 / (MALL_GB_S * 1e9) * 1000.0, "mall_ms");
    const double compute_ms = detail::require_derived_finite(
        2.0 * ACTIVE_PARAMS * static_cast<double>(batch) * (1.0 + static_cast<double>(k_mtp_v) * alpha)
        / (XTX_TFLOPS * 1e12 * COMPUTE_UTIL) * 1000.0,
        "compute_ms");
    const double pcie_kv_ms = detail::require_derived_finite(
        static_cast<double>(ctx) * kv * static_cast<double>(batch) / (pcie * 1e9) * 1000.0,
        "pcie_kv_ms");
    const double launch_ms = static_cast<double>(LAUNCHES_PER_STEP) * LAUNCH_US / 1000.0;
    const double mem_sum = detail::require_derived_finite(
        gddr6_ms + mall_ms + pcie_kv_ms + launch_ms, "mem_sum_ms");
    const double t_step_ms = std::max(mem_sum, compute_ms);
    const double agg_tok_s = detail::require_derived_finite(
        static_cast<double>(tokens_per_step) / (t_step_ms / 1000.0), "agg_tok_s");
    const bool gate_passed = (agg_tok_s >= AGG_TOK_S_GATE);

    // Bottleneck: strict >, first wins ties (matches Python).
    std::string bottleneck = "gddr6_ms";
    double bottleneck_v = gddr6_ms;
    auto consider = [&](const char* name, double v) {
        if (v > bottleneck_v) {
            bottleneck = name;
            bottleneck_v = v;
        }
    };
    consider("mall_ms", mall_ms);
    consider("compute_ms", compute_ms);
    consider("pcie_kv_ms", pcie_kv_ms);
    consider("launch_ms", launch_ms);

    // Largest context whose step time still meets the agg tok/s gate.
    const double budget_ms = static_cast<double>(tokens_per_step) / AGG_TOK_S_GATE * 1000.0;
    const double fixed_ms = gddr6_ms + mall_ms + launch_ms;
    int ctx_max = 0;
    if (!(compute_ms >= budget_ms || fixed_ms >= budget_ms)) {
        const double pcie_budget_ms = budget_ms - fixed_ms;
        const double ctx_max_d = pcie_budget_ms / 1000.0 * pcie * 1e9 / (kv * static_cast<double>(batch));
        std::int64_t ctx_max_i64 = static_cast<std::int64_t>(std::floor(ctx_max_d));
        if (ctx_max_i64 < 0) ctx_max_i64 = 0;
        if (ctx_max_i64 > CTX_MAX_INPUT) ctx_max_i64 = CTX_MAX_INPUT;
        ctx_max = static_cast<int>(ctx_max_i64);

        auto step_ms_at = [&](int c) -> double {
            return std::max(fixed_ms + static_cast<double>(c) * kv * static_cast<double>(batch) / (pcie * 1e9) * 1000.0,
                            compute_ms);
        };

        int guard = 0;
        while ((ctx_max < CTX_MAX_INPUT) && (step_ms_at(ctx_max + 1) <= budget_ms) && (guard < 64)) {
            ++ctx_max;
            ++guard;
        }
        guard = 0;
        while ((ctx_max > 0) && (step_ms_at(ctx_max) > budget_ms) && (guard < 64)) {
            --ctx_max;
            ++guard;
        }
    }

    std::string kv_reading;
    if (kv == KV_B_PER_POS_SOLVER) {
        kv_reading = "solver_656";
    } else if (kv == KV_B_PER_POS_AGENTS) {
        kv_reading = "agents_2624";
    } else {
        kv_reading = "custom";
    }

    W138RooflineResult out;
    out.ctx_tokens = ctx;
    out.pcie_gb_s = pcie;
    out.kv_bytes_per_pos = kv;
    out.k_mtp = k_mtp_v;
    out.top_k = top_k_v;
    out.alpha_mtp = alpha;
    out.l3_top62_hit = l3;
    out.batch_size = batch;
    out.routed_gib = ROUTED_GIB;
    out.weight_bytes_per_step = weight_bytes;
    out.gddr6_ms = gddr6_ms;
    out.mall_ms = mall_ms;
    out.compute_ms = compute_ms;
    out.pcie_kv_ms = pcie_kv_ms;
    out.launch_ms = launch_ms;
    out.t_step_ms = t_step_ms;
    out.agg_tok_s = agg_tok_s;
    out.agg_tok_s_gate = AGG_TOK_S_GATE;
    out.gate_passed = gate_passed;
    out.bottleneck = bottleneck;
    out.ctx_max_tokens_for_gate = ctx_max;
    out.pcie_repo_default_gb_s = PCIE_REPO_GB_S;
    out.uses_mission_pcie = (pcie == PCIE_MISSION_GB_S);
    out.kv_reading = kv_reading;
    out.verdict = gate_passed ? "GO" : "KILL";
    out.reason = gate_passed
        ? "AGG_TOK_S_GE_220_GATE_PASS_N76_INV16"
        : "AGG_TOK_S_BELOW_220_GATE_KILL_N76_INV16";
    return out;
}

// ---------------------------------------------------------------------------
// Pillar 1 — Young/Daly intra-stage checkpoint cadence + spot fault-tree.
// ---------------------------------------------------------------------------

struct YoungDalyCadence {
    double lambda_per_hr = 0.0;
    double t_ckpt_s = 0.0;
    double stage_wall_hr = 0.0;
    bool intra_stage_ckpt_required = false;
    std::optional<double> tau_star_s;
    std::optional<double> tau_star_min;
    int n_ckpts = 0;
    double ckpt_overhead_fraction = 0.0;
    double expected_preemption_waste_fraction = 0.0;
    bool t_ckpt_safe = false;
    bool high_hazard = false;
};

[[nodiscard]] inline YoungDalyCadence compute_young_daly_cadence(
        double lambda_per_hr,
        double t_ckpt_s,
        double stage_wall_hr) {
    const double lam = detail::require_finite_lo_hi(lambda_per_hr, "lambda_per_hr", 0.0, LAMBDA_MAX_PER_HR);
    const double t_ckpt = detail::require_finite_lo_hi(t_ckpt_s, "t_ckpt_s", T_CKPT_MIN_S, T_CKPT_MAX_S);
    const double wall = detail::require_finite_lo_hi(stage_wall_hr, "stage_wall_hr", 1e-9, STAGE_WALL_MAX_HR);
    const bool high_hazard = (lam >= HIGH_HAZARD_LAMBDA_PER_HR);
    const bool t_ckpt_safe = ((!high_hazard) || (t_ckpt <= T_CKPT_SAFE_MAX_S));

    if (lam > 0.0) {
        // tau_star_s = sqrt(2.0 * t_ckpt_s * 3600.0 / lambda_per_hr)
        const double tau = detail::require_derived_finite(
            std::sqrt(2.0 * t_ckpt * 3600.0 / lam), "tau_star_s");
        const double wall_s = detail::require_derived_finite(wall * 3600.0, "stage_wall_s");
        const double ratio = detail::require_derived_finite(wall_s / tau, "n_ckpts ratio");
        const double n_ckpts_d = std::ceil(ratio);
        if (!std::isfinite(n_ckpts_d) || n_ckpts_d < 0.0 || n_ckpts_d > static_cast<double>(std::numeric_limits<int>::max())) {
            throw InvalidInputError("n_ckpts derivation overflowed");
        }
        const int n_ckpts = static_cast<int>(n_ckpts_d);
        const double overhead = detail::require_derived_finite(t_ckpt / tau, "ckpt_overhead_fraction");
        const double waste = detail::require_derived_finite(lam * tau / 7200.0,
                                                            "expected_preemption_waste_fraction");

        YoungDalyCadence out;
        out.lambda_per_hr = lam;
        out.t_ckpt_s = t_ckpt;
        out.stage_wall_hr = wall;
        out.intra_stage_ckpt_required = true;
        out.tau_star_s = tau;
        out.tau_star_min = tau / 60.0;
        out.n_ckpts = n_ckpts;
        out.ckpt_overhead_fraction = overhead;
        out.expected_preemption_waste_fraction = waste;
        out.t_ckpt_safe = t_ckpt_safe;
        out.high_hazard = high_hazard;
        return out;
    }

    YoungDalyCadence out;
    out.lambda_per_hr = lam;
    out.t_ckpt_s = t_ckpt;
    out.stage_wall_hr = wall;
    out.intra_stage_ckpt_required = false;
    out.tau_star_s = std::nullopt;
    out.tau_star_min = std::nullopt;
    out.n_ckpts = 0;
    out.ckpt_overhead_fraction = 0.0;
    out.expected_preemption_waste_fraction = 0.0;
    out.t_ckpt_safe = t_ckpt_safe;
    out.high_hazard = high_hazard;
    return out;
}

struct SpotCheckpointPolicyResult {
    std::string mode;
    double lambda_per_hr = 0.0;
    double t_ckpt_s = 0.0;
    double t_boot_s = 0.0;
    int s1_cents = 0;
    int s2_cents = 0;
    int st06_cents = 0;
    int n_samples = 0;
    std::int64_t seed = 0;
    std::optional<double> tau_star_s;
    int n_ckpts_wave1 = 0;
    int n_ckpts_wave2 = 0;
    double p_wave1 = 0.0;
    double p_wave2 = 0.0;
    double p_both = 0.0;
    double p_both_gate = 0.0;
    bool gate_passed = false;
    double expected_waste_usd = 0.0;
    double lambda_crit_reference = 0.0;
    bool t_ckpt_safe = false;
    std::string verdict;
    std::string reason;
};

namespace detail {

struct SimWaveResult {
    bool ok = false;
    double waste_s = 0.0;
    double billed_s = 0.0;
};

[[nodiscard]] inline SimWaveResult sim_wave_boundary_only(
        PyRandom& rng,
        double lam_per_s,
        double t_boot_s,
        double work_s,
        double box_s) {
    double billed = 0.0;
    double waste = 0.0;
    for (int attempt = 0; attempt < MAX_ATTEMPTS; ++attempt) {
        billed += t_boot_s;
        if (billed > box_s) {
            return {false, waste, billed};
        }
        if (lam_per_s <= 0.0) {
            billed += work_s;
            return {(billed <= box_s), waste, billed};
        }
        const double t_pre = rng.expovariate(lam_per_s);
        if (t_pre >= work_s) {
            billed += work_s;
            return {(billed <= box_s), waste, billed};
        }
        billed += t_pre;
        waste += t_pre;
        if (billed > box_s) {
            return {false, waste, billed};
        }
    }
    return {false, waste, billed};
}

[[nodiscard]] inline SimWaveResult sim_wave_intra_stage(
        PyRandom& rng,
        std::string_view mode,
        double lam_per_s,
        const std::optional<double>& tau_star_s,
        double t_ckpt_s,
        double t_boot_s,
        double work_s,
        double box_s,
        int jan_cap_cents,
        double spot_cps,
        double od_cps) {
    double billed = t_boot_s;
    double waste = 0.0;
    double pos = 0.0;      // work position (seconds of useful work done)
    double secured = 0.0;  // work position of the last completed checkpoint
    int iterations = 0;
    const bool ondemand = (mode == MODE_INTRA_STAGE_ONDEMAND_ST06);

    auto cost_cents = [&](double billed_s) -> double {
        const double spot_part = spot_cps * std::min(billed_s, box_s);
        const double od_part = od_cps * std::max(0.0, billed_s - box_s);
        return spot_part + od_part;
    };

    while (pos < work_s) {
        ++iterations;
        if (iterations > MAX_SIM_ITERATIONS) {
            return {false, waste, billed}; // fail-closed on pathological input
        }
        if (ondemand && billed > box_s) {
            // Spot box exhausted: finish the remaining work on on-demand.
            billed += (work_s - pos) + t_boot_s;
            return {(cost_cents(billed) <= static_cast<double>(jan_cap_cents)), waste, billed};
        }
        const double remaining = work_s - pos;
        if (lam_per_s <= 0.0 || !tau_star_s.has_value()) {
            billed += remaining;
            pos = work_s;
            break;
        }
        const double tau_s = *tau_star_s;
        const double to_ckpt = tau_s - (pos - secured);
        const double d_work = (to_ckpt < remaining) ? to_ckpt : remaining;
        const bool final_segment = (d_work >= remaining);
        const double t_pre = rng.expovariate(lam_per_s);
        if (t_pre < d_work) {
            // Preemption during the work segment: lose un-checkpointed work.
            billed += t_pre;
            waste += (pos + t_pre) - secured;
            pos = secured;
            billed += t_boot_s;
            if (!ondemand && billed > box_s) {
                return {false, waste, billed};
            }
            continue;
        }
        billed += d_work;
        pos += d_work;
        if (final_segment) {
            break;
        }
        // Checkpoint I/O window (hazard-exposed, fail-closed if interrupted).
        const double t_pre2 = rng.expovariate(lam_per_s);
        if (t_pre2 < t_ckpt_s) {
            billed += t_pre2;
            waste += pos - secured;
            pos = secured;
            billed += t_boot_s;
            if (!ondemand && billed > box_s) {
                return {false, waste, billed};
            }
            continue;
        }
        billed += t_ckpt_s;
        secured = pos;
        if (!ondemand && billed > box_s) {
            return {false, waste, billed};
        }
    }
    if (ondemand) {
        return {(cost_cents(billed) <= static_cast<double>(jan_cap_cents)), waste, billed};
    }
    return {(billed <= box_s), waste, billed};
}

struct SpotWaveParams {
    double box_s = 0.0;
    double work_s = 0.0;
};

[[nodiscard]] inline SpotWaveParams spot_wave_params(int box_cents) {
    const double box_s = static_cast<double>(box_cents) / 100.0 / SPOT_USD_PER_HR * 3600.0;
    const double work_s = SPOT_BOX_WORK_FRACTION * box_s;
    return {box_s, work_s};
}

struct SpotMcResult {
    double p_wave1 = 0.0;
    double p_wave2 = 0.0;
    double p_both = 0.0;
    double expected_waste_usd = 0.0;
};

[[nodiscard]] inline SpotMcResult run_spot_monte_carlo(
        std::string_view mode,
        double lam,
        double t_ckpt_s,
        double t_boot_s,
        int s1_cents,
        int s2_cents,
        int n_samples,
        std::uint64_t seed) {
    PyRandom rng(seed);
    const double spot_cps = SPOT_USD_PER_HR * 100.0 / 3600.0;
    const double od_cps = H100_USD_PER_HR * 100.0 / 3600.0;
    const double lam_per_s = lam / 3600.0;
    std::optional<double> tau_s;
    if (lam > 0.0) {
        tau_s = std::sqrt(2.0 * t_ckpt_s * 3600.0 / lam);
    }
    const auto [box1_s, work1_s] = spot_wave_params(s1_cents);
    const auto [box2_s, work2_s] = spot_wave_params(s2_cents);
    int wins1 = 0;
    int wins2 = 0;
    int both = 0;
    double waste_usd_sum = 0.0;
    for (int i = 0; i < n_samples; ++i) {
        bool ok1 = false;
        bool ok2 = false;
        double waste1 = 0.0;
        double waste2 = 0.0;
        if (mode == MODE_BOUNDARY_ONLY) {
            const auto r1 = sim_wave_boundary_only(rng, lam_per_s, t_boot_s, work1_s, box1_s);
            const auto r2 = sim_wave_boundary_only(rng, lam_per_s, t_boot_s, work2_s, box2_s);
            ok1 = r1.ok;
            ok2 = r2.ok;
            waste1 = r1.waste_s;
            waste2 = r2.waste_s;
        } else {
            const auto r1 = sim_wave_intra_stage(
                rng, mode, lam_per_s, tau_s, t_ckpt_s, t_boot_s, work1_s, box1_s,
                JAN1_CAP_CENTS, spot_cps, od_cps);
            const auto r2 = sim_wave_intra_stage(
                rng, mode, lam_per_s, tau_s, t_ckpt_s, t_boot_s, work2_s, box2_s,
                JAN17_CAP_CENTS, spot_cps, od_cps);
            ok1 = r1.ok;
            ok2 = r2.ok;
            waste1 = r1.waste_s;
            waste2 = r2.waste_s;
        }
        if (ok1) {
            ++wins1;
        }
        if (ok2) {
            ++wins2;
        }
        if (ok1 && ok2) {
            ++both;
        }
        waste_usd_sum += (waste1 + waste2) / 3600.0 * SPOT_USD_PER_HR;
    }
    const double n = static_cast<double>(n_samples);
    return {
        static_cast<double>(wins1) / n,
        static_cast<double>(wins2) / n,
        static_cast<double>(both) / n,
        waste_usd_sum / n,
    };
}

[[nodiscard]] inline std::optional<std::string> spot_ceiling_violation(
        int s1_cents, int s2_cents, int st06_cents) {
    if (s1_cents > SAFE_BOX_S1_CENTS || s1_cents > JAN1_CAP_CENTS) {
        return std::string("OVER_BUDGET_BOX_S1_N76_INV16");
    }
    if (s2_cents > SAFE_BOX_S2_CENTS || s2_cents > JAN17_CAP_CENTS) {
        return std::string("OVER_BUDGET_BOX_S2_N76_INV16");
    }
    if (st06_cents > ST06_LEDGER_CENTS) {
        return std::string("OVER_BUDGET_ST06_N76_INV16");
    }
    return std::nullopt;
}

[[nodiscard]] inline std::pair<std::string, std::string> spot_verdict(
        std::string_view mode,
        double lam,
        double t_ckpt_s,
        int s1_cents,
        int s2_cents,
        int st06_cents,
        double p_both) {
    const auto ceiling = spot_ceiling_violation(s1_cents, s2_cents, st06_cents);
    if (ceiling.has_value()) {
        return {"KILL", *ceiling};
    }
    if (mode == MODE_BOUNDARY_ONLY && lam >= BOUNDARY_ONLY_KILL_LAMBDA) {
        return {"KILL", "BOUNDARY_ONLY_SPOT_CKPT_KILLED_N76_INV16"};
    }
    if (mode == MODE_INTRA_STAGE_ONDEMAND_ST06) {
        const int reserve = std::max(JAN1_CAP_CENTS - s1_cents, JAN17_CAP_CENTS - s2_cents);
        if (st06_cents < reserve) {
            return {"KILL", "ST06_ESCALATION_RESERVE_INSUFFICIENT_N76_INV16"};
        }
    }
    if (mode == MODE_INTRA_STAGE_YOUNG_DALY || mode == MODE_INTRA_STAGE_ONDEMAND_ST06) {
        if (lam >= HIGH_HAZARD_LAMBDA_PER_HR && t_ckpt_s > T_CKPT_SAFE_MAX_S) {
            return {"KILL", "T_CKPT_UNSAFE_HIGH_HAZARD_N76_INV16"};
        }
    }
    if (p_both < P_BOTH_GATE) {
        return {"KILL", "P_BOTH_BELOW_0_95_GATE_N76_INV16"};
    }
    if (mode == MODE_BOUNDARY_ONLY) {
        return {"COND_GO", "BOUNDARY_ONLY_LOW_HAZARD_COND_GO_N76_INV16"};
    }
    if (mode == MODE_INTRA_STAGE_YOUNG_DALY) {
        return {"COND_GO", "INTRA_STAGE_YOUNG_DALY_COND_GO_N76_INV16"};
    }
    return {"COND_GO", "ONDEMAND_ST06_ESCALATION_COND_GO_N76_INV16"};
}

[[nodiscard]] inline double lambda_crit_reference_for_mode(std::string_view mode) {
    if (mode == MODE_BOUNDARY_ONLY) return LAMBDA_CRIT_BOUNDARY_ONLY;
    if (mode == MODE_INTRA_STAGE_YOUNG_DALY) return LAMBDA_CRIT_INTRASTAGE;
    if (mode == MODE_INTRA_STAGE_ONDEMAND_ST06) return LAMBDA_CRIT_ONDEMAND_ST06;
    return 0.0;
}

} // namespace detail

struct SpotCheckpointPolicyInput {
    std::string mode;
    double lambda_per_hr = 0.0;
    double t_ckpt_s = 0.0;
    double t_boot_s = 0.0;
    int s1_cents = SAFE_BOX_S1_CENTS;
    int s2_cents = SAFE_BOX_S2_CENTS;
    int st06_cents = ST06_LEDGER_CENTS;
    int n_samples = 5000;
    std::int64_t seed = 20270102;
};

[[nodiscard]] inline SpotCheckpointPolicyResult evaluate_spot_checkpoint_policy(
        const SpotCheckpointPolicyInput& input) {
    const std::string mode = input.mode;
    if (!detail::is_known_spot_mode(mode)) {
        throw InvalidInputError("unknown spot checkpoint mode");
    }
    const double lam = detail::require_finite_lo_hi(input.lambda_per_hr, "lambda_per_hr", 0.0, LAMBDA_MAX_PER_HR);
    const double t_ckpt = detail::require_finite_lo_hi(input.t_ckpt_s, "t_ckpt_s", T_CKPT_MIN_S, T_CKPT_MAX_S);
    const double t_boot = detail::require_finite_lo_hi(input.t_boot_s, "t_boot_s", 0.0, 86400.0);
    const int s1 = detail::require_int_range(input.s1_cents, "s1_cents", 1, 1000000000);
    const int s2 = detail::require_int_range(input.s2_cents, "s2_cents", 1, 1000000000);
    const int st06 = detail::require_int_range(input.st06_cents, "st06_cents", 1, 1000000000);
    const int n = detail::require_int_range(input.n_samples, "n_samples", 1, 200000);
    if (input.seed < 0) {
        throw InvalidInputError("seed out of range");
    }
    const std::int64_t seed = input.seed;
    const std::uint64_t seed_u64 = static_cast<std::uint64_t>(seed);

    const auto cadence1 = compute_young_daly_cadence(
        lam, t_ckpt, detail::spot_wave_params(s1).work_s / 3600.0);
    const auto cadence2 = compute_young_daly_cadence(
        lam, t_ckpt, detail::spot_wave_params(s2).work_s / 3600.0);
    const bool t_ckpt_safe = (cadence1.t_ckpt_safe && cadence2.t_ckpt_safe);

    const auto ceiling = detail::spot_ceiling_violation(s1, s2, st06);
    if (ceiling.has_value()) {
        // Fail-fast: over-budget boxes are rejected without running the MC.
        const auto [verdict, reason] = detail::spot_verdict(mode, lam, t_ckpt, s1, s2, st06, 0.0);
        SpotCheckpointPolicyResult out;
        out.mode = mode;
        out.lambda_per_hr = lam;
        out.t_ckpt_s = t_ckpt;
        out.t_boot_s = t_boot;
        out.s1_cents = s1;
        out.s2_cents = s2;
        out.st06_cents = st06;
        out.n_samples = n;
        out.seed = seed;
        out.tau_star_s = cadence1.tau_star_s;
        out.n_ckpts_wave1 = cadence1.n_ckpts;
        out.n_ckpts_wave2 = cadence2.n_ckpts;
        out.p_wave1 = 0.0;
        out.p_wave2 = 0.0;
        out.p_both = 0.0;
        out.p_both_gate = P_BOTH_GATE;
        out.gate_passed = false;
        out.expected_waste_usd = 0.0;
        out.lambda_crit_reference = detail::lambda_crit_reference_for_mode(mode);
        out.t_ckpt_safe = t_ckpt_safe;
        out.verdict = verdict;
        out.reason = reason;
        return out;
    }

    const auto mc = detail::run_spot_monte_carlo(mode, lam, t_ckpt, t_boot, s1, s2, n, seed_u64);
    const auto [verdict, reason] = detail::spot_verdict(mode, lam, t_ckpt, s1, s2, st06, mc.p_both);

    SpotCheckpointPolicyResult out;
    out.mode = mode;
    out.lambda_per_hr = lam;
    out.t_ckpt_s = t_ckpt;
    out.t_boot_s = t_boot;
    out.s1_cents = s1;
    out.s2_cents = s2;
    out.st06_cents = st06;
    out.n_samples = n;
    out.seed = seed;
    out.tau_star_s = cadence1.tau_star_s;
    out.n_ckpts_wave1 = cadence1.n_ckpts;
    out.n_ckpts_wave2 = cadence2.n_ckpts;
    out.p_wave1 = mc.p_wave1;
    out.p_wave2 = mc.p_wave2;
    out.p_both = mc.p_both;
    out.p_both_gate = P_BOTH_GATE;
    out.gate_passed = (mc.p_both >= P_BOTH_GATE);
    out.expected_waste_usd = mc.expected_waste_usd;
    out.lambda_crit_reference = detail::lambda_crit_reference_for_mode(mode);
    out.t_ckpt_safe = t_ckpt_safe;
    out.verdict = verdict;
    out.reason = reason;
    return out;
}

// Convenience overload with explicit positional args (matches Python call shape).
[[nodiscard]] inline SpotCheckpointPolicyResult evaluate_spot_checkpoint_policy(
        const std::string& mode,
        double lambda_per_hr,
        double t_ckpt_s,
        double t_boot_s,
        int s1_cents = SAFE_BOX_S1_CENTS,
        int s2_cents = SAFE_BOX_S2_CENTS,
        int st06_cents = ST06_LEDGER_CENTS,
        int n_samples = 5000,
        std::int64_t seed = 20270102) {
    SpotCheckpointPolicyInput in;
    in.mode = mode;
    in.lambda_per_hr = lambda_per_hr;
    in.t_ckpt_s = t_ckpt_s;
    in.t_boot_s = t_boot_s;
    in.s1_cents = s1_cents;
    in.s2_cents = s2_cents;
    in.st06_cents = st06_cents;
    in.n_samples = n_samples;
    in.seed = seed;
    return evaluate_spot_checkpoint_policy(in);
}

} // namespace hf::nemochonk::w139d
