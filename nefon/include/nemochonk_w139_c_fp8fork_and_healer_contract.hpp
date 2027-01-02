// Wave-139-C / CONTRACT_17 + CONTRACT_18:
//   (A) GDP-H3 FP8 fork geometry + INT4 hard-kill + mixed-rank DP + HotPerm cadence
//       [C] Python reference: core_v8_gdph3_fp8_mixedrank_dp_and_hotperm_cadence.py
//   (B) W138-F 24h VRAM-drift self-healer (hipDeviceGraphMemTrim policy) + analytical bounds
//       [C] Python reference: core_v8_5wave_265b_free2_and_vram_selfhealer.py
//       [C] Analytical bounds: spot_faulttree_youngdaly_and_spine_guard.py (eta_trim/R_evict/cliff)
// Default OFF (NEFON_W139_FP8_FORK_AND_HEALER_CONTRACTS). Pure C++20, zero external deps,
// 0 B runtime VRAM delta, 0 GPU. Foundation + parity contract only (no engine wiring).
//
// [C] Constants/formulas mirror the named Python reference modules 1:1.
// [SIM] Numerical cadence/recovery results are deterministic simulations (not hardware measurements).
// [NOT RUN] Real Core v8 weights, real GPU kernels/ROCm, real held-out activations, 24h soak.
#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace hf::nemochonk::w139c {

// ---- shared constants -------------------------------------------------------------------------
inline constexpr std::uint64_t kMib = 1ULL << 20;
inline constexpr const char* kModuleVersionC17 =
    "core_v8_gdph3_fp8_mixedrank_dp_and_hotperm_cadence/1.0.0";
inline constexpr const char* kModuleVersionC18 =
    "core_v8_5wave_265b_free2_and_vram_selfhealer/1.0.0";

// ---- errors (fail-closed) ---------------------------------------------------------------------
enum class W139CError : std::uint8_t {
    Ok = 0,
    InvalidInput,
    IntegrityViolation,
    Int4StateQuantForbidden,
    QuantizationGateError,
    HotPermNightlyWaste,
    VerdictTamper,
};

inline constexpr const char* w139c_error_name(W139CError e) noexcept {
    switch (e) {
        case W139CError::Ok: return "ok";
        case W139CError::InvalidInput: return "invalid_input";
        case W139CError::IntegrityViolation: return "integrity_violation";
        case W139CError::Int4StateQuantForbidden: return "int4_state_quant_forbidden";
        case W139CError::QuantizationGateError: return "quantization_gate_error";
        case W139CError::HotPermNightlyWaste: return "hotperm_nightly_waste";
        case W139CError::VerdictTamper: return "verdict_tamper";
    }
    return "unknown";
}

class W139CException : public std::runtime_error {
public:
    explicit W139CException(W139CError code, const std::string& msg)
        : std::runtime_error(msg), code_(code) {}
    W139CError code() const noexcept { return code_; }
private:
    W139CError code_;
};

[[noreturn]] inline void w139c_fail(W139CError code, const std::string& msg) {
    throw W139CException(code, msg);
}

// ---- small checked helpers --------------------------------------------------------------------
inline void req_finite(const char* name, double v, bool allow_inf = false) {
    if (std::isnan(v) || (!allow_inf && std::isinf(v))) {
        w139c_fail(W139CError::InvalidInput, std::string(name) + " must be finite");
    }
}

inline double req_real(const char* name, double v, std::optional<double> minimum = std::nullopt,
                       std::optional<double> maximum = std::nullopt, bool allow_zero = true) {
    req_finite(name, v);
    if (minimum.has_value()) {
        const double lo = *minimum;
        if (allow_zero ? (v < lo) : (v <= lo)) {
            w139c_fail(W139CError::InvalidInput, std::string(name) + " out of range");
        }
    }
    if (maximum.has_value() && v > *maximum) {
        w139c_fail(W139CError::InvalidInput, std::string(name) + " out of range");
    }
    return v;
}

inline std::int64_t req_int(const char* name, std::int64_t v,
                            std::optional<std::int64_t> minimum = std::nullopt,
                            std::optional<std::int64_t> maximum = std::nullopt) {
    if (minimum.has_value() && v < *minimum) {
        w139c_fail(W139CError::InvalidInput, std::string(name) + " below minimum");
    }
    if (maximum.has_value() && v > *maximum) {
        w139c_fail(W139CError::InvalidInput, std::string(name) + " above maximum");
    }
    return v;
}

inline bool req_bool(const char* /*name*/, bool v) { return v; }

// =============================================================================================
// Part A — CONTRACT_17: GDP-H3 FP8/INT8 4-fork + mixed-rank DP + HotPerm cadence
// =============================================================================================

inline constexpr std::uint64_t kGdpH3SnapshotBytes = 31'653'888ULL; // 30.1875 MiB
inline constexpr double kGdpH3SnapshotMib =
    static_cast<double>(kGdpH3SnapshotBytes) / static_cast<double>(kMib);
inline constexpr std::uint64_t kGdpH3FourForkBytes = 4ULL * kGdpH3SnapshotBytes; // 126,615,552
inline constexpr double kGdpH3FourForkMib =
    static_cast<double>(kGdpH3FourForkBytes) / static_cast<double>(kMib);

inline constexpr double kKlMaxLimit = 1e-3;
inline constexpr double kKlStrictLimit = 1e-4;

enum class Gdph3Format : std::uint8_t {
    FP32 = 0,
    BF16 = 1,
    INT8_PER_HEAD = 2,
    FP8_E4M3 = 3,
    INT4 = 4,
};

inline constexpr std::size_t kGdph3FormatCount = 5;

inline constexpr const char* gdph3_format_name(Gdph3Format f) noexcept {
    switch (f) {
        case Gdph3Format::FP32: return "FP32";
        case Gdph3Format::BF16: return "BF16";
        case Gdph3Format::INT8_PER_HEAD: return "INT8_PER_HEAD";
        case Gdph3Format::FP8_E4M3: return "FP8_E4M3";
        case Gdph3Format::INT4: return "INT4";
    }
    return "UNKNOWN";
}

struct Gdph3FormatInfo {
    Gdph3Format format;
    std::uint64_t snapshot_bytes;
    std::uint64_t four_fork_bytes;
    double snapshot_mib;
    double four_fork_mib;
    double kl_max_observed;
    bool recommended;
};

inline constexpr std::array<Gdph3FormatInfo, kGdph3FormatCount> kGdph3Formats = {{
    {Gdph3Format::FP32,          31'653'888ULL, 126'615'552ULL, 31'653'888.0 / static_cast<double>(kMib), 126'615'552.0 / static_cast<double>(kMib), 0.0,          false},
    {Gdph3Format::BF16,          15'826'944ULL,  63'307'776ULL, 15'826'944.0 / static_cast<double>(kMib),  63'307'776.0 / static_cast<double>(kMib), 0.000000009,  false},
    {Gdph3Format::INT8_PER_HEAD,  7'915'008ULL,  31'660'032ULL,  7'915'008.0 / static_cast<double>(kMib),  31'660'032.0 / static_cast<double>(kMib), 0.000049713,  true},
    {Gdph3Format::FP8_E4M3,       7'913'472ULL,  31'653'888ULL,  7'913'472.0 / static_cast<double>(kMib),  31'653'888.0 / static_cast<double>(kMib), 0.000000490,  true},
    {Gdph3Format::INT4,           3'958'272ULL,  15'833'088ULL,  3'958'272.0 / static_cast<double>(kMib),  15'833'088.0 / static_cast<double>(kMib), 0.002839160,  false},
}};

inline constexpr const Gdph3FormatInfo& gdph3_format_info(Gdph3Format f) noexcept {
    return kGdph3Formats[static_cast<std::size_t>(f)];
}

inline constexpr std::uint64_t gdph3_snapshot_bytes(Gdph3Format f) noexcept {
    return gdph3_format_info(f).snapshot_bytes;
}
inline constexpr std::uint64_t gdph3_four_fork_bytes(Gdph3Format f) noexcept {
    return gdph3_format_info(f).four_fork_bytes;
}
inline constexpr double gdph3_snapshot_mib(Gdph3Format f) noexcept {
    return gdph3_format_info(f).snapshot_mib;
}
inline constexpr double gdph3_four_fork_mib(Gdph3Format f) noexcept {
    return gdph3_format_info(f).four_fork_mib;
}
inline constexpr double gdph3_kl_max_observed(Gdph3Format f) noexcept {
    return gdph3_format_info(f).kl_max_observed;
}

inline bool gdph3_canonical_format(std::string_view input, Gdph3Format& out) noexcept {
    if (input == "FP32") { out = Gdph3Format::FP32; return true; }
    if (input == "BF16") { out = Gdph3Format::BF16; return true; }
    if (input == "INT8_PER_HEAD" || input == "Per-Head-INT8" || input == "INT8") { out = Gdph3Format::INT8_PER_HEAD; return true; }
    if (input == "FP8_E4M3" || input == "FP8-E4M3" || input == "FP8") { out = Gdph3Format::FP8_E4M3; return true; }
    if (input == "INT4") { out = Gdph3Format::INT4; return true; }
    return false;
}

struct QuantizationDecision {
    std::string format; // canonical
    std::uint64_t snapshot_bytes = 0;
    std::uint64_t four_fork_bytes = 0;
    double snapshot_mib = 0.0;
    double four_fork_mib = 0.0;
    double kl_max = 0.0;
    double kl_limit = 0.0;
    std::string decision; // "COND GO" or "KILL"
    bool strict_pass = false;
    bool recommended = false;
};

inline QuantizationDecision quantization_gate(
    std::string_view format,
    std::optional<double> kl_max = std::nullopt,
    double kl_limit = kKlMaxLimit)
{
    Gdph3Format fmt{};
    if (!gdph3_canonical_format(format, fmt)) {
        w139c_fail(W139CError::InvalidInput, "unknown quantization format");
    }
    const double limit = req_real("kl_max", kl_limit, 0.0);
    double kl = 0.0;
    if (!kl_max.has_value()) {
        kl = gdph3_kl_max_observed(fmt);
    } else {
        kl = req_real("kl_max", *kl_max, 0.0);
    }
    if (fmt == Gdph3Format::INT4) {
        w139c_fail(W139CError::Int4StateQuantForbidden,
                   "INT4 state quantization is forbidden by the N68-Pi113 fidelity gate");
    }
    if (kl > limit) {
        w139c_fail(W139CError::QuantizationGateError, "quantization format exceeds the KL gate");
    }
    const Gdph3FormatInfo& info = gdph3_format_info(fmt);
    QuantizationDecision d;
    d.format = gdph3_format_name(fmt);
    d.snapshot_bytes = info.snapshot_bytes;
    d.four_fork_bytes = info.four_fork_bytes;
    d.snapshot_mib = info.snapshot_mib;
    d.four_fork_mib = info.four_fork_mib;
    d.kl_max = kl;
    d.kl_limit = limit;
    d.decision = "COND GO";
    d.strict_pass = (kl <= kKlStrictLimit);
    d.recommended = info.recommended;
    return d;
}

// Alias matching Python API name
inline QuantizationDecision evaluate_quantization_gate(
    std::string_view format,
    std::optional<double> kl_max = std::nullopt,
    double kl_limit = kKlMaxLimit)
{
    return quantization_gate(format, kl_max, kl_limit);
}

// ---- 512-bit unsigned integer (minimal, for exact mixed-rank DP) -------------------------------
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#endif
struct U512 {
    std::array<std::uint64_t, 8> limb{}; // little-endian limbs

    U512() = default;
    explicit U512(std::uint64_t v) { limb[0] = v; }

    static U512 from_u64(std::uint64_t v) { return U512(v); }

    bool is_zero() const noexcept {
        for (std::size_t i = 0; i < 8; ++i) if (limb[i] != 0) return false;
        return true;
    }

    bool operator==(const U512& o) const noexcept { return limb == o.limb; }
    bool operator!=(const U512& o) const noexcept { return !(*this == o); }

    bool operator<(const U512& o) const noexcept {
        for (int i = 7; i >= 0; --i) {
            if (limb[static_cast<std::size_t>(i)] != o.limb[static_cast<std::size_t>(i)])
                return limb[static_cast<std::size_t>(i)] < o.limb[static_cast<std::size_t>(i)];
        }
        return false;
    }
    bool operator>(const U512& o) const noexcept { return o < *this; }
    bool operator<=(const U512& o) const noexcept { return !(o < *this); }
    bool operator>=(const U512& o) const noexcept { return !(*this < o); }

    U512 operator+(const U512& o) const noexcept {
        U512 r;
        unsigned __int128 carry = 0;
        for (std::size_t i = 0; i < 8; ++i) {
            unsigned __int128 s = static_cast<unsigned __int128>(limb[i]) +
                                  static_cast<unsigned __int128>(o.limb[i]) + carry;
            r.limb[i] = static_cast<std::uint64_t>(s);
            carry = (s >> 64);
        }
        return r;
    }

    U512 operator-(const U512& o) const noexcept {
        U512 r;
        std::uint64_t borrow = 0;
        for (std::size_t i = 0; i < 8; ++i) {
            unsigned __int128 lhs = static_cast<unsigned __int128>(limb[i]);
            unsigned __int128 rhs = static_cast<unsigned __int128>(o.limb[i]) + borrow;
            if (lhs >= rhs) {
                r.limb[i] = static_cast<std::uint64_t>(lhs - rhs);
                borrow = 0;
            } else {
                r.limb[i] = static_cast<std::uint64_t>((static_cast<unsigned __int128>(1) << 64) + lhs - rhs);
                borrow = 1;
            }
        }
        return r;
    }

    U512 operator*(const U512& o) const noexcept {
        U512 r;
        for (std::size_t i = 0; i < 8; ++i) {
            if (limb[i] == 0) continue;
            unsigned __int128 carry = 0;
            for (std::size_t j = 0; i + j < 8; ++j) {
                unsigned __int128 cur = static_cast<unsigned __int128>(r.limb[i + j]) +
                                        static_cast<unsigned __int128>(limb[i]) *
                                            static_cast<unsigned __int128>(o.limb[j]) +
                                        carry;
                r.limb[i + j] = static_cast<std::uint64_t>(cur);
                carry = (cur >> 64);
            }
            // carry beyond 512 bits is discarded (values must fit)
        }
        return r;
    }

    U512 operator*(std::uint64_t m) const noexcept {
        U512 r;
        unsigned __int128 carry = 0;
        for (std::size_t i = 0; i < 8; ++i) {
            unsigned __int128 cur = static_cast<unsigned __int128>(limb[i]) *
                                        static_cast<unsigned __int128>(m) +
                                    carry;
            r.limb[i] = static_cast<std::uint64_t>(cur);
            carry = (cur >> 64);
        }
        return r;
    }

    std::string to_decimal() const {
        if (is_zero()) return "0";
        // divide by 10 repeatedly (copy)
        U512 tmp = *this;
        std::string out;
        while (!tmp.is_zero()) {
            unsigned __int128 rem = 0;
            for (int i = 7; i >= 0; --i) {
                unsigned __int128 cur = (rem << 64) | static_cast<unsigned __int128>(tmp.limb[static_cast<std::size_t>(i)]);
                tmp.limb[static_cast<std::size_t>(i)] = static_cast<std::uint64_t>(cur / 10);
                rem = cur % 10;
            }
            out.push_back(static_cast<char>('0' + static_cast<int>(rem)));
        }
        std::reverse(out.begin(), out.end());
        return out;
    }
};

inline U512 u512_pow_u64(std::uint64_t base, int exp) {
    U512 result = U512::from_u64(1);
    U512 b = U512::from_u64(base);
    for (int i = 0; i < exp; ++i) {
        result = result * b;
    }
    return result;
}

#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

// ---- Mixed-rank exact integer DP (CONTRACT_17) ------------------------------------------------
inline constexpr std::uint64_t kBudgetBytes = 3'670'016ULL;
inline constexpr std::int64_t kBudget256 = static_cast<std::int64_t>(kBudgetBytes / 256ULL); // 14336
inline constexpr std::array<int, 5> kRanks = {{0, 2, 4, 8, 16}};
inline constexpr std::int64_t kGdpCost256 = 240;
inline constexpr std::int64_t kDsaCost256 = 208;
inline constexpr std::uint64_t kUniformR4Top8Plus8Bytes = 3'670'016ULL;
inline constexpr std::uint64_t kAll40R4Bytes = 9'567'232ULL;
inline constexpr std::uint64_t kAll40R8Bytes = 19'134'512ULL;
inline constexpr int kHRatioCrit = 4;

struct RankCoeff {
    U512 numerator;
    U512 denominator;
};

inline RankCoeff rank_coeff(std::int64_t a, std::int64_t b, std::int64_t r) {
    const std::int64_t aa = req_int("a", a, 1);
    const std::int64_t bb = req_int("b", b, 1);
    const std::int64_t rr = req_int("r", r, 0, 16);
    if (aa >= bb) {
        w139c_fail(W139CError::InvalidInput, "rank coefficient requires a < b");
    }
    const U512 a32 = u512_pow_u64(static_cast<std::uint64_t>(aa), 32);
    const U512 b32 = u512_pow_u64(static_cast<std::uint64_t>(bb), 32);
    const U512 den = b32 - a32;
    if (rr == 0) {
        return RankCoeff{U512::from_u64(0), den};
    }
    const int two_r = static_cast<int>(2 * rr);
    const int pow_rem = 32 - two_r;
    const U512 b2r = u512_pow_u64(static_cast<std::uint64_t>(bb), two_r);
    const U512 a2r = u512_pow_u64(static_cast<std::uint64_t>(aa), two_r);
    const U512 brem = u512_pow_u64(static_cast<std::uint64_t>(bb), pow_rem);
    const U512 num = (b2r - a2r) * brem;
    return RankCoeff{num, den};
}

struct MixedRankResult {
    std::int64_t h_ratio = 0;
    double mixed_recovery = 0.0;
    double uniform_r4_recovery = 0.0;
    double gain_pp = 0.0;
    std::uint64_t used_bytes = 0;
    std::array<int, 40> allocation{}; // DSA first 8, GDP last 32
    std::uint64_t budget_bytes = 0;
    std::string mixed_numerator;   // decimal string (exact)
    std::string mixed_denominator; // decimal string (exact)
    std::string baseline_numerator;
    std::string baseline_denominator;
    std::string best_utility;
    std::int64_t best_budget_256 = 0;
};

inline MixedRankResult solve_mixed_rank(std::int64_t h_ratio_in) {
    const std::int64_t h_ratio = req_int("h_ratio", h_ratio_in, 1);
    const RankCoeff dsa_r4 = rank_coeff(1, 10, 4);
    const RankCoeff gdp_r4 = rank_coeff(19, 20, 4);
    const U512 ad = dsa_r4.numerator;
    const U512 bd = dsa_r4.denominator;
    const U512 ag = gdp_r4.numerator;
    const U512 bg = gdp_r4.denominator;
    const U512 common = bd * bg;

    struct Layer {
        bool is_dsa;
        std::int64_t energy;
        std::int64_t a;
        std::int64_t b;
    };
    std::array<Layer, 40> layers{};
    for (int i = 0; i < 8; ++i) layers[static_cast<std::size_t>(i)] = Layer{true, 1, 1, 10};
    for (int i = 8; i < 40; ++i) layers[static_cast<std::size_t>(i)] = Layer{false, h_ratio, 19, 20};

    const std::size_t B = static_cast<std::size_t>(kBudget256);
    std::vector<U512> dp(B + 1);
    std::vector<std::uint8_t> dp_set(B + 1, 0);
    dp[0] = U512::from_u64(0);
    dp_set[0] = 1;

    struct Parent { std::int32_t prev_budget; std::int8_t rank; std::uint8_t set; };
    std::vector<Parent> parents(static_cast<std::size_t>(40) * (B + 1));

    for (std::size_t li = 0; li < layers.size(); ++li) {
        const Layer& L = layers[li];
        const std::int64_t cost = L.is_dsa ? kDsaCost256 : kGdpCost256;
        const U512 other = L.is_dsa ? bg : bd; // matches Python: other = bg if dsa else bd
        std::vector<U512> ndp(B + 1);
        std::vector<std::uint8_t> ndp_set(B + 1, 0);
        for (std::size_t budget = 0; budget <= B; ++budget) {
            if (!dp_set[budget]) continue;
            for (std::size_t ri = 0; ri < kRanks.size(); ++ri) {
                const int rank = kRanks[ri];
                const std::size_t new_budget = budget + static_cast<std::size_t>(cost * rank);
                if (new_budget > B) continue;
                const RankCoeff rc = rank_coeff(L.a, L.b, rank);
                const U512 utility = dp[budget] + (rc.numerator * other) * static_cast<std::uint64_t>(L.energy);
                if (!ndp_set[new_budget] || utility > ndp[new_budget]) {
                    ndp[new_budget] = utility;
                    ndp_set[new_budget] = 1;
                    Parent p;
                    p.prev_budget = static_cast<std::int32_t>(budget);
                    p.rank = static_cast<std::int8_t>(rank);
                    p.set = 1;
                    parents[li * (B + 1) + new_budget] = p;
                }
            }
        }
        dp.swap(ndp);
        dp_set.swap(ndp_set);
    }

    // best: max (utility, budget) over dp_set
    bool found = false;
    std::size_t best_budget = 0;
    U512 best_utility;
    for (std::size_t budget = 0; budget <= B; ++budget) {
        if (!dp_set[budget]) continue;
        if (!found || dp[budget] > best_utility || (dp[budget] == best_utility && budget > best_budget)) {
            // Python: max((utility, budget) for budget, utility in enumerate(dp) if utility is not None)
            // so compares utility first, then budget
            if (!found || dp[budget] > best_utility || (dp[budget] == best_utility && budget > best_budget)) {
                best_utility = dp[budget];
                best_budget = budget;
                found = true;
            }
        }
    }
    if (!found) {
        w139c_fail(W139CError::IntegrityViolation, "mixed-rank DP produced no solution");
    }

    std::array<int, 40> allocation{};
    std::size_t budget = best_budget;
    for (int i = 39; i >= 0; --i) {
        const Parent& p = parents[static_cast<std::size_t>(i) * (B + 1) + budget];
        if (!p.set) {
            w139c_fail(W139CError::IntegrityViolation, "mixed-rank DP parent missing");
        }
        allocation[static_cast<std::size_t>(i)] = static_cast<int>(p.rank);
        budget = static_cast<std::size_t>(p.prev_budget);
    }

    const std::int64_t total_energy = 8 + 32 * h_ratio;
    const U512 baseline_numerator = (ad * bg) * static_cast<std::uint64_t>(8) + ((ag * bd) * static_cast<std::uint64_t>(8 * h_ratio));
    const U512 mixed_denominator = common * static_cast<std::uint64_t>(total_energy);
    const U512 baseline_denominator = mixed_denominator;

    // mixed_recovery = best_utility / mixed_denominator (as double)
    // We need a double conversion from U512.
    // Also the exact rational is best_utility / mixed_denominator.
    // For the double value we can compute via decimal or by long double approximation.
    // Safer to compute using Python-identical double arithmetic: do it as double division of the
    // big integer value. We can convert U512 to double (lossy but deterministic).
    auto u512_to_double = [](const U512& v) -> double {
        // Match Python's float(big_int): round the exact integer to IEEE-754 double.
        // Parsing the decimal string via strtod gives the same nearest-double rounding.
        const std::string s = v.to_decimal();
        return std::strtod(s.c_str(), nullptr);
    };

    const double mixed = u512_to_double(best_utility) / u512_to_double(mixed_denominator);
    const double baseline = u512_to_double(baseline_numerator) / u512_to_double(baseline_denominator);

    MixedRankResult out;
    out.h_ratio = h_ratio;
    out.mixed_recovery = mixed;
    out.uniform_r4_recovery = baseline;
    out.gain_pp = (mixed - baseline) * 100.0;
    out.used_bytes = static_cast<std::uint64_t>(best_budget) * 256ULL;
    out.allocation = allocation;
    out.budget_bytes = kBudgetBytes;
    out.mixed_numerator = best_utility.to_decimal();
    out.mixed_denominator = mixed_denominator.to_decimal();
    out.baseline_numerator = baseline_numerator.to_decimal();
    out.baseline_denominator = baseline_denominator.to_decimal();
    out.best_utility = best_utility.to_decimal();
    out.best_budget_256 = static_cast<std::int64_t>(best_budget);

    // Integrity checks (mirror certify_mixed_rank_result)
    if (out.used_bytes > kBudgetBytes) {
        w139c_fail(W139CError::IntegrityViolation, "mixed-rank allocation exceeds the exact byte cap");
    }
    std::uint64_t expected_bytes = 0;
    for (std::size_t i = 0; i < out.allocation.size(); ++i) {
        const std::int64_t cost = (i < 8) ? kDsaCost256 : kGdpCost256;
        expected_bytes += static_cast<std::uint64_t>(cost * out.allocation[i]) * 256ULL;
    }
    if (out.used_bytes != expected_bytes) {
        w139c_fail(W139CError::IntegrityViolation, "mixed-rank allocation cost does not match its bytes");
    }
    return out;
}

inline bool certify_mixed_rank_result(const MixedRankResult& result) {
    if (result.used_bytes > kBudgetBytes) {
        w139c_fail(W139CError::IntegrityViolation, "mixed-rank allocation exceeds the exact byte cap");
    }
    std::uint64_t expected_bytes = 0;
    for (std::size_t i = 0; i < result.allocation.size(); ++i) {
        const std::int64_t cost = (i < 8) ? kDsaCost256 : kGdpCost256;
        expected_bytes += static_cast<std::uint64_t>(cost * result.allocation[i]) * 256ULL;
    }
    if (result.used_bytes != expected_bytes) {
        w139c_fail(W139CError::IntegrityViolation, "mixed-rank allocation cost does not match its bytes");
    }
    return true;
}

// ---- HotPerm L3 refresh cadence (CONTRACT_17) -------------------------------------------------
inline constexpr double kDaySeconds = 86400.0;
inline constexpr double kHit0 = 0.473;
inline constexpr double kRebuildSeconds = 25.0;
inline constexpr int kHotpermHorizonDays = 30;
inline constexpr int kTRebuildMin = 1;
inline constexpr int kTRebuildMax = 6;
inline constexpr int kHotpermMaxIntervalDays = kTRebuildMax;
inline constexpr double kHotpermDecodeStepsPerDay = kDaySeconds;
inline constexpr double kHotpermRebuildSeconds = kRebuildSeconds;

struct Phase {
    double start = 0.0;
    double stop = 0.0;
    double multiplier = 1.0;
};

inline constexpr std::array<Phase, 4> kPhases = {{
    {0.0, 7.0, 1.0},
    {7.0, 14.0, 1.5},
    {14.0, 21.0, 2.0},
    {21.0, 30.0, 0.5},
}};

inline double phase_multiplier(double t, const std::vector<Phase>& phases) {
    const double tt = req_real("t", t, 0.0);
    if (phases.empty()) {
        w139c_fail(W139CError::InvalidInput, "phase_multipliers must not be empty");
    }
    for (const Phase& p : phases) {
        if (p.start <= tt && tt < p.stop) return p.multiplier;
    }
    return phases.back().multiplier;
}

inline double phase_multiplier(double t) {
    return phase_multiplier(t, std::vector<Phase>(kPhases.begin(), kPhases.end()));
}

inline std::vector<Phase> default_phases() {
    return std::vector<Phase>(kPhases.begin(), kPhases.end());
}

inline std::vector<Phase> validate_phases(const std::vector<Phase>& phases) {
    if (phases.empty()) {
        w139c_fail(W139CError::InvalidInput, "phase_multipliers must not be empty");
    }
    std::vector<Phase> out;
    out.reserve(phases.size());
    for (const Phase& p : phases) {
        const double start = req_real("start", p.start, 0.0);
        const double stop = req_real("stop", p.stop, 0.0);
        const double mult = req_real("speedup", p.multiplier, 0.0);
        if (stop <= start) {
            w139c_fail(W139CError::InvalidInput, "phase stop must be after phase start");
        }
        out.push_back(Phase{start, stop, mult});
    }
    return out;
}

inline double integrate_step_time(double h_start, double drift, double start, double stop, double speedup) {
    const double h0 = req_real("input", h_start, 0.0);
    const double dr = req_real("input", drift, 0.0);
    const double st = req_real("start", start, 0.0);
    const double sp = req_real("stop", stop, 0.0);
    const double su = req_real("speedup", speedup, 0.0);
    if (sp <= st) return 0.0;
    if (h0 <= 0.0) return sp - st;
    if (dr == 0.0) {
        return (sp - st) / (1.0 + su * h0);
    }
    if (su == 0.0) return sp - st;
    const double cross = h0 / dr;
    const double end = std::min(sp, st + cross);
    const double h_end = std::max(0.0, h0 - dr * (end - st));
    double value = (std::log1p(su * h0) - std::log1p(su * h_end)) / (su * dr);
    if (end < sp) {
        value += (sp - end);
    }
    return value;
}

inline double hotperm_cadence_total(
    std::optional<int> interval,
    double delta_pp_per_day,
    double miss_rate_slope,
    double decode_steps_per_day = kDaySeconds,
    double offline_rebuild_cost_s = kRebuildSeconds,
    int horizon_days = kHotpermHorizonDays,
    double hit0 = kHit0,
    const std::vector<Phase>& phase_multipliers_in = default_phases())
{
    std::optional<int> interval_v = interval;
    if (interval_v.has_value()) {
        req_int("interval_days", *interval_v, 1);
    }
    const double delta = req_real("delta_pp_per_day", delta_pp_per_day, 0.0);
    const double slope = req_real("miss_rate_slope", miss_rate_slope, 0.0);
    const double decode = req_real("decode_steps_per_day", decode_steps_per_day, 0.0, std::nullopt, /*allow_zero=*/false);
    const double cost = req_real("offline_rebuild_cost_s", offline_rebuild_cost_s, 0.0);
    const int horizon = static_cast<int>(req_int("horizon_days", horizon_days, 1));
    const double h0 = req_real("hit0", hit0, 0.0, 1.0);
    const std::vector<Phase> phases = validate_phases(phase_multipliers_in);

    std::vector<int> rebuilds;
    rebuilds.push_back(0);
    if (interval_v.has_value()) {
        int t = *interval_v;
        while (t < horizon) {
            rebuilds.push_back(t);
            t += *interval_v;
        }
    }
    // events = sorted(rebuilds | {a for a,_,_ in phases if a < horizon} | {horizon})
    std::vector<double> events;
    for (int r : rebuilds) events.push_back(static_cast<double>(r));
    for (const Phase& p : phases) {
        if (p.start < static_cast<double>(horizon)) events.push_back(p.start);
    }
    events.push_back(static_cast<double>(horizon));
    std::sort(events.begin(), events.end());
    events.erase(std::unique(events.begin(), events.end(), [](double a, double b) { return a == b; }), events.end());

    double hit = h0;
    double integral = 0.0;
    for (std::size_t i = 0; i + 1 < events.size(); ++i) {
        const double start = events[i];
        const double stop = events[i + 1];
        // if start in rebuilds and start > 0: hit = hit0
        if (start > 0.0) {
            bool is_rebuild = false;
            for (int r : rebuilds) { if (static_cast<double>(r) == start) { is_rebuild = true; break; } }
            if (is_rebuild) hit = h0;
        }
        const double mid = (start + stop) / 2.0;
        const double drift = (delta / 100.0) * phase_multiplier(mid, phases);
        integral += integrate_step_time(hit, drift, start, stop, slope);
        hit = std::max(0.0, hit - drift * (stop - start));
    }
    return decode * integral + cost * static_cast<double>(rebuilds.size());
}

inline double cadence_total(
    std::optional<int> interval,
    double delta_pp_per_day,
    double miss_rate_slope,
    double decode_steps_per_day = kDaySeconds,
    double offline_rebuild_cost_s = kRebuildSeconds,
    int horizon_days = kHotpermHorizonDays,
    double hit0 = kHit0,
    const std::vector<Phase>& phase_multipliers_in = default_phases())
{
    return hotperm_cadence_total(interval, delta_pp_per_day, miss_rate_slope,
                                 decode_steps_per_day, offline_rebuild_cost_s,
                                 horizon_days, hit0, phase_multipliers_in);
}

struct CadenceCandidate {
    int interval_days = 0;
    double total_s = 0.0;
};

struct HotPermCadenceReport {
    double delta_pp_per_day = 0.0;
    double miss_rate_slope = 0.0;
    double decode_steps_per_day = 0.0;
    double offline_rebuild_cost_s = 0.0;
    int horizon_days = 0;
    int optimal_interval_days = 0;
    double optimal_total_s = 0.0;
    double static_total_s = 0.0;
    double nightly_total_s = 0.0;
    double net_saved_vs_static_s = 0.0;
    double nightly_net_saved_s = 0.0;
    bool nightly_rejected = false;
    std::vector<CadenceCandidate> candidates;

    int t_rebuild_star() const noexcept { return optimal_interval_days; }
    int best_interval_days() const noexcept { return optimal_interval_days; }
    double best_total_s() const noexcept { return optimal_total_s; }
    double static_s() const noexcept { return static_total_s; }
    double nightly_s() const noexcept { return nightly_total_s; }
    bool nightly_admissible() const noexcept { return !nightly_rejected; }
};

inline bool certify_cadence_candidate(const CadenceCandidate& candidate) {
    if (candidate.interval_days < 1 || !std::isfinite(candidate.total_s)) {
        w139c_fail(W139CError::IntegrityViolation, "invalid cadence candidate");
    }
    return true;
}

inline bool certify_cadence_report(const HotPermCadenceReport& report) {
    if (report.candidates.empty()) {
        w139c_fail(W139CError::IntegrityViolation, "cadence report has no candidates");
    }
    // best = min(candidates, key=lambda candidate: (candidate.total_s, candidate.interval_days))
    const CadenceCandidate* best = &report.candidates[0];
    for (std::size_t i = 1; i < report.candidates.size(); ++i) {
        const CadenceCandidate& c = report.candidates[i];
        if (c.total_s < best->total_s ||
            (c.total_s == best->total_s && c.interval_days < best->interval_days)) {
            best = &c;
        }
    }
    if (best->interval_days != report.optimal_interval_days || best->total_s != report.optimal_total_s) {
        w139c_fail(W139CError::IntegrityViolation, "cadence optimum does not match its candidate list");
    }
    const bool expected_rejected = (report.nightly_net_saved_s < 0.0);
    if (report.nightly_rejected != expected_rejected) {
        w139c_fail(W139CError::IntegrityViolation, "nightly rejection flag contradicts net savings");
    }
    return true;
}

inline HotPermCadenceReport optimize_hotperm_cadence(
    double delta_pp_per_day,
    double miss_rate_slope,
    double decode_steps_per_day = kDaySeconds,
    double offline_rebuild_cost_s = kRebuildSeconds,
    int horizon_days = kHotpermHorizonDays,
    double hit0 = kHit0,
    const std::vector<Phase>& phase_multipliers_in = default_phases())
{
    const double delta = req_real("delta_pp_per_day", delta_pp_per_day, 0.0);
    const double slope = req_real("miss_rate_slope", miss_rate_slope, 0.0);
    const double decode = req_real("decode_steps_per_day", decode_steps_per_day, 0.0, std::nullopt, false);
    const double cost = req_real("offline_rebuild_cost_s", offline_rebuild_cost_s, 0.0);
    const int horizon = static_cast<int>(req_int("horizon_days", horizon_days, 1));
    const double h0 = req_real("hit0", hit0, 0.0, 1.0);
    const std::vector<Phase> phases = validate_phases(phase_multipliers_in);

    const double static_total = hotperm_cadence_total(std::nullopt, delta, slope, decode, cost, horizon, h0, phases);
    const double nightly_total = hotperm_cadence_total(std::optional<int>(1), delta, slope, decode, cost, horizon, h0, phases);

    std::vector<CadenceCandidate> candidates;
    const int max_t = std::min(horizon, kTRebuildMax);
    for (int t = kTRebuildMin; t <= max_t; ++t) {
        const double total = hotperm_cadence_total(std::optional<int>(t), delta, slope, decode, cost, horizon, h0, phases);
        candidates.push_back(CadenceCandidate{t, total});
    }

    // min by (total_s, interval_days)
    std::size_t best_idx = 0;
    for (std::size_t i = 1; i < candidates.size(); ++i) {
        if (candidates[i].total_s < candidates[best_idx].total_s ||
            (candidates[i].total_s == candidates[best_idx].total_s &&
             candidates[i].interval_days < candidates[best_idx].interval_days)) {
            best_idx = i;
        }
    }
    const CadenceCandidate& best = candidates[best_idx];
    const double nightly_net = static_total - nightly_total;

    HotPermCadenceReport report;
    report.delta_pp_per_day = delta;
    report.miss_rate_slope = slope;
    report.decode_steps_per_day = decode;
    report.offline_rebuild_cost_s = cost;
    report.horizon_days = horizon;
    report.optimal_interval_days = best.interval_days;
    report.optimal_total_s = best.total_s;
    report.static_total_s = static_total;
    report.nightly_total_s = nightly_total;
    report.net_saved_vs_static_s = static_total - best.total_s;
    report.nightly_net_saved_s = nightly_net;
    report.nightly_rejected = (nightly_net < 0.0);
    report.candidates = candidates;
    certify_cadence_report(report);
    return report;
}

inline HotPermCadenceReport hotperm_cadence(
    double delta_pp_per_day,
    double miss_rate_slope,
    double decode_steps_per_day = kDaySeconds,
    double offline_rebuild_cost_s = kRebuildSeconds,
    int horizon_days = kHotpermHorizonDays,
    double hit0 = kHit0,
    const std::vector<Phase>& phase_multipliers_in = default_phases())
{
    return optimize_hotperm_cadence(delta_pp_per_day, miss_rate_slope, decode_steps_per_day,
                                    offline_rebuild_cost_s, horizon_days, hit0, phase_multipliers_in);
}

inline HotPermCadenceReport evaluate_hotperm_cadence(
    double delta_pp_per_day,
    double miss_rate_slope,
    double decode_steps_per_day = kDaySeconds,
    double offline_rebuild_cost_s = kRebuildSeconds,
    int horizon_days = kHotpermHorizonDays,
    double hit0 = kHit0,
    const std::vector<Phase>& phase_multipliers_in = default_phases())
{
    return optimize_hotperm_cadence(delta_pp_per_day, miss_rate_slope, decode_steps_per_day,
                                    offline_rebuild_cost_s, horizon_days, hit0, phase_multipliers_in);
}

inline HotPermCadenceReport hotperm_cadence_controller(
    double delta_pp_per_day,
    double s,
    double daily_decode_steps = kDaySeconds,
    double rebuild_cost_s = kRebuildSeconds,
    int horizon_days = kHotpermHorizonDays,
    double hit0 = kHit0,
    const std::vector<Phase>& phase_multipliers_in = default_phases())
{
    return optimize_hotperm_cadence(delta_pp_per_day, s, daily_decode_steps, rebuild_cost_s,
                                    horizon_days, hit0, phase_multipliers_in);
}

inline HotPermCadenceReport adaptive_hotperm_cadence(
    double delta_pp_per_day,
    double s,
    double daily_decode_steps = kDaySeconds,
    double rebuild_cost_s = kRebuildSeconds,
    int horizon_days = kHotpermHorizonDays,
    double hit0 = kHit0,
    const std::vector<Phase>& phase_multipliers_in = default_phases())
{
    return hotperm_cadence_controller(delta_pp_per_day, s, daily_decode_steps, rebuild_cost_s,
                                      horizon_days, hit0, phase_multipliers_in);
}

inline int compute_optimal_rebuild_interval(
    double delta_pp_per_day,
    double s,
    double daily_decode_steps = kDaySeconds,
    double rebuild_cost_s = kRebuildSeconds,
    int horizon_days = kHotpermHorizonDays,
    double hit0 = kHit0,
    const std::vector<Phase>& phase_multipliers_in = default_phases())
{
    return hotperm_cadence_controller(delta_pp_per_day, s, daily_decode_steps, rebuild_cost_s,
                                      horizon_days, hit0, phase_multipliers_in).optimal_interval_days;
}

inline int optimal_rebuild_interval(const HotPermCadenceReport& report) {
    certify_cadence_report(report);
    return report.optimal_interval_days;
}

inline bool nightly_rebuild_admissible(const HotPermCadenceReport& report) {
    certify_cadence_report(report);
    return !report.nightly_rejected;
}

inline void require_nightly_admissible(const HotPermCadenceReport& report) {
    certify_cadence_report(report);
    if (report.nightly_rejected) {
        w139c_fail(W139CError::HotPermNightlyWaste, "nightly rebuild has negative net savings");
    }
}

// =============================================================================================
// Part B — CONTRACT_18: W138-F 24h VRAM-drift self-healer (policy parity + analytical bounds)
// Reference mirror: core_v8_5wave_265b_free2_and_vram_selfhealer.py (evaluate_vram_mitigation_policy)
// Analytical bounds: CONTRACT_18 / spot_faulttree_youngdaly_and_spine_guard.py
// =============================================================================================

// ---- W138-F policy constants (5wave mirror) ---------------------------------------------------
inline constexpr double kOverheadCap = 0.005;                                // < 0.5 %
inline constexpr double kMinFreeTriggerMib = 24.0;
inline constexpr double kEmergencyFreeMib = 12.0;
inline constexpr double kCooldownS = 180.0;
inline constexpr double kMinIdleMsDefault = 500.0;
inline constexpr double kOverheadCoefPinned = 0.26;                         // c_reset < 0.26*(F_clean-F_floor)
inline constexpr std::int64_t kGlobalCapReference = 64;                      // b4_spill_graph_global_cap reference
inline constexpr const char* kGlobalCapKillReason = "GLOBAL_CAP_REDUCTION_KILLED_N75_INV15";
inline constexpr double kDriftMibPerEvictDefault = 47.4007 / 1024.0;         // [M-mission] W136 soak interval 1
inline constexpr double kSecondsPerEvictDefault = 2688.0 / 1151.0;           // [M-mission] 44.8 min / 1151 evict

inline constexpr std::array<const char*, 4> kVramStates = {{
    "IDLE_HEALTHY", "PREVENTIVE_TRIM", "DRAIN_THEN_TRIM", "COOLDOWN"
}};
inline constexpr std::array<const char*, 4> kVramActions = {{
    "NO_OP", "TRIM_NOW", "HOLD", "DRAIN_THEN_TRIM"
}};

inline bool vram_state_known(std::string_view s) noexcept {
    for (auto v : kVramStates) if (s == v) return true;
    return false;
}
inline bool vram_action_known(std::string_view s) noexcept {
    for (auto v : kVramActions) if (s == v) return true;
    return false;
}

inline constexpr std::array<const char*, 10> kVramReasons = {{
    "GLOBAL_CAP_REDUCTION_KILLED_N75_INV15",
    "SELF_HEALER_DISABLED_NO_MITIGATION",
    "OVERHEAD_INEQUALITY_VIOLATED",
    "MID_DECODE_STALL_RISK",
    "GLOBAL_CAP_REDUCTION_TAX_NOTED",
    "HEALTHY_NO_ACTION",
    "COOLDOWN_ACTIVE",
    "EMERGENCY_DRAIN_REQUIRED",
    "TRIM_DUE_NOW",
    "AWAITING_IDLE_GAP",
}};

inline bool vram_reason_known(std::string_view s) noexcept {
    for (auto v : kVramReasons) if (s == v) return true;
    return false;
}

// ---- Analytical bounds (CONTRACT_18 / N75-Inv15 / W138-F) -------------------------------------
// Eta trim gate (minimum recovered-drift fraction for 24h zero-cliff): >= 85.3%
inline constexpr double kEtaTrimGate = 0.853;                 // [C] 85.3 %
inline constexpr double kEtaTrimMinPct = 85.3;                // [C] human-readable bound
// R_evict (GraphKey collapse / eviction-rate reduction factor): 4x
inline constexpr double kREvictDefault = 4.0;                 // [H/C] W138-C GraphKey collapse 2^B*M=192 -> B*M=48
inline constexpr double kREvictConservative = 1.0;
// Cliff horizon model (per-minute drift model, CONTRACT_18 analytical bound)
inline constexpr double kFCleanMib = 51.5;                   // [M] clean free VRAM band
inline constexpr double kDriftMibPerMin = 0.9725;            // [M-prior] 25.69 * 38.76 / 1024 = 0.97241
inline constexpr double kHorizonMin = 1440.0;                // 24h
inline constexpr double kTrimOverheadGate = 0.005;           // < 0.5 %
inline constexpr double kEvictPerMin = 25.69;
inline constexpr double kKibPerEvict = 38.76;

inline double cliff_horizon_min(double f_clean_mib, double drift_mib_per_min, double r_evict) {
    const double f = req_real("f_clean_mib", f_clean_mib, 1e-9);
    const double d = req_real("drift_mib_per_min", drift_mib_per_min, 1e-12);
    const double r = req_real("r_evict", r_evict, 1e-9);
    return f / (d / r);
}

inline double cliff_horizon_min_default_4x() {
    return cliff_horizon_min(kFCleanMib, kDriftMibPerMin, kREvictDefault);
}

inline double eta_trim_required_24h(double f_clean_mib, double drift_mib_per_min, double horizon_min, double r_evict) {
    const double f = req_real("f_clean_mib", f_clean_mib, 1e-9);
    const double d = req_real("drift_mib_per_min", drift_mib_per_min, 1e-12);
    const double h = req_real("horizon_min", horizon_min, 1e-9);
    const double r = req_real("r_evict", r_evict, 1e-9);
    const double eff_drift = d / r;
    const double drift_24h = eff_drift * h;
    return 1.0 - (f / drift_24h);
}

// ---- Minimal SHA-256 (for canonical audit hash parity) ----------------------------------------
namespace detail {

inline std::uint32_t rotr32(std::uint32_t x, std::uint32_t n) {
    return (x >> n) | (x << (32U - n));
}

struct Sha256 {
    std::array<std::uint32_t, 8> h{};
    std::array<std::uint8_t, 64> block{};
    std::uint64_t total_len = 0;
    std::size_t block_len = 0;

    Sha256() {
        h = {{0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
              0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u}};
    }

    static constexpr std::array<std::uint32_t, 64> K() {
        return {{
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        }};
    }

    void transform(const std::uint8_t* data) {
        std::array<std::uint32_t, 64> w{};
        for (int i = 0; i < 16; ++i) {
            w[static_cast<std::size_t>(i)] = (static_cast<std::uint32_t>(data[i * 4]) << 24) |
                                             (static_cast<std::uint32_t>(data[i * 4 + 1]) << 16) |
                                             (static_cast<std::uint32_t>(data[i * 4 + 2]) << 8) |
                                             (static_cast<std::uint32_t>(data[i * 4 + 3]));
        }
        for (int i = 16; i < 64; ++i) {
            const std::uint32_t s0 = rotr32(w[static_cast<std::size_t>(i - 15)], 7) ^
                                     rotr32(w[static_cast<std::size_t>(i - 15)], 18) ^
                                     (w[static_cast<std::size_t>(i - 15)] >> 3);
            const std::uint32_t s1 = rotr32(w[static_cast<std::size_t>(i - 2)], 17) ^
                                     rotr32(w[static_cast<std::size_t>(i - 2)], 19) ^
                                     (w[static_cast<std::size_t>(i - 2)] >> 10);
            w[static_cast<std::size_t>(i)] = w[static_cast<std::size_t>(i - 16)] + s0 +
                                             w[static_cast<std::size_t>(i - 7)] + s1;
        }
        std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        std::uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        const auto k = K();
        for (int i = 0; i < 64; ++i) {
            const std::uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const std::uint32_t ch = (e & f) ^ ((~e) & g);
            const std::uint32_t temp1 = hh + S1 + ch + k[static_cast<std::size_t>(i)] + w[static_cast<std::size_t>(i)];
            const std::uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t temp2 = S0 + maj;
            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const std::uint8_t* data, std::size_t len) {
        for (std::size_t i = 0; i < len; ++i) {
            block[block_len++] = data[i];
            total_len += 1;
            if (block_len == 64) {
                transform(block.data());
                block_len = 0;
            }
        }
    }

    void update(const std::string& s) {
        update(reinterpret_cast<const std::uint8_t*>(s.data()), s.size());
    }

    std::string finish_hex() {
        const std::uint64_t bit_len = total_len * 8ULL;
        std::uint8_t pad = 0x80;
        update(&pad, 1);
        std::uint8_t zero = 0x00;
        while (block_len != 56) update(&zero, 1);
        std::uint8_t len_bytes[8];
        for (int i = 0; i < 8; ++i) {
            len_bytes[7 - i] = static_cast<std::uint8_t>((bit_len >> (8 * i)) & 0xffu);
        }
        update(len_bytes, 8);
        static constexpr char hex[] = "0123456789abcdef";
        std::string out;
        out.resize(64);
        for (std::size_t i = 0; i < 8; ++i) {
            out[i * 8 + 0] = hex[(h[i] >> 28) & 0xfu];
            out[i * 8 + 1] = hex[(h[i] >> 24) & 0xfu];
            out[i * 8 + 2] = hex[(h[i] >> 20) & 0xfu];
            out[i * 8 + 3] = hex[(h[i] >> 16) & 0xfu];
            out[i * 8 + 4] = hex[(h[i] >> 12) & 0xfu];
            out[i * 8 + 5] = hex[(h[i] >> 8) & 0xfu];
            out[i * 8 + 6] = hex[(h[i] >> 4) & 0xfu];
            out[i * 8 + 7] = hex[(h[i] >> 0) & 0xfu];
        }
        return out;
    }
};

inline std::string sha256_hex(const std::string& s) {
    Sha256 st;
    st.update(s);
    return st.finish_hex();
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

inline std::string json_number(double v) {
    if (!std::isfinite(v)) {
        // Python's json rejects NaN/Inf by default; but just in case.
        if (std::isnan(v)) return "NaN";
        return (v > 0) ? "Infinity" : "-Infinity";
    }
    // Match Python json.dumps float formatting: shortest round-trip repr.
    char buf[64];
    const auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
    std::string s;
    if (ec == std::errc()) {
        s.assign(buf, static_cast<std::size_t>(ptr - buf));
    } else {
        // fallback
        std::snprintf(buf, sizeof(buf), "%.17g", v);
        s = buf;
    }
    if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos) {
        s += ".0";
    }
    // normalize -0.0
    if (s == "-0.0") s = "0.0";
    return s;
}

} // namespace detail

// ---- W138-F policy evaluator (5wave mirror) ---------------------------------------------------

struct VramMitigationConfig {
    // required
    double c_reset_s = 0.0;
    bool has_c_reset_s = false;
    double f_clean_mib = 0.0;
    bool has_f_clean_mib = false;
    double f_floor_mib = 0.0;
    bool has_f_floor_mib = false;
    // optional
    std::optional<double> overhead_cap;
    std::optional<double> min_free_trigger_mib;
    std::optional<double> emergency_free_mib;
    std::optional<double> cooldown_s;
    std::optional<double> min_idle_ms;
    std::optional<std::int64_t> b4_spill_graph_global_cap;
    std::optional<bool> graph_mem_trim_enabled;
};

struct VramMitigationTelemetry {
    // required
    double free_mib = 0.0;
    bool has_free_mib = false;
    std::int64_t evictions_since_reset = 0;
    bool has_evictions_since_reset = false;
    std::int64_t active_decode_slots = 0;
    bool has_active_decode_slots = false;
    double idle_gap_ms = 0.0;
    bool has_idle_gap_ms = false;
    // optional
    std::optional<double> cooldown_remaining_s;
    std::optional<std::int64_t> live_graphs;
    std::optional<double> gtt_mib;
    std::optional<double> drift_mib_per_evict;
    std::optional<double> seconds_per_evict;
};

struct MitigationPolicyReport {
    std::string state;
    std::string action;
    std::string verdict;
    std::vector<std::string> reasons;
    double free_mib = 0.0;
    std::int64_t evictions_since_reset = 0;
    std::int64_t active_decode_slots = 0;
    double idle_gap_ms = 0.0;
    double min_idle_ms = 0.0;
    double cooldown_remaining_s = 0.0;
    double cooldown_s = 0.0;
    bool trim_enabled = true;
    double c_reset_s = 0.0;
    double f_clean_mib = 0.0;
    double f_floor_mib = 0.0;
    double overhead_cap = 0.0;
    double min_free_trigger_mib = 0.0;
    double emergency_free_mib = 0.0;
    double drift_mib_per_evict = 0.0;
    double seconds_per_evict = 0.0;
    bool idle_safe = false;
    bool reset_due = false;
    std::int64_t n_star_evictions = 0;
    double t_period_s = 0.0;
    double overhead_frac = 0.0;
    double overhead_compact_rhs = 0.0;
    bool overhead_compact_ok = false;
    bool overhead_exact_ok = false;
    bool overhead_feasible = false;
    std::int64_t global_cap_reference = 0;
    std::optional<std::int64_t> global_cap_requested;
    bool global_cap_reduction = false;
    double cap_delay_factor = 0.0;
    double cap_capacity_tax_pct = 0.0;
    bool zero_mid_decode_stall_ok = false;
    std::string audit_sha256;
};

inline std::string mitigation_policy_canonical_json(const MitigationPolicyReport& r) {
    // Canonical JSON matching Python: json.dumps(payload, sort_keys=True, separators=(',',':'), ensure_ascii=False)
    // Keys must be sorted lexicographically.
    struct KV { std::string k; std::string v; };
    std::vector<KV> kv;
    auto add_s = [&](const char* k, const std::string& v) { kv.push_back({k, detail::json_escape(v)}); };
    auto add_b = [&](const char* k, bool v) { kv.push_back({k, v ? "true" : "false"}); };
    auto add_i = [&](const char* k, std::int64_t v) { kv.push_back({k, std::to_string(v)}); };
    auto add_n = [&](const char* k, double v) { kv.push_back({k, detail::json_number(v)}); };
    auto add_null_or_i = [&](const char* k, const std::optional<std::int64_t>& v) {
        if (v.has_value()) kv.push_back({k, std::to_string(*v)});
        else kv.push_back({k, "null"});
    };

    add_s("action", r.action);
    add_i("active_decode_slots", r.active_decode_slots);
    add_n("c_reset_s", r.c_reset_s);
    add_n("cap_capacity_tax_pct", r.cap_capacity_tax_pct);
    add_n("cap_delay_factor", r.cap_delay_factor);
    add_n("cooldown_remaining_s", r.cooldown_remaining_s);
    add_n("cooldown_s", r.cooldown_s);
    add_n("drift_mib_per_evict", r.drift_mib_per_evict);
    add_n("emergency_free_mib", r.emergency_free_mib);
    add_i("evictions_since_reset", r.evictions_since_reset);
    add_n("f_clean_mib", r.f_clean_mib);
    add_n("f_floor_mib", r.f_floor_mib);
    add_n("free_mib", r.free_mib);
    add_b("global_cap_reduction", r.global_cap_reduction);
    add_i("global_cap_reference", r.global_cap_reference);
    add_null_or_i("global_cap_requested", r.global_cap_requested);
    add_n("idle_gap_ms", r.idle_gap_ms);
    add_b("idle_safe", r.idle_safe);
    add_n("min_free_trigger_mib", r.min_free_trigger_mib);
    add_n("min_idle_ms", r.min_idle_ms);
    add_i("n_star_evictions", r.n_star_evictions);
    add_n("overhead_cap", r.overhead_cap);
    add_b("overhead_compact_ok", r.overhead_compact_ok);
    add_n("overhead_compact_rhs", r.overhead_compact_rhs);
    add_b("overhead_exact_ok", r.overhead_exact_ok);
    add_b("overhead_feasible", r.overhead_feasible);
    add_n("overhead_frac", r.overhead_frac);
    // reasons (list)
    {
        std::string arr = "[";
        for (std::size_t i = 0; i < r.reasons.size(); ++i) {
            if (i) arr += ",";
            arr += detail::json_escape(r.reasons[i]);
        }
        arr += "]";
        kv.push_back({"reasons", arr});
    }
    add_b("reset_due", r.reset_due);
    add_n("seconds_per_evict", r.seconds_per_evict);
    add_s("state", r.state);
    add_n("t_period_s", r.t_period_s);
    add_b("trim_enabled", r.trim_enabled);
    add_s("verdict", r.verdict);
    add_b("zero_mid_decode_stall_ok", r.zero_mid_decode_stall_ok);

    std::sort(kv.begin(), kv.end(), [](const KV& a, const KV& b) { return a.k < b.k; });
    std::string out = "{";
    for (std::size_t i = 0; i < kv.size(); ++i) {
        if (i) out += ",";
        out += detail::json_escape(kv[i].k);
        out += ":";
        out += kv[i].v;
    }
    out += "}";
    return out;
}

inline std::string mitigation_policy_audit_sha256(const MitigationPolicyReport& r) {
    return detail::sha256_hex(mitigation_policy_canonical_json(r));
}

struct VramDeriveResult {
    std::string state;
    std::string action;
    std::string verdict;
    std::vector<std::string> reasons;
    bool idle_safe = false;
    bool reset_due = false;
    std::int64_t n_star_evictions = 0;
    double t_period_s = 0.0;
    double overhead_frac = 0.0;
    double overhead_compact_rhs = 0.0;
    bool overhead_compact_ok = false;
    bool overhead_exact_ok = false;
    bool overhead_feasible = false;
    bool global_cap_reduction = false;
    double cap_delay_factor = 1.0;
    double cap_capacity_tax_pct = 0.0;
    bool zero_mid_decode_stall_ok = false;
};

struct VramPolicyPrimitives {
    bool trim_enabled = true;
    double c_reset_s = 0.0;
    double f_clean_mib = 0.0;
    double f_floor_mib = 0.0;
    double overhead_cap = kOverheadCap;
    double min_free_trigger_mib = kMinFreeTriggerMib;
    double emergency_free_mib = kEmergencyFreeMib;
    double min_idle_ms = kMinIdleMsDefault;
    std::optional<std::int64_t> global_cap_requested;
    double free_mib = 0.0;
    std::int64_t evictions_since_reset = 0;
    std::int64_t active_decode_slots = 0;
    double idle_gap_ms = 0.0;
    double cooldown_remaining_s = 0.0;
    double drift_mib_per_evict = kDriftMibPerEvictDefault;
    double seconds_per_evict = kSecondsPerEvictDefault;
};

inline VramDeriveResult vram_derive(const VramPolicyPrimitives& p) {
    const bool trim_enabled = p.trim_enabled;
    const double c_reset_s = p.c_reset_s;
    const double f_clean = p.f_clean_mib;
    const double f_floor = p.f_floor_mib;
    const double overhead_cap = p.overhead_cap;
    const double trig = p.min_free_trigger_mib;
    const double emerg = p.emergency_free_mib;
    const double min_idle_ms = p.min_idle_ms;
    const std::optional<std::int64_t> cap_req = p.global_cap_requested;
    const double free_mib = p.free_mib;
    const std::int64_t ev_sr = p.evictions_since_reset;
    const std::int64_t slots = p.active_decode_slots;
    const double gap = p.idle_gap_ms;
    const double crs = p.cooldown_remaining_s;
    const double drift = p.drift_mib_per_evict;
    const double spe = p.seconds_per_evict;

    const double band = f_clean - f_floor;
    const double compact_rhs = kOverheadCoefPinned * band;
    const bool compact_ok = c_reset_s < compact_rhs;
    const std::int64_t n_star = static_cast<std::int64_t>(std::floor(band / drift));
    if (n_star < 1) {
        w139c_fail(W139CError::InvalidInput, "reset band too small for a feasible period (n_star < 1)");
    }
    const double t_period = static_cast<double>(n_star) * spe;
    const double overhead_frac = c_reset_s / t_period;
    const bool exact_ok = overhead_frac < overhead_cap;
    const bool feasible = compact_ok && exact_ok;

    const bool cap_reduction = cap_req.has_value() && (*cap_req < kGlobalCapReference);
    const double cap_delay = cap_reduction ? (static_cast<double>(kGlobalCapReference) / static_cast<double>(*cap_req)) : 1.0;
    const double cap_tax = cap_reduction ? (100.0 * (1.0 - static_cast<double>(*cap_req) / static_cast<double>(kGlobalCapReference))) : 0.0;

    const bool reset_due = ev_sr >= n_star;
    const bool idle_safe = (slots == 0) || (gap >= min_idle_ms);

    std::string state;
    std::string action;
    if (!trim_enabled) {
        state = (free_mib > trig) ? "IDLE_HEALTHY" : "PREVENTIVE_TRIM";
        action = "NO_OP";
    } else if (free_mib <= emerg) {
        state = "DRAIN_THEN_TRIM";
        action = idle_safe ? "TRIM_NOW" : "DRAIN_THEN_TRIM";
    } else if (crs > 0.0) {
        state = "COOLDOWN";
        action = "HOLD";
    } else if (free_mib <= trig || reset_due) {
        state = "PREVENTIVE_TRIM";
        action = idle_safe ? "TRIM_NOW" : "HOLD";
    } else {
        state = "IDLE_HEALTHY";
        action = "NO_OP";
    }

    const bool zero_stall_ok = !(action == "TRIM_NOW" && slots > 0 && gap < min_idle_ms);

    std::string verdict;
    std::vector<std::string> reasons;
    if (cap_reduction && !trim_enabled) {
        verdict = "KILL";
        reasons.push_back(kGlobalCapKillReason);
    } else if (!trim_enabled) {
        verdict = "KILL";
        reasons.push_back("SELF_HEALER_DISABLED_NO_MITIGATION");
    } else if (!feasible) {
        verdict = "KILL";
        reasons.push_back("OVERHEAD_INEQUALITY_VIOLATED");
    } else if (!zero_stall_ok) {
        verdict = "KILL";
        reasons.push_back("MID_DECODE_STALL_RISK");
    } else if (cap_reduction) {
        verdict = "COND_GO";
        reasons.push_back("GLOBAL_CAP_REDUCTION_TAX_NOTED");
    } else if (state == "IDLE_HEALTHY" && action == "NO_OP") {
        verdict = "GO";
        reasons.push_back("HEALTHY_NO_ACTION");
    } else if (state == "COOLDOWN") {
        verdict = "COND_GO";
        reasons.push_back("COOLDOWN_ACTIVE");
    } else if (action == "DRAIN_THEN_TRIM") {
        verdict = "COND_GO";
        reasons.push_back("EMERGENCY_DRAIN_REQUIRED");
    } else if (action == "TRIM_NOW") {
        verdict = "COND_GO";
        reasons.push_back("TRIM_DUE_NOW");
    } else {
        verdict = "COND_GO";
        reasons.push_back("AWAITING_IDLE_GAP");
    }

    VramDeriveResult d;
    d.state = state;
    d.action = action;
    d.verdict = verdict;
    d.reasons = reasons;
    d.idle_safe = idle_safe;
    d.reset_due = reset_due;
    d.n_star_evictions = n_star;
    d.t_period_s = t_period;
    d.overhead_frac = overhead_frac;
    d.overhead_compact_rhs = compact_rhs;
    d.overhead_compact_ok = compact_ok;
    d.overhead_exact_ok = exact_ok;
    d.overhead_feasible = feasible;
    d.global_cap_reduction = cap_reduction;
    d.cap_delay_factor = cap_delay;
    d.cap_capacity_tax_pct = cap_tax;
    d.zero_mid_decode_stall_ok = zero_stall_ok;
    return d;
}

inline MitigationPolicyReport evaluate_vram_mitigation_policy(
    const VramMitigationConfig& config,
    const VramMitigationTelemetry& telemetry)
{
    // Required config keys
    if (!config.has_c_reset_s) w139c_fail(W139CError::InvalidInput, "config missing a required key: c_reset_s");
    if (!config.has_f_clean_mib) w139c_fail(W139CError::InvalidInput, "config missing a required key: f_clean_mib");
    if (!config.has_f_floor_mib) w139c_fail(W139CError::InvalidInput, "config missing a required key: f_floor_mib");

    const double c_reset_s = req_real("c_reset_s", config.c_reset_s, 0.0, 1e6);
    const double f_clean = req_real("f_clean_mib", config.f_clean_mib, 0.0, 1e6);
    const double f_floor = req_real("f_floor_mib", config.f_floor_mib, 0.0, 1e6);
    if (f_clean <= f_floor) {
        w139c_fail(W139CError::InvalidInput, "f_clean_mib must be greater than f_floor_mib");
    }

    const double overhead_cap = std::min(
        req_real("overhead_cap", config.overhead_cap.value_or(kOverheadCap), 0.0, 1.0),
        kOverheadCap);
    const double trig = std::max(
        req_real("min_free_trigger_mib", config.min_free_trigger_mib.value_or(kMinFreeTriggerMib), 0.0, 1e6),
        kMinFreeTriggerMib);
    const double emerg = std::max(
        req_real("emergency_free_mib", config.emergency_free_mib.value_or(kEmergencyFreeMib), 0.0, 1e6),
        kEmergencyFreeMib);
    if (emerg >= trig) {
        w139c_fail(W139CError::InvalidInput, "emergency_free_mib must be below min_free_trigger_mib");
    }
    const double cooldown_s = std::max(
        req_real("cooldown_s", config.cooldown_s.value_or(kCooldownS), 0.0, 1e12),
        kCooldownS);
    const double min_idle_ms = std::max(
        req_real("min_idle_ms", config.min_idle_ms.value_or(kMinIdleMsDefault), 0.0, 1e12),
        kMinIdleMsDefault);

    bool trim_enabled = true;
    if (config.graph_mem_trim_enabled.has_value()) {
        trim_enabled = *config.graph_mem_trim_enabled; // bool, already validated by type
    }
    std::optional<std::int64_t> cap_req;
    if (config.b4_spill_graph_global_cap.has_value()) {
        const std::int64_t v = req_int("b4_spill_graph_global_cap", *config.b4_spill_graph_global_cap, 1, 4096);
        cap_req = v;
    }

    // Required telemetry keys
    if (!telemetry.has_free_mib) w139c_fail(W139CError::InvalidInput, "telemetry missing a required key: free_mib");
    if (!telemetry.has_evictions_since_reset) w139c_fail(W139CError::InvalidInput, "telemetry missing a required key: evictions_since_reset");
    if (!telemetry.has_active_decode_slots) w139c_fail(W139CError::InvalidInput, "telemetry missing a required key: active_decode_slots");
    if (!telemetry.has_idle_gap_ms) w139c_fail(W139CError::InvalidInput, "telemetry missing a required key: idle_gap_ms");

    const double free_mib = req_real("free_mib", telemetry.free_mib, -1e6, 1e6);
    const std::int64_t ev_sr = req_int("evictions_since_reset", telemetry.evictions_since_reset, 0, 1000000000000000LL); // _MAX_INT guard
    const std::int64_t slots = req_int("active_decode_slots", telemetry.active_decode_slots, 0, 1LL << 20);
    const double gap = req_real("idle_gap_ms", telemetry.idle_gap_ms, 0.0, 1e12);
    const double crs = req_real("cooldown_remaining_s", telemetry.cooldown_remaining_s.value_or(0.0), 0.0, 1e12);

    if (telemetry.live_graphs.has_value()) {
        (void)req_int("live_graphs", *telemetry.live_graphs, 0, 1LL << 30);
    }
    if (telemetry.gtt_mib.has_value()) {
        (void)req_real("gtt_mib", *telemetry.gtt_mib, 0.0, 1e12);
    }
    const double drift = req_real("drift_mib_per_evict", telemetry.drift_mib_per_evict.value_or(kDriftMibPerEvictDefault), 1e-12, 1e6);
    const double spe = req_real("seconds_per_evict", telemetry.seconds_per_evict.value_or(kSecondsPerEvictDefault), 1e-9, 1e12);

    VramPolicyPrimitives p;
    p.trim_enabled = trim_enabled;
    p.c_reset_s = c_reset_s;
    p.f_clean_mib = f_clean;
    p.f_floor_mib = f_floor;
    p.overhead_cap = overhead_cap;
    p.min_free_trigger_mib = trig;
    p.emergency_free_mib = emerg;
    p.min_idle_ms = min_idle_ms;
    p.global_cap_requested = cap_req;
    p.free_mib = free_mib;
    p.evictions_since_reset = ev_sr;
    p.active_decode_slots = slots;
    p.idle_gap_ms = gap;
    p.cooldown_remaining_s = crs;
    p.drift_mib_per_evict = drift;
    p.seconds_per_evict = spe;

    const VramDeriveResult d = vram_derive(p);

    MitigationPolicyReport r;
    r.state = d.state;
    r.action = d.action;
    r.verdict = d.verdict;
    r.reasons = d.reasons;
    r.free_mib = free_mib;
    r.evictions_since_reset = ev_sr;
    r.active_decode_slots = slots;
    r.idle_gap_ms = gap;
    r.min_idle_ms = min_idle_ms;
    r.cooldown_remaining_s = crs;
    r.cooldown_s = cooldown_s;
    r.trim_enabled = trim_enabled;
    r.c_reset_s = c_reset_s;
    r.f_clean_mib = f_clean;
    r.f_floor_mib = f_floor;
    r.overhead_cap = overhead_cap;
    r.min_free_trigger_mib = trig;
    r.emergency_free_mib = emerg;
    r.drift_mib_per_evict = drift;
    r.seconds_per_evict = spe;
    r.idle_safe = d.idle_safe;
    r.reset_due = d.reset_due;
    r.n_star_evictions = d.n_star_evictions;
    r.t_period_s = d.t_period_s;
    r.overhead_frac = d.overhead_frac;
    r.overhead_compact_rhs = d.overhead_compact_rhs;
    r.overhead_compact_ok = d.overhead_compact_ok;
    r.overhead_exact_ok = d.overhead_exact_ok;
    r.overhead_feasible = d.overhead_feasible;
    r.global_cap_reference = kGlobalCapReference;
    r.global_cap_requested = cap_req;
    r.global_cap_reduction = d.global_cap_reduction;
    r.cap_delay_factor = d.cap_delay_factor;
    r.cap_capacity_tax_pct = d.cap_capacity_tax_pct;
    r.zero_mid_decode_stall_ok = d.zero_mid_decode_stall_ok;
    r.audit_sha256 = mitigation_policy_audit_sha256(r);

    // Post-build invariants (mirror Python __post_init__ checks)
    if (!vram_state_known(r.state)) w139c_fail(W139CError::InvalidInput, "state outside the W138-F state set");
    if (!vram_action_known(r.action)) w139c_fail(W139CError::InvalidInput, "action outside the W138-F action set");
    for (const auto& reason : r.reasons) {
        if (!vram_reason_known(reason)) w139c_fail(W139CError::InvalidInput, "reason outside the fixed allowlist");
    }
    if (r.global_cap_reference != kGlobalCapReference) {
        w139c_fail(W139CError::InvalidInput, "global_cap_reference must equal the pinned reference");
    }
    if (r.global_cap_requested.has_value()) {
        (void)req_int("global_cap_requested", *r.global_cap_requested, 1, 4096);
    }
    if (r.audit_sha256 != mitigation_policy_audit_sha256(r)) {
        w139c_fail(W139CError::VerdictTamper, "audit_sha256 inconsistent with report payload");
    }
    return r;
}

} // namespace hf::nemochonk::w139c
