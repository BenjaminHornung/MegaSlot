#pragma once

// Wave-152-D (Z38/Z41/Z42 + H231): Streaming Telemetry, Zero-Overhead Filters &
// Causal Per-Layer Adaptive HotPerm Pack
//
// Header-only, zero-dependency ISO C++20 (ZERO <regex>, ZERO __int128, ZERO HIP/CUDA
// deps; Clang/GCC -Wall -Wextra -Werror -Wpedantic clean). Every algorithm is an exact
// transcription of its primary source; deviations are called out explicitly.
//
//   Pillar 1 — Z38: Greenwald–Khanna (SIGMOD 2001) ε-quantile summary in the fully proven
//              Assadi–Joshi–Prabhu–Shah (SODA 2023, Algorithm 2) cleaned form: tuples
//              (v, g, Δ), r_min = Σg, r_max = r_min + Δ, cap g+Δ ≤ max(1, ⌊n/ℓ⌋) ≤ 2εn with
//              ℓ = ⌈1/(2ε)⌉, log2-bands, segment fold into the successor, Query(r) = first
//              j with r_max(j) > r+εn → v_{j−1}. Interior insert uses the tight
//              Δ = g_i+Δ_i−1 (≤ ⌊2εn⌋, the 2001 paper's value), which keeps the cap invariant.
//              Z41: DDSketch (Masson, Rim & Lee, PVLDB 12(12):2195, 2019): γ = (1+α)/(1−α),
//              i = ⌈log_γ x⌉, bucket (γ^{i−1}, γ^i], x̃_q = 2γ^i/(γ+1) = (1−α)γ^i,
//              lower-quantile rank ⌊1+q(n−1)⌋, collapsing-lowest Algorithms 3/4.
//   Pillar 2 — Z42: BinaryFuse8 (Graf & Lemire, JEA 2022, DOI 10.1145/3510449) transcribed
//              from the FastFilter/xorfilter reference (size factor max(1.125, 0.875 +
//              0.25·ln 1e6/ln n), segment length 2^⌊ln n/ln 3.33 + 2.25⌋, murmur64
//              mix_split, fold fingerprints, 3-way peeling, iteration-4 segment retry);
//              Maglev (Eisenbud, Cheng, Arzani, Khazaei; NSDI 2016): prime M,
//              permutation[j][i] = (offset + i·skip) mod M, round-robin permutation fill.
//   Pillar 3 — Z42: ADWIN2 (Bifet & Gavaldà, SDM 2007) exponential histogram exactly as the
//              MOA reference (Bifet 2008): 5 buckets/row, total+variance buckets, Chan–
//              Golub–LeVeque merges, clock 32 (configurable), min-cut 5; cut bounds: the
//              MOA "Formula Gener 2008" Bernstein bound and the paper's Hoeffding form
//              R·sqrt(ln(4/δ')/(2m)), δ' = δ/ln n. Bandt–Pompe (PRL 88, 174102, 2002)
//              ordinal-pattern entropy with d = 4, τ = 1, Lehmer-code pattern index.
//   Pillar 4 — H231: causal PER_LAYER_JSD_ADAPTIVE HotPerm planner (α_l ∈ [0.15, 0.85] from
//              the cross-layer min–max of JSD₂(history_l, latest_l); the planner never sees
//              the evaluation wave) vs CUMUL16W / EMA_0.50 / EMA_0.75 / SPLIT(1.00, 0.90)
//              on the pinned 28×512 silicon expert-hit JSONs (zero-<regex> parser).

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace w152d {

// ============================================================================
// Internal utilities (deterministic PRNG, 64-bit hashing, portable 128-bit high multiply)
// ============================================================================

namespace detail {

inline constexpr double kPi = 3.14159265358979323846264338327950288;
inline constexpr double kLn2 = 0.69314718055994530941723212145818;
inline constexpr double kInv2p53 = 1.0 / 9007199254740992.0;

// SplitMix64 (Steele, Lea & Flood 2014): deterministic, zero stdlib-RNG drift.
inline std::uint64_t splitmix64_step(std::uint64_t& state) noexcept {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

struct SplitMix64 {
    std::uint64_t state;
    explicit SplitMix64(std::uint64_t seed) noexcept : state(seed) {}

    std::uint64_t next_u64() noexcept { return splitmix64_step(state); }

    double uniform01() noexcept {
        return static_cast<double>(next_u64() >> 11) * kInv2p53;
    }

    double normal01() noexcept {
        const double u1 = std::max(uniform01(), 1e-300);
        const double u2 = uniform01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * kPi * u2);
    }

    double lognormal(double mu, double sigma) noexcept {
        return std::exp(mu + sigma * normal01());
    }
};

// FastFilter xorfilter reference: murmur64 finalizer, mix_split(key, seed), fingerprint.
inline std::uint64_t murmur64(std::uint64_t h) noexcept {
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h;
}

inline std::uint64_t mix_split(std::uint64_t key, std::uint64_t seed) noexcept {
    return murmur64(key + seed);
}

inline std::uint64_t fingerprint(std::uint64_t hash) noexcept {
    return hash ^ (hash >> 32);
}

// Portable ⌊a·b / 2^64⌋ without __int128 (32-bit halves, carry-exact).
inline std::uint64_t mulhi64(std::uint64_t a, std::uint64_t b) noexcept {
    const std::uint64_t a_lo = a & 0xFFFFFFFFULL;
    const std::uint64_t a_hi = a >> 32;
    const std::uint64_t b_lo = b & 0xFFFFFFFFULL;
    const std::uint64_t b_hi = b >> 32;
    const std::uint64_t ll = a_lo * b_lo;
    const std::uint64_t lh = a_lo * b_hi;
    const std::uint64_t hl = a_hi * b_lo;
    const std::uint64_t hh = a_hi * b_hi;
    const std::uint64_t mid = hl + lh;                              // < 2^65
    const std::uint64_t mid_carry = (mid < hl) ? (1ULL << 32) : 0ULL;  // 2^96 term
    const std::uint64_t lo_sum = (mid << 32) + ll;                  // mod 2^64
    const std::uint64_t lo_carry = (lo_sum < ll) ? 1ULL : 0ULL;
    return hh + (mid >> 32) + mid_carry + lo_carry;
}

inline std::uint32_t reduce32(std::uint32_t hash, std::uint32_t n) noexcept {
    return static_cast<std::uint32_t>((static_cast<std::uint64_t>(hash) * n) >> 32);
}

inline bool same_bits(double a, double b) noexcept {
    return std::memcmp(&a, &b, sizeof(double)) == 0;
}

}  // namespace detail

// ============================================================================
// PILLAR 1A (Z38): Exact Greenwald–Khanna ε-quantile summary
// ============================================================================

class GreenwaldKhannaSummary {
public:
    struct Tuple {
        double v;              // stream value
        std::uint32_t g;       // r_min(v_i) − r_min(v_{i−1})
        std::uint32_t delta;   // r_max(v_i) − r_min(v_i)
        std::uint32_t band;    // log2-age band; kFresh ⇒ arrived in the current step
    };
    static constexpr std::uint32_t kFresh = 0xFFFFFFFFu;
    static constexpr std::uint32_t kMaxBand = 63u;

    explicit GreenwaldKhannaSummary(double epsilon)
        : epsilon_(epsilon),
          ell_(static_cast<std::uint64_t>(std::ceil(1.0 / (2.0 * epsilon)))) {}

    std::uint64_t count() const noexcept { return n_; }
    std::size_t size() const noexcept { return tuples_.size(); }
    std::size_t peak_tuples() const noexcept { return peak_; }
    std::size_t bytes() const noexcept { return tuples_.size() * sizeof(Tuple); }
    std::size_t peak_bytes() const noexcept { return peak_ * sizeof(Tuple); }
    double epsilon() const noexcept { return epsilon_; }
    std::uint64_t ell() const noexcept { return ell_; }
    double min_value() const noexcept { return xmin_; }
    std::uint64_t deletes() const noexcept { return deletes_; }
    const std::vector<Tuple>& tuples() const noexcept { return tuples_; }

    std::uint64_t r_min(std::size_t i) const noexcept {
        std::uint64_t s = 0;
        for (std::size_t k = 0; k <= i; ++k) s += tuples_[k].g;
        return s;
    }
    std::uint64_t r_max(std::size_t i) const noexcept { return r_min(i) + tuples_[i].delta; }

    std::uint64_t max_gap_plus_delta() const noexcept {
        std::uint64_t m = 0;
        for (const Tuple& t : tuples_) m = std::max(m, static_cast<std::uint64_t>(t.g) + t.delta);
        return m;
    }

    std::uint64_t sum_g() const noexcept {
        std::uint64_t s = 0;
        for (const Tuple& t : tuples_) s += t.g;
        return s;
    }

    // Invariant (C): Σg = n, last tuple holds the max with Δ = 0, M ≤ max(1, ⌊n/ℓ⌋).
    bool check_invariants() const noexcept {
        if (n_ == 0) return tuples_.empty();
        if (sum_g() != n_) return false;
        if (tuples_.empty()) return false;
        if (tuples_.back().delta != 0) return false;
        for (std::size_t k = 1; k < tuples_.size(); ++k) {
            if (!(tuples_[k - 1].v <= tuples_[k].v)) return false;
        }
        const std::uint64_t t = n_ / ell_;
        return max_gap_plus_delta() <= std::max<std::uint64_t>(1, t);
    }

    void insert(double x) {
        if (std::isnan(x)) return;  // NaN never enters the summary (documented contract)
        ++n_;
        if (x < xmin_) xmin_ = x;
        // i ← first index with v_i > x
        std::size_t lo = 0;
        std::size_t hi = tuples_.size();
        while (lo < hi) {
            const std::size_t mid = lo + (hi - lo) / 2;
            if (tuples_[mid].v > x) hi = mid;
            else lo = mid + 1;
        }
        const std::size_t i = lo;
        Tuple t{x, 1u, 0u, kFresh};
        if (i == tuples_.size()) {
            tuples_.push_back(t);
        } else {
            t.delta = tuples_[i].g + tuples_[i].delta - 1u;  // tight interior rule
            tuples_.insert(tuples_.begin() + static_cast<std::ptrdiff_t>(i), t);
        }
        if (tuples_.size() > peak_) peak_ = tuples_.size();
        if (n_ % ell_ == 0) {
            const std::uint64_t t_now = n_ / ell_;
            for (Tuple& tp : tuples_) {
                if (tp.band == kFresh) {
                    tp.band = 0;
                } else {
                    const std::uint32_t b = std::min(tp.band, kMaxBand);
                    if ((t_now & ((1ULL << b) - 1ULL)) == 0 && tp.band < kMaxBand) ++tp.band;
                }
            }
            compress(t_now);
        }
    }

    // Query(r), 1 ≤ r ≤ n: returns v_{j−1} for the first j with r_max(j) > r + εn.
    double query_rank(std::uint64_t r) const {
        if (tuples_.empty()) return std::numeric_limits<double>::quiet_NaN();
        if (r < 1) r = 1;
        if (r > n_) r = n_;
        const double en = epsilon_ * static_cast<double>(n_);
        if (static_cast<double>(r) - en <= 1.0) return xmin_;
        std::uint64_t pref = 0;
        const double target = static_cast<double>(r) + en;
        for (std::size_t j = 0; j < tuples_.size(); ++j) {
            pref += tuples_[j].g;
            if (static_cast<double>(pref + tuples_[j].delta) > target) {
                return j == 0 ? tuples_[0].v : tuples_[j - 1].v;
            }
        }
        return tuples_.back().v;
    }

    // φ-quantile with r = ⌈φ n⌉ (Greenwald–Khanna §2.2.1).
    double quantile(double phi) const {
        if (n_ == 0) return std::numeric_limits<double>::quiet_NaN();
        if (!(phi > 0.0)) return xmin_;
        if (phi >= 1.0) return tuples_.back().v;
        const double rr = std::ceil(phi * static_cast<double>(n_));
        std::uint64_t r = rr >= static_cast<double>(n_) ? n_ : static_cast<std::uint64_t>(rr);
        if (r < 1) r = 1;
        return query_rank(r);
    }

private:
    // Segment fold (Assadi et al. L7–L8): merge e_i and the run of lower-band tuples
    // before it into e_{i+1} while band_i ≤ band_{i+1} and G*_i + g_{i+1} + Δ_{i+1} ≤ t.
    void compress(std::uint64_t t) {
        if (tuples_.size() < 2) return;
        std::size_t i = tuples_.size() - 2;
        for (;;) {
            bool merged = false;
            if (tuples_[i].band <= tuples_[i + 1].band) {
                std::size_t start = i;
                std::uint64_t gstar = tuples_[i].g;
                while (start > 0 && tuples_[start - 1].band < tuples_[i].band) {
                    --start;
                    gstar += tuples_[start].g;
                }
                if (gstar + tuples_[i + 1].g + tuples_[i + 1].delta <= t) {
                    tuples_[i + 1].g += static_cast<std::uint32_t>(gstar);
                    tuples_.erase(tuples_.begin() + static_cast<std::ptrdiff_t>(start),
                                  tuples_.begin() + static_cast<std::ptrdiff_t>(i + 1));
                    ++deletes_;
                    if (start == 0) return;
                    i = start - 1;  // re-check the new predecessor pair
                    merged = true;
                }
            }
            if (!merged) {
                if (i == 0) return;
                --i;
            }
        }
    }

    double epsilon_;
    std::uint64_t ell_;
    std::uint64_t n_ = 0;
    double xmin_ = std::numeric_limits<double>::infinity();
    std::vector<Tuple> tuples_;
    std::size_t peak_ = 0;
    std::uint64_t deletes_ = 0;
};

// ============================================================================
// PILLAR 1B (Z41): Exact DDSketch (relative-error, fully mergeable, collapsing-lowest)
// ============================================================================

class DDSketch {
public:
    struct Config {
        double alpha = 0.01;          // relative accuracy α
        std::size_t max_buckets = 0;  // m; 0 = unbounded (never collapses)
    };

    DDSketch() : DDSketch(Config{}) {}
    explicit DDSketch(const Config& cfg)
        : alpha_(cfg.alpha),
          gamma_((1.0 + cfg.alpha) / (1.0 - cfg.alpha)),
          log_gamma_(std::log(gamma_)),
          m_(cfg.max_buckets),
          min_nonempty_(std::numeric_limits<int>::max()),
          max_nonempty_(std::numeric_limits<int>::min()) {}

    double alpha() const noexcept { return alpha_; }
    double gamma() const noexcept { return gamma_; }
    std::uint64_t count() const noexcept { return n_; }
    std::size_t num_buckets() const noexcept { return nonempty_; }
    std::uint64_t bucket_sum() const noexcept {
        std::uint64_t s = 0;
        for (std::uint64_t c : counts_) s += c;
        return s;
    }
    std::size_t max_buckets() const noexcept { return m_; }
    std::size_t collapses() const noexcept { return collapses_; }
    std::uint64_t zero_count() const noexcept { return zero_; }
    int min_index() const noexcept { return min_nonempty_; }
    int max_index() const noexcept { return max_nonempty_; }
    double min_value() const noexcept { return min_; }
    double max_value() const noexcept { return max_; }
    std::uint64_t bucket(int i) const noexcept {
        const std::int64_t k = static_cast<std::int64_t>(i) - base_;
        if (k < 0 || k >= static_cast<std::int64_t>(counts_.size())) return 0;
        return counts_[static_cast<std::size_t>(k)];
    }

    // i = ⌈log_γ x⌉ (Algorithm 1).
    int index_of(double x) const {
        return static_cast<int>(std::ceil(std::log(x) / log_gamma_));
    }

    // x̃ = 2γ^i / (γ + 1) = (1−α)γ^i (Lemma 2).
    double key_of(int i) const {
        return 2.0 * std::pow(gamma_, static_cast<double>(i)) / (gamma_ + 1.0);
    }

    void insert(double x) {
        if (std::isnan(x)) return;
        ++n_;
        if (x < min_) min_ = x;
        if (x > max_) max_ = x;
        if (x <= 0.0) {  // paper keeps a dedicated zero bucket; negatives never occur for latencies
            if (x == 0.0) ++zero_;
            else ++negative_;
            return;
        }
        const int i = index_of(x);
        ensure_index(i);
        if (counts_[static_cast<std::size_t>(i - base_)]++ == 0) ++nonempty_;
        if (i < min_nonempty_) min_nonempty_ = i;
        if (i > max_nonempty_) max_nonempty_ = i;
        if (m_ != 0 && nonempty_ > m_) collapse_step();  // Algorithm 3 (single step)
    }

    // Algorithm 4: index-wise sum, then collapse-lowest while |{j : B_j > 0}| > m.
    void merge(const DDSketch& other) {
        const int obase = other.base_;
        for (std::size_t k = 0; k < other.counts_.size(); ++k) {
            if (other.counts_[k] == 0) continue;
            const int i = obase + static_cast<int>(k);
            ensure_index(i);
            const std::size_t slot = static_cast<std::size_t>(i - base_);
            const std::uint64_t before = counts_[slot];
            counts_[slot] = before + other.counts_[k];
            if (before == 0) ++nonempty_;
            if (i < min_nonempty_) min_nonempty_ = i;
            if (i > max_nonempty_) max_nonempty_ = i;
        }
        n_ += other.n_;
        zero_ += other.zero_;
        negative_ += other.negative_;
        if (other.min_ < min_) min_ = other.min_;
        if (other.max_ > max_) max_ = other.max_;
        if (other.nonempty_ == 0 && nonempty_ == 0) {
            min_nonempty_ = std::numeric_limits<int>::max();
            max_nonempty_ = std::numeric_limits<int>::min();
        }
        if (m_ != 0) {
            while (nonempty_ > m_) collapse_step();
        }
    }

    // Algorithm 2: first bucket whose cumulative count exceeds q(n−1); returns 2γ^i/(γ+1).
    double quantile(double q) const {
        if (n_ == 0) return std::numeric_limits<double>::quiet_NaN();
        if (nonempty_ == 0) return 0.0;
        if (!(q > 0.0)) return min_value();
        if (q >= 1.0) return key_of(max_nonempty_);
        const double rank = q * static_cast<double>(n_ - 1);
        std::uint64_t count = zero_ + negative_;
        if (static_cast<double>(count) > rank) return 0.0;
        int i = min_nonempty_;
        count += bucket(i);
        while (static_cast<double>(count) <= rank) {
            i = next_nonempty(i);
            if (i > max_nonempty_) return key_of(max_nonempty_);  // ran off the end: no more non-empty buckets
            count += bucket(i);
        }
        return key_of(i);
    }

    // Bit-identical bucket maps (over the union of inhabited index ranges) and counts.
    bool same_state(const DDSketch& other) const {
        if (n_ != other.n_ || nonempty_ != other.nonempty_ || zero_ != other.zero_ ||
            negative_ != other.negative_ || min_nonempty_ != other.min_nonempty_ ||
            max_nonempty_ != other.max_nonempty_) {
            return false;
        }
        for (int i = min_nonempty_; i <= max_nonempty_; ++i) {
            if (bucket(i) != other.bucket(i)) return false;
        }
        return true;
    }

private:
    void ensure_index(int i) {
        const std::int64_t k = static_cast<std::int64_t>(i) - base_;
        if (k >= 0 && k < static_cast<std::int64_t>(counts_.size())) return;
        if (k < 0) {
            counts_.insert(counts_.begin(), static_cast<std::size_t>(-k), 0);
            base_ = i;
        } else {
            counts_.resize(static_cast<std::size_t>(k) + 1, 0);
        }
    }

    int next_nonempty(int i) const {
        std::size_t k = static_cast<std::size_t>(i - base_) + 1;
        for (; k < counts_.size(); ++k) {
            if (counts_[k] != 0) return base_ + static_cast<int>(k);
        }
        return std::numeric_limits<int>::max();
    }

    // Collapse the lowest non-empty bucket into the next lowest (B_{i1} += B_{i0}; B_{i0} = 0).
    void collapse_step() {
        const int i0 = min_nonempty_;
        const int i1 = next_nonempty(i0);
        if (i1 == std::numeric_limits<int>::max()) {
            min_nonempty_ = max_nonempty_;
            return;
        }
        counts_[static_cast<std::size_t>(i1 - base_)] += counts_[static_cast<std::size_t>(i0 - base_)];
        counts_[static_cast<std::size_t>(i0 - base_)] = 0;
        --nonempty_;
        ++collapses_;
        min_nonempty_ = i1;
    }

    double alpha_;
    double gamma_;
    double log_gamma_;
    std::size_t m_;
    std::uint64_t n_ = 0;
    std::uint64_t zero_ = 0;
    std::uint64_t negative_ = 0;
    std::size_t nonempty_ = 0;
    std::size_t collapses_ = 0;
    int base_ = 0;
    int min_nonempty_ = std::numeric_limits<int>::max();
    int max_nonempty_ = std::numeric_limits<int>::min();
    double min_ = std::numeric_limits<double>::infinity();
    double max_ = std::numeric_limits<double>::infinity() * -1.0;
    std::vector<std::uint64_t> counts_;
};

// ============================================================================
// PILLAR 2A (Z42): Exact BinaryFuse8 filter (Graf & Lemire 2022; FastFilter reference)
// ============================================================================

class BinaryFuse8 {
public:
    struct BuildResult {
        bool ok = false;
        int iterations = 0;
    };
    static constexpr int kMaxIterations = 1024;

    // Keys must be non-empty; duplicates are pruned internally (reference behaviour).
    static BuildResult build(const std::vector<std::uint64_t>& keys_in, BinaryFuse8& out) {
        std::vector<std::uint64_t> keys(keys_in);
        out = BinaryFuse8{};
        const std::size_t size0 = keys.size();
        if (size0 == 0) return BuildResult{false, 0};
        out.initialize_parameters(size0);
        std::uint64_t rngcounter = 1;
        out.seed_ = detail::splitmix64_step(rngcounter);
        const std::uint32_t capacity = static_cast<std::uint32_t>(out.fingerprints_.size());
        const std::size_t cap = capacity;

        std::vector<std::uint32_t> alone(cap);
        std::vector<std::uint8_t> t2count(cap);
        std::vector<std::uint64_t> t2hash(cap);
        std::vector<std::uint64_t> reverse_order;
        std::vector<std::uint8_t> reverse_h;
        reverse_order.reserve(size0 + 1);
        reverse_h.reserve(size0);

        int iterations = 0;
        std::size_t size = size0;
        for (;;) {
            ++iterations;
            if (iterations > kMaxIterations) return BuildResult{false, iterations};
            if (size > 4 && size < 1000000) {
                // Reference: every 4th iteration swap to the smaller segment length (same capacity).
                switch (iterations % 4) {
                    case 2:
                        out.segment_length_ /= 2;
                        out.segment_length_mask_ = out.segment_length_ - 1;
                        out.segment_count_ = out.segment_count_ * 2 + 2;
                        out.segment_count_length_ = out.segment_count_ * out.segment_length_;
                        break;
                    case 3:
                        out.segment_length_ *= 2;
                        out.segment_length_mask_ = out.segment_length_ - 1;
                        out.segment_count_ = out.segment_count_ / 2 - 1;
                        out.segment_count_length_ = out.segment_count_ * out.segment_length_;
                        break;
                    default:
                        break;
                }
            }

            std::vector<std::uint64_t> hashes(size);
            for (std::size_t i = 0; i < size; ++i) {
                hashes[i] = detail::mix_split(keys[i], out.seed_);
            }
            std::sort(hashes.begin(), hashes.end());

            std::fill(t2count.begin(), t2count.end(), static_cast<std::uint8_t>(0));
            std::fill(t2hash.begin(), t2hash.end(), 0ULL);
            int error = 0;
            std::uint32_t duplicates = 0;
            for (std::size_t i = 0; i < size; ++i) {
                const std::uint64_t hash = hashes[i];
                const H3 p = out.get_hash_from_hash(hash);
                t2count[p.h0] = static_cast<std::uint8_t>(t2count[p.h0] + 4);
                t2hash[p.h0] ^= hash;
                t2count[p.h1] = static_cast<std::uint8_t>(t2count[p.h1] + 4);
                t2count[p.h1] ^= 1;
                t2hash[p.h1] ^= hash;
                t2count[p.h2] = static_cast<std::uint8_t>(t2count[p.h2] + 4);
                t2count[p.h2] ^= 2;
                t2hash[p.h2] ^= hash;
                if ((t2hash[p.h0] & t2hash[p.h1] & t2hash[p.h2]) == 0) {
                    if ((t2hash[p.h0] == 0 && t2count[p.h0] == 8) ||
                        (t2hash[p.h1] == 0 && t2count[p.h1] == 8) ||
                        (t2hash[p.h2] == 0 && t2count[p.h2] == 8)) {
                        ++duplicates;
                        t2count[p.h0] = static_cast<std::uint8_t>(t2count[p.h0] - 4);
                        t2hash[p.h0] ^= hash;
                        t2count[p.h1] = static_cast<std::uint8_t>(t2count[p.h1] - 4);
                        t2count[p.h1] ^= 1;
                        t2hash[p.h1] ^= hash;
                        t2count[p.h2] = static_cast<std::uint8_t>(t2count[p.h2] - 4);
                        t2count[p.h2] ^= 2;
                        t2hash[p.h2] ^= hash;
                    }
                }
                if (t2count[p.h0] < 4 || t2count[p.h1] < 4 || t2count[p.h2] < 4) error = 1;
            }
            if (error == 1) {
                out.seed_ = detail::splitmix64_step(rngcounter);
                continue;
            }

            // Peeling: queue slots touched by exactly one key; strip them in reverse.
            std::size_t qsize = 0;
            for (std::uint32_t i = 0; i < capacity; ++i) {
                if ((t2count[i] >> 2) == 1) alone[qsize++] = i;
            }
            reverse_order.clear();
            reverse_h.clear();
            std::size_t stacksize = 0;
            while (qsize > 0) {
                const std::uint32_t index = alone[--qsize];
                if ((t2count[index] >> 2) != 1) continue;
                const std::uint64_t hash = t2hash[index];
                const std::uint8_t found = static_cast<std::uint8_t>(t2count[index] & 3);
                reverse_h.push_back(found);
                reverse_order.push_back(hash);
                ++stacksize;
                const H3 p = out.get_hash_from_hash(hash);
                const std::array<std::uint32_t, 3> idx3{p.h0, p.h1, p.h2};
                for (int t = 1; t <= 2; ++t) {
                    const int slot = (static_cast<int>(found) + t) % 3;
                    const std::uint32_t other = idx3[static_cast<std::size_t>(slot)];
                    const std::uint8_t f = static_cast<std::uint8_t>(slot);
                    if ((t2count[other] >> 2) == 2) alone[qsize++] = other;
                    t2count[other] = static_cast<std::uint8_t>(t2count[other] - 4);
                    t2count[other] ^= f;
                    t2hash[other] ^= hash;
                }
            }

            if (stacksize + duplicates == size) {
                size = stacksize;
                break;
            }
            if (duplicates > 0) {
                std::sort(keys.begin(), keys.end());
                keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
                size = keys.size();
            }
            out.seed_ = detail::splitmix64_step(rngcounter);
        }
        if (size == 0) return BuildResult{true, iterations};
        (void)size0;

        for (std::size_t i = size; i-- > 0;) {
            const std::uint64_t hash = reverse_order[i];
            const std::uint8_t xor2 = static_cast<std::uint8_t>(detail::fingerprint(hash));
            const H3 p = out.get_hash_from_hash(hash);
            const std::uint8_t found = reverse_h[i];
            std::array<std::uint32_t, 5> h012{p.h0, p.h1, p.h2, p.h0, p.h1};
            const std::uint32_t f = h012[found];
            const std::uint32_t f1 = h012[found + 1];
            const std::uint32_t f2 = h012[found + 2];
            out.fingerprints_[f] = static_cast<std::uint8_t>(xor2 ^ out.fingerprints_[f1] ^
                                                             out.fingerprints_[f2]);
        }
        out.size_ = size;
        out.iterations_ = iterations;
        return BuildResult{true, iterations};
    }

    bool contains(std::uint64_t key) const noexcept {
        const std::uint64_t hash = detail::mix_split(key, seed_);
        std::uint8_t f = static_cast<std::uint8_t>(detail::fingerprint(hash));
        const H3 p = get_hash_from_hash(hash);
        f = static_cast<std::uint8_t>(f ^ fingerprints_[p.h0] ^ fingerprints_[p.h1] ^
                                      fingerprints_[p.h2]);
        return f == 0;
    }

    struct H3 {
        std::uint32_t h0;
        std::uint32_t h1;
        std::uint32_t h2;
    };
    H3 positions(std::uint64_t key) const noexcept { return get_hash_from_hash(detail::mix_split(key, seed_)); }

    std::size_t bytes() const noexcept { return fingerprints_.size(); }
    std::size_t key_count() const noexcept { return size_; }
    double bits_per_key() const noexcept {
        return size_ == 0 ? 0.0 : 8.0 * static_cast<double>(fingerprints_.size()) / static_cast<double>(size_);
    }
    int iterations() const noexcept { return iterations_; }
    std::uint32_t segment_length() const noexcept { return segment_length_; }
    std::uint32_t segment_count() const noexcept { return segment_count_; }

    static std::uint32_t calculate_segment_length(std::size_t size) {
        if (size == 0) return 4;
        const double l = std::floor(std::log(static_cast<double>(size)) / std::log(3.33) + 2.25);
        std::uint64_t shift = l <= 0.0 ? 0ULL : static_cast<std::uint64_t>(l);
        if (shift > 31) shift = 31;
        std::uint64_t sl = 1ULL << shift;
        if (sl > 262144ULL) sl = 262144ULL;
        return static_cast<std::uint32_t>(sl);
    }

    static double calculate_size_factor(std::size_t size) {
        (void)size;
        return std::max(1.125, 0.875 + 0.25 * std::log(1000000.0) / std::log(static_cast<double>(size)));
    }

private:
    void initialize_parameters(std::size_t size) {
        const std::uint32_t arity = 3;
        segment_length_ = calculate_segment_length(size);
        segment_length_mask_ = segment_length_ - 1;
        std::uint32_t capacity = 0;
        if (size > 1) {
            const double size_factor = calculate_size_factor(size);
            capacity = static_cast<std::uint32_t>(std::round(static_cast<double>(size) * size_factor));
        }
        std::uint64_t total_segment_count = (static_cast<std::uint64_t>(capacity) + segment_length_ - 1) / segment_length_;
        if (total_segment_count < arity) total_segment_count = arity;
        segment_count_ = static_cast<std::uint32_t>(total_segment_count - (arity - 1));
        segment_count_length_ = segment_count_ * segment_length_;
        fingerprints_.assign(static_cast<std::size_t>(total_segment_count) * segment_length_, 0);
    }

    H3 get_hash_from_hash(std::uint64_t hash) const noexcept {
        const std::uint64_t hi = detail::mulhi64(hash, static_cast<std::uint64_t>(segment_count_length_));
        const std::uint32_t h0 = static_cast<std::uint32_t>(hi);
        std::uint32_t h1 = h0 + segment_length_;
        std::uint32_t h2 = h1 + segment_length_;
        h1 ^= static_cast<std::uint32_t>(hash >> 18) & segment_length_mask_;
        h2 ^= static_cast<std::uint32_t>(hash) & segment_length_mask_;
        return H3{h0, h1, h2};
    }

    std::uint64_t seed_ = 0;
    std::uint32_t segment_length_ = 0;
    std::uint32_t segment_length_mask_ = 0;
    std::uint32_t segment_count_ = 0;
    std::uint32_t segment_count_length_ = 0;
    std::size_t size_ = 0;
    int iterations_ = 0;
    std::vector<std::uint8_t> fingerprints_;
};

// Comparator: classic k-probe Bloom filter sized for a target false-positive rate.
class BloomFilter {
public:
    static BloomFilter build(const std::vector<std::uint64_t>& keys, double target_fpr,
                             std::uint64_t seed = 0x123456789ABCDEFULL) {
        BloomFilter bf;
        const double n = static_cast<double>(keys.size());
        bf.seed_ = seed;
        bf.key_count_ = keys.size();
        bf.bits_ = static_cast<std::uint64_t>(std::ceil(-n * std::log(target_fpr) / (kLn2 * kLn2)));
        bf.bytes_.assign(static_cast<std::size_t>((bf.bits_ + 7) / 8), 0);
        const double k_real = static_cast<double>(bf.bits_) / n * kLn2;
        bf.k_ = static_cast<int>(std::lround(k_real));
        if (bf.k_ < 1) bf.k_ = 1;
        for (std::uint64_t key : keys) {
            const std::uint64_t h1 = detail::mix_split(key, bf.seed_);
            const std::uint64_t h2 = detail::mix_split(key, bf.seed_ ^ 0xA5A5A5A5A5A5A5A5ULL) | 1ULL;
            for (int i = 0; i < bf.k_; ++i) {
                const std::uint64_t idx = (h1 + static_cast<std::uint64_t>(i) * h2) % bf.bits_;
                bf.bytes_[static_cast<std::size_t>(idx >> 3)] |= static_cast<std::uint8_t>(1u << (idx & 7));
            }
        }
        return bf;
    }

    bool contains(std::uint64_t key) const noexcept {
        const std::uint64_t h1 = detail::mix_split(key, seed_);
        const std::uint64_t h2 = detail::mix_split(key, seed_ ^ 0xA5A5A5A5A5A5A5A5ULL) | 1ULL;
        for (int i = 0; i < k_; ++i) {
            const std::uint64_t idx = (h1 + static_cast<std::uint64_t>(i) * h2) % bits_;
            if ((bytes_[static_cast<std::size_t>(idx >> 3)] & (1u << (idx & 7))) == 0) return false;
        }
        return true;
    }

    std::size_t bytes() const noexcept { return bytes_.size(); }
    std::uint64_t bits() const noexcept { return bits_; }
    int probes() const noexcept { return k_; }
    double bits_per_key() const noexcept {
        return static_cast<double>(bits_) / static_cast<double>(key_count_);
    }
    std::size_t key_count_ = 0;

private:
    static constexpr double kLn2 = 0.69314718055994530941723212145818;
    std::uint64_t seed_ = 0;
    std::uint64_t bits_ = 0;
    int k_ = 0;
    std::vector<std::uint8_t> bytes_;
};

// ============================================================================
// PILLAR 2A helper: FastCDC-style content-defined chunker (gear rolling hash, single mask)
// ============================================================================

// Produces realistic variable-length content-defined chunk keys: a 31-bit gear hash rolls
// over the bytes and a boundary is declared where (hash & mask) == 0, with FastCDC's
// minimum/maximum chunk sizes (single-mask variant of Xia et al., SIGMOD 2016).
class FastCdcChunker {
public:
    FastCdcChunker(std::uint64_t seed, std::uint32_t mask, std::size_t min_size, std::size_t max_size)
        : gear_(make_gear(seed)), mask_(mask), min_(min_size), max_(max_size) {}

    // Byte offsets of chunk ends; the last offset equals data.size().
    std::vector<std::size_t> boundaries(std::string_view data) const {
        std::vector<std::size_t> out;
        const std::size_t n = data.size();
        std::size_t start = 0;
        while (start < n) {
            std::size_t end = std::min(n, start + max_);
            if (start + min_ < n) {
                std::uint32_t h = 0;
                for (std::size_t i = start + min_; i < end; ++i) {
                    h = ((h << 1) + gear_[static_cast<std::uint8_t>(data[i])]) & 0x7FFFFFFFu;
                    if ((h & mask_) == 0) {
                        end = i + 1;
                        break;
                    }
                }
            } else {
                end = n;
            }
            out.push_back(end);
            start = end;
        }
        return out;
    }

    // 64-bit content key of a chunk (word-wise murmur64 chain; length-mixed).
    static std::uint64_t chunk_key(std::string_view chunk) noexcept {
        std::uint64_t h = 0x9E3779B97F4A7C15ULL ^ static_cast<std::uint64_t>(chunk.size());
        std::size_t i = 0;
        for (; i + 8 <= chunk.size(); i += 8) {
            std::uint64_t w = 0;
            std::memcpy(&w, chunk.data() + i, sizeof(w));
            h = detail::murmur64(h ^ w);
        }
        std::uint64_t tail = 0;
        for (; i < chunk.size(); ++i) tail = (tail << 8) | static_cast<std::uint8_t>(chunk[i]);
        h = detail::murmur64(h ^ tail);
        return detail::murmur64(h ^ (static_cast<std::uint64_t>(chunk.size()) * 0xD6E8FEB86659FD93ULL));
    }

private:
    static std::array<std::uint32_t, 256> make_gear(std::uint64_t seed) {
        detail::SplitMix64 rng(seed);
        std::array<std::uint32_t, 256> g{};
        for (std::uint32_t& v : g) v = static_cast<std::uint32_t>(rng.next_u64() & 0x7FFFFFFFu);
        return g;
    }

    std::array<std::uint32_t, 256> gear_;
    std::uint32_t mask_;
    std::size_t min_;
    std::size_t max_;
};
// ============================================================================
// PILLAR 2B (Z42): Exact Maglev consistent hashing (NSDI 2016)
// ============================================================================

class MaglevTable {
public:
    static constexpr std::size_t kDefaultM = 65537;  // prime (> 100 × N for N ≤ 655)

    // permutation[j] = (offset + j · skip) mod M — a true permutation of [0, M) because M is prime and
    // skip ∈ [1, M−1]; (offset, skip) depend on the backend name ONLY, never on the backend set, which is
    // what makes membership changes minimally disruptive (Eisenbud et al. §3.4).
    static std::vector<std::uint32_t> permutation(std::uint64_t node, std::size_t M) {
        const std::uint64_t offset = detail::murmur64(node + 0x5DEECE66DULL) % M;
        const std::uint64_t skip = (detail::murmur64(node + 0x2545F4914F6CDD1DULL) % (M - 1)) + 1;
        std::vector<std::uint32_t> perm(M);
        for (std::size_t j = 0; j < M; ++j) {
            perm[j] = static_cast<std::uint32_t>((offset + j * skip) % M);
        }
        return perm;
    }

    static MaglevTable build(const std::vector<std::uint64_t>& nodes, std::size_t M = kDefaultM) {
        MaglevTable t;
        t.m_ = M;
        t.nodes_ = nodes;
        const std::size_t n = nodes.size();
        t.lookup_.assign(M, -1);
        if (n == 0) return t;
        std::vector<std::vector<std::uint32_t>> perm(n);
        for (std::size_t i = 0; i < n; ++i) {
            perm[i] = permutation(nodes[i], M);
        }
        // Round-robin fill: round h lets backend h mod N claim the next free slot on its permutation.
        std::vector<std::size_t> next(n, 0);
        for (std::size_t h = 0; h < M; ++h) {
            const std::size_t i = h % n;
            bool placed = false;
            while (next[i] < M) {
                const std::uint32_t c = perm[i][next[i]++];
                if (t.lookup_[c] < 0) {
                    t.lookup_[c] = static_cast<std::int32_t>(i);
                    placed = true;
                    break;
                }
            }
            if (!placed) {  // permutation exhausted (practically impossible for prime M): linear fill
                for (std::size_t c = 0; c < M; ++c) {
                    if (t.lookup_[c] < 0) {
                        t.lookup_[c] = static_cast<std::int32_t>(i);
                        break;
                    }
                }
            }
        }
        return t;
    }

    std::uint32_t lookup(std::uint64_t key_hash) const noexcept {
        return static_cast<std::uint32_t>(lookup_[key_hash % m_]);
    }

    std::size_t size() const noexcept { return m_; }
    std::size_t node_count() const noexcept { return nodes_.size(); }
    const std::vector<std::int32_t>& table() const noexcept { return lookup_; }
    const std::vector<std::uint64_t>& nodes() const noexcept { return nodes_; }

    std::vector<std::size_t> slots_per_node() const {
        std::vector<std::size_t> c(nodes_.size(), 0);
        for (std::int32_t v : lookup_) {
            if (v >= 0) ++c[static_cast<std::size_t>(v)];
        }
        return c;
    }

    std::size_t node_index(std::uint64_t node) const {
        for (std::size_t i = 0; i < nodes_.size(); ++i) {
            if (nodes_[i] == node) return i;
        }
        return nodes_.size();
    }

private:
    std::size_t m_ = 0;
    std::vector<std::int32_t> lookup_;
    std::vector<std::uint64_t> nodes_;
};

// ============================================================================
// PILLAR 3A (Z42): Exact ADWIN2 (Bifet & Gavaldà 2007; MOA reference structure)
// ============================================================================

enum class AdwinCutBound : std::uint8_t {
    BernsteinMoa,     // MOA "Formula Gener 2008": assumes [0, 1]-bounded values (range term R = 1)
    BernsteinRange,   // Bifet & Gavaldà 2007 eq. 3.1 with the observed window range R (scale-invariant)
    Hoeffding,        // paper's Hoeffding form R·sqrt(ln(4/δ')/(2m))
};

struct AdwinConfig {
    double delta = 0.002;                       // MOA DELTA
    int clock = 32;                             // MOA mintClock (1 = paper's every-step variant)
    int min_window = 10;                        // MOA mintMinimLongitudWindow
    int min_cut_window = 5;                     // MOA mintMinWinLength
    AdwinCutBound bound = AdwinCutBound::BernsteinMoa;
};

class AdwinDriftDetector {
public:
    static constexpr int kMaxBuckets = 5;  // MOA MAXBUCKETS (rows hold up to 6 momentarily)

    explicit AdwinDriftDetector(const AdwinConfig& cfg = AdwinConfig{}) : cfg_(cfg) {
        rows_.emplace_back();
    }

    bool set_input(double x);
    double estimation() const noexcept { return width_ == 0 ? 0.0 : total_ / static_cast<double>(width_); }
    double variance() const noexcept { return width_ == 0 ? 0.0 : variance_ / static_cast<double>(width_); }
    int width() const noexcept { return width_; }
    std::uint64_t time() const noexcept { return time_; }
    std::uint64_t detections() const noexcept { return detections_; }
    std::int64_t last_detect_time() const noexcept { return last_detect_time_; }
    std::size_t buckets() const noexcept { return static_cast<std::size_t>(bucket_number_); }
    std::size_t current_buckets() const noexcept {  // Σ row sizes = the actual number of live buckets, O(log W)
        std::size_t s = 0;
        for (const Row& row : rows_) s += static_cast<std::size_t>(row.bucket_size_row);
        return s;
    }
    std::size_t max_buckets_used() const noexcept { return static_cast<std::size_t>(max_buckets_used_); }
    double width_range() const noexcept;  // max − min over the current window (exact, from buckets)

    // Diagnostics of the most recent cut that passed the bound (n0/u0 = older part, n1/u1 = newer part).
    struct CutInfo {
        int n0 = 0;
        int n1 = 0;
        double mean0 = 0.0;
        double mean1 = 0.0;
        double window_variance = 0.0;
        double window_range = 0.0;
        double epsilon = 0.0;
        std::uint64_t time = 0;
    };
    const CutInfo& last_cut() const noexcept { return last_cut_; }

private:
    struct Row {
        int bucket_size_row = 0;
        std::array<double, kMaxBuckets + 1> total{};
        std::array<double, kMaxBuckets + 1> variance{};
        std::array<double, kMaxBuckets + 1> mn{};
        std::array<double, kMaxBuckets + 1> mx{};
    };

    void insert_bucket(Row& row, double total, double variance, double mn, double mx) {
        const int k = row.bucket_size_row;
        ++row.bucket_size_row;
        row.total[static_cast<std::size_t>(k)] = total;
        row.variance[static_cast<std::size_t>(k)] = variance;
        row.mn[static_cast<std::size_t>(k)] = mn;
        row.mx[static_cast<std::size_t>(k)] = mx;
        ++bucket_number_;
        if (bucket_number_ > max_buckets_used_) max_buckets_used_ = bucket_number_;
    }

    static void compress_row(Row& row, int number_items_deleted) {
        for (int k = number_items_deleted; k <= kMaxBuckets; ++k) {
            row.total[static_cast<std::size_t>(k - number_items_deleted)] = row.total[static_cast<std::size_t>(k)];
            row.variance[static_cast<std::size_t>(k - number_items_deleted)] = row.variance[static_cast<std::size_t>(k)];
            row.mn[static_cast<std::size_t>(k - number_items_deleted)] = row.mn[static_cast<std::size_t>(k)];
            row.mx[static_cast<std::size_t>(k - number_items_deleted)] = row.mx[static_cast<std::size_t>(k)];
        }
        for (int k = 1; k <= number_items_deleted; ++k) {
            row.total[static_cast<std::size_t>(kMaxBuckets - k + 1)] = 0.0;
            row.variance[static_cast<std::size_t>(kMaxBuckets - k + 1)] = 0.0;
            row.mn[static_cast<std::size_t>(kMaxBuckets - k + 1)] = 0.0;
            row.mx[static_cast<std::size_t>(kMaxBuckets - k + 1)] = 0.0;
        }
        row.bucket_size_row -= number_items_deleted;
    }

    void insert_element(double x);
    void compress_buckets();
    int delete_element();
    double epsilon_cut(int n0, int n1) const;
    bool cut_expression(int n0, int n1, double u0, double u1, double v0, double v1,
                        double absvalue) const;

    AdwinConfig cfg_;
    std::vector<Row> rows_;
    int last_bucket_row_ = 0;
    double total_ = 0.0;
    double variance_ = 0.0;
    int width_ = 0;
    int bucket_number_ = 0;
    int max_buckets_used_ = 0;
    std::uint64_t time_ = 0;
    std::uint64_t detections_ = 0;
    std::int64_t last_detect_time_ = -1;
    double width_sum_ = 0.0;
    CutInfo last_cut_{};
};

inline double AdwinDriftDetector::width_range() const noexcept {
    double lo = std::numeric_limits<double>::infinity();
    double hi = -std::numeric_limits<double>::infinity();
    for (const Row& row : rows_) {
        for (int k = 0; k < row.bucket_size_row; ++k) {
            lo = std::min(lo, row.mn[static_cast<std::size_t>(k)]);
            hi = std::max(hi, row.mx[static_cast<std::size_t>(k)]);
        }
    }
    if (!(hi > lo)) return 0.0;
    return hi - lo;
}

inline void AdwinDriftDetector::insert_element(double x) {
    ++width_;
    insert_bucket(rows_[0], x, 0.0, x, x);
    if (width_ > 1) {
        const double prev_mean = total_ / static_cast<double>(width_ - 1);
        const double inc = static_cast<double>(width_ - 1) * (x - prev_mean) * (x - prev_mean) /
                           static_cast<double>(width_);
        variance_ += inc;
    }
    total_ += x;
    compress_buckets();
}

inline void AdwinDriftDetector::compress_buckets() {
    int i = 0;
    std::size_t r = 0;
    while (r < rows_.size()) {
        if (rows_[r].bucket_size_row != kMaxBuckets + 1) break;
        if (r + 1 >= rows_.size()) {
            rows_.emplace_back();  // may reallocate: no references are held across this point
            ++last_bucket_row_;
        }
        const double n1 = static_cast<double>(1 << i);
        const double n2 = n1;
        const double u1 = rows_[r].total[0] / n1;
        const double u2 = rows_[r].total[1] / n2;
        const double inc = n1 * n2 * (u1 - u2) * (u1 - u2) / (n1 + n2);
        const double merged_total = rows_[r].total[0] + rows_[r].total[1];
        const double merged_var = rows_[r].variance[0] + rows_[r].variance[1] + inc;
        const double merged_mn = std::min(rows_[r].mn[0], rows_[r].mn[1]);
        const double merged_mx = std::max(rows_[r].mx[0], rows_[r].mx[1]);
        insert_bucket(rows_[r + 1], merged_total, merged_var, merged_mn, merged_mx);
        compress_row(rows_[r], 2);
        if (rows_[r + 1].bucket_size_row <= kMaxBuckets) break;
        ++r;
        ++i;
    }
}

inline int AdwinDriftDetector::delete_element() {
    Row& node = rows_.back();
    const int n1 = 1 << last_bucket_row_;
    width_ -= n1;
    total_ -= node.total[0];
    const double u1 = node.total[0] / static_cast<double>(n1);
    if (width_ > 0) {
        const double rest_mean = total_ / static_cast<double>(width_);
        const double inc = node.variance[0] + static_cast<double>(n1) * static_cast<double>(width_) *
                                                 (u1 - rest_mean) * (u1 - rest_mean) /
                                                 static_cast<double>(n1 + width_);
        variance_ -= inc;
    } else {
        variance_ -= node.variance[0];
    }
    compress_row(node, 1);
    --bucket_number_;
    if (node.bucket_size_row == 0) {
        rows_.pop_back();
        --last_bucket_row_;
    }
    return n1;
}

// ε_cut for the configured bound. dd = ln(2·ln n/δ) corresponds to δ' = δ/ln n ("only O(log n)
// sub-windows are checked", Bifet & Gavaldà 2007 §3.2).
inline double AdwinDriftDetector::epsilon_cut(int n0, int n1) const {
    const double n = static_cast<double>(width_);
    const double v = variance_ / static_cast<double>(width_);
    if (cfg_.bound == AdwinCutBound::BernsteinMoa) {
        // MOA "Formula Gener 2008": ε = sqrt(2·m·v·dd) + (2/3)·dd·m, m = 1/(n0−5+1) + 1/(n1−5+1).
        // Assumes values in [0, 1] (the Bernstein range term R is implicitly 1).
        const double dd = std::log(2.0 * std::log(n) / cfg_.delta);
        const double m = 1.0 / static_cast<double>(n0 - cfg_.min_cut_window + 1) +
                         1.0 / static_cast<double>(n1 - cfg_.min_cut_window + 1);
        return std::sqrt(2.0 * m * v * dd) + (2.0 / 3.0) * dd * m;
    }
    const double ln_n = std::log(n);
    const double dp = cfg_.delta / ln_n;
    const double m = static_cast<double>(n0) * static_cast<double>(n1) /
                     static_cast<double>(n0 + n1);
    const double range = width_range();
    if (cfg_.bound == AdwinCutBound::BernsteinRange) {
        // Bifet & Gavaldà 2007 eq. 3.1 (empirical Bernstein) with the observed window range R:
        // ε = sqrt(2·v·ln(2/δ')/m) + 2·R·ln(2/δ')/(3m). Scale-invariant; valid off [0, 1].
        const double dd = std::log(2.0 / dp);
        return std::sqrt(2.0 * v * dd / m) + 2.0 * range * dd / (3.0 * m);
    }
    // Paper's Hoeffding form: R·sqrt(ln(4/δ')/(2m)).
    return range * std::sqrt(std::log(4.0 / dp) / (2.0 * m));
}

inline bool AdwinDriftDetector::cut_expression(int n0, int n1, double u0, double u1, double v0,
                                                double v1, double absvalue) const {
    (void)u0;
    (void)u1;
    (void)v0;
    (void)v1;
    return std::abs(absvalue) > epsilon_cut(n0, n1);
}

inline bool AdwinDriftDetector::set_input(double x) {
    bool change = false;
    ++time_;
    insert_element(x);
    if (time_ % static_cast<std::uint64_t>(std::max(1, cfg_.clock)) == 0 && width_ > cfg_.min_window) {
        bool reduce = true;
        while (reduce) {
            reduce = false;
            bool exit = false;
            int n0 = 0;
            int n1 = width_;
            double u0 = 0.0;
            double u1 = total_;
            double v0 = 0.0;
            double v1 = variance_;
            int i = last_bucket_row_;
            for (std::size_t r = rows_.size(); r-- > 0 && !exit;) {
                // index-based access: delete_element() below may pop the tail row (no references held)
                for (int k = 0; k < rows_[r].bucket_size_row; ++k) {
                    const int n2 = 1 << i;
                    const double u2 = rows_[r].total[static_cast<std::size_t>(k)];
                    if (n0 > 0) {
                        v0 += rows_[r].variance[static_cast<std::size_t>(k)] +
                              (static_cast<double>(n0) * static_cast<double>(n2)) *
                                  (u0 / static_cast<double>(n0) - u2 / static_cast<double>(n2)) *
                                  (u0 / static_cast<double>(n0) - u2 / static_cast<double>(n2)) /
                                  static_cast<double>(n0 + n2);
                    }
                    if (n1 > 0) {
                        v1 -= rows_[r].variance[static_cast<std::size_t>(k)] +
                              (static_cast<double>(n1) * static_cast<double>(n2)) *
                                  (u1 / static_cast<double>(n1) - u2 / static_cast<double>(n2)) *
                                  (u1 / static_cast<double>(n1) - u2 / static_cast<double>(n2)) /
                                  static_cast<double>(n1 + n2);
                    }
                    n0 += n2;
                    n1 -= n2;
                    u0 += u2;
                    u1 -= u2;
                    if (i == 0 && k == rows_[r].bucket_size_row - 1) {
                        exit = true;
                        break;
                    }
                    const double absvalue = u0 / n0 - u1 / n1;
                    if ((n1 > cfg_.min_cut_window + 1 && n0 > cfg_.min_cut_window + 1) &&
                        cut_expression(n0, n1, u0, u1, v0, v1, absvalue)) {
                        last_cut_ = CutInfo{n0, n1, u0 / static_cast<double>(n0), u1 / static_cast<double>(n1),
                                              variance_ / static_cast<double>(width_), width_range(),
                                              epsilon_cut(n0, n1), time_};
                        last_detect_time_ = static_cast<std::int64_t>(time_);
                        reduce = true;
                        change = true;
                        if (width_ > 0) {
                            n0 -= delete_element();
                            exit = true;
                            break;
                        }
                    }
                }
                --i;
            }
        }
    }
    width_sum_ += static_cast<double>(width_);
    if (change) ++detections_;
    return change;
}

// ============================================================================
// PILLAR 3B (Z42): Bandt–Pompe permutation entropy (d = 4, τ = 1, Lehmer-code patterns)
// ============================================================================

struct PermEntropyResult {
    std::array<std::uint64_t, 24> counts{};  // pattern index (Lehmer code) → frequency
    std::uint64_t windows = 0;
    double h_nats = 0.0;
    double h_bits = 0.0;
    double h_norm = 0.0;  // H / ln(d!)
};

// Ordinal pattern of (x[0], x[1], x[2], x[3]) as its Lehmer code in [0, 24).
// Ties are broken by index (earlier sample ranks lower), so every input maps to one pattern.
inline std::uint32_t ordinal_pattern_lehmer_d4(const double* x) noexcept {
    std::uint32_t r[4];
    for (std::uint32_t i = 0; i < 4; ++i) {
        std::uint32_t below = 0;
        for (std::uint32_t j = 0; j < 4; ++j) {
            if (j == i) continue;
            if (x[j] < x[i] || (x[j] == x[i] && j < i)) ++below;
        }
        r[i] = below;
    }
    const std::uint32_t c0 = static_cast<std::uint32_t>(r[1] < r[0]) + static_cast<std::uint32_t>(r[2] < r[0]) +
                             static_cast<std::uint32_t>(r[3] < r[0]);
    const std::uint32_t c1 = static_cast<std::uint32_t>(r[2] < r[1]) + static_cast<std::uint32_t>(r[3] < r[1]);
    const std::uint32_t c2 = static_cast<std::uint32_t>(r[3] < r[2]);
    return c0 * 6u + c1 * 2u + c2;
}

inline PermEntropyResult permutation_entropy_d4(const std::vector<double>& x) {
    PermEntropyResult res;
    for (std::size_t i = 0; i + 4 <= x.size(); ++i) {
        ++res.counts[ordinal_pattern_lehmer_d4(&x[i])];
        ++res.windows;
    }
    if (res.windows == 0) return res;
    double h = 0.0;
    for (std::uint64_t c : res.counts) {
        if (c == 0) continue;
        const double p = static_cast<double>(c) / static_cast<double>(res.windows);
        h -= p * std::log(p);
    }
    res.h_nats = h;
    res.h_bits = h / detail::kLn2;
    res.h_norm = h / std::log(24.0);
    return res;
}

// ============================================================================
// PILLAR 4 (H231): Causal per-layer JSD-adaptive HotPerm planner + silicon JSON loader
// ============================================================================

struct ExpertCounts {
    std::uint32_t layers = 0;
    std::uint32_t experts = 0;
    std::uint64_t total_hits = 0;
    std::uint32_t zero_hit_experts = 0;
    std::vector<std::uint64_t> counts;  // row-major [layer * experts + expert]

    bool valid() const noexcept {
        return layers > 0 && experts > 0 && counts.size() == static_cast<std::size_t>(layers) * experts;
    }
    std::uint64_t at(std::uint32_t layer, std::uint32_t expert) const noexcept {
        return counts[static_cast<std::size_t>(layer) * experts + expert];
    }
    std::uint64_t layer_sum(std::uint32_t layer) const noexcept {
        const std::size_t base = static_cast<std::size_t>(layer) * experts;
        std::uint64_t s = 0;
        for (std::uint32_t e = 0; e < experts; ++e) s += counts[base + e];
        return s;
    }
};

namespace detail {

inline void json_skip_ws(std::string_view sv, std::size_t& pos) noexcept {
    while (pos < sv.size() && (sv[pos] == ' ' || sv[pos] == '\t' || sv[pos] == '\n' || sv[pos] == '\r')) {
        ++pos;
    }
}

inline bool json_parse_string(std::string_view sv, std::size_t& pos, std::string& out) {
    json_skip_ws(sv, pos);
    if (pos >= sv.size() || sv[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < sv.size()) {
        const char ch = sv[pos++];
        if (ch == '"') return true;
        if (ch == '\\') {
            if (pos >= sv.size()) return false;
            const char esc = sv[pos++];
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u':
                    if (pos + 4 > sv.size()) return false;
                    pos += 4;
                    out.push_back('?');
                    break;
                default: return false;
            }
        } else {
            out.push_back(ch);
        }
    }
    return false;
}

inline bool json_parse_uint64(std::string_view sv, std::size_t& pos, std::uint64_t& out) {
    json_skip_ws(sv, pos);
    if (pos >= sv.size() || sv[pos] < '0' || sv[pos] > '9') return false;
    std::uint64_t val = 0;
    const std::uint64_t max_u64 = std::numeric_limits<std::uint64_t>::max();
    while (pos < sv.size() && sv[pos] >= '0' && sv[pos] <= '9') {
        const std::uint64_t d = static_cast<std::uint64_t>(sv[pos] - '0');
        if (val > (max_u64 - d) / 10ULL) return false;
        val = val * 10ULL + d;
        ++pos;
    }
    out = val;
    return true;
}

inline bool json_skip_value(std::string_view sv, std::size_t& pos, int depth = 0) {
    if (depth > 64) return false;
    json_skip_ws(sv, pos);
    if (pos >= sv.size()) return false;
    const char ch = sv[pos];
    if (ch == '"') {
        std::string tmp;
        return json_parse_string(sv, pos, tmp);
    }
    if (ch == '{') {
        ++pos;
        json_skip_ws(sv, pos);
        if (pos < sv.size() && sv[pos] == '}') {
            ++pos;
            return true;
        }
        while (pos < sv.size()) {
            std::string key;
            if (!json_parse_string(sv, pos, key)) return false;
            json_skip_ws(sv, pos);
            if (pos >= sv.size() || sv[pos] != ':') return false;
            ++pos;
            if (!json_skip_value(sv, pos, depth + 1)) return false;
            json_skip_ws(sv, pos);
            if (pos < sv.size() && sv[pos] == ',') {
                ++pos;
                continue;
            }
            if (pos < sv.size() && sv[pos] == '}') {
                ++pos;
                return true;
            }
            return false;
        }
        return false;
    }
    if (ch == '[') {
        ++pos;
        json_skip_ws(sv, pos);
        if (pos < sv.size() && sv[pos] == ']') {
            ++pos;
            return true;
        }
        while (pos < sv.size()) {
            if (!json_skip_value(sv, pos, depth + 1)) return false;
            json_skip_ws(sv, pos);
            if (pos < sv.size() && sv[pos] == ',') {
                ++pos;
                continue;
            }
            if (pos < sv.size() && sv[pos] == ']') {
                ++pos;
                return true;
            }
            return false;
        }
        return false;
    }
    if (sv.substr(pos, 4) == "true") { pos += 4; return true; }
    if (sv.substr(pos, 5) == "false") { pos += 5; return true; }
    if (sv.substr(pos, 4) == "null") { pos += 4; return true; }
    if (ch == '-' || (ch >= '0' && ch <= '9')) {
        if (ch == '-') ++pos;
        if (pos >= sv.size() || sv[pos] < '0' || sv[pos] > '9') return false;
        while (pos < sv.size() && sv[pos] >= '0' && sv[pos] <= '9') ++pos;
        if (pos < sv.size() && sv[pos] == '.') {
            ++pos;
            if (pos >= sv.size() || sv[pos] < '0' || sv[pos] > '9') return false;
            while (pos < sv.size() && sv[pos] >= '0' && sv[pos] <= '9') ++pos;
        }
        if (pos < sv.size() && (sv[pos] == 'e' || sv[pos] == 'E')) {
            ++pos;
            if (pos < sv.size() && (sv[pos] == '+' || sv[pos] == '-')) ++pos;
            if (pos >= sv.size() || sv[pos] < '0' || sv[pos] > '9') return false;
            while (pos < sv.size() && sv[pos] >= '0' && sv[pos] <= '9') ++pos;
        }
        return true;
    }
    return false;
}

inline bool is_digit(char c) noexcept { return c >= '0' && c <= '9'; }

}  // namespace detail

// Zero-<regex> JSON parser for live_expert_hits_*.json (28×512 "counts" + metadata).
inline bool parse_expert_counts_json(std::string_view json, ExpertCounts& out, std::string* err = nullptr) {
    auto fail = [&](const char* msg) -> bool {
        if (err) *err = msg;
        return false;
    };
    out = ExpertCounts{};
    std::size_t pos = 0;
    detail::json_skip_ws(json, pos);
    if (pos >= json.size() || json[pos] != '{') return fail("expected top-level JSON object");
    ++pos;
    detail::json_skip_ws(json, pos);
    if (pos < json.size() && json[pos] == '}') return fail("empty JSON object");
    bool found_counts = false;
    while (pos < json.size()) {
        std::string key;
        if (!detail::json_parse_string(json, pos, key)) return fail("invalid object key");
        detail::json_skip_ws(json, pos);
        if (pos >= json.size() || json[pos] != ':') return fail("expected ':' after key");
        ++pos;
        detail::json_skip_ws(json, pos);
        if (key == "counts") {
            if (pos >= json.size() || json[pos] != '[') return fail("'counts' must be a 2D array");
            ++pos;
            std::uint32_t layers = 0;
            std::uint32_t epl = 0;
            std::uint64_t total = 0;
            std::uint32_t zeros = 0;
            std::vector<std::uint64_t> flat;
            detail::json_skip_ws(json, pos);
            if (pos < json.size() && json[pos] == ']') return fail("'counts' is empty");
            while (pos < json.size()) {
                detail::json_skip_ws(json, pos);
                if (pos >= json.size() || json[pos] != '[') return fail("expected row array");
                ++pos;
                std::uint32_t row_len = 0;
                detail::json_skip_ws(json, pos);
                if (pos < json.size() && json[pos] == ']') return fail("empty row in 'counts'");
                while (pos < json.size()) {
                    std::uint64_t v = 0;
                    if (!detail::json_parse_uint64(json, pos, v)) return fail("invalid integer in 'counts'");
                    if (v > std::numeric_limits<std::uint64_t>::max() - total) return fail("total_hits overflow");
                    total += v;
                    if (v == 0) ++zeros;
                    flat.push_back(v);
                    ++row_len;
                    detail::json_skip_ws(json, pos);
                    if (pos < json.size() && json[pos] == ',') { ++pos; continue; }
                    if (pos < json.size() && json[pos] == ']') { ++pos; break; }
                    return fail("expected ',' or ']' in counts row");
                }
                if (layers == 0) {
                    epl = row_len;
                } else if (row_len != epl) {
                    return fail("ragged row length in 'counts'");
                }
                ++layers;
                detail::json_skip_ws(json, pos);
                if (pos < json.size() && json[pos] == ',') { ++pos; continue; }
                if (pos < json.size() && json[pos] == ']') { ++pos; break; }
                return fail("expected ',' or ']' after counts row");
            }
            out.layers = layers;
            out.experts = epl;
            out.total_hits = total;
            out.zero_hit_experts = zeros;
            out.counts = std::move(flat);
            found_counts = true;
        } else if (key == "total_layers" || key == "experts_per_layer" || key == "total_hits" ||
                   key == "zero_hit_experts") {
            std::uint64_t v = 0;
            if (!detail::json_parse_uint64(json, pos, v)) return fail("bad metadata field");
            if (key == "total_layers" && v != out.layers && found_counts) return fail("total_layers mismatch");
            if (key == "experts_per_layer" && v != out.experts && found_counts) return fail("experts_per_layer mismatch");
            if (key == "total_hits" && v != out.total_hits && found_counts) return fail("total_hits mismatch");
        } else {
            if (!detail::json_skip_value(json, pos)) return fail("failed skipping unknown field");
        }
        detail::json_skip_ws(json, pos);
        if (pos < json.size() && json[pos] == ',') { ++pos; continue; }
        if (pos < json.size() && json[pos] == '}') { ++pos; break; }
        return fail("expected ',' or '}' after field");
    }
    if (!found_counts) return fail("missing 'counts'");
    return out.valid();
}

inline bool load_expert_counts_json(const std::string& path, ExpertCounts& out, std::string* err = nullptr) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (err) *err = "cannot open: " + path;
        return false;
    }
    std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return parse_expert_counts_json(data, out, err);
}

namespace layeralpha {

inline constexpr std::size_t kHotPerLayer = 64;
inline constexpr std::size_t kWarmPerLayer = 64;  // slots 64..127 (W151-C warm window)
// Verified Wave-N113-H213C DMA cost constants (W151-C): hot expert 1.500 MiB, cold 0.704 MiB,
// DDR5 24.0 GB/s × 1.024 = 24.576 MiB/ms.
inline constexpr double kHotExpertMiB = 1.500;
inline constexpr double kColdExpertMiB = 0.704;
inline constexpr double kDdr5MiBPerMs = 24.0 * 1.024;
inline constexpr double kAlphaMin = 0.15;
inline constexpr double kAlphaMax = 0.85;

struct LayerDists {
    std::uint32_t layers = 0;
    std::uint32_t experts = 0;
    std::vector<double> p;  // row-major per-layer normalized distributions
    const double* row(std::size_t l) const noexcept { return &p[l * experts]; }
};

inline LayerDists normalize(const ExpertCounts& c) {
    LayerDists d;
    d.layers = c.layers;
    d.experts = c.experts;
    d.p.assign(static_cast<std::size_t>(c.layers) * c.experts, 0.0);
    for (std::uint32_t l = 0; l < c.layers; ++l) {
        const std::uint64_t s = c.layer_sum(l);
        const double inv = s == 0 ? 0.0 : 1.0 / static_cast<double>(s);
        for (std::uint32_t e = 0; e < c.experts; ++e) {
            d.p[static_cast<std::size_t>(l) * c.experts + e] = static_cast<double>(c.at(l, e)) * inv;
        }
    }
    return d;
}

// Jensen–Shannon divergence, base-2 logarithm, equal weights: JSD ∈ [0, 1] bits.
inline double jensen_shannon_divergence_bits(const double* p, const double* q, std::size_t n) noexcept {
    double jsd = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double m = 0.5 * (p[i] + q[i]);
        if (m <= 0.0) continue;
        if (p[i] > 0.0) jsd += 0.5 * p[i] * std::log2(p[i] / m);
        if (q[i] > 0.0) jsd += 0.5 * q[i] * std::log2(q[i] / m);
    }
    return jsd;
}

// Descending score, ties by lower expert index (deterministic hot permutation).
inline void rank_layer(const double* score, std::uint32_t n, std::vector<std::uint16_t>& order) {
    order.resize(n);
    for (std::uint32_t e = 0; e < n; ++e) order[e] = static_cast<std::uint16_t>(e);
    std::sort(order.begin(), order.end(), [score](std::uint16_t a, std::uint16_t b) noexcept {
        const double sa = score[a];
        const double sb = score[b];
        if (sa != sb) return sa > sb;
        return a < b;
    });
}

struct HotPermPlan {
    std::string name;
    std::uint32_t layers = 0;
    std::uint32_t experts = 0;
    std::vector<std::vector<std::uint16_t>> hot64;    // per layer, descending score
    std::vector<std::vector<std::uint16_t>> warm64;   // per layer: slots 64..127
    std::vector<double> jsd;                          // per-layer JSD₂(history, latest) (causal diagnostic)
    std::vector<double> alpha;                        // per-layer α actually used (causal)
    std::vector<double> score;                        // row-major score used for the hot tier
};

struct HotPermMetrics {
    double hot_hit_pct = 0.0;       // share of evaluation mass captured by hot-64 (mass-weighted)
    double cold_miss_pct = 0.0;     // 100 − hot_hit_pct
    double warm_hit_pct = 0.0;      // share captured by hot-64 ∪ warm-64 (slots 0..127)
    double oracle_hot_hit_pct = 0.0;
    double regret_pp = 0.0;         // oracle − planner, percentage points
    double mean_layer_hit_pct = 0.0;
    std::size_t swaps_vs_cumul = 0; // hot-tier promotions (= demotions) relative to CUMUL16W
    std::size_t warm_swaps_vs_cumul = 0;
    double swap_mib = 0.0;
    double ddr5_ms = 0.0;
    std::vector<double> per_layer_hit;
};

inline HotPermPlan plan_from_scores(const LayerDists& hist, std::vector<double> hot_score,
                                    const std::vector<double>* warm_score, const char* name) {
    HotPermPlan plan;
    plan.name = name;
    plan.layers = hist.layers;
    plan.experts = hist.experts;
    plan.hot64.resize(plan.layers);
    plan.warm64.resize(plan.layers);
    plan.score = std::move(hot_score);
    const std::size_t n = plan.experts;
    const std::size_t hot = std::min(kHotPerLayer, n);
    for (std::uint32_t l = 0; l < plan.layers; ++l) {
        const double* s = &plan.score[static_cast<std::size_t>(l) * n];
        std::vector<std::uint16_t> order;
        rank_layer(s, plan.experts, order);
        plan.hot64[l].assign(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(hot));
        if (warm_score != nullptr) {
            // SPLIT: warm set = top-64 of the cold pool (everything outside hot64) by the warm score.
            const double* ws = &(*warm_score)[static_cast<std::size_t>(l) * n];
            std::vector<std::uint8_t> in_hot(n, 0);
            for (std::uint16_t e : plan.hot64[l]) in_hot[e] = 1;
            std::vector<std::uint16_t> cold;
            cold.reserve(n - hot);
            for (std::uint32_t e = 0; e < plan.experts; ++e) {
                if (!in_hot[e]) cold.push_back(static_cast<std::uint16_t>(e));
            }
            std::sort(cold.begin(), cold.end(), [ws](std::uint16_t a, std::uint16_t b) noexcept {
                if (ws[a] != ws[b]) return ws[a] > ws[b];
                return a < b;
            });
            const std::size_t warm = std::min(kWarmPerLayer, cold.size());
            plan.warm64[l].assign(cold.begin(), cold.begin() + static_cast<std::ptrdiff_t>(warm));
        } else {
            const std::size_t warm = std::min(kWarmPerLayer, n - hot);
            plan.warm64[l].assign(order.begin() + static_cast<std::ptrdiff_t>(hot),
                                  order.begin() + static_cast<std::ptrdiff_t>(hot + warm));
        }
    }
    return plan;
}

// CUMUL16W: rank by every observed hit (history + latest wave), i.e. the long-run frequency.
inline HotPermPlan plan_cumulative(const ExpertCounts& hist, const ExpertCounts& latest) {
    const LayerDists h = normalize(hist);
    std::vector<double> score(h.p.size());
    const std::uint64_t total = hist.total_hits + latest.total_hits;
    const double inv = total == 0 ? 0.0 : 1.0 / static_cast<double>(total);
    for (std::size_t i = 0; i < score.size(); ++i) {
        score[i] = static_cast<double>(hist.counts[i] + latest.counts[i]) * inv;
    }
    return plan_from_scores(h, std::move(score), nullptr, "CUMUL16W");
}

// EMA_β: score = (1−β)·history + β·latest (two-snapshot form of the W151-C EMA score).
inline HotPermPlan plan_ema(const LayerDists& h, const LayerDists& a, double beta, const char* name) {
    std::vector<double> score(h.p.size());
    for (std::size_t i = 0; i < score.size(); ++i) {
        score[i] = (1.0 - beta) * h.p[i] + beta * a.p[i];
    }
    HotPermPlan plan = plan_from_scores(h, std::move(score), nullptr, name);
    plan.alpha.assign(plan.layers, beta);
    return plan;
}

// SPLIT(α_hot, α_cold): hot-64 ranked by EMA_α_hot; warm-64 drawn from the cold pool by
// EMA_α_cold (W151-C RCU_HotPerm two-tier semantics; α_cold = 1.00 ⇒ pure latest wave).
inline HotPermPlan plan_split(const LayerDists& h, const LayerDists& a, double alpha_hot, double alpha_cold,
                              const char* name) {
    std::vector<double> hot_score(h.p.size());
    std::vector<double> cold_score(h.p.size());
    for (std::size_t i = 0; i < hot_score.size(); ++i) {
        hot_score[i] = (1.0 - alpha_hot) * h.p[i] + alpha_hot * a.p[i];
        cold_score[i] = (1.0 - alpha_cold) * h.p[i] + alpha_cold * a.p[i];
    }
    HotPermPlan plan = plan_from_scores(h, std::move(hot_score), &cold_score, name);
    plan.alpha.assign(plan.layers, alpha_hot);
    return plan;
}

// H231 PER_LAYER_JSD_ADAPTIVE: α_l = α_min + (α_max−α_min)·minmax_l JSD₂(h_l, a_l), where the
// min–max is taken across the layers of the *current* epoch. Causal by construction: the
// planner only ever sees (history, latest); the evaluation wave is never an input.
inline HotPermPlan plan_layer_jsd_adaptive(const LayerDists& h, const LayerDists& a,
                                           double alpha_min = kAlphaMin, double alpha_max = kAlphaMax) {
    const std::uint32_t L = h.layers;
    std::vector<double> jsd(L), alpha(L);
    for (std::uint32_t l = 0; l < L; ++l) {
        jsd[l] = jensen_shannon_divergence_bits(h.row(l), a.row(l), h.experts);
    }
    double jmin = jsd.empty() ? 0.0 : jsd[0];
    double jmax = jmin;
    for (double j : jsd) {
        jmin = std::min(jmin, j);
        jmax = std::max(jmax, j);
    }
    std::vector<double> score(h.p.size());
    for (std::uint32_t l = 0; l < L; ++l) {
        const double t = (jmax > jmin) ? (jsd[l] - jmin) / (jmax - jmin) : 0.5;
        alpha[l] = alpha_min + (alpha_max - alpha_min) * t;
        const double* hr = h.row(l);
        const double* ar = a.row(l);
        double* s = &score[static_cast<std::size_t>(l) * h.experts];
        for (std::uint32_t e = 0; e < h.experts; ++e) {
            s[e] = (1.0 - alpha[l]) * hr[e] + alpha[l] * ar[e];
        }
    }
    HotPermPlan plan = plan_from_scores(h, std::move(score), nullptr, "PER_LAYER_JSD_ADAPTIVE");
    plan.jsd = std::move(jsd);
    plan.alpha = std::move(alpha);
    return plan;
}

// Strict out-of-sample evaluation on a wave the planner never saw: hot/warm hit share,
// oracle (hindsight top-64 of the evaluation wave) regret, DMA swap churn vs CUMUL16W.
inline HotPermMetrics evaluate_oos(const ExpertCounts& eval, const HotPermPlan& plan,
                                   const HotPermPlan* cumul_reference) {
    HotPermMetrics m;
    const std::uint32_t E = plan.experts;
    std::uint64_t hit = 0, warm_hit = 0, oracle_hit = 0, total = 0;
    m.per_layer_hit.assign(plan.layers, 0.0);
    const std::size_t hot = std::min(kHotPerLayer, static_cast<std::size_t>(E));
    for (std::uint32_t l = 0; l < plan.layers; ++l) {
        const std::size_t base = static_cast<std::size_t>(l) * E;
        const std::uint64_t ls = eval.layer_sum(l);
        std::uint64_t lhit = 0, lwarm = 0;
        for (std::uint16_t e : plan.hot64[l]) lhit += eval.counts[base + e];
        for (std::uint16_t e : plan.warm64[l]) lwarm += eval.counts[base + e];
        std::vector<std::uint16_t> oracle_order(E);
        for (std::uint32_t e = 0; e < E; ++e) oracle_order[e] = static_cast<std::uint16_t>(e);
        std::sort(oracle_order.begin(), oracle_order.end(),
                  [&eval, base](std::uint16_t x, std::uint16_t y) noexcept {
                      const std::uint64_t cx = eval.counts[base + x];
                      const std::uint64_t cy = eval.counts[base + y];
                      if (cx != cy) return cx > cy;
                      return x < y;
                  });
        for (std::size_t k = 0; k < hot; ++k) oracle_hit += eval.counts[base + oracle_order[k]];
        hit += lhit;
        warm_hit += lwarm;
        total += ls;
        m.per_layer_hit[l] = ls == 0 ? 0.0 : 100.0 * static_cast<double>(lhit) / static_cast<double>(ls);
    }
    m.hot_hit_pct = total == 0 ? 0.0 : 100.0 * static_cast<double>(hit) / static_cast<double>(total);
    m.cold_miss_pct = 100.0 - m.hot_hit_pct;
    m.warm_hit_pct = total == 0 ? 0.0 : 100.0 * static_cast<double>(hit + warm_hit) / static_cast<double>(total);
    m.oracle_hot_hit_pct = total == 0 ? 0.0 : 100.0 * static_cast<double>(oracle_hit) / static_cast<double>(total);
    m.regret_pp = m.oracle_hot_hit_pct - m.hot_hit_pct;
    double acc = 0.0;
    for (double v : m.per_layer_hit) acc += v;
    m.mean_layer_hit_pct = plan.layers == 0 ? 0.0 : acc / static_cast<double>(plan.layers);
    if (cumul_reference != nullptr) {
        for (std::uint32_t l = 0; l < plan.layers; ++l) {
            std::vector<std::uint8_t> ref(E, 0);
            for (std::uint16_t e : cumul_reference->hot64[l]) ref[e] = 1;
            for (std::uint16_t e : plan.hot64[l]) {
                if (!ref[e]) ++m.swaps_vs_cumul;
            }
            std::vector<std::uint8_t> refw(E, 0);
            for (std::uint16_t e : cumul_reference->warm64[l]) refw[e] = 1;
            for (std::uint16_t e : plan.warm64[l]) {
                if (!refw[e]) ++m.warm_swaps_vs_cumul;
            }
        }
        m.swap_mib = static_cast<double>(m.swaps_vs_cumul) * kHotExpertMiB;
        m.ddr5_ms = m.swap_mib / kDdr5MiBPerMs;
    }
    return m;
}

}  // namespace layeralpha
}  // namespace w152d
}  // namespace nemochonk
}  // namespace hf
