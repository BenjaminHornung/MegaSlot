#pragma once

// ============================================================================
// W29-8: FPS-Slate + LensStage
//   1. Marginal Expert-Footprint Submodular Speculative Slate Selector (M <= 16)
//   2. Training-Free Router-Lens l+1 Expert MALL Prefetch Planner (96 MiB)
//
// Sources:
//   - DS-Web-1 Invention #2 (`LensStage`) & Invention #3 (`FPS-Slate`)
//   - `Routing the Speculation` (arXiv:2612.32635):
//       T_verify(S) = C0 + Cd * D + Cw * W + Ce * sum_l |U_l(S)|
//   - `EcoSpec` (arXiv:2607.12696), `SpecFit` (arXiv:2610.15417)
//   - `How Predictable Is Expert Routing?` (arXiv:2612.13265):
//       training-free router lens predicts ~83% of layer l+1 experts
//   - W29 Grand Architecture Plan (Workstream C + MALL conflict note):
//       - Dead-lane whole-row `expert_id = -1` invariant (CG-ASS compatible)
//       - 96 MiB MALL budget conflict arbitration (36.12 MiB draft head safe
//         by default; auto-scales down or disables during prefill contention)
//
// Constraints:
//   - Pure C++20 header-only, stdlib only (no CUDA/HIP header dependency)
//   - `hipcc` / `clang++ -x hip --cuda-host-only` safe
//   - Zero heap allocations in hot paths
//   - Target verification remains 100% mathematically lossless (only draft
//     candidate selection / dead-lane masking changes; target routing untouched)
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#  define HF_FPS_LENS_HD __host__ __device__
#else
#  define HF_FPS_LENS_HD
#endif

#if defined(__GNUC__) || defined(__clang__)
#  define HF_FPS_LENS_INLINE __attribute__((always_inline)) inline
#else
#  define HF_FPS_LENS_INLINE inline
#endif

#if defined(__AVX512F__) && defined(__AVX512VPOPCNTDQ__) && \
    !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#  include <immintrin.h>
#  define HF_FPS_LENS_USE_AVX512_VPOPCNT 1
#else
#  define HF_FPS_LENS_USE_AVX512_VPOPCNT 0
#endif

namespace hf::nemochonk::fps_lens {

// ============================================================================
// Core v7 512E-QAD Hardware & Model Constants
// ============================================================================

inline constexpr int kNumExperts512 = 512;
inline constexpr int kBitsetWords = 8;                    // 8 * 64 = 512 bits
inline constexpr int kDefaultNumMoeLayers = 28;           // 28 trunk MoE layers (+1 MTP = 29)
inline constexpr int kMaxMoeLayers = 32;                  // static cap (no heap alloc)
inline constexpr int kDefaultTopK = 10;

inline constexpr int kMaxVerifyM = 16;                    // MAX_BATCH_SPEC_M = 16
inline constexpr int kMaxBatchSlots = 8;                  // B = 1..8
inline constexpr int kMaxCandidates = 16;                 // candidate draft pool cap
inline constexpr int kMaxPrefetchExperts = 64;            // static cap per layer

// Memory / MALL constants (AMD RX 7900 XTX / gfx1100)
inline constexpr size_t kMiB = 1024ULL * 1024ULL;
inline constexpr size_t kMallBudgetBytes = 96ULL * kMiB;              // 96.00 MiB MALL
inline constexpr size_t kDefaultDraftHeadMallBytes = 37874565ULL;     // 36.12 MiB 16K draft head
inline constexpr size_t kDefaultExpertW1Bytes = 786432ULL;            // 0.7500 MiB (768x4096 @ 2.0 bpw)
inline constexpr size_t kDefaultExpertW2Bytes = 589824ULL;            // 0.5625 MiB (768x4096 @ 1.5 bpw)
inline constexpr size_t kDefaultExpertBytes =
    kDefaultExpertW1Bytes + kDefaultExpertW2Bytes;                    // 1.3125 MiB (1,376,256 B)
inline constexpr size_t kDefaultRouterGateBytes = 3ULL * kMiB;        // 3.00 MiB/layer
inline constexpr size_t kGfx1100WaveLoadB128Bytes = 32ULL * 16ULL;    // 512 B per global_load_b128 wave

// ============================================================================
// Portable Bit Helpers (hipcc device + host safe)
// ============================================================================

HF_FPS_LENS_HD HF_FPS_LENS_INLINE int popcount_u64(uint64_t x) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __popcll(static_cast<unsigned long long>(x));
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(static_cast<unsigned long long>(x));
#else
    // Portable SWAR fallback
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return static_cast<int>((x * 0x0101010101010101ULL) >> 56);
#endif
}

HF_FPS_LENS_HD HF_FPS_LENS_INLINE int ctz_u64(uint64_t x) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __ffsll(static_cast<long long>(x)) - 1;
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(static_cast<unsigned long long>(x));
#else
    int n = 0;
    while ((x & 1ULL) == 0ULL) {
        x >>= 1;
        ++n;
    }
    return n;
#endif
}

HF_FPS_LENS_HD HF_FPS_LENS_INLINE size_t sat_add_size(size_t a, size_t b) noexcept {
    const size_t mx = std::numeric_limits<size_t>::max();
    return (a > mx - b) ? mx : (a + b);
}

// ============================================================================
// 1. ExpertBitset512 — 512-bit Cache-Line-Aligned Expert Set Bitmask
// ============================================================================

struct alignas(64) ExpertBitset512 {
    uint64_t w[kBitsetWords] = {0, 0, 0, 0, 0, 0, 0, 0};

    HF_FPS_LENS_HD constexpr ExpertBitset512() noexcept = default;

    HF_FPS_LENS_HD HF_FPS_LENS_INLINE void clear() noexcept {
        for (int i = 0; i < kBitsetWords; ++i) {
            w[i] = 0ULL;
        }
    }

    HF_FPS_LENS_HD HF_FPS_LENS_INLINE bool empty() const noexcept {
        uint64_t acc = 0ULL;
        for (int i = 0; i < kBitsetWords; ++i) {
            acc |= w[i];
        }
        return acc == 0ULL;
    }

    HF_FPS_LENS_HD HF_FPS_LENS_INLINE void set(int expert_id) noexcept {
        if (expert_id >= 0 && expert_id < kNumExperts512) {
            w[expert_id >> 6] |= (1ULL << (expert_id & 63));
        }
    }

    HF_FPS_LENS_HD HF_FPS_LENS_INLINE void reset(int expert_id) noexcept {
        if (expert_id >= 0 && expert_id < kNumExperts512) {
            w[expert_id >> 6] &= ~(1ULL << (expert_id & 63));
        }
    }

    HF_FPS_LENS_HD HF_FPS_LENS_INLINE bool test(int expert_id) const noexcept {
        if (expert_id < 0 || expert_id >= kNumExperts512) {
            return false;
        }
        return ((w[expert_id >> 6] >> (expert_id & 63)) & 1ULL) != 0ULL;
    }

    // Populate from expert ID list; ignores dead-lane sentinel (< 0) and OOB.
    HF_FPS_LENS_HD HF_FPS_LENS_INLINE static ExpertBitset512 from_ids(
        const int32_t* ids, int count) noexcept {
        ExpertBitset512 bs;
        if (!ids || count <= 0) {
            return bs;
        }
        for (int i = 0; i < count; ++i) {
            bs.set(static_cast<int>(ids[i]));
        }
        return bs;
    }

    HF_FPS_LENS_HD HF_FPS_LENS_INLINE static ExpertBitset512 from_ids_u16(
        const uint16_t* ids, int count) noexcept {
        ExpertBitset512 bs;
        if (!ids || count <= 0) {
            return bs;
        }
        for (int i = 0; i < count; ++i) {
            bs.set(static_cast<int>(ids[i]));
        }
        return bs;
    }

    HF_FPS_LENS_HD HF_FPS_LENS_INLINE void union_inplace(
        const ExpertBitset512& other) noexcept {
        for (int i = 0; i < kBitsetWords; ++i) {
            w[i] |= other.w[i];
        }
    }

    HF_FPS_LENS_HD HF_FPS_LENS_INLINE void intersect_inplace(
        const ExpertBitset512& other) noexcept {
        for (int i = 0; i < kBitsetWords; ++i) {
            w[i] &= other.w[i];
        }
    }

    HF_FPS_LENS_HD HF_FPS_LENS_INLINE void diff_inplace(
        const ExpertBitset512& other) noexcept {
        for (int i = 0; i < kBitsetWords; ++i) {
            w[i] &= ~other.w[i];
        }
    }

    HF_FPS_LENS_HD HF_FPS_LENS_INLINE ExpertBitset512 operator|(
        const ExpertBitset512& other) const noexcept {
        ExpertBitset512 out;
        for (int i = 0; i < kBitsetWords; ++i) {
            out.w[i] = w[i] | other.w[i];
        }
        return out;
    }

    HF_FPS_LENS_HD HF_FPS_LENS_INLINE ExpertBitset512 operator&(
        const ExpertBitset512& other) const noexcept {
        ExpertBitset512 out;
        for (int i = 0; i < kBitsetWords; ++i) {
            out.w[i] = w[i] & other.w[i];
        }
        return out;
    }

    HF_FPS_LENS_HD HF_FPS_LENS_INLINE ExpertBitset512& operator|=(
        const ExpertBitset512& other) noexcept {
        union_inplace(other);
        return *this;
    }

    HF_FPS_LENS_HD HF_FPS_LENS_INLINE ExpertBitset512& operator&=(
        const ExpertBitset512& other) noexcept {
        intersect_inplace(other);
        return *this;
    }

    HF_FPS_LENS_HD HF_FPS_LENS_INLINE bool operator==(
        const ExpertBitset512& other) const noexcept {
        uint64_t diff = 0ULL;
        for (int i = 0; i < kBitsetWords; ++i) {
            diff |= (w[i] ^ other.w[i]);
        }
        return diff == 0ULL;
    }

    HF_FPS_LENS_HD HF_FPS_LENS_INLINE bool operator!=(
        const ExpertBitset512& other) const noexcept {
        return !(*this == other);
    }

    HF_FPS_LENS_HD HF_FPS_LENS_INLINE int popcount() const noexcept {
        return (popcount_u64(w[0]) + popcount_u64(w[1])) +
               (popcount_u64(w[2]) + popcount_u64(w[3])) +
               (popcount_u64(w[4]) + popcount_u64(w[5])) +
               (popcount_u64(w[6]) + popcount_u64(w[7]));
    }

    // Marginal gain of adding `other` to `*this`:
    //   |*this U other| - |*this| == |other \ *this|
    // Computed directly with 8 bitwise AND-NOT + popcount ops (parallel tree sum).
    HF_FPS_LENS_HD HF_FPS_LENS_INLINE int marginal_union_count(
        const ExpertBitset512& other) const noexcept {
        return (popcount_u64(other.w[0] & ~w[0]) + popcount_u64(other.w[1] & ~w[1])) +
               (popcount_u64(other.w[2] & ~w[2]) + popcount_u64(other.w[3] & ~w[3])) +
               (popcount_u64(other.w[4] & ~w[4]) + popcount_u64(other.w[5] & ~w[5])) +
               (popcount_u64(other.w[6] & ~w[6]) + popcount_u64(other.w[7] & ~w[7]));
    }

    // Union popcount without mutating `*this`.
    HF_FPS_LENS_HD HF_FPS_LENS_INLINE int union_count(
        const ExpertBitset512& other) const noexcept {
        return (popcount_u64(w[0] | other.w[0]) + popcount_u64(w[1] | other.w[1])) +
               (popcount_u64(w[2] | other.w[2]) + popcount_u64(w[3] | other.w[3])) +
               (popcount_u64(w[4] | other.w[4]) + popcount_u64(w[5] | other.w[5])) +
               (popcount_u64(w[6] | other.w[6]) + popcount_u64(w[7] | other.w[7]));
    }

    HF_FPS_LENS_HD HF_FPS_LENS_INLINE int overlap_count(
        const ExpertBitset512& other) const noexcept {
        return (popcount_u64(w[0] & other.w[0]) + popcount_u64(w[1] & other.w[1])) +
               (popcount_u64(w[2] & other.w[2]) + popcount_u64(w[3] & other.w[3])) +
               (popcount_u64(w[4] & other.w[4]) + popcount_u64(w[5] & other.w[5])) +
               (popcount_u64(w[6] & other.w[6]) + popcount_u64(w[7] & other.w[7]));
    }

    HF_FPS_LENS_HD HF_FPS_LENS_INLINE bool is_subset_of(
        const ExpertBitset512& other) const noexcept {
        uint64_t rem = 0ULL;
        for (int i = 0; i < kBitsetWords; ++i) {
            rem |= (w[i] & ~other.w[i]);
        }
        return rem == 0ULL;
    }

    HF_FPS_LENS_HD HF_FPS_LENS_INLINE int extract_ids(
        int32_t* out_ids, int max_out) const noexcept {
        if (!out_ids || max_out <= 0) {
            return 0;
        }
        int n = 0;
        for (int i = 0; i < kBitsetWords && n < max_out; ++i) {
            uint64_t bits = w[i];
            const int base = i << 6;
            while (bits != 0ULL && n < max_out) {
                const int b = ctz_u64(bits);
                out_ids[n++] = base + b;
                bits &= (bits - 1ULL);
            }
        }
        return n;
    }
};

static_assert(sizeof(ExpertBitset512) == 64, "ExpertBitset512 must fit in one 64B cache line");
static_assert(std::is_trivially_copyable_v<ExpertBitset512>,
              "ExpertBitset512 must be trivially copyable for HIP/CUDA");

// Helper: sum of marginal unique experts across `num_layers` layers.
// On x86-64 Zen 4 / AVX-512 VPOPCNTDQ hosts, each ExpertBitset512 is exactly
// one 512-bit ZMM register: 1 vpandnq + 1 vpopcntq + 1 vpaddq per layer!
HF_FPS_LENS_HD HF_FPS_LENS_INLINE int marginal_union_sum(
    const ExpertBitset512* current_union,
    const ExpertBitset512* candidate_masks,
    int num_layers) noexcept {
#if HF_FPS_LENS_USE_AVX512_VPOPCNT
    __m512i acc = _mm512_setzero_si512();
    for (int l = 0; l < num_layers; ++l) {
        const __m512i u = _mm512_load_si512(static_cast<const void*>(current_union[l].w));
        const __m512i c = _mm512_load_si512(static_cast<const void*>(candidate_masks[l].w));
        const __m512i diff = _mm512_andnot_si512(u, c);
        acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(diff));
    }
    return static_cast<int>(_mm512_reduce_add_epi64(acc));
#else
    int total = 0;
    for (int l = 0; l < num_layers; ++l) {
        total += current_union[l].marginal_union_count(candidate_masks[l]);
    }
    return total;
#endif
}

HF_FPS_LENS_HD HF_FPS_LENS_INLINE int union_inplace_sum(
    ExpertBitset512* current_union,
    const ExpertBitset512* add_masks,
    int num_layers) noexcept {
#if HF_FPS_LENS_USE_AVX512_VPOPCNT
    __m512i acc = _mm512_setzero_si512();
    for (int l = 0; l < num_layers; ++l) {
        const __m512i u = _mm512_load_si512(static_cast<const void*>(current_union[l].w));
        const __m512i a = _mm512_load_si512(static_cast<const void*>(add_masks[l].w));
        const __m512i nu = _mm512_or_si512(u, a);
        _mm512_store_si512(static_cast<void*>(current_union[l].w), nu);
        acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(nu));
    }
    return static_cast<int>(_mm512_reduce_add_epi64(acc));
#else
    int total = 0;
    for (int l = 0; l < num_layers; ++l) {
        current_union[l].union_inplace(add_masks[l]);
        total += current_union[l].popcount();
    }
    return total;
#endif
}

// ============================================================================
// 2. VerifyCostModel + Online RLS / Batch OLS Calibrator
//    T_verify(D, W, E) = C0 + Cd * D + Cw * W + Ce * E
//    where E = sum_{l=0}^{L-1} |U_l(S)| (total unique expert-layer activations).
// ============================================================================

struct TelemetrySample {
    double depth = 0.0;            // D: sequential verify depth
    double width = 0.0;            // W: active verify rows (roots + active drafts)
    double unique_experts = 0.0;   // E: sum_l |U_l(S)| across MoE layers
    double verify_ms = 0.0;        // measured target verify latency (ms)
};

struct CostFitMetrics {
    size_t sample_count = 0;
    double r_squared = 0.0;
    double rmse_ms = 0.0;
    double mae_ms = 0.0;
    bool well_conditioned = false;
};

struct VerifyCostModel {
    // Core v7 512E-QAD default anchor parameters (ms):
    //   M=1  (D=1, W=1, E=280):  3.20 + 0.20 + 0.35 + 2.38 =  6.13..6.68 ms
    //   M=4  (D=1, W=4, E=800):  3.20 + 0.20 + 1.40 + 6.80 = 11.60 ms
    //   M=8  (D=2, W=8, E=1640): 3.20 + 0.40 + 2.80 + 13.94 = 20.34 ms
    double C0 = 3.20;
    double Cd = 0.20;
    double Cw = 0.35;
    double Ce = 0.0085;

    HF_FPS_LENS_HD HF_FPS_LENS_INLINE double predict_ms(
        double depth, double width, double unique_experts) const noexcept {
        return C0 + Cd * depth + Cw * width + Ce * unique_experts;
    }

    HF_FPS_LENS_HD HF_FPS_LENS_INLINE double marginal_ms(
        double delta_depth, double delta_width, double delta_unique_experts) const noexcept {
        return Cd * delta_depth + Cw * delta_width + Ce * delta_unique_experts;
    }

    HF_FPS_LENS_HD HF_FPS_LENS_INLINE bool is_physical() const noexcept {
        return std::isfinite(C0) && std::isfinite(Cd) &&
               std::isfinite(Cw) && std::isfinite(Ce) &&
               C0 >= 0.0 && Cd >= 0.0 && Cw >= 0.0 && Ce >= 0.0;
    }

    HF_FPS_LENS_HD HF_FPS_LENS_INLINE void clamp_nonnegative() noexcept {
        C0 = (std::isfinite(C0) && C0 > 0.0) ? C0 : 0.0;
        Cd = (std::isfinite(Cd) && Cd > 0.0) ? Cd : 0.0;
        Cw = (std::isfinite(Cw) && Cw > 0.0) ? Cw : 0.0;
        Ce = (std::isfinite(Ce) && Ce > 0.0) ? Ce : 0.0;
    }
};

// Zero-allocation 4x4 linear solver (Gaussian elimination with partial pivoting).
inline bool solve_4x4(double A[4][4], double b[4], double x[4]) noexcept {
    double M[4][5];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            M[i][j] = A[i][j];
        }
        M[i][4] = b[i];
    }

    for (int col = 0; col < 4; ++col) {
        int pivot = col;
        double max_abs = std::fabs(M[col][col]);
        for (int r = col + 1; r < 4; ++r) {
            const double v = std::fabs(M[r][col]);
            if (v > max_abs) {
                max_abs = v;
                pivot = r;
            }
        }
        if (max_abs < 1e-12 || !std::isfinite(max_abs)) {
            return false;
        }
        if (pivot != col) {
            for (int j = col; j < 5; ++j) {
                const double tmp = M[col][j];
                M[col][j] = M[pivot][j];
                M[pivot][j] = tmp;
            }
        }
        const double inv_piv = 1.0 / M[col][col];
        for (int r = col + 1; r < 4; ++r) {
            const double f = M[r][col] * inv_piv;
            M[r][col] = 0.0;
            for (int j = col + 1; j < 5; ++j) {
                M[r][j] -= f * M[col][j];
            }
        }
    }

    for (int r = 3; r >= 0; --r) {
        double sum = M[r][4];
        for (int j = r + 1; j < 4; ++j) {
            sum -= M[r][j] * x[j];
        }
        x[r] = sum / M[r][r];
        if (!std::isfinite(x[r])) {
            return false;
        }
    }
    return true;
}

inline CostFitMetrics evaluate_cost_model(
    const VerifyCostModel& model,
    const TelemetrySample* samples,
    size_t count) noexcept {
    CostFitMetrics m;
    if (!samples || count == 0) {
        return m;
    }

    double sum_y = 0.0;
    size_t valid = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto& s = samples[i];
        if (!std::isfinite(s.depth) || !std::isfinite(s.width) ||
            !std::isfinite(s.unique_experts) || !std::isfinite(s.verify_ms)) {
            continue;
        }
        sum_y += s.verify_ms;
        ++valid;
    }
    if (valid == 0) {
        return m;
    }
    const double mean_y = sum_y / static_cast<double>(valid);

    double ss_res = 0.0;
    double ss_tot = 0.0;
    double sum_abs = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const auto& s = samples[i];
        if (!std::isfinite(s.depth) || !std::isfinite(s.width) ||
            !std::isfinite(s.unique_experts) || !std::isfinite(s.verify_ms)) {
            continue;
        }
        const double pred = model.predict_ms(s.depth, s.width, s.unique_experts);
        const double err = s.verify_ms - pred;
        ss_res += err * err;
        const double dy = s.verify_ms - mean_y;
        ss_tot += dy * dy;
        sum_abs += std::fabs(err);
    }

    m.sample_count = valid;
    m.rmse_ms = std::sqrt(ss_res / static_cast<double>(valid));
    m.mae_ms = sum_abs / static_cast<double>(valid);
    m.r_squared = (ss_tot > 1e-18) ? (1.0 - ss_res / ss_tot) : (ss_res < 1e-18 ? 1.0 : 0.0);
    m.well_conditioned = true;
    return m;
}

// Fits T = C0 + Cd*D + Cw*W + Ce*E via exact normal equations with optional
// tiny Tikhonov ridge (zero allocations).
inline CostFitMetrics fit_ols(
    const TelemetrySample* samples,
    size_t count,
    VerifyCostModel& out_model,
    double ridge = 1e-9,
    bool clamp_nonneg = false) noexcept {
    CostFitMetrics metrics;
    if (!samples || count < 4) {
        return metrics;
    }

    double xtx[4][4] = {};
    double xty[4] = {};
    size_t valid = 0;

    for (size_t i = 0; i < count; ++i) {
        const auto& s = samples[i];
        if (!std::isfinite(s.depth) || !std::isfinite(s.width) ||
            !std::isfinite(s.unique_experts) || !std::isfinite(s.verify_ms)) {
            continue;
        }
        const double phi[4] = {1.0, s.depth, s.width, s.unique_experts};
        for (int r = 0; r < 4; ++r) {
            xty[r] += phi[r] * s.verify_ms;
            for (int c = 0; c < 4; ++c) {
                xtx[r][c] += phi[r] * phi[c];
            }
        }
        ++valid;
    }
    if (valid < 4) {
        return metrics;
    }

    // Scale-aware tiny ridge keeps inversion stable for E ~ 10^3 while preserving exact OLS.
    for (int r = 0; r < 4; ++r) {
        xtx[r][r] += ridge;
    }

    double theta[4] = {};
    if (!solve_4x4(xtx, xty, theta)) {
        return metrics;
    }

    VerifyCostModel fitted;
    fitted.C0 = theta[0];
    fitted.Cd = theta[1];
    fitted.Cw = theta[2];
    fitted.Ce = theta[3];
    if (clamp_nonneg) {
        fitted.clamp_nonnegative();
    }

    out_model = fitted;
    metrics = evaluate_cost_model(out_model, samples, count);
    metrics.well_conditioned = true;
    return metrics;
}

// Fits the architecture-blind baseline T = C0 + Cd*D + Cw*W (Ce = 0)
// to measure the R^2 lift gained by adding the unique-expert footprint term E.
inline CostFitMetrics fit_ols_no_footprint(
    const TelemetrySample* samples,
    size_t count,
    VerifyCostModel& out_model,
    double ridge = 1e-9) noexcept {
    CostFitMetrics metrics;
    if (!samples || count < 3) {
        return metrics;
    }

    double xtx[4][4] = {};
    double xty[4] = {};
    size_t valid = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto& s = samples[i];
        if (!std::isfinite(s.depth) || !std::isfinite(s.width) || !std::isfinite(s.verify_ms)) {
            continue;
        }
        const double phi[4] = {1.0, s.depth, s.width, 0.0};
        for (int r = 0; r < 3; ++r) {
            xty[r] += phi[r] * s.verify_ms;
            for (int c = 0; c < 3; ++c) {
                xtx[r][c] += phi[r] * phi[c];
            }
        }
        ++valid;
    }
    if (valid < 3) {
        return metrics;
    }
    for (int r = 0; r < 3; ++r) {
        xtx[r][r] += ridge;
    }
    xtx[3][3] = 1.0;
    xty[3] = 0.0;

    double theta[4] = {};
    if (!solve_4x4(xtx, xty, theta)) {
        return metrics;
    }
    out_model.C0 = theta[0];
    out_model.Cd = theta[1];
    out_model.Cw = theta[2];
    out_model.Ce = 0.0;
    metrics = evaluate_cost_model(out_model, samples, count);
    metrics.well_conditioned = true;
    return metrics;
}

// Online Recursive Least Squares (RLS) calibrator with exponential forgetting.
// Zero heap allocation, O(1) per telemetry sample.
class VerifyCostModelRls {
public:
    explicit VerifyCostModelRls(
        const VerifyCostModel& prior = VerifyCostModel{},
        double forgetting_factor = 0.995,
        double initial_variance = 1e4) noexcept
        : forgetting_(std::clamp(forgetting_factor, 0.8, 1.0)),
          init_var_(std::max(initial_variance, 1.0)) {
        reset(prior);
    }

    void reset(const VerifyCostModel& prior = VerifyCostModel{}) noexcept {
        theta_[0] = prior.C0;
        theta_[1] = prior.Cd;
        theta_[2] = prior.Cw;
        theta_[3] = prior.Ce;
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                P_[r][c] = (r == c) ? init_var_ : 0.0;
            }
        }
        // Normalize feature scale for E (~10^3) to keep P well-conditioned.
        P_[3][3] = init_var_ * 1e-4;
        samples_ = 0;
        ema_abs_err_ = 0.0;
    }

    // Updates RLS state with one live (D, W, E, verify_ms) observation.
    // Returns false if the sample is invalid/non-finite.
    bool update(double depth, double width, double unique_experts, double verify_ms) noexcept {
        if (!std::isfinite(depth) || !std::isfinite(width) ||
            !std::isfinite(unique_experts) || !std::isfinite(verify_ms) ||
            depth < 0.0 || width < 0.0 || unique_experts < 0.0 || verify_ms <= 0.0) {
            return false;
        }

        const double phi[4] = {1.0, depth, width, unique_experts};
        double P_phi[4] = {};
        double denom = forgetting_;
        for (int r = 0; r < 4; ++r) {
            double s = 0.0;
            for (int c = 0; c < 4; ++c) {
                s += P_[r][c] * phi[c];
            }
            P_phi[r] = s;
            denom += phi[r] * s;
        }
        if (!(denom > 1e-18) || !std::isfinite(denom)) {
            return false;
        }

        const double inv_denom = 1.0 / denom;
        double K[4];
        for (int r = 0; r < 4; ++r) {
            K[r] = P_phi[r] * inv_denom;
        }

        double pred = 0.0;
        for (int r = 0; r < 4; ++r) {
            pred += theta_[r] * phi[r];
        }
        const double err = verify_ms - pred;
        for (int r = 0; r < 4; ++r) {
            theta_[r] += K[r] * err;
        }

        // Covariance update with symmetry enforcement.
        const double inv_lam = 1.0 / forgetting_;
        for (int r = 0; r < 4; ++r) {
            for (int c = r; c < 4; ++c) {
                const double upd = (P_[r][c] - K[r] * P_phi[c]) * inv_lam;
                P_[r][c] = upd;
                P_[c][r] = upd;
            }
        }

        ++samples_;
        const double ae = std::fabs(err);
        ema_abs_err_ = (samples_ == 1) ? ae : (0.95 * ema_abs_err_ + 0.05 * ae);
        return true;
    }

    bool update(const TelemetrySample& s) noexcept {
        return update(s.depth, s.width, s.unique_experts, s.verify_ms);
    }

    VerifyCostModel export_model(bool clamp_nonneg = true) const noexcept {
        VerifyCostModel m;
        m.C0 = theta_[0];
        m.Cd = theta_[1];
        m.Cw = theta_[2];
        m.Ce = theta_[3];
        if (clamp_nonneg) {
            m.clamp_nonnegative();
        }
        return m;
    }

    size_t sample_count() const noexcept { return samples_; }
    double ema_abs_error_ms() const noexcept { return ema_abs_err_; }

private:
    double forgetting_;
    double init_var_;
    double theta_[4] = {};
    double P_[4][4] = {};
    size_t samples_ = 0;
    double ema_abs_err_ = 0.0;
};

// ============================================================================
// 3. FPS-Slate: Marginal Expert-Footprint Submodular Speculative Slate Selector
//    Supports both:
//      - B=1 tree/chain packing (M <= 16, ancestor-closed)
//      - B=2..8 batched speculation (M <= 16, fixed-row or packed CG-ASS)
// ============================================================================

enum class DraftSource : uint8_t {
    Mtp = 0,
    InfGram = 1,
    TokenRecycle = 2,
    Root = 3,
};

struct FpsSlateConfig {
    int num_moe_layers = kDefaultNumMoeLayers;  // <= kMaxMoeLayers
    int max_verify_m = kMaxVerifyM;             // hard graph cap <= 16
    int max_depth = 16;                         // optional depth cap
    double root_expected_acc = 1.0;             // target root token acceptance
    double min_marginal_ratio_eps = 1e-9;       // strict improvement hysteresis
    double infgram_tie_bonus = 1e-12;           // prefer zero-draft-cost InfGram on ties
    bool enforce_ancestor_closed = true;        // require parent active before child
};

struct FpsSlateCandidate {
    int32_t token_id = 0;
    int16_t parent_idx = -1;                    // -1 => child of slot's root
    int16_t fixed_row_idx = -1;                 // optional fixed graph row for CG-ASS
    uint8_t slot_idx = 0;                       // 0 for B=1, 0..B-1 for batched
    uint8_t depth = 1;                          // >= 1 for draft tokens
    DraftSource source = DraftSource::Mtp;
    float p_accept = 0.0f;                      // path acceptance probability in [0, 1]
    float extra_cost_ms = 0.0f;                 // optional draft overhead tie-breaker
    // Caller-owned array of `num_moe_layers` ExpertBitset512 masks (zero-copy).
    const ExpertBitset512* expert_masks = nullptr;
};

struct FpsSlateResult {
    uint16_t active_mask = 0;                          // bit r = 1 iff verify row r is active
    int32_t row_candidate_idx[kMaxVerifyM] = {};       // -1 for root rows and dead lanes
    int32_t row_expert_id_override[kMaxVerifyM] = {};  // 0 = active (real route), -1 = dead lane
    uint8_t row_slot[kMaxVerifyM] = {};
    int8_t candidate_accepted[kMaxCandidates] = {};

    int total_rows = 0;                                // graph M (active + dead tail/masked)
    int root_rows = 0;
    int active_rows = 0;
    int active_draft_rows = 0;
    int dead_rows = 0;
    int max_active_depth = 0;
    int total_unique_experts = 0;                      // sum_l |U_l(S)|

    double expected_accepted_tokens = 0.0;
    double predicted_verify_ms = 0.0;
    double predicted_goodput_tok_per_ms = 0.0;
    double root_only_verify_ms = 0.0;
    double root_only_goodput_tok_per_ms = 0.0;

    int dropped_low_ratio = 0;
    int dropped_budget = 0;
    int dropped_parent = 0;

    HF_FPS_LENS_HD HF_FPS_LENS_INLINE bool is_row_active(int row) const noexcept {
        if (row < 0 || row >= kMaxVerifyM) {
            return false;
        }
        return ((active_mask >> row) & 1u) != 0u;
    }

    // Whole-row dead-lane helper matching CG-ASS invariant in nemochonk_moe_pool.cu:
    //   for every dead row, sets topk_ids[row * top_k + k] = -1 for ALL k.
    //   NEVER partially masks a live row (avoids weight-renormalization trap T1).
    HF_FPS_LENS_HD HF_FPS_LENS_INLINE void apply_whole_row_dead_lanes(
        int32_t* topk_ids, int top_k) const noexcept {
        if (!topk_ids || top_k <= 0) {
            return;
        }
        for (int r = 0; r < total_rows && r < kMaxVerifyM; ++r) {
            if (!is_row_active(r)) {
                int32_t* row_ptr = topk_ids + static_cast<size_t>(r) * static_cast<size_t>(top_k);
                for (int k = 0; k < top_k; ++k) {
                    row_ptr[k] = -1;
                }
            }
        }
    }

    // Debug/test verifier for CG-ASS trap T1: every row is either ALL dead or ALL live.
    HF_FPS_LENS_HD HF_FPS_LENS_INLINE bool verify_whole_row_invariant(
        const int32_t* topk_ids, int top_k) const noexcept {
        if (!topk_ids || top_k <= 0) {
            return false;
        }
        for (int r = 0; r < total_rows && r < kMaxVerifyM; ++r) {
            const int32_t* row_ptr = topk_ids + static_cast<size_t>(r) * static_cast<size_t>(top_k);
            int dead_cnt = 0;
            for (int k = 0; k < top_k; ++k) {
                if (row_ptr[k] < 0) {
                    ++dead_cnt;
                }
            }
            if (is_row_active(r)) {
                if (dead_cnt != 0) {
                    return false;
                }
            } else {
                if (dead_cnt != top_k) {
                    return false;
                }
            }
        }
        return true;
    }
};

class FpsSlateSelector {
public:
    explicit FpsSlateSelector(const FpsSlateConfig& cfg = FpsSlateConfig{}) noexcept
        : cfg_(cfg) {
        sanitize_config();
    }

    void set_config(const FpsSlateConfig& cfg) noexcept {
        cfg_ = cfg;
        sanitize_config();
    }

    const FpsSlateConfig& config() const noexcept { return cfg_; }

    // Packed greedy submodular slate optimizer (B=1 tree/chain or B=2..8 batched).
    //
    // `root_expert_masks`: pointer to `batch_size * num_moe_layers` bitsets
    //   layout: root_expert_masks[slot * num_moe_layers + layer].
    //   May be nullptr (treated as empty root masks).
    // `candidates`: array of `num_candidates` draft candidates (<= kMaxCandidates).
    //
    // Active rows are packed as:
    //   rows [0 .. batch_size-1]        = batch roots (always active)
    //   rows [batch_size .. active-1]   = accepted draft candidates
    //   rows [active .. max_verify_m-1] = dead lanes (active_mask=0, override=-1)
    FpsSlateResult select_slate(
        int batch_size,
        const ExpertBitset512* root_expert_masks,
        const FpsSlateCandidate* candidates,
        int num_candidates,
        const VerifyCostModel& cost_model) const noexcept {
        return select_impl(batch_size, root_expert_masks, candidates, num_candidates,
                           cost_model, /*fixed_row_mode=*/false, 0);
    }

    // Fixed-row graphed batched slate optimizer (CG-ASS zero-recapture mode).
    //
    // Keeps each root at row `slot` (`0..batch_size-1`) and each candidate at its
    // `cand.fixed_row_idx` (`batch_size..fixed_graph_m-1`). Dropped drafts keep
    // their graph slot with `active_mask` bit = 0 and `row_expert_id_override = -1`.
    FpsSlateResult select_fixed_row_slate(
        int batch_size,
        int fixed_graph_m,
        const ExpertBitset512* root_expert_masks,
        const FpsSlateCandidate* candidates,
        int num_candidates,
        const VerifyCostModel& cost_model) const noexcept {
        const int gm = std::clamp(fixed_graph_m, std::max(1, batch_size), cfg_.max_verify_m);
        return select_impl(batch_size, root_expert_masks, candidates, num_candidates,
                           cost_model, /*fixed_row_mode=*/true, gm);
    }

private:
    FpsSlateConfig cfg_;

    void sanitize_config() noexcept {
        cfg_.num_moe_layers = std::clamp(cfg_.num_moe_layers, 1, kMaxMoeLayers);
        cfg_.max_verify_m = std::clamp(cfg_.max_verify_m, 1, kMaxVerifyM);
        cfg_.max_depth = std::max(0, cfg_.max_depth);
        if (!std::isfinite(cfg_.root_expected_acc) || cfg_.root_expected_acc < 0.0) {
            cfg_.root_expected_acc = 1.0;
        }
        if (!std::isfinite(cfg_.min_marginal_ratio_eps) || cfg_.min_marginal_ratio_eps < 0.0) {
            cfg_.min_marginal_ratio_eps = 1e-9;
        }
    }

    FpsSlateResult select_impl(
        int batch_size,
        const ExpertBitset512* root_expert_masks,
        const FpsSlateCandidate* candidates,
        int num_candidates,
        const VerifyCostModel& cost_model,
        bool fixed_row_mode,
        int fixed_graph_m) const noexcept {
        FpsSlateResult res;
        for (int r = 0; r < kMaxVerifyM; ++r) {
            res.row_candidate_idx[r] = -1;
            res.row_expert_id_override[r] = -1;
            res.row_slot[r] = 0;
        }

        const int L = cfg_.num_moe_layers;
        const int B = std::clamp(batch_size, 1, std::min(kMaxBatchSlots, cfg_.max_verify_m));
        const int N = (candidates && num_candidates > 0)
                          ? std::min(num_candidates, kMaxCandidates)
                          : 0;
        const int M_cap = fixed_row_mode ? fixed_graph_m : cfg_.max_verify_m;

        res.total_rows = M_cap;
        res.root_rows = B;
        res.active_rows = B;

        // 1. Seed current expert union with all active root tokens.
        ExpertBitset512 current_union[kMaxMoeLayers];

        for (int s = 0; s < B; ++s) {
            res.active_mask |= static_cast<uint16_t>(1u << s);
            res.row_candidate_idx[s] = -1;
            res.row_expert_id_override[s] = 0;
            res.row_slot[s] = static_cast<uint8_t>(s);
            if (root_expert_masks) {
                const ExpertBitset512* slot_masks = root_expert_masks + s * L;
                for (int l = 0; l < L; ++l) {
                    current_union[l].union_inplace(slot_masks[l]);
                }
            }
        }

        int current_unique = 0;
        for (int l = 0; l < L; ++l) {
            current_unique += current_union[l].popcount();
        }

        // Baseline state: roots only (D=1 sequential forward step, W=B active rows).
        int current_depth = 1;
        double current_exp_acc = static_cast<double>(B) * cfg_.root_expected_acc;
        double current_ms = cost_model.predict_ms(
            static_cast<double>(current_depth),
            static_cast<double>(B),
            static_cast<double>(current_unique));
        if (!(current_ms > 1e-9) || !std::isfinite(current_ms)) {
            current_ms = 1e-9;
        }
        double current_goodput = current_exp_acc / current_ms;

        res.root_only_verify_ms = current_ms;
        res.root_only_goodput_tok_per_ms = current_goodput;

        // Track per-candidate state (0=unselected, 1=selected, 2=pruned).
        uint8_t state[kMaxCandidates] = {};

        // Quick-prune clearly invalid/low-ratio candidates without touching bitsets.
        for (int i = 0; i < N; ++i) {
            const auto& c = candidates[i];
            if (c.p_accept <= 0.0f || !std::isfinite(c.p_accept) ||
                c.depth > cfg_.max_depth ||
                c.slot_idx >= static_cast<uint8_t>(B)) {
                state[i] = 2u;
                continue;
            }
            if (fixed_row_mode) {
                if (c.fixed_row_idx < B || c.fixed_row_idx >= M_cap) {
                    state[i] = 2u;
                    ++res.dropped_budget;
                    continue;
                }
            }
            const double min_dt = std::max(
                1e-12, cost_model.Cw + std::max(0.0, static_cast<double>(c.extra_cost_ms)));
            if (static_cast<double>(c.p_accept) <=
                (current_goodput + cfg_.min_marginal_ratio_eps) * min_dt) {
                state[i] = 2u;
                ++res.dropped_low_ratio;
                continue;
            }
        }

        int pack_cursor = B;
        const int draft_budget = M_cap - B;

        // 2. Greedy submodular ratio maximization:
        //    Pick argmax_c { p_c / delta_T(c | S) } strictly exceeding E(S) / T(S).
        //    Direct branchless AVX-512 VPOPCNTDQ marginal_union_sum beats sparse
        //    delta-list maintenance by eliminating indirection and cache writes.
        for (int round = 0; round < draft_budget && round < N; ++round) {
            int best_idx = -1;
            double best_ratio = current_goodput + cfg_.min_marginal_ratio_eps;
            double best_score = best_ratio;
            double best_dt = 0.0;
            int best_marg_f = 0;
            int best_new_depth = current_depth;

            for (int i = 0; i < N; ++i) {
                if (state[i] != 0u) {
                    continue;
                }
                const auto& c = candidates[i];

                // Ancestor-closed check (parent must be root or already selected).
                if (cfg_.enforce_ancestor_closed && c.parent_idx >= 0) {
                    if (c.parent_idx >= N || state[c.parent_idx] != 1u) {
                        continue;
                    }
                }

                // Fixed-row collision guard.
                if (fixed_row_mode && res.is_row_active(c.fixed_row_idx)) {
                    state[i] = 2u;
                    ++res.dropped_budget;
                    continue;
                }

                const int cand_depth = static_cast<int>(c.depth) + 1; // +1 for root step
                const int new_depth = (cand_depth > current_depth) ? cand_depth : current_depth;
                const double dd = static_cast<double>(new_depth - current_depth);

                // Quick upper-bound check before touching bitsets.
                const double p_c = static_cast<double>(c.p_accept);
                const double extra_c = std::max(0.0, static_cast<double>(c.extra_cost_ms));
                const double min_dt = std::max(1e-12, cost_model.marginal_ms(dd, 1.0, 0.0) + extra_c);
                const double tie_slack = (c.source == DraftSource::InfGram)
                                             ? cfg_.infgram_tie_bonus * min_dt
                                             : 0.0;
                if (p_c + tie_slack <= best_ratio * min_dt) {
                    if (dd == 0.0 &&
                        p_c <= (current_goodput + cfg_.min_marginal_ratio_eps) * min_dt) {
                        state[i] = 2u;
                        ++res.dropped_low_ratio;
                    }
                    continue;
                }

                const int marg_f = c.expert_masks
                                       ? marginal_union_sum(current_union, c.expert_masks, L)
                                       : 0;
                const double dt = std::max(
                    1e-12,
                    cost_model.marginal_ms(dd, 1.0, static_cast<double>(marg_f)) + extra_c);
                const double ratio = p_c / dt;
                const double tie_score =
                    ratio + ((c.source == DraftSource::InfGram) ? cfg_.infgram_tie_bonus : 0.0);

                if (ratio > current_goodput + cfg_.min_marginal_ratio_eps) {
                    bool take = false;
                    if (best_idx < 0) {
                        take = true;
                    } else if (tie_score > best_score + 1e-15) {
                        take = true;
                    } else if (std::fabs(tie_score - best_score) <= 1e-15 &&
                               p_c > static_cast<double>(candidates[best_idx].p_accept)) {
                        take = true;
                    }
                    if (take) {
                        best_idx = i;
                        best_ratio = ratio;
                        best_score = tie_score;
                        best_dt = dt;
                        best_marg_f = marg_f;
                        best_new_depth = new_depth;
                    }
                }
            }

            if (best_idx < 0) {
                break;
            }

            // Accept best candidate into the slate.
            const auto& chosen = candidates[best_idx];
            state[best_idx] = 1u;
            res.candidate_accepted[best_idx] = 1;

            const int target_row = fixed_row_mode ? static_cast<int>(chosen.fixed_row_idx) : pack_cursor++;
            res.active_mask |= static_cast<uint16_t>(1u << target_row);
            res.row_candidate_idx[target_row] = best_idx;
            res.row_expert_id_override[target_row] = 0;
            res.row_slot[target_row] = chosen.slot_idx;

            ++res.active_rows;
            ++res.active_draft_rows;
            current_depth = best_new_depth;
            current_unique += best_marg_f;
            current_exp_acc += static_cast<double>(chosen.p_accept);
            current_ms += best_dt;
            current_goodput = current_exp_acc / current_ms;

            if (chosen.expert_masks && best_marg_f > 0) {
                for (int l = 0; l < L; ++l) {
                    current_union[l].union_inplace(chosen.expert_masks[l]);
                }
            }
        }

        // 3. Account for why remaining candidates were dropped.
        for (int i = 0; i < N; ++i) {
            if (state[i] == 0u) {
                const auto& c = candidates[i];
                if (cfg_.enforce_ancestor_closed && c.parent_idx >= 0 &&
                    (c.parent_idx >= N || state[c.parent_idx] != 1u)) {
                    ++res.dropped_parent;
                } else if (res.active_draft_rows >= draft_budget) {
                    ++res.dropped_budget;
                } else {
                    ++res.dropped_low_ratio;
                }
            }
        }

        res.dead_rows = res.total_rows - res.active_rows;
        res.max_active_depth = current_depth;
        res.total_unique_experts = current_unique;
        res.expected_accepted_tokens = current_exp_acc;
        res.predicted_verify_ms = current_ms;
        res.predicted_goodput_tok_per_ms = current_goodput;
        return res;
    }
};

// ============================================================================
// 4. LensStage: Training-Free Router-Lens l+1 Expert MALL Prefetch Planner
//    Strictly enforces 96 MiB MALL budget (default pins 36.12 MiB draft head).
// ============================================================================

struct LensStageConfig {
    size_t mall_budget_bytes = kMallBudgetBytes;             // 96.00 MiB
    size_t pinned_draft_head_bytes = kDefaultDraftHeadMallBytes; // 36.12 MiB
    size_t expert_bytes = kDefaultExpertBytes;               // 1.3125 MiB (W1+W2)
    size_t router_gate_bytes_per_buffer = 0ULL;              // optional +3.0 MiB/buf
    size_t reserved_headroom_bytes = 0ULL;                   // safety margin / KV lines
    uint32_t ping_pong_buffers = 2u;                         // double-buffered layer l/l+1
    bool pin_draft_head = true;                              // NEVER evict draft head by default
    double min_recall_to_enable = 0.60;                      // stop rule per DS-Web-1
    int num_moe_layers = kDefaultNumMoeLayers;

    HF_FPS_LENS_HD HF_FPS_LENS_INLINE size_t pinned_mall_bytes() const noexcept {
        return pin_draft_head ? pinned_draft_head_bytes : 0ULL;
    }

    HF_FPS_LENS_HD HF_FPS_LENS_INLINE size_t usable_mall_bytes(
        size_t competing_mall_bytes = 0ULL) const noexcept {
        const size_t fixed = sat_add_size(
            sat_add_size(pinned_mall_bytes(), reserved_headroom_bytes),
            competing_mall_bytes);
        return (mall_budget_bytes > fixed) ? (mall_budget_bytes - fixed) : 0ULL;
    }

    // Strict capacity cap: max experts/layer that fit in MALL without evicting
    // pinned draft head (unless pin_draft_head == false) or competing claimants.
    //   Default (96 - 36.12) / (2 * 1.3125) = 22.81 -> 22 experts/layer.
    //   Evictable (96 - 9.0) / (2 * 1.3125) = 33.14 -> 33 experts/layer.
    HF_FPS_LENS_HD HF_FPS_LENS_INLINE uint32_t max_experts_per_layer(
        size_t competing_mall_bytes = 0ULL) const noexcept {
        if (expert_bytes == 0ULL) {
            return 0u;
        }
        const size_t usable = usable_mall_bytes(competing_mall_bytes);
        const size_t bufs = (ping_pong_buffers > 0u) ? static_cast<size_t>(ping_pong_buffers) : 1ULL;
        const size_t per_buf = usable / bufs;
        if (per_buf <= router_gate_bytes_per_buffer) {
            return 0u;
        }
        const size_t cap = (per_buf - router_gate_bytes_per_buffer) / expert_bytes;
        return static_cast<uint32_t>(std::min<size_t>(cap, kMaxPrefetchExperts));
    }

    HF_FPS_LENS_HD HF_FPS_LENS_INLINE size_t total_mall_footprint(
        uint32_t experts_per_layer,
        size_t competing_mall_bytes = 0ULL) const noexcept {
        const size_t bufs = (ping_pong_buffers > 0u) ? static_cast<size_t>(ping_pong_buffers) : 1ULL;
        const size_t per_buf = sat_add_size(
            router_gate_bytes_per_buffer,
            static_cast<size_t>(experts_per_layer) * expert_bytes);
        const size_t stage_total = per_buf * bufs;
        const size_t fixed = sat_add_size(
            sat_add_size(pinned_mall_bytes(), reserved_headroom_bytes),
            competing_mall_bytes);
        return sat_add_size(fixed, stage_total);
    }
};

struct LensStageLayerPlan {
    int32_t src_layer = -1;
    int32_t dst_layer = -1;
    uint16_t expert_ids[kMaxPrefetchExperts] = {};
    float scores[kMaxPrefetchExperts] = {};
    uint16_t count = 0;
    uint16_t max_allowed = 0;
    size_t staged_bytes_per_buffer = 0;
    size_t staged_bytes_total = 0;
    size_t total_mall_bytes = 0;
    uint32_t wave_load_b128_count = 0;    // ceil(staged_bytes_per_buffer / 512 B)
    bool draft_head_protected = true;
    bool disabled_due_to_conflict = false;
    bool disabled_due_to_recall = false;

    HF_FPS_LENS_HD HF_FPS_LENS_INLINE ExpertBitset512 to_bitset() const noexcept {
        return ExpertBitset512::from_ids_u16(expert_ids, static_cast<int>(count));
    }
};

struct LensStageRecallStats {
    uint64_t total_actual = 0;
    uint64_t total_hits = 0;
    double ema_recall = 1.0;

    HF_FPS_LENS_HD HF_FPS_LENS_INLINE double cumulative_recall() const noexcept {
        return (total_actual > 0ULL)
                   ? (static_cast<double>(total_hits) / static_cast<double>(total_actual))
                   : 1.0;
    }

    HF_FPS_LENS_HD HF_FPS_LENS_INLINE void record(int hits, int actual) noexcept {
        if (actual <= 0) {
            return;
        }
        const int clamped_hits = std::clamp(hits, 0, actual);
        total_hits += static_cast<uint64_t>(clamped_hits);
        total_actual += static_cast<uint64_t>(actual);
        const double r = static_cast<double>(clamped_hits) / static_cast<double>(actual);
        ema_recall = 0.90 * ema_recall + 0.10 * r;
    }
};

// Training-free router-lens logit scorer (host reference / unit test helper):
//   scores[e] = dot(norm_h, W_router_next[e])
// where `h_in` is layer l input hidden state (dim d) and `W_router_next` is
// layer l+1 router weight matrix [num_experts, d] row-major.
inline void compute_router_lens_logits(
    const float* h_in,
    const float* rms_weight,      // optional [d], may be nullptr
    float rms_eps,
    const float* W_router_next,   // [num_experts, d] row-major
    int num_experts,
    int dim,
    float* out_logits) noexcept {
    if (!h_in || !W_router_next || !out_logits || num_experts <= 0 || dim <= 0) {
        return;
    }
    double ss = 0.0;
    for (int j = 0; j < dim; ++j) {
        const double v = static_cast<double>(h_in[j]);
        ss += v * v;
    }
    const float inv_rms = static_cast<float>(
        1.0 / std::sqrt(ss / static_cast<double>(dim) + static_cast<double>(rms_eps)));

    for (int e = 0; e < num_experts; ++e) {
        const float* row = W_router_next + static_cast<size_t>(e) * static_cast<size_t>(dim);
        double acc = 0.0;
        if (rms_weight) {
            for (int j = 0; j < dim; ++j) {
                acc += static_cast<double>(h_in[j] * inv_rms * rms_weight[j]) *
                       static_cast<double>(row[j]);
            }
        } else {
            for (int j = 0; j < dim; ++j) {
                acc += static_cast<double>(h_in[j] * inv_rms) *
                       static_cast<double>(row[j]);
            }
        }
        out_logits[e] = static_cast<float>(acc);
    }
}

class LensStagePrefetchPlanner {
public:
    explicit LensStagePrefetchPlanner(const LensStageConfig& cfg = LensStageConfig{}) noexcept
        : cfg_(cfg) {
        sanitize_config();
    }

    void set_config(const LensStageConfig& cfg) noexcept {
        cfg_ = cfg;
        sanitize_config();
    }

    const LensStageConfig& config() const noexcept { return cfg_; }

    uint32_t max_experts_per_layer(size_t competing_mall_bytes = 0ULL) const noexcept {
        return cfg_.max_experts_per_layer(competing_mall_bytes);
    }

    void reset_recall_stats() noexcept {
        for (int l = 0; l < kMaxMoeLayers; ++l) {
            recall_[l] = LensStageRecallStats{};
        }
    }

    const LensStageRecallStats& layer_recall_stats(int layer) const noexcept {
        const int idx = std::clamp(layer, 0, kMaxMoeLayers - 1);
        return recall_[idx];
    }

    // Update recall telemetry after layer `dst_layer` executes its real router.
    void record_actual_routing(
        const LensStageLayerPlan& plan,
        const ExpertBitset512& actual_routed) noexcept {
        if (plan.dst_layer < 0 || plan.dst_layer >= kMaxMoeLayers) {
            return;
        }
        const int actual_cnt = actual_routed.popcount();
        if (actual_cnt <= 0) {
            return;
        }
        const ExpertBitset512 predicted = plan.to_bitset();
        const int hits = predicted.overlap_count(actual_routed);
        recall_[plan.dst_layer].record(hits, actual_cnt);
    }

    // Build MALL-budgeted prefetch plan for layer `dst_layer` (typically src_layer + 1)
    // from training-free router-lens logits. Zero heap allocation.
    LensStageLayerPlan plan_layer_prefetch(
        int src_layer,
        int dst_layer,
        const float* router_lens_logits,
        int num_experts,
        int desired_count,
        const ExpertBitset512* already_warm_mall = nullptr,
        size_t competing_mall_bytes = 0ULL) const noexcept {
        LensStageLayerPlan plan;
        plan.src_layer = src_layer;
        plan.dst_layer = dst_layer;
        plan.draft_head_protected = cfg_.pin_draft_head;

        const uint32_t max_cap = cfg_.max_experts_per_layer(competing_mall_bytes);
        plan.max_allowed = static_cast<uint16_t>(max_cap);

        const size_t fixed_used = sat_add_size(
            sat_add_size(cfg_.pinned_mall_bytes(), cfg_.reserved_headroom_bytes),
            competing_mall_bytes);
        plan.total_mall_bytes = fixed_used;

        if (max_cap == 0u || !router_lens_logits || num_experts <= 0 || desired_count <= 0) {
            plan.disabled_due_to_conflict = (max_cap == 0u);
            return plan;
        }

        // Stop rule: disable prefetch for a layer whose rolling recall collapsed.
        if (dst_layer >= 0 && dst_layer < kMaxMoeLayers) {
            const auto& rs = recall_[dst_layer];
            if (rs.total_actual >= 100ULL && rs.ema_recall < cfg_.min_recall_to_enable) {
                plan.disabled_due_to_recall = true;
                return plan;
            }
        }

        const int E = std::min(num_experts, kNumExperts512);
        const int target = std::min<int>(desired_count, static_cast<int>(max_cap));

        // Maintain top-`target` sorted descending via zero-alloc insertion sort.
        // For target <= 33 and E = 512, worst case is tiny and stays in registers/L1.
        int count = 0;
        for (int e = 0; e < E; ++e) {
            if (already_warm_mall && already_warm_mall->test(e)) {
                continue;
            }
            const float sc = router_lens_logits[e];
            if (!std::isfinite(sc)) {
                continue;
            }
            if (count == target && sc <= plan.scores[count - 1]) {
                continue;
            }
            int pos = (count < target) ? count++ : (target - 1);
            while (pos > 0 && sc > plan.scores[pos - 1]) {
                plan.scores[pos] = plan.scores[pos - 1];
                plan.expert_ids[pos] = plan.expert_ids[pos - 1];
                --pos;
            }
            plan.scores[pos] = sc;
            plan.expert_ids[pos] = static_cast<uint16_t>(e);
        }

        plan.count = static_cast<uint16_t>(count);
        const size_t bufs = (cfg_.ping_pong_buffers > 0u)
                                ? static_cast<size_t>(cfg_.ping_pong_buffers)
                                : 1ULL;
        const size_t per_buf = sat_add_size(
            cfg_.router_gate_bytes_per_buffer,
            static_cast<size_t>(count) * cfg_.expert_bytes);
        plan.staged_bytes_per_buffer = per_buf;
        plan.staged_bytes_total = per_buf * bufs;
        plan.total_mall_bytes = sat_add_size(fixed_used, plan.staged_bytes_total);
        plan.wave_load_b128_count = static_cast<uint32_t>(
            (per_buf + kGfx1100WaveLoadB128Bytes - 1ULL) / kGfx1100WaveLoadB128Bytes);
        return plan;
    }

    // Convenience: strict invariant check guaranteeing MALL budget safety.
    bool verify_mall_budget(
        const LensStageLayerPlan& plan,
        size_t competing_mall_bytes = 0ULL) const noexcept {
        if (plan.count > plan.max_allowed) {
            return false;
        }
        if (cfg_.pin_draft_head && !plan.draft_head_protected) {
            return false;
        }
        const size_t expected_total = cfg_.total_mall_footprint(
            static_cast<uint32_t>(plan.count), competing_mall_bytes);
        const size_t fixed_used = sat_add_size(
            sat_add_size(cfg_.pinned_mall_bytes(), cfg_.reserved_headroom_bytes),
            competing_mall_bytes);
        if (plan.disabled_due_to_conflict || plan.disabled_due_to_recall || plan.count == 0) {
            if (plan.staged_bytes_total != 0ULL) {
                return false;
            }
            // Planner added zero bytes: safe even if external claimants already exceed budget.
            return (fixed_used <= cfg_.mall_budget_bytes)
                       ? (plan.total_mall_bytes <= cfg_.mall_budget_bytes)
                       : plan.disabled_due_to_conflict;
        }
        return expected_total <= cfg_.mall_budget_bytes &&
               plan.total_mall_bytes <= cfg_.mall_budget_bytes;
    }

private:
    LensStageConfig cfg_;
    LensStageRecallStats recall_[kMaxMoeLayers] = {};

    void sanitize_config() noexcept {
        cfg_.num_moe_layers = std::clamp(cfg_.num_moe_layers, 1, kMaxMoeLayers);
        if (cfg_.ping_pong_buffers == 0u) {
            cfg_.ping_pong_buffers = 1u;
        }
        cfg_.min_recall_to_enable = std::clamp(cfg_.min_recall_to_enable, 0.0, 1.0);
    }
};

} // namespace hf::nemochonk::fps_lens
