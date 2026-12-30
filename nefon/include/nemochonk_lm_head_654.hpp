#pragma once

// ============================================================================
// W7-18: Tiered 6/5/4 bpw lm_head Quantizer, Bit-Exact Ring Packer & Metadata
// ============================================================================
// Header-only C++20 library (stdlib only, 0% GPU, zero external dependencies).
//
// Matches bit-for-bit:
//   - nefon/include/nemochonk_v7_rdna3_kernels.cuh
//   - nefon/csrc/nemochonk/nemochonk_v7_rdna3_kernels.cu
//     (launch_lm_head_tiered_654_1dispatch / lm_head_tiered_654_1dispatch_kernel)
//   - nefon/include/nemochonk_batch_pareto.hpp (LmHeadTieredLayout)
//
// Key geometry (Nemochonk Core-v6, vocab=147,456, dim=3,072):
//   - 1,152 WGs x 128 rows = 147,456 vocab (1 single dispatch, 0 extra launches)
//   - 4 Wave32s / WG, 32 rows / wave
//   - 12 rings / row, 256 weights / ring
//   - Tier-6 (6 bpw): wg < g6_end_wg             -> 48 u32/ring (192 B/ring, 2,304 B/row)
//   - Tier-5 (5 bpw): g6_end_wg <= wg < g5_end_wg-> 40 u32/ring (160 B/ring, 1,920 B/row)
//   - Tier-4 (4 bpw): wg >= g5_end_wg            -> 32 u32/ring (128 B/ring, 1,536 B/row)
//   - Default Gemini20_60_20: g6_end_wg=230 (29,440 rows), g5_end_wg=922
//     (88,576 Tier-5 rows, 29,440 Tier-4 rows), special tokens 0..999 pinned in Tier-6.
//   - Exact VRAM savings vs 6.0 bpw uniform at V=147,456, D=3,072:
//       gross weights: 324.0000 - 270.0000 = 54.0000 MiB (56,623,104 B)
//       inv_perm:      589,824 B = 576 KiB = 0.5625 MiB
//       net savings:   54.0000 - 0.5625    = 53.4375 MiB (-53.44 MiB)
//   - Includes fixed Tier-6 `m36 = hi >> 4u` extraction (fixes legacy
//     K1s_int8.cl alignbit bug where bits [36..51] were mis-shifted).
// ============================================================================

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace hf::nemochonk::lm_head_654 {

// ----------------------------------------------------------------------------
// Core-v6 Tiered 6/5/4 lm_head Architectural Constants
// ----------------------------------------------------------------------------
inline constexpr uint32_t kFormatMagic = 0x3435364Du;     // "M654" LE
inline constexpr uint32_t kFormatMagic854 = 0x3435384Du;  // "M854" LE (Wave-88 T1: tier0_bits=8)
inline constexpr uint32_t kFormatVersion = 1u;
inline constexpr uint32_t kFlagHasPerm = 0x1u;
inline constexpr uint32_t kFlagTier6M36Fixed = 0x2u;
inline constexpr uint32_t kFlagTier0Bits8 = 0x4u;
inline constexpr uint32_t kFlagTier8Int8Sym = 0x8u;  // Wave-89 T5: Tier-0 packed 4x int8 LE/u32

inline constexpr uint32_t kVocabSize = 147456u;
inline constexpr uint32_t kHiddenDim = 3072u;
inline constexpr uint32_t kRowsPerWg = 128u;
inline constexpr uint32_t kTotalWgs = kVocabSize / kRowsPerWg;  // 1,152
inline constexpr uint32_t kWavesPerWg = 4u;
inline constexpr uint32_t kRowsPerWave = kRowsPerWg / kWavesPerWg;  // 32

inline constexpr uint32_t kWeightsPerRing = 256u;
inline constexpr uint32_t kRingsPerRow = kHiddenDim / kWeightsPerRing;  // 12

inline constexpr uint32_t kTier8Bpw = 8u;
inline constexpr uint32_t kTier6Bpw = 6u;
inline constexpr uint32_t kTier5Bpw = 5u;
inline constexpr uint32_t kTier4Bpw = 4u;

inline constexpr uint32_t kTier8WordsPerRing = (kWeightsPerRing * kTier8Bpw) / 32u;  // 64
inline constexpr uint32_t kTier6WordsPerRing = (kWeightsPerRing * kTier6Bpw) / 32u;  // 48
inline constexpr uint32_t kTier5WordsPerRing = (kWeightsPerRing * kTier5Bpw) / 32u;  // 40
inline constexpr uint32_t kTier4WordsPerRing = (kWeightsPerRing * kTier4Bpw) / 32u;  // 32

inline constexpr uint32_t kDefaultG6EndWg = 230u;   // 230 * 128 = 29,440 rows (20.0%)
inline constexpr uint32_t kDefaultG5EndWg = 922u;   // 692 * 128 = 88,576 rows (60.1%)
inline constexpr uint32_t kDefaultPinSpecialCount = 1000u;  // tokens 0..999 pinned in Tier-6

// Bit-exact EXL3 mul1 codebook constants (matches mcg_codebook.cuh & v7_rdna3 TU)
inline constexpr uint32_t kExl3Mul1Const = 0x83DCD12Du;
inline constexpr uint32_t kExl3Mul1Acc = 0x6400u;
inline constexpr uint16_t kExl3Mul1KInvF16Bits = 0x1eeeu;
inline constexpr uint16_t kExl3Mul1KBiasF16Bits = 0xc931u;

static_assert(kTotalWgs == 1152u, "Expected 1,152 WGs for V=147,456");
static_assert(kTotalWgs * kRowsPerWg == kVocabSize, "Vocab must divide by WG size");
static_assert(kRingsPerRow == 12u, "D=3,072 must equal 12 x 256-weight rings");
static_assert(kTier8WordsPerRing == 64u && kTier6WordsPerRing == 48u &&
              kTier5WordsPerRing == 40u && kTier4WordsPerRing == 32u,
              "Ring word counts must match launch_lm_head_tiered_{654,854}_1dispatch");

// ----------------------------------------------------------------------------
// Tier Enum & Uniform Lookup
// ----------------------------------------------------------------------------
enum class Tier : uint8_t {
    Tier8 = 8,
    Tier6 = 6,
    Tier5 = 5,
    Tier4 = 4,
};

constexpr uint32_t words_per_ring(uint32_t bpw) noexcept {
    if (bpw == 8u) return kTier8WordsPerRing;
    if (bpw == 6u) return kTier6WordsPerRing;
    if (bpw == 5u) return kTier5WordsPerRing;
    if (bpw == 4u) return kTier4WordsPerRing;
    return 0u;
}

constexpr uint32_t words_per_ring(Tier tier) noexcept {
    return words_per_ring(static_cast<uint32_t>(tier));
}

constexpr Tier tier_for_wg(uint32_t wg_id, uint32_t g0_end_wg, uint32_t g5_end_wg,
                           uint32_t tier0_bpw = 6u) noexcept {
    if (wg_id < g0_end_wg) return (tier0_bpw == 8u) ? Tier::Tier8 : Tier::Tier6;
    if (wg_id < g5_end_wg) return Tier::Tier5;
    return Tier::Tier4;
}

constexpr Tier tier_for_wg(uint32_t wg_id, uint32_t g6_end_wg, uint32_t g5_end_wg,
                           bool tier0_8bit) noexcept {
    return tier_for_wg(wg_id, g6_end_wg, g5_end_wg, tier0_8bit ? kTier8Bpw : kTier6Bpw);
}

// ----------------------------------------------------------------------------
// Portable IEEE-754 binary16 <-> float32 & Exact AMDGPU Device Mirrors
// ----------------------------------------------------------------------------
inline float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) {
            return std::bit_cast<float>(sign);
        }
        int e = -14;
        uint32_t m = mant;
        while ((m & 0x0400u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x03FFu;
        return std::bit_cast<float>(sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13));
    }
    if (exp == 31u) {
        if (mant == 0u) {
            return std::bit_cast<float>(sign | 0x7F800000u);
        }
        return std::bit_cast<float>(sign | 0x7FC00000u | (mant << 13));
    }
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}

inline uint16_t f32_to_f16_bits(float v) noexcept {
    const uint32_t x = std::bit_cast<uint32_t>(v);
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const uint32_t exp_raw = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp_raw == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant != 0u ? 0x0200u : 0u));
    }
    const int32_t exp = static_cast<int32_t>(exp_raw) - 127 + 15;
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t half_lsb = 1u << (shift - 1u);
        const uint32_t rounded = (mant + half_lsb - 1u + ((mant >> shift) & 1u)) >> shift;
        return static_cast<uint16_t>(sign | rounded);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    const uint32_t round_bit = (mant >> 12) & 1u;
    const uint32_t lsb = (mant >> 13) & 1u;
    uint32_t h_mant = (mant >> 13) + (round_bit & (lsb | ((mant & 0x0FFFu) != 0u)));
    int32_t h_exp = exp;
    if (h_mant == 0x0400u) {
        h_mant = 0u;
        ++h_exp;
        if (h_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(h_exp) << 10) | h_mant);
}

inline uint32_t alignbit(uint32_t hi, uint32_t lo, uint32_t amt) noexcept {
    const uint32_t s = amt & 31u;
    if (s == 0u) return lo;
    return (lo >> s) | (hi << (32u - s));
}

inline uint32_t ubfe(uint32_t val, uint32_t off, uint32_t width) noexcept {
    if (width == 0u) return 0u;
    const uint32_t mask = (width >= 32u) ? 0xFFFFFFFFu : ((1u << width) - 1u);
    return (val >> (off & 31u)) & mask;
}

inline uint32_t sad_u8(uint32_t a, uint32_t b, uint32_t acc) noexcept {
    uint32_t sum = acc;
    for (int i = 0; i < 4; ++i) {
        const int ba = static_cast<int>((a >> (i * 8)) & 0xFFu);
        const int bb = static_cast<int>((b >> (i * 8)) & 0xFFu);
        sum += static_cast<uint32_t>(ba >= bb ? (ba - bb) : (bb - ba));
    }
    return sum;
}

inline uint16_t hfma_f16_bits(uint16_t a_bits, uint16_t b_bits, uint16_t c_bits) noexcept {
    const double a = static_cast<double>(f16_bits_to_f32(a_bits));
    const double b = static_cast<double>(f16_bits_to_f32(b_bits));
    const double c = static_cast<double>(f16_bits_to_f32(c_bits));
    return f32_to_f16_bits(static_cast<float>(std::fma(a, b, c)));
}

// Bit-exact mirror of nemochonk_v7_rdna3_kernels.cu::decode_mul1_f32
inline float decode_mul1_f32(uint32_t state16) noexcept {
    const uint32_t x = (state16 & 0xFFFFu) * kExl3Mul1Const;
    const uint32_t sum = sad_u8(x, 0u, kExl3Mul1Acc);
    const uint16_t out_h = hfma_f16_bits(
        static_cast<uint16_t>(sum), kExl3Mul1KInvF16Bits, kExl3Mul1KBiasF16Bits);
    return f16_bits_to_f32(out_h);
}

// Cached 65,536-entry EXL3 mul1 codebook lookup table (thread-safe C++20 static init)
inline const std::array<float, 65536>& mul1_table() noexcept {
    static const std::array<float, 65536> kTable = []() {
        std::array<float, 65536> tbl{};
        for (uint32_t s = 0u; s < 65536u; ++s) {
            tbl[s] = decode_mul1_f32(s);
        }
        return tbl;
    }();
    return kTable;
}

// Exact Wave32 ds_swizzle butterfly sum reduction mirror
inline float wave32_sum_reduce(const std::array<float, 32>& vals) noexcept {
    std::array<float, 32> a = vals;
    for (uint32_t bit = 1u; bit < 32u; bit <<= 1u) {
        std::array<float, 32> next{};
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            next[lane] = a[lane] + a[lane ^ bit];
        }
        a = next;
    }
    return a[0];
}

// ----------------------------------------------------------------------------
// Header & Exact Byte Footprint Accounting
// ----------------------------------------------------------------------------
struct Tiered654Footprint {
    uint32_t vocab_size = 0u;
    uint32_t hidden_dim = 0u;
    uint32_t rows_per_wg = 0u;
    uint32_t total_wgs = 0u;
    uint32_t g6_end_wg = 0u;
    uint32_t g5_end_wg = 0u;

    uint32_t tier6_rows = 0u;
    uint32_t tier5_rows = 0u;
    uint32_t tier4_rows = 0u;

    uint64_t w6_bytes = 0u;
    uint64_t w5_bytes = 0u;
    uint64_t w4_bytes = 0u;
    uint64_t weights_bytes = 0u;
    uint64_t inv_perm_bytes = 0u;
    uint64_t row_sc_bytes = 0u;
    uint64_t total_with_perm_bytes = 0u;
    uint64_t total_with_perm_and_sc_bytes = 0u;

    uint64_t uniform_6bpw_bytes = 0u;
    uint64_t uniform_5bpw_bytes = 0u;
    uint64_t uniform_4bpw_bytes = 0u;
    uint64_t bf16_bytes = 0u;
    uint64_t q8_bytes = 0u;

    double average_bpw = 0.0;
    double gross_savings_vs_6bpw_mib = 0.0;
    double net_savings_vs_6bpw_mib = 0.0;          // weights + inv_perm vs 6.0 bpw weights
    double net_savings_vs_6bpw_incl_sc_mib = 0.0;  // weights + inv_perm + row_sc vs 6.0 bpw weights
    double net_savings_vs_6bpw_svh_mib = 0.0;      // replacing 6.0 bpw + F16 svh with tiered + inv_perm + F32 row_sc
    double net_savings_vs_bf16_mib = 0.0;
    double net_savings_vs_q8_mib = 0.0;
};

inline Tiered654Footprint compute_footprint(
    uint32_t vocab_size = kVocabSize,
    uint32_t hidden_dim = kHiddenDim,
    uint32_t g6_end_wg = kDefaultG6EndWg,
    uint32_t g5_end_wg = kDefaultG5EndWg,
    uint32_t rows_per_wg = kRowsPerWg,
    uint32_t tier0_bpw = kTier6Bpw) {
    if (vocab_size == 0u || hidden_dim == 0u || rows_per_wg == 0u) {
        throw std::invalid_argument("compute_footprint: dimensions must be non-zero");
    }
    if (tier0_bpw != kTier6Bpw && tier0_bpw != kTier8Bpw) {
        throw std::invalid_argument("compute_footprint: tier0_bpw must be 6 or 8");
    }
    if ((vocab_size % rows_per_wg) != 0u || (hidden_dim % kWeightsPerRing) != 0u) {
        throw std::invalid_argument(
            "compute_footprint: vocab_size % rows_per_wg and hidden_dim % 256 must be 0");
    }
    const uint32_t total_wgs = vocab_size / rows_per_wg;
    if (g6_end_wg > g5_end_wg || g5_end_wg > total_wgs) {
        throw std::invalid_argument("compute_footprint: invalid WG boundaries");
    }

    const uint64_t rings_per_row = static_cast<uint64_t>(hidden_dim / kWeightsPerRing);
    const uint64_t r6 = static_cast<uint64_t>(g6_end_wg) * rows_per_wg;
    const uint64_t r5 = static_cast<uint64_t>(g5_end_wg - g6_end_wg) * rows_per_wg;
    const uint64_t r4 = static_cast<uint64_t>(total_wgs - g5_end_wg) * rows_per_wg;

    Tiered654Footprint fp{};
    fp.vocab_size = vocab_size;
    fp.hidden_dim = hidden_dim;
    fp.rows_per_wg = rows_per_wg;
    fp.total_wgs = total_wgs;
    fp.g6_end_wg = g6_end_wg;
    fp.g5_end_wg = g5_end_wg;

    fp.tier6_rows = static_cast<uint32_t>(r6);
    fp.tier5_rows = static_cast<uint32_t>(r5);
    fp.tier4_rows = static_cast<uint32_t>(r4);

    fp.w6_bytes = r6 * rings_per_row * words_per_ring(tier0_bpw) * sizeof(uint32_t);
    fp.w5_bytes = r5 * rings_per_row * kTier5WordsPerRing * sizeof(uint32_t);
    fp.w4_bytes = r4 * rings_per_row * kTier4WordsPerRing * sizeof(uint32_t);
    fp.weights_bytes = fp.w6_bytes + fp.w5_bytes + fp.w4_bytes;

    const bool needs_perm = (g6_end_wg != total_wgs);
    fp.inv_perm_bytes = static_cast<uint64_t>(vocab_size) * sizeof(uint32_t);
    fp.row_sc_bytes = static_cast<uint64_t>(vocab_size) * sizeof(float);
    const uint64_t active_perm_bytes = needs_perm ? fp.inv_perm_bytes : 0u;
    fp.total_with_perm_bytes = fp.weights_bytes + active_perm_bytes;
    fp.total_with_perm_and_sc_bytes = fp.weights_bytes + active_perm_bytes + fp.row_sc_bytes;

    const uint64_t total_weights = static_cast<uint64_t>(vocab_size) * hidden_dim;
    fp.uniform_6bpw_bytes = (total_weights * 6u) / 8u;
    fp.uniform_5bpw_bytes = (total_weights * 5u) / 8u;
    fp.uniform_4bpw_bytes = (total_weights * 4u) / 8u;
    fp.bf16_bytes = total_weights * 2u;
    fp.q8_bytes = total_weights;

    const uint64_t baseline_svh_f16_bytes = static_cast<uint64_t>(vocab_size) * sizeof(uint16_t);
    constexpr double kMiB = 1024.0 * 1024.0;

    fp.average_bpw =
        (static_cast<double>(g6_end_wg) * static_cast<double>(tier0_bpw) +
         static_cast<double>(g5_end_wg - g6_end_wg) * 5.0 +
         static_cast<double>(total_wgs - g5_end_wg) * 4.0) /
        static_cast<double>(total_wgs);

    fp.gross_savings_vs_6bpw_mib =
        static_cast<double>(static_cast<int64_t>(fp.uniform_6bpw_bytes) -
                            static_cast<int64_t>(fp.weights_bytes)) / kMiB;
    fp.net_savings_vs_6bpw_mib =
        static_cast<double>(static_cast<int64_t>(fp.uniform_6bpw_bytes) -
                            static_cast<int64_t>(fp.total_with_perm_bytes)) / kMiB;
    fp.net_savings_vs_6bpw_incl_sc_mib =
        static_cast<double>(static_cast<int64_t>(fp.uniform_6bpw_bytes) -
                            static_cast<int64_t>(fp.total_with_perm_and_sc_bytes)) / kMiB;
    fp.net_savings_vs_6bpw_svh_mib =
        static_cast<double>(static_cast<int64_t>(fp.uniform_6bpw_bytes + baseline_svh_f16_bytes) -
                            static_cast<int64_t>(fp.total_with_perm_and_sc_bytes)) / kMiB;
    fp.net_savings_vs_bf16_mib =
        static_cast<double>(static_cast<int64_t>(fp.bf16_bytes) -
                            static_cast<int64_t>(fp.total_with_perm_and_sc_bytes)) / kMiB;
    fp.net_savings_vs_q8_mib =
        static_cast<double>(static_cast<int64_t>(fp.q8_bytes) -
                            static_cast<int64_t>(fp.total_with_perm_and_sc_bytes)) / kMiB;
    return fp;
}

struct Tiered654Header {
    uint32_t magic = kFormatMagic;
    uint32_t version = kFormatVersion;
    uint32_t vocab_size = kVocabSize;
    uint32_t hidden_dim = kHiddenDim;
    uint32_t rows_per_wg = kRowsPerWg;
    uint32_t weights_per_ring = kWeightsPerRing;
    uint32_t rings_per_row = kRingsPerRow;
    uint32_t g6_end_wg = kDefaultG6EndWg;
    uint32_t g5_end_wg = kDefaultG5EndWg;
    uint32_t pin_special_count = kDefaultPinSpecialCount;
    uint32_t mul1_const = kExl3Mul1Const;
    uint32_t flags = 0u;  // bit 0: has_perm, bit 1: tier6_m36_fixed, bit 2: tier0_bits_8, bit 3: tier8_int8_sym

    uint64_t w6_bytes = 0u;
    uint64_t w5_bytes = 0u;
    uint64_t w4_bytes = 0u;
    uint64_t row_sc_bytes = 0u;
    uint64_t inv_perm_bytes = 0u;

    constexpr bool is_tier0_8bit() const noexcept { return (flags & kFlagTier0Bits8) != 0u; }
    constexpr bool is_tier8_int8_sym() const noexcept { return (flags & kFlagTier8Int8Sym) != 0u; }
    constexpr uint32_t tier0_bits() const noexcept { return is_tier0_8bit() ? kTier8Bpw : kTier6Bpw; }
    constexpr uint32_t tier0_bpw() const noexcept { return tier0_bits(); }

    bool is_valid() const noexcept {
        const bool is_8 = (magic == kFormatMagic854);
        const bool is_6 = (magic == kFormatMagic);
        if ((!is_6 && !is_8) || version != kFormatVersion) return false;
        if (is_8 != is_tier0_8bit()) return false;
        if (is_tier8_int8_sym() && !is_tier0_8bit()) return false;
        if (vocab_size == 0u || hidden_dim == 0u || rows_per_wg == 0u) return false;
        if (weights_per_ring != kWeightsPerRing) return false;
        if ((vocab_size % rows_per_wg) != 0u || (hidden_dim % kWeightsPerRing) != 0u) return false;
        if (rings_per_row != hidden_dim / kWeightsPerRing) return false;
        const uint32_t total_wgs = vocab_size / rows_per_wg;
        if (g6_end_wg > g5_end_wg || g5_end_wg > total_wgs) return false;
        if (pin_special_count > g6_end_wg * rows_per_wg) return false;
        if (mul1_const != kExl3Mul1Const) return false;
        const uint64_t r6 = static_cast<uint64_t>(g6_end_wg) * rows_per_wg;
        const uint64_t r5 = static_cast<uint64_t>(g5_end_wg - g6_end_wg) * rows_per_wg;
        const uint64_t r4 = static_cast<uint64_t>(total_wgs - g5_end_wg) * rows_per_wg;
        if (w6_bytes != r6 * rings_per_row * words_per_ring(tier0_bits()) * sizeof(uint32_t)) return false;
        if (w5_bytes != r5 * rings_per_row * kTier5WordsPerRing * sizeof(uint32_t)) return false;
        if (w4_bytes != r4 * rings_per_row * kTier4WordsPerRing * sizeof(uint32_t)) return false;
        if (row_sc_bytes != static_cast<uint64_t>(vocab_size) * sizeof(float)) return false;
        if (inv_perm_bytes != static_cast<uint64_t>(vocab_size) * sizeof(uint32_t)) return false;
        return true;
    }

    static Tiered654Header from_geometry(
        uint32_t vocab_size = kVocabSize,
        uint32_t hidden_dim = kHiddenDim,
        uint32_t g6_end_wg = kDefaultG6EndWg,
        uint32_t g5_end_wg = kDefaultG5EndWg,
        uint32_t pin_special_count = kDefaultPinSpecialCount,
        uint32_t rows_per_wg = kRowsPerWg,
        uint32_t tier0_bpw = kTier6Bpw,
        bool tier8_int8_sym = false) {
        if (tier8_int8_sym && tier0_bpw != kTier8Bpw) {
            throw std::invalid_argument("Tiered654Header: tier8_int8_sym requires tier0_bpw == 8");
        }
        const auto fp = compute_footprint(vocab_size, hidden_dim, g6_end_wg, g5_end_wg, rows_per_wg, tier0_bpw);
        if (pin_special_count > fp.tier6_rows) {
            throw std::invalid_argument("Tiered654Header: pin_special_count exceeds Tier-0 rows");
        }
        Tiered654Header h{};
        h.magic = (tier0_bpw == kTier8Bpw) ? kFormatMagic854 : kFormatMagic;
        h.vocab_size = vocab_size;
        h.hidden_dim = hidden_dim;
        h.rows_per_wg = rows_per_wg;
        h.weights_per_ring = kWeightsPerRing;
        h.rings_per_row = hidden_dim / kWeightsPerRing;
        h.g6_end_wg = g6_end_wg;
        h.g5_end_wg = g5_end_wg;
        h.pin_special_count = pin_special_count;
        h.mul1_const = kExl3Mul1Const;
        h.flags = kFlagHasPerm | kFlagTier6M36Fixed |
                  ((tier0_bpw == kTier8Bpw) ? kFlagTier0Bits8 : 0u) |
                  (tier8_int8_sym ? kFlagTier8Int8Sym : 0u);
        h.w6_bytes = fp.w6_bytes;
        h.w5_bytes = fp.w5_bytes;
        h.w4_bytes = fp.w4_bytes;
        h.row_sc_bytes = fp.row_sc_bytes;
        h.inv_perm_bytes = fp.inv_perm_bytes;
        return h;
    }
};

// ----------------------------------------------------------------------------
// Tier Partitioner & Bijective Vocab Permutation
// ----------------------------------------------------------------------------
struct VocabTierPermutation {
    std::vector<uint32_t> perm;      // [V] original_vocab_id -> sorted_row
    std::vector<uint32_t> inv_perm;  // [V] sorted_row -> original_vocab_id
    uint32_t vocab_size = 0u;
    uint32_t rows_per_wg = kRowsPerWg;
    uint32_t g6_end_wg = kDefaultG6EndWg;
    uint32_t g5_end_wg = kDefaultG5EndWg;
    uint32_t pin_special_count = kDefaultPinSpecialCount;

    uint32_t tier6_rows() const noexcept { return g6_end_wg * rows_per_wg; }
    uint32_t tier5_rows() const noexcept { return (g5_end_wg - g6_end_wg) * rows_per_wg; }
    uint32_t tier4_rows() const noexcept { return vocab_size - g5_end_wg * rows_per_wg; }
};

inline bool verify_bijection(const std::vector<uint32_t>& perm,
                             const std::vector<uint32_t>& inv_perm,
                             uint32_t vocab_size) noexcept {
    if (perm.size() != vocab_size || inv_perm.size() != vocab_size) {
        return false;
    }
    std::vector<uint8_t> seen_row(vocab_size, 0u);
    std::vector<uint8_t> seen_tok(vocab_size, 0u);
    for (uint32_t i = 0u; i < vocab_size; ++i) {
        const uint32_t r = perm[i];
        const uint32_t t = inv_perm[i];
        if (r >= vocab_size || t >= vocab_size) return false;
        if (seen_row[r] != 0u || seen_tok[t] != 0u) return false;
        if (inv_perm[r] != i || perm[t] != i) return false;
        seen_row[r] = 1u;
        seen_tok[t] = 1u;
    }
    return true;
}

inline bool verify_special_pinned_in_tier6(const std::vector<uint32_t>& perm,
                                           uint32_t pin_special_count,
                                           uint32_t g6_end_wg,
                                           uint32_t rows_per_wg = kRowsPerWg) noexcept {
    const uint64_t tier6_limit = static_cast<uint64_t>(g6_end_wg) * rows_per_wg;
    if (pin_special_count > perm.size() || pin_special_count > tier6_limit) {
        return false;
    }
    for (uint32_t t = 0u; t < pin_special_count; ++t) {
        if (perm[t] >= tier6_limit) {
            return false;
        }
    }
    return true;
}

// Builds exact bijective perm[V] and inv_perm[V]:
//   - Pins tokens [0, pin_special_count) at the front of Tier-6.
//   - Ranks remaining tokens [pin_special_count, V) by descending importance
//     (with deterministic ascending token-ID tie-breaking; NaNs treated as -inf)
//     across Tier-6 -> Tier-5 -> Tier-4.
inline VocabTierPermutation build_vocab_tier_permutation(
    const std::vector<float>& importance,
    uint32_t g6_end_wg = kDefaultG6EndWg,
    uint32_t g5_end_wg = kDefaultG5EndWg,
    uint32_t pin_special_count = kDefaultPinSpecialCount,
    uint32_t rows_per_wg = kRowsPerWg) {
    if (importance.empty() || rows_per_wg == 0u || (importance.size() % rows_per_wg) != 0u) {
        throw std::invalid_argument(
            "build_vocab_tier_permutation: importance size must be a positive multiple of rows_per_wg");
    }
    const uint32_t vocab_size = static_cast<uint32_t>(importance.size());
    const uint32_t total_wgs = vocab_size / rows_per_wg;
    if (g6_end_wg > g5_end_wg || g5_end_wg > total_wgs) {
        throw std::invalid_argument("build_vocab_tier_permutation: invalid WG boundaries");
    }
    const uint32_t tier6_rows = g6_end_wg * rows_per_wg;
    if (pin_special_count > tier6_rows) {
        throw std::invalid_argument(
            "build_vocab_tier_permutation: pin_special_count exceeds Tier-6 capacity");
    }

    VocabTierPermutation out{};
    out.vocab_size = vocab_size;
    out.rows_per_wg = rows_per_wg;
    out.g6_end_wg = g6_end_wg;
    out.g5_end_wg = g5_end_wg;
    out.pin_special_count = pin_special_count;
    out.perm.assign(vocab_size, 0u);
    out.inv_perm.assign(vocab_size, 0u);

    for (uint32_t t = 0u; t < pin_special_count; ++t) {
        out.perm[t] = t;
        out.inv_perm[t] = t;
    }

    std::vector<uint32_t> remaining;
    remaining.reserve(vocab_size - pin_special_count);
    for (uint32_t t = pin_special_count; t < vocab_size; ++t) {
        remaining.push_back(t);
    }

    auto safe_score = [&importance](uint32_t id) noexcept -> float {
        const float v = importance[id];
        return std::isnan(v) ? -std::numeric_limits<float>::infinity() : v;
    };

    std::sort(remaining.begin(), remaining.end(),
              [&safe_score](uint32_t a, uint32_t b) noexcept {
                  const float sa = safe_score(a);
                  const float sb = safe_score(b);
                  if (sa != sb) return sa > sb;
                  return a < b;
              });

    for (size_t i = 0; i < remaining.size(); ++i) {
        const uint32_t srow = pin_special_count + static_cast<uint32_t>(i);
        const uint32_t orig = remaining[i];
        out.perm[orig] = srow;
        out.inv_perm[srow] = orig;
    }

    if (!verify_bijection(out.perm, out.inv_perm, vocab_size) ||
        !verify_special_pinned_in_tier6(out.perm, pin_special_count, g6_end_wg, rows_per_wg)) {
        throw std::logic_error("build_vocab_tier_permutation: internal bijection/pinning failure");
    }
    return out;
}

// ----------------------------------------------------------------------------
// Bit-Exact Tail-Biting Ring Packers & Kernel-Order Unpackers (6 / 5 / 4 bpw)
// ----------------------------------------------------------------------------
// Packs low `bpw` bits of 256 ring entries into `(256 * bpw) / 32` uint32 words
// matching launch_lm_head_tiered_654_1dispatch bit-for-bit.
inline void pack_ring_words(const uint16_t codes_256[kWeightsPerRing],
                            uint32_t bpw,
                            uint32_t* dst_words) {
    const uint32_t words = words_per_ring(bpw);
    if (words == 0u || !dst_words) {
        throw std::invalid_argument("pack_ring_words: invalid bpw or null buffer");
    }
    std::fill(dst_words, dst_words + words, 0u);
    const uint32_t mask = (1u << bpw) - 1u;
    const uint32_t ring_bits = kWeightsPerRing * bpw;
    for (uint32_t i = 0u; i < kWeightsPerRing; ++i) {
        const uint32_t v = static_cast<uint32_t>(codes_256[i]) & mask;
        const uint32_t bit0 = i * bpw;
        for (uint32_t b = 0u; b < bpw; ++b) {
            if ((v >> b) & 1u) {
                const uint32_t pos = (bit0 + b) % ring_bits;
                dst_words[pos >> 5] |= (1u << (pos & 31u));
            }
        }
    }
}

// Naive ground-truth tail-biting ring reader for overlapping 16-bit trellis state i.
inline uint32_t read_ring_state16_naive(const uint32_t* ring, uint32_t bpw, uint32_t idx) noexcept {
    const uint32_t ring_bits = kWeightsPerRing * bpw;
    const uint32_t bit0 = (idx % kWeightsPerRing) * bpw;
    uint32_t state = 0u;
    for (uint32_t b = 0u; b < 16u; ++b) {
        const uint32_t pos = (bit0 + b) % ring_bits;
        const uint32_t bit = (ring[pos >> 5] >> (pos & 31u)) & 1u;
        state |= (bit << b);
    }
    return state;
}

// Exact bit-extraction mirror of lm_head_tiered_654_1dispatch_kernel for 1 lane (8 states).
// Includes the fixed Tier-6 `m36 = hi >> 4u` extraction (fixes K1s_int8.cl alignbit bug).
inline void unpack_lane8_kernel(const uint32_t* ring,
                                uint32_t bpw,
                                uint32_t lane,
                                uint32_t s[8]) noexcept {
    if (bpw == 8u) {
        uint32_t my_ring[kTier8WordsPerRing + 1u];
        std::copy(ring, ring + kTier8WordsPerRing, my_ring);
        my_ring[kTier8WordsPerRing] = ring[0];
        const uint32_t idx0 = lane << 1;
        const uint32_t u0 = my_ring[idx0];
        const uint32_t u1 = my_ring[idx0 + 1u];
        const uint32_t u2 = my_ring[idx0 + 2u];
        s[0] = u0 & 0xFFFFu;
        s[1] = ubfe(u0, 8u, 16u);
        s[2] = ubfe(u0, 16u, 16u);
        s[3] = alignbit(u1, u0, 24u) & 0xFFFFu;
        s[4] = u1 & 0xFFFFu;
        s[5] = ubfe(u1, 8u, 16u);
        s[6] = ubfe(u1, 16u, 16u);
        s[7] = alignbit(u2, u1, 24u) & 0xFFFFu;
    } else if (bpw == 6u) {
        uint32_t my_ring[kTier6WordsPerRing + 1u];
        std::copy(ring, ring + kTier6WordsPerRing, my_ring);
        my_ring[kTier6WordsPerRing] = ring[0];
        const uint32_t bit0 = lane * 48u;
        const uint32_t idx0 = bit0 >> 5;
        const uint32_t sh = bit0 & 31u;
        const uint32_t u0 = my_ring[idx0];
        const uint32_t u1 = my_ring[idx0 + 1u];
        const uint32_t u2 = my_ring[idx0 + 2u];
        const uint32_t lo = alignbit(u1, u0, sh);
        const uint32_t hi = alignbit(u2, u1, sh);
        const uint32_t m18 = alignbit(hi, lo, 18u);
        // Fixed Tier-6 extraction: bits [36..51] of (hi:lo) are hi >> 4u.
        const uint32_t m36 = hi >> 4u;
        s[0] = lo & 0xFFFFu;
        s[1] = ubfe(lo, 6u, 16u);
        s[2] = ubfe(lo, 12u, 16u);
        s[3] = m18 & 0xFFFFu;
        s[4] = ubfe(m18, 6u, 16u);
        s[5] = ubfe(m18, 12u, 16u);
        s[6] = m36 & 0xFFFFu;
        s[7] = ubfe(hi, 10u, 16u);
    } else if (bpw == 5u) {
        uint32_t my_ring[kTier5WordsPerRing + 1u];
        std::copy(ring, ring + kTier5WordsPerRing, my_ring);
        my_ring[kTier5WordsPerRing] = ring[0];
        const uint32_t bit0 = lane * 40u;
        const uint32_t idx0 = bit0 >> 5;
        const uint32_t sh = bit0 & 31u;
        const uint32_t u0 = my_ring[idx0];
        const uint32_t u1 = my_ring[idx0 + 1u];
        const uint32_t u2 = my_ring[idx0 + 2u];
        const uint32_t lo = alignbit(u1, u0, sh);
        const uint32_t hi = alignbit(u2, u1, sh);
        const uint32_t m20 = alignbit(hi, lo, 20u);
        s[0] = lo & 0xFFFFu;
        s[1] = ubfe(lo, 5u, 16u);
        s[2] = ubfe(lo, 10u, 16u);
        s[3] = ubfe(lo, 15u, 16u);
        s[4] = m20 & 0xFFFFu;
        s[5] = ubfe(m20, 5u, 16u);
        s[6] = ubfe(m20, 10u, 16u);
        s[7] = ubfe(m20, 15u, 16u);
    } else {
        uint32_t my_ring[kTier4WordsPerRing + 1u];
        std::copy(ring, ring + kTier4WordsPerRing, my_ring);
        my_ring[kTier4WordsPerRing] = ring[0];
        const uint32_t u0 = my_ring[lane];
        const uint32_t u1 = my_ring[lane + 1u];
        const uint32_t m16 = alignbit(u1, u0, 16u);
        s[0] = u0 & 0xFFFFu;
        s[1] = ubfe(u0, 4u, 16u);
        s[2] = ubfe(u0, 8u, 16u);
        s[3] = ubfe(u0, 12u, 16u);
        s[4] = m16 & 0xFFFFu;
        s[5] = ubfe(m16, 4u, 16u);
        s[6] = ubfe(m16, 8u, 16u);
        s[7] = ubfe(m16, 12u, 16u);
    }
}

inline void unpack_ring_words(const uint32_t* ring,
                              uint32_t bpw,
                              uint16_t out_states_256[kWeightsPerRing]) {
    if (words_per_ring(bpw) == 0u || !ring) {
        throw std::invalid_argument("unpack_ring_words: invalid bpw or null buffer");
    }
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        uint32_t s[8];
        unpack_lane8_kernel(ring, bpw, lane, s);
        for (uint32_t k = 0u; k < 8u; ++k) {
            out_states_256[lane * 8u + k] = static_cast<uint16_t>(s[k] & 0xFFFFu);
        }
    }
}

// Row-level bit-exact packers & unpackers (default rings_per_row = 12 for D=3,072)
inline void pack_tier8_row(const uint16_t* codes,
                           uint32_t* dst_words,
                           uint32_t rings_per_row = kRingsPerRow) {
    for (uint32_t r = 0u; r < rings_per_row; ++r) {
        pack_ring_words(codes + r * kWeightsPerRing, kTier8Bpw,
                        dst_words + r * kTier8WordsPerRing);
    }
}

inline void pack_tier6_row(const uint16_t* codes,
                           uint32_t* dst_words,
                           uint32_t rings_per_row = kRingsPerRow) {
    for (uint32_t r = 0u; r < rings_per_row; ++r) {
        pack_ring_words(codes + r * kWeightsPerRing, kTier6Bpw,
                        dst_words + r * kTier6WordsPerRing);
    }
}

inline void pack_tier5_row(const uint16_t* codes,
                           uint32_t* dst_words,
                           uint32_t rings_per_row = kRingsPerRow) {
    for (uint32_t r = 0u; r < rings_per_row; ++r) {
        pack_ring_words(codes + r * kWeightsPerRing, kTier5Bpw,
                        dst_words + r * kTier5WordsPerRing);
    }
}

inline void pack_tier4_row(const uint16_t* codes,
                           uint32_t* dst_words,
                           uint32_t rings_per_row = kRingsPerRow) {
    for (uint32_t r = 0u; r < rings_per_row; ++r) {
        pack_ring_words(codes + r * kWeightsPerRing, kTier4Bpw,
                        dst_words + r * kTier4WordsPerRing);
    }
}

inline void unpack_tier8_row(const uint32_t* src_words,
                             uint16_t* out_states,
                             uint32_t rings_per_row = kRingsPerRow) {
    for (uint32_t r = 0u; r < rings_per_row; ++r) {
        unpack_ring_words(src_words + r * kTier8WordsPerRing, kTier8Bpw,
                          out_states + r * kWeightsPerRing);
    }
}

inline void unpack_tier6_row(const uint32_t* src_words,
                             uint16_t* out_states,
                             uint32_t rings_per_row = kRingsPerRow) {
    for (uint32_t r = 0u; r < rings_per_row; ++r) {
        unpack_ring_words(src_words + r * kTier6WordsPerRing, kTier6Bpw,
                          out_states + r * kWeightsPerRing);
    }
}

inline void unpack_tier5_row(const uint32_t* src_words,
                             uint16_t* out_states,
                             uint32_t rings_per_row = kRingsPerRow) {
    for (uint32_t r = 0u; r < rings_per_row; ++r) {
        unpack_ring_words(src_words + r * kTier5WordsPerRing, kTier5Bpw,
                          out_states + r * kWeightsPerRing);
    }
}

inline void unpack_tier4_row(const uint32_t* src_words,
                             uint16_t* out_states,
                             uint32_t rings_per_row = kRingsPerRow) {
    for (uint32_t r = 0u; r < rings_per_row; ++r) {
        unpack_ring_words(src_words + r * kTier4WordsPerRing, kTier4Bpw,
                          out_states + r * kWeightsPerRing);
    }
}

// ----------------------------------------------------------------------------
// Symmetric Integer Code Quantizer (exact bpw-bit unsigned two's-complement codes)
// ----------------------------------------------------------------------------
inline float quantize_symmetric_codes_row(const float* weights,
                                          uint32_t dim,
                                          uint32_t bpw,
                                          uint16_t* out_codes) {
    if (!weights || !out_codes || dim == 0u || (bpw != 4u && bpw != 5u && bpw != 6u)) {
        throw std::invalid_argument("quantize_symmetric_codes_row: invalid arguments");
    }
    const int32_t qmax = (1 << (bpw - 1u)) - 1;  // 31 (6b), 15 (5b), 7 (4b)
    const uint32_t mask = (1u << bpw) - 1u;
    float amax = 0.0f;
    for (uint32_t i = 0u; i < dim; ++i) {
        amax = std::max(amax, std::fabs(weights[i]));
    }
    const float scale = (amax > 0.0f) ? (amax / static_cast<float>(qmax)) : 0.0f;
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    for (uint32_t i = 0u; i < dim; ++i) {
        int32_t q = static_cast<int32_t>(std::lrint(weights[i] * inv_scale));
        q = std::clamp(q, -qmax, qmax);
        out_codes[i] = static_cast<uint16_t>(static_cast<uint32_t>(q) & mask);
    }
    return scale;
}

inline void dequantize_symmetric_codes_row(const uint16_t* packed_codes,
                                           uint32_t dim,
                                           uint32_t bpw,
                                           float scale,
                                           float* out_weights) {
    if (!packed_codes || !out_weights || dim == 0u || (bpw != 4u && bpw != 5u && bpw != 6u)) {
        throw std::invalid_argument("dequantize_symmetric_codes_row: invalid arguments");
    }
    const uint32_t mask = (1u << bpw) - 1u;
    const uint32_t sign_bit = 1u << (bpw - 1u);
    for (uint32_t i = 0u; i < dim; ++i) {
        const uint32_t u = static_cast<uint32_t>(packed_codes[i]) & mask;
        const int32_t q = (u & sign_bit) ? static_cast<int32_t>(u | ~mask) : static_cast<int32_t>(u);
        out_weights[i] = static_cast<float>(q) * scale;
    }
}

// ----------------------------------------------------------------------------
// EXL3 mul1 Tail-Biting Ring Trellis Quantizer (Kernel-Native 6 / 5 / 4 bpw)
// ----------------------------------------------------------------------------
// Encodes a 256-weight ring into `(256 * bpw) / 32` words whose overlapping
// 16-bit states decode directly through `decode_mul1_f32` in
// launch_lm_head_tiered_654_1dispatch with 0-ULP decode parity.
inline void quantize_ring_mul1_beam(const float* target_norm_256,
                                    uint32_t bpw,
                                    uint32_t* dst_words,
                                    uint32_t beam_width = 16u) {
    const uint32_t words = words_per_ring(bpw);
    if (words == 0u || !target_norm_256 || !dst_words) {
        throw std::invalid_argument("quantize_ring_mul1_beam: invalid arguments");
    }
    const uint32_t n_branch = 1u << bpw;
    const uint32_t shift_keep = 16u - bpw;
    const uint32_t bw = std::max(1u, std::min(beam_width, 256u));
    const auto& tbl = mul1_table();

    const uint32_t ring_bits = kWeightsPerRing * bpw;

    struct Node {
        uint16_t state;
        float cost;
        uint32_t parent;
        uint8_t sym;
    };

    // Select a strong starting 16-bit state for index 0
    uint16_t seed_state = 0u;
    {
        float best_err = std::numeric_limits<float>::infinity();
        const float t0 = target_norm_256[0];
        for (uint32_t s = 0u; s < 65536u; ++s) {
            const float d = tbl[s] - t0;
            const float e = d * d;
            if (e < best_err) {
                best_err = e;
                seed_state = static_cast<uint16_t>(s);
            }
        }
    }

    // Single-pass exact tail-biting ring beam search:
    // Any newly introduced symbol bit that wraps past `ring_bits` is strictly
    // constrained to match `seed_state[pos - ring_bits]`, guaranteeing that
    // state[0] (and every subsequent overlapping state) decodes with zero
    // wrap-around corruption.
    std::vector<Node> cur;
    std::vector<Node> nxt;
    cur.reserve(bw);
    nxt.reserve(bw * n_branch);
    std::vector<std::vector<std::pair<uint32_t, uint8_t>>> backptr(kWeightsPerRing);

    {
        const float d0 = tbl[seed_state] - target_norm_256[0];
        cur.push_back(Node{seed_state, d0 * d0, 0u, 0u});
    }

    std::vector<uint8_t> valid_syms;
    valid_syms.reserve(n_branch);

    for (uint32_t i = 1u; i < kWeightsPerRing; ++i) {
        const uint32_t start = (i - 1u) * bpw + 16u;
        uint32_t fix_mask = 0u;
        uint32_t fix_val = 0u;
        for (uint32_t b = 0u; b < bpw; ++b) {
            const uint32_t pos = start + b;
            if (pos >= ring_bits) {
                fix_mask |= (1u << b);
                if ((seed_state >> (pos - ring_bits)) & 1u) {
                    fix_val |= (1u << b);
                }
            }
        }
        valid_syms.clear();
        for (uint32_t s = 0u; s < n_branch; ++s) {
            if ((s & fix_mask) == fix_val) {
                valid_syms.push_back(static_cast<uint8_t>(s));
            }
        }

        nxt.clear();
        const float target = target_norm_256[i];
        for (uint32_t p = 0u; p < static_cast<uint32_t>(cur.size()); ++p) {
            const uint32_t base = static_cast<uint32_t>(cur[p].state) >> bpw;
            const float pcost = cur[p].cost;
            for (uint8_t sym : valid_syms) {
                const uint16_t ns = static_cast<uint16_t>(base | (static_cast<uint32_t>(sym) << shift_keep));
                const float d = tbl[ns] - target;
                nxt.push_back(Node{ns, pcost + d * d, p, sym});
            }
        }
        if (nxt.size() > bw) {
            std::partial_sort(nxt.begin(), nxt.begin() + static_cast<ptrdiff_t>(bw), nxt.end(),
                              [](const Node& a, const Node& b) noexcept {
                                  return a.cost < b.cost;
                              });
            nxt.resize(bw);
        }
        backptr[i].reserve(nxt.size());
        for (const auto& nd : nxt) {
            backptr[i].push_back({nd.parent, nd.sym});
        }
        cur.swap(nxt);
    }

    // Backtrack best beam path
    uint32_t best_idx = 0u;
    for (uint32_t p = 1u; p < static_cast<uint32_t>(cur.size()); ++p) {
        if (cur[p].cost < cur[best_idx].cost) best_idx = p;
    }
    std::array<uint16_t, kWeightsPerRing> best_syms{};
    uint32_t idx = best_idx;
    for (int i = static_cast<int>(kWeightsPerRing) - 1; i >= 1; --i) {
        best_syms[static_cast<size_t>(i)] = static_cast<uint16_t>(backptr[static_cast<size_t>(i)][idx].second);
        idx = backptr[static_cast<size_t>(i)][idx].first;
    }

    // Pack exact tail-biting bit ring into uint32 words
    std::vector<uint8_t> bit_ring(ring_bits, 0u);
    for (uint32_t b = 0u; b < 16u; ++b) {
        bit_ring[b] = static_cast<uint8_t>((seed_state >> b) & 1u);
    }
    for (uint32_t i = 1u; i < kWeightsPerRing; ++i) {
        const uint32_t start = (i - 1u) * bpw + 16u;
        const uint32_t sym = best_syms[i];
        for (uint32_t b = 0u; b < bpw; ++b) {
            const uint32_t pos = start + b;
            if (pos < ring_bits) {
                bit_ring[pos] = static_cast<uint8_t>((sym >> b) & 1u);
            }
        }
    }
    std::fill(dst_words, dst_words + words, 0u);
    for (uint32_t pos = 0u; pos < ring_bits; ++pos) {
        if (bit_ring[pos]) {
            dst_words[pos >> 5] |= (1u << (pos & 31u));
        }
    }
}

// Quantizes a full D-element row into EXL3 mul1 tail-biting ring words + optimal
// LS-refined row scale (returns row_scale).
inline float quantize_tier_row_mul1(const float* weights,
                                    uint32_t dim,
                                    uint32_t bpw,
                                    uint32_t* dst_words,
                                    uint32_t beam_width = 16u) {
    const uint32_t wpr = words_per_ring(bpw);
    if (!weights || !dst_words || wpr == 0u || dim == 0u || (dim % kWeightsPerRing) != 0u) {
        throw std::invalid_argument("quantize_tier_row_mul1: invalid arguments");
    }
    const uint32_t rings = dim / kWeightsPerRing;

    // Initial scale: match std of mul1 codebook (~1.0) so weights stay well inside [-3.38, +3.38].
    double sum_sq = 0.0;
    for (uint32_t i = 0u; i < dim; ++i) {
        const double v = static_cast<double>(weights[i]);
        sum_sq += v * v;
    }
    const double rms = std::sqrt(sum_sq / static_cast<double>(dim));
    if (rms == 0.0) {
        std::fill(dst_words, dst_words + static_cast<size_t>(rings) * wpr, 0u);
        return 0.0f;
    }
    float row_scale = static_cast<float>(rms);

    std::vector<float> norm_buf(kWeightsPerRing);
    for (uint32_t r = 0u; r < rings; ++r) {
        const float inv_s = 1.0f / row_scale;
        for (uint32_t i = 0u; i < kWeightsPerRing; ++i) {
            norm_buf[i] = weights[static_cast<size_t>(r) * kWeightsPerRing + i] * inv_s;
        }
        quantize_ring_mul1_beam(norm_buf.data(), bpw,
                                dst_words + static_cast<size_t>(r) * wpr,
                                beam_width);
    }

    // Analytical least-squares refinement of row_scale against exact unpacked mul1 values.
    const auto& tbl = mul1_table();
    double dot_wd = 0.0;
    double dot_dd = 0.0;
    uint16_t states[kWeightsPerRing];
    for (uint32_t r = 0u; r < rings; ++r) {
        unpack_ring_words(dst_words + static_cast<size_t>(r) * wpr, bpw, states);
        for (uint32_t i = 0u; i < kWeightsPerRing; ++i) {
            const double w = static_cast<double>(weights[static_cast<size_t>(r) * kWeightsPerRing + i]);
            const double d = static_cast<double>(tbl[states[i]]);
            dot_wd += w * d;
            dot_dd += d * d;
        }
    }
    if (dot_dd > 1e-18) {
        row_scale = static_cast<float>(dot_wd / dot_dd);
    }
    return row_scale;
}

inline float pack_tier8_row_f32(const float* weights,
                                uint32_t* dst_words,
                                uint32_t rings_per_row = kRingsPerRow,
                                uint32_t beam_width = 16u) {
    return quantize_tier_row_mul1(weights, rings_per_row * kWeightsPerRing,
                                  kTier8Bpw, dst_words, beam_width);
}

inline float pack_tier6_row_f32(const float* weights,
                                uint32_t* dst_words,
                                uint32_t rings_per_row = kRingsPerRow,
                                uint32_t beam_width = 16u) {
    return quantize_tier_row_mul1(weights, rings_per_row * kWeightsPerRing,
                                  kTier6Bpw, dst_words, beam_width);
}

inline float pack_tier5_row_f32(const float* weights,
                                uint32_t* dst_words,
                                uint32_t rings_per_row = kRingsPerRow,
                                uint32_t beam_width = 16u) {
    return quantize_tier_row_mul1(weights, rings_per_row * kWeightsPerRing,
                                  kTier5Bpw, dst_words, beam_width);
}

inline float pack_tier4_row_f32(const float* weights,
                                uint32_t* dst_words,
                                uint32_t rings_per_row = kRingsPerRow,
                                uint32_t beam_width = 16u) {
    return quantize_tier_row_mul1(weights, rings_per_row * kWeightsPerRing,
                                  kTier4Bpw, dst_words, beam_width);
}

// ----------------------------------------------------------------------------
// Bit-Exact Kernel-Order Dequant + Dot Product (Mirrors HIP Kernel & FP64 Ref)
// ----------------------------------------------------------------------------
inline float dequant_dot_row(const uint32_t* packed_words,
                             float row_scale,
                             const uint16_t* h_in_f16,
                             Tier tier,
                             uint32_t rings_per_row = kRingsPerRow) noexcept {
    const uint32_t bpw = static_cast<uint32_t>(tier);
    const uint32_t wpr = words_per_ring(bpw);
    std::array<float, 32> lane_acc{};

    for (uint32_t r = 0u; r < rings_per_row; ++r) {
        const uint32_t* rp = packed_words + static_cast<size_t>(r) * wpr;
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            uint32_t s[8];
            unpack_lane8_kernel(rp, bpw, lane, s);
            const uint16_t* hr = h_in_f16 + static_cast<size_t>(r) * kWeightsPerRing + lane * 8u;
            float acc = lane_acc[lane];
            for (int k = 0; k < 8; ++k) {
                acc = std::fma(decode_mul1_f32(s[k]), f16_bits_to_f32(hr[k]), acc);
            }
            lane_acc[lane] = acc;
        }
    }
    return wave32_sum_reduce(lane_acc) * row_scale;
}

inline double dequant_dot_row_fp64(const uint32_t* packed_words,
                                   float row_scale,
                                   const uint16_t* h_in_f16,
                                   Tier tier,
                                   uint32_t rings_per_row = kRingsPerRow) noexcept {
    const uint32_t bpw = static_cast<uint32_t>(tier);
    const uint32_t wpr = words_per_ring(bpw);
    double acc = 0.0;

    for (uint32_t r = 0u; r < rings_per_row; ++r) {
        const uint32_t* rp = packed_words + static_cast<size_t>(r) * wpr;
        for (uint32_t i = 0u; i < kWeightsPerRing; ++i) {
            const uint32_t st = read_ring_state16_naive(rp, bpw, i);
            const double w = static_cast<double>(decode_mul1_f32(st));
            const double h = static_cast<double>(
                f16_bits_to_f32(h_in_f16[static_cast<size_t>(r) * kWeightsPerRing + i]));
            acc += w * h;
        }
    }
    return acc * static_cast<double>(row_scale);
}

// ----------------------------------------------------------------------------
// Wave-89 T5: Per-Row Symmetric INT8 (int8_sym) for M854 Tier-0 (3,072 B/row)
//   Exact match to nemochonk-lab/scripts/build_lm_head_tiered_854_centered.py:
//     quantize_band_rows_int8_sym / dequantize_band_rows_int8_sym
//   Zero ring_lds, zero wave barrier, zero decode_mul1_f32!
// ----------------------------------------------------------------------------
inline void i8x4_to_h2_pair_bits(uint32_t pk, uint32_t& h01, uint32_t& h23) noexcept {
    // Exact host mirror of GPU v_perm_b32 + v_pk_add_f16 trick (0 rounding error
    // for all 256 signed int8 values [-128, 127]).
    const uint32_t u = pk ^ 0x80808080u;
    const uint32_t raw01 = ((u & 0xFFu) | 0x6400u) | ((((u >> 8) & 0xFFu) | 0x6400u) << 16);
    const uint32_t raw23 = (((u >> 16) & 0xFFu) | 0x6400u) | ((((u >> 24) & 0xFFu) | 0x6400u) << 16);
    const auto sub1152 = [](uint32_t raw_h2) noexcept -> uint32_t {
        const uint16_t lo = f32_to_f16_bits(f16_bits_to_f32(static_cast<uint16_t>(raw_h2 & 0xFFFFu)) - 1152.0f);
        const uint16_t hi = f32_to_f16_bits(f16_bits_to_f32(static_cast<uint16_t>(raw_h2 >> 16)) - 1152.0f);
        return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    };
    h01 = sub1152(raw01);
    h23 = sub1152(raw23);
}

inline float quantize_row_int8_sym(const float* weights,
                                   uint32_t dim,
                                   uint32_t* dst_words) {
    if (!weights || !dst_words || dim == 0u || (dim % 4u) != 0u) {
        throw std::invalid_argument("quantize_row_int8_sym: invalid arguments");
    }
    const uint32_t n_words = dim / 4u;
    float amax = 0.0f;
    for (uint32_t i = 0u; i < dim; ++i) {
        const float av = std::fabs(weights[i]);
        if (av > amax) amax = av;
    }
    if (amax == 0.0f) {
        std::fill(dst_words, dst_words + n_words, 0u);
        return 0.0f;
    }
    const double sc_init = static_cast<double>(amax) / 127.0;
    double dot_wq = 0.0;
    double dot_qq = 0.0;
    std::vector<int8_t> q(dim, 0);
    for (uint32_t i = 0u; i < dim; ++i) {
        const double wd = static_cast<double>(weights[i]);
        const double qd = std::clamp(std::nearbyint(wd / sc_init), -127.0, 127.0);
        const int8_t qi = static_cast<int8_t>(static_cast<int32_t>(qd));
        q[i] = qi;
        const double qf = static_cast<double>(qi);
        dot_wq += wd * qf;
        dot_qq += qf * qf;
    }
    for (uint32_t w = 0u; w < n_words; ++w) {
        const uint32_t b0 = static_cast<uint8_t>(q[w * 4u + 0u]);
        const uint32_t b1 = static_cast<uint8_t>(q[w * 4u + 1u]);
        const uint32_t b2 = static_cast<uint8_t>(q[w * 4u + 2u]);
        const uint32_t b3 = static_cast<uint8_t>(q[w * 4u + 3u]);
        dst_words[w] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    return (dot_qq > 0.0) ? static_cast<float>(dot_wq / dot_qq) : 0.0f;
}

inline void dequant_row_int8_sym(const uint32_t* packed_words,
                                 float row_scale,
                                 uint32_t dim,
                                 float* out_f32) noexcept {
    const uint32_t n_words = dim / 4u;
    for (uint32_t w = 0u; w < n_words; ++w) {
        const uint32_t pk = packed_words[w];
        for (uint32_t k = 0u; k < 4u; ++k) {
            const int8_t qi = static_cast<int8_t>((pk >> (k * 8u)) & 0xFFu);
            out_f32[w * 4u + k] = static_cast<float>(qi) * row_scale;
        }
    }
}

// Kernel-order dot product for M854 int8_sym Tier-0 matching 16B coalesced uint4 loads
// with FP16 h_in_f16 (exact q_i8 * h_f16 in FP32 accumulation + Wave32 butterfly).
inline float dequant_dot_row_int8_sym(const uint32_t* packed_words,
                                      float row_scale,
                                      const uint16_t* h_in_f16,
                                      uint32_t rings_per_row = kRingsPerRow) noexcept {
    const uint32_t dim = rings_per_row * kWeightsPerRing;
    std::array<float, 32> lane_acc{};
    for (uint32_t base = 0u; base < dim; base += 512u) {
        const uint32_t chunk_end = std::min(dim, base + 512u);
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            const uint32_t d0 = base + lane * 16u;
            if (d0 >= chunk_end) break;
            const uint32_t w0 = d0 >> 2;
            const uint32_t n_words = std::min(4u, (chunk_end - d0) >> 2);
            float acc = lane_acc[lane];
            for (uint32_t wi = 0u; wi < n_words; ++wi) {
                const uint32_t pk = packed_words[w0 + wi];
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const float wv = static_cast<float>(static_cast<int8_t>((pk >> (k * 8u)) & 0xFFu));
                    const float hv = f16_bits_to_f32(h_in_f16[d0 + wi * 4u + k]);
                    acc = std::fma(wv, hv, acc);
                }
            }
            lane_acc[lane] = acc;
        }
    }
    return wave32_sum_reduce(lane_acc) * row_scale;
}

// Exact FP32 dot product matching Python dequantize_band_rows_int8_sym @ h_f32 (<= 1e-5).
inline float dequant_dot_row_int8_sym_f32(const uint32_t* packed_words,
                                          float row_scale,
                                          const float* h_in_f32,
                                          uint32_t dim = kHiddenDim) noexcept {
    const uint32_t n_words = dim / 4u;
    double acc = 0.0;
    for (uint32_t w = 0u; w < n_words; ++w) {
        const uint32_t pk = packed_words[w];
        const uint32_t d0 = w * 4u;
        for (uint32_t k = 0u; k < 4u; ++k) {
            const double wv = static_cast<double>(static_cast<int8_t>((pk >> (k * 8u)) & 0xFFu)) *
                              static_cast<double>(row_scale);
            acc += wv * static_cast<double>(h_in_f32[d0 + k]);
        }
    }
    return static_cast<float>(acc);
}

// Convenience container matching LmHeadTiered654Params slab layout.
struct Tiered654Model {
    Tiered654Header header;
    std::vector<uint32_t> w6_buf;
    std::vector<uint32_t> w5_buf;
    std::vector<uint32_t> w4_buf;
    std::vector<float> row_sc;
    std::vector<uint32_t> perm;
    std::vector<uint32_t> inv_perm;
};

}  // namespace hf::nemochonk::lm_head_654
