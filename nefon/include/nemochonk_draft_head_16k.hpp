#pragma once

// ============================================================================
// W19-C07: Core v7 16K L3-Resident Draft-Head (Header-Only C++20)
// ============================================================================
// Production-hardened, standalone runtime/validator header importing Modell's
// Core v7 16K draft-head contract (scripts/build_16k_draft_head_core_v7.py,
// Opus Packet #15 Sec. 7.1 / C07 L3-resident draft head).
//
// Dependencies: C++20 stdlib + env_compat.hpp ONLY.
//   * hipcc-safe (compiles unchanged under g++ and hipcc; no CUDA/HIP calls).
//   * Zero JsonValue (strict minimal safetensors header parser built in).
//   * Zero heap allocations in all hot decode routines (mapping, matvec,
//     argmax, top-K, softmax, TV=0 scatter/verify/residual sampling).
//
// Env gate:
//   * NEFON_DRAFT_HEAD_16K (default 0 / OFF; MEGASLOT_DRAFT_HEAD_16K overrides
//     via hf::env::get). Pure opt-in: unset / empty / "0" / "false" / "no" /
//     "off" / garbage / over-long values all resolve to OFF (fail-closed).
//
// Exact production geometry (V=147,456, D_v=16,384, D=3,072, 128-row aligned):
//   * local_to_global[16,384]  (u32, safetensors key "new_to_full_id"):   64 KiB
//   * global_to_local[147,456] (i32, safetensors key "full_to_draft_id"): 576 KiB
//   * draft_head_bits[2,304]   (u64 bitset over full vocab):              18 KiB
//   * row_scale[16,384]        (f32, quantized formats only):             64 KiB
//   * Exact weight matrix [16,384 x 3,072] (50,331,648 elements):
//       - BF16 / FP16 (16 bpw): 100,663,296 B = 96.000 MiB (total 96.643 MiB;
//                               exceeds BOTH 33 MiB C07 and 96 MiB MALL alone)
//       - INT8 / FP8  ( 8 bpw):  50,331,648 B = 48.000 MiB (total 48.705 MiB;
//                               fits 96 MiB MALL alone, exceeds 33 MiB C07)
//       - EXL3-6b     ( 6 bpw):  37,748,736 B = 36.000 MiB (total 36.705 MiB;
//                               fits 96 MiB MALL alone, exceeds 33 MiB C07)
//       - EXL3-5b     ( 5 bpw):  31,457,280 B = 30.000 MiB (31.46 MB decimal;
//                               + row_scale + l2g = 31,588,352 B = 30.125 MiB
//                               = W7-18 284,295,168 B / 9 exact;
//                               + g2l + bitset    = 32,196,608 B = 30.705 MiB
//                               <= 31.5 MiB <= 33 MiB C07 L3 budget!)
//       - EXL3-4b     ( 4 bpw):  25,165,824 B = 24.000 MiB (total 24.705 MiB;
//                               <= 31.5 MiB <= 33 MiB C07 L3 budget!)
//   * RX 7900 XTX MALL (L3 Infinity Cache): 96 MiB = 100,663,296 B.
//   * Vocab / weight HBM reduction factor: 147,456 / 16,384 = 9.0x exact;
//     full W7-18 M654 slab (284,295,168 B) / all-table EXL3-5b (32,196,608 B)
//     = 8.83x (8.9x at the 32.0 MiB rounded budget in Core v7 proofs).
//
// Containers supported (both fail-closed):
//   * safetensors (`core_v7_draft_head_16k_v1`): accepts Core v7 tensor keys
//     ("new_to_full_id", "full_to_draft_id") or C07 aliases ("local_to_global",
//     "global_to_local"), rejecting ambiguous dual-keys, duplicates, overlaps,
//     gaps, trailing bytes, dtype/shape/metadata mismatches, and OOB/NaN/Inf.
//   * DH16 binary container (128 B LE header + CRC32-IEEE + FNV-1a 64 + slabs
//     in fixed order: weight | row_scale | local_to_global | global_to_local |
//     draft_head_bits).
//
// TV=0 lossless speculative verification identity:
//   For any target distribution p over the full vocabulary and any draft q
//   supported strictly on local_to_global[0..D_v) (q == 0 on OOV tokens):
//     out(g) = min(p(g), q(g)) + max(p(g) - q(g), 0) == p(g),
//     TV(out, p) = 0.5 * sum_g |out(g) - p(g)| == 0 (OOV emitted via residual).
// ============================================================================

#include "env_compat.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP__)
#define DRAFT_HEAD_16K_HD __host__ __device__
#else
#define DRAFT_HEAD_16K_HD
#endif

namespace hf::nemochonk::draft_head_16k {

// ============================================================================
// Opt-in Environment Gate (default OFF; MEGASLOT_* wins via hf::env::get)
// ============================================================================

inline constexpr const char* kEnvDraftHead16k = "NEFON_DRAFT_HEAD_16K";

inline bool parse_draft_head_16k_flag(const char* raw) noexcept {
    if (raw == nullptr) return false;
    char norm[16];
    std::size_t n = 0u;
    for (const char* p = raw; *p != '\0'; ++p) {
        const unsigned char c = static_cast<unsigned char>(*p);
        if (std::isspace(c)) continue;
        if (n >= sizeof(norm)) return false;
        norm[n++] = static_cast<char>(std::tolower(c));
    }
    const std::string_view s(norm, n);
    return s == "1" || s == "true" || s == "yes" || s == "on";
}

inline bool parse_draft_head_16k_env() {
    return parse_draft_head_16k_flag(hf::env::get(kEnvDraftHead16k));
}

// ============================================================================
// Architectural Constants, Formats & Exact Byte Budgets
// ============================================================================

inline constexpr uint64_t kMiB = 1024ull * 1024ull;

inline constexpr uint32_t kDh16Magic = 0x36314844u;  // "DH16" little-endian
inline constexpr uint32_t kDh16Version = 1u;
inline constexpr uint32_t kDh16HeaderSize = 128u;
inline constexpr std::size_t kDh16HeaderCrcOffset = 88u;
inline constexpr std::size_t kDh16PayloadCrcOffset = 92u;
inline constexpr std::size_t kDh16PayloadFnvOffset = 96u;
inline constexpr std::size_t kDh16PaddingOffset = 104u;

inline constexpr uint32_t kDh16FlagHasRowScale = 1u << 0;
inline constexpr uint32_t kDh16FlagHasGlobalToLocal = 1u << 1;
inline constexpr uint32_t kDh16FlagHasBitset = 1u << 2;
inline constexpr uint32_t kDh16FlagSpecialPinned = 1u << 3;
inline constexpr uint32_t kDh16FlagAlign128 = 1u << 4;
inline constexpr uint32_t kDh16KnownFlagsMask = 0x1Fu;

inline constexpr std::string_view kSafetensorsFormat = "core_v7_draft_head_16k_v1";
inline constexpr std::string_view kKeyWeight = "weight";
inline constexpr std::string_view kKeyRowScale = "row_scale";
inline constexpr std::string_view kKeyNewToFullId = "new_to_full_id";
inline constexpr std::string_view kKeyLocalToGlobal = "local_to_global";
inline constexpr std::string_view kKeyFullToDraftId = "full_to_draft_id";
inline constexpr std::string_view kKeyGlobalToLocal = "global_to_local";
inline constexpr std::string_view kKeyDraftHeadBits = "draft_head_bits";

inline constexpr uint32_t kFullVocab = 147456u;
inline constexpr uint32_t kDraftVocab = 16384u;
inline constexpr uint32_t kHiddenDim = 3072u;
inline constexpr uint32_t kAlignRows = 128u;
inline constexpr uint32_t kSpecialPinCount = 1000u;
inline constexpr uint32_t kTopNonSpecialCount = kDraftVocab - kSpecialPinCount;  // 15,384
inline constexpr uint32_t kWeightsPerRingDefault = 256u;
inline constexpr uint32_t kInvalidGlobalId = 0xFFFFFFFFu;
inline constexpr int32_t kOovLocalId = -1;

// Exact EXL3 mul1 codebook constants (matches nemochonk_lm_head_654.hpp / W7-18).
inline constexpr uint32_t kExl3Mul1Const = 0x83DCD12Du;
inline constexpr uint32_t kExl3Mul1Acc = 0x6400u;
inline constexpr uint16_t kExl3Mul1KInvF16Bits = 0x1EEEu;
inline constexpr uint16_t kExl3Mul1KBiasF16Bits = 0xC931u;

// L3 (MALL / Infinity Cache) budgets on RX 7900 XTX (Navi 31).
inline constexpr uint64_t kRdna3XtxL3Bytes = 96ull * kMiB;          // 100,663,296 B
inline constexpr uint64_t kC07L3BudgetBytes = 33ull * kMiB;         //  34,603,008 B
inline constexpr uint64_t kC07Nominal31p5MiBBytes = 33030144ull;    //  31.5 MiB exact
inline constexpr uint64_t kFullW718SlabBytes = 284295168ull;        // 271.125 MiB (284.3 MB dec)
inline constexpr std::size_t kMaxSafetensorsHeaderBytes = 16ull * kMiB;
inline constexpr uint64_t kMaxContainerFileBytes = 128ull * kMiB;   // BF16 + maps = 96.64 MiB

enum class WeightFormat : uint8_t {
    Bf16 = 0,
    Fp16 = 1,
    Int8 = 2,
    Fp8E4M3 = 3,
    Fp8E5M2 = 4,
    Exl3_6b = 5,
    Exl3_5b = 6,
    Exl3_4b = 7,
};

constexpr bool is_valid_format_code(uint32_t code) noexcept {
    return code <= static_cast<uint32_t>(WeightFormat::Exl3_4b);
}

constexpr uint32_t format_bits_per_weight(WeightFormat fmt) noexcept {
    switch (fmt) {
        case WeightFormat::Bf16:
        case WeightFormat::Fp16:    return 16u;
        case WeightFormat::Int8:
        case WeightFormat::Fp8E4M3:
        case WeightFormat::Fp8E5M2: return 8u;
        case WeightFormat::Exl3_6b: return 6u;
        case WeightFormat::Exl3_5b: return 5u;
        case WeightFormat::Exl3_4b: return 4u;
    }
    return 0u;
}

constexpr bool format_is_exl3(WeightFormat fmt) noexcept {
    return fmt == WeightFormat::Exl3_6b || fmt == WeightFormat::Exl3_5b ||
           fmt == WeightFormat::Exl3_4b;
}

constexpr bool format_has_row_scale(WeightFormat fmt) noexcept {
    return fmt != WeightFormat::Bf16 && fmt != WeightFormat::Fp16;
}

constexpr std::string_view format_name(WeightFormat fmt) noexcept {
    switch (fmt) {
        case WeightFormat::Bf16:    return "bf16";
        case WeightFormat::Fp16:    return "fp16";
        case WeightFormat::Int8:    return "int8";
        case WeightFormat::Fp8E4M3: return "fp8_e4m3";
        case WeightFormat::Fp8E5M2: return "fp8_e5m2";
        case WeightFormat::Exl3_6b: return "exl3_6b";
        case WeightFormat::Exl3_5b: return "exl3_5b";
        case WeightFormat::Exl3_4b: return "exl3_4b";
    }
    return "unknown";
}

constexpr std::string_view format_safetensors_dtype(WeightFormat fmt) noexcept {
    switch (fmt) {
        case WeightFormat::Bf16:    return "BF16";
        case WeightFormat::Fp16:    return "F16";
        case WeightFormat::Int8:    return "I8";
        case WeightFormat::Fp8E4M3: return "F8_E4M3";
        case WeightFormat::Fp8E5M2: return "F8_E5M2";
        case WeightFormat::Exl3_6b:
        case WeightFormat::Exl3_5b:
        case WeightFormat::Exl3_4b: return "U32";
    }
    return "";
}

constexpr bool parse_format_name(std::string_view s, WeightFormat& out) noexcept {
    if (s == "bf16") { out = WeightFormat::Bf16; return true; }
    if (s == "fp16") { out = WeightFormat::Fp16; return true; }
    if (s == "int8") { out = WeightFormat::Int8; return true; }
    if (s == "fp8_e4m3" || s == "fp8_e4m3fn" || s == "e4m3") {
        out = WeightFormat::Fp8E4M3;
        return true;
    }
    if (s == "fp8_e5m2" || s == "e5m2") {
        out = WeightFormat::Fp8E5M2;
        return true;
    }
    if (s == "exl3_6b") { out = WeightFormat::Exl3_6b; return true; }
    if (s == "exl3_5b") { out = WeightFormat::Exl3_5b; return true; }
    if (s == "exl3_4b") { out = WeightFormat::Exl3_4b; return true; }
    return false;
}

constexpr bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

constexpr bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (b > std::numeric_limits<uint64_t>::max() - a) return false;
    out = a + b;
    return true;
}

// Mirrors build_16k_draft_head_core_v7.py::exl3_weights_per_ring().
constexpr uint32_t exl3_weights_per_ring(uint32_t hidden_dim) noexcept {
    if (hidden_dim == 0u) return 0u;
    if ((hidden_dim % kWeightsPerRingDefault) == 0u) return kWeightsPerRingDefault;
    if ((hidden_dim % 16u) == 0u) return hidden_dim;
    return 0u;
}

constexpr uint32_t exl3_words_per_ring(WeightFormat fmt, uint32_t weights_per_ring) noexcept {
    const uint32_t bpw = format_bits_per_weight(fmt);
    if (!format_is_exl3(fmt) || weights_per_ring == 0u || ((weights_per_ring * bpw) % 32u) != 0u) {
        return 0u;
    }
    return (weights_per_ring * bpw) / 32u;
}

constexpr uint64_t bitset_words(uint32_t full_vocab) noexcept {
    return (static_cast<uint64_t>(full_vocab) + 63ull) / 64ull;
}

constexpr uint64_t bitset_bytes(uint32_t full_vocab) noexcept {
    return bitset_words(full_vocab) * sizeof(uint64_t);
}

constexpr uint64_t local_to_global_bytes(uint32_t draft_vocab) noexcept {
    return static_cast<uint64_t>(draft_vocab) * sizeof(uint32_t);
}

constexpr uint64_t global_to_local_bytes(uint32_t full_vocab) noexcept {
    return static_cast<uint64_t>(full_vocab) * sizeof(int32_t);
}

constexpr uint64_t row_scale_bytes(WeightFormat fmt, uint32_t draft_vocab) noexcept {
    return format_has_row_scale(fmt) ? static_cast<uint64_t>(draft_vocab) * sizeof(float) : 0ull;
}

// Overflow-safe exact weight slab byte count. Returns false on invalid geometry.
constexpr bool checked_weight_bytes(WeightFormat fmt,
                                  uint32_t draft_vocab,
                                  uint32_t hidden_dim,
                                  uint64_t& out_bytes) noexcept {
    out_bytes = 0ull;
    const uint32_t bpw = format_bits_per_weight(fmt);
    if (bpw == 0u || draft_vocab == 0u || hidden_dim == 0u) return false;
    if (format_is_exl3(fmt)) {
        const uint32_t wpr_w = exl3_weights_per_ring(hidden_dim);
        if (wpr_w == 0u) return false;
        const uint32_t wpr_words = exl3_words_per_ring(fmt, wpr_w);
        if (wpr_words == 0u) return false;
        const uint32_t rings = hidden_dim / wpr_w;
        uint64_t row_words = 0ull;
        uint64_t row_bytes = 0ull;
        return checked_mul_u64(rings, wpr_words, row_words) &&
               checked_mul_u64(row_words, sizeof(uint32_t), row_bytes) &&
               checked_mul_u64(draft_vocab, row_bytes, out_bytes);
    }
    const uint64_t bytes_per_elem = bpw / 8u;
    uint64_t elems = 0ull;
    return checked_mul_u64(draft_vocab, hidden_dim, elems) &&
           checked_mul_u64(elems, bytes_per_elem, out_bytes);
}

struct ByteBudget {
    uint64_t weight_bytes = 0ull;
    uint64_t row_scale_bytes = 0ull;
    uint64_t local_to_global_bytes = 0ull;
    uint64_t global_to_local_bytes = 0ull;
    uint64_t bitset_bytes = 0ull;
    uint64_t draft_resident_bytes = 0ull;  // weight + row_scale + local_to_global
    uint64_t total_resident_bytes = 0ull;  // + global_to_local + bitset
    uint64_t full_head_weight_bytes = 0ull;
    uint64_t full_head_w718_slab_bytes = 0ull;
    double vocab_reduction_factor = 0.0;
    bool fits_c07_33mib = false;
    bool fits_c07_31p5mib = false;
    bool fits_rdna3_l3_96mib = false;
    int64_t c07_33mib_headroom_bytes = 0;
    int64_t rdna3_l3_96mib_headroom_bytes = 0;
};

constexpr ByteBudget compute_byte_budget(WeightFormat fmt,
                                         uint32_t full_vocab = kFullVocab,
                                         uint32_t draft_vocab = kDraftVocab,
                                         uint32_t hidden_dim = kHiddenDim) noexcept {
    ByteBudget b{};
    if (!checked_weight_bytes(fmt, draft_vocab, hidden_dim, b.weight_bytes)) return b;
    (void)checked_weight_bytes(fmt, full_vocab, hidden_dim, b.full_head_weight_bytes);
    b.row_scale_bytes = row_scale_bytes(fmt, draft_vocab);
    b.local_to_global_bytes = local_to_global_bytes(draft_vocab);
    b.global_to_local_bytes = global_to_local_bytes(full_vocab);
    b.bitset_bytes = bitset_bytes(full_vocab);
    b.draft_resident_bytes = b.weight_bytes + b.row_scale_bytes + b.local_to_global_bytes;
    b.total_resident_bytes = b.draft_resident_bytes + b.global_to_local_bytes + b.bitset_bytes;
    b.full_head_w718_slab_bytes =
        (full_vocab == kFullVocab && hidden_dim == kHiddenDim) ? kFullW718SlabBytes : 0ull;
    b.vocab_reduction_factor =
        (draft_vocab > 0u) ? static_cast<double>(full_vocab) / static_cast<double>(draft_vocab) : 0.0;
    b.fits_c07_33mib = b.total_resident_bytes <= kC07L3BudgetBytes;
    b.fits_c07_31p5mib = b.total_resident_bytes <= kC07Nominal31p5MiBBytes;
    b.fits_rdna3_l3_96mib = b.total_resident_bytes < kRdna3XtxL3Bytes;
    b.c07_33mib_headroom_bytes =
        static_cast<int64_t>(kC07L3BudgetBytes) - static_cast<int64_t>(b.total_resident_bytes);
    b.rdna3_l3_96mib_headroom_bytes =
        static_cast<int64_t>(kRdna3XtxL3Bytes) - static_cast<int64_t>(b.total_resident_bytes);
    return b;
}

inline constexpr uint64_t kLocalToGlobalBytes = local_to_global_bytes(kDraftVocab);
inline constexpr uint64_t kGlobalToLocalBytes = global_to_local_bytes(kFullVocab);
inline constexpr uint64_t kDraftHeadBitsWords = bitset_words(kFullVocab);
inline constexpr uint64_t kDraftHeadBitsBytes = bitset_bytes(kFullVocab);
inline constexpr uint64_t kRowScaleBytes = row_scale_bytes(WeightFormat::Exl3_5b, kDraftVocab);

inline constexpr ByteBudget kBudgetBf16 = compute_byte_budget(WeightFormat::Bf16);
inline constexpr ByteBudget kBudgetFp16 = compute_byte_budget(WeightFormat::Fp16);
inline constexpr ByteBudget kBudgetInt8 = compute_byte_budget(WeightFormat::Int8);
inline constexpr ByteBudget kBudgetFp8E4M3 = compute_byte_budget(WeightFormat::Fp8E4M3);
inline constexpr ByteBudget kBudgetFp8E5M2 = compute_byte_budget(WeightFormat::Fp8E5M2);
inline constexpr ByteBudget kBudgetExl3_6b = compute_byte_budget(WeightFormat::Exl3_6b);
inline constexpr ByteBudget kBudgetExl3_5b = compute_byte_budget(WeightFormat::Exl3_5b);
inline constexpr ByteBudget kBudgetExl3_4b = compute_byte_budget(WeightFormat::Exl3_4b);

// Compile-time exact byte-budget proofs (16,384 x 3,072 inside 147,456 vocab).
static_assert(kDraftVocab % kAlignRows == 0u, "draft vocab must be 128-row aligned");
static_assert(kFullVocab % kDraftVocab == 0u, "vocab reduction factor must be exact integer");
static_assert(kFullVocab / kDraftVocab == 9u, "exact 9x vocab reduction");
static_assert(kTopNonSpecialCount == 15384u, "1000 pinned specials + 15384 top tokens = 16384");
static_assert(kRdna3XtxL3Bytes == 100663296ull, "RX 7900 XTX MALL = 96 MiB");
static_assert(kC07L3BudgetBytes == 34603008ull, "C07 L3 budget = 33 MiB");
static_assert(kC07Nominal31p5MiBBytes == 33030144ull, "31.5 MiB exact");

static_assert(kLocalToGlobalBytes == 65536ull, "local_to_global[16384] u32 = 64 KiB");
static_assert(kGlobalToLocalBytes == 589824ull, "global_to_local[147456] i32 = 576 KiB");
static_assert(kDraftHeadBitsWords == 2304ull && kDraftHeadBitsBytes == 18432ull,
              "draft_head_bits[2304] u64 = 18 KiB");
static_assert(kRowScaleBytes == 65536ull, "row_scale[16384] f32 = 64 KiB");

static_assert(kBudgetBf16.weight_bytes == 96ull * kMiB, "BF16 16K x 3072 = 96 MiB");
static_assert(kBudgetFp16.weight_bytes == 96ull * kMiB, "FP16 16K x 3072 = 96 MiB");
static_assert(!kBudgetBf16.fits_c07_33mib && !kBudgetBf16.fits_rdna3_l3_96mib,
              "BF16 leaves zero MALL headroom");
static_assert(kBudgetInt8.weight_bytes == 48ull * kMiB, "INT8 16K x 3072 = 48 MiB");
static_assert(kBudgetFp8E4M3.weight_bytes == 48ull * kMiB, "FP8 E4M3 16K x 3072 = 48 MiB");
static_assert(kBudgetFp8E5M2.weight_bytes == 48ull * kMiB, "FP8 E5M2 16K x 3072 = 48 MiB");
static_assert(!kBudgetInt8.fits_c07_33mib && kBudgetInt8.fits_rdna3_l3_96mib,
              "INT8 fits 96 MiB MALL alone but exceeds 33 MiB C07 budget");
static_assert(kBudgetExl3_6b.weight_bytes == 36ull * kMiB, "EXL3-6b 16K x 3072 = 36 MiB");
static_assert(!kBudgetExl3_6b.fits_c07_33mib && kBudgetExl3_6b.fits_rdna3_l3_96mib,
              "EXL3-6b fits 96 MiB MALL alone but exceeds 33 MiB C07 budget");
static_assert(kBudgetExl3_5b.weight_bytes == 30ull * kMiB, "EXL3-5b 16K x 3072 = 30 MiB");
static_assert(kBudgetExl3_5b.draft_resident_bytes == 31588352ull &&
              kBudgetExl3_5b.draft_resident_bytes * 9ull == kFullW718SlabBytes,
              "EXL3-5b + row_scale + l2g = 30.125 MiB = full W7-18 slab / 9 exact");
static_assert(kBudgetExl3_5b.total_resident_bytes == 32196608ull,
              "EXL3-5b all-tables total = 32,196,608 B (30.705 MiB)");
static_assert(kBudgetExl3_5b.fits_c07_31p5mib && kBudgetExl3_5b.fits_c07_33mib &&
              kBudgetExl3_5b.fits_rdna3_l3_96mib,
              "EXL3-5b fits strictly inside 31.5 MiB and 33 MiB C07 L3 budget");
static_assert(kBudgetExl3_4b.weight_bytes == 24ull * kMiB &&
              kBudgetExl3_4b.total_resident_bytes == 25905152ull &&
              kBudgetExl3_4b.fits_c07_31p5mib && kBudgetExl3_4b.fits_c07_33mib,
              "EXL3-4b all-tables total = 24.705 MiB <= 31.5 MiB <= 33 MiB");

// ============================================================================
// Status Codes
// ============================================================================

enum class Status : uint8_t {
    Ok = 0,
    IoError,
    InvalidArgument,
    BadMagic,
    UnsupportedVersion,
    CorruptHeader,
    ChecksumMismatch,
    TruncatedOrTrailing,
    BudgetExceeded,
    InvalidGeometry,
    InvalidFormat,
    TensorMissing,
    TensorMismatch,
    DuplicateId,
    OutOfRangeId,
    BrokenBijection,
    SpecialTokenNotPinned,
    NonFiniteValue,
    InvalidScale,
    InvalidProbability,
};

constexpr std::string_view status_name(Status s) noexcept {
    switch (s) {
        case Status::Ok:                    return "ok";
        case Status::IoError:               return "io_error";
        case Status::InvalidArgument:       return "invalid_argument";
        case Status::BadMagic:              return "bad_magic";
        case Status::UnsupportedVersion:    return "unsupported_version";
        case Status::CorruptHeader:         return "corrupt_header";
        case Status::ChecksumMismatch:      return "checksum_mismatch";
        case Status::TruncatedOrTrailing:   return "truncated_or_trailing";
        case Status::BudgetExceeded:        return "budget_exceeded";
        case Status::InvalidGeometry:       return "invalid_geometry";
        case Status::InvalidFormat:         return "invalid_format";
        case Status::TensorMissing:         return "tensor_missing";
        case Status::TensorMismatch:        return "tensor_mismatch";
        case Status::DuplicateId:           return "duplicate_id";
        case Status::OutOfRangeId:          return "out_of_range_id";
        case Status::BrokenBijection:       return "broken_bijection";
        case Status::SpecialTokenNotPinned: return "special_token_not_pinned";
        case Status::NonFiniteValue:        return "non_finite_value";
        case Status::InvalidScale:          return "invalid_scale";
        case Status::InvalidProbability:    return "invalid_probability";
    }
    return "unknown";
}

// ============================================================================
// Portable Scalar Converters & EXL3 mul1 Ring Decoder (hipcc-safe, zero alloc)
// ============================================================================

DRAFT_HEAD_16K_HD inline bool bf16_is_finite(uint16_t bits) noexcept {
    return (bits & 0x7F80u) != 0x7F80u;
}

DRAFT_HEAD_16K_HD inline float bf16_to_f32(uint16_t bits) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16);
}

DRAFT_HEAD_16K_HD inline uint16_t f32_to_bf16_rne(float v) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return 0x7FC0u;
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    return static_cast<uint16_t>((bits + 0x00007FFFu + lsb) >> 16);
}

DRAFT_HEAD_16K_HD inline bool f16_is_finite(uint16_t h) noexcept {
    return (h & 0x7C00u) != 0x7C00u;
}

DRAFT_HEAD_16K_HD inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return std::bit_cast<float>(sign);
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
        if (mant == 0u) return std::bit_cast<float>(sign | 0x7F800000u);
        return std::bit_cast<float>(sign | 0x7FC00000u | (mant << 13));
    }
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}

DRAFT_HEAD_16K_HD inline uint16_t f32_to_f16_rne(float v) noexcept {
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
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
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

// OCP FP8 E4M3FN: bias 7, no Inf, 0x7F and 0xFF are NaN, max finite 448.0.
DRAFT_HEAD_16K_HD inline bool fp8_e4m3fn_is_finite(uint8_t x) noexcept {
    return (x & 0x7Fu) != 0x7Fu;
}

DRAFT_HEAD_16K_HD inline float fp8_e4m3fn_to_f32(uint8_t x) noexcept {
    const uint32_t sign = static_cast<uint32_t>(x & 0x80u) << 24;
    const uint32_t exp = (x >> 3) & 0x0Fu;
    const uint32_t mant = x & 0x07u;
    if (exp == 0x0Fu && mant == 0x07u) {
        return std::bit_cast<float>(sign | 0x7FC00000u);  // quiet NaN
    }
    if (exp == 0u) {
        if (mant == 0u) return std::bit_cast<float>(sign);
        int e = -6;
        uint32_t m = mant;
        while ((m & 0x08u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x07u;
        return std::bit_cast<float>(sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 20));
    }
    return std::bit_cast<float>(sign | ((exp + 120u) << 23) | (mant << 20));
}

// IEEE-style FP8 E5M2: bias 15, exp=31 mant=0 is +/-Inf, exp=31 mant!=0 is NaN.
DRAFT_HEAD_16K_HD inline bool fp8_e5m2_is_finite(uint8_t x) noexcept {
    return (x & 0x7Cu) != 0x7Cu;
}

DRAFT_HEAD_16K_HD inline float fp8_e5m2_to_f32(uint8_t x) noexcept {
    const uint32_t sign = static_cast<uint32_t>(x & 0x80u) << 24;
    const uint32_t exp = (x >> 2) & 0x1Fu;
    const uint32_t mant = x & 0x03u;
    if (exp == 0u) {
        if (mant == 0u) return std::bit_cast<float>(sign);
        int e = -14;
        uint32_t m = mant;
        while ((m & 0x04u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x03u;
        return std::bit_cast<float>(sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 21));
    }
    if (exp == 31u) {
        if (mant == 0u) return std::bit_cast<float>(sign | 0x7F800000u);
        return std::bit_cast<float>(sign | 0x7FC00000u | (mant << 21));
    }
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 21));
}

DRAFT_HEAD_16K_HD inline uint32_t sad_u8_mirror(uint32_t a, uint32_t b, uint32_t acc) noexcept {
    uint32_t sum = acc;
    for (int i = 0; i < 4; ++i) {
        const int ba = static_cast<int>((a >> (i * 8)) & 0xFFu);
        const int bb = static_cast<int>((b >> (i * 8)) & 0xFFu);
        sum += static_cast<uint32_t>(ba >= bb ? (ba - bb) : (bb - ba));
    }
    return sum;
}

DRAFT_HEAD_16K_HD inline uint16_t hfma_f16_bits_mirror(uint16_t a_bits,
                                                       uint16_t b_bits,
                                                       uint16_t c_bits) noexcept {
    const double a = static_cast<double>(f16_to_f32(a_bits));
    const double b = static_cast<double>(f16_to_f32(b_bits));
    const double c = static_cast<double>(f16_to_f32(c_bits));
    return f32_to_f16_rne(static_cast<float>(std::fma(a, b, c)));
}

// Bit-exact mirror of W7-18 decode_mul1_f32 (0-ULP parity with M654 kernel).
DRAFT_HEAD_16K_HD inline float decode_mul1_f32(uint32_t state16) noexcept {
    const uint32_t x = (state16 & 0xFFFFu) * kExl3Mul1Const;
    const uint32_t sum = sad_u8_mirror(x, 0u, kExl3Mul1Acc);
    const uint16_t out_h = hfma_f16_bits_mirror(
        static_cast<uint16_t>(sum), kExl3Mul1KInvF16Bits, kExl3Mul1KBiasF16Bits);
    return f16_to_f32(out_h);
}

DRAFT_HEAD_16K_HD inline uint32_t read_ring_state16(const uint32_t* ring,
                                                    uint32_t bpw,
                                                    uint32_t weights_per_ring,
                                                    uint32_t idx) noexcept {
    const uint32_t ring_bits = weights_per_ring * bpw;
    const uint32_t bit0 = (idx % weights_per_ring) * bpw;
    uint32_t state = 0u;
    for (uint32_t b = 0u; b < 16u; ++b) {
        const uint32_t pos = (bit0 + b) % ring_bits;
        const uint32_t bit = (ring[pos >> 5] >> (pos & 31u)) & 1u;
        state |= (bit << b);
    }
    return state;
}

// ============================================================================
// Non-Owning Hot-Path View & Owning Host Image
// ============================================================================

struct DraftHead16kView {
    const void* weights = nullptr;
    const float* row_scale = nullptr;           // [draft_vocab], required iff quantized
    const uint32_t* local_to_global = nullptr;  // [draft_vocab], unique global IDs < full_vocab
    const int32_t* global_to_local = nullptr;   // optional [full_vocab], -1 = OOV
    const uint64_t* draft_head_bits = nullptr;  // optional [ceil(full_vocab / 64)]
    uint32_t full_vocab = kFullVocab;
    uint32_t draft_vocab = kDraftVocab;
    uint32_t hidden_dim = kHiddenDim;
    uint32_t pin_special_count = kSpecialPinCount;
    uint32_t weights_per_ring = 0u;
    uint32_t rings_per_row = 0u;
    WeightFormat format = WeightFormat::Exl3_5b;
};

struct DraftHead16kHostImage {
    uint32_t full_vocab = kFullVocab;
    uint32_t draft_vocab = kDraftVocab;
    uint32_t hidden_dim = kHiddenDim;
    uint32_t pin_special_count = kSpecialPinCount;
    uint32_t weights_per_ring = 0u;
    uint32_t rings_per_row = 0u;
    WeightFormat format = WeightFormat::Exl3_5b;

    std::vector<uint8_t> weight_bytes;          // exact raw slab (aligned allocation)
    std::vector<float> row_scale;               // [draft_vocab] or empty for bf16/fp16
    std::vector<uint32_t> local_to_global;      // [draft_vocab]
    std::vector<int32_t> global_to_local;       // [full_vocab] or empty
    std::vector<uint64_t> draft_head_bits;      // [ceil(full_vocab/64)] or empty

    DraftHead16kView view() const noexcept {
        DraftHead16kView v{};
        v.weights = weight_bytes.empty() ? nullptr : weight_bytes.data();
        v.row_scale = row_scale.empty() ? nullptr : row_scale.data();
        v.local_to_global = local_to_global.empty() ? nullptr : local_to_global.data();
        v.global_to_local = global_to_local.empty() ? nullptr : global_to_local.data();
        v.draft_head_bits = draft_head_bits.empty() ? nullptr : draft_head_bits.data();
        v.full_vocab = full_vocab;
        v.draft_vocab = draft_vocab;
        v.hidden_dim = hidden_dim;
        v.pin_special_count = pin_special_count;
        v.weights_per_ring = weights_per_ring;
        v.rings_per_row = rings_per_row;
        v.format = format;
        return v;
    }

    ByteBudget budget() const noexcept {
        return compute_byte_budget(format, full_vocab, draft_vocab, hidden_dim);
    }

    void clear() noexcept {
        weight_bytes.clear();
        row_scale.clear();
        local_to_global.clear();
        global_to_local.clear();
        draft_head_bits.clear();
    }
};

struct ValidationOptions {
    bool require_align_128 = true;
    bool require_pinned_specials = true;
    bool require_global_to_local = true;
    bool require_bitset = false;
    bool require_non_negative_row_scale = true;
    bool require_c07_33mib = false;
    bool allow_extra_safetensors_keys = false;
    uint64_t max_file_bytes = kMaxContainerFileBytes;
};

namespace detail {

inline void set_err(std::string* err, std::string_view msg) {
    if (err != nullptr) err->assign(msg.data(), msg.size());
}

inline uint16_t read_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline uint64_t read_u64_le(const uint8_t* p) noexcept {
    uint64_t v = 0u;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8 * i);
    }
    return v;
}

inline void write_u32_le(uint8_t* p, uint32_t v) noexcept {
    for (int i = 0; i < 4; ++i) p[i] = static_cast<uint8_t>(v >> (8 * i));
}

inline void write_u64_le(uint8_t* p, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>(v >> (8 * i));
}

inline float read_f32_le(const uint8_t* p) noexcept {
    return std::bit_cast<float>(read_u32_le(p));
}

inline int32_t read_i32_le(const uint8_t* p) noexcept {
    return std::bit_cast<int32_t>(read_u32_le(p));
}

inline const std::array<uint32_t, 256>& crc32_table() noexcept {
    static const std::array<uint32_t, 256> kTable = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0u; i < 256u; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b) {
                c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
            }
            t[i] = c;
        }
        return t;
    }();
    return kTable;
}

inline bool parse_u32_decimal(std::string_view s, uint32_t& out) noexcept {
    if (s.empty()) return false;
    uint64_t val = 0u;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        val = val * 10u + static_cast<uint64_t>(c - '0');
        if (val > std::numeric_limits<uint32_t>::max()) return false;
    }
    out = static_cast<uint32_t>(val);
    return true;
}

inline uint32_t row_exl3_words(const DraftHead16kView& v) noexcept {
    return v.rings_per_row * exl3_words_per_ring(v.format, v.weights_per_ring);
}

inline bool view_geometry_ok(const DraftHead16kView& v, bool require_align_128 = false) noexcept {
    if (v.full_vocab == 0u || v.draft_vocab == 0u || v.hidden_dim == 0u) return false;
    if (v.draft_vocab > v.full_vocab || v.pin_special_count > v.draft_vocab) return false;
    if (require_align_128 && (v.draft_vocab % kAlignRows) != 0u) return false;
    if (!is_valid_format_code(static_cast<uint32_t>(v.format))) return false;
    if (format_is_exl3(v.format)) {
        const uint32_t expected_wpr = exl3_weights_per_ring(v.hidden_dim);
        if (expected_wpr == 0u) return false;
        if (v.weights_per_ring != expected_wpr) return false;
        if (v.rings_per_row != v.hidden_dim / expected_wpr) return false;
        if (exl3_words_per_ring(v.format, expected_wpr) == 0u) return false;
    } else {
        if (v.weights_per_ring != 0u || v.rings_per_row != 0u) return false;
    }
    uint64_t wb = 0ull;
    return checked_weight_bytes(v.format, v.draft_vocab, v.hidden_dim, wb);
}

inline bool decode_weight_row_element_check(const DraftHead16kView& v,
                                            uint32_t row,
                                            std::vector<uint32_t>& ring_scratch) noexcept {
    const auto* base = static_cast<const uint8_t*>(v.weights);
    if (v.format == WeightFormat::Bf16) {
        const uint64_t off = static_cast<uint64_t>(row) * v.hidden_dim * 2u;
        for (uint32_t d = 0u; d < v.hidden_dim; ++d) {
            if (!bf16_is_finite(read_u16_le(base + off + d * 2u))) return false;
        }
        return true;
    }
    if (v.format == WeightFormat::Fp16) {
        const uint64_t off = static_cast<uint64_t>(row) * v.hidden_dim * 2u;
        for (uint32_t d = 0u; d < v.hidden_dim; ++d) {
            if (!f16_is_finite(read_u16_le(base + off + d * 2u))) return false;
        }
        return true;
    }
    if (v.format == WeightFormat::Fp8E4M3) {
        const uint64_t off = static_cast<uint64_t>(row) * v.hidden_dim;
        for (uint32_t d = 0u; d < v.hidden_dim; ++d) {
            if (!fp8_e4m3fn_is_finite(base[off + d])) return false;
        }
        return true;
    }
    if (v.format == WeightFormat::Fp8E5M2) {
        const uint64_t off = static_cast<uint64_t>(row) * v.hidden_dim;
        for (uint32_t d = 0u; d < v.hidden_dim; ++d) {
            if (!fp8_e5m2_is_finite(base[off + d])) return false;
        }
        return true;
    }
    if (v.format == WeightFormat::Int8) {
        return true;  // all 256 int8 codes are finite
    }
    if (format_is_exl3(v.format)) {
        const uint32_t wpr_w = v.weights_per_ring;
        const uint32_t wpr_words = exl3_words_per_ring(v.format, wpr_w);
        const uint32_t bpw = format_bits_per_weight(v.format);
        ring_scratch.resize(wpr_words);
        const uint64_t row_off = static_cast<uint64_t>(row) * v.rings_per_row * wpr_words * 4u;
        for (uint32_t r = 0u; r < v.rings_per_row; ++r) {
            const uint64_t off = row_off + static_cast<uint64_t>(r) * wpr_words * 4u;
            for (uint32_t w = 0u; w < wpr_words; ++w) {
                ring_scratch[w] = read_u32_le(base + off + w * 4u);
            }
            for (uint32_t i = 0u; i < wpr_w; ++i) {
                const uint32_t st = read_ring_state16(ring_scratch.data(), bpw, wpr_w, i);
                if (!std::isfinite(decode_mul1_f32(st))) return false;
            }
        }
        return true;
    }
    return false;
}

}  // namespace detail

// ============================================================================
// Checksums (CRC32-IEEE + FNV-1a 64)
// ============================================================================

inline constexpr uint64_t kFnv1a64OffsetBasis = 0xCBF29CE484222325ull;
inline constexpr uint64_t kFnv1a64Prime = 0x00000100000001B3ull;

inline uint32_t crc32_append(uint32_t crc, const void* data, std::size_t bytes) noexcept {
    const auto& tbl = detail::crc32_table();
    const auto* p = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0u; i < bytes; ++i) {
        crc = tbl[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc;
}

inline uint32_t crc32_ieee(const void* data, std::size_t bytes) noexcept {
    return ~crc32_append(0xFFFFFFFFu, data, bytes);
}

inline uint64_t fnv1a64_append(uint64_t h, const void* data, std::size_t bytes) noexcept {
    const auto* p = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0u; i < bytes; ++i) {
        h ^= p[i];
        h *= kFnv1a64Prime;
    }
    return h;
}

// ============================================================================
// Strict Fail-Closed Validators (bijection, uniqueness, OOB, NaN/Inf, budget)
// ============================================================================

inline Status validate_vocab_map(const uint32_t* local_to_global,
                                 uint32_t draft_vocab,
                                 uint32_t full_vocab,
                                 uint32_t pin_special_count,
                                 const int32_t* global_to_local,
                                 const uint64_t* draft_head_bits,
                                 const ValidationOptions& opt = {},
                                 std::string* err = nullptr) {
    if (local_to_global == nullptr) {
        detail::set_err(err, "local_to_global is null");
        return Status::InvalidArgument;
    }
    if (full_vocab == 0u || draft_vocab == 0u || draft_vocab > full_vocab ||
        pin_special_count > draft_vocab) {
        detail::set_err(err, "invalid vocab geometry");
        return Status::InvalidGeometry;
    }
    if (opt.require_align_128 && (draft_vocab % kAlignRows) != 0u) {
        detail::set_err(err, "draft_vocab is not 128-row aligned");
        return Status::InvalidGeometry;
    }
    if (opt.require_global_to_local && global_to_local == nullptr) {
        detail::set_err(err, "global_to_local is required but missing");
        return Status::TensorMissing;
    }
    if (opt.require_bitset && draft_head_bits == nullptr) {
        detail::set_err(err, "draft_head_bits is required but missing");
        return Status::TensorMissing;
    }

    // Pass 1: validate local_to_global strictly (OOB, pinned specials, uniqueness)
    // so duplicates always report DuplicateId regardless of slot order.
    std::vector<uint8_t> seen(full_vocab, 0u);
    for (uint32_t local_id = 0u; local_id < draft_vocab; ++local_id) {
        const uint32_t gid = local_to_global[local_id];
        if (gid >= full_vocab) {
            detail::set_err(err, "local_to_global contains out-of-range global token ID");
            return Status::OutOfRangeId;
        }
        if (opt.require_pinned_specials && local_id < pin_special_count && gid != local_id) {
            detail::set_err(err, "special/control token is not pinned at identity");
            return Status::SpecialTokenNotPinned;
        }
        if (seen[gid] != 0u) {
            detail::set_err(err, "local_to_global contains duplicate global token ID");
            return Status::DuplicateId;
        }
        seen[gid] = 1u;
    }

    // Pass 2: validate inverse global_to_local bijection (exact -1 for OOV).
    if (global_to_local != nullptr) {
        for (uint32_t local_id = 0u; local_id < draft_vocab; ++local_id) {
            if (global_to_local[local_to_global[local_id]] != static_cast<int32_t>(local_id)) {
                detail::set_err(err, "global_to_local[local_to_global[i]] != i");
                return Status::BrokenBijection;
            }
        }
        for (uint32_t gid = 0u; gid < full_vocab; ++gid) {
            if (seen[gid] == 0u && global_to_local[gid] != kOovLocalId) {
                detail::set_err(err, "OOV entry in global_to_local must be exactly -1");
                return Status::BrokenBijection;
            }
        }
    }

    if (draft_head_bits != nullptr) {
        const uint64_t words = bitset_words(full_vocab);
        for (uint64_t w = 0u; w < words; ++w) {
            const uint64_t word = draft_head_bits[w];
            const uint64_t base_g = w * 64ull;
            for (uint32_t bit = 0u; bit < 64u; ++bit) {
                const uint64_t g = base_g + bit;
                const bool is_set = ((word >> bit) & 1ull) != 0ull;
                if (g < full_vocab) {
                    const bool expect = seen[static_cast<std::size_t>(g)] != 0u;
                    if (is_set != expect) {
                        detail::set_err(err, "draft_head_bits disagrees with local_to_global");
                        return Status::BrokenBijection;
                    }
                } else if (is_set) {
                    detail::set_err(err, "draft_head_bits has non-zero padding bit beyond full_vocab");
                    return Status::BrokenBijection;
                }
            }
        }
    }
    return Status::Ok;
}

inline Status validate_image(const DraftHead16kHostImage& img,
                             const ValidationOptions& opt = {},
                             std::string* err = nullptr) {
    const DraftHead16kView v = img.view();
    if (!detail::view_geometry_ok(v, opt.require_align_128)) {
        detail::set_err(err, "invalid draft-head geometry or format");
        return Status::InvalidGeometry;
    }
    uint64_t expected_wb = 0ull;
    if (!checked_weight_bytes(img.format, img.draft_vocab, img.hidden_dim, expected_wb) ||
        img.weight_bytes.size() != expected_wb) {
        detail::set_err(err, "weight slab byte size does not match geometry/format");
        return Status::TensorMismatch;
    }
    if (format_has_row_scale(img.format)) {
        if (img.row_scale.size() != img.draft_vocab) {
            detail::set_err(err, "row_scale size does not match draft_vocab");
            return Status::TensorMismatch;
        }
        for (uint32_t r = 0u; r < img.draft_vocab; ++r) {
            const float s = img.row_scale[r];
            if (!std::isfinite(s)) {
                detail::set_err(err, "row_scale contains NaN or Inf");
                return Status::NonFiniteValue;
            }
            if (opt.require_non_negative_row_scale && s < 0.0f) {
                detail::set_err(err, "row_scale contains negative scale");
                return Status::InvalidScale;
            }
        }
    } else if (!img.row_scale.empty()) {
        detail::set_err(err, "unexpected row_scale tensor for unquantized format");
        return Status::TensorMismatch;
    }

    if (img.local_to_global.size() != img.draft_vocab) {
        detail::set_err(err, "local_to_global size does not match draft_vocab");
        return Status::TensorMismatch;
    }
    if (!img.global_to_local.empty() && img.global_to_local.size() != img.full_vocab) {
        detail::set_err(err, "global_to_local size does not match full_vocab");
        return Status::TensorMismatch;
    }
    if (!img.draft_head_bits.empty() &&
        img.draft_head_bits.size() != bitset_words(img.full_vocab)) {
        detail::set_err(err, "draft_head_bits size does not match ceil(full_vocab / 64)");
        return Status::TensorMismatch;
    }

    const ByteBudget b = img.budget();
    if (opt.require_c07_33mib && !b.fits_c07_33mib) {
        detail::set_err(err, "draft head exceeds 33 MiB C07 L3-resident budget");
        return Status::BudgetExceeded;
    }

    const Status ms = validate_vocab_map(
        img.local_to_global.data(), img.draft_vocab, img.full_vocab, img.pin_special_count,
        img.global_to_local.empty() ? nullptr : img.global_to_local.data(),
        img.draft_head_bits.empty() ? nullptr : img.draft_head_bits.data(), opt, err);
    if (ms != Status::Ok) return ms;

    std::vector<uint32_t> ring_scratch;
    for (uint32_t row = 0u; row < img.draft_vocab; ++row) {
        if (!detail::decode_weight_row_element_check(v, row, ring_scratch)) {
            detail::set_err(err, "weight slab contains NaN or Inf");
            return Status::NonFiniteValue;
        }
    }
    return Status::Ok;
}

// Builds global_to_local[full_vocab] (-1 = OOV) and draft_head_bits from a
// validated local_to_global[draft_vocab]. Allocates output vectors (load path).
inline Status build_inverse_tables(const uint32_t* local_to_global,
                                   uint32_t draft_vocab,
                                   uint32_t full_vocab,
                                   uint32_t pin_special_count,
                                   std::vector<int32_t>& global_to_local_out,
                                   std::vector<uint64_t>& bits_out,
                                   bool require_align_128 = true,
                                   bool require_pinned_specials = true,
                                   std::string* err = nullptr) {
    ValidationOptions vo{};
    vo.require_align_128 = require_align_128;
    vo.require_pinned_specials = require_pinned_specials;
    vo.require_global_to_local = false;
    vo.require_bitset = false;
    const Status st = validate_vocab_map(local_to_global, draft_vocab, full_vocab,
                                         pin_special_count, nullptr, nullptr, vo, err);
    if (st != Status::Ok) return st;

    global_to_local_out.assign(full_vocab, kOovLocalId);
    bits_out.assign(static_cast<std::size_t>(bitset_words(full_vocab)), 0ull);
    for (uint32_t local_id = 0u; local_id < draft_vocab; ++local_id) {
        const uint32_t gid = local_to_global[local_id];
        global_to_local_out[gid] = static_cast<int32_t>(local_id);
        bits_out[gid >> 6] |= (1ull << (gid & 63u));
    }
    return Status::Ok;
}

// ============================================================================
// DH16 Binary Container (128 B LE Header + CRC32-IEEE + FNV-1a 64)
//   [ 0.. 4) magic   u32 = "DH16" (0x36314844 LE)
//   [ 4.. 8) version u32 = 1
//   [ 8..12) full_vocab        u32
//   [12..16) draft_vocab       u32
//   [16..20) hidden_dim        u32
//   [20..24) pin_special_count u32
//   [24..28) format            u32 (WeightFormat)
//   [28..32) flags             u32 (kDh16Flag*)
//   [32..36) weights_per_ring  u32
//   [36..40) rings_per_row     u32
//   [40..48) weight_bytes      u64
//   [48..56) row_scale_bytes   u64
//   [56..64) local_to_global_bytes u64
//   [64..72) global_to_local_bytes u64
//   [72..80) bitset_bytes      u64
//   [80..88) reserved          u64 (must be 0)
//   [88..92) header_crc32      u32 over [0..88)
//   [92..96) payload_crc32     u32 over payload
//   [96..104) payload_fnv1a64  u64 over payload
//   [104..128) zero padding    (must be 0)
// ============================================================================

using Dh16HeaderBytes = std::array<uint8_t, kDh16HeaderSize>;

struct Dh16Header {
    uint32_t magic = kDh16Magic;
    uint32_t version = kDh16Version;
    uint32_t full_vocab = kFullVocab;
    uint32_t draft_vocab = kDraftVocab;
    uint32_t hidden_dim = kHiddenDim;
    uint32_t pin_special_count = kSpecialPinCount;
    uint32_t format = static_cast<uint32_t>(WeightFormat::Exl3_5b);
    uint32_t flags = 0u;
    uint32_t weights_per_ring = 0u;
    uint32_t rings_per_row = 0u;
    uint64_t weight_bytes = 0ull;
    uint64_t row_scale_bytes = 0ull;
    uint64_t local_to_global_bytes = 0ull;
    uint64_t global_to_local_bytes = 0ull;
    uint64_t bitset_bytes = 0ull;
    uint64_t reserved = 0ull;
    uint32_t header_crc32 = 0u;
    uint32_t payload_crc32 = 0u;
    uint64_t payload_fnv1a64 = 0ull;

    bool checked_payload_bytes(uint64_t& out) const noexcept {
        uint64_t s = weight_bytes;
        return checked_add_u64(s, row_scale_bytes, s) &&
               checked_add_u64(s, local_to_global_bytes, s) &&
               checked_add_u64(s, global_to_local_bytes, s) &&
               checked_add_u64(s, bitset_bytes, s) &&
               ((out = s), true);
    }
};

inline Dh16HeaderBytes encode_dh16_header(const Dh16Header& h) noexcept {
    Dh16HeaderBytes b{};
    uint8_t* p = b.data();
    detail::write_u32_le(p + 0, h.magic);
    detail::write_u32_le(p + 4, h.version);
    detail::write_u32_le(p + 8, h.full_vocab);
    detail::write_u32_le(p + 12, h.draft_vocab);
    detail::write_u32_le(p + 16, h.hidden_dim);
    detail::write_u32_le(p + 20, h.pin_special_count);
    detail::write_u32_le(p + 24, h.format);
    detail::write_u32_le(p + 28, h.flags);
    detail::write_u32_le(p + 32, h.weights_per_ring);
    detail::write_u32_le(p + 36, h.rings_per_row);
    detail::write_u64_le(p + 40, h.weight_bytes);
    detail::write_u64_le(p + 48, h.row_scale_bytes);
    detail::write_u64_le(p + 56, h.local_to_global_bytes);
    detail::write_u64_le(p + 64, h.global_to_local_bytes);
    detail::write_u64_le(p + 72, h.bitset_bytes);
    detail::write_u64_le(p + 80, h.reserved);
    detail::write_u32_le(p + kDh16HeaderCrcOffset, crc32_ieee(p, kDh16HeaderCrcOffset));
    detail::write_u32_le(p + kDh16PayloadCrcOffset, h.payload_crc32);
    detail::write_u64_le(p + kDh16PayloadFnvOffset, h.payload_fnv1a64);
    return b;
}

inline Status decode_dh16_header(const Dh16HeaderBytes& b,
                                 Dh16Header& out,
                                 const ValidationOptions& opt = {},
                                 std::string* err = nullptr) {
    const uint8_t* p = b.data();
    Dh16Header h{};
    h.magic = detail::read_u32_le(p + 0);
    h.version = detail::read_u32_le(p + 4);
    h.full_vocab = detail::read_u32_le(p + 8);
    h.draft_vocab = detail::read_u32_le(p + 12);
    h.hidden_dim = detail::read_u32_le(p + 16);
    h.pin_special_count = detail::read_u32_le(p + 20);
    h.format = detail::read_u32_le(p + 24);
    h.flags = detail::read_u32_le(p + 28);
    h.weights_per_ring = detail::read_u32_le(p + 32);
    h.rings_per_row = detail::read_u32_le(p + 36);
    h.weight_bytes = detail::read_u64_le(p + 40);
    h.row_scale_bytes = detail::read_u64_le(p + 48);
    h.local_to_global_bytes = detail::read_u64_le(p + 56);
    h.global_to_local_bytes = detail::read_u64_le(p + 64);
    h.bitset_bytes = detail::read_u64_le(p + 72);
    h.reserved = detail::read_u64_le(p + 80);
    h.header_crc32 = detail::read_u32_le(p + kDh16HeaderCrcOffset);
    h.payload_crc32 = detail::read_u32_le(p + kDh16PayloadCrcOffset);
    h.payload_fnv1a64 = detail::read_u64_le(p + kDh16PayloadFnvOffset);

    if (h.magic != kDh16Magic) {
        detail::set_err(err, "DH16: bad magic");
        return Status::BadMagic;
    }
    if (h.version != kDh16Version) {
        detail::set_err(err, "DH16: unsupported version");
        return Status::UnsupportedVersion;
    }
    if (h.header_crc32 != crc32_ieee(p, kDh16HeaderCrcOffset)) {
        detail::set_err(err, "DH16: header CRC32 mismatch");
        return Status::ChecksumMismatch;
    }
    if (h.reserved != 0ull) {
        detail::set_err(err, "DH16: non-zero reserved field");
        return Status::CorruptHeader;
    }
    for (std::size_t i = kDh16PaddingOffset; i < kDh16HeaderSize; ++i) {
        if (p[i] != 0u) {
            detail::set_err(err, "DH16: non-zero header padding");
            return Status::CorruptHeader;
        }
    }
    if ((h.flags & ~kDh16KnownFlagsMask) != 0u) {
        detail::set_err(err, "DH16: unknown header flags");
        return Status::CorruptHeader;
    }
    if (!is_valid_format_code(h.format)) {
        detail::set_err(err, "DH16: unknown weight format");
        return Status::InvalidFormat;
    }

    const WeightFormat fmt = static_cast<WeightFormat>(h.format);
    DraftHead16kView gv{};
    gv.full_vocab = h.full_vocab;
    gv.draft_vocab = h.draft_vocab;
    gv.hidden_dim = h.hidden_dim;
    gv.pin_special_count = h.pin_special_count;
    gv.weights_per_ring = h.weights_per_ring;
    gv.rings_per_row = h.rings_per_row;
    gv.format = fmt;
    if (!detail::view_geometry_ok(gv, opt.require_align_128)) {
        detail::set_err(err, "DH16: inconsistent geometry");
        return Status::InvalidGeometry;
    }

    uint64_t expected_wb = 0ull;
    if (!checked_weight_bytes(fmt, h.draft_vocab, h.hidden_dim, expected_wb) ||
        h.weight_bytes != expected_wb) {
        detail::set_err(err, "DH16: weight_bytes mismatch");
        return Status::InvalidGeometry;
    }
    const bool has_sc = (h.flags & kDh16FlagHasRowScale) != 0u;
    if (has_sc != format_has_row_scale(fmt) ||
        h.row_scale_bytes != row_scale_bytes(fmt, h.draft_vocab)) {
        detail::set_err(err, "DH16: row_scale flag/size mismatch");
        return Status::InvalidGeometry;
    }
    if (h.local_to_global_bytes != local_to_global_bytes(h.draft_vocab)) {
        detail::set_err(err, "DH16: local_to_global_bytes mismatch");
        return Status::InvalidGeometry;
    }
    const bool has_g2l = (h.flags & kDh16FlagHasGlobalToLocal) != 0u;
    const uint64_t expect_g2l = has_g2l ? global_to_local_bytes(h.full_vocab) : 0ull;
    if (h.global_to_local_bytes != expect_g2l) {
        detail::set_err(err, "DH16: global_to_local_bytes mismatch");
        return Status::InvalidGeometry;
    }
    const bool has_bits = (h.flags & kDh16FlagHasBitset) != 0u;
    const uint64_t expect_bits = has_bits ? bitset_bytes(h.full_vocab) : 0ull;
    if (h.bitset_bytes != expect_bits) {
        detail::set_err(err, "DH16: bitset_bytes mismatch");
        return Status::InvalidGeometry;
    }
    if ((h.flags & kDh16FlagAlign128) != 0u && (h.draft_vocab % kAlignRows) != 0u) {
        detail::set_err(err, "DH16: align128 flag set for unaligned draft_vocab");
        return Status::InvalidGeometry;
    }

    uint64_t payload = 0ull;
    uint64_t total_file = 0ull;
    if (!h.checked_payload_bytes(payload) || !checked_add_u64(kDh16HeaderSize, payload, total_file)) {
        detail::set_err(err, "DH16: payload size overflow");
        return Status::InvalidGeometry;
    }
    if (total_file > opt.max_file_bytes) {
        detail::set_err(err, "DH16: file size exceeds max_file_bytes limit");
        return Status::BudgetExceeded;
    }
    if (opt.require_c07_33mib && payload > kC07L3BudgetBytes) {
        detail::set_err(err, "DH16: payload exceeds 33 MiB C07 L3 budget");
        return Status::BudgetExceeded;
    }
    out = h;
    return Status::Ok;
}

inline Status save_dh16_file(const std::filesystem::path& path,
                             const DraftHead16kHostImage& img,
                             const ValidationOptions& opt = {},
                             std::string* err = nullptr) {
    const Status vs = validate_image(img, opt, err);
    if (vs != Status::Ok) return vs;

    Dh16Header h{};
    h.full_vocab = img.full_vocab;
    h.draft_vocab = img.draft_vocab;
    h.hidden_dim = img.hidden_dim;
    h.pin_special_count = img.pin_special_count;
    h.format = static_cast<uint32_t>(img.format);
    h.weights_per_ring = img.weights_per_ring;
    h.rings_per_row = img.rings_per_row;
    h.weight_bytes = img.weight_bytes.size();
    h.row_scale_bytes = static_cast<uint64_t>(img.row_scale.size()) * sizeof(float);
    h.local_to_global_bytes = static_cast<uint64_t>(img.local_to_global.size()) * sizeof(uint32_t);
    h.global_to_local_bytes = static_cast<uint64_t>(img.global_to_local.size()) * sizeof(int32_t);
    h.bitset_bytes = static_cast<uint64_t>(img.draft_head_bits.size()) * sizeof(uint64_t);
    h.flags = 0u;
    if (!img.row_scale.empty()) h.flags |= kDh16FlagHasRowScale;
    if (!img.global_to_local.empty()) h.flags |= kDh16FlagHasGlobalToLocal;
    if (!img.draft_head_bits.empty()) h.flags |= kDh16FlagHasBitset;
    if (opt.require_pinned_specials && img.pin_special_count > 0u) h.flags |= kDh16FlagSpecialPinned;
    if ((img.draft_vocab % kAlignRows) == 0u) h.flags |= kDh16FlagAlign128;

    uint32_t crc = 0xFFFFFFFFu;
    uint64_t fnv = kFnv1a64OffsetBasis;
    auto feed = [&crc, &fnv](const void* data, std::size_t n) noexcept {
        if (n == 0u) return;
        crc = crc32_append(crc, data, n);
        fnv = fnv1a64_append(fnv, data, n);
    };
    feed(img.weight_bytes.data(), static_cast<std::size_t>(h.weight_bytes));
    feed(img.row_scale.data(), static_cast<std::size_t>(h.row_scale_bytes));
    feed(img.local_to_global.data(), static_cast<std::size_t>(h.local_to_global_bytes));
    feed(img.global_to_local.data(), static_cast<std::size_t>(h.global_to_local_bytes));
    feed(img.draft_head_bits.data(), static_cast<std::size_t>(h.bitset_bytes));
    h.payload_crc32 = ~crc;
    h.payload_fnv1a64 = fnv;

    const Dh16HeaderBytes hb = encode_dh16_header(h);
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) {
        detail::set_err(err, "DH16: cannot open file for writing");
        return Status::IoError;
    }
    auto wr = [&f](const void* data, uint64_t n) -> bool {
        if (n == 0ull) return true;
        f.write(static_cast<const char*>(data), static_cast<std::streamsize>(n));
        return static_cast<bool>(f);
    };
    if (!wr(hb.data(), hb.size()) ||
        !wr(img.weight_bytes.data(), h.weight_bytes) ||
        !wr(img.row_scale.data(), h.row_scale_bytes) ||
        !wr(img.local_to_global.data(), h.local_to_global_bytes) ||
        !wr(img.global_to_local.data(), h.global_to_local_bytes) ||
        !wr(img.draft_head_bits.data(), h.bitset_bytes)) {
        detail::set_err(err, "DH16: write failed");
        return Status::IoError;
    }
    f.flush();
    if (!f) {
        detail::set_err(err, "DH16: flush failed");
        return Status::IoError;
    }
    return Status::Ok;
}

inline Status load_dh16_file(const std::filesystem::path& path,
                             DraftHead16kHostImage& out,
                             const ValidationOptions& opt = {},
                             std::string* err = nullptr) {
    out.clear();
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec) || ec) {
        detail::set_err(err, "DH16: path is not a regular file");
        return Status::IoError;
    }
    const uint64_t fsize = std::filesystem::file_size(path, ec);
    if (ec) {
        detail::set_err(err, "DH16: cannot stat file size");
        return Status::IoError;
    }
    if (fsize < kDh16HeaderSize) {
        detail::set_err(err, "DH16: truncated header");
        return Status::TruncatedOrTrailing;
    }
    if (fsize > opt.max_file_bytes) {
        detail::set_err(err, "DH16: file exceeds max_file_bytes");
        return Status::BudgetExceeded;
    }

    std::ifstream f(path, std::ios::binary);
    if (!f) {
        detail::set_err(err, "DH16: cannot open file");
        return Status::IoError;
    }
    Dh16HeaderBytes hb{};
    f.read(reinterpret_cast<char*>(hb.data()), static_cast<std::streamsize>(hb.size()));
    if (f.gcount() != static_cast<std::streamsize>(hb.size())) {
        detail::set_err(err, "DH16: short header read");
        return Status::TruncatedOrTrailing;
    }
    Dh16Header h{};
    const Status hs = decode_dh16_header(hb, h, opt, err);
    if (hs != Status::Ok) return hs;

    uint64_t payload = 0ull;
    uint64_t expected_size = 0ull;
    if (!h.checked_payload_bytes(payload) || !checked_add_u64(kDh16HeaderSize, payload, expected_size) ||
        fsize != expected_size) {
        detail::set_err(err, "DH16: file size mismatch (truncated or trailing bytes)");
        return Status::TruncatedOrTrailing;
    }

    DraftHead16kHostImage img{};
    img.full_vocab = h.full_vocab;
    img.draft_vocab = h.draft_vocab;
    img.hidden_dim = h.hidden_dim;
    img.pin_special_count = h.pin_special_count;
    img.weights_per_ring = h.weights_per_ring;
    img.rings_per_row = h.rings_per_row;
    img.format = static_cast<WeightFormat>(h.format);
    img.weight_bytes.resize(static_cast<std::size_t>(h.weight_bytes));
    img.row_scale.resize(static_cast<std::size_t>(h.row_scale_bytes / sizeof(float)));
    img.local_to_global.resize(static_cast<std::size_t>(h.local_to_global_bytes / sizeof(uint32_t)));
    img.global_to_local.resize(static_cast<std::size_t>(h.global_to_local_bytes / sizeof(int32_t)));
    img.draft_head_bits.resize(static_cast<std::size_t>(h.bitset_bytes / sizeof(uint64_t)));

    uint32_t crc = 0xFFFFFFFFu;
    uint64_t fnv = kFnv1a64OffsetBasis;
    auto rd = [&f, &crc, &fnv](void* dst, uint64_t n) -> bool {
        if (n == 0ull) return true;
        f.read(static_cast<char*>(dst), static_cast<std::streamsize>(n));
        if (f.gcount() != static_cast<std::streamsize>(n)) return false;
        crc = crc32_append(crc, dst, static_cast<std::size_t>(n));
        fnv = fnv1a64_append(fnv, dst, static_cast<std::size_t>(n));
        return true;
    };
    if (!rd(img.weight_bytes.data(), h.weight_bytes) ||
        !rd(img.row_scale.data(), h.row_scale_bytes) ||
        !rd(img.local_to_global.data(), h.local_to_global_bytes) ||
        !rd(img.global_to_local.data(), h.global_to_local_bytes) ||
        !rd(img.draft_head_bits.data(), h.bitset_bytes)) {
        detail::set_err(err, "DH16: truncated payload read");
        return Status::TruncatedOrTrailing;
    }
    if (~crc != h.payload_crc32 || fnv != h.payload_fnv1a64) {
        detail::set_err(err, "DH16: payload checksum mismatch");
        return Status::ChecksumMismatch;
    }

    const Status vs = validate_image(img, opt, err);
    if (vs != Status::Ok) return vs;
    out = std::move(img);
    return Status::Ok;
}

// ============================================================================
// Strict Zero-JsonValue Safetensors Loader (core_v7_draft_head_16k_v1)
// ============================================================================

namespace detail {

class SafetensorsParser {
public:
    struct TensorEntry {
        std::string name{};
        std::string dtype{};
        std::vector<uint64_t> shape{};
        uint64_t begin = 0ull;
        uint64_t end = 0ull;
    };

    struct Metadata {
        bool has_format = false;
        std::string format{};
        bool has_weight_format = false;
        std::string weight_format{};
        bool has_vocab_size = false;
        uint32_t vocab_size = 0u;
        bool has_draft_vocab_size = false;
        uint32_t draft_vocab_size = 0u;
        bool has_pin_special_count = false;
        uint32_t pin_special_count = 0u;
        bool has_hidden_dim = false;
        uint32_t hidden_dim = 0u;
        bool has_weights_per_ring = false;
        uint32_t weights_per_ring = 0u;
        bool has_rings_per_row = false;
        uint32_t rings_per_row = 0u;
    };

    struct Result {
        Metadata meta{};
        std::vector<TensorEntry> tensors{};
    };

    explicit SafetensorsParser(std::string_view json) noexcept : src_(json) {}

    bool parse(Result& out, std::string* err) {
        skip_ws();
        if (!consume('{')) {
            set_err(err, "safetensors: header must start with '{'");
            return false;
        }
        skip_ws();
        if (consume('}')) {
            skip_ws();
            if (pos_ != src_.size()) {
                set_err(err, "safetensors: trailing bytes after header object");
                return false;
            }
            return true;
        }

        std::vector<std::string> seen_keys;
        for (;;) {
            skip_ws();
            std::string key;
            if (!parse_string(key, err)) return false;
            if (std::find(seen_keys.begin(), seen_keys.end(), key) != seen_keys.end()) {
                set_err(err, "safetensors: duplicate top-level key");
                return false;
            }
            seen_keys.push_back(key);
            skip_ws();
            if (!consume(':')) {
                set_err(err, "safetensors: missing ':' after key");
                return false;
            }
            skip_ws();
            if (key == "__metadata__") {
                if (!parse_metadata(out.meta, err)) return false;
            } else {
                TensorEntry entry{};
                entry.name = key;
                if (!parse_tensor_entry(entry, err)) return false;
                out.tensors.push_back(std::move(entry));
            }
            skip_ws();
            if (consume(',')) continue;
            if (consume('}')) break;
            set_err(err, "safetensors: expected ',' or '}'");
            return false;
        }
        skip_ws();
        if (pos_ != src_.size()) {
            set_err(err, "safetensors: trailing bytes after '}'");
            return false;
        }
        return true;
    }

private:
    std::string_view src_;
    std::size_t pos_ = 0u;

    void skip_ws() noexcept {
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos_;
            else break;
        }
    }

    bool consume(char ch) noexcept {
        if (pos_ < src_.size() && src_[pos_] == ch) {
            ++pos_;
            return true;
        }
        return false;
    }

    static bool hex_val(char c, uint32_t& out) noexcept {
        if (c >= '0' && c <= '9') { out = static_cast<uint32_t>(c - '0'); return true; }
        if (c >= 'a' && c <= 'f') { out = 10u + static_cast<uint32_t>(c - 'a'); return true; }
        if (c >= 'A' && c <= 'F') { out = 10u + static_cast<uint32_t>(c - 'A'); return true; }
        return false;
    }

    bool parse_string(std::string& out, std::string* err) {
        out.clear();
        if (!consume('"')) {
            set_err(err, "safetensors: expected string");
            return false;
        }
        while (pos_ < src_.size()) {
            const char c = src_[pos_++];
            if (c == '"') return true;
            if (static_cast<unsigned char>(c) < 0x20u) {
                set_err(err, "safetensors: unescaped control character in string");
                return false;
            }
            if (c == '\\') {
                if (pos_ >= src_.size()) {
                    set_err(err, "safetensors: truncated escape sequence");
                    return false;
                }
                const char e = src_[pos_++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4u > src_.size()) {
                            set_err(err, "safetensors: truncated \\u escape");
                            return false;
                        }
                        uint32_t cp = 0u;
                        for (int i = 0; i < 4; ++i) {
                            uint32_t d = 0u;
                            if (!hex_val(src_[pos_++], d)) {
                                set_err(err, "safetensors: invalid \\u hex digit");
                                return false;
                            }
                            cp = (cp << 4) | d;
                        }
                        if (cp < 0x80u) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800u) {
                            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        } else if (cp >= 0xD800u && cp <= 0xDFFFu) {
                            set_err(err, "safetensors: lone UTF-16 surrogate unsupported");
                            return false;
                        } else {
                            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        }
                        break;
                    }
                    default:
                        set_err(err, "safetensors: invalid string escape");
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        set_err(err, "safetensors: unterminated string");
        return false;
    }

    bool parse_u64(uint64_t& out, std::string* err) {
        if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
            set_err(err, "safetensors: expected non-negative integer");
            return false;
        }
        if (src_[pos_] == '0' && pos_ + 1u < src_.size() &&
            src_[pos_ + 1u] >= '0' && src_[pos_ + 1u] <= '9') {
            set_err(err, "safetensors: leading zero in JSON integer");
            return false;
        }
        uint64_t v = 0ull;
        while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
            const uint64_t d = static_cast<uint64_t>(src_[pos_++] - '0');
            if (v > (std::numeric_limits<uint64_t>::max() - d) / 10ull) {
                set_err(err, "safetensors: integer overflow");
                return false;
            }
            v = v * 10ull + d;
        }
        out = v;
        return true;
    }

    bool parse_metadata(Metadata& meta, std::string* err) {
        if (!consume('{')) {
            set_err(err, "safetensors: __metadata__ must be an object");
            return false;
        }
        skip_ws();
        if (consume('}')) return true;
        std::vector<std::string> seen;
        for (;;) {
            skip_ws();
            std::string k;
            if (!parse_string(k, err)) return false;
            if (std::find(seen.begin(), seen.end(), k) != seen.end()) {
                set_err(err, "safetensors: duplicate __metadata__ key");
                return false;
            }
            seen.push_back(k);
            skip_ws();
            if (!consume(':')) {
                set_err(err, "safetensors: missing ':' in __metadata__");
                return false;
            }
            skip_ws();
            std::string val;
            if (!parse_string(val, err)) return false;
            if (k == "format") {
                meta.has_format = true;
                meta.format = val;
            } else if (k == "weight_format") {
                meta.has_weight_format = true;
                meta.weight_format = val;
            } else if (k == "vocab_size") {
                if (!parse_u32_decimal(val, meta.vocab_size)) {
                    set_err(err, "safetensors: invalid vocab_size metadata");
                    return false;
                }
                meta.has_vocab_size = true;
            } else if (k == "draft_vocab_size") {
                if (!parse_u32_decimal(val, meta.draft_vocab_size)) {
                    set_err(err, "safetensors: invalid draft_vocab_size metadata");
                    return false;
                }
                meta.has_draft_vocab_size = true;
            } else if (k == "pin_special_count") {
                if (!parse_u32_decimal(val, meta.pin_special_count)) {
                    set_err(err, "safetensors: invalid pin_special_count metadata");
                    return false;
                }
                meta.has_pin_special_count = true;
            } else if (k == "hidden_dim") {
                if (!parse_u32_decimal(val, meta.hidden_dim)) {
                    set_err(err, "safetensors: invalid hidden_dim metadata");
                    return false;
                }
                meta.has_hidden_dim = true;
            } else if (k == "weights_per_ring") {
                if (!parse_u32_decimal(val, meta.weights_per_ring)) {
                    set_err(err, "safetensors: invalid weights_per_ring metadata");
                    return false;
                }
                meta.has_weights_per_ring = true;
            } else if (k == "rings_per_row") {
                if (!parse_u32_decimal(val, meta.rings_per_row)) {
                    set_err(err, "safetensors: invalid rings_per_row metadata");
                    return false;
                }
                meta.has_rings_per_row = true;
            }
            skip_ws();
            if (consume(',')) continue;
            if (consume('}')) return true;
            set_err(err, "safetensors: expected ',' or '}' in __metadata__");
            return false;
        }
    }

    bool parse_tensor_entry(TensorEntry& e, std::string* err) {
        if (!consume('{')) {
            set_err(err, "safetensors: tensor entry must be an object");
            return false;
        }
        bool has_dtype = false;
        bool has_shape = false;
        bool has_offsets = false;
        for (;;) {
            skip_ws();
            std::string field;
            if (!parse_string(field, err)) return false;
            skip_ws();
            if (!consume(':')) {
                set_err(err, "safetensors: missing ':' in tensor entry");
                return false;
            }
            skip_ws();
            if (field == "dtype") {
                if (has_dtype) { set_err(err, "safetensors: duplicate dtype"); return false; }
                if (!parse_string(e.dtype, err)) return false;
                has_dtype = true;
            } else if (field == "shape") {
                if (has_shape) { set_err(err, "safetensors: duplicate shape"); return false; }
                if (!consume('[')) { set_err(err, "safetensors: shape must be array"); return false; }
                skip_ws();
                if (!consume(']')) {
                    for (;;) {
                        skip_ws();
                        uint64_t dim = 0ull;
                        if (!parse_u64(dim, err)) return false;
                        e.shape.push_back(dim);
                        if (e.shape.size() > 8u) {
                            set_err(err, "safetensors: tensor rank > 8 unsupported");
                            return false;
                        }
                        skip_ws();
                        if (consume(',')) continue;
                        if (consume(']')) break;
                        set_err(err, "safetensors: expected ',' or ']' in shape");
                        return false;
                    }
                }
                has_shape = true;
            } else if (field == "data_offsets") {
                if (has_offsets) { set_err(err, "safetensors: duplicate data_offsets"); return false; }
                if (!consume('[')) { set_err(err, "safetensors: data_offsets must be array"); return false; }
                skip_ws();
                if (!parse_u64(e.begin, err)) return false;
                skip_ws();
                if (!consume(',')) { set_err(err, "safetensors: expected ',' in data_offsets"); return false; }
                skip_ws();
                if (!parse_u64(e.end, err)) return false;
                skip_ws();
                if (!consume(']')) { set_err(err, "safetensors: expected ']' in data_offsets"); return false; }
                has_offsets = true;
            } else {
                set_err(err, "safetensors: unknown field inside tensor entry");
                return false;
            }
            skip_ws();
            if (consume(',')) continue;
            if (consume('}')) break;
            set_err(err, "safetensors: expected ',' or '}' in tensor entry");
            return false;
        }
        if (!has_dtype || !has_shape || !has_offsets) {
            set_err(err, "safetensors: tensor entry missing dtype/shape/data_offsets");
            return false;
        }
        if (e.begin > e.end) {
            set_err(err, "safetensors: tensor data_offsets begin > end");
            return false;
        }
        return true;
    }
};

inline bool infer_exl3_format_from_row_words(uint64_t row_words,
                                             uint32_t hidden_dim,
                                             WeightFormat& out_fmt,
                                             uint32_t& out_wpr_w,
                                             uint32_t& out_rings) noexcept {
    const uint32_t wpr_w = exl3_weights_per_ring(hidden_dim);
    if (wpr_w == 0u) return false;
    const uint32_t rings = hidden_dim / wpr_w;
    for (WeightFormat cand : {WeightFormat::Exl3_6b, WeightFormat::Exl3_5b, WeightFormat::Exl3_4b}) {
        const uint32_t ww = exl3_words_per_ring(cand, wpr_w);
        uint64_t expect_words = 0ull;
        if (ww != 0u && checked_mul_u64(rings, ww, expect_words) && expect_words == row_words) {
            out_fmt = cand;
            out_wpr_w = wpr_w;
            out_rings = rings;
            return true;
        }
    }
    return false;
}

}  // namespace detail

inline Status load_draft_head_safetensors_bytes(const uint8_t* data,
                                                std::size_t size,
                                                DraftHead16kHostImage& out,
                                                const ValidationOptions& opt = {},
                                                std::string* err = nullptr) {
    out.clear();
    if (data == nullptr || size < 8u) {
        detail::set_err(err, "safetensors: truncated file (< 8 bytes)");
        return Status::TruncatedOrTrailing;
    }
    if (static_cast<uint64_t>(size) > opt.max_file_bytes) {
        detail::set_err(err, "safetensors: file exceeds max_file_bytes");
        return Status::BudgetExceeded;
    }
    const uint64_t header_len = detail::read_u64_le(data);
    if (header_len == 0ull || header_len > kMaxSafetensorsHeaderBytes) {
        detail::set_err(err, "safetensors: invalid header length");
        return Status::CorruptHeader;
    }
    uint64_t data_start = 0ull;
    if (!checked_add_u64(8ull, header_len, data_start) || data_start > static_cast<uint64_t>(size)) {
        detail::set_err(err, "safetensors: header extends past EOF");
        return Status::TruncatedOrTrailing;
    }
    const uint64_t payload_size = static_cast<uint64_t>(size) - data_start;
    const std::string_view header_json(reinterpret_cast<const char*>(data + 8u),
                                       static_cast<std::size_t>(header_len));
    detail::SafetensorsParser parser(header_json);
    detail::SafetensorsParser::Result parsed{};
    if (!parser.parse(parsed, err)) return Status::CorruptHeader;

    // Strict metadata check when present.
    if (parsed.meta.has_format && parsed.meta.format != kSafetensorsFormat) {
        detail::set_err(err, "safetensors: unexpected metadata format string");
        return Status::InvalidFormat;
    }

    // Check tensor spans: bounds, non-overlap, no trailing bytes, exact lookup.
    struct Span { uint64_t begin; uint64_t end; };
    std::vector<Span> spans;
    spans.reserve(parsed.tensors.size());

    const detail::SafetensorsParser::TensorEntry* t_weight = nullptr;
    const detail::SafetensorsParser::TensorEntry* t_scale = nullptr;
    const detail::SafetensorsParser::TensorEntry* t_l2g = nullptr;
    const detail::SafetensorsParser::TensorEntry* t_g2l = nullptr;
    const detail::SafetensorsParser::TensorEntry* t_bits = nullptr;

    for (const auto& t : parsed.tensors) {
        if (t.end > payload_size) {
            detail::set_err(err, "safetensors: tensor offset exceeds payload");
            return Status::TruncatedOrTrailing;
        }
        spans.push_back(Span{t.begin, t.end});
        if (t.name == kKeyWeight) {
            t_weight = &t;
        } else if (t.name == kKeyRowScale) {
            t_scale = &t;
        } else if (t.name == kKeyNewToFullId || t.name == kKeyLocalToGlobal) {
            if (t_l2g != nullptr) {
                detail::set_err(err, "safetensors: duplicate local_to_global / new_to_full_id");
                return Status::TensorMismatch;
            }
            t_l2g = &t;
        } else if (t.name == kKeyFullToDraftId || t.name == kKeyGlobalToLocal) {
            if (t_g2l != nullptr) {
                detail::set_err(err, "safetensors: duplicate global_to_local / full_to_draft_id");
                return Status::TensorMismatch;
            }
            t_g2l = &t;
        } else if (t.name == kKeyDraftHeadBits) {
            t_bits = &t;
        } else if (!opt.allow_extra_safetensors_keys) {
            detail::set_err(err, "safetensors: unexpected extra tensor key");
            return Status::TensorMismatch;
        }
    }

    std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) noexcept {
        return a.begin < b.begin;
    });
    for (std::size_t i = 1u; i < spans.size(); ++i) {
        if (spans[i].begin < spans[i - 1u].end) {
            detail::set_err(err, "safetensors: overlapping tensor byte ranges");
            return Status::CorruptHeader;
        }
    }
    if (!opt.allow_extra_safetensors_keys) {
        if (!spans.empty() && (spans.front().begin != 0ull || spans.back().end != payload_size)) {
            detail::set_err(err, "safetensors: unindexed gap or trailing payload bytes");
            return Status::TruncatedOrTrailing;
        }
        for (std::size_t i = 1u; i < spans.size(); ++i) {
            if (spans[i].begin != spans[i - 1u].end) {
                detail::set_err(err, "safetensors: unindexed gap between tensors");
                return Status::CorruptHeader;
            }
        }
    }

    if (t_weight == nullptr || t_l2g == nullptr) {
        detail::set_err(err, "safetensors: missing required weight or local_to_global tensor");
        return Status::TensorMissing;
    }
    if (opt.require_global_to_local && t_g2l == nullptr) {
        detail::set_err(err, "safetensors: missing required global_to_local tensor");
        return Status::TensorMissing;
    }
    if (opt.require_bitset && t_bits == nullptr) {
        detail::set_err(err, "safetensors: missing required draft_head_bits tensor");
        return Status::TensorMissing;
    }

    if (t_weight->shape.size() != 2u || t_weight->shape[0] == 0ull ||
        t_weight->shape[0] > std::numeric_limits<uint32_t>::max() ||
        t_weight->shape[1] == 0ull ||
        t_weight->shape[1] > std::numeric_limits<uint32_t>::max()) {
        detail::set_err(err, "safetensors: weight shape must be non-empty 2-D");
        return Status::InvalidGeometry;
    }
    if (t_l2g->dtype != "U32" || t_l2g->shape.size() != 1u ||
        t_l2g->shape[0] != t_weight->shape[0]) {
        detail::set_err(err, "safetensors: local_to_global dtype/shape mismatch");
        return Status::TensorMismatch;
    }

    const uint32_t draft_vocab = static_cast<uint32_t>(t_weight->shape[0]);
    if (t_l2g->end - t_l2g->begin != local_to_global_bytes(draft_vocab)) {
        detail::set_err(err, "safetensors: local_to_global byte length mismatch");
        return Status::TensorMismatch;
    }

    uint32_t full_vocab = 0u;
    if (t_g2l != nullptr) {
        if (t_g2l->dtype != "I32" || t_g2l->shape.size() != 1u ||
            t_g2l->shape[0] == 0ull || t_g2l->shape[0] > std::numeric_limits<uint32_t>::max()) {
            detail::set_err(err, "safetensors: global_to_local dtype/shape mismatch");
            return Status::TensorMismatch;
        }
        full_vocab = static_cast<uint32_t>(t_g2l->shape[0]);
        if (t_g2l->end - t_g2l->begin != global_to_local_bytes(full_vocab)) {
            detail::set_err(err, "safetensors: global_to_local byte length mismatch");
            return Status::TensorMismatch;
        }
    } else if (parsed.meta.has_vocab_size) {
        full_vocab = parsed.meta.vocab_size;
    } else {
        detail::set_err(err, "safetensors: cannot determine full_vocab without global_to_local or metadata");
        return Status::InvalidGeometry;
    }
    if (parsed.meta.has_vocab_size && parsed.meta.vocab_size != full_vocab) {
        detail::set_err(err, "safetensors: vocab_size metadata disagrees with global_to_local");
        return Status::TensorMismatch;
    }
    if (parsed.meta.has_draft_vocab_size && parsed.meta.draft_vocab_size != draft_vocab) {
        detail::set_err(err, "safetensors: draft_vocab_size metadata disagrees with weight shape");
        return Status::TensorMismatch;
    }

    if (t_bits != nullptr) {
        if (t_bits->dtype != "U64" || t_bits->shape.size() != 1u ||
            t_bits->shape[0] != bitset_words(full_vocab) ||
            t_bits->end - t_bits->begin != bitset_bytes(full_vocab)) {
            detail::set_err(err, "safetensors: draft_head_bits dtype/shape/bytes mismatch");
            return Status::TensorMismatch;
        }
    }

    // Resolve weight format and hidden_dim.
    WeightFormat fmt = WeightFormat::Bf16;
    uint32_t hidden_dim = 0u;
    uint32_t wpr_w = 0u;
    uint32_t rings = 0u;
    if (t_weight->dtype == "BF16") {
        fmt = WeightFormat::Bf16;
        hidden_dim = static_cast<uint32_t>(t_weight->shape[1]);
    } else if (t_weight->dtype == "F16") {
        fmt = WeightFormat::Fp16;
        hidden_dim = static_cast<uint32_t>(t_weight->shape[1]);
    } else if (t_weight->dtype == "I8") {
        fmt = WeightFormat::Int8;
        hidden_dim = static_cast<uint32_t>(t_weight->shape[1]);
    } else if (t_weight->dtype == "F8_E4M3") {
        fmt = WeightFormat::Fp8E4M3;
        hidden_dim = static_cast<uint32_t>(t_weight->shape[1]);
    } else if (t_weight->dtype == "F8_E5M2") {
        fmt = WeightFormat::Fp8E5M2;
        hidden_dim = static_cast<uint32_t>(t_weight->shape[1]);
    } else if (t_weight->dtype == "U32") {
        if (!parsed.meta.has_hidden_dim || parsed.meta.hidden_dim == 0u) {
            detail::set_err(err, "safetensors: EXL3 U32 tensor requires hidden_dim metadata");
            return Status::InvalidFormat;
        }
        hidden_dim = parsed.meta.hidden_dim;
        if (!detail::infer_exl3_format_from_row_words(t_weight->shape[1], hidden_dim, fmt, wpr_w, rings)) {
            detail::set_err(err, "safetensors: EXL3 U32 shape incompatible with hidden_dim");
            return Status::InvalidGeometry;
        }
        if (parsed.meta.has_weights_per_ring && parsed.meta.weights_per_ring != wpr_w) {
            detail::set_err(err, "safetensors: weights_per_ring metadata mismatch");
            return Status::TensorMismatch;
        }
        if (parsed.meta.has_rings_per_row && parsed.meta.rings_per_row != rings) {
            detail::set_err(err, "safetensors: rings_per_row metadata mismatch");
            return Status::TensorMismatch;
        }
    } else {
        detail::set_err(err, "safetensors: unsupported weight dtype");
        return Status::InvalidFormat;
    }

    if (parsed.meta.has_hidden_dim && parsed.meta.hidden_dim != hidden_dim) {
        detail::set_err(err, "safetensors: hidden_dim metadata disagrees with weight shape");
        return Status::TensorMismatch;
    }
    if (parsed.meta.has_weight_format) {
        WeightFormat meta_fmt = WeightFormat::Bf16;
        if (!parse_format_name(parsed.meta.weight_format, meta_fmt) || meta_fmt != fmt) {
            detail::set_err(err, "safetensors: weight_format metadata disagrees with weight tensor");
            return Status::InvalidFormat;
        }
    }

    uint64_t expect_wb = 0ull;
    if (!checked_weight_bytes(fmt, draft_vocab, hidden_dim, expect_wb) ||
        t_weight->end - t_weight->begin != expect_wb) {
        detail::set_err(err, "safetensors: weight tensor byte length mismatch");
        return Status::TensorMismatch;
    }

    if (format_has_row_scale(fmt)) {
        if (t_scale == nullptr) {
            detail::set_err(err, "safetensors: missing row_scale tensor for quantized format");
            return Status::TensorMissing;
        }
        if (t_scale->dtype != "F32" || t_scale->shape.size() != 1u ||
            t_scale->shape[0] != draft_vocab ||
            t_scale->end - t_scale->begin != row_scale_bytes(fmt, draft_vocab)) {
            detail::set_err(err, "safetensors: row_scale dtype/shape/bytes mismatch");
            return Status::TensorMismatch;
        }
    } else if (t_scale != nullptr) {
        detail::set_err(err, "safetensors: unexpected row_scale for unquantized format");
        return Status::TensorMismatch;
    }

    const uint32_t pin_count = parsed.meta.has_pin_special_count
                                   ? parsed.meta.pin_special_count
                                   : (opt.require_pinned_specials && draft_vocab >= kSpecialPinCount
                                          ? kSpecialPinCount
                                          : 0u);
    if (pin_count > draft_vocab) {
        detail::set_err(err, "safetensors: pin_special_count exceeds draft_vocab");
        return Status::InvalidGeometry;
    }

    const uint8_t* payload = data + data_start;
    DraftHead16kHostImage img{};
    img.full_vocab = full_vocab;
    img.draft_vocab = draft_vocab;
    img.hidden_dim = hidden_dim;
    img.pin_special_count = pin_count;
    img.weights_per_ring = wpr_w;
    img.rings_per_row = rings;
    img.format = fmt;

    img.weight_bytes.resize(static_cast<std::size_t>(expect_wb));
    std::memcpy(img.weight_bytes.data(), payload + t_weight->begin, img.weight_bytes.size());

    if (t_scale != nullptr) {
        img.row_scale.resize(draft_vocab);
        for (uint32_t i = 0u; i < draft_vocab; ++i) {
            img.row_scale[i] = detail::read_f32_le(payload + t_scale->begin + i * 4u);
        }
    }

    img.local_to_global.resize(draft_vocab);
    for (uint32_t i = 0u; i < draft_vocab; ++i) {
        img.local_to_global[i] = detail::read_u32_le(payload + t_l2g->begin + i * 4u);
    }

    if (t_g2l != nullptr) {
        img.global_to_local.resize(full_vocab);
        for (uint32_t i = 0u; i < full_vocab; ++i) {
            img.global_to_local[i] = detail::read_i32_le(payload + t_g2l->begin + i * 4u);
        }
    }

    if (t_bits != nullptr) {
        const std::size_t nw = static_cast<std::size_t>(bitset_words(full_vocab));
        img.draft_head_bits.resize(nw);
        for (std::size_t i = 0u; i < nw; ++i) {
            img.draft_head_bits[i] = detail::read_u64_le(payload + t_bits->begin + i * 8u);
        }
    }

    const Status vs = validate_image(img, opt, err);
    if (vs != Status::Ok) return vs;
    out = std::move(img);
    return Status::Ok;
}

inline Status load_draft_head_safetensors_file(const std::filesystem::path& path,
                                               DraftHead16kHostImage& out,
                                               const ValidationOptions& opt = {},
                                               std::string* err = nullptr) {
    out.clear();
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec) || ec) {
        detail::set_err(err, "safetensors: path is not a regular file");
        return Status::IoError;
    }
    const uint64_t fsize = std::filesystem::file_size(path, ec);
    if (ec) {
        detail::set_err(err, "safetensors: cannot stat file size");
        return Status::IoError;
    }
    if (fsize < 8ull) {
        detail::set_err(err, "safetensors: truncated file");
        return Status::TruncatedOrTrailing;
    }
    if (fsize > opt.max_file_bytes) {
        detail::set_err(err, "safetensors: file exceeds max_file_bytes");
        return Status::BudgetExceeded;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        detail::set_err(err, "safetensors: cannot open file");
        return Status::IoError;
    }
    std::vector<uint8_t> raw(static_cast<std::size_t>(fsize));
    f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    if (f.gcount() != static_cast<std::streamsize>(raw.size())) {
        detail::set_err(err, "safetensors: short file read");
        return Status::TruncatedOrTrailing;
    }
    return load_draft_head_safetensors_bytes(raw.data(), raw.size(), out, opt, err);
}

// ============================================================================
// Hot-Path Zero-Allocation Mapping & TV=0 Lossless Verification Helpers
// ============================================================================

DRAFT_HEAD_16K_HD inline uint32_t map_local_to_global(uint32_t local_id,
                                                      const uint32_t* local_to_global,
                                                      uint32_t draft_vocab) noexcept {
    if (local_to_global == nullptr || local_id >= draft_vocab) return kInvalidGlobalId;
    return local_to_global[local_id];
}

DRAFT_HEAD_16K_HD inline int32_t map_global_to_local(uint32_t global_id,
                                                     const int32_t* global_to_local,
                                                     uint32_t full_vocab) noexcept {
    if (global_to_local == nullptr || global_id >= full_vocab) return kOovLocalId;
    return global_to_local[global_id];
}

DRAFT_HEAD_16K_HD inline bool is_in_draft_head(uint32_t global_id,
                                               const uint64_t* draft_head_bits,
                                               uint32_t full_vocab) noexcept {
    if (draft_head_bits == nullptr || global_id >= full_vocab) return false;
    return ((draft_head_bits[global_id >> 6] >> (global_id & 63u)) & 1ull) != 0ull;
}

inline bool scatter_draft_probs_to_full(const double* q_local,
                                        const uint32_t* local_to_global,
                                        uint32_t draft_vocab,
                                        double* q_full_out,
                                        uint32_t full_vocab) noexcept {
    if (q_local == nullptr || local_to_global == nullptr || q_full_out == nullptr ||
        draft_vocab == 0u || full_vocab == 0u || draft_vocab > full_vocab) {
        return false;
    }
    std::fill_n(q_full_out, full_vocab, 0.0);
    for (uint32_t i = 0u; i < draft_vocab; ++i) {
        const uint32_t gid = local_to_global[i];
        const double q = q_local[i];
        if (gid >= full_vocab || !std::isfinite(q) || q < 0.0) return false;
        if (q_full_out[gid] != 0.0) return false;  // catch duplicate mapping on hot path
        q_full_out[gid] = q;
    }
    return true;
}

inline double total_variation_distance(const double* a,
                                       const double* b,
                                       std::size_t n) noexcept {
    if (a == nullptr || b == nullptr) return std::numeric_limits<double>::quiet_NaN();
    double sum_abs = 0.0;
    for (std::size_t i = 0u; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        sum_abs += std::fabs(a[i] - b[i]);
    }
    return 0.5 * sum_abs;
}

struct Tv0VerificationResult {
    double tv_distance = 0.0;
    double max_abs_error = 0.0;
    double oov_target_mass = 0.0;
    double oov_emitted_mass = 0.0;
    double oov_max_abs_error = 0.0;
    double expected_accept_rate = 0.0;
    double expected_reject_rate = 0.0;
    bool exact_lossless = false;
};

// Exact analytic proof of TV=0 speculative verification with zero heap allocs:
//   out(g) = min(p(g), q(g)) + max(p(g) - q(g), 0) == p(g), where q(g) = 0 on OOV.
inline bool verify_tv0_lossless_analytic(const double* p_full,
                                         const double* q_local,
                                         const uint32_t* local_to_global,
                                         const int32_t* global_to_local,
                                         uint32_t draft_vocab,
                                         uint32_t full_vocab,
                                         Tv0VerificationResult& out,
                                         double tol = 1e-12) noexcept {
    out = Tv0VerificationResult{};
    if (p_full == nullptr || q_local == nullptr || local_to_global == nullptr ||
        global_to_local == nullptr || draft_vocab == 0u || full_vocab == 0u ||
        draft_vocab > full_vocab || !std::isfinite(tol) || tol < 0.0) {
        return false;
    }

    double p_sum = 0.0;
    for (uint32_t g = 0u; g < full_vocab; ++g) {
        const double p = p_full[g];
        if (!std::isfinite(p) || p < 0.0) return false;
        p_sum += p;
    }
    double q_sum = 0.0;
    for (uint32_t i = 0u; i < draft_vocab; ++i) {
        const uint32_t gid = local_to_global[i];
        const double q = q_local[i];
        if (gid >= full_vocab || global_to_local[gid] != static_cast<int32_t>(i)) return false;
        if (!std::isfinite(q) || q < 0.0) return false;
        q_sum += q;
    }
    if (!(p_sum > 0.0) || !(q_sum > 0.0)) return false;

    double tv_sum = 0.0;
    for (uint32_t g = 0u; g < full_vocab; ++g) {
        const double p = p_full[g] / p_sum;
        const int32_t lid = global_to_local[g];
        double q = 0.0;
        if (lid >= 0) {
            if (static_cast<uint32_t>(lid) >= draft_vocab ||
                local_to_global[static_cast<uint32_t>(lid)] != g) {
                return false;
            }
            q = q_local[static_cast<uint32_t>(lid)] / q_sum;
        } else if (lid != kOovLocalId) {
            return false;
        }
        const double acc = (p < q) ? p : q;
        const double res = (p > q) ? (p - q) : 0.0;
        const double emitted = acc + res;
        const double err = std::fabs(emitted - p);
        tv_sum += err;
        if (err > out.max_abs_error) out.max_abs_error = err;
        out.expected_accept_rate += acc;
        out.expected_reject_rate += res;
        if (lid == kOovLocalId) {
            out.oov_target_mass += p;
            out.oov_emitted_mass += emitted;
            if (err > out.oov_max_abs_error) out.oov_max_abs_error = err;
        }
    }
    out.tv_distance = 0.5 * tv_sum;
    out.exact_lossless = (out.tv_distance <= tol && out.max_abs_error <= tol &&
                          out.oov_max_abs_error <= tol);
    return true;
}

DRAFT_HEAD_16K_HD inline double accept_probability(double p_tok, double q_tok) noexcept {
    if (!std::isfinite(p_tok) || !std::isfinite(q_tok) || p_tok <= 0.0 || q_tok <= 0.0) {
        return 0.0;
    }
    const double r = p_tok / q_tok;
    return (r < 1.0) ? r : 1.0;
}

// Writes normalized residual distribution (p - q)_+ / Z into residual_out[full_vocab].
// Returns false if inputs are invalid or residual mass is 0 (meaning q == p).
inline bool compute_residual_probs(const double* p_full,
                                   const double* q_local,
                                   const uint32_t* local_to_global,
                                   const int32_t* global_to_local,
                                   uint32_t draft_vocab,
                                   uint32_t full_vocab,
                                   double* residual_out,
                                   double* residual_mass_out = nullptr) noexcept {
    if (p_full == nullptr || q_local == nullptr || local_to_global == nullptr ||
        global_to_local == nullptr || residual_out == nullptr ||
        draft_vocab == 0u || full_vocab == 0u || draft_vocab > full_vocab) {
        return false;
    }
    double p_sum = 0.0;
    for (uint32_t g = 0u; g < full_vocab; ++g) {
        if (!std::isfinite(p_full[g]) || p_full[g] < 0.0) return false;
        p_sum += p_full[g];
    }
    double q_sum = 0.0;
    for (uint32_t i = 0u; i < draft_vocab; ++i) {
        if (!std::isfinite(q_local[i]) || q_local[i] < 0.0) return false;
        q_sum += q_local[i];
    }
    if (!(p_sum > 0.0) || !(q_sum > 0.0)) return false;

    double z = 0.0;
    for (uint32_t g = 0u; g < full_vocab; ++g) {
        const double p = p_full[g] / p_sum;
        const int32_t lid = global_to_local[g];
        double q = 0.0;
        if (lid >= 0) {
            if (static_cast<uint32_t>(lid) >= draft_vocab ||
                local_to_global[static_cast<uint32_t>(lid)] != g) {
                return false;
            }
            q = q_local[static_cast<uint32_t>(lid)] / q_sum;
        } else if (lid != kOovLocalId) {
            return false;
        }
        const double r = (p > q) ? (p - q) : 0.0;
        residual_out[g] = r;
        z += r;
    }
    if (residual_mass_out != nullptr) *residual_mass_out = z;
    if (!(z > 0.0)) return false;
    const double inv_z = 1.0 / z;
    for (uint32_t g = 0u; g < full_vocab; ++g) {
        residual_out[g] *= inv_z;
    }
    return true;
}

// Single-step exact rejection-sampling verifier (zero heap allocs).
// Given a drafted local_id and uniform variates u_accept, u_residual in [0, 1),
// returns the verified global token ID via *out_global_id (and *accepted_out).
inline bool sample_verified_token(const double* p_full,
                                  const double* q_local,
                                  const uint32_t* local_to_global,
                                  const int32_t* global_to_local,
                                  uint32_t draft_vocab,
                                  uint32_t full_vocab,
                                  uint32_t drafted_local_id,
                                  double u_accept,
                                  double u_residual,
                                  uint32_t* out_global_id,
                                  bool* accepted_out = nullptr) noexcept {
    if (p_full == nullptr || q_local == nullptr || local_to_global == nullptr ||
        global_to_local == nullptr || out_global_id == nullptr ||
        drafted_local_id >= draft_vocab || draft_vocab > full_vocab) {
        return false;
    }
    if (!std::isfinite(u_accept) || u_accept < 0.0 || u_accept >= 1.0 ||
        !std::isfinite(u_residual) || u_residual < 0.0 || u_residual >= 1.0) {
        return false;
    }
    double p_sum = 0.0;
    for (uint32_t g = 0u; g < full_vocab; ++g) {
        if (!std::isfinite(p_full[g]) || p_full[g] < 0.0) return false;
        p_sum += p_full[g];
    }
    double q_sum = 0.0;
    for (uint32_t i = 0u; i < draft_vocab; ++i) {
        if (!std::isfinite(q_local[i]) || q_local[i] < 0.0) return false;
        q_sum += q_local[i];
    }
    if (!(p_sum > 0.0) || !(q_sum > 0.0)) return false;

    const uint32_t gid = local_to_global[drafted_local_id];
    if (gid >= full_vocab || global_to_local[gid] != static_cast<int32_t>(drafted_local_id)) {
        return false;
    }
    const double p_tok = p_full[gid] / p_sum;
    const double q_tok = q_local[drafted_local_id] / q_sum;
    if (u_accept < accept_probability(p_tok, q_tok)) {
        *out_global_id = gid;
        if (accepted_out != nullptr) *accepted_out = true;
        return true;
    }

    // Rejected: sample directly from residual (p - q)_+ with zero scratch buffer.
    double z = 0.0;
    for (uint32_t g = 0u; g < full_vocab; ++g) {
        const double p = p_full[g] / p_sum;
        const int32_t lid = global_to_local[g];
        double q = 0.0;
        if (lid >= 0) {
            if (static_cast<uint32_t>(lid) >= draft_vocab ||
                local_to_global[static_cast<uint32_t>(lid)] != g) {
                return false;
            }
            q = q_local[static_cast<uint32_t>(lid)] / q_sum;
        } else if (lid != kOovLocalId) {
            return false;
        }
        if (p > q) z += (p - q);
    }
    if (!(z > 0.0)) return false;

    const double target_cdf = u_residual * z;
    double cdf = 0.0;
    uint32_t last_nonzero = gid;
    for (uint32_t g = 0u; g < full_vocab; ++g) {
        const double p = p_full[g] / p_sum;
        const int32_t lid = global_to_local[g];
        const double q = (lid >= 0) ? (q_local[static_cast<uint32_t>(lid)] / q_sum) : 0.0;
        const double r = (p > q) ? (p - q) : 0.0;
        if (r > 0.0) {
            last_nonzero = g;
            cdf += r;
            if (target_cdf < cdf) {
                *out_global_id = g;
                if (accepted_out != nullptr) *accepted_out = false;
                return true;
            }
        }
    }
    *out_global_id = last_nonzero;
    if (accepted_out != nullptr) *accepted_out = false;
    return true;
}

// ============================================================================
// Hot-Path Zero-Allocation CPU Reference Matvec, Softmax & Argmax/Top-K Scorer
// ============================================================================

struct ScoredToken {
    uint32_t local_id = 0u;
    uint32_t global_id = 0u;
    float logit = 0.0f;
};

namespace detail {

inline double dot_row_fp64(const DraftHead16kView& v,
                           uint32_t row,
                           const float* hidden_in,
                           bool& ok) noexcept {
    const auto* base = static_cast<const uint8_t*>(v.weights);
    double acc = 0.0;
    switch (v.format) {
        case WeightFormat::Bf16: {
            const uint64_t off = static_cast<uint64_t>(row) * v.hidden_dim * 2u;
            for (uint32_t d = 0u; d < v.hidden_dim; ++d) {
                const uint16_t bits = read_u16_le(base + off + d * 2u);
                if (!bf16_is_finite(bits)) { ok = false; return 0.0; }
                acc = std::fma(static_cast<double>(bf16_to_f32(bits)),
                               static_cast<double>(hidden_in[d]), acc);
            }
            return acc;
        }
        case WeightFormat::Fp16: {
            const uint64_t off = static_cast<uint64_t>(row) * v.hidden_dim * 2u;
            for (uint32_t d = 0u; d < v.hidden_dim; ++d) {
                const uint16_t bits = read_u16_le(base + off + d * 2u);
                if (!f16_is_finite(bits)) { ok = false; return 0.0; }
                acc = std::fma(static_cast<double>(f16_to_f32(bits)),
                               static_cast<double>(hidden_in[d]), acc);
            }
            return acc;
        }
        case WeightFormat::Int8: {
            const float sc = v.row_scale[row];
            if (!std::isfinite(sc)) { ok = false; return 0.0; }
            const uint64_t off = static_cast<uint64_t>(row) * v.hidden_dim;
            for (uint32_t d = 0u; d < v.hidden_dim; ++d) {
                const int8_t q = static_cast<int8_t>(base[off + d]);
                acc = std::fma(static_cast<double>(q), static_cast<double>(hidden_in[d]), acc);
            }
            return acc * static_cast<double>(sc);
        }
        case WeightFormat::Fp8E4M3: {
            const float sc = v.row_scale[row];
            if (!std::isfinite(sc)) { ok = false; return 0.0; }
            const uint64_t off = static_cast<uint64_t>(row) * v.hidden_dim;
            for (uint32_t d = 0u; d < v.hidden_dim; ++d) {
                const uint8_t bits = base[off + d];
                if (!fp8_e4m3fn_is_finite(bits)) { ok = false; return 0.0; }
                acc = std::fma(static_cast<double>(fp8_e4m3fn_to_f32(bits)),
                               static_cast<double>(hidden_in[d]), acc);
            }
            return acc * static_cast<double>(sc);
        }
        case WeightFormat::Fp8E5M2: {
            const float sc = v.row_scale[row];
            if (!std::isfinite(sc)) { ok = false; return 0.0; }
            const uint64_t off = static_cast<uint64_t>(row) * v.hidden_dim;
            for (uint32_t d = 0u; d < v.hidden_dim; ++d) {
                const uint8_t bits = base[off + d];
                if (!fp8_e5m2_is_finite(bits)) { ok = false; return 0.0; }
                acc = std::fma(static_cast<double>(fp8_e5m2_to_f32(bits)),
                               static_cast<double>(hidden_in[d]), acc);
            }
            return acc * static_cast<double>(sc);
        }
        case WeightFormat::Exl3_6b:
        case WeightFormat::Exl3_5b:
        case WeightFormat::Exl3_4b: {
            const float sc = v.row_scale[row];
            if (!std::isfinite(sc)) { ok = false; return 0.0; }
            const uint32_t bpw = format_bits_per_weight(v.format);
            const uint32_t wpr_w = v.weights_per_ring;
            const uint32_t wpr_words = exl3_words_per_ring(v.format, wpr_w);
            const uint64_t row_off = static_cast<uint64_t>(row) * v.rings_per_row * wpr_words * 4u;
            // Fixed stack buffer covers up to 256-weight ring (<= 48 u32) or scaled d <= 1024.
            constexpr uint32_t kStackMaxWords = 256u;
            if (wpr_words > kStackMaxWords) { ok = false; return 0.0; }
            uint32_t ring[kStackMaxWords];
            for (uint32_t r = 0u; r < v.rings_per_row; ++r) {
                const uint64_t off = row_off + static_cast<uint64_t>(r) * wpr_words * 4u;
                for (uint32_t w = 0u; w < wpr_words; ++w) {
                    ring[w] = read_u32_le(base + off + w * 4u);
                }
                const uint32_t base_d = r * wpr_w;
                for (uint32_t i = 0u; i < wpr_w; ++i) {
                    const uint32_t st = read_ring_state16(ring, bpw, wpr_w, i);
                    const float wf = decode_mul1_f32(st);
                    if (!std::isfinite(wf)) { ok = false; return 0.0; }
                    acc = std::fma(static_cast<double>(wf),
                                   static_cast<double>(hidden_in[base_d + i]), acc);
                }
            }
            return acc * static_cast<double>(sc);
        }
    }
    ok = false;
    return 0.0;
}

inline bool better_score(const ScoredToken& cand, const ScoredToken& incumbent) noexcept {
    if (cand.logit != incumbent.logit) return cand.logit > incumbent.logit;
    return cand.global_id < incumbent.global_id;
}

}  // namespace detail

// Computes logits_local_out[0..draft_vocab) = W_draft * hidden_in with zero heap allocs.
// Fails closed if any input, weight, scale, or resulting logit is non-finite.
inline bool matvec_cpu(const DraftHead16kView& view,
                       const float* hidden_in,
                       float* logits_local_out) noexcept {
    if (view.weights == nullptr || hidden_in == nullptr || logits_local_out == nullptr) {
        return false;
    }
    if (!detail::view_geometry_ok(view, false)) return false;
    if (format_has_row_scale(view.format) && view.row_scale == nullptr) return false;

    for (uint32_t d = 0u; d < view.hidden_dim; ++d) {
        if (!std::isfinite(hidden_in[d])) return false;
    }
    for (uint32_t row = 0u; row < view.draft_vocab; ++row) {
        bool ok = true;
        const double val = detail::dot_row_fp64(view, row, hidden_in, ok);
        const float out_f = static_cast<float>(val);
        if (!ok || !std::isfinite(out_f)) return false;
        logits_local_out[row] = out_f;
    }
    return true;
}

// Engine convenience wrapper taking FP16 hidden-state bits with zero heap allocs.
inline bool matvec_cpu_f16_in(const DraftHead16kView& view,
                              const uint16_t* hidden_f16,
                              float* logits_local_out,
                              float* hidden_f32_scratch) noexcept {
    if (hidden_f16 == nullptr || hidden_f32_scratch == nullptr ||
        !detail::view_geometry_ok(view, false)) {
        return false;
    }
    for (uint32_t d = 0u; d < view.hidden_dim; ++d) {
        if (!f16_is_finite(hidden_f16[d])) return false;
        hidden_f32_scratch[d] = f16_to_f32(hidden_f16[d]);
    }
    return matvec_cpu(view, hidden_f32_scratch, logits_local_out);
}

inline bool remap_logits_to_full(const float* logits_local,
                                 const uint32_t* local_to_global,
                                 uint32_t draft_vocab,
                                 float* full_logits_out,
                                 uint32_t full_vocab,
                                 float oov_fill = -std::numeric_limits<float>::infinity()) noexcept {
    if (logits_local == nullptr || local_to_global == nullptr || full_logits_out == nullptr ||
        draft_vocab == 0u || full_vocab == 0u || draft_vocab > full_vocab) {
        return false;
    }
    std::fill_n(full_logits_out, full_vocab, oov_fill);
    for (uint32_t i = 0u; i < draft_vocab; ++i) {
        const uint32_t gid = local_to_global[i];
        const float v = logits_local[i];
        if (gid >= full_vocab || !std::isfinite(v)) return false;
        full_logits_out[gid] = v;
    }
    return true;
}

inline bool softmax_local_f64(const float* logits_local,
                              uint32_t draft_vocab,
                              double* probs_local_out,
                              float temperature = 1.0f) noexcept {
    if (logits_local == nullptr || probs_local_out == nullptr || draft_vocab == 0u ||
        !std::isfinite(temperature) || !(temperature > 0.0f)) {
        return false;
    }
    double max_l = -std::numeric_limits<double>::infinity();
    for (uint32_t i = 0u; i < draft_vocab; ++i) {
        const float l = logits_local[i];
        if (!std::isfinite(l)) return false;
        const double s = static_cast<double>(l) / static_cast<double>(temperature);
        if (!std::isfinite(s)) return false;
        if (s > max_l) max_l = s;
    }
    double sum = 0.0;
    for (uint32_t i = 0u; i < draft_vocab; ++i) {
        const double s = static_cast<double>(logits_local[i]) / static_cast<double>(temperature);
        const double e = std::exp(s - max_l);
        if (!std::isfinite(e)) return false;
        probs_local_out[i] = e;
        sum += e;
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) return false;
    const double inv_sum = 1.0 / sum;
    for (uint32_t i = 0u; i < draft_vocab; ++i) {
        probs_local_out[i] *= inv_sum;
    }
    return true;
}

// Deterministic argmax (ties break to smaller global_id). Zero heap allocs; fails
// closed on NaN/Inf logits or OOB local_to_global.
inline bool argmax_local_and_global(const float* logits_local,
                                    uint32_t draft_vocab,
                                    const uint32_t* local_to_global,
                                    uint32_t full_vocab,
                                    ScoredToken& out) noexcept {
    if (logits_local == nullptr || local_to_global == nullptr ||
        draft_vocab == 0u || full_vocab == 0u || draft_vocab > full_vocab) {
        return false;
    }
    ScoredToken best{};
    bool has_best = false;
    for (uint32_t i = 0u; i < draft_vocab; ++i) {
        const float l = logits_local[i];
        const uint32_t gid = local_to_global[i];
        if (!std::isfinite(l) || gid >= full_vocab) return false;
        const ScoredToken cand{i, gid, l};
        if (!has_best || detail::better_score(cand, best)) {
            best = cand;
            has_best = true;
        }
    }
    out = best;
    return has_best;
}

// Deterministic top-K sorted descending by logit (ties break to smaller global_id).
// Writes min(k, draft_vocab) items into caller-provided out_topk. Zero heap allocs.
// Fails closed on NaN/Inf logits or OOB local_to_global.
inline bool topk_local_and_global(const float* logits_local,
                                  uint32_t draft_vocab,
                                  const uint32_t* local_to_global,
                                  uint32_t full_vocab,
                                  uint32_t k,
                                  ScoredToken* out_topk,
                                  uint32_t* out_count = nullptr) noexcept {
    if (logits_local == nullptr || local_to_global == nullptr || out_topk == nullptr ||
        draft_vocab == 0u || full_vocab == 0u || draft_vocab > full_vocab || k == 0u) {
        return false;
    }
    const uint32_t cap = (k < draft_vocab) ? k : draft_vocab;
    uint32_t count = 0u;
    for (uint32_t i = 0u; i < draft_vocab; ++i) {
        const float l = logits_local[i];
        const uint32_t gid = local_to_global[i];
        if (!std::isfinite(l) || gid >= full_vocab) return false;
        const ScoredToken cand{i, gid, l};
        if (count == cap && !detail::better_score(cand, out_topk[cap - 1u])) {
            continue;
        }
        uint32_t pos = (count < cap) ? count : (cap - 1u);
        while (pos > 0u && detail::better_score(cand, out_topk[pos - 1u])) {
            out_topk[pos] = out_topk[pos - 1u];
            --pos;
        }
        out_topk[pos] = cand;
        if (count < cap) ++count;
    }
    if (out_count != nullptr) *out_count = count;
    return true;
}

}  // namespace hf::nemochonk::draft_head_16k
