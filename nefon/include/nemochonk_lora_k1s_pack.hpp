#pragma once

// ============================================================================
// W7-17: hipcc-safe, stdlib-only K1s_int8 3-Slot Runtime LoRA Packer
// ============================================================================
// Packs up to 3 SwiftLoRAAdapter::TargetPair slots (either native int8_payload
// or FP32 fallback) into the exact R=160 (64 + 32 + 64 = 5 x 32-element groups)
// row-major layout required by hf::nemochonk::v7_rdna3::K1sSudot4Params /
// K1sWmmaIu8Params:
//   - b_q8         : [N_out * 160] int8_t  (40 little-endian int32_t / row)
//   - scale_b_f16  : [N_out * 5]   uint16_t IEEE-754 binary16 bits
//   - b_lo_q8      : optional [N_out * 32] int8_t   (8 int32_t / row, g=0)
//   - scale_b_lo_f16: optional [N_out]     uint16_t IEEE-754 binary16 bits
//
// Strictly stdlib-only & hipcc-safe:
//   - NO JsonValue
//   - NO #include "nemochonk_lora_int8.hpp"
//   - NO #include "nemochonk_config.hpp" / "json.hpp"
//   - NO CUDA/HIP runtime headers
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace hf {
namespace nemochonk {
namespace k1s_pack {

// ----------------------------------------------------------------------------
// K1s_int8 Architectural Constants (matches v7_rdna3::K1sSudot4/WmmaIu8Params)
// ----------------------------------------------------------------------------
inline constexpr int      kTotalRank        = 160;
inline constexpr int      kGroupSize        = 32;
inline constexpr int      kNumGroups        = 5;
inline constexpr int      kPackedI32PerRow  = kTotalRank / 4; // 40
inline constexpr int      kPackedI32PerGrp  = kGroupSize / 4; // 8
inline constexpr int      kSlot0Groups      = 2;              // groups 0..1 (r = 64)
inline constexpr int      kSlot1Groups      = 1;              // group  2    (r = 32)
inline constexpr int      kSlot2Groups      = 2;              // groups 3..4 (r = 64)
inline constexpr int      kQMax             = 127;
inline constexpr float    kAlpha0Min        = 0.0f;
inline constexpr float    kAlpha0Max        = 1.15f;
inline constexpr uint64_t kMiB              = 1024ULL * 1024ULL;

inline constexpr int kSlotRankCaps[3]    = {64, 32, 64};
inline constexpr int kSlotGroupOffs[3]   = {0,  2,  3};
inline constexpr int kSlotGroupCounts[3] = {2,  1,  2};

// Exact 152 Core-v6 target shapes (mirrors quantize_lora_adapters_int8.py)
struct CoreV6TargetShape {
    const char* name;
    int count;
    int64_t d_in;
    int64_t d_out;
};

inline constexpr std::array<CoreV6TargetShape, 10> kCoreV6Targets = {{
    {"dsa.wq",                   8,  3072,  4096},
    {"dsa.wk",                   8,  3072,   256},
    {"dsa.wv",                   8,  3072,   256},
    {"dsa.wo",                   8,  4096,  3072},
    {"shared_experts.w1",       28,  3072,  4096},
    {"shared_experts.w2",       28,  4096,  3072},
    {"routed_expert_down_proj", 28,  3072,   768},
    {"routed_expert_up_proj",   28,   768,  3072},
    {"dense_ffn.w1",             4,  3072, 12288},
    {"dense_ffn.w2",             4, 12288,  3072},
}};

// ----------------------------------------------------------------------------
// Portable IEEE-754 binary16 / BF16 <-> FP32 Helpers (memcpy-based, hipcc-safe)
// ----------------------------------------------------------------------------
inline uint32_t f32_to_u32_bits(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

inline float u32_bits_to_f32(uint32_t u) noexcept {
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

inline float bf16_bits_to_f32(uint16_t b) noexcept {
    return u32_bits_to_f32(static_cast<uint32_t>(b) << 16);
}

inline float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) {
            return u32_bits_to_f32(sign);
        }
        int e = -14;
        uint32_t m = mant;
        while ((m & 0x0400u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x03FFu;
        return u32_bits_to_f32(sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13));
    }
    if (exp == 31u) {
        if (mant == 0u) {
            return u32_bits_to_f32(sign | 0x7F800000u);
        }
        return u32_bits_to_f32(sign | 0x7FC00000u | (mant << 13));
    }
    return u32_bits_to_f32(sign | ((exp + 112u) << 23) | (mant << 13));
}

inline uint16_t f32_to_f16_bits(float v) noexcept {
    const uint32_t x    = f32_to_u32_bits(v);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((x >> 23) & 0xFFu) - 127;
    uint32_t       mant = x & 0x007FFFFFu;

    if (exp == 128) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant != 0u ? 0x0200u : 0u));
    }
    if (exp > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp >= -14) {
        const uint32_t h_exp  = static_cast<uint32_t>(exp + 15);
        const uint32_t round  = (mant >> 13) & 1u;
        const uint32_t bias   = 0x0FFFu + round;
        const uint32_t sum    = mant + bias;
        uint32_t       h_mant = sum >> 13;
        if (h_mant == 0x0400u) {
            const uint32_t ne = h_exp + 1u;
            if (ne >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
            return static_cast<uint16_t>(sign | (ne << 10));
        }
        return static_cast<uint16_t>(sign | (h_exp << 10) | h_mant);
    }
    if (exp >= -25) {
        mant |= 0x00800000u;
        const int      shift   = -1 - exp;
        const uint32_t lo_mask = (1u << shift) - 1u;
        const uint32_t half    = 1u << (shift - 1);
        const uint32_t rem     = mant & lo_mask;
        uint32_t       h_mant  = mant >> shift;
        if (rem > half || (rem == half && (h_mant & 1u) != 0u)) {
            ++h_mant;
        }
        return static_cast<uint16_t>(sign | h_mant);
    }
    return static_cast<uint16_t>(sign);
}

inline uint16_t f32_to_f16_bits_clamped(float v) noexcept {
    if (!std::isfinite(v)) {
        return std::signbit(v) ? 0xFBFFu : 0x7BFFu;
    }
    if (v > 65504.0f)  return 0x7BFFu;
    if (v < -65504.0f) return 0xFBFFu;
    return f32_to_f16_bits(v);
}

inline bool set_err(std::string* err, std::string msg) {
    if (err != nullptr) {
        *err = std::move(msg);
    }
    return false;
}

inline float quantize_group_sym_i8(const float* src, int8_t* dst, int n) noexcept {
    float max_abs = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float a = std::fabs(src[i]);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs == 0.0f) {
        for (int i = 0; i < n; ++i) dst[i] = 0;
        return 0.0f;
    }
    const float sc = max_abs / static_cast<float>(kQMax);
    const double inv_sc = static_cast<double>(kQMax) / static_cast<double>(max_abs);
    for (int i = 0; i < n; ++i) {
        const long long q = static_cast<long long>(std::rint(static_cast<double>(src[i]) * inv_sc));
        const long long qc = std::clamp<long long>(q, -static_cast<long long>(kQMax), static_cast<long long>(kQMax));
        dst[i] = static_cast<int8_t>(qc);
    }
    return sc;
}

// Little-endian signed int8x4 dot product matching v_dot4_i32_iu8 (__builtin_amdgcn_sudot4).
inline int32_t sudot4_i8x4(int32_t a_pack, int32_t b_pack, int32_t acc) noexcept {
    int8_t a[4];
    int8_t b[4];
    std::memcpy(a, &a_pack, sizeof(a));
    std::memcpy(b, &b_pack, sizeof(b));
    return acc
         + static_cast<int32_t>(a[0]) * static_cast<int32_t>(b[0])
         + static_cast<int32_t>(a[1]) * static_cast<int32_t>(b[1])
         + static_cast<int32_t>(a[2]) * static_cast<int32_t>(b[2])
         + static_cast<int32_t>(a[3]) * static_cast<int32_t>(b[3]);
}

// ----------------------------------------------------------------------------
// Pure POD Input Descriptor for One LoRA Slot
// ----------------------------------------------------------------------------
struct K1sPackSlotInput {
    int64_t rank = 0;               // 0 = empty slot; else 1..slot_cap (64, 32, 64)
    int64_t n_out = 0;              // Must match target n_out when rank > 0
    int64_t in_dim = 0;             // Optional input dim (for full A+B VRAM accounting)
    float   effective_scale = 1.0f; // Absorbed cleanly into this slot's rank-group scales

    // Source A: already-quantized INT8 B [n_out, rank] row-major
    const int8_t*   b_q8 = nullptr;
    const uint16_t* b_scales_f16 = nullptr;
    const float*    b_scales_f32 = nullptr; // optional exact FP32 sidecar
    uint8_t         b_scale_mode = 0u;      // 0=PerRank [rank], 1=PerRow [n_out], 2=PerGroup [n_out, rank/gs]
    int64_t         b_group_size = 0;       // required when b_scale_mode == 2

    // Source B: FP32 fallback B ([n_out, rank] when !b_f32_transposed, else [rank, n_out])
    const float* b_f32 = nullptr;
    bool         b_f32_transposed = false;

    // Optional Dual-INT8 low residual for Slot 0 group 0 ([n_out, 32] + [n_out]).
    // Maps to TargetPair::Int8Payload::b_hi_q8 / b_hi_scales_f16 and
    // v7_rdna3::K1sSudot4Params::B_lo_q8 / B_lo_sc_f16.
    const int8_t*   b_lo_q8 = nullptr;
    const uint16_t* b_lo_scales_f16 = nullptr;

    // When true on Slot 0 with FP32 fallback (and no pre-supplied b_lo_q8),
    // computes a Dual-INT8 residual on group 0 (ranks 0..31).
    bool enable_dual_hi = false;
};

// Duck-typed adapter from SwiftLoRAAdapter::TargetPair (no header coupling).
template <typename TargetPairT>
inline K1sPackSlotInput k1s_slot_input_from_target_pair(
    const TargetPairT& tp,
    float effective_scale,
    bool enable_dual_hi = false) noexcept
{
    K1sPackSlotInput in;
    in.rank = static_cast<int64_t>(tp.rank);
    in.n_out = static_cast<int64_t>(tp.out_dim);
    in.in_dim = static_cast<int64_t>(tp.in_dim);
    in.effective_scale = effective_scale;
    in.enable_dual_hi = enable_dual_hi;

    if (tp.int8_payload.valid() && tp.int8_payload.bf16_ranks == 0) {
        in.b_q8 = tp.int8_payload.b_q8.data();
        in.b_scales_f16 = tp.int8_payload.b_scales_f16.data();
        in.b_scales_f32 = tp.int8_payload.b_scales_f32.empty()
            ? nullptr
            : tp.int8_payload.b_scales_f32.data();
        in.b_scale_mode = static_cast<uint8_t>(tp.int8_payload.b_scale_mode);
        in.b_group_size = static_cast<int64_t>(tp.int8_payload.rank_group_size);
        if (!tp.int8_payload.b_hi_q8.empty() && !tp.int8_payload.b_hi_scales_f16.empty()) {
            in.b_lo_q8 = tp.int8_payload.b_hi_q8.data();
            in.b_lo_scales_f16 = tp.int8_payload.b_hi_scales_f16.data();
        }
    } else if (!tp.b.empty()) {
        in.b_f32 = tp.b.data();
        in.b_f32_transposed = tp.b_transposed;
    }
    return in;
}

// ----------------------------------------------------------------------------
// Packed 3-Slot R=160 (64+32+64) Host Staging Buffer
// ----------------------------------------------------------------------------
struct K1sInt8Packed3SlotTarget {
    int64_t n_out = 0;
    std::array<int64_t, 3> slot_ranks = {0, 0, 0};
    std::array<int64_t, 3> slot_in_dims = {0, 0, 0};
    std::array<float, 3>   slot_effective_scales = {0.0f, 0.0f, 0.0f};
    bool has_dual_hi = false;

    // Unified row-major device-ready buffers (matches v7_rdna3::K1sSudot4/WmmaIu8Params):
    std::vector<int8_t>   b_q8;        // [n_out * 160] row-major (40 int32_t / row)
    std::vector<uint16_t> scale_b_f16; // [n_out * 5]   row-major IEEE FP16 bits

    // Optional Dual-INT8 low residual on Slot 0 group 0 (top-32 modes):
    std::vector<int8_t>   b_lo_q8;        // [n_out * 32] row-major (8 int32_t / row)
    std::vector<uint16_t> scale_b_lo_f16; // [n_out]      IEEE FP16 bits

    // Companion A-side byte accounting for full 3-slot VRAM comparison
    uint64_t a_int8_bytes  = 0u;
    uint64_t a_scale_bytes = 0u;

    const int32_t* b_q8_as_i32() const noexcept {
        return b_q8.empty() ? nullptr : reinterpret_cast<const int32_t*>(b_q8.data());
    }
    const int32_t* b_lo_q8_as_i32() const noexcept {
        return b_lo_q8.empty() ? nullptr : reinterpret_cast<const int32_t*>(b_lo_q8.data());
    }

    bool empty() const noexcept {
        return n_out <= 0 || b_q8.empty() || scale_b_f16.empty();
    }

    // Device bytes for packed B (+ optional Dual-INT8 B_lo) + FP16 scales.
    uint64_t b_vram_bytes() const noexcept {
        return static_cast<uint64_t>(b_q8.size())
             + static_cast<uint64_t>(scale_b_f16.size()) * sizeof(uint16_t)
             + static_cast<uint64_t>(b_lo_q8.size())
             + static_cast<uint64_t>(scale_b_lo_f16.size()) * sizeof(uint16_t);
    }

    // Total device VRAM bytes for this packed 3-slot target (B + companion INT8 A + FP16 A scales).
    uint64_t vram_bytes() const noexcept {
        return b_vram_bytes() + a_int8_bytes + a_scale_bytes;
    }

    // BF16 baseline bytes for active slots (or override_total_rank, e.g. 192 for 3 x r=64).
    uint64_t bf16_3slot_baseline_bytes(int64_t override_total_rank = 0) const noexcept {
        if (override_total_rank > 0) {
            int64_t ref_in = 0;
            for (int s = 0; s < 3; ++s) {
                if (slot_in_dims[static_cast<size_t>(s)] > 0) {
                    ref_in = slot_in_dims[static_cast<size_t>(s)];
                    break;
                }
            }
            return static_cast<uint64_t>(2) * static_cast<uint64_t>(override_total_rank) *
                   static_cast<uint64_t>(ref_in + n_out);
        }
        uint64_t total = 0u;
        for (int s = 0; s < 3; ++s) {
            const int64_t r = slot_ranks[static_cast<size_t>(s)];
            if (r <= 0) continue;
            total += static_cast<uint64_t>(2) * static_cast<uint64_t>(r) *
                     static_cast<uint64_t>(slot_in_dims[static_cast<size_t>(s)] + n_out);
        }
        return total;
    }

    double vram_savings_ratio(int64_t override_total_rank = 0) const noexcept {
        const uint64_t base = bf16_3slot_baseline_bytes(override_total_rank);
        if (base == 0u) return 0.0;
        const uint64_t packed = vram_bytes();
        return (packed <= base) ? (1.0 - static_cast<double>(packed) / static_cast<double>(base)) : 0.0;
    }

    // Packs up to 3 slots into unified R=160 (64 + 32 + 64) K1s_int8 layout.
    static bool build(
        int64_t target_n_out,
        const std::array<K1sPackSlotInput, 3>& slots,
        K1sInt8Packed3SlotTarget& out,
        std::string* err = nullptr)
    {
        out = {};
        if (target_n_out <= 0) {
            return set_err(err, "K1sInt8Packed3SlotTarget: n_out must be > 0");
        }
        out.n_out = target_n_out;
        out.b_q8.assign(static_cast<size_t>(target_n_out) * static_cast<size_t>(kTotalRank), 0);
        out.scale_b_f16.assign(static_cast<size_t>(target_n_out) * static_cast<size_t>(kNumGroups), 0u);

        for (int s = 0; s < 3; ++s) {
            const K1sPackSlotInput& sl = slots[static_cast<size_t>(s)];
            if (sl.rank == 0) {
                continue;
            }
            if (sl.rank < 0 || sl.rank > kSlotRankCaps[s]) {
                return set_err(
                    err,
                    "K1sInt8Packed3SlotTarget: slot " + std::to_string(s) +
                    " rank " + std::to_string(sl.rank) + " exceeds cap " +
                    std::to_string(kSlotRankCaps[s]));
            }
            if (sl.n_out != target_n_out) {
                return set_err(
                    err,
                    "K1sInt8Packed3SlotTarget: slot " + std::to_string(s) +
                    " n_out mismatch (got " + std::to_string(sl.n_out) +
                    ", expected " + std::to_string(target_n_out) + ")");
            }
            if (!std::isfinite(sl.effective_scale)) {
                return set_err(
                    err,
                    "K1sInt8Packed3SlotTarget: slot " + std::to_string(s) +
                    " has non-finite effective_scale");
            }

            const bool has_i8 = (sl.b_q8 != nullptr);
            const bool has_f32 = (sl.b_f32 != nullptr);
            if (!has_i8 && !has_f32) {
                return set_err(
                    err,
                    "K1sInt8Packed3SlotTarget: slot " + std::to_string(s) +
                    " has neither b_q8 nor b_f32 source data");
            }
            if (has_i8) {
                if (!sl.b_scales_f16 && !sl.b_scales_f32) {
                    return set_err(
                        err,
                        "K1sInt8Packed3SlotTarget: slot " + std::to_string(s) +
                        " b_q8 requires b_scales_f16 or b_scales_f32");
                }
                if (sl.b_scale_mode == 2u) {
                    if (sl.b_group_size <= 0 || (sl.rank % sl.b_group_size) != 0) {
                        return set_err(
                            err,
                            "K1sInt8Packed3SlotTarget: slot " + std::to_string(s) +
                            " invalid PerGroup b_group_size=" + std::to_string(sl.b_group_size));
                    }
                } else if (sl.b_scale_mode > 2u) {
                    return set_err(
                        err,
                        "K1sInt8Packed3SlotTarget: slot " + std::to_string(s) +
                        " unsupported b_scale_mode");
                }
            }

            out.slot_ranks[static_cast<size_t>(s)] = sl.rank;
            out.slot_in_dims[static_cast<size_t>(s)] = std::max<int64_t>(0, sl.in_dim);
            out.slot_effective_scales[static_cast<size_t>(s)] = sl.effective_scale;
            if (sl.in_dim > 0) {
                out.a_int8_bytes += static_cast<uint64_t>(sl.rank) * static_cast<uint64_t>(sl.in_dim);
                out.a_scale_bytes += static_cast<uint64_t>(sl.rank) * sizeof(uint16_t);
            }

            const bool want_f32_dual_hi =
                (s == 0) && !has_i8 && has_f32 && sl.enable_dual_hi &&
                (!sl.b_lo_q8 && !sl.b_lo_scales_f16);
            if (want_f32_dual_hi) {
                out.has_dual_hi = true;
                out.b_lo_q8.assign(static_cast<size_t>(target_n_out) * static_cast<size_t>(kGroupSize), 0);
                out.scale_b_lo_f16.assign(static_cast<size_t>(target_n_out), 0u);
            }

            const int g_off = kSlotGroupOffs[s];
            const int g_cnt = kSlotGroupCounts[s];
            const bool direct_group32 =
                has_i8 && (sl.b_scale_mode == 2u) && (sl.b_group_size == kGroupSize);
            const bool direct_per_row_unit =
                has_i8 && (sl.b_scale_mode == 1u) && (sl.effective_scale == 1.0f) &&
                (!sl.b_scales_f32) && (sl.b_scales_f16 != nullptr);

            auto read_slot_scale = [&](int64_t o, int64_t k, int64_t lg) -> float {
                size_t idx = 0u;
                if (sl.b_scale_mode == 0u) {
                    idx = static_cast<size_t>(k);
                } else if (sl.b_scale_mode == 1u) {
                    idx = static_cast<size_t>(o);
                } else {
                    const int64_t ng = sl.rank / sl.b_group_size;
                    const int64_t sg = (sl.b_group_size == kGroupSize) ? lg : (k / sl.b_group_size);
                    idx = static_cast<size_t>(o * ng + sg);
                }
                return sl.b_scales_f32 ? sl.b_scales_f32[idx] : f16_bits_to_f32(sl.b_scales_f16[idx]);
            };

            std::array<float, kGroupSize> grp_f32{};
            std::array<float, kGroupSize> rem_f32{};

            for (int64_t o = 0; o < target_n_out; ++o) {
                for (int lg = 0; lg < g_cnt; ++lg) {
                    const int g = g_off + lg;
                    const int64_t k0 = static_cast<int64_t>(lg) * kGroupSize;
                    if (k0 >= sl.rank) {
                        continue; // remains zero-padded
                    }
                    const int64_t k_cnt = std::min<int64_t>(kGroupSize, sl.rank - k0);
                    int8_t* dst_q = out.b_q8.data()
                        + static_cast<size_t>(o) * static_cast<size_t>(kTotalRank)
                        + static_cast<size_t>(g) * static_cast<size_t>(kGroupSize);
                    uint16_t& dst_sc = out.scale_b_f16[
                        static_cast<size_t>(o) * static_cast<size_t>(kNumGroups) + static_cast<size_t>(g)];

                    if (direct_group32 && k_cnt == kGroupSize) {
                        const int8_t* src_q = sl.b_q8
                            + static_cast<size_t>(o) * static_cast<size_t>(sl.rank)
                            + static_cast<size_t>(k0);
                        std::memcpy(dst_q, src_q, static_cast<size_t>(kGroupSize));
                        if (sl.effective_scale == 1.0f && !sl.b_scales_f32 && sl.b_scales_f16) {
                            const int64_t ng = sl.rank / sl.b_group_size;
                            dst_sc = sl.b_scales_f16[static_cast<size_t>(o * ng + lg)];
                        } else {
                            const float raw_sc = read_slot_scale(o, k0, lg);
                            if (!std::isfinite(raw_sc)) {
                                return set_err(err, "K1sInt8Packed3SlotTarget: non-finite B scale");
                            }
                            dst_sc = f32_to_f16_bits_clamped(raw_sc * sl.effective_scale);
                        }
                    } else if (direct_per_row_unit) {
                        const int8_t* src_q = sl.b_q8
                            + static_cast<size_t>(o) * static_cast<size_t>(sl.rank)
                            + static_cast<size_t>(k0);
                        std::memcpy(dst_q, src_q, static_cast<size_t>(k_cnt));
                        dst_sc = sl.b_scales_f16[static_cast<size_t>(o)];
                    } else {
                        grp_f32.fill(0.0f);
                        for (int64_t j = 0; j < k_cnt; ++j) {
                            const int64_t k = k0 + j;
                            float val = 0.0f;
                            if (has_i8) {
                                const int8_t q = sl.b_q8[static_cast<size_t>(o * sl.rank + k)];
                                const float raw_sc = read_slot_scale(o, k, lg);
                                if (!std::isfinite(raw_sc)) {
                                    return set_err(err, "K1sInt8Packed3SlotTarget: non-finite B scale");
                                }
                                val = static_cast<float>(q) * raw_sc * sl.effective_scale;
                            } else {
                                const float raw_b = sl.b_f32_transposed
                                    ? sl.b_f32[static_cast<size_t>(k * target_n_out + o)]
                                    : sl.b_f32[static_cast<size_t>(o * sl.rank + k)];
                                if (!std::isfinite(raw_b)) {
                                    return set_err(err, "K1sInt8Packed3SlotTarget: non-finite B weight");
                                }
                                val = raw_b * sl.effective_scale;
                            }
                            grp_f32[static_cast<size_t>(j)] = val;
                        }
                        const float qsc = quantize_group_sym_i8(grp_f32.data(), dst_q, kGroupSize);
                        dst_sc = f32_to_f16_bits_clamped(qsc);
                        bool all_zero = true;
                        for (int j = 0; j < kGroupSize; ++j) {
                            if (dst_q[j] != 0) { all_zero = false; break; }
                        }
                        if (all_zero) dst_sc = 0u;

                        if (want_f32_dual_hi && lg == 0) {
                            const float sc_hi = f16_bits_to_f32(dst_sc);
                            for (int j = 0; j < kGroupSize; ++j) {
                                rem_f32[static_cast<size_t>(j)] =
                                    grp_f32[static_cast<size_t>(j)] - static_cast<float>(dst_q[j]) * sc_hi;
                            }
                            int8_t* dst_lo = out.b_lo_q8.data() + static_cast<size_t>(o) * static_cast<size_t>(kGroupSize);
                            const float lo_sc = quantize_group_sym_i8(rem_f32.data(), dst_lo, kGroupSize);
                            uint16_t lo_h = f32_to_f16_bits_clamped(lo_sc);
                            bool lo_zero = true;
                            for (int j = 0; j < kGroupSize; ++j) {
                                if (dst_lo[j] != 0) { lo_zero = false; break; }
                            }
                            if (lo_zero) lo_h = 0u;
                            out.scale_b_lo_f16[static_cast<size_t>(o)] = lo_h;
                        }
                    }
                }
            }

            // Optional pre-quantized Dual-INT8 residual on Slot 0, group 0
            if (s == 0 && (sl.b_lo_q8 != nullptr || sl.b_lo_scales_f16 != nullptr)) {
                if (!sl.b_lo_q8 || !sl.b_lo_scales_f16) {
                    return set_err(
                        err,
                        "K1sInt8Packed3SlotTarget: slot 0 Dual-INT8 requires both b_lo_q8 and b_lo_scales_f16");
                }
                out.has_dual_hi = true;
                out.b_lo_q8.resize(static_cast<size_t>(target_n_out) * static_cast<size_t>(kGroupSize));
                out.scale_b_lo_f16.resize(static_cast<size_t>(target_n_out));
                std::memcpy(
                    out.b_lo_q8.data(),
                    sl.b_lo_q8,
                    static_cast<size_t>(target_n_out) * static_cast<size_t>(kGroupSize));
                if (sl.effective_scale == 1.0f) {
                    std::memcpy(
                        out.scale_b_lo_f16.data(),
                        sl.b_lo_scales_f16,
                        static_cast<size_t>(target_n_out) * sizeof(uint16_t));
                } else {
                    for (int64_t o = 0; o < target_n_out; ++o) {
                        const float lo_sc = f16_bits_to_f32(sl.b_lo_scales_f16[static_cast<size_t>(o)]);
                        if (!std::isfinite(lo_sc)) {
                            return set_err(err, "K1sInt8Packed3SlotTarget: non-finite Dual-INT8 scale");
                        }
                        out.scale_b_lo_f16[static_cast<size_t>(o)] =
                            f32_to_f16_bits_clamped(lo_sc * sl.effective_scale);
                    }
                }
            }
        }

        return true;
    }
};

// Convenience duck-typed wrapper packing up to 3 nullable SwiftLoRAAdapter::TargetPair pointers.
template <typename TargetPairT>
inline bool pack_k1s_int8_3slot_pairs(
    int64_t target_n_out,
    const TargetPairT* slot0,
    float scale0,
    const TargetPairT* slot1,
    float scale1,
    const TargetPairT* slot2,
    float scale2,
    K1sInt8Packed3SlotTarget& out,
    bool enable_dual_hi = false,
    std::string* err = nullptr)
{
    std::array<K1sPackSlotInput, 3> inputs;
    if (slot0) inputs[0] = k1s_slot_input_from_target_pair(*slot0, scale0, enable_dual_hi);
    if (slot1) inputs[1] = k1s_slot_input_from_target_pair(*slot1, scale1, false);
    if (slot2) inputs[2] = k1s_slot_input_from_target_pair(*slot2, scale2, false);
    return K1sInt8Packed3SlotTarget::build(target_n_out, inputs, out, err);
}

// ----------------------------------------------------------------------------
// Pure CPU Reference Matching k1s_int8_sudot4_kernel / k1s_int8_wmma_iu8_kernel
// ----------------------------------------------------------------------------
// Evaluates lora_out[m, o] for m in [0, M), o in [0, n_out) with:
//   - INT32 accumulation via sudot4_i8x4 across each 32-element group
//   - Live alpha_0 in [0.0f, 1.15f] multiplying groups 0..1 (Slot 0)
//   - Optional Dual-INT8 low residual on group 0 when packed.has_dual_hi == true
inline bool eval_k1s_int8_packed_cpu_ref(
    const K1sInt8Packed3SlotTarget& packed,
    const int32_t* s_q8,      // [M, 40] packed int8x4
    const float* s_scales,    // [M, 5] per-(tok, group) scales
    uint32_t M,
    float alpha_0,
    float* lora_out) noexcept // [M, n_out]
{
    if (packed.empty() || !s_q8 || !s_scales || !lora_out || M == 0u) {
        return false;
    }
    if (!std::isfinite(alpha_0) || alpha_0 < kAlpha0Min || alpha_0 > kAlpha0Max) {
        return false;
    }
    const int32_t* b_i32 = packed.b_q8_as_i32();
    const int32_t* bl_i32 = packed.has_dual_hi ? packed.b_lo_q8_as_i32() : nullptr;
    const size_t n_out = static_cast<size_t>(packed.n_out);

    for (uint32_t m = 0u; m < M; ++m) {
        const int32_t* s_row = s_q8 + static_cast<size_t>(m) * static_cast<size_t>(kPackedI32PerRow);
        const float* s_sc_row = s_scales + static_cast<size_t>(m) * static_cast<size_t>(kNumGroups);
        float* y_row = lora_out + static_cast<size_t>(m) * n_out;

        for (size_t o = 0u; o < n_out; ++o) {
            const int32_t* b_row = b_i32 + o * static_cast<size_t>(kPackedI32PerRow);
            const uint16_t* b_sc_row = packed.scale_b_f16.data() + o * static_cast<size_t>(kNumGroups);
            float acc = 0.0f;

            for (int g = 0; g < kNumGroups; ++g) {
                int32_t idot = 0;
                const int w_base = g * kPackedI32PerGrp;
                for (int w = 0; w < kPackedI32PerGrp; ++w) {
                    idot = sudot4_i8x4(b_row[w_base + w], s_row[w_base + w], idot);
                }
                const float slot_gain = (g < kSlot0Groups) ? alpha_0 : 1.0f;
                const float b_sc = f16_bits_to_f32(b_sc_row[static_cast<size_t>(g)]);
                const float sg = s_sc_row[static_cast<size_t>(g)] * slot_gain;
                acc = std::fma(static_cast<float>(idot), b_sc * sg, acc);
            }

            if (bl_i32 != nullptr && !packed.scale_b_lo_f16.empty()) {
                int32_t idot_lo = 0;
                const int32_t* bl_row = bl_i32 + o * static_cast<size_t>(kPackedI32PerGrp);
                for (int w = 0; w < kPackedI32PerGrp; ++w) {
                    idot_lo = sudot4_i8x4(bl_row[w], s_row[w], idot_lo);
                }
                const float lo_sc = f16_bits_to_f32(packed.scale_b_lo_f16[o]);
                const float sg0 = s_sc_row[0] * alpha_0;
                acc = std::fma(static_cast<float>(idot_lo), lo_sc * sg0, acc);
            }

            y_row[o] = acc;
        }
    }
    return true;
}

} // namespace k1s_pack
} // namespace nemochonk
} // namespace hf
