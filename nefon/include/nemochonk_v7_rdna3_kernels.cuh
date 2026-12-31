#pragma once

// ============================================================================
// Wave-7D #1: Core-v7 (-214 MiB VRAM Unlock) — RDNA3 (gfx1100) Kernel Header
// ============================================================================
// Typed host launch declarations, parameter structs, geometry constants, and
// pure C++20 validation helpers for the standalone HIP gfx1100 Wave32 TU:
//   csrc/nemochonk/nemochonk_v7_rdna3_kernels.cu
//
// Kernels implemented strictly inside the single .cu TU (NO cross-TU __global__):
//   1. k1s_int8_sudot4_kernel
//        - M = 1..4 low-latency decode path via v_dot4_i32_iu8
//          (__builtin_amdgcn_sudot4)
//        - R = 160 = 5 x 32-element rank groups:
//            Slot 0: groups 0..1 (r = 64), Slot 1: group 2 (r = 32),
//            Slot 2: groups 3..4 (r = 64)
//        - Live alpha_0 in [0, 1.15] costs 0 us (scalar multiply on groups 0..1)
//        - Independent 2-accumulator OP-Diag/svh design:
//            y = fma(WHT128(acc_base), svh, acc_lora)
//        - Optional Dual-INT8 low residual for top-32 modes (group 0)
//        - __builtin_nontemporal_load (DLC=1 MALL bypass) on streaming weights
//   2. k1s_int8_wmma_iu8_kernel
//        - M = 8..16 batched/speculative verify path via native RDNA3
//          v_wmma_i32_16x16x16_iu8 (__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32)
//        - Exact INT32 accumulation across each 32-element group (2 x K=16 tiles)
//        - Live alpha_0 in [0, 1.15] and independent 2-accumulator OP-Diag/svh
//        - __builtin_nontemporal_load (DLC=1 MALL bypass) on streaming weights
//   3. lm_head_tiered_654_1dispatch_kernel
//        - Single-dispatch 1,152 WGs x 128 rows = 147,456 vocab (0 extra launches)
//        - Workgroup-uniform scalar tier selection (0 lane divergence):
//            wg < g6_end_wg             : 6 bpw (48 u32 / 256-wt ring)
//            g6_end_wg <= wg < g5_end_wg: 5 bpw (40 u32 / 256-wt ring)
//            wg >= g5_end_wg            : 4 bpw (32 u32 / 256-wt ring)
//        - Bit-exact EXL3 mul1 codebook decode (0x83DCD12Du + v_sad_u8 +
//          FP16 FMA with 0x1eeeu / 0xc931u, matching mcg_codebook.cuh)
//        - Writes logits through inv_perm[srow] with DLC=1 streaming loads
//   4. fused_dlc_gemv_lora_w32_kernel (Paket #7 P3)
//        - Wave32 2-row-per-WG streaming GEMV + fused rank-r LoRA epilogue
//        - DLC=1 (__builtin_nontemporal_load -> global_load_b128 ... dlc) on
//          W_stream to bypass the 96 MiB MALL cache
//        - Coprime stride padding k_stride_f4 = k_f4 + pad_f4 (delta*=128 B
//          -> pad_f4=8 so gcd=1 across Core-v6 strides 768..4096 B)
//        - Register-only Wave32 butterfly reduction (0 B LDS), VGPR <= 32,
//          0/0 spills, __launch_bounds__(32, 16)
//   5. lm_head_tiered_654_batched_kernel<BM> (M654 dynamic batch cap, W19-5)
//        - M = 2..17 rows share ONE DLC=1 read of the 6/5/4 lm_head
//        - Compile-time accumulator cap BM in {4, 8, 17} dispatched from the runtime M
//        - Also launched Tier-6-only (grid = g6_end_wg) by the hot-vocab draft head
//
// Invariants:
//   - Strictly NO __global__ or __device__ definitions in this header.
//   - Zero VOPD (compiled with -mllvm -amdgpu-enable-vopd=0), zero grid.sync(),
//     <= 96 VGPR target (<= 32 for fused_dlc_gemv_lora_w32), 0/0 SGPR/VGPR spills.
//   - Self-contained C++20 header: compiles cleanly under both hipcc and plain
//     g++ (CPU-only tests) with -Wall -Wextra -Werror.
// ============================================================================

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__HIP__)
#include <hip/hip_runtime.h>
#define NEFON_V7_RDNA3_HAS_HIP 1
#else
#define NEFON_V7_RDNA3_HAS_HIP 0
#endif

namespace hf {
namespace nemochonk {
namespace v7_rdna3 {

#if NEFON_V7_RDNA3_HAS_HIP
using StreamHandle = hipStream_t;
#else
using StreamHandle = void*;
#endif

// ----------------------------------------------------------------------------
// Core-v7 Architectural & Kernel Geometry Constants
// ----------------------------------------------------------------------------
inline constexpr uint32_t kWaveSize = 32u;
inline constexpr uint32_t kMaxVgprTarget = 96u;

// K1s_int8 geometry (R = 160 = 64 + 32 + 64 = 5 x 32-element groups)
inline constexpr uint32_t kK1sTotalRank = 160u;
inline constexpr uint32_t kK1sGroupSize = 32u;
inline constexpr uint32_t kK1sNumGroups = 5u;
inline constexpr uint32_t kK1sSlot0Groups = 2u;   // groups 0..1 (r = 64)
inline constexpr uint32_t kK1sSlot1Groups = 1u;   // group  2    (r = 32)
inline constexpr uint32_t kK1sSlot2Groups = 2u;   // groups 3..4 (r = 64)
inline constexpr uint32_t kK1sPackedI32PerRow = kK1sTotalRank / 4u;      // 40
inline constexpr uint32_t kK1sPackedI32PerGroup = kK1sGroupSize / 4u;    // 8
inline constexpr uint32_t kK1sSudot4ColsPerWg = 128u;
inline constexpr uint32_t kK1sSudot4MaxM = 4u;
inline constexpr uint32_t kK1sWmmaTileM = 16u;
inline constexpr uint32_t kK1sWmmaTileN = 16u;
inline constexpr uint32_t kK1sWmmaMinM = 8u;
inline constexpr uint32_t kK1sWmmaMaxM = 16u;

inline constexpr float kAlpha0Min = 0.0f;
inline constexpr float kAlpha0Max = 1.15f;
inline constexpr float kWht128InvSqrt = 0.08838834764831845f; // 1/sqrt(128)

// Tiered 6/5/4 bpw lm_head geometry (1,152 WGs x 128 rows = 147,456 vocab)
inline constexpr uint32_t kLmHeadHiddenDim = 3072u;
inline constexpr uint32_t kLmHeadWeightsPerRing = 256u;
inline constexpr uint32_t kLmHeadRingsPerRow = kLmHeadHiddenDim / kLmHeadWeightsPerRing; // 12
inline constexpr uint32_t kLmHeadVocabSize = 147456u;
inline constexpr uint32_t kLmHeadRowsPerWg = 128u;
inline constexpr uint32_t kLmHeadTotalWgs = kLmHeadVocabSize / kLmHeadRowsPerWg; // 1,152
inline constexpr uint32_t kLmHeadWavesPerWg = 4u;
inline constexpr uint32_t kLmHeadRowsPerWave = kLmHeadRowsPerWg / kLmHeadWavesPerWg; // 32
inline constexpr uint32_t kLmHeadMaxBatchM = 17u;
inline constexpr uint32_t kLmHeadArgmaxMaxM = 12u;
inline constexpr uint32_t kDolaApcMaxCandidates = 64u;

inline constexpr uint32_t kTier8Bpw = 8u;
inline constexpr uint32_t kTier6Bpw = 6u;
inline constexpr uint32_t kTier5Bpw = 5u;
inline constexpr uint32_t kTier4Bpw = 4u;
inline constexpr uint32_t kTier8WordsPerRing = 64u; // 256 * 8 / 32
inline constexpr uint32_t kTier6WordsPerRing = 48u; // 256 * 6 / 32
inline constexpr uint32_t kTier5WordsPerRing = 40u; // 256 * 5 / 32
inline constexpr uint32_t kTier4WordsPerRing = 32u; // 256 * 4 / 32

// Bit-exact EXL3 mul1 codebook constants (matches mcg_codebook.cuh & K1s_int8.cl)
inline constexpr uint32_t kExl3Mul1Const = 0x83DCD12Du;
inline constexpr uint32_t kExl3Mul1Acc = 0x6400u;
inline constexpr uint16_t kExl3Mul1KInvF16Bits = 0x1eeeu;
inline constexpr uint16_t kExl3Mul1KBiasF16Bits = 0xc931u;

// Fused DLC=1 GEMV + Rank-r LoRA (Paket #7 P3) geometry constants
inline constexpr uint32_t kFusedDlcRowsPerWg = 2u;
inline constexpr uint32_t kFusedDlcCoprimePadBytes = 128u;
inline constexpr uint32_t kFusedDlcCoprimePadF4 = kFusedDlcCoprimePadBytes / 16u; // 8
inline constexpr uint32_t kFusedDlcMaxVgprTarget = 32u;

static_assert(kK1sNumGroups * kK1sGroupSize == kK1sTotalRank,
              "R=160 must equal 5 x 32-element groups");
static_assert(kK1sSlot0Groups + kK1sSlot1Groups + kK1sSlot2Groups == kK1sNumGroups,
              "3-slot LoRA group partition must sum to 5");
static_assert(kLmHeadRingsPerRow == 12u, "3072 hidden dim must equal 12 x 256 rings");
static_assert(kLmHeadTotalWgs == 1152u, "lm_head must partition into 1,152 WGs");
static_assert(kLmHeadTotalWgs * kLmHeadRowsPerWg == kLmHeadVocabSize,
              "vocab must divide evenly by WG row count");

// ----------------------------------------------------------------------------
// Typed Kernel Parameter Structs
// ----------------------------------------------------------------------------
struct K1sSudot4Params {
    const float* acc_base_in = nullptr;     // [M, N_out] pre-WHT base GEMV accumulator
    const uint16_t* svh_f16 = nullptr;      // [N_out] OP-Diag / output scale (FP16 bits)
    const int32_t* s_q8 = nullptr;          // [M, 40] packed int8x4 of s[160]
    const float* s_scales = nullptr;        // [M, 5] per-(tok, group) scales of s
    const int32_t* B_q8 = nullptr;          // [N_out, 40] packed int8x4 of B_cat
    const uint16_t* B_scales_f16 = nullptr; // [N_out, 5] FP16 bits per-32-group scales
    const int32_t* B_lo_q8 = nullptr;       // Optional [N_out, 8] Dual-INT8 low residual (g=0)
    const uint16_t* B_lo_sc_f16 = nullptr;  // Optional [N_out] FP16 bits scale (g=0 low)
    float* y_out = nullptr;                 // [M, N_out] final FP32 output
    uint32_t N_out = 0u;                    // Must be > 0 and multiple of 128
    uint32_t M = 1u;                        // Must be in [1, 4]
    float alpha_0 = 1.0f;                   // Live Slot-0 gain in [0.0f, 1.15f]
    uint32_t use_dual_hi = 0u;              // 0 = pure INT8, 1 = Dual-INT8 top-32 (g=0)
};

struct K1sWmmaIu8Params {
    const float* acc_base_mat = nullptr;    // [M, N_out] post-WHT base (or pre-svh when svh_f16 != nullptr)
    const uint16_t* svh_f16 = nullptr;      // Optional [N_out] OP-Diag / output scale (FP16 bits)
    const int32_t* s_q8 = nullptr;          // [M, 40] packed int8x4 of s[160]
    const float* s_scales = nullptr;        // [M, 5] per-(tok, group) scales of s
    const int32_t* B_q8 = nullptr;          // [N_out, 40] packed int8x4 of B_cat
    const uint16_t* B_scales_f16 = nullptr; // [N_out, 5] FP16 bits per-32-group scales
    float* y_out = nullptr;                 // [M, N_out] final FP32 output
    uint32_t N_out = 0u;                    // Must be > 0 and multiple of 16
    uint32_t M = 16u;                       // Must be in [8, 16]
    float alpha_0 = 1.0f;                   // Live Slot-0 gain in [0.0f, 1.15f]
};

struct LmHeadTiered654Params {
    const uint16_t* h_in_f16 = nullptr;     // [3072] post-norm hidden state (FP16 bits)
    const uint32_t* w6_buf = nullptr;       // [g6_end_wg * 128, 12 * 48] Tier-6 slab
    const uint32_t* w5_buf = nullptr;       // [(g5_end_wg - g6_end_wg) * 128, 12 * 40] Tier-5 slab
    const uint32_t* w4_buf = nullptr;       // [(1152 - g5_end_wg) * 128, 12 * 32] Tier-4 slab
    const float* row_sc = nullptr;          // [147456] per-row scale (sorted order)
    const uint32_t* inv_perm = nullptr;     // [147456] sorted_row -> original_vocab_id
    float* logits = nullptr;                // [147456] output logits (original vocab order)
    uint32_t g6_end_wg = 0u;                // Cumulative Tier-6 boundary (WG count in [0, 1152])
    uint32_t g5_end_wg = 0u;                // Cumulative Tier-5 boundary (g6_end_wg <= g5_end_wg <= 1152)
};

struct RouterInt8GemvParams {
    const uint32_t* q_packed = nullptr;      // [E, H / 4] packed 4x int8 LE (16-B aligned for fast path)
    const float* row_sc = nullptr;           // [E] F32 per-row scale
    const uint16_t* mean_cone_f16 = nullptr; // [H] F16 optional Rank-1 mean-cone g_bar
    const float* x_in = nullptr;             // [M, x_stride_elems] FP32 input (d_sc_in_)
    float* y_out = nullptr;                  // [M, y_stride_elems] FP32 output (router logits)
    uint32_t E = 0u;                         // num_experts (e.g. 512)
    uint32_t H = 0u;                         // hidden_dim (e.g. 3072; divisible by 4)
    uint32_t M = 0u;                         // batch rows (>= 1)
    uint32_t x_stride_elems = 0u;            // >= H
    uint32_t y_stride_elems = 0u;            // >= E
    const int32_t* d_early_stop = nullptr;   // optional graph early-stop device flag
    const float* norm_w_div = nullptr;       // optional [H] F32 shortcut_norm_w for eff_mc (uses_x_norm==1)
};

inline bool validate_router_int8_gemv_params(const RouterInt8GemvParams& p) noexcept {
    if (!p.q_packed || !p.row_sc || !p.x_in || !p.y_out) {
        return false;
    }
    if (p.E == 0u || p.H == 0u || (p.H % 4u) != 0u || p.M == 0u) {
        return false;
    }
    if (p.x_stride_elems < p.H || p.y_stride_elems < p.E) {
        return false;
    }
    return true;
}

struct FusedDlcGemvLoraParams {
    const float* W_stream = nullptr;        // [M, k_stride_f4 * 4] (16B-aligned float4 rows, DLC=1)
    const float* x_in = nullptr;            // [k_f4 * 4] (16B-aligned float4, HOT MALL-cached)
    const float* lora_z = nullptr;          // [lora_r] precomputed A*x (optional when lora_r == 0)
    const float* lora_B = nullptr;          // [M, lora_r] rank-r epilogue (optional when lora_r == 0)
    float* y_out = nullptr;                 // [M] FP32 output
    uint32_t M = 0u;                        // Output rows (> 0; odd tail guarded)
    uint32_t k_f4 = 0u;                     // K / 4 (> 0)
    uint32_t k_stride_f4 = 0u;              // K / 4 + pad_f4 (>= k_f4; +8 for delta*=128 B)
    uint32_t lora_r = 0u;                   // LoRA rank r (0 = pure GEMV)
};

// FP16/BF16 streaming W/B overload (-50% DRAM bandwidth vs FP32).
// Supports pad_f4 = 0 (k_stride_f4 == k_f4) on dense scans.
struct FusedDlcGemvLoraF16Params {
    const uint16_t* W_stream = nullptr;     // [M, k_stride_f4 * 4] FP16/BF16 bits (8B-aligned, DLC=1)
    const float* x_in = nullptr;            // [k_f4 * 4] FP32 (16B-aligned float4, HOT MALL-cached)
    const float* lora_z = nullptr;          // [lora_r] precomputed A*x FP32 (optional when lora_r == 0)
    const uint16_t* lora_B = nullptr;       // [M, lora_r] FP16/BF16 bits rank-r epilogue (optional)
    float* y_out = nullptr;                 // [M] FP32 output
    uint32_t M = 0u;                        // Output rows (> 0; odd tail guarded)
    uint32_t k_f4 = 0u;                     // K / 4 (> 0)
    uint32_t k_stride_f4 = 0u;              // K / 4 + pad_f4 (>= k_f4; 0 pad allowed on dense scans)
    uint32_t lora_r = 0u;                   // LoRA rank r (0 = pure GEMV)
    uint32_t is_bf16 = 0u;                  // 0 = FP16, 1 = BF16
};

// ----------------------------------------------------------------------------
// Coprime Stride Padding Helper (Paket #7 P3: delta* = 128 B)
// Returns the byte padding added to row_bytes so (padded_bytes / cache_line_bytes)
// is coprime (gcd = 1) with num_sets for uniform TCC/MALL set distribution.
// ----------------------------------------------------------------------------
inline constexpr uint32_t coprime_stride_pad_bytes(uint32_t row_bytes,
                                                   uint32_t cache_line_bytes = 128u,
                                                   uint32_t num_sets = 64u) noexcept {
    if (cache_line_bytes == 0u || num_sets <= 1u) {
        return 0u;
    }
    const uint32_t lines = (row_bytes + cache_line_bytes - 1u) / cache_line_bytes;
    const uint32_t base_aligned_bytes = lines * cache_line_bytes;
    uint32_t pad_lines = 0u;
    while (std::gcd(lines + pad_lines, num_sets) != 1u) {
        ++pad_lines;
        if (pad_lines > num_sets) {
            break;
        }
    }
    return (base_aligned_bytes - row_bytes) + pad_lines * cache_line_bytes;
}

// ----------------------------------------------------------------------------
// Pure Host Parameter Validation Helpers
// ----------------------------------------------------------------------------
inline bool is_valid_alpha_0(float alpha_0) noexcept {
    return std::isfinite(alpha_0) && alpha_0 >= kAlpha0Min && alpha_0 <= kAlpha0Max;
}

inline bool validate_k1s_sudot4_params(const K1sSudot4Params& p) noexcept {
    if (!p.acc_base_in || !p.svh_f16 || !p.s_q8 || !p.s_scales ||
        !p.B_q8 || !p.B_scales_f16 || !p.y_out) {
        return false;
    }
    if (p.N_out == 0u || (p.N_out % kK1sSudot4ColsPerWg) != 0u) {
        return false;
    }
    if (p.M < 1u || p.M > kK1sSudot4MaxM) {
        return false;
    }
    if (!is_valid_alpha_0(p.alpha_0)) {
        return false;
    }
    if (p.use_dual_hi > 1u) {
        return false;
    }
    if (p.use_dual_hi == 1u && (!p.B_lo_q8 || !p.B_lo_sc_f16)) {
        return false;
    }
    return true;
}

inline bool validate_k1s_wmma_iu8_params(const K1sWmmaIu8Params& p) noexcept {
    if (!p.acc_base_mat || !p.s_q8 || !p.s_scales ||
        !p.B_q8 || !p.B_scales_f16 || !p.y_out) {
        return false;
    }
    if (p.N_out == 0u || (p.N_out % kK1sWmmaTileN) != 0u) {
        return false;
    }
    if (p.M < kK1sWmmaMinM || p.M > kK1sWmmaMaxM) {
        return false;
    }
    if (!is_valid_alpha_0(p.alpha_0)) {
        return false;
    }
    return true;
}

inline bool validate_lm_head_tiered_654_params(const LmHeadTiered654Params& p) noexcept {
    if (!p.h_in_f16 || !p.row_sc || !p.inv_perm || !p.logits) {
        return false;
    }
    if (p.g6_end_wg > p.g5_end_wg || p.g5_end_wg > kLmHeadTotalWgs) {
        return false;
    }
    const uint32_t w6_wgs = p.g6_end_wg;
    const uint32_t w5_wgs = p.g5_end_wg - p.g6_end_wg;
    const uint32_t w4_wgs = kLmHeadTotalWgs - p.g5_end_wg;
    if (w6_wgs > 0u && !p.w6_buf) return false;
    if (w5_wgs > 0u && !p.w5_buf) return false;
    if (w4_wgs > 0u && !p.w4_buf) return false;
    return true;
}

inline bool validate_fused_dlc_gemv_lora_params(const FusedDlcGemvLoraParams& p) noexcept {
    if (!p.W_stream || !p.x_in || !p.y_out) {
        return false;
    }
    if (p.M == 0u || p.k_f4 == 0u || p.k_stride_f4 < p.k_f4) {
        return false;
    }
    if (p.lora_r > 0u && (!p.lora_z || !p.lora_B)) {
        return false;
    }
    return true;
}

inline bool validate_fused_dlc_gemv_lora_f16_params(const FusedDlcGemvLoraF16Params& p) noexcept {
    if (!p.W_stream || !p.x_in || !p.y_out) {
        return false;
    }
    if (p.M == 0u || p.k_f4 == 0u || p.k_stride_f4 < p.k_f4) {
        return false;
    }
    if (p.is_bf16 > 1u) {
        return false;
    }
    if (p.lora_r > 0u && (!p.lora_z || !p.lora_B)) {
        return false;
    }
    return true;
}

inline float f16_bits_to_f32_host(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float bf16_bits_to_f32_host(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline bool fused_dlc_gemv_lora_f16_cpu_ref(const FusedDlcGemvLoraF16Params& p) noexcept {
    if (!validate_fused_dlc_gemv_lora_f16_params(p)) {
        return false;
    }
    const uint32_t K = p.k_f4 * 4u;
    const size_t row_stride = static_cast<size_t>(p.k_stride_f4) * 4u;
    const bool bf16 = (p.is_bf16 != 0u);
    for (uint32_t row = 0u; row < p.M; ++row) {
        const uint16_t* w_row = p.W_stream + static_cast<size_t>(row) * row_stride;
        float acc = 0.0f;
        for (uint32_t k = 0u; k < K; ++k) {
            const float wv = bf16 ? bf16_bits_to_f32_host(w_row[k]) : f16_bits_to_f32_host(w_row[k]);
            acc = std::fma(wv, p.x_in[k], acc);
        }
        float e = 0.0f;
        if (p.lora_r > 0u) {
            const uint16_t* b_row = p.lora_B + static_cast<size_t>(row) * p.lora_r;
            for (uint32_t j = 0u; j < p.lora_r; ++j) {
                const float bv = bf16 ? bf16_bits_to_f32_host(b_row[j]) : f16_bits_to_f32_host(b_row[j]);
                e = std::fma(bv, p.lora_z[j], e);
            }
        }
        p.y_out[row] = acc + e;
    }
    return true;
}

inline bool router_int8_gemv_cpu_ref(const RouterInt8GemvParams& p) noexcept {
    if (!validate_router_int8_gemv_params(p)) {
        return false;
    }
    if (p.norm_w_div != nullptr) {
        for (uint32_t d = 0u; d < p.H; ++d) {
            const float g = p.norm_w_div[d];
            if (!std::isfinite(g) || g == 0.0f) return false;
        }
    }
    const uint32_t wpr = p.H >> 2;
    for (uint32_t m = 0u; m < p.M; ++m) {
        const float* xm = p.x_in + static_cast<size_t>(m) * p.x_stride_elems;
        float* ym = p.y_out + static_cast<size_t>(m) * p.y_stride_elems;
        auto x_at = [&](uint32_t d) noexcept -> double {
            const float rv = xm[d];
            return static_cast<double>(p.norm_w_div ? (rv / p.norm_w_div[d]) : rv);
        };
        double mc = 0.0;
        if (p.mean_cone_f16 != nullptr) {
            for (uint32_t d = 0u; d < p.H; ++d) {
                mc += static_cast<double>(f16_bits_to_f32_host(p.mean_cone_f16[d])) * x_at(d);
            }
        }
        for (uint32_t e = 0u; e < p.E; ++e) {
            const uint32_t* row = p.q_packed + static_cast<size_t>(e) * wpr;
            double acc = 0.0;
            for (uint32_t w = 0u; w < wpr; ++w) {
                const uint32_t pk = row[w];
                const uint32_t d0 = w << 2;
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const int8_t qi = static_cast<int8_t>((pk >> (k * 8u)) & 0xFFu);
                    acc += static_cast<double>(qi) * x_at(d0 + k);
                }
            }
            ym[e] = static_cast<float>(acc * static_cast<double>(p.row_sc[e]) + mc);
        }
    }
    return true;
}

// Pure C++20 reference matching fused_dlc_gemv_lora_w32_kernel:
//   y[row] = dot(W_stream[row, 0..K-1], x_in[0..K-1]) + dot(lora_B[row, 0..r-1], lora_z[0..r-1])
inline bool fused_dlc_gemv_lora_cpu_ref(const FusedDlcGemvLoraParams& p) noexcept {
    if (!validate_fused_dlc_gemv_lora_params(p)) {
        return false;
    }
    const uint32_t K = p.k_f4 * 4u;
    const size_t row_stride = static_cast<size_t>(p.k_stride_f4) * 4u;
    for (uint32_t row = 0u; row < p.M; ++row) {
        const float* w_row = p.W_stream + static_cast<size_t>(row) * row_stride;
        float acc = 0.0f;
        for (uint32_t k = 0u; k < K; ++k) {
            acc = std::fma(w_row[k], p.x_in[k], acc);
        }
        float e = 0.0f;
        if (p.lora_r > 0u) {
            const float* b_row = p.lora_B + static_cast<size_t>(row) * p.lora_r;
            for (uint32_t j = 0u; j < p.lora_r; ++j) {
                e = std::fma(b_row[j], p.lora_z[j], e);
            }
        }
        p.y_out[row] = acc + e;
    }
    return true;
}

// ----------------------------------------------------------------------------
// Typed Host Launch Declarations (Graph-safe: stream arg, no sync, zero heap)
// Defined ONLY in csrc/nemochonk/nemochonk_v7_rdna3_kernels.cu on HIP builds.
// ----------------------------------------------------------------------------
#if NEFON_V7_RDNA3_HAS_HIP
#ifndef NEFON_HAS_M654_BATCHED
#define NEFON_HAS_M654_BATCHED 1
#endif
bool launch_k1s_int8_sudot4(const K1sSudot4Params& params, StreamHandle stream = nullptr);
bool launch_k1s_int8_wmma_iu8(const K1sWmmaIu8Params& params, StreamHandle stream = nullptr);
bool launch_lm_head_tiered_654_1dispatch(const LmHeadTiered654Params& params,
                                         StreamHandle stream = nullptr);
#if defined(cudaError_t) || defined(__CUDACC__)
cudaError_t launch_lm_head_tiered_654_batched(
    const LmHeadTiered654Params& params,
    int M,
    int h_stride_elems,
    int logits_stride_elems,
    cudaStream_t stream);
#else
hipError_t launch_lm_head_tiered_654_batched(
    const LmHeadTiered654Params& params,
    int M,
    int h_stride_elems,
    int logits_stride_elems,
    hipStream_t stream);
#endif
// M654 Dynamic Batch Cap (W19-5): the batched kernel is dispatched as
// lm_head_tiered_654_batched_kernel<BM> with the compile-time accumulator cap
//   M <= 4 -> BM = 4, M <= 8 -> BM = 8, else (M <= 17) -> BM = 17,
// removing the dead acc iterations (and their VGPRs) for small M. Signature and
// bit-exact logits are unchanged; M == 17 keeps the original ISA.
//
// Tier-6 Hot-Vocab Draft Head (W19-5 / W24-1): runs ONLY the Tier-6 hot-vocabulary
// workgroups [0, g6_end_wg) (0 B extra VRAM) for fast draft_mtp shortlist logits.
// Same contract as launch_lm_head_tiered_654_batched (1 <= M <= 17, strides >= 3072 /
// 147456) except:
//   - only the Tier-6 logits rows are written; all other vocab entries of
//     logits[0..M-1] are left UNMODIFIED -> the caller must mask them (e.g. -inf)
//     before sampling / top-k on the shortlist;
//   - M == 1 uses the single-stage 1dispatch-style Tier-6 kernel (1 x 6 KiB h_in_f16
//     LDS load + 1 __syncthreads()/WG, vs 384 reloads / 768 barriers in batched<4>);
//   - optional d_early_stop != nullptr immediately returns when *d_early_stop != 0
//     (0 B of w6_buf read on skipped chained draft steps);
//   - g6_end_wg == 0 fails closed with InvalidValue (no hot rows).
#if defined(cudaError_t) || defined(__CUDACC__)
cudaError_t launch_lm_head_tiered_654_top6_only(
    const LmHeadTiered654Params& params,
    int M,
    int h_stride_elems,
    int logits_stride_elems,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr);
#else
hipError_t launch_lm_head_tiered_654_top6_only(
    const LmHeadTiered654Params& params,
    int M,
    int h_stride_elems,
    int logits_stride_elems,
    hipStream_t stream,
    const int32_t* d_early_stop = nullptr);
#endif
// Fused Tiered 6/5/4 lm_head + FP32->FP16 + mask_reserved_992_995 + banned_tok/2 + 2-stage Argmax
// (W31-2: replaces launch_f32_to_f16 + lm_head_654 + mask_reserved_logits_992_995 + 2-stage argmax).
//   - Accepts FP32 x_f32 [M, h_stride_elems] directly (params.h_in_f16 is ignored).
//   - Supports M in [1, kLmHeadArgmaxMaxM] (1..12).
//   - When d_logits_out == nullptr (pure greedy fast-path): NEVER writes logits to HBM
//     (saves 1.15-4.6 MiB VRAM R/W per step); params.logits is ignored.
//   - When d_logits_out != nullptr: also writes logits (reserved [992..995] set to -INFINITY
//     when mask_reserved_992_995 is true, matching mask_reserved_logits_992_995) at stride
//     logits_stride_elems.
//   - Optional d_stage_vals / d_stage_idx ([M * 1152]): pass both non-null to use caller
//     scratch, or both nullptr to use bounded static __device__ BSS (72 KiB, zero hipMalloc,
//     graph-safe). Passing only one non-null returns InvalidValue.
//   - Strictly 2 launches on stream:
//       1) 1,152 WGs x 128 thr (1 entry / WG / token -> 8 B per (m, wg))
//       2) M WGs x 128 thr (parallel Wave32/LDS reduction -> d_argmax_out[0..M-1])
//   - Tie-breaking & all-masked fallback match launch_argmax_batch bit-for-bit:
//     strictly larger value wins, ties go to lower original vocab ID; if every token is
//     masked (or <= -FLT_MAX sentinel), falls back to first_unbanned_token(147456, banned_tok, banned_tok2).
#if defined(cudaError_t) || defined(__CUDACC__)
cudaError_t launch_lm_head_tiered_654_1dispatch_argmax(
    const LmHeadTiered654Params& params,
    const float* x_f32,
    int M,
    int h_stride_elems,
    int32_t* d_argmax_out,
    cudaStream_t stream,
    bool mask_reserved_992_995 = false,
    int32_t banned_tok = -1,
    int32_t banned_tok2 = -1,
    float* d_logits_out = nullptr,
    int logits_stride_elems = static_cast<int>(kLmHeadVocabSize),
    float* d_stage_vals = nullptr,
    int32_t* d_stage_idx = nullptr);
#else
hipError_t launch_lm_head_tiered_654_1dispatch_argmax(
    const LmHeadTiered654Params& params,
    const float* x_f32,
    int M,
    int h_stride_elems,
    int32_t* d_argmax_out,
    hipStream_t stream,
    bool mask_reserved_992_995 = false,
    int32_t banned_tok = -1,
    int32_t banned_tok2 = -1,
    float* d_logits_out = nullptr,
    int logits_stride_elems = static_cast<int>(kLmHeadVocabSize),
    float* d_stage_vals = nullptr,
    int32_t* d_stage_idx = nullptr);
#endif
// W32C-2: DoLa-APC Layer-Contrastive Decoding on Tiered 6/5/4 lm_head (<<<M, 256>>>, ~2-4 us).
//   - Scans d_logits_final[m] for max_logit and collects up to 64 APC candidates
//     V_head = { v : L_final[v] >= max_logit + logf(beta) } (exact top-64 on overflow).
//   - Evaluates L_early[v] ONLY on v in V_head using d_h1_normed_f32[m] and the exact
//     tiered 6/5/4 row decoder via d_fwd_perm[v] (global_tok -> srow).
//   - Rewrites d_logits_final[m][v] = L_final[v] - alpha * L_early[v] for v in V_head
//     and -INFINITY for v not in V_head. Optionally emits greedy d_argmax_out[m] directly.
//   - params.h_in_f16 and params.logits may be null (explicit pointers are used).
#if defined(cudaError_t) || defined(__CUDACC__)
cudaError_t launch_dola_apc_m654_kernel(
    const LmHeadTiered654Params& params,
    const int32_t* d_fwd_perm,
    const float* d_h1_normed_f32,
    float* d_logits_final,
    int M,
    int h_stride_elems,
    int logits_stride_elems,
    float alpha,
    float beta,
    int32_t* d_argmax_out,
    cudaStream_t stream,
    bool mask_reserved_992_995 = false,
    int32_t banned_tok = -1,
    int32_t banned_tok2 = -1);
#else
hipError_t launch_dola_apc_m654_kernel(
    const LmHeadTiered654Params& params,
    const int32_t* d_fwd_perm,
    const float* d_h1_normed_f32,
    float* d_logits_final,
    int M,
    int h_stride_elems,
    int logits_stride_elems,
    float alpha,
    float beta,
    int32_t* d_argmax_out,
    hipStream_t stream,
    bool mask_reserved_992_995 = false,
    int32_t banned_tok = -1,
    int32_t banned_tok2 = -1);
#endif
// Core v7 W19-C07 L3-resident 16K Draft-Head (30.7 MiB total in EXL3-5b):
//   - Computes logits = W_draft[draft_vocab, D] * h_in[M, D] in MALL/L3-cached memory
//     (normal cached global loads, NOT DLC=1 bypass!) across EXL3-5b/6b/4b, FP8-E4M3/E5M2,
//     INT8, BF16, and FP16 (matching hf::nemochonk::draft_head_16k::WeightFormat).
//   - 2-stage Wave32 reduction writes TV=0 global token ID d_local_to_global[local_argmax]
//     into d_argmax_global_out[m] (and optional softmax max probability into d_prob_out[m]).
//   - Optional masking suppresses reserved [992..995] and/or up to 2 banned global token IDs
//     before softmax/argmax (when all candidates are masked, outputs -1 / prob 0.0f).
//   - Uses bounded static device partial buffers (48 KiB BSS, zero hipMalloc, graph-safe).
//   - Optional d_early_stop: both stages return immediately when *d_early_stop != 0 (0 B of head
//     weights read, outputs left unmodified). The flag must not change while the head is running.
//   - Returns 0 on success, -1 on invalid args / unsupported format / launch failure.
#if defined(cudaError_t) || defined(__CUDACC__)
int launch_draft_head_16k_argmax_prob(
    const void* d_weights,
    int format_code,                   // matches draft_head_16k::WeightFormat (EXL3-5b / FP8-E4M3 / INT8 / BF16)
    const float* d_row_scale,          // [draft_vocab] FP32 per-row scales (optional for BF16/FP16)
    const uint32_t* d_local_to_global, // [draft_vocab] exact TV=0 global token IDs
    const float* d_h_in,               // [M, D] FP32 hidden states
    int M, int D, int draft_vocab,
    int32_t* d_argmax_global_out,      // [M] global token ID
    float* d_prob_out,                 // [M] softmax max probability (optional)
    cudaStream_t stream,
    bool mask_reserved_992_995 = false,
    int32_t banned_tok = -1,
    int32_t banned_tok2 = -1,
    const int32_t* d_early_stop = nullptr,
    const float* d_logit_delta = nullptr,
    const uint16_t* d_nowait_local_ids = nullptr,
    const int32_t* d_nowait_count = nullptr,
    const float* d_nowait_strength = nullptr,
    uint32_t logit_delta_cols = 0u);

// W35-2: Fused DICE Gumbel-Max inside the L3-resident 16K Draft-Head (0 B extra logits HBM,
//   0 extra kernel launches, 100% HIP-Graph-capturable!).
//   - Picks argmax_v(logit * inv_t + sampler_hash_gumbel(row_seed, m_hash, global_v)) with
//     lower-global_v tie-break using the EXACT bit-for-bit hash of nemochonk_kernels.cu.
//   - d_prob_out (optional) receives the UNPERTURBED softmax probability of the chosen draft token.
//   - When d_dice_row_seeds == nullptr, delegates directly to launch_draft_head_16k_argmax_prob.
//   - Per-row d_dice_inv_temps[m] <= 0.0f runs greedy for that row (exact mix of greedy/sampled!).
//   - d_dice_pos_offsets (optional [M]) overrides m_hash per row; else m_hash = m + dice_pos_offset.
//   - dice_prob_mode: 0 = legacy T=1 softmax prob of Gumbel winner, no min_p truncation;
//                     1 = Wave-82 P0 min_p truncation (via d_dice_min_p_logs / dice_min_p_log)
//                         + temperature-scaled peak softmax prob max_v q_T(v) = 1 / Z_T.
int launch_draft_head_16k_dice_argmax_prob(
    const void* d_weights,
    int format_code,
    const float* d_row_scale,
    const uint32_t* d_local_to_global,
    const float* d_h_in,
    int M, int D, int draft_vocab,
    int32_t* d_argmax_global_out,
    float* d_prob_out,
    const uint64_t* d_dice_row_seeds,
    float dice_inv_temp,
    int dice_pos_offset,
    cudaStream_t stream,
    bool mask_reserved_992_995 = false,
    int32_t banned_tok = -1,
    int32_t banned_tok2 = -1,
    const int32_t* d_early_stop = nullptr,
    const float* d_dice_inv_temps = nullptr,
    const int32_t* d_dice_pos_offsets = nullptr,
    int dice_row_seed_stride = 1,
    const float* d_logit_delta = nullptr,
    const float* d_dice_min_p_logs = nullptr,
    float dice_min_p_log = -__builtin_huge_valf(),
    uint32_t dice_prob_mode = 0u,
    const uint16_t* d_nowait_local_ids = nullptr,
    const int32_t* d_nowait_count = nullptr,
    const float* d_nowait_strength = nullptr,
    uint32_t logit_delta_cols = 0u);

int launch_draft_head_16k_argmax_prob_fused_m1(
    const void* d_weights,
    int format_code,
    const float* d_row_scale,
    const uint32_t* d_local_to_global,
    const float* d_h_in,
    int D, int draft_vocab,
    int32_t* d_argmax_global_out,
    float* d_prob_out,
    cudaStream_t stream,
    bool mask_reserved_992_995 = false,
    int32_t banned_tok = -1,
    int32_t banned_tok2 = -1,
    const int32_t* d_early_stop = nullptr,
    const float* d_logit_delta = nullptr,
    int32_t* d_ctrl_stop = nullptr,
    int32_t* d_ctrl_n_emit = nullptr,
    int32_t* d_ctrl_steps_run = nullptr,
    float* d_ctrl_cum_prob = nullptr,
    int step_d = -1,
    int k_steps = 0,
    bool bellman_mode = false,
    float spec_min = 0.0f,
    float spec_chain1 = 0.0f,
    float spec_chain2 = 0.0f,
    float gate_a = 0.0f,
    float gate_b0 = 0.0f,
    bool spec_always_d0 = false,
    const uint16_t* d_nowait_local_ids = nullptr,
    const int32_t* d_nowait_count = nullptr,
    const float* d_nowait_strength = nullptr,
    uint32_t logit_delta_cols = 0u,
    float* d_entropy_out = nullptr);

int launch_draft_head_16k_dice_argmax_prob_fused_m1(
    const void* d_weights,
    int format_code,
    const float* d_row_scale,
    const uint32_t* d_local_to_global,
    const float* d_h_in,
    int D, int draft_vocab,
    int32_t* d_argmax_global_out,
    float* d_prob_out,
    const uint64_t* d_dice_row_seeds,
    float dice_inv_temp,
    int dice_pos_offset,
    cudaStream_t stream,
    bool mask_reserved_992_995 = false,
    int32_t banned_tok = -1,
    int32_t banned_tok2 = -1,
    const int32_t* d_early_stop = nullptr,
    const float* d_dice_inv_temps = nullptr,
    const int32_t* d_dice_pos_offsets = nullptr,
    const float* d_logit_delta = nullptr,
    const float* d_dice_min_p_logs = nullptr,
    float dice_min_p_log = -__builtin_huge_valf(),
    uint32_t dice_prob_mode = 0u,
    int32_t* d_ctrl_stop = nullptr,
    int32_t* d_ctrl_n_emit = nullptr,
    int32_t* d_ctrl_steps_run = nullptr,
    float* d_ctrl_cum_prob = nullptr,
    int step_d = -1,
    int k_steps = 0,
    bool bellman_mode = false,
    float spec_min = 0.0f,
    float spec_chain1 = 0.0f,
    float spec_chain2 = 0.0f,
    float gate_a = 0.0f,
    float gate_b0 = 0.0f,
    bool spec_always_d0 = false,
    const uint16_t* d_nowait_local_ids = nullptr,
    const int32_t* d_nowait_count = nullptr,
    const float* d_nowait_strength = nullptr,
    uint32_t logit_delta_cols = 0u,
    float* d_entropy_out = nullptr);

// Wave-84 Track D: Single-row DH16 greedy argmax + exact top-2 extraction in the SAME
// 2-stage launch (0 extra kernel launches; 3 KiB static BSS partial buffer, graph-safe).
int launch_draft_head_16k_argmax_top2_prob(
    const void* d_weights,
    int format_code,
    const float* d_row_scale,
    const uint32_t* d_local_to_global,
    const float* d_h_in,
    int D, int draft_vocab,
    int32_t* d_argmax1_global_out,
    float* d_prob1_out,
    int32_t* d_argmax2_global_out,
    float* d_prob2_out,
    cudaStream_t stream,
    bool mask_reserved_992_995 = false,
    int32_t banned_tok = -1,
    int32_t banned_tok2 = -1,
    const int32_t* d_early_stop = nullptr,
    const float* d_logit_delta = nullptr,
    const uint16_t* d_nowait_local_ids = nullptr,
    const int32_t* d_nowait_count = nullptr,
    const float* d_nowait_strength = nullptr,
    uint32_t logit_delta_cols = 0u);
#else
int launch_draft_head_16k_argmax_prob(
    const void* d_weights,
    int format_code,                   // matches draft_head_16k::WeightFormat (EXL3-5b / FP8-E4M3 / INT8 / BF16)
    const float* d_row_scale,          // [draft_vocab] FP32 per-row scales (optional for BF16/FP16)
    const uint32_t* d_local_to_global, // [draft_vocab] exact TV=0 global token IDs
    const float* d_h_in,               // [M, D] FP32 hidden states
    int M, int D, int draft_vocab,
    int32_t* d_argmax_global_out,      // [M] global token ID
    float* d_prob_out,                 // [M] softmax max probability (optional)
    hipStream_t stream,
    bool mask_reserved_992_995 = false,
    int32_t banned_tok = -1,
    int32_t banned_tok2 = -1,
    const int32_t* d_early_stop = nullptr,
    const float* d_logit_delta = nullptr,
    const uint16_t* d_nowait_local_ids = nullptr,
    const int32_t* d_nowait_count = nullptr,
    const float* d_nowait_strength = nullptr,
    uint32_t logit_delta_cols = 0u);

int launch_draft_head_16k_dice_argmax_prob(
    const void* d_weights,
    int format_code,
    const float* d_row_scale,
    const uint32_t* d_local_to_global,
    const float* d_h_in,
    int M, int D, int draft_vocab,
    int32_t* d_argmax_global_out,
    float* d_prob_out,
    const uint64_t* d_dice_row_seeds,
    float dice_inv_temp,
    int dice_pos_offset,
    hipStream_t stream,
    bool mask_reserved_992_995 = false,
    int32_t banned_tok = -1,
    int32_t banned_tok2 = -1,
    const int32_t* d_early_stop = nullptr,
    const float* d_dice_inv_temps = nullptr,
    const int32_t* d_dice_pos_offsets = nullptr,
    int dice_row_seed_stride = 1,
    const float* d_logit_delta = nullptr,
    const float* d_dice_min_p_logs = nullptr,
    float dice_min_p_log = -__builtin_huge_valf(),
    uint32_t dice_prob_mode = 0u,
    const uint16_t* d_nowait_local_ids = nullptr,
    const int32_t* d_nowait_count = nullptr,
    const float* d_nowait_strength = nullptr,
    uint32_t logit_delta_cols = 0u);

// Wave-83 Track 5 (NEFON_MTP_GRAPH_OPT=1): single-launch M=1 draft_head_16k stage1+stage2
// (+ optional fused TurboChip v3 gate on lane 0 when d_ctrl_stop != nullptr).
// Eliminates 2 launches & 2 AQL barriers per MTP step (-6 per K=3 chain), 0 B extra VRAM, 0-ULP parity.
int launch_draft_head_16k_argmax_prob_fused_m1(
    const void* d_weights,
    int format_code,
    const float* d_row_scale,
    const uint32_t* d_local_to_global,
    const float* d_h_in,
    int D, int draft_vocab,
    int32_t* d_argmax_global_out,
    float* d_prob_out,
    hipStream_t stream,
    bool mask_reserved_992_995 = false,
    int32_t banned_tok = -1,
    int32_t banned_tok2 = -1,
    const int32_t* d_early_stop = nullptr,
    const float* d_logit_delta = nullptr,
    int32_t* d_ctrl_stop = nullptr,
    int32_t* d_ctrl_n_emit = nullptr,
    int32_t* d_ctrl_steps_run = nullptr,
    float* d_ctrl_cum_prob = nullptr,
    int step_d = -1,
    int k_steps = 0,
    bool bellman_mode = false,
    float spec_min = 0.0f,
    float spec_chain1 = 0.0f,
    float spec_chain2 = 0.0f,
    float gate_a = 0.0f,
    float gate_b0 = 0.0f,
    bool spec_always_d0 = false,
    const uint16_t* d_nowait_local_ids = nullptr,
    const int32_t* d_nowait_count = nullptr,
    const float* d_nowait_strength = nullptr,
    uint32_t logit_delta_cols = 0u,
    float* d_entropy_out = nullptr);

int launch_draft_head_16k_dice_argmax_prob_fused_m1(
    const void* d_weights,
    int format_code,
    const float* d_row_scale,
    const uint32_t* d_local_to_global,
    const float* d_h_in,
    int D, int draft_vocab,
    int32_t* d_argmax_global_out,
    float* d_prob_out,
    const uint64_t* d_dice_row_seeds,
    float dice_inv_temp,
    int dice_pos_offset,
    hipStream_t stream,
    bool mask_reserved_992_995 = false,
    int32_t banned_tok = -1,
    int32_t banned_tok2 = -1,
    const int32_t* d_early_stop = nullptr,
    const float* d_dice_inv_temps = nullptr,
    const int32_t* d_dice_pos_offsets = nullptr,
    const float* d_logit_delta = nullptr,
    const float* d_dice_min_p_logs = nullptr,
    float dice_min_p_log = -__builtin_huge_valf(),
    uint32_t dice_prob_mode = 0u,
    int32_t* d_ctrl_stop = nullptr,
    int32_t* d_ctrl_n_emit = nullptr,
    int32_t* d_ctrl_steps_run = nullptr,
    float* d_ctrl_cum_prob = nullptr,
    int step_d = -1,
    int k_steps = 0,
    bool bellman_mode = false,
    float spec_min = 0.0f,
    float spec_chain1 = 0.0f,
    float spec_chain2 = 0.0f,
    float gate_a = 0.0f,
    float gate_b0 = 0.0f,
    bool spec_always_d0 = false,
    const uint16_t* d_nowait_local_ids = nullptr,
    const int32_t* d_nowait_count = nullptr,
    const float* d_nowait_strength = nullptr,
    uint32_t logit_delta_cols = 0u,
    float* d_entropy_out = nullptr);

int launch_draft_head_16k_argmax_top2_prob(
    const void* d_weights,
    int format_code,
    const float* d_row_scale,
    const uint32_t* d_local_to_global,
    const float* d_h_in,
    int D, int draft_vocab,
    int32_t* d_argmax1_global_out,
    float* d_prob1_out,
    int32_t* d_argmax2_global_out,
    float* d_prob2_out,
    hipStream_t stream,
    bool mask_reserved_992_995 = false,
    int32_t banned_tok = -1,
    int32_t banned_tok2 = -1,
    const int32_t* d_early_stop = nullptr,
    const float* d_logit_delta = nullptr,
    const uint16_t* d_nowait_local_ids = nullptr,
    const int32_t* d_nowait_count = nullptr,
    const float* d_nowait_strength = nullptr,
    uint32_t logit_delta_cols = 0u);
#endif
bool launch_fused_dlc_gemv_lora_w32(const FusedDlcGemvLoraParams& params,
                                    StreamHandle stream = nullptr);
bool launch_fused_dlc_gemv_lora_f16_w32(const FusedDlcGemvLoraF16Params& params,
                                        StreamHandle stream = nullptr);

// Wave-88 T1: MTP-DiagSplit (+6 KiB diagonal skip y[m, i] += diag_h[i] * cat_in[m, H + i])
bool launch_nemochonk_mtp_diagsplit_add(
    float* y,
    const float* cat_in,
    const float* diag_h,
    int M,
    int H,
    StreamHandle stream = nullptr,
    const int32_t* d_early_stop = nullptr);

// Wave-88 T1: Tiered 8/5/4 lm_head launchers (reuses LmHeadTiered654Params: w6_buf/g6_end_wg hold Tier-8).
bool launch_lm_head_tiered_854_1dispatch(const LmHeadTiered654Params& params,
                                         StreamHandle stream = nullptr);
#if defined(cudaError_t) || defined(__CUDACC__)
cudaError_t launch_lm_head_tiered_854_batched(
    const LmHeadTiered654Params& params,
    int M, int h_stride_elems, int logits_stride_elems, cudaStream_t stream);
cudaError_t launch_lm_head_tiered_854_top8_only(
    const LmHeadTiered654Params& params,
    int M, int h_stride_elems, int logits_stride_elems, cudaStream_t stream,
    const int32_t* d_early_stop = nullptr);
cudaError_t launch_lm_head_tiered_854_1dispatch_argmax(
    const LmHeadTiered654Params& params,
    const float* x_f32, int M, int h_stride_elems, int32_t* d_argmax_out,
    cudaStream_t stream,
    bool mask_reserved_992_995 = false, int32_t banned_tok = -1, int32_t banned_tok2 = -1,
    float* d_logits_out = nullptr, int logits_stride_elems = static_cast<int>(kLmHeadVocabSize),
    float* d_stage_vals = nullptr, int32_t* d_stage_idx = nullptr);
cudaError_t launch_dola_apc_m854_kernel(
    const LmHeadTiered654Params& params,
    const int32_t* d_fwd_perm, const float* d_h1_normed_f32, float* d_logits_final,
    int M, int h_stride_elems, int logits_stride_elems,
    float alpha, float beta, int32_t* d_argmax_out, cudaStream_t stream,
    bool mask_reserved_992_995 = false, int32_t banned_tok = -1, int32_t banned_tok2 = -1);
#else
hipError_t launch_lm_head_tiered_854_batched(
    const LmHeadTiered654Params& params,
    int M, int h_stride_elems, int logits_stride_elems, hipStream_t stream);
hipError_t launch_lm_head_tiered_854_top8_only(
    const LmHeadTiered654Params& params,
    int M, int h_stride_elems, int logits_stride_elems, hipStream_t stream,
    const int32_t* d_early_stop = nullptr);
hipError_t launch_lm_head_tiered_854_1dispatch_argmax(
    const LmHeadTiered654Params& params,
    const float* x_f32, int M, int h_stride_elems, int32_t* d_argmax_out,
    hipStream_t stream,
    bool mask_reserved_992_995 = false, int32_t banned_tok = -1, int32_t banned_tok2 = -1,
    float* d_logits_out = nullptr, int logits_stride_elems = static_cast<int>(kLmHeadVocabSize),
    float* d_stage_vals = nullptr, int32_t* d_stage_idx = nullptr);
hipError_t launch_dola_apc_m854_kernel(
    const LmHeadTiered654Params& params,
    const int32_t* d_fwd_perm, const float* d_h1_normed_f32, float* d_logits_final,
    int M, int h_stride_elems, int logits_stride_elems,
    float alpha, float beta, int32_t* d_argmax_out, hipStream_t stream,
    bool mask_reserved_992_995 = false, int32_t banned_tok = -1, int32_t banned_tok2 = -1);
#endif

// Wave-89 T5: M854 int8_sym zero-LDS Tier-0 LM-Head + Router-PhantomFold INT8 GEMV
bool launch_lm_head_tiered_854_int8sym_1dispatch(const LmHeadTiered654Params& params,
                                                 StreamHandle stream = nullptr);
#if defined(cudaError_t) || defined(__CUDACC__)
cudaError_t launch_lm_head_tiered_854_int8sym_batched(
    const LmHeadTiered654Params& params,
    int M,
    int h_stride_elems,
    int logits_stride_elems,
    cudaStream_t stream);
cudaError_t launch_lm_head_tiered_854_int8sym_top8_only(
    const LmHeadTiered654Params& params,
    int M,
    int h_stride_elems,
    int logits_stride_elems,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr);
cudaError_t launch_lm_head_tiered_854_int8sym_1dispatch_argmax(
    const LmHeadTiered654Params& params,
    const float* x_f32,
    int M,
    int h_stride_elems,
    int32_t* d_argmax_out,
    cudaStream_t stream,
    bool mask_reserved_992_995 = false,
    int32_t banned_tok = -1,
    int32_t banned_tok2 = -1,
    float* d_logits_out = nullptr,
    int logits_stride_elems = static_cast<int>(kLmHeadVocabSize),
    float* d_stage_vals = nullptr,
    int32_t* d_stage_idx = nullptr);
cudaError_t launch_dola_apc_m854_int8sym_kernel(
    const LmHeadTiered654Params& params,
    const int32_t* d_fwd_perm,
    const float* d_h1_normed_f32,
    float* d_logits_final,
    int M,
    int h_stride_elems,
    int logits_stride_elems,
    float alpha,
    float beta,
    int32_t* d_argmax_out,
    cudaStream_t stream,
    bool mask_reserved_992_995 = false,
    int32_t banned_tok = -1,
    int32_t banned_tok2 = -1);
cudaError_t launch_router_int8_gemv(
    const RouterInt8GemvParams& params,
    cudaStream_t stream);
#else
hipError_t launch_lm_head_tiered_854_int8sym_batched(
    const LmHeadTiered654Params& params,
    int M,
    int h_stride_elems,
    int logits_stride_elems,
    hipStream_t stream);
hipError_t launch_lm_head_tiered_854_int8sym_top8_only(
    const LmHeadTiered654Params& params,
    int M,
    int h_stride_elems,
    int logits_stride_elems,
    hipStream_t stream,
    const int32_t* d_early_stop = nullptr);
hipError_t launch_lm_head_tiered_854_int8sym_1dispatch_argmax(
    const LmHeadTiered654Params& params,
    const float* x_f32,
    int M,
    int h_stride_elems,
    int32_t* d_argmax_out,
    hipStream_t stream,
    bool mask_reserved_992_995 = false,
    int32_t banned_tok = -1,
    int32_t banned_tok2 = -1,
    float* d_logits_out = nullptr,
    int logits_stride_elems = static_cast<int>(kLmHeadVocabSize),
    float* d_stage_vals = nullptr,
    int32_t* d_stage_idx = nullptr);
hipError_t launch_dola_apc_m854_int8sym_kernel(
    const LmHeadTiered654Params& params,
    const int32_t* d_fwd_perm,
    const float* d_h1_normed_f32,
    float* d_logits_final,
    int M,
    int h_stride_elems,
    int logits_stride_elems,
    float alpha,
    float beta,
    int32_t* d_argmax_out,
    hipStream_t stream,
    bool mask_reserved_992_995 = false,
    int32_t banned_tok = -1,
    int32_t banned_tok2 = -1);
hipError_t launch_router_int8_gemv(
    const RouterInt8GemvParams& params,
    hipStream_t stream);
#endif
#else
inline bool launch_k1s_int8_sudot4(const K1sSudot4Params& params,
                                   StreamHandle stream = nullptr) noexcept {
    (void)params;
    (void)stream;
    return false;
}

inline bool launch_k1s_int8_wmma_iu8(const K1sWmmaIu8Params& params,
                                     StreamHandle stream = nullptr) noexcept {
    (void)params;
    (void)stream;
    return false;
}

inline bool launch_lm_head_tiered_654_1dispatch(const LmHeadTiered654Params& params,
                                                StreamHandle stream = nullptr) noexcept {
    (void)params;
    (void)stream;
    return false;
}

#if !defined(__HIP_PLATFORM_AMD__) && !defined(__CUDACC__)
inline int launch_lm_head_tiered_654_batched(
    const LmHeadTiered654Params& params,
    int M,
    int h_stride_elems,
    int logits_stride_elems,
    StreamHandle stream = nullptr) noexcept {
    (void)params;
    (void)M;
    (void)h_stride_elems;
    (void)logits_stride_elems;
    (void)stream;
    return -1;
}

inline int launch_lm_head_tiered_654_top6_only(
    const LmHeadTiered654Params& params,
    int M,
    int h_stride_elems,
    int logits_stride_elems,
    StreamHandle stream = nullptr,
    const int32_t* d_early_stop = nullptr) noexcept {
    (void)params;
    (void)M;
    (void)h_stride_elems;
    (void)logits_stride_elems;
    (void)stream;
    (void)d_early_stop;
    return -1;
}

inline int launch_lm_head_tiered_654_1dispatch_argmax(
    const LmHeadTiered654Params& params,
    const float* x_f32,
    int M,
    int h_stride_elems,
    int32_t* d_argmax_out,
    StreamHandle stream = nullptr,
    bool mask_reserved_992_995 = false,
    int32_t banned_tok = -1,
    int32_t banned_tok2 = -1,
    float* d_logits_out = nullptr,
    int logits_stride_elems = static_cast<int>(kLmHeadVocabSize),
    float* d_stage_vals = nullptr,
    int32_t* d_stage_idx = nullptr) noexcept {
    (void)params;
    (void)x_f32;
    (void)M;
    (void)h_stride_elems;
    (void)d_argmax_out;
    (void)stream;
    (void)mask_reserved_992_995;
    (void)banned_tok;
    (void)banned_tok2;
    (void)d_logits_out;
    (void)logits_stride_elems;
    (void)d_stage_vals;
    (void)d_stage_idx;
    return -1;
}

inline int launch_dola_apc_m654_kernel(
    const LmHeadTiered654Params& params,
    const int32_t* d_fwd_perm,
    const float* d_h1_normed_f32,
    float* d_logits_final,
    int M,
    int h_stride_elems,
    int logits_stride_elems,
    float alpha,
    float beta = 0.1f,
    int32_t* d_argmax_out = nullptr,
    StreamHandle stream = nullptr,
    bool mask_reserved_992_995 = false,
    int32_t banned_tok = -1,
    int32_t banned_tok2 = -1) noexcept {
    (void)params;
    (void)d_fwd_perm;
    (void)d_h1_normed_f32;
    (void)d_logits_final;
    (void)M;
    (void)h_stride_elems;
    (void)logits_stride_elems;
    (void)alpha;
    (void)beta;
    (void)d_argmax_out;
    (void)stream;
    (void)mask_reserved_992_995;
    (void)banned_tok;
    (void)banned_tok2;
    return -1;
}
#endif

inline int launch_draft_head_16k_argmax_prob(
    const void* d_weights,
    int format_code,
    const float* d_row_scale,
    const uint32_t* d_local_to_global,
    const float* d_h_in,
    int M, int D, int draft_vocab,
    int32_t* d_argmax_global_out,
    float* d_prob_out,
    StreamHandle stream = nullptr,
    bool mask_reserved_992_995 = false,
    int32_t banned_tok = -1,
    int32_t banned_tok2 = -1,
    const int32_t* d_early_stop = nullptr,
    const float* d_logit_delta = nullptr,
    const uint16_t* d_nowait_local_ids = nullptr,
    const int32_t* d_nowait_count = nullptr,
    const float* d_nowait_strength = nullptr,
    uint32_t logit_delta_cols = 0u) noexcept {
    (void)d_weights;
    (void)format_code;
    (void)d_row_scale;
    (void)d_local_to_global;
    (void)d_h_in;
    (void)M;
    (void)D;
    (void)draft_vocab;
    (void)d_argmax_global_out;
    (void)d_prob_out;
    (void)stream;
    (void)mask_reserved_992_995;
    (void)banned_tok;
    (void)banned_tok2;
    (void)d_early_stop;
    (void)d_logit_delta;
    (void)d_nowait_local_ids;
    (void)d_nowait_count;
    (void)d_nowait_strength;
    (void)logit_delta_cols;
    return -1;
}

inline int launch_draft_head_16k_dice_argmax_prob(
    const void* d_weights,
    int format_code,
    const float* d_row_scale,
    const uint32_t* d_local_to_global,
    const float* d_h_in,
    int M, int D, int draft_vocab,
    int32_t* d_argmax_global_out,
    float* d_prob_out,
    const uint64_t* d_dice_row_seeds,
    float dice_inv_temp,
    int dice_pos_offset,
    StreamHandle stream = nullptr,
    bool mask_reserved_992_995 = false,
    int32_t banned_tok = -1,
    int32_t banned_tok2 = -1,
    const int32_t* d_early_stop = nullptr,
    const float* d_dice_inv_temps = nullptr,
    const int32_t* d_dice_pos_offsets = nullptr,
    int dice_row_seed_stride = 1,
    const float* d_logit_delta = nullptr,
    const float* d_dice_min_p_logs = nullptr,
    float dice_min_p_log = -__builtin_huge_valf(),
    uint32_t dice_prob_mode = 0u,
    const uint16_t* d_nowait_local_ids = nullptr,
    const int32_t* d_nowait_count = nullptr,
    const float* d_nowait_strength = nullptr,
    uint32_t logit_delta_cols = 0u) noexcept {
    (void)d_weights; (void)format_code; (void)d_row_scale; (void)d_local_to_global;
    (void)d_h_in; (void)M; (void)D; (void)draft_vocab;
    (void)d_argmax_global_out; (void)d_prob_out;
    (void)d_dice_row_seeds; (void)dice_inv_temp; (void)dice_pos_offset;
    (void)stream; (void)mask_reserved_992_995; (void)banned_tok; (void)banned_tok2;
    (void)d_early_stop; (void)d_dice_inv_temps; (void)d_dice_pos_offsets;
    (void)dice_row_seed_stride; (void)d_logit_delta;
    (void)d_dice_min_p_logs; (void)dice_min_p_log; (void)dice_prob_mode;
    (void)d_nowait_local_ids; (void)d_nowait_count; (void)d_nowait_strength;
    (void)logit_delta_cols;
    return -1;
}

inline int launch_draft_head_16k_argmax_top2_prob(
    const void* d_weights,
    int format_code,
    const float* d_row_scale,
    const uint32_t* d_local_to_global,
    const float* d_h_in,
    int D, int draft_vocab,
    int32_t* d_argmax1_global_out,
    float* d_prob1_out,
    int32_t* d_argmax2_global_out,
    float* d_prob2_out,
    StreamHandle stream = nullptr,
    bool mask_reserved_992_995 = false,
    int32_t banned_tok = -1,
    int32_t banned_tok2 = -1,
    const int32_t* d_early_stop = nullptr,
    const float* d_logit_delta = nullptr,
    const uint16_t* d_nowait_local_ids = nullptr,
    const int32_t* d_nowait_count = nullptr,
    const float* d_nowait_strength = nullptr,
    uint32_t logit_delta_cols = 0u) noexcept {
    (void)d_weights; (void)format_code; (void)d_row_scale; (void)d_local_to_global;
    (void)d_h_in; (void)D; (void)draft_vocab;
    (void)d_argmax1_global_out; (void)d_prob1_out;
    (void)d_argmax2_global_out; (void)d_prob2_out;
    (void)stream; (void)mask_reserved_992_995; (void)banned_tok; (void)banned_tok2;
    (void)d_early_stop; (void)d_logit_delta;
    (void)d_nowait_local_ids; (void)d_nowait_count; (void)d_nowait_strength;
    (void)logit_delta_cols;
    return -1;
}

inline bool launch_fused_dlc_gemv_lora_w32(const FusedDlcGemvLoraParams& params,
                                           StreamHandle stream = nullptr) noexcept {
    (void)params;
    (void)stream;
    return false;
}

inline bool launch_fused_dlc_gemv_lora_f16_w32(const FusedDlcGemvLoraF16Params& params,
                                               StreamHandle stream = nullptr) noexcept {
    (void)params;
    (void)stream;
    return false;
}

inline bool launch_nemochonk_mtp_diagsplit_add(
    float* y,
    const float* cat_in,
    const float* diag_h,
    int M,
    int H,
    StreamHandle stream = nullptr,
    const int32_t* d_early_stop = nullptr) noexcept {
    (void)y; (void)cat_in; (void)diag_h; (void)M; (void)H; (void)stream; (void)d_early_stop;
    return false;
}

inline bool launch_lm_head_tiered_854_1dispatch(const LmHeadTiered654Params& params,
                                                StreamHandle stream = nullptr) noexcept {
    (void)params; (void)stream; return false;
}

#if !defined(__HIP_PLATFORM_AMD__) && !defined(__CUDACC__)
inline int launch_lm_head_tiered_854_batched(
    const LmHeadTiered654Params& params, int M, int h_stride_elems, int logits_stride_elems,
    StreamHandle stream = nullptr) noexcept {
    (void)params; (void)M; (void)h_stride_elems; (void)logits_stride_elems; (void)stream; return -1;
}

inline int launch_lm_head_tiered_854_top8_only(
    const LmHeadTiered654Params& params, int M, int h_stride_elems, int logits_stride_elems,
    StreamHandle stream = nullptr, const int32_t* d_early_stop = nullptr) noexcept {
    (void)params; (void)M; (void)h_stride_elems; (void)logits_stride_elems;
    (void)stream; (void)d_early_stop; return -1;
}

inline int launch_lm_head_tiered_854_1dispatch_argmax(
    const LmHeadTiered654Params& params, const float* x_f32, int M, int h_stride_elems,
    int32_t* d_argmax_out, StreamHandle stream = nullptr,
    bool mask_reserved_992_995 = false, int32_t banned_tok = -1, int32_t banned_tok2 = -1,
    float* d_logits_out = nullptr, int logits_stride_elems = static_cast<int>(kLmHeadVocabSize),
    float* d_stage_vals = nullptr, int32_t* d_stage_idx = nullptr) noexcept {
    (void)params; (void)x_f32; (void)M; (void)h_stride_elems; (void)d_argmax_out; (void)stream;
    (void)mask_reserved_992_995; (void)banned_tok; (void)banned_tok2; (void)d_logits_out;
    (void)logits_stride_elems; (void)d_stage_vals; (void)d_stage_idx; return -1;
}

inline int launch_dola_apc_m854_kernel(
    const LmHeadTiered654Params& params, const int32_t* d_fwd_perm, const float* d_h1_normed_f32,
    float* d_logits_final, int M, int h_stride_elems, int logits_stride_elems,
    float alpha, float beta = 0.1f, int32_t* d_argmax_out = nullptr, StreamHandle stream = nullptr,
    bool mask_reserved_992_995 = false, int32_t banned_tok = -1, int32_t banned_tok2 = -1) noexcept {
    (void)params; (void)d_fwd_perm; (void)d_h1_normed_f32; (void)d_logits_final;
    (void)M; (void)h_stride_elems; (void)logits_stride_elems; (void)alpha; (void)beta;
    (void)d_argmax_out; (void)stream; (void)mask_reserved_992_995; (void)banned_tok; (void)banned_tok2;
    return -1;
}
#endif

inline bool launch_lm_head_tiered_854_int8sym_1dispatch(const LmHeadTiered654Params& params,
                                                        StreamHandle stream = nullptr) noexcept {
    (void)params; (void)stream; return false;
}

#if !defined(__HIP_PLATFORM_AMD__) && !defined(__CUDACC__)
inline int launch_lm_head_tiered_854_int8sym_batched(
    const LmHeadTiered654Params& params, int M, int h_stride_elems, int logits_stride_elems,
    StreamHandle stream = nullptr) noexcept {
    (void)params; (void)M; (void)h_stride_elems; (void)logits_stride_elems; (void)stream; return -1;
}

inline int launch_lm_head_tiered_854_int8sym_top8_only(
    const LmHeadTiered654Params& params, int M, int h_stride_elems, int logits_stride_elems,
    StreamHandle stream = nullptr, const int32_t* d_early_stop = nullptr) noexcept {
    (void)params; (void)M; (void)h_stride_elems; (void)logits_stride_elems;
    (void)stream; (void)d_early_stop; return -1;
}

inline int launch_lm_head_tiered_854_int8sym_1dispatch_argmax(
    const LmHeadTiered654Params& params, const float* x_f32, int M, int h_stride_elems,
    int32_t* d_argmax_out, StreamHandle stream = nullptr, bool mask_reserved_992_995 = false,
    int32_t banned_tok = -1, int32_t banned_tok2 = -1, float* d_logits_out = nullptr,
    int logits_stride_elems = static_cast<int>(kLmHeadVocabSize),
    float* d_stage_vals = nullptr, int32_t* d_stage_idx = nullptr) noexcept {
    (void)params; (void)x_f32; (void)M; (void)h_stride_elems; (void)d_argmax_out;
    (void)stream; (void)mask_reserved_992_995; (void)banned_tok; (void)banned_tok2;
    (void)d_logits_out; (void)logits_stride_elems; (void)d_stage_vals; (void)d_stage_idx;
    return -1;
}

inline int launch_dola_apc_m854_int8sym_kernel(
    const LmHeadTiered654Params& params, const int32_t* d_fwd_perm, const float* d_h1_normed_f32,
    float* d_logits_final, int M, int h_stride_elems, int logits_stride_elems, float alpha,
    float beta = 0.1f, int32_t* d_argmax_out = nullptr, StreamHandle stream = nullptr,
    bool mask_reserved_992_995 = false, int32_t banned_tok = -1,
    int32_t banned_tok2 = -1) noexcept {
    (void)params; (void)d_fwd_perm; (void)d_h1_normed_f32; (void)d_logits_final;
    (void)M; (void)h_stride_elems; (void)logits_stride_elems; (void)alpha; (void)beta;
    (void)d_argmax_out; (void)stream; (void)mask_reserved_992_995; (void)banned_tok;
    (void)banned_tok2; return -1;
}

inline int launch_router_int8_gemv(const RouterInt8GemvParams& params,
                                   StreamHandle stream = nullptr) noexcept {
    (void)params; (void)stream; return -1;
}
#endif
#endif

}  // namespace v7_rdna3
}  // namespace nemochonk
}  // namespace hf
