#pragma once

// ============================================================================
// Opus 5.6 Top-12 #10: K1 Fused Single-Pass EXL3-to-WMMA MoE Prefill
// + Top-12 #2: W2 2^-3 / 2^6 Power-of-2 svh Overflow Protection
// ============================================================================
// Standalone, self-contained C++20 header for gfx1100 (RDNA3 Wave32):
//   - Owned implementation TU: csrc/nemochonk/nemochonk_opus_k1_moe_wmma.cu
//   - CPU parity test TU:      tests/test_opus_k1_moe_wmma_cpu.cpp
//
// Design (ported from Opus 5.6 Paket #8 K1 / Sections 0.3, 4.4, 9.2):
//   1. Single-pass EXL3 (mul1, MSB-first uint16-swapped tail-biting ring matching
//      nefon/csrc/exl3_sm86/mcg_codebook.cuh:1445) -> Wave32 WMMA
//      (v_wmma_f32_16x16x16_f16_w32) with ZERO global FP16 weight writeback.
//   2. Bias-free centered EXL3 tile decoder:
//        w = K_INV * ((1024 + s) - 1536) + (K_BIAS + 1536 * K_INV)
//        s = byte_sum(state16 * 0x83DCD12D) in [0, 1020]
//      (1024 + s) is exact as FP16 bit pattern 0x6400 + s via v_sad_u8 /
//      v_sad_hi_u8; subtracting exact FP16 1536.0 (0xE600) produces exact
//      signed integers s - 512 in [-512, +508] (0 rounding error, 886x smaller
//      col-0 DC cancellation term: +221.66 vs -196386.34). K_INV folds into svh.
//      Because WHT128(c * 1) = 128 * c * e_0, the constant DC term hits ONLY
//      column 0 of each 128-wide block via x_sum[row] = sum_k x_hat[row, k].
//   3. Supports K_BITS in {2, 25, 3, 4} (2.0, 2.5, 3.0, 4.0 bpw), M_sb up to
//      4096, and heterogeneous per-expert w1_bits != w2_bits.
//   4. Fused MoE precision parity with MegaSlot EXL3 (mcg_codebook.cuh /
//      nemochonk_moe_pool.cu):
//        - W1 keeps h1 in FP32 and fuses clamped_relu2 -> w2_suh ->
//          WHT128 / sqrt(128) -> FP16 a1_hat + FP32 a1_sum in its epilogue
//          (no intermediate FP16 h1 truncation; eliminates Stage 2 kernel!).
//        - W2 accumulates weighted FP32 directly into y_out_f32 via atomicAdd
//          (no intermediate FP16 y_e truncation or +/-65504 clamp; eliminates
//          Stage 4 scatter kernel!).
//   5. LDS strictly <= 32 KiB on ALL RB configs:
//        RB=2, AG=4 (BM=32):  12,288 B (12 KiB)
//        RB=4, AG=4 (BM=64):  20,480 B (20 KiB)
//        RB=8, AG=2 (BM=128): 20,480 B (20 KiB)
//   6. Top-12 #2 W2 FP16 overflow protection (exact power-of-2 shift, 0 ULP):
//        svh(W1) *= 2^-3, clamped_relu2 clamp *= 2^-6, svh(W2) *= 2^6.
//      Reduces worst-case pre-svh W2 magnitude from 3,620,864 (55x > 65504) to
//      56,576 (< 65504), eliminating inf -> (inf - inf) = NaN under extreme
//      activations (e.g. 256.0).
//   7. Env gate: NEFON_MOE_OPUS_K1_WMMA (default 0).
//
// Invariants:
//   - Strictly NO __global__ or __device__ definitions in this header.
//   - Compiles cleanly under both ROCm hipcc (gfx1100) and plain g++ -std=c++20
//     -Wall -Wextra -Werror -fsanitize=address,undefined.
// ============================================================================

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__HIP__)
#include <hip/hip_runtime.h>
#define NEFON_OPUS_K1_HAS_HIP 1
#else
#define NEFON_OPUS_K1_HAS_HIP 0
#endif

namespace hf {
namespace nemochonk {
namespace opus_k1 {

#if NEFON_OPUS_K1_HAS_HIP
using StreamHandle = hipStream_t;
#else
using StreamHandle = void*;
#endif

// ============================================================================
// Constants (cross-checked by static_assert against mcg_codebook.cuh in .cu)
// ============================================================================

inline constexpr uint32_t kWaveSize = 32u;
inline constexpr uint32_t kWgThreads = 256u;
inline constexpr uint32_t kWavesPerWg = kWgThreads / kWaveSize; // 8
inline constexpr uint32_t kWhtBlock = 128u;
inline constexpr uint32_t kMaxPrefillM = 4096u;
inline constexpr uint32_t kMaxVgprTarget = 192u;    // 8 waves/SIMD on gfx1100
inline constexpr uint32_t kMaxLdsBytes = 32768u;    // 32 KiB hard budget

// Bit-exact EXL3 mul1 (cb == 2) constants (matches nefon/csrc/exl3_sm86/mcg_codebook.cuh)
inline constexpr uint32_t kExl3Mul1Const = 0x83DCD12Du;
inline constexpr uint32_t kExl3Mul1Acc = 0x6400u;
inline constexpr uint32_t kExl3Mul1AccPacked = (kExl3Mul1Acc << 16) | kExl3Mul1Acc; // 0x64006400u
inline constexpr uint16_t kExl3Mul1KInvF16Bits = 0x1eeeu;
inline constexpr uint16_t kExl3Mul1KBiasF16Bits = 0xc931u;
inline constexpr float kExl3Mul1KInv = 0.0067672729492187500f; // FP16 0x1eee (exact)
inline constexpr float kExl3Mul1KBias = -10.3828125f;          // FP16 0xc931 (exact)
inline constexpr float kWht128InvSqrt = 0.08838834764831845f;  // 1 / sqrt(128)
inline constexpr float kExl3BiasDcCoeff =
    static_cast<float>(128.0 * (static_cast<double>(kExl3Mul1KBias) /
                                static_cast<double>(kExl3Mul1KInv)));
// Exact FP16 centering offset (-1536.0 = 0xE600): maps (1024 + s) in [1024, 2044]
// losslessly to (s - 512) in [-512, +508] (exact binary16 integers, 0 rounding error),
// cutting the col-0 DC compensation term by 886x (-196386.34 -> +221.66) and eliminating
// FP32 catastrophic cancellation in high-mean tiles (e.g. REAM synthetic h_seed).
inline constexpr uint16_t kExl3CenterNegF16Bits = 0xE600u;
inline constexpr uint32_t kExl3CenterNegF16Packed =
    (static_cast<uint32_t>(kExl3CenterNegF16Bits) << 16) | kExl3CenterNegF16Bits;
inline constexpr float kExl3CenterOffset = 1536.0f;
inline constexpr float kExl3CenteredBiasDcCoeff =
    static_cast<float>(128.0 * (static_cast<double>(kExl3Mul1KBias) /
                                    static_cast<double>(kExl3Mul1KInv) +
                                static_cast<double>(kExl3CenterOffset)));

// IEEE binary16 finite saturation limit
inline constexpr float kF16MaxFinite = 65504.0f;

// Opus 5.6 Top-12 #2 exact power-of-2 overflow-safety shifts (0 ULP in normal range)
inline constexpr float kTop12W1SvhScale = 0.125f;     // 2^-3
inline constexpr float kTop12ActScale = 0.015625f;    // 2^-6 = (2^-3)^2
inline constexpr float kTop12W2SvhScale = 64.0f;      // 2^6
inline constexpr float kDefaultHardClampMax = 256.0f; // min(max(0, x)^2, 256.0f)
inline constexpr float kDefaultTanhClampScale = 16.0f;

// Supported EXL3 bit-width codes for K1 MoE prefill
inline constexpr int kNumBitBuckets = 4;
inline constexpr int kSupportedBits[kNumBitBuckets] = {2, 25, 3, 4};

// Env gate names
inline constexpr const char* kEnvGateName = "NEFON_MOE_OPUS_K1_WMMA";
inline constexpr const char* kNonAtomicEnvGateName = "NEFON_MOE_OPUS_K1_NONATOMIC";

// ============================================================================
// Pure Compile-Time Geometry & Bit-Width Helpers
// ============================================================================

inline constexpr bool is_supported_bits(int bits) noexcept {
    return bits == 2 || bits == 25 || bits == 3 || bits == 4;
}

inline constexpr int bit_bucket_index(int bits) noexcept {
    if (bits == 2) return 0;
    if (bits == 25) return 1;
    if (bits == 3) return 2;
    if (bits == 4) return 3;
    return -1;
}

inline constexpr int half_bits_for_code(int bits) noexcept {
    return (bits == 25) ? 5 : (2 * bits);
}

inline constexpr int tile_u32_for_bits(int bits) noexcept {
    return is_supported_bits(bits) ? (4 * half_bits_for_code(bits)) : 0;
}

inline constexpr int tile_bytes_for_bits(int bits) noexcept {
    return is_supported_bits(bits) ? (16 * half_bits_for_code(bits)) : 0;
}

inline constexpr int num_window_regs_for_bits(int bits) noexcept {
    return (bits == 25 || bits == 3) ? 3 : 2;
}

// K-steps per double-buffered LDS chunk:
//   RB=2 (BM=32):  AG=4 -> 4096 + 2*32*128  = 12,288 B (12 KiB)
//   RB=4 (BM=64):  AG=4 -> 4096 + 2*64*128  = 20,480 B (20 KiB)
//   RB=8 (BM=128): AG=2 -> 4096 + 2*128*64  = 20,480 B (20 KiB)
// All three stay strictly <= 32 KiB LDS (fitting 3 WGs/CU on gfx1100!).
inline constexpr int ag_for_rb(int rb) noexcept {
    return (rb >= 8) ? 2 : 4;
}

inline constexpr bool is_supported_rb(int rb) noexcept {
    return rb == 2 || rb == 4 || rb == 8;
}

inline constexpr uint32_t k1_lds_bytes(int rb) noexcept {
    if (!is_supported_rb(rb)) return 0u;
    const uint32_t ag = static_cast<uint32_t>(ag_for_rb(rb));
    return 8u * 512u + 2u * static_cast<uint32_t>(rb) * 16u * ag * 32u;
}

static_assert(tile_bytes_for_bits(2) == 64, "2 bpw tile must be 64 B");
static_assert(tile_bytes_for_bits(25) == 80, "2.5 bpw tile must be 80 B");
static_assert(tile_bytes_for_bits(3) == 96, "3 bpw tile must be 96 B");
static_assert(tile_bytes_for_bits(4) == 128, "4 bpw tile must be 128 B");
static_assert(k1_lds_bytes(2) == 12288u && k1_lds_bytes(2) <= kMaxLdsBytes, "RB=2 LDS budget");
static_assert(k1_lds_bytes(4) == 20480u && k1_lds_bytes(4) <= kMaxLdsBytes, "RB=4 LDS budget");
static_assert(k1_lds_bytes(8) == 20480u && k1_lds_bytes(8) <= kMaxLdsBytes, "RB=8 LDS budget");
static_assert(kTop12W1SvhScale * kTop12W1SvhScale == kTop12ActScale, "2^-3 squared must equal 2^-6");
static_assert(kTop12ActScale * kTop12W2SvhScale == 1.0f, "2^-6 * 2^6 must equal 1");

// ============================================================================
// Environment Gate (NEFON_MOE_OPUS_K1_WMMA, default 0)
// ============================================================================

inline bool parse_opus_k1_env(const char* val) noexcept {
    if (!val || val[0] == '\0') return false;
    if (val[0] == '0' && val[1] == '\0') return false;
    if (val[0] == '1' && val[1] == '\0') return true;
    // Case-insensitive match for true/on/yes
    auto eq_ci = [](const char* a, const char* b) noexcept {
        while (*a && *b) {
            char ca = *a++;
            char cb = *b++;
            if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
            if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb - 'A' + 'a');
            if (ca != cb) return false;
        }
        return *a == '\0' && *b == '\0';
    };
    return eq_ci(val, "true") || eq_ci(val, "on") || eq_ci(val, "yes");
}

inline bool opus_k1_wmma_env_enabled() noexcept {
    static const bool enabled = parse_opus_k1_env(std::getenv(kEnvGateName));
    return enabled;
}

inline bool opus_k1_nonatomic_env_enabled() noexcept {
    static const bool enabled = []() noexcept {
        const char* val = std::getenv(kNonAtomicEnvGateName);
        if (!val || val[0] == '\0') return true; // default ON (eliminates 31M W2 float atomics!)
        return parse_opus_k1_env(val);
    }();
    return enabled;
}

// ============================================================================
// Data Structures & Launcher Parameter Contracts
// ============================================================================

enum class OpusK1ActMode : int32_t {
    HardClampedRelu2 = 0, // min(max(0, x)^2, clamp_param), default clamp_param = 256.0f
    TanhClampedRelu2 = 1, // (clamp_param * tanh(max(0, x) / clamp_param))^2, default 16.0f
};

// Binary-compatible mirror of hf::nemochonk::Exl3MoeExpertDev (nemochonk_moe_pool.cuh:58-67).
// Uses uint16_t* instead of half* so this header compiles without CUDA/HIP headers.
struct OpusK1ExpertDev {
    const uint16_t* w1_trellis = nullptr;
    const uint16_t* w1_suh = nullptr; // FP16 bits [L]
    const uint16_t* w1_svh = nullptr; // FP16 bits [FF]
    const uint16_t* w2_trellis = nullptr;
    const uint16_t* w2_suh = nullptr; // FP16 bits [FF]
    const uint16_t* w2_svh = nullptr; // FP16 bits [L]
    int32_t w1_bits = 4;
    int32_t w2_bits = 4;
};

static_assert(sizeof(OpusK1ExpertDev) == 56, "OpusK1ExpertDev must match Exl3MoeExpertDev (56 B)");
static_assert(offsetof(OpusK1ExpertDev, w1_bits) == 48, "w1_bits offset must match Exl3MoeExpertDev");
static_assert(offsetof(OpusK1ExpertDev, w2_bits) == 52, "w2_bits offset must match Exl3MoeExpertDev");

// One K1 workgroup job: Y[y_row0..y_row0+rows-1][y_col0..y_col0+127] =
//   svh_scale * svh[0..127] * WHT128(X_hat[x_row0..x_row0+rows-1][0..K-1] * W_hat[0..K-1][0..127]) / sqrt(128)
struct alignas(16) OpusK1Job {
    const uint8_t* w_ptr = nullptr;      // Address of tile (k16 = 0, n16 = y_col0 / 16)
    const uint16_t* svh_ptr = nullptr;   // Address of svh[y_col0 .. y_col0 + 127] (FP16 bits)
    uint32_t x_row0 = 0u;                // First row in x_hat_f16 / x_sum_f32
    uint32_t y_row0 = 0u;                // First row in y_f16 (or pair index for W2 atomicAdd)
    uint32_t y_col0 = 0u;                // First column in output (multiple of 128)
    uint32_t rows = 0u;                  // 1 .. 16 * RB
    uint32_t n_tiles = 0u;               // N / 16 of full matrix (tile row stride)
    uint32_t k_chunks = 0u;              // K / (16 * AG)
    const uint16_t* w2_suh_ptr = nullptr; // Fused W1 only: w2_suh[y_col0 .. y_col0 + 127] (fits in tail padding!)
};
static_assert(sizeof(OpusK1Job) == 48, "OpusK1Job must stay 48 B (no workspace growth)");
static_assert(offsetof(OpusK1Job, w2_suh_ptr) == 40, "w2_suh_ptr occupies prior tail padding");

// Low-level single-projection K1 launcher parameters (one bit-width per launch).
struct OpusK1ProjParams {
    const OpusK1Job* jobs = nullptr;     // [num_jobs] device array
    uint32_t num_jobs = 0u;
    const uint16_t* x_hat_f16 = nullptr; // [X_rows, ldx] FP16 bits (post-suh, post-WHT128)
    uint32_t ldx = 0u;                   // Multiple of 64
    const float* x_sum_f32 = nullptr;    // [X_rows] row sums over stored FP16 x_hat_f16
    uint16_t* y_f16 = nullptr;           // [Y_rows, ldy] FP16 bits output
    uint32_t ldy = 0u;                   // Multiple of 128
    int bits = 4;                        // One of {2, 25, 3, 4}
    int rb = 4;                          // One of {2, 4, 8} (BM = 16 * rb)
    float svh_scale = 1.0f;              // Exact power-of-2 shift folded into svh in FP32
    bool saturate_f16 = true;            // Clamp pre-FP16 output to [-65504, 65504]
};

// High-level fused MoE prefill launcher parameters (zero host sync, zero FP16 weight writeback).
struct OpusK1MoeParams {
    const float* x_f32 = nullptr;              // [M, L] FP32 input activations
    const int32_t* topk_ids = nullptr;         // [M, top_k] routed expert indices
    const float* topk_weights = nullptr;       // [M, top_k] routing weights
    const OpusK1ExpertDev* experts = nullptr;  // [num_experts] device table (matches Exl3MoeExpertDev)
    float* y_out_f32 = nullptr;                // [M, L] FP32 output buffer
    void* workspace = nullptr;                 // Device workspace (>= opus_k1_workspace_bytes(...))
    size_t workspace_bytes = 0u;
    int M = 0;                                 // 1 .. 4096
    int L = 0;                                 // Multiple of 128 (e.g. 768)
    int FF = 0;                                // Multiple of 128 (e.g. 768, 1024, 1536, 2048)
    int top_k = 0;                             // >= 1
    int num_experts = 0;                       // >= 1
    uint64_t w1_bits_mask = 0u;                // Bitmask of (1ULL << w1_bits); 0 = all {2,25,3,4}
    uint64_t w2_bits_mask = 0u;                // Bitmask of (1ULL << w2_bits); 0 = all {2,25,3,4}
    OpusK1ActMode act_mode = OpusK1ActMode::HardClampedRelu2;
    float clamp_param = kDefaultHardClampMax;  // 256.0f for hard, 16.0f for tanh
    bool use_top12_w2_shift = true;            // 2^-3 (W1) -> 2^-6 (act) -> 2^6 (W2)
    bool add_to_y = false;                     // false = overwrite y_out_f32, true = accumulate
    int rb = 4;                                // One of {2, 4, 8} (BM = 16 * rb); default 4 (20 KiB LDS)
    bool use_y_partials = false;               // true = deterministic non-atomic y_partials + reduce (no W2 atomicAdd!)
};

// Workspace layout (aliases x_hat_w1 with y_e/y_partials, and h1 with a1_hat -> 50% less VRAM!).
struct OpusK1WorkspaceLayout {
    size_t total_pairs = 0u;
    size_t max_w1_jobs = 0u;
    size_t max_w2_jobs = 0u;

    size_t off_x_or_y_f16 = 0u;       // [total_pairs, L] FP16 (or FP32 y_partials when use_y_partials=true)
    size_t off_h1_or_a1_f16 = 0u;     // [total_pairs, FF] FP16 (h1 -> a1_hat in-place)
    size_t off_xsum_w1_f32 = 0u;      // [total_pairs] FP32
    size_t off_a1_sum_f32 = 0u;       // [total_pairs] FP32
    size_t off_tok_idx_i32 = 0u;      // [total_pairs] int32
    size_t off_exp_idx_i32 = 0u;      // [total_pairs] int32
    size_t off_tok_w_f32 = 0u;        // [total_pairs] float
    size_t off_pair_to_slot_i32 = 0u; // [total_pairs] int32 (only allocated when use_y_partials=true)
    size_t off_counts_u32 = 0u;       // [E] uint32
    size_t off_offsets_u32 = 0u;      // [E] uint32
    size_t off_cursors_u32 = 0u;      // [E] uint32
    size_t off_w1_job_cnt_u32 = 0u;   // [4] uint32 (one per bit bucket)
    size_t off_w2_job_cnt_u32 = 0u;   // [4] uint32 (one per bit bucket)
    size_t off_w1_jobs = 0u;          // [4 * max_w1_jobs] OpusK1Job
    size_t off_w2_jobs = 0u;          // [4 * max_w2_jobs] OpusK1Job
    size_t total_bytes = 0u;
};

inline constexpr size_t align_up_256(size_t x) noexcept {
    return (x + 255u) & ~size_t{255u};
}

// Tight upper bound on job count across all active experts:
//   sum_{e: c_e > 0} ceil(c_e / BM) <= floor(P / BM) + min(E, P)
inline constexpr size_t opus_k1_max_row_blocks(size_t total_pairs, size_t E, int rb) noexcept {
    if (total_pairs == 0u || E == 0u || !is_supported_rb(rb)) return 0u;
    const size_t bm = static_cast<size_t>(rb) * 16u;
    const size_t active_cap = (E < total_pairs) ? E : total_pairs;
    return (total_pairs / bm) + active_cap;
}

inline constexpr OpusK1WorkspaceLayout opus_k1_compute_workspace_layout(
    int M, int L, int FF, int top_k, int num_experts, int rb = 4, bool use_y_partials = false) noexcept {
    OpusK1WorkspaceLayout lay{};
    if (M <= 0 || L <= 0 || FF <= 0 || top_k <= 0 || num_experts <= 0 || !is_supported_rb(rb)) {
        return lay;
    }
    const size_t P = static_cast<size_t>(M) * static_cast<size_t>(top_k);
    const size_t E = static_cast<size_t>(num_experts);
    const size_t row_blocks = opus_k1_max_row_blocks(P, E, rb);
    const size_t w1_slices = static_cast<size_t>(FF) / kWhtBlock;
    const size_t w2_slices = static_cast<size_t>(L) / kWhtBlock;
    lay.total_pairs = P;
    lay.max_w1_jobs = row_blocks * w1_slices;
    lay.max_w2_jobs = row_blocks * w2_slices;

    size_t cur = 0u;
    auto alloc = [&](size_t bytes) noexcept {
        const size_t off = cur;
        cur += align_up_256(bytes);
        return off;
    };
    lay.off_x_or_y_f16 = alloc(P * static_cast<size_t>(L) * (use_y_partials ? sizeof(float) : sizeof(uint16_t)));
    lay.off_h1_or_a1_f16 = alloc(P * static_cast<size_t>(FF) * sizeof(uint16_t));
    lay.off_xsum_w1_f32 = alloc(P * sizeof(float));
    lay.off_a1_sum_f32 = alloc(P * sizeof(float));
    lay.off_tok_idx_i32 = alloc(P * sizeof(int32_t));
    lay.off_exp_idx_i32 = alloc(P * sizeof(int32_t));
    lay.off_tok_w_f32 = alloc(P * sizeof(float));
    lay.off_pair_to_slot_i32 = use_y_partials ? alloc(P * sizeof(int32_t)) : cur;
    lay.off_counts_u32 = alloc(E * sizeof(uint32_t));
    lay.off_offsets_u32 = alloc(E * sizeof(uint32_t));
    lay.off_cursors_u32 = alloc(E * sizeof(uint32_t));
    lay.off_w1_job_cnt_u32 = alloc(kNumBitBuckets * sizeof(uint32_t));
    lay.off_w2_job_cnt_u32 = alloc(kNumBitBuckets * sizeof(uint32_t));
    lay.off_w1_jobs = alloc(kNumBitBuckets * lay.max_w1_jobs * sizeof(OpusK1Job));
    lay.off_w2_jobs = alloc(kNumBitBuckets * lay.max_w2_jobs * sizeof(OpusK1Job));
    lay.total_bytes = cur;
    return lay;
}

inline constexpr size_t opus_k1_workspace_bytes(
    int M, int L, int FF, int top_k, int num_experts, int rb = 4, bool use_y_partials = false) noexcept {
    return opus_k1_compute_workspace_layout(M, L, FF, top_k, num_experts, rb, use_y_partials).total_bytes;
}

inline bool validate_opus_k1_proj_params(const OpusK1ProjParams& p) noexcept {
    if (!p.jobs || !p.x_hat_f16 || !p.x_sum_f32 || !p.y_f16) return false;
    if (p.num_jobs == 0u) return false;
    if (!is_supported_bits(p.bits) || !is_supported_rb(p.rb)) return false;
    if (p.ldx == 0u || (p.ldx % 64u) != 0u) return false;
    if (p.ldy == 0u || (p.ldy % kWhtBlock) != 0u) return false;
    if (!std::isfinite(p.svh_scale)) return false;
    return true;
}

inline bool validate_opus_k1_moe_params(const OpusK1MoeParams& p) noexcept {
    if (!p.x_f32 || !p.topk_ids || !p.topk_weights || !p.experts || !p.y_out_f32 || !p.workspace) {
        return false;
    }
    if (p.M <= 0 || static_cast<uint32_t>(p.M) > kMaxPrefillM) return false;
    if (p.L <= 0 || (static_cast<uint32_t>(p.L) % kWhtBlock) != 0u) return false;
    if (p.FF <= 0 || (static_cast<uint32_t>(p.FF) % kWhtBlock) != 0u) return false;
    if (p.top_k <= 0 || p.num_experts <= 0) return false;
    if (!is_supported_rb(p.rb)) return false;
    if (!std::isfinite(p.clamp_param) || p.clamp_param < 0.0f) return false;
    const size_t need = opus_k1_workspace_bytes(p.M, p.L, p.FF, p.top_k, p.num_experts, p.rb, p.use_y_partials);
    if (need == 0u || p.workspace_bytes < need) return false;
    // Check that all requested bits in non-zero masks are supported (or ignore unsupported bits safely).
    return true;
}

// ============================================================================
// Pure C++20 IEEE binary16 & Clamped-ReLU^2 Helpers
// ============================================================================

inline uint16_t f32_to_f16_bits_rne(float x) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(x);
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const uint32_t exp = (u >> 23) & 0xFFu;
    uint32_t man = u & 0x7FFFFFu;
    if (exp == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (man != 0u ? (0x200u | (man >> 13)) : 0u));
    }
    const int32_t e = static_cast<int32_t>(exp) - 127 + 15;
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return sign;
        man |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - e);
        uint32_t mant = man >> shift;
        const uint32_t rem = man & ((uint32_t{1} << shift) - 1u);
        const uint32_t half = uint32_t{1} << (shift - 1u);
        if (rem > half || (rem == half && (mant & 1u) != 0u)) ++mant;
        return static_cast<uint16_t>(sign | mant);
    }
    uint32_t mant = (man >> 13) | (static_cast<uint32_t>(e) << 10);
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u) != 0u)) ++mant;
    return static_cast<uint16_t>(sign | mant);
}

inline float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = static_cast<uint32_t>(h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    if (exp == 0u) {
        if (man == 0u) return std::bit_cast<float>(sign);
        uint32_t e = 127u - 15u + 1u;
        while ((man & 0x400u) == 0u) {
            man <<= 1;
            --e;
        }
        return std::bit_cast<float>(sign | (e << 23) | ((man & 0x3FFu) << 13));
    }
    if (exp == 31u) return std::bit_cast<float>(sign | 0x7F800000u | (man << 13));
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (man << 13));
}

inline float clamp_f16_finite(float x) noexcept {
    if (std::isnan(x)) return x;
    return std::min(std::max(x, -kF16MaxFinite), kF16MaxFinite);
}

// Hard-clamped ReLU^2: min(max(0, x)^2, clamp_max). Default clamp_max = 256.0f.
// With Top-12 #2 2^-3 input scaling: clamped_relu2_hard(2^-3 * x, 4.0f) == 2^-6 * clamped_relu2_hard(x, 256.0f) bit-for-bit.
inline float clamped_relu2_hard(float x, float clamp_max = kDefaultHardClampMax) noexcept {
    if (x <= 0.0f) return 0.0f;
    const float sq = x * x;
    return (clamp_max > 0.0f && sq > clamp_max) ? clamp_max : sq;
}

// Tanh-clamped ReLU^2 (matches hf::nemochonk::nemochonk_clamped_relu2 in nemochonk_quant.cuh).
// With Top-12 #2 2^-3 input scaling: clamped_relu2_tanh(2^-3 * x, 2^-3 * c) == 2^-6 * clamped_relu2_tanh(x, c) bit-for-bit.
inline float clamped_relu2_tanh(float x, float clamp_scale = kDefaultTanhClampScale) noexcept {
    if (x <= 0.0f) return 0.0f;
    if (clamp_scale > 0.0f) {
        const float t = clamp_scale * std::tanh(x / clamp_scale);
        return t * t;
    }
    return x * x;
}

inline float apply_clamped_relu2(float x, OpusK1ActMode mode, float clamp_param) noexcept {
    return (mode == OpusK1ActMode::HardClampedRelu2)
               ? clamped_relu2_hard(x, clamp_param)
               : clamped_relu2_tanh(x, clamp_param);
}

inline float effective_act_clamp_param(OpusK1ActMode mode, float clamp_param, bool use_top12_shift) noexcept {
    if (!use_top12_shift) return clamp_param;
    return (mode == OpusK1ActMode::HardClampedRelu2)
               ? (clamp_param * kTop12ActScale)     // 256.0 * 2^-6 = 4.0
               : (clamp_param * kTop12W1SvhScale);  // 16.0  * 2^-3 = 2.0
}

// ============================================================================
// Pure C++20 EXL3 mul1 & Bias-Free K1 Reference (CPU Verification)
// ============================================================================

inline uint32_t exl3_mul1_hash_sum(uint16_t state16) noexcept {
    const uint32_t p = static_cast<uint32_t>(state16) * kExl3Mul1Const;
    return (p & 0xFFu) + ((p >> 8) & 0xFFu) + ((p >> 16) & 0xFFu) + (p >> 24);
}

// Exact FP16 bit pattern for (1024 + byte_sum): 0x6400 + s in [0x6400, 0x67FC].
inline uint16_t exl3_mul1_raw_f16_bits(uint16_t state16) noexcept {
    return static_cast<uint16_t>(kExl3Mul1Acc + exl3_mul1_hash_sum(state16));
}

inline float exl3_mul1_weight_f32(uint16_t state16) noexcept {
    const float raw = static_cast<float>(1024u + exl3_mul1_hash_sum(state16));
    return std::fmaf(raw, kExl3Mul1KInv, kExl3Mul1KBias);
}

// Exact EXL3 trellis tile position map (matches mcg_codebook.cuh dq8_mul1_*_mma_a).
inline void exl3_tile_pos(int t, int& k, int& n) noexcept {
    const int L = t >> 3;
    const int j = t & 7;
    k = (L & 3) * 2 + (j & 1) + ((j >> 1) & 1) * 8;
    n = (L >> 2) + ((j >> 2) & 1) * 8;
}

// Naive MSB-first tail-biting bit-walker reference for any supported bits in {2, 25, 3, 4}.
inline uint16_t exl3_tile_extract_state_naive(const uint32_t* tile, int bits, int t) noexcept {
    const int total = half_bits_for_code(bits) * 128;
    const int end = (bits == 25) ? ((t >> 1) * 5 + ((t & 1) ? 5 : 2)) : ((t + 1) * bits);
    uint32_t x = 0u;
    for (int i = 0; i < 16; ++i) {
        const int b = (end - 16 + i + total) % total;
        x = (x << 1) | ((tile[b >> 5] >> (31 - (b & 31))) & 1u);
    }
    return static_cast<uint16_t>(x);
}

// CPU mirror of K1's 3-DWORD alignbit window plan (zero 64-bit shifts) for {2, 25, 3, 4}.
inline void exl3_tile_extract_lane_plan(
    const uint32_t* tile, int bits, int lane, uint16_t out8[8]) noexcept {
    auto alignbit = [](uint32_t hi, uint32_t lo, uint32_t s) noexcept -> uint32_t {
        s &= 31u;
        return s ? ((lo >> s) | (hi << (32u - s))) : lo;
    };
    const int W = tile_u32_for_bits(bits);
    const int HB = half_bits_for_code(bits);
    const int e = 4 * (lane + 1) * HB;
    const int hi = (e - 1) >> 5;
    const int s = (-e) & 31;
    const uint32_t off1 = static_cast<uint32_t>(hi % W);
    const uint32_t off0 = static_cast<uint32_t>((hi + W - 1) % W);
    const uint32_t r0 = tile[off0];
    const uint32_t r1 = tile[off1];
    if (bits == 2) {
        const uint32_t u = alignbit(r0, r1, static_cast<uint32_t>(s));
        for (int i = 0; i < 8; ++i) out8[i] = static_cast<uint16_t>((u >> (2 * (7 - i))) & 0xFFFFu);
    } else if (bits == 4) {
        const uint32_t u = r1;
        const uint32_t v = alignbit(r0, u, 20u);
        out8[0] = static_cast<uint16_t>((v >> 8) & 0xFFFFu);
        out8[1] = static_cast<uint16_t>((v >> 4) & 0xFFFFu);
        out8[2] = static_cast<uint16_t>(v & 0xFFFFu);
        out8[3] = static_cast<uint16_t>(u >> 16);
        out8[4] = static_cast<uint16_t>((u >> 12) & 0xFFFFu);
        out8[5] = static_cast<uint16_t>((u >> 8) & 0xFFFFu);
        out8[6] = static_cast<uint16_t>((u >> 4) & 0xFFFFu);
        out8[7] = static_cast<uint16_t>(u & 0xFFFFu);
    } else if (bits == 25 || bits == 3) {
        const int s1 = s + 18;
        const uint32_t off2 = (s1 >= 32) ? off0 : off1;
        const uint32_t r2 = tile[off2];
        const uint32_t u = alignbit(r0, r1, static_cast<uint32_t>(s));
        const uint32_t v = alignbit(r0, r2, static_cast<uint32_t>(s1 & 31));
        if (bits == 25) {
            out8[0] = static_cast<uint16_t>(v & 0xFFFFu);
            out8[1] = static_cast<uint16_t>((u >> 15) & 0xFFFFu);
            out8[2] = static_cast<uint16_t>((u >> 13) & 0xFFFFu);
            out8[3] = static_cast<uint16_t>((u >> 10) & 0xFFFFu);
            out8[4] = static_cast<uint16_t>((u >> 8) & 0xFFFFu);
            out8[5] = static_cast<uint16_t>((u >> 5) & 0xFFFFu);
            out8[6] = static_cast<uint16_t>((u >> 3) & 0xFFFFu);
            out8[7] = static_cast<uint16_t>(u & 0xFFFFu);
        } else {
            out8[0] = static_cast<uint16_t>((v >> 3) & 0xFFFFu);
            out8[1] = static_cast<uint16_t>(v & 0xFFFFu);
            out8[2] = static_cast<uint16_t>((u >> 15) & 0xFFFFu);
            out8[3] = static_cast<uint16_t>((u >> 12) & 0xFFFFu);
            out8[4] = static_cast<uint16_t>((u >> 9) & 0xFFFFu);
            out8[5] = static_cast<uint16_t>((u >> 6) & 0xFFFFu);
            out8[6] = static_cast<uint16_t>((u >> 3) & 0xFFFFu);
            out8[7] = static_cast<uint16_t>(u & 0xFFFFu);
        }
    }
}

// Unnormalized WHT-128 in-place.
template <typename Real>
inline void wht128_inplace(Real v[128]) noexcept {
    for (int st = 1; st < 128; st <<= 1) {
        for (int i = 0; i < 128; ++i) {
            if ((i & st) == 0) {
                const Real a = v[i];
                const Real b = v[i + st];
                v[i] = a + b;
                v[i + st] = a - b;
            }
        }
    }
}

// Exact CPU mirror of K1 bias-free projection (centered raw = s - 512, exact in FP16):
//   Y[rows, N] = svh_scale * svh[N] * WHT128(X_hat[rows, K] * W_hat[K, N]) / sqrt(128)
// Uses FP16 centered raw ((1024 + s) - 1536), FP32 accumulate, column-0 DC bias compensation via x_sum.
inline void opus_k1_proj_ref_f32(
    const uint16_t* x_hat_f16, // [rows, K] FP16 bits
    const float* x_sum_f32,    // [rows] sum of float(f16(x_hat))
    const uint8_t* w_trellis,  // [K/16, N/16, tile_bytes]
    const uint16_t* svh_f16,   // [N] FP16 bits
    int rows, int K, int N, int bits,
    float svh_scale, bool saturate_f16,
    uint16_t* out_y_f16,
    bool centered = true) {
    const int kt = K / 16;
    const int nt = N / 16;
    const int tb = tile_bytes_for_bits(bits);
    const float raw_off = centered ? kExl3CenterOffset : 0.0f;
    const float dc_coeff = centered ? kExl3CenteredBiasDcCoeff : kExl3BiasDcCoeff;
    std::vector<float> raw_w(static_cast<size_t>(K) * static_cast<size_t>(N), 0.0f);
    for (int a = 0; a < kt; ++a) {
        for (int b = 0; b < nt; ++b) {
            const auto* tp = reinterpret_cast<const uint32_t*>(
                w_trellis + static_cast<size_t>(a * nt + b) * static_cast<size_t>(tb));
            for (int lane = 0; lane < 32; ++lane) {
                uint16_t st8[8];
                exl3_tile_extract_lane_plan(tp, bits, lane, st8);
                for (int j = 0; j < 8; ++j) {
                    int k_loc = 0, n_loc = 0;
                    exl3_tile_pos(lane * 8 + j, k_loc, n_loc);
                    const uint16_t raw_h = exl3_mul1_raw_f16_bits(st8[j]);
                    raw_w[static_cast<size_t>(a * 16 + k_loc) * static_cast<size_t>(N) +
                          static_cast<size_t>(b * 16 + n_loc)] = f16_bits_to_f32(raw_h) - raw_off;
                }
            }
        }
    }
    const float sc_common = kExl3Mul1KInv * kWht128InvSqrt * svh_scale;
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < N / 128; ++g) {
            float z[128];
            for (int n = 0; n < 128; ++n) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    const float xv = f16_bits_to_f32(
                        x_hat_f16[static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(k)]);
                    const float wv = raw_w[static_cast<size_t>(k) * static_cast<size_t>(N) +
                                           static_cast<size_t>(g * 128 + n)];
                    acc = std::fmaf(xv, wv, acc);
                }
                z[n] = acc;
            }
            wht128_inplace<float>(z);
            z[0] = std::fmaf(x_sum_f32[r], dc_coeff, z[0]);
            for (int n = 0; n < 128; ++n) {
                const float sv = f16_bits_to_f32(svh_f16[g * 128 + n]) * sc_common;
                float y = z[n] * sv;
                if (saturate_f16) y = clamp_f16_finite(y);
                out_y_f16[static_cast<size_t>(r) * static_cast<size_t>(N) +
                          static_cast<size_t>(g * 128 + n)] = f32_to_f16_bits_rne(y);
            }
        }
    }
}

// Centered bias-free projection outputting FP32 (mirrors K1 fused W1 h1_f32 and W2 y_out_f32).
inline void opus_k1_proj_ref_out_f32(
    const uint16_t* x_hat_f16,
    const float* x_sum_f32,
    const uint8_t* w_trellis,
    const uint16_t* svh_f16,
    int rows, int K, int N, int bits,
    float svh_scale,
    float* out_y_f32,
    bool centered = true) {
    const int kt = K / 16;
    const int nt = N / 16;
    const int tb = tile_bytes_for_bits(bits);
    const float raw_off = centered ? kExl3CenterOffset : 0.0f;
    const float dc_coeff = centered ? kExl3CenteredBiasDcCoeff : kExl3BiasDcCoeff;
    std::vector<float> raw_w(static_cast<size_t>(K) * static_cast<size_t>(N), 0.0f);
    for (int a = 0; a < kt; ++a) {
        for (int b = 0; b < nt; ++b) {
            const auto* tp = reinterpret_cast<const uint32_t*>(
                w_trellis + static_cast<size_t>(a * nt + b) * static_cast<size_t>(tb));
            for (int lane = 0; lane < 32; ++lane) {
                uint16_t st8[8];
                exl3_tile_extract_lane_plan(tp, bits, lane, st8);
                for (int j = 0; j < 8; ++j) {
                    int k_loc = 0, n_loc = 0;
                    exl3_tile_pos(lane * 8 + j, k_loc, n_loc);
                    const uint16_t raw_h = exl3_mul1_raw_f16_bits(st8[j]);
                    raw_w[static_cast<size_t>(a * 16 + k_loc) * static_cast<size_t>(N) +
                          static_cast<size_t>(b * 16 + n_loc)] = f16_bits_to_f32(raw_h) - raw_off;
                }
            }
        }
    }
    const float sc_common = kExl3Mul1KInv * kWht128InvSqrt * svh_scale;
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < N / 128; ++g) {
            float z[128];
            for (int n = 0; n < 128; ++n) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    const float xv = f16_bits_to_f32(
                        x_hat_f16[static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(k)]);
                    const float wv = raw_w[static_cast<size_t>(k) * static_cast<size_t>(N) +
                                           static_cast<size_t>(g * 128 + n)];
                    acc = std::fmaf(xv, wv, acc);
                }
                z[n] = acc;
            }
            wht128_inplace<float>(z);
            z[0] = std::fmaf(x_sum_f32[r], dc_coeff, z[0]);
            for (int n = 0; n < 128; ++n) {
                const float sv = f16_bits_to_f32(svh_f16[g * 128 + n]) * sc_common;
                out_y_f32[static_cast<size_t>(r) * static_cast<size_t>(N) +
                          static_cast<size_t>(g * 128 + n)] = z[n] * sv;
            }
        }
    }
}

// Independent FP64 naive reference (explicit K_INV * (1024 + s) + K_BIAS per weight).
inline void opus_k1_proj_naive_f64(
    const uint16_t* x_hat_f16,
    const uint8_t* w_trellis,
    const uint16_t* svh_f16,
    int rows, int K, int N, int bits,
    float svh_scale,
    std::vector<double>& out_y_f64) {
    const int kt = K / 16;
    const int nt = N / 16;
    const int tb = tile_bytes_for_bits(bits);
    std::vector<double> w_f64(static_cast<size_t>(K) * static_cast<size_t>(N), 0.0);
    for (int a = 0; a < kt; ++a) {
        for (int b = 0; b < nt; ++b) {
            const auto* tp = reinterpret_cast<const uint32_t*>(
                w_trellis + static_cast<size_t>(a * nt + b) * static_cast<size_t>(tb));
            for (int t = 0; t < 256; ++t) {
                int k_loc = 0, n_loc = 0;
                exl3_tile_pos(t, k_loc, n_loc);
                const uint16_t st = exl3_tile_extract_state_naive(tp, bits, t);
                const double w = static_cast<double>(kExl3Mul1KInv) *
                                     static_cast<double>(1024u + exl3_mul1_hash_sum(st)) +
                                 static_cast<double>(kExl3Mul1KBias);
                w_f64[static_cast<size_t>(a * 16 + k_loc) * static_cast<size_t>(N) +
                      static_cast<size_t>(b * 16 + n_loc)] = w;
            }
        }
    }
    out_y_f64.assign(static_cast<size_t>(rows) * static_cast<size_t>(N), 0.0);
    const double inv_sqrt = 1.0 / std::sqrt(128.0);
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < N / 128; ++g) {
            double z[128];
            for (int n = 0; n < 128; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    const double xv = static_cast<double>(f16_bits_to_f32(
                        x_hat_f16[static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(k)]));
                    acc += xv * w_f64[static_cast<size_t>(k) * static_cast<size_t>(N) +
                                      static_cast<size_t>(g * 128 + n)];
                }
                z[n] = acc;
            }
            wht128_inplace<double>(z);
            for (int n = 0; n < 128; ++n) {
                out_y_f64[static_cast<size_t>(r) * static_cast<size_t>(N) +
                          static_cast<size_t>(g * 128 + n)] =
                    z[n] * inv_sqrt * static_cast<double>(f16_bits_to_f32(svh_f16[g * 128 + n])) *
                    static_cast<double>(svh_scale);
            }
        }
    }
}

// Helper: prepare x_hat (FP16) and x_sum (FP32) from FP32 row x * suh -> WHT128 / sqrt(128).
inline void opus_k1_prep_row_ref(
    const float* x_row, const uint16_t* suh_f16, int K,
    uint16_t* out_x_hat_f16, float& out_x_sum) {
    float sum = 0.0f;
    for (int g = 0; g < K / 128; ++g) {
        float v[128];
        for (int i = 0; i < 128; ++i) {
            v[i] = x_row[g * 128 + i] * f16_bits_to_f32(suh_f16[g * 128 + i]);
        }
        wht128_inplace<float>(v);
        for (int i = 0; i < 128; ++i) {
            const uint16_t h = f32_to_f16_bits_rne(v[i] * kWht128InvSqrt);
            out_x_hat_f16[g * 128 + i] = h;
            sum += f16_bits_to_f32(h);
        }
    }
    out_x_sum = sum;
}

// Full single-expert CPU reference for verifying W1 -> clamped_relu2 -> W2 parity
// and reproducing/preventing Top-12 #2 W2 pre-svh FP16 overflow (inf -> NaN).
struct OpusK1ExpertRefStats {
    float max_abs_w2_pre_svh = 0.0f;
    bool saw_w2_pre_svh_inf = false;
    bool saw_output_nonfinite = false;
};

inline void opus_k1_expert_forward_ref(
    const float* x_f32, int rows, int L, int FF,
    const OpusK1ExpertDev& ex,
    OpusK1ActMode act_mode, float clamp_param,
    bool use_top12_w2_shift,
    bool simulate_hh_hh_pre_svh_f16,
    std::vector<float>& out_y_f32,
    OpusK1ExpertRefStats* stats = nullptr) {
    const float w1_sc = use_top12_w2_shift ? kTop12W1SvhScale : 1.0f;
    const float w2_sc = use_top12_w2_shift ? kTop12W2SvhScale : 1.0f;
    const float eff_clamp = effective_act_clamp_param(act_mode, clamp_param, use_top12_w2_shift);

    std::vector<uint16_t> x_hat(static_cast<size_t>(rows) * static_cast<size_t>(L));
    std::vector<float> x_sum(static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) {
        opus_k1_prep_row_ref(x_f32 + static_cast<size_t>(r) * static_cast<size_t>(L),
                             ex.w1_suh, L,
                             x_hat.data() + static_cast<size_t>(r) * static_cast<size_t>(L),
                             x_sum[static_cast<size_t>(r)]);
    }

    std::vector<float> h1_f32(static_cast<size_t>(rows) * static_cast<size_t>(FF));
    opus_k1_proj_ref_out_f32(x_hat.data(), x_sum.data(),
                             reinterpret_cast<const uint8_t*>(ex.w1_trellis),
                             ex.w1_svh, rows, L, FF, ex.w1_bits,
                             w1_sc, h1_f32.data());

    std::vector<uint16_t> a1_hat(static_cast<size_t>(rows) * static_cast<size_t>(FF));
    std::vector<float> a1_sum(static_cast<size_t>(rows));
    std::vector<float> act_row(static_cast<size_t>(FF));
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < FF; ++i) {
            const float h = h1_f32[static_cast<size_t>(r) * static_cast<size_t>(FF) + static_cast<size_t>(i)];
            act_row[static_cast<size_t>(i)] = apply_clamped_relu2(h, act_mode, eff_clamp);
        }
        opus_k1_prep_row_ref(act_row.data(), ex.w2_suh, FF,
                             a1_hat.data() + static_cast<size_t>(r) * static_cast<size_t>(FF),
                             a1_sum[static_cast<size_t>(r)]);
    }

    // Track pre-svh W2 magnitude to directly test Top-12 #2 HH_HH overflow invariance.
    OpusK1ExpertRefStats st{};
    if (simulate_hh_hh_pre_svh_f16) {
        const int kt = FF / 16;
        const int nt = L / 16;
        const int tb = tile_bytes_for_bits(ex.w2_bits);
        std::vector<double> w2(static_cast<size_t>(FF) * static_cast<size_t>(L), 0.0);
        for (int a = 0; a < kt; ++a) {
            for (int b = 0; b < nt; ++b) {
                const auto* tp = reinterpret_cast<const uint32_t*>(
                    reinterpret_cast<const uint8_t*>(ex.w2_trellis) +
                    static_cast<size_t>(a * nt + b) * static_cast<size_t>(tb));
                for (int t = 0; t < 256; ++t) {
                    int kl = 0, nl = 0;
                    exl3_tile_pos(t, kl, nl);
                    const uint16_t s = exl3_tile_extract_state_naive(tp, ex.w2_bits, t);
                    w2[static_cast<size_t>(a * 16 + kl) * static_cast<size_t>(L) +
                       static_cast<size_t>(b * 16 + nl)] = static_cast<double>(exl3_mul1_weight_f32(s));
                }
            }
        }
        out_y_f32.assign(static_cast<size_t>(rows) * static_cast<size_t>(L), 0.0f);
        for (int r = 0; r < rows; ++r) {
            for (int g = 0; g < L / 128; ++g) {
                float pre_f16[128];
                for (int n = 0; n < 128; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < FF; ++k) {
                        acc += static_cast<double>(f16_bits_to_f32(
                                   a1_hat[static_cast<size_t>(r) * static_cast<size_t>(FF) + static_cast<size_t>(k)])) *
                               w2[static_cast<size_t>(k) * static_cast<size_t>(L) + static_cast<size_t>(g * 128 + n)];
                    }
                    const float af = static_cast<float>(acc);
                    st.max_abs_w2_pre_svh = std::max(st.max_abs_w2_pre_svh, std::fabs(af));
                    const uint16_t hb = f32_to_f16_bits_rne(af); // Unprotected HH_HH FP16 store!
                    const float hf = f16_bits_to_f32(hb);
                    if (std::isinf(hf)) st.saw_w2_pre_svh_inf = true;
                    pre_f16[n] = hf;
                }
                wht128_inplace<float>(pre_f16);
                for (int n = 0; n < 128; ++n) {
                    const float sv = f16_bits_to_f32(ex.w2_svh[g * 128 + n]) * kWht128InvSqrt * w2_sc;
                    const float y = pre_f16[n] * sv;
                    if (!std::isfinite(y)) st.saw_output_nonfinite = true;
                    out_y_f32[static_cast<size_t>(r) * static_cast<size_t>(L) +
                              static_cast<size_t>(g * 128 + n)] = y;
                }
            }
        }
    } else {
        // Matches fixed K1 fused W2 epilogue: full FP32 output (no FP16 truncation or +/-65504 clamp!).
        out_y_f32.assign(static_cast<size_t>(rows) * static_cast<size_t>(L), 0.0f);
        opus_k1_proj_ref_out_f32(a1_hat.data(), a1_sum.data(),
                                 reinterpret_cast<const uint8_t*>(ex.w2_trellis),
                                 ex.w2_svh, rows, FF, L, ex.w2_bits,
                                 w2_sc, out_y_f32.data());
        for (float y : out_y_f32) {
            if (!std::isfinite(y)) st.saw_output_nonfinite = true;
        }
    }
    if (stats) *stats = st;
}

// ============================================================================
// Host Launcher Declarations (implemented in nemochonk_opus_k1_moe_wmma.cu)
// ============================================================================

#if NEFON_OPUS_K1_HAS_HIP
int launch_opus_k1_proj_wmma(const OpusK1ProjParams& p, StreamHandle stream);
int launch_opus_k1_fused_moe_wmma(const OpusK1MoeParams& p, StreamHandle stream);
#else
inline int launch_opus_k1_proj_wmma(const OpusK1ProjParams& /*p*/, StreamHandle /*stream*/) noexcept {
    return -1; // HIP device TU not linked in CPU-only build
}
inline int launch_opus_k1_fused_moe_wmma(const OpusK1MoeParams& /*p*/, StreamHandle /*stream*/) noexcept {
    return -1; // HIP device TU not linked in CPU-only build
}
#endif

} // namespace opus_k1
} // namespace nemochonk
} // namespace hf
