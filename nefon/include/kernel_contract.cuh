#pragma once

#include "env_compat.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstdint>
#include <cstdlib>

#include "nontemporal_load.cuh"
#include "hyperfold_config.hpp"
#include "kvarn_kv.cuh"
#include "model_weights.cuh"

// Scalar-L0 Predicated Early-Exit for TurboChip v3 multi-step draft graphs.
// Executes before any shared memory access, global weight load, or __syncthreads();
// readfirstlane ensures every lane in a wavefront takes the exact same branch.
#ifndef MEGA_EARLY_EXIT_IF_STOPPED
#if defined(__HIP_PLATFORM_AMD__)
#define MEGA_EARLY_EXIT_IF_STOPPED(d_stop_ptr) \
  do { \
    if ((d_stop_ptr) != nullptr) { \
      const int _ms_st = __builtin_amdgcn_readfirstlane( \
          __scoped_atomic_load_n(const_cast<int32_t*>(d_stop_ptr), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)); \
      if (_ms_st != 0) return; \
    } \
  } while (0)
#else
#define MEGA_EARLY_EXIT_IF_STOPPED(d_stop_ptr) \
  do { \
    if ((d_stop_ptr) != nullptr && *((const volatile int32_t*)(d_stop_ptr)) != 0) return; \
  } while (0)
#endif
#endif

namespace hf {

// Opus 5.6 Top-12 #5: optimal single-WMMA-tile verify cap (M <= 16).
// M = 17 opens a second 16-wide WMMA tile (+18% passage latency for at most 1 extra
// token: 7.46 ms -> 8.83 ms) and exceeds the 1/64 FP32 Block-WY error bound
// (2*R^3*u with R = 3*C: ~1/76 at C=16 vs ~1/63 at C=17). Keep existing M<=17 NT/GEMV
// paths backward-compatible with parity tests while exposing this contract for
// runtime auto-capping.
inline constexpr int kOpusOptimalVerifyMaxM = 16;

inline constexpr bool is_opus_wmma_aligned_verify_m(int m) noexcept {
    return m >= 1 && m <= kOpusOptimalVerifyMaxM;
}

// Streaming (non-temporal) weight loads for EXL3 decode kernels:
// - HIP: enabled by default for M<=17 (verified +4.3% M=1 & +4.2% MTP, 4/4 bit-exact;
//   extended to M<=17 so M=9..17 InfGram/spec verify keeps GDP-H3 state in 96 MiB MALL);
//   set NEFON_HIP_NONTEMPORAL_W=0 to disable for A/B benchmarking. Optional
//   NEFON_HIP_NONTEMPORAL_MAX_M (default 17, clamped [1, 17]) caps M.
// - CUDA: opt-in via NEFON_CUDA_NONTEMPORAL_W=1 (default 0) using __ldcs for M=1 only.
// nt_override is a test hook: -1 = env + max-M rule, 0 = force cached, 1 = force NT.
inline bool nefon_nontemporal_weight_loads(int M, int nt_override = -1) {
    if (M <= 0 || M > 17) return false;
    if (nt_override >= 0) return nt_override != 0;
#if defined(__HIP_PLATFORM_AMD__)
    static const bool enabled = []() {
        const char* s = hf::env::get("NEFON_HIP_NONTEMPORAL_W");
        if (!s || !*s) return true;
        return std::atoi(s) != 0;
    }();
    static const int max_m = []() {
        const char* s = hf::env::get("NEFON_HIP_NONTEMPORAL_MAX_M");
        if (!s || !*s) return 17;
        int v = std::atoi(s);
        return v < 1 ? 1 : (v > 17 ? 17 : v);
    }();
    return enabled && M <= max_m;
#else
    static const bool enabled = []() {
        const char* s = hf::env::get("NEFON_CUDA_NONTEMPORAL_W");
        if (!s || !*s) return false;
        return std::atoi(s) != 0;
    }();
    return enabled && M == 1;
#endif
}

struct PhotonGdnLayerGate;
struct QsaPhotonCoarseHooks;
struct Tier2ColdKvPool;

// ============================================================================
// Dual-Slot Recurrent States (30x GDN + 1x PLE dilated conv1d, 124 MiB total)
// ============================================================================
struct DualSlotRecurrentState {
    // 30x GDN FP32 states: [2 slots (committed/working)][30 layers][32 V-heads][128 K][128 V] = 120 MiB
    float* gdn_state[2] = {nullptr, nullptr};
    // 30x GDN conv1d states: [2 slots][30 layers][8192 ch][3] fp16 = 2.81 MiB
    half*  gdn_conv[2]  = {nullptr, nullptr};
    // 1x PLE dilated conv1d state: [2 slots][8192 ch][9] fp16 = 0.28 MiB
    half*  ple_conv[2]  = {nullptr, nullptr};

    // Transient verify replay ring for M <= 16 tokens (~864 KiB total):
    // Stores post-conv (q, k, v, g, beta) for the last speculative verify step so partial accept (a < K)
    // replays only tokens 0..a across all 30 layers simultaneously in ~18 us!
    static constexpr int MAX_VERIFY_TOK = 16;
    float* gdn_replay_k    = nullptr; // [30][8][16][128] (post-L2norm)
    float* gdn_replay_v    = nullptr; // [30][8][32][128]
    float* gdn_replay_g    = nullptr; // [30][8][32]
    float* gdn_replay_beta = nullptr; // [30][8][32]
    half*  gdn_replay_qkv_raw = nullptr; // [30][8][8192] pre-conv raw qkv for exact conv rollback
    half*  ple_replay_normed  = nullptr; // [8][8192] pre-conv normed PLE gated values for exact PLE conv rollback

    int committed = 0;
    int working   = 1;

    // Host-side PLE token ID history (last 2 committed tokens, eos-padded at sequence start)
    int64_t ple_last_ids[2] = {ModelConfig::PLE_EOS_TOKEN_ID, ModelConfig::PLE_EOS_TOKEN_ID};

    void alloc(StaticGpuArena& arena);
    void reset(cudaStream_t stream);

    static constexpr size_t GDN_LAYER_STATE_FLOATS =
        ModelConfig::GDN_NUM_V_HEADS * ModelConfig::GDN_K_HEAD_DIM * ModelConfig::GDN_V_HEAD_DIM; // 524,288
    static constexpr size_t GDN_LAYER_CONV_HALFS =
        ModelConfig::GDN_QKV_DIM * ModelConfig::GDN_CONV_STATE_LEN; // 24,576
    static constexpr size_t PLE_CONV_HALFS =
        ModelConfig::HC_FLAT_DIM * ModelConfig::PLE_CONV_STATE_LEN; // 73,728
};

// ============================================================================
// Compressed indexer key storage mode: NEFON_QSA_IDX_INT8=1 opts into symmetric
// per-block INT8 keys (128 B + 2 B scale) scored with v_dot4 / __dp4a, halving
// indexer bandwidth & VRAM at long context. Default 0 keeps the FP16 idx_pool
// path bit-identical.
// ============================================================================
inline bool qsa_idx_int8_enabled() {
    static const bool enabled = []() {
        const char* s = hf::env::get("NEFON_QSA_IDX_INT8");
        return s != nullptr && *s != '\0' && std::atoi(s) != 0;
    }();
    return enabled;
}

// ============================================================================
// Dedicated Paged INT8 QSA KV Cache + Block Indexer Arena (~5,225 MiB)
// ============================================================================
struct QsaPagedKvCache {
    static constexpr int PAGE_SIZE    = ModelConfig::KV_PAGE_SIZE;   // 256 tokens/page
    static constexpr int BLOCKS_PAGE  = PAGE_SIZE / ModelConfig::QSA_IDX_COMPRESS; // 64 blocks/page
    static constexpr int KV_HEADS     = ModelConfig::QSA_NUM_KV_HEADS; // 2
    static constexpr int HEAD_DIM     = ModelConfig::QSA_HEAD_DIM;     // 256
    static constexpr int GROUPS_HEAD  = HEAD_DIM / ModelConfig::KV_QUANT_GROUP; // 8 groups of 32
    static constexpr int IDX_DIM      = ModelConfig::QSA_IDX_HEAD_DIM; // 128

    // Per-layer contiguous paged pools across all 10 QSA layers:
    int8_t* k_int8   = nullptr; // [10][num_pages][PAGE_SIZE][2][256]
    int8_t* v_int8   = nullptr; // [10][num_pages][PAGE_SIZE][2][256]
    half*   k_scale  = nullptr; // [10][num_pages][PAGE_SIZE][2][8]
    half*   v_scale  = nullptr; // [10][num_pages][PAGE_SIZE][2][8]
    half*   idx_raw  = nullptr; // [10][4][128] tiny tail buffer for incomplete 4-tok block (0.01 MiB!)
    half*   idx_raw_saved  = nullptr; // [10][4][128] committed backup for exact speculative rollback
    half*   idx_raw_replay = nullptr; // [10][8][128] raw indexer keys captured during verify for replay
    half*   idx_pool = nullptr; // [10][num_pages][64][128] fp16 pooled+normed+roped block keys
    // NEFON_QSA_IDX_INT8=1 alternative to `idx_pool` (allocated instead of it, ~49% smaller):
    int8_t* idx_pool_i8       = nullptr; // [10][num_pages][64][128] symmetric INT8 block keys, 128 B aligned/block
    half*   idx_pool_i8_scale = nullptr; // [10][num_pages][64] per-block scale = max_abs / 127 (clamped >= 1e-6)

    // LazyPHOTON On-Demand Decode-Time Exact KV Materialization telemetry (~0.35% of KV pool):
    uint8_t*  d_exact_blk_mask   = nullptr; // [max_blocks] 1 = exact 1x KV, 0 = coarse PHOTON Skip-KV
    uint32_t* d_unexact_blk_hits = nullptr; // [max_blocks] accumulated Top-512 block hits during decode
    int32_t*  d_lazy_max_blk     = nullptr; // [1] active compressed block upper bound (0 when inactive!)
    int       max_blocks         = 0;

    int num_pages = 0;
    int max_tokens = 0;
    int seq_len = 0;            // committed token count currently in KV cache

    // Optional KVarN (K4V2 / K4V4, G=128) KV cache storage (replaces k_int8/v_int8/k_scale/v_scale):
    kvarn::KVarNMode kvarn_mode = kvarn::KVarNMode::OFF;
    int kvarn_num_tiles   = 0;  // num_pages * 2 (128 tokens/tile)
    int kvarn_tile_bytes  = 0;
    uint8_t* kvarn_tiles  = nullptr; // [10][kvarn_num_tiles][2][kvarn_tile_bytes]
    half* k_kvarn_sink    = nullptr; // [10][128][2][256] rotated FP16 sink tile 0
    half* v_kvarn_sink    = nullptr; // [10][128][2][256] rotated FP16 sink tile 0
    half* k_kvarn_tail    = nullptr; // [10][256][2][256] rotated FP16 256-slot tail ring
    half* v_kvarn_tail    = nullptr; // [10][256][2][256] rotated FP16 256-slot tail ring
    float* kvarn_rot_scratch = nullptr; // [16 * 2][128][256] FP32 shared quantizer scratch

    void init_from_remaining_arena(StaticGpuArena& arena, kvarn::KVarNMode mode = kvarn::KVarNMode::OFF);
    int idx_reuse_num_blks = 0;            // host telemetry (device cnt is authoritative)
    int idx_reuse_base_pos = -1;           // logical past_len at snapshot (-1 = none)
    int32_t* idx_reuse_top_blks = nullptr; // [QSA_IDX_TOPK_BLOCKS] selected block snapshot (MTP only)
    int32_t* idx_reuse_cnt = nullptr;      // [1] snapshot selection count (MTP only)

    void reset() { seq_len = 0; ring_wrapped_flag = 0; idx_reuse_base_pos = -1; idx_reuse_num_blks = 0; }

    // Optional windowed sliding sink+ring mode (MTP drafter KV cache only; default off).
    // Logical position -> physical slot mapping is identity while logical_pos < max_tokens,
    // then wraps inside [ring_sink .. max_tokens). Non-MTP caches keep ring_sink = -1.
    int ring_sink = -1;            // >= 0 => ring enabled; number of permanent sink tokens
    int ring_len = 0;              // max_tokens - ring_sink (or max_tokens for no-sink fallback)
    int ring_wrapped_flag = 0;     // sticky host flag: a write reached logical pos >= max_tokens
    int32_t* slot_logical_pos = nullptr; // [max_tokens] logical pos per physical slot, -1 = empty
    bool ring_enabled() const { return ring_sink >= 0 && ring_len > 0 && slot_logical_pos != nullptr; }
    void reset_ring(cudaStream_t stream = nullptr);
};

// ============================================================================
// EXL3 sm_86 Kernels (Regime A Decode/Verify M<=8 & Regime B Prefill M>=64)
// ============================================================================
void launch_wht128_in_f16(
    const half* x, const half* suh, half* x_rot,
    int M, int K, cudaStream_t stream,
    const int32_t* d_early_stop = nullptr
);

// Multi-suh input rotation for 2 projections sharing the same x (bit-exact, count=2).
// Writes x_rot_all layout [2, M, K] (projection 0 at offset 0, projection 1 at M*K).
void launch_wht128_in_multi_f16_pair(
    const half* x,
    const half* suh0,
    const half* suh1,
    half* x_rot_all,
    int M, int K, cudaStream_t stream,
    const int32_t* d_early_stop = nullptr
);

void launch_exl3_linear_decode(
    const half* x_rot,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream,
    int nt_override = -1,
    const int32_t* d_early_stop = nullptr
);

void launch_exl3_linear_full_decode(
    const half* x,
    half* scratch_x_rot,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr
);

// General batch EXL3 linear (handles ANY M >= 1: calls Transposed-MMA for M < 32,
// and 142-TFLOPS Smem-staged Regime B prefill GEMM for M >= 32).
void launch_exl3_linear(
    const half* x,
    void* scratch,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream,
    int nt_override = -1,
    const int32_t* d_early_stop = nullptr
);

// Regime B (M >= 32) Smem-staged 142-TFLOPS EXL3 mul1 Prefill GEMM with fused WHT-128 + svh epilogue.
void launch_exl3_linear_prefill(
    const half* x,
    void* scratch,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream,
    bool input_prerotated = false,
    int y_row_stride = 0
);

// Pointer-table BM=256 multi-output prefill super-GEMM (count in 2..4, uniform bits & K).
// Returns true if launched, false if caller should fall back to per-projection launches.
bool launch_exl3_prefill_multi_4out(
    const half* const* x_rot_ptrs,
    const Exl3Linear* const* weights,
    float* const* y_f32_ptrs,
    half* const* y_f16_ptrs,
    const int* y_row_strides,
    int count,
    int M,
    cudaStream_t stream
);

// Dequantize a 128-aligned row chunk `[n_offset .. n_offset + chunk_n)` of an EXL3 linear
// with output WHT-128 + svh folded into FP16 `d_w_eff [chunk_n, w.in_features]`.
void launch_exl3_dequant_wht_svh_chunk_f16(
    const Exl3Linear& w,
    int n_offset,
    int chunk_n,
    half* d_w_eff,
    cudaStream_t stream
);

// Batched Grouped MoE Prefill (M > 8): reads each active 4-bpw expert once per <=16-token group!
void launch_moe_prefill(
    const half* x,
    const MoEWeights& moe,
    float* out_f32,
    void* scratch,
    int M,
    cudaStream_t stream,
    cublasHandle_t cublas = nullptr
);

// PEFT Shared-Expert LoRA delta additions (portable CUDA/HIP kernels for M <= MAX_VERIFY_TOK or cublas==nullptr;
// optional cuBLAS/hipBLAS GEMM for eager prefill M > MAX_VERIFY_TOK).
void launch_shared_lora_gate_up_add(
    const half* x_f16,
    const SharedExpLoraWeights& lora,
    float* gate_f32,
    float* up_f32,
    void* scratch_buf,
    int M,
    cublasHandle_t cublas = nullptr,
    cudaStream_t stream = nullptr
);

void launch_shared_lora_down_add(
    const half* h_act_f16,
    const SharedExpLoraWeights& lora,
    float* out_f32,
    void* scratch_buf,
    int M,
    cublasHandle_t cublas = nullptr,
    cudaStream_t stream = nullptr
);

// Input is ALREADY suh * x -> WHT-128 rotated: decode path for M <= 8, prefill path for M > 8.
void launch_exl3_linear_prerotated(
    const half* x_rot,
    void* scratch,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream,
    int nt_override = -1,
    int y_row_stride = 0,
    const int32_t* d_early_stop = nullptr
);

// Fused multi-projection 6-bpw EXL3 linear sharing the same input x (M <= 8, count in 2..4).
// Used by GDN (qkv+z: 6 -> 3 launches, plus optional fused M=1 conv1d+SiLU!) and QSA (q+k+v+idx: 12 -> 3 launches).
struct Exl3MultiProj6 {
    const Exl3Linear* w[4] = {nullptr, nullptr, nullptr, nullptr};
    float* y_f32[4]        = {nullptr, nullptr, nullptr, nullptr};
    half*  y_f16[4]        = {nullptr, nullptr, nullptr, nullptr};
    int    y_row_stride[4] = {0, 0, 0, 0}; // optional custom row stride (0 = w[i]->out_features)
    int count = 0;

    // Optional fused M=1 causal conv1d (k=4, state=3) + SiLU on projection 0 (GDN qkv):
    const half* gdn_conv_w     = nullptr; // [8192, 4]
    const half* gdn_conv_in    = nullptr; // [8192, 3]
    half*       gdn_conv_out   = nullptr; // [8192, 3]
    float*      gdn_qkv_silu   = nullptr; // [8192] FP32 post-conv+SiLU output
    // Optional fused SiLU(proj0) * proj1 -> FP16 output (when count == 2 && out_n[0] == out_n[1]):
    half*       fuse_silu_mul_out = nullptr;
};

void launch_exl3_multi_linear_6bit(
    const half* x,
    void* scratch,
    const Exl3MultiProj6& spec,
    int M,
    cudaStream_t stream,
    int nt_override = -1,
    const int32_t* d_early_stop = nullptr
);

namespace nemochonk::w137c {
bool try_single_m12(const float* x, void* scratch, size_t bytes, const Exl3Linear& w,
                    float* y, int m, cudaStream_t stream, int nt_override,
                    const int32_t* d_early_stop = nullptr);
}

// Wave-140-D (NEFON_B4_EXL3_FUSED_EXPAND_MULTI, default 0): mixed-(bits, K) multi-output
// bundle collapse at M in [9, 12].  Returns true when the bundle was fully dispatched
// (uniform sub-bundles via the untouched legacy recursion, singletons via the ordered
// W137-C 1-launch kernel).  Returns false when the caller must run the legacy whole-bundle
// path (gate off, uniform bundle, M out of band, ineligible singleton, or
// NEFON_EXL3_MULTI_LDS_WHT=1 whose legacy singleton is already a 1-launch kernel).
namespace nemochonk::w137c { struct Plan; }  // inside namespace hf: forward decl for the ordered-launch helper
namespace nemochonk::w140d {
// Ordered 1-launch kernel (W137-C template, HIP_M_CAP=12) for a precomputed plan; never
// re-solves.  Shared by w137c::try_single_m12 and the W140-D mixed-bundle collapse.
bool launch_single_m12_ordered(const hf::nemochonk::w137c::Plan& p, const float* x, void* scratch,
                               const Exl3Linear& w, float* y, int m, cudaStream_t stream,
                               int nt_override, const int32_t* d_early_stop);
bool try_multi_mixed_collapse(const float* x_f32, void* scratch, const Exl3MultiProj6& spec,
                              int M, cudaStream_t stream, int nt_override,
                              const int32_t* d_early_stop = nullptr);
}

// Portable CUDA+HIP single-output EXL3 linear taking FP32 input directly (1-kernel fused LDS-WHT-in + GEMV + WHT-out when eligible!).
void launch_exl3_linear_f32(
    const float* x_f32,
    void* scratch,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream,
    int nt_override = -1,
    const int32_t* d_early_stop = nullptr
);

// Portable CUDA+HIP fused multi-output EXL3 linear taking FP32 input directly (zero f32->f16 launch!).
// Supports uniform bit-width (1..8b) across count in 1..4 projections sharing x_f32[M, K].
void launch_exl3_multi_linear_f32(
    const float* x_f32,
    void* scratch,
    const Exl3MultiProj6& spec,
    int M,
    cudaStream_t stream,
    int nt_override = -1,
    const int32_t* d_early_stop = nullptr
);

// Portable CUDA+HIP fused EXL3 FFN (SharedExp / Dense) for M <= 8:
// w1 GEMV -> WHT128 -> *w1.svh -> ClampedReLU2(clamp_scale) -> *w2.suh -> WHT128 -> a1_rot_f16 -> w2 GEMV -> y_f32!
// Eliminates intermediate f32 buffer round-trip, clamped_relu2 launch, w1 reduce launch, w2 input-WHT launch, and w2 reduce launch!
void launch_exl3_ffn_clamped_relu2_f32(
    const float* x_f32,
    void* scratch,
    const Exl3Linear& w1,
    const Exl3Linear& w2,
    float clamp_scale,
    float* y_f32,
    int M,
    cudaStream_t stream,
    int nt_override = -1,
    const int32_t* d_early_stop = nullptr
);

// Portable CUDA+HIP fused M=1 EXL3 GEMV + WHT128 + svh + zero-materialization argmax (ideal for 262K LM head).
// d_argmax_scratch must hold at least 2 * (w.out_features / 128) floats.
void launch_exl3_linear_argmax_f32(
    const float* x_f32,
    void* scratch,
    const Exl3Linear& w,
    float* d_argmax_scratch,
    int32_t* d_out_argmax,
    cudaStream_t stream,
    int nt_override = -1,
    int banned_tok = -1,
    bool mask_reserved_992_995 = false,
    int banned_tok2 = -1
);

// Portable CUDA+HIP fused M=1 EXL3 GEMV + WHT128 + svh + argmax + exact online softmax top-1 prob.
// Optional 128-row WHT block shortlist: if `d_block_ids != nullptr` and `num_blocks > 0`,
// evaluates ONLY those `num_blocks` 128-row WHT blocks (e.g., 256 blocks = 32,768 rows = 2,048 16-row tiles)
// with ZERO extra VRAM and ZERO gather overhead!
// d_argmax_scratch must hold at least 3 * n_blocks_eff floats.
void launch_exl3_linear_argmax_prob_f32(
    const float* x_f32,
    void* scratch,
    const Exl3Linear& w,
    float* d_argmax_scratch,
    int32_t* d_out_argmax,
    float* d_out_prob,
    cudaStream_t stream,
    const int32_t* d_block_ids = nullptr,
    int num_blocks = 0,
    int nt_override = -1,
    const int32_t* d_early_stop = nullptr,
    bool mask_reserved_992_995 = false
);

void launch_moe_decode_verify(
    const half* x,
    const MoEWeights& moe,
    float* out_f32,
    void* scratch,
    int M,
    cudaStream_t stream,
    cudaStream_t stream_aux = nullptr,
    cudaEvent_t ev_fork = nullptr,
    cudaEvent_t ev_join = nullptr,
    int coprune_layer_idx = -1,
    int nt_override = -1,
    int fuse_override = -1,
    int s2_override = -1,
    const uint8_t* super_expert_mask = nullptr,
    cublasHandle_t cublas = nullptr
);

// General MoE forward (handles any M >= 1; chunks M > 8 into verified micro-batches until M2 Regime B)
void launch_moe_forward(
    const half* x,
    const MoEWeights& moe,
    float* out_f32,
    void* scratch,
    int M,
    cudaStream_t stream,
    cudaStream_t stream_aux = nullptr,
    cudaEvent_t ev_fork = nullptr,
    cudaEvent_t ev_join = nullptr,
    int coprune_layer_idx = -1,
    int nt_override = -1,
    int fuse_override = -1,
    int s2_override = -1,
    const uint8_t* super_expert_mask = nullptr,
    cublasHandle_t cublas = nullptr
);

// Unit-test hook for the CoPrune+ Safe single-CTA worklist phase (tests/test_coprune_verify.cu).
// coprune_layer_idx < 0 or protect_head/tail protection keeps the baseline dense Top-8.
void test_launch_coprune_worklist(
    const float* d_router_partials, // [2, M, 257] FP32
    int32_t* d_topk_ids,            // [M * 8]
    float* d_topk_weights,          // [M * 8]
    float* d_shared_scale,          // [M]
    int32_t* d_item_expert_ids,     // [M * 8] output: items[i].expert_id for i < *d_num_items
    int32_t* d_item_counts,         // [M * 8] output: items[i].count for i < *d_num_items
    int32_t* d_num_items,           // [1]
    int M,                         // 2..8
    int coprune_layer_idx,         // -1 = disabled, 0..39 = layer index
    int force_enable,              // 0 = disabled, 1 = enabled (bypasses env for unit tests)
    int k_min,                     // draft slot 1 core floor (default 3)
    float w_min,                   // utility threshold at T_ref=4 (default 0.18f)
    float lambda,                  // survival discount (default 0.75f)
    int protect_head,              // leading protected layers (default 2)
    int protect_tail,              // trailing protected layers (default 2)
    cudaStream_t stream
);

// Test-only: runs M=1 Router GEMV + Top-8 epilogue (fuse_override: -1=env, 0=baseline, 1=fused).
void test_launch_moe_router_top8_m1(
    const half* x,
    const MoEWeights& moe,
    int32_t* topk_ids,
    float* topk_weights,
    float* shared_scale,
    void* scratch,
    int fuse_override,
    cudaStream_t stream
);

// Unit-test hook for S2-MoE Safe Verify Expert Redirect + optional CoPrune+ composition
// (tests/test_s2_moe_redirect.cu). s2_override: -1 = cached env, 0 = off, 1 = on.
// s2_thresh < 0 uses cached NEFON_S2_MOE_THRESH; otherwise explicit (clamped [0, 0.25]).
void test_launch_s2_moe_redirect_worklist(
    const float* d_router_partials, // [2, M, 257] FP32
    int32_t* d_topk_ids,            // [M * 8]
    float* d_topk_weights,          // [M * 8]
    float* d_shared_scale,          // [M]
    int32_t* d_item_expert_ids,     // [M * 8]
    int32_t* d_item_counts,         // [M * 8]
    int32_t* d_num_items,           // [1]
    int M,                          // 2..8
    int coprune_layer_idx,          // -1 = disabled, 0..39 = layer index
    int force_enable,               // CoPrune+ force enable (bypasses env for unit tests)
    int k_min,                      // draft slot 1 core floor
    float w_min,                    // utility threshold at T_ref=4
    float lambda,                   // survival discount
    int protect_head,               // leading protected layers
    int protect_tail,               // trailing protected layers
    int s2_override,                // -1 = cached env, 0 = off, 1 = on
    float s2_thresh,                // <0 = cached env, else explicit relative threshold
    const uint8_t* d_super_expert_mask, // optional [256], 1 = protected super-expert
    cudaStream_t stream
);

// ============================================================================
// HyperConnections (Qwen4 GatedResidual) & Stream Expand Kernels
// ============================================================================
void launch_expand_streams_bf16_to_f32(
    const __nv_bfloat16* embed_bf16, // [M, 2048]
    float* streams_f32,              // [M, 4, 2048]
    int M,
    cudaStream_t stream
);

// GPU symmetric group-wise INT8 quantizer for GatedResidualWeights (1 CTA per group of group_size elements).
void launch_quantize_hc_f16_to_i8(
    const half* src_f16,
    int8_t* dst_i8,
    float* dst_scale,
    int num_groups,
    int group_size,
    cudaStream_t stream
);

// GPU WHT-128 block-rotated symmetric INT4 (g=32, [-7..+7]) quantizer for GatedResidualWeights.
// src_f16:   [rows, cols] FP16 (cols must be a positive multiple of 128)
// dst_i4:    [rows, cols / 2] packed signed 4-bit nibbles (2 nibbles/byte, low nibble first)
// dst_scale: [rows, cols / 32] FP16 per-32 group scales
void quantize_hc_f16_to_rot_i4(
    const half* src_f16,
    uint8_t* dst_i4,
    half* dst_scale,
    int rows,
    int cols,
    cudaStream_t stream
);

void launch_gated_residual_mix(
    float* streams_f32,              // [M, 4, 2048] FP32 (updated in-place if y_prev != nullptr)
    const GatedResidualWeights& gr,
    const float* y_prev_f32,         // optional deferred residual output from prior sublayer [M, 2048]
    const float* post_prev_f32,      // optional deferred inject gate [M, 4]
    half* out_mixed_f16,             // [M, 2048] fp16 collapsed output
    float* out_post_f32,             // [M, 4] fp32 inject gate (ignored if !gr.has_inject)
    void* scratch,
    cublasHandle_t cublas,
    int M,
    cudaStream_t stream,
    int nt_override = -1
);

void launch_gated_residual_apply(
    float* streams_f32,              // [M, 4, 2048] in-place FP32
    const float* y_f32,              // [M, 2048]
    const float* post_f32,           // [M, 4]
    int M,
    cudaStream_t stream
);

// ============================================================================
// PLE / EXL3-4bpw N-Gram Embedding Layer (0-indexed layers.1)
// ============================================================================
void launch_ple_engram_forward(
    float* streams_f32,                  // [M, 4, 2048] FP32 updated in-place!
    const PLEWeights& ple,
    const int16_t* d_ngram_rows,         // [num_unique, 33] packed EXL3-4bpw rings
    const int32_t* d_ngram_heads,        // [num_unique]
    const int32_t* d_ngram_inv,          // [M, 16]
    int num_unique,
    DualSlotRecurrentState& state,
    bool speculative_verify,             // if true, read committed -> write working + replay buf
    void* scratch,
    cublasHandle_t cublas,
    int M,
    cudaStream_t stream,
    bool reset_per_64 = false,
    uint32_t span_reset_mask = 0xFFFFFFFFu,
    const int32_t* d_branch_b_idx = nullptr,
    half* const* batch_ple_conv_ptrs = nullptr
);

// GPU per-row symmetric INT8 quantization of FP16 matrices: scale[r] = amax(row) / 127
// (1.0 for an all-zero row) and dst_i8[r,c] = clamp(round_nearest_even(src[r,c] / scale[r]), -127, 127).
// `cols` must be a multiple of 8.
void quantize_rowwise_f16_to_i8(
    const half* src_f16,
    int rows,
    int cols,
    int8_t* dst_i8,
    float* dst_scale,
    cudaStream_t stream
);

// Allocate per-row symmetric INT8 key_proj [HC_FLAT_DIM, PLE_EMBED_DIM] and value_proj
// [HIDDEN_SIZE, PLE_EMBED_DIM] plus FP32 row scales in `arena`, and quantize them from
// ple.key_proj / ple.value_proj. Synchronizes `stream` so callers may free temporary FP16 staging.
void quantize_ple_proj_i8(
    PLEWeights& ple,
    StaticGpuArena& arena,
    cudaStream_t stream
);

// Test-only: runs the fused PLE key/value projection kernel for M tokens
// (exercised by tests/test_ple_decode_parity.cu).
void test_launch_ple_key_val_proj_decode(
    const half* emb_f16,      // [M, PLE_EMBED_DIM]
    const half* key_proj,     // [HC_FLAT_DIM, PLE_EMBED_DIM]
    const half* value_proj,   // [HIDDEN_SIZE, PLE_EMBED_DIM]
    float* key_out,          // [M, HC_FLAT_DIM]
    float* val_out,          // [M, HIDDEN_SIZE]
    int M,
    cudaStream_t stream
);

// ============================================================================
// GatedDeltaNet (30 layers) + 18 us Dual-Slot Speculative Rollback
// ============================================================================
void launch_gdn_forward(
    const half* x_f16,                   // [M, 2048]
    const GDNWeights& gdn,
    int gdn_ord,                         // 0..29
    DualSlotRecurrentState& state,
    bool speculative_verify,             // true: committed -> working + save replay vectors
    float* out_f32,                      // [M, 2048]
    void* scratch,
    cublasHandle_t cublas,
    int M,
    cudaStream_t stream,
    cudaStream_t stream_aux = nullptr,
    cudaEvent_t ev_fork = nullptr,
    cudaEvent_t ev_join = nullptr,
    const PhotonGdnLayerGate* photon_gate = nullptr, // optional M4 Post-L2 PHOTON coarse jump-step gate
    bool reset_per_64 = false,                       // true => independent/merged 64-tok chunks!
    uint32_t span_reset_mask = 0xFFFFFFFFu,          // bit c = 1 => reset chunk c to s_anchor_f16 (or 0); 0 => continuous!
    const half* s_anchor_layer_f16 = nullptr,        // optional [32, 128, 128] FP16 stationary GDN seed for span refresh!
    const int32_t* d_branch_b_idx = nullptr,         // optional 2-branch tree verify fork index (0 = linear; >0 = slot forks from 0)
    float* const* batch_gdn_state_ptrs = nullptr,    // optional [M] per-request base ptrs to [30][32][128][128] FP32 states
    half* const*  batch_gdn_conv_ptrs = nullptr,     // optional [M] per-request base ptrs to [30][8192][3] FP16 conv states
    const float* d_gdn_log_decay_shift = nullptr,    // optional [1] device scalar ln(kappa)>=0 for M<=8 decode/verify (0/nullptr = bit-exact)
    int fuse_override = -1                           // -1=env(NEFON_GDN_FUSE_CONV_SWEEP), 0=unfused baseline, 1=fused M=1 conv+sweep
);

// Compact winning Branch B slots `[branch_b_idx .. branch_b_idx + count - 1]` ->
// `[fork_depth + 1 .. fork_depth + count]` in GDN + PLE replay rings before partial commit.
void launch_compact_recurrent_branch_b(
    DualSlotRecurrentState& state,
    int branch_b_idx,
    cudaStream_t stream,
    int fork_depth = 0,
    int count = 1
);

// Commit accepted tokens `num_accepted` (in 1..K+1) after speculative verify:
//   - Full accept (num_accepted == total_verify): 0 ns pointer swap!
//   - Partial accept: ~18 us parallel replay across all 30 GDN layers + PLE conv1d!
void launch_commit_recurrent_state(
    DualSlotRecurrentState& state,
    const Qwen4ModelWeights& weights,
    int num_accepted,
    int total_verify,
    cudaStream_t stream
);

// ============================================================================
// QSA Full Sparse Attention (10 layers) + Paged INT8 KV + FP16 Block Indexer
// ============================================================================
// Install / clear the Interleaved-MRoPE position override read by the QSA RoPE kernels
// (see qsa_paged_int8.cu). d_table: [count][3] = (t, h, w) per prompt slot in device
// memory (must stay valid until cleared); nullptr restores plain text behaviour.
void qsa_set_rope_override(const int32_t* d_table, int32_t count, int32_t delta);

void launch_qsa_kvarn_write_and_flush(
    const half* k_new,
    const half* v_new,
    half* k_sink,
    half* v_sink,
    half* k_tail,
    half* v_tail,
    uint8_t* kvarn_tiles,
    float* rot_scratch,
    int M,
    int past_len,
    const int32_t* d_past_len,
    int max_tokens,
    kvarn::KVarNMode mode,
    cudaStream_t stream,
    int pp_scale_override = -1
);

void launch_qsa_lora_qkv_add(
    const half* x_f16,
    const QsaLoraWeights& lora,
    float* qg_f32,
    float* k_f32,
    float* v_f32,
    void* scratch_buf,
    int M,
    cublasHandle_t cublas,
    cudaStream_t stream,
    int force_batch_mode = -1
);

void launch_qsa_lora_o_add(
    const half* attn_f16,
    const QsaLoraWeights& lora,
    bool prerotated,
    float* out_f32,
    void* scratch_buf,
    int M,
    cublasHandle_t cublas,
    cudaStream_t stream,
    int force_batch_mode = -1
);

struct QsaBatchDesc {
    const int32_t* d_past_len = nullptr;     // [M] logical pos before this token
    const int32_t* d_kv_base  = nullptr;     // [M] physical token base = slot * slot_kv_cap (multiple of 256)
    half* const*   d_idx_raw_ptrs = nullptr; // [M] per-request base ptrs to [10][4][128] FP16
    int            slot_kv_cap = 0;          // per-slot token capacity (multiple of 256)
};

void launch_qsa_forward(
    const half* x_f16,                   // [M, 2048]
    const QSAWeights& qsa,
    int qsa_ord,                         // 0..9
    QsaPagedKvCache& kv,
    int past_len,                        // absolute starting position (ignored if d_past_len != nullptr)
    float* out_f32,                      // [M, 2048]
    void* scratch,
    int M,
    cudaStream_t stream,
    const int32_t* d_past_len = nullptr, // optional GPU past_len pointer for static CUDA Graph decode
    bool force_sparse_graph = false,     // when d_past_len != nullptr, selects dense vs sparse graph topology
    cublasHandle_t cublas = nullptr,     // optional cuBLAS handle for fast M>8 Tensor-Core indexer scoring
    bool speculative_verify = false,     // when true, saves committed idx_raw & replay keys for exact rollback
    const QsaPhotonCoarseHooks* photon = nullptr, // optional M4 Post-L2 PHOTON coarse Mode A/B + trace hooks
    const Tier2ColdKvPool* tier2 = nullptr,       // optional M4 Tier-2 Host DRAM Cold KV overflow
    const int32_t* d_branch_b_idx = nullptr,      // optional 2-branch tree verify fork index (0 = linear; >0 = slot forks from 0)
    const QsaBatchDesc* batch_desc = nullptr,     // optional continuous-batching per-slot descriptor (M=1..8 independent reqs)
    int kv_base_offset = 0,                       // optional page-aligned KV offset for single-slot prefill into slot s > 0
    half* idx_raw_override = nullptr,             // optional [10][4][128] idx_raw buffer for single-slot prefill into slot s > 0
    int hoist_wht_override = -1,                  // optional split-KV KVarN inverse-WHT hoist override (-1 env, 0 off, 1 on)
    int idx_reuse_mode = 0                        // MTP Step-0 indexer reuse: 0 normal, 1 snapshot step-0, 2 reuse+patch
);

// ---------------------------------------------------------------------------
// NEFON_QSA_IDX_INT8 test hooks (defined in csrc/attention/qsa_paged_int8.cu).
// They expose the INT8 indexer quantizer/scorer so tests link nefon_core
// without including the kernel translation unit (zero duplicate symbols).
// ---------------------------------------------------------------------------
// Symmetric per-block quantization of FP16 pooled keys [num_blocks][128] ->
// INT8 keys + per-block half scale = max_abs / 127 (clamped >= 1e-6).
void test_qsa_idx_quantize_i8(
    const half* d_keys_f16, int8_t* d_keys_i8, half* d_scales,
    int num_blocks, cudaStream_t stream
);
// INT8 indexer scoring with the production dispatch (MF warp kernel for M <= 8,
// generic kernel otherwise): scores[M][score_stride], exact causal -1e30 mask.
void test_qsa_idx_score_i8(
    const float* d_q, const int8_t* d_keys_i8, const half* d_k_scale,
    float* d_scores, int M, int num_blocks, int score_stride, int past_len,
    cudaStream_t stream
);

// Compact winning Branch B slots `[branch_b_idx .. branch_b_idx + count - 1]` ->
// `[fork_depth + 1 .. fork_depth + count]` in QSA KV + indexer before partial commit.
void launch_compact_qsa_branch_b(
    QsaPagedKvCache& kv,
    const Qwen4ModelWeights& weights,
    int past_len_before,
    int branch_b_idx,
    cudaStream_t stream,
    const Tier2ColdKvPool* tier2 = nullptr,
    int fork_depth = 0,
    int count = 1
);

// Commit accepted tokens `num_accepted` (in 1..total_verify) for all 10 QSA layers' indexer tail buffer
void launch_commit_qsa_indexer_state(
    QsaPagedKvCache& kv,
    const Qwen4ModelWeights& weights,
    int past_len_before,
    int num_accepted,
    int total_verify,
    cudaStream_t stream
);

// Temporary Milestone 2 Built-In MTP Drafter Helpers (unloaded in Milestone 3 for DFly2)
void init_mtp_kv_cache(QsaPagedKvCache& mtp_kv, StaticGpuArena& arena, int max_tokens);
void launch_mtp_single_step(
    const float* d_in_streams,
    int64_t token_id,
    int mtp_pos,
    const Qwen4ModelWeights& weights,
    const HostHugePageDma& host_dma,
    QsaPagedKvCache& mtp_kv,
    float* d_out_streams,
    float* d_out_logits,
    void* scratch,
    cublasHandle_t cublas,
    cudaStream_t stream,
    int idx_reuse_mode = 0,
    int32_t* d_out_tok_i32 = nullptr
);

// Zero-copy GPU BF16 embedding gather for the fast MTP draft token chain.
void launch_mtp_embed_gather_bf16(
    const __nv_bfloat16* emb_table_dev,
    const int32_t* d_token_id,
    __nv_bfloat16* out_row_bf16,
    int vocab_size,
    cudaStream_t stream
);

// Zero-sync greedy MTP draft step (NEFON_MTP_FAST_DRAFT): reads the token id from
// d_token_ids[step], gathers its embedding from a device-accessible table, runs the
// MTP layer + shared lm_head, and writes the greedy argmax token to d_token_ids[step + 1].
void launch_mtp_greedy_draft_step(
    const float* d_in_streams,
    const __nv_bfloat16* d_emb_table_dev,
    int32_t* d_token_ids,
    int step,
    int mtp_pos,
    const Qwen4ModelWeights& weights,
    QsaPagedKvCache& mtp_kv,
    float* d_out_streams,
    float* d_out_logits,
    void* scratch,
    cublasHandle_t cublas,
    cudaStream_t stream,
    int idx_reuse_mode = 0
);
void launch_mtp_prefill_chunk(
    const float* d_in_streams,   // [M, 8192] FP32 backbone streams for positions mtp_pos..mtp_pos+M-1
    const int64_t* tokens_next,  // [M] host token IDs for positions mtp_pos+1..mtp_pos+M
    int M,
    int mtp_pos,
    const Qwen4ModelWeights& weights,
    const HostHugePageDma& host_dma,
    QsaPagedKvCache& mtp_kv,
    void* scratch,
    cublasHandle_t cublas,
    cudaStream_t stream
);

} // namespace hf
