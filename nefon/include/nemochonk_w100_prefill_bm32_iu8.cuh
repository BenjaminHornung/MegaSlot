#pragma once

// ============================================================================
// Wave-100 Patch 04: Dedicated fast-compiling TU header for:
//   1. Dynamic BM=32/64 (16-row n_m16 early exit) W2-IU8 bucket(0) kernel
//      (eliminates 100% of bucket(0) FP16 w2_wmma_db_kernel fallback!).
//   2. Tier-2 opt-in Prefill WSS-MoE tail pruning kernel
//      (NEFON_PREFILL_WSS_MOE_K, pins [0..256), [T-512..T), & all decode steps).
// ============================================================================

#include <cstddef>
#include <cstdint>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(NEFON_USE_HIP)
#include <cuda_runtime.h>
#endif

namespace hf {

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(NEFON_USE_HIP)

bool exl3_moe_w100_w2_iu8_bm32_64_eligible(
    int FF, int L, int E, int grid_u, int w2_mode, int out_mode,
    bool has_topk_w, int K, size_t off_w2_bits) noexcept;

bool launch_exl3_moe_w100_w2_iu8_bm32_64(
    half* a1_blk_inplace,
    const int32_t* num_uniq,
    const int32_t* uniq_idx,
    const int32_t* uniq_e,
    const int32_t* uniq_cnt,
    const int32_t* uniq_base,
    const int32_t* uniq_pairs,
    int tile_m,
    const uint8_t* experts_dev,
    size_t expert_stride,
    size_t off_w2_trellis,
    size_t off_w2_svh,
    size_t off_w2_bits,
    int w2_mode,
    float* partials,
    int FF, int L, int E,
    int grid_u,
    int out_mode,
    const float* topk_w,
    int K,
    bool fast_f32_atomic,
    cudaStream_t stream);

bool launch_w100_pwss_prefill_prune(
    int32_t* topk_ids,
    float* topk_weights,
    const half* wss_phi_row,
    int base_abs_pos,
    int total_prompt_tokens,
    int M,
    int num_experts,
    int top_k,
    int k_pf,
    int sink_guard,
    int query_tail_guard,
    cudaStream_t stream);

#else

inline bool exl3_moe_w100_w2_iu8_bm32_64_eligible(
    int, int, int, int, int, int, bool, int, size_t) noexcept {
    return false;
}

inline bool launch_exl3_moe_w100_w2_iu8_bm32_64(
    void*, const int32_t*, const int32_t*, const int32_t*, const int32_t*,
    const int32_t*, const int32_t*, int, const uint8_t*, size_t, size_t,
    size_t, size_t, int, float*, int, int, int, int, int, const float*,
    int, bool, void*) noexcept {
    return false;
}

inline bool launch_w100_pwss_prefill_prune(
    int32_t*, float*, const void*, int, int, int, int, int, int, int, int,
    void*) noexcept {
    return false;
}

#endif

} // namespace hf
