#pragma once

// ============================================================================
// Host-facing declarations for pure-HIP gfx906 kernels.
// Zero rocBLAS / hipBLAS / hipBLASLt / gfx1100 dependencies.
// ============================================================================

#include "pro7_ipc_protocol.hpp"
#ifndef PRO7_CPU_TEST
#include <hip/hip_runtime.h>
#endif

namespace hf {
namespace pro7_sidecar {

inline constexpr uint32_t kPro7GridCtas          = 60u;  // 1 CTA/CU on Vega20 (60 CUs)
inline constexpr uint32_t kPro7BlockThreads       = 256u; // 4 x Wave64
inline constexpr uint32_t kPro7RadixMaxBins       = 2048u; // 11-bit top-of-float 3-pass radix (11+11+10)

// Expand four nibbles to signed bytes 2*u-15. Biased bytes stay in
// [113,143], so packed addition never carries into the next byte.
PRO7_HD int32_t pro7_expand_i4(uint16_t packed) noexcept {
    uint32_t v = packed;
    v = (v | (v << 8)) & 0x00ff00ffu;
    v = (v | (v << 4)) & 0x0f0f0f0fu;
    return static_cast<int32_t>((2u * v + 0x71717171u) ^ 0x80808080u);
}

// W110-A: Even/odd nibble split of 8 packed nibbles (uint32_t = 4 bytes) into two
// signed int8x4 words (2*u - 15) in 4 VALU insns each (8 vs 18 VALU insns per 8 nibbles!).
// Paired with even/odd de-interleaved Q8 weights -> 100% bit-exact int32 sdot4 sum.
PRO7_HD int32_t pro7_expand_i4_even(uint32_t w) noexcept {
    const uint32_t lo2 = (w << 1) & 0x1e1e1e1eu;
    return static_cast<int32_t>((lo2 + 0x71717171u) ^ 0x80808080u);
}
PRO7_HD int32_t pro7_expand_i4_odd(uint32_t w) noexcept {
    const uint32_t hi2 = (w >> 3) & 0x1e1e1e1eu;
    return static_cast<int32_t>((hi2 + 0x71717171u) ^ 0x80808080u);
}
// Monotonic IEEE-754 key. Collapse signed zero and rank NaNs last.
PRO7_HD uint32_t pro7_score_key(float score) noexcept {
    const uint32_t bits = pro7_f32_to_u32(score);
    const uint32_t mag = bits & 0x7fffffffu;
    if (mag > 0x7f800000u) return 0u;
    if (!mag) return 0x80000000u;
    return bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
}

PRO7_HD uint32_t pro7_visible(uint32_t past, uint32_t hot, uint32_t m, bool causal) noexcept {
    const uint32_t end = past + (causal ? m + 1u : 0u);
    return end > hot ? end - hot : 0u;
}

// Plain POD device-state layout: also visible to the CPU kernel emulator
// (test_pro7_sidecar_cpu.cpp compiles the real pro7_dsa_kernels_gfx906.cu for the host).
struct Pro7LayerDevicePtrs {
    uint8_t*    k4v2         = nullptr; // [max_tokens, 240]
    uint8_t*    idx_i4       = nullptr; // [max_tokens, 72]
    Box64Meta8* box64_meta   = nullptr; // [n_blocks]
    uint8_t*    box64_minmax = nullptr; // [n_blocks, 128]
    uint8_t*    skv_pool     = nullptr; // [skv_slots, 336 or 576]
    uint32_t*   pin_bitmap   = nullptr; // [ceil(max_tokens / 32)]
    uint32_t*   sp_index     = nullptr; // [2 * skv_slots]
    uint32_t    max_tokens   = 0;
    uint32_t    skv_slots    = 0;
    uint32_t    sp_table_cap = 0;
    uint32_t    n_blocks     = 0;
    uint32_t    cur_past_len = 0;
};

struct Pro7DeviceState {
    // Persistent-kernel mailbox & L2 generation barrier (in HBM2)
    Pro7CmdDesc* d_cur_cmd        = nullptr; // 1 x 64 B
    uint64_t*    d_epoch          = nullptr; // 1 x u64 (AGENT scope)
    uint32_t*    d_bar_cnt        = nullptr; // 2 x u32
    uint32_t*    d_bar_gen        = nullptr; // 1 x u32
    uint32_t*    d_layer_past_len = nullptr; // [8]
    uint32_t*    d_scores         = nullptr; // arena workspace, [M, max_tokens] ordered keys
    uint32_t*    d_hist           = nullptr; // double-buffered [2, grid, 256] + active block count
    int32_t*     d_topk_ids       = nullptr; // [kMaxDecodeM * kMaxTopK]
    float*       d_split_m        = nullptr; // [kPro7GridCtas * kQHeads]
    float*       d_split_l        = nullptr; // [kPro7GridCtas * kQHeads]
    float*       d_split_o        = nullptr; // [kPro7GridCtas * kQHeads * kHeadDim]
    uint16_t*    d_query          = nullptr; // decode_req_bytes(kMaxDecodeM)
    bool         profile_decode   = false;
    uint8_t*     d_append_slab_host = nullptr; // coherent mailbox slots or full host fallback
    uint32_t*    d_skv_alloc      = nullptr; // [8] monotonic side-pool bump allocator
    uint32_t*    d_skv_hits       = nullptr; // [1] hit counter per decode step
    // Wave-108A: Multi-slot partition + ROLM/LEND Pass-1 top-K stash (carved from 512 MiB workspace -> 0 tokens lost)
    uint32_t*    d_num_slots        = nullptr; // [1] active partition count in [1..kMaxPro7Slots]
    uint32_t*    d_slot_stride      = nullptr; // [1] active slot stride (64-tok aligned when >1 slot)
    uint32_t*    d_slot_past_len    = nullptr; // [kMaxPro7Slots * kDsaLayers] per-slot per-layer past_len
    int32_t*     d_topk_stash       = nullptr; // [kMaxPro7Slots * kDsaLayers * kMaxDecodeM * kMaxTopK] (4 MiB in WS)
    uint32_t*    d_topk_stash_count = nullptr; // [kMaxPro7Slots * kDsaLayers * kMaxDecodeM]
    uint32_t*    d_topk_stash_gen   = nullptr; // [kMaxPro7Slots * kDsaLayers] monotonic non-zero generation
    uint32_t*    d_topk_stash_m     = nullptr; // [kMaxPro7Slots * kDsaLayers] stashed M rows
    // Wave-109 Track C: Opt-in Pro VII Brain Co-Processor backing (ALL nullptr / 0 B VRAM by default!)
    const uint16_t* d_shadowhead_fp16     = nullptr; // [sh_vocab_size, sh_hidden_dim] FP16 LM-Head
    uint32_t        sh_vocab_size         = 0u;
    uint32_t        sh_hidden_dim         = 0u;
    const uint16_t* d_livemem_keys_fp16   = nullptr; // [livemem_num_cards, livemem_d_key] FP16 card key index
    uint32_t        livemem_num_cards     = 0u;
    uint32_t        livemem_d_key         = 0u;
    uint32_t        livemem_total_tokens  = 0u;
    uint32_t        brain_caps_mask       = 0u;      // Enabled capability bits (kPro7CapShadowHead/FouB4/LiveMem/...)
    const uint8_t*  d_livemem_k4v2[kDsaLayers]{};    // Per-layer K4V2 bank for MemCards 3.0 / 5L Repo-KV Slab
    Pro7LayerDevicePtrs layers[kDsaLayers]{};
    // W121-B: dedicated 5L Repo-KV slab (qo 3..7 -> [qo - 3]); all nullptr / 0 without --repo-slab-tokens.
    uint8_t*          d_repo_kv[kRepoSlabLayers]{};  // [repo_slab_tokens, 240]
    uint8_t*          d_repo_idx[kRepoSlabLayers]{}; // [repo_slab_tokens, 72]
    Pro7RepoSlabMeta* d_repo_meta      = nullptr;
    uint32_t          repo_slab_tokens = 0u;
};

#ifndef PRO7_CPU_TEST
// Launches the 60-CTA cooperative persistent Wave64 poller kernel on `stream`.
hipError_t launch_pro7_persistent_poll(
    Pro7GpuMailbox*        d_mailbox,
    uint8_t*               d_qo_cmd_slab,
    uint8_t*               d_qo_rsp_slab,
    uint8_t*               d_append_slab,
    const Pro7DeviceState* d_state,
    uint64_t               qo_slab_bytes,
    uint64_t               append_slab_bytes,
    uint32_t               dual_k8v8,
    hipStream_t            stream,
    uint64_t               idle_backoff_ticks = 125000ull); // 5 ms @ 25 MHz wall_clock

// Standalone non-persistent kernel launchers (used by S4 RTT comparison & unit dispatch).
hipError_t launch_pro7_ping_echo(
    const uint8_t* src,
    uint8_t*       dst,
    uint32_t       nbytes,
    uint64_t*      t_start_out,
    uint64_t*      t_end_out,
    hipStream_t    stream);

hipError_t launch_pro7_idx_i4_scan(
    const uint16_t* q_idx_fp16,
    const float*    w_proj,
    const uint8_t*  idx_i4,
    const Box64Meta8* box64_meta,
    const uint8_t*  box64_minmax,
    float*          scores_out,
    uint32_t*       active_block_count,
    uint32_t        m_rows,
    uint32_t        past_len,
    uint32_t        hot_prefix_end,
    uint32_t        use_box64,
    uint32_t        use_q12_udot8,
    hipStream_t     stream);

hipError_t launch_pro7_sparse_mqa_eden_k4v2(
    const uint16_t* q_attn_fp16,
    const int32_t*  topk_ids,
    const uint8_t*  k4v2,
    const uint32_t* pin_bitmap,
    const uint32_t* sp_index,
    const uint8_t*  skv_pool,
    float*          split_m,
    float*          split_l,
    float*          split_o,
    uint16_t*       attn_out_fp16,
    float*          lse_out,
    uint32_t        m_rows,
    uint32_t        topk,
    uint32_t        layer_idx,
    uint32_t        sp_table_cap,
    uint32_t        skv_slots,
    uint32_t        flags,
    uint32_t*       skv_hits_out,
    hipStream_t     stream);

hipError_t launch_pro7_box64_build(
    const uint8_t* idx_i4,
    Box64Meta8*    box64_meta,
    uint8_t*       box64_minmax,
    uint32_t       total_tokens,
    uint32_t       blk_start,
    uint32_t       blk_count,
    hipStream_t    stream);

#endif
} // namespace pro7_sidecar
} // namespace hf

// WAVE-144-D: strictly additive Mean+Top1-Outlier page-summary kernels (default OFF).
#include "pro7_page_summary_outlier.hpp"

namespace hf {
namespace nemochonk {
namespace w144d {
#ifndef PRO7_CPU_TEST
hipError_t launch_w144d_pro7_build_page_summary(
    const float* keys,
    PageSummaryMeanOutlier* out_summaries,
    uint32_t total_tokens,
    hipStream_t stream);

hipError_t launch_w144d_pro7_score_page_summaries(
    const float* queries,
    const PageSummaryMeanOutlier* summaries,
    float* scores_out,
    uint32_t m_rows,
    uint32_t n_pages,
    hipStream_t stream);
#endif
} // namespace w144d
} // namespace nemochonk
} // namespace hf

// WAVE-145-D: strictly additive 2LEVEL_BOX2048+INT4_NRET3 coarse prune kernel (default OFF).
#include "pro7_w145_d_preempt_box2048_r4.hpp"

namespace hf {
namespace nemochonk {
namespace w145d {
#ifndef PRO7_CPU_TEST
hipError_t launch_w145d_pro7_box2048_prune(
    const float* queries,
    const Box2048Int8* boxes,
    const float* thresholds,
    uint32_t* keep_mask_out,
    uint32_t m_rows,
    uint32_t n_boxes,
    hipStream_t stream);
#endif
} // namespace w145d
} // namespace nemochonk
} // namespace hf
