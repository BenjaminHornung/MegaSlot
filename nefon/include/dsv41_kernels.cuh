#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

#include "dsv41_config.hpp"
#include "dsv41_weights.cuh"

namespace hf {
namespace dsv41 {

enum class Dsv41QuantMode : int {
    NONE     = 0,
    FP8_E4M3 = 1, // block=32, E8M0 power-of-2 scale
    FP4_E4M3 = 2, // block=16, E4M3 scale (compressed KV)
    FP4_E8M0 = 3, // block=32, E8M0 scale (indexer Q/K)
};

// Persistent per-device scratch & cuBLAS handles (zero runtime allocation inside layer loop).
struct Dsv41DeviceWorkspace {
    int device_id = 0;
    cublasHandle_t cublas = nullptr;
    cudaStream_t compute_stream = nullptr;
    cudaStream_t copy_stream = nullptr;

    void* exl3_scratch = nullptr;     // 128 MiB for launch_exl3_linear
    size_t exl3_scratch_bytes = 128ULL << 20;

    // Cold-expert double/ring DMA staging slots on this GPU (up to kMaxStageSlots)
    static constexpr int kMaxStageSlots = 16;
    uint8_t* cold_stage_slots[kMaxStageSlots] = {};
    cudaEvent_t cold_stage_events[kMaxStageSlots] = {};
    cudaEvent_t cold_done_events[kMaxStageSlots] = {};
    size_t cold_stage_slot_bytes = 0;

    // Pre-allocated MoE workspace (zero runtime cudaMalloc)
    int moe_cap_t = 0;
    float* moe_gate = nullptr;
    float* moe_up = nullptr;
    half*  moe_inter_h = nullptr;
    half*  moe_x_exp = nullptr;
    float* moe_y_exp = nullptr;
    int32_t* d_moe_rows = nullptr;
    float*   d_moe_wts = nullptr;
    int32_t* h_moe_idx = nullptr;
    float*   h_moe_wts = nullptr;
    int32_t* h_moe_rows_flat = nullptr;
    float*   h_moe_wts_flat = nullptr;

    void init(int dev, size_t expert_slot_bytes = 18ULL << 20, int max_moe_tokens = 4096);
    void release();
};

// 1. Token embedding lookup -> h[T, hc=4, H] F32 + pre_init[T, 4] = {1,0,0,0}
void launch_dsv41_embed_expand(
    const __nv_bfloat16* d_embed_table, // [vocab, H]
    const int32_t* d_tokens,            // [T]
    float* d_h_f32,                     // [T, hc, H]
    float* d_pre_f32,                   // [T, hc]
    int T, int H, int hc,
    cudaStream_t stream
);

// 2. Hyper-Connections: mixes + Sinkhorn-Knopp -> pre[T, hc], post[T, hc], comb[T, hc*hc]
void launch_dsv41_hc_mix_split(
    const float* d_h_f32,   // [T, hc, H]
    const float* d_fn_f32,  // [(2+hc)*hc, hc*H] = [24, 20480]
    const float* d_scale,   // [3]
    const float* d_base,    // [(2+hc)*hc] = [24]
    float rms_eps, float hc_eps, int sinkhorn_iters,
    int T, int H, int hc,
    float* d_pre, float* d_post, float* d_comb,
    cudaStream_t stream
);

// Reduce h[T, hc, H] with pre[T, hc] + RMSNorm -> x_f32 [T, H] and/or x_f16 [T, H]
void launch_dsv41_hc_pre_rmsnorm(
    const float* d_h_f32,    // [T, hc, H]
    const float* d_pre,      // [T, hc]
    const float* d_norm_w,   // [H] (nullable -> no weight multiply)
    float eps,
    int T, int H, int hc,
    float* d_x_f32,          // nullable
    half* d_x_f16,           // nullable
    cudaStream_t stream
);

// h_out[t, s, d] = post[t, s] * y[t, d] + sum_j comb[t, j*hc + s] * res[t, j, d]
void launch_dsv41_hc_post(
    const float* d_y_f32,    // [T, H]
    const float* d_res_f32,  // [T, hc, H]
    const float* d_post,     // [T, hc]
    const float* d_comb,     // [T, hc*hc]
    int T, int H, int hc,
    float* d_h_out_f32,      // [T, hc, H] (safe if aliases d_res_f32 ONLY? No: keep distinct buffer or res!=out)
    cudaStream_t stream
);

// 3. Engram: dequant F8_E4M3 + F8_E8M0 -> BF16->F16 [T, 24*256], GEMM wkv, gated residual on h[T, hc, H]
void launch_dsv41_engram_apply(
    cublasHandle_t cublas,
    const Dsv41EngramLayerWeights& ew,
    const uint8_t* d_codes,    // [T * 24 * 256]
    const uint8_t* d_scales,   // [T * 24 * 8]
    half* d_e_f16_scratch,     // [T * 6144]
    float* d_kv_f32_scratch,   // [T * 25600]
    float* d_h_f32,            // [T, hc, H] (in/out)
    float eps, int T, int H, int hc,
    cudaStream_t stream
);

// 4. Vector Finish: optional RMSNorm -> optional RoPE (last rd dims) -> optional FP8/FP4 rounding
//    Can apply to x_f32 in-place, and optionally write F16 copy and/or compressed KV storage.
void launch_dsv41_finish(
    float* d_x_f32,             // [n_vecs, len]
    const float* d_norm_w,      // [len] (nullable)
    float eps,
    int n_vecs, int len,
    int rd,                     // 0 or qk_rope_head_dim (64)
    const float* d_cos_sin,     // [max_pos, rd/2, 2] (float2: cos, sin), indexed by (pos0 + (v / vpp) * pos_step)
    int pos0, int vpp, int pos_step, bool inverse_rope,
    Dsv41QuantMode qmode,
    half* d_out_f16,            // nullable [n_vecs, len]
    cudaStream_t stream
);

// Precompute YaRN/standard RoPE table [max_seq, rd/2] as float2 (cos, sin).
void launch_dsv41_init_rope_table(
    float2* d_cos_sin, int max_seq, int rd,
    int original_seq_len, float base_theta,
    float factor, float beta_fast, float beta_slow,
    cudaStream_t stream
);

// 5. Compressor (L2, L8, L14, L20): produces latent [T_comp, D=512] F32 from x_f16 [T, H]
void launch_dsv41_compress(
    cublasHandle_t cublas,
    const Dsv41CompressorWeights& cw,
    const half* d_x_f16,      // [T_comp * ratio, H]
    float* d_latent_f32,      // [T_comp, D]
    half* d_scratch_f16,      // [T_comp * ratio * D * 2]
    float* d_scratch_f32,     // [T_comp * ratio * D * 2]
    float eps,
    int T_comp, int H, int D,
    cudaStream_t stream
);

// 6. Native DSA Indexer: scores q_idx [T, nh=32, hd=128] vs ik [clen, hd=128], candidate blocks, topk [T, topk]
void launch_dsv41_indexer_topk(
    cublasHandle_t cublas,
    const Dsv41IndexerWeights& iw,
    void* exl3_scratch,
    const half* d_x_f16,         // [T, H]
    const float* d_qr_f32,       // [T, 1280]
    const float* d_ik_all_f32,   // [total_clen, 128]
    const float2* d_rope_comp,   // [max_pos, 32]
    int pos0, int ratio, int T, int total_clen,
    int base_clen,               // prefix clen before this chunk (lens[t] = (pos0 + t + 1) / ratio)
    int index_topk,              // 512
    bool compute_cand,           // true on cand_src (L20)
    bool use_cand,               // true on layers > cand_src (24..36)
    int cand_topk_blocks,        // 2048
    int cand_block_size,         // 8
    uint8_t* d_cand_mask,        // [T, clen_stride] persistent across layers > cand_src
    int cand_stride,
    int32_t* d_topk_idx,         // [T, index_topk] output (-1 invalid; values >= 0 offset into ckv)
    float* d_work_f32,           // scratch: q_idx [T,32,128], w [T,32], scores [chunk_t * total_clen]
    size_t work_f32_elems,
    cudaStream_t stream
);

// 7. MLA Sparse Attention (sliding window <= 128 + compressed topk <= 512, MQA KV_heads=1, D=512, H=64)
void launch_dsv41_sparse_attn(
    const float* d_q_f32,        // [T, H=64, D=512]
    const float* d_kv_win_f32,   // [N_win, D=512]
    const float* d_ckv_f32,      // [N_ckv, D=512]
    const float* d_attn_sink,    // [H=64]
    const int32_t* d_topk_idx,   // [T, topk_cnt] indices into d_ckv_f32 (-1 invalid); nullptr if ratio==0
    int topk_cnt,
    int T, int H, int D,
    int pos0,                    // first query index inside window/global seq
    int win_base,                // global position of d_kv_win_f32[0]
    int sliding_window,          // 128
    float scale,                 // 1/sqrt(512)
    float* d_out_f32,            // [T, H=64, D=512]
    cudaStream_t stream
);

// Helper: F32 -> half conversion & F16/F32 residual add
void launch_dsv41_f32_to_f16(const float* src, half* dst, size_t n, cudaStream_t stream);
void launch_dsv41_f16_to_f32(const half* src, float* dst, size_t n, cudaStream_t stream);

// 8. MoE Router (sqrt(softplus(x @ gate_w.T)) + bias top-k, normalized * routed_scale)
void launch_dsv41_moe_route(
    cublasHandle_t cublas,
    const half* d_x_f16,         // [T, H]
    const half* d_gate_w_f16,    // [E, H]
    const float* d_gate_bias,    // [E]
    float routed_scale,
    int T, int H, int E, int top_k,
    int32_t* d_topk_idx,         // [T, top_k]
    float* d_topk_w,             // [T, top_k]
    half* d_scores_f16_scratch,  // [T, E]
    cudaStream_t stream
);

// Full MoE forward (Shared + Routed across VRAM resident & Pinned-Host cold experts via pipelined DMA ring!)
void launch_dsv41_moe_forward(
    Dsv41DeviceWorkspace& ws,
    const Dsv41DenseLayerWeights& lw,
    const half* d_x_f16,         // [T, H]
    const int32_t* d_topk_idx,   // [T, top_k] (device!)
    const float* d_topk_w,       // [T, top_k] (device!)
    int T, int H, int inter, int top_k, float swiglu_limit,
    float* d_out_f32,            // [T, H]
    cudaStream_t stream
);

} // namespace dsv41
} // namespace hf
