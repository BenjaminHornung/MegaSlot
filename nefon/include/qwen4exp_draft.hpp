#pragma once

#include "arena_allocator.cuh"
#include "gguf_loader.hpp"

#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <string>
#include <vector>

namespace hf {
namespace qwen4exp {

struct DraftModelConfig {
    std::string arch;
    std::string name;
    int num_layers       = 0;
    int hidden_size      = 0;
    int intermediate     = 0;
    int num_heads        = 0;
    int num_kv_heads     = 0;
    int head_dim         = 0;
    int vocab_size       = 0;
    int context_length   = 32768;
    int rope_dim         = 0;
    float rope_theta     = 1000000.0f;
    float rms_norm_eps   = 1e-6f;
    bool rope_neox       = true;

    // Optional Qwen3.5 / Qwen3Next hybrid GDN fields (num_gdn_layers > 0 when present)
    int num_gdn_layers   = 0;
    int num_attn_layers  = 0;
    int gdn_num_k_heads  = 0;
    int gdn_num_v_heads  = 0;
    int gdn_head_dim     = 128;
    int gdn_conv_k       = 4;
    int gdn_k_dim() const { return gdn_num_k_heads * gdn_head_dim; }
    int gdn_v_dim() const { return gdn_num_v_heads * gdn_head_dim; }
    int gdn_qkv_dim() const { return 2 * gdn_k_dim() + gdn_v_dim(); }
};

// Compact GPU-resident GGUF speculative draft model (supports standard Qwen2 / Qwen3 / Llama GQA
// decoder-only GGUFs with all 19 GGML quant types, optional Q/K-norm, optional Q/K/V bias, and
// FP16 KV cache with O(1) zero-copy rewind).
class Qwen4ExpDraftModel {
public:
    Qwen4ExpDraftModel() = default;
    ~Qwen4ExpDraftModel();

    Qwen4ExpDraftModel(const Qwen4ExpDraftModel&) = delete;
    Qwen4ExpDraftModel& operator=(const Qwen4ExpDraftModel&) = delete;

    void init(const std::string& gguf_path, int max_seq_len = 32768, int device_id = 0);
    void release();
    void reset();

    // Prefill `num_tokens` starting at `cur_pos_`. Returns greedy argmax token of the last token.
    int32_t prefill(const int64_t* h_tokens, int num_tokens);

    // Single-token decode at `cur_pos_`. Returns greedy argmax next token.
    int32_t decode_step(int64_t token_id);

    // Synchronize draft KV cache to exactly match `target_history` via O(1) prefix rewind
    // + minimal suffix prefill (typically 0-1 tokens on consecutive decode steps).
    void sync_history(const std::vector<int64_t>& target_history);

    // Propose up to `k` greedy draft tokens starting after `pending_token`.
    // Returns number of draft tokens written to `out_draft` (0..k).
    int draft_k_tokens(int64_t pending_token, int k, int64_t* out_draft);

    // O(1) zero-copy KV cache rewind to `new_pos` (0 <= new_pos <= cur_pos_).
    void rewind_to(int new_pos);

    bool is_initialized() const { return initialized_; }
    const DraftModelConfig& config() const { return cfg_; }
    int cur_pos() const { return cur_pos_; }
    int max_seq_len() const { return max_seq_len_; }
    const std::vector<int64_t>& history_ids() const { return history_ids_; }
    size_t vram_bytes() const { return arena_.capacity(); }

private:
    struct QuantWeight {
        void* ptr = nullptr;
        uint32_t type = 0;
        int rows = 0;
        int cols = 0;
    };

    struct LayerWeights {
        bool is_gdn = false;
        int ordinal = 0; // index into GDN state array or Attn KV array
        bool q_has_gate = false; // Qwen3.5 full-attention interleaved [Q, gate]

        float* attn_norm = nullptr;
        float* ffn_norm  = nullptr;

        // Standard / Qwen3.5 GQA Attention weights
        QuantWeight wq, wk, wv, wo;
        float* bq = nullptr;
        float* bk = nullptr;
        float* bv = nullptr;
        float* q_norm = nullptr;
        float* k_norm = nullptr;

        // Qwen3.5 GDN weights (when is_gdn == true)
        QuantWeight gdn_qkv, gdn_gate, gdn_alpha, gdn_beta, gdn_out;
        float* gdn_conv1d  = nullptr;
        float* gdn_a       = nullptr;
        float* gdn_dt_bias = nullptr;
        float* gdn_norm    = nullptr;

        QuantWeight w_gate, w_up, w_down;
    };

    QuantWeight upload_tensor(const std::string& name, int rows, int cols);
    float* upload_f32_optional(const std::string& name);
    int32_t forward_chunk(const int64_t* h_tokens, int M, bool compute_logits);

    GgufLoader gguf_;
    DraftModelConfig cfg_;
    StaticGpuArena arena_;
    cudaStream_t stream_ = nullptr;
    cublasHandle_t cublas_ = nullptr;

    QuantWeight w_embd_;
    QuantWeight w_output_;
    float* w_out_norm_ = nullptr;
    std::vector<LayerWeights> layers_;

    int max_seq_len_ = 0;
    int max_chunk_   = 512;
    __half* d_k_cache_ = nullptr; // [num_attn, max_seq, n_kv, head_dim]
    __half* d_v_cache_ = nullptr; // [num_attn, max_seq, n_kv, head_dim]

    // Qwen3.5 GDN recurrent states + 8-slot checkpoint ring for O(1) speculative rewind!
    static constexpr int GDN_REWIND_RING = 8;
    float* d_gdn_state_      = nullptr;
    float* d_gdn_conv_state_ = nullptr;
    float* d_gdn_state_ring_ = nullptr; // [GDN_REWIND_RING, gdn_state_elems_]
    float* d_gdn_conv_ring_  = nullptr; // [GDN_REWIND_RING, gdn_conv_elems_]
    int    gdn_ring_pos_[GDN_REWIND_RING] = {};
    size_t gdn_state_elems_  = 0;
    size_t gdn_conv_elems_   = 0;
    float* d_q_gate_         = nullptr; // [max_chunk, q_dim] (Qwen3.5 gated Q)
    float* d_gdn_qkv_        = nullptr; // [max_chunk, gdn_qkv_dim]
    float* d_gdn_z_          = nullptr; // [max_chunk, gdn_v_dim]
    float* d_gdn_alpha_      = nullptr; // [max_chunk, gdn_v_heads]
    float* d_gdn_beta_       = nullptr; // [max_chunk, gdn_v_heads]
    float* d_gdn_g_          = nullptr; // [max_chunk, gdn_v_heads]
    float* d_gdn_out_        = nullptr; // [max_chunk, gdn_v_dim]
    void save_gdn_checkpoint(int pos);

    int32_t* d_tok_ids_ = nullptr;
    float* d_x_         = nullptr; // [max_chunk, H]
    float* d_norm_      = nullptr; // [max_chunk, H]
    float* d_q_         = nullptr; // [max_chunk, n_heads * head_dim]
    float* d_k_         = nullptr; // [max_chunk, n_kv * head_dim]
    float* d_v_         = nullptr; // [max_chunk, n_kv * head_dim]
    float* d_attn_out_  = nullptr; // [max_chunk, n_heads * head_dim]
    float* d_proj_      = nullptr; // [max_chunk, H]
    float* d_gate_      = nullptr; // [max_chunk, FF]
    float* d_up_        = nullptr; // [max_chunk, FF]
    float* d_logits_    = nullptr; // [vocab_size]
    int32_t* d_argmax_  = nullptr; // [1]

    __nv_bfloat16* d_x_bf16_ = nullptr;
    __nv_bfloat16* d_w_bf16_ = nullptr;
    __nv_bfloat16* d_y_bf16_ = nullptr;
    size_t w_bf16_elems_     = 0;

    std::vector<int64_t> history_ids_;
    int cur_pos_ = 0;
    bool initialized_ = false;
};

} // namespace qwen4exp
} // namespace hf
