#include "qwen4exp_engine.hpp"
#include "ggml_quants.cuh"
#include "qwen4exp_kernels.cuh"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <sys/mman.h>

namespace hf {
namespace qwen4exp {

Qwen4ExpEngine::~Qwen4ExpEngine() {
    release();
}

void Qwen4ExpEngine::release() {
    moe_pool_.release();
    if (cublas_) { (void)cublasDestroy(cublas_); cublas_ = nullptr; }
    if (stream_) { (void)cudaStreamDestroy(stream_); stream_ = nullptr; }
    arena_.release();
    gguf_.close();
    layers_.clear();
    history_ids_.clear();
    h_ple_emb_.clear();
    cur_pos_ = 0;
    initialized_ = false;
}

Qwen4ExpEngine::QuantWeight Qwen4ExpEngine::upload_tensor(const std::string& name, int rows, int cols) {
    const auto& ti = gguf_.get_tensor(name);
    const void* src = gguf_.raw_ptr(name);
    const size_t expected = ggml_q::row_bytes(ti.type, cols) * size_t(rows);
    const size_t nbytes = (ti.nbytes > 0) ? ti.nbytes : expected;
    if (expected > 0 && nbytes < expected) {
        throw std::runtime_error("Qwen4ExpEngine: tensor " + name + " size mismatch (" +
                                 std::to_string(nbytes) + " < " + std::to_string(expected) + ")");
    }
    void* dst = arena_.alloc(nbytes, name.c_str(), 256);
    HF_CUDA_CHECK(cudaMemcpy(dst, src, nbytes, cudaMemcpyHostToDevice));
    QuantWeight qw;
    qw.ptr  = dst;
    qw.type = ti.type;
    qw.rows = rows;
    qw.cols = cols;
    return qw;
}

float* Qwen4ExpEngine::upload_f32_tensor(const std::string& name) {
    const auto& ti = gguf_.get_tensor(name);
    size_t ne = 1;
    for (auto d : ti.dims) ne *= size_t(d);
    float* dst = arena_.alloc_typed<float>(ne, name.c_str());
    if (ti.type == uint32_t(GgmlType::F32)) {
        HF_CUDA_CHECK(cudaMemcpy(dst, gguf_.raw_ptr(name), ne * sizeof(float), cudaMemcpyHostToDevice));
    } else {
        std::vector<float> tmp(ne);
        ggml_q::dequant_row_cpu(ti.type, gguf_.raw_ptr(name), tmp.data(), int(ne));
        HF_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), ne * sizeof(float), cudaMemcpyHostToDevice));
    }
    return dst;
}

void Qwen4ExpEngine::init(const std::string& model_path, const Qwen4ExpInitOptions& opt) {
    release();
    opt_ = opt;
    HF_CUDA_CHECK(cudaSetDevice(opt.device_id));
    HF_CUDA_CHECK(cudaStreamCreate(&stream_));
    if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("Qwen4ExpEngine: cublasCreate failed");
    }
    cublasSetStream(cublas_, stream_);

    // 1. Open multi-shard GGUF and parse qwen4exp config
    gguf_.open(model_path);
    cfg_ = Qwen4ExpConfig::from_gguf(gguf_);

    max_seq_len_ = std::min(opt.max_seq_len > 0 ? opt.max_seq_len : 65536, cfg_.context_length);
    max_seq_len_ = (max_seq_len_ + 31) & ~31;
    max_blocks_  = (max_seq_len_ + cfg_.idx_compress - 1) / cfg_.idx_compress;
    max_chunk_   = std::clamp(opt.prefill_chunk > 0 ? opt.prefill_chunk : 512, 32, 1024);

    // 2. Allocate Static GPU Arena (leave ~640 MiB driver/desktop headroom when auto-sized)
    size_t free_b = 0, total_b = 0;
    HF_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    size_t arena_bytes = (opt.vram_arena_mib > 0)
                             ? (opt.vram_arena_mib << 20)
                             : ((free_b > (768ULL << 20)) ? (free_b - (640ULL << 20)) : (free_b * 9 / 10));
    arena_bytes = arena_bytes & ~((1ULL << 20) - 1);
    arena_.init(opt.device_id, arena_bytes);

    std::printf("[Qwen4ExpEngine] Loading %s: L=%d (%d GDN + %d QSA), H=%d, E=%d (top-%d), FF=%d, V=%d, max_seq=%d\n",
                gguf_.get_string("general.name", "Qwen3.8-Flash-Next").c_str(),
                cfg_.num_layers, cfg_.num_gdn_layers, cfg_.num_qsa_layers,
                cfg_.hidden_size, cfg_.num_experts, cfg_.top_k, cfg_.moe_intermediate,
                cfg_.vocab_size, max_seq_len_);

    // 3. Upload 100% of Dense Weights into VRAM (~4.1-4.6 GiB)
    const size_t used_before_dense = arena_.used();
    const int H = cfg_.hidden_size;
    const int F = cfg_.hc_flat_dim();
    const int R = cfg_.hc_rank;
    const int M_HC = cfg_.hc_mult;
    const int FF = cfg_.shared_intermediate;

    w_embd_   = upload_tensor("token_embd.weight", cfg_.vocab_size, H);
    w_output_ = upload_tensor("output.weight", cfg_.vocab_size, H);
    w_output_hc_.norm   = upload_f32_tensor("output_hc_norm.weight");
    w_output_hc_.down   = upload_tensor("output_hc_down.weight", R, F);
    w_output_hc_.up     = upload_tensor("output_hc_up.weight", F, R);
    w_output_hc_.inject = {};

    // PLE dense weights + NVMe mmap pointer to 51B N-gram table
    {
        const std::string pp = "blk." + std::to_string(cfg_.ple_layer_idx) + ".";
        w_ple_key_    = upload_tensor(pp + "ple_key.weight", F, H);
        w_ple_val_    = upload_tensor(pp + "ple_value.weight", H, H);
        w_ple_norm_k_ = upload_f32_tensor(pp + "ple_norm_key.weight");
        w_ple_norm_q_ = upload_f32_tensor(pp + "ple_norm_query.weight");
        w_ple_norm_c_ = upload_f32_tensor(pp + "ple_norm_conv.weight");

        const auto& tc = gguf_.get_tensor(pp + "ple_conv1d.weight");
        const size_t n_conv = size_t(F) * size_t(cfg_.ple_conv_k);
        w_ple_conv1d_ = arena_.alloc_typed<__half>(n_conv, "ple_conv1d");
        if (tc.type == uint32_t(GgmlType::F16)) {
            HF_CUDA_CHECK(cudaMemcpy(w_ple_conv1d_, gguf_.raw_ptr(pp + "ple_conv1d.weight"),
                                     n_conv * sizeof(__half), cudaMemcpyHostToDevice));
        } else {
            std::vector<float> tmp(n_conv);
            ggml_q::dequant_row_cpu(tc.type, gguf_.raw_ptr(pp + "ple_conv1d.weight"), tmp.data(), int(n_conv));
            std::vector<__half> tmp_h(n_conv);
            for (size_t i = 0; i < n_conv; ++i) tmp_h[i] = __float2half(tmp[i]);
            HF_CUDA_CHECK(cudaMemcpy(w_ple_conv1d_, tmp_h.data(), n_conv * sizeof(__half), cudaMemcpyHostToDevice));
        }

        if (gguf_.has_tensor("per_layer_token_embd.weight")) {
            const auto& tp = gguf_.get_tensor("per_layer_token_embd.weight");
            ple_table_mmap_ = static_cast<const uint8_t*>(gguf_.raw_ptr("per_layer_token_embd.weight"));
            ple_table_type_ = tp.type;
            ple_row_bytes_  = ggml_q::row_bytes(tp.type, cfg_.ple_head_dim);
            ple_total_rows_ = (tp.dims.size() >= 2) ? tp.dims[1] : 0;
            // Disable 128 KB kernel readahead on random 90-byte PLE lookups!
            if (ple_table_mmap_ && tp.nbytes > 0) {
                const uintptr_t addr = reinterpret_cast<uintptr_t>(ple_table_mmap_);
                const uintptr_t aligned = addr & ~uintptr_t(4095);
                const size_t len = tp.nbytes + size_t(addr - aligned);
                (void)madvise(reinterpret_cast<void*>(aligned), len, MADV_RANDOM);
            }
            std::printf("[Qwen4ExpEngine] PLE N-gram table: NVMe mmap (%lld rows x %d %s = %.2f GiB, 0 B VRAM/RAM)\n",
                        (long long)ple_total_rows_, cfg_.ple_head_dim, ggml_type_name(tp.type),
                        double(tp.nbytes) / (1024.0 * 1024.0 * 1024.0));
        }
    }

    layers_.resize(size_t(cfg_.num_layers));
    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto& lw = layers_[l];
        const std::string pfx = "blk." + std::to_string(l) + ".";
        lw.is_qsa  = cfg_.is_qsa_layer(l);
        lw.ordinal = cfg_.layer_ordinal[l];

        lw.hc_attn.norm   = upload_f32_tensor(pfx + "hc_attn_norm.weight");
        lw.hc_attn.down   = upload_tensor(pfx + "hc_attn_down.weight", R, F);
        lw.hc_attn.up     = upload_tensor(pfx + "hc_attn_up.weight", F, R);
        lw.hc_attn.inject = upload_tensor(pfx + "hc_attn_inject.weight", M_HC, F);

        lw.hc_ffn.norm    = upload_f32_tensor(pfx + "hc_ffn_norm.weight");
        lw.hc_ffn.down    = upload_tensor(pfx + "hc_ffn_down.weight", R, F);
        lw.hc_ffn.up      = upload_tensor(pfx + "hc_ffn_up.weight", F, R);
        lw.hc_ffn.inject  = upload_tensor(pfx + "hc_ffn_inject.weight", M_HC, F);

        if (lw.is_qsa) {
            lw.qsa_q      = upload_tensor(pfx + "attn_q.weight", cfg_.qsa_q_out_dim(), H);
            lw.qsa_k      = upload_tensor(pfx + "attn_k.weight", cfg_.qsa_kv_out_dim(), H);
            lw.qsa_v      = upload_tensor(pfx + "attn_v.weight", cfg_.qsa_kv_out_dim(), H);
            lw.qsa_out    = upload_tensor(pfx + "attn_output.weight", H, cfg_.qsa_o_in_dim());
            lw.qsa_q_norm = upload_f32_tensor(pfx + "attn_q_norm.weight");
            lw.qsa_k_norm = upload_f32_tensor(pfx + "attn_k_norm.weight");
            lw.idx_q_proj = upload_tensor(pfx + "indexer.q_proj.weight", cfg_.idx_q_heads * cfg_.idx_head_dim, H);
            lw.idx_k_proj = upload_tensor(pfx + "indexer.k_proj.weight", cfg_.idx_head_dim, H);
            lw.idx_q_norm = upload_f32_tensor(pfx + "indexer.q_norm.weight");
            lw.idx_k_norm = upload_f32_tensor(pfx + "indexer.k_norm.weight");
        } else {
            lw.gdn_qkv     = upload_tensor(pfx + "attn_qkv.weight", cfg_.gdn_qkv_dim(), H);
            lw.gdn_gate    = upload_tensor(pfx + "attn_gate.weight", cfg_.gdn_v_dim(), H);
            lw.gdn_alpha   = upload_tensor(pfx + "ssm_alpha.weight", cfg_.gdn_num_v_heads, H);
            lw.gdn_beta    = upload_tensor(pfx + "ssm_beta.weight", cfg_.gdn_num_v_heads, H);
            lw.gdn_out     = upload_tensor(pfx + "ssm_out.weight", H, cfg_.gdn_v_dim());
            lw.gdn_conv1d  = upload_f32_tensor(pfx + "ssm_conv1d.weight");
            lw.gdn_a       = upload_f32_tensor(pfx + "ssm_a");
            lw.gdn_dt_bias = upload_f32_tensor(pfx + "ssm_dt.bias");
            lw.gdn_norm    = upload_f32_tensor(pfx + "ssm_norm.weight");
        }

        lw.router         = upload_tensor(pfx + "ffn_gate_inp.weight", cfg_.num_experts, H);
        lw.shexp_gate_inp = upload_tensor(pfx + "ffn_gate_inp_shexp.weight", 1, H);
        lw.shexp_gate     = upload_tensor(pfx + "ffn_gate_shexp.weight", FF, H);
        lw.shexp_up       = upload_tensor(pfx + "ffn_up_shexp.weight", FF, H);
        lw.shexp_down     = upload_tensor(pfx + "ffn_down_shexp.weight", H, FF);
    }
    dense_vram_bytes_ = arena_.used() - used_before_dense;
    std::printf("[Qwen4ExpEngine] Uploaded all dense weights to VRAM: %.2f GiB\n",
                double(dense_vram_bytes_) / (1024.0 * 1024.0 * 1024.0));

    // 4. Allocate Recurrent States + QSA INT8 KV Cache in VRAM
    d_gdn_state_      = arena_.alloc_typed<float>(size_t(cfg_.num_gdn_layers) * cfg_.gdn_num_v_heads * cfg_.gdn_head_dim * cfg_.gdn_head_dim, "gdn_state");
    d_gdn_conv_state_ = arena_.alloc_typed<float>(size_t(cfg_.num_gdn_layers) * cfg_.gdn_qkv_dim() * cfg_.gdn_conv_state_len(), "gdn_conv_state");
    d_ple_conv_state_ = arena_.alloc_typed<float>(size_t(F) * cfg_.ple_conv_state_len(), "ple_conv_state");

    const size_t kv_elems = size_t(cfg_.num_qsa_layers) * max_seq_len_ * cfg_.qsa_num_kv_heads * cfg_.qsa_head_dim;
    const size_t sc_elems = size_t(cfg_.num_qsa_layers) * max_seq_len_ * cfg_.qsa_num_kv_heads * (cfg_.qsa_head_dim / 32);
    const size_t ip_elems = size_t(cfg_.num_qsa_layers) * max_blocks_ * cfg_.idx_head_dim;
    d_k_cache_  = arena_.alloc_typed<int8_t>(kv_elems, "qsa_k_int8");
    d_v_cache_  = arena_.alloc_typed<int8_t>(kv_elems, "qsa_v_int8");
    d_k_scales_ = arena_.alloc_typed<__half>(sc_elems, "qsa_k_scales");
    d_v_scales_ = arena_.alloc_typed<__half>(sc_elems, "qsa_v_scales");
    d_idx_pool_ = arena_.alloc_typed<__half>(ip_elems, "qsa_idx_pool");
    d_idx_raw_  = arena_.alloc_typed<__half>(size_t(cfg_.num_qsa_layers) * 4 * cfg_.idx_head_dim, "qsa_idx_raw");

    // 5. Allocate Activation & GEMM Scratch Buffers
    const int MC = max_chunk_;
    d_tok_ids_      = arena_.alloc_typed<int32_t>(MC, "tok_ids");
    d_streams_      = arena_.alloc_typed<float>(size_t(MC) * F, "streams");
    d_normed_       = arena_.alloc_typed<float>(size_t(MC) * F, "normed");
    d_hc_t_         = arena_.alloc_typed<float>(size_t(MC) * R, "hc_t");
    d_hc_up_        = arena_.alloc_typed<float>(size_t(MC) * F, "hc_up");
    d_post_a_       = arena_.alloc_typed<float>(size_t(MC) * M_HC, "post_a");
    d_post_b_       = arena_.alloc_typed<float>(size_t(MC) * M_HC, "post_b");
    d_mixed_        = arena_.alloc_typed<float>(size_t(MC) * H, "mixed");
    d_sublayer_y_   = arena_.alloc_typed<float>(size_t(MC) * H, "sublayer_y");
    d_buf_a_        = arena_.alloc_typed<float>(size_t(MC) * std::max(cfg_.qsa_q_out_dim(), F), "buf_a");
    d_buf_b_        = arena_.alloc_typed<float>(size_t(MC) * std::max(cfg_.qsa_o_in_dim(), cfg_.gdn_v_dim()), "buf_b");
    d_buf_c_        = arena_.alloc_typed<float>(size_t(MC) * cfg_.qsa_o_in_dim(), "buf_c");
    d_buf_d_        = arena_.alloc_typed<float>(size_t(MC) * F, "buf_d");
    d_kv_tmp_k_     = arena_.alloc_typed<float>(size_t(MC) * cfg_.qsa_kv_out_dim(), "kv_tmp_k");
    d_kv_tmp_v_     = arena_.alloc_typed<float>(size_t(MC) * cfg_.qsa_kv_out_dim(), "kv_tmp_v");
    d_gdn_alpha_    = arena_.alloc_typed<float>(size_t(MC) * cfg_.gdn_num_v_heads, "gdn_alpha");
    d_gdn_beta_     = arena_.alloc_typed<float>(size_t(MC) * cfg_.gdn_num_v_heads, "gdn_beta");
    d_gdn_g_        = arena_.alloc_typed<float>(size_t(MC) * cfg_.gdn_num_v_heads, "gdn_g");
    d_idx_q_        = arena_.alloc_typed<float>(size_t(MC) * cfg_.idx_q_heads * cfg_.idx_head_dim, "idx_q");
    d_idx_k_        = arena_.alloc_typed<float>(size_t(MC) * cfg_.idx_head_dim, "idx_k");
    d_idx_scores_   = arena_.alloc_typed<float>(size_t(MC) * max_blocks_, "idx_scores");
    d_idx_topk_     = arena_.alloc_typed<int32_t>(size_t(MC) * cfg_.idx_topk_blocks(), "idx_topk");
    d_idx_counts_   = arena_.alloc_typed<int32_t>(MC, "idx_counts");
    d_router_logits_= arena_.alloc_typed<float>(size_t(MC) * cfg_.num_experts, "router_logits");
    d_topk_ids_     = arena_.alloc_typed<int32_t>(size_t(MC) * cfg_.top_k, "topk_ids");
    d_topk_weights_ = arena_.alloc_typed<float>(size_t(MC) * cfg_.top_k, "topk_weights");
    d_shexp_logit_  = arena_.alloc_typed<float>(MC, "shexp_logit");
    d_shexp_gate_   = arena_.alloc_typed<float>(size_t(MC) * FF, "shexp_gate");
    d_shexp_up_     = arena_.alloc_typed<float>(size_t(MC) * FF, "shexp_up");
    d_shexp_out_    = arena_.alloc_typed<float>(size_t(MC) * H, "shexp_out");
    d_logits_       = arena_.alloc_typed<float>(cfg_.vocab_size, "logits");
    d_argmax_       = arena_.alloc_typed<int32_t>(1, "argmax");

    const size_t x_bf_n = size_t(MC) * std::max(cfg_.qsa_q_out_dim(), F);
    w_bf16_elems_       = 32ULL << 20; // 32M BF16 = 64 MiB (covers any full projection tile + MoE multi-M)
    d_x_bf16_           = arena_.alloc_typed<__nv_bfloat16>(x_bf_n, "x_bf16");
    d_w_bf16_           = arena_.alloc_typed<__nv_bfloat16>(w_bf16_elems_, "w_bf16");
    d_y_bf16_           = arena_.alloc_typed<__nv_bfloat16>(x_bf_n, "y_bf16");

    // 6. Dedicate 100% of remaining Static GPU Arena to Tier-0 MoE Hot-Expert Cache!
    const size_t moe_vram_rem = (arena_.capacity() > arena_.used() + 4096)
                                    ? ((arena_.capacity() - arena_.used() - 4096) & ~255ULL)
                                    : 0;
    void* moe_vram_base = arena_.alloc(moe_vram_rem, "moe_tier0_vram_cache", 256);
    moe_pool_.init(gguf_, cfg_, moe_vram_base, moe_vram_rem, opt.moe_ram_gib << 30);

    h_ple_emb_.resize(size_t(MC) * size_t(H));
    reset();
    initialized_ = true;
}

void Qwen4ExpEngine::reset() {
    cur_pos_ = 0;
    history_ids_.clear();
    if (d_gdn_state_) {
        HF_CUDA_CHECK(cudaMemsetAsync(d_gdn_state_, 0,
            size_t(cfg_.num_gdn_layers) * cfg_.gdn_num_v_heads * cfg_.gdn_head_dim * cfg_.gdn_head_dim * sizeof(float), stream_));
    }
    if (d_gdn_conv_state_) {
        HF_CUDA_CHECK(cudaMemsetAsync(d_gdn_conv_state_, 0,
            size_t(cfg_.num_gdn_layers) * cfg_.gdn_qkv_dim() * cfg_.gdn_conv_state_len() * sizeof(float), stream_));
    }
    if (d_ple_conv_state_) {
        HF_CUDA_CHECK(cudaMemsetAsync(d_ple_conv_state_, 0,
            size_t(cfg_.hc_flat_dim()) * cfg_.ple_conv_state_len() * sizeof(float), stream_));
    }
    if (d_idx_raw_) {
        HF_CUDA_CHECK(cudaMemsetAsync(d_idx_raw_, 0,
            size_t(cfg_.num_qsa_layers) * 4 * cfg_.idx_head_dim * sizeof(__half), stream_));
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Qwen4ExpEngine::run_hc_mix(
    const HcWeights& hc, const float* y_prev, const float* post_prev,
    float* mixed_out, float* post_out, int M)
{
    const int H = cfg_.hidden_size;
    const int F = cfg_.hc_flat_dim();
    const int R = cfg_.hc_rank;
    const int mult = cfg_.hc_mult;

    launch_hc_apply_and_rmsnorm(d_streams_, y_prev, post_prev, hc.norm, d_normed_,
                                M, H, mult, cfg_.rms_norm_eps, stream_);

    const bool can_fuse_m1 = (M == 1) &&
                             (hc.down.type == uint32_t(GgmlType::BF16)) &&
                             (hc.up.type   == uint32_t(GgmlType::BF16)) &&
                             (!hc.inject.ptr || hc.inject.type == uint32_t(GgmlType::BF16)) &&
                             ((F & 7) == 0) && ((R & 7) == 0) && (R <= 1024);
    if (can_fuse_m1) {
        launch_hc_down_inject_bf16_m1(
            hc.down.ptr, (hc.inject.ptr && post_out) ? hc.inject.ptr : nullptr,
            d_normed_, d_hc_t_, post_out, R, F, mult, stream_);
        launch_hc_up_mix_bf16_m1(
            hc.up.ptr, d_hc_t_, d_normed_, mixed_out, H, R, mult, stream_);
        return;
    }

    ggml_q::launch_ggml_linear(hc.down.type, hc.down.ptr, d_normed_, d_hc_t_,
                               M, R, F, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
    if (hc.inject.ptr && post_out) {
        ggml_q::launch_ggml_linear(hc.inject.type, hc.inject.ptr, d_normed_, post_out,
                                   M, mult, F, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
    }
    launch_hc_down_inject_act(d_hc_t_, (hc.inject.ptr ? post_out : nullptr), M, R, mult, stream_);

    ggml_q::launch_ggml_linear(hc.up.type, hc.up.ptr, d_hc_t_, d_hc_up_,
                               M, F, R, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
    launch_hc_up_mix(d_hc_up_, d_normed_, mixed_out, M, H, mult, stream_);
}

void Qwen4ExpEngine::run_ple_layer(const int64_t* /*new_tokens*/, int past_len, int M) {
    if (!ple_table_mmap_ || cfg_.ple_multipliers.size() < size_t(cfg_.ple_ngram_size) ||
        cfg_.ple_head_offsets.size() < size_t(cfg_.ple_num_heads()) ||
        cfg_.ple_head_vocab_sizes.size() < size_t(cfg_.ple_num_heads())) {
        return;
    }

    const int NGRAM = cfg_.ple_ngram_size;       // 3
    const int HPN   = cfg_.ple_heads_per_ngram;  // 8
    const int NH    = cfg_.ple_num_heads();      // 16
    const int HD    = cfg_.ple_head_dim;         // 160
    const int H     = cfg_.hidden_size;          // 2560
    const int F     = cfg_.hc_flat_dim();        // 10240
    const int64_t EOS = cfg_.ple_eos_id;

    // 1. CPU prime-multiplier XOR hash + zero-RAM NVMe mmap IQ4_NL lookup -> h_ple_emb_[M, 2560]
    //    Parallelized across CPU threads via OpenMP for M >= 16 so multi-token prefill drives parallel reads!
    struct PleCtx {
        const Qwen4ExpConfig* cfg;
        const int64_t* history;
        const uint8_t* mmap_base;
        uint32_t table_type;
        size_t row_bytes;
        float* dst_base;
        int past_len, NGRAM, HPN, HD, H;
        int64_t EOS;
    } pctx{&cfg_, history_ids_.data(), ple_table_mmap_, ple_table_type_, ple_row_bytes_,
           h_ple_emb_.data(), past_len, NGRAM, HPN, HD, H, EOS};
    auto ple_one = [](int m, void* vp) {
        const auto& c = *static_cast<const PleCtx*>(vp);
        const int p = c.past_len + m;
        int prev_eos = -1;
        const int scan_lo = std::max(0, p - (c.NGRAM - 1));
        for (int q = p - 1; q >= scan_lo; --q) {
            if (c.history[q] == c.EOS) { prev_eos = q; break; }
        }
        const int seg_start = prev_eos + 1;
        uint64_t mixed = static_cast<uint64_t>(c.history[p]) * static_cast<uint64_t>(c.cfg->ple_multipliers[0]);
        float* dst_row = c.dst_base + size_t(m) * size_t(c.H);
        for (int s = 1; s < c.NGRAM; ++s) {
            const int64_t src_tok = (p - s >= seg_start && p - s >= 0) ? c.history[p - s] : c.EOS;
            mixed ^= static_cast<uint64_t>(src_tok) * static_cast<uint64_t>(c.cfg->ple_multipliers[s]);
            const int lo = (s - 1) * c.HPN;
            for (int h = lo; h < lo + c.HPN; ++h) {
                int64_t mod = static_cast<int64_t>(mixed) % c.cfg->ple_head_vocab_sizes[h];
                if (mod < 0) mod += c.cfg->ple_head_vocab_sizes[h];
                const int64_t row_id = mod + c.cfg->ple_head_offsets[h];
                const uint8_t* src_ptr = c.mmap_base + size_t(row_id) * c.row_bytes;
                ggml_q::dequant_row_cpu(c.table_type, src_ptr, dst_row + h * c.HD, c.HD);
            }
        }
    };
    parallel_for_host(M, (M >= 16) ? 12 : 1, ple_one, &pctx);

    // 2. Upload emb [M, 2560] -> d_mixed_ (safe scratch before layer 1 hc_attn_norm!)
    HF_CUDA_CHECK(cudaMemcpyAsync(d_mixed_, h_ple_emb_.data(), size_t(M) * size_t(H) * sizeof(float),
                                  cudaMemcpyHostToDevice, stream_));

    // 3. Project key [M, 10240] -> d_buf_a_, value [M, 2560] -> d_sublayer_y_
    ggml_q::launch_ggml_linear(w_ple_key_.type, w_ple_key_.ptr, d_mixed_, d_buf_a_,
                               M, F, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
    ggml_q::launch_ggml_linear(w_ple_val_.type, w_ple_val_.ptr, d_mixed_, d_sublayer_y_,
                               M, H, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);

    // 4. Grouped RMSNorm + dot gate -> d_post_b_ [M, 4] (free since pend_y was already applied!)
    launch_ple_norm_dot_gate(d_buf_a_, d_streams_, w_ple_norm_k_, w_ple_norm_q_,
                             d_post_b_, M, H, cfg_.hc_mult, cfg_.rms_norm_eps, stream_);
    launch_ple_gate_and_conv_norm(d_post_b_, d_sublayer_y_, w_ple_norm_c_,
                                  d_buf_d_, d_normed_, M, H, cfg_.hc_mult, cfg_.rms_norm_eps, stream_);
    launch_ple_dilated_conv_add(d_normed_, d_buf_d_, w_ple_conv1d_, d_ple_conv_state_,
                                d_streams_, M, F, cfg_.ple_conv_dilation(), stream_);
}

void Qwen4ExpEngine::forward_chunk(
    const int64_t* h_tokens, int M, bool compute_logits,
    float* h_logits_out, int32_t* argmax_out)
{
    const int past_len = cur_pos_;
    if (past_len + M > max_seq_len_) {
        throw std::runtime_error("Qwen4ExpEngine: sequence length exceeds max_seq_len (" +
                                 std::to_string(past_len + M) + " > " + std::to_string(max_seq_len_) + ")");
    }
    for (int m = 0; m < M; ++m) history_ids_.push_back(h_tokens[m]);

    const int H = cfg_.hidden_size;
    const int FF = cfg_.shared_intermediate;

    const bool prof = (std::getenv("NEFON_PROFILE_QWEN4EXP") != nullptr) && (M == 1);
    double t_hc = 0, t_gdn = 0, t_qsa = 0, t_router_sh = 0, t_moe = 0, t_head = 0;
    auto now_ms = [&]() -> double {
        if (!prof) return 0.0;
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    double tp = 0.0;

    // 1. Token embeddings -> expand to 4 FP32 streams
    std::vector<int32_t> tok32(static_cast<size_t>(M));
    for (int m = 0; m < M; ++m) tok32[m] = static_cast<int32_t>(h_tokens[m]);
    HF_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, tok32.data(), size_t(M) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream_));
    ggml_q::launch_ggml_embed_lookup(w_embd_.type, w_embd_.ptr, d_tok_ids_, d_mixed_, M, H, stream_);
    launch_expand_streams_f32(d_mixed_, d_streams_, M, H, cfg_.hc_mult, stream_);

    const float* pend_y = nullptr;
    const float* pend_post = nullptr;
    float* cur_post = d_post_a_;
    float* alt_post = d_post_b_;

    // 2. 48 Transformer Layers (36 GDN + 12 QSA, each followed by 512-expert MoE + Shared Expert)
    for (int l = 0; l < cfg_.num_layers; ++l) {
        const auto& lw = layers_[l];

        // PLE runs right before layer ple_layer_idx (after layer 0's FFN apply into streams!)
        if (l == cfg_.ple_layer_idx) {
            if (pend_y != nullptr) {
                // Apply layer 0's pending FFN residual into streams first
                launch_hc_apply_and_rmsnorm(d_streams_, pend_y, pend_post, lw.hc_attn.norm, d_normed_,
                                            M, H, cfg_.hc_mult, cfg_.rms_norm_eps, stream_);
                pend_y = nullptr;
                pend_post = nullptr;
            }
            run_ple_layer(h_tokens, past_len, M);
        }

        // --- Attention / GDN Sublayer ---
        tp = now_ms();
        run_hc_mix(lw.hc_attn, pend_y, pend_post, d_mixed_, cur_post, M);
        t_hc += now_ms() - tp;
        tp = now_ms();

        if (lw.is_qsa) {
            const int qo = lw.ordinal;
            const int H_Q  = cfg_.qsa_num_q_heads;
            const int H_KV = cfg_.qsa_num_kv_heads;
            const int D    = cfg_.qsa_head_dim;

            ggml_q::launch_ggml_linear(lw.qsa_q.type, lw.qsa_q.ptr, d_mixed_, d_buf_a_,
                                       M, cfg_.qsa_q_out_dim(), H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            ggml_q::launch_ggml_linear(lw.qsa_k.type, lw.qsa_k.ptr, d_mixed_, d_kv_tmp_k_,
                                       M, cfg_.qsa_kv_out_dim(), H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            ggml_q::launch_ggml_linear(lw.qsa_v.type, lw.qsa_v.ptr, d_mixed_, d_kv_tmp_v_,
                                       M, cfg_.qsa_kv_out_dim(), H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);

            launch_qsa_q_norm_rope(d_buf_a_, lw.qsa_q_norm, d_buf_b_, d_buf_c_,
                                   past_len, M, H_Q, D, cfg_.qsa_rope_dim, cfg_.qsa_rope_theta, cfg_.rms_norm_eps, stream_);

            const size_t kv_layer_stride = size_t(max_seq_len_) * H_KV * D;
            const size_t sc_layer_stride = size_t(max_seq_len_) * H_KV * (D / 32);
            int8_t* k_lay  = d_k_cache_  + size_t(qo) * kv_layer_stride;
            int8_t* v_lay  = d_v_cache_  + size_t(qo) * kv_layer_stride;
            __half* ks_lay = d_k_scales_ + size_t(qo) * sc_layer_stride;
            __half* vs_lay = d_v_scales_ + size_t(qo) * sc_layer_stride;

            launch_qsa_kv_norm_rope_quant_store(d_kv_tmp_k_, d_kv_tmp_v_, lw.qsa_k_norm,
                                                k_lay, v_lay, ks_lay, vs_lay,
                                                past_len, M, max_seq_len_, H_KV, D,
                                                cfg_.qsa_rope_dim, cfg_.qsa_rope_theta, cfg_.rms_norm_eps, stream_);

            // Indexer K pooling (always updated so sparse transition at >2051 is seamless!)
            __half* ip_lay  = d_idx_pool_ + size_t(qo) * size_t(max_blocks_) * cfg_.idx_head_dim;
            __half* ir_lay  = d_idx_raw_  + size_t(qo) * 4 * cfg_.idx_head_dim;
            ggml_q::launch_ggml_linear(lw.idx_k_proj.type, lw.idx_k_proj.ptr, d_mixed_, d_idx_k_,
                                       M, cfg_.idx_head_dim, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            launch_qsa_idx_update_pool(d_idx_k_, lw.idx_k_norm, ir_lay, ip_lay,
                                       past_len, M, max_blocks_, cfg_.idx_head_dim,
                                       cfg_.qsa_rope_dim, cfg_.qsa_rope_theta, cfg_.rms_norm_eps, stream_);

            const bool need_sparse = (past_len + M > cfg_.qsa_sparse_threshold());
            if (need_sparse) {
                ggml_q::launch_ggml_linear(lw.idx_q_proj.type, lw.idx_q_proj.ptr, d_mixed_, d_idx_q_,
                                           M, cfg_.idx_q_heads * cfg_.idx_head_dim, H,
                                           d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
                launch_qsa_idx_q_norm_rope(d_idx_q_, lw.idx_q_norm, d_idx_q_,
                                           past_len, M, cfg_.idx_q_heads, cfg_.idx_head_dim,
                                           cfg_.qsa_rope_dim, cfg_.qsa_rope_theta, cfg_.rms_norm_eps, stream_);
                launch_qsa_idx_score_and_select(d_idx_q_, ip_lay, d_idx_scores_, d_idx_topk_, d_idx_counts_,
                                                past_len, M, max_blocks_, cfg_.idx_topk_blocks(), stream_);
            }

            // Attention + fused output gate -> d_buf_a_ [M, 6144]
            launch_qsa_attention_int8(d_buf_b_, d_buf_c_, k_lay, v_lay, ks_lay, vs_lay,
                                      need_sparse ? d_idx_topk_ : nullptr,
                                      need_sparse ? d_idx_counts_ : nullptr,
                                      d_buf_a_, past_len, M, H_Q, H_KV, D,
                                      cfg_.idx_topk_blocks(), cfg_.idx_compress, stream_);

            ggml_q::launch_ggml_linear(lw.qsa_out.type, lw.qsa_out.ptr, d_buf_a_, d_sublayer_y_,
                                       M, H, cfg_.qsa_o_in_dim(),
                                       d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
        } else {
            const int go = lw.ordinal;
            const int C = cfg_.gdn_qkv_dim();
            const int VH = cfg_.gdn_num_v_heads;
            const int KH = cfg_.gdn_num_k_heads;
            const int GD = cfg_.gdn_head_dim;

            ggml_q::launch_ggml_linear(lw.gdn_qkv.type, lw.gdn_qkv.ptr, d_mixed_, d_buf_a_,
                                       M, C, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            ggml_q::launch_ggml_linear(lw.gdn_gate.type, lw.gdn_gate.ptr, d_mixed_, d_buf_b_,
                                       M, cfg_.gdn_v_dim(), H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);

            float* conv_st = d_gdn_conv_state_ + size_t(go) * size_t(C) * size_t(cfg_.gdn_conv_state_len());
            float* ssm_st  = d_gdn_state_      + size_t(go) * size_t(VH) * size_t(GD) * size_t(GD);

            launch_gdn_conv1d_silu(d_buf_a_, lw.gdn_conv1d, conv_st, M, C, stream_);
            if (M == 1 && lw.gdn_alpha.type == uint32_t(GgmlType::BF16) &&
                lw.gdn_beta.type == uint32_t(GgmlType::BF16) && ((H & 7) == 0)) {
                launch_gdn_alpha_beta_gates_bf16_m1(
                    lw.gdn_alpha.ptr, lw.gdn_beta.ptr, d_mixed_, lw.gdn_a, lw.gdn_dt_bias,
                    d_gdn_g_, d_gdn_beta_, VH, H, stream_);
            } else {
                ggml_q::launch_ggml_linear(lw.gdn_alpha.type, lw.gdn_alpha.ptr, d_mixed_, d_gdn_alpha_,
                                           M, VH, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
                ggml_q::launch_ggml_linear(lw.gdn_beta.type, lw.gdn_beta.ptr, d_mixed_, d_gdn_beta_,
                                           M, VH, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
                launch_gdn_compute_gates(d_gdn_alpha_, d_gdn_beta_, lw.gdn_a, lw.gdn_dt_bias,
                                         d_gdn_g_, d_gdn_beta_, M, VH, stream_);
            }
            launch_gdn_recurrence(d_buf_a_, d_gdn_g_, d_gdn_beta_, ssm_st, d_buf_c_, M, KH, VH, GD, stream_);
            launch_gdn_norm_and_gate(d_buf_c_, d_buf_b_, lw.gdn_norm, M, VH, GD, cfg_.rms_norm_eps, stream_);
            ggml_q::launch_ggml_linear(lw.gdn_out.type, lw.gdn_out.ptr, d_buf_c_, d_sublayer_y_,
                                       M, H, cfg_.gdn_v_dim(),
                                       d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
        }

        if (lw.is_qsa) t_qsa += now_ms() - tp;
        else           t_gdn += now_ms() - tp;

        pend_y = d_sublayer_y_;
        pend_post = cur_post;
        std::swap(cur_post, alt_post);

        // --- MoE FFN Sublayer (Shared Expert + 3-Tier Offloaded 512-Expert Top-10 Routed MoE) ---
        tp = now_ms();
        run_hc_mix(lw.hc_ffn, pend_y, pend_post, d_mixed_, cur_post, M);
        t_hc += now_ms() - tp;
        tp = now_ms();

        // Router logits + softmax + top-10, then IMMEDIATELY start async route D2H on stream_dma_
        // so router transfer overlaps with the Shared Expert below!
        ggml_q::launch_ggml_linear(lw.router.type, lw.router.ptr, d_mixed_, d_router_logits_,
                                   M, cfg_.num_experts, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
        launch_moe_router_softmax_topk(d_router_logits_, d_topk_ids_, d_topk_weights_,
                                       M, cfg_.num_experts, cfg_.top_k, stream_);
        moe_pool_.begin_route_async(d_topk_ids_, d_topk_weights_, M, stream_);

        // Always-active Shared Expert -> initializes d_sublayer_y_ (runs on GPU while DMA fetches routing!)
        ggml_q::launch_ggml_linear(lw.shexp_gate_inp.type, lw.shexp_gate_inp.ptr, d_mixed_, d_shexp_logit_,
                                   M, 1, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
        if (M == 1) {
            ggml_q::launch_ggml_gate_up_silu_single_m1(
                lw.shexp_gate.type, lw.shexp_gate.ptr,
                lw.shexp_up.type,   lw.shexp_up.ptr,
                d_mixed_, d_shexp_gate_, H, FF, stream_);
            ggml_q::launch_ggml_shexp_down_gated_m1(
                lw.shexp_down.type, lw.shexp_down.ptr,
                d_shexp_gate_, d_shexp_logit_, d_sublayer_y_, H, FF, /*add_to_y=*/false, stream_);
        } else {
            ggml_q::launch_ggml_linear(lw.shexp_gate.type, lw.shexp_gate.ptr, d_mixed_, d_shexp_gate_,
                                       M, FF, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            ggml_q::launch_ggml_linear(lw.shexp_up.type, lw.shexp_up.ptr, d_mixed_, d_shexp_up_,
                                       M, FF, H, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            launch_silu_mul_f32(d_shexp_gate_, d_shexp_up_, d_shexp_gate_, size_t(M) * size_t(FF), stream_);
            ggml_q::launch_ggml_linear(lw.shexp_down.type, lw.shexp_down.ptr, d_shexp_gate_, d_shexp_out_,
                                       M, H, FF, d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            launch_shexp_gated_add(d_shexp_out_, d_shexp_logit_, d_sublayer_y_, M, H, /*add_to_y=*/false, stream_);
        }
        t_router_sh += now_ms() - tp;

        // Routed Top-10 Experts (Tier-0 VRAM hits + Async DMA overlapped with Shared Expert!)
        tp = now_ms();
        moe_pool_.finish_layer(l, d_mixed_, d_sublayer_y_,
                               M, /*add_to_y=*/true, d_w_bf16_, nullptr, cublas_, stream_);
        t_moe += now_ms() - tp;

        pend_y = d_sublayer_y_;
        pend_post = cur_post;
        std::swap(cur_post, alt_post);
    }

    cur_pos_ += M;

    // 3. Final output_hc mix + LM head (only on the final token!)
    if (compute_logits) {
        tp = now_ms();
        run_hc_mix(w_output_hc_, pend_y, pend_post, d_mixed_, nullptr, M);
        const float* last_h = d_mixed_ + size_t(M - 1) * size_t(H);
        ggml_q::launch_ggml_gemv_f32(w_output_.type, w_output_.ptr, last_h, d_logits_,
                                     cfg_.vocab_size, H, stream_, false, 1.0f);
        launch_argmax_f32(d_logits_, d_argmax_, cfg_.vocab_size, stream_);
        t_head += now_ms() - tp;
        if (prof && (cur_pos_ % 8 == 0)) {
            std::printf("\n[PROF pos=%d] HC=%.2fms GDN=%.2fms QSA=%.2fms Router+Sh=%.2fms MoE=%.2fms Head=%.2fms Total=%.2fms\n",
                        cur_pos_, t_hc, t_gdn, t_qsa, t_router_sh, t_moe, t_head,
                        t_hc + t_gdn + t_qsa + t_router_sh + t_moe + t_head);
        }
        if (h_logits_out) {
            HF_CUDA_CHECK(cudaMemcpyAsync(h_logits_out, d_logits_, size_t(cfg_.vocab_size) * sizeof(float),
                                          cudaMemcpyDeviceToHost, stream_));
        }
        if (argmax_out) {
            HF_CUDA_CHECK(cudaMemcpyAsync(argmax_out, d_argmax_, sizeof(int32_t),
                                          cudaMemcpyDeviceToHost, stream_));
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
}

int32_t Qwen4ExpEngine::prefill(const int64_t* h_tokens, int num_tokens, float* h_logits_out) {
    if (num_tokens <= 0) return 0;
    int32_t argmax = 0;
    for (int off = 0; off < num_tokens; off += max_chunk_) {
        const int m = std::min(max_chunk_, num_tokens - off);
        const bool is_last = (off + m == num_tokens);
        forward_chunk(h_tokens + off, m, is_last, is_last ? h_logits_out : nullptr, is_last ? &argmax : nullptr);
    }
    return argmax;
}

int32_t Qwen4ExpEngine::decode_step(int64_t token_id, float* h_logits_out) {
    int32_t argmax = 0;
    forward_chunk(&token_id, 1, true, h_logits_out, &argmax);
    return argmax;
}

} // namespace qwen4exp
} // namespace hf
