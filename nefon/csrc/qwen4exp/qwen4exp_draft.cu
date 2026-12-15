#include "qwen4exp_draft.hpp"
#include "ggml_quants.cuh"
#include "qwen4exp_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace hf {
namespace qwen4exp {

namespace {

__global__ __launch_bounds__(256)
void draft_rmsnorm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int M, int H, float eps)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const float* xr = x + size_t(m) * size_t(H);
    float* yr = out + size_t(m) * size_t(H);

    float sq = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float v = xr[d];
        sq = fmaf(v, v, sq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[8];
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        s_red[0] = rsqrtf(tot / float(H) + eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    for (int d = tid; d < H; d += 256) {
        yr[d] = xr[d] * inv * w[d];
    }
}

__global__ __launch_bounds__(256)
void draft_add_bias_kernel(float* __restrict__ x, const float* __restrict__ b, int M, int C) {
    const size_t idx = size_t(blockIdx.x) * 256 + threadIdx.x;
    const size_t tot = size_t(M) * size_t(C);
    if (idx >= tot) return;
    x[idx] += b[idx % size_t(C)];
}

__global__ __launch_bounds__(256)
void draft_residual_add_kernel(float* __restrict__ x, const float* __restrict__ y, size_t n) {
    const size_t idx = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n) x[idx] += y[idx];
}

__global__ __launch_bounds__(256)
void draft_split_qg_kernel(
    const float* __restrict__ qg_in,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    int M, int n_heads, int D)
{
    const size_t idx = size_t(blockIdx.x) * 256 + threadIdx.x;
    const size_t total = size_t(M) * size_t(n_heads) * size_t(D);
    if (idx >= total) return;
    const size_t hd_idx = idx / size_t(D);
    const size_t d = idx - hd_idx * size_t(D);
    const size_t src_base = hd_idx * size_t(2 * D);
    q_out[idx]    = qg_in[src_base + d];
    gate_out[idx] = qg_in[src_base + size_t(D) + d];
}

__global__ __launch_bounds__(256)
void draft_apply_sigmoid_gate_kernel(float* __restrict__ out, const float* __restrict__ gate, size_t n) {
    const size_t idx = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n) {
        out[idx] *= 1.0f / (1.0f + __expf(-gate[idx]));
    }
}

__global__ __launch_bounds__(256)
void draft_q_norm_rope_kernel(
    float* __restrict__ q,
    const float* __restrict__ q_norm,
    int past_len, int M, int n_heads, int D, int rope_dim, float rope_theta, float eps, bool neox)
{
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    if (m >= M || h >= n_heads) return;
    const int d = threadIdx.x;

    float* qr = q + (size_t(m) * size_t(n_heads) + size_t(h)) * size_t(D);
    float val = (d < D) ? qr[d] : 0.0f;

    __shared__ float s_buf[256];
    __shared__ float s_red[8];
    if (q_norm != nullptr) {
        float sq = val * val;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
        if ((d & 31) == 0) s_red[d >> 5] = sq;
        __syncthreads();
        if (d == 0) {
            const int nw = (D + 31) >> 5;
            float tot = 0.0f;
            for (int i = 0; i < nw; ++i) tot += s_red[i];
            s_red[0] = rsqrtf(tot / float(D) + eps);
        }
        __syncthreads();
        if (d < D) val = val * s_red[0] * q_norm[d];
    }

    if (d < D) s_buf[d] = val;
    __syncthreads();
    if (d >= D) return;

    if (d < rope_dim) {
        const float pos = float(past_len + m);
        if (neox) {
            const int half = rope_dim >> 1;
            const int pair = (d < half) ? d : (d - half);
            const float inv_freq = powf(rope_theta, -2.0f * float(pair) / float(rope_dim));
            float sn, cs;
            sincosf(pos * inv_freq, &sn, &cs);
            val = (d < half) ? (s_buf[pair] * cs - s_buf[pair + half] * sn)
                             : (s_buf[pair + half] * cs + s_buf[pair] * sn);
        } else {
            const int pair = d >> 1;
            const float inv_freq = powf(rope_theta, -2.0f * float(pair) / float(rope_dim));
            float sn, cs;
            sincosf(pos * inv_freq, &sn, &cs);
            const float x0 = s_buf[pair * 2];
            const float x1 = s_buf[pair * 2 + 1];
            val = ((d & 1) == 0) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
        }
    }
    qr[d] = val;
}

__global__ __launch_bounds__(256)
void draft_kv_norm_rope_store_kernel(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ k_norm,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    int past_len, int M, int max_seq, int n_kv, int D, int rope_dim, float rope_theta, float eps, bool neox)
{
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    if (m >= M || h >= n_kv) return;
    const int pos = past_len + m;
    if (pos >= max_seq) return;
    const int d = threadIdx.x;

    const size_t in_off = (size_t(m) * size_t(n_kv) + size_t(h)) * size_t(D) + size_t(d);
    float kv = (d < D) ? k_in[in_off] : 0.0f;
    const float vv = (d < D) ? v_in[in_off] : 0.0f;

    __shared__ float s_buf[256];
    __shared__ float s_red[8];
    if (k_norm != nullptr) {
        float sq = kv * kv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
        if ((d & 31) == 0) s_red[d >> 5] = sq;
        __syncthreads();
        if (d == 0) {
            const int nw = (D + 31) >> 5;
            float tot = 0.0f;
            for (int i = 0; i < nw; ++i) tot += s_red[i];
            s_red[0] = rsqrtf(tot / float(D) + eps);
        }
        __syncthreads();
        if (d < D) kv = kv * s_red[0] * k_norm[d];
    }

    if (d < D) s_buf[d] = kv;
    __syncthreads();
    if (d >= D) return;

    if (d < rope_dim) {
        const float fpos = float(pos);
        if (neox) {
            const int half = rope_dim >> 1;
            const int pair = (d < half) ? d : (d - half);
            const float inv_freq = powf(rope_theta, -2.0f * float(pair) / float(rope_dim));
            float sn, cs;
            sincosf(fpos * inv_freq, &sn, &cs);
            kv = (d < half) ? (s_buf[pair] * cs - s_buf[pair + half] * sn)
                            : (s_buf[pair + half] * cs + s_buf[pair] * sn);
        } else {
            const int pair = d >> 1;
            const float inv_freq = powf(rope_theta, -2.0f * float(pair) / float(rope_dim));
            float sn, cs;
            sincosf(fpos * inv_freq, &sn, &cs);
            const float x0 = s_buf[pair * 2];
            const float x1 = s_buf[pair * 2 + 1];
            kv = ((d & 1) == 0) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
        }
    }

    const size_t dst_off = (size_t(pos) * size_t(n_kv) + size_t(h)) * size_t(D) + size_t(d);
    k_cache[dst_off] = __float2half(kv);
    v_cache[dst_off] = __float2half(vv);
}

__global__ __launch_bounds__(256)
void draft_gqa_attention_fp16_kernel(
    const float* __restrict__ q_in,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ out,
    int past_len, int M, int n_heads, int n_kv, int D)
{
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    if (m >= M || h >= n_heads) return;
    const int d = threadIdx.x;

    const int gqa = (n_heads >= n_kv && n_kv > 0) ? (n_heads / n_kv) : 1;
    const int kv_h = h / gqa;
    const int seq_len = past_len + m + 1;
    const float scale = rsqrtf(float(D));
    const float qv = (d < D) ? q_in[(size_t(m) * size_t(n_heads) + size_t(h)) * size_t(D) + size_t(d)] : 0.0f;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc   = 0.0f;
    __shared__ float s_red[8];
    const int nw = (D + 31) >> 5;

    for (int t = 0; t < seq_len; ++t) {
        const size_t kv_off = (size_t(t) * size_t(n_kv) + size_t(kv_h)) * size_t(D) + size_t(d);
        const float kv = (d < D) ? __half2float(k_cache[kv_off]) : 0.0f;
        float dot = qv * kv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        if ((d & 31) == 0) s_red[d >> 5] = dot;
        __syncthreads();
        if (d == 0) {
            float tot = 0.0f;
            for (int i = 0; i < nw; ++i) tot += s_red[i];
            s_red[0] = tot * scale;
        }
        __syncthreads();
        const float sc = s_red[0];
        const float new_max = fmaxf(m_max, sc);
        const float alpha = __expf(m_max - new_max);
        const float p     = __expf(sc - new_max);
        const float vv    = (d < D) ? __half2float(v_cache[kv_off]) : 0.0f;
        acc   = fmaf(acc, alpha, p * vv);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = new_max;
    }

    if (d < D) {
        out[(size_t(m) * size_t(n_heads) + size_t(h)) * size_t(D) + size_t(d)] =
            (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    }
}

} // namespace

Qwen4ExpDraftModel::~Qwen4ExpDraftModel() {
    release();
}

void Qwen4ExpDraftModel::release() {
    if (cublas_) { (void)cublasDestroy(cublas_); cublas_ = nullptr; }
    if (stream_) { (void)cudaStreamDestroy(stream_); stream_ = nullptr; }
    arena_.release();
    gguf_.close();
    layers_.clear();
    history_ids_.clear();
    d_gdn_state_ = d_gdn_conv_state_ = d_gdn_state_ring_ = d_gdn_conv_ring_ = nullptr;
    d_q_gate_ = d_gdn_qkv_ = d_gdn_z_ = d_gdn_alpha_ = d_gdn_beta_ = d_gdn_g_ = d_gdn_out_ = nullptr;
    gdn_state_elems_ = gdn_conv_elems_ = 0;
    for (int i = 0; i < GDN_REWIND_RING; ++i) gdn_ring_pos_[i] = -1;
    cur_pos_ = 0;
    initialized_ = false;
}

void Qwen4ExpDraftModel::save_gdn_checkpoint(int pos) {
    if (gdn_state_elems_ == 0 || !d_gdn_state_ring_) return;
    const int slot = pos & (GDN_REWIND_RING - 1);
    gdn_ring_pos_[slot] = pos;
    HF_CUDA_CHECK(cudaMemcpyAsync(d_gdn_state_ring_ + size_t(slot) * gdn_state_elems_, d_gdn_state_,
                                  gdn_state_elems_ * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_gdn_conv_ring_ + size_t(slot) * gdn_conv_elems_, d_gdn_conv_state_,
                                  gdn_conv_elems_ * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
}

Qwen4ExpDraftModel::QuantWeight Qwen4ExpDraftModel::upload_tensor(const std::string& name, int rows, int cols) {
    const auto& ti = gguf_.get_tensor(name);
    const void* src = gguf_.raw_ptr(name);
    const size_t expected = ggml_q::row_bytes(ti.type, cols) * size_t(rows);
    const size_t nbytes = (ti.nbytes > 0) ? ti.nbytes : expected;
    void* dst = arena_.alloc(nbytes, name.c_str(), 256);
    HF_CUDA_CHECK(cudaMemcpy(dst, src, nbytes, cudaMemcpyHostToDevice));
    return {dst, ti.type, rows, cols};
}

float* Qwen4ExpDraftModel::upload_f32_optional(const std::string& name) {
    if (!gguf_.has_tensor(name)) return nullptr;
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

void Qwen4ExpDraftModel::init(const std::string& gguf_path, int max_seq_len, int device_id) {
    release();
    HF_CUDA_CHECK(cudaSetDevice(device_id));
    HF_CUDA_CHECK(cudaStreamCreate(&stream_));
    if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("Qwen4ExpDraftModel: cublasCreate failed");
    }
    cublasSetStream(cublas_, stream_);

    gguf_.open(gguf_path);
    cfg_ = DraftModelConfig{};
    cfg_.arch = gguf_.get_string("general.architecture", "qwen2");
    cfg_.name = gguf_.get_string("general.name", gguf_path);
    const std::string& a = cfg_.arch;

    cfg_.num_layers     = int(gguf_.get_int(a + ".block_count", 0));
    cfg_.hidden_size    = int(gguf_.get_int(a + ".embedding_length", 0));
    cfg_.intermediate   = int(gguf_.get_int(a + ".feed_forward_length", 0));
    cfg_.num_heads      = int(gguf_.get_int(a + ".attention.head_count", 0));
    cfg_.num_kv_heads   = int(gguf_.get_int(a + ".attention.head_count_kv", cfg_.num_heads));
    cfg_.head_dim       = int(gguf_.get_int(a + ".attention.key_length",
                                            (cfg_.num_heads > 0) ? (cfg_.hidden_size / cfg_.num_heads) : 0));
    cfg_.context_length = int(gguf_.get_int(a + ".context_length", 32768));
    cfg_.rope_dim       = int(gguf_.get_int(a + ".rope.dimension_count", cfg_.head_dim));
    cfg_.rope_theta     = float(gguf_.get_float(a + ".rope.freq_base", 1000000.0));
    cfg_.rms_norm_eps   = float(gguf_.get_float(a + ".attention.layer_norm_rms_epsilon", 1e-6));
    cfg_.rope_neox      = (a != "llama");

    const auto& emb_ti = gguf_.get_tensor("token_embd.weight");
    cfg_.vocab_size = (emb_ti.dims.size() >= 2) ? int(emb_ti.dims[1]) : 0;

    // Detect Qwen3.5 / Qwen3Next hybrid GDN + Attention layers
    cfg_.num_gdn_layers = 0;
    cfg_.num_attn_layers = 0;
    for (int l = 0; l < cfg_.num_layers; ++l) {
        if (gguf_.has_tensor("blk." + std::to_string(l) + ".ssm_a")) ++cfg_.num_gdn_layers;
        else ++cfg_.num_attn_layers;
    }
    if (cfg_.num_gdn_layers > 0) {
        cfg_.gdn_num_k_heads = int(gguf_.get_int(a + ".ssm.group_count", 16));
        cfg_.gdn_num_v_heads = int(gguf_.get_int(a + ".ssm.time_step_rank", 16));
        cfg_.gdn_head_dim    = int(gguf_.get_int(a + ".ssm.state_size", 128));
        cfg_.gdn_conv_k      = int(gguf_.get_int(a + ".ssm.conv_kernel", 4));
    }

    if (cfg_.num_layers <= 0 || cfg_.hidden_size <= 0 || cfg_.intermediate <= 0 ||
        cfg_.num_heads <= 0 || cfg_.num_kv_heads <= 0 || cfg_.head_dim <= 0 ||
        cfg_.head_dim > 256 || cfg_.vocab_size <= 0) {
        throw std::runtime_error("Qwen4ExpDraftModel: unsupported or incomplete GGUF metadata for arch=" + a);
    }

    max_seq_len_ = std::min(max_seq_len > 0 ? max_seq_len : 32768, cfg_.context_length);
    max_seq_len_ = (max_seq_len_ + 31) & ~31;
    max_chunk_   = std::min(512, max_seq_len_);

    size_t weight_bytes = 0;
    for (const auto& kv : gguf_.tensors()) {
        weight_bytes += std::max<size_t>(kv.second.nbytes, 4096) + 512;
    }
    const size_t kv_bytes = 2ULL * size_t(std::max(1, cfg_.num_attn_layers)) * size_t(max_seq_len_) *
                            size_t(cfg_.num_kv_heads) * size_t(cfg_.head_dim) * sizeof(__half);
    gdn_state_elems_ = size_t(cfg_.num_gdn_layers) * size_t(cfg_.gdn_num_v_heads) * size_t(cfg_.gdn_head_dim) * size_t(cfg_.gdn_head_dim);
    gdn_conv_elems_  = size_t(cfg_.num_gdn_layers) * size_t(cfg_.gdn_qkv_dim()) * size_t(std::max(1, cfg_.gdn_conv_k - 1));
    const size_t gdn_state_bytes = size_t(1 + GDN_REWIND_RING) * (gdn_state_elems_ + gdn_conv_elems_) * sizeof(float);

    const int q_dim = cfg_.num_heads * cfg_.head_dim;
    const int kv_dim = cfg_.num_kv_heads * cfg_.head_dim;
    const int max_act = std::max({cfg_.hidden_size, 2 * q_dim, cfg_.intermediate, cfg_.gdn_qkv_dim(), cfg_.gdn_v_dim()});
    w_bf16_elems_ = 8ULL << 20;
    const size_t gdn_scratch = (cfg_.num_gdn_layers > 0)
        ? size_t(max_chunk_) * size_t(cfg_.gdn_qkv_dim() + 2 * cfg_.gdn_v_dim() + 3 * cfg_.gdn_num_v_heads) * sizeof(float)
        : 0;
    const size_t scratch_bytes =
        size_t(max_chunk_) * size_t(3 * cfg_.hidden_size + 4 * q_dim + 2 * kv_dim + 2 * cfg_.intermediate) * sizeof(float) +
        gdn_scratch + size_t(cfg_.vocab_size) * sizeof(float) +
        (2ULL * size_t(max_chunk_) * size_t(max_act) + w_bf16_elems_) * sizeof(__nv_bfloat16) +
        (16ULL << 20);
    const size_t arena_bytes = ((weight_bytes + kv_bytes + gdn_state_bytes + scratch_bytes) + ((4ULL << 20) - 1)) & ~((4ULL << 20) - 1);

    arena_.init(device_id, arena_bytes);

    w_embd_ = upload_tensor("token_embd.weight", cfg_.vocab_size, cfg_.hidden_size);
    if (gguf_.has_tensor("output.weight")) {
        w_output_ = upload_tensor("output.weight", cfg_.vocab_size, cfg_.hidden_size);
    } else {
        w_output_ = w_embd_;
    }
    w_out_norm_ = upload_f32_optional("output_norm.weight");
    if (!w_out_norm_) {
        throw std::runtime_error("Qwen4ExpDraftModel: missing output_norm.weight");
    }

    layers_.resize(size_t(cfg_.num_layers));
    int gdn_ord = 0, attn_ord = 0;
    bool any_q_gate = false;
    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto& lw = layers_[l];
        const std::string p = "blk." + std::to_string(l) + ".";
        lw.attn_norm = upload_f32_optional(p + "attn_norm.weight");
        lw.ffn_norm  = upload_f32_optional(p + "ffn_norm.weight");
        if (!lw.ffn_norm) lw.ffn_norm = upload_f32_optional(p + "post_attention_norm.weight");

        if (gguf_.has_tensor(p + "ssm_a")) {
            lw.is_gdn = true;
            lw.ordinal = gdn_ord++;
            lw.gdn_qkv     = upload_tensor(p + "attn_qkv.weight", cfg_.gdn_qkv_dim(), cfg_.hidden_size);
            lw.gdn_gate    = upload_tensor(p + "attn_gate.weight", cfg_.gdn_v_dim(), cfg_.hidden_size);
            lw.gdn_alpha   = upload_tensor(p + "ssm_alpha.weight", cfg_.gdn_num_v_heads, cfg_.hidden_size);
            lw.gdn_beta    = upload_tensor(p + "ssm_beta.weight", cfg_.gdn_num_v_heads, cfg_.hidden_size);
            lw.gdn_out     = upload_tensor(p + "ssm_out.weight", cfg_.hidden_size, cfg_.gdn_v_dim());
            lw.gdn_conv1d  = upload_f32_optional(p + "ssm_conv1d.weight");
            lw.gdn_a       = upload_f32_optional(p + "ssm_a");
            lw.gdn_dt_bias = upload_f32_optional(p + "ssm_dt.bias");
            lw.gdn_norm    = upload_f32_optional(p + "ssm_norm.weight");
        } else {
            lw.is_gdn = false;
            lw.ordinal = attn_ord++;
            const auto& qi = gguf_.get_tensor(p + "attn_q.weight");
            const int q_rows = (qi.dims.size() >= 2) ? int(qi.dims[1]) : q_dim;
            lw.q_has_gate = (q_rows == 2 * q_dim);
            if (lw.q_has_gate) any_q_gate = true;
            lw.wq = upload_tensor(p + "attn_q.weight", q_rows, cfg_.hidden_size);
            lw.wk = upload_tensor(p + "attn_k.weight", kv_dim, cfg_.hidden_size);
            lw.wv = upload_tensor(p + "attn_v.weight", kv_dim, cfg_.hidden_size);
            lw.wo = upload_tensor(p + "attn_output.weight", cfg_.hidden_size, q_dim);
            lw.bq = upload_f32_optional(p + "attn_q.bias");
            lw.bk = upload_f32_optional(p + "attn_k.bias");
            lw.bv = upload_f32_optional(p + "attn_v.bias");
            lw.q_norm = upload_f32_optional(p + "attn_q_norm.weight");
            lw.k_norm = upload_f32_optional(p + "attn_k_norm.weight");
        }
        lw.w_gate = upload_tensor(p + "ffn_gate.weight", cfg_.intermediate, cfg_.hidden_size);
        lw.w_up   = upload_tensor(p + "ffn_up.weight", cfg_.intermediate, cfg_.hidden_size);
        lw.w_down = upload_tensor(p + "ffn_down.weight", cfg_.hidden_size, cfg_.intermediate);
    }

    const size_t kv_elems = size_t(std::max(1, cfg_.num_attn_layers)) * size_t(max_seq_len_) *
                            size_t(cfg_.num_kv_heads) * size_t(cfg_.head_dim);
    d_k_cache_ = arena_.alloc_typed<__half>(kv_elems, "draft_k_cache");
    d_v_cache_ = arena_.alloc_typed<__half>(kv_elems, "draft_v_cache");

    if (cfg_.num_gdn_layers > 0) {
        d_gdn_state_      = arena_.alloc_typed<float>(gdn_state_elems_, "draft_gdn_state");
        d_gdn_conv_state_ = arena_.alloc_typed<float>(gdn_conv_elems_, "draft_gdn_conv");
        d_gdn_state_ring_ = arena_.alloc_typed<float>(size_t(GDN_REWIND_RING) * gdn_state_elems_, "draft_gdn_ring");
        d_gdn_conv_ring_  = arena_.alloc_typed<float>(size_t(GDN_REWIND_RING) * gdn_conv_elems_, "draft_gdn_conv_ring");
        d_gdn_qkv_        = arena_.alloc_typed<float>(size_t(max_chunk_) * cfg_.gdn_qkv_dim(), "draft_gdn_qkv");
        d_gdn_z_          = arena_.alloc_typed<float>(size_t(max_chunk_) * cfg_.gdn_v_dim(), "draft_gdn_z");
        d_gdn_alpha_      = arena_.alloc_typed<float>(size_t(max_chunk_) * cfg_.gdn_num_v_heads, "draft_gdn_alpha");
        d_gdn_beta_       = arena_.alloc_typed<float>(size_t(max_chunk_) * cfg_.gdn_num_v_heads, "draft_gdn_beta");
        d_gdn_g_          = arena_.alloc_typed<float>(size_t(max_chunk_) * cfg_.gdn_num_v_heads, "draft_gdn_g");
        d_gdn_out_        = arena_.alloc_typed<float>(size_t(max_chunk_) * cfg_.gdn_v_dim(), "draft_gdn_out");
    }

    d_tok_ids_  = arena_.alloc_typed<int32_t>(max_chunk_, "draft_tok_ids");
    d_x_        = arena_.alloc_typed<float>(size_t(max_chunk_) * cfg_.hidden_size, "draft_x");
    d_norm_     = arena_.alloc_typed<float>(size_t(max_chunk_) * cfg_.hidden_size, "draft_norm");
    d_q_        = arena_.alloc_typed<float>(size_t(max_chunk_) * (any_q_gate ? 2 * q_dim : q_dim), "draft_q");
    if (any_q_gate) {
        d_q_gate_ = arena_.alloc_typed<float>(size_t(max_chunk_) * q_dim, "draft_q_gate");
    }
    d_k_        = arena_.alloc_typed<float>(size_t(max_chunk_) * kv_dim, "draft_k");
    d_v_        = arena_.alloc_typed<float>(size_t(max_chunk_) * kv_dim, "draft_v");
    d_attn_out_ = arena_.alloc_typed<float>(size_t(max_chunk_) * q_dim, "draft_attn_out");
    d_proj_     = arena_.alloc_typed<float>(size_t(max_chunk_) * cfg_.hidden_size, "draft_proj");
    d_gate_     = arena_.alloc_typed<float>(size_t(max_chunk_) * cfg_.intermediate, "draft_gate");
    d_up_       = arena_.alloc_typed<float>(size_t(max_chunk_) * cfg_.intermediate, "draft_up");
    d_logits_   = arena_.alloc_typed<float>(cfg_.vocab_size, "draft_logits");
    d_argmax_   = arena_.alloc_typed<int32_t>(1, "draft_argmax");

    d_x_bf16_ = arena_.alloc_typed<__nv_bfloat16>(size_t(max_chunk_) * max_act, "draft_x_bf16");
    d_w_bf16_ = arena_.alloc_typed<__nv_bfloat16>(w_bf16_elems_, "draft_w_bf16");
    d_y_bf16_ = arena_.alloc_typed<__nv_bfloat16>(size_t(max_chunk_) * max_act, "draft_y_bf16");

    std::printf("[Qwen4ExpDraft] Loaded %s (arch=%s, L=%d [%d GDN + %d Attn], H=%d, FF=%d, Q=%d/KV=%d, D=%d, V=%d, max_seq=%d, VRAM=%.1f MiB)\n",
                cfg_.name.c_str(), cfg_.arch.c_str(), cfg_.num_layers, cfg_.num_gdn_layers, cfg_.num_attn_layers,
                cfg_.hidden_size, cfg_.intermediate, cfg_.num_heads, cfg_.num_kv_heads, cfg_.head_dim,
                cfg_.vocab_size, max_seq_len_, double(arena_.used()) / (1024.0 * 1024.0));

    reset();
    initialized_ = true;
}

void Qwen4ExpDraftModel::reset() {
    cur_pos_ = 0;
    history_ids_.clear();
    for (int i = 0; i < GDN_REWIND_RING; ++i) gdn_ring_pos_[i] = -1;
    if (d_gdn_state_) {
        HF_CUDA_CHECK(cudaMemsetAsync(d_gdn_state_, 0, gdn_state_elems_ * sizeof(float), stream_));
    }
    if (d_gdn_conv_state_) {
        HF_CUDA_CHECK(cudaMemsetAsync(d_gdn_conv_state_, 0, gdn_conv_elems_ * sizeof(float), stream_));
    }
    if (d_gdn_state_) save_gdn_checkpoint(0);
}

void Qwen4ExpDraftModel::rewind_to(int new_pos) {
    new_pos = std::clamp(new_pos, 0, cur_pos_);
    if (new_pos == cur_pos_) return;
    if (cfg_.num_gdn_layers > 0 && d_gdn_state_ring_) {
        const int slot = new_pos & (GDN_REWIND_RING - 1);
        if (gdn_ring_pos_[slot] == new_pos) {
            HF_CUDA_CHECK(cudaMemcpyAsync(d_gdn_state_, d_gdn_state_ring_ + size_t(slot) * gdn_state_elems_,
                                          gdn_state_elems_ * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
            HF_CUDA_CHECK(cudaMemcpyAsync(d_gdn_conv_state_, d_gdn_conv_ring_ + size_t(slot) * gdn_conv_elems_,
                                          gdn_conv_elems_ * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
            cur_pos_ = new_pos;
            if (history_ids_.size() > size_t(new_pos)) history_ids_.resize(size_t(new_pos));
            return;
        }
        // Outside ring window: reset GDN cleanly so sync_history replays from 0
        reset();
        return;
    }
    cur_pos_ = new_pos;
    if (history_ids_.size() > size_t(new_pos)) {
        history_ids_.resize(size_t(new_pos));
    }
}

int32_t Qwen4ExpDraftModel::forward_chunk(const int64_t* h_tokens, int M, bool compute_logits) {
    const int past_len = cur_pos_;
    if (past_len + M > max_seq_len_) {
        throw std::runtime_error("Qwen4ExpDraftModel: sequence exceeds max_seq_len");
    }
    std::vector<int32_t> tok32(static_cast<size_t>(M));
    for (int m = 0; m < M; ++m) {
        int64_t t = h_tokens[m];
        history_ids_.push_back(t);
        if (t < 0 || t >= cfg_.vocab_size) t = 0;
        tok32[m] = static_cast<int32_t>(t);
    }

    const int H = cfg_.hidden_size;
    const int FF = cfg_.intermediate;
    const int HQ = cfg_.num_heads;
    const int HKV = cfg_.num_kv_heads;
    const int D = cfg_.head_dim;
    const int q_dim = HQ * D;
    const int kv_dim = HKV * D;
    const size_t kv_layer_stride = size_t(max_seq_len_) * size_t(HKV) * size_t(D);

    HF_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, tok32.data(), size_t(M) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream_));
    ggml_q::launch_ggml_embed_lookup(w_embd_.type, w_embd_.ptr, d_tok_ids_, d_x_, M, H, stream_);

    for (int l = 0; l < cfg_.num_layers; ++l) {
        const auto& lw = layers_[l];
        draft_rmsnorm_kernel<<<M, 256, 0, stream_>>>(d_x_, lw.attn_norm, d_norm_, M, H, cfg_.rms_norm_eps);

        if (lw.is_gdn) {
            const int go = lw.ordinal;
            const int C  = cfg_.gdn_qkv_dim();
            const int VH = cfg_.gdn_num_v_heads;
            const int KH = cfg_.gdn_num_k_heads;
            const int GD = cfg_.gdn_head_dim;
            const int VD = cfg_.gdn_v_dim();
            float* conv_st = d_gdn_conv_state_ + size_t(go) * size_t(C) * size_t(std::max(1, cfg_.gdn_conv_k - 1));
            float* ssm_st  = d_gdn_state_      + size_t(go) * size_t(VH) * size_t(GD) * size_t(GD);

            ggml_q::launch_ggml_linear(lw.gdn_qkv.type, lw.gdn_qkv.ptr, d_norm_, d_gdn_qkv_, M, C, H,
                                       d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            ggml_q::launch_ggml_linear(lw.gdn_gate.type, lw.gdn_gate.ptr, d_norm_, d_gdn_z_, M, VD, H,
                                       d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            launch_gdn_conv1d_silu(d_gdn_qkv_, lw.gdn_conv1d, conv_st, M, C, stream_);
            ggml_q::launch_ggml_linear(lw.gdn_alpha.type, lw.gdn_alpha.ptr, d_norm_, d_gdn_alpha_, M, VH, H,
                                       d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            ggml_q::launch_ggml_linear(lw.gdn_beta.type, lw.gdn_beta.ptr, d_norm_, d_gdn_beta_, M, VH, H,
                                       d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            launch_gdn_compute_gates(d_gdn_alpha_, d_gdn_beta_, lw.gdn_a, lw.gdn_dt_bias,
                                     d_gdn_g_, d_gdn_beta_, M, VH, stream_);
            launch_gdn_recurrence(d_gdn_qkv_, d_gdn_g_, d_gdn_beta_, ssm_st, d_gdn_out_, M, KH, VH, GD, stream_);
            launch_gdn_norm_and_gate(d_gdn_out_, d_gdn_z_, lw.gdn_norm, M, VH, GD, cfg_.rms_norm_eps, stream_);
            ggml_q::launch_ggml_linear(lw.gdn_out.type, lw.gdn_out.ptr, d_gdn_out_, d_proj_, M, H, VD,
                                       d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
        } else {
            const int q_rows = lw.q_has_gate ? (2 * q_dim) : q_dim;
            ggml_q::launch_ggml_linear(lw.wq.type, lw.wq.ptr, d_norm_, d_q_, M, q_rows, H,
                                       d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            if (lw.q_has_gate) {
                const size_t qn = size_t(M) * size_t(q_dim);
                draft_split_qg_kernel<<<int((qn + 255) / 256), 256, 0, stream_>>>(d_q_, d_attn_out_, d_q_gate_, M, HQ, D);
                HF_CUDA_CHECK(cudaMemcpyAsync(d_q_, d_attn_out_, qn * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
            }
            ggml_q::launch_ggml_linear(lw.wk.type, lw.wk.ptr, d_norm_, d_k_, M, kv_dim, H,
                                       d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            ggml_q::launch_ggml_linear(lw.wv.type, lw.wv.ptr, d_norm_, d_v_, M, kv_dim, H,
                                       d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);

            if (lw.bq) draft_add_bias_kernel<<<int((size_t(M) * q_dim + 255) / 256), 256, 0, stream_>>>(d_q_, lw.bq, M, q_dim);
            if (lw.bk) draft_add_bias_kernel<<<int((size_t(M) * kv_dim + 255) / 256), 256, 0, stream_>>>(d_k_, lw.bk, M, kv_dim);
            if (lw.bv) draft_add_bias_kernel<<<int((size_t(M) * kv_dim + 255) / 256), 256, 0, stream_>>>(d_v_, lw.bv, M, kv_dim);

            const int t_d = std::max(32, ((D + 31) / 32) * 32);
            __half* k_lay = d_k_cache_ + size_t(lw.ordinal) * kv_layer_stride;
            __half* v_lay = d_v_cache_ + size_t(lw.ordinal) * kv_layer_stride;

            draft_q_norm_rope_kernel<<<dim3(M, HQ), t_d, 0, stream_>>>(
                d_q_, lw.q_norm, past_len, M, HQ, D, cfg_.rope_dim, cfg_.rope_theta, cfg_.rms_norm_eps, cfg_.rope_neox);
            draft_kv_norm_rope_store_kernel<<<dim3(M, HKV), t_d, 0, stream_>>>(
                d_k_, d_v_, lw.k_norm, k_lay, v_lay, past_len, M, max_seq_len_, HKV, D,
                cfg_.rope_dim, cfg_.rope_theta, cfg_.rms_norm_eps, cfg_.rope_neox);
            draft_gqa_attention_fp16_kernel<<<dim3(M, HQ), t_d, 0, stream_>>>(
                d_q_, k_lay, v_lay, d_attn_out_, past_len, M, HQ, HKV, D);
            if (lw.q_has_gate) {
                const size_t qn = size_t(M) * size_t(q_dim);
                draft_apply_sigmoid_gate_kernel<<<int((qn + 255) / 256), 256, 0, stream_>>>(d_attn_out_, d_q_gate_, qn);
            }
            ggml_q::launch_ggml_linear(lw.wo.type, lw.wo.ptr, d_attn_out_, d_proj_, M, H, q_dim,
                                       d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
        }
        draft_residual_add_kernel<<<int((size_t(M) * H + 255) / 256), 256, 0, stream_>>>(d_x_, d_proj_, size_t(M) * H);

        // MLP
        draft_rmsnorm_kernel<<<M, 256, 0, stream_>>>(d_x_, lw.ffn_norm, d_norm_, M, H, cfg_.rms_norm_eps);
        if (M == 1) {
            ggml_q::launch_ggml_gate_up_silu_single_m1(
                lw.w_gate.type, lw.w_gate.ptr, lw.w_up.type, lw.w_up.ptr,
                d_norm_, d_gate_, H, FF, stream_);
        } else {
            ggml_q::launch_ggml_linear(lw.w_gate.type, lw.w_gate.ptr, d_norm_, d_gate_, M, FF, H,
                                       d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            ggml_q::launch_ggml_linear(lw.w_up.type, lw.w_up.ptr, d_norm_, d_up_, M, FF, H,
                                       d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            launch_silu_mul_f32(d_gate_, d_up_, d_gate_, size_t(M) * FF, stream_);
        }
        ggml_q::launch_ggml_linear(lw.w_down.type, lw.w_down.ptr, d_gate_, d_proj_, M, H, FF,
                                   d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
        draft_residual_add_kernel<<<int((size_t(M) * H + 255) / 256), 256, 0, stream_>>>(d_x_, d_proj_, size_t(M) * H);
    }

    cur_pos_ += M;
    save_gdn_checkpoint(cur_pos_);
    int32_t out_tok = 0;
    if (compute_logits) {
        const float* last_x = d_x_ + size_t(M - 1) * size_t(H);
        draft_rmsnorm_kernel<<<1, 256, 0, stream_>>>(last_x, w_out_norm_, d_norm_, 1, H, cfg_.rms_norm_eps);
        ggml_q::launch_ggml_linear(w_output_.type, w_output_.ptr, d_norm_, d_logits_, 1, cfg_.vocab_size, H,
                                   d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
        launch_argmax_f32(d_logits_, d_argmax_, cfg_.vocab_size, stream_);
        HF_CUDA_CHECK(cudaMemcpyAsync(&out_tok, d_argmax_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    return out_tok;
}

int32_t Qwen4ExpDraftModel::prefill(const int64_t* h_tokens, int num_tokens) {
    if (!initialized_ || num_tokens <= 0) return 0;
    int32_t last = 0;
    int off = 0;
    while (off < num_tokens) {
        const int m = std::min(max_chunk_, num_tokens - off);
        const bool is_last = (off + m == num_tokens);
        last = forward_chunk(h_tokens + off, m, is_last);
        off += m;
    }
    return last;
}

int32_t Qwen4ExpDraftModel::decode_step(int64_t token_id) {
    if (!initialized_) return 0;
    return forward_chunk(&token_id, 1, /*compute_logits=*/true);
}

void Qwen4ExpDraftModel::sync_history(const std::vector<int64_t>& target_history) {
    if (!initialized_) return;
    size_t cp = 0;
    const size_t lim = std::min(history_ids_.size(), target_history.size());
    while (cp < lim && history_ids_[cp] == target_history[cp]) ++cp;
    rewind_to(int(cp));
    if (cp < target_history.size()) {
        const int rem = int(target_history.size() - cp);
        if (cur_pos_ + rem <= max_seq_len_) {
            int off = 0;
            while (off < rem) {
                const int m = std::min(max_chunk_, rem - off);
                (void)forward_chunk(target_history.data() + cp + off, m, /*compute_logits=*/false);
                off += m;
            }
        }
    }
}

int Qwen4ExpDraftModel::draft_k_tokens(int64_t pending_token, int k, int64_t* out_draft) {
    if (!initialized_ || k <= 0 || !out_draft) return 0;
    if (cur_pos_ + k >= max_seq_len_) return 0;
    int64_t cur = pending_token;
    int n = 0;
    for (int i = 0; i < k; ++i) {
        if (cur < 0 || cur >= cfg_.vocab_size) break;
        const int32_t pred = decode_step(cur);
        out_draft[n++] = int64_t(pred);
        cur = int64_t(pred);
    }
    return n;
}

} // namespace qwen4exp
} // namespace hf
