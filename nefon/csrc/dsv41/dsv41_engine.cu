#include "dsv41_engine.hpp"
#include "kernel_contract.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace hf {
namespace dsv41 {

namespace {

#ifndef HF_CUBLAS_CHECK
#define HF_CUBLAS_CHECK(call)                                                     \
    do {                                                                          \
        cublasStatus_t _st = (call);                                              \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                       \
            throw std::runtime_error("cuBLAS error code " + std::to_string(int(_st))); \
        }                                                                         \
    } while (0)
#endif

__global__ void k_transpose_slices_f16(
    const half* __restrict__ in,  // [G, T, K]
    half* __restrict__ out,       // [T, G, K]
    int G, int T, int K
) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    const int g = blockIdx.z;
    if (t >= T || g >= G || k >= K) return;
    out[(static_cast<size_t>(t) * G + g) * K + k] = in[(static_cast<size_t>(g) * T + t) * K + k];
}

__global__ void k_hc_collapse(
    const float* __restrict__ h,   // [T, hc, H]
    const float* __restrict__ pre, // [T, hc]
    float* __restrict__ out,       // [T, H]
    int T, int H, int hc
) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= H) return;
    const float* pt = pre + static_cast<size_t>(t) * hc;
    const float* ht = h + static_cast<size_t>(t) * hc * H + d;
    float acc = 0.0f;
    for (int s = 0; s < hc; ++s) acc += pt[s] * ht[static_cast<size_t>(s) * H];
    out[static_cast<size_t>(t) * H + d] = acc;
}

} // namespace

// ============================================================================
// Dsv41KvState
// ============================================================================

constexpr int Dsv41KvState::kKvSrcLayers[Dsv41KvState::kNumKvSrc];

void Dsv41KvState::init(const Dsv41Weights& w, int max_seq) {
    release(w);
    const auto& cfg = w.config();
    max_seq_len = max_seq;
    pos = 0;
    dspark_pos = 0;

    const int nl = cfg.num_hidden_layers;
    layer_ring_kv.resize(nl, nullptr);
    layer_gpu_idx.resize(nl, 0);
    bak_layer_rings.resize(nl, nullptr);

    const size_t ring_bytes = static_cast<size_t>(cfg.sliding_window) * cfg.head_dim * sizeof(float);
    for (int li = 0; li < nl; ++li) {
        const int gi = w.layer_to_gpu_idx(li);
        layer_gpu_idx[li] = gi;
        HF_CUDA_CHECK(cudaSetDevice(w.gpus()[gi]));
        HF_CUDA_CHECK(cudaMalloc(&layer_ring_kv[li], ring_bytes));
        HF_CUDA_CHECK(cudaMemset(layer_ring_kv[li], 0, ring_bytes));
        HF_CUDA_CHECK(cudaMalloc(&bak_layer_rings[li],
                                 static_cast<size_t>(kMaxSpecBackup) * cfg.head_dim * sizeof(float)));
    }

    for (int s = 0; s < kNumKvSrc; ++s) {
        const int lid = kKvSrcLayers[s];
        auto& cb = comp[s];
        cb.ratio = cfg.ratio_for_layer(lid);
        cb.owner_gpu = (lid < nl) ? w.layer_to_gpu_idx(lid) : 0;
        cb.clen = 0;
        cb.mirror_clen = 0;
        cb.cap = (max_seq + cb.ratio - 1) / cb.ratio + 8;
        HF_CUDA_CHECK(cudaSetDevice(w.gpus()[cb.owner_gpu]));
        HF_CUDA_CHECK(cudaMalloc(&cb.ckv, static_cast<size_t>(cb.cap) * cfg.head_dim * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&cb.ik,  static_cast<size_t>(cb.cap) * cfg.index_head_dim * sizeof(float)));
        cb.has_half = false;
        if (cb.ratio > 1) {
            HF_CUDA_CHECK(cudaMalloc(&cb.half_kvc, static_cast<size_t>(cfg.head_dim) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&cb.half_sc,  static_cast<size_t>(cfg.head_dim) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&cb.spec_kvc, static_cast<size_t>(kMaxSpecBackup) * cfg.head_dim * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&cb.spec_sc,  static_cast<size_t>(kMaxSpecBackup) * cfg.head_dim * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&bak_half_kvc[s], static_cast<size_t>(cfg.head_dim) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&bak_half_sc[s],  static_cast<size_t>(cfg.head_dim) * sizeof(float)));
        }
        int next_lid = (s + 1 < kNumKvSrc) ? kKvSrcLayers[s + 1] : nl;
        int mg = -1;
        for (int l = lid + 1; l < next_lid && l < nl; ++l) {
            if (w.layer_to_gpu_idx(l) != cb.owner_gpu) {
                mg = w.layer_to_gpu_idx(l);
                break;
            }
        }
        cb.mirror_gpu = mg;
        if (mg >= 0) {
            HF_CUDA_CHECK(cudaSetDevice(w.gpus()[mg]));
            HF_CUDA_CHECK(cudaMalloc(&cb.mirror_ckv, static_cast<size_t>(cb.cap) * cfg.head_dim * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&cb.mirror_ik,  static_cast<size_t>(cb.cap) * cfg.index_head_dim * sizeof(float)));
        }
    }

    dspark_gpu = w.num_gpus() - 1;
    HF_CUDA_CHECK(cudaSetDevice(w.gpus()[dspark_gpu]));
    for (int b = 0; b < 3; ++b) {
        HF_CUDA_CHECK(cudaMalloc(&dspark_ring_kv[b], ring_bytes));
        HF_CUDA_CHECK(cudaMemset(dspark_ring_kv[b], 0, ring_bytes));
    }
}

void Dsv41KvState::reset(const std::vector<cudaStream_t>& /*streams*/) {
    pos = 0;
    dspark_pos = 0;
    for (int s = 0; s < kNumKvSrc; ++s) {
        comp[s].clen = 0;
        comp[s].mirror_clen = 0;
        comp[s].has_half = false;
    }
    bak_ring_slots.clear();
}

void Dsv41KvState::release(const Dsv41Weights& w) {
    const int ng = w.num_gpus();
    for (size_t i = 0; i < layer_ring_kv.size(); ++i) {
        if (layer_ring_kv[i] || bak_layer_rings[i]) {
            if (i < layer_gpu_idx.size() && layer_gpu_idx[i] < ng) {
                cudaSetDevice(w.gpus()[layer_gpu_idx[i]]);
            }
            if (layer_ring_kv[i])  cudaFree(layer_ring_kv[i]);
            if (bak_layer_rings[i]) cudaFree(bak_layer_rings[i]);
        }
    }
    layer_ring_kv.clear();
    bak_layer_rings.clear();
    layer_gpu_idx.clear();

    for (int s = 0; s < kNumKvSrc; ++s) {
        auto& cb = comp[s];
        if (cb.owner_gpu < ng) {
            cudaSetDevice(w.gpus()[cb.owner_gpu]);
            if (cb.ckv) cudaFree(cb.ckv);
            if (cb.ik)  cudaFree(cb.ik);
            if (cb.half_kvc) cudaFree(cb.half_kvc);
            if (cb.half_sc)  cudaFree(cb.half_sc);
            if (cb.spec_kvc) cudaFree(cb.spec_kvc);
            if (cb.spec_sc)  cudaFree(cb.spec_sc);
            if (bak_half_kvc[s]) cudaFree(bak_half_kvc[s]);
            if (bak_half_sc[s])  cudaFree(bak_half_sc[s]);
        }
        if (cb.mirror_gpu >= 0 && cb.mirror_gpu < ng) {
            cudaSetDevice(w.gpus()[cb.mirror_gpu]);
            if (cb.mirror_ckv) cudaFree(cb.mirror_ckv);
            if (cb.mirror_ik)  cudaFree(cb.mirror_ik);
        }
        cb = {};
        bak_half_kvc[s] = nullptr;
        bak_half_sc[s] = nullptr;
    }

    if (dspark_gpu < ng) {
        cudaSetDevice(w.gpus()[dspark_gpu]);
        for (int b = 0; b < 3; ++b) {
            if (dspark_ring_kv[b]) { cudaFree(dspark_ring_kv[b]); dspark_ring_kv[b] = nullptr; }
        }
    }
    bak_ring_slots.clear();
    max_seq_len = 0;
    pos = 0;
    dspark_pos = 0;
}

void Dsv41KvState::save_spec_checkpoint(
    int n_tokens, const std::vector<cudaStream_t>& streams, const std::vector<int>& gpus
) {
    if (n_tokens <= 0 || n_tokens > kMaxSpecBackup) {
        throw std::runtime_error("Dsv41KvState::save_spec_checkpoint: invalid n_tokens");
    }
    bak_pos = pos;
    bak_ring_slots.resize(n_tokens);
    for (int i = 0; i < n_tokens; ++i) {
        bak_ring_slots[i] = (pos + i) & 127;
    }
    for (int s = 0; s < kNumKvSrc; ++s) {
        bak_clen[s] = comp[s].clen;
        bak_has_half[s] = comp[s].has_half;
        if (comp[s].ratio > 1 && comp[s].has_half) {
            const int gi = comp[s].owner_gpu;
            HF_CUDA_CHECK(cudaSetDevice(gpus[gi]));
            HF_CUDA_CHECK(cudaMemcpyAsync(bak_half_kvc[s], comp[s].half_kvc, 512 * sizeof(float),
                                          cudaMemcpyDeviceToDevice, streams[gi]));
            HF_CUDA_CHECK(cudaMemcpyAsync(bak_half_sc[s], comp[s].half_sc, 512 * sizeof(float),
                                          cudaMemcpyDeviceToDevice, streams[gi]));
        }
    }
    for (size_t li = 0; li < layer_ring_kv.size(); ++li) {
        const int gi = layer_gpu_idx[li];
        HF_CUDA_CHECK(cudaSetDevice(gpus[gi]));
        for (int i = 0; i < n_tokens; ++i) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                bak_layer_rings[li] + static_cast<size_t>(i) * 512,
                layer_ring_kv[li] + static_cast<size_t>(bak_ring_slots[i]) * 512,
                512 * sizeof(float), cudaMemcpyDeviceToDevice, streams[gi]));
        }
    }
}

void Dsv41KvState::rollback_spec_checkpoint(
    int keep_pos, const std::vector<cudaStream_t>& streams, const std::vector<int>& gpus
) {
    const int n_tot = static_cast<int>(bak_ring_slots.size());
    const int n_keep = keep_pos - bak_pos;
    if (n_keep < 0 || n_keep > n_tot) {
        throw std::runtime_error("Dsv41KvState::rollback_spec_checkpoint: invalid keep_pos");
    }
    if (n_keep == n_tot) return;

    for (size_t li = 0; li < layer_ring_kv.size(); ++li) {
        const int gi = layer_gpu_idx[li];
        HF_CUDA_CHECK(cudaSetDevice(gpus[gi]));
        for (int i = n_keep; i < n_tot; ++i) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                layer_ring_kv[li] + static_cast<size_t>(bak_ring_slots[i]) * 512,
                bak_layer_rings[li] + static_cast<size_t>(i) * 512,
                512 * sizeof(float), cudaMemcpyDeviceToDevice, streams[gi]));
        }
    }

    for (int s = 0; s < kNumKvSrc; ++s) {
        auto& cb = comp[s];
        cb.clen = keep_pos / cb.ratio;
        cb.mirror_clen = std::min(cb.mirror_clen, cb.clen);
        if (cb.ratio == 2) {
            cb.has_half = ((keep_pos & 1) != 0);
            if (cb.has_half) {
                const int gi = cb.owner_gpu;
                HF_CUDA_CHECK(cudaSetDevice(gpus[gi]));
                if (keep_pos == bak_pos) {
                    HF_CUDA_CHECK(cudaMemcpyAsync(cb.half_kvc, bak_half_kvc[s], 512 * sizeof(float),
                                                  cudaMemcpyDeviceToDevice, streams[gi]));
                    HF_CUDA_CHECK(cudaMemcpyAsync(cb.half_sc, bak_half_sc[s], 512 * sizeof(float),
                                                  cudaMemcpyDeviceToDevice, streams[gi]));
                } else {
                    const int idx_even = (keep_pos - 1) - bak_pos;
                    HF_CUDA_CHECK(cudaMemcpyAsync(cb.half_kvc, cb.spec_kvc + static_cast<size_t>(idx_even) * 512,
                                                  512 * sizeof(float), cudaMemcpyDeviceToDevice, streams[gi]));
                    HF_CUDA_CHECK(cudaMemcpyAsync(cb.half_sc, cb.spec_sc + static_cast<size_t>(idx_even) * 512,
                                                  512 * sizeof(float), cudaMemcpyDeviceToDevice, streams[gi]));
                }
            }
        }
    }
    pos = keep_pos;
}

// ============================================================================
// Dsv41Engine
// ============================================================================

Dsv41Engine::~Dsv41Engine() {
    release();
}

void Dsv41Engine::release() {
    if (!initialized_) return;
    const auto& gpus = weights_.gpus();
    const int ng = weights_.num_gpus();
    if (ng > 0) {
        HF_CUDA_CHECK(cudaSetDevice(gpus[0]));
        if (d_tok_gpu0_) { cudaFree(d_tok_gpu0_); d_tok_gpu0_ = nullptr; }

        HF_CUDA_CHECK(cudaSetDevice(gpus[ng - 1]));
        if (d_embed_noise_last_) { cudaFree(d_embed_noise_last_); d_embed_noise_last_ = nullptr; }
        if (d_embed_row_last_)   { cudaFree(d_embed_row_last_);   d_embed_row_last_ = nullptr; }
        if (d_taps_last_)        { cudaFree(d_taps_last_);        d_taps_last_ = nullptr; }
        if (d_dspark_main_x_)    { cudaFree(d_dspark_main_x_);    d_dspark_main_x_ = nullptr; }
        if (d_dspark_kv_tmp_)    { cudaFree(d_dspark_kv_tmp_);    d_dspark_kv_tmp_ = nullptr; }
        if (d_dspark_h_)         { cudaFree(d_dspark_h_);         d_dspark_h_ = nullptr; }
        if (d_dspark_pre_)       { cudaFree(d_dspark_pre_);       d_dspark_pre_ = nullptr; }
        if (d_dspark_allkv_)     { cudaFree(d_dspark_allkv_);     d_dspark_allkv_ = nullptr; }
        if (d_dspark_logits_)    { cudaFree(d_dspark_logits_);    d_dspark_logits_ = nullptr; }
        if (d_dspark_m_logits_)  { cudaFree(d_dspark_m_logits_);  d_dspark_m_logits_ = nullptr; }
        if (d_dspark_m1_f16_)    { cudaFree(d_dspark_m1_f16_);    d_dspark_m1_f16_ = nullptr; }
        if (d_dspark_conf_)      { cudaFree(d_dspark_conf_);      d_dspark_conf_ = nullptr; }
        if (d_dspark_tok_)       { cudaFree(d_dspark_tok_);       d_dspark_tok_ = nullptr; }
        if (h_dspark_tok_pin_)   { cudaFreeHost(h_dspark_tok_pin_);   h_dspark_tok_pin_ = nullptr; }
        if (h_dspark_conf_pin_)  { cudaFreeHost(h_dspark_conf_pin_);  h_dspark_conf_pin_ = nullptr; }
        if (d_head_logits_last_) { cudaFree(d_head_logits_last_); d_head_logits_last_ = nullptr; }
    }

    for (size_t gi = 0; gi < gb_.size(); ++gi) {
        auto& b = gb_[gi];
        HF_CUDA_CHECK(cudaSetDevice(b.device_id));
        if (b.h)            cudaFree(b.h);
        if (b.pre)          cudaFree(b.pre);
        if (b.a_pre)        cudaFree(b.a_pre);
        if (b.a_post)       cudaFree(b.a_post);
        if (b.a_comb)       cudaFree(b.a_comb);
        if (b.f_pre)        cudaFree(b.f_pre);
        if (b.f_post)       cudaFree(b.f_post);
        if (b.f_comb)       cudaFree(b.f_comb);
        if (b.x_f32)        cudaFree(b.x_f32);
        if (b.x_f16)        cudaFree(b.x_f16);
        if (b.y_f32)        cudaFree(b.y_f32);
        if (b.qr)           cudaFree(b.qr);
        if (b.qr_f16)       cudaFree(b.qr_f16);
        if (b.kv)           cudaFree(b.kv);
        if (b.wo_cat)       cudaFree(b.wo_cat);
        if (b.wo_parts)     cudaFree(b.wo_parts);
        if (b.q)            cudaFree(b.q);
        if (b.o_attn)       cudaFree(b.o_attn);
        if (b.o_f16)        cudaFree(b.o_f16);
        if (b.kv_win_stage) cudaFree(b.kv_win_stage);
        if (b.idx_work)     cudaFree(b.idx_work);
        if (b.cand_mask)    cudaFree(b.cand_mask);
        if (b.topk_idx)     cudaFree(b.topk_idx);
        if (b.moe_idx)      cudaFree(b.moe_idx);
        if (b.moe_w)        cudaFree(b.moe_w);
        if (b.moe_sc)       cudaFree(b.moe_sc);
        if (b.rope_win)     cudaFree(b.rope_win);
        if (b.rope_comp)    cudaFree(b.rope_comp);
        if (b.eg_codes)     cudaFree(b.eg_codes);
        if (b.eg_scales)    cudaFree(b.eg_scales);
        if (b.eg_e16)       cudaFree(b.eg_e16);
        if (b.eg_kv)        cudaFree(b.eg_kv);
        if (b.comp_scr)     cudaFree(b.comp_scr);
        if (b.comp_scr16)   cudaFree(b.comp_scr16);
    }
    gb_.clear();

    if (h_bounce_) { cudaFreeHost(h_bounce_); h_bounce_ = nullptr; h_bounce_bytes_ = 0; }
    token_history_.clear();
    kv_.release(weights_);
    for (auto& w : ws_) w.release();
    ws_.clear();
    weights_.release();
    initialized_ = false;
}

void Dsv41Engine::init(const std::string& model_dir, const Dsv41EngineOptions& opts) {
    release();
    opts_ = opts;

    Dsv41LoadOptions lopt;
    lopt.gpus = opts.gpus;
    lopt.vram_reserve_bytes = opts.vram_reserve_bytes;
    lopt.pin_cold_experts = true;
    if (const char* er = std::getenv("NEFON_DSV41_NO_ROUTED"); er && er[0] == '1') lopt.load_routed_experts = false; else lopt.load_routed_experts = true;
    lopt.load_mtp = opts.enable_dspark;
    lopt.load_engram = true;
    lopt.verbose = opts.verbose;

    weights_.load(model_dir, lopt);
    const auto& cfg = weights_.config();
    tokenizer_.load(model_dir, cfg);

    const auto& gpus = weights_.gpus();
    const int ng = weights_.num_gpus();
    const int T_act = std::max(64, opts.prefill_chunk);
    const int T_attn = std::min(T_act, std::max(64, opts.attn_tile_t));
    const int H = cfg.hidden_size;
    const int hc = cfg.hc_mult;
    const int max_seq = opts.max_seq_len;

    for (int i = 0; i < ng; ++i) {
        HF_CUDA_CHECK(cudaSetDevice(gpus[i]));
        for (int j = 0; j < ng; ++j) {
            if (i == j) continue;
            int can = 0;
            cudaDeviceCanAccessPeer(&can, gpus[i], gpus[j]);
            if (can) {
                cudaError_t pe = cudaDeviceEnablePeerAccess(gpus[j], 0);
                if (pe != cudaSuccess) cudaGetLastError();
            }
        }
    }

    ws_.resize(ng);
    for (int gi = 0; gi < ng; ++gi) {
        ws_[gi].init_engine(gpus[gi], T_act, opts.moe_slice_t);
    }

    kv_.init(weights_, max_seq);

    gb_.resize(ng);
    const int cand_stride = (max_seq + cfg.candidate_block_size - 1) & ~(cfg.candidate_block_size - 1);
    const size_t idx_q_elems = static_cast<size_t>(T_attn) * cfg.index_n_heads * cfg.index_head_dim;
    const size_t idx_w_elems = static_cast<size_t>(T_attn) * cfg.index_n_heads;
    const size_t idx_qr_elems = (static_cast<size_t>(T_attn) * cfg.q_lora_rank + 1) / 2 + 16;
    const size_t idx_scores_elems = static_cast<size_t>(16) * (static_cast<size_t>(max_seq) + max_seq / cfg.candidate_block_size + 16);
    const size_t idx_work_elems = idx_q_elems + idx_w_elems + idx_qr_elems + idx_scores_elems;

    for (int gi = 0; gi < ng; ++gi) {
        auto& b = gb_[gi];
        b.device_id = gpus[gi];
        HF_CUDA_CHECK(cudaSetDevice(b.device_id));
        auto s = ws_[gi].compute_stream;

        HF_CUDA_CHECK(cudaMalloc(&b.h,       static_cast<size_t>(T_act) * hc * H * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.pre,     static_cast<size_t>(T_act) * hc * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.a_pre,   static_cast<size_t>(T_act) * hc * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.a_post,  static_cast<size_t>(T_act) * hc * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.a_comb,  static_cast<size_t>(T_act) * hc * hc * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.f_pre,   static_cast<size_t>(T_act) * hc * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.f_post,  static_cast<size_t>(T_act) * hc * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.f_comb,  static_cast<size_t>(T_act) * hc * hc * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.x_f32,   static_cast<size_t>(T_act) * H * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.x_f16,   static_cast<size_t>(T_act) * H * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&b.y_f32,   static_cast<size_t>(T_act) * H * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.qr,      static_cast<size_t>(T_act) * cfg.q_lora_rank * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.qr_f16,  static_cast<size_t>(T_act) * cfg.q_lora_rank * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&b.kv,      static_cast<size_t>(T_act) * cfg.head_dim * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.wo_cat,  static_cast<size_t>(T_attn) * cfg.o_groups * cfg.o_lora_rank * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&b.wo_parts, static_cast<size_t>(cfg.o_groups) * T_attn * cfg.o_lora_rank * sizeof(half)));

        HF_CUDA_CHECK(cudaMalloc(&b.q,       static_cast<size_t>(T_attn) * cfg.num_attention_heads * cfg.head_dim * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.o_attn,  static_cast<size_t>(T_attn) * cfg.num_attention_heads * cfg.head_dim * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.o_f16,   static_cast<size_t>(T_attn) * cfg.o_groups * 4096 * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&b.kv_win_stage, static_cast<size_t>(cfg.sliding_window + T_attn) * cfg.head_dim * sizeof(float)));

        b.idx_work_elems = idx_work_elems;
        HF_CUDA_CHECK(cudaMalloc(&b.idx_work, idx_work_elems * sizeof(float)));
        b.cand_stride = cand_stride;
        bool needs_cand = false;
        for (int li = cfg.candidate_source_layer_id; li < cfg.num_hidden_layers; ++li) {
            if (weights_.layer_to_gpu_idx(li) == gi) { needs_cand = true; break; }
        }
        if (needs_cand) {
            HF_CUDA_CHECK(cudaMalloc(&b.cand_mask, static_cast<size_t>(T_act) * cand_stride));
        }
        HF_CUDA_CHECK(cudaMalloc(&b.topk_idx, static_cast<size_t>(T_act) * cfg.index_topk * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&b.moe_idx,  static_cast<size_t>(T_act) * cfg.num_experts_per_tok * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&b.moe_w,    static_cast<size_t>(T_act) * cfg.num_experts_per_tok * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.moe_sc,   static_cast<size_t>(T_act) * cfg.n_routed_experts * sizeof(half)));

        HF_CUDA_CHECK(cudaMalloc(&b.rope_win,  static_cast<size_t>(max_seq) * (cfg.qk_rope_head_dim / 2) * sizeof(float2)));
        HF_CUDA_CHECK(cudaMalloc(&b.rope_comp, static_cast<size_t>(max_seq) * (cfg.qk_rope_head_dim / 2) * sizeof(float2)));
        launch_dsv41_init_rope_table(b.rope_win,  max_seq, cfg.qk_rope_head_dim, 0, cfg.rope_theta,
                                     cfg.rope_factor, cfg.rope_beta_fast, cfg.rope_beta_slow, s);
        launch_dsv41_init_rope_table(b.rope_comp, max_seq, cfg.qk_rope_head_dim, cfg.original_max_position_embeddings,
                                     cfg.compress_rope_theta, cfg.rope_factor, cfg.rope_beta_fast, cfg.rope_beta_slow, s);

        bool has_eg = false;
        for (int lid : cfg.engram_layer_ids) {
            if (lid < cfg.num_hidden_layers && weights_.layer_to_gpu_idx(lid) == gi) has_eg = true;
        }
        if (has_eg) {
            HF_CUDA_CHECK(cudaMalloc(&b.eg_codes,  static_cast<size_t>(T_attn) * 24 * 256));
            HF_CUDA_CHECK(cudaMalloc(&b.eg_scales, static_cast<size_t>(T_attn) * 24 * 8));
            HF_CUDA_CHECK(cudaMalloc(&b.eg_e16,    static_cast<size_t>(T_attn) * 6144 * sizeof(half)));
            HF_CUDA_CHECK(cudaMalloc(&b.eg_kv,     static_cast<size_t>(T_attn) * 25600 * sizeof(float)));
        }

        HF_CUDA_CHECK(cudaMalloc(&b.comp_scr,   static_cast<size_t>(T_act + 2) * 2 * cfg.head_dim * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.comp_scr16, static_cast<size_t>(T_act + 2) * 2 * cfg.head_dim * sizeof(half)));
        HF_CUDA_CHECK(cudaStreamSynchronize(s));
    }

    HF_CUDA_CHECK(cudaSetDevice(gpus[0]));
    HF_CUDA_CHECK(cudaMalloc(&d_tok_gpu0_, static_cast<size_t>(T_act) * sizeof(int32_t)));

    const int last_gi = ng - 1;
    HF_CUDA_CHECK(cudaSetDevice(gpus[last_gi]));
    head_logits_cap_ = 8;
    tap_cap_ = std::min(128, T_act);
    HF_CUDA_CHECK(cudaMalloc(&d_head_logits_last_, static_cast<size_t>(head_logits_cap_) * cfg.vocab_size * sizeof(float)));
    if (opts.enable_dspark && weights_.num_mtp_layers() == 3) {
        HF_CUDA_CHECK(cudaMalloc(&d_embed_noise_last_, static_cast<size_t>(H) * sizeof(__nv_bfloat16)));
        HF_CUDA_CHECK(cudaMalloc(&d_embed_row_last_,   static_cast<size_t>(H) * sizeof(__nv_bfloat16)));
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_embed_noise_last_,
            weights_.embed_weight() + static_cast<size_t>(cfg.dspark_noise_token_id) * H,
            static_cast<size_t>(H) * sizeof(__nv_bfloat16), cudaMemcpyDefault, ws_[last_gi].compute_stream));
        HF_CUDA_CHECK(cudaMalloc(&d_taps_last_,     static_cast<size_t>(tap_cap_) * 3 * H * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_dspark_main_x_, static_cast<size_t>(tap_cap_) * H * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_dspark_kv_tmp_, static_cast<size_t>(tap_cap_) * cfg.head_dim * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_dspark_h_,      static_cast<size_t>(cfg.dspark_block_size) * hc * H * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_dspark_pre_,    static_cast<size_t>(cfg.dspark_block_size) * hc * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_dspark_allkv_,  static_cast<size_t>(cfg.sliding_window + cfg.dspark_block_size) * cfg.head_dim * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_dspark_logits_, static_cast<size_t>(cfg.dspark_block_size) * cfg.vocab_size * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_dspark_m_logits_, static_cast<size_t>(cfg.vocab_size) * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_dspark_m1_f16_, static_cast<size_t>(cfg.dspark_markov_rank) * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&d_dspark_conf_,   sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_dspark_tok_,    sizeof(int32_t)));
        HF_CUDA_CHECK(cudaHostAlloc(&h_dspark_tok_pin_,  sizeof(int32_t), cudaHostAllocDefault));
        HF_CUDA_CHECK(cudaHostAlloc(&h_dspark_conf_pin_, sizeof(float),   cudaHostAllocDefault));
        HF_CUDA_CHECK(cudaStreamSynchronize(ws_[last_gi].compute_stream));
    }

    h_bounce_bytes_ = static_cast<size_t>(T_act) * hc * H * sizeof(float) + (64ULL << 20);
    HF_CUDA_CHECK(cudaHostAlloc(&h_bounce_, h_bounce_bytes_, cudaHostAllocDefault));

    const size_t exp_slot_bytes = weights_.layer(0).expert_layout.total_bytes;
    int total_lru_slots = 0;
    for (int gi = 0; gi < ng; ++gi) {
        HF_CUDA_CHECK(cudaSetDevice(gpus[gi]));
        size_t free_b = 0, tot_b = 0;
        HF_CUDA_CHECK(cudaMemGetInfo(&free_b, &tot_b));
        const size_t lru_budget = (free_b > opts.lru_safety_margin_bytes) ? (free_b - opts.lru_safety_margin_bytes) : 0;
        ws_[gi].init_lru(lru_budget, exp_slot_bytes);
        total_lru_slots += ws_[gi].lru.capacity;
        if (opts.verbose) {
            std::printf("[Dsv41Engine] GPU %d: free_after_init=%.1f MiB -> Dynamic LRU=%d slots (%.1f MiB)\n",
                        gpus[gi], free_b / (1024.0 * 1024.0), ws_[gi].lru.capacity,
                        (ws_[gi].lru.capacity * exp_slot_bytes) / (1024.0 * 1024.0));
        }
    }
    if (opts.verbose) {
        std::printf("[Dsv41Engine] Initialized across %d GPU(s): static_experts=%zu, host_cold=%zu, dynamic_lru=%d slots\n",
                    ng, weights_.vram_expert_count(), weights_.host_expert_count(), total_lru_slots);
    }

    token_history_.reserve(max_seq);
    last_topk_cnt_per_gpu_.assign(ng, 0);
    last_have_cand_ = false;
    initialized_ = true;
}

void Dsv41Engine::reset() {
    if (!initialized_) return;
    std::vector<cudaStream_t> streams(ws_.size());
    for (size_t i = 0; i < ws_.size(); ++i) streams[i] = ws_[i].compute_stream;
    kv_.reset(streams);
    token_history_.clear();
    std::fill(last_topk_cnt_per_gpu_.begin(), last_topk_cnt_per_gpu_.end(), 0);
    last_have_cand_ = false;
}

void Dsv41Engine::handoff_gpu(
    int src_gi, int dst_gi, int T,
    const std::vector<int>& src_clen, int cur_topk_cnt, bool copy_cand
) {
    const auto& cfg = weights_.config();
    const auto& gpus = weights_.gpus();
    auto& sb = gb_[src_gi];
    auto& db = gb_[dst_gi];
    auto s_src = ws_[src_gi].compute_stream;
    auto s_dst = ws_[dst_gi].compute_stream;

    HF_CUDA_CHECK(cudaSetDevice(gpus[src_gi]));
    HF_CUDA_CHECK(cudaStreamSynchronize(s_src));
    HF_CUDA_CHECK(cudaSetDevice(gpus[dst_gi]));

    const size_t h_bytes = static_cast<size_t>(T) * cfg.hc_mult * cfg.hidden_size * sizeof(float);
    const size_t p_bytes = static_cast<size_t>(T) * cfg.hc_mult * sizeof(float);

    int can_p2p = 0;
    cudaDeviceCanAccessPeer(&can_p2p, gpus[dst_gi], gpus[src_gi]);
    if (can_p2p) {
        HF_CUDA_CHECK(cudaMemcpyPeerAsync(db.h,   gpus[dst_gi], sb.h,   gpus[src_gi], h_bytes, s_dst));
        HF_CUDA_CHECK(cudaMemcpyPeerAsync(db.pre, gpus[dst_gi], sb.pre, gpus[src_gi], p_bytes, s_dst));
    } else {
        uint8_t* hb = static_cast<uint8_t*>(h_bounce_);
        HF_CUDA_CHECK(cudaMemcpyAsync(hb,           sb.h,   h_bytes, cudaMemcpyDeviceToHost, s_dst));
        HF_CUDA_CHECK(cudaMemcpyAsync(hb + h_bytes, sb.pre, p_bytes, cudaMemcpyDeviceToHost, s_dst));
        HF_CUDA_CHECK(cudaStreamSynchronize(s_dst));
        HF_CUDA_CHECK(cudaMemcpyAsync(db.h,   hb,           h_bytes, cudaMemcpyHostToDevice, s_dst));
        HF_CUDA_CHECK(cudaMemcpyAsync(db.pre, hb + h_bytes, p_bytes, cudaMemcpyHostToDevice, s_dst));
    }

    for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
        auto& cb = kv_.comp[ks];
        if (cb.mirror_gpu == dst_gi && cb.clen > cb.mirror_clen) {
            const int d_rows = cb.clen - cb.mirror_clen;
            const size_t off_ckv = static_cast<size_t>(cb.mirror_clen) * cfg.head_dim;
            const size_t off_ik  = static_cast<size_t>(cb.mirror_clen) * cfg.index_head_dim;
            const size_t c_bytes = static_cast<size_t>(d_rows) * cfg.head_dim * sizeof(float);
            const size_t i_bytes = static_cast<size_t>(d_rows) * cfg.index_head_dim * sizeof(float);
            if (can_p2p) {
                HF_CUDA_CHECK(cudaMemcpyPeerAsync(cb.mirror_ckv + off_ckv, gpus[dst_gi], cb.ckv + off_ckv, gpus[src_gi], c_bytes, s_dst));
                HF_CUDA_CHECK(cudaMemcpyPeerAsync(cb.mirror_ik  + off_ik,  gpus[dst_gi], cb.ik  + off_ik,  gpus[src_gi], i_bytes, s_dst));
            } else {
                uint8_t* hb = static_cast<uint8_t*>(h_bounce_);
                HF_CUDA_CHECK(cudaMemcpyAsync(hb,           cb.ckv + off_ckv, c_bytes, cudaMemcpyDeviceToHost, s_dst));
                HF_CUDA_CHECK(cudaMemcpyAsync(hb + c_bytes, cb.ik  + off_ik,  i_bytes, cudaMemcpyDeviceToHost, s_dst));
                HF_CUDA_CHECK(cudaStreamSynchronize(s_dst));
                HF_CUDA_CHECK(cudaMemcpyAsync(cb.mirror_ckv + off_ckv, hb,           c_bytes, cudaMemcpyHostToDevice, s_dst));
                HF_CUDA_CHECK(cudaMemcpyAsync(cb.mirror_ik  + off_ik,  hb + c_bytes, i_bytes, cudaMemcpyHostToDevice, s_dst));
            }
            cb.mirror_clen = cb.clen;
        }
    }

    if (cur_topk_cnt > 0) {
        const size_t tk_bytes = static_cast<size_t>(T) * cur_topk_cnt * sizeof(int32_t);
        if (can_p2p) {
            HF_CUDA_CHECK(cudaMemcpyPeerAsync(db.topk_idx, gpus[dst_gi], sb.topk_idx, gpus[src_gi], tk_bytes, s_dst));
        } else {
            HF_CUDA_CHECK(cudaMemcpyAsync(h_bounce_, sb.topk_idx, tk_bytes, cudaMemcpyDeviceToHost, s_dst));
            HF_CUDA_CHECK(cudaStreamSynchronize(s_dst));
            HF_CUDA_CHECK(cudaMemcpyAsync(db.topk_idx, h_bounce_, tk_bytes, cudaMemcpyHostToDevice, s_dst));
        }
    }
    if (copy_cand && sb.cand_mask && db.cand_mask) {
        const int cand_w = (src_clen.back() > 0) ? ((src_clen.back() + cfg.candidate_block_size - 1) & ~(cfg.candidate_block_size - 1)) : 0;
        if (cand_w > 0) {
            const size_t src_pitch = static_cast<size_t>(sb.cand_stride);
            const size_t dst_pitch = static_cast<size_t>(db.cand_stride);
            if (can_p2p) {
                HF_CUDA_CHECK(cudaMemcpy2DAsync(db.cand_mask, dst_pitch, sb.cand_mask, src_pitch,
                                                static_cast<size_t>(cand_w), T, cudaMemcpyDefault, s_dst));
            } else {
                const size_t tot = static_cast<size_t>(T) * cand_w;
                if (tot <= h_bounce_bytes_) {
                    HF_CUDA_CHECK(cudaMemcpy2DAsync(h_bounce_, static_cast<size_t>(cand_w), sb.cand_mask, src_pitch,
                                                    static_cast<size_t>(cand_w), T, cudaMemcpyDeviceToHost, s_dst));
                    HF_CUDA_CHECK(cudaStreamSynchronize(s_dst));
                    HF_CUDA_CHECK(cudaMemcpy2DAsync(db.cand_mask, dst_pitch, h_bounce_, static_cast<size_t>(cand_w),
                                                    static_cast<size_t>(cand_w), T, cudaMemcpyHostToDevice, s_dst));
                }
            }
        }
    }
}

void Dsv41Engine::run_layer_range(
    int l_begin, int l_end_excl, const int32_t* /*h_tokens*/, int T, int pos0,
    bool capture_dspark_taps, std::vector<int>& out_src_clen
) {
    const auto& cfg = weights_.config();
    const int H = cfg.hidden_size;
    const int hc = cfg.hc_mult;
    const int T_attn = std::min(T, opts_.attn_tile_t);
    const int ng = weights_.num_gpus();

    std::shared_ptr<Dsv41EngramBatch> eg_batch[2];
    const bool need_eg0 = (l_begin <= 1 && 1 < l_end_excl);
    const bool need_eg1 = (l_begin <= 14 && 14 < l_end_excl);
    if ((need_eg0 || need_eg1) && static_cast<int>(token_history_.size()) >= pos0 + T) {
        eg_row_ids_host_.resize(static_cast<size_t>(T) * 2 * 24);
        tokenizer_.compute_engram_rows(token_history_.data(), pos0 + T, pos0, T, eg_row_ids_host_.data());
        for (int ei = 0; ei < 2; ++ei) {
            if ((ei == 0 && !need_eg0) || (ei == 1 && !need_eg1)) continue;
            eg_flat_ids_[ei].resize(static_cast<size_t>(T) * 24);
            for (int t = 0; t < T; ++t) {
                std::memcpy(&eg_flat_ids_[ei][static_cast<size_t>(t) * 24],
                            &eg_row_ids_host_[(static_cast<size_t>(t) * 2 + ei) * 24],
                            24 * sizeof(int64_t));
            }
            eg_codes_host_[ei].resize(static_cast<size_t>(T) * 24 * 256);
            eg_scales_host_[ei].resize(static_cast<size_t>(T) * 24 * 8);
            eg_batch[ei] = weights_.engram_reader().submit_rows(
                ei, eg_flat_ids_[ei].data(), T * 24,
                eg_codes_host_[ei].data(), eg_scales_host_[ei].data());
        }
    }

    int active_kv_src = -1;
    int cur_topk_cnt = 0;
    bool have_cand = false;
    out_src_clen.assign(Dsv41KvState::kNumKvSrc, 0);
    for (int s = 0; s < Dsv41KvState::kNumKvSrc; ++s) out_src_clen[s] = kv_.comp[s].clen;

    const bool do_prof = (std::getenv("NEFON_DSV41_TIMING") != nullptr && T <= 8);
    double t_eg_ms = 0, t_attn_ms = 0, t_moe_ms = 0, t_hoff_ms = 0;
    int prev_gi = (l_begin > 0) ? weights_.layer_to_gpu_idx(l_begin - 1) : 0;

    for (int li = l_begin; li < l_end_excl; ++li) {
        const auto& lw = weights_.layer(li);
        const int gi = lw.gpu_idx;
        const int dev = lw.device_id;
        auto& b = gb_[gi];
        auto s = ws_[gi].compute_stream;

        if (li > l_begin && gi != prev_gi) {
            auto th0 = std::chrono::steady_clock::now();
            handoff_gpu(prev_gi, gi, T, out_src_clen, cur_topk_cnt, have_cand);
            if (do_prof) t_hoff_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th0).count();
        }
        prev_gi = gi;
        HF_CUDA_CHECK(cudaSetDevice(dev));

        for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
            if (Dsv41KvState::kKvSrcLayers[ks] <= li) active_kv_src = ks;
        }
        if (capture_dspark_taps && opts_.enable_dspark && weights_.num_mtp_layers() == 3 &&
            (li == 37 || li == 38 || li == 39) && gi == ng - 1 && tap_cap_ > 0) {
            const int j = li - 37;
            const int n_tap = std::min(T, tap_cap_);
            const int tap_start = T - n_tap;
            launch_dsv41_hc_mean(b.h + static_cast<size_t>(tap_start) * hc * H,
                                 d_taps_last_ + static_cast<size_t>(j) * H, 3 * H, n_tap, H, hc, s);
        }

        auto teg0 = std::chrono::steady_clock::now();
        if (lw.engram.present && eg_batch[lw.engram.engram_idx]) {
            const int ei = lw.engram.engram_idx;
            weights_.engram_reader().wait_batch(eg_batch[ei]);
            for (int t0 = 0; t0 < T; t0 += T_attn) {
                const int tb = std::min(T_attn, T - t0);
                const size_t c_off = static_cast<size_t>(t0) * 24 * 256;
                const size_t s_off = static_cast<size_t>(t0) * 24 * 8;
                HF_CUDA_CHECK(cudaMemcpyAsync(b.eg_codes,  eg_codes_host_[ei].data()  + c_off,
                                              static_cast<size_t>(tb) * 24 * 256, cudaMemcpyHostToDevice, s));
                HF_CUDA_CHECK(cudaMemcpyAsync(b.eg_scales, eg_scales_host_[ei].data() + s_off,
                                              static_cast<size_t>(tb) * 24 * 8,   cudaMemcpyHostToDevice, s));
                launch_dsv41_engram_apply(ws_[gi].cublas, lw.engram, b.eg_codes, b.eg_scales,
                                          b.eg_e16, b.eg_kv, b.h + static_cast<size_t>(t0) * hc * H,
                                          cfg.rms_norm_eps, tb, H, hc, s);
            }
        }

        if (do_prof) { HF_CUDA_CHECK(cudaStreamSynchronize(s)); t_eg_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - teg0).count(); }
        auto tat0 = std::chrono::steady_clock::now();
        launch_dsv41_hc_mix_split(b.h, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
                                  cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters,
                                  T, H, hc, b.a_pre, b.a_post, b.a_comb, s);
        launch_dsv41_hc_pre_rmsnorm(b.h, b.pre, lw.attn_norm, cfg.rms_norm_eps, T, H, hc, b.x_f32, b.x_f16, s);

        const int ratio = cfg.ratio_for_layer(li);
        const float* fc = reinterpret_cast<const float*>(ratio ? b.rope_comp : b.rope_win);

        float* d_ckv_cur = nullptr;
        float* d_ik_cur  = nullptr;
        int cur_clen = 0;
        if (ratio > 0 && active_kv_src >= 0) {
            auto& cb = kv_.comp[active_kv_src];
            d_ckv_cur = (cb.owner_gpu == gi) ? cb.ckv : cb.mirror_ckv;
            d_ik_cur  = (cb.owner_gpu == gi) ? cb.ik  : cb.mirror_ik;
            if (lw.compressor.present) {
                const int old_clen = cb.clen;
                int new_clen = 0;
                float* d_ckv_append = cb.ckv + static_cast<size_t>(old_clen) * cfg.head_dim;
                float* d_ik_append  = cb.ik  + static_cast<size_t>(old_clen) * cfg.index_head_dim;
                if (ratio == 1) {
                    new_clen = T;
                    launch_dsv41_compress(ws_[gi].cublas, lw.compressor, b.x_f16, d_ckv_append,
                                          b.comp_scr16, b.comp_scr, cfg.rms_norm_eps, new_clen, H, cfg.head_dim, s);
                } else {
                    launch_dsv41_compress_step_ratio2(
                        ws_[gi].cublas, lw.compressor, b.x_f16,
                        cb.half_kvc, cb.half_sc, cb.has_half,
                        pos0, T, H, cfg.head_dim, cfg.rms_norm_eps,
                        d_ckv_append, b.comp_scr, new_clen, s);
                    if (T <= Dsv41KvState::kMaxSpecBackup && cb.spec_kvc && cb.spec_sc) {
                        HF_CUDA_CHECK(cudaMemcpyAsync(cb.spec_kvc, b.comp_scr,
                                                      static_cast<size_t>(T) * cfg.head_dim * sizeof(float),
                                                      cudaMemcpyDeviceToDevice, s));
                        HF_CUDA_CHECK(cudaMemcpyAsync(cb.spec_sc, b.comp_scr + static_cast<size_t>(T) * cfg.head_dim,
                                                      static_cast<size_t>(T) * cfg.head_dim * sizeof(float),
                                                      cudaMemcpyDeviceToDevice, s));
                    }
                }
                if (new_clen > 0) {
                    const int rope_pos0 = old_clen * ratio;
                    if (lw.indexer.present && lw.indexer.owns_kv) {
                        const float alpha = 1.0f, beta = 0.0f;
                        HF_CUBLAS_CHECK(cublasSetStream(ws_[gi].cublas, s));
                        launch_dsv41_f32_to_f16(d_ckv_append, b.comp_scr16, static_cast<size_t>(new_clen) * cfg.head_dim, s);
                        HF_CUBLAS_CHECK(cublasGemmEx(
                            ws_[gi].cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            cfg.index_head_dim, new_clen, cfg.head_dim, &alpha,
                            lw.indexer.wk, CUDA_R_16F, cfg.head_dim,
                            b.comp_scr16, CUDA_R_16F, cfg.head_dim,
                            &beta, d_ik_append, CUDA_R_32F, cfg.index_head_dim,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                        launch_dsv41_finish(d_ik_append, lw.indexer.k_norm, cfg.rms_norm_eps,
                                            new_clen, cfg.index_head_dim, cfg.qk_rope_head_dim,
                                            fc, rope_pos0, 1, ratio, false, Dsv41QuantMode::FP4_E8M0, nullptr, s);
                    }
                    launch_dsv41_finish(d_ckv_append, nullptr, 0.0f, new_clen, cfg.head_dim,
                                        cfg.qk_rope_head_dim, fc, rope_pos0, 1, ratio, false,
                                        Dsv41QuantMode::FP4_E4M3, nullptr, s);
                    cb.clen += new_clen;
                }
            }
            cur_clen = cb.clen;
            out_src_clen[active_kv_src] = cur_clen;
        }

        launch_exl3_linear(b.x_f16, ws_[gi].exl3_scratch, lw.wq_a, b.qr, nullptr, T, s);
        launch_dsv41_finish(b.qr, lw.q_norm, cfg.rms_norm_eps, T, cfg.q_lora_rank, 0, nullptr, 0, 1, 1, false,
                            Dsv41QuantMode::NONE, b.qr_f16, s);
        launch_exl3_linear(b.x_f16, ws_[gi].exl3_scratch, lw.wkv, b.kv, nullptr, T, s);
        launch_dsv41_finish(b.kv, lw.kv_norm, cfg.rms_norm_eps, T, cfg.head_dim,
                            cfg.qk_rope_head_dim, fc, pos0, 1, 1, false,
                            Dsv41QuantMode::FP8_E4M3, nullptr, s);
        launch_dsv41_write_ring(b.kv, kv_.layer_ring_kv[li], pos0, T, cfg.head_dim, cfg.sliding_window, s);

        if (lw.indexer.present && ratio > 0) {
            cur_topk_cnt = std::min(cfg.index_topk, cur_clen);
        }

        for (int t0 = 0; t0 < T; t0 += T_attn) {
            const int tb = std::min(T_attn, T - t0);
            const int sub_pos0 = pos0 + t0;
            const half* qr16_sub = b.qr_f16 + static_cast<size_t>(t0) * cfg.q_lora_rank;
            const half* x16_sub  = b.x_f16  + static_cast<size_t>(t0) * H;
            const float* qr_sub  = b.qr     + static_cast<size_t>(t0) * cfg.q_lora_rank;

            launch_exl3_linear(qr16_sub, ws_[gi].exl3_scratch, lw.wq_b, b.q, nullptr, tb, s);
            launch_dsv41_finish(b.q, nullptr, 0.0f, tb * cfg.num_attention_heads, cfg.head_dim,
                                cfg.qk_rope_head_dim, fc, sub_pos0, cfg.num_attention_heads, 1, false,
                                Dsv41QuantMode::NONE, nullptr, s);

            int32_t* topk_sub = b.topk_idx + static_cast<size_t>(t0) * cfg.index_topk;
            if (lw.indexer.present && ratio > 0) {
                const bool comp_cand = (li == cfg.candidate_source_layer_id);
                const bool use_cand  = (li > cfg.candidate_source_layer_id);
                launch_dsv41_indexer_topk(
                    ws_[gi].cublas, lw.indexer, ws_[gi].exl3_scratch,
                    x16_sub, qr_sub, d_ik_cur, b.rope_comp,
                    sub_pos0, ratio, tb, cur_clen, 0, cur_topk_cnt, comp_cand, use_cand,
                    cfg.candidate_topk_blocks, cfg.candidate_block_size,
                    b.cand_mask ? (b.cand_mask + static_cast<size_t>(t0) * b.cand_stride) : nullptr,
                    b.cand_stride, topk_sub, b.idx_work, b.idx_work_elems, s);
                if (comp_cand) have_cand = true;
            }

            launch_dsv41_sparse_attn_ex(
                b.q, kv_.layer_ring_kv[li], (ratio > 0 ? d_ckv_cur : nullptr), lw.attn_sink,
                (ratio > 0 && cur_topk_cnt > 0 ? topk_sub : nullptr),
                (ratio > 0 ? cur_topk_cnt : 0),
                tb, cfg.num_attention_heads, cfg.head_dim,
                sub_pos0, 0, cfg.sliding_window,
                1.0f / std::sqrt(static_cast<float>(cfg.head_dim)),
                b.o_attn, /*ring_mode=*/true, /*bidir_end=*/-1, s);

            launch_dsv41_finish(b.o_attn, nullptr, 0.0f, tb * cfg.num_attention_heads, cfg.head_dim,
                                cfg.qk_rope_head_dim, fc, sub_pos0, cfg.num_attention_heads, 1, true,
                                Dsv41QuantMode::NONE, nullptr, s);
            launch_dsv41_finish(b.o_attn, nullptr, 0.0f, tb * cfg.o_groups, 4096,
                                0, nullptr, 0, 1, 1, false,
                                Dsv41QuantMode::FP8_E4M3, b.o_f16, s);

            if (tb == 1) {
                for (int g = 0; g < cfg.o_groups; ++g) {
                    launch_exl3_linear(b.o_f16 + static_cast<size_t>(g) * 4096, ws_[gi].exl3_scratch, lw.wo_a[g], nullptr,
                                       b.wo_parts + static_cast<size_t>(g) * cfg.o_lora_rank, 1, s);
                }
                launch_exl3_linear(b.wo_parts, ws_[gi].exl3_scratch, lw.wo_b, b.y_f32 + static_cast<size_t>(t0) * H, nullptr, 1, s);
            } else {
                for (int g = 0; g < cfg.o_groups; ++g) {
                    HF_CUDA_CHECK(cudaMemcpy2DAsync(
                        b.wo_cat, 4096 * sizeof(half),
                        b.o_f16 + static_cast<size_t>(g) * 4096, cfg.o_groups * 4096 * sizeof(half),
                        4096 * sizeof(half), tb, cudaMemcpyDeviceToDevice, s));
                    launch_exl3_linear(b.wo_cat, ws_[gi].exl3_scratch, lw.wo_a[g], nullptr,
                                       b.wo_parts + static_cast<size_t>(g) * tb * cfg.o_lora_rank, tb, s);
                }
                k_transpose_slices_f16<<<dim3((cfg.o_lora_rank + 255) / 256, tb, cfg.o_groups), 256, 0, s>>>(
                    b.wo_parts, b.wo_cat, cfg.o_groups, tb, cfg.o_lora_rank);
                launch_exl3_linear(b.wo_cat, ws_[gi].exl3_scratch, lw.wo_b, b.y_f32 + static_cast<size_t>(t0) * H, nullptr, tb, s);
            }
        }

        launch_dsv41_hc_post(b.y_f32, b.h, b.a_post, b.a_comb, T, H, hc, b.h, s);
        if (do_prof) { HF_CUDA_CHECK(cudaStreamSynchronize(s)); t_attn_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tat0).count(); }
        auto tmo0 = std::chrono::steady_clock::now();

        launch_dsv41_hc_mix_split(b.h, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                                  cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters,
                                  T, H, hc, b.f_pre, b.f_post, b.f_comb, s);
        launch_dsv41_hc_pre_rmsnorm(b.h, b.a_pre, lw.ffn_norm, cfg.rms_norm_eps, T, H, hc, nullptr, b.x_f16, s);

        launch_dsv41_moe_route(ws_[gi].cublas, b.x_f16, lw.gate_weight, lw.gate_bias, cfg.routed_scaling_factor,
                               T, H, cfg.n_routed_experts, cfg.num_experts_per_tok, b.moe_idx, b.moe_w, b.moe_sc, s);
        launch_dsv41_moe_forward(ws_[gi], lw, b.x_f16, b.moe_idx, b.moe_w, T, H,
                                 cfg.moe_intermediate_size, cfg.num_experts_per_tok, cfg.swiglu_limit, b.y_f32, s);
        launch_dsv41_hc_post(b.y_f32, b.h, b.f_post, b.f_comb, T, H, hc, b.h, s);
        HF_CUDA_CHECK(cudaMemcpyAsync(b.pre, b.f_pre, static_cast<size_t>(T) * hc * sizeof(float), cudaMemcpyDeviceToDevice, s));
        if (do_prof) { HF_CUDA_CHECK(cudaStreamSynchronize(s)); t_moe_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tmo0).count(); }
    }
    if (do_prof) {
        std::printf("  [T=%d break] eg=%.2f ms | attn=%.2f ms | moe=%.2f ms | handoff=%.2f ms\n", T, t_eg_ms, t_attn_ms, t_moe_ms, t_hoff_ms);
    }
}

void Dsv41Engine::compute_head_logits(int T_rows, bool need_all_logits, std::vector<float>& host_logits) {
    const auto& cfg = weights_.config();
    const int ng = weights_.num_gpus();
    const int gi = ng - 1;
    const auto& gpus = weights_.gpus();
    auto& b = gb_[gi];
    auto s = ws_[gi].compute_stream;
    HF_CUDA_CHECK(cudaSetDevice(gpus[gi]));

    const int n_out = need_all_logits ? T_rows : 1;
    if (n_out > head_logits_cap_) {
        HF_CUDA_CHECK(cudaStreamSynchronize(s));
        if (d_head_logits_last_) cudaFree(d_head_logits_last_);
        head_logits_cap_ = n_out;
        HF_CUDA_CHECK(cudaMalloc(&d_head_logits_last_, static_cast<size_t>(head_logits_cap_) * cfg.vocab_size * sizeof(float)));
    }
    const int t_start = need_all_logits ? 0 : (T_rows - 1);
    const size_t h_off = static_cast<size_t>(t_start) * cfg.hc_mult * cfg.hidden_size;
    const size_t p_off = static_cast<size_t>(t_start) * cfg.hc_mult;
    launch_dsv41_hc_pre_rmsnorm(b.h + h_off, b.pre + p_off, weights_.final_norm(), cfg.rms_norm_eps,
                                n_out, cfg.hidden_size, cfg.hc_mult, nullptr, b.x_f16, s);
    launch_exl3_linear(b.x_f16, ws_[gi].exl3_scratch, weights_.lm_head(), d_head_logits_last_, nullptr, n_out, s);

    host_logits.resize(static_cast<size_t>(n_out) * cfg.vocab_size);
    HF_CUDA_CHECK(cudaMemcpyAsync(host_logits.data(), d_head_logits_last_,
                                  host_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    HF_CUDA_CHECK(cudaStreamSynchronize(s));
}

void Dsv41Engine::forward_trunk(
    const int32_t* tokens, int T, bool need_all_logits,
    std::vector<float>* host_logits, int max_layer_excl, bool capture_dspark_taps
) {
    if (!initialized_) throw std::runtime_error("Dsv41Engine: not initialized");
    if (T <= 0) return;
    if (kv_.pos + T > opts_.max_seq_len) {
        throw std::runtime_error("Dsv41Engine::forward_trunk: sequence exceeds max_seq_len");
    }
    if (T > opts_.prefill_chunk) {
        throw std::runtime_error("Dsv41Engine::forward_trunk: T exceeds prefill_chunk");
    }
    const auto& cfg = weights_.config();
    const int nl_end = (max_layer_excl > 0 && max_layer_excl <= cfg.num_hidden_layers)
                         ? max_layer_excl : cfg.num_hidden_layers;

    if (static_cast<int>(token_history_.size()) < kv_.pos) {
        token_history_.resize(kv_.pos, tokenizer_.pad_token_id());
    }
    token_history_.resize(kv_.pos + T);
    for (int i = 0; i < T; ++i) token_history_[kv_.pos + i] = tokens[i];

    {
        HF_CUDA_CHECK(cudaSetDevice(weights_.gpus()[0]));
        auto s0 = ws_[0].compute_stream;
        HF_CUDA_CHECK(cudaMemcpyAsync(d_tok_gpu0_, tokens, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, s0));
        launch_dsv41_embed_expand(weights_.embed_weight(), d_tok_gpu0_, gb_[0].h, gb_[0].pre,
                                  T, cfg.hidden_size, cfg.hc_mult, s0);
    }

    std::vector<int> src_clen;
    run_layer_range(0, nl_end, tokens, T, kv_.pos, capture_dspark_taps, src_clen);
    kv_.pos += T;

    if (host_logits != nullptr && nl_end == cfg.num_hidden_layers) {
        compute_head_logits(T, need_all_logits, *host_logits);
    }
}

void Dsv41Engine::dspark_seed(int p0, int n_rows, int tap_row_offset) {
    if (!opts_.enable_dspark || weights_.num_mtp_layers() < 3 || n_rows <= 0) return;
    const auto& cfg = weights_.config();
    const int ng = weights_.num_gpus();
    const int gi = ng - 1;
    auto& b = gb_[gi];
    auto s = ws_[gi].compute_stream;
    HF_CUDA_CHECK(cudaSetDevice(weights_.gpus()[gi]));

    const auto& m0 = weights_.mtp_layer(0);
    const int H = cfg.hidden_size;
    const float* taps_ptr = d_taps_last_ + static_cast<size_t>(tap_row_offset) * 3 * H;
    launch_dsv41_f32_to_f16(taps_ptr, b.x_f16, static_cast<size_t>(n_rows) * 3 * H, s);
    launch_exl3_linear(b.x_f16, ws_[gi].exl3_scratch, m0.main_proj, d_dspark_main_x_, nullptr, n_rows, s);
    launch_dsv41_finish(d_dspark_main_x_, m0.main_norm, cfg.rms_norm_eps, n_rows, H, 0, nullptr, 0, 1, 1, false,
                        Dsv41QuantMode::NONE, b.x_f16, s);

    const float* fc = reinterpret_cast<const float*>(b.rope_win);
    for (int mb = 0; mb < 3; ++mb) {
        const auto& mw = weights_.mtp_layer(mb);
        launch_exl3_linear(b.x_f16, ws_[gi].exl3_scratch, mw.wkv, d_dspark_kv_tmp_, nullptr, n_rows, s);
        launch_dsv41_finish(d_dspark_kv_tmp_, mw.kv_norm, cfg.rms_norm_eps, n_rows, cfg.head_dim,
                            cfg.qk_rope_head_dim, fc, p0, 1, 1, false,
                            Dsv41QuantMode::FP8_E4M3, nullptr, s);
        launch_dsv41_write_ring(d_dspark_kv_tmp_, kv_.dspark_ring_kv[mb], p0, n_rows, cfg.head_dim, cfg.sliding_window, s);
    }
    kv_.dspark_pos = p0 + n_rows;
}

void Dsv41Engine::dspark_draft(
    int32_t prev_tok, int p0,
    std::vector<int32_t>& out_tokens, std::vector<float>& out_confs
) {
    out_tokens.clear();
    out_confs.clear();
    if (!opts_.enable_dspark || weights_.num_mtp_layers() < 3) return;

    const auto& cfg = weights_.config();
    const int H = cfg.hidden_size;
    const int hc = cfg.hc_mult;
    const int T = cfg.dspark_block_size;
    const int ng = weights_.num_gpus();
    const int gi = ng - 1;
    auto& b = gb_[gi];
    auto s = ws_[gi].compute_stream;
    HF_CUDA_CHECK(cudaSetDevice(weights_.gpus()[gi]));

    HF_CUDA_CHECK(cudaMemcpyAsync(h_bounce_, weights_.embed_weight() + static_cast<size_t>(prev_tok) * H,
                                  static_cast<size_t>(H) * sizeof(__nv_bfloat16), cudaMemcpyDefault, s));
    HF_CUDA_CHECK(cudaStreamSynchronize(s));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_embed_row_last_, h_bounce_,
                                  static_cast<size_t>(H) * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, s));

    int32_t* d_zero_tok = d_dspark_tok_;
    HF_CUDA_CHECK(cudaMemsetAsync(d_zero_tok, 0, sizeof(int32_t), s));
    launch_dsv41_embed_expand(d_embed_row_last_, d_zero_tok, d_dspark_h_, d_dspark_pre_, 1, H, hc, s);
    for (int t = 1; t < T; ++t) {
        launch_dsv41_embed_expand(
            d_embed_noise_last_, d_zero_tok,
            d_dspark_h_ + static_cast<size_t>(t) * hc * H,
            d_dspark_pre_ + static_cast<size_t>(t) * hc, 1, H, hc, s);
    }

    const float* fc = reinterpret_cast<const float*>(b.rope_win);
    const int ring_start = std::max(0, p0 - cfg.sliding_window);
    const int ring_end = std::min(p0, kv_.dspark_pos);
    const int n_ring = std::max(0, ring_end - ring_start);

    for (int mb = 0; mb < 3; ++mb) {
        const auto& mw = weights_.mtp_layer(mb);
        launch_dsv41_hc_mix_split(d_dspark_h_, mw.hc_attn_fn, mw.hc_attn_scale, mw.hc_attn_base,
                                  cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters,
                                  T, H, hc, b.a_pre, b.a_post, b.a_comb, s);
        launch_dsv41_hc_pre_rmsnorm(d_dspark_h_, d_dspark_pre_, mw.attn_norm, cfg.rms_norm_eps, T, H, hc, b.x_f32, b.x_f16, s);

        launch_exl3_linear(b.x_f16, ws_[gi].exl3_scratch, mw.wq_a, b.qr, nullptr, T, s);
        launch_dsv41_finish(b.qr, mw.q_norm, cfg.rms_norm_eps, T, cfg.q_lora_rank, 0, nullptr, 0, 1, 1, false,
                            Dsv41QuantMode::NONE, b.qr_f16, s);
        launch_exl3_linear(b.qr_f16, ws_[gi].exl3_scratch, mw.wq_b, b.q, nullptr, T, s);
        launch_dsv41_finish(b.q, nullptr, 0.0f, T * cfg.num_attention_heads, cfg.head_dim,
                            cfg.qk_rope_head_dim, fc, p0, cfg.num_attention_heads, 1, false,
                            Dsv41QuantMode::NONE, nullptr, s);

        launch_exl3_linear(b.x_f16, ws_[gi].exl3_scratch, mw.wkv, b.kv, nullptr, T, s);
        launch_dsv41_finish(b.kv, mw.kv_norm, cfg.rms_norm_eps, T, cfg.head_dim,
                            cfg.qk_rope_head_dim, fc, p0, 1, 1, false,
                            Dsv41QuantMode::FP8_E4M3, nullptr, s);

        if (n_ring > 0) {
            launch_dsv41_gather_ring(kv_.dspark_ring_kv[mb], d_dspark_allkv_, ring_start, n_ring, cfg.head_dim, cfg.sliding_window, s);
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_dspark_allkv_ + static_cast<size_t>(n_ring) * cfg.head_dim, b.kv,
            static_cast<size_t>(T) * cfg.head_dim * sizeof(float), cudaMemcpyDeviceToDevice, s));

        launch_dsv41_sparse_attn_ex(
            b.q, d_dspark_allkv_, nullptr, mw.attn_sink, nullptr, 0,
            T, cfg.num_attention_heads, cfg.head_dim,
            0, 0, n_ring + T,
            1.0f / std::sqrt(static_cast<float>(cfg.head_dim)),
            b.o_attn, /*ring_mode=*/false, /*bidir_end=*/n_ring + T, s);

        launch_dsv41_finish(b.o_attn, nullptr, 0.0f, T * cfg.num_attention_heads, cfg.head_dim,
                            cfg.qk_rope_head_dim, fc, p0, cfg.num_attention_heads, 1, true,
                            Dsv41QuantMode::NONE, nullptr, s);
        launch_dsv41_finish(b.o_attn, nullptr, 0.0f, T * cfg.o_groups, 4096,
                            0, nullptr, 0, 1, 1, false,
                            Dsv41QuantMode::FP8_E4M3, b.o_f16, s);

        for (int g = 0; g < cfg.o_groups; ++g) {
            HF_CUDA_CHECK(cudaMemcpy2DAsync(
                b.wo_cat, 4096 * sizeof(half),
                b.o_f16 + static_cast<size_t>(g) * 4096, cfg.o_groups * 4096 * sizeof(half),
                4096 * sizeof(half), T, cudaMemcpyDeviceToDevice, s));
            launch_exl3_linear(b.wo_cat, ws_[gi].exl3_scratch, mw.wo_a[g], nullptr,
                               b.wo_parts + static_cast<size_t>(g) * T * cfg.o_lora_rank, T, s);
        }
        k_transpose_slices_f16<<<dim3((cfg.o_lora_rank + 255) / 256, T, cfg.o_groups), 256, 0, s>>>(
            b.wo_parts, b.wo_cat, cfg.o_groups, T, cfg.o_lora_rank);
        launch_exl3_linear(b.wo_cat, ws_[gi].exl3_scratch, mw.wo_b, b.y_f32, nullptr, T, s);
        launch_dsv41_hc_post(b.y_f32, d_dspark_h_, b.a_post, b.a_comb, T, H, hc, d_dspark_h_, s);

        launch_dsv41_hc_mix_split(d_dspark_h_, mw.hc_ffn_fn, mw.hc_ffn_scale, mw.hc_ffn_base,
                                  cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters,
                                  T, H, hc, b.f_pre, b.f_post, b.f_comb, s);
        launch_dsv41_hc_pre_rmsnorm(d_dspark_h_, b.a_pre, mw.ffn_norm, cfg.rms_norm_eps, T, H, hc, nullptr, b.x_f16, s);
        launch_dsv41_moe_route(ws_[gi].cublas, b.x_f16, mw.gate_weight, mw.gate_bias, cfg.routed_scaling_factor,
                               T, H, cfg.dspark_n_routed_experts, cfg.dspark_num_experts_per_tok, b.moe_idx, b.moe_w, b.moe_sc, s);
        launch_dsv41_moe_forward(ws_[gi], mw, b.x_f16, b.moe_idx, b.moe_w, T, H,
                                 cfg.moe_intermediate_size, cfg.dspark_num_experts_per_tok, cfg.swiglu_limit, b.y_f32, s);
        launch_dsv41_hc_post(b.y_f32, d_dspark_h_, b.f_post, b.f_comb, T, H, hc, d_dspark_h_, s);
        HF_CUDA_CHECK(cudaMemcpyAsync(d_dspark_pre_, b.f_pre, static_cast<size_t>(T) * hc * sizeof(float), cudaMemcpyDeviceToDevice, s));
    }

    const auto& m2 = weights_.mtp_layer(2);
    k_hc_collapse<<<dim3((H + 255) / 256, T), 256, 0, s>>>(d_dspark_h_, d_dspark_pre_, b.y_f32, T, H, hc);
    launch_dsv41_hc_pre_rmsnorm(d_dspark_h_, d_dspark_pre_, m2.mtp_norm, cfg.rms_norm_eps, T, H, hc, nullptr, b.x_f16, s);
    launch_exl3_linear(b.x_f16, ws_[gi].exl3_scratch, weights_.lm_head(), d_dspark_logits_, nullptr, T, s);

    int32_t cur_prev = prev_tok;
    for (int i = 0; i < T; ++i) {
        launch_dsv41_dspark_markov_conf(
            ws_[gi].cublas, m2.markov_w1, m2.markov_w2, m2.confidence_proj,
            b.y_f32 + static_cast<size_t>(i) * H,
            d_dspark_logits_ + static_cast<size_t>(i) * cfg.vocab_size,
            d_dspark_m_logits_, d_dspark_m1_f16_, d_dspark_conf_, d_dspark_tok_,
            cur_prev, cfg.vocab_size, H, cfg.dspark_markov_rank, s);
        HF_CUDA_CHECK(cudaMemcpyAsync(h_dspark_tok_pin_,  d_dspark_tok_,  sizeof(int32_t), cudaMemcpyDeviceToHost, s));
        HF_CUDA_CHECK(cudaMemcpyAsync(h_dspark_conf_pin_, d_dspark_conf_, sizeof(float),   cudaMemcpyDeviceToHost, s));
        HF_CUDA_CHECK(cudaStreamSynchronize(s));
        const float cf = *h_dspark_conf_pin_;
        const int32_t tk = *h_dspark_tok_pin_;
        if (cf < opts_.dspark_conf_threshold && i > 0) break;
        out_tokens.push_back(tk);
        out_confs.push_back(cf);
        cur_prev = tk;
        if (tk == tokenizer_.eos_token_id()) break;
    }
}

bool Dsv41Engine::prefill_prompt(
    const int32_t* tokens, int N, std::vector<float>& last_logits, bool /*allow_photon*/
) {
    if (N <= 0) throw std::runtime_error("Dsv41Engine::prefill_prompt: empty prompt");
    const int chunk = opts_.prefill_chunk;
    for (int p = 0; p < N; p += chunk) {
        const int tb = std::min(chunk, N - p);
        const bool is_last = (p + tb == N);
        const int pos0 = kv_.pos;
        forward_trunk(tokens + p, tb, false, is_last ? &last_logits : nullptr, -1, is_last);
        if (is_last && opts_.enable_dspark && weights_.num_mtp_layers() == 3) {
            const int n_seed = std::min(tb, tap_cap_);
            const int seed_pos0 = pos0 + (tb - n_seed);
            dspark_seed(seed_pos0, n_seed, 0);
        }
    }
    return false;
}

int32_t Dsv41Engine::sample_logits(
    const float* logits, int vocab_size,
    float temperature, float top_p, int top_k, uint64_t& rng_state
) {
    if (temperature <= 1e-6f) {
        int best = 0;
        float mx = logits[0];
        for (int i = 1; i < vocab_size; ++i) {
            if (logits[i] > mx) { mx = logits[i]; best = i; }
        }
        return best;
    }
    const int k = std::clamp(top_k > 0 ? top_k : 40, 1, vocab_size);
    std::vector<std::pair<float, int>> cands;
    cands.reserve(vocab_size);
    for (int i = 0; i < vocab_size; ++i) cands.emplace_back(logits[i], i);
    std::partial_sort(cands.begin(), cands.begin() + k, cands.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    cands.resize(k);
    const float inv_t = 1.0f / temperature;
    const float mx = cands[0].first;
    std::vector<double> probs(k);
    double sum = 0.0;
    for (int i = 0; i < k; ++i) {
        probs[i] = std::exp(static_cast<double>(cands[i].first - mx) * inv_t);
        sum += probs[i];
    }
    for (double& p : probs) p /= sum;
    double cum = 0.0;
    int keep = k;
    for (int i = 0; i < k; ++i) {
        cum += probs[i];
        if (cum >= top_p) { keep = i + 1; break; }
    }
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    const double u = static_cast<double>((rng_state >> 11) & ((1ULL << 53) - 1)) / static_cast<double>(1ULL << 53);
    double r = u * cum;
    for (int i = 0; i < keep; ++i) {
        r -= probs[i];
        if (r <= 0.0) return cands[i].second;
    }
    return cands[0].second;
}

Dsv41GenResult Dsv41Engine::generate(
    const std::vector<int32_t>& prompt_tokens, const Dsv41GenParams& params
) {
    Dsv41GenResult res;
    reset();
    if (prompt_tokens.empty()) return res;

    const auto& cfg = weights_.config();
    const int vocab = cfg.vocab_size;
    uint64_t rng = 0x9E3779B97F4A7C15ULL;

    const auto t_pre0 = std::chrono::steady_clock::now();
    std::vector<float> logits;
    res.used_photon = prefill_prompt(prompt_tokens.data(), static_cast<int>(prompt_tokens.size()), logits, opts_.enable_photon);
    const auto t_pre1 = std::chrono::steady_clock::now();
    res.prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();
    res.prompt_tokens = static_cast<int>(prompt_tokens.size());

    auto is_stop = [&](int32_t tok) {
        if (tok == tokenizer_.eos_token_id()) return true;
        for (int32_t st : params.stop_token_ids) if (tok == st) return true;
        return false;
    };

    int32_t cur_tok = sample_logits(logits.data(), vocab, params.temperature, params.top_p, params.top_k, rng);
    res.gen_ids.push_back(cur_tok);
    if (params.on_token && !params.on_token(cur_tok)) { res.aborted = true; res.finish_reason = "abort"; return res; }
    if (is_stop(cur_tok)) { res.finish_reason = "stop"; return res; }

    const auto t_dec0 = std::chrono::steady_clock::now();
    std::vector<cudaStream_t> streams(ws_.size());
    for (size_t i = 0; i < ws_.size(); ++i) streams[i] = ws_[i].compute_stream;

    const bool use_spec = params.use_dspark && opts_.enable_dspark && weights_.num_mtp_layers() == 3;
    std::vector<int32_t> drafts;
    std::vector<float> confs;
    std::vector<int32_t> verify_in;

    while (static_cast<int>(res.gen_ids.size()) < params.max_tokens && kv_.pos < opts_.max_seq_len - 8) {
        if (!use_spec) {
            forward_trunk(&cur_tok, 1, false, &logits, -1, false);
            ++res.decode_steps;
            int32_t nxt = sample_logits(logits.data(), vocab, params.temperature, params.top_p, params.top_k, rng);
            res.gen_ids.push_back(nxt);
            if (params.on_token && !params.on_token(nxt)) { res.aborted = true; res.finish_reason = "abort"; break; }
            if (is_stop(nxt)) { res.finish_reason = "stop"; break; }
            cur_tok = nxt;
            continue;
        }

        dspark_draft(cur_tok, kv_.pos, drafts, confs);
        if (drafts.empty()) {
            const int p0 = kv_.pos;
            forward_trunk(&cur_tok, 1, false, &logits, -1, true);
            dspark_seed(p0, 1, 0);
            ++res.decode_steps;
            int32_t nxt = sample_logits(logits.data(), vocab, params.temperature, params.top_p, params.top_k, rng);
            res.gen_ids.push_back(nxt);
            if (params.on_token && !params.on_token(nxt)) { res.aborted = true; res.finish_reason = "abort"; break; }
            if (is_stop(nxt)) { res.finish_reason = "stop"; break; }
            cur_tok = nxt;
            continue;
        }

        const int K = static_cast<int>(drafts.size());
        verify_in.resize(1 + K);
        verify_in[0] = cur_tok;
        for (int i = 0; i < K; ++i) verify_in[1 + i] = drafts[i];

        const int p0 = kv_.pos;
        kv_.save_spec_checkpoint(1 + K, streams, weights_.gpus());
        forward_trunk(verify_in.data(), 1 + K, /*need_all_logits=*/true, &logits, -1, /*capture_dspark_taps=*/true);
        ++res.spec_steps;
        res.spec_drafted += K;

        int accepted = 0;
        int32_t next_tok = -1;
        for (int i = 0; i < K; ++i) {
            const int32_t tgt = sample_logits(logits.data() + static_cast<size_t>(i) * vocab, vocab,
                                              params.temperature, params.top_p, params.top_k, rng);
            if (tgt == drafts[i]) {
                ++accepted;
            } else {
                next_tok = tgt;
                break;
            }
        }
        if (accepted == K) {
            next_tok = sample_logits(logits.data() + static_cast<size_t>(K) * vocab, vocab,
                                     params.temperature, params.top_p, params.top_k, rng);
        } else {
            kv_.rollback_spec_checkpoint(p0 + 1 + accepted, streams, weights_.gpus());
            token_history_.resize(p0 + 1 + accepted);
        }

        dspark_seed(p0, 1 + accepted, 0);
        res.spec_accepted += accepted;
        ++res.decode_steps;

        bool stopped = false;
        for (int i = 0; i < accepted && static_cast<int>(res.gen_ids.size()) < params.max_tokens; ++i) {
            res.gen_ids.push_back(drafts[i]);
            if (params.on_token && !params.on_token(drafts[i])) { res.aborted = true; res.finish_reason = "abort"; stopped = true; break; }
            if (is_stop(drafts[i])) { res.finish_reason = "stop"; stopped = true; break; }
        }
        if (stopped) break;
        if (static_cast<int>(res.gen_ids.size()) < params.max_tokens) {
            res.gen_ids.push_back(next_tok);
            if (params.on_token && !params.on_token(next_tok)) { res.aborted = true; res.finish_reason = "abort"; break; }
            if (is_stop(next_tok)) { res.finish_reason = "stop"; break; }
        }
        cur_tok = next_tok;
    }

    const auto t_dec1 = std::chrono::steady_clock::now();
    res.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    return res;
}

} // namespace dsv41
} // namespace hf
