#include "muse_glimmer_engine.hpp"
#include "bounded_log_mass_bias.hpp"
#include "photon_lexical_scorer.hpp"
#include "ggml_quants.cuh"
#include "inkling2_config.hpp"
#include "kernel_contract.cuh"
#include "muse_glimmer_kernels.cuh"
#include "safetensors_loader.hpp"
#include "server_helpers.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <json.hpp>
#include <stdexcept>
#include <unordered_map>

namespace hf {
namespace muse_glimmer {

namespace {

__global__ void mg_f32_to_f16_kernel(const float* __restrict__ in, __half* __restrict__ out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(in[i]);
}

__global__ void mg_bf16_to_i8_kernel(
    const __nv_bfloat16* __restrict__ x,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    int M, int H)
{
    const int ng = H >> 5;
    const int g = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int m = int(blockIdx.y);
    if (m >= M || g >= ng) return;
    const int lane = int(threadIdx.x) & 31;
    const int idx = g * 32 + lane;
    const float v = __bfloat162float(x[size_t(m) * size_t(H) + size_t(idx)]);
    float amax = fabsf(v);
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    }
    const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv);
    q = max(-127, min(127, q));
    out_i8[size_t(m) * size_t(H) + size_t(idx)] = static_cast<int8_t>(q);
    if (lane == 0) out_scale[size_t(m) * size_t(ng) + size_t(g)] = sc;
}

__global__ void mg_silu_mul_to_bf16_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    size_t n)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out[i] = __float2bfloat16((g / (1.0f + expf(-g))) * up[i]);
    }
}
} // namespace

MuseGlimmerEngine::~MuseGlimmerEngine() {
    release();
}

void MuseGlimmerEngine::release() {
    if (m1_graph_argmax_) {
        cudaGraphExecDestroy(m1_graph_argmax_);
        m1_graph_argmax_ = nullptr;
    }
    if (m1_graph_logits_) {
        cudaGraphExecDestroy(m1_graph_logits_);
        m1_graph_logits_ = nullptr;
    }
    if (verify_graph_) {
        cudaGraphExecDestroy(verify_graph_);
        verify_graph_ = nullptr;
    }
    if (verify_topk_graph_) {
        cudaGraphExecDestroy(verify_topk_graph_);
        verify_topk_graph_ = nullptr;
    }
    if (verify_tree_graph_) {
        cudaGraphExecDestroy(verify_tree_graph_);
        verify_tree_graph_ = nullptr;
    }
    if (verify_topk_tree_graph_) {
        cudaGraphExecDestroy(verify_topk_tree_graph_);
        verify_topk_tree_graph_ = nullptr;
    }
    for (int i = 0; i < 17; ++i) {
        if (batched_graphs_[i]) {
            cudaGraphExecDestroy(batched_graphs_[i]);
            batched_graphs_[i] = nullptr;
        }
    }
    verify_graph_taps_ = nullptr;
    verify_topk_taps_ = nullptr;
    verify_tree_graph_taps_ = nullptr;
    verify_topk_tree_taps_ = nullptr;
    tree_tables_uploaded_ = false;
    if (cublas_) {
        cublasDestroy(cublas_);
        cublas_ = nullptr;
    }
    if (join_ev_) {
        (void)cudaEventDestroy(join_ev_);
        join_ev_ = nullptr;
    }
    if (fork_ev_) {
        (void)cudaEventDestroy(fork_ev_);
        fork_ev_ = nullptr;
    }
    if (aux_stream_) {
        (void)cudaStreamDestroy(aux_stream_);
        aux_stream_ = nullptr;
    }
    if (stream_) {
        (void)cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
    d_exl3_x_f16_ = nullptr;
    d_exl3_scratch_ = nullptr;
    arena_.release();
    clear_host_prefix_cache();
    layers_.clear();
    history_ids_.clear();
    cur_pos_ = 0;
    last_prefill_compressed_from_ = -1;
    is_exl3_ = false;
    initialized_ = false;
}

void MuseGlimmerEngine::linear_f32(const QuantWeight& w, const float* d_x, float* d_y, int M) {
    if (w.is_exl3) {
        const size_t n = static_cast<size_t>(M) * static_cast<size_t>(w.cols);
        const int blocks = static_cast<int>((n + 255) / 256);
        mg_f32_to_f16_kernel<<<blocks, 256, 0, stream_>>>(d_x, d_exl3_x_f16_, n);
        launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, w.exl3, d_y, nullptr, M, stream_);
        return;
    }
    if (w.is_q4k_t16) {
        if (M <= 16) {
            launch_mg_f32_to_i8(d_x, d_x_i8_, d_x_scale_, d_x_sum_, M, w.cols, stream_);
            if (ggml_q::launch_ggml_q4k_t16_linear_q8_in(w.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_y, M, w.rows, w.cols, stream_, w.is_q4k_t16_kmaj)) {
                return;
            }
        }
        ggml_q::launch_f32_to_bf16(d_x, d_x_bf16_, size_t(M) * size_t(w.cols), stream_);
        ggml_q::launch_ggml_q4k_t16_linear_bf16_in(w.ptr, d_x_bf16_, d_y, M, w.rows, w.cols,
                                                   d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_, w.is_q4k_t16_kmaj);
        return;
    }
    if (w.is_iq_t32) {
        launch_mg_f32_to_i8(d_x, d_x_i8_, d_x_scale_, d_x_sum_, M, w.cols, stream_);
        ggml_q::launch_ggml_iq_t32_linear_q8_in(w.type, w.ptr, d_x_i8_, d_x_scale_, d_y, M, w.rows, w.cols, stream_);
        return;
    }
    ggml_q::launch_ggml_linear(w.type, w.ptr, d_x, d_y, M, w.rows, w.cols,
                               d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
}

static int muse_iq_rocblas_min_m() {
    static const int v = []() {
        if (std::getenv("NEFON_NO_IQ_BF16_PREFILL") != nullptr) return 1 << 30;
        if (const char* e = std::getenv("NEFON_IQ_ROCBLAS_MIN_M"); e && e[0]) {
            return std::max(17, std::atoi(e));
        }
        return (std::getenv("NEFON_NO_IQ_WMMA_PREFILL") == nullptr) ? 48 : 128;
    }();
    return v;
}

void MuseGlimmerEngine::linear_bf16_in(const QuantWeight& w, const __nv_bfloat16* d_x_bf16, float* d_y, int M) {
    if (w.is_q4k_t16) {
        ggml_q::launch_ggml_q4k_t16_linear_bf16_in(w.ptr, d_x_bf16, d_y, M, w.rows, w.cols,
                                                   d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_, w.is_q4k_t16_kmaj);
        return;
    }
    if (w.is_iq_t32) {
        if (M >= muse_iq_rocblas_min_m() &&
            ggml_q::launch_ggml_iq_t32_linear_bf16_in(w.type, w.ptr, d_x_bf16, d_y, M, w.rows, w.cols,
                                                      d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_)) {
            return;
        }
        const int ng = w.cols >> 5;
        dim3 grid((ng + 7) / 8, M);
        mg_bf16_to_i8_kernel<<<grid, 256, 0, stream_>>>(d_x_bf16, d_x_i8_, d_x_scale_, M, w.cols);
        ggml_q::launch_ggml_iq_t32_linear_q8_in(w.type, w.ptr, d_x_i8_, d_x_scale_, d_y, M, w.rows, w.cols, stream_);
        return;
    }
    ggml_q::launch_ggml_linear_bf16_in(w.type, w.ptr, d_x_bf16, d_y, M, w.rows, w.cols,
                                       d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
}

void MuseGlimmerEngine::output_exl3_logits_to(const float* d_x_norm, float* d_logits_out, int B, cudaStream_t stream) {
    cudaStream_t s = stream ? stream : stream_;
    const size_t n = static_cast<size_t>(B) * static_cast<size_t>(w_output_.cols);
    const int blocks = static_cast<int>((n + 255) / 256);
    mg_f32_to_f16_kernel<<<blocks, 256, 0, s>>>(d_x_norm, d_exl3_x_f16_, n);
    launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, w_output_.exl3, d_logits_out, nullptr, B, s);
}

void MuseGlimmerEngine::output_exl3_logits_f16_to(const float* d_x_norm, __half* d_logits_out, int B, cudaStream_t stream) {
    cudaStream_t s = stream ? stream : stream_;
    const size_t n = static_cast<size_t>(B) * static_cast<size_t>(w_output_.cols);
    const int blocks = static_cast<int>((n + 255) / 256);
    mg_f32_to_f16_kernel<<<blocks, 256, 0, s>>>(d_x_norm, d_exl3_x_f16_, n);
    launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, w_output_.exl3, nullptr, d_logits_out, B, s);
}

void MuseGlimmerEngine::output_logits_f32(const float* d_x_norm, int B) {
    if (w_output_.is_exl3 || w_output_.is_q4k_t16 || w_output_.is_iq_t32) {
        linear_f32(w_output_, d_x_norm, d_logits_, B);
        return;
    }
    if (B == 1) {
        ggml_q::launch_ggml_gemv_f32(w_output_.type, w_output_.ptr, d_x_norm, d_logits_,
                                     cfg_.vocab_size, cfg_.hidden_size, stream_);
        return;
    }
    ggml_q::launch_ggml_linear(w_output_.type, w_output_.ptr, d_x_norm, d_logits_, B, cfg_.vocab_size, cfg_.hidden_size,
                               d_x_bf16_, d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
}

MuseGlimmerEngine::QuantWeight MuseGlimmerEngine::upload_tensor(const std::string& name, int rows, int cols) {
    if (!gguf_.has_tensor(name)) {
        throw std::runtime_error("MuseGlimmerEngine: missing tensor '" + name + "'");
    }
    const auto& ti = gguf_.get_tensor(name);
    const void* src = gguf_.raw_ptr(name);
    void* dst = arena_.alloc(ti.nbytes, "mg_weight", 256);
    HF_CUDA_CHECK(cudaMemcpyAsync(dst, src, ti.nbytes, cudaMemcpyHostToDevice, stream_));
    return QuantWeight{dst, ti.type, rows, cols};
}

float* MuseGlimmerEngine::upload_f32_required(const std::string& name, size_t expected_elems) {
    if (!gguf_.has_tensor(name)) {
        throw std::runtime_error("MuseGlimmerEngine: missing F32 tensor '" + name + "'");
    }
    const auto& ti = gguf_.get_tensor(name);
    const void* src = gguf_.raw_ptr(name);
    float* dst = arena_.alloc_typed<float>(expected_elems, "mg_norm", 256);
    if (ti.type == uint32_t(GgmlType::F32)) {
        HF_CUDA_CHECK(cudaMemcpyAsync(dst, src, expected_elems * sizeof(float), cudaMemcpyHostToDevice, stream_));
    } else {
        std::vector<float> tmp(expected_elems);
        ggml_q::dequant_row_cpu(ti.type, src, tmp.data(), int(expected_elems));
        HF_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), expected_elems * sizeof(float), cudaMemcpyHostToDevice));
    }
    return dst;
}

void MuseGlimmerEngine::init(const std::string& model_path, const MuseGlimmerInitOptions& opt) {
    release();
    device_id_ = opt.device_id;
    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    HF_CUDA_CHECK(cudaStreamCreate(&stream_));
    HF_CUDA_CHECK(cudaStreamCreateWithFlags(&aux_stream_, cudaStreamNonBlocking));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&fork_ev_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&join_ev_, cudaEventDisableTiming));
    if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("MuseGlimmerEngine: cublasCreate failed");
    }
    cublasSetStream(cublas_, stream_);

    const std::string resolved = resolve_inkling2_model_path(model_path);
    const bool is_gguf = (resolved.size() >= 5 && resolved.compare(resolved.size() - 5, 5, ".gguf") == 0);
    SafetensorsLoader st;
    int lm_head_rows = 0;
    if (is_gguf) {
        is_exl3_ = false;
        gguf_.open(resolved);
        cfg_ = MuseGlimmerConfig::from_gguf(gguf_);
        lm_head_rows = cfg_.vocab_size;
    } else {
        is_exl3_ = true;
        cfg_ = MuseGlimmerConfig::from_json(resolved);
        st.open_directory(resolved);
        lm_head_rows = st.has_tensor("lm_head.svh")
                           ? static_cast<int>(st.get_info("lm_head.svh").shape.at(0))
                           : cfg_.vocab_size;
    }

    if (const char* env_neox = std::getenv("NEFON_MUSE_ROPE_NEOX")) {
        rope_neox_ = (env_neox[0] == '1');
    } else {
        rope_neox_ = is_exl3_;
    }
    use_m1_graph_ = (std::getenv("NEFON_MUSE_NO_GRAPH") == nullptr);
    fixed_frame_global_ = opt.fixed_frame_global || hf::fixed_frame::fixed_frame_env_enabled();
    if (fixed_frame_global_) {
        fixed_frame_cfg_ = hf::fixed_frame::FixedFrameConfig::from_env(opt.fixed_frame_cfg);
        kvarn_mode_ = kvarn::KVarNMode::OFF;
        use_kvarn_global_ = false;
        kv_int8_ = false;
        enable_photon_ = false;
        enable_photon_dsa_ = false;
    } else {
        kvarn_mode_   = opt.kvarn_mode;
        if (kvarn_mode_ == kvarn::KVarNMode::OFF) {
            if (const char* env_kv = std::getenv("NEFON_KVARN_MODE")) {
                (void)kvarn::parse_kvarn_mode(env_kv, kvarn_mode_);
            }
        }
        use_kvarn_global_ = (kvarn_mode_ != kvarn::KVarNMode::OFF) && (cfg_.head_dim == 128);
        if (use_kvarn_global_) {
            const int v_bits = (kvarn_mode_ == kvarn::KVarNMode::K4V2) ? 2 : 4;
            kvarn_layout_ = kvarn::KVarNTileLayout::make(128, 4, v_bits);
        }
        kv_int8_ = use_kvarn_global_ || opt.kv_int8 || (std::getenv("NEFON_MUSE_KV_INT8") != nullptr);
        enable_photon_ = opt.enable_photon || (std::getenv("NEFON_MUSE_PHOTON") != nullptr);
        enable_photon_dsa_ = opt.enable_photon_dsa || (std::getenv("NEFON_MUSE_PHOTON_DSA") != nullptr);
    }
    photon_compress_    = opt.photon_compress;
    photon_min_tokens_  = (enable_photon_dsa_ && opt.photon_min_tokens == 4096)
                            ? 2048
                            : std::max(1024, opt.photon_min_tokens);
    photon_head_tokens_ = std::max(64, opt.photon_head_tokens);
    photon_tail_tokens_ = std::max(64, opt.photon_tail_tokens);

    max_seq_len_ = fixed_frame_global_
        ? std::max(fixed_frame_cfg_.frame_cap(), (opt.max_seq_len > 0 ? opt.max_seq_len : 2097152))
        : std::min(opt.max_seq_len > 0 ? opt.max_seq_len : 32768, cfg_.context_length);
    max_seq_len_ = (max_seq_len_ + 31) & ~31;
    if (use_kvarn_global_) {
        if (const char* dt = std::getenv("NEFON_DOSA_TOPK"); dt && dt[0] != '\0') {
            dosa_topk_ = std::max(0, std::atoi(dt));
        } else if (max_seq_len_ > 32768) {
            // Auto-enable DoSA++ sparse global page selection above 32K context (256 pages = 32K active).
            // Lossless no-op while cur_pos <= 32K; set NEFON_DOSA_TOPK=0 to force dense global attention.
            dosa_topk_ = 256;
        }
        if (dosa_topk_ > 0) {
            fprintf(stderr, "[muse_glimmer] DoSA++ sparse global attention enabled (top_k=%d pages = %d tok, max_seq=%d)\n",
                    dosa_topk_, dosa_topk_ * MG_KV_PAGE_SIZE, max_seq_len_);
        }
    }
    int req_chunk = opt.prefill_chunk;
    if (req_chunk <= 0) {
        if (const char* env_pc = std::getenv("HF_PREFILL_CHUNK")) {
            req_chunk = std::atoi(env_pc);
        }
    }
    const int default_max_chunk = (enable_photon_ || is_exl3_) ? 2048 : 512;
    max_chunk_   = std::clamp(req_chunk > 0 ? req_chunk : default_max_chunk, 1, std::min(2048, max_seq_len_));
    // Default dense GGUF prefill chunks to 512 so BF16 activation + weight tiles fit in RDNA3
    // 96 MiB Infinity Cache and incremental chunks stay within DoSA++ prefill (M <= 512), while
    // keeping max_chunk_ for PHOTON layer-0 pooling. Explicit --prefill-chunk / HF_PREFILL_CHUNK overrides.
    dense_chunk_ = (req_chunk > 0 || is_exl3_) ? max_chunk_ : std::min(max_chunk_, 512);
    const int sw_base = (cfg_.sliding_window > 0) ? cfg_.sliding_window : 2048;
    // SWA ring capacity must be >= sliding_window + max_chunk_ (+ slack) so storing M <= max_chunk_
    // KV tokens before attention never overwrites tokens still inside query m=0's sliding window.
    swa_cap_     = std::min(sw_base + max_chunk_ + kSwaRingSlack, max_seq_len_);
    host_prefix_budget_bytes_ = opt.prefix_ring_bytes;
    if (const char* env_mb = std::getenv("NEFON_MUSE_HOST_PREFIX_MB"); env_mb && env_mb[0] != '\0') {
        host_prefix_budget_bytes_ = static_cast<size_t>(std::max(0LL, std::atoll(env_mb))) << 20;
    }
    if (host_prefix_budget_bytes_ > 0) {
        std::fprintf(stderr, "[MuseGlimmerEngine] Host-RAM prefix snapshot cache enabled (lazy budget=%.2f GiB)\n",
                     double(host_prefix_budget_bytes_) / (1024.0 * 1024.0 * 1024.0));
    }
    max_batch_slots_ = use_kvarn_global_ ? 1 : std::clamp(opt.max_batch_slots, 1, 32);
    if (!use_kvarn_global_) {
        if (const char* mb_env = std::getenv("NEFON_MUSE_MAX_BATCH")) {
            const int mb = std::atoi(mb_env);
            if (mb >= 1 && mb <= 32) max_batch_slots_ = mb;
        }
    }
    slot_pos_.assign(size_t(max_batch_slots_), 0);
    slot_logical_pos_.assign(size_t(max_batch_slots_), 0);
    slot_history_.assign(size_t(max_batch_slots_), {});
    slot_photon_l02_pos_.assign(size_t(max_batch_slots_), 0);
    slot_pinned_exact_ranges_.assign(size_t(max_batch_slots_), {});

    size_t weight_bytes = 0;
    if (is_exl3_) {
        for (const auto& kv : st.tensors()) {
            if (kv.first.rfind("model.vision_tower.", 0) == 0) continue;
            if (kv.first.size() >= 5 && kv.first.compare(kv.first.size() - 5, 5, ".mul1") == 0) continue;
            size_t sz = kv.second.nbytes;
            if (kv.first.find("norm.weight") != std::string::npos) {
                sz = size_t(cfg_.hidden_size) * sizeof(float);
            }
            weight_bytes += std::max<size_t>(sz, 4096) + 512;
        }
        weight_bytes += 2ULL * (size_t(cfg_.head_dim) * sizeof(float) + 512);
    } else {
        for (const auto& kv : gguf_.tensors()) {
            size_t sz = kv.second.nbytes;
            if (kv.second.type != uint32_t(GgmlType::F32) && kv.first.find("norm") != std::string::npos) {
                sz = size_t(cfg_.hidden_size) * sizeof(float);
            }
            weight_bytes += std::max<size_t>(sz, 4096) + 512;
        }
    }

    const size_t kv_dim = size_t(cfg_.kv_dim());
    const size_t kv_elem_bytes = kv_int8_ ? sizeof(int8_t) : sizeof(__half);
    const size_t kv_scale_extra = kv_int8_ ? (size_t(cfg_.num_kv_heads) * sizeof(float)) : 0ULL;
    const size_t swa_kv_bytes = 2ULL * size_t(max_batch_slots_) * size_t(std::max(1, cfg_.num_swa_layers)) *
                                size_t(swa_cap_) * kv_dim * sizeof(__half);

    const int H  = cfg_.hidden_size;
    const int FF = cfg_.intermediate_size;
    const int QD = cfg_.q_dim();
    const int KVD = cfg_.kv_dim();
    const int max_act = std::max({H, QD, FF});
    w_bf16_elems_ = is_exl3_ ? 0ULL : []() -> size_t {
        const char* e = std::getenv("NEFON_W_BF16_SCRATCH_MB");
        if (e && e[0]) return size_t(std::max(16, std::atoi(e))) << 19; // MiB -> BF16 elems
#if defined(__HIP_PLATFORM_AMD__)
#if defined(NEFON_HIP_ARCH_RDNA35) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
        return 8ULL << 20; // 16 MiB on RDNA3.5 UMA iGPUs
#else
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            const bool is_rdna35 = (std::strncmp(prop.gcnArchName, "gfx115", 6) == 0);
            if (prop.integrated == 0 && !is_rdna35 && prop.totalGlobalMem >= (16ULL << 30)) {
                return 32ULL << 20; // 64 MiB fits inside 96 MiB Infinity Cache (4 tiles vs 16)
            }
        }
        return 8ULL << 20;
#endif
#else
        return 32ULL << 20;
#endif
    }();

    const size_t partial_elems = 16ULL * size_t(cfg_.num_heads) * 32ULL * size_t(cfg_.head_dim + 2);
    const int logits_stride = std::max(cfg_.vocab_size, lm_head_rows);
    const size_t logits_elems = size_t(std::max(16, max_batch_slots_)) * size_t(logits_stride);
    const size_t exl3_scratch_bytes = is_exl3_
        ? ((64ULL << 20) + size_t(max_chunk_) * size_t(max_act) * sizeof(__half) + 4096ULL)
        : 0ULL;
    const size_t ggml_scratch_bytes = is_exl3_
        ? 0ULL
        : ((2ULL * size_t(max_chunk_) * size_t(max_act) + w_bf16_elems_) * sizeof(__nv_bfloat16) +
           2ULL * size_t(max_chunk_) * size_t(max_act) +
           4ULL * size_t(max_chunk_) * size_t(max_act / 32 + 1) * sizeof(float));
    max_pages_per_slot_ = fixed_frame_global_
        ? ((fixed_frame_cfg_.frame_cap() + MG_KV_PAGE_SIZE - 1) / MG_KV_PAGE_SIZE)
        : ((max_seq_len_ + MG_KV_PAGE_SIZE - 1) / MG_KV_PAGE_SIZE);
    const size_t dosa_scratch_bytes = (dosa_topk_ > 0)
        ? (size_t(max_pages_per_slot_) * (sizeof(int32_t) + sizeof(float)) + size_t(KVD) * sizeof(float) + 4096ULL)
        : 0ULL;
    const size_t kvarn_scratch_bytes = use_kvarn_global_
        ? (2ULL * size_t(std::max(1, cfg_.num_global_layers)) * size_t(MG_KV_PAGE_SIZE) * size_t(KVD) * sizeof(__half) +
           2ULL * size_t(max_chunk_) * size_t(KVD) * sizeof(__half) +
           size_t(cfg_.num_kv_heads) * size_t(MG_KV_PAGE_SIZE) * size_t(cfg_.head_dim) * sizeof(float) +
           dosa_scratch_bytes + 4096ULL)
        : 0ULL;
    const size_t ff_mass_bytes = fixed_frame_global_
        ? (size_t(max_batch_slots_) * size_t(std::max(1, cfg_.num_global_layers)) *
           size_t(cfg_.num_kv_heads) * size_t(fixed_frame_cfg_.gist_cap) * sizeof(float) + 4096ULL)
        : 0ULL;
    const size_t scratch_bytes =
        size_t(max_chunk_) * (3ULL * H + 3ULL * QD + 2ULL * KVD + 2ULL * FF) * sizeof(float) +
        (logits_elems + partial_elems) * sizeof(float) +
        size_t(max_chunk_ + 16) * sizeof(int32_t) +
        ggml_scratch_bytes +
        exl3_scratch_bytes +
        kvarn_scratch_bytes +
        ff_mass_bytes +
        (18ULL << 20);

    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    size_t free_mem = 0, total_mem = 0;
    HF_CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));

    const size_t kv_page_bytes = use_kvarn_global_
        ? (size_t(std::max(1, cfg_.num_global_layers)) *
           (size_t(cfg_.num_kv_heads) * size_t(kvarn_layout_.tile_bytes) +
            ((dosa_topk_ > 0) ? (size_t(KVD) * sizeof(__half)) : 0ULL)))
        : (2ULL * size_t(std::max(1, cfg_.num_global_layers)) *
           size_t(MG_KV_PAGE_SIZE) * (kv_dim * kv_elem_bytes + kv_scale_extra));
    const size_t page_table_bytes = size_t(max_batch_slots_) * size_t(max_pages_per_slot_) * sizeof(int32_t);
    size_t lora_bytes = 0;
    int lora_r = 0;
    float lora_eff_scale = 0.0f;
    if (!opt.lora_dir.empty() && opt.lora_scale != 0.0f) {
        std::ifstream lcfg(opt.lora_dir + "/adapter_config.json");
        if (!lcfg) throw std::runtime_error("MuseGlimmerEngine LoRA: missing adapter_config.json in " + opt.lora_dir);
        nlohmann::json lc = nlohmann::json::parse(lcfg);
        if (lc.value("use_dora", false)) {
            throw std::runtime_error("MuseGlimmerEngine LoRA: use_dora=true is not supported");
        }
        lora_r = lc.at("r").get<int>();
        const float alpha = lc.at("lora_alpha").get<float>();
        const bool rslora = lc.value("use_rslora", false);
        lora_eff_scale = opt.lora_scale * (rslora ? (alpha / std::sqrt(float(lora_r))) : (alpha / float(lora_r)));
        SafetensorsLoader lprobe;
        lprobe.open_files({opt.lora_dir + "/adapter_model.safetensors"});
        for (const auto& kv : lprobe.tensors()) {
            const size_t elems = kv.second.nbytes / (kv.second.dtype == "F32" ? 4 : 2);
            lora_bytes += elems * sizeof(float) + 256;
        }
        lora_bytes += size_t(max_chunk_) * size_t(lora_r) * sizeof(float) + 4096;
    }

    const size_t fixed_bytes = weight_bytes + swa_kv_bytes + scratch_bytes + page_table_bytes + lora_bytes;
    const size_t reserve_bytes = std::max<size_t>(opt.reserve_vram_mib, 256) << 20;
    const size_t avail_for_kv = (free_mem > fixed_bytes + reserve_bytes) ? (free_mem - fixed_bytes - reserve_bytes) : 0ULL;
    const size_t max_needed_pages = size_t(max_batch_slots_) * size_t(max_pages_per_slot_);
    size_t pool_pages = std::min(max_needed_pages, avail_for_kv / kv_page_bytes);
    if (const char* env_pages = std::getenv("NEFON_MUSE_KV_PAGES")) {
        const size_t p = size_t(std::max(1, std::atoi(env_pages)));
        pool_pages = std::min(max_needed_pages, p);
    }
    if (pool_pages < 16) {
        throw std::runtime_error("MuseGlimmerEngine: insufficient free VRAM for paged global KV pool");
    }
    num_global_pages_ = static_cast<int>(pool_pages);
    if (num_global_pages_ < max_pages_per_slot_) {
        max_seq_len_ = num_global_pages_ * MG_KV_PAGE_SIZE;
        max_pages_per_slot_ = num_global_pages_;
    }
    const size_t global_kv_bytes = size_t(num_global_pages_) * kv_page_bytes;

    const size_t arena_bytes =
        ((fixed_bytes + global_kv_bytes) + ((4ULL << 20) - 1)) & ~((4ULL << 20) - 1);

    std::fprintf(stderr,
                 "[MuseGlimmerEngine] Initializing '%s': %d layers (%d SWA-%d, %d global NoPE), H=%d, FF=%d, "
                 "HQ=%d, HKV=%d, D=%d, vocab=%d, max_seq=%d, global_pages=%d (%d tok, %.2f GiB), arena=%.2f GiB\n",
                 cfg_.name.c_str(), cfg_.num_layers, cfg_.num_swa_layers, swa_cap_, cfg_.num_global_layers,
                 H, FF, cfg_.num_heads, cfg_.num_kv_heads, cfg_.head_dim, cfg_.vocab_size,
                 max_seq_len_, num_global_pages_, num_global_pages_ * MG_KV_PAGE_SIZE,
                 double(global_kv_bytes) / (1024.0 * 1024.0 * 1024.0),
                 double(arena_bytes) / (1024.0 * 1024.0 * 1024.0));

    arena_.init(device_id_, arena_bytes);

    layers_.resize(size_t(cfg_.num_layers));
    int swa_ord = 0;
    int global_ord = 0;

    if (is_exl3_) {
        auto upload_st_raw = [&](const std::string& name, size_t expected_bytes) -> void* {
            const auto& info = st.get_info(name);
            if (expected_bytes > 0 && info.nbytes != expected_bytes) {
                throw std::runtime_error("MuseGlimmerEngine EXL3: size mismatch for " + name);
            }
            void* dst = arena_.alloc(info.nbytes, "mg_weight", 256);
            st.copy_to_gpu(name, dst, info.nbytes, stream_);
            return dst;
        };
        auto upload_st_f32_norm = [&](const std::string& name, size_t expected_elems, bool add_one) -> float* {
            const auto& info = st.get_info(name);
            std::vector<float> tmp(expected_elems);
            if (info.dtype == "F32") {
                std::memcpy(tmp.data(), st.raw_ptr(name), expected_elems * sizeof(float));
            } else if (info.dtype == "BF16") {
                const uint16_t* p = static_cast<const uint16_t*>(st.raw_ptr(name));
                for (size_t i = 0; i < expected_elems; ++i) {
                    uint32_t u = uint32_t(p[i]) << 16;
                    std::memcpy(&tmp[i], &u, 4);
                }
            } else if (info.dtype == "F16") {
                const __half* p = static_cast<const __half*>(st.raw_ptr(name));
                for (size_t i = 0; i < expected_elems; ++i) tmp[i] = __half2float(p[i]);
            } else {
                throw std::runtime_error("MuseGlimmerEngine EXL3: unsupported norm dtype " + info.dtype + " for " + name);
            }
            if (add_one) {
                for (size_t i = 0; i < expected_elems; ++i) tmp[i] += 1.0f;
            }
            float* dst = arena_.alloc_typed<float>(expected_elems, "mg_norm", 256);
            HF_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), expected_elems * sizeof(float), cudaMemcpyHostToDevice));
            return dst;
        };
        auto upload_st_exl3 = [&](const std::string& prefix, int in_feat, int out_feat_expected, bool allow_padded_out) -> QuantWeight {
            const auto& tinfo = st.get_info(prefix + ".trellis");
            if (tinfo.shape.size() != 3) {
                throw std::runtime_error("MuseGlimmerEngine EXL3: expected 3D trellis for " + prefix);
            }
            const int bits = static_cast<int>(tinfo.shape[2] / 16);
            const int actual_in = static_cast<int>(tinfo.shape[0] * 16);
            const int actual_out = static_cast<int>(tinfo.shape[1] * 16);
            if (actual_in != in_feat || (!allow_padded_out && actual_out != out_feat_expected) ||
                (allow_padded_out && actual_out < out_feat_expected)) {
                throw std::runtime_error("MuseGlimmerEngine EXL3: shape mismatch for " + prefix);
            }
            const uint32_t mul1 = *static_cast<const uint32_t*>(st.raw_ptr(prefix + ".mul1"));
            if (mul1 != 0x83DCD12Du) {
                throw std::runtime_error("MuseGlimmerEngine EXL3: unsupported mul1 codebook in " + prefix);
            }
            QuantWeight qw;
            qw.is_exl3 = true;
            qw.rows = actual_out;
            qw.cols = actual_in;
            qw.exl3.trellis = static_cast<const uint16_t*>(upload_st_raw(prefix + ".trellis", 0));
            qw.exl3.suh     = static_cast<const half*>(upload_st_raw(prefix + ".suh", size_t(actual_in) * sizeof(half)));
            qw.exl3.svh     = static_cast<const half*>(upload_st_raw(prefix + ".svh", size_t(actual_out) * sizeof(half)));
            qw.exl3.in_features  = actual_in;
            qw.exl3.out_features = actual_out;
            qw.exl3.bits         = bits;
            return qw;
        };

        void* emb_ptr = upload_st_raw("model.language_model.embed_tokens.weight", size_t(cfg_.vocab_size) * size_t(H) * 2ULL);
        w_embd_     = QuantWeight{emb_ptr, uint32_t(GgmlType::BF16), cfg_.vocab_size, H};
        w_output_   = upload_st_exl3("lm_head", H, cfg_.vocab_size, true);
        w_out_norm_ = upload_st_f32_norm("model.language_model.norm.weight", size_t(H), false);

        std::vector<float> qn_host(size_t(cfg_.head_dim), cfg_.qk_scale_factor);
        std::vector<float> kn_host(size_t(cfg_.head_dim), 1.0f);
        float* d_const_q_norm = arena_.alloc_typed<float>(size_t(cfg_.head_dim), "mg_qnorm_const", 256);
        float* d_const_k_norm = arena_.alloc_typed<float>(size_t(cfg_.head_dim), "mg_knorm_const", 256);
        HF_CUDA_CHECK(cudaMemcpy(d_const_q_norm, qn_host.data(), size_t(cfg_.head_dim) * sizeof(float), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_const_k_norm, kn_host.data(), size_t(cfg_.head_dim) * sizeof(float), cudaMemcpyHostToDevice));

        for (int l = 0; l < cfg_.num_layers; ++l) {
            auto& lw = layers_[size_t(l)];
            const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
            lw.is_swa = cfg_.is_swa(l);
            lw.cache_ord = lw.is_swa ? swa_ord++ : global_ord++;

            lw.attn_norm      = upload_st_f32_norm(p + "input_layernorm.weight", size_t(H), true);
            lw.post_attn_norm = upload_st_f32_norm(p + "post_attention_layernorm.weight", size_t(H), true);
            lw.ffn_norm       = upload_st_f32_norm(p + "pre_feedforward_layernorm.weight", size_t(H), true);
            lw.post_ffw_norm  = upload_st_f32_norm(p + "post_feedforward_layernorm.weight", size_t(H), true);
            lw.q_norm = st.has_tensor(p + "self_attn.q_norm.weight")
                            ? upload_st_f32_norm(p + "self_attn.q_norm.weight", size_t(cfg_.head_dim), false)
                            : d_const_q_norm;
            lw.k_norm = st.has_tensor(p + "self_attn.k_norm.weight")
                            ? upload_st_f32_norm(p + "self_attn.k_norm.weight", size_t(cfg_.head_dim), false)
                            : d_const_k_norm;

            lw.wq       = upload_st_exl3(p + "self_attn.q_proj", H, QD, false);
            lw.wk       = upload_st_exl3(p + "self_attn.k_proj", H, KVD, false);
            lw.wv       = upload_st_exl3(p + "self_attn.v_proj", H, KVD, false);
            lw.wgate    = upload_st_exl3(p + "self_attn.gate_proj", H, QD, false);
            lw.wo       = upload_st_exl3(p + "self_attn.o_proj", QD, H, false);
            lw.ffn_gate = upload_st_exl3(p + "mlp.gate_proj", H, FF, false);
            lw.ffn_up   = upload_st_exl3(p + "mlp.up_proj", H, FF, false);
            lw.ffn_down = upload_st_exl3(p + "mlp.down_proj", FF, H, false);
        }
    } else {
        w_embd_     = upload_tensor("token_embd.weight", cfg_.vocab_size, H);
        w_output_   = gguf_.has_tensor("output.weight")
                          ? upload_tensor("output.weight", cfg_.vocab_size, H)
                          : w_embd_;
        w_out_norm_ = upload_f32_required("output_norm.weight", size_t(H));

        for (int l = 0; l < cfg_.num_layers; ++l) {
            auto& lw = layers_[size_t(l)];
            const std::string p = "blk." + std::to_string(l) + ".";
            lw.is_swa = cfg_.is_swa(l);
            lw.cache_ord = lw.is_swa ? swa_ord++ : global_ord++;

            lw.attn_norm      = upload_f32_required(p + "attn_norm.weight", size_t(H));
            lw.post_attn_norm = upload_f32_required(p + "post_attention_norm.weight", size_t(H));
            lw.ffn_norm       = upload_f32_required(p + "ffn_norm.weight", size_t(H));
            lw.post_ffw_norm  = upload_f32_required(p + "post_ffw_norm.weight", size_t(H));
            lw.q_norm         = upload_f32_required(p + "attn_q_norm.weight", size_t(cfg_.head_dim));
            lw.k_norm         = upload_f32_required(p + "attn_k_norm.weight", size_t(cfg_.head_dim));

            lw.wq       = upload_tensor(p + "attn_q.weight", QD, H);
            lw.wk       = upload_tensor(p + "attn_k.weight", KVD, H);
            lw.wv       = upload_tensor(p + "attn_v.weight", KVD, H);
            lw.wgate    = upload_tensor(p + "attn_gate.weight", QD, H);
            lw.wo       = upload_tensor(p + "attn_output.weight", H, QD);
            lw.ffn_gate = upload_tensor(p + "ffn_gate.weight", FF, H);
            lw.ffn_up   = upload_tensor(p + "ffn_up.weight", FF, H);
            lw.ffn_down = upload_tensor(p + "ffn_down.weight", H, FF);
        }
    }

    const size_t global_pool_tokens = size_t(num_global_pages_) * size_t(MG_KV_PAGE_SIZE);
    d_swa_k_cache_ = arena_.alloc_typed<__half>(size_t(max_batch_slots_) * size_t(std::max(1, cfg_.num_swa_layers)) * size_t(swa_cap_) * kv_dim, "mg_swa_k", 256);
    d_swa_v_cache_ = arena_.alloc_typed<__half>(size_t(max_batch_slots_) * size_t(std::max(1, cfg_.num_swa_layers)) * size_t(swa_cap_) * kv_dim, "mg_swa_v", 256);
    if (kv_int8_) {
        if (use_kvarn_global_) {
            const size_t n_glob = size_t(std::max(1, cfg_.num_global_layers));
            d_global_kvarn_tiles_  = arena_.alloc_typed<uint8_t>(n_glob * size_t(num_global_pages_) * size_t(cfg_.num_kv_heads) * size_t(kvarn_layout_.tile_bytes), "mg_glob_kvarn", 256);
            d_global_kvarn_tail_k_ = arena_.alloc_typed<__half>(n_glob * size_t(MG_KV_PAGE_SIZE) * kv_dim, "mg_glob_tail_k", 256);
            d_global_kvarn_tail_v_ = arena_.alloc_typed<__half>(n_glob * size_t(MG_KV_PAGE_SIZE) * kv_dim, "mg_glob_tail_v", 256);
            d_kvarn_kv_f16_        = arena_.alloc_typed<__half>(2ULL * size_t(max_chunk_) * kv_dim, "mg_kvarn_kv16", 256);
            d_kvarn_rot_scratch_   = arena_.alloc_typed<float>(size_t(cfg_.num_kv_heads) * size_t(MG_KV_PAGE_SIZE) * size_t(cfg_.head_dim), "mg_kvarn_rot", 256);
            if (dosa_topk_ > 0) {
                d_global_kvarn_page_keys_ = arena_.alloc_typed<__half>(n_glob * size_t(num_global_pages_) * kv_dim, "mg_dosa_pkeys", 256);
                d_dosa_page_table_        = arena_.alloc_typed<int32_t>(size_t(max_pages_per_slot_), "mg_dosa_pt", 256);
                d_dosa_scores_            = arena_.alloc_typed<float>(size_t(max_pages_per_slot_), "mg_dosa_scores", 256);
                d_dosa_q_fold_            = arena_.alloc_typed<float>(kv_dim, "mg_dosa_qfold", 256);
                d_dosa_eff_past_len_      = arena_.alloc_typed<int32_t>(1, "mg_dosa_epast", 256);
            }
        } else {
            d_global_k_cache_i8_ = arena_.alloc_typed<int8_t>(size_t(std::max(1, cfg_.num_global_layers)) * global_pool_tokens * kv_dim, "mg_glob_k_i8", 256);
            d_global_v_cache_i8_ = arena_.alloc_typed<int8_t>(size_t(std::max(1, cfg_.num_global_layers)) * global_pool_tokens * kv_dim, "mg_glob_v_i8", 256);
            d_global_k_scale_    = arena_.alloc_typed<float>(size_t(std::max(1, cfg_.num_global_layers)) * global_pool_tokens * size_t(cfg_.num_kv_heads), "mg_glob_ks", 256);
            d_global_v_scale_    = arena_.alloc_typed<float>(size_t(std::max(1, cfg_.num_global_layers)) * global_pool_tokens * size_t(cfg_.num_kv_heads), "mg_glob_vs", 256);
        }
    } else {
        d_global_k_cache_ = arena_.alloc_typed<__half>(size_t(std::max(1, cfg_.num_global_layers)) * global_pool_tokens * kv_dim, "mg_glob_k", 256);
        d_global_v_cache_ = arena_.alloc_typed<__half>(size_t(std::max(1, cfg_.num_global_layers)) * global_pool_tokens * kv_dim, "mg_glob_v", 256);
    }
    d_global_page_table_ = arena_.alloc_typed<int32_t>(size_t(max_batch_slots_) * size_t(max_pages_per_slot_), "mg_glob_pt", 256);
    slot_page_tables_.assign(size_t(max_batch_slots_), {});
    global_bias_cap_ = global_pool_tokens;
    d_global_kv_logit_bias_ = arena_.alloc_typed<float>(global_bias_cap_, "mg_glob_bias", 256);
    HF_CUDA_CHECK(cudaMemsetAsync(d_global_kv_logit_bias_, 0, global_bias_cap_ * sizeof(float), stream_));
    slot_has_photon_bias_.assign(size_t(max_batch_slots_), 0u);
    if (fixed_frame_global_) {
        const size_t mass_elems = size_t(max_batch_slots_) * size_t(std::max(1, cfg_.num_global_layers)) *
                                  size_t(cfg_.num_kv_heads) * size_t(fixed_frame_cfg_.gist_cap);
        d_ff_gist_mass_ = arena_.alloc_typed<float>(mass_elems, "mg_ff_mass", 256);
        hf::fixed_frame::launch_fixed_frame_init_mass(d_ff_gist_mass_, static_cast<int>(mass_elems), stream_);
        std::fprintf(stderr,
            "[MuseGlimmerEngine] Opt-in O(1) Fixed-Frame NoPE KV enabled: frame=%d [anchor=%d|gist=%d|recalled=%d|bridge=%d|window=%d], %.1f MiB/slot x %d slots\n",
            fixed_frame_cfg_.frame_cap(), fixed_frame_cfg_.anchor_cap, fixed_frame_cfg_.gist_cap,
            fixed_frame_cfg_.recalled_cap, fixed_frame_cfg_.bridge_cap, fixed_frame_cfg_.window_cap,
            double(hf::fixed_frame::FixedFrameConfig::bytes_per_slot(
                std::max(1, cfg_.num_global_layers), cfg_.num_kv_heads, cfg_.head_dim, fixed_frame_cfg_, 2)) / (1024.0 * 1024.0),
            max_batch_slots_);
    }

    d_tok_ids_      = arena_.alloc_typed<int32_t>(size_t(max_chunk_), "mg_tok", 256);
    d_argmax_       = arena_.alloc_typed<int32_t>(32, "mg_argmax", 256);
    d_topk_ids_     = arena_.alloc_typed<int32_t>(16ULL * 64ULL, "mg_topk_ids", 256);
    d_topk_vals_    = arena_.alloc_typed<float>(16ULL * 64ULL, "mg_topk_vals", 256);
    d_cur_pos_      = arena_.alloc_typed<int32_t>(1, "mg_curpos", 256);
    d_tree_mask_    = arena_.alloc_typed<uint32_t>(16, "mg_tmask", 256);
    d_tree_depth_   = arena_.alloc_typed<int32_t>(16, "mg_tdepth", 256);
    d_tree_slots_   = arena_.alloc_typed<int32_t>(16, "mg_tslots", 256);
    d_batch_slots_  = arena_.alloc_typed<int32_t>(32, "mg_bslots", 256);
    d_batch_pos_    = arena_.alloc_typed<int32_t>(32, "mg_bpos", 256);
    d_attn_partial_ = arena_.alloc_typed<float>(16ULL * size_t(cfg_.num_heads) * 32ULL * size_t(cfg_.head_dim + 2), "mg_partial", 256);
    d_x_            = arena_.alloc_typed<float>(size_t(max_chunk_) * size_t(H), "mg_x", 256);
    d_x_norm_   = arena_.alloc_typed<float>(size_t(max_chunk_) * size_t(H), "mg_xnorm", 256);
    d_res_      = arena_.alloc_typed<float>(size_t(max_chunk_) * size_t(H), "mg_res", 256);
    d_q_        = arena_.alloc_typed<float>(size_t(max_chunk_) * size_t(QD), "mg_q", 256);
    d_gate_     = arena_.alloc_typed<float>(size_t(max_chunk_) * size_t(QD), "mg_gate", 256);
    d_attn_out_ = arena_.alloc_typed<float>(size_t(max_chunk_) * size_t(QD), "mg_aout", 256);
    d_k_        = arena_.alloc_typed<float>(size_t(max_chunk_) * size_t(KVD), "mg_k", 256);
    d_v_        = arena_.alloc_typed<float>(size_t(max_chunk_) * size_t(KVD), "mg_v", 256);
    d_ffn_gate_ = arena_.alloc_typed<float>(size_t(max_chunk_) * size_t(FF), "mg_fgate", 256);
    d_ffn_up_   = arena_.alloc_typed<float>(size_t(max_chunk_) * size_t(FF), "mg_fup", 256);
    d_logits_   = arena_.alloc_typed<float>(logits_elems, "mg_logits", 256);

    if (is_exl3_) {
        d_exl3_x_f16_   = arena_.alloc_typed<__half>(size_t(max_chunk_) * size_t(max_act), "mg_exl3_xf16", 256);
        d_exl3_scratch_ = arena_.alloc(64ULL << 20, "mg_exl3_scratch", 256);
    } else {
        d_x_bf16_   = arena_.alloc_typed<__nv_bfloat16>(size_t(max_chunk_) * size_t(max_act), "mg_xbf16", 256);
        d_y_bf16_   = arena_.alloc_typed<__nv_bfloat16>(size_t(max_chunk_) * size_t(max_act), "mg_ybf16", 256);
        d_w_bf16_   = arena_.alloc_typed<__nv_bfloat16>(w_bf16_elems_, "mg_wbf16", 256);
        d_x_i8_     = arena_.alloc_typed<int8_t>(size_t(max_chunk_) * size_t(max_act), "mg_xi8", 256);
        d_y_i8_     = arena_.alloc_typed<int8_t>(size_t(max_chunk_) * size_t(max_act), "mg_yi8", 256);
        d_x_scale_  = arena_.alloc_typed<float>(size_t(max_chunk_) * size_t(max_act / 32 + 1), "mg_xs", 256);
        d_x_sum_    = arena_.alloc_typed<float>(size_t(max_chunk_) * size_t(max_act / 32 + 1), "mg_xsum", 256);
        d_y_scale_  = arena_.alloc_typed<float>(size_t(max_chunk_) * size_t(max_act / 32 + 1), "mg_ys", 256);
        d_y_sum_    = arena_.alloc_typed<float>(size_t(max_chunk_) * size_t(max_act / 32 + 1), "mg_ysum", 256);
    }

    if (lora_r > 0) {
        lora_rank_ = lora_r;
        d_lora_tmp_ = arena_.alloc_typed<float>(size_t(max_chunk_) * size_t(lora_r), "mg_loratmp", 256);
        SafetensorsLoader lloader;
        lloader.open_files({opt.lora_dir + "/adapter_model.safetensors"});
        auto upload_lora_f32 = [&](const std::string& name, size_t expected_elems) -> float* {
            if (!lloader.has_tensor(name)) return nullptr;
            const auto& info = lloader.get_info(name);
            const size_t elems = info.nbytes / (info.dtype == "F32" ? 4 : 2);
            if (elems != expected_elems) return nullptr;
            std::vector<float> host_f32(elems);
            if (info.dtype == "F32") {
                std::memcpy(host_f32.data(), lloader.raw_ptr(name), info.nbytes);
            } else if (info.dtype == "BF16") {
                const uint16_t* p = reinterpret_cast<const uint16_t*>(lloader.raw_ptr(name));
                for (size_t i = 0; i < elems; ++i) {
                    uint32_t u = uint32_t(p[i]) << 16;
                    std::memcpy(&host_f32[i], &u, 4);
                }
            } else if (info.dtype == "F16") {
                const __half* p = reinterpret_cast<const __half*>(lloader.raw_ptr(name));
                for (size_t i = 0; i < elems; ++i) host_f32[i] = __half2float(p[i]);
            }
            float* d_dst = arena_.alloc_typed<float>(elems, "mg_lora", 256);
            HF_CUDA_CHECK(cudaMemcpyAsync(d_dst, host_f32.data(), elems * sizeof(float), cudaMemcpyHostToDevice, stream_));
            return d_dst;
        };
        auto find_lora = [&](int l, const char* proj, int out_d, int in_d) -> LoraProj {
            LoraProj lp;
            const std::string s1 = "base_model.model.model.layers." + std::to_string(l) + ".self_attn." + proj;
            const std::string s2 = "base_model.model.model.layers." + std::to_string(l) + ".mlp." + proj;
            for (const auto& base : {s1, s2}) {
                float* a = upload_lora_f32(base + ".lora_A.weight", size_t(lora_r) * size_t(in_d));
                float* b = upload_lora_f32(base + ".lora_B.weight", size_t(out_d) * size_t(lora_r));
                if (a && b) { lp.A = a; lp.B = b; lp.rank = lora_r; lp.scale = lora_eff_scale; break; }
            }
            return lp;
        };
        for (int l = 0; l < cfg_.num_layers; ++l) {
            auto& lw = layers_[size_t(l)];
            lw.lora_q    = find_lora(l, "q_proj", QD, H);
            lw.lora_k    = find_lora(l, "k_proj", KVD, H);
            lw.lora_v    = find_lora(l, "v_proj", KVD, H);
            lw.lora_o    = find_lora(l, "o_proj", H, QD);
            lw.lora_gate = find_lora(l, "gate_proj", FF, H);
            lw.lora_up   = find_lora(l, "up_proj", FF, H);
            lw.lora_down = find_lora(l, "down_proj", H, FF);
        }
        std::fprintf(stderr, "[MuseGlimmerEngine] Loaded PEFT LoRA r=%d eff_scale=%.4f from '%s'\n",
                     lora_r, lora_eff_scale, opt.lora_dir.c_str());
    }

    if (!is_exl3_ && ggml_q::has_fused_moe_wmma() && std::getenv("NEFON_NO_Q4K_T16") == nullptr) {
        auto try_repack = [&](QuantWeight& w, bool kmaj) {
            if (w.is_exl3 || w.ptr == nullptr || w.type != uint32_t(GgmlType::Q4_K) ||
                (w.rows & 15) != 0 || (w.cols & 255) != 0) return;
            const size_t rb = size_t(w.cols >> 8) * 144ULL;
            int chunk_rows = std::max(16, int((w_bf16_elems_ * sizeof(__nv_bfloat16)) / rb) & ~15);
            if (kmaj) {
                if (chunk_rows < 1024 && w.rows > chunk_rows) return;
                chunk_rows = std::min(1024, chunk_rows & ~1023);
                if (chunk_rows == 0) chunk_rows = w.rows;
            }
            for (int r0 = 0; r0 < w.rows; r0 += chunk_rows) {
                const int nr = std::min(chunk_rows, w.rows - r0);
                uint8_t* p = static_cast<uint8_t*>(w.ptr) + size_t(r0) * rb;
                HF_CUDA_CHECK(cudaMemcpyAsync(d_w_bf16_, p, size_t(nr) * rb, cudaMemcpyDeviceToDevice, stream_));
                if (!ggml_q::launch_ggml_q4k_repack_t16(d_w_bf16_, p, nr, w.cols, stream_, kmaj)) return;
            }
            w.is_q4k_t16 = true;
            w.is_q4k_t16_kmaj = kmaj;
        };
        const bool use_kmaj = (std::getenv("NEFON_NO_Q4K_KMAJ") == nullptr);
        for (auto& lw : layers_) {
            try_repack(lw.wq, use_kmaj);
            try_repack(lw.wgate, use_kmaj);
            try_repack(lw.wk, use_kmaj);
            try_repack(lw.wv, use_kmaj);
            try_repack(lw.wo, use_kmaj);
            try_repack(lw.ffn_gate, use_kmaj);
            try_repack(lw.ffn_up, use_kmaj);
            try_repack(lw.ffn_down, use_kmaj);
        }
        if (std::getenv("NEFON_NO_EMBD_T16") == nullptr) {
            try_repack(w_embd_, use_kmaj);
            if (w_output_.ptr == w_embd_.ptr) {
                w_output_.is_q4k_t16 = w_embd_.is_q4k_t16;
                w_output_.is_q4k_t16_kmaj = w_embd_.is_q4k_t16_kmaj;
            } else {
                try_repack(w_output_, use_kmaj);
            }
        }
    }
    if (!is_exl3_ && ggml_q::has_fused_moe_wmma() &&
        std::getenv("NEFON_NO_IQ_T32") == nullptr && std::getenv("NEFON_NO_Q8IN") == nullptr) {
        int repacked_iq_t32 = 0;
        auto try_repack_iq_t32 = [&](QuantWeight& w) {
            if (w.is_exl3 || w.is_q4k_t16 || w.ptr == nullptr ||
                w.type == uint32_t(GgmlType::Q4_K) ||
                !ggml_q::supports_iq_linear_q8_in(w.type) ||
                w.rows < 128 || (w.rows & 31) != 0 || (w.cols & 255) != 0) {
                return;
            }
            const size_t rb = ggml_q::row_bytes(w.type, w.cols);
            const int chunk_rows = 256;
            std::vector<uint8_t> h_src(size_t(chunk_rows) * rb);
            std::vector<uint8_t> h_dst(size_t(chunk_rows) * rb);
            for (int r0 = 0; r0 < w.rows; r0 += chunk_rows) {
                const int nr = std::min(chunk_rows, w.rows - r0);
                const size_t bytes = size_t(nr) * rb;
                uint8_t* p = static_cast<uint8_t*>(w.ptr) + size_t(r0) * rb;
                HF_CUDA_CHECK(cudaMemcpy(h_src.data(), p, bytes, cudaMemcpyDeviceToHost));
                ggml_q::repack_iq_to_t32_cpu(w.type, h_src.data(), h_dst.data(), nr, w.cols);
                HF_CUDA_CHECK(cudaMemcpy(p, h_dst.data(), bytes, cudaMemcpyHostToDevice));
            }
            w.is_iq_t32 = true;
            ++repacked_iq_t32;
        };
        for (auto& lw : layers_) {
            try_repack_iq_t32(lw.wq);
            try_repack_iq_t32(lw.wgate);
            try_repack_iq_t32(lw.wk);
            try_repack_iq_t32(lw.wv);
            try_repack_iq_t32(lw.wo);
            try_repack_iq_t32(lw.ffn_gate);
            try_repack_iq_t32(lw.ffn_up);
            try_repack_iq_t32(lw.ffn_down);
        }
        if (w_output_.ptr != w_embd_.ptr) {
            try_repack_iq_t32(w_output_);
        }
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
        // Discrete RDNA3/4 GPUs (non-UMA, >= 32 CUs) benefit from dense_chunk=1024 when scratch capacity
        // already allows it (e.g. photon/photon-dsa max_chunk_=2048): 2x fewer weight reads per prompt.
        if (repacked_iq_t32 > 0 && req_chunk <= 0 && max_chunk_ >= 1024 &&
            std::getenv("NEFON_NO_IQ_CHUNK1024") == nullptr &&
            std::getenv("NEFON_NO_IQ_WMMA_PREFILL") == nullptr) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, device_id_) == cudaSuccess &&
                prop.integrated == 0 && prop.multiProcessorCount >= 32) {
                dense_chunk_ = std::min(max_chunk_, 1024);
                std::fprintf(stderr,
                    "[MuseGlimmerEngine] Discrete RDNA3/4 IQ_T32 prefill: dense_chunk=%d (repacked=%d, CUs=%d)\n",
                    dense_chunk_, repacked_iq_t32, prop.multiProcessorCount);
            }
        }
#endif
    }

    arena_.freeze();
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
    initialized_ = true;
    reset();
}

int MuseGlimmerEngine::total_kv_capacity_tokens() const {
    return num_global_pages_ * MG_KV_PAGE_SIZE;
}

bool MuseGlimmerEngine::can_allocate_tokens(int total_tokens) const {
    if (total_tokens <= 0) return true;
    const int needed_pages = (total_tokens + MG_KV_PAGE_SIZE - 1) / MG_KV_PAGE_SIZE;
    return static_cast<int>(free_global_pages_.size()) >= needed_pages;
}

void MuseGlimmerEngine::ensure_slot_pages(int slot_id, int needed_tokens) {
    if (slot_id < 0 || slot_id >= max_batch_slots_) {
        throw std::runtime_error("MuseGlimmerEngine::ensure_slot_pages: invalid slot");
    }
    if (needed_tokens <= 0) return;
    const size_t needed_pages = size_t((needed_tokens + MG_KV_PAGE_SIZE - 1) / MG_KV_PAGE_SIZE);
    auto& pt = slot_page_tables_[size_t(slot_id)];
    if (pt.size() >= needed_pages) return;
    if (fixed_frame_global_) {
        // Each slot owns a dedicated contiguous slice `[slot * max_pages_per_slot_, (slot + 1) * max_pages_per_slot_)`.
        const size_t need = std::min(needed_pages, size_t(max_pages_per_slot_));
        if (pt.size() < need) {
            const size_t old_count = pt.size();
            const int32_t base_pid = slot_id * max_pages_per_slot_;
            for (size_t i = old_count; i < need; ++i) {
                const int32_t pid = base_pid + static_cast<int32_t>(i);
                pt.push_back(pid);
                if (pid >= 0 && pid < num_global_pages_) {
                    if (d_global_kv_logit_bias_ && size_t(pid + 1) * size_t(MG_KV_PAGE_SIZE) <= global_bias_cap_) {
                        HF_CUDA_CHECK(cudaMemsetAsync(
                            d_global_kv_logit_bias_ + size_t(pid) * size_t(MG_KV_PAGE_SIZE), 0,
                            size_t(MG_KV_PAGE_SIZE) * sizeof(float), stream_));
                    }
                }
            }
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_global_page_table_ + size_t(slot_id) * size_t(max_pages_per_slot_) + old_count,
                pt.data() + old_count,
                (need - old_count) * sizeof(int32_t),
                cudaMemcpyHostToDevice,
                stream_));
        }
        return;
    }
    if (needed_pages > size_t(max_pages_per_slot_)) {
        throw std::runtime_error("MuseGlimmerEngine: sequence exceeds max_seq_len");
    }
    const size_t add_count = needed_pages - pt.size();
    if (free_global_pages_.size() < add_count) {
        throw std::runtime_error("MuseGlimmerEngine: global KV page pool exhausted");
    }
    const size_t old_count = pt.size();
    for (size_t i = 0; i < add_count; ++i) {
        const int32_t pid = free_global_pages_.back();
        free_global_pages_.pop_back();
        if (pid >= 0 && pid < num_global_pages_ &&
            d_global_kv_logit_bias_ && size_t(pid + 1) * size_t(MG_KV_PAGE_SIZE) <= global_bias_cap_) {
            HF_CUDA_CHECK(cudaMemsetAsync(
                d_global_kv_logit_bias_ + size_t(pid) * size_t(MG_KV_PAGE_SIZE), 0,
                size_t(MG_KV_PAGE_SIZE) * sizeof(float), stream_));
        }
        pt.push_back(pid);
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(
        d_global_page_table_ + size_t(slot_id) * size_t(max_pages_per_slot_) + old_count,
        pt.data() + old_count,
        add_count * sizeof(int32_t),
        cudaMemcpyHostToDevice,
        stream_));
}

int MuseGlimmerEngine::estimate_prefill_kv_tokens(int num_tokens) const {
    if (num_tokens <= 0) return 0;
    if (!enable_photon_ || num_tokens < photon_min_tokens_) return num_tokens;
    const int C = (photon_compress_ >= 2) ? photon_compress_
                : ((num_tokens >= 32768) ? 32 : ((num_tokens >= 16384) ? 16 : ((num_tokens >= 4096) ? 8 : 4)));
    const int cap_ht = (num_tokens >= 16384) ? 256 : ((num_tokens < 4096) ? 128 : 256);
    const int head = std::min(std::min(photon_head_tokens_, cap_ht), num_tokens);
    const int tail = std::min(std::min(photon_tail_tokens_, cap_ht), num_tokens - head);
    const int mid_raw = num_tokens - head - tail;
    const int mid_aligned = (mid_raw / C) * C;
    const int rem_tail = num_tokens - head - mid_aligned;
    const int max_salient = enable_photon_dsa_ ? std::min(mid_aligned, std::max(4, 512 / C) * C) : 0;
    return head + max_salient + (mid_aligned - max_salient) / C + rem_tail;
}

void MuseGlimmerEngine::reset() {
    cur_pos_ = 0;
    last_prefill_compressed_from_ = -1;
    history_ids_.clear();
    swa_ckpt_pos_ = 0;
    swa_ckpt_raw_pos_ = 0;
    swa_ckpts_.clear();
    std::fill(slot_pos_.begin(), slot_pos_.end(), 0);
    std::fill(slot_logical_pos_.begin(), slot_logical_pos_.end(), 0);
    for (auto& h : slot_history_) h.clear();
    std::fill(slot_photon_l02_pos_.begin(), slot_photon_l02_pos_.end(), 0);
    std::fill(slot_has_photon_bias_.begin(), slot_has_photon_bias_.end(), 0u);
    if (d_global_kv_logit_bias_ && global_bias_cap_ > 0) {
        HF_CUDA_CHECK(cudaMemsetAsync(d_global_kv_logit_bias_, 0, global_bias_cap_ * sizeof(float), stream_));
    }
    if (fixed_frame_global_ && d_ff_gist_mass_) {
        const int total_wells = max_batch_slots_ * std::max(1, cfg_.num_global_layers) *
                                cfg_.num_kv_heads * fixed_frame_cfg_.gist_cap;
        hf::fixed_frame::launch_fixed_frame_init_mass(d_ff_gist_mass_, total_wells, stream_);
    }
    for (auto& pt : slot_page_tables_) pt.clear();
    free_global_pages_.resize(size_t(num_global_pages_));
    for (int i = 0; i < num_global_pages_; ++i) {
        free_global_pages_[size_t(i)] = num_global_pages_ - 1 - i;
    }
}

void MuseGlimmerEngine::reset_slot(int slot) {
    if (slot < 0 || slot >= max_batch_slots_) {
        throw std::runtime_error("MuseGlimmerEngine::reset_slot: invalid slot");
    }
    slot_pos_[size_t(slot)] = 0;
    if (size_t(slot) < slot_logical_pos_.size()) slot_logical_pos_[size_t(slot)] = 0;
    slot_history_[size_t(slot)].clear();
    slot_photon_l02_pos_[size_t(slot)] = 0;
    if (slot < static_cast<int>(slot_has_photon_bias_.size())) {
        slot_has_photon_bias_[size_t(slot)] = 0u;
    }
    if (fixed_frame_global_ && d_ff_gist_mass_) {
        const int wells_per_slot = std::max(1, cfg_.num_global_layers) * cfg_.num_kv_heads * fixed_frame_cfg_.gist_cap;
        hf::fixed_frame::launch_fixed_frame_init_mass(
            d_ff_gist_mass_ + size_t(slot) * size_t(wells_per_slot), wells_per_slot, stream_);
    }
    auto& pt = slot_page_tables_[size_t(slot)];
    while (!pt.empty()) {
        free_global_pages_.push_back(pt.back());
        pt.pop_back();
    }
    if (slot == 0) {
        cur_pos_ = 0;
    last_prefill_compressed_from_ = -1;
        history_ids_.clear();
        swa_ckpt_pos_ = 0;
        swa_ckpt_raw_pos_ = 0;
        swa_ckpts_.clear();
    }
}

void MuseGlimmerEngine::swa_slot0_copy(bool to_host, std::vector<uint8_t>& buf) {
    const int n_swa = std::max(1, cfg_.num_swa_layers);
    const int KVD = cfg_.kv_dim();
    const int hkv = cfg_.num_kv_heads;
    const size_t swa_layer_stride = size_t(max_batch_slots_) * size_t(swa_cap_) * size_t(KVD);
    const size_t swa_s_stride = size_t(max_batch_slots_) * size_t(swa_cap_) * size_t(hkv);
    const size_t kv_bytes = size_t(swa_cap_) * size_t(KVD) * sizeof(__half);
    const size_t per_layer = 2 * kv_bytes;
    if (to_host) buf.resize(size_t(n_swa) * per_layer);

    const auto kind = to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
    size_t off = 0;
    for (int s = 0; s < n_swa; ++s) {
        void* k_dev = d_swa_k_cache_ + size_t(s) * swa_layer_stride;
        void* v_dev = d_swa_v_cache_ + size_t(s) * swa_layer_stride;
        HF_CUDA_CHECK(cudaMemcpyAsync(to_host ? (void*)(buf.data() + off) : k_dev, to_host ? k_dev : (void*)(buf.data() + off), kv_bytes, kind, stream_)); off += kv_bytes;
        HF_CUDA_CHECK(cudaMemcpyAsync(to_host ? (void*)(buf.data() + off) : v_dev, to_host ? v_dev : (void*)(buf.data() + off), kv_bytes, kind, stream_)); off += kv_bytes;
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void MuseGlimmerEngine::save_prefill_checkpoint() {
    if (!initialized_) return;
    const int pos = cur_pos_;
    const int raw_pos = static_cast<int>(history_ids_.size());
    if (pos < 128) {
        swa_ckpt_pos_ = 0;
        swa_ckpt_raw_pos_ = 0;
        return;
    }
    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    swa_slot0_copy(true, swa_ckpt_buf_);
    swa_ckpt_pos_ = pos;
    swa_ckpt_raw_pos_ = raw_pos;
    // Also retain up to kMaxSwaCheckpoints distinct checkpoints (>32 tokens apart)
    // so short branch rewinds (e.g. tool-retry / aborted sub-turn) hit SWA ckpt.
    if (!swa_ckpts_.empty() && std::abs(swa_ckpts_.back().pos - pos) <= 32) {
        swa_ckpts_.back().pos = pos;
        swa_ckpts_.back().raw_pos = raw_pos;
        swa_ckpts_.back().buf = swa_ckpt_buf_;
    } else {
        if (static_cast<int>(swa_ckpts_.size()) >= kMaxSwaCheckpoints) {
            swa_ckpts_.erase(swa_ckpts_.begin());
        }
        SwaCheckpoint ck;
        ck.pos = pos;
        ck.raw_pos = raw_pos;
        ck.buf = swa_ckpt_buf_;
        swa_ckpts_.push_back(std::move(ck));
    }
}

bool MuseGlimmerEngine::try_reuse_prefix_slot(int slot, int new_raw_pos) {
    if (slot < 0 || slot >= max_batch_slots_) return false;
    const int cur = (slot == 0) ? cur_pos_ : slot_pos_[size_t(slot)];
    const int cur_raw = (slot == 0) ? static_cast<int>(history_ids_.size())
                                    : static_cast<int>(slot_history_[size_t(slot)].size());
    if (new_raw_pos < 0 || new_raw_pos > cur_raw) return false;
    const int trim = cur_raw - new_raw_pos;
    const int new_pos = cur - trim;
    if (slot == 0 && last_prefill_compressed_from_ >= 0 && new_raw_pos <= last_prefill_compressed_from_) {
        last_prefill_compressed_from_ = -1;
    }
    if (use_kvarn_global_ && (new_pos & 127) != 0 && (cur >> 7) != (new_pos >> 7)) {
        return false;
    }
    if (new_pos < 0 || new_pos > cur) return false;
    const int slack = swa_slack();
    bool ok = (new_pos == cur || cur <= swa_cap_ || (cur - new_pos) <= slack);
    bool need_swa_restore = false;
    std::vector<uint8_t>* restore_buf = nullptr;
    if (!ok && slot == 0 && swa_ckpt_pos_ > 0 && new_pos <= swa_ckpt_pos_ && (swa_ckpt_pos_ - new_pos) <= slack) {
        ok = true;
        need_swa_restore = true;
        restore_buf = &swa_ckpt_buf_;
    }
    if (!ok && slot == 0 && !swa_ckpts_.empty()) {
        for (int ci = static_cast<int>(swa_ckpts_.size()) - 1; ci >= 0; --ci) {
            const auto& ck = swa_ckpts_[size_t(ci)];
            if (ck.pos > 0 && new_pos <= ck.pos && (ck.pos - new_pos) <= slack) {
                ok = true;
                need_swa_restore = true;
                restore_buf = &swa_ckpts_[size_t(ci)].buf;
                break;
            }
        }
    }
    if (ok) {
        if (need_swa_restore && restore_buf != nullptr) {
            swa_slot0_copy(false, *restore_buf);
        }
        if (slot == 0) {
            while (!swa_ckpts_.empty() && swa_ckpts_.back().pos > new_pos + slack) {
                swa_ckpts_.pop_back();
            }
        }
        slot_pos_[size_t(slot)] = new_pos;
        if (slot == 0) {
            cur_pos_ = new_pos;
            if (history_ids_.size() > size_t(new_raw_pos)) history_ids_.resize(size_t(new_raw_pos));
        }
        if (slot_history_[size_t(slot)].size() > size_t(new_raw_pos)) {
            slot_history_[size_t(slot)].resize(size_t(new_raw_pos));
        }
        const size_t keep_pages = size_t((new_pos + MG_KV_PAGE_SIZE - 1) / MG_KV_PAGE_SIZE);
        auto& pt = slot_page_tables_[size_t(slot)];
        while (pt.size() > keep_pages) {
            free_global_pages_.push_back(pt.back());
            pt.pop_back();
        }
        return true;
    }
    if (const char* pd = std::getenv("NEFON_PREFIX_DIFF_LOG"); pd && pd[0] != '\0' && std::atoi(pd) != 0) {
        std::fprintf(stderr,
            "[PrefixReuseFail] slot=%d cur=%d cur_raw=%d new_raw=%d new_pos=%d swa_ckpt=%d swa_ckpt_raw=%d\n",
            slot, cur, cur_raw, new_raw_pos, new_pos, swa_ckpt_pos_, swa_ckpt_raw_pos_);
    }
    reset_slot(slot);
    return false;
}

bool MuseGlimmerEngine::can_reuse_prefix(int new_raw_pos) const {
    const int cur = cur_pos_;
    const int cur_raw = static_cast<int>(history_ids_.size());
    if (new_raw_pos < 0 || new_raw_pos > cur_raw) return false;
    const int trim = cur_raw - new_raw_pos;
    const int new_pos = cur - trim;
    if (use_kvarn_global_ && (new_pos & 127) != 0 && (cur >> 7) != (new_pos >> 7)) {
        return false;
    }
    if (new_pos < 0 || new_pos > cur) return false;
    const int slack = std::max(32, swa_cap_ - ((cfg_.sliding_window > 0) ? cfg_.sliding_window : 2048));
    if (new_pos == cur || cur <= swa_cap_ || (cur - new_pos) <= slack) return true;
    if (swa_ckpt_pos_ > 0 && new_pos <= swa_ckpt_pos_ && (swa_ckpt_pos_ - new_pos) <= slack) return true;
    for (int ci = static_cast<int>(swa_ckpts_.size()) - 1; ci >= 0; --ci) {
        const auto& ck = swa_ckpts_[size_t(ci)];
        if (ck.pos > 0 && new_pos <= ck.pos && (ck.pos - new_pos) <= slack) return true;
    }
    return false;
}

bool MuseGlimmerEngine::try_reuse_prefix(int new_pos) {
    return try_reuse_prefix_slot(0, new_pos);
}

void MuseGlimmerEngine::clear_host_prefix_cache() {
    host_prefix_cache_.clear();
    host_prefix_used_bytes_.store(0, std::memory_order_relaxed);
    host_prefix_count_.store(0, std::memory_order_relaxed);
}

bool MuseGlimmerEngine::stash_active_prefix(
    const std::vector<uint8_t>* df2_kv, int df2_pos,
    const std::vector<uint8_t>* df2_ckpt_kv, int df2_ckpt_pos,
    uint64_t protect_snap_id)
{
    if (!initialized_ || host_prefix_budget_bytes_ == 0 || cur_pos_ < 512 || history_ids_.empty()) {
        return false;
    }
    HF_CUDA_CHECK(cudaSetDevice(device_id_));

    const int cpos = cur_pos_;
    const int n_swa = std::max(1, cfg_.num_swa_layers);
    const int n_glob = std::max(1, cfg_.num_global_layers);
    const int KVD = cfg_.kv_dim();
    const int hkv = cfg_.num_kv_heads;
    const int needed_pages = (cpos + MG_KV_PAGE_SIZE - 1) / MG_KV_PAGE_SIZE;
    const int n_pages = std::min(static_cast<int>(slot_page_tables_[0].size()), needed_pages);
    const int tail_toks = use_kvarn_global_ ? (cpos & 127) : 0;
    const size_t swa_bytes = size_t(n_swa) * 2ULL * size_t(swa_cap_) * size_t(KVD) * sizeof(__half);
    const int swa_slack_toks = std::max(32, swa_cap_ - ((cfg_.sliding_window > 0) ? cfg_.sliding_window : 2048));
    const bool keep_ckpt = (swa_ckpt_pos_ > 0 && !swa_ckpt_buf_.empty() &&
                            swa_ckpt_buf_.size() == swa_bytes &&
                            (cpos - swa_ckpt_pos_) > swa_slack_toks);
    size_t glob_bytes = 0;
    size_t tail_bytes = 0;
    size_t pkey_bytes = 0;
    if (use_kvarn_global_) {
        const size_t tile_stride = size_t(hkv) * size_t(kvarn_layout_.tile_bytes);
        glob_bytes = size_t(n_glob) * size_t(n_pages) * tile_stride;
        if (tail_toks > 0) tail_bytes = size_t(n_glob) * 2ULL * size_t(tail_toks) * size_t(KVD) * sizeof(__half);
        if (d_global_kvarn_page_keys_ != nullptr && n_pages > 0) {
            pkey_bytes = size_t(n_glob) * size_t(n_pages) * size_t(KVD) * sizeof(__half);
        }
    } else if (kv_int8_) {
        const size_t per_page = 2ULL * size_t(MG_KV_PAGE_SIZE) * (size_t(KVD) + size_t(hkv) * sizeof(float));
        glob_bytes = size_t(n_glob) * size_t(n_pages) * per_page;
    } else {
        const size_t per_page = 2ULL * size_t(MG_KV_PAGE_SIZE) * size_t(KVD) * sizeof(__half);
        glob_bytes = size_t(n_glob) * size_t(n_pages) * per_page;
    }
    const size_t est_bytes =
        history_ids_.size() * sizeof(int64_t) +
        swa_bytes + (keep_ckpt ? swa_bytes : 0ULL) +
        glob_bytes + tail_bytes + pkey_bytes +
        (df2_kv ? df2_kv->size() : 0ULL) +
        (df2_ckpt_kv ? df2_ckpt_kv->size() : 0ULL);
    if (est_bytes > host_prefix_budget_bytes_) {
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    HostPrefixSnapshot snap;
    snap.id = host_prefix_next_id_++;
    snap.last_use_seq = ++host_prefix_use_seq_;
    snap.cur_pos = cpos;
    snap.last_prefill_compressed_from = last_prefill_compressed_from_;
    snap.n_pages = n_pages;
    snap.history_ids = history_ids_;
    if (keep_ckpt) {
        snap.swa_ckpt_pos = swa_ckpt_pos_;
        snap.swa_ckpt_raw_pos = swa_ckpt_raw_pos_;
        snap.swa_ckpt_kv = swa_ckpt_buf_;
    }

    // Copy SWA ring (async) + Global KV pages/tail/page_keys (async), then single sync.
    snap.swa_kv.resize(swa_bytes);
    {
        const size_t swa_layer_stride = size_t(max_batch_slots_) * size_t(swa_cap_) * size_t(KVD);
        const size_t kv_bytes = size_t(swa_cap_) * size_t(KVD) * sizeof(__half);
        size_t off = 0;
        for (int s = 0; s < n_swa; ++s) {
            HF_CUDA_CHECK(cudaMemcpyAsync(snap.swa_kv.data() + off,
                d_swa_k_cache_ + size_t(s) * swa_layer_stride, kv_bytes, cudaMemcpyDeviceToHost, stream_));
            off += kv_bytes;
            HF_CUDA_CHECK(cudaMemcpyAsync(snap.swa_kv.data() + off,
                d_swa_v_cache_ + size_t(s) * swa_layer_stride, kv_bytes, cudaMemcpyDeviceToHost, stream_));
            off += kv_bytes;
        }
    }
    if (glob_bytes > 0) snap.global_kv.resize(glob_bytes);
    if (tail_bytes > 0) snap.global_tail.resize(tail_bytes);
    if (pkey_bytes > 0) snap.global_page_keys.resize(pkey_bytes);

    if (n_pages > 0 || tail_toks > 0) {
        const size_t glob_pool_toks = size_t(num_global_pages_) * size_t(MG_KV_PAGE_SIZE);
        const size_t glob_layer_stride = glob_pool_toks * size_t(KVD);
        const size_t glob_s_stride = glob_pool_toks * size_t(hkv);
        size_t g_off = 0, t_off = 0, pk_off = 0;
        for (int g = 0; g < n_glob; ++g) {
            if (use_kvarn_global_) {
                const size_t tile_stride = size_t(hkv) * size_t(kvarn_layout_.tile_bytes);
                const size_t layer_tile_stride = size_t(num_global_pages_) * tile_stride;
                const size_t pk_bytes_per_page = size_t(KVD) * sizeof(__half);
                for (int p = 0; p < n_pages; ++p) {
                    const int32_t pid = slot_page_tables_[0][size_t(p)];
                    HF_CUDA_CHECK(cudaMemcpyAsync(snap.global_kv.data() + g_off,
                        d_global_kvarn_tiles_ + size_t(g) * layer_tile_stride + size_t(pid) * tile_stride,
                        tile_stride, cudaMemcpyDeviceToHost, stream_));
                    g_off += tile_stride;
                    if (pkey_bytes > 0) {
                        HF_CUDA_CHECK(cudaMemcpyAsync(snap.global_page_keys.data() + pk_off,
                            d_global_kvarn_page_keys_ + (size_t(g) * size_t(num_global_pages_) + size_t(pid)) * size_t(KVD),
                            pk_bytes_per_page, cudaMemcpyDeviceToHost, stream_));
                        pk_off += pk_bytes_per_page;
                    }
                }
                if (tail_toks > 0) {
                    const size_t tb = size_t(tail_toks) * size_t(KVD) * sizeof(__half);
                    const size_t tail_layer_stride = size_t(MG_KV_PAGE_SIZE) * size_t(KVD);
                    HF_CUDA_CHECK(cudaMemcpyAsync(snap.global_tail.data() + t_off,
                        d_global_kvarn_tail_k_ + size_t(g) * tail_layer_stride, tb, cudaMemcpyDeviceToHost, stream_));
                    t_off += tb;
                    HF_CUDA_CHECK(cudaMemcpyAsync(snap.global_tail.data() + t_off,
                        d_global_kvarn_tail_v_ + size_t(g) * tail_layer_stride, tb, cudaMemcpyDeviceToHost, stream_));
                    t_off += tb;
                }
            } else {
                for (int p = 0; p < n_pages; ++p) {
                    const int32_t pid = slot_page_tables_[0][size_t(p)];
                    const size_t tok_off = size_t(pid) * size_t(MG_KV_PAGE_SIZE);
                    if (kv_int8_) {
                        const size_t nb = size_t(MG_KV_PAGE_SIZE) * size_t(KVD);
                        const size_t sb = size_t(MG_KV_PAGE_SIZE) * size_t(hkv) * sizeof(float);
                        HF_CUDA_CHECK(cudaMemcpyAsync(snap.global_kv.data() + g_off,
                            d_global_k_cache_i8_ + size_t(g) * glob_layer_stride + tok_off * size_t(KVD),
                            nb, cudaMemcpyDeviceToHost, stream_)); g_off += nb;
                        HF_CUDA_CHECK(cudaMemcpyAsync(snap.global_kv.data() + g_off,
                            d_global_v_cache_i8_ + size_t(g) * glob_layer_stride + tok_off * size_t(KVD),
                            nb, cudaMemcpyDeviceToHost, stream_)); g_off += nb;
                        HF_CUDA_CHECK(cudaMemcpyAsync(snap.global_kv.data() + g_off,
                            d_global_k_scale_ + size_t(g) * glob_s_stride + tok_off * size_t(hkv),
                            sb, cudaMemcpyDeviceToHost, stream_)); g_off += sb;
                        HF_CUDA_CHECK(cudaMemcpyAsync(snap.global_kv.data() + g_off,
                            d_global_v_scale_ + size_t(g) * glob_s_stride + tok_off * size_t(hkv),
                            sb, cudaMemcpyDeviceToHost, stream_)); g_off += sb;
                    } else {
                        const size_t nb = size_t(MG_KV_PAGE_SIZE) * size_t(KVD) * sizeof(__half);
                        HF_CUDA_CHECK(cudaMemcpyAsync(snap.global_kv.data() + g_off,
                            d_global_k_cache_ + size_t(g) * glob_layer_stride + tok_off * size_t(KVD),
                            nb, cudaMemcpyDeviceToHost, stream_)); g_off += nb;
                        HF_CUDA_CHECK(cudaMemcpyAsync(snap.global_kv.data() + g_off,
                            d_global_v_cache_ + size_t(g) * glob_layer_stride + tok_off * size_t(KVD),
                            nb, cudaMemcpyDeviceToHost, stream_)); g_off += nb;
                    }
                }
            }
        }
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));

    if (df2_kv != nullptr && !df2_kv->empty() && df2_pos > 0) {
        snap.df2_pos = df2_pos;
        snap.df2_kv = *df2_kv;
    }
    if (df2_ckpt_kv != nullptr && !df2_ckpt_kv->empty() && df2_ckpt_pos > 0) {
        snap.df2_ckpt_pos = df2_ckpt_pos;
        snap.df2_ckpt_kv = *df2_ckpt_kv;
    }

    // Deduplicate against an older snapshot of the same conversation thread (never replace protect_snap_id).
    size_t protected_bytes = 0;
    std::vector<const std::vector<int64_t>*> existing_hists;
    std::vector<size_t> hist_to_cache_idx;
    existing_hists.reserve(host_prefix_cache_.size());
    hist_to_cache_idx.reserve(host_prefix_cache_.size());
    for (size_t i = 0; i < host_prefix_cache_.size(); ++i) {
        if (protect_snap_id != 0 && host_prefix_cache_[i].id == protect_snap_id) {
            protected_bytes = host_prefix_cache_[i].approx_bytes();
            continue;
        }
        existing_hists.push_back(&host_prefix_cache_[i].history_ids);
        hist_to_cache_idx.push_back(i);
    }
    const size_t dup_sub = hf::find_superseded_host_prefix(existing_hists, snap.history_ids, 512);
    size_t used_now = host_prefix_used_bytes_.load(std::memory_order_relaxed);
    if (dup_sub != static_cast<size_t>(-1)) {
        const size_t dup_idx = hist_to_cache_idx[dup_sub];
        used_now -= host_prefix_cache_[dup_idx].approx_bytes();
        host_prefix_cache_.erase(host_prefix_cache_.begin() + static_cast<ptrdiff_t>(dup_idx));
    }

    // Allow transient headroom for protect_snap_id because the caller is about to pop it via restore_host_prefix().
    const size_t effective_budget = host_prefix_budget_bytes_ + protected_bytes;
    const size_t new_bytes = snap.approx_bytes();
    while (!host_prefix_cache_.empty() && used_now + new_bytes > effective_budget) {
        std::vector<hf::HostPrefixMeta> metas;
        std::vector<size_t> meta_to_cache_idx;
        metas.reserve(host_prefix_cache_.size());
        meta_to_cache_idx.reserve(host_prefix_cache_.size());
        for (size_t i = 0; i < host_prefix_cache_.size(); ++i) {
            const auto& e = host_prefix_cache_[i];
            if (protect_snap_id != 0 && e.id == protect_snap_id) continue;
            metas.push_back(hf::HostPrefixMeta{e.id, e.last_use_seq, e.cur_pos, e.approx_bytes()});
            meta_to_cache_idx.push_back(i);
        }
        const size_t victim_sub = hf::select_host_prefix_eviction_victim(metas);
        if (victim_sub == static_cast<size_t>(-1)) break;
        const size_t victim = meta_to_cache_idx[victim_sub];
        used_now -= host_prefix_cache_[victim].approx_bytes();
        host_prefix_cache_.erase(host_prefix_cache_.begin() + static_cast<ptrdiff_t>(victim));
    }
    if (used_now + new_bytes > effective_budget) {
        host_prefix_used_bytes_.store(used_now, std::memory_order_relaxed);
        host_prefix_count_.store(host_prefix_cache_.size(), std::memory_order_relaxed);
        return false;
    }

    used_now += new_bytes;
    host_prefix_cache_.push_back(std::move(snap));
    host_prefix_used_bytes_.store(used_now, std::memory_order_relaxed);
    host_prefix_count_.store(host_prefix_cache_.size(), std::memory_order_relaxed);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
        "[MuseGlimmerEngine] Stashed host prefix snapshot #%llu (%d tok, %zu raw, %.1f MiB in %.1f ms; cache=%zu entries, %.1f/%.1f MiB)\n",
        static_cast<unsigned long long>(host_prefix_cache_.back().id), cpos,
        host_prefix_cache_.back().history_ids.size(),
        double(new_bytes) / (1024.0 * 1024.0), ms,
        host_prefix_cache_.size(),
        double(used_now) / (1024.0 * 1024.0),
        double(host_prefix_budget_bytes_) / (1024.0 * 1024.0));
    return true;
}

bool MuseGlimmerEngine::find_best_host_prefix(
    const std::vector<int64_t>& prompt_ids, size_t min_lcp,
    uint64_t& out_snap_id, size_t& out_raw_lcp) const
{
    out_snap_id = 0;
    out_raw_lcp = 0;
    if (!initialized_ || host_prefix_cache_.empty() || prompt_ids.size() <= 1) {
        return false;
    }
    const size_t max_allowed = prompt_ids.size() - 1;
    size_t best_lcp = 0;
    uint64_t best_id = 0;
    for (const auto& e : host_prefix_cache_) {
        size_t lcp = hf::compute_token_lcp(e.history_ids, prompt_ids);
        if (lcp > max_allowed) lcp = max_allowed;
        if (lcp >= min_lcp && lcp > best_lcp) {
            best_lcp = lcp;
            best_id = e.id;
        }
    }
    if (best_id == 0) return false;
    out_snap_id = best_id;
    out_raw_lcp = best_lcp;
    return true;
}

bool MuseGlimmerEngine::restore_host_prefix(
    uint64_t snap_id,
    std::vector<uint8_t>* out_df2_kv, int* out_df2_pos,
    std::vector<uint8_t>* out_df2_ckpt_kv, int* out_df2_ckpt_pos)
{
    if (!initialized_ || snap_id == 0) return false;
    size_t idx = static_cast<size_t>(-1);
    for (size_t i = 0; i < host_prefix_cache_.size(); ++i) {
        if (host_prefix_cache_[i].id == snap_id) {
            idx = i;
            break;
        }
    }
    if (idx == static_cast<size_t>(-1)) return false;

    const auto t0 = std::chrono::steady_clock::now();
    HostPrefixSnapshot snap = std::move(host_prefix_cache_[idx]);
    const size_t used_after = host_prefix_used_bytes_.load(std::memory_order_relaxed) - snap.approx_bytes();
    host_prefix_cache_.erase(host_prefix_cache_.begin() + static_cast<ptrdiff_t>(idx));
    host_prefix_used_bytes_.store(used_after, std::memory_order_relaxed);
    host_prefix_count_.store(host_prefix_cache_.size(), std::memory_order_relaxed);

    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    reset();
    if (snap.cur_pos < 0 || snap.cur_pos > max_seq_len_) return false;
    ensure_slot_pages(0, snap.cur_pos);
    if (static_cast<int>(slot_page_tables_[0].size()) < snap.n_pages) {
        reset();
        return false;
    }

    const int n_swa = std::max(1, cfg_.num_swa_layers);
    const int n_glob = std::max(1, cfg_.num_global_layers);
    const int KVD = cfg_.kv_dim();
    const int hkv = cfg_.num_kv_heads;
    const int tail_toks = use_kvarn_global_ ? (snap.cur_pos & 127) : 0;

    {
        const size_t swa_layer_stride = size_t(max_batch_slots_) * size_t(swa_cap_) * size_t(KVD);
        const size_t kv_bytes = size_t(swa_cap_) * size_t(KVD) * sizeof(__half);
        size_t off = 0;
        for (int s = 0; s < n_swa; ++s) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_swa_k_cache_ + size_t(s) * swa_layer_stride, snap.swa_kv.data() + off,
                kv_bytes, cudaMemcpyHostToDevice, stream_));
            off += kv_bytes;
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_swa_v_cache_ + size_t(s) * swa_layer_stride, snap.swa_kv.data() + off,
                kv_bytes, cudaMemcpyHostToDevice, stream_));
            off += kv_bytes;
        }
    }

    if (snap.n_pages > 0 || tail_toks > 0) {
        const size_t glob_pool_toks = size_t(num_global_pages_) * size_t(MG_KV_PAGE_SIZE);
        const size_t glob_layer_stride = glob_pool_toks * size_t(KVD);
        const size_t glob_s_stride = glob_pool_toks * size_t(hkv);
        const bool restore_pkeys = (use_kvarn_global_ && d_global_kvarn_page_keys_ != nullptr &&
                                    snap.n_pages > 0 &&
                                    snap.global_page_keys.size() == size_t(n_glob) * size_t(snap.n_pages) * size_t(KVD) * sizeof(__half));
        const size_t pk_bytes_per_page = size_t(KVD) * sizeof(__half);
        size_t g_off = 0, t_off = 0, pk_off = 0;
        for (int g = 0; g < n_glob; ++g) {
            if (use_kvarn_global_) {
                const size_t tile_stride = size_t(hkv) * size_t(kvarn_layout_.tile_bytes);
                const size_t layer_tile_stride = size_t(num_global_pages_) * tile_stride;
                for (int p = 0; p < snap.n_pages; ++p) {
                    const int32_t pid = slot_page_tables_[0][size_t(p)];
                    HF_CUDA_CHECK(cudaMemcpyAsync(
                        d_global_kvarn_tiles_ + size_t(g) * layer_tile_stride + size_t(pid) * tile_stride,
                        snap.global_kv.data() + g_off, tile_stride, cudaMemcpyHostToDevice, stream_));
                    g_off += tile_stride;
                    if (restore_pkeys) {
                        HF_CUDA_CHECK(cudaMemcpyAsync(
                            d_global_kvarn_page_keys_ + (size_t(g) * size_t(num_global_pages_) + size_t(pid)) * size_t(KVD),
                            snap.global_page_keys.data() + pk_off, pk_bytes_per_page, cudaMemcpyHostToDevice, stream_));
                        pk_off += pk_bytes_per_page;
                    }
                }
                if (tail_toks > 0 && !snap.global_tail.empty()) {
                    const size_t tb = size_t(tail_toks) * size_t(KVD) * sizeof(__half);
                    const size_t tail_layer_stride = size_t(MG_KV_PAGE_SIZE) * size_t(KVD);
                    HF_CUDA_CHECK(cudaMemcpyAsync(
                        d_global_kvarn_tail_k_ + size_t(g) * tail_layer_stride,
                        snap.global_tail.data() + t_off, tb, cudaMemcpyHostToDevice, stream_));
                    t_off += tb;
                    HF_CUDA_CHECK(cudaMemcpyAsync(
                        d_global_kvarn_tail_v_ + size_t(g) * tail_layer_stride,
                        snap.global_tail.data() + t_off, tb, cudaMemcpyHostToDevice, stream_));
                    t_off += tb;
                }
            } else {
                for (int p = 0; p < snap.n_pages; ++p) {
                    const size_t tok_off = size_t(slot_page_tables_[0][size_t(p)]) * size_t(MG_KV_PAGE_SIZE);
                    if (kv_int8_) {
                        const size_t nb = size_t(MG_KV_PAGE_SIZE) * size_t(KVD);
                        const size_t sb = size_t(MG_KV_PAGE_SIZE) * size_t(hkv) * sizeof(float);
                        HF_CUDA_CHECK(cudaMemcpyAsync(
                            d_global_k_cache_i8_ + size_t(g) * glob_layer_stride + tok_off * size_t(KVD),
                            snap.global_kv.data() + g_off, nb, cudaMemcpyHostToDevice, stream_)); g_off += nb;
                        HF_CUDA_CHECK(cudaMemcpyAsync(
                            d_global_v_cache_i8_ + size_t(g) * glob_layer_stride + tok_off * size_t(KVD),
                            snap.global_kv.data() + g_off, nb, cudaMemcpyHostToDevice, stream_)); g_off += nb;
                        HF_CUDA_CHECK(cudaMemcpyAsync(
                            d_global_k_scale_ + size_t(g) * glob_s_stride + tok_off * size_t(hkv),
                            snap.global_kv.data() + g_off, sb, cudaMemcpyHostToDevice, stream_)); g_off += sb;
                        HF_CUDA_CHECK(cudaMemcpyAsync(
                            d_global_v_scale_ + size_t(g) * glob_s_stride + tok_off * size_t(hkv),
                            snap.global_kv.data() + g_off, sb, cudaMemcpyHostToDevice, stream_)); g_off += sb;
                    } else {
                        const size_t nb = size_t(MG_KV_PAGE_SIZE) * size_t(KVD) * sizeof(__half);
                        HF_CUDA_CHECK(cudaMemcpyAsync(
                            d_global_k_cache_ + size_t(g) * glob_layer_stride + tok_off * size_t(KVD),
                            snap.global_kv.data() + g_off, nb, cudaMemcpyHostToDevice, stream_)); g_off += nb;
                        HF_CUDA_CHECK(cudaMemcpyAsync(
                            d_global_v_cache_ + size_t(g) * glob_layer_stride + tok_off * size_t(KVD),
                            snap.global_kv.data() + g_off, nb, cudaMemcpyHostToDevice, stream_)); g_off += nb;
                    }
                }
            }
        }
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));

    cur_pos_ = snap.cur_pos;
    slot_pos_[0] = snap.cur_pos;
    last_prefill_compressed_from_ = snap.last_prefill_compressed_from;
    history_ids_ = std::move(snap.history_ids);
    slot_history_[0] = history_ids_;
    swa_ckpts_.clear();
    if (!snap.swa_ckpt_kv.empty() && snap.swa_ckpt_pos > 0) {
        swa_ckpt_pos_ = snap.swa_ckpt_pos;
        swa_ckpt_raw_pos_ = snap.swa_ckpt_raw_pos;
        swa_ckpt_buf_ = std::move(snap.swa_ckpt_kv);
        SwaCheckpoint ck;
        ck.pos = swa_ckpt_pos_;
        ck.raw_pos = swa_ckpt_raw_pos_;
        ck.buf = swa_ckpt_buf_;
        swa_ckpts_.push_back(std::move(ck));
    } else {
        swa_ckpt_pos_ = cur_pos_;
        swa_ckpt_raw_pos_ = static_cast<int>(history_ids_.size());
        swa_ckpt_buf_ = std::move(snap.swa_kv);
        SwaCheckpoint ck;
        ck.pos = swa_ckpt_pos_;
        ck.raw_pos = swa_ckpt_raw_pos_;
        ck.buf = swa_ckpt_buf_;
        swa_ckpts_.push_back(std::move(ck));
    }

    if (out_df2_kv && out_df2_pos) {
        *out_df2_kv = std::move(snap.df2_kv);
        *out_df2_pos = snap.df2_pos;
    }
    if (out_df2_ckpt_kv && out_df2_ckpt_pos) {
        *out_df2_ckpt_kv = std::move(snap.df2_ckpt_kv);
        *out_df2_ckpt_pos = snap.df2_ckpt_pos;
    }

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
        "[MuseGlimmerEngine] Restored host prefix snapshot #%llu (%d tok, %zu raw in %.1f ms; cache=%zu entries)\n",
        static_cast<unsigned long long>(snap.id), cur_pos_, history_ids_.size(), ms, host_prefix_cache_.size());
    return true;
}

bool MuseGlimmerEngine::save_session(const std::string& path) const {
    if (!initialized_ || path.empty()) return false;
    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;

    const uint32_t magic = 0x4D475331u; // "MGS1"
    const int32_t kv_i8 = use_kvarn_global_ ? (2 + static_cast<int32_t>(kvarn_mode_)) : (kv_int8_ ? 1 : 0);
    const int32_t n_swa = std::max(1, cfg_.num_swa_layers);
    const int32_t n_glob = std::max(1, cfg_.num_global_layers);
    const int32_t hkv = cfg_.num_kv_heads;
    const int32_t hd = cfg_.head_dim;
    const int32_t n_pages = static_cast<int32_t>(slot_page_tables_[0].size());
    const uint64_t hist_len = static_cast<uint64_t>(history_ids_.size());
    const int32_t cpos = cur_pos_;
    const int32_t scap = swa_cap_;

    auto wr = [&](const void* p, size_t b) { f.write(reinterpret_cast<const char*>(p), std::streamsize(b)); };
    wr(&magic, 4); wr(&cpos, 4); wr(&scap, 4); wr(&kv_i8, 4);
    wr(&n_swa, 4); wr(&n_glob, 4); wr(&hkv, 4); wr(&hd, 4);
    wr(&n_pages, 4); wr(&hist_len, 8);
    if (hist_len > 0) wr(history_ids_.data(), hist_len * sizeof(int64_t));

    const int KVD = cfg_.kv_dim();
    const int swa_toks = std::min(cpos, scap);
    if (swa_toks > 0) {
        const size_t swa_layer_stride = size_t(max_batch_slots_) * size_t(scap) * size_t(KVD);
        const size_t swa_s_stride = size_t(max_batch_slots_) * size_t(scap) * size_t(hkv);
        std::vector<uint8_t> buf;
        for (int s = 0; s < n_swa; ++s) {
            const size_t nb = size_t(swa_toks) * size_t(KVD) * sizeof(__half);
            buf.resize(nb);
            HF_CUDA_CHECK(cudaMemcpy(buf.data(), d_swa_k_cache_ + size_t(s) * swa_layer_stride, nb, cudaMemcpyDeviceToHost));
            wr(buf.data(), nb);
            HF_CUDA_CHECK(cudaMemcpy(buf.data(), d_swa_v_cache_ + size_t(s) * swa_layer_stride, nb, cudaMemcpyDeviceToHost));
            wr(buf.data(), nb);
        }
    }
    if (n_pages > 0 || (use_kvarn_global_ && (cpos & 127) > 0)) {
        const size_t glob_pool_toks = size_t(num_global_pages_) * size_t(MG_KV_PAGE_SIZE);
        const size_t glob_layer_stride = glob_pool_toks * size_t(KVD);
        const size_t glob_s_stride = glob_pool_toks * size_t(hkv);
        std::vector<uint8_t> buf;
        for (int g = 0; g < n_glob; ++g) {
            if (use_kvarn_global_) {
                const size_t tile_stride = size_t(hkv) * size_t(kvarn_layout_.tile_bytes);
                const size_t layer_tile_stride = size_t(num_global_pages_) * tile_stride;
                buf.resize(tile_stride);
                for (int32_t pid : slot_page_tables_[0]) {
                    HF_CUDA_CHECK(cudaMemcpy(buf.data(), d_global_kvarn_tiles_ + size_t(g) * layer_tile_stride + size_t(pid) * tile_stride, tile_stride, cudaMemcpyDeviceToHost));
                    wr(buf.data(), tile_stride);
                }
                const int tail_toks = cpos & 127;
                if (tail_toks > 0) {
                    const size_t tail_bytes = size_t(tail_toks) * size_t(KVD) * sizeof(__half);
                    const size_t tail_layer_stride = size_t(MG_KV_PAGE_SIZE) * size_t(KVD);
                    buf.resize(tail_bytes);
                    HF_CUDA_CHECK(cudaMemcpy(buf.data(), d_global_kvarn_tail_k_ + size_t(g) * tail_layer_stride, tail_bytes, cudaMemcpyDeviceToHost));
                    wr(buf.data(), tail_bytes);
                    HF_CUDA_CHECK(cudaMemcpy(buf.data(), d_global_kvarn_tail_v_ + size_t(g) * tail_layer_stride, tail_bytes, cudaMemcpyDeviceToHost));
                    wr(buf.data(), tail_bytes);
                }
                continue;
            }
            for (int32_t pid : slot_page_tables_[0]) {
                const size_t tok_off = size_t(pid) * size_t(MG_KV_PAGE_SIZE);
                if (kv_int8_) {
                    const size_t nb = size_t(MG_KV_PAGE_SIZE) * size_t(KVD);
                    buf.resize(nb);
                    HF_CUDA_CHECK(cudaMemcpy(buf.data(), d_global_k_cache_i8_ + size_t(g) * glob_layer_stride + tok_off * size_t(KVD), nb, cudaMemcpyDeviceToHost));
                    wr(buf.data(), nb);
                    HF_CUDA_CHECK(cudaMemcpy(buf.data(), d_global_v_cache_i8_ + size_t(g) * glob_layer_stride + tok_off * size_t(KVD), nb, cudaMemcpyDeviceToHost));
                    wr(buf.data(), nb);
                    const size_t sb = size_t(MG_KV_PAGE_SIZE) * size_t(hkv) * sizeof(float);
                    buf.resize(sb);
                    HF_CUDA_CHECK(cudaMemcpy(buf.data(), d_global_k_scale_ + size_t(g) * glob_s_stride + tok_off * size_t(hkv), sb, cudaMemcpyDeviceToHost));
                    wr(buf.data(), sb);
                    HF_CUDA_CHECK(cudaMemcpy(buf.data(), d_global_v_scale_ + size_t(g) * glob_s_stride + tok_off * size_t(hkv), sb, cudaMemcpyDeviceToHost));
                    wr(buf.data(), sb);
                } else {
                    const size_t nb = size_t(MG_KV_PAGE_SIZE) * size_t(KVD) * sizeof(__half);
                    buf.resize(nb);
                    HF_CUDA_CHECK(cudaMemcpy(buf.data(), d_global_k_cache_ + size_t(g) * glob_layer_stride + tok_off * size_t(KVD), nb, cudaMemcpyDeviceToHost));
                    wr(buf.data(), nb);
                    HF_CUDA_CHECK(cudaMemcpy(buf.data(), d_global_v_cache_ + size_t(g) * glob_layer_stride + tok_off * size_t(KVD), nb, cudaMemcpyDeviceToHost));
                    wr(buf.data(), nb);
                }
            }
        }
    }
    std::fprintf(stderr, "[MuseGlimmerEngine] Saved session (%d tok, %d pages) -> %s\n", cpos, n_pages, path.c_str());
    return f.good();
}

bool MuseGlimmerEngine::load_session(const std::string& path) {
    if (!initialized_ || path.empty()) return false;
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;

    uint32_t magic = 0;
    int32_t cpos = 0, scap = 0, kv_i8 = 0, n_swa = 0, n_glob = 0, hkv = 0, hd = 0, n_pages = 0;
    uint64_t hist_len = 0;
    auto rd = [&](void* p, size_t b) { f.read(reinterpret_cast<char*>(p), std::streamsize(b)); return f.good(); };
    if (!rd(&magic, 4) || magic != 0x4D475331u ||
        !rd(&cpos, 4) || !rd(&scap, 4) || !rd(&kv_i8, 4) ||
        !rd(&n_swa, 4) || !rd(&n_glob, 4) || !rd(&hkv, 4) || !rd(&hd, 4) ||
        !rd(&n_pages, 4) || !rd(&hist_len, 8)) {
        return false;
    }
    const int32_t expected_kv = use_kvarn_global_ ? (2 + static_cast<int32_t>(kvarn_mode_)) : (kv_int8_ ? 1 : 0);
    if (scap != swa_cap_ || kv_i8 != expected_kv ||
        n_swa != std::max(1, cfg_.num_swa_layers) || n_glob != std::max(1, cfg_.num_global_layers) ||
        hkv != cfg_.num_kv_heads || hd != cfg_.head_dim || cpos < 0 || cpos > max_seq_len_) {
        return false;
    }
    reset();
    if (hist_len > 0) {
        history_ids_.resize(size_t(hist_len));
        if (!rd(history_ids_.data(), hist_len * sizeof(int64_t))) { reset(); return false; }
        slot_history_[0] = history_ids_;
    }
    ensure_slot_pages(0, cpos);
    if (static_cast<int32_t>(slot_page_tables_[0].size()) < n_pages) { reset(); return false; }

    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    const int KVD = cfg_.kv_dim();
    const int swa_toks = std::min(cpos, scap);
    if (swa_toks > 0) {
        const size_t swa_layer_stride = size_t(max_batch_slots_) * size_t(scap) * size_t(KVD);
        const size_t swa_s_stride = size_t(max_batch_slots_) * size_t(scap) * size_t(hkv);
        std::vector<uint8_t> buf;
        for (int s = 0; s < n_swa; ++s) {
            const size_t nb = size_t(swa_toks) * size_t(KVD) * sizeof(__half);
            buf.resize(nb);
            if (!rd(buf.data(), nb)) { reset(); return false; }
            HF_CUDA_CHECK(cudaMemcpy(d_swa_k_cache_ + size_t(s) * swa_layer_stride, buf.data(), nb, cudaMemcpyHostToDevice));
            if (!rd(buf.data(), nb)) { reset(); return false; }
            HF_CUDA_CHECK(cudaMemcpy(d_swa_v_cache_ + size_t(s) * swa_layer_stride, buf.data(), nb, cudaMemcpyHostToDevice));
        }
    }
    if (n_pages > 0 || (use_kvarn_global_ && (cpos & 127) > 0)) {
        const size_t glob_pool_toks = size_t(num_global_pages_) * size_t(MG_KV_PAGE_SIZE);
        const size_t glob_layer_stride = glob_pool_toks * size_t(KVD);
        const size_t glob_s_stride = glob_pool_toks * size_t(hkv);
        std::vector<uint8_t> buf;
        for (int g = 0; g < n_glob; ++g) {
            if (use_kvarn_global_) {
                const size_t tile_stride = size_t(hkv) * size_t(kvarn_layout_.tile_bytes);
                const size_t layer_tile_stride = size_t(num_global_pages_) * tile_stride;
                buf.resize(tile_stride);
                for (int p = 0; p < n_pages; ++p) {
                    const int32_t pid = slot_page_tables_[0][size_t(p)];
                    if (!rd(buf.data(), tile_stride)) { reset(); return false; }
                    HF_CUDA_CHECK(cudaMemcpy(d_global_kvarn_tiles_ + size_t(g) * layer_tile_stride + size_t(pid) * tile_stride, buf.data(), tile_stride, cudaMemcpyHostToDevice));
                }
                const int tail_toks = cpos & 127;
                if (tail_toks > 0) {
                    const size_t tail_bytes = size_t(tail_toks) * size_t(KVD) * sizeof(__half);
                    const size_t tail_layer_stride = size_t(MG_KV_PAGE_SIZE) * size_t(KVD);
                    buf.resize(tail_bytes);
                    if (!rd(buf.data(), tail_bytes)) { reset(); return false; }
                    HF_CUDA_CHECK(cudaMemcpy(d_global_kvarn_tail_k_ + size_t(g) * tail_layer_stride, buf.data(), tail_bytes, cudaMemcpyHostToDevice));
                    if (!rd(buf.data(), tail_bytes)) { reset(); return false; }
                    HF_CUDA_CHECK(cudaMemcpy(d_global_kvarn_tail_v_ + size_t(g) * tail_layer_stride, buf.data(), tail_bytes, cudaMemcpyHostToDevice));
                }
                continue;
            }
            for (int p = 0; p < n_pages; ++p) {
                const size_t tok_off = size_t(slot_page_tables_[0][size_t(p)]) * size_t(MG_KV_PAGE_SIZE);
                if (kv_int8_) {
                    const size_t nb = size_t(MG_KV_PAGE_SIZE) * size_t(KVD);
                    buf.resize(nb);
                    if (!rd(buf.data(), nb)) { reset(); return false; }
                    HF_CUDA_CHECK(cudaMemcpy(d_global_k_cache_i8_ + size_t(g) * glob_layer_stride + tok_off * size_t(KVD), buf.data(), nb, cudaMemcpyHostToDevice));
                    if (!rd(buf.data(), nb)) { reset(); return false; }
                    HF_CUDA_CHECK(cudaMemcpy(d_global_v_cache_i8_ + size_t(g) * glob_layer_stride + tok_off * size_t(KVD), buf.data(), nb, cudaMemcpyHostToDevice));
                    const size_t sb = size_t(MG_KV_PAGE_SIZE) * size_t(hkv) * sizeof(float);
                    buf.resize(sb);
                    if (!rd(buf.data(), sb)) { reset(); return false; }
                    HF_CUDA_CHECK(cudaMemcpy(d_global_k_scale_ + size_t(g) * glob_s_stride + tok_off * size_t(hkv), buf.data(), sb, cudaMemcpyHostToDevice));
                    if (!rd(buf.data(), sb)) { reset(); return false; }
                    HF_CUDA_CHECK(cudaMemcpy(d_global_v_scale_ + size_t(g) * glob_s_stride + tok_off * size_t(hkv), buf.data(), sb, cudaMemcpyHostToDevice));
                } else {
                    const size_t nb = size_t(MG_KV_PAGE_SIZE) * size_t(KVD) * sizeof(__half);
                    buf.resize(nb);
                    if (!rd(buf.data(), nb)) { reset(); return false; }
                    HF_CUDA_CHECK(cudaMemcpy(d_global_k_cache_ + size_t(g) * glob_layer_stride + tok_off * size_t(KVD), buf.data(), nb, cudaMemcpyHostToDevice));
                    if (!rd(buf.data(), nb)) { reset(); return false; }
                    HF_CUDA_CHECK(cudaMemcpy(d_global_v_cache_ + size_t(g) * glob_layer_stride + tok_off * size_t(KVD), buf.data(), nb, cudaMemcpyHostToDevice));
                }
            }
        }
    }
    cur_pos_ = cpos;
    slot_pos_[0] = cpos;
    std::fprintf(stderr, "[MuseGlimmerEngine] Resumed session (%d tok, %d pages) <- %s\n", cpos, n_pages, path.c_str());
    return true;
}

void MuseGlimmerEngine::rewind_to(int new_pos) {
    new_pos = std::clamp(new_pos, 0, cur_pos_);
    const int trim = cur_pos_ - new_pos;
    cur_pos_ = new_pos;
    if (!slot_pos_.empty()) slot_pos_[0] = new_pos;
    if (trim > 0 && history_ids_.size() >= size_t(trim)) {
        history_ids_.resize(history_ids_.size() - size_t(trim));
    }
    if (trim > 0 && !slot_history_.empty() && slot_history_[0].size() >= size_t(trim)) {
        slot_history_[0].resize(slot_history_[0].size() - size_t(trim));
    }
}

void MuseGlimmerEngine::set_tree_mode(bool enabled) {
    tree_mode_ = enabled;
    if (enabled && !tree_tables_uploaded_ && d_tree_mask_ && d_tree_depth_) {
        static constexpr uint32_t kTreeMask[16] = {
            0x0001u, 0x0003u, 0x0007u, 0x000Fu, 0x001Fu, 0x003Fu, 0x007Fu, 0x00FFu,
            0x01FFu, 0x03FFu, 0x07FFu, 0x0801u, 0x1801u, 0x3801u, 0x4003u, 0xC003u
        };
        static constexpr int32_t kTreeDepth[16] = {
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3, 2, 3
        };
        HF_CUDA_CHECK(cudaSetDevice(device_id_));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_tree_mask_, kTreeMask, sizeof(kTreeMask), cudaMemcpyHostToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_tree_depth_, kTreeDepth, sizeof(kTreeDepth), cudaMemcpyHostToDevice, stream_));
        tree_tables_uploaded_ = true;
    }
}

void MuseGlimmerEngine::commit_tree_slots(
    int base_pos, const int* slots, int k_acc,
    const int64_t* accepted_tokens, float* d_taps, int taps_stride)
{
    if (k_acc <= 1 || k_acc > 16 || slots == nullptr) return;
    bool needs_compact = false;
    for (int i = 0; i < k_acc; ++i) {
        if (slots[i] != i) {
            needs_compact = true;
            break;
        }
    }
    if (!needs_compact) return;

    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    int32_t h_slots[16] = {};
    for (int i = 0; i < k_acc; ++i) h_slots[i] = static_cast<int32_t>(slots[i]);
    HF_CUDA_CHECK(cudaMemcpyAsync(d_tree_slots_, h_slots, size_t(k_acc) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream_));

    const int HKV = cfg_.num_kv_heads;
    const int KVD = HKV * cfg_.head_dim;
    const size_t swa_layer_stride = size_t(swa_cap_) * size_t(KVD);
    launch_mg_compact_tree_kv_f16(
        d_swa_k_cache_, d_swa_v_cache_,
        cfg_.num_swa_layers, swa_layer_stride, 0, 0,
        base_pos, swa_cap_, d_tree_slots_, k_acc, KVD, nullptr, stream_);

    if (use_kvarn_global_) {
        const size_t tail_layer_stride = size_t(MG_KV_PAGE_SIZE) * size_t(KVD);
        launch_mg_compact_tree_kv_f16(
            d_global_kvarn_tail_k_, d_global_kvarn_tail_v_,
            cfg_.num_global_layers, tail_layer_stride, 0, 0,
            (base_pos & 127), MG_KV_PAGE_SIZE, d_tree_slots_, k_acc, KVD, nullptr, stream_);
    } else {
        const size_t global_pool_tokens = size_t(num_global_pages_) * size_t(MG_KV_PAGE_SIZE);
        const size_t glob_layer_stride = global_pool_tokens * size_t(KVD);
        const int32_t* pt = d_global_page_table_;
        if (kv_int8_) {
            const size_t glob_s_stride = global_pool_tokens * size_t(HKV);
            launch_mg_compact_tree_kv_i8(
                d_global_k_cache_i8_, d_global_v_cache_i8_,
                d_global_k_scale_, d_global_v_scale_,
                cfg_.num_global_layers, glob_layer_stride, glob_s_stride,
                base_pos, int(global_pool_tokens), d_tree_slots_, k_acc, KVD, HKV, pt, stream_);
        } else {
            launch_mg_compact_tree_kv_f16(
                d_global_k_cache_, d_global_v_cache_,
                cfg_.num_global_layers, glob_layer_stride, 0, 0,
                base_pos, int(global_pool_tokens), d_tree_slots_, k_acc, KVD, pt, stream_);
        }
    }

    if (d_taps != nullptr) {
        launch_mg_compact_tree_taps(d_taps, 5, taps_stride, cfg_.hidden_size, d_tree_slots_, k_acc, stream_);
    }

    if (accepted_tokens != nullptr) {
        const size_t appended = (cur_pos_ >= base_pos) ? size_t(cur_pos_ - base_pos) : 0;
        const size_t raw_base = (history_ids_.size() >= appended)
            ? (history_ids_.size() - appended)
            : size_t(base_pos);
        const size_t slot_raw_base = (!slot_history_.empty() && slot_history_[0].size() >= appended)
            ? (slot_history_[0].size() - appended)
            : size_t(base_pos);
        for (int i = 0; i < k_acc; ++i) {
            const size_t pos = raw_base + size_t(i);
            if (pos < history_ids_.size()) history_ids_[pos] = accepted_tokens[i];
            const size_t spos = slot_raw_base + size_t(i);
            if (!slot_history_.empty() && spos < slot_history_[0].size()) slot_history_[0][spos] = accepted_tokens[i];
        }
    }
}

int32_t MuseGlimmerEngine::forward_chunk(
    const int64_t* h_tokens, int M, bool compute_logits, float* h_logits_out,
    float* d_taps_out, const int* tap_layers, int num_taps,
    int slot_id, const int* batch_slots, const int32_t* d_past_len)
{
    const bool is_batched = (batch_slots != nullptr);
    const int past_len = is_batched ? 0 : ((max_batch_slots_ == 1) ? cur_pos_ : slot_pos_[size_t(slot_id)]);
    if (!is_batched && d_past_len == nullptr && past_len + M > max_seq_len_) {
        throw std::runtime_error("MuseGlimmerEngine: sequence exceeds max_seq_len");
    }

    if (h_tokens != nullptr) {
        std::vector<int32_t> tok32(static_cast<size_t>(M));
        for (int m = 0; m < M; ++m) {
            int64_t t = h_tokens[m];
            if (!suppress_history_) {
                if (!is_batched) {
                    slot_history_[size_t(slot_id)].push_back(t);
                    if (slot_id == 0) history_ids_.push_back(t);
                } else {
                    slot_history_[size_t(batch_slots[m])].push_back(t);
                }
            }
            if (t < 0 || t >= cfg_.vocab_size) t = 0;
            tok32[static_cast<size_t>(m)] = static_cast<int32_t>(t);
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, tok32.data(), size_t(M) * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream_));
    }
    if (is_batched && d_past_len == nullptr) {
        std::vector<int32_t> bslots(static_cast<size_t>(M));
        std::vector<int32_t> bpos(static_cast<size_t>(M));
        for (int m = 0; m < M; ++m) {
            const int s = batch_slots[m];
            if (s < 0 || s >= max_batch_slots_ || slot_pos_[size_t(s)] + 1 > max_seq_len_) {
                throw std::runtime_error("MuseGlimmerEngine::batched_decode_step: invalid slot or overflow");
            }
            bslots[static_cast<size_t>(m)] = s;
            bpos[static_cast<size_t>(m)]   = slot_pos_[size_t(s)];
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(d_batch_slots_, bslots.data(), size_t(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_batch_pos_,   bpos.data(),   size_t(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        for (int m = 0; m < M; ++m) {
            ensure_slot_pages(batch_slots[m], slot_pos_[size_t(batch_slots[m])] + 1);
        }
    } else if (!is_batched && d_past_len == nullptr) {
        ensure_slot_pages(slot_id, past_len + M);
    }

    const int H   = cfg_.hidden_size;
    const int FF  = cfg_.intermediate_size;
    const int HQ  = cfg_.num_heads;
    const int HKV = cfg_.num_kv_heads;
    const int D   = cfg_.head_dim;
    const int QD  = cfg_.q_dim();
    const int KVD = cfg_.kv_dim();

    if (w_embd_.is_q4k_t16) {
        ggml_q::launch_ggml_q4k_t16_embed_lookup(w_embd_.ptr, d_tok_ids_, d_x_, M, w_embd_.rows, H, stream_, w_embd_.is_q4k_t16_kmaj);
    } else {
        ggml_q::launch_ggml_embed_lookup(w_embd_.type, w_embd_.ptr, d_tok_ids_, d_x_, M, H, stream_);
    }
    launch_mg_rmsnorm(d_x_, nullptr, d_x_, M, H, cfg_.rms_norm_eps, stream_);

    const bool do_prof = ((M == 16 || M >= 256) && d_past_len == nullptr && std::getenv("NEFON_MUSE_PROFILE") != nullptr);
    double prof_qkv = 0, prof_attn = 0, prof_wo = 0, prof_ffn_gu = 0, prof_ffn_dn = 0;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr, ev3 = nullptr, ev4 = nullptr, ev5 = nullptr;
    if (do_prof) {
        cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventCreate(&ev2);
        cudaEventCreate(&ev3); cudaEventCreate(&ev4); cudaEventCreate(&ev5);
    }

    bool pre_i8_ready = false;
    bool pre_bf16_ready = false;
    for (int l = 0; l < cfg_.num_layers; ++l) {
        if (M > 1 && (l & 3) == 0 && cancel_check_ && cancel_check_()) {
            cur_pos_ = past_len + M;
            return 0;
        }
        if (d_taps_out != nullptr && tap_layers != nullptr) {
            for (int ti = 0; ti < num_taps; ++ti) {
                if (tap_layers[ti] == l) {
                    HF_CUDA_CHECK(cudaMemcpyAsync(
                        d_taps_out + size_t(ti) * size_t(M) * size_t(H),
                        d_x_,
                        size_t(M) * size_t(H) * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream_));
                }
            }
        }
        forward_layer_impl(l, M, past_len, slot_id, is_batched, d_past_len, true, false,
                           do_prof, ev0, ev1, ev2, ev3, ev4, ev5,
                           &prof_qkv, &prof_attn, &prof_wo, &prof_ffn_gu, &prof_ffn_dn,
                           &pre_i8_ready, &pre_bf16_ready);
    }
    if (do_prof) {
        static int prof_cnt = 0;
        if (M >= 256 || (prof_cnt++ & 7) == 0) {
            std::fprintf(stderr,
                         "[LayerProfile M=%d past=%d] qkv=%.2fms attn=%.2fms wo=%.2fms ffn_gu=%.2fms ffn_dn=%.2fms sum=%.2fms\n",
                         M, past_len, prof_qkv, prof_attn, prof_wo, prof_ffn_gu, prof_ffn_dn,
                         prof_qkv + prof_attn + prof_wo + prof_ffn_gu + prof_ffn_dn);
        }
        cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
        cudaEventDestroy(ev3); cudaEventDestroy(ev4); cudaEventDestroy(ev5);
    }

    if (is_batched) {
        for (int m = 0; m < M; ++m) {
            slot_pos_[size_t(batch_slots[m])] += 1;
        }
    } else if (d_past_len == nullptr) {
        if (slot_id == 0) cur_pos_ = past_len + M;
        slot_pos_[size_t(slot_id)] = past_len + M;
    }
    if (!compute_logits) {
        return 0;
    }

    const float* d_last = d_x_ + size_t(M - 1) * size_t(H);
    launch_mg_rmsnorm(d_last, w_out_norm_, d_x_norm_, 1, H, cfg_.rms_norm_eps, stream_);
    if (cfg_.logit_scale != 1.0f && cfg_.logit_scale > 0.0f) {
        launch_mg_scale_f32(d_x_norm_, cfg_.logit_scale, size_t(H), stream_);
    }

    if (h_logits_out != nullptr) {
        output_logits_f32(d_x_norm_, 1);
        if (cfg_.final_logit_softcapping > 0.0f) {
            launch_mg_softcap_f32(d_logits_, cfg_.final_logit_softcapping, cfg_.vocab_size, stream_);
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(h_logits_out, d_logits_, size_t(cfg_.vocab_size) * sizeof(float),
                                      cudaMemcpyDeviceToHost, stream_));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        int32_t best_id = 0;
        float best_val = h_logits_out[0];
        for (int i = 1; i < cfg_.vocab_size; ++i) {
            if (h_logits_out[i] > best_val) {
                best_val = h_logits_out[i];
                best_id = i;
            }
        }
        return best_id;
    }

    if (w_output_.is_exl3) {
        output_exl3_logits_f16_to(d_x_norm_, reinterpret_cast<__half*>(d_logits_), 1);
        launch_mg_argmax_rows_f16(reinterpret_cast<const __half*>(d_logits_), 1, cfg_.vocab_size, d_argmax_, stream_, logits_stride());
    } else if (w_output_.is_q4k_t16 || w_output_.is_iq_t32) {
        linear_f32(w_output_, d_x_norm_, d_logits_, 1);
        launch_mg_argmax_rows_f32(d_logits_, 1, cfg_.vocab_size, d_argmax_, stream_, logits_stride());
    } else {
        ggml_q::launch_ggml_gemv_argmax_f32(w_output_.type, w_output_.ptr, d_x_norm_, d_logits_,
                                            d_argmax_, cfg_.vocab_size, H, stream_);
    }
    int32_t h_argmax = 0;
    HF_CUDA_CHECK(cudaMemcpyAsync(&h_argmax, d_argmax_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
    return h_argmax;
}

void MuseGlimmerEngine::forward_layer_impl(
    int l, int M, int past_len, int slot_id, bool is_batched,
    const int32_t* d_past_len, bool allow_splitk, bool ensure_pages,
    bool do_prof,
    cudaEvent_t ev0, cudaEvent_t ev1, cudaEvent_t ev2,
    cudaEvent_t ev3, cudaEvent_t ev4, cudaEvent_t ev5,
    double* prof_qkv, double* prof_attn, double* prof_wo,
    double* prof_ffn_gu, double* prof_ffn_dn,
    bool* pre_i8_ready, bool* pre_bf16_ready)
{
    const bool has_pre_i8   = (pre_i8_ready != nullptr && *pre_i8_ready);
    const bool has_pre_bf16 = (pre_bf16_ready != nullptr && *pre_bf16_ready);
    if (pre_i8_ready != nullptr)   *pre_i8_ready = false;
    if (pre_bf16_ready != nullptr) *pre_bf16_ready = false;
    const int H   = cfg_.hidden_size;
    const int FF  = cfg_.intermediate_size;
    const int HQ  = cfg_.num_heads;
    const int HKV = cfg_.num_kv_heads;
    const int D   = cfg_.head_dim;
    const int QD  = cfg_.q_dim();
    const int KVD = cfg_.kv_dim();
    const auto& lw = layers_[size_t(l)];
    if (do_prof) cudaEventRecord(ev0, stream_);

        const bool use_q8in = ((M >= (lw.wq.is_q4k_t16 ? 1 : 2)) && M <= 16 && (H & 255) == 0 &&
                               lw.wq.type == uint32_t(GgmlType::Q4_K) &&
                               lw.wgate.type == uint32_t(GgmlType::Q4_K) &&
                               lw.wk.type == uint32_t(GgmlType::Q4_K) &&
                               lw.wv.type == uint32_t(GgmlType::Q4_K) &&
                               std::getenv("NEFON_NO_Q8IN") == nullptr);
        const bool use_iq_bf16_prefill = (!is_exl3_ && M >= muse_iq_rocblas_min_m());
        const bool wq_iq = ggml_q::supports_iq_linear_q8_in(lw.wq.type);
        const bool wg_iq = ggml_q::supports_iq_linear_q8_in(lw.wgate.type);
        const bool use_iq_qkv = (!is_exl3_ && !use_iq_bf16_prefill && M >= 2 && (H & 255) == 0 && (wq_iq || wg_iq) &&
                                 std::getenv("NEFON_NO_Q8IN") == nullptr);
        if (use_q8in) {
            if (!has_pre_i8) {
                launch_mg_rmsnorm_i8(d_x_, lw.attn_norm, d_x_i8_, d_x_scale_, d_x_sum_, M, H, cfg_.rms_norm_eps, stream_);
            }
            const bool all_t16 = lw.wq.is_q4k_t16 && lw.wgate.is_q4k_t16 && lw.wk.is_q4k_t16 && lw.wv.is_q4k_t16;
            const bool none_t16 = !lw.wq.is_q4k_t16 && !lw.wgate.is_q4k_t16 && !lw.wk.is_q4k_t16 && !lw.wv.is_q4k_t16;
            const bool qkv_ok = all_t16
                ? ggml_q::launch_ggml_q4k_t16_quad_q8_in(lw.wq.ptr, lw.wgate.ptr, lw.wk.ptr, lw.wv.ptr,
                                                         d_x_i8_, d_x_scale_, d_x_sum_,
                                                         d_q_, d_gate_, d_k_, d_v_,
                                                         M, QD, QD, KVD, KVD, H, stream_, lw.wq.is_q4k_t16_kmaj)
                : (none_t16 &&
                   (ggml_q::launch_ggml_q4k_quad_q8_in(lw.wq.ptr, lw.wgate.ptr, lw.wk.ptr, lw.wv.ptr,
                                                       d_x_i8_, d_x_scale_, d_x_sum_,
                                                       d_q_, d_gate_, d_k_, d_v_,
                                                       M, QD, QD, KVD, KVD, H, stream_) ||
                    (ggml_q::launch_ggml_q4k_pair_q8_in(lw.wq.ptr, lw.wgate.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                                                        d_q_, d_gate_, M, QD, H, stream_) &&
                     ggml_q::launch_ggml_q4k_pair_q8_in(lw.wk.ptr, lw.wv.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                                                        d_k_, d_v_, M, KVD, H, stream_))));
            if (!qkv_ok) {
                launch_mg_rmsnorm_bf16(d_x_, lw.attn_norm, d_x_bf16_, M, H, cfg_.rms_norm_eps, stream_);
                linear_bf16_in(lw.wq, d_x_bf16_, d_q_, M);
                linear_bf16_in(lw.wgate, d_x_bf16_, d_gate_, M);
                linear_bf16_in(lw.wk, d_x_bf16_, d_k_, M);
                linear_bf16_in(lw.wv, d_x_bf16_, d_v_, M);
            }
        } else if (use_iq_qkv) {
            const bool wk_iq = ggml_q::supports_iq_linear_q8_in(lw.wk.type);
            const bool wv_iq = ggml_q::supports_iq_linear_q8_in(lw.wv.type);
            const bool wq_q4 = (M <= 16 && lw.wq.type == uint32_t(GgmlType::Q4_K));
            const bool wg_q4 = (M <= 16 && lw.wgate.type == uint32_t(GgmlType::Q4_K));
            const bool wk_q4 = (M <= 16 && lw.wk.type == uint32_t(GgmlType::Q4_K));
            const bool wv_q4 = (M <= 16 && lw.wv.type == uint32_t(GgmlType::Q4_K));
            if (!has_pre_i8) {
                launch_mg_rmsnorm_i8(d_x_, lw.attn_norm, d_x_i8_, d_x_scale_, d_x_sum_, M, H, cfg_.rms_norm_eps, stream_);
            }
            const bool all_q8 = (wq_iq || wq_q4) && (wg_iq || wg_q4) && (wk_iq || wk_q4) && (wv_iq || wv_q4);
            auto iq_lin = [&](const QuantWeight& w, float* y_out, int N_dim, cudaStream_t s) {
                if (w.is_iq_t32) {
                    ggml_q::launch_ggml_iq_t32_linear_q8_in(w.type, w.ptr, d_x_i8_, d_x_scale_, y_out, M, N_dim, H, s);
                } else {
                    ggml_q::launch_ggml_iq_linear_q8_in(w.type, w.ptr, d_x_i8_, d_x_scale_, y_out, M, N_dim, H, s);
                }
            };
            auto q4k_lin = [&](const QuantWeight& w, float* y_out, int N_dim, cudaStream_t s) {
                if (w.is_q4k_t16) {
                    ggml_q::launch_ggml_q4k_t16_linear_q8_in(w.ptr, d_x_i8_, d_x_scale_, d_x_sum_, y_out, M, N_dim, H, s, w.is_q4k_t16_kmaj);
                } else {
                    ggml_q::launch_ggml_q4k_linear_q8_in(w.ptr, d_x_i8_, d_x_scale_, d_x_sum_, y_out, M, N_dim, H, s);
                }
            };
            const bool allow_iq_quad = (M <= 16 && std::getenv("NEFON_NO_IQ_QUAD_QKV") == nullptr);
            const bool allow_mixed_quad_q8 = (allow_iq_quad && std::getenv("NEFON_IQ_MIXED_QUAD") != nullptr);
            const bool allow_kv_pair = (allow_iq_quad && std::getenv("NEFON_NO_IQ_KV_PAIR") == nullptr &&
                                        wk_iq && wv_iq && lw.wk.is_iq_t32 && lw.wv.is_iq_t32);
            const bool iq_quad_ok = (allow_iq_quad && wq_iq && wg_iq && wk_iq && wv_iq &&
                                     lw.wq.is_iq_t32 && lw.wgate.is_iq_t32 && lw.wk.is_iq_t32 && lw.wv.is_iq_t32 &&
                                     ((lw.wq.type == lw.wgate.type && lw.wq.type == lw.wk.type && lw.wq.type == lw.wv.type &&
                                       ggml_q::launch_ggml_iq_t32_quad_q8_in(
                                           lw.wq.type, lw.wq.ptr, lw.wgate.ptr, lw.wk.ptr, lw.wv.ptr,
                                           d_x_i8_, d_x_scale_, d_q_, d_gate_, d_k_, d_v_,
                                           M, QD, QD, KVD, KVD, H, stream_)) ||
                                      (allow_mixed_quad_q8 &&
                                       ggml_q::launch_ggml_iq_t32_mixed_quad_q8_in(
                                           lw.wq.type, lw.wq.ptr, lw.wgate.type, lw.wgate.ptr,
                                           lw.wk.type, lw.wk.ptr, lw.wv.type, lw.wv.ptr,
                                           d_x_i8_, d_x_scale_, d_q_, d_gate_, d_k_, d_v_,
                                           M, QD, QD, KVD, KVD, H, stream_))));
            auto run_kv_pair_or_sep = [&](cudaStream_t s_k, cudaStream_t s_v) {
                if (allow_kv_pair &&
                    ((lw.wk.type == lw.wv.type &&
                      ggml_q::launch_ggml_iq_t32_quad_q8_in(
                          lw.wk.type, lw.wk.ptr, lw.wv.ptr, nullptr, nullptr,
                          d_x_i8_, d_x_scale_, d_k_, d_v_, nullptr, nullptr,
                          M, KVD, KVD, 0, 0, H, s_k)) ||
                     (lw.wk.type != lw.wv.type &&
                      ggml_q::launch_ggml_iq_t32_mixed_quad_q8_in(
                          lw.wk.type, lw.wk.ptr, lw.wv.type, lw.wv.ptr, 0, nullptr, 0, nullptr,
                          d_x_i8_, d_x_scale_, d_k_, d_v_, nullptr, nullptr,
                          M, KVD, KVD, 0, 0, H, s_k)))) {
                    return;
                }
                if (wk_iq) iq_lin(lw.wk, d_k_, KVD, s_k);
                else if (wk_q4) q4k_lin(lw.wk, d_k_, KVD, s_k);
                if (wv_iq) iq_lin(lw.wv, d_v_, KVD, s_v);
                else if (wv_q4) q4k_lin(lw.wv, d_v_, KVD, s_v);
            };
            if (iq_quad_ok) {
                // All 4 QKV+Gate projections computed in one fused launch.
            } else if (allow_iq_quad && wq_iq && wg_iq && lw.wq.is_iq_t32 && lw.wgate.is_iq_t32 &&
                       ((lw.wq.type == lw.wgate.type &&
                         ggml_q::launch_ggml_iq_t32_quad_q8_in(
                             lw.wq.type, lw.wq.ptr, lw.wgate.ptr, nullptr, nullptr,
                             d_x_i8_, d_x_scale_, d_q_, d_gate_, nullptr, nullptr,
                             M, QD, QD, 0, 0, H, stream_)) ||
                        (allow_mixed_quad_q8 &&
                         ggml_q::launch_ggml_iq_t32_mixed_quad_q8_in(
                             lw.wq.type, lw.wq.ptr, lw.wgate.type, lw.wgate.ptr,
                             0, nullptr, 0, nullptr,
                             d_x_i8_, d_x_scale_, d_q_, d_gate_, nullptr, nullptr,
                             M, QD, QD, 0, 0, H, stream_)))) {
                run_kv_pair_or_sep(stream_, stream_);
            } else if (all_q8 && aux_stream_ != nullptr && std::getenv("NEFON_NO_PAR_STREAMS") == nullptr) {
                (void)cudaEventRecord(fork_ev_, stream_);
                (void)cudaStreamWaitEvent(aux_stream_, fork_ev_, 0);
                if (wq_iq) iq_lin(lw.wq, d_q_, QD, stream_);
                else q4k_lin(lw.wq, d_q_, QD, stream_);
                if (wg_iq) iq_lin(lw.wgate, d_gate_, QD, aux_stream_);
                else q4k_lin(lw.wgate, d_gate_, QD, aux_stream_);
                run_kv_pair_or_sep(stream_, aux_stream_);
                (void)cudaEventRecord(join_ev_, aux_stream_);
                (void)cudaStreamWaitEvent(stream_, join_ev_, 0);
            } else {
                if (wq_iq) iq_lin(lw.wq, d_q_, QD, stream_);
                else if (wq_q4) q4k_lin(lw.wq, d_q_, QD, stream_);
                if (wg_iq) iq_lin(lw.wgate, d_gate_, QD, stream_);
                else if (wg_q4) q4k_lin(lw.wgate, d_gate_, QD, stream_);
                run_kv_pair_or_sep(stream_, stream_);
            }
            if (!(wq_iq || wq_q4) || !(wg_iq || wg_q4) || !(wk_iq || wk_q4) || !(wv_iq || wv_q4)) {
                launch_mg_rmsnorm_bf16(d_x_, lw.attn_norm, d_x_bf16_, M, H, cfg_.rms_norm_eps, stream_);
                if (!(wq_iq || wq_q4)) linear_bf16_in(lw.wq, d_x_bf16_, d_q_, M);
                if (!(wg_iq || wg_q4)) linear_bf16_in(lw.wgate, d_x_bf16_, d_gate_, M);
                if (!(wk_iq || wk_q4)) linear_bf16_in(lw.wk, d_x_bf16_, d_k_, M);
                if (!(wv_iq || wv_q4)) linear_bf16_in(lw.wv, d_x_bf16_, d_v_, M);
            }
        } else if (!is_exl3_ && M >= 16) {
            if (!has_pre_bf16) {
                launch_mg_rmsnorm_bf16(d_x_, lw.attn_norm, d_x_bf16_, M, H, cfg_.rms_norm_eps, stream_);
            }
            if (lw.wq.is_iq_t32 && lw.wgate.is_iq_t32 && lw.wk.is_iq_t32 && lw.wv.is_iq_t32 &&
                M >= muse_iq_rocblas_min_m() && (QD & 127) == 0 && (KVD & 127) == 0 &&
                ggml_q::launch_ggml_iq_t32_mixed_quad_bf16_in(
                    lw.wq.type, lw.wq.ptr, lw.wgate.type, lw.wgate.ptr,
                    lw.wk.type, lw.wk.ptr, lw.wv.type, lw.wv.ptr,
                    d_x_bf16_, d_q_, d_gate_, d_k_, d_v_,
                    M, QD, QD, KVD, KVD, H, stream_)) {
                // All 4 BF16 WMMA QKV+Gate projections computed in one fused launch (zero memsets/atomics).
            } else if (lw.wq.is_q4k_t16 || lw.wgate.is_q4k_t16 || lw.wk.is_q4k_t16 || lw.wv.is_q4k_t16 ||
                lw.wq.is_iq_t32 || lw.wgate.is_iq_t32 || lw.wk.is_iq_t32 || lw.wv.is_iq_t32) {
                linear_bf16_in(lw.wq, d_x_bf16_, d_q_, M);
                linear_bf16_in(lw.wgate, d_x_bf16_, d_gate_, M);
                linear_bf16_in(lw.wk, d_x_bf16_, d_k_, M);
                linear_bf16_in(lw.wv, d_x_bf16_, d_v_, M);
            } else {
                ggml_q::launch_ggml_linear_pair_bf16_in(lw.wq.type, lw.wq.ptr, lw.wgate.type, lw.wgate.ptr,
                                                        d_x_bf16_, d_q_, d_gate_, M, QD, H,
                                                        d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
                ggml_q::launch_ggml_linear_pair_bf16_in(lw.wk.type, lw.wk.ptr, lw.wv.type, lw.wv.ptr,
                                                        d_x_bf16_, d_k_, d_v_, M, KVD, H,
                                                        d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            }
        } else if (is_exl3_) {
            launch_mg_rmsnorm_f16(d_x_, lw.attn_norm, d_exl3_x_f16_, M, H, cfg_.rms_norm_eps, stream_);
            const int qkv_bits = lw.wq.exl3.bits;
            if (M <= 16 && (qkv_bits == 3 || qkv_bits == 4 || qkv_bits == 5 || qkv_bits == 6) &&
                lw.wk.exl3.bits == qkv_bits && lw.wv.exl3.bits == qkv_bits &&
                lw.wgate.exl3.bits == qkv_bits &&
                (QD & 127) == 0 && (KVD & 127) == 0) {
                Exl3MultiProj6 qkv_spec{};
                qkv_spec.count = 4;
                qkv_spec.w[0] = &lw.wq.exl3;    qkv_spec.y_f32[0] = d_q_;
                qkv_spec.w[1] = &lw.wk.exl3;    qkv_spec.y_f32[1] = d_k_;
                qkv_spec.w[2] = &lw.wv.exl3;    qkv_spec.y_f32[2] = d_v_;
                qkv_spec.w[3] = &lw.wgate.exl3; qkv_spec.y_f32[3] = d_gate_;
                launch_exl3_multi_linear_kbit(d_exl3_x_f16_, d_exl3_scratch_, qkv_spec, M, qkv_bits, stream_);
            } else {
                launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.wq.exl3, d_q_, nullptr, M, stream_);
                launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.wk.exl3, d_k_, nullptr, M, stream_);
                launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.wv.exl3, d_v_, nullptr, M, stream_);
                launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.wgate.exl3, d_gate_, nullptr, M, stream_);
            }
            if (do_prof) cudaEventRecord(ev1, stream_);
        } else {
            launch_mg_rmsnorm(d_x_, lw.attn_norm, d_x_norm_, M, H, cfg_.rms_norm_eps, stream_);
            linear_f32(lw.wq, d_x_norm_, d_q_, M);
            linear_f32(lw.wk, d_x_norm_, d_k_, M);
            linear_f32(lw.wv, d_x_norm_, d_v_, M);
            linear_f32(lw.wgate, d_x_norm_, d_gate_, M);
        }

        if (lora_rank_ > 0 && (lw.lora_q.A || lw.lora_k.A || lw.lora_v.A)) {
            auto apply_lora = [&](const LoraProj& lp, const float* d_in, float* d_out, int out_d, int in_d) {
                if (lp.A == nullptr || lp.B == nullptr || lp.rank <= 0) return;
                const float one = 1.0f, zero = 0.0f;
                cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, lp.rank, M, in_d,
                             &one, lp.A, CUDA_R_32F, in_d, d_in, CUDA_R_32F, in_d,
                             &zero, d_lora_tmp_, CUDA_R_32F, lp.rank,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, out_d, M, lp.rank,
                             &lp.scale, lp.B, CUDA_R_32F, lp.rank, d_lora_tmp_, CUDA_R_32F, lp.rank,
                             &one, d_out, CUDA_R_32F, out_d,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            };
            if (is_exl3_ || use_q8in || (!is_exl3_ && M >= 16)) launch_mg_rmsnorm(d_x_, lw.attn_norm, d_x_norm_, M, H, cfg_.rms_norm_eps, stream_);
            apply_lora(lw.lora_q, d_x_norm_, d_q_, QD, H);
            apply_lora(lw.lora_k, d_x_norm_, d_k_, KVD, H);
            apply_lora(lw.lora_v, d_x_norm_, d_v_, KVD, H);
        }

        const int cache_cap = lw.is_swa ? swa_cap_ : (num_global_pages_ * MG_KV_PAGE_SIZE);
        const size_t slot_kv_stride = size_t(cache_cap) * size_t(KVD);
        const size_t layer_stride = lw.is_swa ? (size_t(max_batch_slots_) * slot_kv_stride) : slot_kv_stride;
        const size_t s_kv_off = (!lw.is_swa || is_batched) ? 0ULL : (size_t(slot_id) * slot_kv_stride);
        const int32_t* page_table = lw.is_swa ? nullptr : (is_batched ? d_global_page_table_ : (d_global_page_table_ + size_t(slot_id) * size_t(max_pages_per_slot_)));
        const int page_table_stride = (!lw.is_swa && is_batched) ? max_pages_per_slot_ : 0;
        const bool apply_rope = lw.is_swa;
        const float theta = lw.is_swa ? cfg_.rope_theta_swa : cfg_.rope_theta;
        if (ensure_pages && !lw.is_swa) ensure_slot_pages(slot_id, past_len + M);
        if (do_prof) cudaEventRecord(ev1, stream_);

        if (is_batched) {
            launch_mg_q_norm_rope_batched(d_q_, lw.q_norm, d_batch_pos_, M, HQ, theta,
                                          cfg_.rms_norm_eps, apply_rope, rope_neox_, stream_);
        } else {
            launch_mg_q_norm_rope(d_q_, lw.q_norm, past_len, M, HQ, D, cfg_.rope_dim, theta,
                                  cfg_.rms_norm_eps, apply_rope, rope_neox_, stream_, d_past_len,
                                  verify_tree_active_ ? d_tree_depth_ : nullptr);
        }
        if (!lw.is_swa && use_kvarn_global_) {
            const int v_bits = (kvarn_mode_ == kvarn::KVarNMode::K4V2) ? 2 : 4;
            const size_t tile_bytes = size_t(kvarn_layout_.tile_bytes);
            const size_t layer_tile_stride = size_t(num_global_pages_) * size_t(HKV) * tile_bytes;
            const size_t tail_layer_stride = size_t(MG_KV_PAGE_SIZE) * size_t(KVD);
            uint8_t* ktiles = d_global_kvarn_tiles_ + size_t(lw.cache_ord) * layer_tile_stride;
            __half* ktail = d_global_kvarn_tail_k_ + size_t(lw.cache_ord) * tail_layer_stride;
            __half* vtail = d_global_kvarn_tail_v_ + size_t(lw.cache_ord) * tail_layer_stride;
            __half* pkeys = d_global_kvarn_page_keys_
                ? (d_global_kvarn_page_keys_ + size_t(lw.cache_ord) * size_t(num_global_pages_) * size_t(KVD))
                : nullptr;
            launch_mg_kv_store_kvarn(d_k_, d_v_, lw.k_norm, ktail, vtail, d_kvarn_kv_f16_, d_kvarn_rot_scratch_,
                                     ktiles, tile_bytes, slot_page_tables_[size_t(slot_id)].data(),
                                     past_len, M, HKV, cfg_.rms_norm_eps, v_bits, stream_, d_past_len, pkeys);
            const int32_t* eff_pt = page_table;
            int eff_past = past_len;
            const int32_t* eff_d_past = d_past_len;
            const bool dosa_allow_m = (M <= 16) || (M <= 1024 && std::getenv("NEFON_NO_DOSA_PREFILL") == nullptr);
            if (pkeys != nullptr && dosa_topk_ > 0 && dosa_allow_m &&
                (d_past_len != nullptr || ((past_len + M) >> 7) > dosa_topk_)) {
                launch_mg_dosa_select_pages(d_q_, pkeys, page_table, d_dosa_page_table_,
                                            d_dosa_q_fold_, d_dosa_scores_, d_dosa_eff_past_len_,
                                            past_len, d_past_len, M, HQ, HKV, dosa_topk_, stream_);
                eff_pt = d_dosa_page_table_;
                if (d_past_len != nullptr) {
                    eff_d_past = d_dosa_eff_past_len_;
                } else {
                    eff_past = (dosa_topk_ << 7) + ((past_len + M) & 127) - M;
                }
            }
            const float* slot_bias = (d_global_kv_logit_bias_ &&
                                      slot_id < static_cast<int>(slot_has_photon_bias_.size()) &&
                                      slot_has_photon_bias_[size_t(slot_id)] != 0u)
                                         ? d_global_kv_logit_bias_
                                         : nullptr;
            if (M > 1 && HQ / HKV == 16 && D == 128) {
                const bool wo_iq = (!is_exl3_ && !use_iq_bf16_prefill && M >= 2 && (QD & 255) == 0 &&
                                    std::getenv("NEFON_NO_Q8IN") == nullptr &&
                                    ggml_q::supports_iq_linear_q8_in(lw.wo.type));
                if ((use_q8in && lw.wo.type == uint32_t(GgmlType::Q4_K) && (QD & 255) == 0) || wo_iq) {
                    const bool fused_i8 = (std::getenv("NEFON_NO_FUSED_ATTN_I8") == nullptr);
                    launch_mg_gqa_attention_kvarn(d_q_, ktiles, tile_bytes, ktail, vtail, eff_pt, d_attn_out_,
                                                  eff_past, M, HQ, HKV, v_bits, stream_,
                                                  d_gate_, d_attn_partial_,
                                                  nullptr, nullptr, eff_d_past,
                                                  verify_tree_active_ ? d_tree_mask_ : nullptr,
                                                  fused_i8 ? d_x_i8_ : nullptr,
                                                  fused_i8 ? d_x_scale_ : nullptr,
                                                  fused_i8 ? d_x_sum_ : nullptr,
                                                  slot_bias);
                    if (do_prof) cudaEventRecord(ev2, stream_);
                    if (!fused_i8) {
                        launch_mg_f32_to_i8(d_attn_out_, d_x_i8_, d_x_scale_, d_x_sum_, M, QD, stream_);
                    }
                    if (wo_iq) {
                        if (lw.wo.is_iq_t32) {
                            ggml_q::launch_ggml_iq_t32_linear_q8_in(lw.wo.type, lw.wo.ptr, d_x_i8_, d_x_scale_, d_res_, M, H, QD, stream_);
                        } else {
                            ggml_q::launch_ggml_iq_linear_q8_in(lw.wo.type, lw.wo.ptr, d_x_i8_, d_x_scale_, d_res_, M, H, QD, stream_);
                        }
                    } else if (lw.wo.is_q4k_t16) {
                        ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, M, H, QD, stream_, lw.wo.is_q4k_t16_kmaj);
                    } else {
                        ggml_q::launch_ggml_q4k_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, M, H, QD, stream_);
                    }
                } else {
                    launch_mg_gqa_attention_kvarn(d_q_, ktiles, tile_bytes, ktail, vtail, eff_pt, d_attn_out_,
                                                  eff_past, M, HQ, HKV, v_bits, stream_,
                                                  d_gate_, d_attn_partial_,
                                                  is_exl3_ ? nullptr : d_x_bf16_,
                                                  is_exl3_ ? d_exl3_x_f16_ : nullptr, eff_d_past,
                                                  verify_tree_active_ ? d_tree_mask_ : nullptr,
                                                  nullptr, nullptr, nullptr, slot_bias);
                    if (do_prof) cudaEventRecord(ev2, stream_);
                    if (is_exl3_) {
                        launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.wo.exl3, d_res_, nullptr, M, stream_);
                    } else {
                        linear_bf16_in(lw.wo, d_x_bf16_, d_res_, M);
                    }
                }
            } else {
                launch_mg_gqa_attention_kvarn(d_q_, ktiles, tile_bytes, ktail, vtail, eff_pt, d_attn_out_,
                                              eff_past, M, HQ, HKV, v_bits, stream_,
                                              d_gate_, (M == 1) ? d_attn_partial_ : nullptr,
                                              nullptr, nullptr, eff_d_past,
                                              nullptr, nullptr, nullptr, nullptr, slot_bias);
                if (do_prof) cudaEventRecord(ev2, stream_);
                linear_f32(lw.wo, d_attn_out_, d_res_, M);
            }
        } else if (!lw.is_swa && kv_int8_) {
            const size_t slot_s_stride = size_t(cache_cap) * size_t(HKV);
            const size_t s_stride = slot_s_stride;
            const size_t s_sc_off = 0ULL;
            int8_t* kc = d_global_k_cache_i8_ + size_t(lw.cache_ord) * layer_stride + s_kv_off;
            int8_t* vc = d_global_v_cache_i8_ + size_t(lw.cache_ord) * layer_stride + s_kv_off;
            float* ks  = d_global_k_scale_    + size_t(lw.cache_ord) * s_stride + s_sc_off;
            float* vs  = d_global_v_scale_    + size_t(lw.cache_ord) * s_stride + s_sc_off;
            if (is_batched) {
                launch_mg_kv_norm_rope_store_batched_i8(d_k_, d_v_, lw.k_norm, kc, vc, ks, vs,
                                                        d_batch_pos_, d_batch_slots_, slot_kv_stride, slot_s_stride,
                                                        M, HKV, theta, cfg_.rms_norm_eps, apply_rope, rope_neox_,
                                                        cache_cap, stream_, page_table, page_table_stride);
                launch_mg_gqa_attention_batched_i8(d_q_, kc, vc, ks, vs, d_gate_, d_attn_out_,
                                                   d_batch_pos_, d_batch_slots_, slot_kv_stride, slot_s_stride,
                                                   M, HQ, HKV, lw.is_swa ? cfg_.sliding_window : 0, cache_cap, stream_,
                                                   page_table, page_table_stride,
                                                   (M <= 16) ? d_attn_partial_ : nullptr);
                if (use_q8in && lw.wo.type == uint32_t(GgmlType::Q4_K) && (QD & 255) == 0) {
                    launch_mg_f32_to_i8(d_attn_out_, d_x_i8_, d_x_scale_, d_x_sum_, M, QD, stream_);
                    if (lw.wo.is_q4k_t16) {
                        ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, M, H, QD, stream_, lw.wo.is_q4k_t16_kmaj);
                    } else {
                        ggml_q::launch_ggml_q4k_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, M, H, QD, stream_);
                    }
                } else {
                    linear_f32(lw.wo, d_attn_out_, d_res_, M);
                }
            } else {
                launch_mg_kv_norm_rope_store_i8(d_k_, d_v_, lw.k_norm, kc, vc, ks, vs, past_len, M, HKV, D,
                                                cfg_.rope_dim, theta, cfg_.rms_norm_eps, apply_rope, rope_neox_,
                                                cache_cap, stream_, d_past_len, page_table,
                                                verify_tree_active_ ? d_tree_depth_ : nullptr);
                if (M > 1 && HQ / HKV == 16 && D == 128) {
                    const bool wo_iq = (!is_exl3_ && !use_iq_bf16_prefill && M >= 2 && (QD & 255) == 0 &&
                                        std::getenv("NEFON_NO_Q8IN") == nullptr &&
                                        ggml_q::supports_iq_linear_q8_in(lw.wo.type));
                    if ((use_q8in && lw.wo.type == uint32_t(GgmlType::Q4_K) && (QD & 255) == 0) || wo_iq) {
                        const bool fused_i8 = (std::getenv("NEFON_NO_FUSED_ATTN_I8") == nullptr);
                        launch_mg_gqa_attention_i8(d_q_, kc, vc, ks, vs, d_attn_out_, past_len, M, HQ, HKV, D,
                                                   lw.is_swa ? cfg_.sliding_window : 0, cache_cap, stream_,
                                                   d_gate_, d_attn_partial_, d_past_len, nullptr, page_table, nullptr,
                                                   verify_tree_active_ ? d_tree_mask_ : nullptr,
                                                   verify_tree_active_ ? d_tree_depth_ : nullptr,
                                                   fused_i8 ? d_x_i8_ : nullptr,
                                                   fused_i8 ? d_x_scale_ : nullptr,
                                                   fused_i8 ? d_x_sum_ : nullptr);
                        if (do_prof) cudaEventRecord(ev2, stream_);
                        if (!fused_i8) {
                            launch_mg_f32_to_i8(d_attn_out_, d_x_i8_, d_x_scale_, d_x_sum_, M, QD, stream_);
                        }
                        if (wo_iq) {
                            if (lw.wo.is_iq_t32) {
                                ggml_q::launch_ggml_iq_t32_linear_q8_in(lw.wo.type, lw.wo.ptr, d_x_i8_, d_x_scale_, d_res_, M, H, QD, stream_);
                            } else {
                                ggml_q::launch_ggml_iq_linear_q8_in(lw.wo.type, lw.wo.ptr, d_x_i8_, d_x_scale_, d_res_, M, H, QD, stream_);
                            }
                        } else if (lw.wo.is_q4k_t16) {
                            ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, M, H, QD, stream_, lw.wo.is_q4k_t16_kmaj);
                        } else {
                            ggml_q::launch_ggml_q4k_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, M, H, QD, stream_);
                        }
                    } else {
                        launch_mg_gqa_attention_i8(d_q_, kc, vc, ks, vs, d_attn_out_, past_len, M, HQ, HKV, D,
                                                   lw.is_swa ? cfg_.sliding_window : 0, cache_cap, stream_,
                                                   d_gate_, d_attn_partial_, d_past_len,
                                                   is_exl3_ ? nullptr : d_x_bf16_, page_table,
                                                   is_exl3_ ? d_exl3_x_f16_ : nullptr,
                                                   verify_tree_active_ ? d_tree_mask_ : nullptr,
                                                   verify_tree_active_ ? d_tree_depth_ : nullptr);
                        if (do_prof) cudaEventRecord(ev2, stream_);
                        if (is_exl3_) {
                            launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.wo.exl3, d_res_, nullptr, M, stream_);
                        } else {
                            linear_bf16_in(lw.wo, d_x_bf16_, d_res_, M);
                        }
                    }
                } else {
                    launch_mg_gqa_attention_i8(d_q_, kc, vc, ks, vs, d_attn_out_, past_len, M, HQ, HKV, D,
                                               lw.is_swa ? cfg_.sliding_window : 0, cache_cap, stream_,
                                               d_gate_, (M == 1) ? d_attn_partial_ : nullptr, d_past_len, nullptr, page_table);
                    if (do_prof) cudaEventRecord(ev2, stream_);
                    linear_f32(lw.wo, d_attn_out_, d_res_, M);
                }
            }
        } else {
            __half* k_cache = (lw.is_swa ? d_swa_k_cache_ : d_global_k_cache_) + size_t(lw.cache_ord) * layer_stride + s_kv_off;
            __half* v_cache = (lw.is_swa ? d_swa_v_cache_ : d_global_v_cache_) + size_t(lw.cache_ord) * layer_stride + s_kv_off;

            if (is_batched) {
                launch_mg_kv_norm_rope_store_batched(d_k_, d_v_, lw.k_norm, k_cache, v_cache,
                                                     d_batch_pos_, d_batch_slots_, slot_kv_stride,
                                                     M, HKV, theta, cfg_.rms_norm_eps, apply_rope, rope_neox_,
                                                     cache_cap, stream_, page_table, page_table_stride);
                launch_mg_gqa_attention_batched(d_q_, k_cache, v_cache, d_gate_, d_attn_out_,
                                                d_batch_pos_, d_batch_slots_, slot_kv_stride,
                                                M, HQ, HKV, lw.is_swa ? cfg_.sliding_window : 0, cache_cap, stream_,
                                                page_table, page_table_stride);
                if (use_q8in && lw.wo.type == uint32_t(GgmlType::Q4_K) && (QD & 255) == 0) {
                    launch_mg_f32_to_i8(d_attn_out_, d_x_i8_, d_x_scale_, d_x_sum_, M, QD, stream_);
                    if (lw.wo.is_q4k_t16) {
                        ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, M, H, QD, stream_, lw.wo.is_q4k_t16_kmaj);
                    } else {
                        ggml_q::launch_ggml_q4k_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, M, H, QD, stream_);
                    }
                } else {
                    linear_f32(lw.wo, d_attn_out_, d_res_, M);
                }
            } else {
                const float* slot_bias = (!lw.is_swa && d_global_kv_logit_bias_ &&
                                          slot_id < static_cast<int>(slot_has_photon_bias_.size()) &&
                                          slot_has_photon_bias_[size_t(slot_id)] != 0u)
                                             ? d_global_kv_logit_bias_
                                             : nullptr;
                launch_mg_kv_norm_rope_store(d_k_, d_v_, lw.k_norm, k_cache, v_cache, past_len, M, HKV, D,
                                             cfg_.rope_dim, theta, cfg_.rms_norm_eps, apply_rope, rope_neox_,
                                             cache_cap, stream_, d_past_len, page_table,
                                             verify_tree_active_ ? d_tree_depth_ : nullptr);

                if (M > 1 && HQ / HKV == 16 && D == 128) {
                    const bool wo_iq = (!is_exl3_ && !use_iq_bf16_prefill && M >= 2 && (QD & 255) == 0 &&
                                        std::getenv("NEFON_NO_Q8IN") == nullptr &&
                                        ggml_q::supports_iq_linear_q8_in(lw.wo.type));
                    if ((use_q8in && lw.wo.type == uint32_t(GgmlType::Q4_K) && (QD & 255) == 0) || wo_iq) {
                        const bool fused_i8 = (std::getenv("NEFON_NO_FUSED_ATTN_I8") == nullptr);
                        launch_mg_gqa_attention(d_q_, k_cache, v_cache, d_attn_out_, past_len, M, HQ, HKV, D,
                                                lw.is_swa ? cfg_.sliding_window : 0, cache_cap, stream_,
                                                d_gate_, d_attn_partial_, d_past_len,
                                                nullptr, page_table, nullptr,
                                                verify_tree_active_ ? d_tree_mask_ : nullptr,
                                                verify_tree_active_ ? d_tree_depth_ : nullptr,
                                                fused_i8 ? d_x_i8_ : nullptr,
                                                fused_i8 ? d_x_scale_ : nullptr,
                                                fused_i8 ? d_x_sum_ : nullptr,
                                                lw.is_swa ? nullptr : slot_bias);
                        if (do_prof) cudaEventRecord(ev2, stream_);
                        if (!fused_i8) {
                            launch_mg_f32_to_i8(d_attn_out_, d_x_i8_, d_x_scale_, d_x_sum_, M, QD, stream_);
                        }
                        if (wo_iq) {
                            if (lw.wo.is_iq_t32) {
                                ggml_q::launch_ggml_iq_t32_linear_q8_in(lw.wo.type, lw.wo.ptr, d_x_i8_, d_x_scale_, d_res_, M, H, QD, stream_);
                            } else {
                                ggml_q::launch_ggml_iq_linear_q8_in(lw.wo.type, lw.wo.ptr, d_x_i8_, d_x_scale_, d_res_, M, H, QD, stream_);
                            }
                        } else if (lw.wo.is_q4k_t16) {
                            ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, M, H, QD, stream_, lw.wo.is_q4k_t16_kmaj);
                        } else {
                            ggml_q::launch_ggml_q4k_linear_q8_in(lw.wo.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_res_, M, H, QD, stream_);
                        }
                    } else {
                        launch_mg_gqa_attention(d_q_, k_cache, v_cache, d_attn_out_, past_len, M, HQ, HKV, D,
                                                lw.is_swa ? cfg_.sliding_window : 0, cache_cap, stream_,
                                                d_gate_, d_attn_partial_, d_past_len,
                                                is_exl3_ ? nullptr : d_x_bf16_, page_table,
                                                is_exl3_ ? d_exl3_x_f16_ : nullptr,
                                                verify_tree_active_ ? d_tree_mask_ : nullptr,
                                                verify_tree_active_ ? d_tree_depth_ : nullptr,
                                                nullptr, nullptr, nullptr,
                                                lw.is_swa ? nullptr : slot_bias);
                        if (do_prof) cudaEventRecord(ev2, stream_);
                        if (is_exl3_) {
                            launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.wo.exl3, d_res_, nullptr, M, stream_);
                        } else {
                            linear_bf16_in(lw.wo, d_x_bf16_, d_res_, M);
                        }
                    }
                } else {
                    launch_mg_gqa_attention(d_q_, k_cache, v_cache, d_attn_out_, past_len, M, HQ, HKV, D,
                                            lw.is_swa ? cfg_.sliding_window : 0, cache_cap, stream_,
                                            d_gate_, (M == 1) ? d_attn_partial_ : nullptr, d_past_len, nullptr, page_table,
                                            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                            lw.is_swa ? nullptr : slot_bias);
                    linear_f32(lw.wo, d_attn_out_, d_res_, M);
                }
            }
        }
        if (do_prof) cudaEventRecord(ev3, stream_);

        const bool fg_iq = ggml_q::supports_iq_linear_q8_in(lw.ffn_gate.type);
        const bool fu_iq = ggml_q::supports_iq_linear_q8_in(lw.ffn_up.type);
        const bool fd_iq = ggml_q::supports_iq_linear_q8_in(lw.ffn_down.type);
        if (use_q8in && lw.ffn_gate.type == uint32_t(GgmlType::Q4_K) &&
            lw.ffn_up.type == uint32_t(GgmlType::Q4_K) && lw.ffn_down.type == uint32_t(GgmlType::Q4_K) &&
            (FF & 255) == 0) {
            launch_mg_rmsnorm_res_add_norm_i8(d_x_, d_res_, lw.post_attn_norm, lw.ffn_norm,
                                              d_x_i8_, d_x_scale_, d_x_sum_, M, H, cfg_.rms_norm_eps, stream_);
            bool gu_ok = false;
            if (lw.ffn_gate.is_q4k_t16 && lw.ffn_up.is_q4k_t16) {
                if (M <= 16 && lw.ffn_gate.is_q4k_t16_kmaj == lw.ffn_up.is_q4k_t16_kmaj) {
                    gu_ok = ggml_q::launch_ggml_q4k_t16_gate_up_silu_q8_in(
                        lw.ffn_gate.ptr, lw.ffn_up.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                        d_y_i8_, d_y_scale_, d_y_sum_, M, FF, H, stream_, lw.ffn_gate.is_q4k_t16_kmaj);
                }
                if (!gu_ok) {
                    gu_ok = ggml_q::launch_ggml_q4k_t16_linear_q8_in(
                                lw.ffn_gate.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_ffn_gate_, M, FF, H, stream_, lw.ffn_gate.is_q4k_t16_kmaj) &&
                            ggml_q::launch_ggml_q4k_t16_linear_q8_in(
                                lw.ffn_up.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_ffn_up_, M, FF, H, stream_, lw.ffn_up.is_q4k_t16_kmaj);
                    if (gu_ok) {
                        launch_mg_silu_mul_i8(d_ffn_gate_, d_ffn_up_, d_y_i8_, d_y_scale_, d_y_sum_, M, FF, stream_);
                    }
                }
            } else {
                gu_ok = ggml_q::launch_ggml_q4k_gate_up_silu_q8_in(
                    lw.ffn_gate.ptr, lw.ffn_up.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                    d_y_i8_, d_y_scale_, d_y_sum_, M, FF, H, stream_);
            }
            if (gu_ok) {
                if (do_prof) cudaEventRecord(ev4, stream_);
                if (lw.ffn_down.is_q4k_t16) {
                    ggml_q::launch_ggml_q4k_t16_linear_q8_in(lw.ffn_down.ptr, d_y_i8_, d_y_scale_, d_y_sum_,
                                                             d_res_, M, H, FF, stream_, lw.ffn_down.is_q4k_t16_kmaj);
                } else {
                    ggml_q::launch_ggml_q4k_linear_q8_in(lw.ffn_down.ptr, d_y_i8_, d_y_scale_, d_y_sum_,
                                                         d_res_, M, H, FF, stream_);
                }
            } else {
                launch_mg_rmsnorm_bf16(d_x_, lw.ffn_norm, d_x_bf16_, M, H, cfg_.rms_norm_eps, stream_);
                linear_bf16_in(lw.ffn_gate, d_x_bf16_, d_ffn_gate_, M);
                linear_bf16_in(lw.ffn_up, d_x_bf16_, d_ffn_up_, M);
                launch_mg_silu_mul(d_ffn_gate_, d_ffn_up_, size_t(M) * size_t(FF), stream_);
                linear_f32(lw.ffn_down, d_ffn_gate_, d_res_, M);
            }
        } else if (!is_exl3_ && !use_iq_bf16_prefill && M >= 2 && (H & 255) == 0 && (FF & 255) == 0 &&
                   std::getenv("NEFON_NO_Q8IN") == nullptr && (fg_iq || fu_iq || fd_iq)) {
            auto iq_ffn = [&](const QuantWeight& w, const int8_t* xi8, const float* xs, float* y_out, int N_dim, int K_dim, cudaStream_t s) {
                if (w.is_iq_t32) {
                    ggml_q::launch_ggml_iq_t32_linear_q8_in(w.type, w.ptr, xi8, xs, y_out, M, N_dim, K_dim, s);
                } else {
                    ggml_q::launch_ggml_iq_linear_q8_in(w.type, w.ptr, xi8, xs, y_out, M, N_dim, K_dim, s);
                }
            };
            bool iq_gu_fused = false;
            if (fg_iq && fu_iq) {
                launch_mg_rmsnorm_res_add_norm_i8(d_x_, d_res_, lw.post_attn_norm, lw.ffn_norm,
                                                  d_x_i8_, d_x_scale_, d_x_sum_, M, H, cfg_.rms_norm_eps, stream_);
                if (fd_iq && lw.ffn_gate.is_iq_t32 == lw.ffn_up.is_iq_t32 &&
                    (lw.ffn_gate.type == lw.ffn_up.type || (M <= 16 && lw.ffn_gate.is_iq_t32)) &&
                    (M > 16 || std::getenv("NEFON_NO_IQ_FUSED_GUS") == nullptr)) {
                    iq_gu_fused = lw.ffn_gate.is_iq_t32
                        ? ggml_q::launch_ggml_iq_t32_gate_up_silu_q8_in(
                              lw.ffn_gate.type, lw.ffn_gate.ptr,
                              lw.ffn_up.type, lw.ffn_up.ptr,
                              d_x_i8_, d_x_scale_, d_y_i8_, d_y_scale_, M, FF, H, stream_)
                        : ggml_q::launch_ggml_iq_gate_up_silu_q8_in(
                              lw.ffn_gate.type, lw.ffn_gate.ptr,
                              lw.ffn_up.type, lw.ffn_up.ptr,
                              d_x_i8_, d_x_scale_, d_y_i8_, d_y_scale_, M, FF, H, stream_);
                }
                if (!iq_gu_fused) {
                    if (aux_stream_ != nullptr && std::getenv("NEFON_NO_PAR_STREAMS") == nullptr) {
                        (void)cudaEventRecord(fork_ev_, stream_);
                        (void)cudaStreamWaitEvent(aux_stream_, fork_ev_, 0);
                        iq_ffn(lw.ffn_gate, d_x_i8_, d_x_scale_, d_ffn_gate_, FF, H, stream_);
                        iq_ffn(lw.ffn_up, d_x_i8_, d_x_scale_, d_ffn_up_, FF, H, aux_stream_);
                        (void)cudaEventRecord(join_ev_, aux_stream_);
                        (void)cudaStreamWaitEvent(stream_, join_ev_, 0);
                    } else {
                        iq_ffn(lw.ffn_gate, d_x_i8_, d_x_scale_, d_ffn_gate_, FF, H, stream_);
                        iq_ffn(lw.ffn_up, d_x_i8_, d_x_scale_, d_ffn_up_, FF, H, stream_);
                    }
                }
            } else {
                launch_mg_rmsnorm_res_add_norm_bf16(d_x_, d_res_, lw.post_attn_norm, lw.ffn_norm,
                                                    d_x_bf16_, M, H, cfg_.rms_norm_eps, stream_);
                if (fg_iq || fu_iq) {
                    launch_mg_rmsnorm_i8(d_x_, lw.ffn_norm, d_x_i8_, d_x_scale_, d_x_sum_, M, H, cfg_.rms_norm_eps, stream_);
                }
                if (fg_iq) iq_ffn(lw.ffn_gate, d_x_i8_, d_x_scale_, d_ffn_gate_, FF, H, stream_);
                else linear_bf16_in(lw.ffn_gate, d_x_bf16_, d_ffn_gate_, M);
                if (fu_iq) iq_ffn(lw.ffn_up, d_x_i8_, d_x_scale_, d_ffn_up_, FF, H, stream_);
                else linear_bf16_in(lw.ffn_up, d_x_bf16_, d_ffn_up_, M);
            }
            if (do_prof) cudaEventRecord(ev4, stream_);
            if (fd_iq) {
                if (!iq_gu_fused) {
                    launch_mg_silu_mul_i8(d_ffn_gate_, d_ffn_up_, d_y_i8_, d_y_scale_, d_y_sum_, M, FF, stream_);
                }
                iq_ffn(lw.ffn_down, d_y_i8_, d_y_scale_, d_res_, H, FF, stream_);
            } else {
                launch_mg_silu_mul(d_ffn_gate_, d_ffn_up_, size_t(M) * size_t(FF), stream_);
                linear_f32(lw.ffn_down, d_ffn_gate_, d_res_, M);
            }
        } else if (!is_exl3_ && M >= 16 && (H & 63) == 0) {
            launch_mg_rmsnorm_res_add_norm_bf16(d_x_, d_res_, lw.post_attn_norm, lw.ffn_norm,
                                                d_x_bf16_, M, H, cfg_.rms_norm_eps, stream_);
            if (lw.ffn_gate.type == uint32_t(GgmlType::Q4_K) &&
                lw.ffn_up.type == uint32_t(GgmlType::Q4_K) &&
                !lw.ffn_gate.is_q4k_t16 && !lw.ffn_up.is_q4k_t16 &&
                ggml_q::launch_ggml_q4k_gate_up_silu_wmma_bf16(
                    lw.ffn_gate.ptr, lw.ffn_up.ptr, d_x_bf16_, d_y_bf16_, M, FF, H, stream_)) {
                if (do_prof) cudaEventRecord(ev4, stream_);
                linear_bf16_in(lw.ffn_down, d_y_bf16_, d_res_, M);
            } else if (lw.ffn_gate.is_iq_t32 && lw.ffn_up.is_iq_t32 &&
                       M >= muse_iq_rocblas_min_m() &&
                       std::getenv("NEFON_NO_IQ_BF16_GU") == nullptr &&
                       ggml_q::launch_ggml_iq_t32_gate_up_silu_bf16_in(
                           lw.ffn_gate.type, lw.ffn_gate.ptr,
                           lw.ffn_up.type, lw.ffn_up.ptr,
                           d_x_bf16_, reinterpret_cast<__nv_bfloat16*>(d_ffn_gate_),
                           M, FF, H, d_w_bf16_, w_bf16_elems_,
                           d_y_bf16_, reinterpret_cast<__nv_bfloat16*>(d_ffn_up_),
                           cublas_, stream_)) {
                if (do_prof) cudaEventRecord(ev4, stream_);
                linear_bf16_in(lw.ffn_down, reinterpret_cast<const __nv_bfloat16*>(d_ffn_gate_), d_res_, M);
            } else {
                linear_bf16_in(lw.ffn_gate, d_x_bf16_, d_ffn_gate_, M);
                linear_bf16_in(lw.ffn_up, d_x_bf16_, d_ffn_up_, M);
                if (do_prof) cudaEventRecord(ev4, stream_);
                const size_t n_ff = size_t(M) * size_t(FF);
                mg_silu_mul_to_bf16_kernel<<<int((n_ff + 255) / 256), 256, 0, stream_>>>(
                    d_ffn_gate_, d_ffn_up_, d_x_bf16_, n_ff);
                linear_bf16_in(lw.ffn_down, d_x_bf16_, d_res_, M);
            }
        } else if (is_exl3_) {
            launch_mg_rmsnorm_res_add_norm_f16(d_x_, d_res_, lw.post_attn_norm, lw.ffn_norm,
                                               d_exl3_x_f16_, M, H, cfg_.rms_norm_eps, stream_);
            __half* fg16 = reinterpret_cast<__half*>(d_ffn_gate_);
            __half* fu16 = reinterpret_cast<__half*>(d_ffn_up_);
            const int gu_bits = lw.ffn_gate.exl3.bits;
            if (M <= 16 && (gu_bits == 3 || gu_bits == 4 || gu_bits == 5 || gu_bits == 6) &&
                lw.ffn_up.exl3.bits == gu_bits && (FF & 127) == 0) {
                Exl3MultiProj6 gu_spec{};
                gu_spec.count = 2;
                gu_spec.w[0] = &lw.ffn_gate.exl3;
                gu_spec.w[1] = &lw.ffn_up.exl3;
                gu_spec.fuse_silu_mul_out = d_exl3_x_f16_;
                launch_exl3_multi_linear_kbit(d_exl3_x_f16_, d_exl3_scratch_, gu_spec, M, gu_bits, stream_);
            } else {
                launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.ffn_gate.exl3, nullptr, fg16, M, stream_);
                launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.ffn_up.exl3, nullptr, fu16, M, stream_);
                launch_mg_silu_mul_f16_in(fg16, fu16, d_exl3_x_f16_, size_t(M) * size_t(FF), stream_);
            }
            if (do_prof) cudaEventRecord(ev4, stream_);
            launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.ffn_down.exl3, d_res_, nullptr, M, stream_);
        } else {
            launch_mg_rmsnorm_res_add(d_x_, d_res_, lw.post_attn_norm, M, H, cfg_.rms_norm_eps, stream_);
            launch_mg_rmsnorm(d_x_, lw.ffn_norm, d_x_norm_, M, H, cfg_.rms_norm_eps, stream_);
            linear_f32(lw.ffn_gate, d_x_norm_, d_ffn_gate_, M);
            linear_f32(lw.ffn_up, d_x_norm_, d_ffn_up_, M);
            launch_mg_silu_mul(d_ffn_gate_, d_ffn_up_, size_t(M) * size_t(FF), stream_);
            linear_f32(lw.ffn_down, d_ffn_gate_, d_res_, M);
        }
        bool fused_interlayer = false;
        if (l + 1 < cfg_.num_layers && !is_exl3_ &&
            std::getenv("NEFON_NO_FUSED_INTERLAYER_NORM") == nullptr) {
            const auto& nlw = layers_[size_t(l + 1)];
            const bool next_q8in = ((M >= (nlw.wq.is_q4k_t16 ? 1 : 2)) && M <= 16 && (H & 255) == 0 &&
                                    nlw.wq.type == uint32_t(GgmlType::Q4_K) &&
                                    nlw.wgate.type == uint32_t(GgmlType::Q4_K) &&
                                    nlw.wk.type == uint32_t(GgmlType::Q4_K) &&
                                    nlw.wv.type == uint32_t(GgmlType::Q4_K) &&
                                    std::getenv("NEFON_NO_Q8IN") == nullptr);
            const bool next_iq_qkv = (!use_iq_bf16_prefill && M >= 2 && (H & 255) == 0 &&
                                      (ggml_q::supports_iq_linear_q8_in(nlw.wq.type) ||
                                       ggml_q::supports_iq_linear_q8_in(nlw.wgate.type)) &&
                                      std::getenv("NEFON_NO_Q8IN") == nullptr);
            if (pre_i8_ready != nullptr && (next_q8in || next_iq_qkv)) {
                launch_mg_rmsnorm_res_add_norm_i8(d_x_, d_res_, lw.post_ffw_norm, nlw.attn_norm,
                                                  d_x_i8_, d_x_scale_, d_x_sum_, M, H, cfg_.rms_norm_eps, stream_);
                *pre_i8_ready = true;
                fused_interlayer = true;
            } else if (pre_bf16_ready != nullptr && M >= 16 && (H & 63) == 0 && !next_q8in && !next_iq_qkv) {
                launch_mg_rmsnorm_res_add_norm_bf16(d_x_, d_res_, lw.post_ffw_norm, nlw.attn_norm,
                                                    d_x_bf16_, M, H, cfg_.rms_norm_eps, stream_);
                *pre_bf16_ready = true;
                fused_interlayer = true;
            }
        }
        if (!fused_interlayer) {
            launch_mg_rmsnorm_res_add(d_x_, d_res_, lw.post_ffw_norm, M, H, cfg_.rms_norm_eps, stream_);
        }
        if (do_prof) {
            cudaEventRecord(ev5, stream_);
            cudaEventSynchronize(ev5);
            float d01 = 0, d12 = 0, d23 = 0, d34 = 0, d45 = 0;
            cudaEventElapsedTime(&d01, ev0, ev1);
            cudaEventElapsedTime(&d12, ev1, ev2);
            cudaEventElapsedTime(&d23, ev2, ev3);
            cudaEventElapsedTime(&d34, ev3, ev4);
            cudaEventElapsedTime(&d45, ev4, ev5);
            *prof_qkv += d01; *prof_attn += d12; *prof_wo += d23; *prof_ffn_gu += d34; *prof_ffn_dn += d45;
        }
}

void MuseGlimmerEngine::verify_block_impl(
    const int64_t* h_tokens,
    int B,
    int32_t* h_argmax_all,
    float* h_logits_all,
    int32_t* h_topk_ids,
    float* h_topk_vals,
    float* d_taps_out)
{
    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    if (B <= 0 || B > 16 || B > max_chunk_) {
        throw std::runtime_error("MuseGlimmerEngine::verify_block: invalid block size");
    }
    static constexpr int kTapLayers[5] = {2, 14, 26, 38, 50};
    const int H = cfg_.hidden_size;
    const int V = cfg_.vocab_size;
    const bool want_topk = (h_topk_ids != nullptr && h_topk_vals != nullptr);
    if (fixed_frame_global_ && cur_pos_ + B > fixed_frame_cfg_.frame_cap()) {
        compact_fixed_frame_slot(0, B);
    }

    auto run_out_proj = [&](bool allow_q8) {
        const float ls = (cfg_.logit_scale > 0.0f) ? cfg_.logit_scale : 1.0f;
        if (allow_q8 && w_output_.type == uint32_t(GgmlType::Q4_K) && (H & 255) == 0 &&
            std::getenv("NEFON_NO_Q8IN") == nullptr) {
            launch_mg_rmsnorm_i8(d_x_, w_out_norm_, d_x_i8_, d_x_scale_, d_x_sum_, B, H, cfg_.rms_norm_eps, stream_, ls);
            if (w_output_.is_q4k_t16) {
                ggml_q::launch_ggml_q4k_t16_linear_q8_in(w_output_.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_logits_, B, V, H, stream_, w_output_.is_q4k_t16_kmaj);
            } else {
                ggml_q::launch_ggml_q4k_linear_q8_in(w_output_.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_logits_, B, V, H, stream_);
            }
        } else if (allow_q8 && B >= 2 && B <= 16 && (H & 255) == 0 &&
                   std::getenv("NEFON_NO_Q8IN") == nullptr &&
                   ggml_q::supports_iq_linear_q8_in(w_output_.type)) {
            launch_mg_rmsnorm_i8(d_x_, w_out_norm_, d_x_i8_, d_x_scale_, d_x_sum_, B, H, cfg_.rms_norm_eps, stream_, ls);
            if (w_output_.is_iq_t32) {
                ggml_q::launch_ggml_iq_t32_linear_q8_in(w_output_.type, w_output_.ptr, d_x_i8_, d_x_scale_, d_logits_, B, V, H, stream_);
            } else {
                ggml_q::launch_ggml_iq_linear_q8_in(w_output_.type, w_output_.ptr, d_x_i8_, d_x_scale_, d_logits_, B, V, H, stream_);
            }
        } else {
            launch_mg_rmsnorm(d_x_, w_out_norm_, d_x_norm_, B, H, cfg_.rms_norm_eps, stream_);
            if (cfg_.logit_scale != 1.0f && cfg_.logit_scale > 0.0f) {
                launch_mg_scale_f32(d_x_norm_, cfg_.logit_scale, size_t(B) * size_t(H), stream_);
            }
            output_logits_f32(d_x_norm_, B);
        }
        if (h_logits_all != nullptr && cfg_.final_logit_softcapping > 0.0f) {
            launch_mg_softcap_f32(d_logits_, cfg_.final_logit_softcapping, B * logits_stride(), stream_);
        }
    };

    const bool use_tree = tree_mode_ && (B == 16) && (cur_pos_ >= 64) &&
                          (!use_kvarn_global_ || ((cur_pos_ & 127) + B < 128));

    if (use_m1_graph_ && B >= 4 && B <= 16 && h_logits_all == nullptr && h_argmax_all != nullptr &&
        cur_pos_ >= 64 && cur_pos_ + B <= max_seq_len_ &&
        (!use_kvarn_global_ || ((cur_pos_ & 127) + B < 128))) {
        cudaGraphExec_t& g_exec = use_tree
            ? (want_topk ? verify_topk_tree_graph_ : verify_tree_graph_)
            : (want_topk ? verify_topk_graph_ : verify_graph_);
        float*& g_taps = use_tree
            ? (want_topk ? verify_topk_tree_taps_ : verify_tree_graph_taps_)
            : (want_topk ? verify_topk_taps_ : verify_graph_taps_);
        int& g_b = use_tree
            ? (want_topk ? verify_topk_tree_b_ : verify_tree_graph_b_)
            : (want_topk ? verify_topk_b_ : verify_graph_b_);
        if (g_exec != nullptr && (g_taps != d_taps_out || g_b != B)) {
            (void)cudaGraphExecDestroy(g_exec);
            g_exec = nullptr;
        }
        int32_t tok32[16];
        for (int i = 0; i < B; ++i) {
            int64_t t = h_tokens[i];
            history_ids_.push_back(t);
            if (!slot_history_.empty()) slot_history_[0].push_back(t);
            if (t < 0 || t >= V) t = 0;
            tok32[i] = static_cast<int32_t>(t);
        }
        const int32_t past = cur_pos_;
        ensure_slot_pages(0, past + B);
        HF_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, tok32, size_t(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_cur_pos_, &past, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

        if (g_exec == nullptr) {
            cudaGraph_t graph = nullptr;
            HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
            verify_tree_active_ = use_tree;
            forward_chunk(nullptr, B, false, nullptr, d_taps_out, kTapLayers, d_taps_out ? 5 : 0, 0, nullptr, d_cur_pos_);
            verify_tree_active_ = false;
            run_out_proj(true);
            if (want_topk) {
                launch_mg_topk64_rows_f32(d_logits_, B, V, d_argmax_, d_topk_ids_, d_topk_vals_, stream_, logits_stride());
                if (cfg_.final_logit_softcapping > 0.0f) {
                    launch_mg_softcap_f32(d_topk_vals_, cfg_.final_logit_softcapping, B * 64, stream_);
                }
            } else {
                launch_mg_argmax_rows_f32(d_logits_, B, V, d_argmax_, stream_, logits_stride());
            }
            HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
            HF_CUDA_CHECK(cudaGraphInstantiate(&g_exec, graph, nullptr, nullptr, 0));
            HF_CUDA_CHECK(cudaGraphDestroy(graph));
            g_taps = d_taps_out;
            g_b = B;
        }
        HF_CUDA_CHECK(cudaGraphLaunch(g_exec, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(h_argmax_all, d_argmax_, size_t(B) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        if (want_topk) {
            HF_CUDA_CHECK(cudaMemcpyAsync(h_topk_ids, d_topk_ids_, size_t(B) * 64ULL * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
            HF_CUDA_CHECK(cudaMemcpyAsync(h_topk_vals, d_topk_vals_, size_t(B) * 64ULL * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        cur_pos_ += B;
        slot_pos_[0] = cur_pos_;
        return;
    }

    forward_chunk(h_tokens, B, false, nullptr, d_taps_out, kTapLayers, d_taps_out ? 5 : 0);
    run_out_proj(B >= 4 && B <= 16);

    if (want_topk) {
        launch_mg_topk64_rows_f32(d_logits_, B, V, d_argmax_, d_topk_ids_, d_topk_vals_, stream_, logits_stride());
        if (cfg_.final_logit_softcapping > 0.0f) {
            launch_mg_softcap_f32(d_topk_vals_, cfg_.final_logit_softcapping, B * 64, stream_);
        }
        if (h_argmax_all != nullptr) {
            HF_CUDA_CHECK(cudaMemcpyAsync(h_argmax_all, d_argmax_, size_t(B) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(h_topk_ids, d_topk_ids_, size_t(B) * 64ULL * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(h_topk_vals, d_topk_vals_, size_t(B) * 64ULL * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
    } else if (h_logits_all != nullptr) {
        const int lstride = logits_stride();
        if (lstride != V && B > 1) {
            HF_CUDA_CHECK(cudaMemcpy2DAsync(h_logits_all, size_t(V) * sizeof(float),
                                            d_logits_, size_t(lstride) * sizeof(float),
                                            size_t(V) * sizeof(float), size_t(B),
                                            cudaMemcpyDeviceToHost, stream_));
        } else {
            HF_CUDA_CHECK(cudaMemcpyAsync(h_logits_all, d_logits_, size_t(B) * size_t(V) * sizeof(float),
                                          cudaMemcpyDeviceToHost, stream_));
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        if (h_argmax_all != nullptr) {
            for (int b = 0; b < B; ++b) {
                const float* row = h_logits_all + size_t(b) * size_t(V);
                int32_t best = 0;
                float bv = row[0];
                for (int i = 1; i < V; ++i) {
                    if (row[i] > bv) { bv = row[i]; best = i; }
                }
                h_argmax_all[b] = best;
            }
        }
    } else if (h_argmax_all != nullptr) {
        launch_mg_argmax_rows_f32(d_logits_, B, V, d_argmax_, stream_, logits_stride());
        HF_CUDA_CHECK(cudaMemcpyAsync(h_argmax_all, d_argmax_, size_t(B) * sizeof(int32_t),
                                      cudaMemcpyDeviceToHost, stream_));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
}

void MuseGlimmerEngine::verify_block_topk64(
    const int64_t* h_tokens,
    int B,
    int32_t* h_argmax_all,
    int32_t* h_topk_ids,
    float* h_topk_vals,
    float* d_taps_out)
{
    verify_block_impl(h_tokens, B, h_argmax_all, nullptr, h_topk_ids, h_topk_vals, d_taps_out);
}

void MuseGlimmerEngine::verify_block(
    const int64_t* h_tokens,
    int B,
    int32_t* h_argmax_all,
    float* h_logits_all,
    float* d_taps_out)
{
    verify_block_impl(h_tokens, B, h_argmax_all, h_logits_all, nullptr, nullptr, d_taps_out);
}

int32_t MuseGlimmerEngine::prefill_slot(int slot, const int64_t* h_tokens, int num_tokens, float* h_logits_out) {
    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    if (slot < 0 || slot >= max_batch_slots_) {
        throw std::runtime_error("MuseGlimmerEngine::prefill_slot: invalid slot");
    }
    if (num_tokens <= 0) return 0;

    if (enable_photon_ && num_tokens >= photon_min_tokens_) {
        bool run_photon = true;
        bool dense_large = false;
        std::unordered_map<int64_t, int> probe_freq;
        if (enable_photon_dsa_ && photon_compress_ < 2) {
            const int probe_s = std::min(256, num_tokens);
            const int probe_e = std::max(probe_s, num_tokens - std::min(2048, num_tokens / 4));
            const int probe_n = probe_e - probe_s;
            if (probe_n >= 256) {
                probe_freq.reserve(static_cast<size_t>(probe_n));
                for (int i = probe_s; i < probe_e; ++i) {
                    ++probe_freq[h_tokens[i]];
                }
                const float unique_ratio = static_cast<float>(probe_freq.size()) / static_cast<float>(probe_n);
                if (unique_ratio > 0.05f) {
                    run_photon = false;
                }
            }
        }

        const int C = (photon_compress_ >= 2) ? photon_compress_
                    : (dense_large ? ((num_tokens >= 49152) ? 16 : 8)
                                   : ((num_tokens >= 24576) ? 32 : 8));
        const int cap_head = dense_large ? 1024 : 512;
        const int cap_tail = dense_large ? 4096 : std::min(2048, std::max(256, num_tokens / 4));
        const int h_cfg = dense_large ? std::max(photon_head_tokens_, cap_head) : std::min(photon_head_tokens_, cap_head);
        const int t_cfg = std::max(photon_tail_tokens_, cap_tail);
        const int head = std::min(h_cfg, num_tokens);
        const int tail = std::min(t_cfg, num_tokens - head);
        const int mid_raw = num_tokens - head - tail;
        const int mid_aligned = (mid_raw / C) * C;
        const int rem_tail = num_tokens - head - mid_aligned;
        if (run_photon && mid_aligned >= 256) {
            std::unordered_map<int64_t, int> freq;
            std::vector<uint8_t> is_salient;
            const int n_win = mid_aligned / C;
            if (enable_photon_dsa_) {
                freq.reserve(static_cast<size_t>(mid_aligned));
                for (int i = 0; i < mid_aligned; ++i) {
                    ++freq[h_tokens[head + i]];
                }
                is_salient.assign(static_cast<size_t>(n_win), 0);
                // Group into contiguous macro-blocks (256-tok for dense_large, 128-tok otherwise)
                // so we preserve up to 1024 salient tokens without fragmenting forward_chunk.
                const int group_wins = dense_large ? std::max(1, 256 / C) : std::max(1, 128 / C);
                const int n_groups = (n_win + group_wins - 1) / group_wins;
                const int max_groups = dense_large ? std::min(8, std::max(2, n_groups / 8)) : std::min(8, std::max(2, n_groups / 8));
                std::vector<std::pair<float, int>> scored;
                scored.reserve(static_cast<size_t>(n_groups));
                for (int g = 0; g < n_groups; ++g) {
                    const int w0 = g * group_wins;
                    const int w1 = std::min(n_win, w0 + group_wins);
                    float score = 0.0f;
                    for (int w = w0; w < w1; ++w) {
                        for (int j = 0; j < C; ++j) {
                            const int f = freq[h_tokens[head + w * C + j]];
                            if (f <= 2) {
                                score += 1.0f / static_cast<float>(f);
                            } else if (f <= 8) {
                                score += 0.1f / static_cast<float>(f);
                            }
                        }
                    }
                    if (score > 0.0f) {
                        score += 1e-4f * static_cast<float>(g) / static_cast<float>(std::max(1, n_groups));
                        scored.emplace_back(score, g);
                    }
                }
                const size_t keep = std::min(static_cast<size_t>(max_groups), scored.size());
                std::vector<int> chosen_groups;
                if (hf::photon_bm25_mmr_enabled() && n_groups > 0 && num_tokens > 0) {
                    const int64_t* q_src = h_tokens;
                    const int q_total = num_tokens;
                    const int q_take = std::min(256, q_total);
                    std::vector<hf::LexicalSpan> g_spans;
                    g_spans.reserve(static_cast<size_t>(n_groups));
                    std::vector<float> rarity_prior(static_cast<size_t>(n_groups), 0.0f);
                    for (const auto& sc_g : scored) {
                        if (sc_g.second >= 0 && sc_g.second < n_groups) {
                            rarity_prior[static_cast<size_t>(sc_g.second)] = sc_g.first;
                        }
                    }
                    for (int g = 0; g < n_groups; ++g) {
                        const int w0 = g * group_wins;
                        const int w1 = std::min(n_win, w0 + group_wins);
                        g_spans.push_back({
                            head + w0 * C,
                            head + w1 * C,
                            0.15f * rarity_prior[static_cast<size_t>(g)]
                        });
                    }
                    hf::LexicalScoreConfig lcfg;
                    lcfg.intent_tail_len = std::min(128, q_take);
                    lcfg.rare_entity_df_cap = 3;
                    lcfg.max_starved_lifts = std::max(2, max_groups / 2);
                    lcfg.min_score = 1e-4f;
                    chosen_groups = hf::select_spans_bm25_mmr(
                        h_tokens, num_tokens, g_spans,
                        q_src + (q_total - q_take), q_take,
                        max_groups, lcfg);
                }
                if (chosen_groups.empty() && keep > 0) {
                    std::partial_sort(scored.begin(), scored.begin() + static_cast<ptrdiff_t>(keep), scored.end(),
                                      [](const auto& a, const auto& b) { return a.first > b.first; });
                    chosen_groups.reserve(keep);
                    for (size_t k = 0; k < keep; ++k) {
                        chosen_groups.push_back(scored[k].second);
                    }
                }
                for (int g : chosen_groups) {
                    // Include a +/- 1-window halo around each salient macro-block so identifiers
                    // or sentences straddling a 128-token boundary are never sliced in half.
                    const int w0 = std::max(0, g * group_wins - 1);
                    const int w1 = std::min(n_win, (g + 1) * group_wins + 1);
                    for (int w = w0; w < w1; ++w) {
                        is_salient[static_cast<size_t>(w)] = 1;
                    }
                }
                if (slot >= 0 && slot < static_cast<int>(slot_pinned_exact_ranges_.size()) &&
                    !slot_pinned_exact_ranges_[static_cast<size_t>(slot)].empty()) {
                    for (const auto& iv : slot_pinned_exact_ranges_[static_cast<size_t>(slot)]) {
                        if (iv.second <= head || iv.first >= head + mid_aligned) continue;
                        const int w0 = std::max(0, (iv.first - head) / C);
                        const int w1 = std::min(n_win, (iv.second - head + C - 1) / C);
                        for (int w = w0; w < w1; ++w) {
                            is_salient[static_cast<size_t>(w)] = 1;
                        }
                    }
                    slot_pinned_exact_ranges_[static_cast<size_t>(slot)].clear();
                }
            }
                if (slot == 0 && last_prefill_compressed_from_ < 0) {
                    last_prefill_compressed_from_ = static_cast<int>(history_ids_.size()) + head;
                }
                slot_history_[size_t(slot)].insert(slot_history_[size_t(slot)].end(), h_tokens, h_tokens + num_tokens);
                if (slot == 0) {
                    history_ids_.insert(history_ids_.end(), h_tokens, h_tokens + num_tokens);
                }
                struct SuppressGuard {
                    bool& f;
                    explicit SuppressGuard(bool& flag) : f(flag) { f = true; }
                    ~SuppressGuard() { f = false; }
                } suppress_guard(suppress_history_);
                slot_photon_l02_pos_[size_t(slot)] = slot_pos_[size_t(slot)];
                for (int off = 0; off < head; off += max_chunk_) {
                    const int c = std::min(max_chunk_, head - off);
                    forward_chunk(h_tokens + off, c, false, nullptr, nullptr, nullptr, 0, slot, nullptr);
                }
                slot_photon_l02_pos_[size_t(slot)] = slot_pos_[size_t(slot)];
                if (enable_photon_dsa_) {
                    int w = 0;
                    while (w < n_win) {
                        if (is_salient[static_cast<size_t>(w)]) {
                            int w_end = w + 1;
                            while (w_end < n_win && is_salient[static_cast<size_t>(w_end)]) ++w_end;
                            const int tok_start = head + w * C;
                            const int tok_len = (w_end - w) * C;
                            for (int off = 0; off < tok_len; off += max_chunk_) {
                                const int c = std::min(max_chunk_, tok_len - off);
                                forward_chunk(h_tokens + tok_start + off, c, false, nullptr, nullptr, nullptr, 0, slot, nullptr);
                            }
                            w = w_end;
                        } else {
                            int w_end = w + 1;
                            while (w_end < n_win && !is_salient[static_cast<size_t>(w_end)]) ++w_end;
                            const int run_wins = w_end - w;
                            const int max_wins_chunk = std::min(max_chunk_, 480);
                            for (int wo = 0; wo < run_wins; wo += max_wins_chunk) {
                                const int wc = std::min(max_wins_chunk, run_wins - wo);
                                forward_photon_chunk(h_tokens + head + (w + wo) * C, wc, C, slot);
                            }
                            w = w_end;
                        }
                        if (slot == 0 && cancel_check_ && cancel_check_()) return 0;
                    }
                } else {
                    const int max_wins_chunk = std::min(max_chunk_, 480);
                    for (int off = 0; off < mid_aligned; ) {
                        const int wc = std::min(max_wins_chunk, (mid_aligned - off) / C);
                        forward_photon_chunk(h_tokens + head + off, wc, C, slot);
                        off += wc * C;
                        if (slot == 0 && cancel_check_ && cancel_check_()) return 0;
                    }
                }
                int32_t last_tok = 0;
                const int rem_aligned = (slot == 0 && use_kvarn_global_)
                    ? (((cur_pos_ + rem_tail) & ~127) - cur_pos_)
                    : 0;
                for (int off = 0; off < rem_tail; ) {
                    int c = std::min(max_chunk_, rem_tail - off);
                    if (rem_aligned > 0 && off < rem_aligned && off + c > rem_aligned) {
                        c = rem_aligned - off;
                    }
                    const bool is_last = (off + c == rem_tail);
                    last_tok = forward_chunk(h_tokens + head + mid_aligned + off, c, is_last, is_last ? h_logits_out : nullptr,
                                             nullptr, nullptr, 0, slot, nullptr);
                    off += c;
                    if (rem_aligned > 0 && off == rem_aligned && off < rem_tail) {
                        save_prefill_checkpoint();
                    }
                }
                return last_tok;
        }
    }

    if (fixed_frame_global_) {
        int32_t last_tok = 0;
        const int fcap = fixed_frame_cfg_.frame_cap();
        const int max_step = std::max(1, std::min(dense_chunk_, fixed_frame_cfg_.bridge_cap));
        int offset = 0;
        while (offset < num_tokens) {
            if (slot_pos_[size_t(slot)] >= fcap) {
                compact_fixed_frame_slot(slot, 1);
            }
            const int free_room = std::max(1, fcap - slot_pos_[size_t(slot)]);
            int chunk = std::min({dense_chunk_, num_tokens - offset, free_room});
            if (slot_pos_[size_t(slot)] >= fixed_frame_cfg_.tail_start()) {
                chunk = std::min(chunk, max_step);
            }
            const bool is_last = (offset + chunk == num_tokens);
            last_tok = forward_chunk(h_tokens + offset, chunk, is_last, is_last ? h_logits_out : nullptr,
                                     nullptr, nullptr, 0, slot, nullptr);
            slot_logical_pos_[size_t(slot)] += chunk;
            offset += chunk;
            if (!is_last && cancel_check_ && cancel_check_()) {
                return 0;
            }
        }
        return last_tok;
    }

    int32_t last_tok = 0;
    const int aligned_end = (slot == 0 && use_kvarn_global_)
        ? (((cur_pos_ + num_tokens) & ~127) - cur_pos_)
        : 0;
    int offset = 0;
    while (offset < num_tokens) {
        int chunk = std::min(dense_chunk_, num_tokens - offset);
        if (aligned_end > 0 && offset < aligned_end && offset + chunk > aligned_end) {
            chunk = aligned_end - offset;
        }
        const bool is_last = (offset + chunk == num_tokens);
        last_tok = forward_chunk(h_tokens + offset, chunk, is_last, is_last ? h_logits_out : nullptr,
                                 nullptr, nullptr, 0, slot, nullptr);
        offset += chunk;
        if (aligned_end > 0 && offset == aligned_end && offset < num_tokens) {
            save_prefill_checkpoint();
        }
        if (slot == 0 && !is_last && cancel_check_ && cancel_check_()) {
            return 0;
        }
    }
    return last_tok;
}

void MuseGlimmerEngine::batched_decode_step(
    const int* h_slots,
    const int64_t* h_tokens,
    int B,
    int32_t* h_argmax_out,
    float* h_logits_out)
{
    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    if (B <= 0 || B > max_batch_slots_ || B > max_chunk_) {
        throw std::runtime_error("MuseGlimmerEngine::batched_decode_step: invalid batch size");
    }
    const int H = cfg_.hidden_size;
    const int V = cfg_.vocab_size;

    const bool use_q8_out = (B >= 4 && B <= 16 && w_output_.type == uint32_t(GgmlType::Q4_K) &&
                             (H & 255) == 0 && (cfg_.logit_scale == 1.0f || cfg_.logit_scale <= 0.0f) &&
                             std::getenv("NEFON_NO_Q8IN") == nullptr);

    if (fixed_frame_global_) {
        for (int m = 0; m < B; ++m) {
            const int s = h_slots[m];
            if (s >= 0 && s < max_batch_slots_ && slot_pos_[size_t(s)] + 1 > fixed_frame_cfg_.frame_cap()) {
                compact_fixed_frame_slot(s, 1);
            }
        }
    }
    if (use_m1_graph_ && B >= 1 && B <= 16 && h_logits_out == nullptr && h_argmax_out != nullptr &&
        (!use_kvarn_global_ || (B == 1 && (slot_pos_[size_t(h_slots[0])] & 127) + 1 < 128))) {
        int32_t tok32[16];
        int32_t bslots[16];
        int32_t bpos[16];
        for (int m = 0; m < B; ++m) {
            const int s = h_slots[m];
            if (s < 0 || s >= max_batch_slots_ || slot_pos_[size_t(s)] + 1 > max_seq_len_) {
                throw std::runtime_error("MuseGlimmerEngine::batched_decode_step: invalid slot or overflow");
            }
            int64_t t = h_tokens[m];
            if (t < 0 || t >= V) t = 0;
            tok32[m]  = static_cast<int32_t>(t);
            bslots[m] = s;
            bpos[m]   = slot_pos_[size_t(s)];
            ensure_slot_pages(s, bpos[m] + 1);
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, tok32, size_t(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_batch_slots_, bslots, size_t(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_batch_pos_, bpos, size_t(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

        if (batched_graphs_[B] == nullptr) {
            cudaGraph_t graph = nullptr;
            HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
            forward_chunk(nullptr, B, false, nullptr, nullptr, nullptr, 0, 0, h_slots, d_cur_pos_);
            if (use_q8_out) {
                const float ls = (cfg_.logit_scale > 0.0f) ? cfg_.logit_scale : 1.0f;
                launch_mg_rmsnorm_i8(d_x_, w_out_norm_, d_x_i8_, d_x_scale_, d_x_sum_, B, H, cfg_.rms_norm_eps, stream_, ls);
                if (w_output_.is_q4k_t16) {
                    ggml_q::launch_ggml_q4k_t16_linear_q8_in(w_output_.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_logits_, B, V, H, stream_, w_output_.is_q4k_t16_kmaj);
                } else {
                    ggml_q::launch_ggml_q4k_linear_q8_in(w_output_.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_logits_, B, V, H, stream_);
                }
            } else {
                launch_mg_rmsnorm(d_x_, w_out_norm_, d_x_norm_, B, H, cfg_.rms_norm_eps, stream_);
                if (cfg_.logit_scale != 1.0f && cfg_.logit_scale > 0.0f) {
                    launch_mg_scale_f32(d_x_norm_, cfg_.logit_scale, size_t(B) * size_t(H), stream_);
                }
                output_logits_f32(d_x_norm_, B);
            }
            launch_mg_argmax_rows_f32(d_logits_, B, V, d_argmax_, stream_, logits_stride());
            HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
            HF_CUDA_CHECK(cudaGraphInstantiate(&batched_graphs_[B], graph, nullptr, nullptr, 0));
            HF_CUDA_CHECK(cudaGraphDestroy(graph));
        } else {
            for (int m = 0; m < B; ++m) {
                slot_pos_[size_t(h_slots[m])] += 1;
            }
        }
        HF_CUDA_CHECK(cudaGraphLaunch(batched_graphs_[B], stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(h_argmax_out, d_argmax_, size_t(B) * sizeof(int32_t),
                                      cudaMemcpyDeviceToHost, stream_));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        return;
    }

    forward_chunk(h_tokens, B, false, nullptr, nullptr, nullptr, 0, 0, h_slots);
    if (use_q8_out) {
        const float ls = (cfg_.logit_scale > 0.0f) ? cfg_.logit_scale : 1.0f;
        launch_mg_rmsnorm_i8(d_x_, w_out_norm_, d_x_i8_, d_x_scale_, d_x_sum_, B, H, cfg_.rms_norm_eps, stream_, ls);
        if (w_output_.is_q4k_t16) {
            ggml_q::launch_ggml_q4k_t16_linear_q8_in(w_output_.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_logits_, B, V, H, stream_, w_output_.is_q4k_t16_kmaj);
        } else {
            ggml_q::launch_ggml_q4k_linear_q8_in(w_output_.ptr, d_x_i8_, d_x_scale_, d_x_sum_, d_logits_, B, V, H, stream_);
        }
    } else {
        launch_mg_rmsnorm(d_x_, w_out_norm_, d_x_norm_, B, H, cfg_.rms_norm_eps, stream_);
        if (cfg_.logit_scale != 1.0f && cfg_.logit_scale > 0.0f) {
            launch_mg_scale_f32(d_x_norm_, cfg_.logit_scale, size_t(B) * size_t(H), stream_);
        }
        output_logits_f32(d_x_norm_, B);
    }

    if (h_logits_out != nullptr) {
        const int lstride = logits_stride();
        if (cfg_.final_logit_softcapping > 0.0f) {
            launch_mg_softcap_f32(d_logits_, cfg_.final_logit_softcapping, B * lstride, stream_);
        }
        if (lstride != V && B > 1) {
            HF_CUDA_CHECK(cudaMemcpy2DAsync(h_logits_out, size_t(V) * sizeof(float),
                                            d_logits_, size_t(lstride) * sizeof(float),
                                            size_t(V) * sizeof(float), size_t(B),
                                            cudaMemcpyDeviceToHost, stream_));
        } else {
            HF_CUDA_CHECK(cudaMemcpyAsync(h_logits_out, d_logits_, size_t(B) * size_t(V) * sizeof(float),
                                          cudaMemcpyDeviceToHost, stream_));
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        if (h_argmax_out != nullptr) {
            for (int b = 0; b < B; ++b) {
                const float* row = h_logits_out + size_t(b) * size_t(V);
                int32_t best = 0;
                float bv = row[0];
                for (int i = 1; i < V; ++i) {
                    if (row[i] > bv) { bv = row[i]; best = i; }
                }
                h_argmax_out[b] = best;
            }
        }
    } else if (h_argmax_out != nullptr) {
        launch_mg_argmax_rows_f32(d_logits_, B, V, d_argmax_, stream_, logits_stride());
        HF_CUDA_CHECK(cudaMemcpyAsync(h_argmax_out, d_argmax_, size_t(B) * sizeof(int32_t),
                                      cudaMemcpyDeviceToHost, stream_));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
}

int32_t MuseGlimmerEngine::prefill(const int64_t* h_tokens, int num_tokens, float* h_logits_out) {
    return prefill_slot(0, h_tokens, num_tokens, h_logits_out);
}

void MuseGlimmerEngine::forward_photon_chunk(const int64_t* h_tokens, int M_out, int C, int slot_id) {
    if (M_out <= 0 || M_out > max_chunk_ || M_out > 480) {
        throw std::runtime_error("MuseGlimmerEngine: PHOTON M_out exceeds buffer");
    }
    if (slot_pos_[size_t(slot_id)] + M_out > max_seq_len_) {
        throw std::runtime_error("MuseGlimmerEngine: PHOTON sequence exceeds max_seq_len");
    }

    const int H   = cfg_.hidden_size;
    const int FF  = cfg_.intermediate_size;
    const int HQ  = cfg_.num_heads;
    const int HKV = cfg_.num_kv_heads;
    const int D   = cfg_.head_dim;
    const int QD  = cfg_.q_dim();
    const int KVD = cfg_.kv_dim();

    auto run_layer = [&](int l, int cur_m, int past_len) {
        const auto& lw = layers_[size_t(l)];
        const bool use_q8in_p = (cur_m >= 4 && cur_m < 16 && (H & 255) == 0 &&
                                 lw.wq.type == uint32_t(GgmlType::Q4_K) &&
                                 lw.wgate.type == uint32_t(GgmlType::Q4_K) &&
                                 lw.wk.type == uint32_t(GgmlType::Q4_K) &&
                                 lw.wv.type == uint32_t(GgmlType::Q4_K) &&
                                 std::getenv("NEFON_NO_Q8IN") == nullptr);
        if (use_q8in_p) {
            launch_mg_rmsnorm_i8(d_x_, lw.attn_norm, d_x_i8_, d_x_scale_, d_x_sum_, cur_m, H, cfg_.rms_norm_eps, stream_);
            if (lw.wq.is_q4k_t16) {
                ggml_q::launch_ggml_q4k_t16_quad_q8_in(lw.wq.ptr, lw.wgate.ptr, lw.wk.ptr, lw.wv.ptr,
                                                       d_x_i8_, d_x_scale_, d_x_sum_,
                                                       d_q_, d_gate_, d_k_, d_v_,
                                                       cur_m, QD, QD, KVD, KVD, H, stream_, lw.wq.is_q4k_t16_kmaj);
            } else {
                ggml_q::launch_ggml_q4k_pair_q8_in(lw.wq.ptr, lw.wgate.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                                                   d_q_, d_gate_, cur_m, QD, H, stream_);
                ggml_q::launch_ggml_q4k_pair_q8_in(lw.wk.ptr, lw.wv.ptr, d_x_i8_, d_x_scale_, d_x_sum_,
                                                   d_k_, d_v_, cur_m, KVD, H, stream_);
            }
        } else if (!is_exl3_ && cur_m >= 16) {
            launch_mg_rmsnorm_bf16(d_x_, lw.attn_norm, d_x_bf16_, cur_m, H, cfg_.rms_norm_eps, stream_);
            if (lw.wq.is_q4k_t16 || lw.wgate.is_q4k_t16 || lw.wk.is_q4k_t16 || lw.wv.is_q4k_t16 ||
                lw.wq.is_iq_t32 || lw.wgate.is_iq_t32 || lw.wk.is_iq_t32 || lw.wv.is_iq_t32) {
                linear_bf16_in(lw.wq, d_x_bf16_, d_q_, cur_m);
                linear_bf16_in(lw.wgate, d_x_bf16_, d_gate_, cur_m);
                linear_bf16_in(lw.wk, d_x_bf16_, d_k_, cur_m);
                linear_bf16_in(lw.wv, d_x_bf16_, d_v_, cur_m);
            } else {
                ggml_q::launch_ggml_linear_pair_bf16_in(lw.wq.type, lw.wq.ptr, lw.wgate.type, lw.wgate.ptr,
                                                        d_x_bf16_, d_q_, d_gate_, cur_m, QD, H,
                                                        d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
                ggml_q::launch_ggml_linear_pair_bf16_in(lw.wk.type, lw.wk.ptr, lw.wv.type, lw.wv.ptr,
                                                        d_x_bf16_, d_k_, d_v_, cur_m, KVD, H,
                                                        d_w_bf16_, w_bf16_elems_, d_y_bf16_, cublas_, stream_);
            }
        } else if (is_exl3_) {
            launch_mg_rmsnorm_f16(d_x_, lw.attn_norm, d_exl3_x_f16_, cur_m, H, cfg_.rms_norm_eps, stream_);
            launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.wq.exl3, d_q_, nullptr, cur_m, stream_);
            launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.wk.exl3, d_k_, nullptr, cur_m, stream_);
            launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.wv.exl3, d_v_, nullptr, cur_m, stream_);
            launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.wgate.exl3, d_gate_, nullptr, cur_m, stream_);
        } else {
            launch_mg_rmsnorm(d_x_, lw.attn_norm, d_x_norm_, cur_m, H, cfg_.rms_norm_eps, stream_);
            linear_f32(lw.wq, d_x_norm_, d_q_, cur_m);
            linear_f32(lw.wk, d_x_norm_, d_k_, cur_m);
            linear_f32(lw.wv, d_x_norm_, d_v_, cur_m);
            linear_f32(lw.wgate, d_x_norm_, d_gate_, cur_m);
        }

        const int cache_cap = lw.is_swa ? swa_cap_ : (num_global_pages_ * MG_KV_PAGE_SIZE);
        const size_t slot_kv_stride = size_t(cache_cap) * size_t(KVD);
        const size_t layer_stride = lw.is_swa ? (size_t(max_batch_slots_) * slot_kv_stride) : slot_kv_stride;
        const size_t s_kv_off = lw.is_swa ? (size_t(slot_id) * slot_kv_stride) : 0ULL;
        const int32_t* page_table = lw.is_swa ? nullptr : (d_global_page_table_ + size_t(slot_id) * size_t(max_pages_per_slot_));
        const float theta = lw.is_swa ? cfg_.rope_theta_swa : cfg_.rope_theta;

        if (!lw.is_swa) ensure_slot_pages(slot_id, past_len + cur_m);

        launch_mg_q_norm_rope(d_q_, lw.q_norm, past_len, cur_m, HQ, D, cfg_.rope_dim, theta,
                              cfg_.rms_norm_eps, lw.is_swa, rope_neox_, stream_);
        if (!lw.is_swa && use_kvarn_global_) {
            const int v_bits = (kvarn_mode_ == kvarn::KVarNMode::K4V2) ? 2 : 4;
            const size_t tile_bytes = size_t(kvarn_layout_.tile_bytes);
            const size_t layer_tile_stride = size_t(num_global_pages_) * size_t(HKV) * tile_bytes;
            const size_t tail_layer_stride = size_t(MG_KV_PAGE_SIZE) * size_t(KVD);
            uint8_t* ktiles = d_global_kvarn_tiles_ + size_t(lw.cache_ord) * layer_tile_stride;
            __half* ktail = d_global_kvarn_tail_k_ + size_t(lw.cache_ord) * tail_layer_stride;
            __half* vtail = d_global_kvarn_tail_v_ + size_t(lw.cache_ord) * tail_layer_stride;
            __half* pkeys = d_global_kvarn_page_keys_
                ? (d_global_kvarn_page_keys_ + size_t(lw.cache_ord) * size_t(num_global_pages_) * size_t(KVD))
                : nullptr;
            launch_mg_kv_store_kvarn(d_k_, d_v_, lw.k_norm, ktail, vtail, d_kvarn_kv_f16_, d_kvarn_rot_scratch_,
                                     ktiles, tile_bytes, slot_page_tables_[size_t(slot_id)].data(),
                                     past_len, cur_m, HKV, cfg_.rms_norm_eps, v_bits, stream_, nullptr, pkeys);
            if (cur_m > 1 && HQ / HKV == 16 && D == 128) {
                launch_mg_gqa_attention_kvarn(d_q_, ktiles, tile_bytes, ktail, vtail, page_table, d_attn_out_,
                                              past_len, cur_m, HQ, HKV, v_bits, stream_,
                                              d_gate_, nullptr,
                                              is_exl3_ ? nullptr : d_x_bf16_,
                                              is_exl3_ ? d_exl3_x_f16_ : nullptr);
                if (is_exl3_) {
                    launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.wo.exl3, d_res_, nullptr, cur_m, stream_);
                } else {
                    linear_bf16_in(lw.wo, d_x_bf16_, d_res_, cur_m);
                }
            } else {
                launch_mg_gqa_attention_kvarn(d_q_, ktiles, tile_bytes, ktail, vtail, page_table, d_attn_out_,
                                              past_len, cur_m, HQ, HKV, v_bits, stream_,
                                              d_gate_, nullptr);
                linear_f32(lw.wo, d_attn_out_, d_res_, cur_m);
            }
        } else if (!lw.is_swa && kv_int8_) {
            const size_t slot_s_stride = size_t(cache_cap) * size_t(HKV);
            const size_t s_stride = slot_s_stride;
            const size_t s_sc_off = 0ULL;
            int8_t* kc = d_global_k_cache_i8_ + size_t(lw.cache_ord) * layer_stride + s_kv_off;
            int8_t* vc = d_global_v_cache_i8_ + size_t(lw.cache_ord) * layer_stride + s_kv_off;
            float* ks  = d_global_k_scale_    + size_t(lw.cache_ord) * s_stride + s_sc_off;
            float* vs  = d_global_v_scale_    + size_t(lw.cache_ord) * s_stride + s_sc_off;
            launch_mg_kv_norm_rope_store_i8(d_k_, d_v_, lw.k_norm, kc, vc, ks, vs, past_len, cur_m, HKV, D,
                                            cfg_.rope_dim, theta, cfg_.rms_norm_eps, lw.is_swa, rope_neox_,
                                            cache_cap, stream_, nullptr, page_table);
            if (cur_m > 1 && HQ / HKV == 16 && D == 128) {
                launch_mg_gqa_attention_i8(d_q_, kc, vc, ks, vs, d_attn_out_, past_len, cur_m, HQ, HKV, D,
                                           lw.is_swa ? cfg_.sliding_window : 0, cache_cap, stream_,
                                           d_gate_, nullptr, nullptr,
                                           is_exl3_ ? nullptr : d_x_bf16_, page_table,
                                           is_exl3_ ? d_exl3_x_f16_ : nullptr);
                if (is_exl3_) {
                    launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.wo.exl3, d_res_, nullptr, cur_m, stream_);
                } else {
                    linear_bf16_in(lw.wo, d_x_bf16_, d_res_, cur_m);
                }
            } else {
                launch_mg_gqa_attention_i8(d_q_, kc, vc, ks, vs, d_attn_out_, past_len, cur_m, HQ, HKV, D,
                                           lw.is_swa ? cfg_.sliding_window : 0, cache_cap, stream_,
                                           d_gate_, nullptr, nullptr, nullptr, page_table);
                linear_f32(lw.wo, d_attn_out_, d_res_, cur_m);
            }
        } else {
            __half* k_cache = (lw.is_swa ? d_swa_k_cache_ : d_global_k_cache_) + size_t(lw.cache_ord) * layer_stride + s_kv_off;
            __half* v_cache = (lw.is_swa ? d_swa_v_cache_ : d_global_v_cache_) + size_t(lw.cache_ord) * layer_stride + s_kv_off;

            launch_mg_kv_norm_rope_store(d_k_, d_v_, lw.k_norm, k_cache, v_cache, past_len, cur_m, HKV, D,
                                         cfg_.rope_dim, theta, cfg_.rms_norm_eps, lw.is_swa, rope_neox_,
                                         cache_cap, stream_, nullptr, page_table);
            const float* photon_bias = (!lw.is_swa && d_global_kv_logit_bias_ &&
                                        slot_id < static_cast<int>(slot_has_photon_bias_.size()) &&
                                        slot_has_photon_bias_[size_t(slot_id)] != 0u)
                                           ? d_global_kv_logit_bias_
                                           : nullptr;
            if (cur_m > 1 && HQ / HKV == 16 && D == 128) {
                launch_mg_gqa_attention(d_q_, k_cache, v_cache, d_attn_out_, past_len, cur_m, HQ, HKV, D,
                                        lw.is_swa ? cfg_.sliding_window : 0, cache_cap, stream_,
                                        d_gate_, nullptr, nullptr,
                                        is_exl3_ ? nullptr : d_x_bf16_, page_table,
                                        is_exl3_ ? d_exl3_x_f16_ : nullptr,
                                        nullptr, nullptr, nullptr, nullptr, nullptr,
                                        photon_bias);
                if (is_exl3_) {
                    launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.wo.exl3, d_res_, nullptr, cur_m, stream_);
                } else {
                    linear_bf16_in(lw.wo, d_x_bf16_, d_res_, cur_m);
                }
            } else {
                launch_mg_gqa_attention(d_q_, k_cache, v_cache, d_attn_out_, past_len, cur_m, HQ, HKV, D,
                                        lw.is_swa ? cfg_.sliding_window : 0, cache_cap, stream_,
                                        d_gate_, nullptr, nullptr, nullptr, page_table,
                                        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                        photon_bias);
                linear_f32(lw.wo, d_attn_out_, d_res_, cur_m);
            }
        }
        if (cur_m >= 16 && lw.ffn_gate.type == uint32_t(GgmlType::Q4_K) &&
            lw.ffn_up.type == uint32_t(GgmlType::Q4_K) && (H & 63) == 0) {
            launch_mg_rmsnorm_res_add_norm_bf16(d_x_, d_res_, lw.post_attn_norm, lw.ffn_norm,
                                                d_x_bf16_, cur_m, H, cfg_.rms_norm_eps, stream_);
            if (!lw.ffn_gate.is_q4k_t16 && !lw.ffn_up.is_q4k_t16 &&
                ggml_q::launch_ggml_q4k_gate_up_silu_wmma_bf16(
                    lw.ffn_gate.ptr, lw.ffn_up.ptr, d_x_bf16_, d_y_bf16_, cur_m, FF, H, stream_)) {
                ggml_q::launch_ggml_linear_bf16_in(lw.ffn_down.type, lw.ffn_down.ptr, d_y_bf16_, d_res_, cur_m, H, FF,
                                                   d_w_bf16_, w_bf16_elems_, d_x_bf16_, cublas_, stream_);
            } else {
                linear_bf16_in(lw.ffn_gate, d_x_bf16_, d_ffn_gate_, cur_m);
                linear_bf16_in(lw.ffn_up, d_x_bf16_, d_ffn_up_, cur_m);
                launch_mg_silu_mul(d_ffn_gate_, d_ffn_up_, size_t(cur_m) * size_t(FF), stream_);
                linear_f32(lw.ffn_down, d_ffn_gate_, d_res_, cur_m);
            }
        } else if (is_exl3_) {
            launch_mg_rmsnorm_res_add_norm_f16(d_x_, d_res_, lw.post_attn_norm, lw.ffn_norm,
                                               d_exl3_x_f16_, cur_m, H, cfg_.rms_norm_eps, stream_);
            __half* fg16 = reinterpret_cast<__half*>(d_ffn_gate_);
            __half* fu16 = reinterpret_cast<__half*>(d_ffn_up_);
            launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.ffn_gate.exl3, nullptr, fg16, cur_m, stream_);
            launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.ffn_up.exl3, nullptr, fu16, cur_m, stream_);
            launch_mg_silu_mul_f16_in(fg16, fu16, d_exl3_x_f16_, size_t(cur_m) * size_t(FF), stream_);
            launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, lw.ffn_down.exl3, d_res_, nullptr, cur_m, stream_);
        } else {
            launch_mg_rmsnorm_res_add(d_x_, d_res_, lw.post_attn_norm, cur_m, H, cfg_.rms_norm_eps, stream_);
            launch_mg_rmsnorm(d_x_, lw.ffn_norm, d_x_norm_, cur_m, H, cfg_.rms_norm_eps, stream_);
            linear_f32(lw.ffn_gate, d_x_norm_, d_ffn_gate_, cur_m);
            linear_f32(lw.ffn_up, d_x_norm_, d_ffn_up_, cur_m);
            launch_mg_silu_mul(d_ffn_gate_, d_ffn_up_, size_t(cur_m) * size_t(FF), stream_);
            linear_f32(lw.ffn_down, d_ffn_gate_, d_res_, cur_m);
        }
        launch_mg_rmsnorm_res_add(d_x_, d_res_, lw.post_ffw_norm, cur_m, H, cfg_.rms_norm_eps, stream_);
    };

    const int sub_wins_cap = std::max(1, max_chunk_ / C);
    for (int w_done = 0; w_done < M_out; ) {
        const int sub_wins = std::min(sub_wins_cap, M_out - w_done);
        const int sub_m = sub_wins * C;
        std::vector<int32_t> tok32(static_cast<size_t>(sub_m));
        const int64_t* src = h_tokens + size_t(w_done) * size_t(C);
        for (int m = 0; m < sub_m; ++m) {
            int64_t t = src[m];
            tok32[static_cast<size_t>(m)] = (t >= 0 && t < cfg_.vocab_size) ? static_cast<int32_t>(t) : 0;
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, tok32.data(), size_t(sub_m) * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream_));
        if (w_embd_.is_q4k_t16) {
            ggml_q::launch_ggml_q4k_t16_embed_lookup(w_embd_.ptr, d_tok_ids_, d_x_, sub_m, w_embd_.rows, H, stream_, w_embd_.is_q4k_t16_kmaj);
        } else {
            ggml_q::launch_ggml_embed_lookup(w_embd_.type, w_embd_.ptr, d_tok_ids_, d_x_, sub_m, H, stream_);
        }
        launch_mg_rmsnorm(d_x_, nullptr, d_x_, sub_m, H, cfg_.rms_norm_eps, stream_);
        run_layer(0, sub_m, slot_photon_l02_pos_[size_t(slot_id)]);
        slot_photon_l02_pos_[size_t(slot_id)] += sub_m;
        launch_mg_photon_pool_f32(d_x_, d_logits_ + size_t(w_done) * size_t(H), sub_wins, H, C, stream_);
        w_done += sub_wins;
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(d_x_, d_logits_, size_t(M_out) * size_t(H) * sizeof(float),
                                  cudaMemcpyDeviceToDevice, stream_));

    // Mark compressed PHOTON global KV slots with bounded log-mass bias: min(alpha * ln(C), max_bias)
    const float log_mass = hf::muse_glimmer_log_mass_bias(static_cast<float>(C));
    if (d_global_kv_logit_bias_ && log_mass > 0.0f) {
        ensure_slot_pages(slot_id, slot_pos_[size_t(slot_id)] + M_out);
        const int32_t* pt = d_global_page_table_ + size_t(slot_id) * size_t(max_pages_per_slot_);
        launch_mg_fill_paged_f32(d_global_kv_logit_bias_, pt, slot_pos_[size_t(slot_id)], M_out, log_mass,
                                 static_cast<int>(global_bias_cap_), stream_);
        slot_has_photon_bias_[size_t(slot_id)] = 1u;
    }

    for (int l = 1; l < cfg_.num_layers; ++l) {
        run_layer(l, M_out, slot_pos_[size_t(slot_id)]);
    }
    slot_pos_[size_t(slot_id)] += M_out;
    if (slot_id == 0) cur_pos_ = slot_pos_[0];
}

int32_t MuseGlimmerEngine::prefill_with_taps(
    const int64_t* h_tokens,
    int num_tokens,
    float* d_taps_buf,
    const std::function<void(int past_len, int chunk_len, const float* d_taps)>& on_chunk,
    float* h_logits_out)
{
    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    if (num_tokens <= 0) return 0;
    static constexpr int kTapLayers[5] = {2, 14, 26, 38, 50};
    int32_t last_tok = 0;
    int offset = 0;
    while (offset < num_tokens) {
        int chunk = std::min(dense_chunk_, num_tokens - offset);
        if (fixed_frame_global_) {
            const int fcap = fixed_frame_cfg_.frame_cap();
            if (cur_pos_ >= fcap) {
                compact_fixed_frame_slot(0, 1);
            }
            const int free_room = std::max(1, fcap - cur_pos_);
            chunk = std::min(chunk, free_room);
            if (cur_pos_ >= fixed_frame_cfg_.tail_start()) {
                chunk = std::min(chunk, std::max(1, fixed_frame_cfg_.bridge_cap));
            }
        }
        const bool is_last = (offset + chunk == num_tokens);
        const int past = cur_pos_;
        last_tok = forward_chunk(h_tokens + offset, chunk, is_last, is_last ? h_logits_out : nullptr,
                                 d_taps_buf, kTapLayers, 5);
        if (fixed_frame_global_ && !slot_logical_pos_.empty()) {
            slot_logical_pos_[0] += chunk;
        }
        if (on_chunk) {
            on_chunk(past, chunk, d_taps_buf);
        }
        offset += chunk;
        if (!is_last && cancel_check_ && cancel_check_()) {
            return 0;
        }
    }
    return last_tok;
}

void MuseGlimmerEngine::compact_fixed_frame_slot(int slot, int min_free_needed) {
    if (!fixed_frame_global_ || !d_global_k_cache_ || !d_global_v_cache_ || !d_ff_gist_mass_) return;
    if (slot < 0 || slot >= max_batch_slots_) return;
    HF_CUDA_CHECK(cudaSetDevice(device_id_));

    const int fcap = fixed_frame_cfg_.frame_cap();
    const int cur_p = slot_pos_[size_t(slot)];
    if (cur_p + min_free_needed <= fcap) return;

    const int avail = cur_p - fixed_frame_cfg_.tail_start();
    if (avail <= 0) return;

    const int eff_bridge = std::min(avail, std::max(fixed_frame_cfg_.bridge_cap, min_free_needed));
    const int n_glob = std::max(1, cfg_.num_global_layers);
    const size_t global_pool_tokens = size_t(num_global_pages_) * size_t(MG_KV_PAGE_SIZE);
    const int slot_base_tok = slot * max_pages_per_slot_ * MG_KV_PAGE_SIZE;
    const size_t wells_per_slot = size_t(n_glob) * size_t(cfg_.num_kv_heads) * size_t(fixed_frame_cfg_.gist_cap);
    const int32_t* pt = d_global_page_table_ + size_t(slot) * size_t(max_pages_per_slot_);

    ensure_slot_pages(slot, cur_p);
    hf::fixed_frame::launch_fixed_frame_compact_f16(
        d_global_k_cache_,
        d_global_v_cache_,
        d_ff_gist_mass_ + size_t(slot) * wells_per_slot,
        d_global_kv_logit_bias_,
        pt,
        static_cast<int>(global_bias_cap_),
        n_glob,
        cfg_.num_kv_heads,
        cfg_.head_dim,
        global_pool_tokens,
        slot_base_tok,
        cur_p,
        eff_bridge,
        fixed_frame_cfg_,
        stream_);

    slot_pos_[size_t(slot)] = cur_p - eff_bridge;
    if (slot == 0) cur_pos_ = slot_pos_[0];
    if (slot < static_cast<int>(slot_has_photon_bias_.size())) {
        slot_has_photon_bias_[size_t(slot)] = 1u;
    }
}

void MuseGlimmerEngine::rehydrate_fixed_frame_recalled(int slot, const int64_t* h_tokens, int count) {
    if (!fixed_frame_global_ || !h_tokens || count <= 0) return;
    if (slot < 0 || slot >= max_batch_slots_) return;
    HF_CUDA_CHECK(cudaSetDevice(device_id_));

    const int cap = std::min(count, fixed_frame_cfg_.recalled_cap);
    if (cap <= 0 || slot_pos_[size_t(slot)] < fixed_frame_cfg_.recalled_start()) return;

    // Temporarily rewind write cursor to `[recalled_start, recalled_start + cap)` so
    // `forward_chunk` refreshes exact K/V directly into the recalled band without
    // modifying `[anchor]`, `[gist]`, or `[window]` (NoPE global layers are position-invariant).
    const int saved_pos = slot_pos_[size_t(slot)];
    struct SuppressGuard {
        bool& f;
        explicit SuppressGuard(bool& flag) : f(flag) { f = true; }
        ~SuppressGuard() { f = false; }
    } suppress_guard(suppress_history_);

    slot_pos_[size_t(slot)] = fixed_frame_cfg_.recalled_start();
    if (slot == 0) cur_pos_ = slot_pos_[0];
    ensure_slot_pages(slot, fixed_frame_cfg_.recalled_start() + cap);
    if (d_global_kv_logit_bias_) {
        const int32_t* pt = d_global_page_table_ + size_t(slot) * size_t(max_pages_per_slot_);
        launch_mg_fill_paged_f32(d_global_kv_logit_bias_, pt, fixed_frame_cfg_.recalled_start(), cap,
                                 0.0f, static_cast<int>(global_bias_cap_), stream_);
    }
    for (int off = 0; off < cap; off += dense_chunk_) {
        const int c = std::min(dense_chunk_, cap - off);
        (void)forward_chunk(h_tokens + off, c, false, nullptr, nullptr, nullptr, 0, slot, nullptr);
    }
    slot_pos_[size_t(slot)] = std::max(saved_pos, fixed_frame_cfg_.recalled_start() + cap);
    if (slot == 0) cur_pos_ = slot_pos_[0];
}

int32_t MuseGlimmerEngine::decode_step(int64_t token_id, float* h_logits_out) {
    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    if (fixed_frame_global_ && slot_pos_[0] + 1 > fixed_frame_cfg_.frame_cap()) {
        compact_fixed_frame_slot(0, 1);
    }
    const int32_t tok = forward_chunk(&token_id, 1, true, h_logits_out);
    if (fixed_frame_global_ && !slot_logical_pos_.empty()) {
        slot_logical_pos_[0] += 1;
    }
    return tok;
}

} // namespace muse_glimmer
} // namespace hf
