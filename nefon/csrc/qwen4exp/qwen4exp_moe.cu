#include "qwen4exp_moe.cuh"
#include "ggml_quants.cuh"
#include "arena_allocator.cuh"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>

namespace hf {
namespace qwen4exp {

namespace {

static inline size_t align256(size_t n) { return (n + 255ULL) & ~255ULL; }

static inline void advise_expert_willneed(
    const uint8_t* g, size_t gb, const uint8_t* u, size_t ub, const uint8_t* d, size_t db)
{
    auto adv = [](const uint8_t* p, size_t n) {
        const uintptr_t a = reinterpret_cast<uintptr_t>(p);
        const uintptr_t al = a & ~uintptr_t(4095);
        (void)madvise(reinterpret_cast<void*>(al), n + size_t(a - al), MADV_WILLNEED);
    };
    adv(g, gb);
    adv(u, ub);
    adv(d, db);
}

static size_t detect_available_ram_bytes() {
    std::ifstream f("/proc/meminfo");
    std::string key;
    size_t kb = 0;
    std::string unit;
    while (f >> key >> kb >> unit) {
        if (key == "MemAvailable:") return kb * 1024ULL;
    }
    return 16ULL << 30;
}

} // namespace

Qwen4ExpMoePool::~Qwen4ExpMoePool() {
    release();
}

void Qwen4ExpMoePool::release() {
    stop_prefetch_.store(true, std::memory_order_relaxed);
    if (prefetch_thread_.joinable()) prefetch_thread_.join();
    ram_prefetched_bytes_.store(0, std::memory_order_relaxed);
    ram_budget_bytes_ = 0;
    layers_.clear();

    if (ev_route_done_)     { (void)cudaEventDestroy(ev_route_done_); ev_route_done_ = nullptr; }
    if (ev_dma_done_)       { (void)cudaEventDestroy(ev_dma_done_); ev_dma_done_ = nullptr; }
    if (ev_bounce_done_[0]) { (void)cudaEventDestroy(ev_bounce_done_[0]); ev_bounce_done_[0] = nullptr; }
    if (ev_bounce_done_[1]) { (void)cudaEventDestroy(ev_bounce_done_[1]); ev_bounce_done_[1] = nullptr; }
    if (stream_dma_)        { (void)cudaStreamDestroy(stream_dma_); stream_dma_ = nullptr; }
    if (h_bounce_)          { (void)cudaFreeHost(h_bounce_); h_bounce_ = nullptr; }
    if (h_topk_ids_)        { (void)cudaFreeHost(h_topk_ids_); h_topk_ids_ = nullptr; }
    if (h_topk_w_)          { (void)cudaFreeHost(h_topk_w_); h_topk_w_ = nullptr; }
    if (h_ptr_buf_)         { (void)cudaFreeHost(h_ptr_buf_); h_ptr_buf_ = nullptr; }
    if (h_w_buf_)           { (void)cudaFreeHost(h_w_buf_); h_w_buf_ = nullptr; }
    if (h_all_tok_idx_)     { (void)cudaFreeHost(h_all_tok_idx_); h_all_tok_idx_ = nullptr; }
    if (h_all_tok_w_)       { (void)cudaFreeHost(h_all_tok_w_); h_all_tok_w_ = nullptr; }
    if (d_ptr_buf_)         { (void)cudaFree(d_ptr_buf_); d_ptr_buf_ = nullptr; }
    if (d_w_buf_)           { (void)cudaFree(d_w_buf_); d_w_buf_ = nullptr; }
    if (d_inter_m1_)        { (void)cudaFree(d_inter_m1_); d_inter_m1_ = nullptr; }
    if (d_all_tok_idx_)     { (void)cudaFree(d_all_tok_idx_); d_all_tok_idx_ = nullptr; }
    if (d_all_tok_w_)       { (void)cudaFree(d_all_tok_w_); d_all_tok_w_ = nullptr; }
    stats_ = {};
}

void Qwen4ExpMoePool::init(
    const GgufLoader& gguf,
    const Qwen4ExpConfig& cfg,
    void* vram_base,
    size_t vram_bytes,
    size_t ram_budget_bytes)
{
    release();
    cfg_ = cfg;
    const int L = cfg.num_layers;
    const int E = cfg.num_experts;
    const int H = cfg.hidden_size;
    const int FF = cfg.moe_intermediate;

    layers_.resize(size_t(L));
    size_t total_moe_bytes = 0;
    max_packed_bytes_ = 0;

    for (int l = 0; l < L; ++l) {
        auto& ld = layers_[l];
        const std::string pfx = "blk." + std::to_string(l) + ".";
        const auto& tg = gguf.get_tensor(pfx + "ffn_gate_exps.weight");
        const auto& tu = gguf.get_tensor(pfx + "ffn_up_exps.weight");
        const auto& td = gguf.get_tensor(pfx + "ffn_down_exps.weight");

        ld.gate_type  = tg.type;
        ld.up_type    = tu.type;
        ld.down_type  = td.type;
        ld.gate_bytes = ggml_q::row_bytes(tg.type, H) * size_t(FF);
        ld.up_bytes   = ggml_q::row_bytes(tu.type, H) * size_t(FF);
        ld.down_bytes = ggml_q::row_bytes(td.type, FF) * size_t(H);
        ld.off_gate   = 0;
        ld.off_up     = align256(ld.gate_bytes);
        ld.off_down   = ld.off_up + align256(ld.up_bytes);
        ld.packed_bytes = ld.off_down + align256(ld.down_bytes);

        ld.mmap_gate = static_cast<const uint8_t*>(gguf.raw_ptr(pfx + "ffn_gate_exps.weight"));
        ld.mmap_up   = static_cast<const uint8_t*>(gguf.raw_ptr(pfx + "ffn_up_exps.weight"));
        ld.mmap_down = static_cast<const uint8_t*>(gguf.raw_ptr(pfx + "ffn_down_exps.weight"));

        total_moe_bytes += ld.packed_bytes * size_t(E);
        max_packed_bytes_ = std::max(max_packed_bytes_, ld.packed_bytes);
    }

    // 1. Partition Tier-0 VRAM evenly across layers proportional to packed_bytes
    //    Ensure every layer gets at least (top_k + 2) slots so one decode step never thrashes itself!
    const int min_slots = std::max(cfg.top_k + 2, 12);
    size_t min_vram_needed = 0;
    for (int l = 0; l < L; ++l) min_vram_needed += size_t(min_slots) * layers_[l].packed_bytes;
    if (vram_bytes < min_vram_needed) {
        throw std::runtime_error("Qwen4ExpMoePool: insufficient VRAM for minimum MoE cache (" +
                                 std::to_string(vram_bytes >> 20) + " MiB < " +
                                 std::to_string(min_vram_needed >> 20) + " MiB)");
    }

    uint8_t* vp = static_cast<uint8_t*>(vram_base);
    size_t vram_used = 0;
    int total_vram_slots = 0;
    const double frac = std::min(1.0, double(vram_bytes) / double(total_moe_bytes));

    for (int l = 0; l < L; ++l) {
        auto& ld = layers_[l];
        int slots = std::max(min_slots, std::min(E, int(double(E) * frac)));
        while (slots > min_slots && vram_used + size_t(slots) * ld.packed_bytes > vram_bytes) --slots;
        ld.vram_base = vp + vram_used;
        ld.num_vram_slots = slots;
        ld.expert_to_slot.assign(size_t(E), -1);
        ld.slot_to_expert.assign(size_t(slots), -1);
        ld.slot_last_use.assign(size_t(slots), 0);
        vram_used += size_t(slots) * ld.packed_bytes;
        total_vram_slots += slots;
    }

    // 2. Allocate async DMA stream, events, and ping-pong pinned bounce ring
    HF_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_dma_, cudaStreamNonBlocking));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_route_done_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_dma_done_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_bounce_done_[0], cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_bounce_done_[1], cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaHostAlloc(&h_bounce_, size_t(BOUNCE_SLOTS) * max_packed_bytes_, cudaHostAllocDefault));

    const int max_m_route = 1024;
    const size_t max_pairs = size_t(max_m_route) * size_t(cfg.top_k);
    HF_CUDA_CHECK(cudaHostAlloc(&h_topk_ids_,    max_pairs * sizeof(int32_t), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_topk_w_,      max_pairs * sizeof(float),   cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_ptr_buf_,     6 * size_t(cfg.top_k) * sizeof(void*), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_w_buf_,       2 * size_t(cfg.top_k) * sizeof(float), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_all_tok_idx_, max_pairs * sizeof(int32_t), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_all_tok_w_,   max_pairs * sizeof(float),   cudaHostAllocDefault));

    HF_CUDA_CHECK(cudaMalloc(&d_ptr_buf_,     6 * size_t(cfg.top_k) * sizeof(void*)));
    HF_CUDA_CHECK(cudaMalloc(&d_w_buf_,       2 * size_t(cfg.top_k) * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_inter_m1_,    size_t(cfg.top_k) * size_t(FF) * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_all_tok_idx_, max_pairs * sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_all_tok_w_,   max_pairs * sizeof(float)));

    // 3. Zero-Duplication Tier-1 Host RAM via OS Page Cache + Optional Async Background MADV_WILLNEED
    //    Linux caches mmap'd MoE tensors directly in free host RAM without duplicating bytes or causing
    //    anonymous page-fault stalls; background MADV_WILLNEED warms up to ram_budget_bytes asynchronously.
    if (ram_budget_bytes == 0) {
        const size_t avail = detect_available_ram_bytes();
        const size_t reserve = 8ULL << 30;
        ram_budget_bytes = (avail > reserve) ? (avail - reserve) : (4ULL << 30);
    }
    if (std::getenv("NEFON_QWEN4EXP_NO_RAM_CACHE") != nullptr) {
        ram_budget_bytes = 0;
    }
    ram_budget_bytes_ = std::min(ram_budget_bytes, total_moe_bytes);
    ram_prefetched_bytes_.store(0, std::memory_order_relaxed);
    stop_prefetch_.store(false, std::memory_order_relaxed);

    for (int l = 0; l < L; ++l) {
        layers_[l].expert_in_ram.assign(size_t(E), 0);
    }

    stats_.vram_bytes    = vram_used;
    stats_.ram_bytes     = 0;
    stats_.nvme_bytes    = total_moe_bytes;
    stats_.total_experts = L * E;
    stats_.vram_slots    = total_vram_slots;
    stats_.ram_experts   = 0;

    if (ram_budget_bytes_ > 0 && std::getenv("NEFON_QWEN4EXP_NO_PREFETCH") == nullptr) {
        // Idle-only background MADV_WILLNEED over MoE shards up to ram_budget_bytes_
        // Automatically pauses whenever inference_active_ is true so NVMe IOPS stay 100% dedicated to foreground requests!
        const size_t budget = ram_budget_bytes_;
        prefetch_thread_ = std::thread([this, budget, L, E]() {
            // Let the first request or server startup settle before starting idle prefetch
            for (int w = 0; w < 20 && !stop_prefetch_.load(std::memory_order_relaxed); ++w) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            size_t prefetched = 0;
            auto advise_chunked = [&](const uint8_t* ptr, size_t len) -> bool {
                const size_t step = 16ULL << 20;
                for (size_t off = 0; off < len; off += step) {
                    while (inference_active_.load(std::memory_order_relaxed) &&
                           !stop_prefetch_.load(std::memory_order_relaxed)) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(20));
                    }
                    if (stop_prefetch_.load(std::memory_order_relaxed) || prefetched >= budget) return false;
                    const size_t n = std::min({step, len - off, budget - prefetched});
                    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr + off);
                    const uintptr_t aligned = addr & ~uintptr_t(4095);
                    const size_t alen = n + size_t(addr - aligned);
                    (void)madvise(reinterpret_cast<void*>(aligned), alen, MADV_WILLNEED);
                    prefetched += n;
                    ram_prefetched_bytes_.store(prefetched, std::memory_order_relaxed);
                    std::this_thread::sleep_for(std::chrono::milliseconds(16));
                }
                return true;
            };
            for (int l = 0; l < L && !stop_prefetch_.load(std::memory_order_relaxed) && prefetched < budget; ++l) {
                const auto& ld = layers_[l];
                if (!advise_chunked(ld.mmap_gate, ld.gate_bytes * size_t(E))) break;
                if (!advise_chunked(ld.mmap_up,   ld.up_bytes   * size_t(E))) break;
                if (!advise_chunked(ld.mmap_down, ld.down_bytes * size_t(E))) break;
            }
        });
    }

    std::printf("[Qwen4ExpMoE] Ready (3-tier zero-copy): total=%.2f GiB | Tier0 VRAM=%.2f GiB (%d/%d slots, %.1f%%) | Tier1 RAM budget=%.2f GiB | Tier2 NVMe mmap\n",
                double(total_moe_bytes) / (1024.0 * 1024.0 * 1024.0),
                double(vram_used) / (1024.0 * 1024.0 * 1024.0),
                total_vram_slots, L * E, 100.0 * double(total_vram_slots) / double(L * E),
                double(ram_budget_bytes_) / (1024.0 * 1024.0 * 1024.0));
}

int Qwen4ExpMoePool::promote_expert_async(
    LayerDesc& ld, int e, const bool* active_mask, int bounce_idx,
    uint64_t* in_flight_since_clock, cudaStream_t compute_stream)
{
    // Pick LRU slot whose resident expert is NOT active in the current wave/step
    int victim = -1;
    uint64_t best_age = UINT64_MAX;
    for (int s = 0; s < ld.num_vram_slots; ++s) {
        const int cur_e = ld.slot_to_expert[s];
        if (cur_e >= 0 && active_mask && active_mask[cur_e]) continue;
        if (ld.slot_last_use[s] < best_age) {
            best_age = ld.slot_last_use[s];
            victim = s;
        }
    }
    if (victim < 0) victim = 0; // unreachable since num_vram_slots >= top_k + 2

    // If this victim slot was read by compute_stream in the current multi-M call, drain compute_stream first!
    if (in_flight_since_clock && compute_stream && ld.slot_last_use[victim] >= *in_flight_since_clock) {
        HF_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        *in_flight_since_clock = step_clock_ + 1;
    }

    const int old_e = ld.slot_to_expert[victim];
    if (old_e >= 0) ld.expert_to_slot[old_e] = -1;

    uint8_t* bounce = h_bounce_ + size_t(bounce_idx % BOUNCE_SLOTS) * max_packed_bytes_;
    uint8_t* dst_vram = ld.vram_base + size_t(victim) * ld.packed_bytes;
    std::memcpy(bounce + ld.off_gate, ld.mmap_gate + size_t(e) * ld.gate_bytes, ld.gate_bytes);
    std::memcpy(bounce + ld.off_up,   ld.mmap_up   + size_t(e) * ld.up_bytes,   ld.up_bytes);
    std::memcpy(bounce + ld.off_down, ld.mmap_down + size_t(e) * ld.down_bytes, ld.down_bytes);
    HF_CUDA_CHECK(cudaMemcpyAsync(dst_vram, bounce, ld.packed_bytes, cudaMemcpyHostToDevice, stream_dma_));
    stats_.dma_bytes += ld.packed_bytes;

    if (ld.expert_in_ram[e]) {
        ++stats_.ram_misses;
    } else {
        ld.expert_in_ram[e] = 1;
        ++stats_.nvme_misses;
        ++stats_.ram_experts;
    }
    stats_.ram_bytes = std::max(ram_prefetched_bytes_.load(std::memory_order_relaxed),
                                size_t(stats_.ram_experts) * max_packed_bytes_);

    ld.slot_to_expert[victim] = e;
    ld.expert_to_slot[e] = victim;
    ld.slot_last_use[victim] = ++step_clock_;
    return victim;
}

void Qwen4ExpMoePool::begin_route_async(
    const int32_t* d_topk_ids,
    const float* d_topk_weights,
    int M,
    cudaStream_t compute_stream)
{
    const int K = cfg_.top_k;
    HF_CUDA_CHECK(cudaEventRecord(ev_route_done_, compute_stream));
    HF_CUDA_CHECK(cudaStreamWaitEvent(stream_dma_, ev_route_done_, 0));
    HF_CUDA_CHECK(cudaMemcpyAsync(h_topk_ids_, d_topk_ids, size_t(M) * size_t(K) * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, stream_dma_));
    HF_CUDA_CHECK(cudaMemcpyAsync(h_topk_w_,   d_topk_weights, size_t(M) * size_t(K) * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream_dma_));
}

void Qwen4ExpMoePool::finish_layer(
    int layer_idx,
    const float* d_x_f32,
    float* d_y_out_f32,
    int M,
    bool add_to_y,
    __nv_bfloat16* d_scratch_bf16,
    float* d_scratch_f32,
    cublasHandle_t cublas,
    cudaStream_t compute_stream)
{
    auto& ld = layers_[layer_idx];
    const int K = cfg_.top_k;
    const int H = cfg_.hidden_size;
    const int FF = cfg_.moe_intermediate;
    const int E = cfg_.num_experts;

    struct ActiveScope {
        std::atomic<bool>& flag;
        explicit ActiveScope(std::atomic<bool>& f) : flag(f) { flag.store(true, std::memory_order_relaxed); }
        ~ActiveScope() { flag.store(false, std::memory_order_relaxed); }
    } active_guard(inference_active_);

    // Wait ONLY for router D2H on stream_dma_ (compute_stream is concurrently executing Shared Expert!)
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_dma_));

    // ========================================================================
    // Fast Path: M == 1 Decode (overlapped Shared Expert + Hit Compute + Async DMA)
    // ========================================================================
    if (M == 1) {
        bool active_mask[1024] = {};
        int hit_slots[16], hit_k = 0;
        float hit_w[16];
        int miss_ids[16], miss_k = 0;
        float miss_w[16];

        for (int k = 0; k < K; ++k) {
            const int e = h_topk_ids_[k];
            if (e >= 0 && e < E) active_mask[e] = true;
            const int s = (e >= 0 && e < E) ? ld.expert_to_slot[e] : -1;
            if (s >= 0) {
                ld.slot_last_use[s] = ++step_clock_;
                hit_slots[hit_k] = s;
                hit_w[hit_k] = h_topk_w_[k];
                ++hit_k;
                ++stats_.vram_hits;
            } else if (e >= 0 && e < E) {
                miss_ids[miss_k] = e;
                miss_w[miss_k] = h_topk_w_[k];
                ++miss_k;
            }
        }

        // 1. Launch VRAM-hit experts FIRST on compute_stream (queued right behind Shared Expert!)
        bool y_initialized = add_to_y;
        if (hit_k > 0) {
            for (int i = 0; i < hit_k; ++i) {
                uint8_t* base = ld.vram_base + size_t(hit_slots[i]) * ld.packed_bytes;
                h_ptr_buf_[0 * K + i] = base + ld.off_gate;
                h_ptr_buf_[1 * K + i] = base + ld.off_up;
                h_ptr_buf_[2 * K + i] = base + ld.off_down;
                h_w_buf_[i] = hit_w[i];
            }
            HF_CUDA_CHECK(cudaMemcpyAsync(d_ptr_buf_, h_ptr_buf_, 3 * size_t(K) * sizeof(void*),
                                          cudaMemcpyHostToDevice, compute_stream));
            HF_CUDA_CHECK(cudaMemcpyAsync(d_w_buf_, h_w_buf_, size_t(hit_k) * sizeof(float),
                                          cudaMemcpyHostToDevice, compute_stream));
            ggml_q::launch_ggml_moe_gate_up_silu_m1(
                ld.gate_type, ld.up_type,
                d_ptr_buf_ + 0 * K, d_ptr_buf_ + 1 * K,
                d_x_f32, d_inter_m1_, hit_k, H, FF, compute_stream);
            ggml_q::launch_ggml_moe_down_accum_m1(
                ld.down_type,
                d_ptr_buf_ + 2 * K, d_w_buf_,
                d_inter_m1_, d_y_out_f32, hit_k, H, FF, y_initialized, compute_stream);
            y_initialized = true;
        }

        // 2. Simultaneously stage & DMA all missed experts on stream_dma_!
        if (miss_k > 0) {
            // Submit parallel NVMe readahead across all cold misses first (raises NVMe queue depth!)
            for (int i = 0; i < miss_k; ++i) {
                const int e = miss_ids[i];
                if (!ld.expert_in_ram[e]) {
                    advise_expert_willneed(ld.mmap_gate + size_t(e) * ld.gate_bytes, ld.gate_bytes,
                                           ld.mmap_up   + size_t(e) * ld.up_bytes,   ld.up_bytes,
                                           ld.mmap_down + size_t(e) * ld.down_bytes, ld.down_bytes);
                }
            }
            int miss_slots[16];
            for (int i = 0; i < miss_k; ++i) {
                miss_slots[i] = promote_expert_async(ld, miss_ids[i], active_mask, i);
            }
            HF_CUDA_CHECK(cudaEventRecord(ev_dma_done_, stream_dma_));
            HF_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ev_dma_done_, 0));

            void** hm = h_ptr_buf_ + 3 * size_t(K);
            void** dm = d_ptr_buf_ + 3 * size_t(K);
            float* hwm = h_w_buf_ + size_t(K);
            float* dwm = d_w_buf_ + size_t(K);
            for (int i = 0; i < miss_k; ++i) {
                uint8_t* base = ld.vram_base + size_t(miss_slots[i]) * ld.packed_bytes;
                hm[0 * K + i] = base + ld.off_gate;
                hm[1 * K + i] = base + ld.off_up;
                hm[2 * K + i] = base + ld.off_down;
                hwm[i] = miss_w[i];
            }
            HF_CUDA_CHECK(cudaMemcpyAsync(dm, hm, 3 * size_t(K) * sizeof(void*),
                                          cudaMemcpyHostToDevice, compute_stream));
            HF_CUDA_CHECK(cudaMemcpyAsync(dwm, hwm, size_t(miss_k) * sizeof(float),
                                          cudaMemcpyHostToDevice, compute_stream));
            ggml_q::launch_ggml_moe_gate_up_silu_m1(
                ld.gate_type, ld.up_type,
                dm + 0 * K, dm + 1 * K,
                d_x_f32, d_inter_m1_, miss_k, H, FF, compute_stream);
            ggml_q::launch_ggml_moe_down_accum_m1(
                ld.down_type,
                dm + 2 * K, dwm,
                d_inter_m1_, d_y_out_f32, miss_k, H, FF, y_initialized, compute_stream);
        }
        return;
    }

    // ========================================================================
    // Prefill Path (M > 1): single pinned H2D upload of all token-expert pairs,
    // direct-quant small-M fast path (cnt <= 8), ping-pong async DMA waves!
    // ========================================================================
    if (!add_to_y) {
        HF_CUDA_CHECK(cudaMemsetAsync(d_y_out_f32, 0, size_t(M) * size_t(H) * sizeof(float), compute_stream));
    }

    int counts[1024] = {};
    int offsets[1024] = {};
    int cursors[1024] = {};
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            const int e = h_topk_ids_[m * K + k];
            if (e >= 0 && e < E) ++counts[e];
        }
    }
    int total_pairs = 0;
    for (int e = 0; e < E; ++e) {
        offsets[e] = total_pairs;
        cursors[e] = total_pairs;
        total_pairs += counts[e];
    }
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            const int e = h_topk_ids_[m * K + k];
            if (e >= 0 && e < E) {
                const int pos = cursors[e]++;
                h_all_tok_idx_[pos] = m;
                h_all_tok_w_[pos]   = h_topk_w_[m * K + k];
            }
        }
    }

    // ONE single pinned async H2D copy for ALL active experts in this layer!
    if (total_pairs > 0) {
        HF_CUDA_CHECK(cudaMemcpyAsync(d_all_tok_idx_, h_all_tok_idx_, size_t(total_pairs) * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, compute_stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_all_tok_w_,   h_all_tok_w_,   size_t(total_pairs) * sizeof(float),
                                      cudaMemcpyHostToDevice, compute_stream));
    }

    std::vector<int> hits, misses;
    hits.reserve(256);
    misses.reserve(256);
    for (int e = 0; e < E; ++e) {
        if (counts[e] == 0) continue;
        if (ld.expert_to_slot[e] >= 0) hits.push_back(e);
        else                           misses.push_back(e);
    }

    auto run_one_expert = [&](int e, int slot) {
        const int cnt = counts[e];
        const int off = offsets[e];
        uint8_t* base = ld.vram_base + size_t(slot) * ld.packed_bytes;
        ggml_q::launch_ggml_moe_expert_multi_m(
            ld.gate_type, base + ld.off_gate,
            ld.up_type,   base + ld.off_up,
            ld.down_type, base + ld.off_down,
            d_x_f32, d_y_out_f32, d_all_tok_idx_ + off, d_all_tok_w_ + off, cnt, H, FF,
            d_scratch_bf16, d_scratch_f32, cublas, compute_stream);
    };

    uint64_t in_flight_since = step_clock_ + 1;

    // 1. Run all VRAM-hit experts first (no sync!)
    for (int e : hits) {
        const int s = ld.expert_to_slot[e];
        ld.slot_last_use[s] = ++step_clock_;
        stats_.vram_hits += uint64_t(counts[e]);
        run_one_expert(e, s);
    }

    // 2. Stream cold experts in ping-pong waves of WAVE_SLOTS (16), only syncing compute_stream
    //    if LRU eviction actually collides with an in-flight VRAM slot!
    //    First submit parallel NVMe readahead for cold misses (up to 32 experts ahead) to maximize NVMe queue depth!
    int wave_idx = 0;
    for (size_t i = 0; i < misses.size(); i += size_t(WAVE_SLOTS), ++wave_idx) {
        const size_t wave = std::min(size_t(WAVE_SLOTS), misses.size() - i);
        const size_t adv_end = std::min(misses.size(), i + size_t(2 * WAVE_SLOTS));
        for (size_t a = i; a < adv_end; ++a) {
            const int e = misses[a];
            if (!ld.expert_in_ram[e]) {
                advise_expert_willneed(ld.mmap_gate + size_t(e) * ld.gate_bytes, ld.gate_bytes,
                                       ld.mmap_up   + size_t(e) * ld.up_bytes,   ld.up_bytes,
                                       ld.mmap_down + size_t(e) * ld.down_bytes, ld.down_bytes);
            }
        }
        const int half = wave_idx & 1;
        // Wait only for previous DMA using this same bounce half (never stalls compute_stream!)
        if (wave_idx >= 2) {
            HF_CUDA_CHECK(cudaEventSynchronize(ev_bounce_done_[half]));
        }

        bool wave_mask[1024] = {};
        for (size_t j = 0; j < wave; ++j) wave_mask[misses[i + j]] = true;

        int slots[WAVE_SLOTS];
        for (size_t j = 0; j < wave; ++j) {
            slots[j] = promote_expert_async(
                ld, misses[i + j], wave_mask, half * WAVE_SLOTS + int(j),
                &in_flight_since, compute_stream);
        }
        HF_CUDA_CHECK(cudaEventRecord(ev_bounce_done_[half], stream_dma_));
        HF_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ev_bounce_done_[half], 0));
        for (size_t j = 0; j < wave; ++j) {
            run_one_expert(misses[i + j], slots[j]);
        }
    }
}

void Qwen4ExpMoePool::forward_layer(
    int layer_idx,
    const float* d_x_f32,
    const int32_t* d_topk_ids,
    const float* d_topk_weights,
    float* d_y_out_f32,
    int M,
    bool add_to_y,
    __nv_bfloat16* d_scratch_bf16,
    float* d_scratch_f32,
    cublasHandle_t cublas,
    cudaStream_t compute_stream)
{
    begin_route_async(d_topk_ids, d_topk_weights, M, compute_stream);
    finish_layer(layer_idx, d_x_f32, d_y_out_f32, M, add_to_y,
                 d_scratch_bf16, d_scratch_f32, cublas, compute_stream);
}

} // namespace qwen4exp
} // namespace hf
