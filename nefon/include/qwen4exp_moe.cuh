#pragma once

#include "gguf_loader.hpp"
#include "qwen4exp_config.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <thread>
#include <vector>

namespace hf {
namespace qwen4exp {

struct MoeCacheStats {
    uint64_t vram_hits   = 0;
    uint64_t ram_misses  = 0;
    uint64_t nvme_misses = 0;
    uint64_t dma_bytes   = 0;
    size_t vram_bytes    = 0;
    size_t ram_bytes     = 0;
    size_t nvme_bytes    = 0;
    int total_experts    = 0;
    int vram_slots       = 0;
    int ram_experts      = 0;
};

// Three-Tier MoE Expert Pool for Qwen3.8-Flash-Next (48 layers x 512 experts):
//   Tier 0 (VRAM):     Dynamic per-layer LRU hot-expert cache in GPU GDDR6 (960 GB/s hits).
//   Tier 1 (Host RAM): Packed contiguous [gate|up|down] expert blocks in host RAM (zero disk I/O).
//   Tier 2 (NVMe mmap):Direct fallback into mmap'd GGUF shards when model exceeds host RAM budget.
// Uses a pinned bounce ring + dedicated async DMA stream overlapped with GPU compute!
class Qwen4ExpMoePool {
public:
    Qwen4ExpMoePool() = default;
    ~Qwen4ExpMoePool();

    Qwen4ExpMoePool(const Qwen4ExpMoePool&) = delete;
    Qwen4ExpMoePool& operator=(const Qwen4ExpMoePool&) = delete;

    // Initialize 3-tier pool from already-opened GgufLoader.
    // vram_base / vram_bytes: GPU memory slice dedicated to the Tier-0 dynamic expert cache.
    // ram_budget_bytes: host RAM budget for Tier-1 packed experts (0 = auto-detect safe limit).
    void init(const GgufLoader& gguf,
              const Qwen4ExpConfig& cfg,
              void* vram_base,
              size_t vram_bytes,
              size_t ram_budget_bytes);

    void release();

    // Split API to overlap Shared Expert compute on compute_stream with router D2H + async DMA:
    //   1. Call begin_route_async() immediately after launch_moe_router_softmax_topk().
    //   2. Enqueue Shared Expert on compute_stream.
    //   3. Call finish_layer() — waits only on stream_dma_ (router D2H) while Shared Expert runs!
    void begin_route_async(
        const int32_t* d_topk_ids,
        const float* d_topk_weights,
        int M,
        cudaStream_t compute_stream);

    void finish_layer(
        int layer_idx,
        const float* d_x_f32,
        float* d_y_out_f32,
        int M,
        bool add_to_y,
        __nv_bfloat16* d_scratch_bf16,
        float* d_scratch_f32,
        cublasHandle_t cublas,
        cudaStream_t compute_stream);

    // Convenience wrapper calling begin_route_async() + finish_layer().
    void forward_layer(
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
        cudaStream_t compute_stream);

    MoeCacheStats stats() const { return stats_; }
    void reset_counters() {
        stats_.vram_hits = 0;
        stats_.ram_misses = 0;
        stats_.nvme_misses = 0;
        stats_.dma_bytes = 0;
    }

private:
    struct LayerDesc {
        uint32_t gate_type = 0, up_type = 0, down_type = 0;
        size_t gate_bytes = 0, up_bytes = 0, down_bytes = 0;
        size_t off_gate = 0, off_up = 0, off_down = 0;
        size_t packed_bytes = 0; // align256(gate) + align256(up) + align256(down)

        // Tier 2 (NVMe mmap raw pointers into GgufLoader shards)
        const uint8_t* mmap_gate = nullptr;
        const uint8_t* mmap_up   = nullptr;
        const uint8_t* mmap_down = nullptr;

        // Tier 1 (Host OS page-cache tracking — zero-duplication Tier-1 RAM!)
        std::vector<uint8_t> expert_in_ram; // [num_experts] -> 1 once touched or prefetched into host RAM

        // Tier 0 (VRAM frequency-protected LRU cache for this layer)
        uint8_t* vram_base = nullptr;
        int num_vram_slots = 0;
        std::vector<int32_t> expert_to_slot; // [num_experts] -> slot or -1
        std::vector<int32_t> slot_to_expert; // [num_vram_slots] -> expert_id or -1
        std::vector<uint64_t> slot_last_use; // [num_vram_slots]
        std::vector<uint32_t> slot_freq;     // [num_vram_slots] LFU-protected hit count
        uint64_t evict_count = 0;
    };

    // Promote a batch of `count` missed experts in parallel (OpenMP host copy into disjoint bounce slots
    // + async PCIe H2D DMA on stream_dma_) with frequency-protected LRU eviction.
    void promote_wave_async(
        LayerDesc& ld, const int* miss_ids, const int* miss_cnts, int count,
        const bool* active_mask, int bounce_base, int* out_slots,
        uint64_t* in_flight_since_clock = nullptr,
        cudaStream_t compute_stream = nullptr);

    Qwen4ExpConfig cfg_;
    std::vector<LayerDesc> layers_;
    MoeCacheStats stats_;
    uint64_t step_clock_ = 0;
    uint64_t desc_batch_idx_ = 0;

    // Zero-duplication Tier-1 Host RAM background prefetcher (MADV_WILLNEED on mmap MoE tensors)
    size_t ram_budget_bytes_ = 0;
    std::atomic<bool> stop_prefetch_{false};
    std::atomic<bool> inference_active_{false};
    std::atomic<size_t> ram_prefetched_bytes_{0};
    std::thread prefetch_thread_;

    // Async DMA infrastructure + ping-pong pinned host bounce ring (2 x 16 slots = 32)
    static constexpr int WAVE_SLOTS   = 16;
    static constexpr int BOUNCE_SLOTS = 32;
    size_t max_packed_bytes_ = 0;
    uint8_t* h_bounce_ = nullptr; // BOUNCE_SLOTS * max_packed_bytes_ pinned host memory
    cudaStream_t stream_dma_     = nullptr;
    cudaEvent_t ev_route_done_     = nullptr;
    cudaEvent_t ev_dma_done_       = nullptr;
    cudaEvent_t ev_bounce_done_[2] = {nullptr, nullptr};
    cudaEvent_t ev_desc_h2d_[2]    = {nullptr, nullptr};

    // Small pinned host + device transfer buffers for routing, M=1 pointers, and batched M>1 descriptors
    int32_t* h_topk_ids_    = nullptr;
    float*   h_topk_w_      = nullptr;
    void**   h_ptr_buf_     = nullptr; // 6 * K pointers (hit + miss halves)
    float*   h_w_buf_       = nullptr; // 2 * K weights
    void**   d_ptr_buf_     = nullptr;
    float*   d_w_buf_       = nullptr;
    float*   d_inter_m1_    = nullptr; // [K, FF]
    int32_t* h_all_tok_idx_ = nullptr; // [max_m_route * K] pinned
    float*   h_all_tok_w_   = nullptr; // [max_m_route * K] pinned
    int32_t* d_all_tok_idx_ = nullptr; // [max_m_route * K] device
    float*   d_all_tok_w_   = nullptr; // [max_m_route * K] device

    // Ping-pong batched M>1 MoE descriptors (2 halves so CPU packing overlaps GPU compute!)
    void**   h_pair_gate_[2]    = {nullptr, nullptr};
    void**   h_pair_up_[2]      = {nullptr, nullptr};
    int32_t* h_pair_tok_[2]     = {nullptr, nullptr};
    void**   h_tok_down_[2]     = {nullptr, nullptr};
    int32_t* h_tok_pair_idx_[2] = {nullptr, nullptr};
    float*   h_tok_w_csr_[2]    = {nullptr, nullptr};
    int32_t* h_tok_off_[2]      = {nullptr, nullptr};

    void**   d_pair_gate_[2]    = {nullptr, nullptr};
    void**   d_pair_up_[2]      = {nullptr, nullptr};
    int32_t* d_pair_tok_[2]     = {nullptr, nullptr};
    void**   d_tok_down_[2]     = {nullptr, nullptr};
    int32_t* d_tok_pair_idx_[2] = {nullptr, nullptr};
    float*   d_tok_w_csr_[2]    = {nullptr, nullptr};
    int32_t* d_tok_off_[2]      = {nullptr, nullptr};
};

} // namespace qwen4exp
} // namespace hf
