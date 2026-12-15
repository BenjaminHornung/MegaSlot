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

struct MoeM1DescDev {
    void* gate[16];
    void* up[16];
    void* down[16];
    float w[16];
};

struct MoeM1RouteResDev {
    int32_t hit_k;
    int32_t miss_k;
    int32_t hit_slots[16];
    int32_t hit_ids[16];
    int32_t miss_ids[16];
    float   miss_w[16];
};

struct SlotUpdateDev {
    int32_t old_e;
    int32_t new_e;
    int32_t slot;
};

// 1-thread GPU slot resolver for M=1: reads d_expert_to_slot[layer], partitions top-K into
// VRAM hits (populates d_desc[0] directly in VRAM!) and misses (writes 208-byte d_res for D2H).
// Supports opt-in VRAM-aware tail-skipping (`tail_skip_thresh > 0`) right on the GPU!
__global__ void moe_m1_resolve_slots_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const int32_t* __restrict__ expert_to_slot,
    uint8_t* vram_base,
    size_t packed_bytes, size_t off_gate, size_t off_up, size_t off_down,
    int K, int E, float tail_skip_thresh,
    MoeM1DescDev* __restrict__ hit_desc,
    MoeM1RouteResDev* __restrict__ res)
{
    int hit_k = 0, miss_k = 0;
    int32_t h_slots[16], h_ids[16], m_ids[16];
    float   h_w[16], m_w[16];
    float hit_w_sum = 0.0f, miss_w_sum = 0.0f;

    for (int k = 0; k < K; ++k) {
        const int e = topk_ids[k];
        const float w = topk_w[k];
        const int s = (e >= 0 && e < E) ? expert_to_slot[e] : -1;
        if (s >= 0) {
            h_slots[hit_k] = s;
            h_ids[hit_k]   = e;
            h_w[hit_k]     = w;
            hit_w_sum += w;
            ++hit_k;
        } else if (e >= 0 && e < E) {
            m_ids[miss_k] = e;
            m_w[miss_k]   = w;
            miss_w_sum += w;
            ++miss_k;
        }
    }

    // Opt-in VRAM-aware tail skipping (only when tail_skip_thresh > 0 and >= 4 hits exist!)
    float renorm = 1.0f;
    if (tail_skip_thresh > 0.0f && miss_k > 0 && hit_k >= 4) {
        int kept_m = 0;
        float kept_w_sum = hit_w_sum;
        for (int i = 0; i < miss_k; ++i) {
            if (m_w[i] >= tail_skip_thresh) {
                m_ids[kept_m] = m_ids[i];
                m_w[kept_m]   = m_w[i];
                kept_w_sum += m_w[i];
                ++kept_m;
            }
        }
        if (kept_m < miss_k && kept_w_sum > 1e-6f) {
            renorm = (hit_w_sum + miss_w_sum) / kept_w_sum;
            miss_k = kept_m;
        }
    }

    res->hit_k = hit_k;
    res->miss_k = miss_k;
    for (int i = 0; i < hit_k; ++i) {
        uint8_t* base = vram_base + size_t(h_slots[i]) * packed_bytes;
        hit_desc->gate[i] = base + off_gate;
        hit_desc->up[i]   = base + off_up;
        hit_desc->down[i] = base + off_down;
        hit_desc->w[i]    = h_w[i] * renorm;
        res->hit_slots[i] = h_slots[i];
        res->hit_ids[i]   = h_ids[i];
    }
    for (int i = 0; i < miss_k; ++i) {
        res->miss_ids[i] = m_ids[i];
        res->miss_w[i]   = m_w[i] * renorm;
    }
}

__global__ void moe_update_slot_map_kernel(
    int32_t* __restrict__ expert_to_slot,
    const SlotUpdateDev* __restrict__ updates,
    int count, int E)
{
    // Serialized in thread 0 so eviction-then-reinsertion ordering matches host exactly!
    if (threadIdx.x != 0) return;
    for (int i = 0; i < count; ++i) {
        const int oe = updates[i].old_e;
        const int ne = updates[i].new_e;
        if (oe >= 0 && oe < E) expert_to_slot[oe] = -1;
        if (ne >= 0 && ne < E) expert_to_slot[ne] = updates[i].slot;
    }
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
    desc_batch_idx_ = 0;
    layers_.clear();

    if (ev_route_done_)     { (void)cudaEventDestroy(ev_route_done_); ev_route_done_ = nullptr; }
    if (ev_dma_done_)       { (void)cudaEventDestroy(ev_dma_done_); ev_dma_done_ = nullptr; }
    if (ev_compute_busy_)   { (void)cudaEventDestroy(ev_compute_busy_); ev_compute_busy_ = nullptr; }
    for (int i = 0; i < 2; ++i) {
        if (ev_bounce_done_[i]) { (void)cudaEventDestroy(ev_bounce_done_[i]); ev_bounce_done_[i] = nullptr; }
    }
    for (int i = 0; i < DESC_RING; ++i) {
        if (ev_desc_h2d_[i]) { (void)cudaEventDestroy(ev_desc_h2d_[i]); ev_desc_h2d_[i] = nullptr; }
        if (h_desc_slab_[i]) { (void)cudaFreeHost(h_desc_slab_[i]); h_desc_slab_[i] = nullptr; }
        if (d_desc_slab_[i]) { (void)cudaFree(d_desc_slab_[i]); d_desc_slab_[i] = nullptr; }
    }
    desc_slab_bytes_ = 0;
    if (stream_dma_)        { (void)cudaStreamDestroy(stream_dma_); stream_dma_ = nullptr; }
    if (h_bounce_)          { (void)cudaFreeHost(h_bounce_); h_bounce_ = nullptr; }
    if (h_topk_ids_)        { (void)cudaFreeHost(h_topk_ids_); h_topk_ids_ = nullptr; }
    if (h_topk_w_)          { (void)cudaFreeHost(h_topk_w_); h_topk_w_ = nullptr; }
    if (h_m1_desc_)         { (void)cudaFreeHost(h_m1_desc_); h_m1_desc_ = nullptr; }
    if (h_all_tok_idx_)     { (void)cudaFreeHost(h_all_tok_idx_); h_all_tok_idx_ = nullptr; }
    if (h_all_tok_w_)       { (void)cudaFreeHost(h_all_tok_w_); h_all_tok_w_ = nullptr; }
    if (d_m1_desc_)         { (void)cudaFree(d_m1_desc_); d_m1_desc_ = nullptr; }
    if (d_inter_m1_)        { (void)cudaFree(d_inter_m1_); d_inter_m1_ = nullptr; }
    if (d_all_tok_idx_)     { (void)cudaFree(d_all_tok_idx_); d_all_tok_idx_ = nullptr; }
    if (d_all_tok_w_)       { (void)cudaFree(d_all_tok_w_); d_all_tok_w_ = nullptr; }
    if (d_expert_to_slot_)  { (void)cudaFree(d_expert_to_slot_); d_expert_to_slot_ = nullptr; }
    if (h_slot_upd_)        { (void)cudaFreeHost(h_slot_upd_); h_slot_upd_ = nullptr; }
    if (d_slot_upd_)        { (void)cudaFree(d_slot_upd_); d_slot_upd_ = nullptr; }
    if (h_slot_sync_)       { (void)cudaFreeHost(h_slot_sync_); h_slot_sync_ = nullptr; }
    if (h_route_res_)       { (void)cudaFreeHost(h_route_res_); h_route_res_ = nullptr; }
    if (d_route_res_)       { (void)cudaFree(d_route_res_); d_route_res_ = nullptr; }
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
        ld.slot_freq.assign(size_t(slots), 0);
        ld.evict_count = 0;
        vram_used += size_t(slots) * ld.packed_bytes;
        total_vram_slots += slots;
    }

    // Allocate GPU-side slot lookup table [L, E] initialized to -1 (0xFF bytes = -1 int32!)
    HF_CUDA_CHECK(cudaMalloc(&d_expert_to_slot_, size_t(L) * size_t(E) * sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMemset(d_expert_to_slot_, 0xFF, size_t(L) * size_t(E) * sizeof(int32_t)));
    HF_CUDA_CHECK(cudaHostAlloc(&h_slot_upd_,  size_t(WAVE_SLOTS) * sizeof(SlotUpdate), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaMalloc(&d_slot_upd_,     size_t(WAVE_SLOTS) * sizeof(SlotUpdate)));
    HF_CUDA_CHECK(cudaHostAlloc(&h_slot_sync_, size_t(L) * size_t(E) * sizeof(int32_t), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_route_res_, sizeof(MoeM1RouteRes), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaMalloc(&d_route_res_,    sizeof(MoeM1RouteRes)));

    // 2. Allocate async DMA stream, events, and ping-pong pinned bounce ring
    HF_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_dma_, cudaStreamNonBlocking));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_route_done_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_dma_done_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_compute_busy_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_bounce_done_[0], cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_bounce_done_[1], cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaHostAlloc(&h_bounce_, size_t(BOUNCE_SLOTS) * max_packed_bytes_, cudaHostAllocDefault));

    const int max_m_route = 4096;
    const size_t max_pairs = size_t(max_m_route) * size_t(cfg.top_k);
    HF_CUDA_CHECK(cudaHostAlloc(&h_topk_ids_,    max_pairs * sizeof(int32_t), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_topk_w_,      max_pairs * sizeof(float),   cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_m1_desc_,     2 * sizeof(MoeM1Desc),       cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_all_tok_idx_, max_pairs * sizeof(int32_t), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_all_tok_w_,   max_pairs * sizeof(float),   cudaHostAllocDefault));

    HF_CUDA_CHECK(cudaMalloc(&d_m1_desc_,     2 * sizeof(MoeM1Desc)));
    HF_CUDA_CHECK(cudaMalloc(&d_inter_m1_,    size_t(cfg.top_k) * size_t(FF) * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_all_tok_idx_, max_pairs * sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_all_tok_w_,   max_pairs * sizeof(float)));

    desc_slab_bytes_ = align_up(max_pairs * (3 * sizeof(void*) + 3 * sizeof(int32_t) + sizeof(float)) + 256, 256);
    for (int i = 0; i < DESC_RING; ++i) {
        HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_desc_h2d_[i], cudaEventDisableTiming));
        HF_CUDA_CHECK(cudaHostAlloc(&h_desc_slab_[i], desc_slab_bytes_, cudaHostAllocDefault));
        HF_CUDA_CHECK(cudaMalloc(&d_desc_slab_[i], desc_slab_bytes_));
    }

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

void Qwen4ExpMoePool::promote_wave_async(
    LayerDesc& ld, const int* miss_ids, const int* miss_cnts, int count,
    const bool* active_mask, int bounce_base, int* out_slots,
    uint64_t* in_flight_since_clock, cudaStream_t compute_stream,
    SlotUpdate* out_updates)
{
    if (count <= 0) return;

    // 1. Choose `count` distinct frequency-protected LRU victim slots on main thread
    //    (protects hot decode experts from transient cnt==1 prefill misses!)
    bool need_sync = false;
    for (int j = 0; j < count; ++j) {
        const int e = miss_ids[j];
        const bool transient = (miss_cnts != nullptr && miss_cnts[j] <= 1);
        const uint32_t prot_thr = transient ? 4u : 12u;

        int victim = -1;
        int best_tier = 2;
        uint64_t best_age = UINT64_MAX;
        for (int s = 0; s < ld.num_vram_slots; ++s) {
            const int cur_e = ld.slot_to_expert[s];
            if (cur_e >= 0 && active_mask && active_mask[cur_e]) continue;
            const int tier = (cur_e < 0) ? -1 : ((ld.slot_freq[s] >= prot_thr) ? 1 : 0);
            const uint64_t age = ld.slot_last_use[s];
            if (tier < best_tier || (tier == best_tier && age < best_age)) {
                best_tier = tier;
                best_age = age;
                victim = s;
            }
        }
        if (victim < 0) victim = 0;

        if (in_flight_since_clock && compute_stream && ld.slot_last_use[victim] >= *in_flight_since_clock) {
            need_sync = true;
        }

        const int old_e = ld.slot_to_expert[victim];
        if (old_e >= 0) ld.expert_to_slot[old_e] = -1;
        if (out_updates) {
            out_updates[j].old_e = old_e;
            out_updates[j].new_e = e;
            out_updates[j].slot  = victim;
        }

        ld.slot_to_expert[victim] = e;
        ld.expert_to_slot[e] = victim;
        ld.slot_last_use[victim] = ++step_clock_;
        ld.slot_freq[victim] = transient ? 1u : (miss_cnts ? std::min<uint32_t>(uint32_t(miss_cnts[j]), 16u) : 4u);
        out_slots[j] = victim;

        if (++ld.evict_count % 256 == 0) {
            for (int s = 0; s < ld.num_vram_slots; ++s) ld.slot_freq[s] >>= 1;
        }
        if (ld.expert_in_ram[e]) {
            ++stats_.ram_misses;
        } else {
            ld.expert_in_ram[e] = 1;
            ++stats_.nvme_misses;
            ++stats_.ram_experts;
        }
    }
    stats_.ram_bytes = std::max(ram_prefetched_bytes_.load(std::memory_order_relaxed),
                                size_t(stats_.ram_experts) * max_packed_bytes_);

    // 2. Parallel OpenMP host staging into disjoint pinned bounce slots (overlaps 100% with compute_stream!)
    struct CopyCtx {
        const LayerDesc* ld;
        const int* ids;
        uint8_t* h_bounce;
        size_t max_packed;
        int bounce_base;
    } cctx{&ld, miss_ids, h_bounce_, max_packed_bytes_, bounce_base};
    auto copy_one = [](int j, void* vp) {
        const auto& c = *static_cast<const CopyCtx*>(vp);
        const int e = c.ids[j];
        uint8_t* bounce = c.h_bounce + size_t((c.bounce_base + j) % BOUNCE_SLOTS) * c.max_packed;
        std::memcpy(bounce + c.ld->off_gate, c.ld->mmap_gate + size_t(e) * c.ld->gate_bytes, c.ld->gate_bytes);
        std::memcpy(bounce + c.ld->off_up,   c.ld->mmap_up   + size_t(e) * c.ld->up_bytes,   c.ld->up_bytes);
        std::memcpy(bounce + c.ld->off_down, c.ld->mmap_down + size_t(e) * c.ld->down_bytes, c.ld->down_bytes);
    };
    parallel_for_host(count, (count >= 2) ? std::min(count, 12) : 1, copy_one, &cctx);

    // 3. Non-blocking GPU-side wait if any victim slot was read in-flight by compute_stream
    //    (stream_dma_ waits on GPU event instead of stalling the CPU with cudaStreamSynchronize!)
    if (need_sync && in_flight_since_clock && compute_stream) {
        HF_CUDA_CHECK(cudaEventRecord(ev_compute_busy_, compute_stream));
        HF_CUDA_CHECK(cudaStreamWaitEvent(stream_dma_, ev_compute_busy_, 0));
        *in_flight_since_clock = step_clock_ + 1;
    }

    // 4. Enqueue async PCIe H2D transfers on stream_dma_
    for (int j = 0; j < count; ++j) {
        uint8_t* bounce = h_bounce_ + size_t((bounce_base + j) % BOUNCE_SLOTS) * max_packed_bytes_;
        uint8_t* dst_vram = ld.vram_base + size_t(out_slots[j]) * ld.packed_bytes;
        HF_CUDA_CHECK(cudaMemcpyAsync(dst_vram, bounce, ld.packed_bytes, cudaMemcpyHostToDevice, stream_dma_));
        stats_.dma_bytes += ld.packed_bytes;
    }
}

void Qwen4ExpMoePool::resolve_m1_slots_gpu(
    int layer_idx,
    const int32_t* d_topk_ids,
    const float* d_topk_weights,
    cudaStream_t compute_stream)
{
    const auto& ld = layers_[layer_idx];
    const int E = cfg_.num_experts;
    const int K = cfg_.top_k;
    moe_m1_resolve_slots_kernel<<<1, 1, 0, compute_stream>>>(
        d_topk_ids, d_topk_weights,
        d_expert_to_slot_ + size_t(layer_idx) * size_t(E),
        ld.vram_base, ld.packed_bytes, ld.off_gate, ld.off_up, ld.off_down,
        K, E, tail_skip_thresh_,
        reinterpret_cast<MoeM1DescDev*>(&d_m1_desc_[0]),
        reinterpret_cast<MoeM1RouteResDev*>(d_route_res_));
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void Qwen4ExpMoePool::begin_route_m1_async(cudaStream_t compute_stream) {
    HF_CUDA_CHECK(cudaEventRecord(ev_route_done_, compute_stream));
    HF_CUDA_CHECK(cudaStreamWaitEvent(stream_dma_, ev_route_done_, 0));
    HF_CUDA_CHECK(cudaMemcpyAsync(h_route_res_, d_route_res_, sizeof(MoeM1RouteRes),
                                  cudaMemcpyDeviceToHost, stream_dma_));
}

void Qwen4ExpMoePool::launch_m1_hits_gpu(
    int layer_idx,
    const float* d_x_f32,
    float* d_y_out_f32,
    cudaStream_t compute_stream)
{
    const auto& ld = layers_[layer_idx];
    const int K = cfg_.top_k;
    const int H = cfg_.hidden_size;
    const int FF = cfg_.moe_intermediate;
    const int32_t* d_hit_k = &d_route_res_->hit_k;
    ggml_q::launch_ggml_moe_gate_up_silu_m1(
        ld.gate_type, ld.up_type,
        d_m1_desc_[0].gate, d_m1_desc_[0].up,
        d_x_f32, d_inter_m1_, K, H, FF, compute_stream, d_hit_k);
    ggml_q::launch_ggml_moe_down_accum_m1(
        ld.down_type,
        d_m1_desc_[0].down, d_m1_desc_[0].w,
        d_inter_m1_, d_y_out_f32, K, H, FF, /*add_to_y=*/true, compute_stream, d_hit_k);
}

void Qwen4ExpMoePool::finish_m1_layer(
    int layer_idx,
    const float* d_x_f32,
    float* d_y_out_f32,
    cudaStream_t compute_stream)
{
    auto& ld = layers_[layer_idx];
    const int H = cfg_.hidden_size;
    const int FF = cfg_.moe_intermediate;
    const int E = cfg_.num_experts;

    struct ActiveScope {
        std::atomic<bool>& flag;
        explicit ActiveScope(std::atomic<bool>& f) : flag(f) { flag.store(true, std::memory_order_relaxed); }
        ~ActiveScope() { flag.store(false, std::memory_order_relaxed); }
    } active_guard(inference_active_);

    // Wait ONLY for the 208-byte d_route_res_ D2H (GPU is concurrently running SharedExp + ALL VRAM hits!)
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_dma_));

    const int hit_k = h_route_res_->hit_k;
    const int miss_k = h_route_res_->miss_k;

    bool active_mask[1024] = {};
    for (int i = 0; i < hit_k; ++i) {
        const int s = h_route_res_->hit_slots[i];
        const int e = h_route_res_->hit_ids[i];
        if (e >= 0 && e < E) active_mask[e] = true;
        if (s >= 0 && s < ld.num_vram_slots) {
            ld.slot_last_use[s] = ++step_clock_;
            ld.slot_freq[s] = std::min<uint32_t>(ld.slot_freq[s] + 4u, 64u);
        }
        ++stats_.vram_hits;
    }

    // Fast path (~70% of layers!): ZERO misses -> GPU already executed ALL hits with ZERO CPU stall!
    if (miss_k <= 0) return;

    for (int i = 0; i < miss_k; ++i) {
        const int e = h_route_res_->miss_ids[i];
        if (e >= 0 && e < E) active_mask[e] = true;
        if (e >= 0 && e < E && !ld.expert_in_ram[e]) {
            advise_expert_willneed(ld.mmap_gate + size_t(e) * ld.gate_bytes, ld.gate_bytes,
                                   ld.mmap_up   + size_t(e) * ld.up_bytes,   ld.up_bytes,
                                   ld.mmap_down + size_t(e) * ld.down_bytes, ld.down_bytes);
        }
    }

    int miss_slots[16];
    promote_wave_async(ld, h_route_res_->miss_ids, nullptr, miss_k, active_mask, 0,
                       miss_slots, nullptr, nullptr, h_slot_upd_);
    HF_CUDA_CHECK(cudaEventRecord(ev_dma_done_, stream_dma_));
    HF_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ev_dma_done_, 0));

    // Sync GPU slot table for these miss_k promoted slots!
    HF_CUDA_CHECK(cudaMemcpyAsync(d_slot_upd_, h_slot_upd_, size_t(miss_k) * sizeof(SlotUpdate),
                                  cudaMemcpyHostToDevice, compute_stream));
    moe_update_slot_map_kernel<<<1, 32, 0, compute_stream>>>(
        d_expert_to_slot_ + size_t(layer_idx) * size_t(E),
        reinterpret_cast<const SlotUpdateDev*>(d_slot_upd_), miss_k, E);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    MoeM1Desc& hm = h_m1_desc_[1];
    for (int i = 0; i < miss_k; ++i) {
        uint8_t* base = ld.vram_base + size_t(miss_slots[i]) * ld.packed_bytes;
        hm.gate[i] = base + ld.off_gate;
        hm.up[i]   = base + ld.off_up;
        hm.down[i] = base + ld.off_down;
        hm.w[i]    = h_route_res_->miss_w[i];
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(&d_m1_desc_[1], &hm, sizeof(MoeM1Desc),
                                  cudaMemcpyHostToDevice, compute_stream));
    ggml_q::launch_ggml_moe_gate_up_silu_m1(
        ld.gate_type, ld.up_type,
        d_m1_desc_[1].gate, d_m1_desc_[1].up,
        d_x_f32, d_inter_m1_, miss_k, H, FF, compute_stream);
    ggml_q::launch_ggml_moe_down_accum_m1(
        ld.down_type,
        d_m1_desc_[1].down, d_m1_desc_[1].w,
        d_inter_m1_, d_y_out_f32, miss_k, H, FF, /*add_to_y=*/true, compute_stream);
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
    cudaStream_t compute_stream,
    bool is_spec_verify)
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
                ld.slot_freq[s] = std::min<uint32_t>(ld.slot_freq[s] + 4u, 64u);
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
            MoeM1Desc& hd = h_m1_desc_[0];
            for (int i = 0; i < hit_k; ++i) {
                uint8_t* base = ld.vram_base + size_t(hit_slots[i]) * ld.packed_bytes;
                hd.gate[i] = base + ld.off_gate;
                hd.up[i]   = base + ld.off_up;
                hd.down[i] = base + ld.off_down;
                hd.w[i]    = hit_w[i];
            }
            HF_CUDA_CHECK(cudaMemcpyAsync(&d_m1_desc_[0], &hd, sizeof(MoeM1Desc),
                                          cudaMemcpyHostToDevice, compute_stream));
            ggml_q::launch_ggml_moe_gate_up_silu_m1(
                ld.gate_type, ld.up_type,
                d_m1_desc_[0].gate, d_m1_desc_[0].up,
                d_x_f32, d_inter_m1_, hit_k, H, FF, compute_stream);
            ggml_q::launch_ggml_moe_down_accum_m1(
                ld.down_type,
                d_m1_desc_[0].down, d_m1_desc_[0].w,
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
            promote_wave_async(ld, miss_ids, nullptr, miss_k, active_mask, 0, miss_slots);
            HF_CUDA_CHECK(cudaEventRecord(ev_dma_done_, stream_dma_));
            HF_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ev_dma_done_, 0));

            MoeM1Desc& hm = h_m1_desc_[1];
            for (int i = 0; i < miss_k; ++i) {
                uint8_t* base = ld.vram_base + size_t(miss_slots[i]) * ld.packed_bytes;
                hm.gate[i] = base + ld.off_gate;
                hm.up[i]   = base + ld.off_up;
                hm.down[i] = base + ld.off_down;
                hm.w[i]    = miss_w[i];
            }
            HF_CUDA_CHECK(cudaMemcpyAsync(&d_m1_desc_[1], &hm, sizeof(MoeM1Desc),
                                          cudaMemcpyHostToDevice, compute_stream));
            ggml_q::launch_ggml_moe_gate_up_silu_m1(
                ld.gate_type, ld.up_type,
                d_m1_desc_[1].gate, d_m1_desc_[1].up,
                d_x_f32, d_inter_m1_, miss_k, H, FF, compute_stream);
            ggml_q::launch_ggml_moe_down_accum_m1(
                ld.down_type,
                d_m1_desc_[1].down, d_m1_desc_[1].w,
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
    bool tok0_mask[1024] = {};

    // Opt-in VRAM-aware tail skipping on M>1 (prefill + speculative verify when tail_skip_thresh_ > 0)
    (void)is_spec_verify;
    if (tail_skip_thresh_ > 0.0f) {
        for (int m = 0; m < M; ++m) {
            int hits_m = 0;
            float hit_sum = 0.0f, total_sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                const int e = h_topk_ids_[m * K + k];
                const float w = h_topk_w_[m * K + k];
                if (e >= 0 && e < E) {
                    total_sum += w;
                    if (ld.expert_to_slot[e] >= 0) { ++hits_m; hit_sum += w; }
                }
            }
            if (hits_m >= 4) {
                float kept_sum = hit_sum;
                bool skipped_any = false;
                for (int k = 0; k < K; ++k) {
                    const int e = h_topk_ids_[m * K + k];
                    const float w = h_topk_w_[m * K + k];
                    if (e >= 0 && e < E && ld.expert_to_slot[e] < 0) {
                        if (w < tail_skip_thresh_) {
                            h_topk_ids_[m * K + k] = -1;
                            skipped_any = true;
                        } else {
                            kept_sum += w;
                        }
                    }
                }
                if (skipped_any && kept_sum > 1e-6f) {
                    const float renorm = total_sum / kept_sum;
                    for (int k = 0; k < K; ++k) {
                        if (h_topk_ids_[m * K + k] >= 0) h_topk_w_[m * K + k] *= renorm;
                    }
                }
            }
        }
    }

    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            const int e = h_topk_ids_[m * K + k];
            if (e >= 0 && e < E) {
                ++counts[e];
                if (m == 0) tok0_mask[e] = true;
            }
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

    // Upload all-token index/weight tables ONLY if an individual mega-expert exceeds WMMA batch cap (>2048 pairs)
    bool has_mega_expert = false;
    for (int e = 0; e < E; ++e) {
        if (counts[e] > 2048) { has_mega_expert = true; break; }
    }
    if (total_pairs > 0 && has_mega_expert) {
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

    // Hybrid M>1 MoE Execution (accepts arbitrary VRAM base pointers: Tier-0 slots OR draft scratch ring!):
    //   - Small experts (cnt < 16): Expert-Grouped TILE_T=8 direct-quant FP32 (chunked <= 12K pairs)
    //   - Medium/Large experts (16 <= cnt <= 2048): Wave-Batched BF16 WMMA Tensor Core MoE (<= 12 experts, <= 2048 pairs)
    //   - Mega experts (cnt > 2048): single-expert BF16 WMMA fallback
    auto run_expert_batch = [&](const int* exp_ids, uint8_t* const* exp_bases, int n_exps) {
        if (n_exps <= 0) return;

        std::vector<std::pair<int, uint8_t*>> small_exps;
        std::vector<std::pair<int, uint8_t*>> wmma_exps;
        std::vector<std::pair<int, uint8_t*>> mega_exps;
        small_exps.reserve(size_t(n_exps));
        wmma_exps.reserve(size_t(n_exps));
        for (int bi = 0; bi < n_exps; ++bi) {
            const int e = exp_ids[bi];
            const int cnt = counts[e];
            if (cnt <= 0) continue;
            if (cnt < 16)         small_exps.emplace_back(e, exp_bases[bi]);
            else if (cnt <= 2048) wmma_exps.emplace_back(e, exp_bases[bi]);
            else                  mega_exps.emplace_back(e, exp_bases[bi]);
        }

        // 1. Small experts (cnt < 16): TILE_T=8 direct-quant, chunked to <= 12,000 pairs (< 31 MiB scratch!)
        size_t si = 0;
        while (si < small_exps.size()) {
            int num_tiles = 0, num_pairs = 0;
            size_t sj = si;
            while (sj < small_exps.size()) {
                const int cnt = counts[small_exps[sj].first];
                if (num_pairs > 0 && num_pairs + cnt > 12000) break;
                num_tiles += (cnt + 7) / 8;
                num_pairs += cnt;
                ++sj;
            }
            const int dh = int(desc_batch_idx_ & (DESC_RING - 1));
            if (desc_batch_idx_ >= uint64_t(DESC_RING)) {
                HF_CUDA_CHECK(cudaEventSynchronize(ev_desc_h2d_[dh]));
            }
            const size_t off_g   = 0;
            const size_t off_u   = align_up(off_g   + size_t(num_tiles) * sizeof(void*),   16);
            const size_t off_d   = align_up(off_u   + size_t(num_tiles) * sizeof(void*),   16);
            const size_t off_po  = align_up(off_d   + size_t(num_tiles) * sizeof(void*),   16);
            const size_t off_cnt = align_up(off_po  + size_t(num_tiles) * sizeof(int32_t), 16);
            const size_t off_tok = align_up(off_cnt + size_t(num_tiles) * sizeof(int32_t), 16);
            const size_t off_w   = align_up(off_tok + size_t(num_pairs) * sizeof(int32_t), 16);
            const size_t tot_b   = align_up(off_w   + size_t(num_pairs) * sizeof(float),   16);

            uint8_t* hb = h_desc_slab_[dh];
            void**   h_g   = reinterpret_cast<void**>(hb + off_g);
            void**   h_u   = reinterpret_cast<void**>(hb + off_u);
            void**   h_d   = reinterpret_cast<void**>(hb + off_d);
            int32_t* h_po  = reinterpret_cast<int32_t*>(hb + off_po);
            int32_t* h_cnt = reinterpret_cast<int32_t*>(hb + off_cnt);
            int32_t* h_tok = reinterpret_cast<int32_t*>(hb + off_tok);
            float*   h_w   = reinterpret_cast<float*>(hb + off_w);

            int ti = 0, pi = 0;
            for (size_t k = si; k < sj; ++k) {
                const int e = small_exps[k].first;
                const int cnt = counts[e];
                const int off = offsets[e];
                uint8_t* base = small_exps[k].second;
                void* g_ptr = base + ld.off_gate;
                void* u_ptr = base + ld.off_up;
                void* d_ptr = base + ld.off_down;
                for (int t0 = 0; t0 < cnt; t0 += 8) {
                    const int tc = std::min(8, cnt - t0);
                    h_g[ti]   = g_ptr;
                    h_u[ti]   = u_ptr;
                    h_d[ti]   = d_ptr;
                    h_po[ti]  = pi;
                    h_cnt[ti] = tc;
                    ++ti;
                    for (int j = 0; j < tc; ++j) {
                        h_tok[pi] = h_all_tok_idx_[off + t0 + j];
                        h_w[pi]   = h_all_tok_w_[off + t0 + j];
                        ++pi;
                    }
                }
            }
            uint8_t* db = d_desc_slab_[dh];
            HF_CUDA_CHECK(cudaMemcpyAsync(db, hb, tot_b, cudaMemcpyHostToDevice, compute_stream));
            HF_CUDA_CHECK(cudaEventRecord(ev_desc_h2d_[dh], compute_stream));
            ++desc_batch_idx_;

            float* inter_batch = reinterpret_cast<float*>(d_scratch_bf16);
            ggml_q::launch_ggml_moe_grouped_gate_up_silu(
                ld.gate_type, ld.up_type,
                reinterpret_cast<void* const*>(db + off_g),
                reinterpret_cast<void* const*>(db + off_u),
                reinterpret_cast<const int32_t*>(db + off_po),
                reinterpret_cast<const int32_t*>(db + off_cnt),
                reinterpret_cast<const int32_t*>(db + off_tok),
                d_x_f32, inter_batch, num_tiles, H, FF, compute_stream);
            ggml_q::launch_ggml_moe_grouped_down_accum(
                ld.down_type,
                reinterpret_cast<void* const*>(db + off_d),
                reinterpret_cast<const int32_t*>(db + off_po),
                reinterpret_cast<const int32_t*>(db + off_cnt),
                reinterpret_cast<const int32_t*>(db + off_tok),
                reinterpret_cast<const float*>(db + off_w),
                inter_batch, d_y_out_f32, num_tiles, H, FF, compute_stream);
            si = sj;
        }

        // 2. Medium/Large experts (16 <= cnt <= 2048): Wave-Batched BF16 WMMA Tensor Core MoE!
        size_t wi = 0;
        while (wi < wmma_exps.size()) {
            int B = 0, total_p = 0;
            size_t wj = wi;
            while (wj < wmma_exps.size() && B < 12) {
                const int cnt = counts[wmma_exps[wj].first];
                if (B > 0 && total_p + cnt > 2048) break;
                ++B;
                total_p += cnt;
                ++wj;
            }
            const int dh = int(desc_batch_idx_ & (DESC_RING - 1));
            if (desc_batch_idx_ >= uint64_t(DESC_RING)) {
                HF_CUDA_CHECK(cudaEventSynchronize(ev_desc_h2d_[dh]));
            }
            const size_t off_g   = 0;
            const size_t off_u   = align_up(off_g   + size_t(B) * sizeof(void*),   16);
            const size_t off_d   = align_up(off_u   + size_t(B) * sizeof(void*),   16);
            const size_t off_tok = align_up(off_d   + size_t(B) * sizeof(void*),   16);
            const size_t off_w   = align_up(off_tok + size_t(total_p) * sizeof(int32_t), 16);
            const size_t tot_b   = align_up(off_w   + size_t(total_p) * sizeof(float),   16);

            uint8_t* hb = h_desc_slab_[dh];
            void**   h_g   = reinterpret_cast<void**>(hb + off_g);
            void**   h_u   = reinterpret_cast<void**>(hb + off_u);
            void**   h_d   = reinterpret_cast<void**>(hb + off_d);
            int32_t* h_tok = reinterpret_cast<int32_t*>(hb + off_tok);
            float*   h_w   = reinterpret_cast<float*>(hb + off_w);

            int h_po[16], h_cnt[16];
            int pi = 0;
            for (int b = 0; b < B; ++b) {
                const int e = wmma_exps[wi + size_t(b)].first;
                const int cnt = counts[e];
                const int off = offsets[e];
                uint8_t* base = wmma_exps[wi + size_t(b)].second;
                h_g[b]   = base + ld.off_gate;
                h_u[b]   = base + ld.off_up;
                h_d[b]   = base + ld.off_down;
                h_po[b]  = pi;
                h_cnt[b] = cnt;
                std::memcpy(h_tok + pi, h_all_tok_idx_ + off, size_t(cnt) * sizeof(int32_t));
                std::memcpy(h_w   + pi, h_all_tok_w_   + off, size_t(cnt) * sizeof(float));
                pi += cnt;
            }
            uint8_t* db = d_desc_slab_[dh];
            HF_CUDA_CHECK(cudaMemcpyAsync(db, hb, tot_b, cudaMemcpyHostToDevice, compute_stream));
            HF_CUDA_CHECK(cudaEventRecord(ev_desc_h2d_[dh], compute_stream));
            ++desc_batch_idx_;

            ggml_q::launch_ggml_moe_batched_wmma(
                ld.gate_type, ld.up_type, ld.down_type,
                reinterpret_cast<void* const*>(db + off_g),
                reinterpret_cast<void* const*>(db + off_u),
                reinterpret_cast<void* const*>(db + off_d),
                h_po, h_cnt, B, total_p,
                reinterpret_cast<const int32_t*>(db + off_tok),
                reinterpret_cast<const float*>(db + off_w),
                d_x_f32, d_y_out_f32, H, FF, d_scratch_bf16, cublas, compute_stream);
            wi = wj;
        }

        // 3. Mega experts (cnt > 2048): single-expert BF16 WMMA fallback
        for (const auto& [e, base] : mega_exps) {
            const int cnt = counts[e];
            const int off = offsets[e];
            ggml_q::launch_ggml_moe_expert_multi_m(
                ld.gate_type, base + ld.off_gate,
                ld.up_type,   base + ld.off_up,
                ld.down_type, base + ld.off_down,
                d_x_f32, d_y_out_f32, d_all_tok_idx_ + off, d_all_tok_w_ + off, cnt, H, FF,
                d_scratch_bf16, d_scratch_f32, cublas, compute_stream);
        }
    };

    uint64_t in_flight_since = step_clock_ + 1;

    // 1. Run ALL VRAM-hit experts together!
    if (!hits.empty()) {
        std::vector<uint8_t*> hit_bases(hits.size());
        for (size_t i = 0; i < hits.size(); ++i) {
            const int e = hits[i];
            const int s = ld.expert_to_slot[e];
            ld.slot_last_use[s] = ++step_clock_;
            ld.slot_freq[s] = std::min<uint32_t>(ld.slot_freq[s] + uint32_t(counts[e]), 64u);
            stats_.vram_hits += uint64_t(counts[e]);
            hit_bases[i] = ld.vram_base + size_t(s) * ld.packed_bytes;
        }
        run_expert_batch(hits.data(), hit_bases.data(), int(hits.size()));
    }

    // 2. Stream cold misses in ping-pong waves of WAVE_SLOTS (16) into Tier-0 LRU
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
        if (wave_idx >= 2) {
            HF_CUDA_CHECK(cudaEventSynchronize(ev_bounce_done_[half]));
        }

        bool wave_mask[1024] = {};
        int wave_cnts[WAVE_SLOTS];
        for (size_t j = 0; j < wave; ++j) {
            wave_mask[misses[i + j]] = true;
            wave_cnts[j] = counts[misses[i + j]];
        }

        int slots[WAVE_SLOTS];
        promote_wave_async(ld, misses.data() + i, wave_cnts, int(wave),
                           wave_mask, half * WAVE_SLOTS, slots,
                           &in_flight_since, compute_stream);
        HF_CUDA_CHECK(cudaEventRecord(ev_bounce_done_[half], stream_dma_));
        HF_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ev_bounce_done_[half], 0));
        uint8_t* bases[WAVE_SLOTS];
        for (size_t j = 0; j < wave; ++j) bases[j] = ld.vram_base + size_t(slots[j]) * ld.packed_bytes;
        run_expert_batch(misses.data() + i, bases, int(wave));
    }

    // Sync GPU-side d_expert_to_slot_ for this layer once after all promotions (disjoint pinned slice, ZERO sync!)
    if (!misses.empty()) {
        int32_t* h_lay = h_slot_sync_ + size_t(layer_idx) * size_t(E);
        std::memcpy(h_lay, ld.expert_to_slot.data(), size_t(E) * sizeof(int32_t));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_expert_to_slot_ + size_t(layer_idx) * size_t(E),
                                      h_lay, size_t(E) * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, compute_stream));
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
