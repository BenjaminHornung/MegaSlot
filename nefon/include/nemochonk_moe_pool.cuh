#pragma once

#include "nemochonk_config.hpp"
#include "mslot_arena_cache.hpp"
#include "nemochonk_opdiag_shadow.hpp"
#include "nemochonk_quant.cuh"
#include "nemochonk_w127_b_mtp512_n48_trace.hpp"
#include "pure_lru.cuh"
#include "safetensors_loader.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {

struct MoeCacheStats {
    uint64_t hits_vram          = 0;
    uint64_t hits_ram           = 0;
    uint64_t hits_nvme          = 0;
    uint64_t dma_bytes          = 0;
    uint64_t s2_redirects       = 0;
    uint64_t tail_skips         = 0;
    uint64_t total_routed_slots = 0;
    uint64_t total_vram_hits    = 0;
    uint64_t total_ram_misses   = 0;
    uint64_t total_psr_reranks  = 0;
    uint64_t total_tokens       = 0;
    uint64_t total_token_layers = 0;
    size_t vram_bytes      = 0;
    size_t ram_bytes       = 0;
    size_t nvme_bytes      = 0;
    int total_experts      = 0;
    int vram_slots         = 0;
    int ram_experts        = 0;
    // Wave-127B: outside-arena 512/512 MTP residency telemetry
    bool   mtp_outside_arena_active = false;
    size_t mtp_outside_arena_bytes  = 0;
    double mtp_outside_probe_gbs    = 0.0;
    int    mtp_experts_resident     = 0;
    int    mtp_experts_total        = 0;
};

// Three-Tier Native MXFP4 MoE Expert Pool for NemoChonk (Mistral-5):
//   - Native QAT MXFP4 (U8 E2M1 packed nibbles + U8 UE8M0 per-32 block scales, ZERO double quantization).
//   - Tier 0 (VRAM):     Dynamic per-layer frequency-filtered LRU+LFU hot-expert cache in GPU VRAM.
//   - Tier 1 (Host RAM): Zero-copy mmap + MADV_WILLNEED over SafetensorsLoader shards + optional
//                        pinned host pool / ROCm read-only registration up to moe_ram_gib.
//   - Tier 2 (NVMe mmap):Direct fallback into mmap'd SafetensorsLoader shards.
//   - Persistent AVX-512 worker pool (default clamp(hw/2, 4, 16) threads) with async
//     background dispatch for M=1 Tier-1 RAM misses overlapped with GPU Mixer + SharedExpert + VRAM hits.
struct Exl3MoeExpertDev {
    const uint16_t* w1_trellis = nullptr;
    const half*     w1_suh = nullptr;
    const half*     w1_svh = nullptr;
    const uint16_t* w2_trellis = nullptr;
    const half*     w2_suh = nullptr;
    const half*     w2_svh = nullptr;
    int32_t         w1_bits = 4;
    int32_t         w2_bits = 4;
};

static constexpr int EXL3_GRP_MAX_PAIRS = 272; // covers M <= 17, K <= 16
static constexpr int EXL3_GRP_MAX_M     = 8;   // keep grouped tile size at 8 to preserve occupancy
static constexpr size_t EXL3_GRP_PLAN_BYTES = 16384ULL; // 256-aligned prefix carved from workspace

struct Exl3GroupPlanDev {
    int32_t num_uniq;
    int32_t num_uniq1;
    int32_t num_uniq_m;
    int32_t pad0;
    int32_t uniq_e[EXL3_GRP_MAX_PAIRS];
    int32_t uniq_cnt[EXL3_GRP_MAX_PAIRS];
    int32_t uniq_pairs[EXL3_GRP_MAX_PAIRS][EXL3_GRP_MAX_M];
    // Two-bucket split arrays (fits inside 16384 B: 10896 + 1088 + 1088 + 544 + 1088 = 14704 B)
    int32_t uniq1_e[EXL3_GRP_MAX_PAIRS];
    int32_t uniq1_pair[EXL3_GRP_MAX_PAIRS];
    int32_t uniq_m_idx[EXL3_GRP_MAX_PAIRS / 2];
    int32_t uniq_sorted_idx[EXL3_GRP_MAX_PAIRS];
};
static_assert(sizeof(Exl3GroupPlanDev) <= EXL3_GRP_PLAN_BYTES,
              "Exl3GroupPlanDev must fit inside EXL3_GRP_PLAN_BYTES");
static_assert((offsetof(Exl3GroupPlanDev, uniq_e) & 15u) == 0u,
              "Exl3GroupPlanDev::uniq_e must be 16-byte aligned");
static_assert((offsetof(Exl3GroupPlanDev, uniq_cnt) & 15u) == 0u,
              "Exl3GroupPlanDev::uniq_cnt must be 16-byte aligned");
static_assert((offsetof(Exl3GroupPlanDev, uniq_pairs) & 15u) == 0u,
              "Exl3GroupPlanDev::uniq_pairs must be 16-byte aligned");

class NemoChonkMoePool {
public:
    NemoChonkMoePool() = default;
    ~NemoChonkMoePool();

    NemoChonkMoePool(const NemoChonkMoePool&) = delete;
    NemoChonkMoePool& operator=(const NemoChonkMoePool&) = delete;

    // Initialize 3-tier MXFP4 pool from opened SafetensorsLoader.
    // vram_base / vram_bytes: GPU memory slice dedicated to Tier-0 dynamic expert cache.
    // ram_budget_bytes: host RAM budget for Tier-1 prefetch/pinning (0 = auto-detect safe limit).
    // cpu_threads: worker count for AVX-512 CPU miss pool (0 = default clamp(hw/2, 4, 16)).
    // include_mtp: if true and mtp_layers.0.experts.* exist, registers MTP as layer cfg.num_moe_layers.
    void init(
        const SafetensorsLoader& st,
        const NemoChonkConfig& cfg,
        void* vram_base,
        size_t vram_bytes,
        size_t ram_budget_bytes,
        int cpu_threads = 0,
        bool include_mtp = false,
        int max_m_route = 4096,
        const std::string& hot_file = {},
        void* ext_exl3_ws = nullptr,
        size_t ext_exl3_ws_bytes = 0,
        const std::vector<std::vector<float>>* router_biases_host = nullptr,
        const std::vector<std::vector<int32_t>>* hotperm_perm = nullptr);

    void release();

    // Expert cache persistence (--hot-file): load/preload top hot experts or save current stats.
    int  load_hot_file(const std::string& path);
    bool save_hot_file(const std::string& path = {}) const;
    bool w2_sparse_enabled() const noexcept { return w2_col_major_; }
    float hot_half_life() const noexcept { return hot_half_life_; }

    // M=1 Graph-Capturable 4-Phase Split API:
    //   1. resolve_m1_slots_gpu()  — GPU partitions top-K into VRAM hits vs misses into d_m1_desc_[0] & d_route_res_
    //   2. begin_route_m1_async()  — async D2H of d_route_res_ (+ latent input if CPU miss active) on copy_stream_
    //   3. launch_m1_hits_gpu()    — GPU runs ALL VRAM-hit experts immediately (0 CPU wait, graph-capturable)
    //   4. finish_m1_layer()       — CPU updates LRU+LFU, runs Tier-1 misses on AVX-512 pool or promotes via DMA
    void resolve_m1_slots_gpu(
        int layer_idx,
        const int32_t* d_topk_ids,
        const float* d_topk_weights,
        cudaStream_t compute_stream);

    void begin_route_m1_async(
        int layer_idx,
        const float* d_x_f32,
        cudaStream_t compute_stream);

    void launch_m1_hits_gpu(
        int layer_idx,
        const float* d_x_f32,
        float* d_y_out_f32,
        cudaStream_t compute_stream);

    void finish_m1_layer(
        int layer_idx,
        const float* d_x_f32,
        float* d_y_out_f32,
        cudaStream_t compute_stream);

    // 100% single-stream, zero-event, graph-capturable M=1 full-VRAM EXL3 fastpath (used by MTP graphs).
    void launch_m1_exl3_full_vram_direct(
        int layer_idx,
        const int32_t* d_topk_ids,
        const float* d_topk_weights,
        const float* d_x_f32,
        float* d_y_out_f32,
        cudaStream_t compute_stream,
        const int32_t* d_early_stop = nullptr,
        int top_k_override = 0,
        bool mtp_w89_turbo = false,
        int nt_override = -1);
    void record_m1_exl3_full_vram_stats() noexcept;

    // Split API + convenience wrapper for M > 1 (prefill & M=2..8 speculative verification):
    // When launch_now=true (requires NEFON_MOE_VERIFY_OVERLAP=1 and alloc_verify_overlap_workspace()),
    // forks moe_stream off compute_stream via ev_router_done (or pool-owned event), launches
    // Group/Prerotate -> W1 -> W2 strictly in the dedicated zero-alias verify-overlap workspace,
    // and records ev_moe_done so compute_stream can overlap Mixer + Shared Expert concurrently.
    void begin_route_async(
        int layer_idx,
        const int32_t* d_topk_ids,
        const float* d_topk_weights,
        int M,
        cudaStream_t compute_stream,
        const float* d_x_f32 = nullptr,
        bool is_spec_verify = false,
        bool launch_now = false,
        cudaStream_t moe_stream = nullptr,
        float* d_y_out_f32 = nullptr,
        cudaEvent_t ev_router_done = nullptr,
        cudaEvent_t ev_moe_done = nullptr);

    // Wave-81 opt-in fused Router Top-K + Exl3GroupPlanDev (+ optional WHT-128 PreRot).
    // Requires a dedicated zero-alias workspace (either verify_overlap_ws_ when launch_now=true,
    // or d_small_ws_ under NEFON_GRAPH_LEVEL_ORDER=1) so writing d_plan before run_mixer()
    // can never alias prefill/mixer scratch (d_exl3_ws_ / d_scratch_bf16_).
    bool can_fuse_router_and_plan(
        int layer_idx,
        int M,
        int num_experts,
        const float* d_x_f32,
        const float* d_router_logits,
        int32_t* d_topk_ids,
        float* d_topk_weights,
        bool launch_now,
        cudaStream_t moe_stream,
        const float* d_y_out_f32 = nullptr) const noexcept;

    bool begin_route_and_plan_async(
        int layer_idx,
        const float* d_router_logits,
        const float* d_router_biases,
        bool bias_on_logits,
        float routed_scale,
        int num_experts,
        int32_t* d_topk_ids,
        float* d_topk_weights,
        int M,
        cudaStream_t compute_stream,
        const float* d_x_f32,
        bool fuse_prerot,
        bool is_spec_verify = false,
        bool launch_now = false,
        cudaStream_t moe_stream = nullptr,
        float* d_y_out_f32 = nullptr,
        cudaEvent_t ev_router_done = nullptr,
        cudaEvent_t ev_moe_done = nullptr,
        const int32_t* d_early_stop = nullptr,
        uint32_t root_row_mask = 1u);

    // Wave-87 Track 1 (WSS-MoE): non-owning device table pointers (allocated outside StaticGpuArena).
    // Passing nullptr / false restores 100% legacy dispatch with zero overhead.
    void set_wss_moe_config(
        const half* d_phi_fp16,
        const half* d_nu_fp16,
        int num_layers,
        int num_experts,
        bool singleton_prune,
        float singleton_eps,
        int k_min,
        int latent_dim,
        float z_sigma) noexcept
    {
        d_wss_moe_phi_fp16_ = d_phi_fp16;
        d_wss_moe_nu_fp16_ = d_nu_fp16;
        wss_moe_num_layers_ = num_layers;
        wss_moe_num_experts_ = num_experts;
        wss_moe_singleton_prune_ = singleton_prune;
        wss_moe_singleton_eps_ = singleton_eps;
        wss_moe_k_min_ = k_min;
        wss_moe_latent_dim_ = latent_dim;
        wss_moe_z_sigma_ = z_sigma;
    }

    // Zero-alias concurrent verify-only MoE workspace (disjoint from d_exl3_ws_ / d_shared_big_ / d_scratch_bf16_).
    // All sub-regions are 256-byte aligned and packed inside one out-of-arena device allocation.
    static constexpr size_t kVerifyOverlapPlanBytes = 16384ULL;
    static constexpr int    kVerifyOverlapDoneStride = 32;
    static constexpr int    kVerifyOverlapMaxPairs = 272;
    static constexpr int    kVerifyOverlapMaxSplitK = 16;
    static constexpr int    kVerifyOverlapMaxLatentDim = 16384; // L * sizeof(half) <= 32 KiB s_x LDS
    static constexpr int    kVerifyOverlapMaxFfDim = 65536;
    static constexpr size_t kVerifyOverlapMinPartialsBytes = 4352ULL; // ensures ws_bytes > plan + 4096

    struct VerifyOverlapLayout {
        int max_m = 0;
        int max_topk = 0;
        int latent_dim = 0;
        int ff_dim = 0;
        int max_split_k = 0;
        int max_pairs = 0;
        int done_cap = 0;

        size_t off_plan = 0;
        size_t bytes_plan = 0;
        size_t off_partials = 0;
        size_t bytes_partials = 0;
        size_t off_a1_rot = 0;
        size_t bytes_a1_rot = 0;
        size_t off_done = 0;
        size_t bytes_done = 0;
        size_t off_routed_out = 0;
        size_t bytes_routed_out = 0;
        size_t total_bytes = 0;

        constexpr bool valid() const noexcept {
            return total_bytes > 0 && max_m > 0 && max_topk > 0 &&
                   latent_dim > 0 && ff_dim > 0 && max_split_k > 0 &&
                   max_pairs > 0 && done_cap > 0;
        }
        constexpr size_t ws_bytes() const noexcept { return bytes_plan + bytes_partials; }
        constexpr size_t partials_cap_floats() const noexcept { return bytes_partials / sizeof(float); }
    };

    struct VerifyOverlapWorkspace {
        void* base = nullptr;
        VerifyOverlapLayout layout{};
        void* d_plan_and_partials = nullptr; // [plan (16 KiB) | partials/x_rot_verify]
        half* d_a1_rot = nullptr;            // [max_pairs, ff_dim]
        uint32_t* d_w2_done = nullptr;       // [done_cap * 32], zero-initialized & self-resetting
        uint32_t* d_w2_dyn_next_uk = nullptr; // [done_cap * 32], W92-T2 self-resetting {next_uk, exit_cnt}
        float* d_routed_out = nullptr;       // [max_m, latent_dim], disjoint from scratch spans
        size_t ws_bytes = 0;                 // bytes_plan + bytes_partials

        bool ready() const noexcept {
            return base != nullptr && d_plan_and_partials != nullptr &&
                   d_a1_rot != nullptr && d_w2_done != nullptr &&
                   d_routed_out != nullptr && layout.valid() &&
                   ws_bytes == layout.ws_bytes();
        }
        bool scratch_overlaps_range(uintptr_t addr, size_t bytes) const noexcept {
            if (!base || bytes == 0 || !layout.valid()) return false;
            const uintptr_t s0 = reinterpret_cast<uintptr_t>(base);
            const size_t scratch_end = layout.off_routed_out;
            return ranges_overlap(s0, scratch_end, addr, bytes);
        }
        bool overlaps_range(uintptr_t addr, size_t bytes) const noexcept {
            if (!base || bytes == 0 || layout.total_bytes == 0) return false;
            const uintptr_t s0 = reinterpret_cast<uintptr_t>(base);
            return ranges_overlap(s0, layout.total_bytes, addr, bytes);
        }
    };

    static constexpr bool ranges_overlap(uintptr_t a, size_t a_bytes, uintptr_t b, size_t b_bytes) noexcept {
        if (a_bytes == 0 || b_bytes == 0) return false;
        const uintptr_t a_end = (a <= UINTPTR_MAX - a_bytes) ? (a + a_bytes) : UINTPTR_MAX;
        const uintptr_t b_end = (b <= UINTPTR_MAX - b_bytes) ? (b + b_bytes) : UINTPTR_MAX;
        return (a < b_end) && (b < a_end);
    }

    static VerifyOverlapLayout compute_verify_overlap_layout(
        int max_m,
        int max_topk,
        int latent_dim,
        int split_k,
        int ff_dim) noexcept;

    bool moe_verify_overlap_enabled() const noexcept { return moe_verify_overlap_enabled_; }
    void set_moe_verify_overlap_enabled(bool enabled) noexcept { moe_verify_overlap_enabled_ = enabled; }

    // Allocates an out-of-arena verify-only MoE workspace (zero shift to arena_.used() / .mslot offsets).
    // Call once at init (never during HIP/CUDA stream capture). Optionally verifies zero overlap with
    // an external alias-guard span such as (d_shared_big_, shared_big_bytes + scratch_bf16_bytes).
    bool alloc_verify_overlap_workspace(
        int max_m,
        int max_topk,
        int L,
        int split_k,
        int ff_dim = 0,
        const void* alias_guard_base = nullptr,
        size_t alias_guard_bytes = 0);
    void free_verify_overlap_workspace() noexcept;
    bool has_verify_overlap_workspace() const noexcept { return verify_overlap_ws_.ready(); }
    const VerifyOverlapWorkspace& verify_overlap_workspace() const noexcept { return verify_overlap_ws_; }
    float* verify_overlap_routed_out() const noexcept { return verify_overlap_ws_.d_routed_out; }
    cudaEvent_t verify_router_done_event() const noexcept { return ev_verify_router_done_; }
    cudaEvent_t verify_moe_done_event() const noexcept { return ev_verify_moe_done_; }
    bool verify_overlap_in_flight() const noexcept { return verify_overlap_in_flight_; }

    bool can_launch_routed_moe_on_stream(
        int layer_idx,
        int M,
        const float* d_x_f32,
        const int32_t* d_topk_ids,
        const float* d_topk_weights,
        cudaStream_t moe_stream,
        const float* d_y_out_f32 = nullptr) const noexcept;

    // Graph-capturable fork onto moe_stream (NO host syncs, NO cudaMalloc/cudaFree, NO shared_big alias):
    //   1) cudaEventRecord(ev_rd, main_stream)
    //   2) cudaStreamWaitEvent(moe_stream, ev_rd, 0)
    //   3) launch Group/Prerotate -> W1 -> W2 on moe_stream using ONLY verify_overlap_ws_ + d_y_out
    //   4) cudaEventRecord(ev_md, moe_stream)
    // Caller runs Mixer + Shared Expert on main_stream, then calls join_routed_moe_on_stream(main_stream).
    // Passing d_y_out_f32 == nullptr writes into verify_overlap_ws_.d_routed_out.
    bool launch_routed_moe_on_stream(
        int layer_idx,
        const float* d_x_f32,
        float* d_y_out_f32,
        const int32_t* d_topk_ids,
        const float* d_topk_weights,
        int M,
        bool add_to_y,
        cudaStream_t main_stream,
        cudaStream_t moe_stream,
        cudaEvent_t ev_router_done = nullptr,
        cudaEvent_t ev_moe_done = nullptr,
        const int32_t* d_early_stop = nullptr,
        bool plan_already_built = false,
        bool prerot_already_built = false);

    // Graph-capturable join back onto main_stream via cudaStreamWaitEvent(main_stream, ev_moe_done, 0).
    void join_routed_moe_on_stream(
        cudaStream_t main_stream,
        cudaEvent_t ev_moe_done = nullptr);

    void finish_layer(
        int layer_idx,
        const float* d_x_f32,
        float* d_y_out_f32,
        int M,
        bool add_to_y,
        __nv_bfloat16* d_scratch_bf16,
        float* d_scratch_f32,
        cublasHandle_t cublas,
        cudaStream_t compute_stream,
        bool is_spec_verify = false);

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
        cudaStream_t compute_stream,
        bool is_spec_verify = false);

    // Opt-in VRAM-aware sparse tail skipping & S2-MoE VRAM redirect (default 0.0f = 100% lossless):
    void set_tail_skip_thresh(float thresh) { tail_skip_thresh_ = (thresh > 0.0f) ? thresh : 0.0f; }
    float tail_skip_thresh() const { return tail_skip_thresh_; }
    void set_s2_redirect_thresh(float thresh) { s2_redirect_thresh_ = (thresh > 0.0f) ? thresh : 0.0f; }
    float s2_redirect_thresh() const { return s2_redirect_thresh_; }
    void set_super_expert_mask(int layer_idx, const uint32_t* host_mask_16_u32);

    // CG-ASS (Confidence-Gated Asymmetric Speculation) marginal-utility rule:
    //   delta_u = alpha_hat + infgram_bonus * (infgram_suffix_len > 0 ? 1 : 0) - tau_moe > 0.
    // Zero-cost host/device inline helper for per-slot / per-branch admission before graphed verify.
    static constexpr bool cg_ass_marginal_utility_allow(
        float alpha_hat,
        float tau_moe,
        uint32_t infgram_suffix_len = 0,
        float infgram_bonus = 0.0f) noexcept
    {
        const float eff_alpha = alpha_hat + ((infgram_suffix_len > 0u) ? infgram_bonus : 0.0f);
        return (eff_alpha - tau_moe) > 0.0f;
    }

    // Graph-safe, zero-allocation CG-ASS dead-lane sentinel & optional MoE-Spec expert-union cap.
    //   - Inactive speculative draft lanes (depth >= 1) get topk_ids[m, k] = -1 and
    //     topk_weights[m, k] = 0.0f for all k in [0, K), with NO renormalization on dead rows
    //     and ZERO extra expert weight bytes loaded in fixed-shape M = B*(K+1) HIP Graphs.
    //   - Root / depth == 0 rows are ALWAYS kept active and 0-ULP bit-exact.
    //   - Depth resolution for row m in [0, M):
    //       1) d_row_depth != nullptr  -> depth = d_row_depth[m], is_root = (depth == 0)
    //       2) rows_per_slot > 0       -> depth = m % rows_per_slot, is_root = (depth == 0)
    //       3) otherwise               -> depth unknown (dead-lane mask obeys d_token_active[m];
    //                                     MoE-Spec refuses to prune any row whose depth is unknown)
    //   - Non-root row m is active iff:
    //       (d_slot_spec_active == nullptr || rows_per_slot <= 0 ||
    //        d_slot_spec_active[m / rows_per_slot] != 0) &&
    //       (d_token_active == nullptr || d_token_active[m] != 0).
    //   - max_union_experts:
    //       * < 0  : disabled (Mode A, 100% lossless exact routing on all active rows).
    //       * == 0 : strict zero-extra-expert Mode B (active draft lanes keep only U_root experts).
    //       * > 0  : MoE-Spec union cap (all U_root experts preserved + up to max(0, cap - |U_root|)
    //                highest-aggregate-weight draft experts; dropped experts inside a live draft row
    //                are set to (-1, 0.0f) and surviving weights are renormalized to orig_sum).
    //   - d_out_active_rows: optional [1] device output counting active rows (may be nullptr).
    static void apply_cg_ass_dead_lane_mask(
        int32_t* d_topk_ids,
        float* d_topk_weights,
        int M,
        int K,
        int E,
        cudaStream_t stream,
        const uint8_t* d_slot_spec_active = nullptr,
        int rows_per_slot = 0,
        const uint8_t* d_token_active = nullptr,
        const int32_t* d_row_depth = nullptr,
        int max_union_experts = -1,
        int32_t* d_out_active_rows = nullptr);
    bool pure_lru_enabled() const { return use_pure_lru_; }
    bool belady_evict_enabled() const { return belady_evict_enabled_; }
    bool cpu_verify_miss_enabled() const { return cpu_verify_miss_enabled_; }
    bool moe_stats_enabled() const { return moe_stats_enabled_; }
    bool is_exl3_mode() const noexcept { return exl3_mode_; }
    // Native-Linux pack / H: grouping tables and W2 partials of passes with up to 8 rows go here instead of the start of the
    // prefill workspace, which the mixer branch uses as well. nullptr switches it off.
    void set_small_pass_workspace(void* p, size_t bytes) noexcept { d_small_ws_ = p; small_ws_bytes_ = p ? bytes : 0; }
    bool enable_exl3_resident_only() noexcept;
    bool is_exl3_resident_only() const noexcept { return exl3_mode_ && exl3_resident_only_; }
    bool is_trunk_full_vram_exl3() const noexcept { return exl3_mode_ && trunk_full_vram_exl3_; }
    bool is_full_vram_exl3() const noexcept { return exl3_mode_ && (full_vram_exl3_ || exl3_resident_only_); }
    // True whenever all trunk MoE layers are 100% GPU-direct (full VRAM, trunk-full VRAM, or
    // resident-only), even if MTP drafter layer(s) hold fewer than moe_top_k experts in VRAM.
    bool is_trunk_gpu_direct() const noexcept {
        return exl3_mode_ && (full_vram_exl3_ || trunk_full_vram_exl3_ || exl3_resident_only_);
    }
    bool is_strict_full_vram_exl3() const noexcept {
        return exl3_mode_ && full_vram_exl3_ &&
               stats_.total_experts > 0 &&
               stats_.vram_slots == stats_.total_experts &&
               stats_.ram_experts == 0;
    }
    // .mslot save/restore needs every trunk expert in VRAM; only MTP drafter experts may be cold.
    bool is_mslot_eligible_exl3() const noexcept {
        return exl3_mode_ && (full_vram_exl3_ || trunk_full_vram_exl3_);
    }
    // Wave-127B: Zero-TTM-Cliff 512/512 outside-arena MTP cold-expert promotion.
    // Call ONLY after arena_.freeze(), .mslot export, and all other outside-arena allocations.
    // Populates full 64-bit device pointers in Exl3MoeExpertDev (never 32-bit arena offsets)
    // and rolls back immediately if the post-alloc free floor or D2D bandwidth probe fails.
    w127b::MtpOutsideArenaResult promote_cold_mtp_outside_arena(
        const SafetensorsLoader* st,
        const w127b::MtpOutsideArenaConfig& cfg,
        const void* arena_base = nullptr,
        size_t arena_bytes = 0) noexcept;
    bool   mtp_outside_arena_active() const noexcept { return d_mtp_outside_slab_ != nullptr; }
    size_t mtp_outside_arena_bytes() const noexcept { return mtp_outside_slab_bytes_; }
    double mtp_outside_probe_gbs() const noexcept { return mtp_outside_probe_gbs_; }
    int    mtp_experts_resident() const noexcept;
    int    mtp_experts_total() const noexcept;
    bool export_exl3_mslot_meta(
        const void* arena_base,
        uint64_t arena_capacity,
        const void* moe_vram_base,
        size_t moe_vram_bytes,
        const void* ext_exl3_ws,
        mslot::MslotMoeMeta& out) const;
    bool init_exl3_from_mslot(
        const NemoChonkConfig& cfg,
        void* arena_base,
        uint64_t arena_capacity,
        void* moe_vram_base,
        size_t moe_vram_bytes,
        int cpu_threads,
        int max_m_route,
        const std::string& hot_file,
        void* ext_exl3_ws,
        size_t ext_exl3_ws_bytes,
        const mslot::MslotMoeMeta& meta,
        std::string* err_out = nullptr);
    bool exl3_prefill_grouped() const noexcept { return exl3_prefill_grouped_; }
    void set_exl3_prefill_grouped(bool enabled) noexcept { exl3_prefill_grouped_ = enabled; }
    bool exl3_prefill_wmma() const noexcept { return exl3_prefill_wmma_mode_ != 0; }
    void set_exl3_prefill_wmma(bool enabled) noexcept { exl3_prefill_wmma_mode_ = enabled ? 2 : 0; }
    bool exl3_prefill_fused_w1w2() const noexcept { return exl3_prefill_fused_w1w2_; }
    void set_exl3_prefill_fused_w1w2(bool enabled) noexcept { exl3_prefill_fused_w1w2_ = enabled; }
    bool exl3_prefill_atomic_y() const noexcept { return exl3_prefill_atomic_y_; }
    void set_exl3_prefill_atomic_y(bool enabled) noexcept { exl3_prefill_atomic_y_ = enabled; }
    bool exl3_prefill_nt() const noexcept { return exl3_prefill_nt_; }
    void set_exl3_prefill_nt(bool enabled) noexcept { exl3_prefill_nt_ = enabled; }
    // EXL3 workspace (ext_exl3_ws_bytes) that lets the WMMA prefill run M tokens in one pass at the
    // configured group size. With less, the dispatcher shrinks groups or splits M into sub-batches.
    // Pass the largest E and FF over all MoE layers. Does not cover the fused W1->W2 path.
    static size_t exl3_prefill_1pass_ws_bytes(int M, int K, int E, int L, int FF) noexcept;
    // W29-10 opt-in MALL-pinned tiled-group cap (NEFON_EXL3_MOE_MALL_CAP=1 -> 4096 pairs / <=32 MiB a1_rot).
    static bool exl3_moe_mall_cap_enabled() noexcept;
    static int  exl3_prefill_max_grp_pairs(int ff_dim = 4096) noexcept;
    bool exl3_moe_twobucket() const noexcept { return exl3_moe_twobucket_; }
    void set_exl3_moe_twobucket(bool enabled) noexcept { exl3_moe_twobucket_ = enabled; }
    bool exl3_moe_2b_vara() const noexcept { return exl3_moe_2b_vara_; }
    void set_exl3_moe_2b_vara(bool enabled) noexcept { exl3_moe_2b_vara_ = enabled; }
    bool exl3_moe_w2_red_10w() const noexcept { return exl3_moe_w2_red_10w_; }
    void set_exl3_moe_w2_red_10w(bool enabled) noexcept { exl3_moe_w2_red_10w_ = enabled; }
    size_t exl3_reclaimed_scratch_bytes() const noexcept { return exl3_reclaimed_scratch_bytes_; }
    bool layer_populated_for_topk(int layer_idx, int top_k) const noexcept;

    // P2-A / W3A-2 OP-Diag EXL3 FP32-Base-Shadow Hot-Swap (opt-in via NEFON_OPDIAG_SHADOW / MEGASLOT_*; default 0).
    // Writes recomposed FP16 scales into existing resident w1_suh / w2_svh (and w1_svh / w2_suh for 4-scale)
    // device buffers: 0.00 ms/step decode overhead, 0.00 MiB extra VRAM, 0 HIP graph recaptures.
    void set_opdiag_shadow_enabled(bool on);
    bool opdiag_shadow_ready() const noexcept;
    size_t opdiag_shadow_host_bytes() const noexcept;
    bool apply_opdiag_deltas(const OpDiagActiveSet& active, cudaStream_t stream);
    bool reset_opdiag_to_base(cudaStream_t stream);
    bool apply_opdiag_slot_from_file(
        int slot_idx,
        const std::string& path,
        float scale,
        cudaStream_t stream,
        std::string* err = nullptr);
    bool clear_opdiag_slot(int slot_idx, cudaStream_t stream);
    OpDiagPoolStatus opdiag_status() const;

    // Synthetic 100%-VRAM (or partial when max_resident_per_layer >= 0) EXL3-v5 initializer for GPU tests.
    void init_exl3_synthetic(
        const NemoChonkConfig& cfg,
        void* vram_base,
        size_t vram_bytes,
        const std::vector<int>& w1_bits_per_expert,
        const std::vector<int>& w2_bits_per_expert,
        int num_layers = 1,
        int max_resident_per_layer = -1);

    // Heterogeneous per-layer synthetic EXL3-v5 initializer (layer-adaptive REAM, per-layer FF_l & partial-VRAM testing).
    void init_exl3_synthetic_heterogeneous(
        const NemoChonkConfig& cfg,
        void* vram_base,
        size_t vram_bytes,
        const std::vector<std::vector<int>>& w1_bits_per_layer,
        const std::vector<std::vector<int>>& w2_bits_per_layer,
        int max_resident_per_layer = -1,
        const std::vector<int>& ff_dim_per_layer = {});

    // Device-side Tier-0 VRAM residency table [num_experts] (>= 0 resident, < 0 cold) for PSR reranking.
    const int32_t* device_expert_to_slot(int layer_idx) const noexcept;
    uint64_t* device_psr_reranks_counter() noexcept { return d_psr_reranks_; }

    // Per-token cache telemetry (prints 1-line summary every 256 tokens when NEFON_NEMOCHONK_MOE_STATS=1).
    void record_tokens_processed(uint64_t n_tokens);
    static std::string format_stats_summary(const MoeCacheStats& s, const char* tag = "periodic");

    // Pure-CPU eviction helpers (also used by CPU unit tests; zero GPU calls):
    static bool is_super_expert(const uint32_t* super_mask, int expert_id) noexcept;
    static int count_safe_evictable_slots(
        int num_vram_slots,
        const int32_t* slot_to_expert,
        const uint64_t* slot_last_use,
        const uint32_t* super_mask,
        const uint8_t* active_mask,
        uint64_t in_flight_since_clock) noexcept;
    static int select_lfu_lru_victim(
        int num_vram_slots,
        const int32_t* slot_to_expert,
        const uint64_t* slot_last_use,
        const uint32_t* slot_freq,
        const uint32_t* super_mask,
        const uint8_t* active_mask,
        uint32_t prot_thr,
        uint64_t in_flight_since_clock,
        bool strict_in_flight_safe,
        const uint32_t* next_use_dist = nullptr,
        const float* expert_hot_fast = nullptr) noexcept;
    static int select_belady_victim(
        int num_vram_slots,
        const int32_t* slot_to_expert,
        const uint64_t* slot_last_use,
        const uint32_t* slot_freq,
        const uint32_t* super_mask,
        const uint8_t* active_mask,
        const uint32_t* next_use_dist,
        uint32_t prot_thr = 4u,
        uint64_t in_flight_since_clock = 0,
        bool strict_in_flight_safe = false) noexcept;
    static void compute_belady_next_use_dist(
        int num_vram_slots,
        const int32_t* slot_to_expert,
        const int32_t* expert_to_slot,
        const uint8_t* active_mask,
        const int32_t* lookahead_ids,
        int num_steps,
        int ids_per_step,
        int num_experts,
        uint32_t* out_next_use_dist) noexcept;

    int num_layers() const { return static_cast<int>(layers_.size()); }
    int layer_num_experts(int layer_idx) const noexcept {
        if (layer_idx < 0 || layer_idx >= static_cast<int>(layers_.size())) return 0;
        return layers_[static_cast<size_t>(layer_idx)].num_experts;
    }
    int layer_ff_dim(int layer_idx) const noexcept {
        if (layer_idx < 0 || layer_idx >= static_cast<int>(layers_.size())) return 0;
        return layers_[static_cast<size_t>(layer_idx)].ff_dim;
    }
    int max_num_experts() const noexcept { return max_num_experts_; }
    int max_ff_dim() const noexcept { return max_ff_dim_; }
    MoeCacheStats stats() const;
    // Updates the mutex-guarded CPU snapshot of stats() (incl. device PSR reranks D2H copy).
    // Call ONLY at safe idle / turn-end boundaries; never from HTTP GET or SSE threads.
    void refresh_cached_stats() noexcept;
    // Returns the last refreshed CPU snapshot with zero CUDA/HIP calls.
    MoeCacheStats cached_stats() const noexcept;
    void reset_counters();

private:
    struct Exl3ExpertDesc {
        const void* w1_trellis_raw = nullptr;
        const void* w1_suh_raw = nullptr;
        const void* w1_svh_raw = nullptr;
        std::string w1_suh_dtype;
        std::string w1_svh_dtype;
        int w1_bits = 4;
        size_t w1_trellis_bytes = 0;

        const void* w2_trellis_raw = nullptr;
        const void* w2_suh_raw = nullptr;
        const void* w2_svh_raw = nullptr;
        std::string w2_suh_dtype;
        std::string w2_svh_dtype;
        int w2_bits = 4;
        size_t w2_trellis_bytes = 0;

        size_t vram_bytes = 0;
        bool in_vram = false;
        hf::Exl3Linear w1_gpu{};
        hf::Exl3Linear w2_gpu{};
    };

    struct LayerDesc {
        int layer_idx = 0;
        int checkpoint_layer_idx = -1; // sublayer idx from checkpoint (e.g. 5,7,9,...,66) for exl3_gains.<L>
        int num_experts = 0; // per-layer routed expert count E_l (layer-adaptive REAM)
        int ff_dim = 0;      // per-layer routed expert hidden dim FF_l (dead-neuron narrowing)
        size_t w1_q_bytes = 0;
        size_t w1_s_bytes = 0;
        size_t w2_q_bytes = 0;
        size_t w2_s_bytes = 0;
        size_t off_w1_q   = 0;
        size_t off_w1_s   = 0;
        size_t off_w2_q   = 0;
        size_t off_w2_s   = 0;
        size_t packed_bytes = 0;

        // Per-expert Tier 2 / Tier 1 pointers into mmap'd SafetensorsLoader shards
        std::vector<const uint8_t*> mmap_w1_q; // [E]
        std::vector<const uint8_t*> mmap_w1_s; // [E]
        std::vector<const uint8_t*> mmap_w2_q; // [E]
        std::vector<const uint8_t*> mmap_w2_s; // [E]

        // Optional Tier 1 pinned host copy (when host pool is enabled and fits budget)
        std::vector<uint8_t*> host_packed;     // [E] or empty

        // Tier 1 residency + promotion frequency tracking
        std::vector<uint8_t> expert_in_ram;    // [E] -> 1 once touched/prefetched
        std::vector<uint16_t> ram_miss_hits;   // [E] -> frequency filter before Tier-0 promotion
        std::vector<float> hot_long;           // [E] -> long-term decayed usage for --hot-file
        std::vector<float> hot_fast;           // [E] -> half-life-48 burst usage (in units of hot_fast_inc_)
        bool is_pinned = false;                // true if shard ranges are registered for fast DMA

        // Tier 0 (VRAM frequency-protected LRU+LFU cache for this layer)
        uint8_t* vram_base = nullptr;
        int num_vram_slots = 0;
        std::vector<int32_t> expert_to_slot;   // [E] -> slot or -1
        std::vector<int32_t> slot_to_expert;   // [num_vram_slots] -> expert_id or -1
        std::vector<uint64_t> slot_last_use;   // [num_vram_slots]
        std::vector<uint32_t> slot_freq;       // [num_vram_slots] LFU-protected hit count
        uint64_t evict_count = 0;
        uint32_t super_mask[16] = {};          // 512-bit super-expert protection mask
        nefon::pure_lru::PureLRU* pure_lru = nullptr;

        // EXL3-v5 mixed-BPW per-expert descriptors (used when exl3_mode_ == true)
        std::vector<Exl3ExpertDesc> exl3_experts; // [E]
        uint64_t exl3_w1_bits_mask = 0;           // bitmask of (1ULL << w1_bits) present in layer
        uint64_t exl3_w2_bits_mask = 0;           // bitmask of (1ULL << w2_bits) present in layer
    };

    struct SlotUpdate {
        int32_t old_e;
        int32_t new_e;
        int32_t slot;
    };

    struct MoeM1RouteRes {
        int32_t hit_k;
        int32_t miss_k;
        int32_t hit_slots[16];
        int32_t hit_ids[16];
        int32_t miss_ids[16];
        float   miss_w[16];
        int32_t s2_redirects;
        int32_t tail_skips;
    };

    struct ExpPtrs {
        const uint8_t* w1_q = nullptr;
        const uint8_t* w1_s = nullptr;
        const uint8_t* w2_q = nullptr;
        const uint8_t* w2_s = nullptr;
    };

    void promote_wave_async(
        LayerDesc& ld, const int* miss_ids, const int* miss_cnts, int count,
        const uint8_t* active_mask, int bounce_base, int* out_slots,
        uint64_t* in_flight_since_clock = nullptr,
        cudaStream_t compute_stream = nullptr,
        SlotUpdate* out_updates = nullptr,
        bool strict_no_compute_sync = false,
        const uint32_t* next_use_dist = nullptr);

    void print_stats_summary(const char* tag) const;

    bool stage_wave_async(
        LayerDesc& ld, const int* miss_ids, int count,
        int bounce_base, uint8_t* stage_vram_base, ExpPtrs* out_ptrs);

    void touch_pure_lru_hits(LayerDesc& ld, const int* hit_ids, int hit_k);
    void copy_expert_to_vram_async(
        const LayerDesc& ld, int e, uint8_t* dst_vram,
        const uint8_t* bounce_src, bool layer_pinned);
    void record_expert_touch(LayerDesc& ld, int e, float weight = 1.0f) noexcept;
    bool is_layer_pinned(int layer_idx) const noexcept;
    void join_async_cpu_dispatch();

    void init_exl3(
        const SafetensorsLoader& st,
        const NemoChonkConfig& cfg,
        void* vram_base,
        size_t vram_bytes,
        const std::vector<std::pair<std::string, bool>>& layer_specs,
        void* ext_exl3_ws = nullptr,
        size_t ext_exl3_ws_bytes = 0,
        const std::vector<std::vector<float>>* router_biases_host = nullptr,
        const std::vector<std::vector<int32_t>>* hotperm_perm = nullptr);
    void stage_cold_exl3_expert_async(
        const Exl3ExpertDesc& ex,
        int ff_dim,
        hf::Exl3Linear& out_w1,
        hf::Exl3Linear& out_w2,
        cudaStream_t compute_stream,
        int layer_idx = -1,
        int expert_idx = -1);
    void launch_exl3_gpu_routed(
        int layer_idx,
        const float* d_x_f32,
        float* d_y_out_f32,
        const int32_t* d_topk_ids,
        const float* d_topk_weights,
        int M,
        bool add_to_y,
        cudaStream_t compute_stream,
        const int32_t* d_early_stop = nullptr,
        const VerifyOverlapWorkspace* override_ws = nullptr,
        bool plan_already_built = false,
        bool prerot_already_built = false,
        int top_k_override = 0,
        bool mtp_w89_turbo = false,
        int nt_override = -1);
    void launch_exl3_gpu_routed_prefill(
        int layer_idx,
        const float* d_x_f32,
        float* d_y_out_f32,
        const int32_t* d_topk_ids,
        const float* d_topk_weights,
        int M,
        bool add_to_y,
        cudaStream_t compute_stream);
    bool can_use_exl3_prefill_grouped(int layer_idx, int M) const noexcept;
    bool is_layer_gpu_direct_exl3(int layer_idx) const noexcept {
        if (!exl3_mode_) return false;
        if (full_vram_exl3_ || exl3_resident_only_) return true;
        return trunk_full_vram_exl3_ &&
               cfg_.num_moe_layers > 0 &&
               layer_idx >= 0 &&
               layer_idx < cfg_.num_moe_layers &&
               layer_idx < static_cast<int>(layers_.size());
    }
    void finish_exl3_m1(
        int layer_idx,
        const float* d_x_f32,
        float* d_y_out_f32,
        bool add_to_y,
        cudaStream_t compute_stream);
    void finish_exl3_batch(
        int layer_idx,
        const float* d_x_f32,
        float* d_y_out_f32,
        int M,
        bool add_to_y,
        cudaStream_t compute_stream);
    void capture_opdiag_shadow_from_device(bool include_ff = false);
    void capture_opdiag_ff_shadow_from_device();
    std::unordered_map<uint32_t, uint32_t> build_opdiag_sublayer_map() const;
    bool flush_opdiag_uploads(
        const std::vector<OpDiagShadowState::UploadItem>& uploads,
        const OpDiagShadowState::PendingDirtyUpdate& pending,
        cudaStream_t stream,
        std::string* err = nullptr);
    bool recompute_and_apply_opdiag_slots(
        const std::array<OpDiagDeltaActiveSlot, kMaxOpDiagSlots>& slots,
        float clamp_limit,
        cudaStream_t stream,
        std::string* err = nullptr);
    bool ensure_opdiag_pinned_stage(size_t need_elems) noexcept;

    static constexpr int EXL3_GPU_BATCH_MAX_M = 17;

    NemoChonkConfig cfg_{};
    int max_num_experts_ = 0; // stride for d_exl3_expert_table_, d_expert_to_slot_, h_slot_sync_
    int max_ff_dim_ = 0;      // max per-layer routed expert hidden dim across layers (for scratch sizing)
    bool exl3_mode_ = false;
    bool full_vram_exl3_ = false;
    bool trunk_full_vram_exl3_ = false;
    bool exl3_resident_only_ = false;
    bool exl3_prefill_grouped_ = true;
    int exl3_prefill_wmma_mode_ = 1; // 0=scalar TILE_M=8, 1=auto (WMMA TILE_M=64 when M*K>=4*E), 2=forced WMMA
    bool exl3_prefill_fused_w1w2_ = true;
    bool exl3_prefill_atomic_y_ = false;
    bool exl3_prefill_nt_ = true;
    bool exl3_moe_twobucket_ = true;
    bool exl3_moe_2b_vara_ = true;
    bool exl3_moe_w2_red_10w_ = true;
    bool exl3_moe_w2_fused_sk_ = false;
    bool exl3_moe_w2_a1_lds_ = true;
    bool exl3_moe_w2_xpref_ = false;
    bool exl3_moe_w2_2n_m1_ = true;
    bool exl3_moe_w2_2n_mb_ = true;
    bool moe_verify_overlap_enabled_ = false;
    VerifyOverlapWorkspace verify_overlap_ws_{};
    cudaEvent_t ev_verify_router_done_ = nullptr;
    cudaEvent_t ev_verify_moe_done_ = nullptr;
    bool verify_overlap_in_flight_ = false;
    int verify_overlap_layer_idx_ = -1;
    int verify_overlap_M_ = 0;
    float* verify_overlap_out_ptr_ = nullptr;
    cudaEvent_t verify_overlap_join_event_ = nullptr;
    size_t exl3_reclaimed_scratch_bytes_ = 0;
    int exl3_max_m_slot_ = 0;
    size_t exl3_max_expert_bytes_ = 0;
    size_t exl3_max_pairs_ = 0;
    size_t exl3_ws_bytes_ = 0;
    size_t exl3_experts_rel_start_ = 0;
    size_t exl3_experts_rel_end_ = 0;

    Exl3MoeExpertDev* d_exl3_expert_table_ = nullptr; // [num_layers, E]
    half* d_exl3_x_rot_ = nullptr;                     // [EXL3_GPU_BATCH_MAX_M * K, L]
    half* d_exl3_a1_rot_ = nullptr;                    // [EXL3_GPU_BATCH_MAX_M * K, FF]
    half* d_exl3_x_f16_ = nullptr;
    float* d_exl3_h1_f32_ = nullptr;
    half* d_exl3_a1_f16_ = nullptr;
    float* d_exl3_y_f32_ = nullptr;
    void* d_exl3_ws_ = nullptr;
    void* d_small_ws_ = nullptr;
    size_t small_ws_bytes_ = 0;
    bool exl3_batch_plan_prebuilt_ = false;
    bool exl3_batch_prerot_prebuilt_ = false;
    int exl3_batch_plan_layer_ = -1;
    int exl3_batch_plan_m_ = 0;

    // Wave-87 Track 1 (WSS-MoE): non-owning device config (0 B owned VRAM, 0 overhead when off).
    const half* d_wss_moe_phi_fp16_ = nullptr;
    const half* d_wss_moe_nu_fp16_ = nullptr;
    int wss_moe_num_layers_ = 0;
    int wss_moe_num_experts_ = 0;
    bool wss_moe_singleton_prune_ = false;
    float wss_moe_singleton_eps_ = 0.0f;
    int wss_moe_k_min_ = 4;
    int wss_moe_latent_dim_ = 768;
    float wss_moe_z_sigma_ = 3.5f;
    int32_t* d_exl3_tok_idx_ = nullptr;
    float* d_exl3_tok_w_ = nullptr;
    uint8_t* d_exl3_stage_ = nullptr;
    // Wave-127B: outside-arena cold-MTP expert slab (nullptr / 0 B when disabled).
    uint8_t* d_mtp_outside_slab_ = nullptr;
    size_t   mtp_outside_slab_bytes_ = 0;
    double   mtp_outside_probe_gbs_ = 0.0;

    uint8_t* h_exl3_stage_ = nullptr;
    int32_t* h_exl3_tok_idx_ = nullptr;
    float* h_exl3_tok_w_ = nullptr;
    cudaEvent_t ev_exl3_stage_ = nullptr;
    cudaEvent_t ev_exl3_tok_h2d_ = nullptr;
    bool exl3_stage_busy_ = false;
    bool exl3_tok_h2d_recorded_ = false;
    const int32_t* exl3_m1_topk_ids_ptr_ = nullptr;
    const float* exl3_m1_topk_w_ptr_ = nullptr;
    const int32_t* exl3_batch_topk_ids_ptr_ = nullptr;
    const float* exl3_batch_topk_w_ptr_ = nullptr;
    bool exl3_batch_used_gpu_route_ = false;
    std::vector<int> exl3_counts_;
    std::vector<int> exl3_offsets_;
    std::vector<int> exl3_cursors_;

    // P2-A / W3A-2 OP-Diag immutable base shadow state (0 extra Host RAM & 0 VRAM when disabled).
    bool opdiag_shadow_enabled_ = false;
    OpDiagShadowState opdiag_shadow_;
    uint16_t* h_opdiag_stage_ = nullptr;
    size_t h_opdiag_stage_elems_ = 0;
    cudaEvent_t ev_opdiag_h2d_ = nullptr;
    bool opdiag_h2d_recorded_ = false;
    std::array<std::unique_ptr<OpDiagDelta>, kMaxOpDiagSlots> opdiag_slot_deltas_{};
    std::array<float, kMaxOpDiagSlots> opdiag_slot_scales_{};
    std::array<std::string, kMaxOpDiagSlots> opdiag_slot_paths_{};
    float opdiag_clamp_limit_ = kDefaultOpDiagDeltaClamp;
    uint64_t opdiag_swap_count_ = 0;
    std::vector<LayerDesc> layers_;
    std::unique_ptr<std::atomic<uint8_t>[]> layer_pinned_;
    int layer_pinned_count_ = 0;
    MoeCacheStats stats_{};
    mutable std::mutex cached_stats_mtx_;
    MoeCacheStats cached_stats_{};
    int device_id_ = 0;
    uint64_t step_clock_ = 0;
    uint64_t in_flight_since_clock_ = 1;
    cudaStream_t last_compute_stream_ = nullptr;
    uint64_t desc_batch_idx_ = 0;
    float tail_skip_thresh_ = 0.0f;
    float s2_redirect_thresh_ = 0.0f;
    bool use_pure_lru_ = false;
    bool belady_evict_enabled_ = true;
    bool moe_stats_enabled_ = false;
    uint64_t next_stats_print_tokens_ = 256;
    int max_m_route_ = 4096;
    int max_batch_pairs_ = 2048;

    // GPU-side slot lookup table [num_layers, E] and optional super-expert mask [num_layers, 16]
    int32_t* d_expert_to_slot_ = nullptr;
    uint32_t* d_super_expert_mask_ = nullptr;
    uint64_t* d_psr_reranks_ = nullptr;
    uint32_t* d_exl3_w2_done_ = nullptr; // [max(1, L>>7) * 32] cache-line padded last-CTA split-K counters
    uint32_t* d_exl3_w2_dyn_next_uk_ = nullptr; // [max(1, L>>7) * 32] W92-T2 self-resetting {next_uk, exit_cnt}
    int exl3_w2_done_cap_ = 0;           // number of 128-col blocks allocated in d_exl3_w2_done_
    int* h_lru_keys_ = nullptr;
    int* h_lru_slots_ = nullptr;
    int* d_lru_keys_ = nullptr;
    int* d_lru_cnt_ = nullptr;
    int* d_lru_slots_ = nullptr;
    bool* d_lru_misses_ = nullptr;
    int* d_lru_evicted_ = nullptr;
    int lru_scratch_cap_ = 0;
    SlotUpdate* h_slot_upd_    = nullptr;
    SlotUpdate* d_slot_upd_    = nullptr;
    int32_t* h_slot_sync_      = nullptr;
    MoeM1RouteRes* h_route_res_ = nullptr;
    MoeM1RouteRes* d_route_res_ = nullptr;
    int32_t* h_gpu_miss_k_     = nullptr; // [2] pinned host scalars for async H2D
    int32_t* d_gpu_miss_k_     = nullptr;

    // Tier-1 background MADV_WILLNEED prefetcher & optional pinned host pool
    size_t ram_budget_bytes_ = 0;
    std::vector<std::pair<void*, size_t>> registered_mmap_;
    std::mutex reg_mtx_;
    std::shared_mutex reg_rw_mtx_;
    std::atomic<bool> stop_prefetch_{false};
    std::atomic<int>  inference_active_{0};
    std::atomic<size_t> ram_prefetched_bytes_{0};
    std::thread prefetch_thread_;
    std::vector<uint8_t*> pinned_host_slabs_;

    // Async DMA infrastructure + ping-pong pinned host bounce ring (2 x 32 = 64)
    static constexpr int WAVE_SLOTS   = 32;
    static constexpr int BOUNCE_SLOTS = 64;
    static constexpr int DESC_RING    = 16;
    size_t max_packed_bytes_ = 0;
    uint8_t* h_bounce_     = nullptr;
    uint8_t* d_stage_vram_ = nullptr;
    cudaStream_t copy_stream_      = nullptr;
    cudaEvent_t ev_route_done_     = nullptr;
    cudaEvent_t ev_route_copy_     = nullptr;
    cudaEvent_t ev_y_cpu_h2d_      = nullptr;
    cudaEvent_t ev_verify_x_copy_  = nullptr;
    cudaEvent_t ev_verify_y_h2d_   = nullptr;
    cudaEvent_t ev_dma_done_       = nullptr;
    cudaEvent_t ev_compute_busy_   = nullptr;
    cudaEvent_t ev_bounce_done_[2] = {nullptr, nullptr};
    cudaEvent_t ev_stage_free_[2]  = {nullptr, nullptr};
    cudaEvent_t ev_desc_h2d_[DESC_RING] = {};
    bool route_copy_recorded_      = false;
    bool route_copied_x_           = false;
    bool route_copied_x_verify_    = false;
    int  route_copied_x_verify_m_  = 0;
    bool y_cpu_h2d_recorded_       = false;
    bool verify_y_h2d_recorded_    = false;
    cudaStream_t last_y_cpu_stream_ = nullptr;

    // Pinned host + device transfer buffers for M=1 and batched M>1 MoE
    int32_t* h_topk_ids_         = nullptr;
    float*   h_topk_w_           = nullptr;
    Mxfp4MoeM1Desc* h_m1_desc_   = nullptr; // [2] hit + miss halves
    Mxfp4MoeM1Desc* d_m1_desc_   = nullptr; // [2]
    int8_t*  d_x_q_m1_           = nullptr; // [L]
    float*   d_x_s_m1_           = nullptr; // [L / 32]
    float*   d_inter_m1_         = nullptr; // [K, FF]
    int8_t*  d_inter_q_m1_       = nullptr; // [K, FF]
    float*   d_inter_s_m1_       = nullptr; // [K, FF / 32]

    // 86%-Sparse Column-Major MXFP4 W2 GPU buffers + optional sparsity probe counters
    bool     w2_col_major_       = false;
    bool     w2_sparsity_probe_  = false;
    uint8_t* d_w2_tmp_q_         = nullptr; // [max_w2_q_bytes] scratch for GPU transpose
    uint8_t* d_w2_tmp_s_         = nullptr; // [max_w2_s_bytes] scratch for GPU transpose
    float*   d_w2_part_m1_       = nullptr; // [max_k * nc * L] deterministic sparse W2 partials
    uint64_t* d_w2_sparsity_cnt_ = nullptr; // [4] {tot_e, zero_e, tot_g, zero_g}

    // --hot-file persistence + Half-Life-48 fast decay state
    std::string hot_file_;
    float    hot_half_life_      = 48.0f;
    float    hot_fast_inc_       = 1.0f;
    uint64_t hot_aged_tokens_    = 0;
    uint64_t next_hot_save_toks_ = 500;

    int8_t*  d_x_q_batch_        = nullptr; // [max_m_route_, L]
    float*   d_x_s_batch_        = nullptr; // [max_m_route_, L / 32]
    float*   d_inter_batch_      = nullptr; // [max_batch_pairs_, FF]
    int8_t*  d_inter_q_batch_    = nullptr; // [max_batch_pairs_, FF]
    float*   d_inter_s_batch_    = nullptr; // [max_batch_pairs_, FF / 32]

    size_t   desc_slab_bytes_    = 0;
    uint8_t* h_desc_slab_[DESC_RING] = {};
    uint8_t* d_desc_slab_[DESC_RING] = {};

    // Persistent AVX-512 worker pool (default clamp(hw/2, 4, 16)) + async background dispatcher
    static constexpr int DEFAULT_CPU_MISS_CAP = 6;
    static constexpr int MAX_VERIFY_M         = 8;
    int    cpu_threads_             = 0;
    int    cpu_miss_cap_            = DEFAULT_CPU_MISS_CAP;
    bool   cpu_miss_enabled_        = false;
    bool   cpu_verify_miss_enabled_ = false;
    bool   async_cpu_dispatch_      = true;
    bool   async_dma_promote_       = true;
    bool   async_verify_dispatch_   = true;
    float* h_x_m1_                  = nullptr; // [L] pinned host copy of M=1 latent input
    float* h_y_cpu_m1_              = nullptr; // [L] pinned host output from CPU misses
    float* d_y_cpu_m1_              = nullptr; // [L] device buffer added into d_y_out_f32
    float* h_x_verify_              = nullptr; // [MAX_VERIFY_M * L] pinned host copy of M=2..8 verify input
    float* h_y_verify_              = nullptr; // [MAX_VERIFY_M * L] pinned host output from CPU verify misses
    float* d_y_verify_              = nullptr; // [MAX_VERIFY_M * L] device buffer added into d_y_out_f32
    std::vector<float> h_inter_cpu_;           // [16 * FF]
    size_t verify_worker_stride_    = 0;       // 16-float aligned floats per worker (>= MAX_VERIFY_M * L)
    std::vector<float> verify_worker_y_;       // [nw * verify_worker_stride_]
    std::vector<float> verify_worker_x_;       // [nw * verify_worker_stride_]
    std::vector<float> verify_worker_out_;     // [nw * verify_worker_stride_]
    std::vector<uint8_t> verify_worker_touched_; // [nw * 64] cache-line padded per-worker flags
    std::atomic<int> verify_next_task_{0};

    struct CpuVerifyTask {
        const uint8_t* w1_q = nullptr;
        const uint8_t* w1_s = nullptr;
        const uint8_t* w2_q = nullptr;
        const uint8_t* w2_s = nullptr;
        int   tok_idx[MAX_VERIFY_M] = {};
        float tok_w[MAX_VERIFY_M]   = {};
        int   tok_count = 0;
        int   j_begin   = 0;
        int   j_end     = 0;
    };
    std::vector<CpuVerifyTask> verify_tasks_;

    struct CpuMoeJob {
        int phase = 0; // 1 = M=1 W1+ClampedReLU2, 2 = M=1 W2+accum, 3 = M=2..8 verify expert-batch
        const uint8_t* w1_q_ptrs[16] = {};
        const uint8_t* w1_s_ptrs[16] = {};
        const uint8_t* w2_q_ptrs[16] = {};
        const uint8_t* w2_s_ptrs[16] = {};
        float weights[16]            = {};
        int num_experts = 0;
        int L = 0;
        int FF = 0;
        float clamp_scale = 16.0f;
        int verify_M = 0;
        int verify_num_tasks = 0;
    };
    CpuMoeJob cpu_job_;
    std::vector<std::thread> cpu_workers_;
    std::mutex cpu_mtx_;
    std::condition_variable cpu_cv_;
    std::atomic<uint64_t> cpu_gen_{0};
    std::atomic<int>      cpu_done_{0};
    std::atomic<bool>     cpu_stop_{false};

    // Async background CPU miss dispatcher (worker 0 overlaps ev_route_copy_ sync + DMA + CPU AVX-512)
    enum class DispatchMode : uint8_t {
        NONE = 0,
        M1 = 1,
        VERIFY_M = 2,
    };
    std::thread cpu_dispatch_thread_;
    std::mutex dispatch_mtx_;
    std::condition_variable dispatch_cv_;
    bool dispatch_stop_        = false;
    bool dispatch_pending_     = false;
    bool dispatch_done_        = false;
    bool async_cpu_dispatched_ = false;
    DispatchMode dispatch_mode_ = DispatchMode::NONE;
    int  dispatch_layer_idx_   = -1;
    bool dispatch_need_y_sync_ = false;
    bool dispatch_allow_cpu_   = false;
    bool dispatch_dma_promoted_ = false;
    cudaError_t dispatch_err_  = cudaSuccess;
    int   dispatch_cpu_k_      = 0;
    int   dispatch_cpu_ids_[16] = {};
    float dispatch_cpu_w_[16]   = {};
    int   dispatch_gpu_k_      = 0;
    int   dispatch_gpu_ids_[16] = {};
    float dispatch_gpu_w_[16]   = {};
    int   dispatch_gpu_slots_[16] = {};

    bool     dispatch_need_verify_y_sync_  = false;
    bool     dispatch_verify_ready_        = false;
    int      dispatch_verify_M_            = 0;
    int      dispatch_verify_total_pairs_  = 0;
    uint64_t dispatch_verify_s2_redirects_ = 0;
    uint64_t dispatch_verify_tail_skips_   = 0;
    std::vector<int>     dispatch_verify_counts_;
    std::vector<int>     dispatch_verify_offsets_;
    std::vector<int32_t> dispatch_verify_tok_idx_;
    std::vector<float>   dispatch_verify_tok_w_;
    std::vector<int>     dispatch_verify_hits_;
    std::vector<int>     dispatch_verify_misses_;
    std::vector<int>     dispatch_verify_promote_misses_;
    std::vector<int>     dispatch_verify_cpu_misses_;

    void start_cpu_pool();
    void stop_cpu_pool();
    void run_cpu_m1_misses(const LayerDesc& ld, const int* miss_ids, const float* miss_w, int count);
    void execute_verify_worker(int worker_id);
    void run_cpu_verify_misses(
        const LayerDesc& ld,
        const std::vector<int>& cpu_misses,
        const std::vector<int>& counts,
        const std::vector<int>& offsets,
        const std::vector<int32_t>& all_tok_idx,
        const std::vector<float>& all_tok_w,
        int M);
};

} // namespace nemochonk
} // namespace hf
