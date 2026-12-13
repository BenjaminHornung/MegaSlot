#pragma once

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <string>

#include "hyperfold_config.hpp"
#include "arena_allocator.cuh"
#include "host_hugepage_dma.cuh"
#include "safetensors_loader.hpp"

namespace hf {

struct Exl3Linear {
    const uint16_t* trellis = nullptr; // [K/16, N/16, 16 * bits] uint16 (mul1 codebook, cb=2)
    const half* suh = nullptr;         // [K] fp16 input Hadamard sign/scale
    const half* svh = nullptr;         // [N] fp16 output Hadamard sign/scale
    int in_features = 0;
    int out_features = 0;
    int bits = 4;                      // 4 (routed MoE / MTP) or 6 (GDN / QSA / shared / lm_head)
};

struct GatedResidualWeights {
    const half* hc_norm_plus1 = nullptr; // [4 * 2048] fp16 pre-added (raw + 1.0)
    const half* down = nullptr;          // [256, 8192] fp16
    const half* up = nullptr;            // [8192, 256] fp16
    const half* inject = nullptr;        // [4, 8192] fp16 (nullptr for final hyper_connection_mixer)
    bool has_inject = true;
};

struct PLEWeights {
    const half* key_proj = nullptr;       // [8192, 2048] fp16
    const half* value_proj = nullptr;     // [2048, 2048] fp16
    const float* norm_key_p1 = nullptr;   // [8192] fp32 pre-added (raw + 1.0)
    const float* norm_query_p1 = nullptr; // [8192] fp32 pre-added (raw + 1.0)
    const float* norm_conv_p1 = nullptr;  // [8192] fp32 pre-added (raw + 1.0)
    const half* conv1d = nullptr;         // [8192, 4] fp16
    const half* head_bias = nullptr;      // [16, 128] fp16 (from ngram_embedding.safetensors)
};

struct GDNWeights {
    Exl3Linear in_proj_qkv;              // 2048 -> 8192 (6 bpw)
    Exl3Linear in_proj_z;                // 2048 -> 4096 (6 bpw)
    Exl3Linear out_proj;                 // 4096 -> 2048 (6 bpw)
    const half* in_proj_a = nullptr;     // [32, 2048] fp16
    const half* in_proj_b = nullptr;     // [32, 2048] fp16
    const float* a_log = nullptr;        // [32] fp32 (promoted from bf16 at load)
    const float* dt_bias = nullptr;      // [32] fp32 (promoted from bf16 at load)
    const half* conv1d = nullptr;        // [8192, 4] fp16 (converted from bf16 at load)
    const float* norm = nullptr;         // [128] fp32 (GatedRMSNorm weight, NO +1 bias!)
};

struct QSAWeights {
    Exl3Linear q_proj;                   // 2048 -> 8192 (6 bpw, interleaved Q + gate)
    Exl3Linear k_proj;                   // 2048 -> 512  (6 bpw)
    Exl3Linear v_proj;                   // 2048 -> 512  (6 bpw)
    Exl3Linear o_proj;                   // 4096 -> 2048 (6 bpw)
    Exl3Linear index_qk_proj;            // 2048 -> 640  (6 bpw)
    const float* q_norm_p1 = nullptr;    // [256] fp32 pre-added (+1.0)
    const float* k_norm_p1 = nullptr;    // [256] fp32 pre-added (+1.0)
    const float* idx_q_norm_p1 = nullptr;// [128] fp32 pre-added (+1.0)
    const float* idx_k_norm_p1 = nullptr;// [128] fp32 pre-added (+1.0)
};

struct MoEWeights {
    const half* router_gate = nullptr;        // [256, 2048] fp16
    const half* shared_expert_gate = nullptr; // [1, 2048] fp16
    Exl3Linear shared_gate;                   // 2048 -> 512 (6 bpw)
    Exl3Linear shared_up;                     // 2048 -> 512 (6 bpw)
    Exl3Linear shared_down;                   // 512 -> 2048 (6 bpw)

    // Routed experts packed contiguously [256, ...] with zero bit-stream repacking!
    // Stride per expert (in elements):
    //   gate/up trellis: 128 * 32 * 64 = 262,144 uint16 (512 KiB)
    //   down trellis:    32 * 128 * 64 = 262,144 uint16 (512 KiB)
    //   gate/up suh: 2048 half, svh: 512 half
    //   down suh: 512 half, svh: 2048 half
    const uint16_t* gate_trellis = nullptr;   // [256, 128, 32, 64]
    const half* gate_suh = nullptr;           // [256, 2048]
    const half* gate_svh = nullptr;           // [256, 512]
    const uint16_t* up_trellis = nullptr;     // [256, 128, 32, 64]
    const half* up_suh = nullptr;             // [256, 2048]
    const half* up_svh = nullptr;             // [256, 512]
    const uint16_t* down_trellis = nullptr;   // [256, 32, 128, 64]
    const half* down_suh = nullptr;           // [256, 512]
    const half* down_svh = nullptr;           // [256, 2048]

    static constexpr size_t EXPERT_TRELLIS_U16_STRIDE = 128ULL * 32ULL * 64ULL; // 262,144 u16

    // --- Optional host-DRAM residency of the routed experts (small-VRAM mode, see ExpertStager) ---
    // When `host_experts` is set, the 9 device pointers above are null and the experts live in ONE
    // pinned host block laid out exactly like the device arrays, so a layer call streams just the
    // experts it needs into a VRAM staging table that keeps the ORIGINAL expert ids:
    //   [gate_trellis E*TR | up_trellis E*TR | down_trellis E*TR |
    //    gate_suh E*H | gate_svh E*I | up_suh E*H | up_svh E*I | down_suh E*I | down_svh E*H]  (half)
    static constexpr size_t EXPERT_TR_BYTES   = EXPERT_TRELLIS_U16_STRIDE * sizeof(uint16_t);            // 512 KiB
    static constexpr size_t HOST_TRELLIS_BYTES = static_cast<size_t>(ModelConfig::NUM_EXPERTS) * EXPERT_TR_BYTES; // 128 MiB per matrix kind
    static constexpr size_t HOST_SC_PER_EXPERT  = 2 * (3 * ModelConfig::HIDDEN_SIZE + 3 * ModelConfig::MOE_INTERMEDIATE); // 15,360 B
    static constexpr size_t HOST_SCALE_BYTES   = static_cast<size_t>(ModelConfig::NUM_EXPERTS) * HOST_SC_PER_EXPERT;    // 3.75 MiB
    static constexpr size_t HOST_TOTAL_BYTES   = 3 * HOST_TRELLIS_BYTES + HOST_SCALE_BYTES;                            // 387.75 MiB
    const uint8_t* host_experts = nullptr;
    bool experts_on_host() const { return host_experts != nullptr; }

    // --- Hot-expert residency on top of host residency (see ExpertStager::stage_decode_m1) ---
    // Per-layer VRAM table with the same 9-array layout but only `hot_slots + DECODE_STAGE_SLOTS`
    // rows: rows [0, hot_slots) hold the layer's hottest experts (loaded at boot), the last
    // DECODE_STAGE_SLOTS rows are staging slots filled on demand. The M=1 decode kernels get the
    // remapped slot ids, so they index this table unchanged.
    static constexpr int    DECODE_STAGE_SLOTS = 12;
    static constexpr size_t SC_ROW_BYTES = 2 * (3 * ModelConfig::HIDDEN_SIZE + 3 * ModelConfig::MOE_INTERMEDIATE); // 15,360 B
    static constexpr size_t hot_table_bytes(int hot_slots, int stage_slots) {
        const size_t rows = static_cast<size_t>(hot_slots + stage_slots);
        return 3 * rows * EXPERT_TR_BYTES + rows * SC_ROW_BYTES;
    }
    int         host_layer = -1;         // backbone layer index of a host-resident MoE block (-1 = VRAM)
    uint8_t*    hot_table  = nullptr;    // per-layer VRAM table (hot + staging rows), or null
    int         hot_slots  = 0;          // number of hot rows in `hot_table`
};

struct LayerWeights {
    int layer_idx = 0;
    bool is_qsa = false;
    GatedResidualWeights attn_hc;
    GatedResidualWeights mlp_hc;
    GDNWeights gdn;
    QSAWeights qsa;
    MoEWeights moe;
};

struct MTPWeights {
    bool loaded = false;
    const float* pre_fc_norm_hidden_p1 = nullptr; // [8192] fp32 (+1.0)
    const float* pre_fc_norm_embed_p1 = nullptr;  // [2048] fp32 (+1.0)
    Exl3Linear fc_hidden;                         // 2048 -> 2048 (4 bpw)
    Exl3Linear fc_embedding;                      // 2048 -> 2048 (4 bpw)
    LayerWeights layer0;                          // QSA + MoE (4 bpw)
    GatedResidualWeights final_mixer;
};

struct Qwen4ModelWeights {
    PLEWeights ple;
    LayerWeights layers[ModelConfig::NUM_LAYERS];
    GatedResidualWeights final_mixer;
    Exl3Linear lm_head; // 2048 -> 248320 (6 bpw)
    MTPWeights mtp;
    size_t total_gpu_weight_bytes = 0;

    // Load entire text-only backbone into `arena` + Engram/Embed into `host_dma` (zero repacking).
    // `experts_on_host_layers` > 0 keeps the routed experts of the LAST N backbone layers in pinned
    // host DRAM (`MoEWeights::host_experts`) instead of the GPU arena (small-VRAM mode).
    void load(const std::string& model_dir,
              StaticGpuArena& arena,
              HostHugePageDma& host_dma,
              bool load_mtp = false,
              cudaStream_t stream = nullptr,
              int experts_on_host_layers = 0);
};

} // namespace hf
