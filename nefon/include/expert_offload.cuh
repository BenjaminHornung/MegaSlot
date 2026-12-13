#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#include "arena_allocator.cuh"
#include "model_weights.cuh"

namespace hf {

// ============================================================================
// Routed-expert streaming for the small-VRAM mode (`--experts-on-host <N>`).
//
// Layers whose `MoEWeights::host_experts` is set keep their 256 routed experts in one pinned
// host-DRAM block.  Right after the router of a layer call has picked its experts, the stager
// copies ONLY those experts (3 x 512 KiB trellis + their scale rows) over PCIe into a VRAM
// staging table that is indexed by the ORIGINAL expert id, so every MoE kernel keeps its
// `base + eid * stride` addressing unchanged.  One stager is shared by all layers (they run
// sequentially); the shared expert and the router stay resident in VRAM.
// ============================================================================
class ExpertStager {
public:
    static constexpr int    E  = ModelConfig::NUM_EXPERTS;
    static constexpr size_t TR = MoEWeights::EXPERT_TR_BYTES;        // 512 KiB per expert matrix
    static constexpr size_t STAGE_BYTES = MoEWeights::HOST_TOTAL_BYTES; // 387.75 MiB, same layout as host

    void init(StaticGpuArena& arena);
    void release();

    // Decode / verify: stage the experts referenced by d_ids[0..n) (top-k ids of the M tokens).
    // Synchronises `stream` (the host has to see the ids before it can issue the copies).
    MoEWeights stage_from_ids(const MoEWeights& moe, const int32_t* d_ids, int n, cudaStream_t stream);

    // Prefill: stage every expert whose histogram count d_counts[e] is > 0.
    MoEWeights stage_from_counts(const MoEWeights& moe, const int32_t* d_counts, cudaStream_t stream);

    // A copy of `moe` whose 9 routed-expert pointers address the staging table.
    MoEWeights staged_view(const MoEWeights& moe) const;

    uint64_t stage_calls() const { return stage_calls_; }
    uint64_t experts_staged() const { return experts_staged_; }
    uint64_t bytes_staged() const { return bytes_staged_; }

    // Debug (NEFON_EXPERT_SELFCHECK_LAYER=<L>): the loader keeps layer L's experts in host DRAM AND in
    // VRAM; this stages all 256 experts once and byte-compares the staging table with the VRAM copy.
    // Returns true when every array matches. Prints "[ExpertOffload][selfcheck] layer L: ...".
    bool selfcheck(const MoEWeights& moe, int layer, cudaStream_t stream);

private:
    void copy_expert_(const MoEWeights& moe, int e, cudaStream_t stream);

    // Staging table (VRAM): same layout as MoEWeights::host_experts.
    uint8_t*  d_stage_   = nullptr;
    uint16_t* d_gate_tr_ = nullptr;
    uint16_t* d_up_tr_   = nullptr;
    uint16_t* d_down_tr_ = nullptr;
    half*     d_gate_suh_ = nullptr;
    half*     d_gate_svh_ = nullptr;
    half*     d_up_suh_   = nullptr;
    half*     d_up_svh_   = nullptr;
    half*     d_down_suh_ = nullptr;
    half*     d_down_svh_ = nullptr;

    int32_t*  h_ids_ = nullptr;   // pinned scratch for the id / histogram read-back (>= 256 ints)
    uint64_t  stage_calls_    = 0;
    uint64_t  experts_staged_ = 0;
    uint64_t  bytes_staged_   = 0;
};

// Process-wide stager (set by HyperFoldEngine::init when --experts-on-host is active; the MoE
// launchers consult it through MoEWeights::experts_on_host()).
ExpertStager*& expert_stager();

} // namespace hf
