#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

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
//
// Hot-expert residency (`--experts-hot-per-layer R`, hot set taken from a calibration dump):
// every host layer additionally owns a small VRAM table `[R hot slots | S staging slots]`
// (MoEWeights::hot_table).  The M=1 decode path remaps the 8 routed ids on the host
// (hot -> its slot, misses -> the next staging slot, copied on demand) and uploads the slot
// ids, so the unchanged kernels index that single per-layer table.  Prefill and the M>=2
// verify keep the shared full table (stream everything) because they touch too many
// distinct experts per call.
// ============================================================================
class ExpertStager {
public:
    static constexpr int    E  = ModelConfig::NUM_EXPERTS;
    static constexpr size_t TR = MoEWeights::EXPERT_TR_BYTES;        // 512 KiB per expert matrix
    static constexpr size_t STAGE_BYTES = MoEWeights::HOST_TOTAL_BYTES; // 387.75 MiB, same layout as host
    static constexpr int    S  = MoEWeights::DECODE_STAGE_SLOTS;     // 8 staging slots per hot table (M=1)

    // Hot set from a calibration dump (per-layer expert draw counts); hot_slots = R (0 = off).
    void set_hot_set(const std::vector<std::vector<int32_t>>& counts_per_layer, int hot_slots);
    int  hot_slots() const { return hot_slots_; }
    // Slot of expert `e` in the hot table of `layer`, or -1 when it is not a hot expert.
    int  hot_slot_of(int layer, int e) const { return hot_slot_[static_cast<size_t>(layer) * E + e]; }
    static size_t hot_table_bytes(int hot_slots) {
        return MoEWeights::hot_table_bytes(hot_slots, S);
    }

    void init(StaticGpuArena& arena);
    void release();

    // Called by the loader for every host layer after its host block is filled: allocates the
    // per-layer hot table in the arena and copies the hot experts (hot set must be set already).
    void load_hot_table(MoEWeights& moe, int layer, StaticGpuArena& arena, cudaStream_t stream);

    // Shared full table: stage the experts referenced by d_ids[0..n) (M>=2 verify).
    // Synchronises `stream` (the host has to see the ids before it can issue the copies).
    MoEWeights stage_from_ids(const MoEWeights& moe, const int32_t* d_ids, int n, cudaStream_t stream);

    // Shared full table: stage every expert whose histogram count d_counts[e] is > 0 (prefill).
    MoEWeights stage_from_counts(const MoEWeights& moe, const int32_t* d_counts, cudaStream_t stream);

    // M=1 decode through the per-layer hot table: reads the 8 ids, remaps them to table slots
    // (hot hits stay, misses are copied into the S staging slots) and uploads the slot ids
    // into d_topk_ids.  Synchronises `stream`.
    MoEWeights stage_decode_m1(const MoEWeights& moe, int32_t* d_topk_ids, cudaStream_t stream);

    // M>=2 speculative verify through the hot table: remaps d_topk_ids[0..n) AND the expert ids of the
    // router worklist (d_items, item_stride bytes each, count in *d_num_items) to table rows, copying
    // the misses into the S staging rows. Falls back (returns false, ids untouched) when more than S
    // distinct experts are misses - the caller then uses the shared table path.
    bool stage_decode_verify(const MoEWeights& moe, int32_t* d_topk_ids, int n, void* d_items, size_t item_stride,
                             const int32_t* d_num_items, cudaStream_t stream, MoEWeights* out);

    // A copy of `moe` whose 9 routed-expert pointers address the shared staging table.
    MoEWeights staged_view(const MoEWeights& moe) const;
    // A copy of `moe` whose 9 routed-expert pointers address the layer's hot table.
    static MoEWeights hot_view(const MoEWeights& moe);

    // Calibration: per-layer routing histogram of decode expert draws.
    void count_decode_ids(const MoEWeights& moe, const int32_t* ids, int n);
    const std::vector<std::vector<uint32_t>>& decode_counts() const { return cnt_; }
    // Writes "L <layer> <total> c0 .. c255" per host layer (read back by --experts-hot-file).
    bool write_counts(const std::string& path) const;

    uint64_t stage_calls() const { return stage_calls_; }
    uint64_t experts_staged() const { return experts_staged_; }
    uint64_t bytes_staged() const { return bytes_staged_; }
    uint64_t m1_calls() const { return m1_calls_; }
    uint64_t m1_hot_hits() const { return m1_hot_hits_; }   // expert draws served from the hot table
    uint64_t m1_misses() const { return m1_misses_; }       // expert draws copied on demand
    uint64_t verify_calls() const { return verify_calls_; }
    uint64_t verify_hot_calls() const { return verify_hot_calls_; }
    uint64_t verify_fallbacks() const { return verify_fallbacks_; }
    uint64_t verify_misses() const { return verify_misses_; } // distinct experts copied per hot verify call

    // Debug (NEFON_EXPERT_SELFCHECK_LAYER=<L>): the loader keeps layer L's experts in host DRAM AND in
    // VRAM; this stages all 256 experts once and byte-compares the staging table with the VRAM copy.
    bool selfcheck(const MoEWeights& moe, int layer, cudaStream_t stream);

private:
    void copy_expert_(const MoEWeights& moe, int e, cudaStream_t stream);
    void copy_expert_to_slot_(const MoEWeights& moe, int e, const MoEWeights& table, int slot, cudaStream_t stream);

    // Shared staging table (VRAM): same layout as MoEWeights::host_experts.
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

    // Hot set (host side): [NUM_LAYERS * 256] slot of each expert or -1.
    int hot_slots_ = 0;
    std::vector<int> hot_slot_;

    // Calibration counters: decode expert draws per layer / expert.
    std::vector<std::vector<uint32_t>> cnt_;

    uint64_t  stage_calls_    = 0;
    uint64_t  experts_staged_ = 0;
    uint64_t  bytes_staged_   = 0;
    uint64_t  m1_calls_ = 0, m1_hot_hits_ = 0, m1_misses_ = 0;
    uint64_t  verify_calls_ = 0, verify_hot_calls_ = 0, verify_fallbacks_ = 0, verify_misses_ = 0;
    int32_t*  d_lut_ = nullptr;    // device LUT original expert id -> table row (256 ints), verify path
};

// Process-wide stager (set by HyperFoldEngine::init when --experts-on-host is active; the MoE
// launchers consult it through MoEWeights::experts_on_host()).
ExpertStager*& expert_stager();

} // namespace hf
