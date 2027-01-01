#pragma once
// ============================================================================
// Wave-117 Track A: opt-in GPU-side DSA indexer for W49A spilled B=4 decode/verify
// (NEFON_B4_SPILL_GPU_IDX=1, default OFF = bit-identical to 122b715).
//
// Background (122b715):
//   spill_hot_tier_multislot_to_pageable() -> activate_pageable_8m_pointers() sets
//   dsa_idx_is_host_ = true. forward DSA (W49A disjoint branch) then routes every B=4 row through
//   run_avx512_slab_batch_idx(): D2H idx_q/idx_w + cudaStreamSynchronize + sequential per-slot
//   host AVX-512 block-summary build + top-k + H2D upload, once per indexer layer per step.
//
//   The SAME branch already contains a GPU scan (the W49A hot-tier / Wave-112 run planner) that
//   reads idx rows through `idx_k_cache + slot_phys_base[m] * row_bytes` with
//   `max_seq_cap = batch_slot_cap`. After the W108-A spill, `idx_k_cache` is the GPU-mapped
//   native pinned 2-MiB pool (d_dsa_idx_k_pageable_, already registered at boot, the pool the
//   GPU quant-store kernels write the new idx rows into) and `batch_slot_cap` is
//   batch_active_slot_phys_stride() == pageable_slot_cap_. So the GPU route needs 0 B of new
//   memory and 0 device-code changes -- only a gate that is provably safe for the current packet.
//
// Safety contract (all must hold, otherwise the caller keeps the 122b715 AVX-512 path):
//   * opt-in flag set, W49A spilled B=4 active (batch_native_2mib), no slab mode, INT4 idx;
//   * per-slot stride == w115::b4_host_idx_slot_stride(...) (the W115-Opus-1 stride, stride-0
//     guard preserved: stride <= 0 -> never GPU) AND == batch_slot_cap used by the GPU scan;
//   * GPU-mapped idx pointer present, kv_row_offset_ == 0 (the batch packet carries the physical
//     base itself; the host path ignores kv_row_offset_, so the GPU path must see 0 as well);
//   * every partition [s*stride, (s+1)*stride) of every slot < max_batch_slots lies inside one
//     indexer layer of the pool (no cross-layer / out-of-pool reads);
//   * every packet row m: gdp_slots[m] in range, slot_phys_base[m] == gdp_slots[m] * stride
//     (the host path derives the base from gdp_slots, the GPU path from slot_phys_base -- they
//     must agree or we would silently change semantics), 1 <= row_lens[m] <= stride and
//     row_last_pos[m] == row_lens[m] - 1 (GPU scans [0, row_last_pos], host scans [0, row_len)).
// ============================================================================

#include <cstddef>
#include <cstdint>

#include "nemochonk_w115_b4_spill_idx.hpp"

namespace hf::nemochonk::w117 {

struct B4SpillGpuIdxLayout {
    bool opt_in = false;              // NEFON_B4_SPILL_GPU_IDX
    bool batch_native_2mib = false;   // d_batch_pkt != nullptr && w49a_batch_spilled_host_active()
    bool batch_slab_mode = false;     // batch_slab_mode_
    bool pkt_slab_mode = false;       // h_batch_pkt_->slab_mode (disjoint per-slot rows)
    bool idx_int4 = false;            // idx_int4_
    bool dev_idx_ptr_valid = false;   // d_dsa_idx_k_pageable_ != nullptr
    uint64_t kv_row_offset = 0;       // kv_row_offset_
    int max_batch_slots = 0;          // max_batch_slots_
    int pageable_slot_cap = 0;        // pageable_slot_cap_
    int batch_slot_cap = 0;           // batch_active_slot_phys_stride() used as GPU max_seq_cap
    size_t idx_layer_bytes = 0;       // dsa_idx_k_layer_bytes_ (== pageable layer bytes after spill)
    size_t idx_row_bytes = 0;         // dsa_idx_k_row_bytes_
};

// Physical per-slot stride for the GPU scan; 0 = not eligible (fail closed to the host path).
constexpr int b4_spill_gpu_idx_stride(const B4SpillGpuIdxLayout& l) noexcept {
    if (!l.opt_in || !l.batch_native_2mib || l.batch_slab_mode || !l.pkt_slab_mode ||
        !l.idx_int4 || !l.dev_idx_ptr_valid || l.kv_row_offset != 0) {
        return 0;
    }
    if (l.max_batch_slots < 2 || l.idx_row_bytes == 0) return 0;
    // W115-Opus-1 stride resolver (slab=false, W49A spilled=true) incl. the stride-0 guard.
    const int stride = w115::b4_host_idx_slot_stride(
        /*batch_slab_mode=*/false, /*slot_slab_cap=*/0, /*w49a_spilled_active=*/true, l.pageable_slot_cap);
    if (stride <= 0 || stride != l.batch_slot_cap) return 0;
    // All slot partitions must fit inside one indexer layer (64-bit math).
    const size_t rows_needed = static_cast<size_t>(l.max_batch_slots) * static_cast<size_t>(stride);
    const size_t rows_in_layer = l.idx_layer_bytes / l.idx_row_bytes;
    if (rows_needed > rows_in_layer) return 0;
    return stride;
}

// Per-step packet validation: true only if the GPU scan reads exactly the rows the host path reads.
constexpr bool b4_spill_gpu_idx_packet_ok(const int32_t* gdp_slots, const int32_t* slot_phys_base,
                                          const int32_t* row_lens, const int32_t* row_last_pos,
                                          int M, int stride, int max_batch_slots) noexcept {
    if (gdp_slots == nullptr || slot_phys_base == nullptr || row_lens == nullptr ||
        row_last_pos == nullptr || M <= 0 || stride <= 0 || max_batch_slots <= 0) {
        return false;
    }
    for (int m = 0; m < M; ++m) {
        const int slot = gdp_slots[m];
        if (slot < 0 || slot >= max_batch_slots) return false;
        if (slot_phys_base[m] < 0) return false;
        if (static_cast<size_t>(slot_phys_base[m]) != w115::b4_slot_row_base(slot, stride)) return false;
        const int rl = row_lens[m];
        if (rl < 1 || rl > stride) return false;
        if (row_last_pos[m] != rl - 1) return false;
    }
    return true;
}

// Extra XTX VRAM the GPU route allocates: none (reuses d_idx_scores_ / d_idx_topk_ / d_idx_counts_
// and the boot-registered native pinned idx pool).
inline constexpr size_t kB4SpillGpuIdxExtraVramBytes = 0;

} // namespace hf::nemochonk::w117
