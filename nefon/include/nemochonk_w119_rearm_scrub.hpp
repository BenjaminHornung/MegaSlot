#pragma once
// ============================================================================
// Wave-119 Track A: solo >hot (e.g. 432K) spilled turn -> W49A Hot-VRAM re-arm -> B=4 cohort.
//
// reset_sequence() keeps solo-derived, offset-0 caches alive when it takes the
// cow_preserve_spilled branch (spilled solo + NEFON_PREFIX_COW_SPILLED_REUSE=1): it skips
// invalidate_sid_block_summaries() and the AVX-512 superblock registry purge so that the preserved
// CoW prefix arena can keep using them. rearm_hot_vram_tier_from_spilled() then clears that arena
// and resident_, so nothing is left that needs the preserved caches. Before this wave the rearm did
// NOT scrub them either, so the B=4 cohort started with the solo turn's
//   cpu_idx_built_blocks_ / sid_gpu_built_blocks_ / sid64 host+device state (incl. warm tau) /
//   pageable idx-bounce watermarks / AVX-512 superblock registry entries keyed by the summary
//   array bases / W115 per-slot built counters / d_dsa_idx_k_hot_ bytes left by the P1-C hot alias
// and all of these are interpreted at row offset 0, i.e. as slot0's rows. Slots 1..3 never alias them.
//
// This header is pure C++ (no CUDA/HIP types) so the CPU test can use the same policy.
// ============================================================================

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace hf::nemochonk::w119a {

// Mirrors the cow_preserve_spilled predicate in NemoChonkEngine::reset_sequence().
struct ResetPreserveInput {
    bool hot_vram_tier_spilled = false;
    bool adapter_hash_matches = true;
    bool prefix_cow_spilled_reuse_enabled = false;
    bool ag_hybrid_sequence_tainted = false;
    bool kv_logm_has_active_merges = false;
    bool batch_slab_mode = false;
    bool in_guest_mode = false;
    bool pageable_8m_runtime_active = false;
    bool has_kv_pageable = false;
    bool has_idx_pageable = false;
    int  mtp_window_tokens = 0;
    int  cur_pos = 0;
    int  prefix_block_tokens = 256;
};

constexpr bool reset_preserves_spilled_state(const ResetPreserveInput& in) noexcept {
    return in.hot_vram_tier_spilled && in.adapter_hash_matches &&
           in.prefix_cow_spilled_reuse_enabled && !in.ag_hybrid_sequence_tainted &&
           !in.kv_logm_has_active_merges && !in.batch_slab_mode && !in.in_guest_mode &&
           in.pageable_8m_runtime_active && in.has_kv_pageable && in.has_idx_pageable &&
           in.mtp_window_tokens == 0 && in.cur_pos >= in.prefix_block_tokens;
}

// What the Hot-VRAM re-arm has to scrub. The re-arm always discards the CoW arena and resident_,
// so every cache that reset_sequence() kept for them is stale from here on.
struct RearmScrubPlan {
    bool sid_block_summaries = false;   // invalidate_sid_block_summaries()
    bool superblock_registry = false;   // erase registry entries keyed by this engine's summary arrays
    bool w115_built = false;            // w115_b4_idx_invalidate_all()
    bool zero_hot_idx = false;          // cudaMemsetAsync(d_dsa_idx_k_hot_, 0, ...)
};

constexpr RearmScrubPlan plan_rearm_scrub(bool rearm_will_run, bool has_hot_idx_buffer,
                                          bool stream_capturing) noexcept {
    RearmScrubPlan p{};
    if (!rearm_will_run) return p;
    p.sid_block_summaries = true;
    p.superblock_registry = true;
    p.w115_built = true;
    p.zero_hot_idx = has_hot_idx_buffer && !stream_capturing;
    return p;
}

// Erase every registry entry whose `base` equals one of `bases`. Works for the real
// avx512_idx::super_detail registry (vector<unique_ptr<SuperArray>>) and for test doubles.
template <class Registry, class BasePtr>
std::size_t purge_registry_bases(Registry& reg, const std::vector<BasePtr>& bases) {
    const std::size_t before = reg.size();
    if (bases.empty()) return 0;
    std::erase_if(reg, [&](const auto& entry) {
        return entry && std::find(bases.begin(), bases.end(), entry->base) != bases.end();
    });
    return before - reg.size();
}

} // namespace hf::nemochonk::w119a
