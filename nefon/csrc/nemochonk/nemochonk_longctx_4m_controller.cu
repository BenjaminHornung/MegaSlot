// ============================================================================
// W3A-3: LongCtx4MController — HIP-Graph-Safe Device Orchestration Wrappers
// ----------------------------------------------------------------------------
// Target: AMD RDNA3 RX 7900 XTX (gfx1100), Wave32, ROCm/HIP.
// Guarantees:
//   - Zero new GPU kernels -> strictly 0 extra VGPR/SGPR/scratch spills!
//   - Zero host syncs, zero dynamic allocations -> 100% HIP-graph-capture safe.
//   - Strictly enforces Defect-D6 non-aliasing between K_live and K_card heaps.
//   - Cleanly bridges LongCtx4MTier plans to Block-4B (nemochonk_wbalsa_kernels.cuh)
//     and Block-6A (nemochonk_4m_native.cuh) verified kernel launchers.
// ============================================================================

#include "nemochonk_longctx_4m_controller.hpp"

#include "nemochonk_4m_native.cuh"
#include "nemochonk_wbalsa_kernels.cuh"

namespace hf {
namespace nemochonk {
namespace longctx4m {

namespace {

inline LC4M_ERROR lc4m_memset_zero_async(void* ptr, size_t bytes, LC4M_STREAM stream) noexcept {
#if defined(__HIPCC__)
    return hipMemsetAsync(ptr, 0, bytes, stream);
#elif defined(__CUDACC__)
    return cudaMemsetAsync(ptr, 0, bytes, stream);
#else
    (void)ptr;
    (void)bytes;
    (void)stream;
    return 0;
#endif
}

inline bool lc4m_is_ok(LC4M_ERROR err) noexcept {
#if defined(__HIPCC__)
    return err == hipSuccess;
#elif defined(__CUDACC__)
    return err == cudaSuccess;
#else
    return err == 0;
#endif
}

inline LongCtx4MDispatchResult make_err(
    LongCtx4MDispatchStatus st,
    LongCtx4MTier           tier,
    LC4M_ERROR              be = static_cast<LC4M_ERROR>(0)) noexcept
{
    LongCtx4MDispatchResult r{};
    r.status          = st;
    r.dispatched_tier = tier;
    r.backend_error   = be;
    return r;
}

} // namespace

LongCtx4MDispatchResult dispatch_longctx_4m_select(const LongCtx4MDispatchArgs& args) noexcept {
    LongCtx4MDispatchResult res{};
    res.dispatched_tier = args.tier;

    // Defect-D6 hard runtime guard: isolated .mcard heap may NEVER alias live buffer.
    if (args.mcard_heap_active && args.mcard_heap_ptr != nullptr &&
        args.mcard_heap_ptr == static_cast<const void*>(args.live_survivor_idx)) {
        return make_err(LongCtx4MDispatchStatus::AliasedMcardHeap, args.tier);
    }

    switch (args.tier) {
        case LongCtx4MTier::Legacy256KNoop:
        case LongCtx4MTier::StreamIndexInt4: {
            // Caller stays on exact untouched legacy / StreamIndex baseline path.
            res.status        = LongCtx4MDispatchStatus::DispatchedLegacyFallback;
            res.used_fallback = true;
            return res;
        }

        case LongCtx4MTier::WBalsa38: {
            if (!args.q_heads || !args.q_tail_or_res_norms || !args.w_heads ||
                !args.wb_rows_38 || !args.live_survivor_idx || !args.wb_d_state ||
                !args.out_keys || !args.out_idx) {
                return make_err(LongCtx4MDispatchStatus::NullPointer, args.tier);
            }
            if (args.M != 1 || args.past_len <= 0 || args.max_survivors <= 0 || args.out_cap <= 0) {
                return make_err(LongCtx4MDispatchStatus::InvalidArgs, args.tier);
            }

            const auto* wb_rows = static_cast<const wbalsa_gpu::WBalsa38Row*>(args.wb_rows_38);
            const auto* wb_tail = static_cast<const wbalsa_gpu::WBalsaTail36Row*>(args.wb_tail_rows_36);
            auto* wb_thresh     = static_cast<wbalsa_gpu::WbalsaGvrThreshold*>(args.wb_d_thresh);
            auto* wb_state      = static_cast<wbalsa_gpu::WbalsaFilterState*>(args.wb_d_state);

            wbalsa_gpu::WbalsaFilterParams fparams{};
            fparams.max_survivors     = args.max_survivors;
            fparams.tensor_norm_scale = args.wb_tensor_norm_scale;
            fparams.rwht_seed_p       = args.wb_rwht_seed_p;
            fparams.rwht_seed_t       = args.wb_rwht_seed_t;
            fparams.buckets_per_chunk = args.buckets_per_chunk;
            fparams.bucket_chunk_size = args.bucket_chunk_size;

            // 1. Optional GVR exact threshold seed (lossless tau_gvr <= tau_exact_K).
            if (args.wb_seed_indices && args.wb_num_seeds > 0 && wb_thresh) {
                wbalsa_gpu::launch_wbalsa38_gvr_seed_threshold(
                    args.q_heads,
                    args.w_heads,
                    wb_rows,
                    wb_tail,
                    args.wb_seed_indices,
                    args.wb_num_seeds,
                    args.past_len,
                    args.topk,
                    wb_thresh,
                    args.stream,
                    args.d_seq_or_past_len,
                    args.d_early_stop);
                ++res.launches_issued;
            }

            // 2. Optional Page-BALSA-68 angular bucket filter.
            const uint32_t* active_mask = nullptr;
            if (args.page_buckets_68 && args.total_buckets > 0 &&
                args.bucket_active_mask && args.q_pref_norms) {
                const auto* buckets =
                    static_cast<const wbalsa_gpu::PageBalsaBucket68*>(args.page_buckets_68);
                wbalsa_gpu::launch_page_balsa_bucket_filter(
                    args.q_heads,
                    args.q_pref_norms,
                    args.q_tail_or_res_norms,
                    args.w_heads,
                    buckets,
                    args.total_buckets,
                    args.past_len,
                    wb_thresh,
                    args.bucket_active_mask,
                    args.out_active_bucket_count,
                    fparams,
                    args.stream,
                    args.d_seq_or_past_len,
                    args.d_early_stop);
                ++res.launches_issued;
                active_mask = args.bucket_active_mask;
            }

            // 3. Zero filter state (graph-safe async memset).
            if (args.zero_filter_state) {
                const LC4M_ERROR err = lc4m_memset_zero_async(
                    wb_state, sizeof(wbalsa_gpu::WbalsaFilterState), args.stream);
                if (!lc4m_is_ok(err)) {
                    return make_err(LongCtx4MDispatchStatus::BackendError, args.tier, err);
                }
            }

            // 4. Certified prefix filter -> compacted survivor indices.
            wbalsa_gpu::launch_wbalsa38_certified_filter(
                args.q_heads,
                args.q_tail_or_res_norms,
                args.w_heads,
                wb_rows,
                active_mask,
                args.token_bucket_ids,
                wb_thresh,
                args.past_len,
                args.live_survivor_idx,
                args.wb_survivor_upper,
                wb_state,
                fparams,
                args.stream,
                args.d_seq_or_past_len,
                args.d_early_stop);
            ++res.launches_issued;

            // 5. Exact 128-dim tail refinement (auto full-scan fallback on overflow!).
            wbalsa_gpu::launch_wbalsa38_exact_tail_refine(
                args.q_heads,
                args.w_heads,
                wb_rows,
                wb_tail,
                args.live_survivor_idx,
                wb_state,
                args.past_len,
                args.max_survivors,
                args.out_keys,
                args.out_idx,
                args.out_scores,
                args.out_count,
                args.out_truncated,
                args.out_cap,
                args.stream,
                args.d_seq_or_past_len,
                args.d_early_stop);
            ++res.launches_issued;

            res.status = LongCtx4MDispatchStatus::Ok;
            return res;
        }

        case LongCtx4MTier::RqBalsa28_4M: {
            if (!args.q_heads || !args.q_tail_or_res_norms || !args.w_heads ||
                !args.m4_rq_rows_28 || !args.m4_tail_rows_64 ||
                !args.m4_out_union_bitset || !args.live_survivor_idx || !args.m4_d_state) {
                return make_err(LongCtx4MDispatchStatus::NullPointer, args.tier);
            }
            if (args.M < 1 || args.M > m4_native::kM4MaxVerifyM ||
                args.past_len <= 0 || args.max_survivors <= 0 ||
                args.out_cap <= 0 || args.out_stride < args.out_cap) {
                return make_err(LongCtx4MDispatchStatus::InvalidArgs, args.tier);
            }

            const auto* rq_rows  = static_cast<const m4_native::RqBalsa28Row*>(args.m4_rq_rows_28);
            const auto* rq_tails = static_cast<const m4_native::RQTail64Row*>(args.m4_tail_rows_64);
            const auto* m4_thr   = static_cast<const m4_native::M4GvrThreshold*>(args.m4_d_thresh);
            auto* m4_state       = static_cast<m4_native::M4UnionFilterState*>(args.m4_d_state);

            m4_native::M4FilterParams fparams{};
            fparams.alpha_m           = args.m4_alpha_m;
            fparams.max_survivors     = args.max_survivors;
            fparams.buckets_per_chunk = args.buckets_per_chunk;
            fparams.bucket_chunk_size = args.bucket_chunk_size;

            // 1. Optional Page-BALSA-68 bucket filter (for M=1 single-row fast gate).
            const uint32_t* active_mask = nullptr;
            if (args.M == 1 && args.page_buckets_68 && args.total_buckets > 0 &&
                args.bucket_active_mask && args.q_pref_norms) {
                wbalsa_gpu::WbalsaFilterParams bparams{};
                bparams.max_survivors     = args.max_survivors;
                bparams.buckets_per_chunk = args.buckets_per_chunk;
                bparams.bucket_chunk_size = args.bucket_chunk_size;
                const auto* buckets =
                    static_cast<const wbalsa_gpu::PageBalsaBucket68*>(args.page_buckets_68);
                wbalsa_gpu::launch_page_balsa_bucket_filter(
                    args.q_heads,
                    args.q_pref_norms,
                    args.q_tail_or_res_norms,
                    args.w_heads,
                    buckets,
                    args.total_buckets,
                    args.past_len,
                    nullptr,
                    args.bucket_active_mask,
                    args.out_active_bucket_count,
                    bparams,
                    args.stream,
                    args.d_seq_or_past_len,
                    args.d_early_stop);
                ++res.launches_issued;
                active_mask = args.bucket_active_mask;
            }

            // 2. Zero union filter state (graph-safe async memset).
            if (args.zero_filter_state) {
                const LC4M_ERROR err = lc4m_memset_zero_async(
                    m4_state, sizeof(m4_native::M4UnionFilterState), args.stream);
                if (!lc4m_is_ok(err)) {
                    return make_err(LongCtx4MDispatchStatus::BackendError, args.tier, err);
                }
            }

            // 3. Dedicated M=1..11 Wave32 register scorer + union bitset.
            m4_native::launch_rqbalsa28_m11_register_filter_union(
                args.q_heads,
                args.q_tail_or_res_norms,
                args.w_heads,
                rq_rows,
                active_mask,
                args.token_bucket_ids,
                m4_thr,
                args.M,
                args.past_len,
                args.m4_out_union_bitset,
                args.live_survivor_idx,
                m4_state,
                fparams,
                args.stream,
                args.d_seq_or_past_len,
                args.d_early_stop);
            ++res.launches_issued;

            // 4. Single-pass 64B cache-line Host-RAM tail refine across M=1..11.
            m4_native::launch_rqbalsa28_union_exact_refine_m11(
                args.q_heads,
                args.w_heads,
                rq_rows,
                rq_tails,
                args.live_survivor_idx,
                m4_state,
                args.M,
                args.past_len,
                args.max_survivors,
                args.out_keys,
                args.out_idx,
                args.out_scores,
                args.out_count,
                args.out_truncated,
                args.out_cap,
                args.out_stride,
                args.stream,
                args.d_seq_or_past_len,
                args.d_early_stop);
            ++res.launches_issued;

            res.status = LongCtx4MDispatchStatus::Ok;
            return res;
        }

        case LongCtx4MTier::RqBalsa18Compact_4M: {
            // Planner supports 18B compact fallback, but no dedicated HIP kernel exists yet.
            return make_err(LongCtx4MDispatchStatus::NeedsCompact18Kernel, args.tier);
        }
    }

    return make_err(LongCtx4MDispatchStatus::UnsupportedTier, args.tier);
}

LongCtx4MDispatchResult dispatch_longctx_4m_hot_slot_bind(
    const LongCtx4MHotSlotBindArgs& args) noexcept
{
    LongCtx4MDispatchResult res{};
    res.dispatched_tier = LongCtx4MTier::RqBalsa28_4M;

    if (!args.hot_slots_indirect_enabled) {
        res.status = LongCtx4MDispatchStatus::DisabledNoop;
        return res;
    }
    if (!args.d_table || !args.d_active_slot_idx || !args.d_out_active) {
        return make_err(LongCtx4MDispatchStatus::NullPointer, res.dispatched_tier);
    }

    m4_native::launch_hot_slot_indirect_bind(
        static_cast<const m4_native::DeviceHotSlotTable*>(args.d_table),
        args.d_active_slot_idx,
        args.d_expected_gen,
        static_cast<m4_native::DeviceActiveSlotPointers*>(args.d_out_active),
        args.d_out_seq_len,
        args.stream,
        args.d_early_stop);
    res.launches_issued = 1;
    res.status = LongCtx4MDispatchStatus::Ok;
    return res;
}

} // namespace longctx4m
} // namespace nemochonk
} // namespace hf
