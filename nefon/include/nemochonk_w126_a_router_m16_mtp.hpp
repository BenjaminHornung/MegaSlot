#pragma once

// Wave-126A: N48 Stage-1 TVD=0 Router Fixes (root_row_mask + s_ids[256]),
//            M=16 Adaptive K=3 Batch-MTP (NEFON_B4_MTP_ADAPTIVE_K3), and
//            Batched Sparse MTP Drafting (NEFON_B4_MTP_SPARSE_BATCHED).
//
// Pure C++20 header (zero CUDA/HIP headers, zero external dependencies).
// Mirrors every GPU kernel / engine policy formula bit-for-bit so CPU-only
// ASan+UBSan tests can exhaustively verify invariants and fail-closed gates.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace hf::nemochonk::w126a {

// Each slot contributes one nonempty contiguous run. B distinct runs in the
// packed low two slot bits prove every boundary, even with truncated IDs.
constexpr bool prefix_key_covers_dk(bool prefix_only, uint32_t roots, uint64_t perm, int M, int B) noexcept {
    if (!prefix_only || roots || B != 4 || M < B || M > 16) return false;
    int runs = 0, prev = -1;
    for (int r = 0; r < M; ++r, perm >>= 4) {
        if (!(perm & 8u)) return false;
        const int slot = int(perm & 3u);
        runs += slot != prev;
        prev = slot;
    }
    return runs == B;
}

// ============================================================================
// Constants
// ============================================================================

inline constexpr uint32_t kDefaultSoloRootRowMask = 1u;
inline constexpr int      kFusedRouterMaxPairs    = 256; // covers M=16 * top_k=10 (160) & M=16 * 16 (256)
inline constexpr int      kMaxBatchSlots          = 8;
inline constexpr int      kMaxBatchSpecM          = 16;
inline constexpr int      kMinVerifyBufRowsForK3  = 16;
inline constexpr int      kAdaptiveK3GraphSlots   = 256;
inline constexpr int      kLegacyVerifyGraphSlots = 128;
inline constexpr float    kDefaultK3ProbTau       = 0.60f;
inline constexpr float    kDraftTauCutoff         = 0.9999f;

// LDS sizing audit for gfx1100 (64 KiB/CU = 65536 B):
//   w81_router_topk_and_moe_plan_kernel:
//     s_ids[256] + s_uniq_e[256] + s_uniq_cnt[256] + s_uniq_pairs[256][8] + s_num_u
inline constexpr int    kExl3GrpMaxM              = 8;
inline constexpr size_t kGfx1100LdsBudgetBytes    = 65536u;
inline constexpr size_t kFusedRouterLdsBytes =
    static_cast<size_t>(kFusedRouterMaxPairs) * (3u + static_cast<size_t>(kExl3GrpMaxM)) * sizeof(int32_t) +
    sizeof(int32_t); // 11,268 B (~11.0 KiB)
inline constexpr size_t kFusedRouterWssLdsBytes =
    kFusedRouterLdsBytes +
    static_cast<size_t>(kFusedRouterMaxPairs) * (2u * sizeof(float) + sizeof(uint8_t)); // 13,572 B (~13.25 KiB)

static_assert(kFusedRouterMaxPairs >= kMaxBatchSpecM * 10,
              "Fused router LDS must cover M=16 * top_k=10 = 160 pairs");
static_assert(kFusedRouterLdsBytes < kGfx1100LdsBudgetBytes / 4u,
              "Fused router LDS must fit comfortably inside 64 KiB/WGP (<= 16 KiB)");
static_assert(kFusedRouterWssLdsBytes < kGfx1100LdsBudgetBytes / 4u,
              "Fused WSS router LDS must fit comfortably inside 64 KiB/WGP (<= 16 KiB)");

// ============================================================================
// Item 1: N48 Stage-1 Bug A (TVD=0 root_row_mask across all 5 router sites)
// ============================================================================

// Exact kernel predicate shared by all 5 router kernels:
//   is_draft_row = (m < 32 ? (((root_row_mask >> m) & 1u) == 0u) : true) && (topk_tau_draft < 0.9999f)
[[nodiscard]] constexpr bool router_row_is_draft(
    int m,
    uint32_t root_row_mask,
    float topk_tau_draft) noexcept
{
    if (m < 0) return false;
    const bool not_root = (m < 32) ? (((root_row_mask >> static_cast<unsigned>(m)) & 1u) == 0u) : true;
    return not_root && (topk_tau_draft < kDraftTauCutoff);
}

// True iff at least one row in [0, M) is a non-root (draft) row under root_row_mask.
// Used by all 4 host router launchers to decide whether moe_topk_tau_draft triggers KDOWN.
[[nodiscard]] constexpr bool router_has_any_draft_row(int M, uint32_t root_row_mask) noexcept
{
    if (M <= 0) return false;
    if (M >= 32) return true;
    const uint32_t all_m = (1u << static_cast<unsigned>(M)) - 1u;
    return (root_row_mask & all_m) != all_m;
}

// Build root_row_mask from explicit slot row offsets (uncompacted batch verify packet).
// Sets bit (1u << row_off[b]) for each valid slot offset in [0, min(M, 32)).
[[nodiscard]] constexpr uint32_t compute_batch_root_row_mask(
    const int32_t* row_off,
    int B,
    int M) noexcept
{
    if (row_off == nullptr || B <= 0 || M <= 0) return kDefaultSoloRootRowMask;
    uint32_t mask = 0u;
    const int lim = (M < 32) ? M : 32;
    for (int b = 0; b < B; ++b) {
        const int ro = row_off[b];
        if (ro >= 0 && ro < lim) {
            mask |= (1u << static_cast<unsigned>(ro));
        }
    }
    return (mask != 0u) ? mask : kDefaultSoloRootRowMask;
}

// Build root_row_mask directly from BatchDecodePacket::row_k_idx[0..M-1].
// Exact for ALL batch packet shapes:
//   - Uncompacted batch verify: row_k_idx[m] == 0 iff m == row_off[b]
//   - Compacted W125-B1 V4 pair (b4_pair_compact_.active): h_batch_pkt_compact_.row_k_idx[m] == 0
//     iff compacted row m is the root row of a hard slot
//   - Plain batch decode (dk == 0): row_k_idx[0..B-1] are all 0 -> mask = (1u << B) - 1u
[[nodiscard]] constexpr uint32_t compute_root_row_mask_from_row_k(
    const int32_t* row_k_idx,
    int M) noexcept
{
    if (row_k_idx == nullptr || M <= 0) return kDefaultSoloRootRowMask;
    uint32_t mask = 0u;
    const int lim = (M < 32) ? M : 32;
    for (int m = 0; m < lim; ++m) {
        if (row_k_idx[m] == 0) {
            mask |= (1u << static_cast<unsigned>(m));
        }
    }
    return (mask != 0u) ? mask : kDefaultSoloRootRowMask;
}

// Build root_row_mask for a W125-B1 compacted packet from original row_off[] and per-slot hard_rows[].
[[nodiscard]] constexpr uint32_t compute_compacted_root_row_mask(
    const int32_t* orig_row_off,
    const int32_t* hard_rows,
    int B,
    int M_full) noexcept
{
    if (orig_row_off == nullptr || hard_rows == nullptr || B <= 0 || M_full <= 0) {
        return kDefaultSoloRootRowMask;
    }
    uint32_t mask = 0u;
    int compacted_off = 0;
    for (int b = 0; b < B; ++b) {
        int rows = hard_rows[b];
        if (rows <= 0) continue;
        const int ro = orig_row_off[b];
        if (ro < 0 || ro >= M_full) continue;
        const int next = (b + 1 < B) ? orig_row_off[b + 1] : M_full;
        const int span = (next > ro) ? (next - ro) : 0;
        const int tail = M_full - ro;
        if (rows > span) rows = span;
        if (rows > tail) rows = tail;
        if (rows <= 0) continue;
        if (compacted_off < 32) {
            mask |= (1u << static_cast<unsigned>(compacted_off));
        }
        compacted_off += rows;
    }
    return (mask != 0u) ? mask : kDefaultSoloRootRowMask;
}

// Plain non-speculative batch decode (B slots, 1 root row per slot).
[[nodiscard]] constexpr uint32_t compute_batch_decode_root_row_mask(int B) noexcept
{
    if (B <= 0) return kDefaultSoloRootRowMask;
    if (B >= 32) return 0xFFFFFFFFu;
    return (1u << static_cast<unsigned>(B)) - 1u;
}

// Graph-key helper: only bake root_row_mask into BatchVerifyGraphKey when topk_tau_draft < 0.9999f
// so default production (topk_tau_draft == 1.0f) incurs ZERO extra graph captures.
[[nodiscard]] constexpr uint32_t router_root_mask_graph_key(
    uint32_t root_row_mask,
    float topk_tau_draft) noexcept
{
    return (topk_tau_draft < kDraftTauCutoff) ? root_row_mask : 0u;
}

// ============================================================================
// Item 2: Fused 1-CTA Router Pair Cap & CPU Grouping Reference (256 pairs)
// ============================================================================

[[nodiscard]] constexpr int fused_router_max_plan_pairs(bool b4_hybrid_w100) noexcept
{
    return b4_hybrid_w100 ? kFusedRouterMaxPairs : 128;
}

[[nodiscard]] constexpr bool fused_router_pairs_supported(int M, int top_k, bool b4_hybrid_w100) noexcept
{
    if (M < 2 || top_k <= 0 || top_k > 16) return false;
    const int max_m = b4_hybrid_w100 ? kMaxBatchSpecM : 8;
    if (M > max_m) return false;
    const int total_pairs = M * top_k;
    return total_pairs > 0 && total_pairs <= fused_router_max_plan_pairs(b4_hybrid_w100);
}

// ============================================================================
// Item 3: NEFON_B4_MTP_ADAPTIVE_K3 (M=16 Invariants, Gating & 256-Slot Cache)
// ============================================================================

[[nodiscard]] inline float parse_k3_prob_tau(const char* env_str) noexcept
{
    if (env_str == nullptr || env_str[0] == '\0') return kDefaultK3ProbTau;
    char* end = nullptr;
    const float v = std::strtof(env_str, &end);
    if (end == env_str || !std::isfinite(v)) return kDefaultK3ProbTau;
    return std::clamp(v, 0.0f, 1.0f);
}

// Effective requested batch-MTP K at engine init:
//   - Flag OFF: returns req_k_env unchanged (bit-identical to 903f5d1).
//   - Flag ON:  if req_k_env == 2 and max_batch_slots <= 4 (so 4*(3+1) == 16 <= MAX_BATCH_SPEC_M),
//               promotes capacity to K=3 so adaptive gating can promote confident slots to K=3.
//               If req_k_env is 0, 1, or 3, preserves req_k_env.
[[nodiscard]] constexpr int resolve_effective_batch_mtp_req_k(
    int req_k_env,
    int max_batch_slots,
    bool adaptive_k3_enabled) noexcept
{
    const int k = std::clamp(req_k_env, 0, 3);
    if (!adaptive_k3_enabled) return k;
    if (k == 2 && max_batch_slots >= 2 && max_batch_slots <= 4) return 3;
    return k;
}

// Auto-raise verify_buf_rows_ >= 16 when batch_mtp_max_k >= 3 or adaptive K=3 is enabled.
// When flag is OFF and req_bmtp_k < 3, returns base_verify_buf_rows unchanged.
[[nodiscard]] constexpr int resolve_verify_buf_rows_for_bmtp(
    int base_verify_buf_rows,
    bool enable_spec_verify,
    int max_batch_slots,
    int req_bmtp_k,
    bool adaptive_k3_enabled,
    int max_spec_k_plus_1) noexcept
{
    if (!enable_spec_verify || max_batch_slots <= 1) return base_verify_buf_rows;
    if (req_bmtp_k < 3 && !adaptive_k3_enabled) return base_verify_buf_rows;
    const int eff_k = (req_bmtp_k >= 3) ? req_bmtp_k : 3;
    const int needed = std::max(kMinVerifyBufRowsForK3, max_batch_slots * (eff_k + 1));
    const int capped = std::min(max_spec_k_plus_1, needed);
    return std::max(base_verify_buf_rows, capped);
}

// Batch verify graph cache capacity: 256 when adaptive K=3 enabled (prevents eviction thrash
// across ragged K=2/K=3 slot_dk shapes), 128 legacy default, 1 when use_graph_cache == false.
[[nodiscard]] constexpr int resolve_batch_verify_graph_cache_cap(
    bool use_graph_cache,
    bool adaptive_k3_enabled) noexcept
{
    if (!use_graph_cache) return 1;
    return adaptive_k3_enabled ? kAdaptiveK3GraphSlots : kLegacyVerifyGraphSlots;
}

// Per-slot adaptive K=3 decision.
struct AdaptiveK3SlotDecision {
    int  want_k   = 0;
    bool promoted = false; // slot wanted >= 3 and prev draft prob >= tau_k3 -> kept 3
    bool held_k2  = false; // slot wanted >= 3 and prev draft prob < tau_k3 (or invalid) -> held at 2
};

[[nodiscard]] inline AdaptiveK3SlotDecision resolve_adaptive_k3_slot_k(
    int base_want_k,
    bool adaptive_k3_enabled,
    bool prev_prob_valid,
    float prev_draft_prob,
    float tau_k3) noexcept
{
    AdaptiveK3SlotDecision out{};
    out.want_k = base_want_k;
    if (!adaptive_k3_enabled || base_want_k < 3) {
        return out;
    }
    const float clamped_tau = std::isfinite(tau_k3) ? std::clamp(tau_k3, 0.0f, 1.0f) : kDefaultK3ProbTau;
    if (prev_prob_valid && std::isfinite(prev_draft_prob) && prev_draft_prob >= clamped_tau) {
        out.want_k = base_want_k;
        out.promoted = true;
    } else {
        out.want_k = 2;
        out.held_k2 = true;
    }
    return out;
}

// Comprehensive M=16 buffer/kernel invariant audit for B=4 K=3.
struct M16InvariantInput {
    int    batch_mtp_max_spec_m      = 0;
    int    batch_mtp_max_k           = 0;
    int    verify_buf_rows           = 0;
    int    max_chunk                 = 0;
    bool   has_batch_verify_logits   = false; // true if verify_buf_rows >= M OR d_batch_verify_logits_ != nullptr
    bool   has_batch_verify_hiddens  = false; // true if verify_buf_rows >= M OR d_batch_verify_hiddens_ != nullptr
    int    num_gdp_layers            = 0;
    int    gdp_delta_max_drafts      = 0;     // must be >= 12 for B=4, K=3
    bool   v4_speed_enabled          = false;
    int    v4_speed_row_cap          = 0;
    bool   v4_loop_enabled           = false;
    int    v4_scratch_rows           = 0;
    bool   b4_ctrl_required          = false; // true when per_row_specdepth or kv_stash enabled
    bool   b4_ctrl_layout_valid      = false;
    int    b4_ctrl_max_rows          = 0;     // must be >= 16
    bool   b4_kv_stash_required      = false;
    int    b4_kv_stash_rows_cap      = 0;     // must be >= 16
    size_t wide_splitk_dynamic_bytes = 0;     // must be >= 16 * 768 * 2 = 24576 B and <= 32768 - 512
};

struct M16InvariantReport {
    bool        ok          = true;
    const char* fail_reason = "";
};

[[nodiscard]] constexpr M16InvariantReport validate_m16_invariants(const M16InvariantInput& in) noexcept
{
    const int req_m = (in.batch_mtp_max_spec_m > 0) ? in.batch_mtp_max_spec_m : kMaxBatchSpecM;
    if (req_m > kMaxBatchSpecM) {
        return {false, "batch_mtp_max_spec_m_gt_16"};
    }
    if (in.max_chunk < req_m) {
        return {false, "max_chunk_lt_16"};
    }
    if (in.verify_buf_rows < req_m && (!in.has_batch_verify_logits || !in.has_batch_verify_hiddens)) {
        return {false, "verify_logits_or_hiddens_short"};
    }
    // Ragged B=2 needs 2 roots + 8 drafts. B=3 and B=4 both need 12 drafts.
    const int required_drafts = (in.batch_mtp_max_k == 4 && req_m == 10) ? 8 : 12;
    if (in.num_gdp_layers > 0 && in.batch_mtp_max_k >= 3 && in.gdp_delta_max_drafts < required_drafts) {
        if (required_drafts == 8) return {false, "gdp_delta_max_drafts_lt_8"};
        return {false, "gdp_delta_max_drafts_lt_12"};
    }
    if (in.v4_speed_enabled && in.v4_speed_row_cap < req_m) {
        return {false, "v4_speed_row_cap_lt_16"};
    }
    if (in.v4_loop_enabled && in.v4_scratch_rows < req_m) {
        return {false, "v4_scratch_rows_lt_16"};
    }
    if (in.b4_ctrl_required && (!in.b4_ctrl_layout_valid || in.b4_ctrl_max_rows < req_m)) {
        return {false, "b4_ctrl_layout_not_m16_ready"};
    }
    if (in.b4_kv_stash_required && in.b4_kv_stash_rows_cap < req_m) {
        return {false, "b4_kv_stash_rows_cap_lt_16"};
    }
    // EXL3 routed_up / W84 LoRA (in_features=768, M=16, FP16 -> 24,576 B <= kWideSplitKDynamicBytes <= 32,256 B)
    constexpr size_t kMinW84M16SmemBytes = static_cast<size_t>(kMaxBatchSpecM) * 768u * sizeof(uint16_t);
    if (in.wide_splitk_dynamic_bytes < kMinW84M16SmemBytes ||
        in.wide_splitk_dynamic_bytes > 32256u) {
        return {false, "wide_splitk_dynamic_bytes_invalid"};
    }
    return {true, ""};
}

// ============================================================================
// Item 4: NEFON_B4_MTP_SPARSE_BATCHED (Batched Sparse MTP Indexer + MQA)
// ============================================================================

enum class MtpSparseBatchedMode : uint8_t {
    LegacyPerSlot       = 0, // flag OFF or ineligible -> untouched serial loop
    BatchedDigRemapAndMqa = 1, // iso_dig_active && W <= topk_cap: 1 batch remap (stride=eff_mqa_topk) + 1 batch MQA
    BatchedDigRemapOnly = 2, // iso_dig_active && W > topk_cap: per-slot scorer + 1 batch remap (stride=topk_cap) + existing batch MQA
};

struct MtpSparseBatchedInput {
    bool flag_enabled       = false;
    bool use_sparse_mqa     = false;
    bool disjoint_slot_mode = false;
    bool iso_dig_active     = false;
    int  n_act              = 0;
    int  mtp_slot_cap_eff   = 0;
    int  topk_cap           = 0;
    int  eff_mqa_topk       = 0;
    bool has_row_last_pos   = false;
    bool has_row_lens       = false;
    bool has_prefix_lens    = false;
    bool has_slot_phys_base = false;
};

struct MtpSparseBatchedPlan {
    MtpSparseBatchedMode mode          = MtpSparseBatchedMode::LegacyPerSlot;
    int                  topk_stride   = 0;
    bool                 batch_mqa     = false;
    bool                 batch_remap   = false;
    bool                 record_fallback = false;
};

[[nodiscard]] constexpr MtpSparseBatchedPlan resolve_mtp_sparse_batched_plan(
    const MtpSparseBatchedInput& in) noexcept
{
    MtpSparseBatchedPlan out{};
    if (!in.flag_enabled || !in.use_sparse_mqa || (!in.disjoint_slot_mode && !in.iso_dig_active)) {
        return out;
    }
    const bool ptrs_ok =
        in.has_row_last_pos && in.has_row_lens && in.has_prefix_lens && in.has_slot_phys_base;
    if (in.n_act < 2 || in.n_act > kMaxBatchSlots || in.topk_cap <= 0 || in.mtp_slot_cap_eff <= 0 || !ptrs_ok) {
        out.record_fallback = true;
        return out;
    }
    if (in.iso_dig_active && in.mtp_slot_cap_eff <= in.topk_cap) {
        if (in.eff_mqa_topk > 0 && in.eff_mqa_topk <= in.topk_cap) {
            out.mode = MtpSparseBatchedMode::BatchedDigRemapAndMqa;
            out.topk_stride = in.eff_mqa_topk;
            out.batch_remap = true;
            out.batch_mqa = true;
            return out;
        }
        out.record_fallback = true;
        return out;
    }
    if (in.iso_dig_active && in.mtp_slot_cap_eff > in.topk_cap) {
        out.mode = MtpSparseBatchedMode::BatchedDigRemapOnly;
        out.topk_stride = in.topk_cap;
        out.batch_remap = true;
        out.batch_mqa = false; // MQA already uses StandardBatched (M=n_act, topk_cap)
        return out;
    }
    // Non-DIG disjoint_slot_mode: per-slot slice pointers in scorer; fail closed to legacy scorer loop.
    out.record_fallback = true;
    return out;
}

// Pure CPU reference for nemochonk_remap_mtp_dig_topk_batch_kernel (row sb in 0..n_act-1).
// Guarantees bit-identity with single-row nemochonk_remap_mtp_dig_topk_kernel + dsa_idx_dense_counts_kernel.
inline void cpu_ref_remap_mtp_dig_topk_row(
    int base,
    int row_last_pos,
    int32_t* topk_row,
    int32_t& topk_count,
    int cap,
    int topk_cap,
    int row_topk_stride,
    bool kv_is_ring,
    int sink_slots,
    int guard_slots,
    int floor_pos = 0) noexcept
{
    if (cap <= 0 || topk_cap <= 0 || row_topk_stride <= 0 || topk_row == nullptr) return;
    if (base < 0) return;
    const int s = (sink_slots > 0 && sink_slots < cap) ? sink_slots : 0;
    const int ring = cap - s;
    const int eff_guard = (kv_is_ring && guard_slots > 0 && guard_slots < ring) ? guard_slots : 0;

    if (cap <= topk_cap) {
        if (floor_pos <= 0 && base < cap - eff_guard) {
            topk_count = row_last_pos + 1;
            return;
        }
        const int base_u = (base >= s) ? ((base - s) % ring) : 0;
        int s_lo = 0;
        int s_cnt = s;
        int valid_ring = ring - eff_guard;
        int ring_lo_log = s;
        if (floor_pos > 0) {
            s_lo = (floor_pos < s) ? floor_pos : s;
            const int s_hi = (base + 1 < s) ? (base + 1) : s;
            s_cnt = (s_hi > s_lo) ? (s_hi - s_lo) : 0;
            ring_lo_log = (floor_pos > s) ? floor_pos : s;
            const int avail_ring = (base >= ring_lo_log) ? (base - ring_lo_log + 1) : 0;
            if (avail_ring < valid_ring) valid_ring = avail_ring;
        }
        const int total_valid = s_cnt + valid_ring;
        const int lim = std::min(topk_cap, row_topk_stride);
        const int out_n = (total_valid < lim) ? total_valid : lim;
        for (int i = 0; i < out_n; ++i) {
            if (i < s_cnt) {
                topk_row[i] = s_lo + i;
            } else {
                const int ri = i - s_cnt;
                if (kv_is_ring) {
                    int u = base_u - ri;
                    if (u < 0) u += ring;
                    topk_row[i] = s + u;
                } else {
                    const int mapped = base - ri;
                    topk_row[i] = (mapped >= ring_lo_log) ? mapped : -1;
                }
            }
        }
        topk_count = out_n;
        return;
    }

    if (floor_pos <= 0 && base < cap - eff_guard) return;
    const int n = std::clamp(topk_count, 0, std::min(topk_cap, row_topk_stride));
    const int base_u = (base >= s) ? ((base - s) % ring) : 0;
    for (int i = 0; i < n; ++i) {
        const int slot = topk_row[i];
        if (slot < 0 || slot >= cap || slot > base) {
            topk_row[i] = -1;
        } else if (slot < s) {
            topk_row[i] = (floor_pos > 0 && slot < floor_pos) ? -1 : slot;
        } else {
            const int u = slot - s;
            int fwd = u - base_u;
            if (fwd < 0) fwd += ring;
            int diff = base_u - u;
            if (diff < 0) diff += ring;
            const int mapped = base - diff;
            if ((eff_guard > 0 && base + eff_guard >= cap && fwd >= 1 && fwd <= eff_guard) ||
                (floor_pos > 0 && (mapped < s || mapped < floor_pos || mapped > base))) {
                topk_row[i] = -1;
            } else if (kv_is_ring) {
                topk_row[i] = slot;
            } else {
                topk_row[i] = (mapped >= s && mapped <= base) ? mapped : -1;
            }
        }
    }
}

} // namespace hf::nemochonk::w126a
