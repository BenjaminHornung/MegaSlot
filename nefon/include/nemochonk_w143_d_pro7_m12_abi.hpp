#pragma once

// ============================================================================
// Wave-143-D (INV-24A Part 1): Pro-VII Sidecar & IPC Client M=12 Zero-Tiling
// ABI Contract & Fail-Closed Handshake Guard.
//
// Zero external dependencies (no <regex>, no HIP/CUDA runtime).
// Single source of truth: derives directly from pro7_ipc_protocol.hpp.
// ============================================================================

#include "../pro7_sidecar/pro7_ipc_protocol.hpp"

#include <cstdint>

namespace hf::nemochonk::w143d {

namespace ps = hf::pro7_sidecar;

inline constexpr uint32_t kExpectedMaxDecodeM     = 12u;
inline constexpr uint32_t kExpectedShmAbiVer      = 2u;
inline constexpr uint64_t kExpectedQoSlotBytes    = 140ull * 1024ull; // 143,360 B
inline constexpr uint64_t kExpectedAppendSlabOff  = 0x008C5000ull;
inline constexpr uint64_t kExpectedM12ReqBytes    = 110784ull;        // 9,232 * 12
inline constexpr uint64_t kExpectedM12RspBytes    = 99072ull;         // 8,256 * 12
inline constexpr uint64_t kExpectedM12ReqSpare    = kExpectedQoSlotBytes - kExpectedM12ReqBytes; // 32,576 B
inline constexpr uint64_t kExpectedM12RspSpare    = kExpectedQoSlotBytes - kExpectedM12RspBytes; // 44,288 B

// Compile-time invariants locking the zero-layout-shift M=12 unlock.
static_assert(ps::kMaxDecodeM == kExpectedMaxDecodeM,
              "W143-D: kMaxDecodeM must be 12");
static_assert(ps::kShmAbiVer == kExpectedShmAbiVer,
              "W143-D: kShmAbiVer must be 2 to reject stale M=8 sidecars");
static_assert(ps::kShadowHeadMaxRows == kExpectedMaxDecodeM,
              "W143-D: kShadowHeadMaxRows must follow kMaxDecodeM == 12");
static_assert(ps::Pro7ShmLayout::kQoSlotBytes == kExpectedQoSlotBytes,
              "W143-D: kQoSlotBytes must remain 140 KiB (no SHM layout shift)");
static_assert(ps::Pro7ShmLayout::kAppendSlabOffset == kExpectedAppendSlabOff,
              "W143-D: kAppendSlabOffset must remain 0x008C5000");
static_assert(ps::decode_req_bytes(ps::kMaxDecodeM) == kExpectedM12ReqBytes,
              "W143-D: M=12 decode req bytes must be 110,784 B");
static_assert(ps::decode_rsp_bytes(ps::kMaxDecodeM) == kExpectedM12RspBytes,
              "W143-D: M=12 decode rsp bytes must be 99,072 B");
static_assert(ps::decode_req_bytes(ps::kMaxDecodeM) <= ps::Pro7ShmLayout::kQoSlotBytes,
              "W143-D: M=12 decode req must fit independently in 140 KiB cmd slot");
static_assert(ps::decode_rsp_bytes(ps::kMaxDecodeM) <= ps::Pro7ShmLayout::kQoSlotBytes,
              "W143-D: M=12 decode rsp must fit independently in 140 KiB rsp slot");
static_assert(kExpectedM12ReqSpare == 32576ull,
              "W143-D: M=12 decode req spare bytes must be 32,576 B");
static_assert(kExpectedM12RspSpare == 44288ull,
              "W143-D: M=12 decode rsp spare bytes must be 44,288 B");
// W146-B (N96-H39B): additive DsaDecodeSlotwise=19 (256 B header + up to 12 query rows)
static_assert(ps::kPro7MaxOpcode >= 19u,
              "W146-B/W150-B: kPro7MaxOpcode must include DsaDecodeSlotwise = 19 (and DiffCacheKvRefresh = 20)");
static_assert(sizeof(ps::Pro7SlotwiseHdr) == 256u && alignof(ps::Pro7SlotwiseHdr) == 64u,
              "W146-B: Pro7SlotwiseHdr must be 256 B, 64 B aligned");
static_assert(ps::slotwise_req_bytes(ps::kMaxDecodeM) == 111040ull,
              "W146-B: R=12 slotwise req must be 111,040 B");
static_assert(ps::slotwise_rsp_bytes(ps::kMaxDecodeM) == 99072ull,
              "W146-B: R=12 slotwise rsp must be 99,072 B");
static_assert(ps::slotwise_req_bytes(ps::kMaxDecodeM) <= ps::Pro7ShmLayout::kQoSlotBytes,
              "W146-B: R=12 slotwise req must fit in 140 KiB cmd slot");
static_assert(ps::slotwise_rsp_bytes(ps::kMaxDecodeM) <= ps::Pro7ShmLayout::kQoSlotBytes,
              "W146-B: R=12 slotwise rsp must fit in 140 KiB rsp slot");

// Separate cmd/rsp slabs: a single M=12 RPC never needs req+rsp simultaneously.
[[nodiscard]] constexpr bool decode_fits_separate_qo_slot(uint32_t m) noexcept {
    return m > 0u && m <= ps::kMaxDecodeM &&
           ps::decode_req_bytes(m) <= ps::Pro7ShmLayout::kQoSlotBytes &&
           ps::decode_rsp_bytes(m) <= ps::Pro7ShmLayout::kQoSlotBytes;
}

[[nodiscard]] constexpr bool slotwise_fits_separate_qo_slot(uint32_t r) noexcept {
    return r > 0u && r <= ps::kMaxDecodeM &&
           ps::slotwise_req_bytes(r) <= ps::Pro7ShmLayout::kQoSlotBytes &&
           ps::slotwise_rsp_bytes(r) <= ps::Pro7ShmLayout::kQoSlotBytes;
}

// Single-pass kernel dispatch count matches pro7_dsa_kernels_gfx906.cu:3198.
[[nodiscard]] constexpr uint32_t decode_rpc_iters(uint32_t total_m) noexcept {
    return (total_m + ps::kMaxDecodeM - 1u) / ps::kMaxDecodeM;
}

// Maximum M whose FP32 repo_slab_scan response fits inside a single 140 KiB slot.
// Note: repo_slab_scan_rsp_bytes(m) = 16,448 * m -> max slot M is 8 (131,584 B <= 143,360 B),
// while M=9..12 (148,032..197,376 B) are fail-closed by validate_repo_slab_scan(..., kQoSlotBytes, ...).
[[nodiscard]] constexpr uint64_t align_up_constexpr(uint64_t v, uint64_t a) noexcept {
    return (a == 0ull) ? v : ((v + a - 1ull) / a) * a;
}

[[nodiscard]] constexpr uint32_t repo_slab_scan_max_slot_m() noexcept {
    uint32_t best = 0u;
    for (uint32_t m = 1u; m <= ps::kMaxDecodeM; ++m) {
        const uint64_t req = sizeof(ps::Pro7LiveMemAttnReqHdr) +
                             uint64_t{ps::kLiveMemMaxTopKCards} * sizeof(ps::Pro7LiveMemCardSpan) +
                             sizeof(ps::Pro7BcbdTombstoneOverlay) +
                             ps::decode_req_bytes(m);
        const uint64_t rsp = uint64_t{m} * ps::kQHeads * ps::kHeadDim * sizeof(float) +
                             ps::decode_lse_bytes(m);
        if (req <= ps::Pro7ShmLayout::kQoSlotBytes && rsp <= ps::Pro7ShmLayout::kQoSlotBytes) {
            best = m;
        }
    }
    return best;
}
static_assert(repo_slab_scan_max_slot_m() == 8u,
              "W143-D: FP32 repo_slab_scan fits in 140 KiB slot only up to M=8");

// ShadowHead slot check for a given (n_rows, hidden_dim, candidate_k, flags).
[[nodiscard]] constexpr bool shadowhead_fits_qo_slot(
    uint32_t n_rows, uint32_t hidden_dim, uint32_t candidate_k, uint32_t flags) noexcept
{
    if (n_rows == 0u || n_rows > ps::kShadowHeadMaxRows) return false;
    const uint64_t h_b = align_up_constexpr(uint64_t{n_rows} * hidden_dim * sizeof(uint16_t), 64ull);
    const uint64_t id_b = align_up_constexpr(uint64_t{n_rows} * candidate_k * sizeof(uint32_t), 64ull);
    const uint64_t ex_b = ((flags & ps::kShFlagHasExl3Logits) != 0u)
        ? align_up_constexpr(uint64_t{n_rows} * candidate_k * sizeof(float), 64ull) : 0ull;
    const uint64_t req = sizeof(ps::Pro7ShadowHeadReqHdr) + h_b + id_b + ex_b;
    const uint64_t l_b = ((flags & ps::kShFlagReturnLogits) != 0u)
        ? align_up_constexpr(uint64_t{n_rows} * candidate_k * sizeof(float), 64ull) : 0ull;
    const uint64_t rsp = sizeof(ps::Pro7ShadowHeadRspHdr) + l_b;
    return req <= ps::Pro7ShmLayout::kQoSlotBytes && rsp <= ps::Pro7ShmLayout::kQoSlotBytes;
}

// Fail-closed SHM header ABI check (rejects stale v1 M=8 sidecars or future unknown versions).
[[nodiscard]] inline bool verify_shm_header_abi(const ps::Pro7ShmHeader& hdr) noexcept {
    return hdr.magic0 == ps::kShmMagic0 &&
           hdr.magic1 == ps::kShmMagic1 &&
           hdr.abi_ver == ps::kShmAbiVer &&
           hdr.arena_bytes > 0ull &&
           hdr.max_ctx > 0ull &&
           hdr.ready_flag.load(std::memory_order_acquire) != 0u &&
           hdr.shutdown_flag.load(std::memory_order_acquire) == 0u;
}

// 60-CTA Vega20 split geometry check for M in [1..12].
[[nodiscard]] constexpr uint32_t mqa_splits_per_row(uint32_t grid_ctas, uint32_t m) noexcept {
    return (m > 0u) ? (grid_ctas / m) : 0u;
}

[[nodiscard]] constexpr uint32_t mqa_active_ctas(uint32_t grid_ctas, uint32_t m) noexcept {
    return mqa_splits_per_row(grid_ctas, m) * m;
}

// Default 15,872 MiB workspace headroom check for d_scores + d_topk_stash at M=12.
[[nodiscard]] constexpr bool workspace_fits_m12(uint64_t max_tokens, uint64_t workspace_bytes) noexcept {
    const uint64_t scores_b = align_up_constexpr(
        max_tokens * uint64_t{ps::kMaxDecodeM} * sizeof(uint32_t), ps::kOffsetAlign);
    const uint64_t stash_b = align_up_constexpr(
        uint64_t{ps::kMaxPro7Slots} * ps::kDsaLayers * ps::kMaxDecodeM * ps::kMaxTopK * sizeof(int32_t),
        ps::kOffsetAlign);
    return (scores_b <= workspace_bytes) && (stash_b <= workspace_bytes - scores_b);
}

// Check d_hist layout safety: ghist[0..2] + counts[M*2] < thresh_buf = active_blocks - M.
[[nodiscard]] constexpr bool d_hist_no_overlap(uint32_t grid_ctas, uint32_t radix_bins, uint32_t max_m) noexcept {
    const uint64_t ghist_and_counts_end = 3ull * max_m * radix_bins + 2ull * max_m;
    const uint64_t thresh_start = 2ull * grid_ctas * radix_bins - max_m;
    return ghist_and_counts_end <= thresh_start;
}
static_assert(d_hist_no_overlap(60u, 2048u, ps::kMaxDecodeM),
              "W143-D: d_hist ghist+counts must not collide with thresh_buf/active_blocks");

} // namespace hf::nemochonk::w143d
