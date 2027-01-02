#pragma once

// ============================================================================
// Radeon Pro VII (gfx906, 16 GiB HBM2 / 15,872 MiB static arena)
// Standalone Pure-HIP Sidecar IPC Protocol, Arena Ledger, & Shared Formats
//
// 100% self-contained header-only C++20 (zero rocBLAS/hipBLAS/hipBLASLt,
// zero dependency on gfx1100 megaslot-serve headers).
// Compiles identically under g++ -std=c++20 and hipcc --offload-arch=gfx906.
// ============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__linux__) && !defined(__HIP_DEVICE_COMPILE__)
#include <sys/mman.h>
#endif

#if defined(__HIPCC__) || defined(__HIP__) || defined(__CUDACC__)
#define PRO7_HD __host__ __device__ inline
#else
#define PRO7_HD inline
#endif

namespace hf {
namespace pro7_sidecar {

// ---------------------------------------------------------------------------
// 1. Hardware, Model, & Arena Constants (Core v7.5-S + Pro VII gfx906)
// ---------------------------------------------------------------------------

inline constexpr uint64_t kMiB                = uint64_t{1} << 20;
inline constexpr uint64_t kGiB                = uint64_t{1} << 30;
inline constexpr uint64_t kArenaMiB           = 15872ull;
inline constexpr uint64_t kArenaBytes         = kArenaMiB * kMiB; // 16,642,998,272 B
inline constexpr uint64_t kWorkspaceBytes     = 512ull * kMiB;
inline constexpr uint64_t kHybTreeBytes       = 175426765ull;     // ceil((164.3 + 3.0) MiB)
inline constexpr uint64_t kOffsetAlign        = 256ull;
inline constexpr uint64_t kPageBytes          = 4096ull;
inline constexpr size_t   kCacheLine          = 64u;
inline constexpr uint64_t kTtmPageBytes       = 4096ull;
inline constexpr uint64_t kPinnedHeadroomBytes = kGiB;

// Hybrid Shortcut-EP2 k_pro=96 footprint from W93-R3 blueprint (3.535 GiB).
inline constexpr uint64_t kPro7HotExperts96Bytes = 3795677348ull; // round(3.535 * 2^30)
inline constexpr uint32_t kDefaultKProMax        = 512u;

// Core v7.5-S DSA NoPE geometry
inline constexpr uint32_t kDsaLayers          = 8u;
inline constexpr uint32_t kQHeads             = 16u;
inline constexpr uint32_t kKvHeads            = 1u;
inline constexpr uint32_t kHeadDim            = 256u;
inline constexpr uint32_t kIdxHeads           = 4u;
inline constexpr uint32_t kIdxDim             = 128u;
inline constexpr uint32_t kIdxGroupSize       = 32u;
inline constexpr uint32_t kIdxNumGroups       = kIdxDim / kIdxGroupSize; // 4
inline constexpr uint32_t kDefaultTopK        = 2048u;
inline constexpr uint32_t kMaxTopK            = 4096u;
inline constexpr uint32_t kMaxDecodeM         = 12u;
inline constexpr uint32_t kMaxPrefillChunkM   = 2048u;
inline constexpr uint32_t kBoxBlockSize       = 64u;
inline constexpr uint32_t kLayerAll           = 0xFFu;

// Exact per-token / per-block row sizes (per layer)
inline constexpr uint64_t kK4V2RowBytes       = 240ull; // 128B K4 + 64B V2 + 48B scales/pad (16B aligned)
inline constexpr uint64_t kIdxI4RowBytes      = 72ull;  // 64B INT4 nibbles + 8B 4xFP16 group scales (8B aligned)
inline constexpr uint64_t kBox64MetaBytes     = 8ull;   // Box64Meta8
inline constexpr uint64_t kBox64MinMaxBytes   = 128ull; // outward-quantized uint8 minmax[128]
inline constexpr uint64_t kBox64BlockBytes    = kBox64MetaBytes + kBox64MinMaxBytes; // 136 B/block/L
inline constexpr uint64_t kSkvDualRowBytes    = 576ull; // full K8V8 dual row
inline constexpr uint64_t kSkvResY1RowBytes   = 336ull; // 128B K4_lo + 192B V6_lo + 16B meta/scales
inline constexpr uint64_t kSkvIndexEntryBytes = 4ull;   // open-addressed uint32 slot (tok verified inside record)
inline constexpr uint64_t kSkvLoadFactor      = 2ull;   // 2x load factor
inline constexpr uint32_t kSkvMaxProbe        = 64u;    // W94-T1 P1-4: 64-probe linear window (<1e-15 fail @ 0.5 load)
inline constexpr uint64_t kSkvP02Denom        = 50ull;  // p_hi = 0.02 = 1/50

static_assert(kK4V2RowBytes + kIdxI4RowBytes == 312ull, "312 B/tok/L");
static_assert(kDsaLayers * (kK4V2RowBytes + kIdxI4RowBytes) == 2496ull, "2,496 B/tok across 8L");
static_assert(kK4V2RowBytes + kSkvResY1RowBytes == kSkvDualRowBytes, "240 + 336 == 576 B");

// Exact OCuLink wire bytes per layer for batch M
PRO7_HD constexpr uint64_t decode_q_attn_bytes(uint32_t m) noexcept {
    return uint64_t{m} * kQHeads * kHeadDim * sizeof(uint16_t); // 8,192 * M
}
PRO7_HD constexpr uint64_t decode_q_idx_bytes(uint32_t m) noexcept {
    return uint64_t{m} * kIdxHeads * kIdxDim * sizeof(uint16_t); // 1,024 * M
}
PRO7_HD constexpr uint64_t decode_w_proj_bytes(uint32_t m) noexcept {
    return uint64_t{m} * kIdxHeads * sizeof(float); // 16 * M
}
PRO7_HD constexpr uint64_t decode_req_bytes(uint32_t m) noexcept {
    return decode_q_attn_bytes(m) + decode_q_idx_bytes(m) + decode_w_proj_bytes(m); // 9,232 * M
}
PRO7_HD constexpr uint64_t decode_attn_out_bytes(uint32_t m) noexcept {
    return uint64_t{m} * kQHeads * kHeadDim * sizeof(uint16_t); // 8,192 * M
}
PRO7_HD constexpr uint64_t decode_lse_bytes(uint32_t m) noexcept {
    return uint64_t{m} * kQHeads * sizeof(float); // 64 * M
}
PRO7_HD constexpr uint64_t decode_rsp_bytes(uint32_t m) noexcept {
    return decode_attn_out_bytes(m) + decode_lse_bytes(m); // 8,256 * M
}
PRO7_HD constexpr uint64_t wire_bytes_per_layer(uint32_t m) noexcept {
    return decode_req_bytes(m) + decode_rsp_bytes(m); // 17,488 * M
}
PRO7_HD constexpr uint64_t wire_bytes_per_step(uint32_t m) noexcept {
    return uint64_t{kDsaLayers} * wire_bytes_per_layer(m);
}

// n7_5 Theorem U1: Shortcut-EP2 critical RTT threshold (microseconds).
// With W93-R3 M=4 defaults: t_hide=65 us, V/L / B_x = 76.19 us @ 750 GB/s (or derived via v_bytes),
// t_wire=2.09 us, t_sync=8 us, (B_x + B_p) / B_p.
// Spec values (@ M=4):
//   750 GB/s, T_sync=8 us -> 116.6 us
//   750 GB/s, T_sync=0 us -> 131.6 us
//   550 GB/s, T_sync=8 us -> 142.8 us
inline constexpr double shortcut_ep2_rtt_crit_us(
    double t_hide_us,
    double v_bytes,
    double bx_bytes_per_s,
    double bp_bytes_per_s,
    double t_wire_us,
    double t_sync_us) noexcept
{
    const double v_time_us = (v_bytes / bx_bytes_per_s) * 1.0e6;
    const double sync_term = t_sync_us * ((bx_bytes_per_s + bp_bytes_per_s) / bp_bytes_per_s);
    return t_hide_us + v_time_us - t_wire_us - sync_term;
}

inline constexpr double kRttCritM4Bx750Sync8Us = 116.6;
inline constexpr double kRttCritM4Bx750Sync0Us = 131.6;
inline constexpr double kRttCritM4Bx550Sync8Us = 142.8;

// ---------------------------------------------------------------------------
// 2. Opcodes, Flags, Status Codes, & 64 B Cacheline-Aligned Descriptors
// ---------------------------------------------------------------------------

enum class Pro7Opcode : uint16_t {
    Noop                = 0,
    AppendKvChunk       = 1, // APPEND_KV_CHUNK
    DsaDecodeStep       = 2, // DSA_DECODE_STEP (M in [1..12])
    DsaPrefillChunk     = 3, // DSA_PREFILL_CHUNK (M in [1..2048])
    ResetSeq            = 4, // RESET_SEQ (O(1) reset or truncate to past_len)
    PingRttBench        = 5, // PING_RTT_BENCH (doorbell + payload echo)
    Shutdown            = 6, // SHUTDOWN (clean persistent-kernel exit)
    Ep2LoadExpert       = 7, // separate EP2 channel, never accepted by validate_cmd
    Ep2RunLayer         = 8,
    // --- Wave-108A Append-Only Extensions (zero layout shift; kShmAbiVer bumped to 2 in W143-D for kMaxDecodeM=12) ---
    DsaDecodeRolmR2           = 9,  // ROLM Pass-2 / LEND donor qo=7 far-query (q_attn only, 0 indexer scan)
    DsaDecodeBatchSlots       = 10, // Batched B=1..4 disjoint multi-slot remote-DSA in 1 OCuLink RPC
    ConfigureSlots            = 11, // Partition 6.20M HBM2 into B in [1..4] disjoint Box64-aligned slots
    // --- Wave-109 Track C: Pro VII Asymmetric Brain Co-Processor (12..18, 0 collisions w/ 0..11) ---
    ShadowHeadSparse512       = 12, // SHADOWHEAD_SPARSE_512: Sparse Top-512 FP16 LM-Head verification (~25 us)
    ShadowHeadAsyncAlarm      = 13, // SHADOWHEAD_ASYNC_ALARM: Async FP16 entropy/KL alarm & optional sparse Top-K score
    Ttt20GroundedStep         = 14, // TTT20_GROUNDED_STEP: Grounded rank-16 FastWeights update (fail-closed when disabled)
    MultimodalDispatch        = 15, // MULTIMODAL_DISPATCH: Audio-Omni / Foveal Vision dispatch (fail-closed when disabled)
    FouB4BranchScoreAndDecide = 16, // FOU_B4_BRANCH_SCORE_AND_DECIDE: 74,048 B req / 256 B rsp, HARD_SELECT only, +0 B HBM2
    LiveMemKeyScan            = 17, // LIVEMEM_KEY_SCAN: Top-K card/chunk probe (d_key in {128,256}, BOS-strip enforced)
    LiveMemSidebandLse        = 18, // LIVEMEM_SIDEBAND_LSE: NoPE-DSA Online-LSE side-band attn (MemCards 3.0 + 5L Repo-KV Slab)
    // --- Wave-146-B (N96-H39B): Slotwise-Pro7 / Elastic-16 Coordinator (additive, zero ABI break) ---
    DsaDecodeSlotwise         = 19, // DSA_DECODE_SLOTWISE: 1..12 spilled query rows across slots in 1 RPC (Pro7SlotwiseHdr + decode_req)
    // --- Wave-150-B (H154): Diff-Cache-KV Selective Refresh (additive, zero ABI break) ---
    DiffCacheKvRefresh        = 20, // DIFF_CACHE_KV_REFRESH: dirty + capped 1-hop border span refresh (0xC000 flags)
};

inline constexpr uint16_t kPro7MaxOpcode = static_cast<uint16_t>(Pro7Opcode::DiffCacheKvRefresh);
static_assert(kPro7MaxOpcode == 20u, "Unified Pro7Opcode must cover contiguous 0..20");

enum class Pro7Status : uint32_t {
    Ok               = 0,
    BadDesc          = 1,
    OobSeq           = 2,
    OverflowFallback = 3,
    SkvFull          = 4,
    InternalErr      = 5,
};

inline constexpr uint32_t kPro7FlagEden           = 1u << 0;
inline constexpr uint32_t kPro7FlagSurpriseKv     = 1u << 1;
inline constexpr uint32_t kPro7FlagBox64          = 1u << 2;
inline constexpr uint32_t kPro7FlagHotPrefix      = 1u << 3;
inline constexpr uint32_t kPro7FlagEchoBytes      = 1u << 4;
inline constexpr uint32_t kPro7FlagCausal         = 1u << 5;
inline constexpr uint32_t kPro7FlagHasSkvRes      = 1u << 6;
inline constexpr uint32_t kPro7FlagDualK8v8       = 1u << 7;
inline constexpr uint32_t kPro7FlagQ12Udot8       = 1u << 8;  // Optional Q12 v_dot8_u32_u4 scan mode
// --- Wave-108A Append-Only Flags ---
inline constexpr uint32_t kPro7FlagStashTopk      = 1u << 9;  // Stash finalized top-K on Pro VII for ROLM/LEND reuse
inline constexpr uint32_t kPro7FlagMultiSlot      = 1u << 10; // Slot id encoded in (layer >> 8) & 0xFF
inline constexpr uint32_t kPro7FlagLendDonor      = 1u << 11; // DsaDecodeRolmR2 LEND far-query (filter tok < base + aux)
inline constexpr uint32_t kPro7FlagPrefillOffload = 1u << 12; // DsaPrefillChunk spilled-history offload with hot_prefix_end
inline constexpr uint32_t kPro7FlagCoherentAppend = 1u << 13; // internal mailbox only
// --- Wave-150-B (H154): Additive Diff-Cache-KV Flags (bits 14..15, verified free) ---
inline constexpr uint32_t kPro7FlagDiffDirty           = 1u << 14; // 0x4000u: dirty-token KV refresh
inline constexpr uint32_t kPro7FlagDiffBorder          = 1u << 15; // 0x8000u: capped 1-hop border expansion
inline constexpr uint32_t kPro7FlagDiffDirtyPlusBorder = kPro7FlagDiffDirty | kPro7FlagDiffBorder; // 0xC000u
inline constexpr uint32_t kPro7FlagDiffMask            = kPro7FlagDiffDirtyPlusBorder;
static_assert(kPro7FlagDiffDirty == 0x4000u && kPro7FlagDiffBorder == 0x8000u &&
              kPro7FlagDiffDirtyPlusBorder == 0xC000u,
              "W150-B: Dirty/Border flags must occupy free bits 14..15 (0xC000)");
static_assert((kPro7FlagDiffMask & kPro7FlagCoherentAppend) == 0u,
              "W150-B: Dirty/Border flags must not overlap existing flags");
inline constexpr uint32_t kAppendDmaThreshold = 8192u;
inline constexpr uint64_t kSmallAppendBytes = 64ull * kAppendDmaThreshold;

PRO7_HD uint64_t append_host_offset(uint64_t head, uint64_t offset, bool hybrid) noexcept {
    // Mailbox backpressure protects each small slot through GPU completion.
    return hybrid ? (head & 63ull) * kAppendDmaThreshold : offset;
}

// Sidecar capability bits advertised in Pro7ShmHeader::flags (bits 16..23; 0 on legacy sidecars).
inline constexpr uint32_t kPro7CapMultiSlot       = 1u << 16;
inline constexpr uint32_t kPro7CapRolmR2          = 1u << 17;
inline constexpr uint32_t kPro7CapPrefillOffload  = 1u << 18;
// --- Wave-109 Track C Capability Bits (ALL default OFF / opt-in; 0 B extra VRAM when disabled) ---
inline constexpr uint32_t kPro7CapShadowHead      = 1u << 19; // Op 12..13 P7-FP16-ShadowHead
inline constexpr uint32_t kPro7CapFouB4           = 1u << 20; // Op 16 FoU-B4 Branch Score & Decide (+0 B HBM2)
inline constexpr uint32_t kPro7CapLiveMem         = 1u << 21; // Op 17..18 P7-LiveMem / MemCards 3.0 / 5L Repo-KV Slab
inline constexpr uint32_t kPro7CapTtt20           = 1u << 22; // Op 14 P7-TTT-20 Grounded FastWeights
inline constexpr uint32_t kPro7CapMultimodal      = 1u << 23; // Op 15 P7-Audio-Omni / OpticPak Multimodal Dispatch
// W121-B: set only with --repo-slab-tokens N > 0. Without it a sidecar does not know the Op 17 control /
// Op 18 scan sub-modes, so a client MUST test this bit before using them (older clients ignore it).
inline constexpr uint32_t kPro7CapRepoSlab5L      = 1u << 24;
inline constexpr uint32_t kPro7CapIdleSleep       = 1u << 25; // pad_ready[0] is the relay futex
// W150-B (H154): advertised only when --enable-diffcache-kv or NEFON_PRO7_DIFFCACHE_KV_REFRESH=1
inline constexpr uint32_t kPro7CapDiffCacheKv     = 1u << 26; // Op 20 Diff-Cache-KV selective refresh
static_assert((kPro7FlagDiffMask & (kPro7CapMultiSlot - 1u)) == kPro7FlagDiffMask,
              "W150-B: Dirty/Border flags must stay below capability bits 16..26");
static_assert((kPro7CapDiffCacheKv & kPro7CapIdleSleep) == 0u,
              "W150-B: kPro7CapDiffCacheKv must not overlap existing capability bits");

// Multi-slot HBM2 partition constants & layer/slot packing helpers (slot 0 == legacy solo).
inline constexpr uint32_t kMaxPro7Slots           = 4u;
inline constexpr uint32_t kSlotAll                = 0xFFu;

PRO7_HD constexpr uint32_t pack_layer_slot(uint32_t layer, uint32_t slot_id) noexcept {
    return (layer & 0xFFu) | ((slot_id & 0xFFu) << 8);
}
PRO7_HD constexpr uint32_t unpack_layer(uint32_t layer_field) noexcept {
    return layer_field & 0xFFu;
}
PRO7_HD constexpr uint32_t unpack_slot(uint32_t layer_field, uint32_t flags) noexcept {
    return ((flags & kPro7FlagMultiSlot) != 0u) ? ((layer_field >> 8) & 0xFFu) : 0u;
}

// Disjoint HBM2 multi-slot arena partition planner.
// Aligns slot_stride down to kBoxBlockSize (64 tokens) when num_slots > 1 so every slot
// starts on an exact Box64 block (64 tok), pin_bitmap uint32 word (32 tok), K4V2 256B
// boundary (15,360 B), and IdxI4 256B boundary (4,608 B): 4 x 1,550,208 = 6,200,832 <= 6,201,031.
// Solo (num_slots == 1) preserves 100% of max_tokens (6,201,031) with slot_base(0) == 0.
struct Pro7SlotPartitionPlan {
    bool     ok                 = false;
    uint32_t num_slots          = 1u;
    uint64_t total_tokens       = 0ull;
    uint64_t slot_stride        = 0ull;
    uint64_t used_tokens        = 0ull;
    uint64_t blocks_per_slot    = 0ull;
    uint64_t pin_words_per_slot = 0ull;

    PRO7_HD uint64_t slot_base(uint32_t slot_id) const noexcept {
        return uint64_t{slot_id} * slot_stride;
    }
    PRO7_HD uint64_t slot_end(uint32_t slot_id) const noexcept {
        return (uint64_t{slot_id} + 1ull) * slot_stride;
    }
    PRO7_HD bool contains_rel_range(uint32_t slot_id, uint64_t rel_start, uint64_t count) const noexcept {
        if (!ok || slot_id >= num_slots) return false;
        if (rel_start > slot_stride || count > slot_stride - rel_start) return false;
        return slot_base(slot_id) + rel_start + count <= total_tokens;
    }
    PRO7_HD bool verify_disjoint() const noexcept {
        if (!ok || num_slots == 0u || num_slots > kMaxPro7Slots || slot_stride == 0ull) return false;
        if (used_tokens != uint64_t{num_slots} * slot_stride || used_tokens > total_tokens) return false;
        if (num_slots > 1u && (slot_stride % kBoxBlockSize) != 0ull) return false;
        for (uint32_t s = 1u; s < num_slots; ++s) {
            if (slot_base(s) < slot_end(s - 1u)) return false;
        }
        return true;
    }
    PRO7_HD static Pro7SlotPartitionPlan build(uint64_t max_tokens, uint32_t num_slots) noexcept {
        Pro7SlotPartitionPlan p{};
        p.total_tokens = max_tokens;
        if (max_tokens == 0ull || num_slots == 0u || num_slots > kMaxPro7Slots) return p;
        p.num_slots = num_slots;
        if (num_slots == 1u) {
            p.slot_stride = max_tokens;
            p.used_tokens = max_tokens;
            p.blocks_per_slot = (max_tokens + kBoxBlockSize - 1ull) / kBoxBlockSize;
            p.pin_words_per_slot = (max_tokens + 31ull) / 32ull;
            p.ok = true;
            return p;
        }
        const uint64_t raw = max_tokens / uint64_t{num_slots};
        const uint64_t aligned = (raw / kBoxBlockSize) * kBoxBlockSize;
        if (aligned == 0ull) return p;
        p.slot_stride = aligned;
        p.used_tokens = aligned * uint64_t{num_slots};
        p.blocks_per_slot = aligned / kBoxBlockSize;
        p.pin_words_per_slot = aligned / 32ull;
        p.ok = (p.used_tokens <= max_tokens);
        return p;
    }
};

// Packed multi-slot remote-DSA request header (128 B = 2 cache lines) placed at qo_slab + payload_offset
// for Pro7Opcode::DsaDecodeBatchSlots (followed immediately by q_attn[n_slots], q_idx[n_slots], w_proj[n_slots]).
struct alignas(16) Pro7BatchSlotEntry {
    uint32_t slot_id;        // [ 0.. 3] partition slot in [0..num_slots-1]
    uint32_t past_len;       // [ 4.. 7] slot-relative exclusive visible end (<= slot_stride)
    uint32_t hot_prefix_end; // [ 8..11] slot-relative hot prefix served on XTX (<= past_len)
    uint32_t topk;           // [12..15] per-slot topk in [1..kMaxTopK]
};
static_assert(sizeof(Pro7BatchSlotEntry) == 16u && alignof(Pro7BatchSlotEntry) == 16u);

struct alignas(64) Pro7BatchSlotsHdr {
    uint32_t           n_slots;                 // [ 0.. 3] 1..kMaxPro7Slots
    uint32_t           reserved[3];             // [ 4..15] 0
    Pro7BatchSlotEntry entries[kMaxPro7Slots];  // [16..79] 4 x 16 B = 64 B
    uint32_t           pad[12];                 // [80..127] pad to 128 B
};
static_assert(sizeof(Pro7BatchSlotsHdr) == 128u && alignof(Pro7BatchSlotsHdr) == 64u);
static_assert(std::is_trivially_copyable_v<Pro7BatchSlotsHdr>);

PRO7_HD constexpr uint64_t batch_slots_req_bytes(uint32_t n_slots) noexcept {
    return sizeof(Pro7BatchSlotsHdr) + decode_req_bytes(n_slots); // 128 + 9,232 * n_slots
}
PRO7_HD constexpr uint64_t batch_slots_rsp_bytes(uint32_t n_slots) noexcept {
    return decode_rsp_bytes(n_slots); // 8,256 * n_slots
}

// Wave-146-B (N96-H39B): Packed per-row multi-slot remote-DSA request header (256 B = 4 cache lines)
// placed at qo_slab + payload_offset for Pro7Opcode::DsaDecodeSlotwise (followed immediately by
// q_attn[n_rows], q_idx[n_rows], w_proj[n_rows]). Allows up to R=12 spilled query rows across
// slots in a single OCuLink RPC while XTX stays on Elastic-16 (M <= 16).
struct alignas(64) Pro7SlotwiseHdr {
    uint32_t           n_rows;                  // [  0..  3] 1..kMaxDecodeM (12)
    uint32_t           reserved[3];             // [  4.. 15] 0
    Pro7BatchSlotEntry entries[kMaxDecodeM];    // [ 16..207] 12 x 16 B = 192 B
    uint32_t           pad[12];                 // [208..255] 0 (pad to 256 B)
};
static_assert(sizeof(Pro7SlotwiseHdr) == 256u && alignof(Pro7SlotwiseHdr) == 64u,
              "Pro7SlotwiseHdr must be exactly 256 B, 64 B aligned");
static_assert(offsetof(Pro7SlotwiseHdr, entries) == 16u,
              "Pro7SlotwiseHdr::entries must align with Pro7BatchSlotsHdr::entries");
static_assert(std::is_trivially_copyable_v<Pro7SlotwiseHdr>);

PRO7_HD constexpr uint64_t slotwise_req_bytes(uint32_t n_rows) noexcept {
    return sizeof(Pro7SlotwiseHdr) + decode_req_bytes(n_rows); // 256 + 9,232 * n_rows
}
PRO7_HD constexpr uint64_t slotwise_rsp_bytes(uint32_t n_rows) noexcept {
    return decode_rsp_bytes(n_rows); // 8,256 * n_rows
}
static_assert(slotwise_req_bytes(kMaxDecodeM) == 111040ull,
              "DsaDecodeSlotwise R=12 req bytes must be 111,040 B");
static_assert(slotwise_rsp_bytes(kMaxDecodeM) == 99072ull,
              "DsaDecodeSlotwise R=12 rsp bytes must be 99,072 B");

PRO7_HD bool validate_slotwise_hdr(
    const Pro7SlotwiseHdr& hdr,
    uint32_t expected_rows,
    uint32_t num_slots,
    uint64_t slot_stride) noexcept
{
    if (expected_rows == 0u || expected_rows > kMaxDecodeM || hdr.n_rows != expected_rows) return false;
    if (hdr.reserved[0] != 0u || hdr.reserved[1] != 0u || hdr.reserved[2] != 0u) return false;
    for (uint32_t i = 0u; i < 12u; ++i) {
        if (hdr.pad[i] != 0u) return false;
    }
    for (uint32_t r = 0u; r < expected_rows; ++r) {
        const auto& e = hdr.entries[r];
        if (e.slot_id >= num_slots || uint64_t{e.past_len} > slot_stride ||
            e.hot_prefix_end > e.past_len || e.topk == 0u || e.topk > kMaxTopK) {
            return false;
        }
    }
    return true;
}

inline constexpr uint32_t kShmMagic0 = 0x5250534Du; // "MSPR"
inline constexpr uint32_t kShmMagic1 = 0x31563730u; // "07V1"
inline constexpr uint32_t kShmAbiVer = 2u; // W143-D: bumped 1 -> 2 for kMaxDecodeM 8 -> 12

// SplitMix64 hash over raw bytes (byte-order deterministic on little-endian x86_64/amdgcn).
PRO7_HD uint64_t splitmix64_mix(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

PRO7_HD uint64_t splitmix64_hash_56b(const void* data) noexcept {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = 0x50524F375F495043ULL; // "PRO7_IPC"
    for (size_t off = 0; off < 56u; off += 8u) {
        uint64_t w = 0;
        for (size_t b = 0; b < 8u; ++b) {
            w |= static_cast<uint64_t>(p[off + b]) << (b * 8u);
        }
        h = splitmix64_mix(h ^ w);
    }
    return h;
}

PRO7_HD uint64_t splitmix64_hash_bytes(const void* data, size_t nbytes) noexcept {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = 0x50524F375F53484DULL ^ static_cast<uint64_t>(nbytes);
    size_t off = 0;
    for (; off + 8u <= nbytes; off += 8u) {
        uint64_t w = 0;
        for (size_t b = 0; b < 8u; ++b) {
            w |= static_cast<uint64_t>(p[off + b]) << (b * 8u);
        }
        h = splitmix64_mix(h ^ w);
    }
    if (off < nbytes) {
        uint64_t tail = 0;
        for (size_t b = 0; off + b < nbytes; ++b) {
            tail |= static_cast<uint64_t>(p[off + b]) << (b * 8u);
        }
        h = splitmix64_mix(h ^ tail);
    }
    return h;
}

struct alignas(64) Pro7CmdDesc {
    uint64_t seq;            // [ 0.. 7] monotonic 1-based sequence id
    uint64_t payload_offset; // [ 8..15] byte offset into qo_slab (op 2,3,5) or append_slab (op 1), 64B aligned
    uint32_t payload_bytes;  // [16..19] validated fail-closed against slab_bytes
    uint32_t layer;          // [20..23] DSA layer [0..7] (or 0xFF for RESET/PING/SHUTDOWN)
    uint32_t step;           // [24..27] decode step or prefill chunk id
    uint32_t n_tokens;       // [28..31] M in [1..8] (op 2), chunk_len (op 1,3)
    uint32_t past_len;       // [32..35] op 1=dst_start, op 2/3=visible past_len, op 4=truncate_to
    uint32_t flags;          // [36..39] kPro7Flag*
    uint16_t opcode;         // [40..41] Pro7Opcode
    uint16_t topk;           // [42..43] 2048 (clamped [1..4096])
    uint32_t aux;            // [44..47] op 1=n_skv | op 2=hot_prefix_end | op 3=q_row_base | op 5=bench_tag
    uint64_t ts_host_ns;     // [48..55] CLOCK_MONOTONIC_RAW ns at XTX push
    uint64_t checksum;       // [56..63] splitmix64_hash_56b(bytes[0..55])
};
static_assert(sizeof(Pro7CmdDesc) == 64 && alignof(Pro7CmdDesc) == 64, "Pro7CmdDesc must be 64 B");
static_assert(std::is_trivially_copyable_v<Pro7CmdDesc> && std::is_trivially_destructible_v<Pro7CmdDesc>);
static_assert(offsetof(Pro7CmdDesc, checksum) == 56u, "Pro7CmdDesc::checksum at offset 56");

struct alignas(64) Pro7RspDesc {
    uint64_t seq;            // [ 0.. 7] echoed cmd.seq
    uint64_t payload_offset; // [ 8..15] byte offset into qo_slab (64B aligned)
    uint32_t payload_bytes;  // [16..19] op 2: M * 8256 B | op 5: echoed bytes
    uint32_t layer;          // [20..23] echoed layer
    uint32_t status;         // [24..27] Pro7Status
    uint32_t aux;            // [28..31] op 2: (active_blocks << 16) | (skv_hits & 0xFFFF) | op 1: cur_past_len
    uint64_t t_gpu_start;    // [32..39] gfx906 s_memrealtime()
    uint64_t t_gpu_end;      // [40..47] gfx906 s_memrealtime()
    uint64_t reserved;       // [48..55] 0
    uint64_t checksum;       // [56..63] splitmix64_hash_56b(bytes[0..55])
};
static_assert(sizeof(Pro7RspDesc) == 64 && alignof(Pro7RspDesc) == 64, "Pro7RspDesc must be 64 B");
static_assert(std::is_trivially_copyable_v<Pro7RspDesc> && std::is_trivially_destructible_v<Pro7RspDesc>);
static_assert(offsetof(Pro7RspDesc, checksum) == 56u, "Pro7RspDesc::checksum at offset 56");

PRO7_HD void sign_cmd(Pro7CmdDesc& c) noexcept {
    c.checksum = splitmix64_hash_56b(&c);
}
PRO7_HD bool verify_cmd(const Pro7CmdDesc& c) noexcept {
    return c.checksum == splitmix64_hash_56b(&c);
}

inline void route_append(Pro7CmdDesc& cmd, bool hybrid) noexcept {
    cmd.flags &= ~kPro7FlagCoherentAppend;
    if (!hybrid || cmd.payload_bytes < kAppendDmaThreshold) cmd.flags |= kPro7FlagCoherentAppend;
    sign_cmd(cmd);
}
PRO7_HD void sign_rsp(Pro7RspDesc& r) noexcept {
    r.checksum = splitmix64_hash_56b(&r);
}
PRO7_HD bool verify_rsp(const Pro7RspDesc& r) noexcept {
    return r.checksum == splitmix64_hash_56b(&r);
}

// ---------------------------------------------------------------------------
// 3. Exact Payload Structures (Append Chunk, Box64, Surprise-KV K8V8)
// ---------------------------------------------------------------------------

inline constexpr uint16_t kBoxFlagVaultedInf = 0x8000u; // g_scale_flags[0] bit 15
inline constexpr uint16_t kBoxFlagMutable    = 0x8000u; // g_scale_flags[1] bit 15
inline constexpr uint16_t kBoxFlagSinkPin    = 0x8000u; // g_scale_flags[2] bit 15
inline constexpr uint16_t kBoxFlagBuilt      = 0x8000u; // g_scale_flags[3] bit 15
inline constexpr uint16_t kBoxScaleMask      = 0x7FFFu;

struct alignas(8) Box64Meta8 {
    uint16_t g_scale_flags[4];
};
static_assert(sizeof(Box64Meta8) == 8 && alignof(Box64Meta8) == 8);

struct alignas(64) AppendChunkHdr {
    uint32_t n_tok;
    uint32_t n_skv;
    uint32_t pad[14];
};
static_assert(sizeof(AppendChunkHdr) == 64 && alignof(AppendChunkHdr) == 64);

struct alignas(8) SkvRecordHdr {
    uint32_t tok;
    uint32_t flags; // bit 0: valid, bit 1: dual_k8v8 (else y1_residual)
};
static_assert(sizeof(SkvRecordHdr) == 8 && alignof(SkvRecordHdr) == 8);

inline constexpr uint32_t kSidePoolEmptySlot = 0xFFFFFFFFu;
inline constexpr uint32_t kSkvFlagValid      = 1u << 0;
inline constexpr uint32_t kSkvFlagDualK8v8   = 1u << 1;

// Y1 Residual 336 B record (240 B base + 336 B residual == 576 B exact).
// For pinned tokens in Y1 mode:
//   base K4 bytes hold upper 4 bits of uint8_t(k8 + 128), k4_lo holds lower 4 bits.
//   base V2 bytes hold upper 2 bits of uint8_t(v8 + 128), v6_lo holds lower 6 bits.
//   -> Exact lossless int8_t K8V8 reconstruction!
//   tok_id verifies collision-free 4 B SidePoolIndex probing.
struct alignas(16) SkvResidualY1 {
    uint8_t  k4_lo[128];        // [  0..127] 2 nibbles/byte: low even, high odd
    uint8_t  v6_lo[192];        // [128..319] 4x 6-bit codes packed into 3 bytes (LSB-first)
    uint32_t tok_id;            // [320..323] owner token index for collision verification
    uint16_t k8_scale_eff_fp16; // [324..325] FWHT-256 rotated int8 K scale
    uint16_t v8_scale_eff_fp16; // [326..327] FWHT-256 rotated int8 V scale
    uint16_t flags;             // [328..329] kSkvFlag*
    uint16_t reserved[3];       // [330..335] 0
};
static_assert(sizeof(SkvResidualY1) == 336u, "SkvResidualY1 must be exactly 336 B");

// Dual 576 B record (base 240 B stays untouched EDEN K4V2).
struct alignas(16) SkvDualK8v8 {
    int8_t   k8[256];           // [  0..255] FWHT-256 rotated int8 K
    int8_t   v8[256];           // [256..511] FWHT-256 rotated int8 V
    uint16_t k8_scale_eff_fp16; // [512..513]
    uint16_t v8_scale_eff_fp16; // [514..515]
    uint32_t tok_id;            // [516..519] owner token index for collision verification
    uint32_t flags;             // [520..523] kSkvFlag*
    uint8_t  reserved[52];      // [524..575] reserved (future group-16 scales)
};
static_assert(sizeof(SkvDualK8v8) == 576u, "SkvDualK8v8 must be exactly 576 B");

PRO7_HD uint32_t side_pool_bucket(uint32_t tok, uint32_t table_cap) noexcept {
    const uint32_t h = tok * 2654435761u;
    // Fast-range reduction: avoids division and handles non-power-of-2 capacities exactly.
    return static_cast<uint32_t>((static_cast<uint64_t>(h) * static_cast<uint64_t>(table_cap)) >> 32);
}

// Pack/unpack helpers for 4 x 6-bit codes in 3 bytes (LSB-first).
PRO7_HD void pack_4x_u6(const uint8_t c[4], uint8_t out3[3]) noexcept {
    const uint32_t v = (uint32_t(c[0] & 0x3Fu))
                     | (uint32_t(c[1] & 0x3Fu) << 6)
                     | (uint32_t(c[2] & 0x3Fu) << 12)
                     | (uint32_t(c[3] & 0x3Fu) << 18);
    out3[0] = static_cast<uint8_t>(v & 0xFFu);
    out3[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    out3[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
}

PRO7_HD uint8_t unpack_u6(const uint8_t* v6_lo_192, uint32_t dim) noexcept {
    const uint32_t grp = dim >> 2;
    const uint32_t lane = dim & 3u;
    const uint32_t base = grp * 3u;
    const uint32_t v = uint32_t(v6_lo_192[base])
                     | (uint32_t(v6_lo_192[base + 1u]) << 8)
                     | (uint32_t(v6_lo_192[base + 2u]) << 16);
    return static_cast<uint8_t>((v >> (lane * 6u)) & 0x3Fu);
}

PRO7_HD void y1_split_k8(int8_t k8, uint8_t& k4_hi, uint8_t& k4_lo) noexcept {
    const uint8_t u = static_cast<uint8_t>(static_cast<int32_t>(k8) + 128);
    k4_hi = static_cast<uint8_t>((u >> 4) & 0x0Fu);
    k4_lo = static_cast<uint8_t>(u & 0x0Fu);
}

PRO7_HD int8_t y1_merge_k8(uint8_t k4_hi, uint8_t k4_lo) noexcept {
    const uint8_t u = static_cast<uint8_t>(((k4_hi & 0x0Fu) << 4) | (k4_lo & 0x0Fu));
    return static_cast<int8_t>(static_cast<int32_t>(u) - 128);
}

PRO7_HD void y1_split_v8(int8_t v8, uint8_t& v2_hi, uint8_t& v6_lo) noexcept {
    const uint8_t u = static_cast<uint8_t>(static_cast<int32_t>(v8) + 128);
    v2_hi = static_cast<uint8_t>((u >> 6) & 0x03u);
    v6_lo = static_cast<uint8_t>(u & 0x3Fu);
}

PRO7_HD int8_t y1_merge_v8(uint8_t v2_hi, uint8_t v6_lo) noexcept {
    const uint8_t u = static_cast<uint8_t>(((v2_hi & 0x03u) << 6) | (v6_lo & 0x3Fu));
    return static_cast<int8_t>(static_cast<int32_t>(u) - 128);
}

// Compute exact byte size of an AppendKvChunk payload.
PRO7_HD uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    return (v + a - 1ull) / a * a;
}

PRO7_HD uint64_t append_payload_bytes(uint32_t n_tok, uint32_t n_skv, bool dual_k8v8) noexcept {
    const uint64_t hdr = sizeof(AppendChunkHdr);
    const uint64_t k4v2 = align_up_u64(uint64_t{n_tok} * kK4V2RowBytes, 64ull);
    const uint64_t idx = align_up_u64(uint64_t{n_tok} * kIdxI4RowBytes, 64ull);
    const uint64_t pin = align_up_u64((uint64_t{n_tok} + 7ull) / 8ull, 64ull);
    const uint64_t rec_bytes = sizeof(SkvRecordHdr) + (dual_k8v8 ? kSkvDualRowBytes : kSkvResY1RowBytes);
    const uint64_t skv = align_up_u64(uint64_t{n_skv} * rec_bytes, 64ull);
    return hdr + k4v2 + idx + pin + skv;
}

// ---------------------------------------------------------------------------
// 3b. Wave-109 Track C: Pro7Opcode 12..18 Wire ABIs (Zero Collisions; kShmAbiVer bumped to 2 in W143-D)
//     1:1 aligned with:
//       - engine_contract_pro7_brain_v1.json
//       - engine_contract_fou_b4_rewind_v1.json
//       - engine_contract_memcards3_v1.json
//       - engine_contract_repo_kv_slab_v1.json
// ---------------------------------------------------------------------------

PRO7_HD bool pro7_f32_isfinite(float x) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(x);
    return (bits & 0x7F800000u) != 0x7F800000u;
}

// --- Op 12..13: P7-FP16-ShadowHead (Sparse Top-512 Verify & Async Entropy/KL Alarm) ---
inline constexpr uint32_t kShadowHeadVocabSize      = 147456u;
inline constexpr uint32_t kShadowHeadDefaultDim     = 3072u; // Core v7.5-S / v8 hidden dim
inline constexpr uint32_t kShadowHeadMaxDim         = 4096u; // Supports both d=3072 and d=4096
inline constexpr uint32_t kShadowHeadMaxK           = 512u;
inline constexpr uint32_t kShadowHeadMaxRows        = kMaxDecodeM; // 12
inline constexpr uint32_t kShadowHeadTail4bStart    = 49152u;
inline constexpr uint32_t kShadowHeadTail4bRows     = 98304u;
inline constexpr uint64_t kShadowHeadSparse512Bytes = 3145728ull;   // 512 * 3072 * 2 B = 3.0 MiB
inline constexpr uint64_t kShadowHeadFullFp16Bytes  = 905969664ull; // 147456 * 3072 * 2 B = 864.0 MiB
inline constexpr float    kShadowHeadDefaultKlW     = 8.0f;
inline constexpr float    kShadowHeadDefaultMargin  = 1.25f;

static_assert(kShadowHeadTail4bStart + kShadowHeadTail4bRows == kShadowHeadVocabSize);
static_assert(uint64_t{kShadowHeadVocabSize} * kShadowHeadDefaultDim * 2ull == kShadowHeadFullFp16Bytes);

inline constexpr uint32_t kShFlagReturnLogits   = 1u << 0; // Return exact FP32 logits[n_rows * candidate_k]
inline constexpr uint32_t kShFlagHasExl3Logits  = 1u << 1; // Request carries exl3_logits_f32[n_rows * candidate_k]
inline constexpr uint32_t kShFlagAsyncAlarm     = 1u << 2; // Compute FP16 Shannon entropy & KL(p_fp16 || p_exl3)
inline constexpr uint32_t kShFlagTail4bOnly     = 1u << 3; // Hint: candidate list focuses on tail-4b >= 49152

inline constexpr uint32_t kShAlarmTriggered     = 1u << 0;
inline constexpr uint32_t kShAlarmLoopCollapse  = 1u << 1;
inline constexpr uint32_t kShAlarmTop1Flip      = 1u << 2;

struct alignas(64) Pro7ShadowHeadReqHdr {
    uint32_t n_rows;            // [ 0.. 3] 1..12
    uint32_t candidate_k;       // [ 4.. 7] 1..512
    uint32_t hidden_dim;        // [ 8..11] multiple of 64 in [64..4096] (default 3072 or 4096)
    uint32_t vocab_size;        // [12..15] <= 147456
    uint32_t flags;             // [16..19] kShFlag*
    uint32_t reserved0;         // [20..23] 0
    float    kl_weight;         // [24..27] default 8.0
    float    margin_threshold;  // [28..31] default 1.25
    float    entropy_threshold; // [32..35] default 2.0
    float    kl_threshold;      // [36..39] default 0.05
    float    combined_threshold;// [40..43] default 2.4
    float    min_entropy_loop;  // [44..47] default 0.08
    uint64_t reserved1;         // [48..55] 0
    uint64_t checksum;          // [56..63] splitmix64_hash_56b
};
static_assert(sizeof(Pro7ShadowHeadReqHdr) == 64u && alignof(Pro7ShadowHeadReqHdr) == 64u);
static_assert(offsetof(Pro7ShadowHeadReqHdr, checksum) == 56u);
static_assert(std::is_trivially_copyable_v<Pro7ShadowHeadReqHdr>);

struct alignas(64) Pro7ShadowHeadRspHdr {
    uint64_t seq;               // [ 0.. 7] echoed cmd.seq
    uint32_t n_rows;            // [ 8..11]
    uint32_t candidate_k;       // [12..15]
    uint32_t top1_token_id;     // [16..19] row-0 argmax FP16 vocab token id
    uint32_t exl3_top1_id;      // [20..23] row-0 EXL3 top1 id (or top1_token_id if no EXL3 logits)
    uint32_t alarm_flags;       // [24..27] kShAlarm*
    uint32_t status;            // [28..31] Pro7Status
    float    margin_diff;       // [32..35] FP16 top1 - top2 logit margin
    float    entropy_fp16;      // [36..39] Shannon entropy H(p_fp16) in nats
    float    kl_fp16_exl3;      // [40..43] KL(p_fp16 || p_exl3) in nats
    float    combined_score;    // [44..47] entropy_fp16 + kl_weight * kl_fp16_exl3
    uint64_t reserved;          // [48..55] 0
    uint64_t checksum;          // [56..63] splitmix64_hash_56b
};
static_assert(sizeof(Pro7ShadowHeadRspHdr) == 64u && alignof(Pro7ShadowHeadRspHdr) == 64u);
static_assert(offsetof(Pro7ShadowHeadRspHdr, checksum) == 56u);
static_assert(std::is_trivially_copyable_v<Pro7ShadowHeadRspHdr>);

PRO7_HD uint64_t shadowhead_req_bytes(uint32_t n_rows, uint32_t hidden_dim, uint32_t candidate_k, uint32_t flags) noexcept {
    const uint64_t h_bytes = align_up_u64(uint64_t{n_rows} * hidden_dim * sizeof(uint16_t), 64ull);
    const uint64_t id_bytes = align_up_u64(uint64_t{n_rows} * candidate_k * sizeof(uint32_t), 64ull);
    const uint64_t exl3_bytes = ((flags & kShFlagHasExl3Logits) != 0u)
        ? align_up_u64(uint64_t{n_rows} * candidate_k * sizeof(float), 64ull)
        : 0ull;
    return sizeof(Pro7ShadowHeadReqHdr) + h_bytes + id_bytes + exl3_bytes;
}

PRO7_HD uint64_t shadowhead_rsp_bytes(uint32_t n_rows, uint32_t candidate_k, uint32_t flags) noexcept {
    const uint64_t l_bytes = ((flags & kShFlagReturnLogits) != 0u)
        ? align_up_u64(uint64_t{n_rows} * candidate_k * sizeof(float), 64ull)
        : 0ull;
    return sizeof(Pro7ShadowHeadRspHdr) + l_bytes;
}

PRO7_HD bool validate_shadowhead_req_hdr(const Pro7ShadowHeadReqHdr& h) noexcept {
    if (h.checksum != splitmix64_hash_56b(&h)) return false;
    if (h.n_rows == 0u || h.n_rows > kShadowHeadMaxRows) return false;
    if (h.candidate_k == 0u || h.candidate_k > kShadowHeadMaxK) return false;
    if (h.hidden_dim < 64u || h.hidden_dim > kShadowHeadMaxDim || (h.hidden_dim % 64u) != 0u) return false;
    if (h.vocab_size == 0u || h.vocab_size > kShadowHeadVocabSize) return false;
    if (h.reserved0 != 0u || h.reserved1 != 0ull) return false;
    if (!pro7_f32_isfinite(h.kl_weight) || h.kl_weight < 0.0f) return false;
    if (!pro7_f32_isfinite(h.margin_threshold) || h.margin_threshold < 0.0f) return false;
    if (!pro7_f32_isfinite(h.entropy_threshold) || h.entropy_threshold < 0.0f) return false;
    if (!pro7_f32_isfinite(h.kl_threshold) || h.kl_threshold < 0.0f) return false;
    if (!pro7_f32_isfinite(h.combined_threshold) || h.combined_threshold < 0.0f) return false;
    if (!pro7_f32_isfinite(h.min_entropy_loop) || h.min_entropy_loop < 0.0f) return false;
    return true;
}

// --- Op 14..15: P7-TTT-20 & P7-Multimodal (Fail-Closed Contract Validation) ---
inline constexpr uint32_t kTtt20ModuleCount       = 20u;
inline constexpr uint32_t kTtt20AllModulesMask    = (1u << kTtt20ModuleCount) - 1u; // 0xFFFFF
inline constexpr uint32_t kTtt20Rank              = 16u;
inline constexpr uint32_t kTtt20RollbackRingSlots = 4u;
inline constexpr float    kTtt20RhoCap            = 0.08f;
inline constexpr float    kTtt20Cma32MaxEps       = 0.10f;

enum class Pro7Ttt20SourceClass : uint32_t {
    Unknown            = 0u,
    CompilerPass       = 1u,
    ToolOutputVerified = 2u,
    UnitTestPass       = 3u,
    UserCodeFact       = 4u,
    // Explicitly forbidden ungrounded sources (fail-closed):
    SelfGenerated      = 100u,
    UnverifiedDraft    = 101u,
    UnverifiedThink    = 102u,
};

PRO7_HD bool is_ttt20_grounded_source(uint32_t s) noexcept {
    return s >= static_cast<uint32_t>(Pro7Ttt20SourceClass::CompilerPass) &&
           s <= static_cast<uint32_t>(Pro7Ttt20SourceClass::UserCodeFact);
}

struct alignas(64) Pro7Ttt20StepReq {
    uint64_t grad_input_offset; // [ 0.. 7]
    uint64_t sync_out_offset;   // [ 8..15]
    uint32_t source_class;      // [16..19] Pro7Ttt20SourceClass (strict grounded whitelist)
    uint32_t module_mask;       // [20..23] 20-bit subset of kTtt20AllModulesMask
    uint32_t rank;              // [24..27] must equal kTtt20Rank (16)
    uint32_t ring_slot;         // [28..31] 0..3
    float    rho_step;          // [32..35] (0, 0.08]
    float    cma32_eps_used;    // [36..39] [0, 0.10]
    uint32_t flags;             // [40..43]
    uint32_t reserved0;         // [44..47] 0
    uint64_t rollback_epoch;    // [48..55]
    uint64_t checksum;          // [56..63] splitmix64_hash_56b
};
static_assert(sizeof(Pro7Ttt20StepReq) == 64u && alignof(Pro7Ttt20StepReq) == 64u);
static_assert(offsetof(Pro7Ttt20StepReq, checksum) == 56u);

PRO7_HD bool validate_ttt20_req(const Pro7Ttt20StepReq& r) noexcept {
    return r.checksum == splitmix64_hash_56b(&r) &&
           is_ttt20_grounded_source(r.source_class) &&
           r.module_mask != 0u && (r.module_mask & ~kTtt20AllModulesMask) == 0u &&
           r.rank == kTtt20Rank &&
           r.ring_slot < kTtt20RollbackRingSlots &&
           pro7_f32_isfinite(r.rho_step) && r.rho_step > 0.0f && r.rho_step <= kTtt20RhoCap &&
           pro7_f32_isfinite(r.cma32_eps_used) && r.cma32_eps_used >= 0.0f && r.cma32_eps_used <= kTtt20Cma32MaxEps &&
           r.reserved0 == 0u;
}

struct alignas(64) Pro7MultimodalReq {
    uint64_t input_offset;  // [ 0.. 7]
    uint64_t output_offset; // [ 8..15]
    uint32_t input_bytes;   // [16..19] > 0
    uint32_t modality;      // [20..23] 0=AudioOmni, 1=VisionFoveal, 2=VisionFull756, 3=VisionAsyncMultiframe
    uint32_t resolution_px; // [24..27]
    uint32_t precision;     // [28..31] 0=Int8, 1=Fp16
    uint32_t flags;         // [32..35]
    uint32_t reserved0;     // [36..39] 0
    uint64_t reserved1[2];  // [40..55] 0
    uint64_t checksum;      // [56..63] splitmix64_hash_56b
};
static_assert(sizeof(Pro7MultimodalReq) == 64u && alignof(Pro7MultimodalReq) == 64u);
static_assert(offsetof(Pro7MultimodalReq, checksum) == 56u);

PRO7_HD bool validate_multimodal_req(const Pro7MultimodalReq& r) noexcept {
    return r.checksum == splitmix64_hash_56b(&r) &&
           r.input_bytes > 0u &&
           r.modality <= 3u &&
           r.precision <= 1u &&
           r.reserved0 == 0u && r.reserved1[0] == 0ull && r.reserved1[1] == 0ull;
}

// --- Op 16: FoU-B4 Branch Score & Decide (Exact 74,048 B Req / 256 B Rsp, HARD_SELECT Only) ---
inline constexpr uint32_t kFouB4NumBranches         = 4u;
inline constexpr uint32_t kFouB4WideResElems        = 3u * kShadowHeadDefaultDim; // 9,216 FP16 ([S0, S1_dark, S2])
inline constexpr uint32_t kFouB4TelemElems          = 16u;
inline constexpr uint64_t kFouB4ReqHdrBytes         = 64ull;
inline constexpr uint64_t kFouB4BranchWideResBytes  = uint64_t{kFouB4WideResElems} * sizeof(uint16_t); // 18,432 B
inline constexpr uint64_t kFouB4BranchTelemBytes    = uint64_t{kFouB4TelemElems} * sizeof(float);      // 64 B
inline constexpr uint64_t kFouB4BranchRecordBytes   = kFouB4BranchWideResBytes + kFouB4BranchTelemBytes; // 18,496 B
inline constexpr uint64_t kFouB4ReqPayloadBytes     = uint64_t{kFouB4NumBranches} * kFouB4BranchRecordBytes; // 73,984 B
inline constexpr uint64_t kFouB4ReqBytes            = kFouB4ReqHdrBytes + kFouB4ReqPayloadBytes;       // 74,048 B
inline constexpr uint64_t kFouB4RspBytes            = 256ull;
inline constexpr uint64_t kFouB4ExtraHbm2Bytes      = 0ull; // +0 B permanent Pro VII HBM2!

inline constexpr float    kFouB4TauEntropy          = 1.65f;
inline constexpr float    kFouB4DeltaMargin         = 0.75f;
inline constexpr float    kFouB4TauKl               = 0.15f;
inline constexpr uint32_t kFouB4CooldownTokens      = 16u;
inline constexpr uint32_t kFouB4DefaultLFork        = 32u;
inline constexpr uint32_t kFouB4MaxRewindsPerTurn   = 3u;
inline constexpr uint32_t kFouB4MinForwardProgress  = 16u;
inline constexpr uint32_t kFouB4MaxRewindSpan       = 64u;
inline constexpr float    kFouB4VerbalMaxDup        = 0.70f;
inline constexpr uint32_t kFouB4VerbalMinLFork      = 48u;
inline constexpr float    kFouB4VerbalMinRunnerScore = 0.50f;

static_assert(kFouB4BranchRecordBytes == 18496ull);
static_assert(kFouB4ReqBytes == 74048ull);
static_assert(kFouB4RspBytes == 256ull);

enum class Pro7FouCollapseMode : uint16_t {
    HardSelect     = 0u, // ONLY allowed collapse mode
    CowLatentMerge = 1u, // HARD-KILLED (Kill #7): rejected fail-closed everywhere!
};

enum class Pro7FouAction : uint32_t {
    KeepSolo           = 0u,
    TriggerForkB4      = 1u,
    ContinueFork       = 2u,
    CollapseHardSelect = 3u,
    TriggerRewindAk5   = 4u,
    RewindAndForkB4    = 5u,
};

inline constexpr uint32_t kFouFlagVerbalTransfer = 1u << 0; // Allow discrete VerbalTransfer gate on CollapseHardSelect
inline constexpr uint32_t kFouFlagForceCollapse  = 1u << 1; // Force HARD_SELECT collapse regardless of step_in_fork

// Exact 64 B header matching core_v8_fou_b4_and_alarm_rewind.py `_REQ_HDR_FMT = "<QIIIIIIIHHIIQQ"`.
struct alignas(64) Pro7FouB4ReqHdr {
    uint64_t seq;                 // [ 0.. 7] monotonic >= 1
    uint32_t pos;                 // [ 8..11] current decode position
    uint32_t l_fork;              // [12..15] fork horizon (default 32, deep math 64)
    uint32_t step_in_fork;        // [16..19] 0 = solo check, 1..l_fork = inside fork
    uint32_t alive_mask;          // [20..23] bitmask in [1..15]
    uint32_t rewinds_used;        // [24..27] 0..3
    uint32_t tokens_since_rewind; // [28..31] >= 16 required to allow rewind
    uint32_t flags;               // [32..35] kFouFlag*
    uint16_t opcode;              // [36..37] must == 16
    uint16_t collapse_mode;       // [38..39] must == 0 (HardSelect); 1 (CowLatentMerge) is HARD-KILLED!
    uint32_t anchor_pos;          // [40..43] AK5 anchor pos (<= pos)
    uint32_t ban_count;           // [44..47] number of banned tokens at anchor_pos
    uint64_t payload_checksum;    // [48..55] splitmix64_hash_bytes(branches, 73984)
    uint64_t header_checksum;     // [56..63] splitmix64_hash_56b(this)
};
static_assert(sizeof(Pro7FouB4ReqHdr) == 64u && alignof(Pro7FouB4ReqHdr) == 64u);
static_assert(offsetof(Pro7FouB4ReqHdr, opcode) == 36u);
static_assert(offsetof(Pro7FouB4ReqHdr, collapse_mode) == 38u);
static_assert(offsetof(Pro7FouB4ReqHdr, payload_checksum) == 48u);
static_assert(offsetof(Pro7FouB4ReqHdr, header_checksum) == 56u);
static_assert(std::is_trivially_copyable_v<Pro7FouB4ReqHdr>);

struct alignas(4) Pro7FouB4BranchRecord {
    uint16_t wideres_fp16[kFouB4WideResElems]; // [    0..18431] 9,216 FP16 ([S0, S1_dark, S2])
    float    telemetry_f32[kFouB4TelemElems];  // [18432..18495] [0]=quality, [1]=p_doom, [2]=e_val, [3]=h_fp16, [4]=margin, [5]=kl, [6]=ban_tok
};
static_assert(sizeof(Pro7FouB4BranchRecord) == kFouB4BranchRecordBytes);
static_assert(std::is_trivially_copyable_v<Pro7FouB4BranchRecord>);

struct alignas(64) Pro7FouB4Req {
    Pro7FouB4ReqHdr       hdr;                         // [   0..   63] 64 B
    Pro7FouB4BranchRecord branches[kFouB4NumBranches]; // [  64..74047] 4 x 18,496 B = 73,984 B
};
static_assert(sizeof(Pro7FouB4Req) == kFouB4ReqBytes && alignof(Pro7FouB4Req) == 64u);
static_assert(std::is_trivially_copyable_v<Pro7FouB4Req>);

// Exact 256 B response matching core_v8_fou_b4_and_alarm_rewind.py `_RSP_FMT = "<QIIIIiiiI4f4f4f16ffI88sQ"`.
struct alignas(64) Pro7FouB4Rsp {
    uint64_t seq;                    // [  0..  7]
    uint32_t action;                 // [  8.. 11] Pro7FouAction
    uint32_t winner_branch;          // [ 12.. 15] 0..3
    uint32_t alive_mask;             // [ 16.. 19] 1..15
    uint32_t collapse_mode;          // [ 20.. 23] always 0 (HardSelect)
    int32_t  verbal_transfer_branch; // [ 24.. 27] -1 or 0..3
    int32_t  rewind_target_pos;      // [ 28.. 31] -1 or >= 0
    int32_t  ban_token_id;           // [ 32.. 35] -1 or [0..147455]
    uint32_t status;                 // [ 36.. 39] Pro7Status
    float    scores[4];              // [ 40.. 55]
    float    p_doom[4];              // [ 56.. 71]
    float    e_vals[4];              // [ 72.. 87]
    float    dup[4][4];              // [ 88..151] pairwise WideRes cosine similarity
    float    turnaround_us;          // [152..155]
    uint32_t reserved_u32;           // [156..159]
    uint8_t  pad[88];                // [160..247] 0
    uint64_t checksum;               // [248..255] splitmix64_hash_bytes(this, 248)
};
static_assert(sizeof(Pro7FouB4Rsp) == kFouB4RspBytes && alignof(Pro7FouB4Rsp) == 64u);
static_assert(offsetof(Pro7FouB4Rsp, scores) == 40u);
static_assert(offsetof(Pro7FouB4Rsp, dup) == 88u);
static_assert(offsetof(Pro7FouB4Rsp, turnaround_us) == 152u);
static_assert(offsetof(Pro7FouB4Rsp, checksum) == 248u);
static_assert(std::is_trivially_copyable_v<Pro7FouB4Rsp>);

PRO7_HD uint64_t fou_b4_tiebreak_key(uint64_t seq, uint32_t pos, uint32_t branch) noexcept {
    const uint64_t seed = 0x464F554234544945ULL ^ seq ^ (static_cast<uint64_t>(pos) << 32) ^ uint64_t{branch};
    return splitmix64_mix(seed);
}

PRO7_HD void sign_fou_b4_req(Pro7FouB4Req& req) noexcept {
    req.hdr.opcode = static_cast<uint16_t>(Pro7Opcode::FouB4BranchScoreAndDecide);
    req.hdr.payload_checksum = splitmix64_hash_bytes(req.branches, kFouB4ReqPayloadBytes);
    req.hdr.header_checksum = splitmix64_hash_56b(&req.hdr);
}

PRO7_HD bool validate_fou_b4_req_hdr(const Pro7FouB4ReqHdr& h) noexcept {
    if (h.header_checksum != splitmix64_hash_56b(&h)) return false;
    if (h.seq == 0ull) return false;
    if (h.opcode != static_cast<uint16_t>(Pro7Opcode::FouB4BranchScoreAndDecide)) return false;
    // KILL #7: strictly enforce HARD_SELECT only (reject COW_LATENT_MERGE fail-closed!).
    if (h.collapse_mode != static_cast<uint16_t>(Pro7FouCollapseMode::HardSelect)) return false;
    if (h.alive_mask == 0u || h.alive_mask > 0xFu) return false;
    if (h.rewinds_used > kFouB4MaxRewindsPerTurn) return false;
    if (h.anchor_pos > h.pos) return false;
    return true;
}

PRO7_HD bool validate_fou_b4_req(const Pro7FouB4Req& req) noexcept {
    if (!validate_fou_b4_req_hdr(req.hdr)) return false;
    return req.hdr.payload_checksum == splitmix64_hash_bytes(req.branches, kFouB4ReqPayloadBytes);
}

PRO7_HD void sign_fou_b4_rsp(Pro7FouB4Rsp& rsp) noexcept {
    for (uint32_t i = 0u; i < 88u; ++i) rsp.pad[i] = 0u;
    rsp.checksum = splitmix64_hash_bytes(&rsp, 248u);
}

PRO7_HD bool validate_fou_b4_rsp(const Pro7FouB4Rsp& rsp) noexcept {
    if (rsp.checksum != splitmix64_hash_bytes(&rsp, 248u)) return false;
    if (rsp.seq == 0ull) return false;
    if (rsp.collapse_mode != static_cast<uint32_t>(Pro7FouCollapseMode::HardSelect)) return false;
    if (rsp.action > static_cast<uint32_t>(Pro7FouAction::RewindAndForkB4)) return false;
    if (rsp.winner_branch >= kFouB4NumBranches) return false;
    if (rsp.verbal_transfer_branch < -1 || rsp.verbal_transfer_branch >= static_cast<int32_t>(kFouB4NumBranches)) return false;
    return true;
}

// --- Op 17..18: P7-LiveMem / MemCards 3.0 (82.95 MiB) & 5L Repo-KV Slab + BC/BD Age-0 Tombstone ---
inline constexpr uint32_t kLiveMemActiveLayerMask        = (1u << 3) | (1u << 4) | (1u << 5) | (1u << 6) | (1u << 7); // 0xF8 (L30..L64)
inline constexpr uint32_t kLiveMemAllLayersMask          = 0xFFu; // L05..L64 (ST15 learned gate)
inline constexpr uint32_t kLiveMemDKey128                = 128u;
inline constexpr uint32_t kLiveMemDKey256                = 256u;
inline constexpr uint32_t kLiveMemRejectedNaiveDKey      = 3072u;
inline constexpr uint32_t kLiveMemMaxCards               = 500000u;
inline constexpr uint32_t kLiveMemMcard3Count            = 450u;
inline constexpr uint32_t kLiveMemMcard3TokensBosStripped = 34848u;
inline constexpr uint64_t kLiveMemMcard3Bytes8L          = uint64_t{kLiveMemMcard3TokensBosStripped} * kDsaLayers * (kK4V2RowBytes + kIdxI4RowBytes); // 86,980,608 B (82.9512 MiB)
inline constexpr uint32_t kLiveMemMaxTopKCards           = 16u;
inline constexpr uint32_t kLiveMemD6MaxCards             = 3u;
inline constexpr uint32_t kLiveMemD6MaxCardTokens        = 768u;
inline constexpr uint32_t kLiveMemBosTokenId             = 1u;

static_assert(kLiveMemMcard3Bytes8L == 86980608ull, "450 BOS-stripped MemCards 3.0 = 82.9512 MiB exact");

inline constexpr uint32_t kLiveMemFlagBosStripped        = 1u << 0; // MANDATORY: KILL-1 BOS-strip invariant!
inline constexpr uint32_t kLiveMemFlagCosine             = 1u << 1; // Cosine similarity (else dot product)
inline constexpr uint32_t kLiveMemFlagRepoKvSlab5L       = 1u << 2; // 5L Repo-KV Slab mode (L30..L64, 37.5% HBM2 savings)
inline constexpr uint32_t kLiveMemFlagBcbdTombstone      = 1u << 3; // Request includes 512 B BC/BD Age-0 Tombstone overlay
inline constexpr uint32_t kLiveMemFlagSt15AllLayers      = 1u << 4; // Allow all 8 NoPE-DSA layers (ST15 learned gate)

// W121-B append-only sub-modes for the dedicated HBM2 5L Repo-KV slab (--repo-slab-tokens N).
// Both also require kLiveMemFlagRepoKvSlab5L | kLiveMemFlagBosStripped. Without these bits Op 17 stays the
// LiveMemKeyScan card probe and Op 18 the card-span side-band (FP16 output), byte for byte.
inline constexpr uint32_t kLiveMemFlagRepoSlabCtl        = 1u << 5; // Op 17: mount / append / clear
inline constexpr uint32_t kLiveMemFlagRepoSlabScan       = 1u << 6; // Op 18: index scan + top-K, FP32 output

// BC/BD Age-0 Tombstone Overlay (exact 512 B POD, 64 spans, per engine_contract_repo_kv_slab_v1.json)
inline constexpr uint32_t kBcbdMaxSpans                  = 64u;
inline constexpr uint32_t kBcbdCompactSpanThreshold      = 48u;
inline constexpr float    kBcbdCompactDeadRatio          = 0.30f;

struct alignas(8) Pro7BcbdSpan {
    uint32_t start_tok; // inclusive
    uint32_t end_tok;   // exclusive (start_tok >= end_tok => empty/unused)
};
static_assert(sizeof(Pro7BcbdSpan) == 8u);

struct alignas(64) Pro7BcbdTombstoneOverlay {
    Pro7BcbdSpan spans[kBcbdMaxSpans]; // 64 x 8 B = 512 B exact!
};
static_assert(sizeof(Pro7BcbdTombstoneOverlay) == 512u && alignof(Pro7BcbdTombstoneOverlay) == 64u);
static_assert(std::is_trivially_copyable_v<Pro7BcbdTombstoneOverlay>);

PRO7_HD bool bcbd_is_tombstoned(const Pro7BcbdTombstoneOverlay& ov, uint32_t n_spans, uint32_t tok) noexcept {
    const uint32_t lim = (n_spans < kBcbdMaxSpans) ? n_spans : kBcbdMaxSpans;
    for (uint32_t i = 0u; i < lim; ++i) {
        if (tok >= ov.spans[i].start_tok && tok < ov.spans[i].end_tok) return true;
    }
    return false;
}

// Spans [0, n) sorted, non-empty and disjoint: the form Age0TombstoneManager emits.
PRO7_HD bool bcbd_is_canonical(const Pro7BcbdTombstoneOverlay& ov, uint32_t n_spans) noexcept {
    if (n_spans > kBcbdMaxSpans) return false;
    for (uint32_t i = 0u; i < n_spans; ++i) {
        if (ov.spans[i].start_tok >= ov.spans[i].end_tok) return false;
        if (i > 0u && ov.spans[i].start_tok < ov.spans[i - 1u].end_tok) return false;
    }
    return true;
}

// Dead tokens of a canonical overlay inside [lo, hi). Spans past hi are legal (not yet appended rows).
PRO7_HD uint32_t bcbd_dead_in_window(const Pro7BcbdTombstoneOverlay& ov, uint32_t n_spans,
                                     uint32_t lo, uint32_t hi) noexcept {
    uint32_t dead = 0u;
    for (uint32_t i = 0u; i < n_spans; ++i) {
        const uint32_t a = (ov.spans[i].start_tok > lo) ? ov.spans[i].start_tok : lo;
        const uint32_t b = (ov.spans[i].end_tok < hi) ? ov.spans[i].end_tok : hi;
        if (a < b) dead += b - a;
    }
    return dead;
}

PRO7_HD bool is_allowed_livemem_d_key(uint32_t d_key) noexcept {
    return d_key == kLiveMemDKey128 || d_key == kLiveMemDKey256;
}

// Op 17 (LiveMemKeyScan): 64 B header + query_key_fp16[d_key] (256 B or 512 B)
struct alignas(64) Pro7LiveMemProbeReqHdr {
    uint32_t n_cards;           // [ 0.. 3] 1..500,000
    uint32_t d_key;             // [ 4.. 7] 128 or 256 ONLY (3072 rejected fail-closed!)
    uint32_t layer_mask;        // [ 8..11] non-zero subset of 0xF8 (or 0xFF with kLiveMemFlagSt15AllLayers)
    uint32_t topk_cards;        // [12..15] 1..16
    uint32_t flags;             // [16..19] kLiveMemFlagBosStripped REQUIRED
    uint32_t n_tombstone_spans; // [20..23] 0..64
    uint64_t reserved[4];       // [24..55] 0
    uint64_t checksum;          // [56..63] splitmix64_hash_56b
};
static_assert(sizeof(Pro7LiveMemProbeReqHdr) == 64u && alignof(Pro7LiveMemProbeReqHdr) == 64u);
static_assert(offsetof(Pro7LiveMemProbeReqHdr, checksum) == 56u);
static_assert(std::is_trivially_copyable_v<Pro7LiveMemProbeReqHdr>);

struct alignas(64) Pro7LiveMemProbeRsp {
    uint64_t seq;                                 // [  0..  7]
    uint32_t n_scanned;                           // [  8.. 11]
    uint32_t topk_returned;                       // [ 12.. 15] <= 16
    uint32_t d_key;                               // [ 16.. 19]
    uint32_t status;                              // [ 20.. 23] Pro7Status
    uint32_t flags;                               // [ 24.. 27]
    uint32_t reserved0;                           // [ 28.. 31]
    int32_t  card_ids[kLiveMemMaxTopKCards];      // [ 32.. 95] 64 B
    float    card_scores[kLiveMemMaxTopKCards];   // [ 96..159] 64 B
    uint64_t reserved1[3];                        // [160..183] 24 B
    uint64_t checksum;                            // [184..191] splitmix64_hash_bytes(this, 184)
};
static_assert(sizeof(Pro7LiveMemProbeRsp) == 192u && alignof(Pro7LiveMemProbeRsp) == 64u);
static_assert(offsetof(Pro7LiveMemProbeRsp, checksum) == 184u);
static_assert(std::is_trivially_copyable_v<Pro7LiveMemProbeRsp>);

PRO7_HD uint64_t livemem_probe_req_bytes(uint32_t d_key) noexcept {
    return sizeof(Pro7LiveMemProbeReqHdr) + align_up_u64(uint64_t{d_key} * sizeof(uint16_t), 64ull);
}

PRO7_HD bool validate_livemem_probe_req_hdr(const Pro7LiveMemProbeReqHdr& h) noexcept {
    if (h.checksum != splitmix64_hash_56b(&h)) return false;
    if (h.n_cards == 0u || h.n_cards > kLiveMemMaxCards) return false;
    if (!is_allowed_livemem_d_key(h.d_key)) return false;
    if ((h.flags & kLiveMemFlagBosStripped) == 0u) return false;
    const uint32_t allowed_mask = ((h.flags & kLiveMemFlagSt15AllLayers) != 0u)
        ? kLiveMemAllLayersMask : kLiveMemActiveLayerMask;
    if (h.layer_mask == 0u || (h.layer_mask & ~allowed_mask) != 0u) return false;
    if (h.topk_cards == 0u || h.topk_cards > kLiveMemMaxTopKCards) return false;
    if (h.n_tombstone_spans > kBcbdMaxSpans) return false;
    if (h.reserved[0] != 0ull || h.reserved[1] != 0ull || h.reserved[2] != 0ull || h.reserved[3] != 0ull) return false;
    return true;
}

PRO7_HD void sign_livemem_probe_rsp(Pro7LiveMemProbeRsp& r) noexcept {
    r.reserved0 = 0u;
    r.reserved1[0] = r.reserved1[1] = r.reserved1[2] = 0ull;
    r.checksum = splitmix64_hash_bytes(&r, 184u);
}

PRO7_HD bool validate_livemem_probe_rsp(const Pro7LiveMemProbeRsp& r) noexcept {
    return r.checksum == splitmix64_hash_bytes(&r, 184u) &&
           r.seq != 0ull &&
           r.topk_returned <= kLiveMemMaxTopKCards &&
           is_allowed_livemem_d_key(r.d_key);
}

// Op 18 (LiveMemSidebandLse): 64 B header + 16 x 16 B card spans (256 B) + optional 512 B BC/BD Tombstone + q_attn_fp16[M,16,256]
struct alignas(16) Pro7LiveMemCardSpan {
    uint32_t tok_offset;        // [ 0.. 3] token offset inside LiveMem / Repo-KV K4V2 bank
    uint32_t tok_len;           // [ 4.. 7] BOS-stripped token count
    uint32_t flags;             // [ 8..11] bit 0 = kLiveMemFlagBosStripped (REQUIRED!)
    float    beta_bias;         // [12..15] per-card NNLS log-mass prior (default 0.0)
};
static_assert(sizeof(Pro7LiveMemCardSpan) == 16u && alignof(Pro7LiveMemCardSpan) == 16u);
static_assert(std::is_trivially_copyable_v<Pro7LiveMemCardSpan>);

struct alignas(64) Pro7LiveMemAttnReqHdr {
    uint32_t n_tokens;          // [ 0.. 3] M in [1..8]
    uint32_t n_cards;           // [ 4.. 7] 1..3 (D6 MemCards) or 1..16 (Repo-KV Slab 5L)
    uint32_t total_card_tokens; // [ 8..11] <= 768 (D6 MemCards) or <= kMaxTopK (Repo-KV Slab 5L)
    uint32_t layer_qo;          // [12..15] 3..7 (5L L30..L64) or 0..7 with kLiveMemFlagSt15AllLayers
    uint32_t flags;             // [16..19] kLiveMemFlagBosStripped REQUIRED; optional kPro7FlagEden in upper bits or always EDEN
    float    eta;               // [20..23] [0.0, 2.0] D6 damping bias
    float    beta_bias;         // [24..27] global side-band LSE bias (e.g. -1.2f or 0.0f)
    uint32_t n_tombstone_spans; // [28..31] 0..64 (if > 0, kLiveMemFlagBcbdTombstone must be set)
    uint32_t kv_flags;          // [32..35] kPro7FlagEden etc.
    uint32_t reserved0;         // [36..39] 0
    uint64_t reserved1[2];      // [40..55] 0
    uint64_t checksum;          // [56..63] splitmix64_hash_56b
};
static_assert(sizeof(Pro7LiveMemAttnReqHdr) == 64u && alignof(Pro7LiveMemAttnReqHdr) == 64u);
static_assert(offsetof(Pro7LiveMemAttnReqHdr, checksum) == 56u);
static_assert(std::is_trivially_copyable_v<Pro7LiveMemAttnReqHdr>);

PRO7_HD uint64_t livemem_attn_req_bytes(uint32_t m_rows, bool has_tombstone) noexcept {
    const uint64_t spans_b = uint64_t{kLiveMemMaxTopKCards} * sizeof(Pro7LiveMemCardSpan); // 256 B
    const uint64_t tomb_b = has_tombstone ? sizeof(Pro7BcbdTombstoneOverlay) : 0ull;       // 512 B or 0
    return sizeof(Pro7LiveMemAttnReqHdr) + spans_b + tomb_b + decode_q_attn_bytes(m_rows);
}

PRO7_HD bool validate_livemem_attn_req_hdr(const Pro7LiveMemAttnReqHdr& h) noexcept {
    if (h.checksum != splitmix64_hash_56b(&h)) return false;
    if (h.n_tokens == 0u || h.n_tokens > kMaxDecodeM) return false;
    if ((h.flags & kLiveMemFlagBosStripped) == 0u) return false;
    if (h.layer_qo >= kDsaLayers) return false;
    const uint32_t allowed_mask = ((h.flags & kLiveMemFlagSt15AllLayers) != 0u)
        ? kLiveMemAllLayersMask : kLiveMemActiveLayerMask;
    if (((1u << h.layer_qo) & allowed_mask) == 0u) return false;
    if (!pro7_f32_isfinite(h.eta) || h.eta < 0.0f || h.eta > 2.0f) return false;
    if (!pro7_f32_isfinite(h.beta_bias)) return false;
    const bool is_repo_slab = (h.flags & kLiveMemFlagRepoKvSlab5L) != 0u;
    if (is_repo_slab) {
        if (h.n_cards == 0u || h.n_cards > kLiveMemMaxTopKCards) return false;
        if (h.total_card_tokens == 0u || h.total_card_tokens > kMaxTopK) return false;
    } else {
        // Strict Defect D6 bounds for MemCards 3.0 isolated side-band
        if (h.n_cards == 0u || h.n_cards > kLiveMemD6MaxCards) return false;
        if (h.total_card_tokens == 0u || h.total_card_tokens > kLiveMemD6MaxCardTokens) return false;
    }
    if (h.n_tombstone_spans > kBcbdMaxSpans) return false;
    if (h.n_tombstone_spans > 0u && (h.flags & kLiveMemFlagBcbdTombstone) == 0u) return false;
    if (h.reserved0 != 0u || h.reserved1[0] != 0ull || h.reserved1[1] != 0ull) return false;
    return true;
}

// --- W121-B: dedicated HBM2 5L Repo-KV slab (Op 17 control + Op 18 scan sub-modes) ---
//
// Op 17 | kLiveMemFlagRepoSlabCtl, all fields in Pro7CmdDesc (no new wire struct):
//   aux = Pro7RepoSlabOp, step = slab_id (non-zero), response aux/reserved see pro7_op_repo_slab_ctl.
//   Mount : layer = kLayerAll, n_tokens = slab tokens, no payload. Drops any resident slab.
//   Append: layer = qo 3..7, past_len = first token, n_tokens = rows, payload = the Op 1 chunk in
//           append_slab (append_payload_bytes(n, 0, false); the pin block is ignored). Rows must be
//           contiguous with what the layer already holds; rewriting resident rows is allowed.
//   Clear : layer = kLayerAll, no payload.
// Op 18 | kLiveMemFlagRepoSlabScan reuses Pro7LiveMemAttnReqHdr with n_cards = 1 and
//   total_card_tokens = top-K; spans[0] is the visible slab window. cmd.aux = expected generation (0 = any).
//   Request : [hdr 64][16 x span 256][tombstone 512, optional][q_attn_fp16][q_idx_fp16][w_proj_f32]
//   Response: [attn_f32 M x 16 x 256][lse_f32 M x 16]; an empty selection gives attn = 0, lse = -inf.
inline constexpr uint32_t kRepoSlabLayers    = 5u;
inline constexpr uint32_t kRepoSlabFirstQo   = 3u;
inline constexpr uint32_t kRepoSlabLayerMask = ((1u << kRepoSlabLayers) - 1u) << kRepoSlabFirstQo;
static_assert(kRepoSlabLayerMask == kLiveMemActiveLayerMask && kRepoSlabFirstQo + kRepoSlabLayers == kDsaLayers);

enum class Pro7RepoSlabOp : uint32_t { Mount = 1u, Append = 2u, Clear = 3u };

PRO7_HD constexpr bool is_repo_slab_qo(uint32_t qo) noexcept {
    return qo >= kRepoSlabFirstQo && qo < kRepoSlabFirstQo + kRepoSlabLayers;
}

// Resident slab metadata (HBM2). A layer bit is valid once all num_tokens rows of that layer landed.
struct Pro7RepoSlabMeta {
    uint32_t slab_id;                       // 0 = nothing mounted
    uint32_t num_tokens;
    uint32_t valid_layers_mask;             // kRepoSlabLayerMask when complete
    uint32_t generation;                    // bumped by every mount / clear, never 0 afterwards
    uint32_t layer_tokens[kRepoSlabLayers]; // contiguous rows resident per layer
};
static_assert(std::is_trivially_copyable_v<Pro7RepoSlabMeta>);

PRO7_HD bool is_repo_slab_ctl(const Pro7CmdDesc& c) noexcept {
    return c.opcode == static_cast<uint16_t>(Pro7Opcode::LiveMemKeyScan) &&
           (c.flags & kLiveMemFlagRepoSlabCtl) != 0u;
}
PRO7_HD bool is_repo_slab_append(const Pro7CmdDesc& c) noexcept {
    return is_repo_slab_ctl(c) && c.aux == static_cast<uint32_t>(Pro7RepoSlabOp::Append);
}
PRO7_HD bool is_repo_slab_scan(const Pro7CmdDesc& c) noexcept {
    return c.opcode == static_cast<uint16_t>(Pro7Opcode::LiveMemSidebandLse) &&
           (c.flags & kLiveMemFlagRepoSlabScan) != 0u;
}

PRO7_HD uint64_t repo_slab_scan_req_bytes(uint32_t m, bool has_tombstone) noexcept {
    return livemem_attn_req_bytes(m, has_tombstone) + decode_q_idx_bytes(m) + decode_w_proj_bytes(m);
}
PRO7_HD uint64_t repo_slab_scan_attn_bytes(uint32_t m) noexcept {
    return uint64_t{m} * kQHeads * kHeadDim * sizeof(float);
}
PRO7_HD uint64_t repo_slab_scan_rsp_bytes(uint32_t m) noexcept {
    return repo_slab_scan_attn_bytes(m) + decode_lse_bytes(m);
}

// Descriptor-only checks shared by the host relay and the kernel.
PRO7_HD bool validate_repo_slab_ctl(const Pro7CmdDesc& c, uint64_t append_slab_bytes,
                                    uint64_t repo_slab_tokens) noexcept {
    constexpr uint32_t kNeed = kLiveMemFlagBosStripped | kLiveMemFlagRepoKvSlab5L | kLiveMemFlagRepoSlabCtl;
    // kPro7FlagCoherentAppend is added by the relay itself (route_append).
    if (repo_slab_tokens == 0ull || (c.flags & ~kPro7FlagCoherentAppend) != kNeed || c.step == 0u) return false;
    switch (static_cast<Pro7RepoSlabOp>(c.aux)) {
        case Pro7RepoSlabOp::Mount:
            return c.layer == kLayerAll && c.payload_bytes == 0u && c.past_len == 0u &&
                   c.n_tokens > 0u && c.n_tokens <= repo_slab_tokens;
        case Pro7RepoSlabOp::Append:
            return is_repo_slab_qo(c.layer) && c.n_tokens > 0u &&
                   uint64_t{c.past_len} + c.n_tokens <= repo_slab_tokens &&
                   c.payload_bytes >= append_payload_bytes(c.n_tokens, 0u, false) &&
                   c.payload_offset <= append_slab_bytes &&
                   c.payload_bytes <= append_slab_bytes - c.payload_offset;
        case Pro7RepoSlabOp::Clear:
            return c.layer == kLayerAll && c.payload_bytes == 0u && c.past_len == 0u && c.n_tokens == 0u;
    }
    return false;
}

PRO7_HD bool validate_repo_slab_scan(const Pro7CmdDesc& c, uint64_t qo_slab_bytes,
                                     uint64_t repo_slab_tokens) noexcept {
    constexpr uint32_t kNeed = kLiveMemFlagBosStripped | kLiveMemFlagRepoKvSlab5L | kLiveMemFlagRepoSlabScan;
    if (repo_slab_tokens == 0ull || (c.flags & ~kLiveMemFlagBcbdTombstone) != kNeed) return false;
    if (!is_repo_slab_qo(c.layer) || c.n_tokens == 0u || c.n_tokens > kMaxDecodeM) return false;
    if (c.topk == 0u || c.topk > kMaxTopK || c.payload_offset > qo_slab_bytes) return false;
    const uint64_t room = qo_slab_bytes - c.payload_offset;
    return c.payload_bytes <= room && repo_slab_scan_rsp_bytes(c.n_tokens) <= room &&
           c.payload_bytes >= repo_slab_scan_req_bytes(c.n_tokens, (c.flags & kLiveMemFlagBcbdTombstone) != 0u);
}

// Request-body checks (run by the kernel on its own copy).
PRO7_HD bool validate_repo_slab_scan_body(const Pro7CmdDesc& c, const Pro7LiveMemAttnReqHdr& h,
                                          const Pro7LiveMemCardSpan& window,
                                          const Pro7BcbdTombstoneOverlay& tomb) noexcept {
    return validate_livemem_attn_req_hdr(h) && h.flags == c.flags && h.n_tokens == c.n_tokens &&
           h.layer_qo == c.layer && h.n_cards == 1u && h.total_card_tokens == c.topk &&
           (window.flags & kLiveMemFlagBosStripped) != 0u && pro7_f32_isfinite(window.beta_bias) &&
           bcbd_is_canonical(tomb, h.n_tombstone_spans);
}

// Required capability bit for each Wave-109 Track C opcode (0 for legacy 0..11).
PRO7_HD constexpr uint32_t required_cap_for_opcode(Pro7Opcode op) noexcept {
    switch (op) {
        case Pro7Opcode::ShadowHeadSparse512:
        case Pro7Opcode::ShadowHeadAsyncAlarm:
            return kPro7CapShadowHead;
        case Pro7Opcode::Ttt20GroundedStep:
            return kPro7CapTtt20;
        case Pro7Opcode::MultimodalDispatch:
            return kPro7CapMultimodal;
        case Pro7Opcode::FouB4BranchScoreAndDecide:
            return kPro7CapFouB4;
        case Pro7Opcode::LiveMemKeyScan:
        case Pro7Opcode::LiveMemSidebandLse:
            return kPro7CapLiveMem;
        case Pro7Opcode::DiffCacheKvRefresh:
            return kPro7CapDiffCacheKv;
        default:
            return 0u;
    }
}

// ---------------------------------------------------------------------------
// 3c. Wave-150-B (H154): Diff-Cache-KV Selective Refresh Wire ABI (Op 20)
//     Compact 256 B header + bounded Pro7DiffSpan array fitting cleanly inside
//     the existing 140 KiB SHM staging slot (zero ABI break to 0..19).
// ---------------------------------------------------------------------------

inline constexpr uint32_t kDiffCacheMagic              = 0x30324443u; // "CD20"
inline constexpr uint16_t kDiffCacheVersion            = 1u;
inline constexpr uint32_t kDiffCacheMaxSpans           = 256u;
inline constexpr uint32_t kDiffCacheMaxBlockSize       = 64u;
inline constexpr uint32_t kDiffCacheDefaultBlockSize   = 16u;
inline constexpr uint32_t kDiffCacheDefaultMaxBorder   = 9u;          // H154 brd=8.96/blk -> ceil 9
inline constexpr uint32_t kDiffCacheDefaultDraftSteps  = 5u;          // H154 T*=5
inline constexpr uint64_t kDiffCachePro7BudgetBytes    = 2833036083ull; // floor(2,701.8 * 1024 * 1024)
inline constexpr uint64_t kDiffCacheH154FootprintBytes = 1153706229ull; // ~1,100.26 MiB
inline constexpr uint16_t kDiffSpanFlagDirty           = 1u << 0;
inline constexpr uint16_t kDiffSpanFlagBorder          = 1u << 1;

struct alignas(8) Pro7DiffSpan {
    uint32_t token_pos;  // [0..3] slot-relative token position
    uint16_t count;      // [4..5] contiguous token count (> 0)
    uint16_t span_flags; // [6..7] kDiffSpanFlagDirty or kDiffSpanFlagBorder
};
static_assert(sizeof(Pro7DiffSpan) == 8u && alignof(Pro7DiffSpan) == 8u,
              "Pro7DiffSpan must be 8 B, 8 B aligned");
static_assert(std::is_trivially_copyable_v<Pro7DiffSpan>);

struct alignas(64) Pro7DiffCacheKvHdr {
    uint32_t magic;                // [  0..  3] kDiffCacheMagic ("CD20")
    uint16_t version;              // [  4..  5] kDiffCacheVersion (1)
    uint16_t slot_id;              // [  6..  7] 0..kMaxPro7Slots-1
    uint32_t num_layers;           // [  8.. 11] 1..kDsaLayers
    uint32_t block_size;           // [ 12.. 15] power-of-two in [1..kDiffCacheMaxBlockSize]
    uint32_t num_dirty_spans;      // [ 16.. 19] dirty span count
    uint32_t num_border_spans;     // [ 20.. 23] border span count
    uint32_t max_border_per_block; // [ 24.. 27] capped 1-hop border tokens per block (0 = uncapped)
    uint32_t total_refresh_tokens; // [ 28.. 31] exact sum of span counts
    uint32_t base_kv_pos;          // [ 32.. 35] slot-relative base KV position
    uint32_t window_len;           // [ 36.. 39] active context/block window length (> 0)
    uint32_t flags;                // [ 40.. 43] kPro7FlagDiffDirty [| kPro7FlagDiffBorder]
    uint32_t crc32;                // [ 44.. 47] IEEE 802.3 CRC-32 over raw Pro7DiffSpan array
    uint64_t reserved_u64[25];     // [ 48..247] 0
    uint64_t checksum;             // [248..255] splitmix64_hash_bytes(this, 248)
};
static_assert(sizeof(Pro7DiffCacheKvHdr) == 256u && alignof(Pro7DiffCacheKvHdr) == 64u,
              "Pro7DiffCacheKvHdr must be exactly 256 B, 64 B aligned");
static_assert(offsetof(Pro7DiffCacheKvHdr, crc32) == 44u);
static_assert(offsetof(Pro7DiffCacheKvHdr, reserved_u64) == 48u);
static_assert(offsetof(Pro7DiffCacheKvHdr, checksum) == 248u);
static_assert(std::is_trivially_copyable_v<Pro7DiffCacheKvHdr>);

PRO7_HD uint32_t pro7_crc32_bytes(const void* data, size_t nbytes) noexcept {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < nbytes; ++i) {
        crc ^= static_cast<uint32_t>(p[i]);
        for (uint32_t b = 0u; b < 8u; ++b) {
            const uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(crc & 1u));
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

PRO7_HD constexpr uint64_t diffcache_meta_bytes(uint32_t n_spans) noexcept {
    const uint64_t raw = uint64_t{n_spans} * sizeof(Pro7DiffSpan);
    return sizeof(Pro7DiffCacheKvHdr) + ((raw + 63ull) / 64ull) * 64ull;
}

PRO7_HD constexpr uint64_t diffcache_kv_payload_bytes(
    uint32_t n_spans,
    uint32_t num_layers,
    uint32_t n_refresh_tokens,
    uint64_t row_bytes = kK4V2RowBytes) noexcept
{
    return diffcache_meta_bytes(n_spans) + uint64_t{num_layers} * uint64_t{n_refresh_tokens} * row_bytes;
}

PRO7_HD void sign_diffcache_hdr(
    Pro7DiffCacheKvHdr& hdr,
    const Pro7DiffSpan* spans,
    uint32_t total_spans) noexcept
{
    for (uint32_t i = 0u; i < 25u; ++i) hdr.reserved_u64[i] = 0ull;
    hdr.crc32 = (spans != nullptr && total_spans > 0u)
        ? pro7_crc32_bytes(spans, static_cast<size_t>(total_spans) * sizeof(Pro7DiffSpan))
        : pro7_crc32_bytes(nullptr, 0u);
    hdr.checksum = splitmix64_hash_bytes(&hdr, 248u);
}

PRO7_HD bool pro7_validate_diffcache_cmd(
    const Pro7CmdDesc& c,
    uint64_t qo_slab_bytes,
    uint64_t /*max_tokens*/,
    uint32_t num_slots,
    uint64_t eff_cap,
    uint32_t enabled_caps) noexcept
{
    if (!verify_cmd(c) || c.seq == 0u) return false;
    if (c.payload_offset % kCacheLine != 0u) return false;
    const auto op = static_cast<Pro7Opcode>(c.opcode);
    if (op != Pro7Opcode::DiffCacheKvRefresh) {
        return (c.flags & kPro7FlagDiffMask) == 0u;
    }
    if ((enabled_caps & kPro7CapDiffCacheKv) == 0u) return false;
    if ((c.flags & kPro7FlagDiffDirty) == 0u) return false;
    if (num_slots == 0u || num_slots > kMaxPro7Slots) return false;
    const bool multi_slot = (c.flags & kPro7FlagMultiSlot) != 0u;
    if (multi_slot && (c.layer >> 16) != 0u) return false;
    const uint32_t raw_layer = multi_slot ? unpack_layer(c.layer) : c.layer;
    const uint32_t slot_id   = unpack_slot(c.layer, c.flags);
    if (raw_layer >= kDsaLayers && raw_layer != kLayerAll) return false;
    if (multi_slot && slot_id >= num_slots) return false;
    if (c.n_tokens == 0u) return false;
    if (uint64_t{c.past_len} > eff_cap) return false;
    if (c.payload_bytes < diffcache_meta_bytes(1u)) return false;
    if (c.payload_offset > qo_slab_bytes || c.payload_bytes > qo_slab_bytes - c.payload_offset) return false;
    return true;
}

PRO7_HD bool pro7_validate_diffcache_hdr_and_spans(
    const Pro7DiffCacheKvHdr& hdr,
    const Pro7DiffSpan*       spans,
    uint32_t                  num_spans_avail,
    const Pro7CmdDesc&        cmd,
    uint32_t                  num_slots,
    uint64_t                  eff_cap,
    uint64_t                  row_bytes = kK4V2RowBytes) noexcept
{
    if (hdr.magic != kDiffCacheMagic || hdr.version != kDiffCacheVersion) return false;
    if (hdr.checksum != splitmix64_hash_bytes(&hdr, 248u)) return false;
    for (uint32_t i = 0u; i < 25u; ++i) {
        if (hdr.reserved_u64[i] != 0ull) return false;
    }
    if (num_slots == 0u || num_slots > kMaxPro7Slots || hdr.slot_id >= num_slots) return false;
    const bool multi_slot = (cmd.flags & kPro7FlagMultiSlot) != 0u;
    if (multi_slot && hdr.slot_id != unpack_slot(cmd.layer, cmd.flags)) return false;
    if (!multi_slot && hdr.slot_id != 0u && num_slots == 1u) return false;

    const uint32_t raw_layer = multi_slot ? unpack_layer(cmd.layer) : cmd.layer;
    if (hdr.num_layers == 0u || hdr.num_layers > kDsaLayers) return false;
    if (raw_layer < kDsaLayers && hdr.num_layers != 1u) return false;
    if (hdr.block_size == 0u || hdr.block_size > kDiffCacheMaxBlockSize) return false;
    if ((hdr.block_size & (hdr.block_size - 1u)) != 0u) return false;

    if ((hdr.flags & kPro7FlagDiffDirty) == 0u) return false;
    if ((hdr.flags & ~kPro7FlagDiffMask) != 0u) return false;
    if (hdr.flags != (cmd.flags & kPro7FlagDiffMask)) return false;

    const uint64_t total_spans_u64 = uint64_t{hdr.num_dirty_spans} + uint64_t{hdr.num_border_spans};
    if (total_spans_u64 == 0ull || total_spans_u64 > kDiffCacheMaxSpans || total_spans_u64 > num_spans_avail) {
        return false;
    }
    const uint32_t total_spans = static_cast<uint32_t>(total_spans_u64);
    if (spans == nullptr) return false;
    if (hdr.num_border_spans > 0u && (hdr.flags & kPro7FlagDiffBorder) == 0u) return false;

    const uint32_t expected_crc = pro7_crc32_bytes(
        spans, static_cast<size_t>(total_spans) * sizeof(Pro7DiffSpan));
    if (hdr.crc32 != expected_crc) return false;

    if (hdr.window_len == 0u || uint64_t{hdr.base_kv_pos} > eff_cap ||
        uint64_t{hdr.window_len} > eff_cap - hdr.base_kv_pos) {
        return false;
    }
    const uint64_t win_lo = hdr.base_kv_pos;
    const uint64_t win_hi = win_lo + hdr.window_len;

    uint32_t dirty_seen = 0u;
    uint32_t border_seen = 0u;
    uint64_t tok_sum = 0ull;
    uint64_t prev_end = 0ull;
    uint32_t cur_blk = 0xFFFFFFFFu;
    uint32_t blk_border_cnt = 0u;

    for (uint32_t i = 0u; i < total_spans; ++i) {
        const Pro7DiffSpan& sp = spans[i];
        if (sp.count == 0u) return false;
        if (sp.span_flags != kDiffSpanFlagDirty && sp.span_flags != kDiffSpanFlagBorder) return false;
        const uint64_t lo = sp.token_pos;
        const uint64_t hi = lo + sp.count;
        if (hi > uint64_t{UINT32_MAX} + 1ull) return false;
        if (lo < win_lo || hi > win_hi) return false;
        if (i > 0u && lo < prev_end) return false; // unsorted or overlapping
        prev_end = hi;
        tok_sum += sp.count;

        if (sp.span_flags == kDiffSpanFlagDirty) {
            ++dirty_seen;
        } else {
            if ((hdr.flags & kPro7FlagDiffBorder) == 0u) return false;
            ++border_seen;
            if (hdr.max_border_per_block > 0u) {
                uint64_t p = lo;
                while (p < hi) {
                    const uint32_t blk = static_cast<uint32_t>(p / hdr.block_size);
                    const uint64_t blk_end = uint64_t{blk + 1u} * hdr.block_size;
                    const uint64_t seg_end = (hi < blk_end) ? hi : blk_end;
                    const uint32_t seg_len = static_cast<uint32_t>(seg_end - p);
                    if (blk != cur_blk) {
                        cur_blk = blk;
                        blk_border_cnt = 0u;
                    }
                    if (blk_border_cnt > hdr.max_border_per_block ||
                        seg_len > hdr.max_border_per_block - blk_border_cnt) {
                        return false;
                    }
                    blk_border_cnt += seg_len;
                    p = seg_end;
                }
            }
        }
    }

    if (dirty_seen != hdr.num_dirty_spans || border_seen != hdr.num_border_spans) return false;
    if (tok_sum != hdr.total_refresh_tokens || hdr.total_refresh_tokens != cmd.n_tokens) return false;

    const uint64_t meta_b = diffcache_meta_bytes(total_spans);
    const uint64_t full_b = diffcache_kv_payload_bytes(total_spans, hdr.num_layers, hdr.total_refresh_tokens, row_bytes);
    return (cmd.payload_bytes == meta_b || cmd.payload_bytes == full_b);
}

// ---------------------------------------------------------------------------
// 4. Fail-Closed Descriptor Validation
// ---------------------------------------------------------------------------

inline bool validate_cmd(
    const Pro7CmdDesc& c,
    uint64_t qo_slab_bytes,
    uint64_t append_slab_bytes,
    uint64_t max_tokens,
    uint32_t num_slots = 1u,
    uint64_t slot_stride = 0ull,
    uint32_t enabled_caps = 0u,
    uint64_t repo_slab_tokens = 0ull) noexcept
{
    if (!verify_cmd(c) || c.seq == 0) return false;
    if (c.payload_offset % kCacheLine != 0) return false;
    if (num_slots == 0u || num_slots > kMaxPro7Slots) return false;

    const bool multi_slot = (c.flags & kPro7FlagMultiSlot) != 0u;
    const uint32_t raw_layer = multi_slot ? unpack_layer(c.layer) : c.layer;
    const uint32_t slot_id   = unpack_slot(c.layer, c.flags);
    if (multi_slot && (c.layer >> 16) != 0u) return false;
    const uint64_t eff_cap = (num_slots > 1u)
        ? ((slot_stride > 0ull) ? slot_stride : Pro7SlotPartitionPlan::build(max_tokens, num_slots).slot_stride)
        : max_tokens;

    const auto op = static_cast<Pro7Opcode>(c.opcode);
    // Wave-150-B (H154): Dirty/Border flags (0xC000) are strictly reserved for Opcode 20.
    if (op != Pro7Opcode::DiffCacheKvRefresh && (c.flags & kPro7FlagDiffMask) != 0u) return false;
    const uint32_t req_cap = required_cap_for_opcode(op);
    if (req_cap != 0u && (enabled_caps & req_cap) == 0u) return false;

    switch (op) {
        case Pro7Opcode::Noop:
            return c.payload_bytes == 0;
        case Pro7Opcode::AppendKvChunk: {
            if (raw_layer >= kDsaLayers) return false;
            if (multi_slot && slot_id >= num_slots) return false;
            if (c.n_tokens == 0 && c.aux == 0) return false;
            if (uint64_t{c.past_len} + uint64_t{c.n_tokens} > eff_cap) return false;
            const bool dual = (c.flags & kPro7FlagDualK8v8) != 0u;
            const bool has_skv = (c.flags & kPro7FlagHasSkvRes) != 0u;
            const uint32_t n_skv = has_skv ? c.aux : 0u;
            if (!has_skv && c.aux != 0u) return false;
            const uint64_t need = append_payload_bytes(c.n_tokens, n_skv, dual);
            if (c.payload_bytes < need) return false;
            return c.payload_offset <= append_slab_bytes && c.payload_bytes <= append_slab_bytes - c.payload_offset;
        }
        case Pro7Opcode::DsaDecodeStep: {
            if (raw_layer >= kDsaLayers) return false;
            if (multi_slot && slot_id >= num_slots) return false;
            if (c.n_tokens == 0 || c.n_tokens > kMaxDecodeM) return false;
            const bool causal = (c.flags & kPro7FlagCausal) != 0u;
            if (causal ? (uint64_t{c.past_len} + uint64_t{c.n_tokens} > eff_cap)
                       : (uint64_t{c.past_len} > eff_cap)) return false;
            if (c.topk == 0 || c.topk > kMaxTopK) return false;
            if ((c.flags & kPro7FlagHotPrefix) != 0u && c.aux > c.past_len) return false;
            const uint64_t need = decode_req_bytes(c.n_tokens);
            const uint64_t rsp_need = decode_rsp_bytes(c.n_tokens);
            if (c.payload_bytes < need) return false;
            if (c.payload_offset > qo_slab_bytes || c.payload_bytes > qo_slab_bytes - c.payload_offset) return false;
            return rsp_need <= qo_slab_bytes - c.payload_offset;
        }
        case Pro7Opcode::DsaPrefillChunk: {
            if (raw_layer >= kDsaLayers) return false;
            if (multi_slot && slot_id >= num_slots) return false;
            if (c.n_tokens == 0 || c.n_tokens > kMaxPrefillChunkM) return false;
            if (uint64_t{c.past_len} + uint64_t{c.n_tokens} > eff_cap) return false;
            if (c.topk == 0 || c.topk > kMaxTopK) return false;
            if ((c.flags & kPro7FlagPrefillOffload) != 0u && (c.flags & kPro7FlagHotPrefix) != 0u &&
                c.aux > c.past_len) return false;
            const uint64_t need = decode_req_bytes(c.n_tokens);
            const uint64_t rsp_need = decode_rsp_bytes(c.n_tokens);
            if (c.payload_bytes < need) return false;
            if (c.payload_offset > qo_slab_bytes || c.payload_bytes > qo_slab_bytes - c.payload_offset) return false;
            return rsp_need <= qo_slab_bytes - c.payload_offset;
        }
        case Pro7Opcode::DsaDecodeRolmR2: {
            if (raw_layer >= kDsaLayers) return false;
            if (multi_slot && slot_id >= num_slots) return false;
            if (c.n_tokens == 0 || c.n_tokens > kMaxDecodeM) return false;
            if (c.topk == 0 || c.topk > kMaxTopK) return false;
            if ((c.flags & kPro7FlagLendDonor) != 0u && uint64_t{c.aux} > eff_cap) return false;
            const uint64_t need = decode_q_attn_bytes(c.n_tokens);
            const uint64_t rsp_need = decode_rsp_bytes(c.n_tokens);
            if (c.payload_bytes < need) return false;
            if (c.payload_offset > qo_slab_bytes || c.payload_bytes > qo_slab_bytes - c.payload_offset) return false;
            return rsp_need <= qo_slab_bytes - c.payload_offset;
        }
        case Pro7Opcode::DsaDecodeBatchSlots: {
            if (c.layer >= kDsaLayers) return false;
            if (c.n_tokens == 0 || c.n_tokens > kMaxPro7Slots || c.n_tokens > num_slots) return false;
            const uint64_t need = batch_slots_req_bytes(c.n_tokens);
            const uint64_t rsp_need = batch_slots_rsp_bytes(c.n_tokens);
            if (c.payload_bytes < need) return false;
            if (c.payload_offset > qo_slab_bytes || c.payload_bytes > qo_slab_bytes - c.payload_offset) return false;
            return rsp_need <= qo_slab_bytes - c.payload_offset;
        }
        case Pro7Opcode::DsaDecodeSlotwise: {
            if (c.layer >= kDsaLayers) return false;
            if (c.n_tokens == 0u || c.n_tokens > kMaxDecodeM) return false;
            const uint64_t need = slotwise_req_bytes(c.n_tokens);
            const uint64_t rsp_need = slotwise_rsp_bytes(c.n_tokens);
            if (c.payload_bytes < need) return false;
            if (c.payload_offset > qo_slab_bytes || c.payload_bytes > qo_slab_bytes - c.payload_offset) return false;
            return rsp_need <= qo_slab_bytes - c.payload_offset;
        }
        case Pro7Opcode::DiffCacheKvRefresh:
            return pro7_validate_diffcache_cmd(c, qo_slab_bytes, max_tokens, num_slots, eff_cap, enabled_caps);
        case Pro7Opcode::ConfigureSlots: {
            if (c.layer != kLayerAll || c.payload_bytes != 0u) return false;
            if (c.n_tokens == 0u || c.n_tokens > kMaxPro7Slots) return false;
            return Pro7SlotPartitionPlan::build(max_tokens, c.n_tokens).verify_disjoint();
        }
        case Pro7Opcode::ResetSeq:
            if (raw_layer >= kDsaLayers && raw_layer != kLayerAll) return false;
            if (multi_slot && slot_id >= num_slots && slot_id != kSlotAll) return false;
            return uint64_t{c.past_len} <= eff_cap && c.payload_bytes == 0;
        case Pro7Opcode::PingRttBench:
            if (c.layer >= kDsaLayers && c.layer != kLayerAll) return false;
            return c.payload_offset <= qo_slab_bytes && c.payload_bytes <= qo_slab_bytes - c.payload_offset;
        case Pro7Opcode::Shutdown:
            return c.layer == kLayerAll && c.payload_bytes == 0;
        // --- Wave-109 Track C: Pro7Opcode 12..18 Fail-Closed Bounds Validation ---
        case Pro7Opcode::ShadowHeadSparse512:
        case Pro7Opcode::ShadowHeadAsyncAlarm: {
            if (c.layer != kLayerAll) return false;
            if (c.n_tokens == 0u || c.n_tokens > kShadowHeadMaxRows) return false;
            if (c.topk == 0u || c.topk > kShadowHeadMaxK) return false;
            if (c.payload_bytes < sizeof(Pro7ShadowHeadReqHdr)) return false;
            if (c.payload_offset > qo_slab_bytes || c.payload_bytes > qo_slab_bytes - c.payload_offset) return false;
            const uint64_t rsp_need = shadowhead_rsp_bytes(
                c.n_tokens, c.topk,
                (op == Pro7Opcode::ShadowHeadSparse512) ? kShFlagReturnLogits : (c.aux & kShFlagReturnLogits));
            return rsp_need <= qo_slab_bytes - c.payload_offset;
        }
        case Pro7Opcode::Ttt20GroundedStep: {
            if (c.layer != kLayerAll) return false;
            if (c.payload_bytes < sizeof(Pro7Ttt20StepReq)) return false;
            return c.payload_offset <= qo_slab_bytes && c.payload_bytes <= qo_slab_bytes - c.payload_offset;
        }
        case Pro7Opcode::MultimodalDispatch: {
            if (c.layer != kLayerAll) return false;
            if (c.payload_bytes < sizeof(Pro7MultimodalReq)) return false;
            return c.payload_offset <= qo_slab_bytes && c.payload_bytes <= qo_slab_bytes - c.payload_offset;
        }
        case Pro7Opcode::FouB4BranchScoreAndDecide: {
            if (c.layer != kLayerAll) return false;
            if (c.n_tokens != kFouB4NumBranches) return false;
            if (c.payload_bytes != kFouB4ReqBytes) return false;
            if (c.payload_offset > qo_slab_bytes || c.payload_bytes > qo_slab_bytes - c.payload_offset) return false;
            return kFouB4RspBytes <= qo_slab_bytes - c.payload_offset;
        }
        case Pro7Opcode::LiveMemKeyScan: {
            if (is_repo_slab_ctl(c)) return validate_repo_slab_ctl(c, append_slab_bytes, repo_slab_tokens);
            if (c.layer != kLayerAll) return false;
            if (!is_allowed_livemem_d_key(c.aux)) return false;
            if (c.topk == 0u || c.topk > kLiveMemMaxTopKCards) return false;
            if ((c.flags & kLiveMemFlagBosStripped) == 0u) return false;
            const uint64_t req_need = livemem_probe_req_bytes(c.aux);
            if (c.payload_bytes < req_need) return false;
            if (c.payload_offset > qo_slab_bytes || c.payload_bytes > qo_slab_bytes - c.payload_offset) return false;
            return sizeof(Pro7LiveMemProbeRsp) <= qo_slab_bytes - c.payload_offset;
        }
        case Pro7Opcode::LiveMemSidebandLse: {
            if (is_repo_slab_scan(c)) return validate_repo_slab_scan(c, qo_slab_bytes, repo_slab_tokens);
            if (raw_layer >= kDsaLayers) return false;
            if ((c.flags & kLiveMemFlagBosStripped) == 0u) return false;
            const uint32_t allowed_mask = ((c.flags & kLiveMemFlagSt15AllLayers) != 0u)
                ? kLiveMemAllLayersMask : kLiveMemActiveLayerMask;
            if (((1u << raw_layer) & allowed_mask) == 0u) return false;
            if (c.n_tokens == 0u || c.n_tokens > kMaxDecodeM) return false;
            const bool has_tomb = (c.flags & kLiveMemFlagBcbdTombstone) != 0u;
            const uint64_t req_need = livemem_attn_req_bytes(c.n_tokens, has_tomb);
            const uint64_t rsp_need = decode_rsp_bytes(c.n_tokens);
            if (c.payload_bytes < req_need) return false;
            if (c.payload_offset > qo_slab_bytes || c.payload_bytes > qo_slab_bytes - c.payload_offset) return false;
            return rsp_need <= qo_slab_bytes - c.payload_offset;
        }
        default:
            return false;
    }
}

inline bool validate_rsp(const Pro7RspDesc& r, uint64_t qo_slab_bytes) noexcept {
    if (!verify_rsp(r) || r.seq == 0) return false;
    if (r.payload_offset % kCacheLine != 0) return false;
    if (r.status > static_cast<uint32_t>(Pro7Status::InternalErr)) return false;
    return r.payload_offset <= qo_slab_bytes && r.payload_bytes <= qo_slab_bytes - r.payload_offset;
}

// ---------------------------------------------------------------------------
// 5. Lock-Free Cache-Line-Aligned SPSC Ring + /dev/shm Layout + mlock
// ---------------------------------------------------------------------------

template <class T, size_t N>
class alignas(kCacheLine) HostShmSpscRing {
    static_assert(N >= 2 && (N & (N - 1)) == 0, "N must be a power of two >= 2");
    static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>,
                  "ring elements must be trivially copyable");
    static_assert(std::atomic<uint64_t>::is_always_lock_free, "indices must be lock-free");

public:
    static constexpr size_t   kCapacity = N;
    static constexpr uint64_t kMask     = N - 1;

    static constexpr size_t required_bytes() noexcept { return sizeof(HostShmSpscRing); }

    static HostShmSpscRing* init_in_place(void* mem, size_t bytes) noexcept {
        if (!mem || bytes < sizeof(HostShmSpscRing)) return nullptr;
        if (reinterpret_cast<uintptr_t>(mem) % alignof(HostShmSpscRing) != 0) return nullptr;
        return new (mem) HostShmSpscRing();
    }

    HostShmSpscRing() noexcept {
        head_.store(0, std::memory_order_relaxed);
        tail_.store(0, std::memory_order_relaxed);
    }
    HostShmSpscRing(const HostShmSpscRing&) = delete;
    HostShmSpscRing& operator=(const HostShmSpscRing&) = delete;

    bool try_push(const T& v) noexcept {
        const uint64_t t = tail_.load(std::memory_order_relaxed);
        if (t - head_cache_ >= N) {
            head_cache_ = head_.load(std::memory_order_acquire);
            if (t - head_cache_ >= N) return false;
        }
        std::memcpy(&slots_[t & kMask], &v, sizeof(T));
        tail_.store(t + 1, std::memory_order_release);
        return true;
    }

    bool try_pop(T& out) noexcept {
        const uint64_t h = head_.load(std::memory_order_relaxed);
        if (h == tail_cache_) {
            tail_cache_ = tail_.load(std::memory_order_acquire);
            if (h == tail_cache_) return false;
        }
        std::memcpy(&out, &slots_[h & kMask], sizeof(T));
        head_.store(h + 1, std::memory_order_release);
        return true;
    }

    size_t size_approx() const noexcept {
        const uint64_t t = tail_.load(std::memory_order_acquire);
        const uint64_t h = head_.load(std::memory_order_acquire);
        return static_cast<size_t>(t - h);
    }

    static constexpr size_t head_offset() noexcept { return offsetof(HostShmSpscRing, head_); }
    static constexpr size_t tail_offset() noexcept { return offsetof(HostShmSpscRing, tail_); }
    static constexpr size_t slots_offset() noexcept { return offsetof(HostShmSpscRing, slots_); }

private:
    alignas(kCacheLine) std::atomic<uint64_t> head_;
    uint64_t tail_cache_ = 0;
    alignas(kCacheLine) std::atomic<uint64_t> tail_;
    uint64_t head_cache_ = 0;
    alignas(kCacheLine) T slots_[N];
};

using Pro7CmdRing = HostShmSpscRing<Pro7CmdDesc, 64>;
using Pro7RspRing = HostShmSpscRing<Pro7RspDesc, 64>;
static_assert(Pro7CmdRing::required_bytes() <= 8192u, "cmd_ring must fit in 8 KiB");
static_assert(Pro7RspRing::required_bytes() <= 8192u, "rsp_ring must fit in 8 KiB");

struct alignas(64) Pro7ShmHeader {
    uint32_t magic0;
    uint32_t magic1;
    uint32_t abi_ver;
    uint32_t flags;
    uint64_t arena_bytes;
    uint64_t max_ctx;
    uint32_t k_pro;
    uint32_t server_pid;
    uint32_t sidecar_pid;
    uint32_t reserved0;
    alignas(64) std::atomic<uint32_t> ready_flag;
    uint32_t pad_ready[15];
    alignas(64) std::atomic<uint32_t> shutdown_flag;
    uint32_t pad_shutdown[15];
    uint64_t reserved1[7];
    uint64_t checksum;
};
static_assert(sizeof(Pro7ShmHeader) == 256u && alignof(Pro7ShmHeader) == 64u);

struct Pro7ShmLayout {
    static constexpr uint64_t kHeaderOffset     = 0x00000000ull;
    static constexpr uint64_t kHeaderRegion     = 0x00001000ull;
    static constexpr uint64_t kCmdRingOffset    = 0x00001000ull;
    static constexpr uint64_t kCmdRingRegion    = 0x00002000ull;
    static constexpr uint64_t kRspRingOffset    = 0x00003000ull;
    static constexpr uint64_t kRspRingRegion    = 0x00002000ull;
    static constexpr uint64_t kQoSlabOffset     = 0x00005000ull;
    static constexpr uint64_t kQoSlotCount      = 64ull;
    static constexpr uint64_t kQoSlotBytes      = 140ull * 1024ull; // covers up to M=12 req (110,784 B) or rsp (99,072 B) in separate cmd/rsp slabs
    static constexpr uint64_t kQoSlabBytes      = kQoSlotCount * kQoSlotBytes; // 8,960 KiB
    static constexpr uint64_t kAppendSlabOffset = 0x008C5000ull;
    static constexpr uint64_t kAppendSlotCount  = 4ull;
    static constexpr uint64_t kAppendSlotBytes  = 16ull * kMiB;
    static constexpr uint64_t kAppendSlabBytes  = kAppendSlotCount * kAppendSlotBytes; // 64 MiB
    static constexpr uint64_t kTotalBytes       = kAppendSlabOffset + kAppendSlabBytes;
};
static_assert(Pro7ShmLayout::kQoSlabOffset + Pro7ShmLayout::kQoSlabBytes == Pro7ShmLayout::kAppendSlabOffset,
              "append_slab must start at 0x008C5000");
static_assert(slotwise_req_bytes(kMaxDecodeM) <= Pro7ShmLayout::kQoSlotBytes,
              "DsaDecodeSlotwise R=12 req must fit inside a 140 KiB cmd slot");
static_assert(slotwise_rsp_bytes(kMaxDecodeM) <= Pro7ShmLayout::kQoSlotBytes,
              "DsaDecodeSlotwise R=12 rsp must fit inside a 140 KiB rsp slot");
static_assert(diffcache_meta_bytes(kDiffCacheMaxSpans) <= Pro7ShmLayout::kQoSlotBytes,
              "DiffCacheKvRefresh max span metadata (256 spans) must fit inside a 140 KiB cmd slot");
static_assert(diffcache_kv_payload_bytes(32u, kDsaLayers, 32u, kK4V2RowBytes) <= Pro7ShmLayout::kQoSlotBytes,
              "DiffCacheKvRefresh 32-tok x 8L K4V2 patch must fit inside a 140 KiB cmd slot");

struct MlockResult {
    bool ok  = false;
    int  err = 0;
};

inline MlockResult mlock_region(void* p, size_t n) noexcept {
#if defined(__linux__) && !defined(__HIP_DEVICE_COMPILE__)
    if (::mlock(p, n) == 0) return {true, 0};
    return {false, errno};
#else
    (void)p;
    (void)n;
    return {false, ENOSYS};
#endif
}

inline void munlock_region(void* p, size_t n) noexcept {
#if defined(__linux__) && !defined(__HIP_DEVICE_COMPILE__)
    ::munlock(p, n);
#else
    (void)p;
    (void)n;
#endif
}

// Private sidecar diagnostics, outside the shared-memory ABI.
struct Pro7DecodeTicks {
    uint64_t staged, scanned, selected, split;
    uint32_t poll_tier; // WG0 backoff reached before this command (0, 5 or 50 ms)
};

// Host-pinned fine-grain coherent GPU mailbox (Path A default, allocated with
// hipHostMalloc(..., hipHostMallocMapped | hipHostMallocCoherent)).
// Keep scalar indices on separate 64 B cache lines to eliminate PCIe false sharing.
struct alignas(64) Pro7GpuMailbox {
    alignas(64) uint64_t gpu_cmd_tail;  // written by CPU relay (release), read by WG0 lane0 (glc acquire)
    alignas(64) uint64_t gpu_cmd_head;  // written by WG0 lane0 (release), read by CPU relay (acquire)
    alignas(64) uint64_t gpu_rsp_tail;  // written by WG0 lane0 (release), read by CPU relay (acquire)
    alignas(64) uint32_t stop_flag;     // written by CPU relay on shutdown / abort
    uint32_t             pad_stop[15];
    alignas(64) Pro7CmdDesc cmd_slots[64];
    alignas(64) Pro7RspDesc rsp_slots[64];
    alignas(64) Pro7DecodeTicks decode_ticks[64];
};
static_assert(alignof(Pro7GpuMailbox) == 64u);
static_assert(offsetof(Pro7GpuMailbox, gpu_cmd_head) - offsetof(Pro7GpuMailbox, gpu_cmd_tail) == 64u);
static_assert(offsetof(Pro7GpuMailbox, gpu_rsp_tail) - offsetof(Pro7GpuMailbox, gpu_cmd_head) == 64u);

// ---------------------------------------------------------------------------
// 6. Exact HBM2 Arena Layout Calculator (15,872 MiB Static Arena)
// ---------------------------------------------------------------------------

struct Pro7ArenaConfig {
    uint64_t arena_bytes       = kArenaBytes;
    uint64_t workspace_bytes   = kWorkspaceBytes;
    uint64_t hybtree_bytes     = kHybTreeBytes;
    uint32_t k_pro             = 0u;
    uint64_t hot_experts_bytes = 0u; // if 0 and k_pro > 0: scaled from kPro7HotExperts96Bytes
    bool     enable_box64      = true;
    bool     enable_skv        = true;
    bool     dual_k8v8         = false; // false => Y1 336 B residual; true => Dual 576 B
    bool     legacy_2592_kv    = false; // true => compare vs legacy 2,592 B/tok ledger
    uint64_t repo_slab_tokens  = 0u;    // W121-B: 5L Repo-KV slab carve-out (0 = no carve-out)
};

// Per-layer strides are 256 B aligned so 128-bit row loads stay aligned on every layer.
PRO7_HD uint64_t repo_slab_kv_stride(uint64_t tokens) noexcept {
    return align_up_u64(tokens * kK4V2RowBytes, kOffsetAlign);
}
PRO7_HD uint64_t repo_slab_idx_stride(uint64_t tokens) noexcept {
    return align_up_u64(tokens * kIdxI4RowBytes, kOffsetAlign);
}
PRO7_HD uint64_t repo_slab_bytes(uint64_t tokens) noexcept {
    return kRepoSlabLayers * (repo_slab_kv_stride(tokens) + repo_slab_idx_stride(tokens));
}

// Above this the slab alone exceeds the arena; also keeps the byte products far from overflow.
inline constexpr uint64_t kMaxRepoSlabTokens = kArenaBytes / (kRepoSlabLayers * (kK4V2RowBytes + kIdxI4RowBytes));

struct Pro7Hbm2ArenaLayout {
    bool     ok                     = false;
    uint64_t max_tokens             = 0; // fail-closed 256 B-aligned physical max tokens
    uint64_t skv_slots_per_layer    = 0;
    uint64_t sp_table_cap_per_layer = 0; // 2x skv_slots_per_layer
    uint64_t box64_blocks_per_layer = 0;
    uint64_t pin_words_per_layer    = 0; // uint32_t words

    // 256 B-aligned byte offsets inside the single static HBM2 arena
    uint64_t off_k4v2               = 0;
    uint64_t bytes_k4v2             = 0;
    uint64_t off_idx_i4             = 0;
    uint64_t bytes_idx_i4           = 0;
    uint64_t off_box64_meta         = 0;
    uint64_t bytes_box64_meta       = 0;
    uint64_t off_box64_minmax       = 0;
    uint64_t bytes_box64_minmax     = 0;
    uint64_t off_skv_pool           = 0;
    uint64_t bytes_skv_pool         = 0;
    uint64_t off_pin_bitmap         = 0;
    uint64_t bytes_pin_bitmap       = 0;
    uint64_t off_sp_index           = 0;
    uint64_t bytes_sp_index         = 0;
    uint64_t off_hybtree            = 0;
    uint64_t bytes_hybtree          = 0;
    uint64_t off_hot_experts        = 0;
    uint64_t bytes_hot_experts      = 0;
    uint64_t off_workspace          = 0;
    uint64_t bytes_workspace        = 0;
    uint64_t off_repo_kv            = 0; // W121-B 5L Repo-KV slab, behind everything else
    uint64_t bytes_repo_kv          = 0;
    uint64_t off_repo_idx           = 0;
    uint64_t bytes_repo_idx         = 0;
    uint64_t repo_slab_tokens       = 0;

    uint64_t aligned_total_bytes    = 0;
    uint64_t arena_bytes            = 0;
    uint64_t free_bytes             = 0;

    // Effective average bytes/token across all 8 layers (exact rational = num/100).
    static constexpr double effective_bytes_per_tok(const Pro7ArenaConfig& cfg) noexcept {
        if (cfg.legacy_2592_kv) return 2592.0;
        double b = 2496.0; // 8 * (240 + 72)
        if (cfg.enable_box64) b += 17.0; // 8 * (136 / 64)
        if (cfg.enable_skv) {
            const double row = cfg.dual_k8v8 ? 576.0 : 336.0;
            b += 8.0 * (row / 50.0); // 53.76 (Y1) or 92.16 (Dual)
            b += 1.0;                // pin_bitmap: 1 bit/tok/L = 8 bits/tok
            b += 1.28;               // 2x load * 4 B/entry * 0.02 * 8 L
        }
        return b;
    }

    static constexpr uint64_t resolved_hot_experts_bytes(const Pro7ArenaConfig& cfg) noexcept {
        if (cfg.hot_experts_bytes > 0) return cfg.hot_experts_bytes;
        if (cfg.k_pro == 0) return 0ull;
        if (cfg.k_pro == 96u) return kPro7HotExperts96Bytes;
        __extension__ using u128_t = unsigned __int128;
        return static_cast<uint64_t>(
            (static_cast<u128_t>(kPro7HotExperts96Bytes) * cfg.k_pro + 48u) / 96u);
    }

    // Analytic W93-R3 linear token estimate (rounded to nearest token, matching spec table §1.2:
    //   k_pro=0  -> 6,201,033 (floor 6,201,032, ratio 6,201,032.5238)
    //   k_pro=96 -> 4,723,563 (floor 4,723,563, ratio 4,723,563.3728)).
    static double analytic_max_tokens_exact(const Pro7ArenaConfig& cfg) noexcept {
        const uint64_t hot = resolved_hot_experts_bytes(cfg);
        if (cfg.repo_slab_tokens > kMaxRepoSlabTokens) return 0.0;
        const uint64_t fixed = cfg.workspace_bytes + cfg.hybtree_bytes + hot + repo_slab_bytes(cfg.repo_slab_tokens);
        if (cfg.arena_bytes <= fixed) return 0.0;
        const uint64_t room = cfg.arena_bytes - fixed;
        return static_cast<double>(room) / effective_bytes_per_tok(cfg);
    }

    static uint64_t analytic_max_tokens_rounded(const Pro7ArenaConfig& cfg) noexcept {
        return static_cast<uint64_t>(std::llround(analytic_max_tokens_exact(cfg)));
    }

    static Pro7Hbm2ArenaLayout build(uint64_t req_tokens, const Pro7ArenaConfig& cfg = {}) noexcept {
        Pro7Hbm2ArenaLayout out{};
        out.arena_bytes = cfg.arena_bytes;
        if (req_tokens == 0 || cfg.legacy_2592_kv) return out;
        // d_scores is sized by the session pool, so the slab may not be longer than that pool.
        if (cfg.repo_slab_tokens > req_tokens || cfg.repo_slab_tokens > kMaxRepoSlabTokens) return out;

        const uint64_t nblk = (req_tokens + kBoxBlockSize - 1ull) / kBoxBlockSize;
        const uint64_t skv_slots = cfg.enable_skv ? ((req_tokens + kSkvP02Denom - 1ull) / kSkvP02Denom) : 0ull;
        const uint64_t sp_cap = cfg.enable_skv ? (kSkvLoadFactor * skv_slots) : 0ull;
        const uint64_t pin_words = cfg.enable_skv ? ((req_tokens + 31ull) / 32ull) : 0ull;
        const uint64_t pin_bytes_per_l = cfg.enable_skv ? (pin_words * sizeof(uint32_t)) : 0ull;
        const uint64_t skv_row_b = cfg.dual_k8v8 ? kSkvDualRowBytes : kSkvResY1RowBytes;

        const uint64_t b_k4v2 = uint64_t{kDsaLayers} * req_tokens * kK4V2RowBytes;
        const uint64_t b_idx  = uint64_t{kDsaLayers} * req_tokens * kIdxI4RowBytes;
        const uint64_t b_b64m = cfg.enable_box64 ? (uint64_t{kDsaLayers} * nblk * kBox64MetaBytes) : 0ull;
        const uint64_t b_b64x = cfg.enable_box64 ? (uint64_t{kDsaLayers} * nblk * kBox64MinMaxBytes) : 0ull;
        const uint64_t b_skv  = cfg.enable_skv ? (uint64_t{kDsaLayers} * skv_slots * skv_row_b) : 0ull;
        const uint64_t b_pin  = cfg.enable_skv ? (uint64_t{kDsaLayers} * pin_bytes_per_l) : 0ull;
        const uint64_t b_spi  = cfg.enable_skv ? (uint64_t{kDsaLayers} * sp_cap * kSkvIndexEntryBytes) : 0ull;
        const uint64_t b_hyb  = cfg.hybtree_bytes;
        const uint64_t b_hot  = resolved_hot_experts_bytes(cfg);
        const uint64_t b_ws   = cfg.workspace_bytes;

        uint64_t off = 0ull;
        auto place = [&](uint64_t sz, uint64_t& slot_off, uint64_t& slot_sz) -> bool {
            slot_off = off;
            slot_sz = sz;
            if (sz == 0) return true;
            const uint64_t a = align_up_u64(sz, kOffsetAlign);
            if (a > UINT64_MAX - off) return false;
            off += a;
            return true;
        };

        if (!place(b_k4v2, out.off_k4v2, out.bytes_k4v2)) return out;
        if (!place(b_idx,  out.off_idx_i4, out.bytes_idx_i4)) return out;
        if (!place(b_b64m, out.off_box64_meta, out.bytes_box64_meta)) return out;
        if (!place(b_b64x, out.off_box64_minmax, out.bytes_box64_minmax)) return out;
        if (!place(b_skv,  out.off_skv_pool, out.bytes_skv_pool)) return out;
        if (!place(b_pin,  out.off_pin_bitmap, out.bytes_pin_bitmap)) return out;
        if (!place(b_spi,  out.off_sp_index, out.bytes_sp_index)) return out;
        if (!place(b_hyb,  out.off_hybtree, out.bytes_hybtree)) return out;
        if (!place(b_hot,  out.off_hot_experts, out.bytes_hot_experts)) return out;
        if (!place(b_ws,   out.off_workspace, out.bytes_workspace)) return out;
        if (!place(kRepoSlabLayers * repo_slab_kv_stride(cfg.repo_slab_tokens),
                   out.off_repo_kv, out.bytes_repo_kv)) return out;
        if (!place(kRepoSlabLayers * repo_slab_idx_stride(cfg.repo_slab_tokens),
                   out.off_repo_idx, out.bytes_repo_idx)) return out;

        out.aligned_total_bytes = off;
        if (off > cfg.arena_bytes) return out;

        out.ok = true;
        out.max_tokens = req_tokens;
        out.skv_slots_per_layer = skv_slots;
        out.sp_table_cap_per_layer = sp_cap;
        out.box64_blocks_per_layer = nblk;
        out.pin_words_per_layer = pin_words;
        out.free_bytes = cfg.arena_bytes - off;
        out.repo_slab_tokens = cfg.repo_slab_tokens;
        return out;
    }

    // Fail-closed binary search for the exact maximum 256 B-aligned token count fitting arena_bytes.
    static Pro7Hbm2ArenaLayout build_max_fit(const Pro7ArenaConfig& cfg = {}) noexcept {
        const uint64_t est = analytic_max_tokens_rounded(cfg);
        uint64_t lo = cfg.repo_slab_tokens; // build() rejects a pool shorter than the slab
        uint64_t hi = est + 1024ull;
        while (lo < hi) {
            const uint64_t mid = lo + (hi - lo + 1ull) / 2ull;
            if (build(mid, cfg).ok) lo = mid;
            else hi = mid - 1ull;
        }
        return build(lo, cfg);
    }

    // Per-layer sub-slice byte offsets (tightly packed within each region, aligned up to 16 B per layer
    // only? Wait: per-token rows are already 16B/8B aligned; check layer stride).
    uint64_t layer_k4v2_off(uint32_t layer) const noexcept {
        return off_k4v2 + uint64_t{layer} * (bytes_k4v2 / kDsaLayers);
    }
    uint64_t layer_idx_off(uint32_t layer) const noexcept {
        return off_idx_i4 + uint64_t{layer} * (bytes_idx_i4 / kDsaLayers);
    }
    uint64_t layer_box64_meta_off(uint32_t layer) const noexcept {
        return off_box64_meta + uint64_t{layer} * (bytes_box64_meta / kDsaLayers);
    }
    uint64_t layer_box64_minmax_off(uint32_t layer) const noexcept {
        return off_box64_minmax + uint64_t{layer} * (bytes_box64_minmax / kDsaLayers);
    }
    uint64_t layer_skv_pool_off(uint32_t layer) const noexcept {
        return off_skv_pool + uint64_t{layer} * (bytes_skv_pool / kDsaLayers);
    }
    uint64_t layer_pin_bitmap_off(uint32_t layer) const noexcept {
        return off_pin_bitmap + uint64_t{layer} * (bytes_pin_bitmap / kDsaLayers);
    }
    uint64_t layer_sp_index_off(uint32_t layer) const noexcept {
        return off_sp_index + uint64_t{layer} * (bytes_sp_index / kDsaLayers);
    }
    // qo in 3..7
    uint64_t repo_kv_off(uint32_t qo) const noexcept {
        return off_repo_kv + uint64_t{qo - kRepoSlabFirstQo} * (bytes_repo_kv / kRepoSlabLayers);
    }
    uint64_t repo_idx_off(uint32_t qo) const noexcept {
        return off_repo_idx + uint64_t{qo - kRepoSlabFirstQo} * (bytes_repo_idx / kRepoSlabLayers);
    }
};

// ---------------------------------------------------------------------------
// 7. Portable FP16 / EDEN Constants & Rademacher Signs (CPU + gfx906 Exact)
// ---------------------------------------------------------------------------

inline constexpr uint32_t kEdenRoleKey     = 0x4B455931u; // "KEY1"
inline constexpr uint32_t kEdenRoleValue   = 0x56414C31u; // "VAL1"
inline constexpr uint64_t kEdenDefaultSeed = 0x4544454E5F4B5631ULL;

PRO7_HD float pro7_lloyd4(uint32_t code) noexcept {
    constexpr float kLut[16] = {
        -2.7325896f, -2.0690172f, -1.6180464f, -1.2562312f,
        -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
         0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,
         1.2562312f,  1.6180464f,  2.0690172f,  2.7325896f
    };
    return kLut[code & 0xFu];
}

PRO7_HD float pro7_lloyd2(uint32_t code) noexcept {
    constexpr float kLut[4] = {
        -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f
    };
    return kLut[code & 0x3u];
}

PRO7_HD float pro7_rademacher_sign(uint32_t layer_idx, uint32_t role_tag, uint32_t dim,
                                   uint64_t base_seed = kEdenDefaultSeed) noexcept {
    uint64_t state = base_seed
                   ^ (static_cast<uint64_t>(layer_idx) * 0xD1B54A32D192ED03ULL)
                   ^ (static_cast<uint64_t>(role_tag) * 0x94D049BB133111EBULL);
    const uint32_t word_idx = dim >> 6;
    const uint32_t bit_idx  = dim & 63u;
    uint64_t bits = 0;
    for (uint32_t w = 0; w <= word_idx; ++w) {
        state += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        bits = z ^ (z >> 31);
    }
    return ((bits >> bit_idx) & 1ULL) ? 1.0f : -1.0f;
}

PRO7_HD float pro7_u32_to_f32(uint32_t u) noexcept {
    return std::bit_cast<float>(u);
}

PRO7_HD uint32_t pro7_f32_to_u32(float f) noexcept {
    return std::bit_cast<uint32_t>(f);
}

PRO7_HD float pro7_fp16_to_f32(uint16_t h) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<float>(__builtin_bit_cast(_Float16, h));
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            out = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return pro7_u32_to_f32(out);
#endif
}

PRO7_HD uint16_t pro7_f32_to_fp16(float value) noexcept {
    const uint32_t f = pro7_f32_to_u32(value);
    const uint32_t absx = f & 0x7FFFFFFFu;
    const uint16_t sign = static_cast<uint16_t>((f >> 16) & 0x8000u);
    if (absx >= 0x7F800000u) {
        return (absx > 0x7F800000u) ? static_cast<uint16_t>(sign | 0x7E00u)
                                    : static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (absx > 0x477FE000u) return static_cast<uint16_t>(sign | 0x7C00u);
    if (absx < 0x33000000u) return sign;
    int32_t exp = static_cast<int32_t>((absx >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = absx & 0x007FFFFFu;
    if (exp <= 0) {
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t half = 1u << (shift - 1u);
        const uint32_t rem_mask = (1u << shift) - 1u;
        const uint32_t rem = mant & rem_mask;
        uint32_t om = mant >> shift;
        if (rem > half || (rem == half && (om & 1u) != 0u)) ++om;
        return static_cast<uint16_t>(sign | om);
    }
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t om = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (om & 1u) != 0u)) {
        ++om;
        if (om == 0x0400u) {
            om = 0u;
            ++exp;
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | om);
}

// ---------------------------------------------------------------------------
// 7b. Deterministic FoU-B4 Decision Core (Shared CPU + gfx906 Exact Parity)
//     Pairwise WideRes dot-product index mapping for 0 <= i <= j < 4:
//       (0,0)->0, (0,1)->1, (0,2)->2, (0,3)->3,
//       (1,1)->4, (1,2)->5, (1,3)->6,
//       (2,2)->7, (2,3)->8, (3,3)->9.
// ---------------------------------------------------------------------------

PRO7_HD uint32_t fou_b4_pair_index(uint32_t i, uint32_t j) noexcept {
    const uint32_t lo = (i <= j) ? i : j;
    const uint32_t hi = (i <= j) ? j : i;
    return lo * 4u - (lo * (lo + 1u)) / 2u + hi;
}

PRO7_HD bool fou_b4_decide_from_dots(
    const Pro7FouB4Req& req,
    const float         dots10[10],
    float               turnaround_us,
    Pro7FouB4Rsp&       rsp) noexcept
{
    rsp = Pro7FouB4Rsp{};
    if (!validate_fou_b4_req_hdr(req.hdr)) {
        rsp.seq = req.hdr.seq;
        rsp.status = static_cast<uint32_t>(Pro7Status::BadDesc);
        rsp.collapse_mode = static_cast<uint32_t>(Pro7FouCollapseMode::HardSelect);
        rsp.verbal_transfer_branch = -1;
        rsp.rewind_target_pos = -1;
        rsp.ban_token_id = -1;
        sign_fou_b4_rsp(rsp);
        return false;
    }

    // Build exact pairwise WideRes cosine similarity matrix dup[4][4]
    float norms[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t i = 0u; i < kFouB4NumBranches; ++i) {
        const float d_ii = dots10[fou_b4_pair_index(i, i)];
        norms[i] = (pro7_f32_isfinite(d_ii) && d_ii > 0.0f) ? sqrtf(d_ii) : 0.0f;
    }
    for (uint32_t i = 0u; i < kFouB4NumBranches; ++i) {
        for (uint32_t j = 0u; j < kFouB4NumBranches; ++j) {
            if (i == j) {
                rsp.dup[i][j] = 1.0f;
            } else {
                const float denom = norms[i] * norms[j];
                float c = (denom > 1.0e-12f) ? (dots10[fou_b4_pair_index(i, j)] / denom) : 0.0f;
                if (!pro7_f32_isfinite(c)) c = 0.0f;
                if (c > 1.0f) c = 1.0f;
                if (c < -1.0f) c = -1.0f;
                rsp.dup[i][j] = c;
            }
        }
    }

    // Compute per-branch composite score & extract telemetry
    constexpr float kDeadScore = -3.402823466e+38f;
    uint32_t alive_cnt = 0u;
    uint32_t doomed_cnt = 0u;
    uint32_t out_alive_mask = 0u;
    for (uint32_t b = 0u; b < kFouB4NumBranches; ++b) {
        const bool alive = ((req.hdr.alive_mask >> b) & 1u) != 0u;
        const float q_raw = req.branches[b].telemetry_f32[0];
        const float pd    = req.branches[b].telemetry_f32[1];
        const float ev    = req.branches[b].telemetry_f32[2];
        const float pd_c  = pro7_f32_isfinite(pd) ? ((pd < 0.0f) ? 0.0f : ((pd > 1.0f) ? 1.0f : pd)) : 1.0f;
        const float ev_c  = pro7_f32_isfinite(ev) ? ev : 0.0f;
        const float qr_c  = pro7_f32_isfinite(q_raw) ? q_raw : 0.0f;
        rsp.p_doom[b] = pd_c;
        rsp.e_vals[b] = ev_c;
        if (alive) {
            ++alive_cnt;
            if (pd_c >= 0.85f) ++doomed_cnt;
            if (pd_c < 0.90f) out_alive_mask |= (1u << b);
            rsp.scores[b] = qr_c - 0.5f * pd_c + 0.1f * ev_c;
        } else {
            rsp.scores[b] = kDeadScore;
        }
    }

    // Deterministic winner & runner-up selection with SplitMix64 tie-break
    auto better_branch = [&](uint32_t a, uint32_t b) noexcept -> bool {
        const float sa = rsp.scores[a];
        const float sb = rsp.scores[b];
        const float diff = sa - sb;
        if (diff > 1.0e-6f) return true;
        if (diff < -1.0e-6f) return false;
        const uint64_t ka = fou_b4_tiebreak_key(req.hdr.seq, req.hdr.pos, a);
        const uint64_t kb = fou_b4_tiebreak_key(req.hdr.seq, req.hdr.pos, b);
        if (ka != kb) return ka > kb;
        return a < b;
    };

    uint32_t winner = 0u;
    bool have_winner = false;
    for (uint32_t b = 0u; b < kFouB4NumBranches; ++b) {
        if (((req.hdr.alive_mask >> b) & 1u) == 0u) continue;
        if (!have_winner || better_branch(b, winner)) {
            winner = b;
            have_winner = true;
        }
    }
    int32_t runner_up = -1;
    for (uint32_t b = 0u; b < kFouB4NumBranches; ++b) {
        if (b == winner || ((req.hdr.alive_mask >> b) & 1u) == 0u) continue;
        if (runner_up < 0 || better_branch(b, static_cast<uint32_t>(runner_up))) {
            runner_up = static_cast<int32_t>(b);
        }
    }

    // Decision logic with strict Anti-Livelock Hysteresis + HARD_SELECT enforcement
    const bool force_collapse = (req.hdr.flags & kFouFlagForceCollapse) != 0u;
    const bool can_rewind =
        (req.hdr.rewinds_used < kFouB4MaxRewindsPerTurn) &&
        (req.hdr.tokens_since_rewind >= kFouB4MinForwardProgress) &&
        (req.hdr.pos > req.hdr.anchor_pos);

    Pro7FouAction action = Pro7FouAction::KeepSolo;
    int32_t verbal_branch = -1;
    int32_t rewind_target = -1;
    int32_t ban_tok = -1;
    uint32_t final_mask = (out_alive_mask != 0u) ? out_alive_mask : (1u << winner);

    if (alive_cnt > 0u && doomed_cnt == alive_cnt && can_rewind) {
        action = Pro7FouAction::TriggerRewindAk5;
        const uint32_t raw_span = req.hdr.pos - req.hdr.anchor_pos;
        const uint32_t clamped_span = (raw_span > kFouB4MaxRewindSpan) ? kFouB4MaxRewindSpan : raw_span;
        rewind_target = static_cast<int32_t>(req.hdr.pos - clamped_span);
        const float cand_f = req.branches[winner].telemetry_f32[6];
        if (pro7_f32_isfinite(cand_f) && cand_f >= 0.0f && cand_f < static_cast<float>(kShadowHeadVocabSize)) {
            ban_tok = static_cast<int32_t>(cand_f);
        }
        final_mask = (1u << winner);
    } else if (force_collapse || (req.hdr.step_in_fork >= req.hdr.l_fork && req.hdr.l_fork > 0u)) {
        action = Pro7FouAction::CollapseHardSelect;
        final_mask = (1u << winner);
        if ((req.hdr.flags & kFouFlagVerbalTransfer) != 0u &&
            req.hdr.l_fork >= kFouB4VerbalMinLFork &&
            runner_up >= 0 &&
            rsp.dup[winner][runner_up] < kFouB4VerbalMaxDup &&
            rsp.scores[runner_up] >= kFouB4VerbalMinRunnerScore) {
            verbal_branch = runner_up;
        }
    } else if (req.hdr.step_in_fork > 0u) {
        action = Pro7FouAction::ContinueFork;
        final_mask |= (1u << winner);
    } else {
        const float h_fp16 = req.branches[winner].telemetry_f32[3];
        const float margin = req.branches[winner].telemetry_f32[4];
        const float kl     = req.branches[winner].telemetry_f32[5];
        const bool unc_hit =
            (pro7_f32_isfinite(h_fp16) && h_fp16 > kFouB4TauEntropy) ||
            (pro7_f32_isfinite(margin) && margin < kFouB4DeltaMargin) ||
            (pro7_f32_isfinite(kl) && kl > kFouB4TauKl);
        if (unc_hit && req.hdr.tokens_since_rewind >= kFouB4CooldownTokens) {
            action = Pro7FouAction::TriggerForkB4;
            final_mask = 0xFu;
        } else {
            action = Pro7FouAction::KeepSolo;
            final_mask = (1u << winner);
        }
    }

    rsp.seq = req.hdr.seq;
    rsp.action = static_cast<uint32_t>(action);
    rsp.winner_branch = winner;
    rsp.alive_mask = final_mask;
    rsp.collapse_mode = static_cast<uint32_t>(Pro7FouCollapseMode::HardSelect);
    rsp.verbal_transfer_branch = verbal_branch;
    rsp.rewind_target_pos = rewind_target;
    rsp.ban_token_id = ban_tok;
    rsp.status = static_cast<uint32_t>(Pro7Status::Ok);
    rsp.turnaround_us = turnaround_us;
    rsp.reserved_u32 = 0u;
    sign_fou_b4_rsp(rsp);
    return true;
}

inline bool fou_b4_decide_cpu(const Pro7FouB4Req& req, Pro7FouB4Rsp& rsp, float turnaround_us = 130.3f) noexcept {
    if (!validate_fou_b4_req(req)) {
        rsp = Pro7FouB4Rsp{};
        rsp.seq = req.hdr.seq;
        rsp.status = static_cast<uint32_t>(Pro7Status::BadDesc);
        rsp.collapse_mode = static_cast<uint32_t>(Pro7FouCollapseMode::HardSelect);
        rsp.verbal_transfer_branch = -1;
        rsp.rewind_target_pos = -1;
        rsp.ban_token_id = -1;
        sign_fou_b4_rsp(rsp);
        return false;
    }
    float dots10[10] = {};
    for (uint32_t i = 0u; i < kFouB4NumBranches; ++i) {
        for (uint32_t j = i; j < kFouB4NumBranches; ++j) {
            float acc = 0.0f;
            for (uint32_t k = 0u; k < kFouB4WideResElems; ++k) {
                acc = std::fma(
                    pro7_fp16_to_f32(req.branches[i].wideres_fp16[k]),
                    pro7_fp16_to_f32(req.branches[j].wideres_fp16[k]),
                    acc);
            }
            dots10[fou_b4_pair_index(i, j)] = acc;
        }
    }
    return fou_b4_decide_from_dots(req, dots10, turnaround_us, rsp);
}

// ---------------------------------------------------------------------------
// 8. Pure-Logic Preflight Validator (Sidecar-Specific + Pop!_OS Guard)
// ---------------------------------------------------------------------------

enum class PreflightSeverity : uint8_t { Warn = 0, Error = 1 };

struct PreflightFinding {
    PreflightSeverity severity = PreflightSeverity::Error;
    std::string_view  code;
    std::string       message;
};

struct Pro7SidecarPreflightInput {
    std::vector<std::string> amd_agents;
    std::vector<std::pair<std::string, std::string>> env;
    std::string kernel_cmdline;
    std::string os_id;
    bool        cmdline_is_live_proc = true;
    uint64_t    arena_bytes          = kArenaBytes;
    bool        memlock_unlimited    = true;
    uint64_t    memlock_bytes        = 0;
    bool        rocr_visible_set     = false;
    std::string rocr_visible_value;
};

struct Pro7SidecarPreflightResult {
    std::vector<PreflightFinding> findings;
    bool ok() const noexcept {
        for (const auto& f : findings) {
            if (f.severity == PreflightSeverity::Error) return false;
        }
        return true;
    }
    bool has(std::string_view code) const noexcept {
        for (const auto& f : findings) {
            if (f.code == code) return true;
        }
        return false;
    }
    size_t error_count() const noexcept {
        size_t n = 0;
        for (const auto& f : findings) n += (f.severity == PreflightSeverity::Error) ? 1u : 0u;
        return n;
    }
};

namespace detail {

inline bool starts_with_sv(std::string_view s, std::string_view p) noexcept {
    return s.size() >= p.size() && s.substr(0, p.size()) == p;
}

inline bool cmdline_get_sv(std::string_view cmdline, std::string_view key, std::string_view& value) noexcept {
    bool found = false;
    size_t i = 0;
    while (i < cmdline.size()) {
        while (i < cmdline.size() && (cmdline[i] == ' ' || cmdline[i] == '\t' || cmdline[i] == '\n')) ++i;
        const size_t b = i;
        while (i < cmdline.size() && cmdline[i] != ' ' && cmdline[i] != '\t' && cmdline[i] != '\n') ++i;
        const std::string_view tok = cmdline.substr(b, i - b);
        if (tok.empty()) continue;
        const size_t eq = tok.find('=');
        if (tok.substr(0, eq) == key) {
            found = true;
            value = (eq == std::string_view::npos) ? std::string_view{} : tok.substr(eq + 1);
        }
    }
    return found;
}

inline bool parse_u64_dec(std::string_view s, uint64_t& out) noexcept {
    if (s.empty() || s.size() > 19) return false;
    uint64_t v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        v = v * 10ull + static_cast<uint64_t>(c - '0');
    }
    out = v;
    return true;
}

} // namespace detail

inline Pro7SidecarPreflightResult evaluate_preflight(const Pro7SidecarPreflightInput& in) {
    Pro7SidecarPreflightResult r;
    auto err = [&](std::string_view code, std::string msg) {
        r.findings.push_back({PreflightSeverity::Error, code, std::move(msg)});
    };
    auto warn = [&](std::string_view code, std::string msg) {
        r.findings.push_back({PreflightSeverity::Warn, code, std::move(msg)});
    };

    size_t n_906 = 0;
    bool igpu = false;
    const std::string* gfx906 = nullptr;
    for (const auto& a : in.amd_agents) {
        if (detail::starts_with_sv(a, "gfx906")) { ++n_906; gfx906 = &a; }
        if (detail::starts_with_sv(a, "gfx1036")) igpu = true;
    }
    if (in.amd_agents.size() > 1) {
        warn("MULTI_AGENT_VISIBLE", "Sidecar prefers ROCR_VISIBLE_DEVICES isolating exactly 1 gfx906 agent");
    }
    if (in.amd_agents.size() > 2) {
        err("AMD_AGENT_COUNT", "More than 2 AMD agents visible (ROCm#2936 multi-agent SIGSEGV risk)");
    }
    if (igpu) {
        err("IGPU_GFX1036", "7950X3D iGPU (gfx1036) is visible: disable in BIOS or mask with ROCR_VISIBLE_DEVICES");
    }
    if (n_906 != 1) {
        err("NO_GFX906", "Exactly one gfx906 (Radeon Pro VII) agent is required for megaslot-pro7-sidecar");
    } else if (gfx906->find("sramecc+") == std::string::npos) {
        err("ECC_OFF", "gfx906 must report sramecc+ (HBM2 ECC ON)");
    }

    if (!in.rocr_visible_set || in.rocr_visible_value.empty()) {
        err("ROCR_VISIBLE_UNSET", "ROCR_VISIBLE_DEVICES must be set to the Pro VII GPU UUID or index");
    }

    auto env_get = [&](std::string_view name, std::string_view& val) {
        bool f = false;
        for (const auto& kv : in.env) {
            if (kv.first == name) { f = true; val = kv.second; }
        }
        return f;
    };
    std::string_view ev;
    if (env_get("HSA_OVERRIDE_GFX_VERSION", ev)) {
        err("HSA_OVERRIDE_SET", "HSA_OVERRIDE_GFX_VERSION must be unset");
    }
    if (!env_get("HSA_USERPTR_FOR_PAGED_MEM", ev) || ev != "0") {
        err("HSA_USERPTR", "HSA_USERPTR_FOR_PAGED_MEM must be set to 0");
    }
    if (!env_get("HSA_SVM_FOR_PAGED_MEM", ev) || ev != "0") {
        err("HSA_SVM", "HSA_SVM_FOR_PAGED_MEM must be set to 0");
    }

    std::string_view cv;
    if (!detail::cmdline_get_sv(in.kernel_cmdline, "amdgpu.vm_fragment_size", cv) || cv != "9") {
        err("VM_FRAGMENT_SIZE", "amdgpu.vm_fragment_size=9 is required");
    }
    uint64_t pages = 0;
    if (!detail::cmdline_get_sv(in.kernel_cmdline, "ttm.pages_limit", cv) || !detail::parse_u64_dec(cv, pages)) {
        err("TTM_PAGES_LIMIT", "ttm.pages_limit=<decimal_pages> is required");
    } else {
        const uint64_t need = in.arena_bytes + kPinnedHeadroomBytes;
        if (pages <= UINT64_MAX / kTtmPageBytes && pages * kTtmPageBytes < need) {
            err("TTM_PAGES_LIMIT", "ttm.pages_limit is below arena + 1 GiB pinned headroom");
        }
    }
    if (detail::cmdline_get_sv(in.kernel_cmdline, "amdgpu.ras_enable", cv) && cv == "0") {
        err("RAS_DISABLED", "amdgpu.ras_enable=0 disables HBM2 ECC (breaks sramecc+)");
    }
    if (!detail::cmdline_get_sv(in.kernel_cmdline, "pcie_aspm", cv) || cv != "off") {
        warn("PCIE_ASPM", "pcie_aspm=off is recommended for OCuLink x4 stability");
    }
    if (!detail::cmdline_get_sv(in.kernel_cmdline, "iommu", cv) || cv != "pt") {
        warn("IOMMU_PT", "iommu=pt is recommended for multi-GPU stability");
    }
    if (in.os_id == "pop" && !in.cmdline_is_live_proc) {
        err("POP_CMDLINE_NOT_LIVE", "Pop!_OS uses kernelstub/systemd-boot; verify live /proc/cmdline");
    }
    if (!in.memlock_unlimited && in.memlock_bytes < Pro7ShmLayout::kTotalBytes) {
        err("ULIMIT_MEMLOCK", "ulimit -l is too small to mlock /dev/shm mapping (~73 MiB)");
    }
    return r;
}

} // namespace pro7_sidecar
} // namespace hf
