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
inline constexpr uint32_t kMaxDecodeM         = 8u;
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
    DsaDecodeStep       = 2, // DSA_DECODE_STEP (M in [1..8])
    DsaPrefillChunk     = 3, // DSA_PREFILL_CHUNK (M in [1..2048])
    ResetSeq            = 4, // RESET_SEQ (O(1) reset or truncate to past_len)
    PingRttBench        = 5, // PING_RTT_BENCH (doorbell + payload echo)
    Shutdown            = 6, // SHUTDOWN (clean persistent-kernel exit)
    Ep2LoadExpert       = 7, // separate EP2 channel, never accepted by validate_cmd
    Ep2RunLayer         = 8,
    // --- Wave-108A Append-Only Extensions (zero ABI break, kShmAbiVer == 1) ---
    DsaDecodeRolmR2     = 9,  // ROLM Pass-2 / LEND donor qo=7 far-query (q_attn only, 0 indexer scan)
    DsaDecodeBatchSlots = 10, // Batched B=1..4 disjoint multi-slot remote-DSA in 1 OCuLink RPC
    ConfigureSlots      = 11, // Partition 6.20M HBM2 into B in [1..4] disjoint Box64-aligned slots
};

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

// Sidecar capability bits advertised in Pro7ShmHeader::flags (bits 16..23; 0 on legacy sidecars).
inline constexpr uint32_t kPro7CapMultiSlot       = 1u << 16;
inline constexpr uint32_t kPro7CapRolmR2          = 1u << 17;
inline constexpr uint32_t kPro7CapPrefillOffload  = 1u << 18;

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

inline constexpr uint32_t kShmMagic0 = 0x5250534Du; // "MSPR"
inline constexpr uint32_t kShmMagic1 = 0x31563730u; // "07V1"
inline constexpr uint32_t kShmAbiVer = 1u;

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
// 4. Fail-Closed Descriptor Validation
// ---------------------------------------------------------------------------

inline bool validate_cmd(
    const Pro7CmdDesc& c,
    uint64_t qo_slab_bytes,
    uint64_t append_slab_bytes,
    uint64_t max_tokens,
    uint32_t num_slots = 1u,
    uint64_t slot_stride = 0ull) noexcept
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
    static constexpr uint64_t kQoSlotBytes      = 140ull * 1024ull; // covers up to M=8 Q (73,856 B) + O (66,048 B)
    static constexpr uint64_t kQoSlabBytes      = kQoSlotCount * kQoSlotBytes; // 8,960 KiB
    static constexpr uint64_t kAppendSlabOffset = 0x008C5000ull;
    static constexpr uint64_t kAppendSlotCount  = 4ull;
    static constexpr uint64_t kAppendSlotBytes  = 16ull * kMiB;
    static constexpr uint64_t kAppendSlabBytes  = kAppendSlotCount * kAppendSlotBytes; // 64 MiB
    static constexpr uint64_t kTotalBytes       = kAppendSlabOffset + kAppendSlabBytes;
};
static_assert(Pro7ShmLayout::kQoSlabOffset + Pro7ShmLayout::kQoSlabBytes == Pro7ShmLayout::kAppendSlabOffset,
              "append_slab must start at 0x008C5000");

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
};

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
        return static_cast<uint64_t>(
            (static_cast<unsigned __int128>(kPro7HotExperts96Bytes) * cfg.k_pro + 48u) / 96u);
    }

    // Analytic W93-R3 linear token estimate (rounded to nearest token, matching spec table §1.2:
    //   k_pro=0  -> 6,201,033 (floor 6,201,032, ratio 6,201,032.5238)
    //   k_pro=96 -> 4,723,563 (floor 4,723,563, ratio 4,723,563.3728)).
    static double analytic_max_tokens_exact(const Pro7ArenaConfig& cfg) noexcept {
        const uint64_t hot = resolved_hot_experts_bytes(cfg);
        if (cfg.arena_bytes <= cfg.workspace_bytes + cfg.hybtree_bytes + hot) return 0.0;
        const uint64_t room = cfg.arena_bytes - cfg.workspace_bytes - cfg.hybtree_bytes - hot;
        return static_cast<double>(room) / effective_bytes_per_tok(cfg);
    }

    static uint64_t analytic_max_tokens_rounded(const Pro7ArenaConfig& cfg) noexcept {
        return static_cast<uint64_t>(std::llround(analytic_max_tokens_exact(cfg)));
    }

    static Pro7Hbm2ArenaLayout build(uint64_t req_tokens, const Pro7ArenaConfig& cfg = {}) noexcept {
        Pro7Hbm2ArenaLayout out{};
        out.arena_bytes = cfg.arena_bytes;
        if (req_tokens == 0 || cfg.legacy_2592_kv) return out;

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

        out.aligned_total_bytes = off;
        if (off > cfg.arena_bytes) return out;

        out.ok = true;
        out.max_tokens = req_tokens;
        out.skv_slots_per_layer = skv_slots;
        out.sp_table_cap_per_layer = sp_cap;
        out.box64_blocks_per_layer = nblk;
        out.pin_words_per_layer = pin_words;
        out.free_bytes = cfg.arena_bytes - off;
        return out;
    }

    // Fail-closed binary search for the exact maximum 256 B-aligned token count fitting arena_bytes.
    static Pro7Hbm2ArenaLayout build_max_fit(const Pro7ArenaConfig& cfg = {}) noexcept {
        const uint64_t est = analytic_max_tokens_rounded(cfg);
        uint64_t lo = 0;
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
