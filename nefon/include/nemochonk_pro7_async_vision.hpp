#pragma once

// ============================================================================
// Wave-99 Patch 02 — Invention AX: Asynchronous Radeon Pro VII (gfx906) W8A16
// (v_dot2_f32_f16) Playwright / B=4 Vision Overlap Offload & HBM2 Planner
//
// Pure C++20 header (zero CUDA/HIP dependencies) shared by:
//   - nefon/include/nemochonk_http_server.hpp
//   - nefon/csrc/nemochonk/nemochonk_http_server.cpp
//   - nefon/tests/test_w99_pro7_async_ax_b4_unlock_cpu.cpp
//
// Strictly gated by NEFON_PRO7_ASYNC_OPTICPAK=1 (default "0").
// When disabled, callers observe 0 threads, 0 B overhead, and 100% legacy XTX
// OpticPakRuntime behavior.
//
// Key Silicon & Architectural Invariants (Wave N22-3 Report / Theorems AX1, AX2, AX4):
//   1. Exact 16,384 MiB Pro VII HBM2 co-residency partition:
//        - 1,650 MiB budget (1,729,011,712 B = 1.6103 GiB exact) AU-G128-INT8 W8A16 ViT
//        -   256 MiB ViT scratch
//        -   384 MiB ROCm/driver reserve
//        -> 14,094 MiB remaining post-ViT HBM2 budget.
//      Inside the 15,872 MiB static Pro7Hbm2ArenaLayout (512 MiB WS + 167.3 MiB HybTree
//      + 1.6103 GiB ViT), leaves 14,201,688,883 B (13.2264 GiB) for:
//        - 5,528,013 (5.53M) full-featured EDEN-K4V2 + IdxK + Box64 + SKV-p02 tokens
//        - 5,689,779 (5.69M) pure EDEN-K4V2 + IdxK tokens.
//   2. PERMANENT HARD KILL of synchronous blocking single-frame Pro VII offload
//      (240.3-389.1 ms compute-bound on gfx906 vs 62.6-94.5 ms on XTX AU-G128!)
//      and PERMANENT HARD KILL of naive PTQ W8A8 v_dot4_i32_i8 (6.3-13.0 dB collapse).
//      ONLY W8A16 (v_dot2_f32_f16 FP32 accum, 30.45 dB, L29 60,773 overflow-safe)
//      submitted asynchronously behind active XTX text decode / B=4 concurrent
//      requests / Playwright next-frame prefetch is permitted -> cuts XTX stall
//      from 62.6-94.5 ms to ~0.35-0.51 ms OCuLink return DMA (92x-178x!) at
//      0 B permanent XTX VRAM.
//   3. Lock-free bounded MPMC async vision job queue + POSIX shm-compatible 64 B
//      checksummed descriptor + VisionEmbedTicket future handle with strict
//      fail-closed fallback to local XTX OpticPakRuntime on timeout, disconnect,
//      canary trip, or NEFON_PRO7_ASYNC_OPTICPAK=0.
//   4. Shadow-KL Canary telemetry contract (KG-AX1): enforces mean_cos >= 0.999,
//      KL <= 0.005, 0 NaN/Inf on L29; trips fail-closed auto-disable on violation.
// ============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace hf {
namespace nemochonk {
namespace pro7_async_vision {

// ---------------------------------------------------------------------------
// 1. Exact Pro VII HBM2 Co-Residency & Playwright Frame Constants
// ---------------------------------------------------------------------------

inline constexpr uint64_t kMiB = uint64_t{1} << 20;
inline constexpr uint64_t kGiB = uint64_t{1} << 30;
inline constexpr size_t   kCacheLine = 64u;

// Physical Pro VII (gfx906) HBM2 & static arena constants (aligned with pro7_ipc_protocol.hpp).
inline constexpr uint64_t kPro7TotalHbm2MiB          = 16384ull;
inline constexpr uint64_t kPro7TotalHbm2Bytes        = kPro7TotalHbm2MiB * kMiB;      // 17,179,869,184 B
inline constexpr uint64_t kPro7ArenaMiB              = 15872ull;
inline constexpr uint64_t kPro7ArenaBytes            = kPro7ArenaMiB * kMiB;          // 16,642,998,272 B
inline constexpr uint64_t kPro7ArenaWorkspaceBytes   = 512ull * kMiB;                 //    536,870,912 B
inline constexpr uint64_t kPro7ArenaHybTreeBytes     = 175426765ull;                  //    167.30 MiB

// Exact OpticPak AU-G128-INT8 W8A16 footprint (measured across 276 real checkpoint tensors).
inline constexpr uint64_t kPro7VitWeightsExactBytes  = 1729011712ull;                 // 1.610268 GiB
inline constexpr uint64_t kPro7VitWeightsBudgetMiB   = 1650ull;                       // 1,650 MiB budget
inline constexpr uint64_t kPro7VitWeightsBudgetBytes = kPro7VitWeightsBudgetMiB * kMiB;
inline constexpr uint64_t kPro7VitScratchMiB         = 256ull;
inline constexpr uint64_t kPro7VitScratchBytes       = kPro7VitScratchMiB * kMiB;
inline constexpr uint64_t kPro7RocmDriverReserveMiB  = 384ull;
inline constexpr uint64_t kPro7RocmDriverReserveBytes = kPro7RocmDriverReserveMiB * kMiB;
inline constexpr uint64_t kPro7PostVitBudgetMiB      =
    kPro7TotalHbm2MiB - kPro7VitWeightsBudgetMiB - kPro7VitScratchMiB - kPro7RocmDriverReserveMiB;
inline constexpr uint64_t kPro7PostVitBudgetBytes    = kPro7PostVitBudgetMiB * kMiB;

// Remote-DSA-KV exact per-token byte budgets (8 NoPE-DSA layers, EDEN-K4V2 + INT4 IdxK).
inline constexpr uint64_t kDsaKvBytesPerTokPure      = 2496ull;                       // 8 * (240 + 72)
inline constexpr uint64_t kDsaKvBytesPerTokFullNum   = 256904ull;                     // 2,569.04 B/tok (Box64 + SKV-p02)
inline constexpr uint64_t kDsaKvBytesPerTokFullDen   = 100ull;

// Playwright canonical resolutions & embedding geometry (Core v7.5-S / v8 hidden_dim = 3072).
inline constexpr uint32_t kVisionHiddenDim           = 3072u;
inline constexpr uint32_t kVisionPatchSize           = 14u;
inline constexpr uint32_t kVisionMergeUnit           = 28u;                           // 2x2 patch merge
inline constexpr uint32_t kPlaywright756Width        = 756u;
inline constexpr uint32_t kPlaywright756Height       = 476u;
inline constexpr uint32_t kPlaywright756MergedW      = kPlaywright756Width / kVisionMergeUnit;  // 27
inline constexpr uint32_t kPlaywright756MergedH      = kPlaywright756Height / kVisionMergeUnit; // 17
inline constexpr uint32_t kPlaywright756MergedTokens = kPlaywright756MergedW * kPlaywright756MergedH; // 459
inline constexpr uint32_t kPlaywright756Patches      = kPlaywright756MergedTokens * 4u;               // 1,836
inline constexpr uint64_t kPlaywright756RgbBytes     =
    uint64_t{kPlaywright756Width} * kPlaywright756Height * 3ull;                      // 1,079,568 B (~1.03 MiB)
inline constexpr uint64_t kPlaywright756EmbedBf16Bytes =
    uint64_t{kPlaywright756MergedTokens} * kVisionHiddenDim * sizeof(uint16_t);       // 2,820,096 B (~2.69 MiB)

inline constexpr uint32_t kPlaywright644Width        = 644u;
inline constexpr uint32_t kPlaywright644Height       = 364u;
inline constexpr uint32_t kPlaywright644MergedTokens = (kPlaywright644Width / kVisionMergeUnit) *
                                                       (kPlaywright644Height / kVisionMergeUnit);     // 299
inline constexpr uint32_t kPlaywright644Patches      = kPlaywright644MergedTokens * 4u;               // 1,196
inline constexpr uint64_t kPlaywright644EmbedBf16Bytes =
    uint64_t{kPlaywright644MergedTokens} * kVisionHiddenDim * sizeof(uint16_t);       // 1,837,056 B (~1.75 MiB)

inline constexpr uint32_t kFoveaSyncMaxPatches       = 324u;                          // Theorem AX2 sync crossover (81 merged tok)
inline constexpr uint64_t kMaxVisionRgbPayloadBytes  = 16ull * kMiB;                  // hard fail-closed RGB ceiling
inline constexpr uint32_t kMaxVisionMergedTokens     = 3025u;                         // up to 1540x1540 (55x55)
inline constexpr uint64_t kPermanentXtxVramBytes     = 0ull;                          // STRICT 0 B permanent XTX VRAM

// Silicon roofline constants (Wave N22-3 verified via llvm-mc -mcpu=gfx906 + real 30L OpticPak).
inline constexpr double   kOcuLinkBandwidthBytesPerS = 6.2e9;                         // CPU-direct M.2_2 PCIe 4.0 x4
inline constexpr double   kOcuLinkHostBounceRttMs    = 0.055;                         // 55 us realistic AM5 bounce RTT
inline constexpr double   kPro7W8A16HbmReadFloorMs   = 2.034;                         // 1.729 GB / 850 GB/s
inline constexpr double   kPro7W8A16SustainedTflops  = 17.65;                         // blended 72% GEMM + custom FlashAttn
inline constexpr double   kXtxAuG128FloorMs          = 62.61;                         // XTX PCIe floor (644x364)
inline constexpr double   kXtxAuG128756Ms            = 94.48;                         // XTX BF16 WMMA (756x476)

// Shadow-KL Canary fail-closed gates (KG-AX1 / KG-AW3).
inline constexpr double   kCanaryMinMeanCos          = 0.999;                         // W8A16=0.999510 vs W8A8=0.883..0.982
inline constexpr double   kCanaryMaxKlDiv            = 0.005;

static_assert(kPro7VitWeightsExactBytes <= kPro7VitWeightsBudgetBytes,
              "Exact AU-G128-INT8 ViT weights (1.6103 GiB) must fit inside 1,650 MiB budget");
static_assert(kPro7PostVitBudgetMiB == 14094ull,
              "16,384 - 1,650 - 256 - 384 must equal exactly 14,094 MiB");
static_assert(kPlaywright756MergedTokens == 459u && kPlaywright756Patches == 1836u,
              "756x476 Playwright frame must yield 459 merged tokens (1,836 patches)");
static_assert(kPlaywright756RgbBytes == 1079568ull,
              "756x476 RGB24 payload must be exactly 1,079,568 B (~1.03 MiB)");
static_assert(kPlaywright756EmbedBf16Bytes == 2820096ull,
              "459 x 3072 x 2 B BF16 embeddings must be exactly 2,820,096 B (~2.69 MiB)");
static_assert(kPlaywright644MergedTokens == 299u && kPlaywright644EmbedBf16Bytes == 1837056ull,
              "644x364 Playwright frame must yield 299 merged tokens (1,837,056 B)");
static_assert(kPermanentXtxVramBytes == 0ull, "Invention AX must consume 0 B permanent XTX VRAM");

// ---------------------------------------------------------------------------
// 2. Exact Pro VII HBM2 Co-Residency Budget Planner (Theorem AX4)
// ---------------------------------------------------------------------------

struct Pro7Hbm2PartitionInput {
    uint64_t total_hbm2_bytes          = kPro7TotalHbm2Bytes;         // 16,384 MiB
    uint64_t vit_weights_exact_bytes   = kPro7VitWeightsExactBytes;   // 1.6103 GiB (1,729,011,712 B)
    uint64_t vit_weights_budget_bytes  = kPro7VitWeightsBudgetBytes;  // 1,650 MiB
    uint64_t vit_scratch_bytes         = kPro7VitScratchBytes;        // 256 MiB
    uint64_t rocm_driver_reserve_bytes = kPro7RocmDriverReserveBytes; // 384 MiB
    uint64_t arena_bytes               = kPro7ArenaBytes;             // 15,872 MiB Pro7Hbm2ArenaLayout
    uint64_t arena_workspace_bytes     = kPro7ArenaWorkspaceBytes;    // 512 MiB
    uint64_t arena_hybtree_bytes       = kPro7ArenaHybTreeBytes;      // 167.30 MiB
};

struct Pro7Hbm2PartitionPlan {
    bool     ok                           = false;
    uint64_t total_hbm2_bytes             = 0;
    uint64_t vit_weights_exact_bytes      = 0;
    uint64_t vit_weights_budget_bytes     = 0;
    uint64_t vit_scratch_bytes            = 0;
    uint64_t rocm_driver_reserve_bytes    = 0;
    uint64_t post_vit_available_bytes     = 0; // 14,094 MiB on 16,384 MiB Pro VII
    uint64_t arena_dsa_kv_available_bytes = 0; // 14,201,688,883 B (13.2264 GiB) inside 15,872 MiB static arena
    uint64_t max_dsa_kv_tokens_full       = 0; // 5,528,013 (5.53M) @ 2,569.04 B/tok (EDEN-K4V2 + IdxK + Box64 + SKV-p02)
    uint64_t max_dsa_kv_tokens_pure       = 0; // 5,689,779 (5.69M) @ 2,496 B/tok (pure EDEN-K4V2 + IdxK)
    uint64_t permanent_xtx_vram_bytes     = 0; // strictly 0 B
};

inline constexpr Pro7Hbm2PartitionPlan plan_pro7_hbm2_partition(
    const Pro7Hbm2PartitionInput& in = {}) noexcept
{
    Pro7Hbm2PartitionPlan p{};
    p.total_hbm2_bytes          = in.total_hbm2_bytes;
    p.vit_weights_exact_bytes   = in.vit_weights_exact_bytes;
    p.vit_weights_budget_bytes  = in.vit_weights_budget_bytes;
    p.vit_scratch_bytes         = in.vit_scratch_bytes;
    p.rocm_driver_reserve_bytes = in.rocm_driver_reserve_bytes;
    p.permanent_xtx_vram_bytes  = kPermanentXtxVramBytes;

    if (in.total_hbm2_bytes == 0 || in.vit_weights_exact_bytes == 0 ||
        in.vit_weights_exact_bytes > in.vit_weights_budget_bytes ||
        in.arena_bytes > in.total_hbm2_bytes) {
        return p;
    }

    // Check overflow on fixed reservations inside total HBM2.
    if (in.vit_weights_budget_bytes > UINT64_MAX - in.vit_scratch_bytes) return p;
    const uint64_t vit_plus_scratch = in.vit_weights_budget_bytes + in.vit_scratch_bytes;
    if (vit_plus_scratch > UINT64_MAX - in.rocm_driver_reserve_bytes) return p;
    const uint64_t reserved_total = vit_plus_scratch + in.rocm_driver_reserve_bytes;
    if (reserved_total >= in.total_hbm2_bytes) return p;
    p.post_vit_available_bytes = in.total_hbm2_bytes - reserved_total;

    // Exact static Pro7Hbm2ArenaLayout co-residency calculation (Theorem AX4).
    if (in.arena_workspace_bytes > UINT64_MAX - in.arena_hybtree_bytes) return p;
    const uint64_t arena_fixed = in.arena_workspace_bytes + in.arena_hybtree_bytes;
    if (arena_fixed > UINT64_MAX - in.vit_weights_exact_bytes) return p;
    const uint64_t arena_used = arena_fixed + in.vit_weights_exact_bytes;
    if (arena_used >= in.arena_bytes) return p;
    p.arena_dsa_kv_available_bytes = in.arena_bytes - arena_used;

    // Exact integer floor division (no float rounding drift):
    //   full = floor(arena_dsa_kv_available_bytes * 100 / 256904)
    //   pure = floor(arena_dsa_kv_available_bytes / 2496)
    const unsigned __int128 avail128 = static_cast<unsigned __int128>(p.arena_dsa_kv_available_bytes);
    p.max_dsa_kv_tokens_full = static_cast<uint64_t>(
        (avail128 * static_cast<unsigned __int128>(kDsaKvBytesPerTokFullDen)) /
        static_cast<unsigned __int128>(kDsaKvBytesPerTokFullNum));
    p.max_dsa_kv_tokens_pure = p.arena_dsa_kv_available_bytes / kDsaKvBytesPerTokPure;
    p.ok = (p.max_dsa_kv_tokens_full > 0 && p.max_dsa_kv_tokens_pure >= p.max_dsa_kv_tokens_full);
    return p;
}

// Compile-time verification of the exact Wave N22-3 Pro VII HBM2 co-residency ledger!
inline constexpr Pro7Hbm2PartitionPlan kDefaultPro7Hbm2Plan = plan_pro7_hbm2_partition();
static_assert(kDefaultPro7Hbm2Plan.ok, "Default Pro VII HBM2 co-residency plan must succeed");
static_assert(kDefaultPro7Hbm2Plan.post_vit_available_bytes == 14094ull * kMiB,
              "Post-ViT available HBM2 must be exactly 14,094 MiB");
static_assert(kDefaultPro7Hbm2Plan.arena_dsa_kv_available_bytes == 14201688883ull,
              "Static arena DSA-KV available bytes must match Theorem AX4 (14,201,688,883 B)");
static_assert(kDefaultPro7Hbm2Plan.max_dsa_kv_tokens_full == 5528013ull,
              "Full Remote-DSA-KV capacity must be exactly 5,528,013 tokens (5.53M)");
static_assert(kDefaultPro7Hbm2Plan.max_dsa_kv_tokens_pure == 5689779ull,
              "Pure Remote-DSA-KV capacity must be exactly 5,689,779 tokens (5.69M)");
static_assert(kDefaultPro7Hbm2Plan.permanent_xtx_vram_bytes == 0ull,
              "Permanent XTX VRAM cost must be 0 B");

// ---------------------------------------------------------------------------
// 3. Theorem AX1 & AX2 Async Overlap Gate + Sync Single-Frame Hard-Kill
// ---------------------------------------------------------------------------

enum class OverlapContext : uint8_t {
    SyncSingleFrameBlocking = 0, // HARD-KILLED on Pro VII (240-389 ms > 62-95 ms XTX!)
    ActiveXtxTextDecode     = 1, // Overlapped behind active XTX text decode turn
    BatchB4Concurrent       = 2, // Overlapped behind B=2..4 concurrent studio requests
    PlaywrightPrefetch      = 3, // Playwright next-frame async prefetch
};

enum class VisionPrecisionMode : uint8_t {
    W8A16_VDot2F32F16   = 0, // Mandatory: 30.45 dB, L29 60,773 FP32-accum safe
    W8A8_PTQ_HardKilled = 1, // PERMANENT HARD KILL: 6.33-13.04 dB collapse
};

enum class RouteRejectReason : uint8_t {
    None                     = 0,
    DisabledByFlag           = 1,
    SidecarDisconnected      = 2,
    CanaryTripped            = 3,
    PrecisionW8A8HardKill    = 4,
    SyncSingleFrameHardKill  = 5,
    InsufficientOverlapSlack = 6,
    InvalidDimensions        = 7,
    PayloadTooLarge          = 8,
    QueueFull                = 9,
};

inline const char* route_reject_reason_name(RouteRejectReason r) noexcept {
    switch (r) {
        case RouteRejectReason::None:                     return "none";
        case RouteRejectReason::DisabledByFlag:           return "disabled_by_flag";
        case RouteRejectReason::SidecarDisconnected:      return "sidecar_disconnected";
        case RouteRejectReason::CanaryTripped:            return "canary_tripped";
        case RouteRejectReason::PrecisionW8A8HardKill:    return "hard_kill_w8a8_ptq";
        case RouteRejectReason::SyncSingleFrameHardKill:  return "hard_kill_sync_single_frame";
        case RouteRejectReason::InsufficientOverlapSlack: return "insufficient_overlap_slack";
        case RouteRejectReason::InvalidDimensions:        return "invalid_dimensions";
        case RouteRejectReason::PayloadTooLarge:          return "payload_too_large";
        case RouteRejectReason::QueueFull:                return "queue_full";
    }
    return "unknown";
}

// Closed-form 30L Pixtral ViT FLOPs (TFLOPs) for N patches (14x14) matching Wave N22-3 Suite 3:
//   N=288 -> 0.968 TF, N=1196 -> 4.287 TF, N=1836 -> 6.869 TF.
inline constexpr double estimate_vit_30l_tflops(uint32_t num_patches) noexcept {
    const double n = static_cast<double>(num_patches);
    // 30 layers: 4*2048^2 (QKV+O) + 3*2048*6144 (SwiGLU) = 54.526M params -> 2 * 54.526e6 * 30 * N
    // plus attention 30 * 4 * 2048 * N^2.
    const double linear_flops = 30.0 * 2.0 * (4.0 * 2048.0 * 2048.0 + 3.0 * 2048.0 * 6144.0) * n;
    const double attn_flops   = 30.0 * 4.0 * 2048.0 * n * n;
    return (linear_flops + attn_flops) * 1.0e-12;
}

inline constexpr double estimate_pro7_w8a16_exec_ms(uint32_t num_patches) noexcept {
    const double tf = estimate_vit_30l_tflops(num_patches);
    const double compute_ms = (tf / kPro7W8A16SustainedTflops) * 1.0e3;
    return (compute_ms > kPro7W8A16HbmReadFloorMs) ? compute_ms : kPro7W8A16HbmReadFloorMs;
}

// OCuLink return-only DMA time (459 * 3072 * 2 B = 2.69 MiB @ 6.2 GB/s + 55 us RTT = 0.510 ms;
// 299 * 3072 * 2 B = 1.75 MiB @ 6.2 GB/s + 55 us RTT = 0.351 ms).
inline constexpr double estimate_oculink_return_dma_ms(uint32_t num_merged_tokens) noexcept {
    const double embed_bytes =
        static_cast<double>(num_merged_tokens) * static_cast<double>(kVisionHiddenDim) * 2.0;
    return kOcuLinkHostBounceRttMs + (embed_bytes / kOcuLinkBandwidthBytesPerS) * 1.0e3;
}

inline constexpr double estimate_xtx_local_vision_ms(uint32_t num_patches) noexcept {
    if (num_patches <= kPlaywright644Patches) return kXtxAuG128FloorMs;
    const double tf = estimate_vit_30l_tflops(num_patches);
    const double compute_ms = (tf / 72.70) * 1.0e3; // sustained XTX BF16 WMMA (~94.5 ms @ 756x476)
    return (compute_ms > kXtxAuG128FloorMs) ? compute_ms : kXtxAuG128FloorMs;
}

struct Pro7VisionRouteInput {
    bool                async_opticpak_enabled = false;
    bool                sidecar_connected      = false;
    bool                canary_tripped         = false;
    VisionPrecisionMode precision              = VisionPrecisionMode::W8A16_VDot2F32F16;
    OverlapContext      overlap_ctx            = OverlapContext::SyncSingleFrameBlocking;
    uint32_t            width                  = kPlaywright756Width;
    uint32_t            height                 = kPlaywright756Height;
    uint64_t            rgb_payload_bytes      = kPlaywright756RgbBytes;
    // Expected async overlap slack T_ovl (ms) while XTX runs text decode / B=4 / prefetch.
    // Negative means "auto-assume full overlap (>= t_exec_p7)" for non-blocking contexts.
    double              overlap_slack_ms       = -1.0;
};

struct Pro7VisionRouteDecision {
    bool              allow_pro7_async     = false;
    RouteRejectReason reject_reason        = RouteRejectReason::DisabledByFlag;
    uint32_t          merged_w             = 0;
    uint32_t          merged_h             = 0;
    uint32_t          num_merged_tokens    = 0;
    uint32_t          num_patches          = 0;
    uint64_t          embed_bf16_bytes     = 0;
    double            est_pro7_exec_ms     = 0.0;
    double            est_xtx_local_ms     = 0.0;
    double            est_return_dma_ms    = 0.0;
    double            est_xtx_crit_stall_ms = 0.0;
    double            est_stall_cut_factor = 1.0;
};

inline constexpr Pro7VisionRouteDecision decide_pro7_vision_route(
    const Pro7VisionRouteInput& in) noexcept
{
    Pro7VisionRouteDecision d{};
    if (!in.async_opticpak_enabled) {
        d.reject_reason = RouteRejectReason::DisabledByFlag;
        return d;
    }
    if (in.canary_tripped) {
        d.reject_reason = RouteRejectReason::CanaryTripped;
        return d;
    }
    if (!in.sidecar_connected) {
        d.reject_reason = RouteRejectReason::SidecarDisconnected;
        return d;
    }
    if (in.precision != VisionPrecisionMode::W8A16_VDot2F32F16) {
        d.reject_reason = RouteRejectReason::PrecisionW8A8HardKill;
        return d;
    }
    // PERMANENT HARD KILL of synchronous blocking single-frame Pro VII offload!
    if (in.overlap_ctx == OverlapContext::SyncSingleFrameBlocking) {
        d.reject_reason = RouteRejectReason::SyncSingleFrameHardKill;
        return d;
    }
    if (in.width < kVisionMergeUnit || in.height < kVisionMergeUnit ||
        (in.width % kVisionMergeUnit) != 0u || (in.height % kVisionMergeUnit) != 0u) {
        d.reject_reason = RouteRejectReason::InvalidDimensions;
        return d;
    }
    const uint32_t mw = in.width / kVisionMergeUnit;
    const uint32_t mh = in.height / kVisionMergeUnit;
    const uint64_t merged64 = uint64_t{mw} * uint64_t{mh};
    if (merged64 == 0 || merged64 > kMaxVisionMergedTokens) {
        d.reject_reason = RouteRejectReason::InvalidDimensions;
        return d;
    }
    if (in.rgb_payload_bytes == 0 || in.rgb_payload_bytes > kMaxVisionRgbPayloadBytes) {
        d.reject_reason = RouteRejectReason::PayloadTooLarge;
        return d;
    }

    d.merged_w          = mw;
    d.merged_h          = mh;
    d.num_merged_tokens = static_cast<uint32_t>(merged64);
    d.num_patches       = d.num_merged_tokens * 4u;
    d.embed_bf16_bytes  = merged64 * uint64_t{kVisionHiddenDim} * sizeof(uint16_t);
    d.est_pro7_exec_ms  = estimate_pro7_w8a16_exec_ms(d.num_patches);
    d.est_xtx_local_ms  = estimate_xtx_local_vision_ms(d.num_patches);
    d.est_return_dma_ms = estimate_oculink_return_dma_ms(d.num_merged_tokens);

    const double eff_ovl = (in.overlap_slack_ms < 0.0) ? d.est_pro7_exec_ms : in.overlap_slack_ms;
    const double exposed_exec = (d.est_pro7_exec_ms > eff_ovl) ? (d.est_pro7_exec_ms - eff_ovl) : 0.0;
    d.est_xtx_crit_stall_ms = d.est_return_dma_ms + exposed_exec;

    // Theorem AX1 necessary-and-sufficient cutoff: T_bus + max(0, T_exec - T_ovl) < T_xtx.
    if (!(d.est_xtx_crit_stall_ms < d.est_xtx_local_ms)) {
        d.reject_reason = RouteRejectReason::InsufficientOverlapSlack;
        return d;
    }

    d.allow_pro7_async = true;
    d.reject_reason = RouteRejectReason::None;
    d.est_stall_cut_factor = (d.est_xtx_crit_stall_ms > 1e-9)
        ? (d.est_xtx_local_ms / d.est_xtx_crit_stall_ms)
        : 1.0;
    return d;
}

// ---------------------------------------------------------------------------
// 4. POSIX SHM-Compatible 64-B Job Descriptor (SplitMix64 Checksummed)
// ---------------------------------------------------------------------------

inline uint64_t vision_splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline uint64_t vision_hash_56b(const void* data) noexcept {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = 0x41585F564953494FULL; // "AX_VISIO"
    for (size_t off = 0; off < 56u; off += 8u) {
        uint64_t w = 0;
        for (size_t b = 0; b < 8u; ++b) {
            w |= static_cast<uint64_t>(p[off + b]) << (b * 8u);
        }
        h = vision_splitmix64(h ^ w);
    }
    return h;
}

struct alignas(kCacheLine) Pro7VisionShmJobDesc {
    uint64_t job_id;         // [ 0.. 7] monotonic 1-based job id
    uint64_t shm_rgb_offset; // [ 8..15] 64-B aligned offset in POSIX shm input slab
    uint64_t shm_emb_offset; // [16..23] 64-B aligned offset in POSIX shm output slab
    uint32_t rgb_bytes;      // [24..27] 1,079,568 B for 756x476 RGB24
    uint32_t emb_bytes;      // [28..31] 2,820,096 B for 459x3072 BF16
    uint16_t width;          // [32..33]
    uint16_t height;         // [34..35]
    uint16_t merged_tokens;  // [36..37]
    uint16_t hidden_dim;     // [38..39] 3072
    uint8_t  overlap_ctx;    // [40]     OverlapContext
    uint8_t  precision_mode; // [41]     VisionPrecisionMode (must be W8A16)
    uint16_t flags;          // [42..43]
    uint32_t reserved0;      // [44..47]
    uint64_t ts_submit_ns;   // [48..55]
    uint64_t checksum;       // [56..63] vision_hash_56b(bytes[0..55])
};
static_assert(sizeof(Pro7VisionShmJobDesc) == 64u && alignof(Pro7VisionShmJobDesc) == 64u,
              "Pro7VisionShmJobDesc must be exactly one 64-B cache line");
static_assert(std::is_trivially_copyable_v<Pro7VisionShmJobDesc>);
static_assert(offsetof(Pro7VisionShmJobDesc, checksum) == 56u);

inline void sign_vision_desc(Pro7VisionShmJobDesc& d) noexcept {
    d.checksum = vision_hash_56b(&d);
}

inline bool verify_vision_desc(const Pro7VisionShmJobDesc& d) noexcept {
    return d.job_id != 0 &&
           d.precision_mode == static_cast<uint8_t>(VisionPrecisionMode::W8A16_VDot2F32F16) &&
           d.overlap_ctx != static_cast<uint8_t>(OverlapContext::SyncSingleFrameBlocking) &&
           d.hidden_dim == kVisionHiddenDim &&
           d.checksum == vision_hash_56b(&d);
}

// ---------------------------------------------------------------------------
// 5. Shadow-KL Canary Telemetry Contract (KG-AX1 / Fail-Closed Guard)
// ---------------------------------------------------------------------------

struct Pro7ShadowKlCanaryStats {
    uint64_t samples                 = 0;
    uint64_t passes                  = 0;
    uint64_t failures                = 0;
    uint64_t nan_inf_events          = 0;
    double   last_mean_cos           = 1.0;
    double   min_observed_cos        = 1.0;
    double   last_kl_div             = 0.0;
    double   max_observed_kl_div     = 0.0;
    bool     auto_disabled_by_canary = false;
};

// Pure-CPU BF16 finite check (exponent == 0xFF => NaN or Inf).
inline bool bf16_has_nan_or_inf(const uint16_t* data, size_t n) noexcept {
    if (!data) return n != 0u;
    for (size_t i = 0; i < n; ++i) {
        if ((data[i] & 0x7F80u) == 0x7F80u) return true;
    }
    return false;
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    // Round-to-nearest-even (preserves NaN/Inf).
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return static_cast<uint16_t>(u >> 16);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

// Convert IEEE BF16 -> IEEE FP16 (for OpticPakEncodedImage::embeds_fp16 bridge when needed).
inline uint16_t bf16_to_fp16(uint16_t b) noexcept {
    const float f = bf16_to_f32(b);
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127;
    const uint32_t mant = u & 0x007FFFFFu;
    if (exp == 128) return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    if (exp > 15)   return static_cast<uint16_t>(sign | 0x7BFFu); // clamp finite max
    if (exp < -14)  return sign; // flush tiny subnormals cleanly to signed zero
    const uint16_t h_exp = static_cast<uint16_t>((exp + 15) << 10);
    const uint16_t h_mant = static_cast<uint16_t>((mant + 0x1000u) >> 13);
    return static_cast<uint16_t>(sign | h_exp | (h_mant & 0x03FFu));
}

// ---------------------------------------------------------------------------
// 6. Lock-Free Bounded MPMC Ring Buffer (Vyukov Sequence-Tagged Slots)
// ---------------------------------------------------------------------------

template <typename T, size_t Capacity>
class LockFreeMpmcRing {
    static_assert(Capacity >= 2u && (Capacity & (Capacity - 1u)) == 0u,
                  "Capacity must be a power of two >= 2");
    static_assert(std::is_trivially_copyable_v<T>, "T must be trivially copyable");
    static_assert(std::atomic<uint64_t>::is_always_lock_free, "64-bit atomics must be lock-free");

public:
    static constexpr size_t   kCapacity = Capacity;
    static constexpr uint64_t kMask     = static_cast<uint64_t>(Capacity - 1u);

    LockFreeMpmcRing() noexcept {
        for (size_t i = 0; i < Capacity; ++i) {
            cells_[i].seq.store(static_cast<uint64_t>(i), std::memory_order_relaxed);
            cells_[i].value = T{};
        }
        enqueue_pos_.store(0u, std::memory_order_relaxed);
        dequeue_pos_.store(0u, std::memory_order_relaxed);
    }

    LockFreeMpmcRing(const LockFreeMpmcRing&) = delete;
    LockFreeMpmcRing& operator=(const LockFreeMpmcRing&) = delete;

    bool try_push(T item) noexcept {
        Cell* cell = nullptr;
        uint64_t pos = enqueue_pos_.load(std::memory_order_relaxed);
        for (;;) {
            cell = &cells_[pos & kMask];
            const uint64_t seq = cell->seq.load(std::memory_order_acquire);
            const int64_t diff = static_cast<int64_t>(seq) - static_cast<int64_t>(pos);
            if (diff == 0) {
                if (enqueue_pos_.compare_exchange_weak(
                        pos, pos + 1u, std::memory_order_relaxed, std::memory_order_relaxed)) {
                    break;
                }
            } else if (diff < 0) {
                return false; // full
            } else {
                pos = enqueue_pos_.load(std::memory_order_relaxed);
            }
        }
        cell->value = item;
        cell->seq.store(pos + 1u, std::memory_order_release);
        return true;
    }

    bool try_pop(T& out) noexcept {
        Cell* cell = nullptr;
        uint64_t pos = dequeue_pos_.load(std::memory_order_relaxed);
        for (;;) {
            cell = &cells_[pos & kMask];
            const uint64_t seq = cell->seq.load(std::memory_order_acquire);
            const int64_t diff = static_cast<int64_t>(seq) - static_cast<int64_t>(pos + 1u);
            if (diff == 0) {
                if (dequeue_pos_.compare_exchange_weak(
                        pos, pos + 1u, std::memory_order_relaxed, std::memory_order_relaxed)) {
                    break;
                }
            } else if (diff < 0) {
                return false; // empty
            } else {
                pos = dequeue_pos_.load(std::memory_order_relaxed);
            }
        }
        out = cell->value;
        cell->seq.store(pos + kMask + 1u, std::memory_order_release);
        return true;
    }

private:
    struct alignas(kCacheLine) Cell {
        std::atomic<uint64_t> seq{0};
        T value{};
    };

    alignas(kCacheLine) std::array<Cell, Capacity> cells_{};
    alignas(kCacheLine) std::atomic<uint64_t> enqueue_pos_{0};
    alignas(kCacheLine) std::atomic<uint64_t> dequeue_pos_{0};
};

// ---------------------------------------------------------------------------
// 7. VisionEmbedTicket Future Handle & Pro7AsyncVisionQueue
// ---------------------------------------------------------------------------

enum class TicketState : uint8_t {
    Pending      = 0,
    Ready        = 1,
    Consumed     = 2,
    Failed       = 3,
    Disconnected = 4,
    Cancelled    = 5,
};

enum class TicketWaitStatus : uint8_t {
    Ready        = 0,
    TimedOut     = 1,
    Failed       = 2,
    Disconnected = 3,
    Cancelled    = 4,
    Invalid      = 5,
};

struct VisionEmbedMeta {
    uint64_t job_id             = 0;
    uint32_t width              = 0;
    uint32_t height             = 0;
    uint32_t merged_w           = 0;
    uint32_t merged_h           = 0;
    uint32_t num_merged_tokens  = 0;
    uint32_t hidden_dim         = kVisionHiddenDim;
    uint64_t embed_bf16_bytes   = 0;
    double   pro7_exec_ms       = 0.0;
    double   return_dma_est_ms  = 0.0;
    double   xtx_wait_stall_ms  = 0.0;
    bool     used_pro7_w8a16    = false;
};

namespace detail {

struct VisionEmbedSharedState {
    std::atomic<uint8_t> state{static_cast<uint8_t>(TicketState::Pending)};
    std::atomic<bool>    cancel_requested{false};
    mutable std::mutex   mu;
    std::condition_variable cv;
    VisionEmbedMeta      meta{};
    std::vector<uint16_t> bf16_embeddings;
    std::string          error;
};

} // namespace detail

class VisionEmbedTicket {
public:
    VisionEmbedTicket() = default;

    explicit VisionEmbedTicket(RouteRejectReason rej) noexcept
        : reject_reason_(rej) {}

    VisionEmbedTicket(uint64_t job_id,
                      std::shared_ptr<detail::VisionEmbedSharedState> st,
                      std::atomic<uint64_t>* consumed_ctr,
                      std::atomic<uint64_t>* timeout_ctr,
                      std::atomic<uint64_t>* fallback_ctr,
                      std::atomic<uint64_t>* wait_us_sum_ctr,
                      std::atomic<uint64_t>* wait_samples_ctr) noexcept
        : job_id_(job_id),
          reject_reason_(RouteRejectReason::None),
          state_(std::move(st)),
          consumed_ctr_(consumed_ctr),
          timeout_ctr_(timeout_ctr),
          fallback_ctr_(fallback_ctr),
          wait_us_sum_ctr_(wait_us_sum_ctr),
          wait_samples_ctr_(wait_samples_ctr) {}

    bool valid() const noexcept { return state_ != nullptr && job_id_ != 0; }
    uint64_t job_id() const noexcept { return job_id_; }
    RouteRejectReason reject_reason() const noexcept { return reject_reason_; }

    // Lock-free poll: 0 mutexes, 0 XTX stall.
    bool ready() const noexcept {
        if (!state_) return false;
        return state_->state.load(std::memory_order_acquire) == static_cast<uint8_t>(TicketState::Ready);
    }

    TicketState state() const noexcept {
        if (!state_) return TicketState::Failed;
        return static_cast<TicketState>(state_->state.load(std::memory_order_acquire));
    }

    TicketWaitStatus wait_with_timeout(uint32_t timeout_ms) const noexcept {
        if (!state_) return TicketWaitStatus::Invalid;
        const auto t0 = std::chrono::steady_clock::now();
        auto map_state = [](uint8_t s) noexcept -> TicketWaitStatus {
            switch (static_cast<TicketState>(s)) {
                case TicketState::Ready:        return TicketWaitStatus::Ready;
                case TicketState::Consumed:     return TicketWaitStatus::Ready;
                case TicketState::Disconnected: return TicketWaitStatus::Disconnected;
                case TicketState::Cancelled:    return TicketWaitStatus::Cancelled;
                case TicketState::Failed:       return TicketWaitStatus::Failed;
                case TicketState::Pending:      return TicketWaitStatus::TimedOut;
            }
            return TicketWaitStatus::Failed;
        };
        uint8_t cur = state_->state.load(std::memory_order_acquire);
        if (cur != static_cast<uint8_t>(TicketState::Pending)) {
            record_wait_sample(t0);
            return map_state(cur);
        }
        std::unique_lock<std::mutex> lk(state_->mu);
        const auto done = [&]() noexcept {
            return state_->state.load(std::memory_order_acquire) != static_cast<uint8_t>(TicketState::Pending);
        };
        if (timeout_ms == 0u) {
            if (!done()) {
                if (timeout_ctr_) timeout_ctr_->fetch_add(1u, std::memory_order_relaxed);
                record_wait_sample(t0);
                return TicketWaitStatus::TimedOut;
            }
        } else {
            if (!state_->cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), done)) {
                if (timeout_ctr_) timeout_ctr_->fetch_add(1u, std::memory_order_relaxed);
                record_wait_sample(t0);
                return TicketWaitStatus::TimedOut;
            }
        }
        record_wait_sample(t0);
        return map_state(state_->state.load(std::memory_order_acquire));
    }

    // Moves out [num_merged_tokens, 3072] BF16 embeddings (2.69 MiB @ 756x476).
    // Returns false fail-closed if not Ready, already consumed, or malformed.
    bool consume_bf16_embeddings(std::vector<uint16_t>& out_bf16, VisionEmbedMeta& out_meta) noexcept {
        out_bf16.clear();
        out_meta = {};
        if (!state_) {
            if (fallback_ctr_) fallback_ctr_->fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        std::lock_guard<std::mutex> lk(state_->mu);
        if (state_->state.load(std::memory_order_acquire) != static_cast<uint8_t>(TicketState::Ready)) {
            if (fallback_ctr_) fallback_ctr_->fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const size_t expected_elems =
            static_cast<size_t>(state_->meta.num_merged_tokens) * static_cast<size_t>(state_->meta.hidden_dim);
        if (expected_elems == 0u || state_->bf16_embeddings.size() != expected_elems) {
            state_->state.store(static_cast<uint8_t>(TicketState::Failed), std::memory_order_release);
            if (fallback_ctr_) fallback_ctr_->fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        out_bf16 = std::move(state_->bf16_embeddings);
        out_meta = state_->meta;
        state_->state.store(static_cast<uint8_t>(TicketState::Consumed), std::memory_order_release);
        if (consumed_ctr_) consumed_ctr_->fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    // Convenience bridge converting the returned BF16 rows into FP16 for OpticPakEncodedImage.
    bool consume_fp16_embeddings(std::vector<uint16_t>& out_fp16, VisionEmbedMeta& out_meta) {
        std::vector<uint16_t> bf16;
        if (!consume_bf16_embeddings(bf16, out_meta)) return false;
        out_fp16.resize(bf16.size());
        for (size_t i = 0; i < bf16.size(); ++i) {
            out_fp16[i] = bf16_to_fp16(bf16[i]);
        }
        return true;
    }

    void cancel() noexcept {
        if (!state_) return;
        state_->cancel_requested.store(true, std::memory_order_release);
        std::lock_guard<std::mutex> lk(state_->mu);
        uint8_t expected = static_cast<uint8_t>(TicketState::Pending);
        if (state_->state.compare_exchange_strong(
                expected, static_cast<uint8_t>(TicketState::Cancelled),
                std::memory_order_acq_rel, std::memory_order_acquire)) {
            state_->bf16_embeddings.clear();
            state_->cv.notify_all();
        }
    }

private:
    void record_wait_sample(std::chrono::steady_clock::time_point t0) const noexcept {
        if (!wait_us_sum_ctr_ || !wait_samples_ctr_) return;
        const auto us = static_cast<uint64_t>(
            std::max<int64_t>(0, std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0).count()));
        wait_us_sum_ctr_->fetch_add(us, std::memory_order_relaxed);
        wait_samples_ctr_->fetch_add(1u, std::memory_order_relaxed);
    }

    uint64_t                                        job_id_ = 0;
    RouteRejectReason                               reject_reason_ = RouteRejectReason::DisabledByFlag;
    std::shared_ptr<detail::VisionEmbedSharedState> state_;
    std::atomic<uint64_t>*                          consumed_ctr_ = nullptr;
    std::atomic<uint64_t>*                          timeout_ctr_ = nullptr;
    std::atomic<uint64_t>*                          fallback_ctr_ = nullptr;
    std::atomic<uint64_t>*                          wait_us_sum_ctr_ = nullptr;
    std::atomic<uint64_t>*                          wait_samples_ctr_ = nullptr;
};

struct Pro7VisionJobRequest {
    uint32_t            width            = kPlaywright756Width;
    uint32_t            height           = kPlaywright756Height;
    OverlapContext      overlap_ctx      = OverlapContext::SyncSingleFrameBlocking;
    VisionPrecisionMode precision        = VisionPrecisionMode::W8A16_VDot2F32F16;
    double              overlap_slack_ms = -1.0;
    const uint8_t*      rgb_data         = nullptr;
    size_t              rgb_bytes        = 0;
};

struct Pro7VisionBackendResult {
    bool                  ok            = false;
    bool                  disconnected  = false;
    std::vector<uint16_t> bf16_embeddings;
    double                exec_ms       = 0.0;
    // Optional Shadow-KL Canary telemetry attached by sidecar or test harness.
    bool                  has_canary    = false;
    double                canary_cos    = 1.0;
    double                canary_kl_div = 0.0;
    std::string           error;
};

using Pro7VisionBackendFn = std::function<Pro7VisionBackendResult(
    const Pro7VisionShmJobDesc& desc,
    const uint8_t* rgb_payload,
    size_t rgb_bytes)>;

struct Pro7AsyncVisionStats {
    bool                   enabled                   = false;
    bool                   connected                 = false;
    bool                   canary_tripped            = false;
    uint64_t               submitted                 = 0;
    uint64_t               completed                 = 0;
    uint64_t               consumed                  = 0;
    uint64_t               fallback_xtx              = 0;
    uint64_t               rejected_sync_hard_kill   = 0;
    uint64_t               rejected_w8a8_hard_kill   = 0;
    uint64_t               rejected_queue_full       = 0;
    uint64_t               rejected_disconnected     = 0;
    uint64_t               timeouts                  = 0;
    uint64_t               in_flight                 = 0;
    uint64_t               permanent_xtx_vram_bytes  = 0;
    double                 avg_pro7_exec_ms          = 0.0;
    double                 avg_xtx_wait_stall_ms     = 0.0;
    double                 est_return_dma_756_ms     = estimate_oculink_return_dma_ms(kPlaywright756MergedTokens);
    double                 est_return_dma_644_ms     = estimate_oculink_return_dma_ms(kPlaywright644MergedTokens);
    Pro7Hbm2PartitionPlan  hbm2_plan                 = kDefaultPro7Hbm2Plan;
    Pro7ShadowKlCanaryStats canary{};
};

class Pro7AsyncVisionQueue {
public:
    static constexpr size_t kQueueCapacity = 64u;

    Pro7AsyncVisionQueue() = default;

    ~Pro7AsyncVisionQueue() { stop(); }

    Pro7AsyncVisionQueue(const Pro7AsyncVisionQueue&) = delete;
    Pro7AsyncVisionQueue& operator=(const Pro7AsyncVisionQueue&) = delete;

    // Starts the dedicated background worker channel (strictly 0 work when enabled==false).
    void start(bool enabled,
               bool initially_connected,
               Pro7VisionBackendFn backend_fn = {},
               const Pro7Hbm2PartitionInput& hbm2_in = {})
    {
        stop();
        hbm2_plan_ = plan_pro7_hbm2_partition(hbm2_in);
        enabled_.store(enabled && hbm2_plan_.ok, std::memory_order_release);
        connected_.store(initially_connected && static_cast<bool>(backend_fn), std::memory_order_release);
        backend_fn_ = std::move(backend_fn);
        if (!enabled_.load(std::memory_order_acquire)) {
            return;
        }
        stop_flag_.store(false, std::memory_order_release);
        worker_ = std::thread([this]() { worker_loop(); });
    }

    void stop() noexcept {
        stop_flag_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(wake_mu_);
            wake_cv_.notify_all();
        }
        if (worker_.joinable()) {
            worker_.join();
        }
        // Drain any unpopped lock-free ring entries cleanly (0 leaks guaranteed).
        JobItem* item = nullptr;
        while (ring_.try_pop(item)) {
            if (!item) continue;
            fail_item(*item, TicketState::Disconnected, "pro7 async vision queue stopped");
            delete item;
            in_flight_.fetch_sub(1u, std::memory_order_relaxed);
        }
    }

    void set_connected(bool connected) noexcept {
        connected_.store(connected, std::memory_order_release);
    }

    bool is_enabled() const noexcept { return enabled_.load(std::memory_order_acquire); }
    bool is_connected() const noexcept { return connected_.load(std::memory_order_acquire); }
    bool is_canary_tripped() const noexcept { return canary_tripped_.load(std::memory_order_acquire); }
    const Pro7Hbm2PartitionPlan& hbm2_plan() const noexcept { return hbm2_plan_; }

    // Record an explicit Shadow-KL Canary sample (e.g. from periodic reference audit).
    // Returns true if healthy, false if fail-closed auto-disable was tripped!
    bool observe_shadow_kl_canary(double mean_cos, double kl_div, bool has_nan_or_inf) noexcept {
        std::lock_guard<std::mutex> lk(canary_mu_);
        canary_.samples += 1u;
        canary_.last_mean_cos = mean_cos;
        canary_.last_kl_div = kl_div;
        if (has_nan_or_inf) canary_.nan_inf_events += 1u;
        if (std::isfinite(mean_cos) && mean_cos < canary_.min_observed_cos) {
            canary_.min_observed_cos = mean_cos;
        }
        if (std::isfinite(kl_div) && kl_div > canary_.max_observed_kl_div) {
            canary_.max_observed_kl_div = kl_div;
        }
        const bool ok = !has_nan_or_inf &&
                        std::isfinite(mean_cos) && (mean_cos >= kCanaryMinMeanCos) &&
                        std::isfinite(kl_div) && (kl_div >= 0.0) && (kl_div <= kCanaryMaxKlDiv);
        if (ok) {
            canary_.passes += 1u;
            return true;
        }
        canary_.failures += 1u;
        canary_.auto_disabled_by_canary = true;
        canary_tripped_.store(true, std::memory_order_release);
        return false;
    }

    // Lock-free async submission: returns immediately (0 XTX stall during ViT compute).
    // Hard-kills synchronous blocking single-frame offload and fails closed on disconnect,
    // canary trip, invalid geometry, or disabled flag!
    VisionEmbedTicket submit(const Pro7VisionJobRequest& req) {
        Pro7VisionRouteInput rin{};
        rin.async_opticpak_enabled = enabled_.load(std::memory_order_acquire) &&
                                     !stop_flag_.load(std::memory_order_acquire);
        rin.sidecar_connected      = connected_.load(std::memory_order_acquire);
        rin.canary_tripped         = canary_tripped_.load(std::memory_order_acquire);
        rin.precision              = req.precision;
        rin.overlap_ctx            = req.overlap_ctx;
        rin.width                  = req.width;
        rin.height                 = req.height;
        rin.rgb_payload_bytes      = req.rgb_bytes;
        rin.overlap_slack_ms       = req.overlap_slack_ms;

        const Pro7VisionRouteDecision dec = decide_pro7_vision_route(rin);
        if (!dec.allow_pro7_async) {
            if (dec.reject_reason == RouteRejectReason::SyncSingleFrameHardKill) {
                rejected_sync_hard_kill_.fetch_add(1u, std::memory_order_relaxed);
            } else if (dec.reject_reason == RouteRejectReason::PrecisionW8A8HardKill) {
                rejected_w8a8_hard_kill_.fetch_add(1u, std::memory_order_relaxed);
            } else if (dec.reject_reason == RouteRejectReason::SidecarDisconnected) {
                rejected_disconnected_.fetch_add(1u, std::memory_order_relaxed);
            }
            fallback_xtx_.fetch_add(1u, std::memory_order_relaxed);
            return VisionEmbedTicket(dec.reject_reason);
        }
        if (!req.rgb_data || req.rgb_bytes == 0u) {
            fallback_xtx_.fetch_add(1u, std::memory_order_relaxed);
            return VisionEmbedTicket(RouteRejectReason::PayloadTooLarge);
        }

        const uint64_t jid = next_job_id_.fetch_add(1u, std::memory_order_relaxed);
        auto st = std::make_shared<detail::VisionEmbedSharedState>();
        st->meta.job_id            = jid;
        st->meta.width             = req.width;
        st->meta.height            = req.height;
        st->meta.merged_w          = dec.merged_w;
        st->meta.merged_h          = dec.merged_h;
        st->meta.num_merged_tokens = dec.num_merged_tokens;
        st->meta.hidden_dim        = kVisionHiddenDim;
        st->meta.embed_bf16_bytes  = dec.embed_bf16_bytes;
        st->meta.return_dma_est_ms = dec.est_return_dma_ms;
        st->meta.used_pro7_w8a16   = true;

        auto item = std::make_unique<JobItem>();
        item->state = st;
        item->rgb_payload.assign(req.rgb_data, req.rgb_data + req.rgb_bytes);
        const uint64_t slot_idx = (jid - 1u) & (kQueueCapacity - 1u);
        item->desc.job_id         = jid;
        item->desc.shm_rgb_offset = slot_idx * align_up_64(kPlaywright756RgbBytes);
        item->desc.shm_emb_offset = slot_idx * align_up_64(kPlaywright756EmbedBf16Bytes);
        item->desc.rgb_bytes      = static_cast<uint32_t>(req.rgb_bytes);
        item->desc.emb_bytes      = static_cast<uint32_t>(dec.embed_bf16_bytes);
        item->desc.width          = static_cast<uint16_t>(req.width);
        item->desc.height         = static_cast<uint16_t>(req.height);
        item->desc.merged_tokens  = static_cast<uint16_t>(dec.num_merged_tokens);
        item->desc.hidden_dim     = static_cast<uint16_t>(kVisionHiddenDim);
        item->desc.overlap_ctx    = static_cast<uint8_t>(req.overlap_ctx);
        item->desc.precision_mode = static_cast<uint8_t>(req.precision);
        item->desc.flags          = 0u;
        item->desc.reserved0      = 0u;
        item->desc.ts_submit_ns   = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
        sign_vision_desc(item->desc);

        JobItem* raw = item.get();
        if (!ring_.try_push(raw)) {
            rejected_queue_full_.fetch_add(1u, std::memory_order_relaxed);
            fallback_xtx_.fetch_add(1u, std::memory_order_relaxed);
            return VisionEmbedTicket(RouteRejectReason::QueueFull);
        }
        (void)item.release(); // ownership transferred lock-free to worker/drain
        submitted_.fetch_add(1u, std::memory_order_relaxed);
        in_flight_.fetch_add(1u, std::memory_order_relaxed);
        pending_signal_.fetch_add(1u, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(wake_mu_);
            wake_cv_.notify_one();
        }
        return VisionEmbedTicket(
            jid, std::move(st),
            &consumed_, &timeouts_, &fallback_xtx_, &wait_us_sum_, &wait_samples_);
    }

    Pro7AsyncVisionStats stats() const noexcept {
        Pro7AsyncVisionStats s{};
        s.enabled                 = enabled_.load(std::memory_order_acquire);
        s.connected               = connected_.load(std::memory_order_acquire);
        s.canary_tripped          = canary_tripped_.load(std::memory_order_acquire);
        s.submitted               = submitted_.load(std::memory_order_relaxed);
        s.completed               = completed_.load(std::memory_order_relaxed);
        s.consumed                = consumed_.load(std::memory_order_relaxed);
        s.fallback_xtx            = fallback_xtx_.load(std::memory_order_relaxed);
        s.rejected_sync_hard_kill = rejected_sync_hard_kill_.load(std::memory_order_relaxed);
        s.rejected_w8a8_hard_kill = rejected_w8a8_hard_kill_.load(std::memory_order_relaxed);
        s.rejected_queue_full     = rejected_queue_full_.load(std::memory_order_relaxed);
        s.rejected_disconnected   = rejected_disconnected_.load(std::memory_order_relaxed);
        s.timeouts                = timeouts_.load(std::memory_order_relaxed);
        s.in_flight               = in_flight_.load(std::memory_order_relaxed);
        s.permanent_xtx_vram_bytes = kPermanentXtxVramBytes;
        const uint64_t comp = s.completed;
        if (comp > 0u) {
            s.avg_pro7_exec_ms =
                static_cast<double>(exec_us_sum_.load(std::memory_order_relaxed)) /
                (1000.0 * static_cast<double>(comp));
        }
        const uint64_t ws = wait_samples_.load(std::memory_order_relaxed);
        if (ws > 0u) {
            s.avg_xtx_wait_stall_ms =
                static_cast<double>(wait_us_sum_.load(std::memory_order_relaxed)) /
                (1000.0 * static_cast<double>(ws));
        }
        s.hbm2_plan = hbm2_plan_;
        {
            std::lock_guard<std::mutex> lk(canary_mu_);
            s.canary = canary_;
        }
        return s;
    }

private:
    struct JobItem {
        Pro7VisionShmJobDesc                            desc{};
        std::vector<uint8_t>                            rgb_payload;
        std::shared_ptr<detail::VisionEmbedSharedState> state;
    };

    static constexpr uint64_t align_up_64(uint64_t v) noexcept {
        return (v + 63ull) & ~63ull;
    }

    static void fail_item(JobItem& item, TicketState ts, const char* msg) noexcept {
        if (!item.state) return;
        std::lock_guard<std::mutex> lk(item.state->mu);
        if (item.state->state.load(std::memory_order_acquire) == static_cast<uint8_t>(TicketState::Pending)) {
            item.state->error = msg ? msg : "pro7 async vision error";
            item.state->bf16_embeddings.clear();
            item.state->state.store(static_cast<uint8_t>(ts), std::memory_order_release);
            item.state->cv.notify_all();
        }
    }

    void worker_loop() {
        while (!stop_flag_.load(std::memory_order_acquire)) {
            JobItem* raw = nullptr;
            if (!ring_.try_pop(raw)) {
                std::unique_lock<std::mutex> lk(wake_mu_);
                wake_cv_.wait_for(lk, std::chrono::milliseconds(2), [this]() {
                    return stop_flag_.load(std::memory_order_acquire) ||
                           pending_signal_.load(std::memory_order_acquire) > 0u;
                });
                continue;
            }
            if (pending_signal_.load(std::memory_order_relaxed) > 0u) {
                pending_signal_.fetch_sub(1u, std::memory_order_relaxed);
            }
            std::unique_ptr<JobItem> item(raw);
            if (!item || !item->state) {
                in_flight_.fetch_sub(1u, std::memory_order_relaxed);
                continue;
            }
            if (item->state->cancel_requested.load(std::memory_order_acquire)) {
                fail_item(*item, TicketState::Cancelled, "cancelled");
                in_flight_.fetch_sub(1u, std::memory_order_relaxed);
                continue;
            }
            if (!verify_vision_desc(item->desc)) {
                fail_item(*item, TicketState::Failed, "invalid job descriptor checksum");
                in_flight_.fetch_sub(1u, std::memory_order_relaxed);
                continue;
            }
            if (!connected_.load(std::memory_order_acquire) || !backend_fn_) {
                fail_item(*item, TicketState::Disconnected, "pro7 sidecar disconnected");
                in_flight_.fetch_sub(1u, std::memory_order_relaxed);
                continue;
            }

            const auto t0 = std::chrono::steady_clock::now();
            Pro7VisionBackendResult res{};
            try {
                res = backend_fn_(item->desc, item->rgb_payload.data(), item->rgb_payload.size());
            } catch (...) {
                res.ok = false;
                res.error = "pro7 async vision backend exception";
            }
            const auto t1 = std::chrono::steady_clock::now();
            const uint64_t wall_us = static_cast<uint64_t>(
                std::max<int64_t>(0, std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count()));

            if (res.disconnected) {
                connected_.store(false, std::memory_order_release);
                fail_item(*item, TicketState::Disconnected,
                          res.error.empty() ? "pro7 sidecar disconnected" : res.error.c_str());
                in_flight_.fetch_sub(1u, std::memory_order_relaxed);
                continue;
            }
            const size_t expected_elems =
                static_cast<size_t>(item->desc.merged_tokens) * static_cast<size_t>(item->desc.hidden_dim);
            if (!res.ok || res.bf16_embeddings.size() != expected_elems) {
                fail_item(*item, TicketState::Failed,
                          res.error.empty() ? "pro7 backend returned invalid embedding shape" : res.error.c_str());
                in_flight_.fetch_sub(1u, std::memory_order_relaxed);
                continue;
            }
            const bool has_nan_inf = bf16_has_nan_or_inf(res.bf16_embeddings.data(), res.bf16_embeddings.size());
            if (has_nan_inf || res.has_canary) {
                const bool canary_ok = observe_shadow_kl_canary(
                    res.has_canary ? res.canary_cos : 1.0,
                    res.has_canary ? res.canary_kl_div : 0.0,
                    has_nan_inf);
                if (!canary_ok) {
                    fail_item(*item, TicketState::Failed, "shadow-KL canary tripped (fail-closed to XTX)");
                    in_flight_.fetch_sub(1u, std::memory_order_relaxed);
                    continue;
                }
            }

            {
                std::lock_guard<std::mutex> lk(item->state->mu);
                if (!item->state->cancel_requested.load(std::memory_order_acquire) &&
                    item->state->state.load(std::memory_order_acquire) == static_cast<uint8_t>(TicketState::Pending)) {
                    item->state->meta.pro7_exec_ms = (res.exec_ms > 0.0) ? res.exec_ms : (double(wall_us) / 1000.0);
                    item->state->bf16_embeddings = std::move(res.bf16_embeddings);
                    item->state->state.store(static_cast<uint8_t>(TicketState::Ready), std::memory_order_release);
                    item->state->cv.notify_all();
                }
            }
            exec_us_sum_.fetch_add(wall_us, std::memory_order_relaxed);
            completed_.fetch_add(1u, std::memory_order_relaxed);
            in_flight_.fetch_sub(1u, std::memory_order_relaxed);
        }
    }

    Pro7Hbm2PartitionPlan                         hbm2_plan_ = kDefaultPro7Hbm2Plan;
    LockFreeMpmcRing<JobItem*, kQueueCapacity>    ring_;
    Pro7VisionBackendFn                           backend_fn_;
    std::atomic<bool>                             enabled_{false};
    std::atomic<bool>                             connected_{false};
    std::atomic<bool>                             canary_tripped_{false};
    std::atomic<bool>                             stop_flag_{true};
    std::atomic<uint64_t>                         next_job_id_{1};
    std::atomic<uint64_t>                         pending_signal_{0};
    std::atomic<uint64_t>                         submitted_{0};
    std::atomic<uint64_t>                         completed_{0};
    std::atomic<uint64_t>                         consumed_{0};
    std::atomic<uint64_t>                         fallback_xtx_{0};
    std::atomic<uint64_t>                         rejected_sync_hard_kill_{0};
    std::atomic<uint64_t>                         rejected_w8a8_hard_kill_{0};
    std::atomic<uint64_t>                         rejected_queue_full_{0};
    std::atomic<uint64_t>                         rejected_disconnected_{0};
    std::atomic<uint64_t>                         timeouts_{0};
    std::atomic<uint64_t>                         in_flight_{0};
    std::atomic<uint64_t>                         exec_us_sum_{0};
    std::atomic<uint64_t>                         wait_us_sum_{0};
    std::atomic<uint64_t>                         wait_samples_{0};
    mutable std::mutex                            canary_mu_;
    Pro7ShadowKlCanaryStats                       canary_{};
    std::mutex                                    wake_mu_;
    std::condition_variable                       wake_cv_;
    std::thread                                   worker_;
};

} // namespace pro7_async_vision
} // namespace nemochonk
} // namespace hf
