#pragma once

// ============================================================================
// W3A-3: LongCtx4MController — Unified 1M -> 4M Native & Delta-Seam/.mcard
//        Orchestration Facade
// ----------------------------------------------------------------------------
// Pure C++20 header, safe in BOTH host-only C++20 TUs and HIP/CUDA TUs.
// Unifies the standalone verified modules:
//   - Block 2:  nemochonk_stream_index.hpp   (8 MiB fixed StreamIndex)
//   - Block 3:  nemochonk_exact_union.hpp    (0 B Exact Union Verify M<=11)
//   - Block 4A: nemochonk_wbalsa.hpp         (W-BALSA-38 + Page-BALSA + GVR)
//   - Block 4B: nemochonk_wbalsa_kernels.cuh (RDNA3 Wave32 W-BALSA launchers)
//   - Block 5:  nemochonk_relay_k_alloc.hpp  (Homothetic-k + Alloc-k + RELAY)
//   - Block 6A: nemochonk_4m_native.cuh      (RQ-BALSA-28/18 + M=1..11 + slots)
//   - Block 7A: nemochonk_deltaseam_mcard.hpp (Delta-Seam NMDSEAM1 + .mcard K_card)
//
// Core Guarantees:
//   1. Zero-Regression Noop: When all 9 opt-in NEFON_* flags are 0 (default),
//      is_legacy_256k_noop() == true and callers stay on exact legacy path.
//   2. Exact size_t-safe Byte Planning: Overflow-checked across 256Ki..4Mi+
//      against Core v6 RX 7900 XTX (24,516.8 MiB) & 47 GiB WSL2 DDR5 ceiling,
//      preserving FastMTP v3 (764 MiB), Slot 0+1+2 (<= 295 MiB; 297.5 MiB
//      reserved conservatively), Decensor (0.3 MiB), StreamIndex (8 MiB),
//      Exact Union (0 B), and guest scratch (16-32 MiB).
//   3. Defect-D6 Strict Disjointness: .mcard anchors live strictly in isolated
//      K_card in [0, 768] heap (tag=1), NEVER mixed into K_live (tag=0).
//      K_card = 0 guarantees bit-exact 0.0 delta.
//   4. Registered Env Flags (settings_registry.hpp; MEGASLOT_* > NEFON_*):
//        NEFON_DSA_STREAM_INDEX       (default 1, baseline)
//        NEFON_DSA_EXACT_UNION_VERIFY (default 1, baseline)
//        NEFON_DSA_WBALSA             (default 0, opt-in)
//        NEFON_DSA_HOMOTHETIC_K       (default 0, opt-in)
//        NEFON_DSA_LAYER_ALLOC_K      (default 0, opt-in)
//        NEFON_DSA_RELAY              (default 0, opt-in)
//        NEFON_DSA_RQBALSA_4M         (default 0, opt-in)
//        NEFON_HOT_SLOTS_INDIRECT     (default 0, opt-in)
//        NEFON_DELTA_SEAM_INJECT      (default 0, opt-in)
//        NEFON_MCARD_ISOLATED_HEAP    (default 0, opt-in)
//        NEFON_MTP_TRUNK_SEEDED_UNION (default 0, opt-in)
// ============================================================================

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>
#include <vector>

#if defined(__HIPCC__)
#  include <hip/hip_runtime.h>
#  define LC4M_STREAM hipStream_t
#  define LC4M_ERROR  hipError_t
#elif defined(__CUDACC__)
#  include <cuda_runtime.h>
#  define LC4M_STREAM cudaStream_t
#  define LC4M_ERROR  cudaError_t
#else
#  define LC4M_STREAM void*
#  define LC4M_ERROR  int
#endif

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#  include "env_compat.hpp"
#  include "nemochonk_deltaseam_mcard.hpp"
#  include "nemochonk_exact_union.hpp"
#  include "nemochonk_relay_k_alloc.hpp"
#  include "nemochonk_stream_index.hpp"
#  include "nemochonk_wbalsa.hpp"
#endif

namespace hf {
namespace nemochonk {
namespace longctx4m {

// ----------------------------------------------------------------------------
// Core v6 Hardware, Geometry & Layout Constants (Single Source of Truth)
// ----------------------------------------------------------------------------

inline constexpr size_t kMiB = size_t(1) << 20;
inline constexpr size_t kGiB = size_t(1) << 30;

// Measured RX 7900 XTX usable VRAM ceiling in Core v6: floor(24,516.8 * 2^20).
inline constexpr size_t kGpuTotalVramBytesCoreV6   = 25707719884ULL;
inline constexpr size_t kHostDdr5BudgetBytes       = size_t(47) * kGiB;

// Preserved Core v6 fixed VRAM allocations (must NEVER be evicted by long-ctx!).
inline constexpr size_t kFastMtpVramBytes          = size_t(764) * kMiB;
inline constexpr size_t kSlot012SpecMaxBytes       = size_t(295) * kMiB;
inline constexpr size_t kSlot012ReservedVramBytes  = (size_t(297) * kMiB) + (kMiB / 2ULL); // 297.5 MiB (matches m4_native)
inline constexpr size_t kDecensorVramBytes         = 314573ULL;
inline constexpr size_t kStreamIndexVramBytes      = size_t(8) * kMiB;
inline constexpr size_t kExactUnionVramBytes       = 0ULL;
inline constexpr size_t kGuestScratchMinBytes      = size_t(16) * kMiB;
inline constexpr size_t kGuestScratchDefaultBytes  = size_t(32) * kMiB;

// Core v6 DSA & GDP-H3 exact byte sizes.
inline constexpr int    kTrunkDsaLayers            = 8;
inline constexpr int    kMtpDsaLayers              = 1;
inline constexpr int    kTotalDsaLayers            = kTrunkDsaLayers + kMtpDsaLayers; // 9
inline constexpr size_t kK4V2BytesPerTokLayer      = 240ULL;
inline constexpr size_t kK4V2BytesPerTok9L         = size_t(kTotalDsaLayers) * kK4V2BytesPerTokLayer; // 2,160 B/tok
inline constexpr size_t kInt4IdxBytesPerTokLayer   = 72ULL;
inline constexpr size_t kInt4IdxBytesPerTok9L      = size_t(kTotalDsaLayers) * kInt4IdxBytesPerTokLayer; // 648 B/tok
inline constexpr size_t kWBalsa38RowBytes          = 38ULL;
inline constexpr size_t kWBalsaTail36RowBytes      = 36ULL;
inline constexpr size_t kRqBalsa28RowBytes         = 28ULL;
inline constexpr size_t kRqBalsa18RowBytes         = 18ULL;
inline constexpr size_t kRqVault54RowBytes         = 54ULL;
inline constexpr size_t kRqTail64RowBytes          = 64ULL;
inline constexpr size_t kPageBalsa68Bytes          = 68ULL;
inline constexpr size_t kAngularBuckets            = 1024ULL;
inline constexpr size_t kBucketChunkSize           = 65536ULL;
inline constexpr float  kDefaultOodVaultFrac       = 0.02f;

// GDP-H3 recurrent state per DDR5 hot slot: 24.000 MiB SSM + 6.1875 MiB Conv = 30.1875 MiB.
inline constexpr size_t kGdpSsmBytesPerSlot        = size_t(32) * 24ULL * 64ULL * 128ULL * 4ULL; // 25,165,824 B
inline constexpr size_t kGdpConvBytesPerSlot       = size_t(32) * 16896ULL * 3ULL * 4ULL;        //  6,488,064 B
inline constexpr size_t kGdpH3StateBytesPerSlot    = kGdpSsmBytesPerSlot + kGdpConvBytesPerSlot; // 31,653,888 B
inline constexpr int    kMinHotSlots               = 1;
inline constexpr int    kDefaultHotSlots           = 8;
inline constexpr int    kMaxHotSlots               = 16;

// Block-0 WSL2 zero-copy host-KV ceilings & pageable bounce-ring fallback.
// Real WSL2 d3dkmthk pinned cap matches nemochonk_1m_safety.hpp (kWsl2ZeroCopyCapBytes = 6.000 GiB).
inline constexpr size_t kWsl2RealZeroCopyCapBytes  = size_t(6144) * kMiB;   // 6.000 GiB exact (6,442,450,944 B)
inline constexpr size_t kZeroCopyRealMax           = kWsl2RealZeroCopyCapBytes;
// Legacy theoretical caps preserved for backwards compatibility with existing callers/tests.
inline constexpr size_t kZeroCopyMonolithicMax     = 10200547328ULL;        // 9.500 GiB legacy alias
inline constexpr size_t kZeroCopySlabbedMax        = size_t(10080) * kMiB;  // 9.84375 GiB legacy alias
inline constexpr size_t kDefaultBounceRingBytes    = size_t(64) * kMiB;     // 2 x 32 MiB pinned staging

inline constexpr bool fits_wsl2_real_zero_copy_cap(
    size_t pinned_kv_bytes,
    size_t fixed_pinned_bytes = 0ULL) noexcept
{
    return (fixed_pinned_bytes <= kWsl2RealZeroCopyCapBytes) &&
           (pinned_kv_bytes <= (kWsl2RealZeroCopyCapBytes - fixed_pinned_bytes));
}

// Canonical context tiers supported by the controller.
inline constexpr size_t kSeqTier256K               = 262144ULL;
inline constexpr size_t kSeqTier512K               = 524288ULL;
inline constexpr size_t kSeqTier1M                 = 1048576ULL;
inline constexpr size_t kSeqTier2M                 = 2097152ULL;
inline constexpr size_t kSeqTier4M                 = 4194304ULL;
inline constexpr std::array<size_t, 5> kCanonicalSeqTiers = {
    kSeqTier256K, kSeqTier512K, kSeqTier1M, kSeqTier2M, kSeqTier4M
};

// RELAY escalation budget: hop 0 (initial) + at most 2 escalation hops = 3 total hops.
inline constexpr uint32_t kMaxRelayEscalationHops  = 2u;
inline constexpr uint32_t kMaxRelayTotalHops       = 1u + kMaxRelayEscalationHops;

// Defect-D6 isolated heap tags (strictly disjoint namespaces!).
inline constexpr uint8_t kHeapTagLive              = 0u;
inline constexpr uint8_t kHeapTagMcard             = 1u;
inline constexpr int     kDefaultLiveTopK          = 2048;
inline constexpr int     kDefaultMcardQuotaPerCard = 256;
inline constexpr int     kMaxMcardQuota            = 768;
inline constexpr int     kMaxActiveMcards          = 3;
inline constexpr int     kMaxExactUnionM           = 11;
inline constexpr int     kMinExactUnionM           = 2;
inline constexpr int     kMaxExactUnionK           = 4096;

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
static_assert(sizeof(wbalsa::WBalsa38Row) == kWBalsa38RowBytes, "WBalsa38Row size mismatch");
static_assert(sizeof(wbalsa::RqBalsa28Row) == kRqBalsa28RowBytes, "RqBalsa28Row size mismatch");
static_assert(sizeof(wbalsa::PageBalsaBucket68) == kPageBalsa68Bytes, "PageBalsaBucket68 size mismatch");
static_assert(kTrunkDsaLayers == kRelayNumTrunkDsaLayers, "trunk DSA layer count mismatch");
static_assert(kMtpDsaLayers == kRelayNumMtpDsaLayers, "MTP DSA layer count mismatch");
static_assert(kK4V2BytesPerTokLayer == kRelayK4v2BytesPerTokLayer, "K4V2 byte/tok/layer mismatch");
static_assert(kMaxMcardQuota == deltaseam::kMaxMcardQuota, "K_card max quota mismatch");
static_assert(kMaxActiveMcards == deltaseam::kMaxActiveMcards, "active mcard limit mismatch");
static_assert(kMaxExactUnionM == kExactUnionMaxM, "Exact Union max M mismatch");
static_assert(kMaxExactUnionK == kExactUnionMaxK, "Exact Union max K mismatch");
#endif

// ----------------------------------------------------------------------------
// Enums & Diagnostics
// ----------------------------------------------------------------------------

enum class LongCtx4MTier : uint8_t {
    Legacy256KNoop      = 0, // All 9 opt-in flags are 0 -> exact baseline noop
    StreamIndexInt4     = 1, // Baseline StreamIndex + INT4 indexer
    WBalsa38            = 2, // Block 4A/4B W-BALSA-38 + Page-BALSA-68 + GVR
    RqBalsa28_4M        = 3, // Block 6A RQ-BALSA-28 native 4M+ profile
    RqBalsa18Compact_4M = 4, // Block 6A RQ-BALSA-18 compact fallback profile
};

inline const char* tier_name(LongCtx4MTier t) noexcept {
    switch (t) {
        case LongCtx4MTier::Legacy256KNoop:      return "LEGACY_256K_NOOP";
        case LongCtx4MTier::StreamIndexInt4:     return "STREAM_INDEX_INT4";
        case LongCtx4MTier::WBalsa38:            return "WBALSA_38";
        case LongCtx4MTier::RqBalsa28_4M:        return "RQBALSA_28_4M";
        case LongCtx4MTier::RqBalsa18Compact_4M: return "RQBALSA_18_COMPACT_4M";
    }
    return "UNKNOWN";
}

enum class KvHostBackingMode : uint8_t {
    ZeroCopyMonolithic = 0, // wsl2_zero_copy_ok && k4v2 <= cap (6.000 GiB real; 9.500 GiB legacy)
    ZeroCopySlabbed    = 1, // wsl2_zero_copy_ok && k4v2 <= cap (6.000 GiB real; 9.84375 GiB legacy)
    PageableBounceRing = 2, // fallback pageable host K4V2 + pinned bounce ring
};

inline const char* kv_backing_mode_name(KvHostBackingMode m) noexcept {
    switch (m) {
        case KvHostBackingMode::ZeroCopyMonolithic: return "ZERO_COPY_MONOLITHIC";
        case KvHostBackingMode::ZeroCopySlabbed:    return "ZERO_COPY_SLABBED";
        case KvHostBackingMode::PageableBounceRing: return "PAGEABLE_BOUNCE_RING";
    }
    return "UNKNOWN";
}

enum class BudgetRejectReason : uint8_t {
    None                  = 0,
    InvalidSeqLen         = 1,
    InvalidGeometry       = 2,
    ArithmeticOverflow    = 3,
    VramOverflow          = 4,
    HostRamOverflow       = 5,
    ZeroCopyUnavailable   = 6,
    ZeroCopyLimitExceeded = 7,
    BadMcardQuota         = 8,
};

inline const char* reject_reason_cstr(BudgetRejectReason r) noexcept {
    switch (r) {
        case BudgetRejectReason::None:                  return "ok";
        case BudgetRejectReason::InvalidSeqLen:         return "invalid_seq_len";
        case BudgetRejectReason::InvalidGeometry:       return "invalid_geometry";
        case BudgetRejectReason::ArithmeticOverflow:    return "arithmetic_overflow";
        case BudgetRejectReason::VramOverflow:          return "vram_overflow";
        case BudgetRejectReason::HostRamOverflow:       return "host_ram_overflow";
        case BudgetRejectReason::ZeroCopyUnavailable:   return "zero_copy_unavailable";
        case BudgetRejectReason::ZeroCopyLimitExceeded: return "zero_copy_limit_exceeded";
        case BudgetRejectReason::BadMcardQuota:         return "bad_mcard_quota";
    }
    return "unknown";
}

enum class LongCtx4MDispatchStatus : uint8_t {
    Ok                       = 0,
    DispatchedLegacyFallback = 1, // Caller stays on baseline StreamIndex path
    DisabledNoop             = 2, // Hot-slot indirect disabled; no launch issued
    NullPointer              = 3,
    InvalidArgs              = 4,
    AliasedMcardHeap         = 5, // Defect-D6 violation: live and card buffers alias!
    UnsupportedTier          = 6,
    NeedsCompact18Kernel     = 7, // RQ-BALSA-18 planner-only; no HIP kernel yet
    BackendError             = 8,
};

inline const char* dispatch_status_cstr(LongCtx4MDispatchStatus s) noexcept {
    switch (s) {
        case LongCtx4MDispatchStatus::Ok:                       return "ok";
        case LongCtx4MDispatchStatus::DispatchedLegacyFallback: return "legacy_fallback";
        case LongCtx4MDispatchStatus::DisabledNoop:             return "disabled_noop";
        case LongCtx4MDispatchStatus::NullPointer:              return "null_pointer";
        case LongCtx4MDispatchStatus::InvalidArgs:              return "invalid_args";
        case LongCtx4MDispatchStatus::AliasedMcardHeap:         return "aliased_mcard_heap_d6";
        case LongCtx4MDispatchStatus::UnsupportedTier:          return "unsupported_tier";
        case LongCtx4MDispatchStatus::NeedsCompact18Kernel:     return "needs_compact18_kernel";
        case LongCtx4MDispatchStatus::BackendError:             return "backend_error";
    }
    return "unknown";
}

// ----------------------------------------------------------------------------
// Overflow-Safe size_t Arithmetic & Layer Mapping Helpers
// ----------------------------------------------------------------------------

inline bool lc4m_mul_overflow(size_t a, size_t b, size_t* out) noexcept {
    if (a != 0ULL && b > std::numeric_limits<size_t>::max() / a) {
        return true;
    }
    *out = a * b;
    return false;
}

inline bool lc4m_add_overflow(size_t a, size_t b, size_t* out) noexcept {
    if (std::numeric_limits<size_t>::max() - a < b) {
        return true;
    }
    *out = a + b;
    return false;
}

inline bool is_canonical_seq_tier(size_t seq_len) noexcept {
    for (size_t t : kCanonicalSeqTiers) {
        if (seq_len == t) return true;
    }
    return false;
}

// Explicit non-ambiguous Core v6 model block index -> trunk DSA ordinal [0..7].
// Returns -1 if block_idx is not one of {5, 12, 21, 30, 39, 48, 57, 64}.
inline constexpr int block_idx_to_dsa_ordinal(int block_idx) noexcept {
    switch (block_idx) {
        case  5: return 0;
        case 12: return 1;
        case 21: return 2;
        case 30: return 3;
        case 39: return 4;
        case 48: return 5;
        case 57: return 6;
        case 64: return 7;
        default: return -1;
    }
}

// ----------------------------------------------------------------------------
// LongCtx4MConfig & Registered Environment Loader
// ----------------------------------------------------------------------------

struct LongCtx4MConfig {
    // Baseline default-1 flags (already active in legacy 256K path).
    bool dsa_stream_index       = true;  // NEFON_DSA_STREAM_INDEX
    bool dsa_exact_union_verify = true;  // NEFON_DSA_EXACT_UNION_VERIFY

    // Opt-in default-0 flags (exact names from settings_registry.hpp).
    bool dsa_wbalsa             = false; // NEFON_DSA_WBALSA
    bool dsa_homothetic_k       = false; // NEFON_DSA_HOMOTHETIC_K
    bool dsa_layer_alloc_k      = false; // NEFON_DSA_LAYER_ALLOC_K
    bool dsa_relay              = false; // NEFON_DSA_RELAY
    bool dsa_rqbalsa_4m         = false; // NEFON_DSA_RQBALSA_4M
    bool hot_slots_indirect     = false; // NEFON_HOT_SLOTS_INDIRECT
    bool delta_seam_inject      = false; // NEFON_DELTA_SEAM_INJECT
    bool mcard_isolated_heap    = false; // NEFON_MCARD_ISOLATED_HEAP
    bool mtp_trunk_seeded_union = false; // NEFON_MTP_TRUNK_SEEDED_UNION

    // Derived zero-regression gate: true iff ALL 9 opt-in flags are false.
    bool legacy_256k_noop       = true;

    bool any_opt_in_enabled() const noexcept {
        return dsa_wbalsa ||
               dsa_homothetic_k ||
               dsa_layer_alloc_k ||
               dsa_relay ||
               dsa_rqbalsa_4m ||
               hot_slots_indirect ||
               delta_seam_inject ||
               mcard_isolated_heap ||
               mtp_trunk_seeded_union;
    }

    bool is_legacy_256k_noop() const noexcept {
        return !any_opt_in_enabled();
    }

    void refresh_noop_flag() noexcept {
        legacy_256k_noop = !any_opt_in_enabled();
    }
};

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
inline bool parse_lc4m_bool(const char* raw, bool default_val) noexcept {
    if (raw == nullptr) return default_val;
    std::string_view sv(raw);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
    if (sv.empty()) return default_val;
    auto eq_ci = [](std::string_view a, std::string_view b) noexcept {
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); ++i) {
            const char la = static_cast<char>(std::tolower(static_cast<unsigned char>(a[i])));
            const char lb = static_cast<char>(std::tolower(static_cast<unsigned char>(b[i])));
            if (la != lb) return false;
        }
        return true;
    };
    if (eq_ci(sv, "1") || eq_ci(sv, "true") || eq_ci(sv, "yes") || eq_ci(sv, "on")) return true;
    if (eq_ci(sv, "0") || eq_ci(sv, "false") || eq_ci(sv, "no") || eq_ci(sv, "off")) return false;
    bool all_digits = true;
    bool any_nonzero = false;
    for (char c : sv) {
        if (c < '0' || c > '9') { all_digits = false; break; }
        if (c != '0') any_nonzero = true;
    }
    return all_digits ? any_nonzero : default_val;
}

// Loads all registered flags via hf::env::get() (MEGASLOT_* takes priority over NEFON_*).
inline LongCtx4MConfig load_longctx_4m_config_from_env() noexcept {
    LongCtx4MConfig cfg{};
    cfg.dsa_stream_index       = parse_lc4m_bool(hf::env::get("NEFON_DSA_STREAM_INDEX"), true);
    cfg.dsa_exact_union_verify = parse_lc4m_bool(hf::env::get("NEFON_DSA_EXACT_UNION_VERIFY"), true);
    cfg.dsa_wbalsa             = parse_lc4m_bool(hf::env::get("NEFON_DSA_WBALSA"), false);
    cfg.dsa_homothetic_k       = parse_lc4m_bool(hf::env::get("NEFON_DSA_HOMOTHETIC_K"), false);
    cfg.dsa_layer_alloc_k      = parse_lc4m_bool(hf::env::get("NEFON_DSA_LAYER_ALLOC_K"), false);
    cfg.dsa_relay              = parse_lc4m_bool(hf::env::get("NEFON_DSA_RELAY"), false);
    cfg.dsa_rqbalsa_4m         = parse_lc4m_bool(hf::env::get("NEFON_DSA_RQBALSA_4M"), false);
    cfg.hot_slots_indirect     = parse_lc4m_bool(hf::env::get("NEFON_HOT_SLOTS_INDIRECT"), false);
    cfg.delta_seam_inject      = parse_lc4m_bool(hf::env::get("NEFON_DELTA_SEAM_INJECT"), false);
    cfg.mcard_isolated_heap    = parse_lc4m_bool(hf::env::get("NEFON_MCARD_ISOLATED_HEAP"), false);
    cfg.mtp_trunk_seeded_union = parse_lc4m_bool(hf::env::get("NEFON_MTP_TRUNK_SEEDED_UNION"), false);
    cfg.refresh_noop_flag();
    return cfg;
}
#endif

// ----------------------------------------------------------------------------
// Exact size_t-Safe Byte Budget Planner (256Ki..4Mi+ Native)
// ----------------------------------------------------------------------------

struct LongCtx4MBudgetRequest {
    size_t max_seq_len              = kSeqTier1M;
    size_t free_vram_bytes          = size_t(3) * kGiB; // Headroom after Core v6 weights + activations
    size_t total_vram_bytes         = kGpuTotalVramBytesCoreV6;
    size_t available_host_ram_bytes = kHostDdr5BudgetBytes;
    bool   wsl2_zero_copy_ok             = true;  // From Block-0 WSL2 zero-copy probe
    bool   require_zero_copy_kv          = false; // If true, reject fallback to pageable bounce ring
    bool   enforce_real_wsl2_zero_copy_cap = false; // If true, enforce real 6.000 GiB d3dkmthk pinned cap
    size_t fixed_pinned_bytes            = 0ULL;  // Optional fixed WSL2 pinned overhead (e.g. tok_emb + staging)
    size_t bounce_ring_bytes             = kDefaultBounceRingBytes;
    size_t guest_scratch_bytes      = kGuestScratchDefaultBytes;
    int    hot_slots                = kDefaultHotSlots; // 1..16 (typical 4..8)
    int    max_chunk                = 512;
    int    max_spec_k               = 10; // M <= 11
    bool   bf16_fused               = true;
    int    active_mcard_count       = 0;
    int    mcard_quota_per_card     = kDefaultMcardQuotaPerCard;
    size_t max_survivors_cap        = 65536ULL;
    float  ood_vault_frac           = kDefaultOodVaultFrac;
    bool   include_fixed_core_v6    = true;  // Reserve FastMTP + Slot012 + Decensor + StreamIdx + Guest
    bool   include_page_balsa       = true;
    bool   include_host_tail        = true;
    bool   include_mtp_idx_layer    = false; // Legacy INT4 always uses 9L; W/RQ-BALSA default 8L
    bool   allow_rqbalsa18_fallback = true;
};

struct LongCtx4MBudgetPlan {
    bool               ok                         = false;
    BudgetRejectReason reject_reason              = BudgetRejectReason::None;
    bool               legacy_256k_noop           = true;
    bool               is_canonical_tier          = false;
    LongCtx4MTier      selected_tier              = LongCtx4MTier::Legacy256KNoop;
    KvHostBackingMode  kv_backing_mode            = KvHostBackingMode::ZeroCopyMonolithic;

    size_t             max_seq_len                = 0;
    size_t             max_safe_seq_len           = 0;
    size_t             effective_vram_cap_bytes   = 0;
    size_t             vram_total_bytes           = 0;
    size_t             vram_headroom_left_bytes   = 0;
    size_t             host_ram_total_bytes       = 0;
    size_t             host_ram_headroom_left_bytes = 0;

    // VRAM line items
    size_t             idx_vram_bytes             = 0;
    size_t             ood_vault_vram_bytes       = 0;
    size_t             page_balsa_vram_bytes      = 0;
    size_t             union_bitset_vram_bytes    = 0;
    size_t             survivor_scratch_vram_bytes = 0;
    size_t             stream_index_vram_bytes    = 0;
    size_t             exact_union_vram_bytes     = 0; // Always 0 B (reuses d_scratch_bf16_)
    size_t             mcard_heap_vram_bytes      = 0; // Isolated K_card top-K heap only (<= 4 KiB)
    size_t             fast_mtp_vram_bytes        = 0;
    size_t             slot012_vram_bytes         = 0; // 297.5 MiB conservative (spec <= 295 MiB)
    size_t             decensor_vram_bytes        = 0;
    size_t             guest_scratch_vram_bytes   = 0;
    size_t             preserved_fixed_vram_bytes = 0;

    // Host DDR5 line items
    size_t             k4v2_9l_host_bytes            = 0;
    size_t             host_tail_8l_bytes            = 0;
    size_t             hot_slots_host_bytes          = 0;
    size_t             bounce_ring_host_bytes        = 0;
    size_t             wsl2_real_zero_copy_cap_bytes = kWsl2RealZeroCopyCapBytes; // 6.000 GiB real WSL2 cap
    bool               fits_wsl2_real_zero_copy_cap  = false;

    // Metadata
    int                idx_layers_in_vram         = kTotalDsaLayers;
    size_t             idx_row_bytes              = kInt4IdxBytesPerTokLayer;
    int                k_card_reserved            = 0;
    bool               k_card_strictly_disjoint   = false;
    size_t             ood_vault_rows_per_layer   = 0;
    size_t             page_balsa_chunks          = 0;
};

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

namespace detail {

inline bool compute_budget_for_tier(
    size_t                        seq_len,
    LongCtx4MTier                 tier,
    const LongCtx4MBudgetRequest& req,
    const LongCtx4MConfig&        cfg,
    LongCtx4MBudgetPlan*          out) noexcept
{
    LongCtx4MBudgetPlan p{};
    p.max_seq_len       = seq_len;
    p.is_canonical_tier = is_canonical_seq_tier(seq_len);
    p.legacy_256k_noop  = cfg.is_legacy_256k_noop();
    p.selected_tier     = tier;
    p.exact_union_vram_bytes = kExactUnionVramBytes; // 0 B

    if (seq_len == 0ULL || seq_len > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        p.reject_reason = BudgetRejectReason::InvalidSeqLen;
        *out = p;
        return false;
    }
    if (req.hot_slots < kMinHotSlots || req.hot_slots > kMaxHotSlots ||
        req.max_spec_k < 0 ||
        static_cast<size_t>(req.max_spec_k) + 1ULL > static_cast<size_t>(kMaxExactUnionM) ||
        req.max_chunk <= 0 || req.total_vram_bytes == 0ULL ||
        req.available_host_ram_bytes == 0ULL) {
        p.reject_reason = BudgetRejectReason::InvalidGeometry;
        *out = p;
        return false;
    }
    if (req.active_mcard_count < 0 || req.mcard_quota_per_card < 0) {
        p.reject_reason = BudgetRejectReason::BadMcardQuota;
        *out = p;
        return false;
    }

    // 1. K4V2 Host-RAM KV (always 9 DSA layers: 8 trunk + 1 MTP = 2,160 B/tok)
    if (lc4m_mul_overflow(seq_len, kK4V2BytesPerTok9L, &p.k4v2_9l_host_bytes)) {
        p.reject_reason = BudgetRejectReason::ArithmeticOverflow;
        *out = p;
        return false;
    }

    // Zero-copy vs pageable bounce-ring selection from Block-0 probe.
    // Always report honest real 6.000 GiB WSL2 d3dkmthk fit status.
    p.wsl2_real_zero_copy_cap_bytes = kWsl2RealZeroCopyCapBytes;
    p.fits_wsl2_real_zero_copy_cap =
        fits_wsl2_real_zero_copy_cap(p.k4v2_9l_host_bytes, req.fixed_pinned_bytes);

    const size_t zc_mono_cap = req.enforce_real_wsl2_zero_copy_cap
        ? ((req.fixed_pinned_bytes <= kWsl2RealZeroCopyCapBytes)
               ? (kWsl2RealZeroCopyCapBytes - req.fixed_pinned_bytes)
               : 0ULL)
        : kZeroCopyMonolithicMax;
    const size_t zc_slab_cap = req.enforce_real_wsl2_zero_copy_cap
        ? zc_mono_cap
        : kZeroCopySlabbedMax;

    if (req.wsl2_zero_copy_ok) {
        if (p.k4v2_9l_host_bytes <= zc_mono_cap) {
            p.kv_backing_mode = KvHostBackingMode::ZeroCopyMonolithic;
            p.bounce_ring_host_bytes = 0ULL;
        } else if (p.k4v2_9l_host_bytes <= zc_slab_cap) {
            p.kv_backing_mode = KvHostBackingMode::ZeroCopySlabbed;
            p.bounce_ring_host_bytes = 0ULL;
        } else {
            if (req.require_zero_copy_kv) {
                p.reject_reason = BudgetRejectReason::ZeroCopyLimitExceeded;
                *out = p;
                return false;
            }
            p.kv_backing_mode = KvHostBackingMode::PageableBounceRing;
            p.bounce_ring_host_bytes = req.bounce_ring_bytes;
        }
    } else {
        if (req.require_zero_copy_kv) {
            p.reject_reason = BudgetRejectReason::ZeroCopyUnavailable;
            *out = p;
            return false;
        }
        p.kv_backing_mode = KvHostBackingMode::PageableBounceRing;
        p.bounce_ring_host_bytes = req.bounce_ring_bytes;
    }

    // 2. StreamIndex sizing (8 MiB BF16 fixed when enabled, else legacy L-scaling!).
    const StreamIndexSizing sis = compute_idx_score_sizing(
        seq_len, req.max_chunk, req.max_spec_k, req.bf16_fused, cfg.dsa_stream_index);
    if (lc4m_mul_overflow(sis.alloc_floats, sizeof(float), &p.stream_index_vram_bytes)) {
        p.reject_reason = BudgetRejectReason::ArithmeticOverflow;
        *out = p;
        return false;
    }

    // 3. Indexer VRAM, OOD vault, Page-BALSA-68, union bitset, survivor scratch, host tail.
    const bool is_int4 = (tier == LongCtx4MTier::Legacy256KNoop ||
                          tier == LongCtx4MTier::StreamIndexInt4);
    const bool is_wb38 = (tier == LongCtx4MTier::WBalsa38);
    const bool is_rq28 = (tier == LongCtx4MTier::RqBalsa28_4M);
    const bool is_rq18 = (tier == LongCtx4MTier::RqBalsa18Compact_4M);

    if (is_int4) {
        p.idx_layers_in_vram = kTotalDsaLayers; // 9 * 72 = 648 B/tok
        p.idx_row_bytes = kInt4IdxBytesPerTokLayer;
    } else {
        p.idx_layers_in_vram = req.include_mtp_idx_layer ? kTotalDsaLayers : kTrunkDsaLayers;
        p.idx_row_bytes = is_wb38 ? kWBalsa38RowBytes : (is_rq28 ? kRqBalsa28RowBytes : kRqBalsa18RowBytes);
    }

    size_t idx_per_tok = 0ULL;
    if (lc4m_mul_overflow(static_cast<size_t>(p.idx_layers_in_vram), p.idx_row_bytes, &idx_per_tok) ||
        lc4m_mul_overflow(seq_len, idx_per_tok, &p.idx_vram_bytes)) {
        p.reject_reason = BudgetRejectReason::ArithmeticOverflow;
        *out = p;
        return false;
    }

    if (is_rq28 || is_rq18) {
        const float vfrac = std::clamp(req.ood_vault_frac, 0.0f, 1.0f);
        p.ood_vault_rows_per_layer = (vfrac > 0.0f)
            ? static_cast<size_t>(std::ceil(static_cast<double>(seq_len) * static_cast<double>(vfrac)))
            : 0ULL;
        size_t vault_per_row = 0ULL;
        if (lc4m_mul_overflow(static_cast<size_t>(p.idx_layers_in_vram), kRqVault54RowBytes, &vault_per_row) ||
            lc4m_mul_overflow(p.ood_vault_rows_per_layer, vault_per_row, &p.ood_vault_vram_bytes)) {
            p.reject_reason = BudgetRejectReason::ArithmeticOverflow;
            *out = p;
            return false;
        }
        const size_t bitset_words = (seq_len + 31ULL) / 32ULL;
        if (lc4m_mul_overflow(bitset_words, sizeof(uint32_t), &p.union_bitset_vram_bytes)) {
            p.reject_reason = BudgetRejectReason::ArithmeticOverflow;
            *out = p;
            return false;
        }
        if (req.include_host_tail) {
            size_t tail_per_tok = 0ULL;
            if (lc4m_mul_overflow(static_cast<size_t>(p.idx_layers_in_vram), kRqTail64RowBytes, &tail_per_tok) ||
                lc4m_mul_overflow(seq_len, tail_per_tok, &p.host_tail_8l_bytes)) {
                p.reject_reason = BudgetRejectReason::ArithmeticOverflow;
                *out = p;
                return false;
            }
        }
    } else if (is_wb38 && req.include_host_tail) {
        size_t tail_per_tok = 0ULL;
        if (lc4m_mul_overflow(static_cast<size_t>(p.idx_layers_in_vram), kWBalsaTail36RowBytes, &tail_per_tok) ||
            lc4m_mul_overflow(seq_len, tail_per_tok, &p.host_tail_8l_bytes)) {
            p.reject_reason = BudgetRejectReason::ArithmeticOverflow;
            *out = p;
            return false;
        }
    }

    if (!is_int4 && req.include_page_balsa) {
        p.page_balsa_chunks = (seq_len + kBucketChunkSize - 1ULL) / kBucketChunkSize;
        size_t per_chunk = 0ULL;
        if (lc4m_mul_overflow(kAngularBuckets, kPageBalsa68Bytes, &per_chunk) ||
            lc4m_mul_overflow(per_chunk, static_cast<size_t>(p.idx_layers_in_vram), &per_chunk) ||
            lc4m_mul_overflow(p.page_balsa_chunks, per_chunk, &p.page_balsa_vram_bytes)) {
            p.reject_reason = BudgetRejectReason::ArithmeticOverflow;
            *out = p;
            return false;
        }
    }

    if (!is_int4) {
        const size_t verify_m = static_cast<size_t>(req.max_spec_k + 1);
        size_t surv_idx = 0ULL;
        size_t refine_out = 0ULL;
        if (lc4m_mul_overflow(req.max_survivors_cap, sizeof(int32_t), &surv_idx) ||
            lc4m_mul_overflow(verify_m, req.max_survivors_cap, &refine_out) ||
            lc4m_mul_overflow(refine_out, sizeof(uint32_t) + sizeof(int32_t) + sizeof(float), &refine_out) ||
            lc4m_add_overflow(surv_idx, refine_out, &p.survivor_scratch_vram_bytes)) {
            p.reject_reason = BudgetRejectReason::ArithmeticOverflow;
            *out = p;
            return false;
        }
    }

    // 4. Isolated .mcard K_card heap reservation (strictly disjoint from K_live!).
    if (cfg.mcard_isolated_heap && req.active_mcard_count > 0 && req.mcard_quota_per_card > 0) {
        const int eff_cards = std::min(req.active_mcard_count, kMaxActiveMcards);
        size_t raw_quota = 0ULL;
        if (lc4m_mul_overflow(static_cast<size_t>(eff_cards),
                              static_cast<size_t>(req.mcard_quota_per_card), &raw_quota)) {
            p.reject_reason = BudgetRejectReason::BadMcardQuota;
            *out = p;
            return false;
        }
        p.k_card_reserved = deltaseam::clamp_k_card_quota(
            static_cast<int>(std::min<size_t>(raw_quota, static_cast<size_t>(kMaxMcardQuota))),
            kMaxMcardQuota);
        // (score, idx) pairs inside isolated heap = 8 B/entry.
        p.mcard_heap_vram_bytes = static_cast<size_t>(p.k_card_reserved) * (sizeof(uint32_t) + sizeof(int32_t));
    } else {
        p.k_card_reserved = 0;
        p.mcard_heap_vram_bytes = 0ULL;
    }

    // 5. Preserved Core v6 fixed VRAM allocations (never evicted!).
    if (req.include_fixed_core_v6) {
        const size_t guest_b = (req.guest_scratch_bytes == 0ULL)
            ? kGuestScratchDefaultBytes
            : std::clamp(req.guest_scratch_bytes, kGuestScratchMinBytes, kGuestScratchDefaultBytes);
        p.fast_mtp_vram_bytes      = kFastMtpVramBytes;
        p.slot012_vram_bytes       = kSlot012ReservedVramBytes; // 297.5 MiB >= 295 MiB spec
        p.decensor_vram_bytes      = kDecensorVramBytes;
        p.guest_scratch_vram_bytes = guest_b;
        p.preserved_fixed_vram_bytes =
            p.fast_mtp_vram_bytes +
            p.slot012_vram_bytes +
            p.decensor_vram_bytes +
            p.stream_index_vram_bytes +
            p.guest_scratch_vram_bytes;
    }

    // 6. Hot-Slot DDR5 table (1..16 slots x 30.1875 MiB GDP-H3 state).
    if (lc4m_mul_overflow(static_cast<size_t>(req.hot_slots), kGdpH3StateBytesPerSlot, &p.hot_slots_host_bytes)) {
        p.reject_reason = BudgetRejectReason::ArithmeticOverflow;
        *out = p;
        return false;
    }

    // 7. Sum live VRAM items, verify mcard byte-range disjointness, and sum Host DDR5.
    size_t vram_sum = req.include_fixed_core_v6 ? p.preserved_fixed_vram_bytes : p.stream_index_vram_bytes;
    const size_t live_vram_items[] = {
        p.idx_vram_bytes,
        p.ood_vault_vram_bytes,
        p.page_balsa_vram_bytes,
        p.union_bitset_vram_bytes,
        p.survivor_scratch_vram_bytes,
    };
    for (size_t item : live_vram_items) {
        if (lc4m_add_overflow(vram_sum, item, &vram_sum)) {
            p.reject_reason = BudgetRejectReason::ArithmeticOverflow;
            *out = p;
            return false;
        }
    }
    const size_t live_vram_end = vram_sum;
    if (p.mcard_heap_vram_bytes == 0ULL) {
        p.k_card_strictly_disjoint = true;
    } else {
        size_t mcard_end = 0ULL;
        if (lc4m_add_overflow(live_vram_end, p.mcard_heap_vram_bytes, &mcard_end)) {
            p.k_card_strictly_disjoint = false;
            p.reject_reason = BudgetRejectReason::ArithmeticOverflow;
            *out = p;
            return false;
        }
        p.k_card_strictly_disjoint = (mcard_end > live_vram_end);
        vram_sum = mcard_end;
    }
    p.vram_total_bytes = vram_sum;

    size_t host_sum = p.k4v2_9l_host_bytes;
    if (lc4m_add_overflow(host_sum, p.host_tail_8l_bytes, &host_sum) ||
        lc4m_add_overflow(host_sum, p.hot_slots_host_bytes, &host_sum) ||
        lc4m_add_overflow(host_sum, p.bounce_ring_host_bytes, &host_sum)) {
        p.reject_reason = BudgetRejectReason::ArithmeticOverflow;
        *out = p;
        return false;
    }
    p.host_ram_total_bytes = host_sum;

    // 8. Fail-closed VRAM & Host-RAM headroom checks.
    p.effective_vram_cap_bytes = std::min(req.free_vram_bytes, req.total_vram_bytes);
    if (p.vram_total_bytes > p.effective_vram_cap_bytes) {
        p.reject_reason = BudgetRejectReason::VramOverflow;
        *out = p;
        return false;
    }
    if (p.host_ram_total_bytes > req.available_host_ram_bytes) {
        p.reject_reason = BudgetRejectReason::HostRamOverflow;
        *out = p;
        return false;
    }

    p.vram_headroom_left_bytes     = p.effective_vram_cap_bytes - p.vram_total_bytes;
    p.host_ram_headroom_left_bytes = req.available_host_ram_bytes - p.host_ram_total_bytes;
    p.reject_reason                = BudgetRejectReason::None;
    p.ok                           = true;
    *out = p;
    return true;
}

inline size_t find_max_safe_seq_len(
    LongCtx4MTier                 tier,
    const LongCtx4MBudgetRequest& req,
    const LongCtx4MConfig&        cfg) noexcept
{
    size_t lo = 0ULL;
    size_t hi = static_cast<size_t>(std::numeric_limits<int32_t>::max());
    LongCtx4MBudgetPlan probe{};
    while (lo < hi) {
        const size_t mid = lo + (hi - lo + 1ULL) / 2ULL;
        if (compute_budget_for_tier(mid, tier, req, cfg, &probe)) {
            lo = mid;
        } else {
            hi = mid - 1ULL;
        }
    }
    return lo;
}

} // namespace detail

inline LongCtx4MTier select_preferred_tier(const LongCtx4MConfig& cfg) noexcept {
    if (cfg.is_legacy_256k_noop()) {
        return LongCtx4MTier::Legacy256KNoop;
    }
    if (cfg.dsa_rqbalsa_4m) {
        return LongCtx4MTier::RqBalsa28_4M;
    }
    if (cfg.dsa_wbalsa) {
        return LongCtx4MTier::WBalsa38;
    }
    return LongCtx4MTier::StreamIndexInt4;
}

inline LongCtx4MBudgetPlan compute_longctx_4m_budget(
    const LongCtx4MBudgetRequest& req,
    const LongCtx4MConfig&        cfg) noexcept
{
    const LongCtx4MTier preferred = select_preferred_tier(cfg);
    LongCtx4MBudgetPlan plan{};
    if (detail::compute_budget_for_tier(req.max_seq_len, preferred, req, cfg, &plan)) {
        plan.max_safe_seq_len = detail::find_max_safe_seq_len(preferred, req, cfg);
        return plan;
    }
    // Optional RQ-BALSA-28 -> RQ-BALSA-18 compact fallback ONLY on VRAM overflow.
    if (preferred == LongCtx4MTier::RqBalsa28_4M &&
        req.allow_rqbalsa18_fallback &&
        plan.reject_reason == BudgetRejectReason::VramOverflow) {
        LongCtx4MBudgetPlan p18{};
        if (detail::compute_budget_for_tier(req.max_seq_len, LongCtx4MTier::RqBalsa18Compact_4M, req, cfg, &p18)) {
            p18.max_safe_seq_len = detail::find_max_safe_seq_len(LongCtx4MTier::RqBalsa18Compact_4M, req, cfg);
            return p18;
        }
        p18.max_safe_seq_len = detail::find_max_safe_seq_len(LongCtx4MTier::RqBalsa18Compact_4M, req, cfg);
        return p18;
    }
    if (plan.reject_reason != BudgetRejectReason::InvalidGeometry &&
        plan.reject_reason != BudgetRejectReason::BadMcardQuota) {
        plan.max_safe_seq_len = detail::find_max_safe_seq_len(preferred, req, cfg);
    }
    return plan;
}

// ----------------------------------------------------------------------------
// Cycle-Free RELAY Escalation Guard (<= 2 Escalation Hops, Zero Heap Alloc)
// ----------------------------------------------------------------------------

struct RelayEscalationGuard {
    uint32_t                                           escalation_hops_used = 0u;
    uint32_t                                           max_escalation_hops  = kMaxRelayEscalationHops;
    uint64_t                                           visited_span_mask    = 0ULL;
    size_t                                             visited_count        = 0ULL;
    std::array<RelayInterval, kRelayMaxSpansHardCap>   visited_intervals{};

    void reset(uint32_t max_hops = kMaxRelayEscalationHops) noexcept {
        escalation_hops_used = 0u;
        max_escalation_hops  = std::min<uint32_t>(max_hops, kMaxRelayEscalationHops);
        visited_span_mask    = 0ULL;
        visited_count        = 0ULL;
        visited_intervals    = {};
    }

    uint32_t hops_remaining() const noexcept {
        return (escalation_hops_used < max_escalation_hops)
            ? (max_escalation_hops - escalation_hops_used)
            : 0u;
    }

    bool can_visit_bucket(uint32_t span_bucket) const noexcept {
        if (escalation_hops_used >= max_escalation_hops) return false;
        const uint64_t bit = uint64_t(1) << (span_bucket & 63u);
        return (visited_span_mask & bit) == 0ULL;
    }

    bool overlaps_visited(RelayInterval iv) const noexcept {
        for (size_t i = 0; i < visited_count; ++i) {
            if (iv.overlaps(visited_intervals[i])) return true;
        }
        return false;
    }

    bool try_record_hop(uint32_t span_bucket, RelayInterval iv) noexcept {
        if (!iv.valid()) return false;
        if (escalation_hops_used >= max_escalation_hops) return false;
        if (visited_count >= kRelayMaxSpansHardCap) return false;
        if (overlaps_visited(iv)) return false;
        const uint64_t bit = uint64_t(1) << (span_bucket & 63u);
        if ((visited_span_mask & bit) != 0ULL) return false;
        visited_span_mask |= bit;
        visited_intervals[visited_count++] = iv;
        ++escalation_hops_used;
        return true;
    }
};

// ----------------------------------------------------------------------------
// Per-Layer Step Plan (Homothetic-k + Alloc-k + K_card Isolation + RELAY)
// ----------------------------------------------------------------------------

struct LongCtx4MLayerPlan {
    bool          legacy_noop                   = true;
    LongCtx4MTier tier                          = LongCtx4MTier::Legacy256KNoop;
    size_t        seq_len                       = 0;
    int           M                             = 0;
    int           dsa_layer_ordinal             = 0;
    bool          is_mtp_layer                  = false;

    // Live heap (tag = 0)
    int           k_live_requested              = 0;
    int           k_live                        = 0;
    bool          k_live_capped_by_buffer       = false;
    uint8_t       live_heap_tag                 = kHeapTagLive;
    DsaLdsLayout  lds_layout                    = DsaLdsLayout::ValIdxPairs;
    size_t        lds_bytes                     = 0;

    // Isolated .mcard heap (tag = 1, Defect-D6 strictly disjoint!)
    int           k_card                        = 0;
    int           active_mcards_mounted         = 0;
    uint8_t       mcard_heap_tag                = kHeapTagMcard;
    bool          mcard_heap_active             = false;
    bool          mcard_heap_disjoint_from_live = false;
    bool          mcard_zero_delta_noop         = true;

    // Exact Union Verify (3A) & Trunk-Seeded MTP (3B)
    bool          exact_union_verify_eligible   = false;
    int           exact_union_radix_passes      = 3;
    bool          mtp_trunk_seeded_eligible     = false;

    // RELAY multi-hop escalation (<= 2 escalation hops, cycle-free mask)
    bool          relay_allowed                 = false;
    uint32_t      relay_hops_remaining          = 0u;
    bool          relay_cycle_blocked           = false;

    // Hot-slot indirect graph safety
    bool          hot_slots_indirect_active     = false;
};

inline LongCtx4MLayerPlan plan_layer_step(
    size_t                                            seq_len,
    int                                               M,
    int                                               dsa_layer_ordinal,
    int                                               active_mcard_count,
    bool                                              is_mtp_layer,
    const LongCtx4MConfig&                            cfg,
    int                                               k_live_buf_cap = kMaxExactUnionK,
    int                                               k_card_per_card = kDefaultMcardQuotaPerCard,
    bool                                              is_query_or_decode = true,
    const std::array<float, kRelayNumTrunkDsaLayers>* layer_demand_scores = nullptr,
    bool                                              relay_escalation_requested = false,
    const RelayEscalationGuard*                       relay_guard = nullptr,
    uint32_t                                          candidate_span_bucket = 0u,
    bool                                              rqbalsa18_compact_active = false) noexcept
{
    LongCtx4MLayerPlan lp{};
    lp.seq_len           = seq_len;
    lp.M                 = M;
    lp.dsa_layer_ordinal = dsa_layer_ordinal;
    lp.is_mtp_layer      = is_mtp_layer;
    lp.live_heap_tag     = kHeapTagLive;
    lp.mcard_heap_tag    = kHeapTagMcard;
    lp.mcard_heap_disjoint_from_live = false; // Computed from tag/extent checks below.

    const int eff_buf_cap = std::max(0, k_live_buf_cap);
    lp.exact_union_radix_passes = exact_union_radix_passes(
        static_cast<int>(std::min<size_t>(seq_len, static_cast<size_t>(std::numeric_limits<int>::max()))));

    if (cfg.is_legacy_256k_noop()) {
        lp.legacy_noop = true;
        lp.tier        = LongCtx4MTier::Legacy256KNoop;
        const size_t base = std::min<size_t>(seq_len, static_cast<size_t>(kDefaultLiveTopK));
        lp.k_live_requested = static_cast<int>(base);
        lp.k_live           = static_cast<int>(std::min<size_t>(base, static_cast<size_t>(eff_buf_cap)));
        lp.k_live_capped_by_buffer = (lp.k_live < lp.k_live_requested);
        lp.lds_layout = recommended_lds_layout(lp.k_live);
        lp.lds_bytes  = dsa_lds_bytes(lp.k_live, lp.lds_layout);
        lp.k_card     = 0;
        lp.mcard_heap_active = false;
        lp.mcard_zero_delta_noop = true;
        lp.mcard_heap_disjoint_from_live = (lp.live_heap_tag != lp.mcard_heap_tag);
        lp.exact_union_verify_eligible =
            cfg.dsa_exact_union_verify &&
            (M >= kMinExactUnionM && M <= kMaxExactUnionM &&
             lp.k_live >= 1 && lp.k_live <= kMaxExactUnionK);
        return lp;
    }

    lp.legacy_noop = false;
    lp.hot_slots_indirect_active = cfg.hot_slots_indirect;

    // 1. Scoring tier selection.
    if (cfg.dsa_rqbalsa_4m) {
        lp.tier = rqbalsa18_compact_active
            ? LongCtx4MTier::RqBalsa18Compact_4M
            : LongCtx4MTier::RqBalsa28_4M;
    } else if (cfg.dsa_wbalsa) {
        lp.tier = LongCtx4MTier::WBalsa38;
    } else {
        lp.tier = LongCtx4MTier::StreamIndexInt4;
    }

    // 2. Block-5 Homothetic-k + Layer-Allocated k (exact 8-layer conservation).
    const DsaKAllocationPlan kplan = plan_dsa_k(
        seq_len,
        is_query_or_decode,
        layer_demand_scores,
        cfg.dsa_homothetic_k,
        cfg.dsa_layer_alloc_k && !is_mtp_layer);

    if (!is_mtp_layer && cfg.dsa_layer_alloc_k &&
        dsa_layer_ordinal >= 0 && dsa_layer_ordinal < kTrunkDsaLayers) {
        lp.k_live_requested = kplan.k_per_layer[static_cast<size_t>(dsa_layer_ordinal)];
    } else {
        lp.k_live_requested = kplan.k_base;
    }
    lp.k_live = std::min(lp.k_live_requested, eff_buf_cap);
    lp.k_live_capped_by_buffer = (lp.k_live < lp.k_live_requested);
    lp.lds_layout = recommended_lds_layout(lp.k_live);
    lp.lds_bytes  = dsa_lds_bytes(lp.k_live, lp.lds_layout);

    // 3. Isolated .mcard K_card heap (Defect-D6: strictly disjoint from K_live!).
    if (cfg.mcard_isolated_heap && active_mcard_count > 0 && k_card_per_card > 0) {
        const int eff_cards = std::min(active_mcard_count, kMaxActiveMcards);
        lp.active_mcards_mounted = eff_cards;
        size_t raw_k_card = 0ULL;
        if (lc4m_mul_overflow(static_cast<size_t>(eff_cards),
                              static_cast<size_t>(k_card_per_card), &raw_k_card)) {
            raw_k_card = static_cast<size_t>(kMaxMcardQuota);
        }
        lp.k_card = deltaseam::clamp_k_card_quota(
            static_cast<int>(std::min<size_t>(raw_k_card, static_cast<size_t>(kMaxMcardQuota))),
            kMaxMcardQuota);
        lp.mcard_heap_active = (lp.k_card > 0);
        lp.mcard_zero_delta_noop = !lp.mcard_heap_active;
    } else {
        lp.active_mcards_mounted = 0;
        lp.k_card = 0;
        lp.mcard_heap_active = false;
        lp.mcard_zero_delta_noop = true;
    }
    {
        size_t combined_slots = 0ULL;
        const bool extents_ok = (lp.k_live >= 0) && (lp.k_live <= eff_buf_cap) &&
            (!lp.mcard_heap_active ||
             (lp.k_card > 0 && lp.k_card <= kMaxMcardQuota &&
              !lc4m_add_overflow(static_cast<size_t>(lp.k_live),
                                 static_cast<size_t>(lp.k_card), &combined_slots)));
        lp.mcard_heap_disjoint_from_live = (lp.live_heap_tag != lp.mcard_heap_tag) && extents_ok;
    }

    // 4. Exact Union Verify (3A) & Trunk-Seeded MTP (3B).
    lp.exact_union_verify_eligible =
        cfg.dsa_exact_union_verify &&
        (M >= kMinExactUnionM && M <= kMaxExactUnionM &&
         lp.k_live >= 1 && lp.k_live <= kMaxExactUnionK);
    lp.mtp_trunk_seeded_eligible =
        is_mtp_layer && cfg.mtp_trunk_seeded_union && (M >= 1 && M <= kMaxExactUnionM);

    // 5. RELAY multi-hop escalation budget (<= 2 escalation hops, cycle-free mask).
    if (relay_guard != nullptr) {
        lp.relay_hops_remaining = relay_guard->hops_remaining();
    } else {
        lp.relay_hops_remaining = cfg.dsa_relay ? kMaxRelayEscalationHops : 0u;
    }
    if (cfg.dsa_relay && relay_escalation_requested && !is_mtp_layer) {
        if (relay_guard != nullptr) {
            const uint64_t bit = uint64_t(1) << (candidate_span_bucket & 63u);
            if ((relay_guard->visited_span_mask & bit) != 0ULL) {
                lp.relay_cycle_blocked = true;
                lp.relay_allowed = false;
            } else {
                lp.relay_allowed = (relay_guard->hops_remaining() > 0u);
            }
        } else {
            lp.relay_allowed = true;
        }
    }
    return lp;
}

// Strict Defect-D6 verifier delegating directly to deltaseam::verify_disjoint_heaps.
inline bool verify_k_live_k_card_disjoint(
    const std::vector<int32_t>& live_indices,
    const std::vector<int32_t>& card_indices,
    int k_live_max = kMaxExactUnionK,
    int k_card_max = kMaxMcardQuota) noexcept
{
    return deltaseam::verify_disjoint_heaps(live_indices, card_indices, k_live_max, k_card_max);
}

// ----------------------------------------------------------------------------
// Stateful Orchestration Facade (Tiny Surface for Wave 3B Engine Wiring!)
// ----------------------------------------------------------------------------

class LongCtx4MController {
public:
    explicit LongCtx4MController(LongCtx4MConfig cfg = load_longctx_4m_config_from_env()) noexcept
        : cfg_(cfg) {
        cfg_.refresh_noop_flag();
        layer_demand_ema_ = kDefaultCoreV6LayerProfile;
    }

    const LongCtx4MConfig& config() const noexcept { return cfg_; }
    bool is_legacy_256k_noop() const noexcept { return cfg_.is_legacy_256k_noop(); }
    const LongCtx4MBudgetPlan& active_budget() const noexcept { return budget_; }
    const RelayEscalationGuard& relay_guard() const noexcept { return relay_guard_; }
    const std::array<float, kRelayNumTrunkDsaLayers>& layer_demand_ema() const noexcept {
        return layer_demand_ema_;
    }

    LongCtx4MBudgetPlan plan_and_commit_budget(const LongCtx4MBudgetRequest& req) noexcept {
        LongCtx4MBudgetPlan plan = compute_longctx_4m_budget(req, cfg_);
        if (plan.ok) {
            budget_ = plan;
        }
        return plan;
    }

    void reset_turn_state() noexcept {
        relay_guard_.reset(kMaxRelayEscalationHops);
        relay_session_.reset();
    }

    void update_layer_demand(
        const std::array<float, kRelayNumTrunkDsaLayers>& obs,
        float alpha = 0.25f) noexcept {
        update_layer_score_ema(layer_demand_ema_, obs, alpha);
    }

    LongCtx4MLayerPlan plan_layer(
        size_t seq_len,
        int    M,
        int    dsa_layer_ordinal,
        int    active_mcard_count,
        bool   is_mtp_layer = false,
        int    k_live_buf_cap = kMaxExactUnionK,
        int    k_card_per_card = kDefaultMcardQuotaPerCard,
        bool   is_query_or_decode = true,
        bool   relay_escalation_requested = false,
        uint32_t candidate_span_bucket = 0u) const noexcept
    {
        const bool compact18 = (budget_.ok && budget_.selected_tier == LongCtx4MTier::RqBalsa18Compact_4M);
        return plan_layer_step(
            seq_len, M, dsa_layer_ordinal, active_mcard_count, is_mtp_layer,
            cfg_, k_live_buf_cap, k_card_per_card, is_query_or_decode,
            &layer_demand_ema_, relay_escalation_requested, &relay_guard_,
            candidate_span_bucket, compact18);
    }

    // Calls relay_guard_.try_record_hop(...) strictly BEFORE invoking hop_fn so
    // blocked/duplicate/overlapping RELAY hops NEVER execute the callback.
    template <typename HopFn>
    RelayStepResult run_guarded_relay_hop(
        uint32_t           candidate_span_bucket,
        RelayInterval      candidate_interval,
        const RelayConfig& relay_cfg,
        HopFn&&            hop_fn)
    {
        RelayStepResult out{};
        if (!cfg_.dsa_relay || !relay_cfg.enabled) {
            out.stop_reason = RelayStopReason::DisabledByFlag;
            return out;
        }
        if (relay_guard_.hops_remaining() == 0u) {
            out.stop_reason = RelayStopReason::MaxHopsReached;
            return out;
        }
        if (!relay_guard_.try_record_hop(candidate_span_bucket, candidate_interval)) {
            out.stop_reason = RelayStopReason::InvalidRange;
            return out;
        }
        return std::forward<HopFn>(hop_fn)();
    }

    // Executes one guarded RELAY escalation hop (<= 2 escalation hops, cycle-free).
    // Evaluates against a transactional session copy and commits relay_session_
    // only after relay_guard_.try_record_hop(...) accepts the selected span.
    RelayStepResult run_guarded_relay_hop(
        const std::vector<RelayAttnEntry>& entries,
        uint32_t           doc_start,
        uint32_t           doc_end,
        size_t             active_ctx_len,
        const RelayConfig& relay_cfg)
    {
        RelayStepResult out{};
        if (!cfg_.dsa_relay || !relay_cfg.enabled) {
            out.stop_reason = RelayStopReason::DisabledByFlag;
            return out;
        }
        if (relay_guard_.hops_remaining() == 0u) {
            out.stop_reason = RelayStopReason::MaxHopsReached;
            return out;
        }
        RelayConfig clamped = relay_cfg;
        clamped.max_hops = std::min<uint32_t>(clamped.max_hops, kMaxRelayEscalationHops);
        RelaySessionState preview_session = relay_session_;
        RelayStepResult candidate = run_relay_hop(
            entries, doc_start, doc_end, active_ctx_len, clamped, preview_session,
            cfg_.dsa_homothetic_k, cfg_.dsa_layer_alloc_k, &layer_demand_ema_);
        if (candidate.executed && !candidate.selected_spans.empty()) {
            const auto& top = candidate.selected_spans[0];
            const uint32_t bucket = (top.start / std::max<uint32_t>(1u, clamped.stride)) & 63u;
            if (!relay_guard_.try_record_hop(bucket, RelayInterval{top.start, top.end})) {
                out.stop_reason = RelayStopReason::InvalidRange;
                return out;
            }
            relay_session_ = std::move(preview_session);
        }
        return candidate;
    }

    // Facade wrapper for .mcard mount planning (strictly <= 3 cards, K_card <= 512).
    deltaseam::McardMountPlan plan_mcards(const std::vector<deltaseam::McardMeta>& cards) const {
        if (!cfg_.mcard_isolated_heap) {
            deltaseam::McardMountPlan empty;
            empty.valid = true;
            return empty;
        }
        return deltaseam::build_mcard_mount_plan(cards, kMaxActiveMcards, kMaxMcardQuota);
    }

    // Facade wrapper for NMDSEAM1 NVMe block validation (returns BadMagic/etc. fail-closed).
    deltaseam::BlockError validate_deltaseam_block(
        const uint8_t*                   bytes,
        size_t                           len,
        uint64_t                         expected_model_fp,
        uint64_t                         expected_anchor16_hash,
        deltaseam::DeltaSeamBlockHeader& out_hdr,
        bool                             strict_core_v6_geometry = true) const noexcept
    {
        return deltaseam::deserialize_and_validate_block_container(
            bytes, len, expected_model_fp, expected_anchor16_hash,
            out_hdr, strict_core_v6_geometry, /*check_identities=*/true);
    }

private:
    LongCtx4MConfig                            cfg_{};
    LongCtx4MBudgetPlan                        budget_{};
    RelayEscalationGuard                       relay_guard_{};
    RelaySessionState                          relay_session_{};
    std::array<float, kRelayNumTrunkDsaLayers> layer_demand_ema_{};
};

#endif // !__CUDA_ARCH__ && !__HIP_DEVICE_COMPILE__

// ----------------------------------------------------------------------------
// HIP-Graph-Safe Device Dispatch Surface (Defined in .cu)
// ----------------------------------------------------------------------------

struct LongCtx4MDispatchArgs {
    LongCtx4MTier tier                    = LongCtx4MTier::Legacy256KNoop;
    bool          mcard_heap_active       = false;
    bool          zero_filter_state       = true;

    // Shared query/context inputs
    const float*  q_heads                 = nullptr; // [M * 4 * 128]
    const float*  q_pref_norms            = nullptr; // optional [M * 4] (for Page-BALSA)
    const float*  q_tail_or_res_norms     = nullptr; // [M * 4] (tail64 for WB38, res96 for RQ28)
    const float*  w_heads                 = nullptr; // [M * 4]
    int           M                       = 1;       // 1 for WB38, 1..11 for RQ28
    int           past_len                = 0;       // WB38 past_len or RQ28 seq_len
    int           topk                    = kDefaultLiveTopK;
    int           max_survivors           = 65536;
    int           out_cap                 = 0;
    int           out_stride              = 0;
    const int32_t* d_seq_or_past_len      = nullptr;
    const int32_t* d_early_stop           = nullptr;

    // Optional Page-BALSA-68 bucket filter (shared ABI across WB38 & RQ28)
    const void*   page_buckets_68         = nullptr; // PageBalsaBucket68*
    int           total_buckets           = 0;
    uint32_t*     bucket_active_mask      = nullptr;
    const uint16_t* token_bucket_ids      = nullptr;
    int32_t*      out_active_bucket_count = nullptr;
    int32_t       buckets_per_chunk       = 1024;
    int32_t       bucket_chunk_size       = 65536;

    // Block-4B W-BALSA-38 buffers (opaque to keep pure C++20 header GPU-dep-free!)
    const void*   wb_rows_38              = nullptr; // wbalsa_gpu::WBalsa38Row*
    const void*   wb_tail_rows_36         = nullptr; // wbalsa_gpu::WBalsaTail36Row*
    const int32_t* wb_seed_indices        = nullptr;
    int           wb_num_seeds            = 0;
    void*         wb_d_thresh             = nullptr; // wbalsa_gpu::WbalsaGvrThreshold*
    float*        wb_survivor_upper       = nullptr;
    void*         wb_d_state              = nullptr; // wbalsa_gpu::WbalsaFilterState*
    float         wb_tensor_norm_scale    = 1.0f;
    uint64_t      wb_rwht_seed_p          = 0x9E3779B97F4A7C15ULL;
    uint64_t      wb_rwht_seed_t          = 0xBF58476D1CE4E5B9ULL;

    // Block-6A RQ-BALSA-28 buffers
    const void*   m4_rq_rows_28           = nullptr; // m4_native::RqBalsa28Row*
    const void*   m4_tail_rows_64         = nullptr; // m4_native::RQTail64Row*
    const void*   m4_d_thresh             = nullptr; // m4_native::M4GvrThreshold*
    uint32_t*     m4_out_union_bitset     = nullptr; // [(seq_len + 31) / 32]
    void*         m4_d_state              = nullptr; // m4_native::M4UnionFilterState*
    float         m4_alpha_m              = 0.0f;

    // Shared live output buffers (strictly disjoint from mcard_heap_ptr!)
    int32_t*      live_survivor_idx       = nullptr;
    uint32_t*     out_keys                = nullptr;
    int32_t*      out_idx                 = nullptr;
    float*        out_scores              = nullptr;
    int32_t*      out_count               = nullptr;
    int32_t*      out_truncated           = nullptr;

    // Defect-D6 guard pointer & byte extent (checked against live_survivor_idx,
    // out_idx, and out_keys; must be non-null when mcard_heap_active == true).
    const void*   mcard_heap_ptr          = nullptr;
    size_t        mcard_heap_bytes        = 0ULL;

    LC4M_STREAM   stream                  = nullptr;
};

// Overflow-safe byte-range overlap check using uintptr_t arithmetic.
// Fails closed (returns true) if either [ptr, ptr+bytes) overflows uintptr_t.
inline bool lc4m_ranges_overlap(
    const void* ptr_a, size_t bytes_a,
    const void* ptr_b, size_t bytes_b) noexcept
{
    if (ptr_a == nullptr || ptr_b == nullptr || bytes_a == 0ULL || bytes_b == 0ULL) {
        return false;
    }
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(ptr_a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(ptr_b);
    if (bytes_a > std::numeric_limits<uintptr_t>::max() - a0 ||
        bytes_b > std::numeric_limits<uintptr_t>::max() - b0) {
        return true;
    }
    const uintptr_t a1 = a0 + static_cast<uintptr_t>(bytes_a);
    const uintptr_t b1 = b0 + static_cast<uintptr_t>(bytes_b);
    return (a0 < b1) && (b0 < a1);
}

// Strict Defect-D6 guard: rejects null mcard_heap_ptr when mcard_heap_active
// and verifies non-overlapping byte ranges against live_survivor_idx, out_idx,
// and out_keys with overflow-checked arithmetic.
inline LongCtx4MDispatchStatus validate_dispatch_d6_disjoint(
    const LongCtx4MDispatchArgs& args) noexcept
{
    if (!args.mcard_heap_active) {
        return LongCtx4MDispatchStatus::Ok;
    }
    if (args.mcard_heap_ptr == nullptr) {
        return LongCtx4MDispatchStatus::NullPointer;
    }
    const size_t mcard_bytes = (args.mcard_heap_bytes > 0ULL)
        ? args.mcard_heap_bytes
        : (sizeof(uint32_t) + sizeof(int32_t));
    size_t live_bytes = sizeof(int32_t);
    if (args.max_survivors > 0) {
        if (lc4m_mul_overflow(static_cast<size_t>(args.max_survivors), sizeof(int32_t), &live_bytes)) {
            return LongCtx4MDispatchStatus::InvalidArgs;
        }
    }
    size_t out_elems = 1ULL;
    if (args.tier == LongCtx4MTier::RqBalsa28_4M && args.M > 0 && args.out_stride > 0) {
        if (lc4m_mul_overflow(static_cast<size_t>(args.M), static_cast<size_t>(args.out_stride), &out_elems)) {
            return LongCtx4MDispatchStatus::InvalidArgs;
        }
    } else if (args.out_cap > 0) {
        out_elems = static_cast<size_t>(args.out_cap);
    }
    size_t out_keys_bytes = sizeof(uint32_t);
    size_t out_idx_bytes  = sizeof(int32_t);
    if (lc4m_mul_overflow(out_elems, sizeof(uint32_t), &out_keys_bytes) ||
        lc4m_mul_overflow(out_elems, sizeof(int32_t), &out_idx_bytes)) {
        return LongCtx4MDispatchStatus::InvalidArgs;
    }
    if (lc4m_ranges_overlap(args.mcard_heap_ptr, mcard_bytes, args.live_survivor_idx, live_bytes) ||
        lc4m_ranges_overlap(args.mcard_heap_ptr, mcard_bytes, args.out_idx, out_idx_bytes) ||
        lc4m_ranges_overlap(args.mcard_heap_ptr, mcard_bytes, args.out_keys, out_keys_bytes)) {
        return LongCtx4MDispatchStatus::AliasedMcardHeap;
    }
    return LongCtx4MDispatchStatus::Ok;
}

inline LongCtx4MDispatchStatus validate_rq28_dispatch_ptrs(
    const LongCtx4MDispatchArgs& args) noexcept
{
    if (!args.q_heads || !args.q_tail_or_res_norms || !args.w_heads ||
        !args.m4_rq_rows_28 || !args.m4_tail_rows_64 ||
        !args.m4_out_union_bitset || !args.live_survivor_idx || !args.m4_d_state ||
        !args.out_keys || !args.out_idx) {
        return LongCtx4MDispatchStatus::NullPointer;
    }
    return LongCtx4MDispatchStatus::Ok;
}

struct LongCtx4MDispatchResult {
    LongCtx4MDispatchStatus status          = LongCtx4MDispatchStatus::Ok;
    LongCtx4MTier           dispatched_tier = LongCtx4MTier::Legacy256KNoop;
    int                     launches_issued = 0;
    bool                    used_fallback   = false;
    LC4M_ERROR              backend_error   = static_cast<LC4M_ERROR>(0);
};

struct LongCtx4MHotSlotBindArgs {
    bool            hot_slots_indirect_enabled = false;
    const void*     d_table                    = nullptr; // m4_native::DeviceHotSlotTable*
    const int32_t*  d_active_slot_idx          = nullptr;
    const uint64_t* d_expected_gen             = nullptr;
    void*           d_out_active               = nullptr; // m4_native::DeviceActiveSlotPointers*
    int32_t*        d_out_seq_len              = nullptr;
    const int32_t*  d_early_stop               = nullptr;
    LC4M_STREAM     stream                     = nullptr;
};

// Implemented in nefon/csrc/nemochonk/nemochonk_longctx_4m_controller.cu.
LongCtx4MDispatchResult dispatch_longctx_4m_select(const LongCtx4MDispatchArgs& args) noexcept;
LongCtx4MDispatchResult dispatch_longctx_4m_hot_slot_bind(const LongCtx4MHotSlotBindArgs& args) noexcept;

} // namespace longctx4m
} // namespace nemochonk
} // namespace hf
