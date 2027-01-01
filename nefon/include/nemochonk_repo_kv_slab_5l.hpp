#pragma once
// ============================================================================
// Wave-116 Track B - 5L Late-Mount Repo-KV Slab (L30..L64, qo = 3..7)
// Pure C++20 host control-plane / IPC bridge / HBM2 budget & reconciliation.
//
// Contract [C]: /home/hornung/AI/scratch/w106_prefill/repo_kv_slab_v1/
//   engine_contract_repo_kv_slab_v1.json  (schema "engine_contract_repo_kv_slab_v1",
//   SHA-256 dcf390ede91fc0808bd5ed717dc332db885aa429e3718589c10665d954579e7c).
// Wire ABI [C]: nefon/pro7_sidecar/pro7_ipc_protocol.hpp @ c647693
//   (kShmAbiVer == 1, Pro7Opcode 0..18 contiguous, Op 17 LiveMemKeyScan,
//   Op 18 LiveMemSidebandLse, 512 B Pro7BcbdTombstoneOverlay).
//
// Zero ABI break: this header ADDS no opcode, flag bit, struct field or wire byte.
// It only builds/consumes the existing Op 18 request layout
//   [64 B Pro7LiveMemAttnReqHdr][16 x 16 B Pro7LiveMemCardSpan][optional 512 B
//   Pro7BcbdTombstoneOverlay][q_attn_fp16[M,16,256]]
// with the already-defined kLiveMemFlagRepoKvSlab5L (1u << 2) bit.
//
// Device kernel (nefon/pro7_sidecar/pro7_dsa_kernels_gfx906.cu, W115b-A) is NOT
// touched: pro7_op_livemem_attn already serves kLiveMemFlagRepoKvSlab5L requests
// from the per-layer K4V2 bank (zero-copy) and filters Age-0 tombstones.
//
// Opt-in: NEFON_PRO7_REPO_KV_SLAB_5L (default OFF = bit-identical to c647693).
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "../pro7_sidecar/pro7_ipc_protocol.hpp"
#include "pro7_brain_ext_protocol.hpp"

namespace hf::nemochonk::repo_kv_slab_5l {

namespace ps = hf::pro7_sidecar;
namespace br = hf::pro7_brain;

// ---------------------------------------------------------------------------
// 1. Contract constants (engine_contract_repo_kv_slab_v1.json)
// ---------------------------------------------------------------------------

inline constexpr std::string_view kContractSchemaVersion = "engine_contract_repo_kv_slab_v1";
inline constexpr std::string_view kContractSha256 =
    "dcf390ede91fc0808bd5ed717dc332db885aa429e3718589c10665d954579e7c";

inline constexpr std::string_view kMode = "5L_late_warmup";
inline constexpr std::string_view kLayers = "5L";
inline constexpr std::array<uint32_t, 5> kActiveMegatronLayers = {30u, 39u, 48u, 57u, 64u};
inline constexpr std::array<uint32_t, 5> kActiveDsaQoLayers    = {3u, 4u, 5u, 6u, 7u};
inline constexpr uint32_t kLayerMask5L  = (1u << 3) | (1u << 4) | (1u << 5) | (1u << 6) | (1u << 7); // 0xF8
inline constexpr uint32_t kEarlyDsaLayersSkippedCount = 3u;   // {5, 12, 21}
inline constexpr double   kLateDsaWideresEnergyPct    = 99.62;
inline constexpr double   kEarlyDsaWideresEnergyPct   = 0.38;
inline constexpr uint32_t kWarmupRepoMapTokens        = 1024u;
inline constexpr uint32_t kQuadAlignTokens            = 1024u;
inline constexpr bool     kChunkIndependentEnforced   = true;
inline constexpr bool     kBosStripEnforced           = true;
inline constexpr bool     kAge0TombstoneSafe          = true;
inline constexpr uint32_t kMinTombstoneAgeTokens      = 0u;   // Age-0 safe by contract (no W100 BD2 guard here)
inline constexpr double   kHbm2SavingsVs8lPct         = 37.5; // 1 - 5/8

// Exact bytes/token: 1,605.65 B = 32,113/20 (raw 1,560 + 45.65 index/box overhead);
//                     2,569.04 B = 256,904/100 (raw 2,496). Same 1.029262 ratio for 5L/8L.
inline constexpr uint64_t kBytesPerTok5lNum   = 32113ull;   // / 20
inline constexpr uint64_t kBytesPerTok5lDen   = 20ull;
inline constexpr uint64_t kBytesPerTok8lX100  = 256904ull;  // / 100
inline constexpr uint64_t kRawBytesPerTok5l   = 1560ull;
inline constexpr uint64_t kRawBytesPerTok8l   = 2496ull;
inline constexpr uint64_t kBox64OverflowBitmap2mBytes = 3906ull;

inline constexpr uint64_t kTokens500k = 500000ull;
inline constexpr uint64_t kTokens2m   = 2000000ull;
inline constexpr uint64_t kBytesAt500k = 802825000ull;    // 0.74766 GiB  ("0.748 GiB @ 500K")
inline constexpr uint64_t kBytesAt2m   = 3211300000ull;   // 2.99076 GiB  ("2.991 GiB @ 2M")

// BC/BD Age-0 tombstone overlay geometry (cross-checked against pro7_ipc_protocol.hpp).
inline constexpr uint32_t kBcbdPodBytes                = 512u;
inline constexpr uint32_t kBcbdMaxSpans                = 64u;
inline constexpr uint32_t kBcbdCompactSpanThreshold    = 48u;
inline constexpr double   kBcbdCompactDeadRatio        = 0.30;
static_assert(kBcbdPodBytes == sizeof(ps::Pro7BcbdTombstoneOverlay));
static_assert(kBcbdMaxSpans == ps::kBcbdMaxSpans && kBcbdCompactSpanThreshold == ps::kBcbdCompactSpanThreshold);
// ps::kBcbdCompactDeadRatio is a float (0.30f); the host trigger uses the exact contract double.
static_assert(static_cast<float>(kBcbdCompactDeadRatio) == ps::kBcbdCompactDeadRatio);
static_assert(sizeof(ps::Pro7BcbdSpan) == 8u && alignof(ps::Pro7BcbdTombstoneOverlay) == 64u);

// HBM2 budget inputs (contract repo_kv_slab.b4_zerocopy_2m_5l / _8l / kill3).
inline constexpr uint64_t kArenaBytes  = ps::kArenaBytes;       // 15,872 MiB = 15.500 GiB = 16,642,998,272 B
inline constexpr uint64_t kFixedBytes  = br::kPro7FixedBytes;   // 712,297,677 B (workspace + hybtree)
static_assert(kArenaBytes == br::kPro7ArenaBytes && kFixedBytes == br::kPro7FixedBytes);
static_assert(kFixedBytes == ps::kWorkspaceBytes + ps::kHybTreeBytes);
inline constexpr uint64_t kContractE1BrainBytes    = 4203699241ull; // contract e1_brain_bytes
inline constexpr uint64_t kBrainProtoE1CoprocBytes = br::kElasticE1CoprocBytes; // 4,203,530,010 B (brain_v1)
static_assert(kBrainProtoE1CoprocBytes == 4203530010ull);
// Inter-contract delta: repo_kv_slab_v1 E1 "brain" bytes are +169,231 B vs the brain_v1 E1
// coproc set. Origin of the delta is not present in either contract; the budget gate uses the
// LARGER (conservative) value so a wrong assumption can only under-promise headroom.
inline constexpr uint64_t kE1BrainInterContractDelta = kContractE1BrainBytes - kBrainProtoE1CoprocBytes; // 169,231
static_assert(kContractE1BrainBytes > kBrainProtoE1CoprocBytes);
inline constexpr uint64_t kBudgetE1BrainBytes = kContractE1BrainBytes;
inline constexpr uint32_t kBatchB4               = 4u;
inline constexpr uint32_t kPrivateTailTokensPerSlot = 16384u; // 65,536 x 1,605.65 = 105,227,878.4 B @ B=4
inline constexpr uint64_t kOverlayBytesPerSlot    = kBcbdPodBytes;
inline constexpr uint64_t kMaxRepoTokens          = br::kElasticMaxKvTokens; // 6,201,031 (hard physical bound)
inline constexpr uint32_t kDefaultCardTokens      = 256u;  // 16 cards x 256 = 4,096 = kMaxTopK
static_assert(kBatchB4 == ps::kMaxPro7Slots);
static_assert(kDefaultCardTokens * ps::kLiveMemMaxTopKCards == ps::kMaxTopK);

// Roofline (contract, NOT a measurement): edit_speedup_x = full_reprefill_s / edit_total_s.
inline constexpr double kRooflineEditTokens   = 1500.0;
inline constexpr double kRooflineEditTotalS   = 0.37540446370967745;
inline constexpr double kReprefill500kS       = 125.0;
inline constexpr double kReprefill2mS         = 500.0;
inline constexpr double kEditSpeedup500kX     = kReprefill500kS / kRooflineEditTotalS; // 332.97x
inline constexpr double kEditSpeedup2mX       = kReprefill2mS / kRooflineEditTotalS;   // 1,331.90x
static_assert(kLateDsaWideresEnergyPct + kEarlyDsaWideresEnergyPct == 100.0);

// ---------------------------------------------------------------------------
// 2. Exact byte / token arithmetic (64-bit safe for tokens <= 2^37, no FP drift)
// ---------------------------------------------------------------------------

inline constexpr uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    return ((v + a - 1u) / a) * a;
}

// ceil(tokens * 32,113 / 20): 500K -> 802,825,000 ; 2M -> 3,211,300,000 (exact).
inline constexpr uint64_t bytes_5l_exact(uint64_t tokens) noexcept {
    const uint64_t prod = tokens * kBytesPerTok5lNum;
    const uint64_t q = prod / kBytesPerTok5lDen;
    return q + ((prod % kBytesPerTok5lDen) != 0u ? 1u : 0u);
}

// ceil(tokens * 256,904 / 100): 2M -> 5,138,080,000 (exact).
inline constexpr uint64_t bytes_8l_exact(uint64_t tokens) noexcept {
    const uint64_t prod = tokens * kBytesPerTok8lX100;
    const uint64_t q = prod / 100u;
    return q + ((prod % 100u) != 0u ? 1u : 0u);
}

inline constexpr uint64_t bytes_exact(uint64_t tokens, bool five_layer) noexcept {
    return five_layer ? bytes_5l_exact(tokens) : bytes_8l_exact(tokens);
}

// Physical allocator view: 64 B cache-line aligned (layout rule of pro7_ipc_protocol.hpp).
inline constexpr uint64_t bytes_5l_cacheline(uint64_t tokens) noexcept {
    return align_up_u64(bytes_5l_exact(tokens), 64u);
}

// Late-mount token extents are quad-aligned (1,024 tokens = 16 Box64 blocks = 4 CoW blocks).
inline constexpr uint64_t align_quad_tokens(uint64_t tokens) noexcept {
    return align_up_u64(tokens, kQuadAlignTokens);
}

inline constexpr double gib(uint64_t bytes) noexcept {
    return static_cast<double>(bytes) / 1073741824.0;
}
inline constexpr double gibd(double bytes) noexcept { return bytes / 1073741824.0; }

static_assert(bytes_5l_exact(kTokens500k) == kBytesAt500k);
static_assert(bytes_5l_exact(kTokens2m) == kBytesAt2m);
static_assert(bytes_8l_exact(kTokens2m) == 5138080000ull);
static_assert(bytes_8l_exact(kTokens500k) == 1284520000ull);
static_assert(bytes_8l_exact(kTokens500k) * 5u == bytes_5l_exact(kTokens500k) * 8u, "8L/5L == 8/5 exact @500K");
static_assert(bytes_8l_exact(kTokens2m) * 5u == bytes_5l_exact(kTokens2m) * 8u, "8L/5L == 8/5 exact @2M");

// ---------------------------------------------------------------------------
// 3. kLiveMemHbm2Bytes reconciliation (the 0.707 GiB vs 0.748 GiB @ 500K mismatch)
// ---------------------------------------------------------------------------
//
// [C] br::kLiveMemHbm2Bytes = 759,316,480 B = 0.70730 GiB is the FIXED P7-LiveMem-Full
//     MODULE footprint of engine_contract_pro7_brain_v1.json (Mini 190,914,560 B +
//     VaultExt 568,401,920 B). It does not scale with repository tokens and it is NOT the
//     5L Repo-KV Slab. The slab scales at 1,605.65 B/token:
//       500K -> 802,825,000 B = 0.74766 GiB (the plan's "0.748 GiB @ 500K")
//       2M   -> 3,211,300,000 B = 2.99076 GiB ("2.991 GiB @ 2M")
//     Delta @500K slab - module = +43,508,520 B (+41.49 MiB).
// The module constant is deliberately left unchanged: it is load-bearing for the
// kElasticE0/E1 static_asserts and both contracts agree on it. The slab gets its own
// constants (kBytesAt500k / kBytesAt2m) so neither number masquerades as the other.
struct LivememHbm2Reconciliation {
    uint64_t livemem_module_bytes;   // 759,316,480 (fixed module, brain_v1)
    uint64_t slab_500k_bytes;        // 802,825,000 (token-scaled slab, repo_kv_slab_v1)
    uint64_t slab_2m_bytes;          // 3,211,300,000
    uint64_t delta_500k_minus_module; // 43,508,520
    double   livemem_module_gib;     // 0.70730
    double   slab_500k_gib;          // 0.74766
    double   slab_2m_gib;            // 2.99076
    bool     module_is_slab;         // false: distinct budgets
};

inline constexpr LivememHbm2Reconciliation reconcile_livemem_hbm2() noexcept {
    LivememHbm2Reconciliation r{};
    r.livemem_module_bytes = br::kLiveMemHbm2Bytes;
    r.slab_500k_bytes = bytes_5l_exact(kTokens500k);
    r.slab_2m_bytes = bytes_5l_exact(kTokens2m);
    r.delta_500k_minus_module = r.slab_500k_bytes - r.livemem_module_bytes;
    r.livemem_module_gib = gib(r.livemem_module_bytes);
    r.slab_500k_gib = gib(r.slab_500k_bytes);
    r.slab_2m_gib = gib(r.slab_2m_bytes);
    r.module_is_slab = (r.livemem_module_bytes == r.slab_500k_bytes);
    return r;
}
static_assert(br::kLiveMemHbm2Bytes == 759316480ull);
static_assert(br::kModLiveMemMiniBytes + br::kModLiveMemVaultExtBytes == br::kLiveMemHbm2Bytes);
static_assert(reconcile_livemem_hbm2().delta_500k_minus_module == 43508520ull);
static_assert(!reconcile_livemem_hbm2().module_is_slab);

// ---------------------------------------------------------------------------
// 4. 5L layer mask (qo = 3..7 <-> Megatron L30, L39, L48, L57, L64)
// ---------------------------------------------------------------------------

inline constexpr bool is_5l_qo(uint32_t qo) noexcept {
    return qo >= kActiveDsaQoLayers.front() && qo <= kActiveDsaQoLayers.back();
}

inline constexpr uint32_t qo_to_megatron(uint32_t qo) noexcept {
    return is_5l_qo(qo) ? kActiveMegatronLayers[qo - kActiveDsaQoLayers.front()] : 0u;
}

inline constexpr bool megatron_to_qo(uint32_t layer, uint32_t& qo_out) noexcept {
    for (size_t i = 0; i < kActiveMegatronLayers.size(); ++i) {
        if (kActiveMegatronLayers[i] == layer) { qo_out = kActiveDsaQoLayers[i]; return true; }
    }
    return false;
}

inline constexpr bool is_5l_megatron(uint32_t layer) noexcept {
    uint32_t q = 0u;
    return megatron_to_qo(layer, q);
}

inline constexpr bool is_early_dsa_layer(uint32_t layer) noexcept {
    return layer == 5u || layer == 12u || layer == 21u;
}

// Non-empty subset of 0xF8 only (the 5 late layers). Any early-layer bit is a hard reject.
inline constexpr bool is_5l_layer_mask(uint32_t mask) noexcept {
    return mask != 0u && (mask & ~kLayerMask5L) == 0u;
}

inline constexpr uint32_t layer_mask_popcount(uint32_t mask) noexcept {
    uint32_t c = 0u;
    for (uint32_t b = 0u; b < 8u; ++b) c += (mask >> b) & 1u;
    return c;
}
static_assert(kLayerMask5L == br::kLiveMemActiveLayerMask && kLayerMask5L == ps::kLiveMemActiveLayerMask);
static_assert(layer_mask_popcount(kLayerMask5L) == 5u);
static_assert(kActiveMegatronLayers == br::kLiveMemActiveMegatronLayers);
static_assert(kActiveDsaQoLayers == br::kLiveMemActiveDsaQoLayers);
static_assert(qo_to_megatron(3u) == 30u && qo_to_megatron(7u) == 64u && !is_5l_qo(2u) && !is_5l_qo(8u));

// ---------------------------------------------------------------------------
// 5. Mount guard (KILL-1: naive cold mount with unstripped BOS = hard reject)
// ---------------------------------------------------------------------------

enum class MountStatus : uint8_t {
    Ok = 0,
    RejectUnstrippedBosWarm,    // warm remount with bos_stripped == false
    RejectColdUnstrippedBos,    // KILL-1: cold (unwarmed) mount with bos_stripped == false
    RejectBadLayerMask,         // empty, or any bit outside 0xF8
    RejectBadTokens,            // 0 or > kMaxRepoTokens
    RejectTooEarly,             // repo map below kWarmupRepoMapTokens (late-mount gate)
    RejectBudgetOom,            // E1 + Brain + slab + overlay + private tail > 15.500 GiB
    RejectRegistryFull,         // no free shared-slab slot
    RejectStaleFingerprint,     // fingerprint 0 is reserved
};

inline constexpr std::string_view mount_status_name(MountStatus s) noexcept {
    switch (s) {
        case MountStatus::Ok:                     return "ok";
        case MountStatus::RejectUnstrippedBosWarm: return "reject_unstripped_bos_warm";
        case MountStatus::RejectColdUnstrippedBos: return "reject_cold_unstripped_bos";
        case MountStatus::RejectBadLayerMask:     return "reject_bad_layer_mask";
        case MountStatus::RejectBadTokens:        return "reject_bad_tokens";
        case MountStatus::RejectTooEarly:         return "reject_too_early";
        case MountStatus::RejectBudgetOom:        return "reject_budget_oom";
        case MountStatus::RejectRegistryFull:     return "reject_registry_full";
        case MountStatus::RejectStaleFingerprint: return "reject_stale_fingerprint";
    }
    return "unknown";
}

struct MountRequest {
    uint64_t repo_tokens      = 0u;     // tokens in the repository KV slab
    bool     bos_stripped     = false;   // MUST be true (kLiveMemFlagBosStripped invariant)
    uint32_t layer_mask       = kLayerMask5L;
    bool     warm             = false;   // false => cold mount (first mount of the repo map)
    uint64_t repo_map_tokens  = 0u;     // tokens already mapped by the warmup repo map
    uint64_t fingerprint      = 0u;     // non-zero content fingerprint of the slab
};


// Pure validation of the mount request (no state). Order matters: BOS guard first (KILL-1 is
// checked before anything else so an unstripped request can never slip through on another gate).
inline constexpr MountStatus validate_mount(const MountRequest& r) noexcept {
    if (!r.bos_stripped) return r.warm ? MountStatus::RejectUnstrippedBosWarm
                                       : MountStatus::RejectColdUnstrippedBos;
    if (!is_5l_layer_mask(r.layer_mask)) return MountStatus::RejectBadLayerMask;
    if (r.repo_tokens == 0u || r.repo_tokens > kMaxRepoTokens) return MountStatus::RejectBadTokens;
    if (r.fingerprint == 0u) return MountStatus::RejectStaleFingerprint;
    if (!r.warm && r.repo_map_tokens < kWarmupRepoMapTokens) return MountStatus::RejectTooEarly;
    return MountStatus::Ok;
}

// ---------------------------------------------------------------------------
// 6. B=4 zero-copy shared slab HBM2 budget (E1 + Brain + slab + overlay + tail <= 15.500 GiB)
// ---------------------------------------------------------------------------

struct Hbm2PlanInput {
    uint64_t repo_tokens                = kTokens2m;
    uint32_t batch                      = kBatchB4;
    bool     shared_zero_copy           = true;    // one slab for all B slots (KILL-3 otherwise)
    bool     five_layer                 = true;    // 5L slab (false = 8L comparison)
    uint64_t e1_brain_bytes             = kBudgetE1BrainBytes;
    uint64_t overlay_bytes_per_slot     = kOverlayBytesPerSlot;
    uint32_t private_tail_tokens_per_slot = kPrivateTailTokensPerSlot;
};

struct Hbm2Plan {
    // Contract-math view (double, mirrors the JSON entries incl. the .4 fractional bytes).
    double  bytes_per_tok          = 0.0;
    double  slab_bytes             = 0.0;
    double  overlay_bytes          = 0.0;
    double  private_tail_bytes     = 0.0;
    double  kv_and_overlay_bytes   = 0.0;
    double  e1_brain_bytes         = 0.0;
    double  fixed_bytes            = 0.0;
    double  total_bytes            = 0.0;
    double  slab_gib               = 0.0;
    double  kv_and_overlay_gib     = 0.0;
    double  total_gib              = 0.0;
    double  headroom_gib           = 0.0;
    bool    fits_pro7_arena        = false;
    // Integer allocator view (64 B cache-line aligned; what hipMalloc would actually reserve).
    uint64_t slab_alloc_bytes      = 0u;   // per copy
    uint64_t slab_replicated_alloc_bytes = 0u;
    uint64_t overlay_alloc_bytes   = 0u;
    uint64_t private_tail_alloc_bytes = 0u;
    uint64_t total_alloc_bytes     = 0u;
    uint64_t headroom_alloc_bytes  = 0u;
    bool    fits_alloc             = false;
    // Descriptors
    uint64_t repo_tokens           = 0u;
    uint32_t batch_size            = 0u;
    bool    shared_zero_copy       = false;
    const char* layers             = "5L";
    uint32_t slab_copies            = 1u;    // 1 (zero-copy shared) or B (unshared replication, KILL-3)
};

// Generic planner: shared => 1 slab + B overlays + B private tails; unshared => B replicas,
// no brain, no overlay, no private tail (the naive KILL-3 replication plan).
inline Hbm2Plan plan_hbm2(const Hbm2PlanInput& in) noexcept {
    Hbm2Plan p{};
    p.repo_tokens = in.repo_tokens;
    p.batch_size = in.batch;
    p.shared_zero_copy = in.shared_zero_copy;
    p.layers = in.five_layer ? "5L" : "8L";
    const double bpt = in.five_layer ? (static_cast<double>(kBytesPerTok5lNum) / static_cast<double>(kBytesPerTok5lDen))
                                     : (static_cast<double>(kBytesPerTok8lX100) / 100.0);
    p.bytes_per_tok = bpt;
    const double slab1 = static_cast<double>(in.repo_tokens) * bpt;
    p.slab_copies = in.shared_zero_copy ? 1u : in.batch;
    p.slab_bytes = slab1;                      // per copy (contract semantics, also for the KILL-3 entry)
    p.e1_brain_bytes = in.shared_zero_copy ? static_cast<double>(in.e1_brain_bytes) : 0.0;
    p.overlay_bytes  = in.shared_zero_copy ? static_cast<double>(in.overlay_bytes_per_slot) * static_cast<double>(in.batch) : 0.0;
    p.private_tail_bytes = in.shared_zero_copy
        ? static_cast<double>(in.private_tail_tokens_per_slot) * static_cast<double>(in.batch) * bpt : 0.0;
    p.fixed_bytes = static_cast<double>(kFixedBytes);
    p.kv_and_overlay_bytes = slab1 * static_cast<double>(p.slab_copies) + p.overlay_bytes + p.private_tail_bytes;
    p.total_bytes = p.fixed_bytes + p.e1_brain_bytes + p.kv_and_overlay_bytes;
    p.slab_gib = gibd(p.slab_bytes);
    p.kv_and_overlay_gib = gibd(p.kv_and_overlay_bytes);
    p.total_gib = gibd(p.total_bytes);
    p.headroom_gib = gibd(static_cast<double>(kArenaBytes)) - p.total_gib;
    p.fits_pro7_arena = p.total_bytes <= static_cast<double>(kArenaBytes);

    const uint64_t slab1_alloc = in.five_layer ? bytes_5l_cacheline(in.repo_tokens)
                                               : align_up_u64(bytes_8l_exact(in.repo_tokens), 64u);
    const uint64_t tail1_alloc = in.five_layer ? bytes_5l_cacheline(in.private_tail_tokens_per_slot)
                                               : align_up_u64(bytes_8l_exact(in.private_tail_tokens_per_slot), 64u);
    p.slab_alloc_bytes = slab1_alloc;          // per copy (64 B aligned)
    p.slab_replicated_alloc_bytes = slab1_alloc * static_cast<uint64_t>(p.slab_copies);
    p.overlay_alloc_bytes = in.shared_zero_copy ? in.overlay_bytes_per_slot * in.batch : 0u;
    p.private_tail_alloc_bytes = in.shared_zero_copy ? tail1_alloc * in.batch : 0u;
    p.total_alloc_bytes = kFixedBytes + (in.shared_zero_copy ? in.e1_brain_bytes : 0u) +
                          p.slab_replicated_alloc_bytes + p.overlay_alloc_bytes + p.private_tail_alloc_bytes;
    p.fits_alloc = p.total_alloc_bytes <= kArenaBytes;
    p.headroom_alloc_bytes = p.fits_alloc ? (kArenaBytes - p.total_alloc_bytes) : 0u;
    return p;
}

// Contract presets: the three repo_kv_slab_v1 HBM2 entries.
inline Hbm2Plan plan_hbm2_contract_5l_shared(uint64_t repo_tokens) noexcept {
    Hbm2PlanInput in{};
    in.repo_tokens = repo_tokens;
    return plan_hbm2(in);
}
inline Hbm2Plan plan_hbm2_contract_8l_shared(uint64_t repo_tokens) noexcept {
    Hbm2PlanInput in{};
    in.repo_tokens = repo_tokens;
    in.five_layer = false;
    return plan_hbm2(in);
}
inline Hbm2Plan plan_hbm2_contract_8l_unshared_kill3(uint64_t repo_tokens) noexcept {
    Hbm2PlanInput in{};
    in.repo_tokens = repo_tokens;
    in.five_layer = false;
    in.shared_zero_copy = false;
    return plan_hbm2(in);
}

// ---------------------------------------------------------------------------
// 7. BC/BD Age-0 Slab Tombstone manager over the exact 512 B Pro7BcbdTombstoneOverlay
//    (insert / merge / compact; never more than 64 spans; triggers dead_ratio >= 0.30 or
//     spans >= 48/64). Spans are kept sorted, disjoint and coalesced (adjacent spans merge).
// ---------------------------------------------------------------------------

struct TombstoneInsertResult {
    bool    ok = false;
    bool    merged_with_existing = false; // overlapped/touched an existing span
    bool    compacted = false;            // a compaction ran after this insert
    const char* compact_trigger = "";     // "dead_ratio" | "span_threshold" | "forced_full" | ""
    uint32_t spans_after = 0u;
    const char* reject = "";              // "reversed" | "out_of_range"
};

struct CompactionResult {
    bool    triggered = false;
    const char* trigger = "";             // "dead_ratio" | "span_threshold" | "forced_full" | "manual" | ""
    uint64_t dead_tokens_before = 0u;
    uint64_t tokens_before = 0u;
    uint64_t tokens_after = 0u;
    uint64_t freed_bytes = 0u;
    uint32_t spans_before = 0u;
    uint32_t spans_after = 0u;
    uint32_t rebase_epoch_after = 0u;
};

// Compaction triggers (contract: dead_ratio >= 0.30 OR spans >= 48 of the 64 hard maximum).
struct BcbdThresholds {
    uint32_t span_threshold = kBcbdCompactSpanThreshold; // 48
    double   dead_ratio     = kBcbdCompactDeadRatio;     // 0.30
};

class Age0TombstoneManager {
public:
    explicit Age0TombstoneManager(uint64_t repo_tokens, bool five_layer = true,
                                  BcbdThresholds th = BcbdThresholds{}) noexcept
        : repo_tokens_(repo_tokens), five_layer_(five_layer), th_(th) {}

    void reset(uint64_t repo_tokens) noexcept {
        ov_ = ps::Pro7BcbdTombstoneOverlay{};
        n_spans_ = 0u;
        repo_tokens_ = repo_tokens;
    }

    uint32_t    n_spans() const noexcept { return n_spans_; }
    uint64_t    repo_tokens() const noexcept { return repo_tokens_; }
    uint32_t    rebase_epoch() const noexcept { return rebase_epoch_; }
    uint64_t    compactions() const noexcept { return compactions_; }
    const ps::Pro7BcbdTombstoneOverlay& overlay() const noexcept { return ov_; }
    const ps::Pro7BcbdSpan& span(uint32_t i) const noexcept { return ov_.spans[i]; }

    uint64_t dead_tokens() const noexcept {
        uint64_t d = 0u;
        for (uint32_t i = 0u; i < n_spans_; ++i) d += static_cast<uint64_t>(ov_.spans[i].end_tok - ov_.spans[i].start_tok);
        return d;
    }

    double dead_ratio() const noexcept {
        return (repo_tokens_ == 0u) ? 0.0 : static_cast<double>(dead_tokens()) / static_cast<double>(repo_tokens_);
    }

    bool is_tombstoned(uint32_t tok) const noexcept {
        return ps::bcbd_is_tombstoned(ov_, n_spans_, tok);
    }

    // Canonical-form invariants: sorted by start, non-empty, disjoint and non-adjacent.
    bool invariants_ok() const noexcept {
        if (n_spans_ > kBcbdMaxSpans) return false;
        for (uint32_t i = 0u; i < n_spans_; ++i) {
            const auto& s = ov_.spans[i];
            if (s.start_tok >= s.end_tok) return false;
            if (static_cast<uint64_t>(s.end_tok) > repo_tokens_) return false;
            if (i > 0u && ov_.spans[i - 1u].end_tok >= s.start_tok) return false;
        }
        for (uint32_t i = n_spans_; i < kBcbdMaxSpans; ++i) {
            if (ov_.spans[i].start_tok != 0u || ov_.spans[i].end_tok != 0u) return false;
        }
        return true;
    }

    bool should_compact(const char*& trigger) const noexcept {
        if (dead_ratio() >= th_.dead_ratio) { trigger = "dead_ratio"; return true; }
        if (n_spans_ >= th_.span_threshold) { trigger = "span_threshold"; return true; }
        trigger = "";
        return false;
    }

    // Insert a dead span [start_tok, end_tok). Overlapping or touching spans are merged.
    TombstoneInsertResult insert(uint32_t start_tok, uint32_t end_tok) noexcept {
        TombstoneInsertResult r{};
        if (start_tok >= end_tok) { r.reject = "reversed"; r.spans_after = n_spans_; return r; }
        if (static_cast<uint64_t>(end_tok) > repo_tokens_) { r.reject = "out_of_range"; r.spans_after = n_spans_; return r; }

        // First span whose end >= start (touching/overlapping from the left) ...
        uint32_t first = 0u;
        while (first < n_spans_ && ov_.spans[first].end_tok < start_tok) ++first;
        // ... and last span whose start <= end (touching/overlapping from the right).
        uint32_t last = n_spans_;
        while (last > 0u && ov_.spans[last - 1u].start_tok > end_tok) --last;
        const bool touches = first < last;

        if (!touches && n_spans_ >= kBcbdMaxSpans) {
            // Hard limit reached with no merge possible: reclaim before storing (never overflow).
            const CompactionResult c = compact("forced_full");
            r.compacted = true;
            r.compact_trigger = c.trigger;
            first = 0u;
            last = 0u;
            // The slab was just rebased (token offsets changed): stale coordinates fail closed.
            if (static_cast<uint64_t>(end_tok) > repo_tokens_) {
                r.ok = false;
                r.reject = "stale_after_rebase";
                r.spans_after = n_spans_;
                return r;
            }
        }
        r.merged_with_existing = touches;
        r.ok = true;
        if (touches) {
            const uint32_t s = std::min(start_tok, ov_.spans[first].start_tok);
            const uint32_t e = std::max(end_tok, ov_.spans[last - 1u].end_tok);
            const uint32_t removed = last - first;
            for (uint32_t i = first; i + removed < n_spans_; ++i) ov_.spans[i] = ov_.spans[i + removed];
            for (uint32_t i = n_spans_ - removed; i < n_spans_; ++i) ov_.spans[i] = ps::Pro7BcbdSpan{0u, 0u};
            n_spans_ -= removed;
            insert_at(first, s, e);
        } else {
            insert_at(first, start_tok, end_tok);
        }
        r.spans_after = n_spans_;
        const char* trig = "";
        if (should_compact(trig)) {
            const CompactionResult c = compact(trig);
            r.compacted = true;
            r.compact_trigger = c.trigger;
            r.spans_after = n_spans_;
        }
        return r;
    }

    // Rebase: dead tokens are physically reclaimed (re-prefill of live tokens only), the
    // overlay is emptied and the slab shrinks. Token offsets change => rebase_epoch bumps.
    CompactionResult compact(const char* trigger) noexcept {
        CompactionResult c{};
        c.trigger = trigger;
        c.dead_tokens_before = dead_tokens();
        c.tokens_before = repo_tokens_;
        c.spans_before = n_spans_;
        if (c.dead_tokens_before == 0u) { c.tokens_after = repo_tokens_; c.spans_after = n_spans_; return c; }
        c.triggered = true;
        // exact: dead_tokens * 32113 / 20 (5L) or * 256904 / 100 (8L)
        c.freed_bytes = five_layer_ ? bytes_5l_exact(c.dead_tokens_before) : bytes_8l_exact(c.dead_tokens_before);
        c.tokens_after = repo_tokens_ - c.dead_tokens_before;
        ov_ = ps::Pro7BcbdTombstoneOverlay{};
        n_spans_ = 0u;
        repo_tokens_ = c.tokens_after;
        ++rebase_epoch_;
        ++compactions_;
        c.spans_after = n_spans_;
        c.rebase_epoch_after = rebase_epoch_;
        return c;
    }

    // Merge-only canonicalisation: rebuilds the table through the coalescing inserter. For a
    // canonical table this is a no-op that returns the same span count.
    uint32_t merge() noexcept {
        const ps::Pro7BcbdTombstoneOverlay src = ov_;
        const uint32_t n = n_spans_;
        ov_ = ps::Pro7BcbdTombstoneOverlay{};
        n_spans_ = 0u;
        for (uint32_t i = 0u; i < n; ++i) insert_raw_merge(src.spans[i].start_tok, src.spans[i].end_tok);
        return n_spans_;
    }

private:
    void insert_at(uint32_t pos, uint32_t s, uint32_t e) noexcept {
        for (uint32_t i = n_spans_; i > pos; --i) ov_.spans[i] = ov_.spans[i - 1u];
        ov_.spans[pos] = ps::Pro7BcbdSpan{s, e};
        ++n_spans_;
    }
    // Used only by merge(): inputs are already valid; coalesce touching spans.
    void insert_raw_merge(uint32_t s, uint32_t e) noexcept {
        if (n_spans_ > 0u && s <= ov_.spans[n_spans_ - 1u].end_tok) {
            ov_.spans[n_spans_ - 1u].end_tok = std::max(ov_.spans[n_spans_ - 1u].end_tok, e);
        } else if (n_spans_ < kBcbdMaxSpans) {
            ov_.spans[n_spans_++] = ps::Pro7BcbdSpan{s, e};
        }
    }

    ps::Pro7BcbdTombstoneOverlay ov_{};
    uint64_t repo_tokens_;
    bool     five_layer_;
    BcbdThresholds th_{};
    uint32_t n_spans_ = 0u;
    uint32_t rebase_epoch_ = 0u;
    uint64_t compactions_ = 0u;
};

// ---------------------------------------------------------------------------
// 8. B=4 zero-copy shared slab registry (reference counting + budget gate)
// ---------------------------------------------------------------------------

struct SlabCard {
    uint32_t tok_offset = 0u;
    uint32_t tok_len    = 0u;
};

struct SharedSlab {
    static constexpr uint32_t kMaxSlots = kBatchB4;
    uint64_t    fingerprint  = 0u;
    uint64_t    repo_tokens  = 0u;
    uint64_t    base_tok_offset = 0u;   // bank-relative offset of the shared slab (zero-copy)
    uint32_t    layer_mask   = kLayerMask5L;
    bool        bos_stripped = true;
    bool        live         = false;
    bool        warm         = false;
    uint8_t     refcount     = 0u;
    std::array<bool, kMaxSlots> slot_refs{};
    uint64_t    slab_bytes   = 0u;
    uint64_t    mount_seq    = 0u;
    Age0TombstoneManager tomb{0u};
    std::vector<SlabCard> cards;
};

struct MountResult {
    MountStatus status = MountStatus::Ok;
    int32_t     slab_id = -1;
    bool        reused_shared = false;  // zero-copy hit on an identical fingerprint
};

class SharedSlabRegistry {
public:
    static constexpr size_t kMaxSlabs = 8u;

    explicit SharedSlabRegistry(uint64_t budget_bytes = default_budget_bytes()) noexcept : budget_bytes_(budget_bytes) {
        for (auto& s : slabs_) s.tomb.reset(0u);
    }

    // Budget for slab + overlay + private tails (arena - fixed - E1 brain), default contract.
    static uint64_t default_budget_bytes() noexcept {
        return kArenaBytes - kFixedBytes - kBudgetE1BrainBytes;
    }
    void set_budget_bytes(uint64_t b) noexcept { budget_bytes_ = b; }

    size_t live_slabs() const noexcept {
        size_t n = 0u;
        for (const auto& s : slabs_) n += s.live ? 1u : 0u;
        return n;
    }
    uint64_t shared_bytes_in_use() const noexcept {
        uint64_t b = 0u;
        for (const auto& s : slabs_) b += s.live ? s.slab_bytes : 0u;
        return b;
    }
    uint64_t overlay_bytes_in_use() const noexcept {
        uint64_t b = 0u;
        for (const auto& s : slabs_) b += s.live ? kOverlayBytesPerSlot * refcount_of(s) : 0u;
        return b;
    }
    int32_t find(uint64_t fingerprint) const noexcept {
        for (size_t i = 0u; i < kMaxSlabs; ++i) {
            if (slabs_[i].live && slabs_[i].fingerprint == fingerprint) return static_cast<int32_t>(i);
        }
        return -1;
    }
    uint8_t refcount(int32_t slab_id) const noexcept {
        return valid(slab_id) ? refcount_of(slabs_[static_cast<size_t>(slab_id)]) : 0u;
    }
    bool slot_holds(int32_t slab_id, uint32_t slot) const noexcept {
        return valid(slab_id) && slot < SharedSlab::kMaxSlots && slabs_[static_cast<size_t>(slab_id)].slot_refs[slot];
    }
    const SharedSlab* slab(int32_t slab_id) const noexcept {
        return valid(slab_id) ? &slabs_[static_cast<size_t>(slab_id)] : nullptr;
    }
    SharedSlab* slab_mutable(int32_t slab_id) noexcept {
        return valid(slab_id) ? &slabs_[static_cast<size_t>(slab_id)] : nullptr;
    }
    uint64_t total_refs() const noexcept {
        uint64_t n = 0u;
        for (const auto& s : slabs_) n += s.live ? refcount_of(s) : 0u;
        return n;
    }

    // Mount (or reuse) a slab. Same fingerprint => same slab id, refcount untouched here
    // (acquire() adds slot refs). Budget: slab + overlays <= budget_bytes_ (KILL-3 gate).
    MountResult mount(const MountRequest& r, uint64_t private_tail_bytes = 0u,
                      bool reserve_zero = false) noexcept {
        MountResult m{};
        m.status = validate_mount(r);
        if (m.status != MountStatus::Ok) return m;
        const int32_t existing = find(r.fingerprint);
        if (existing >= 0) {
            const auto& s = slabs_[static_cast<size_t>(existing)];
            if (s.repo_tokens != r.repo_tokens || s.layer_mask != r.layer_mask) {
                m.status = MountStatus::RejectStaleFingerprint;
                return m;
            }
            m.slab_id = existing;
            m.reused_shared = true;
            return m;
        }
        const uint64_t need = bytes_5l_cacheline(r.repo_tokens) + kOverlayBytesPerSlot * kBatchB4 + private_tail_bytes;
        if (shared_bytes_in_use() + overlay_bytes_in_use() + need > budget_bytes_) {
            m.status = MountStatus::RejectBudgetOom;
            return m;
        }
        int32_t free_idx = -1;
        for (size_t i = reserve_zero ? 1u : 0u; i < kMaxSlabs; ++i) {
            if (!slabs_[i].live) { free_idx = static_cast<int32_t>(i); break; }
        }
        if (free_idx < 0) { m.status = MountStatus::RejectRegistryFull; return m; }
        auto& s = slabs_[static_cast<size_t>(free_idx)];
        s.fingerprint = r.fingerprint;
        s.repo_tokens = r.repo_tokens;
        s.layer_mask = r.layer_mask;
        s.bos_stripped = true;
        s.warm = r.warm;
        s.live = true;
        s.refcount = 0u;
        s.slot_refs.fill(false);
        s.slab_bytes = bytes_5l_cacheline(r.repo_tokens);
        s.mount_seq = ++mount_seq_;
        s.tomb = Age0TombstoneManager(r.repo_tokens, true);
        s.cards = build_cards(r.repo_tokens, kDefaultCardTokens);
        m.slab_id = free_idx;
        return m;
    }

    bool acquire(int32_t slab_id, uint32_t slot) noexcept {
        if (!valid(slab_id) || slot >= SharedSlab::kMaxSlots) return false;
        auto& s = slabs_[static_cast<size_t>(slab_id)];
        if (!s.live || s.slot_refs[slot]) return false;   // one ref per slot (idempotent -> false)
        s.slot_refs[slot] = true;
        s.refcount = static_cast<uint8_t>(s.refcount + 1u);
        return true;
    }

    // Returns true when the last reference was released (slab freed).
    bool release(int32_t slab_id, uint32_t slot) noexcept {
        if (!valid(slab_id) || slot >= SharedSlab::kMaxSlots) return false;
        auto& s = slabs_[static_cast<size_t>(slab_id)];
        if (!s.live || !s.slot_refs[slot]) return false;
        s.slot_refs[slot] = false;
        s.refcount = static_cast<uint8_t>(s.refcount - 1u);
        if (s.refcount == 0u) { s.live = false; s.cards.clear(); return true; }
        return false;
    }

    uint32_t release_slot_all(uint32_t slot) noexcept {
        uint32_t n = 0u;
        for (size_t i = 0u; i < kMaxSlabs; ++i) {
            if (slabs_[i].live && slot < SharedSlab::kMaxSlots && slabs_[i].slot_refs[slot]) {
                (void)release(static_cast<int32_t>(i), slot);
                ++n;
            }
        }
        return n;
    }

    // Tombstone a span on a live slab (Age-0). Rejects when no slot holds the slab.
    TombstoneInsertResult tombstone(int32_t slab_id, uint32_t start_tok, uint32_t end_tok) noexcept {
        if (!valid(slab_id) || !slabs_[static_cast<size_t>(slab_id)].live) {
            TombstoneInsertResult r{}; r.reject = "no_such_slab"; return r;
        }
        return slabs_[static_cast<size_t>(slab_id)].tomb.insert(start_tok, end_tok);
    }

    static std::vector<SlabCard> build_cards(uint64_t repo_tokens, uint32_t card_tokens) noexcept {
        std::vector<SlabCard> cards;
        if (repo_tokens == 0u || card_tokens == 0u) return cards;
        const uint64_t n = (repo_tokens + card_tokens - 1u) / card_tokens;
        cards.reserve(static_cast<size_t>(n));
        for (uint64_t c = 0u; c < n; ++c) {
            const uint64_t off = c * card_tokens;
            const uint64_t len = std::min<uint64_t>(card_tokens, repo_tokens - off);
            cards.push_back(SlabCard{static_cast<uint32_t>(off), static_cast<uint32_t>(len)});
        }
        return cards;
    }

private:
    static bool valid(int32_t id) noexcept { return id >= 0 && static_cast<size_t>(id) < kMaxSlabs; }
    static uint8_t refcount_of(const SharedSlab& s) noexcept {
        uint8_t n = 0u;
        for (bool b : s.slot_refs) n = static_cast<uint8_t>(n + (b ? 1u : 0u));
        return n;
    }
    std::array<SharedSlab, kMaxSlabs> slabs_{};
    uint64_t budget_bytes_;
    uint64_t mount_seq_ = 0u;
};

// ---------------------------------------------------------------------------
// 9. Op 18 (LiveMemSidebandLse) request bridge - zero ABI break
// ---------------------------------------------------------------------------

enum class AttnReqStatus : uint8_t {
    Ok = 0,
    ErrBadSlab,
    ErrBadCard,
    ErrBadLayerQo,
    ErrBadM,
    ErrUnstrippedBos,     // a selected card lacks kLiveMemFlagBosStripped (hard reject)
    ErrTooManyTokens,     // sum(tok_len) > kMaxTopK (4,096)
    ErrAllDead,           // every selected token is Age-0 tombstoned
    ErrBadEta,
    ErrBadBetaBias,
    ErrInternalValidation, // built header failed the unchanged wire validator (builder bug)
};

struct RepoKvSlab5lAttnRequest {
    ps::Pro7LiveMemAttnReqHdr hdr{};
    std::array<ps::Pro7LiveMemCardSpan, ps::kLiveMemMaxTopKCards> spans{};
    ps::Pro7BcbdTombstoneOverlay tomb{};
    bool     has_tomb = false;
    uint32_t n_tombstone_spans = 0u;
    uint32_t live_card_tokens = 0u;
};

struct AttnReqInput {
    int32_t     slab_id = -1;
    std::vector<uint32_t> selected_cards; // card ids into SharedSlab::cards (Op 17 top-K)
    uint32_t    layer_qo = 3u;
    uint32_t    m_rows = 1u;
    float       eta = 0.0f;
    float       beta_bias = 0.0f;
    uint32_t    kv_flags = ps::kPro7FlagEden;
    bool        card_bos_stripped = true; // per-card BOS flag (set false to test the guard)
};

// Build the exact existing Op 18 wire request for a 5L repo-KV slab selection. The result must
// pass the UNCHANGED validate_livemem_attn_req_hdr (asserted in the test) and occupies exactly
// livemattn_req_bytes(M, has_tomb) bytes.
inline std::pair<AttnReqStatus, std::optional<RepoKvSlab5lAttnRequest>> build_attn_request(
    const SharedSlabRegistry& reg, const AttnReqInput& in) noexcept
{
    using St = AttnReqStatus;
    const SharedSlab* s = reg.slab(in.slab_id);
    if (s == nullptr || !s->live) return {St::ErrBadSlab, std::nullopt};
    if (!is_5l_qo(in.layer_qo)) return {St::ErrBadLayerQo, std::nullopt};
    if (in.m_rows == 0u || in.m_rows > ps::kMaxDecodeM) return {St::ErrBadM, std::nullopt};
    if (!std::isfinite(in.eta) || in.eta < 0.0f || in.eta > 2.0f) return {St::ErrBadEta, std::nullopt};
    if (!std::isfinite(in.beta_bias)) return {St::ErrBadBetaBias, std::nullopt};

    RepoKvSlab5lAttnRequest req{};
    if (in.selected_cards.size() > ps::kLiveMemMaxTopKCards) return {St::ErrTooManyTokens, std::nullopt};
    uint64_t total = 0u;
    uint64_t live = 0u;
    const Age0TombstoneManager& tm = s->tomb;
    if (!in.card_bos_stripped) return {St::ErrUnstrippedBos, std::nullopt};   // per-card BOS guard
    for (size_t i = 0u; i < in.selected_cards.size(); ++i) {
        const uint32_t cid = in.selected_cards[i];
        if (cid >= s->cards.size()) return {St::ErrBadCard, std::nullopt};
        const SlabCard& c = s->cards[cid];
        if (static_cast<uint64_t>(c.tok_offset) + c.tok_len > s->repo_tokens) return {St::ErrBadCard, std::nullopt};
        ps::Pro7LiveMemCardSpan sp{};
        sp.tok_offset = c.tok_offset;
        sp.tok_len = c.tok_len;
        sp.flags = in.card_bos_stripped ? ps::kLiveMemFlagBosStripped : 0u;
        sp.beta_bias = 0.0f;
        req.spans[i] = sp;
        total += c.tok_len;
        for (uint32_t k = 0u; k < c.tok_len; ++k) live += tm.is_tombstoned(c.tok_offset + k) ? 0u : 1u;
    }
    if (total == 0u || total > ps::kMaxTopK) return {St::ErrTooManyTokens, std::nullopt};
    if (live == 0u) return {St::ErrAllDead, std::nullopt};
    req.live_card_tokens = static_cast<uint32_t>(live);
    req.has_tomb = tm.n_spans() > 0u;
    req.n_tombstone_spans = req.has_tomb ? tm.n_spans() : 0u;
    req.tomb = tm.overlay();
    if (!req.has_tomb) req.tomb = ps::Pro7BcbdTombstoneOverlay{};

    ps::Pro7LiveMemAttnReqHdr h{};
    h.n_tokens = in.m_rows;
    h.n_cards = static_cast<uint32_t>(in.selected_cards.size());
    h.total_card_tokens = req.live_card_tokens;
    h.layer_qo = in.layer_qo;
    h.flags = ps::kLiveMemFlagBosStripped | ps::kLiveMemFlagRepoKvSlab5L |
              (req.has_tomb ? ps::kLiveMemFlagBcbdTombstone : 0u);
    h.eta = in.eta;
    h.beta_bias = in.beta_bias;
    h.n_tombstone_spans = req.n_tombstone_spans;
    h.kv_flags = in.kv_flags;
    h.reserved0 = 0u;
    h.reserved1[0] = h.reserved1[1] = 0u;
    h.checksum = ps::splitmix64_hash_56b(&h);
    req.hdr = h;
    if (!ps::validate_livemem_attn_req_hdr(h)) return {St::ErrInternalValidation, std::nullopt};
    return {St::Ok, req};
}

// Serialize into the existing wire layout (host byte order). Returns bytes written.
inline uint64_t serialize_attn_request(const RepoKvSlab5lAttnRequest& req, const uint16_t* q_attn_fp16,
                                       uint8_t* dst, uint64_t cap) noexcept {
    const uint64_t need = ps::livemem_attn_req_bytes(req.hdr.n_tokens, req.has_tomb);
    if (!dst || cap < need) return 0u;
    uint8_t* p = dst;
    std::memcpy(p, &req.hdr, sizeof(req.hdr));
    p += sizeof(req.hdr);
    std::memcpy(p, req.spans.data(), sizeof(req.spans));
    p += sizeof(req.spans);
    if (req.has_tomb) {
        std::memcpy(p, &req.tomb, sizeof(req.tomb));
        p += sizeof(req.tomb);
    }
    const size_t q_elems = static_cast<size_t>(req.hdr.n_tokens) * ps::kQHeads * ps::kHeadDim;
    if (q_attn_fp16) std::memcpy(p, q_attn_fp16, q_elems * sizeof(uint16_t));
    else std::memset(p, 0, q_elems * sizeof(uint16_t));
    p += q_elems * sizeof(uint16_t);
    return static_cast<uint64_t>(p - dst);
}

// Wrap the request in the existing 64 B Pro7CmdDesc (Op 18) exactly like the engine client does.
inline ps::Pro7CmdDesc build_cmd_desc(const RepoKvSlab5lAttnRequest& req, uint64_t seq, uint64_t step,
                                      uint64_t qo_off) noexcept {
    ps::Pro7CmdDesc c{};
    c.seq = seq;
    c.payload_offset = qo_off;
    c.payload_bytes = static_cast<uint32_t>(ps::livemem_attn_req_bytes(req.hdr.n_tokens, req.has_tomb));
    c.layer = req.hdr.layer_qo;
    c.step = step;
    c.n_tokens = req.hdr.n_tokens;
    c.past_len = req.hdr.total_card_tokens;
    c.flags = req.hdr.flags;
    c.opcode = static_cast<uint16_t>(ps::Pro7Opcode::LiveMemSidebandLse);
    c.topk = static_cast<uint16_t>(std::min<uint32_t>(req.hdr.total_card_tokens, ps::kMaxTopK));
    c.aux = req.hdr.n_cards;
    c.ts_host_ns = 0u;
    ps::sign_cmd(c);
    return c;
}

// ---------------------------------------------------------------------------
// 10. Online-LSE side-band merge bridge (mirrors pro7_op_livemem_attn's
//     lse_shift = beta_bias - eta on the remote LSE, then a stable FP64 merge)
// ---------------------------------------------------------------------------

inline constexpr float kEmptyLseSentinel = -1.7e38f;   // matches nemochonk_pro7_ipc_client.hpp

inline constexpr bool is_empty_lse(float lse) noexcept {
    return (!std::isfinite(lse) && lse < 0.0f) || (lse <= kEmptyLseSentinel);
}

// Device parity: `if (lv > -1.7e38f) lv += lse_shift;` (pro7_dsa_kernels_gfx906.cu:3627-3630).
inline void apply_sideband_lse_shift(float* lse_remote, size_t rows, float beta_bias, float eta) noexcept {
    if (!lse_remote) return;
    const float lse_shift = beta_bias - eta;
    if (lse_shift == 0.0f) return;
    for (size_t r = 0; r < rows; ++r) {
        float& lv = lse_remote[r];
        if (lv > -1.7e38f) lv += lse_shift;
    }
}

inline void merge_sideband_lse_f32(
    const float* o_local, const float* lse_local,
    const float* o_remote, const float* lse_remote,
    float* o_out, float* lse_out, size_t rows, size_t head_dim) noexcept
{
    if (!lse_local || !lse_remote || !o_out || !lse_out || rows == 0u || head_dim == 0u) return;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (size_t r = 0; r < rows; ++r) {
        const float ll_f = lse_local[r];
        const float lr_f = lse_remote[r];
        const bool loc_empty = is_empty_lse(ll_f) || (o_local == nullptr);
        const bool rem_empty = is_empty_lse(lr_f) || (o_remote == nullptr);
        float* dst = o_out + r * head_dim;
        if (loc_empty && rem_empty) {
            std::fill_n(dst, head_dim, 0.0f);
            lse_out[r] = neg_inf;
            continue;
        }
        if (rem_empty) {
            const float* src = o_local + r * head_dim;
            if (dst != src) std::memmove(dst, src, head_dim * sizeof(float));
            lse_out[r] = ll_f;
            continue;
        }
        if (loc_empty) {
            const float* src = o_remote + r * head_dim;
            if (dst != src) std::memmove(dst, src, head_dim * sizeof(float));
            lse_out[r] = lr_f;
        } else {
            const double ll = static_cast<double>(ll_f);
            const double lr = static_cast<double>(lr_f);
            const double m = (ll >= lr) ? ll : lr;
            const double wl = std::exp(ll - m);
            const double wr = std::exp(lr - m);
            const double sum_w = wl + wr;
            const double inv_w = (sum_w > 0.0) ? (1.0 / sum_w) : 0.0;
            const float* sl = o_local + r * head_dim;
            const float* sr = o_remote + r * head_dim;
            for (size_t d = 0; d < head_dim; ++d) {
                dst[d] = static_cast<float>((wl * static_cast<double>(sl[d]) + wr * static_cast<double>(sr[d])) * inv_w);
            }
            lse_out[r] = static_cast<float>(m + std::log(sum_w));
        }
    }
}

// ---------------------------------------------------------------------------
// 11. Sidecar control-plane (NEFON_PRO7_REPO_KV_SLAB_5L, default OFF)
// ---------------------------------------------------------------------------

struct SidecarCtl {
    bool        requested = false;
    bool        advertise = false;     // => OR kPro7CapLiveMem into hdr->flags / brain_caps
    uint64_t    repo_tokens = kTokens2m;
    Hbm2Plan    plan{};
    const char* decision = "off";      // "off" | "on" | "hbm2_budget_oom" | "bad_tokens"
};

// `requested` = CLI flag OR env flag (NEFON_PRO7_REPO_KV_SLAB_5L in {1,t,T,y,Y}).
// `repo_tokens_env` = NEFON_PRO7_REPO_KV_SLAB_5L_TOKENS (0 => default 2M).
inline SidecarCtl resolve_sidecar_ctl(bool requested, uint64_t repo_tokens_env) noexcept {
    SidecarCtl c{};
    if (!requested) return c;
    c.requested = true;
    c.repo_tokens = (repo_tokens_env == 0u) ? kTokens2m : repo_tokens_env;
    if (c.repo_tokens > kMaxRepoTokens) { c.decision = "hbm2_budget_oom"; return c; }
    c.plan = plan_hbm2_contract_5l_shared(c.repo_tokens);
    if (!c.plan.fits_alloc) { c.decision = "hbm2_budget_oom"; return c; }
    c.advertise = true;
    c.decision = "on";
    return c;
}

inline int format_sidecar_log_line(const SidecarCtl& c, char* buf, size_t cap) noexcept {
    if (!c.requested) return 0;
    return std::snprintf(buf, cap,
        "[pro7] repo_kv_slab_5l: %s repo_tokens=%llu slab=%llu B (%.3f GiB) total=%llu B fits=%d "
        "headroom=%.3f GiB decision=%s\n",
        c.advertise ? "ON" : "OFF",
        static_cast<unsigned long long>(c.repo_tokens),
        static_cast<unsigned long long>(c.plan.slab_alloc_bytes),
        c.plan.slab_gib, static_cast<unsigned long long>(c.plan.total_alloc_bytes),
        c.advertise ? 1 : 0, gib(c.plan.headroom_alloc_bytes), c.decision);
}

// Opt-in env helper (same truth set as pro7_sidecar_main.cpp's env_flag_on).
inline bool slab5l_env_enabled(const char* env_value) noexcept {
    return env_value && (env_value[0] == '1' || env_value[0] == 't' || env_value[0] == 'T' ||
                         env_value[0] == 'y' || env_value[0] == 'Y');
}

} // namespace hf::nemochonk::repo_kv_slab_5l
