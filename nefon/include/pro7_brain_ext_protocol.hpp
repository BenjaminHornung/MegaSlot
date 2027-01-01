#pragma once
// Wave-108K: Pro VII Asymmetric Brain Coprocessor (Pro7Opcode 10..15)
//          & MemCards 3.0 (NMMC3V01, 82.9512 MiB) Pure C++20 Protocol Header.
//
// Zero CUDA/HIP/OpenSSL dependency — zero modification to pro7_ipc_protocol.hpp.
// Reuses hf::pro7_sidecar constants and splitmix64_hash_56b directly with
// compile-time static_assert cross-checks.
//
// Contracts verified:
//   - /home/hornung/AI/scratch/w106_prefill/pro7_brain_v1/engine_contract_pro7_brain_v1.json
//   - /home/hornung/AI/scratch/w106_prefill/memcards3_v1/engine_contract_memcards3_v1.json
//   - /home/hornung/AI/scratch/w106_prefill/memcards3_v1/memcards3_450_catalog.json
//   - /home/hornung/AI/MegaSlot/nefon/pro7_sidecar/pro7_ipc_protocol.hpp

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <type_traits>

#include "../pro7_sidecar/pro7_ipc_protocol.hpp"

namespace hf::pro7_brain {

// ---------------------------------------------------------------------------
// 1. Extended Opcode Space (Contiguous 0..15: Base 0..8, RoLM 9, Brain 10..15)
// ---------------------------------------------------------------------------

enum class Pro7BrainOpcode : uint16_t {
    DsaDecodeRolmR2      = 9,  // Reserved RoLM opcode (contract opcodes.rolm = 9)
    LiveMemKeyScan       = 10, // P7-LiveMem key scan (zeroshot sideband)
    LiveMemSidebandLse   = 11, // P7-LiveMem online-LSE sideband merge
    ShadowHeadSparse512  = 12, // P7-FP16-ShadowHead sparse top-512 verify
    ShadowHeadAsyncAlarm = 13, // P7-FP16-ShadowHead async full-vocab alarm
    Ttt20GroundedStep    = 14, // P7-TTT-FastWeights grounded rank-16 step
    MultimodalDispatch   = 15, // P7-Audio-Omni / P7-OpticPak Foveal dispatch
};

inline constexpr uint16_t kOpcodeEngineBaseFirst = 0u;
inline constexpr uint16_t kOpcodeEngineBaseLast  = 8u;
inline constexpr uint16_t kOpcodeRolm            = 9u;
inline constexpr uint16_t kOpcodeBrainFirst      = 10u;
inline constexpr uint16_t kOpcodeBrainLast       = 15u;
inline constexpr uint16_t kOpcodeTotalCount      = 16u;

static_assert(static_cast<uint16_t>(hf::pro7_sidecar::Pro7Opcode::Noop) == kOpcodeEngineBaseFirst);
static_assert(static_cast<uint16_t>(hf::pro7_sidecar::Pro7Opcode::Ep2RunLayer) == kOpcodeEngineBaseLast);
static_assert(static_cast<uint16_t>(Pro7BrainOpcode::DsaDecodeRolmR2) == kOpcodeRolm);
static_assert(static_cast<uint16_t>(Pro7BrainOpcode::LiveMemKeyScan) == kOpcodeBrainFirst);
static_assert(static_cast<uint16_t>(Pro7BrainOpcode::MultimodalDispatch) == kOpcodeBrainLast);
static_assert(kOpcodeBrainLast + 1u == kOpcodeTotalCount, "0..15 contiguous opcode space");

inline constexpr bool is_brain_opcode(uint16_t op) noexcept {
    return op >= kOpcodeBrainFirst && op <= kOpcodeBrainLast;
}

inline constexpr bool is_valid_full_opcode(uint16_t op) noexcept {
    return op <= kOpcodeBrainLast;
}

inline constexpr const char* brain_opcode_name(uint16_t op) noexcept {
    switch (op) {
        case 9u:  return "DSA_DECODE_ROLM_R2";
        case 10u: return "LIVEMEM_KEY_SCAN";
        case 11u: return "LIVEMEM_SIDEBAND_LSE";
        case 12u: return "SHADOWHEAD_SPARSE_512";
        case 13u: return "SHADOWHEAD_ASYNC_ALARM";
        case 14u: return "TTT20_GROUNDED_STEP";
        case 15u: return "MULTIMODAL_DISPATCH";
        default:  return "UNKNOWN";
    }
}

// ---------------------------------------------------------------------------
// 2. P7-LiveMem, P7-FP16-ShadowHead, P7-TTT-20, & P7-Audio/Foveal Constants
// ---------------------------------------------------------------------------

// --- P7-LiveMem (Opcodes 10, 11) ---
inline constexpr std::array<uint32_t, 5> kLiveMemActiveMegatronLayers = {30u, 39u, 48u, 57u, 64u};
inline constexpr std::array<uint32_t, 5> kLiveMemActiveDsaQoLayers    = {3u, 4u, 5u, 6u, 7u};
inline constexpr uint32_t kLiveMemActiveLayerMask  = (1u << 3) | (1u << 4) | (1u << 5) | (1u << 6) | (1u << 7); // 0xF8
inline constexpr uint32_t kLiveMemDKey128          = 128u;
inline constexpr uint32_t kLiveMemDKeyDefault      = 256u;
inline constexpr uint32_t kLiveMemRejectedDKey3072 = 3072u;
inline constexpr uint64_t kLiveMemHbm2Bytes        = 759316480ull;
// W116-B RECONCILIATION (engine_contract_repo_kv_slab_v1.json, SHA-256 dcf390ed...): the constant above is the
// FIXED P7-LiveMem-Full MODULE footprint (Mini 190,914,560 + VaultExt 568,401,920 B) of brain_v1 — it is NOT the
// 5L Repo-KV Slab. The slab scales at 1,605.65 B/tok: 500K -> 802,825,000 B = 0.74766 GiB ("0.748 GiB"), 2M ->
// 3,211,300,000 B = 2.99076 GiB ("2.991 GiB"); delta @500K = +43,508,520 B. Deliberately UNCHANGED (load-bearing for
// the kElasticE0/E1 static_asserts). See nemochonk_repo_kv_slab_5l.hpp (hf::nemochonk::repo_kv_slab_5l).
static_assert(kLiveMemHbm2Bytes == 759316480ull && kLiveMemHbm2Bytes == 190914560ull + 568401920ull);
inline constexpr uint32_t kLiveMemHotVaultCards    = 32768u;
inline constexpr uint32_t kLiveMemMaxCards         = 500000u;
inline constexpr bool     kLiveMemBosStripEnforced = true;
inline constexpr uint64_t kLiveMemCowBytesMutated  = 0ull;
inline constexpr double   kLiveMemAttnUs64Tok      = 14.68;
inline constexpr double   kLiveMemScanMs500k       = 0.4675;

inline constexpr bool is_allowed_livemem_d_key(uint32_t d_key) noexcept {
    return d_key == kLiveMemDKey128 || d_key == kLiveMemDKeyDefault;
}

// --- P7-FP16-ShadowHead (Opcodes 12, 13) ---
inline constexpr uint32_t kShadowHeadVocabSize      = 147456u;
inline constexpr uint32_t kShadowHeadHiddenDim      = 3072u;
inline constexpr uint32_t kShadowHeadCandidateK     = 512u;
inline constexpr uint32_t kShadowHeadTail4bStart    = 49152u;
inline constexpr uint32_t kShadowHeadTail4bRows     = 98304u;
inline constexpr uint64_t kShadowHeadSparse512Bytes = 3145728ull;   // 3.0 MiB HBM2 scratch/buffer
inline constexpr uint64_t kShadowHeadFullFp16Bytes  = uint64_t{kShadowHeadVocabSize} * kShadowHeadHiddenDim * sizeof(uint16_t); // 905,969,664 B (864.0 MiB)
inline constexpr float    kShadowHeadKlWeight       = 8.0f;
inline constexpr float    kShadowHeadMarginThresh   = 1.25f;
inline constexpr double   kShadowHeadSparse512Us    = 24.98;
inline constexpr double   kShadowHeadAsyncFullMs    = 1.5573;
inline constexpr double   kShadowHeadXtxStallMs     = 0.0;

static_assert(kShadowHeadTail4bStart + kShadowHeadTail4bRows == kShadowHeadVocabSize);
static_assert(kShadowHeadFullFp16Bytes == 905969664ull, "ST09 FP16 ShadowHead must be 864 MiB exact");

// --- P7-TTT-20 Grounded FastWeights (Opcode 14) ---
inline constexpr uint32_t kTtt20ModuleCount       = 20u;
inline constexpr uint32_t kTtt20AllModulesMask    = (1u << kTtt20ModuleCount) - 1u; // 0xFFFFF
inline constexpr uint32_t kTtt20Rank              = 16u;
inline constexpr uint32_t kTtt20TotalParams       = 2293760u;
inline constexpr uint64_t kTtt20Fp16SyncBytes     = 4587520ull;  // 4.375 MiB
inline constexpr uint64_t kTtt20Int8SyncBytes     = 2329600ull;
inline constexpr uint64_t kTtt20Pro7Hbm2Bytes     = 36741120ull; // 35.0390625 MiB
inline constexpr uint32_t kTtt20QkvLeak           = 0u;
inline constexpr uint32_t kTtt20RollbackRingSlots = 4u;
inline constexpr float    kTtt20RhoCap            = 0.08f;
inline constexpr float    kTtt20EpsSwapStar       = 0.18f;
inline constexpr float    kTtt20Cma32MaxEpsBudget = 0.10f;
inline constexpr double   kTtt20StepUs            = 97.44181639716581;
inline constexpr double   kTtt20DecodeStallMs     = 0.0;

static_assert(kTtt20ModuleCount * (4096u + 3072u) * kTtt20Rank == kTtt20TotalParams,
              "8 wo + 12 shared w1/w2 rank-16 params");
static_assert(uint64_t{kTtt20TotalParams} * sizeof(uint16_t) == kTtt20Fp16SyncBytes,
              "FP16 sync payload exact");

inline constexpr std::array<std::string_view, kTtt20ModuleCount> kTtt20TargetModules = {
    "layers.5.attention.wo",
    "layers.12.attention.wo",
    "layers.21.attention.wo",
    "layers.30.attention.wo",
    "layers.39.attention.wo",
    "layers.48.attention.wo",
    "layers.57.attention.wo",
    "layers.64.attention.wo",
    "layers.48.shared_experts.w1",
    "layers.48.shared_experts.w2",
    "layers.52.shared_experts.w1",
    "layers.52.shared_experts.w2",
    "layers.57.shared_experts.w1",
    "layers.57.shared_experts.w2",
    "layers.61.shared_experts.w1",
    "layers.61.shared_experts.w2",
    "layers.64.shared_experts.w1",
    "layers.64.shared_experts.w2",
    "layers.66.shared_experts.w1",
    "layers.66.shared_experts.w2",
};

enum class Ttt20SourceClass : uint32_t {
    Unknown            = 0u,
    CompilerPass       = 1u,
    ToolOutputVerified = 2u,
    UnitTestPass       = 3u,
    UserCodeFact       = 4u,
    // Explicitly rejected ungrounded sources:
    SelfGenerated      = 100u,
    UnverifiedDraft    = 101u,
    UnverifiedThink    = 102u,
};

inline constexpr bool is_ttt20_source_allowed(Ttt20SourceClass s) noexcept {
    switch (s) {
        case Ttt20SourceClass::CompilerPass:
        case Ttt20SourceClass::ToolOutputVerified:
        case Ttt20SourceClass::UnitTestPass:
        case Ttt20SourceClass::UserCodeFact:
            return true;
        default:
            return false;
    }
}

// --- P7-Audio-Omni / P7-OpticPak Multimodal Dispatch (Opcode 15) ---
inline constexpr uint64_t kAudioOmniInt8Bytes   = 716429066ull;
inline constexpr uint64_t kOpticPakBf16Bytes    = 3339268160ull;
inline constexpr uint64_t kOpticPakInt8Bytes    = 1729084416ull;
inline constexpr double   kFp16MaxFinite        = 65504.0;
inline constexpr double   kOpticPakMaxAbsWeight = 11.6875;
inline constexpr bool     kOpticPakFp16OverflowFree = (kOpticPakMaxAbsWeight < kFp16MaxFinite);
static_assert(kOpticPakFp16OverflowFree, "OpticPak BF16->FP16 conversion must be overflow-free");

enum class MultimodalKind : uint32_t {
    AudioOmni             = 0u,
    VisionFoveal          = 1u,
    VisionFull756         = 2u,
    VisionAsyncMultiframe = 3u,
};

enum class MultimodalPrecision : uint32_t {
    Int8 = 0u,
    Fp16 = 1u,
};

enum class MultimodalTarget : uint8_t {
    Pro7    = 0u,
    XtxWmma = 1u,
};

inline constexpr uint32_t kMmFlagBlocking = 1u << 0;
inline constexpr uint32_t kMmFlagXtxIdle  = 1u << 1;

inline constexpr MultimodalTarget route_multimodal(
    MultimodalKind kind,
    uint32_t resolution_px,
    MultimodalPrecision precision,
    uint32_t flags) noexcept
{
    if (kind == MultimodalKind::AudioOmni || kind == MultimodalKind::VisionAsyncMultiframe) {
        return MultimodalTarget::Pro7;
    }
    if (kind == MultimodalKind::VisionFoveal && resolution_px <= 336u) {
        return MultimodalTarget::Pro7;
    }
    const bool blocking = (flags & kMmFlagBlocking) != 0u;
    const bool xtx_idle = (flags & kMmFlagXtxIdle) != 0u;
    if (resolution_px >= 756u && precision == MultimodalPrecision::Fp16 && blocking && xtx_idle) {
        return MultimodalTarget::XtxWmma;
    }
    return MultimodalTarget::Pro7;
}

// ---------------------------------------------------------------------------
// 3. P7-ElasticMap E0 / E1 / E2 Byte Budgets & Deterministic Sweep Planner
// ---------------------------------------------------------------------------

inline constexpr uint64_t kPro7ArenaBytes = 16642998272ull;
inline constexpr uint64_t kPro7FixedBytes = 712297677ull;
static_assert(kPro7ArenaBytes == hf::pro7_sidecar::kArenaBytes, "Arena must match pro7_ipc_protocol.hpp");
static_assert(kPro7FixedBytes == hf::pro7_sidecar::kWorkspaceBytes + hf::pro7_sidecar::kHybTreeBytes,
              "Fixed bytes must equal workspace + hybtree");

inline constexpr uint64_t kElasticE0CapBytes     = 6979321856ull;  // 6.5 GiB
inline constexpr uint64_t kElasticE0MaxTokens    = 393216ull;
inline constexpr uint64_t kElasticE1CapBytes     = 16106127360ull; // 15.0 GiB
inline constexpr uint64_t kElasticE1MaxTokens    = 3000000ull;
inline constexpr uint64_t kElasticMaxKvTokens    = 6201032ull;
inline constexpr uint64_t kKvFullBytesPerTokX100 = 256904ull;      // 2569.04 B/tok (exact rational)

// Exact per-module HBM2 footprints derived from engine_contract_pro7_brain_v1.json
inline constexpr uint64_t kModTtt20Bytes           = kTtt20Pro7Hbm2Bytes;       //    36,741,120 B
inline constexpr uint64_t kModLprcFp16Bytes        = 99377664ull;               //    99,377,664 B
inline constexpr uint64_t kModLprcW8Bytes          = 55989264ull;               //    55,989,264 B
inline constexpr uint64_t kModLiveMemMiniBytes     = 190914560ull;              //   190,914,560 B
inline constexpr uint64_t kModLiveMemVaultExtBytes = 568401920ull;              //   568,401,920 B
inline constexpr uint64_t kModLiveMemFullBytes     = kLiveMemHbm2Bytes;         //   759,316,480 B
inline constexpr uint64_t kModAudioOmniInt8Bytes   = kAudioOmniInt8Bytes;       //   716,429,066 B
inline constexpr uint64_t kModShadowHeadFp16Bytes  = kShadowHeadFullFp16Bytes;  //   905,969,664 B
inline constexpr uint64_t kModOpticPakFp16Bytes    = kOpticPakBf16Bytes;        // 3,339,268,160 B
inline constexpr uint64_t kModOpticPakInt8Bytes    = kOpticPakInt8Bytes;        // 1,729,084,416 B

static_assert(kModLiveMemMiniBytes + kModLiveMemVaultExtBytes == kModLiveMemFullBytes,
              "LiveMem-Mini + VaultExt == LiveMem-Full");

inline constexpr uint64_t kElasticE0CoprocBytes =
    kModTtt20Bytes + kModLprcFp16Bytes + kModLiveMemFullBytes +
    kModAudioOmniInt8Bytes + kModShadowHeadFp16Bytes + kModOpticPakFp16Bytes; // 5,857,102,154 B

inline constexpr uint64_t kElasticE1CoprocBytes =
    kModTtt20Bytes + kModLprcW8Bytes + kModLiveMemMiniBytes + kModLiveMemVaultExtBytes +
    kModAudioOmniInt8Bytes + kModOpticPakInt8Bytes + kModShadowHeadFp16Bytes; // 4,203,530,010 B

inline constexpr uint64_t kElasticE2Tier1CoprocBytes =
    kModTtt20Bytes + kModLprcW8Bytes + kModLiveMemMiniBytes + kModLiveMemVaultExtBytes +
    kModAudioOmniInt8Bytes; // 1,568,475,930 B (ShadowHead + OpticPak-INT8 evicted)

inline constexpr uint64_t kElasticE2Tier2CoprocBytes =
    kModTtt20Bytes + kModLprcW8Bytes + kModLiveMemMiniBytes; // 283,644,944 B (+ Audio-Omni + VaultExt evicted)

static_assert(kElasticE0CoprocBytes == 5857102154ull, "E0 coproc exact");
static_assert(kElasticE1CoprocBytes == 4203530010ull, "E1 coproc exact");
static_assert(kElasticE2Tier1CoprocBytes == 1568475930ull, "E2 tier1 coproc exact");
static_assert(kElasticE2Tier2CoprocBytes == 283644944ull, "E2 tier2 coproc exact");
static_assert(kPro7FixedBytes + kElasticE0CoprocBytes == 6569399831ull, "E0 total exact");
static_assert(kPro7FixedBytes + kElasticE0CoprocBytes <= kElasticE0CapBytes, "E0 fits 6.5 GiB cap");

enum class ElasticRegime : uint8_t {
    E0DailyBrainFull   = 0u,
    E1LongRepoBalanced = 1u,
    E2UltraLongEvict   = 2u,
};

// Module residency bitmask flags for ElasticMapPlan::active_mask.
inline constexpr uint32_t kModBitTtt20           = 1u << 0;
inline constexpr uint32_t kModBitLprcFp16        = 1u << 1;
inline constexpr uint32_t kModBitLprcW8          = 1u << 2;
inline constexpr uint32_t kModBitLiveMemMini     = 1u << 3;
inline constexpr uint32_t kModBitLiveMemVaultExt = 1u << 4;
inline constexpr uint32_t kModBitLiveMemFull     = 1u << 5;
inline constexpr uint32_t kModBitAudioOmni       = 1u << 6;
inline constexpr uint32_t kModBitShadowHead      = 1u << 7;
inline constexpr uint32_t kModBitOpticPakFp16    = 1u << 8;
inline constexpr uint32_t kModBitOpticPakInt8    = 1u << 9;

struct ElasticMapPlan {
    ElasticRegime regime        = ElasticRegime::E0DailyBrainFull;
    uint64_t context_tokens     = 0u;
    uint64_t kv_tokens_pro7     = 0u;
    uint64_t kv_bytes           = 0u;
    uint64_t coproc_bytes       = 0u;
    uint64_t fixed_bytes        = kPro7FixedBytes;
    uint64_t total_bytes        = 0u;
    uint64_t free_bytes         = 0u;
    uint32_t active_mask        = 0u;
    bool oom                    = false;
};

inline constexpr uint64_t elastic_kv_bytes_ceil(uint64_t kv_tokens) noexcept {
    // Exact ceil(kv_tokens * 2569.04) using 128-bit integer arithmetic (zero FP drift).
    const unsigned __int128 num = static_cast<unsigned __int128>(kv_tokens) * kKvFullBytesPerTokX100;
    return static_cast<uint64_t>((num + 99u) / 100u);
}

inline constexpr ElasticMapPlan plan_elastic_map(uint64_t context_tokens) noexcept {
    ElasticMapPlan p{};
    p.context_tokens = context_tokens;
    p.fixed_bytes = kPro7FixedBytes;

    if (context_tokens <= kElasticE0MaxTokens) {
        p.regime = ElasticRegime::E0DailyBrainFull;
        p.kv_tokens_pro7 = 0u;
        p.kv_bytes = 0u;
        p.coproc_bytes = kElasticE0CoprocBytes;
        p.active_mask = kModBitTtt20 | kModBitLprcFp16 | kModBitLiveMemFull |
                        kModBitAudioOmni | kModBitShadowHead | kModBitOpticPakFp16;
    } else {
        p.kv_tokens_pro7 = context_tokens;
        p.kv_bytes = elastic_kv_bytes_ceil(context_tokens);
        p.regime = (context_tokens <= kElasticE1MaxTokens)
                       ? ElasticRegime::E1LongRepoBalanced
                       : ElasticRegime::E2UltraLongEvict;

        // Start from E1 balanced set and apply deterministic LRU eviction ladder in E2.
        const uint64_t budget_avail = (p.fixed_bytes + p.kv_bytes <= kPro7ArenaBytes)
                                          ? (kPro7ArenaBytes - p.fixed_bytes - p.kv_bytes)
                                          : 0u;
        if (p.fixed_bytes + p.kv_bytes > kPro7ArenaBytes) {
            p.coproc_bytes = 0u;
            p.active_mask = 0u;
            p.oom = true;
            p.total_bytes = p.fixed_bytes + p.kv_bytes;
            p.free_bytes = 0u;
            return p;
        }
        if (kElasticE1CoprocBytes <= budget_avail) {
            p.coproc_bytes = kElasticE1CoprocBytes;
            p.active_mask = kModBitTtt20 | kModBitLprcW8 | kModBitLiveMemMini |
                            kModBitLiveMemVaultExt | kModBitAudioOmni |
                            kModBitOpticPakInt8 | kModBitShadowHead;
        } else if (kElasticE2Tier1CoprocBytes <= budget_avail) {
            p.coproc_bytes = kElasticE2Tier1CoprocBytes;
            p.active_mask = kModBitTtt20 | kModBitLprcW8 | kModBitLiveMemMini |
                            kModBitLiveMemVaultExt | kModBitAudioOmni;
        } else if (kElasticE2Tier2CoprocBytes <= budget_avail) {
            p.coproc_bytes = kElasticE2Tier2CoprocBytes;
            p.active_mask = kModBitTtt20 | kModBitLprcW8 | kModBitLiveMemMini;
        } else {
            p.coproc_bytes = 0u;
            p.active_mask = 0u;
        }
    }

    p.total_bytes = p.fixed_bytes + p.kv_bytes + p.coproc_bytes;
    p.oom = (p.total_bytes > kPro7ArenaBytes);
    p.free_bytes = p.oom ? 0u : (kPro7ArenaBytes - p.total_bytes);
    return p;
}

// ---------------------------------------------------------------------------
// 4. 64 B Cacheline-Aligned Pro7Brain Payload Structs (Opcodes 10..15)
// ---------------------------------------------------------------------------

inline constexpr uint32_t kLiveMemFlagBosStripped = 1u << 0;

struct alignas(64) LiveMemKeyScanReq {
    uint64_t query_key_offset;  // [ 0.. 7]
    uint64_t vault_base_offset; // [ 8..15]
    uint32_t n_cards;           // [16..19] <= 500,000
    uint32_t d_key;             // [20..23] 128 or 256 (3072 rejected)
    uint32_t layer_mask;        // [24..27] subset of kLiveMemActiveLayerMask (0xF8)
    uint32_t topk_cards;        // [28..31]
    uint32_t flags;             // [32..35] kLiveMemFlagBosStripped required
    uint32_t reserved0;         // [36..39]
    uint64_t reserved1[2];      // [40..55]
    uint64_t checksum;          // [56..63] splitmix64_hash_56b
};
static_assert(sizeof(LiveMemKeyScanReq) == 64 && alignof(LiveMemKeyScanReq) == 64);
static_assert(offsetof(LiveMemKeyScanReq, checksum) == 56u);
static_assert(std::is_trivially_copyable_v<LiveMemKeyScanReq> && std::is_trivially_destructible_v<LiveMemKeyScanReq>);

struct alignas(64) LiveMemSidebandLseReq {
    uint64_t q_offset;          // [ 0.. 7]
    uint64_t card_kv_offset;    // [ 8..15]
    uint32_t n_tokens;          // [16..19] 1..64
    uint32_t total_card_tokens; // [20..23] <= 768 for D6 isolated hot splice
    uint32_t layer_qo;          // [24..27] 3..7 (Megatron 30,39,48,57,64)
    uint32_t flags;             // [28..31] kLiveMemFlagBosStripped required
    float    eta;               // [32..35] [0.0, 2.0]
    uint32_t n_cards;           // [36..39] <= 3 (D6 bound)
    uint64_t reserved[2];       // [40..55]
    uint64_t checksum;          // [56..63]
};
static_assert(sizeof(LiveMemSidebandLseReq) == 64 && alignof(LiveMemSidebandLseReq) == 64);
static_assert(offsetof(LiveMemSidebandLseReq, checksum) == 56u);
static_assert(std::is_trivially_copyable_v<LiveMemSidebandLseReq> && std::is_trivially_destructible_v<LiveMemSidebandLseReq>);

struct alignas(64) ShadowHeadSparse512Req {
    uint64_t hidden_offset;     // [ 0.. 7]
    uint64_t cand_ids_offset;   // [ 8..15]
    uint64_t logits_out_offset; // [16..23]
    uint32_t n_rows;            // [24..27]
    uint32_t candidate_k;       // [28..31] 1..512
    uint32_t flags;             // [32..35]
    uint32_t reserved0;         // [36..39]
    float    kl_weight;         // [40..43] default 8.0
    float    margin_threshold;  // [44..47] default 1.25
    uint64_t reserved1;         // [48..55]
    uint64_t checksum;          // [56..63]
};
static_assert(sizeof(ShadowHeadSparse512Req) == 64 && alignof(ShadowHeadSparse512Req) == 64);
static_assert(offsetof(ShadowHeadSparse512Req, checksum) == 56u);
static_assert(std::is_trivially_copyable_v<ShadowHeadSparse512Req> && std::is_trivially_destructible_v<ShadowHeadSparse512Req>);

struct alignas(64) ShadowHeadAsyncAlarmRsp {
    uint64_t seq;                  // [ 0.. 7]
    uint32_t row_idx;              // [ 8..11]
    uint32_t draft_token_id;       // [12..15]
    uint32_t shadow_top1_token_id; // [16..19]
    uint32_t status;               // [20..23] Pro7Status
    float    margin_diff;          // [24..27]
    float    kl_proxy;             // [28..31]
    uint64_t t_gpu_start;          // [32..39]
    uint64_t t_gpu_end;            // [40..47]
    uint64_t reserved;             // [48..55]
    uint64_t checksum;             // [56..63]
};
static_assert(sizeof(ShadowHeadAsyncAlarmRsp) == 64 && alignof(ShadowHeadAsyncAlarmRsp) == 64);
static_assert(offsetof(ShadowHeadAsyncAlarmRsp, checksum) == 56u);
static_assert(std::is_trivially_copyable_v<ShadowHeadAsyncAlarmRsp> && std::is_trivially_destructible_v<ShadowHeadAsyncAlarmRsp>);

struct alignas(64) Ttt20GroundedStepReq {
    uint64_t grad_input_offset; // [ 0.. 7]
    uint64_t sync_out_offset;   // [ 8..15]
    uint32_t source_class;      // [16..19] Ttt20SourceClass (fail-closed whitelist)
    uint32_t module_mask;       // [20..23] 20-bit subset of kTtt20AllModulesMask
    uint32_t rank;              // [24..27] must equal kTtt20Rank (16)
    uint32_t ring_slot;         // [28..31] 0..3
    float    rho_step;          // [32..35] (0, 0.08]
    float    cma32_eps_used;    // [36..39] [0, 0.10]
    uint32_t flags;             // [40..43]
    uint32_t reserved0;         // [44..47]
    uint64_t rollback_epoch;    // [48..55]
    uint64_t checksum;          // [56..63]
};
static_assert(sizeof(Ttt20GroundedStepReq) == 64 && alignof(Ttt20GroundedStepReq) == 64);
static_assert(offsetof(Ttt20GroundedStepReq, checksum) == 56u);
static_assert(std::is_trivially_copyable_v<Ttt20GroundedStepReq> && std::is_trivially_destructible_v<Ttt20GroundedStepReq>);

struct alignas(64) MultimodalDispatchReq {
    uint64_t input_offset;  // [ 0.. 7]
    uint64_t output_offset; // [ 8..15]
    uint32_t input_bytes;   // [16..19]
    uint32_t modality;      // [20..23] MultimodalKind
    uint32_t resolution_px; // [24..27]
    uint32_t precision;     // [28..31] MultimodalPrecision
    uint32_t flags;         // [32..35] kMmFlag*
    uint32_t reserved0;     // [36..39]
    uint64_t reserved1[2];  // [40..55]
    uint64_t checksum;      // [56..63]
};
static_assert(sizeof(MultimodalDispatchReq) == 64 && alignof(MultimodalDispatchReq) == 64);
static_assert(offsetof(MultimodalDispatchReq, checksum) == 56u);
static_assert(std::is_trivially_copyable_v<MultimodalDispatchReq> && std::is_trivially_destructible_v<MultimodalDispatchReq>);

template <typename T>
inline void sign_brain_desc(T& d) noexcept {
    static_assert(sizeof(T) == 64 && offsetof(T, checksum) == 56u);
    d.checksum = hf::pro7_sidecar::splitmix64_hash_56b(&d);
}

template <typename T>
inline bool verify_brain_desc(const T& d) noexcept {
    static_assert(sizeof(T) == 64 && offsetof(T, checksum) == 56u);
    return d.checksum == hf::pro7_sidecar::splitmix64_hash_56b(&d);
}

// Fail-closed validators for each extended payload + base Pro7CmdDesc wrapper.
inline bool validate_livemem_key_scan(const LiveMemKeyScanReq& r) noexcept {
    return verify_brain_desc(r) &&
           r.n_cards > 0u && r.n_cards <= kLiveMemMaxCards &&
           is_allowed_livemem_d_key(r.d_key) &&
           r.layer_mask != 0u && (r.layer_mask & ~kLiveMemActiveLayerMask) == 0u &&
           (r.flags & kLiveMemFlagBosStripped) != 0u &&
           r.reserved0 == 0u && r.reserved1[0] == 0u && r.reserved1[1] == 0u;
}

inline bool validate_livemem_sideband_lse(const LiveMemSidebandLseReq& r) noexcept {
    return verify_brain_desc(r) &&
           r.n_tokens > 0u && r.n_tokens <= 64u &&
           r.n_cards <= 3u && r.total_card_tokens <= 768u &&
           r.layer_qo < hf::pro7_sidecar::kDsaLayers &&
           ((1u << r.layer_qo) & kLiveMemActiveLayerMask) != 0u &&
           (r.flags & kLiveMemFlagBosStripped) != 0u &&
           std::isfinite(r.eta) && r.eta >= 0.0f && r.eta <= 2.0f &&
           r.reserved[0] == 0u && r.reserved[1] == 0u;
}

inline bool validate_shadowhead_sparse512(const ShadowHeadSparse512Req& r) noexcept {
    return verify_brain_desc(r) &&
           r.n_rows > 0u && r.candidate_k > 0u && r.candidate_k <= kShadowHeadCandidateK &&
           std::isfinite(r.kl_weight) && r.kl_weight >= 0.0f &&
           std::isfinite(r.margin_threshold) && r.margin_threshold >= 0.0f &&
           r.reserved0 == 0u && r.reserved1 == 0u;
}

inline bool validate_ttt20_grounded_step(const Ttt20GroundedStepReq& r) noexcept {
    return verify_brain_desc(r) &&
           is_ttt20_source_allowed(static_cast<Ttt20SourceClass>(r.source_class)) &&
           r.module_mask != 0u && (r.module_mask & ~kTtt20AllModulesMask) == 0u &&
           r.rank == kTtt20Rank &&
           r.ring_slot < kTtt20RollbackRingSlots &&
           std::isfinite(r.rho_step) && r.rho_step > 0.0f && r.rho_step <= kTtt20RhoCap &&
           std::isfinite(r.cma32_eps_used) && r.cma32_eps_used >= 0.0f && r.cma32_eps_used <= kTtt20Cma32MaxEpsBudget &&
           r.reserved0 == 0u;
}

inline bool validate_multimodal_dispatch(const MultimodalDispatchReq& r) noexcept {
    return verify_brain_desc(r) &&
           r.input_bytes > 0u &&
           r.modality <= static_cast<uint32_t>(MultimodalKind::VisionAsyncMultiframe) &&
           r.precision <= static_cast<uint32_t>(MultimodalPrecision::Fp16) &&
           r.reserved0 == 0u && r.reserved1[0] == 0u && r.reserved1[1] == 0u;
}

inline bool validate_brain_cmd_envelope(
    const hf::pro7_sidecar::Pro7CmdDesc& c,
    uint64_t slab_bytes) noexcept
{
    if (!hf::pro7_sidecar::verify_cmd(c) || c.seq == 0u) return false;
    if (!is_brain_opcode(c.opcode)) return false;
    if (c.payload_offset % hf::pro7_sidecar::kCacheLine != 0u) return false;
    if (c.payload_bytes < 64u) return false;
    return c.payload_offset <= slab_bytes && c.payload_bytes <= slab_bytes - c.payload_offset;
}

// ---------------------------------------------------------------------------
// 5. MemCards 3.0 (NMMC3V01, 82.9512 MiB exact) Constants & Binary Validator
// ---------------------------------------------------------------------------

inline constexpr char     kNmmc3Magic[8]                = {'N','M','M','C','3','V','0','1'};
inline constexpr uint32_t kNmmc3SchemaVersion           = 1u;
inline constexpr size_t   kNmmc3HeaderBytes             = 256u;
inline constexpr size_t   kNmmc3DescBytes               = 64u;

inline constexpr uint32_t kNmmc3FlagBosStripped         = 1u << 0;
inline constexpr uint32_t kNmmc3FlagEdenK4V2            = 1u << 1;
inline constexpr uint32_t kNmmc3FlagInt4Idx             = 1u << 2;
inline constexpr uint32_t kNmmc3CardFlagBosStripped     = 1u << 0;
inline constexpr uint32_t kNmmc3CardFlagValid           = 1u << 1;

// Exact contract numbers (engine_contract_memcards3_v1.json)
inline constexpr uint32_t kMcard3Count                  = 450u;
inline constexpr uint32_t kMcard3TotalTokensBosStripped = 34848u;
inline constexpr uint32_t kMcard3TotalTokensWithBos     = 35298u;
inline constexpr uint32_t kMcard3BosStripTokensSaved    = 450u;
inline constexpr uint32_t kMcard3MaxCardTokens          = 141u;
inline constexpr uint32_t kMcard3MinCardTokens          = 23u;
inline constexpr uint32_t kMcard3PinnedHotCount         = 8u;
inline constexpr uint32_t kMcard3DsaLayers              = 8u;
inline constexpr uint64_t kMcard3K4V2BytesPerTokLayer   = 240ull;
inline constexpr uint64_t kMcard3IdxInt4BytesPerTokLayer = 72ull;
inline constexpr uint64_t kMcard3IdxWbalsa38BytesPerTokLayer = 38ull;
inline constexpr uint64_t kMcard3BytesPerTokK4V2        = kMcard3DsaLayers * kMcard3K4V2BytesPerTokLayer; // 1,920
inline constexpr uint64_t kMcard3BytesPerTokWbalsa38    = kMcard3DsaLayers * (kMcard3K4V2BytesPerTokLayer + kMcard3IdxWbalsa38BytesPerTokLayer); // 2,224
inline constexpr uint64_t kMcard3BytesPerTokInt4Idx     = kMcard3DsaLayers * (kMcard3K4V2BytesPerTokLayer + kMcard3IdxInt4BytesPerTokLayer);    // 2,496
inline constexpr uint64_t kMcard3BytesPerTokXtxStride   = 2048ull;
inline constexpr uint64_t kMcard3BytesPerTokSpec5k      = 5120ull;
inline constexpr uint64_t kMcard3BytesPerTokSpec6k      = 6144ull;

// Cross-check against pro7_ipc_protocol.hpp
static_assert(kMcard3DsaLayers == hf::pro7_sidecar::kDsaLayers);
static_assert(kMcard3K4V2BytesPerTokLayer == hf::pro7_sidecar::kK4V2RowBytes);
static_assert(kMcard3IdxInt4BytesPerTokLayer == hf::pro7_sidecar::kIdxI4RowBytes);
static_assert(kMcard3TotalTokensWithBos == kMcard3TotalTokensBosStripped + kMcard3BosStripTokensSaved);

inline constexpr uint64_t kMcard3K4V2PayloadBytes    = uint64_t{kMcard3TotalTokensBosStripped} * kMcard3BytesPerTokK4V2;     // 66,908,160 B
inline constexpr uint64_t kMcard3IdxInt4PayloadBytes = uint64_t{kMcard3TotalTokensBosStripped} * kMcard3DsaLayers * kMcard3IdxInt4BytesPerTokLayer; // 20,072,448 B
inline constexpr uint64_t kMcard3Wbalsa38TotalBytes  = uint64_t{kMcard3TotalTokensBosStripped} * kMcard3BytesPerTokWbalsa38; // 77,501,952 B
inline constexpr uint64_t kMcard3XtxStrideTotalBytes = uint64_t{kMcard3TotalTokensBosStripped} * kMcard3BytesPerTokXtxStride; // 71,368,704 B
inline constexpr uint64_t kMcard3Spec5kTotalBytes    = uint64_t{kMcard3TotalTokensBosStripped} * kMcard3BytesPerTokSpec5k;   // 178,421,760 B
inline constexpr uint64_t kMcard3Spec6kTotalBytes    = uint64_t{kMcard3TotalTokensBosStripped} * kMcard3BytesPerTokSpec6k;   // 214,106,112 B
inline constexpr uint64_t kMcard3TotalPayloadBytes   = kMcard3K4V2PayloadBytes + kMcard3IdxInt4PayloadBytes;                // 86,980,608 B (82.9512 MiB)
inline constexpr uint64_t kNmmc3DescTable450Bytes    = uint64_t{kMcard3Count} * kNmmc3DescBytes;                             // 28,800 B
inline constexpr uint64_t kNmmc3Pack450TotalBytes    = kNmmc3HeaderBytes + kNmmc3DescTable450Bytes + kMcard3TotalPayloadBytes; // 87,009,664 B

static_assert(kMcard3K4V2PayloadBytes == 66908160ull);
static_assert(kMcard3IdxInt4PayloadBytes == 20072448ull);
static_assert(kMcard3TotalPayloadBytes == 86980608ull, "450 BOS-stripped MemCards = 82.9512 MiB exact");
static_assert(kMcard3Wbalsa38TotalBytes == 77501952ull);
static_assert(kMcard3XtxStrideTotalBytes == 71368704ull);
static_assert(kMcard3Spec5kTotalBytes == 178421760ull);
static_assert(kMcard3Spec6kTotalBytes == 214106112ull);
static_assert(kNmmc3DescTable450Bytes == 28800ull);
static_assert(kNmmc3Pack450TotalBytes == 87009664ull);

// Defect D6, BOS-strip, EDEN, Tokenizer, & GDP-H3 invariants
inline constexpr uint32_t kMcard3MaxActiveCards       = 3u;
inline constexpr uint32_t kMcard3DefaultQuotaPerCard  = 256u;
inline constexpr uint32_t kMcard3MaxKCardQuota        = 768u;
inline constexpr uint32_t kMcard3KLiveDefault         = 2048u;
inline constexpr float    kMcard3EtaMin               = 0.0f;
inline constexpr float    kMcard3EtaMax               = 2.0f;
inline constexpr uint32_t kMcard3BosTokenId           = 1u;
inline constexpr uint32_t kMcard3EosTokenId           = 2u;
inline constexpr uint32_t kMcard3ToolCallsTokenId     = 9u;
inline constexpr uint32_t kMcard3ThinkOpenTokenId     = 34u;
inline constexpr uint32_t kMcard3ThinkCloseTokenId    = 35u;
inline constexpr uint32_t kMcard3TekkenVocabSize      = 147456u;
inline constexpr uint32_t kMcard3GdpH3Layers          = 32u;
inline constexpr uint64_t kMcard3GdpH3StateBf16Bytes  = 12582912ull;
inline constexpr uint64_t kMcard3GdpH3StateFp32Bytes  = 25165824ull;

inline constexpr uint64_t kMcard3EdenSeed  = hf::pro7_sidecar::kEdenDefaultSeed; // 0x4544454E5F4B5631ULL
inline constexpr uint32_t kMcard3EdenKey   = hf::pro7_sidecar::kEdenRoleKey;     // 0x4B455931u
inline constexpr uint32_t kMcard3EdenValue = hf::pro7_sidecar::kEdenRoleValue;   // 0x56414C31u

inline constexpr uint64_t nmmc3_displaced_pro7_tokens(uint64_t bank_bytes, uint64_t b_per_tok_x100) noexcept {
    // ceil(bank_bytes / (b_per_tok_x100 / 100)) = ceil(bank_bytes * 100 / b_per_tok_x100)
    const unsigned __int128 num = static_cast<unsigned __int128>(bank_bytes) * 100u;
    return static_cast<uint64_t>((num + b_per_tok_x100 - 1u) / b_per_tok_x100);
}

struct alignas(64) Nmmc3Header {
    char     magic[8];                // [  0..  7] "NMMC3V01"
    uint32_t schema_version;          // [  8.. 11] 1
    uint32_t flags;                   // [ 12.. 15] kNmmc3Flag*
    uint32_t num_cards;               // [ 16.. 19] 450
    uint32_t total_tokens;            // [ 20.. 23] 34,848 (BOS-stripped)
    uint64_t kv_payload_bytes;        // [ 24.. 31] total_tokens * 8 * 240
    uint64_t idx_payload_bytes;       // [ 32.. 39] total_tokens * 8 * 72
    uint64_t eden_seed;               // [ 40.. 47] 0x4544454E5F4B5631ULL
    uint32_t dsa_layers;              // [ 48.. 51] 8
    uint32_t kv_bytes_per_tok_layer;  // [ 52.. 55] 240
    uint32_t idx_bytes_per_tok_layer; // [ 56.. 59] 72
    uint32_t max_card_tokens;         // [ 60.. 63] 141
    uint8_t  tekken_sha256[32];       // [ 64.. 95]
    uint8_t  params_sha256[32];       // [ 96..127]
    uint8_t  payload_sha256[32];      // [128..159]
    uint64_t payload_fnv1a64;         // [160..167]
    uint8_t  reserved[80];            // [168..247] must be 0
    uint64_t header_fnv1a64;          // [248..255] FNV-1a-64 over bytes [0..247]
};
static_assert(sizeof(Nmmc3Header) == kNmmc3HeaderBytes && alignof(Nmmc3Header) == 64u);
static_assert(offsetof(Nmmc3Header, header_fnv1a64) == 248u);
static_assert(std::is_trivially_copyable_v<Nmmc3Header> && std::is_trivially_destructible_v<Nmmc3Header>);

struct alignas(64) Nmmc3CardDesc {
    uint64_t card_id_hash64;          // [ 0.. 7] sorted strictly ascending
    uint32_t tok_offset;              // [ 8..11]
    uint16_t tok_len;                 // [12..13] BOS-stripped length in [1, max_card_tokens]
    uint8_t  pinned_hot;              // [14] 0 or 1
    uint8_t  flags;                   // [15] kNmmc3CardFlag*
    float    beta_topk;               // [16..19] NNLS log-mass prior
    float    default_eta;             // [20..23] [0.0, 2.0]
    uint64_t content_sha256_prefix64; // [24..31]
    float    authority;               // [32..35] [0.0, 1.0]
    float    confidence;              // [36..39] [0.0, 1.0]
    uint32_t source_store_id;         // [40..43] 0..4
    uint32_t reserved0;               // [44..47] must be 0
    uint64_t reserved1[2];            // [48..63] must be 0
};
static_assert(sizeof(Nmmc3CardDesc) == kNmmc3DescBytes && alignof(Nmmc3CardDesc) == 64u);
static_assert(std::is_trivially_copyable_v<Nmmc3CardDesc> && std::is_trivially_destructible_v<Nmmc3CardDesc>);

namespace detail {

inline constexpr uint64_t fnv1a64(const uint8_t* p, size_t n) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= uint64_t{p[i]};
        h *= 1099511628211ULL;
    }
    return h;
}

inline constexpr uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

inline std::array<uint8_t, 32> sha256_bytes(const uint8_t* data, size_t len) noexcept {
    static constexpr uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u,
    };
    uint32_t h[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u,
    };
    auto compress = [&](const uint8_t blk[64]) noexcept {
        uint32_t w[64];
        for (size_t i = 0; i < 16u; ++i) {
            w[i] = (uint32_t{blk[i * 4u + 0u]} << 24)
                 | (uint32_t{blk[i * 4u + 1u]} << 16)
                 | (uint32_t{blk[i * 4u + 2u]} <<  8)
                 |  uint32_t{blk[i * 4u + 3u]};
        }
        for (size_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 = rotr32(w[i - 15u], 7u) ^ rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3);
            const uint32_t s1 = rotr32(w[i - 2u], 17u) ^ rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (size_t i = 0; i < 64u; ++i) {
            const uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };

    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ull;
    size_t pos = 0u;
    while (pos + 64u <= len) {
        compress(data + pos);
        pos += 64u;
    }
    uint8_t tail[128]{};
    const size_t rem = len - pos;
    if (rem > 0u) std::memcpy(tail, data + pos, rem);
    tail[rem] = 0x80u;
    const size_t pad_blocks = (rem + 1u > 56u) ? 2u : 1u;
    const size_t total_tail = pad_blocks * 64u;
    for (int i = 0; i < 8; ++i) {
        tail[total_tail - 8u + static_cast<size_t>(i)] =
            static_cast<uint8_t>((bit_len >> (56 - i * 8)) & 0xFFu);
    }
    compress(tail);
    if (pad_blocks == 2u) compress(tail + 64u);

    std::array<uint8_t, 32> out{};
    for (size_t i = 0; i < 8u; ++i) {
        out[i * 4u + 0u] = static_cast<uint8_t>((h[i] >> 24) & 0xFFu);
        out[i * 4u + 1u] = static_cast<uint8_t>((h[i] >> 16) & 0xFFu);
        out[i * 4u + 2u] = static_cast<uint8_t>((h[i] >>  8) & 0xFFu);
        out[i * 4u + 3u] = static_cast<uint8_t>( h[i]        & 0xFFu);
    }
    return out;
}

} // namespace detail

inline void seal_nmmc3_header(Nmmc3Header& h, const uint8_t* payload, size_t payload_len) noexcept {
    std::memcpy(h.magic, kNmmc3Magic, 8u);
    h.schema_version = kNmmc3SchemaVersion;
    std::memset(h.reserved, 0, sizeof(h.reserved));
    h.payload_fnv1a64 = detail::fnv1a64(payload, payload_len);
    const auto sha = detail::sha256_bytes(payload, payload_len);
    std::memcpy(h.payload_sha256, sha.data(), 32u);
    uint8_t hdr_bytes[kNmmc3HeaderBytes]{};
    std::memcpy(hdr_bytes, &h, kNmmc3HeaderBytes);
    h.header_fnv1a64 = detail::fnv1a64(hdr_bytes, 248u);
}

struct Nmmc3ValidationReport {
    bool ok = false;
    uint32_t num_cards = 0u;
    uint32_t total_tokens = 0u;
    uint32_t pinned_hot_count = 0u;
    uint64_t desc_table_offset = kNmmc3HeaderBytes;
    uint64_t kv_payload_offset = 0u;
    uint64_t idx_payload_offset = 0u;
    uint64_t total_bytes = 0u;
    std::string error;
};

inline bool validate_nmmc3_pack(
    const uint8_t* data,
    size_t len,
    Nmmc3ValidationReport& report,
    const std::array<uint8_t, 32>* expected_tekken_sha256 = nullptr,
    const std::array<uint8_t, 32>* expected_params_sha256 = nullptr)
{
    report = Nmmc3ValidationReport{};
    if (!data || len < kNmmc3HeaderBytes) {
        report.error = "NMMC3V01 buffer smaller than 256 B header";
        return false;
    }

    Nmmc3Header h{};
    std::memcpy(&h, data, kNmmc3HeaderBytes);

    if (std::memcmp(h.magic, kNmmc3Magic, 8u) != 0) {
        report.error = "NMMC3V01 bad magic";
        return false;
    }
    if (h.schema_version != kNmmc3SchemaVersion) {
        report.error = "NMMC3V01 unsupported schema_version";
        return false;
    }
    for (uint8_t b : h.reserved) {
        if (b != 0u) {
            report.error = "NMMC3V01 non-zero header reserved bytes";
            return false;
        }
    }
    if (h.header_fnv1a64 != detail::fnv1a64(data, 248u)) {
        report.error = "NMMC3V01 header checksum mismatch";
        return false;
    }
    const uint32_t req_flags = kNmmc3FlagBosStripped | kNmmc3FlagEdenK4V2 | kNmmc3FlagInt4Idx;
    if ((h.flags & req_flags) != req_flags) {
        report.error = "NMMC3V01 missing required flags (BOS-strip/EDEN-K4V2/INT4-Idx)";
        return false;
    }
    if (h.num_cards == 0u || h.total_tokens == 0u ||
        h.dsa_layers != kMcard3DsaLayers ||
        h.kv_bytes_per_tok_layer != kMcard3K4V2BytesPerTokLayer ||
        h.idx_bytes_per_tok_layer != kMcard3IdxInt4BytesPerTokLayer ||
        h.eden_seed != kMcard3EdenSeed ||
        h.max_card_tokens == 0u || h.max_card_tokens > kMcard3MaxCardTokens) {
        report.error = "NMMC3V01 geometry/EDEN header mismatch";
        return false;
    }
    if (expected_tekken_sha256 && std::memcmp(h.tekken_sha256, expected_tekken_sha256->data(), 32u) != 0) {
        report.error = "NMMC3V01 tekken_sha256 mismatch";
        return false;
    }
    if (expected_params_sha256 && std::memcmp(h.params_sha256, expected_params_sha256->data(), 32u) != 0) {
        report.error = "NMMC3V01 params_sha256 mismatch";
        return false;
    }

    const unsigned __int128 desc_b = static_cast<unsigned __int128>(h.num_cards) * kNmmc3DescBytes;
    const unsigned __int128 kv_b   = static_cast<unsigned __int128>(h.total_tokens) * h.dsa_layers * h.kv_bytes_per_tok_layer;
    const unsigned __int128 idx_b  = static_cast<unsigned __int128>(h.total_tokens) * h.dsa_layers * h.idx_bytes_per_tok_layer;
    if (h.kv_payload_bytes != kv_b || h.idx_payload_bytes != idx_b) {
        report.error = "NMMC3V01 payload size mismatch against token count";
        return false;
    }
    const unsigned __int128 total_b = kNmmc3HeaderBytes + desc_b + kv_b + idx_b;
    if (total_b != static_cast<unsigned __int128>(len)) {
        report.error = "NMMC3V01 total file length mismatch";
        return false;
    }

    const uint64_t desc_off = kNmmc3HeaderBytes;
    const uint64_t kv_off = desc_off + static_cast<uint64_t>(desc_b);
    const uint64_t idx_off = kv_off + static_cast<uint64_t>(kv_b);

    uint64_t prev_hash = 0u;
    uint32_t tok_cursor = 0u;
    uint32_t pinned = 0u;
    for (uint32_t i = 0; i < h.num_cards; ++i) {
        Nmmc3CardDesc d{};
        std::memcpy(&d, data + desc_off + static_cast<size_t>(i) * kNmmc3DescBytes, kNmmc3DescBytes);
        if (i > 0u && d.card_id_hash64 <= prev_hash) {
            report.error = "NMMC3V01 descriptor table not strictly sorted by card_id_hash64";
            return false;
        }
        prev_hash = d.card_id_hash64;
        if (d.tok_offset != tok_cursor || d.tok_len == 0u || d.tok_len > h.max_card_tokens) {
            report.error = "NMMC3V01 descriptor token span invalid/non-contiguous";
            return false;
        }
        tok_cursor += d.tok_len;
        if (d.pinned_hot > 1u ||
            (d.flags & (kNmmc3CardFlagBosStripped | kNmmc3CardFlagValid)) != (kNmmc3CardFlagBosStripped | kNmmc3CardFlagValid) ||
            !std::isfinite(d.beta_topk) ||
            !std::isfinite(d.default_eta) || d.default_eta < kMcard3EtaMin || d.default_eta > kMcard3EtaMax ||
            !std::isfinite(d.authority) || d.authority < 0.0f || d.authority > 1.0f ||
            !std::isfinite(d.confidence) || d.confidence < 0.0f || d.confidence > 1.0f ||
            d.source_store_id > 4u ||
            d.reserved0 != 0u || d.reserved1[0] != 0u || d.reserved1[1] != 0u) {
            report.error = "NMMC3V01 invalid card descriptor fields";
            return false;
        }
        pinned += d.pinned_hot;
    }
    if (tok_cursor != h.total_tokens) {
        report.error = "NMMC3V01 descriptor token sum != header.total_tokens";
        return false;
    }

    const uint8_t* payload_ptr = data + kv_off;
    const size_t payload_len = static_cast<size_t>(kv_b + idx_b);
    if (h.payload_fnv1a64 != detail::fnv1a64(payload_ptr, payload_len)) {
        report.error = "NMMC3V01 payload FNV-1a-64 mismatch";
        return false;
    }
    const auto got_sha = detail::sha256_bytes(payload_ptr, payload_len);
    if (std::memcmp(h.payload_sha256, got_sha.data(), 32u) != 0) {
        report.error = "NMMC3V01 payload SHA-256 mismatch";
        return false;
    }

    report.ok = true;
    report.num_cards = h.num_cards;
    report.total_tokens = h.total_tokens;
    report.pinned_hot_count = pinned;
    report.desc_table_offset = desc_off;
    report.kv_payload_offset = kv_off;
    report.idx_payload_offset = idx_off;
    report.total_bytes = static_cast<uint64_t>(total_b);
    return true;
}

// Binary search lookup in a validated descriptor table (zero UB via memcpy).
inline bool nmmc3_lookup_card(
    const uint8_t* desc_table,
    uint32_t num_cards,
    uint64_t card_id_hash64,
    Nmmc3CardDesc& out) noexcept
{
    if (!desc_table || num_cards == 0u) return false;
    uint32_t lo = 0u, hi = num_cards;
    while (lo < hi) {
        const uint32_t mid = lo + (hi - lo) / 2u;
        Nmmc3CardDesc cur{};
        std::memcpy(&cur, desc_table + static_cast<size_t>(mid) * kNmmc3DescBytes, kNmmc3DescBytes);
        if (cur.card_id_hash64 == card_id_hash64) {
            out = cur;
            return true;
        }
        if (cur.card_id_hash64 < card_id_hash64) lo = mid + 1u;
        else hi = mid;
    }
    return false;
}

} // namespace hf::pro7_brain
