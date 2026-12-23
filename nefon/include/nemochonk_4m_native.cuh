#pragma once

// ============================================================================
// Block 6A: 4M+ Native Engine Profile (RQ-BALSA-28, M=1..11 Wave32 Register
//           Scorer + Union Bitset, Compact 18 B Fallback, & ROCm/hip#3887
//           1-Level Hot-Slot Pointer Indirection)
// ----------------------------------------------------------------------------
// Target: AMD RDNA3 RX 7900 XTX (gfx1100), 96 CUs, Wave32, 24 GB VRAM +
//         47 GiB WSL2 DDR5.
//
// Design & Safety Guarantees:
//   - Self-contained pure-FP32 __host__ __device__ math (zero #include of
//     nemochonk_wbalsa.hpp in device pass — avoids Clang 22 std::memcpy /
//     __forceinline__ device-pass rejection).
//   - ABI-identical to hf::nemochonk::wbalsa::RqBalsa28Row (28 B).
//   - Opus P2 #4 rule: ANY vaulted RQ-BALSA-28 (or RQ-BALSA-18) row evaluated
//     WITHOUT an exact tail supplied returns +inf as its certified upper bound
//     (and -inf as lower bound), guaranteeing 0 false negatives.
//   - Zero hipCUB, strictly width-32 shuffles ONLY (ROCm #6384 safe).
//   - Zero post-barrier LDS races (LLVM #207883 safe).
//   - Zero unaligned pointer casts / strict-aliasing UB (all loads/stores via
//     m4_memcpy).
//   - Zero FP64 instructions on GPU; 100% HIP-graph-capture safe (no host sync,
//     no device alloc, _dpos / _dlen / d_active_slot_idx indirect variants).
//   - Opt-in feature gates (MEGASLOT_* takes precedence over NEFON_* via
//     hf::env::get(), default 0):
//       * NEFON_DSA_RQBALSA_4M      (default 0)
//       * NEFON_HOT_SLOTS_INDIRECT  (default 0)
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__HIPCC__)
#  include <hip/hip_runtime.h>
#  define M4_STREAM hipStream_t
#  define M4_ERROR  hipError_t
#  define M4_HD     __host__ __device__
#  define M4_INLINE __forceinline__
#elif defined(__CUDACC__)
#  include <cuda_runtime.h>
#  define M4_STREAM cudaStream_t
#  define M4_ERROR  cudaError_t
#  define M4_HD     __host__ __device__
#  define M4_INLINE __forceinline__
#else
#  define M4_STREAM void*
#  define M4_ERROR  int
#  define M4_HD
#  define M4_INLINE inline
#endif

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#  include "env_compat.hpp"
#  include <cctype>
#  include <cstdlib>
#endif

namespace hf {
namespace nemochonk {
namespace m4_native {

// ----------------------------------------------------------------------------
// Core v6 Hardware, Model & Layout Constants
// ----------------------------------------------------------------------------

inline constexpr int      kM4Heads                  = 4;
inline constexpr int      kM4Dim                    = 128;
inline constexpr int      kM4PrefixDim32            = 32;
inline constexpr int      kM4MidDim64               = 64;
inline constexpr int      kM4TailDim32              = 32;
inline constexpr int      kM4VramScanDim96          = 96; // dims [0..95] scored in VRAM
inline constexpr int      kM4TailDim96              = 96; // dims [32..127] stored in RQTail64Row
inline constexpr int      kM4MaxVerifyM             = 11; // dedicated M=1..11 register scorer
inline constexpr int      kM4WaveSize               = 32;
inline constexpr int      kM4BlockThreads           = 256;
inline constexpr int      kM4MaxHotSlots            = 16; // matches nemochonk_session_scheduler.hpp
inline constexpr int      kM4AngularBuckets         = 1024;
inline constexpr int      kM4DefaultBucketChunkSize = 65536;
inline constexpr float    kM4Fp8E4M3FnMax           = 448.0f;
inline constexpr float    kM4Fp16MaxFinite          = 65504.0f;
inline constexpr float    kM4InvSqrt32              = 0.17677669529663689f; // 1 / sqrt(32)
inline constexpr float    kM4InvSqrt64              = 0.125f;               // exact 2^-3 = 1 / sqrt(64)

inline constexpr uint16_t kM4RqBalsaVaultBit        = 0x8000u; // bit 15 of tail_norm_fp16
inline constexpr uint16_t kM4RqTailFlagVault        = 1u << 0;
inline constexpr uint16_t kM4RqTailFlagZero         = 1u << 1;
inline constexpr uint16_t kM4RqTailFlagOverflow     = 1u << 2;

inline constexpr uint8_t  kM4Rq18FlagOverflow       = 1u << 0;
inline constexpr uint8_t  kM4Rq18FlagOodVault       = 1u << 1;
inline constexpr uint8_t  kM4Rq18FlagTailZero       = 1u << 2;

inline constexpr int32_t  kM4HotSlotFlagValid       = 1 << 0;
inline constexpr int32_t  kM4HotSlotFlagPinned4M    = 1 << 1;
inline constexpr int32_t  kM4HotSlotFlagToolWaitHot = 1 << 2;
inline constexpr int32_t  kM4HotSlotFlagGuest       = 1 << 3;

// Higham IEEE-754 binary32 rounding-error guard constants:
//   u = 2^-24 = 5.9604644775390625e-8
//   gamma_96  + gamma_128 + 2*u ~= 1.35e-5
//   3.0e-5f gives > 2.2x worst-case safety margin AND strictly dominates 4 * FLT_EPSILON (4.77e-7).
inline constexpr float    kM4DotErrFactor128        = 3.0e-5f;
// Exact subnormal rounding error bound for <= 128 terms: 128 * 2^-149.
inline constexpr float    kM4SubFloor128            = 1.793662034335766e-43f;
// Higham norm-inversion margin for n = 96: 1 / ((1 - u) * sqrt(1 - gamma_97)) - 1 ~= 2.95e-6;
// 1.5e-5f provides > 5x conservative margin.
inline constexpr float    kM4NormMargin96           = 1.5e-5f;
// Higham summation slack for 4-head signed-ReLU sum (gamma_4 ~= 2.38e-7; > 4x margin).
inline constexpr float    kM4HeadSumSlack4          = 1.0e-6f;

// Core v6 exact byte-accounting constants
inline constexpr uint64_t kM4MiB                    = 1024ULL * 1024ULL;
inline constexpr uint64_t kM4GiB                    = 1024ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kM4TrunkDsaLayers         = 8ULL;
inline constexpr uint64_t kM4MtpDsaLayers           = 1ULL;
inline constexpr uint64_t kM4TotalDsaLayers         = kM4TrunkDsaLayers + kM4MtpDsaLayers; // 9
inline constexpr uint64_t kM4K4V2BytesPerTokLayer   = 240ULL; // K4V2 exact
inline constexpr uint64_t kM4K4V2BytesPerTok9L      = kM4TotalDsaLayers * kM4K4V2BytesPerTokLayer; // 2160 B/tok
inline constexpr uint64_t kM4GdpH3Layers            = 32ULL;
inline constexpr uint64_t kM4GdpSsmBytes            = 32ULL * 24ULL * 64ULL * 128ULL * 4ULL; // 25,165,824 B
inline constexpr uint64_t kM4GdpConvBytes           = 32ULL * 16896ULL * 3ULL * 4ULL;        //  6,488,064 B
inline constexpr uint64_t kM4GdpH3StateBytesPerSlot = kM4GdpSsmBytes + kM4GdpConvBytes;      // 31,653,888 B (~30.19 MiB)

// Proven Block-0 zero-copy K4V2 host-RAM limits
inline constexpr uint64_t kM4ZeroCopyMonolithicMax  = 10200547328ULL; // 9.500 GiB exact (9.5 * 1024^3)
inline constexpr uint64_t kM4ZeroCopySlabbedMax     = 10569916416ULL; // 9.844 GiB exact (9.844 * 1024^3 rounded down to MiB: 10080 MiB?)
// Exact 9.844 * 2^30 = 10,569,916,088.32 -> floor to 10,569,916,088 B (wait: 10080 MiB = 9.84375 GiB).
inline constexpr uint64_t kM4ZeroCopySlabbedExact   = 10080ULL * kM4MiB; // 9.84375 GiB = 10,569,646,080 B

// Preserved Core v6 fixed VRAM allocations (must NEVER be evicted by 4M+ index!)
inline constexpr uint64_t kM4FastMtpVramBytes       = 764ULL * kM4MiB;                       // 764.0 MiB
inline constexpr uint64_t kM4Slot012VramBytes       = (297ULL * kM4MiB) + (kM4MiB / 2ULL);   // 297.5 MiB
inline constexpr uint64_t kM4DecensorVramBytes      = 314573ULL;                             // ~0.3 MiB (ceil(0.3 * 2^20))
inline constexpr uint64_t kM4StreamIndexVramBytes   = 8ULL * kM4MiB;                         // 8.0 MiB
inline constexpr uint64_t kM4MinGuestScratchBytes   = 16ULL * kM4MiB;                        // 16.0 MiB
inline constexpr uint64_t kM4DefGuestScratchBytes   = 32ULL * kM4MiB;                        // 32.0 MiB

// Hardware ceilings
inline constexpr uint64_t kM4GpuTotalVramBytes      = 24ULL * kM4GiB; // RX 7900 XTX 24 GiB
inline constexpr uint64_t kM4HostDdr5BudgetBytes    = 47ULL * kM4GiB; // WSL2 47 GiB DDR5

// Sequence-length milestones
inline constexpr uint64_t kM4Seq1Mi                 = 1048576ULL; // 2^20
inline constexpr uint64_t kM4Seq4MDecimal           = 4000000ULL; // 4,000,000 (K4V2 9L = 8.047 GiB)
inline constexpr uint64_t kM4Seq4Mi                 = 4194304ULL; // 2^22      (K4V2 9L = 8.4375 GiB)
inline constexpr uint64_t kM4Seq8Mi                 = 8388608ULL; // 2^23      (K4V2 9L = 16.875 GiB)

// Exact row byte sizes
inline constexpr uint64_t kM4Rq28RowBytes           = 28ULL; // 224 B/tok across 8 trunk layers
inline constexpr uint64_t kM4Rq18RowBytes           = 18ULL; // 144 B/tok across 8 trunk layers
inline constexpr uint64_t kM4Vault54RowBytes        = 54ULL; // 48 B INT4 [32..127] + 6 B (3x FP16 scales)
inline constexpr uint64_t kM4PageBucket68Bytes      = 68ULL; // 1,024 buckets / 64K chunk
inline constexpr uint64_t kM4Tail64RowBytes         = 64ULL; // 1 CPU/PCIe cache line per tok/layer
inline constexpr float    kM4DefaultVaultFrac       = 0.02f; // 2% OOD Vault target

// ----------------------------------------------------------------------------
// Opt-In Feature Gates (MEGASLOT_* > NEFON_* via hf::env::get(), default 0)
// ----------------------------------------------------------------------------

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
inline bool parse_4m_bool_env(const char* raw, bool default_val) noexcept {
    if (raw == nullptr || raw[0] == '\0') {
        return default_val;
    }
    auto eq_ci = [](const char* a, const char* b) noexcept {
        while (*a && *b) {
            const unsigned char ca = static_cast<unsigned char>(*a++);
            const unsigned char cb = static_cast<unsigned char>(*b++);
            if (std::tolower(ca) != std::tolower(cb)) return false;
        }
        return (*a == '\0' && *b == '\0');
    };
    if (eq_ci(raw, "0") || eq_ci(raw, "off") || eq_ci(raw, "false") || eq_ci(raw, "no")) {
        return false;
    }
    if (eq_ci(raw, "1") || eq_ci(raw, "on") || eq_ci(raw, "true") || eq_ci(raw, "yes")) {
        return true;
    }
    return std::atoi(raw) != 0;
}

inline bool rqbalsa_4m_enabled_from_env() noexcept {
    // MEGASLOT_DSA_RQBALSA_4M overrides NEFON_DSA_RQBALSA_4M via hf::env::get().
    return parse_4m_bool_env(hf::env::get("NEFON_DSA_RQBALSA_4M"), false);
}

inline bool rqbalsa_4m_enabled_cached() noexcept {
    static const bool enabled = rqbalsa_4m_enabled_from_env();
    return enabled;
}

inline bool hot_slots_indirect_enabled_from_env() noexcept {
    // MEGASLOT_HOT_SLOTS_INDIRECT overrides NEFON_HOT_SLOTS_INDIRECT via hf::env::get().
    return parse_4m_bool_env(hf::env::get("NEFON_HOT_SLOTS_INDIRECT"), false);
}

inline bool hot_slots_indirect_enabled_cached() noexcept {
    static const bool enabled = hot_slots_indirect_enabled_from_env();
    return enabled;
}
#endif

// ----------------------------------------------------------------------------
// ABI-Identical Packed Data Layouts
// ----------------------------------------------------------------------------

// ABI-identical to hf::nemochonk::wbalsa::RqBalsa28Row (28 B/tok/layer).
//   - prefix_i4[16]: dims [0..31] INT4 group-32 mid-riser (even [3:0], odd [7:4])
//   - prefix_sc:     FP16 RN scale for dims [0..31]
//   - tail_norm_fp16: bit 15 = kM4RqBalsaVaultBit; bits [14:0] = positive FP16-ceil r_k
//                     covering sqrt(||k_hat[32..95] - +/-alpha_m||^2 + ||k_hat[96..127]||^2)
//   - sketch_bits[8]: 64 x 1-bit RaBitQ sign mask on dims [32..95]
struct RqBalsa28Row {
    uint8_t  prefix_i4[16];
    uint16_t prefix_sc;
    uint16_t tail_norm_fp16;
    uint8_t  sketch_bits[8];
};
static_assert(sizeof(RqBalsa28Row) == 28, "RqBalsa28Row must be exactly 28 bytes");
static_assert(offsetof(RqBalsa28Row, prefix_i4) == 0, "RqBalsa28Row::prefix_i4 offset mismatch");
static_assert(offsetof(RqBalsa28Row, prefix_sc) == 16, "RqBalsa28Row::prefix_sc offset mismatch");
static_assert(offsetof(RqBalsa28Row, tail_norm_fp16) == 18, "RqBalsa28Row::tail_norm_fp16 offset mismatch");
static_assert(offsetof(RqBalsa28Row, sketch_bits) == 20, "RqBalsa28Row::sketch_bits offset mismatch");

// Compact 18 B/tok/layer fallback profile (144 B/tok across 8 trunk layers = 576 MiB @ 4Mi).
// Uses OCP FP8 E4M3FN ceil (roundTowardPositive) for residual tail norm r_k.
//   - prefix_i4[8]: dims [0..15] INT4 mid-riser (uses group-16 local scale in prefix_sc)
//   - prefix_sc:    FP16 RN scale for dims [0..15]
//   - sketch_bits[6]: 48 x 1-bit RaBitQ sign mask on dims [16..63]
//   - tail_norm_fp8: OCP FP8 E4M3FN ceil of ||[k_hat[16..63] - +/-alpha_m; k_hat[64..127]]||_2
//   - flags:        bit 0 overflow (+inf), bit 1 OOD vault (+inf w/o exact tail), bit 2 zero tail
struct RqBalsa18Row {
    uint8_t  prefix_i4[8];
    uint16_t prefix_sc;
    uint8_t  sketch_bits[6];
    uint8_t  tail_norm_fp8;
    uint8_t  flags;
};
static_assert(sizeof(RqBalsa18Row) == 18, "RqBalsa18Row must be exactly 18 bytes");

// Exact 54 B OOD Vault payload (2% of keys * 8L * 54 B = 8.64 MiB @ 1Mi, 34.56 MiB @ 4Mi).
struct RqVaultRow54 {
    uint8_t  tail_i4[48]; // dims [32..127] = 3x group-32 INT4 mid-riser
    uint16_t tail_sc[3];  // 3x FP16 RN scales for [32..63], [64..95], [96..127]
};
static_assert(sizeof(RqVaultRow54) == 54, "RqVaultRow54 must be exactly 54 bytes");

// Exact 64 B cache-line-aligned Host-RAM tail row for zero-loss union refinement.
// First 54 bytes match RqVaultRow54 byte-for-byte.
struct alignas(64) RQTail64Row {
    uint8_t  tail_i4[48];   // [0..47]  exact INT4 dims [32..127] (3x group-32 mid-riser)
    uint16_t tail_sc[3];    // [48..53] FP16 scales for groups [32..63], [64..95], [96..127]
    uint16_t flags;         // [54..55] kM4RqTailFlag*
    float    rk_exact_f32;  // [56..59] upper-bounded dequantized residual norm r_k (diagnostic)
    uint32_t token_pos_tag; // [60..63] optional slot/token tag for stale-read checks
};
static_assert(sizeof(RQTail64Row) == 64, "RQTail64Row must be exactly 64 bytes");
static_assert(alignof(RQTail64Row) == 64, "RQTail64Row must be 64-byte aligned");

// ABI-identical to hf::nemochonk::wbalsa::PageBalsaBucket68 (68 B/bucket).
struct PageBalsaBucket68 {
    uint8_t  center_p_fp8[64];
    uint16_t radius_p_fp16;
    uint16_t max_tail_fp16;
};
static_assert(sizeof(PageBalsaBucket68) == 68, "PageBalsaBucket68 must be exactly 68 bytes");

// Device threshold record per verify row m in [0..M).
struct alignas(16) M4GvrThreshold {
    float    tau_score;
    uint32_t tau_key;
    int32_t  tau_idx;
    int32_t  active; // 1 iff threshold is active; 0 => accept all valid keys
};
static_assert(sizeof(M4GvrThreshold) == 16, "M4GvrThreshold must be 16 bytes");

// Device union-filter state (caller zeros before launch via hipMemsetAsync).
struct alignas(16) M4UnionFilterState {
    int32_t survivor_count; // total unique keys passing ANY m in [0..M) (capped vs overflow)
    int32_t overflow_flag;  // 1 if survivor_count exceeded max_survivors (forces exact full scan!)
    int32_t vault_seen;     // optional diagnostic count of OOD vault keys encountered
    int32_t pad;
};
static_assert(sizeof(M4UnionFilterState) == 16, "M4UnionFilterState must be 16 bytes");

struct M4PackParams {
    float    alpha_m           = 0.0f;  // calibrated 1-bit RaBitQ scalar on dims [32..95]
    float    vault_threshold   = 0.0f;  // >0 => set bit 15 if r_k > vault_threshold
    bool     vault_use_tail32  = false; // if true, compare tail32 norm vs vault_threshold; else full r_k
    uint64_t rwht_seed_p       = 0x9E3779B97F4A7C15ULL; // prefix [0..31] R-WHT-32
    uint64_t rwht_seed_m       = 0xBF58476D1CE4E5B9ULL; // middle [32..95] R-WHT-64
    uint64_t rwht_seed_t       = 0x94D049BB133111EBULL; // tail   [96..127] R-WHT-32
};

struct M4FilterParams {
    float    alpha_m           = 0.0f;
    int32_t  max_survivors     = 0;
    int32_t  buckets_per_chunk = kM4AngularBuckets;         // 1024
    int32_t  bucket_chunk_size = kM4DefaultBucketChunkSize; // 65536 (<=0 => flat global bucket IDs)
};

// ----------------------------------------------------------------------------
// ROCm/hip#3887 1-Level Device Pointer Indirection Tables
// ----------------------------------------------------------------------------

struct alignas(64) DeviceHotSlotEntry {
    void*    kv_base;      // indirect K4V2 base pointer for this slot
    void*    idx_base;     // indirect VRAM indexer base pointer for this slot
    void*    tail_base;    // optional Host-RAM RQTail64Row* base pointer
    float*   gdp_state;    // 32L GDP-H3 SSM state pointer (24.000 MiB FP32)
    float*   gdp_conv;     // 32L GDP-H3 Conv state pointer (6.1875 MiB FP32)
    int32_t  seq_len;      // active sequence length for this slot
    int32_t  active_flags; // kM4HotSlotFlag*
    uint64_t generation;   // bumped on every rebind/release to reject stale handles
    uint64_t pad;
};
static_assert(sizeof(DeviceHotSlotEntry) == 64, "DeviceHotSlotEntry must be 64 bytes");

struct alignas(64) DeviceHotSlotTable {
    DeviceHotSlotEntry slots[kM4MaxHotSlots];
};
static_assert(sizeof(DeviceHotSlotTable) == 1024, "DeviceHotSlotTable must be 1024 bytes");

struct alignas(64) DeviceActiveSlotPointers {
    void*    kv_base;      //  8 B (0)
    void*    idx_base;     //  8 B (8)
    void*    tail_base;    //  8 B (16)
    float*   gdp_state;    //  8 B (24)
    float*   gdp_conv;     //  8 B (32)
    int32_t  slot_id;      //  4 B (40)
    int32_t  seq_len;      //  4 B (44)
    int32_t  valid;        //  4 B (48) iff resolved cleanly
    int32_t  stale_error;  //  4 B (52) iff OOB slot_id, invalid slot, or generation mismatch
    uint64_t generation;   //  8 B (56)
};
static_assert(sizeof(DeviceActiveSlotPointers) == 64, "DeviceActiveSlotPointers must be 64 bytes");

// ----------------------------------------------------------------------------
// 4M+ Native VRAM & DDR5 Budget Planner (Exact Byte Accounting)
// ----------------------------------------------------------------------------

enum class FourMProfile : uint8_t {
    DoesNotFit       = 0,
    RqBalsa28        = 1, // primary 28 B/tok/layer (224 B/tok @ 8L)
    RqBalsa18Compact = 2, // compact fallback 18 B/tok/layer (144 B/tok @ 8L)
};

inline const char* four_m_profile_name(FourMProfile p) noexcept {
    switch (p) {
        case FourMProfile::DoesNotFit:       return "DOES_NOT_FIT";
        case FourMProfile::RqBalsa28:        return "RQ_BALSA_28";
        case FourMProfile::RqBalsa18Compact: return "RQ_BALSA_18_COMPACT";
    }
    return "UNKNOWN";
}

struct FourMBudgetRequest {
    uint64_t seq_len               = kM4Seq4Mi;
    uint64_t available_vram_bytes  = 4ULL * kM4GiB; // headroom after model weights + activations
    uint64_t ddr5_budget_bytes     = kM4HostDdr5BudgetBytes;
    uint64_t guest_scratch_bytes   = kM4DefGuestScratchBytes; // clamped to [16 MiB, 32 MiB] if 0->32 MiB
    uint64_t hot_slots             = 8ULL;                    // 1..16 DDR5 hot-resident GDP-H3 slots
    float    ood_vault_frac        = kM4DefaultVaultFrac;     // default 2%
    uint32_t max_verify_m          = kM4MaxVerifyM;           // 1..11
    uint64_t max_survivors_cap     = 65536ULL;                // compacted U_surv buffer capacity
    bool     allow_18b_fallback    = true;
    bool     require_zero_copy_kv  = false; // if true, require K4V2 9L <= slabbed 9.844 GiB
    bool     include_tail64_ddr5   = true;
    bool     include_page_balsa    = true;
};

struct FourMBudgetPlan {
    bool         fits_24gb                    = false;
    bool         fits_ddr5                    = false;
    bool         fits_zero_copy_monolithic    = false;
    bool         fits_zero_copy_slabbed       = false;
    bool         preserves_core_v6_fixed      = true;
    FourMProfile selected_profile             = FourMProfile::DoesNotFit;
    uint64_t     vram_bytes                   = 0;
    uint64_t     ddr5_bytes                   = 0;
    uint64_t     max_safe_seq_len             = 0;

    // Exact line-item VRAM breakdown
    uint64_t     idx_vram_bytes               = 0;
    uint64_t     ood_vault_vram_bytes         = 0;
    uint64_t     page_balsa_vram_bytes        = 0;
    uint64_t     union_bitset_vram_bytes      = 0;
    uint64_t     survivor_scratch_vram_bytes  = 0;
    uint64_t     fast_mtp_vram_bytes          = 0;
    uint64_t     slot012_vram_bytes           = 0;
    uint64_t     decensor_vram_bytes          = 0;
    uint64_t     stream_index_vram_bytes      = 0;
    uint64_t     guest_scratch_vram_bytes     = 0;
    uint64_t     preserved_fixed_vram_bytes   = 0;

    // Exact line-item DDR5 breakdown
    uint64_t     k4v2_9l_ddr5_bytes           = 0;
    uint64_t     tail64_8l_ddr5_bytes         = 0;
    uint64_t     hot_slots_gdp_ddr5_bytes     = 0;
    uint64_t     ood_vault_rows_per_layer     = 0;
    uint64_t     page_balsa_chunks            = 0;
};

inline bool m4_mul_overflow(uint64_t a, uint64_t b, uint64_t* out) noexcept {
    if (a != 0ULL && b > std::numeric_limits<uint64_t>::max() / a) {
        return true;
    }
    *out = a * b;
    return false;
}

inline bool m4_add_overflow(uint64_t a, uint64_t b, uint64_t* out) noexcept {
    if (std::numeric_limits<uint64_t>::max() - a < b) {
        return true;
    }
    *out = a + b;
    return false;
}

inline bool m4_compute_profile_bytes(
    uint64_t seq_len,
    uint64_t row_bytes,
    const FourMBudgetRequest& req,
    FourMBudgetPlan* out) noexcept
{
    FourMBudgetPlan p;
    const uint64_t guest_bytes = (req.guest_scratch_bytes == 0ULL)
        ? kM4DefGuestScratchBytes
        : std::clamp(req.guest_scratch_bytes, kM4MinGuestScratchBytes, kM4DefGuestScratchBytes);
    const uint64_t n_slots = std::clamp<uint64_t>(req.hot_slots, 1ULL, static_cast<uint64_t>(kM4MaxHotSlots));
    const float vfrac = std::clamp(req.ood_vault_frac, 0.0f, 1.0f);
    const uint64_t n_vault_per_l = (seq_len > 0ULL && vfrac > 0.0f)
        ? static_cast<uint64_t>(std::ceil(static_cast<double>(seq_len) * static_cast<double>(vfrac)))
        : 0ULL;
    const uint64_t chunks = (seq_len > 0ULL)
        ? ((seq_len + static_cast<uint64_t>(kM4DefaultBucketChunkSize) - 1ULL) /
           static_cast<uint64_t>(kM4DefaultBucketChunkSize))
        : 0ULL;
    const uint64_t bitset_words = (seq_len > 0ULL) ? ((seq_len + 31ULL) / 32ULL) : 0ULL;
    const uint64_t verify_m = std::clamp<uint64_t>(req.max_verify_m, 1ULL, static_cast<uint64_t>(kM4MaxVerifyM));

    // Preserved Core v6 fixed VRAM allocations
    p.fast_mtp_vram_bytes     = kM4FastMtpVramBytes;
    p.slot012_vram_bytes      = kM4Slot012VramBytes;
    p.decensor_vram_bytes     = kM4DecensorVramBytes;
    p.stream_index_vram_bytes = kM4StreamIndexVramBytes;
    p.guest_scratch_vram_bytes = guest_bytes;
    p.preserved_fixed_vram_bytes =
        p.fast_mtp_vram_bytes +
        p.slot012_vram_bytes +
        p.decensor_vram_bytes +
        p.stream_index_vram_bytes +
        p.guest_scratch_vram_bytes;
    p.preserves_core_v6_fixed = true;

    uint64_t tmp = 0ULL;
    if (m4_mul_overflow(seq_len, kM4TrunkDsaLayers * row_bytes, &p.idx_vram_bytes)) return false;
    if (m4_mul_overflow(n_vault_per_l, kM4TrunkDsaLayers * kM4Vault54RowBytes, &p.ood_vault_vram_bytes)) return false;
    if (req.include_page_balsa) {
        if (m4_mul_overflow(chunks,
                            static_cast<uint64_t>(kM4AngularBuckets) * kM4PageBucket68Bytes * kM4TrunkDsaLayers,
                            &p.page_balsa_vram_bytes)) {
            return false;
        }
    }
    if (m4_mul_overflow(bitset_words, sizeof(uint32_t), &p.union_bitset_vram_bytes)) return false;
    // Compacted union indices + per-row refine scratch (scores + sortable keys + indices)
    const uint64_t surv_idx_bytes = req.max_survivors_cap * sizeof(int32_t);
    const uint64_t refine_out_bytes = verify_m * req.max_survivors_cap * (sizeof(uint32_t) + sizeof(int32_t) + sizeof(float));
    if (m4_add_overflow(surv_idx_bytes, refine_out_bytes, &p.survivor_scratch_vram_bytes)) return false;

    uint64_t vram_sum = p.preserved_fixed_vram_bytes;
    if (m4_add_overflow(vram_sum, p.idx_vram_bytes, &vram_sum)) return false;
    if (m4_add_overflow(vram_sum, p.ood_vault_vram_bytes, &vram_sum)) return false;
    if (m4_add_overflow(vram_sum, p.page_balsa_vram_bytes, &vram_sum)) return false;
    if (m4_add_overflow(vram_sum, p.union_bitset_vram_bytes, &vram_sum)) return false;
    if (m4_add_overflow(vram_sum, p.survivor_scratch_vram_bytes, &vram_sum)) return false;
    p.vram_bytes = vram_sum;

    if (m4_mul_overflow(seq_len, kM4K4V2BytesPerTok9L, &p.k4v2_9l_ddr5_bytes)) return false;
    if (req.include_tail64_ddr5) {
        if (m4_mul_overflow(seq_len, kM4TrunkDsaLayers * kM4Tail64RowBytes, &p.tail64_8l_ddr5_bytes)) return false;
    }
    if (m4_mul_overflow(n_slots, kM4GdpH3StateBytesPerSlot, &p.hot_slots_gdp_ddr5_bytes)) return false;

    if (m4_add_overflow(p.k4v2_9l_ddr5_bytes, p.tail64_8l_ddr5_bytes, &tmp)) return false;
    if (m4_add_overflow(tmp, p.hot_slots_gdp_ddr5_bytes, &p.ddr5_bytes)) return false;

    p.ood_vault_rows_per_layer  = n_vault_per_l;
    p.page_balsa_chunks         = chunks;
    p.fits_zero_copy_monolithic = (p.k4v2_9l_ddr5_bytes <= kM4ZeroCopyMonolithicMax);
    p.fits_zero_copy_slabbed    = (p.k4v2_9l_ddr5_bytes <= kM4ZeroCopySlabbedExact);
    p.fits_24gb = (p.vram_bytes <= req.available_vram_bytes) &&
                  (p.vram_bytes <= kM4GpuTotalVramBytes);
    p.fits_ddr5 = (p.ddr5_bytes <= req.ddr5_budget_bytes) &&
                  (!req.require_zero_copy_kv || p.fits_zero_copy_slabbed);

    *out = p;
    return true;
}

inline uint64_t m4_max_safe_seq_len_for_row_bytes(
    uint64_t row_bytes,
    const FourMBudgetRequest& req) noexcept
{
    // Binary search over [0, INT32_MAX] (no hardcoded 1,048,576 clamp — supports 1M, 4M, 8M, 16M+!).
    uint64_t lo = 0ULL;
    uint64_t hi = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
    FourMBudgetPlan probe;
    while (lo < hi) {
        const uint64_t mid = lo + (hi - lo + 1ULL) / 2ULL;
        const bool ok = m4_compute_profile_bytes(mid, row_bytes, req, &probe) &&
                        probe.fits_24gb && probe.fits_ddr5;
        if (ok) {
            lo = mid;
        } else {
            hi = mid - 1ULL;
        }
    }
    return lo;
}

inline FourMBudgetPlan plan_4m_native_budget(const FourMBudgetRequest& req) noexcept {
    FourMBudgetPlan p28;
    const bool ok28 = m4_compute_profile_bytes(req.seq_len, kM4Rq28RowBytes, req, &p28);
    if (ok28 && p28.fits_24gb && p28.fits_ddr5) {
        p28.selected_profile = FourMProfile::RqBalsa28;
        p28.max_safe_seq_len = m4_max_safe_seq_len_for_row_bytes(kM4Rq28RowBytes, req);
        return p28;
    }

    if (req.allow_18b_fallback) {
        FourMBudgetPlan p18;
        const bool ok18 = m4_compute_profile_bytes(req.seq_len, kM4Rq18RowBytes, req, &p18);
        if (ok18 && p18.fits_24gb && p18.fits_ddr5) {
            p18.selected_profile = FourMProfile::RqBalsa18Compact;
            p18.max_safe_seq_len = m4_max_safe_seq_len_for_row_bytes(kM4Rq18RowBytes, req);
            return p18;
        }
        p18.selected_profile = FourMProfile::DoesNotFit;
        p18.max_safe_seq_len = m4_max_safe_seq_len_for_row_bytes(kM4Rq18RowBytes, req);
        return p18;
    }

    p28.selected_profile = FourMProfile::DoesNotFit;
    p28.max_safe_seq_len = m4_max_safe_seq_len_for_row_bytes(kM4Rq28RowBytes, req);
    return p28;
}

// ----------------------------------------------------------------------------
// Pure-FP32 Unaligned-Safe Bit-Level Math (__host__ __device__, Zero FP64!)
// ----------------------------------------------------------------------------

M4_HD M4_INLINE void m4_memcpy(void* dst, const void* src, size_t n) noexcept {
#if defined(__clang__) || defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(dst, src, n);
#elif defined(__CUDA_ARCH__)
    memcpy(dst, src, n);
#else
    std::memcpy(dst, src, n);
#endif
}

M4_HD M4_INLINE uint32_t m4_f32_to_u32(float f) noexcept {
    uint32_t u = 0u;
    m4_memcpy(&u, &f, sizeof(uint32_t));
    return u;
}

M4_HD M4_INLINE float m4_u32_to_f32(uint32_t u) noexcept {
    float f = 0.0f;
    m4_memcpy(&f, &u, sizeof(float));
    return f;
}

M4_HD M4_INLINE bool m4_is_nan(float f) noexcept {
    return (m4_f32_to_u32(f) & 0x7FFFFFFFu) > 0x7F800000u;
}

M4_HD M4_INLINE bool m4_is_finite(float f) noexcept {
    return (m4_f32_to_u32(f) & 0x7F800000u) != 0x7F800000u;
}

M4_HD M4_INLINE float m4_abs_f32(float f) noexcept {
    return m4_u32_to_f32(m4_f32_to_u32(f) & 0x7FFFFFFFu);
}

M4_HD M4_INLINE float m4_fadd_rn(float a, float b) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

M4_HD M4_INLINE float m4_fsub_rn(float a, float b) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return __fsub_rn(a, b);
#else
    return a - b;
#endif
}

M4_HD M4_INLINE float m4_fmul_rn(float a, float b) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}

M4_HD M4_INLINE float m4_fma_rn(float a, float b, float c) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return __fmaf_rn(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

M4_HD M4_INLINE float m4_fsqrt_rn(float a) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return __fsqrt_rn(a);
#else
    return std::sqrt(a);
#endif
}

M4_HD M4_INLINE float m4_f32_next_up_nonneg(float x) noexcept {
    const uint32_t u = m4_f32_to_u32(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return m4_u32_to_f32(0x7F800000u);
    if ((u & 0x7FFFFFFFu) == 0u) return m4_u32_to_f32(0x00000001u);
    if (u >= 0x7F800000u) return m4_u32_to_f32(0x7F800000u);
    return m4_u32_to_f32(u + 1u);
}

M4_HD M4_INLINE float m4_f32_next_up(float x) noexcept {
    const uint32_t u = m4_f32_to_u32(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return m4_u32_to_f32(0x7F800000u);
    if ((u & 0x7FFFFFFFu) == 0u) return m4_u32_to_f32(0x00000001u);
    if ((u & 0x80000000u) == 0u) {
        return (u >= 0x7F800000u) ? m4_u32_to_f32(0x7F800000u) : m4_u32_to_f32(u + 1u);
    }
    return m4_u32_to_f32(u - 1u);
}

M4_HD M4_INLINE float m4_f32_next_down(float x) noexcept {
    const uint32_t u = m4_f32_to_u32(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return m4_u32_to_f32(0xFF800000u);
    if ((u & 0x7FFFFFFFu) == 0u) return m4_u32_to_f32(0x80000001u);
    if ((u & 0x80000000u) != 0u) {
        return (u >= 0xFF800000u) ? m4_u32_to_f32(0xFF800000u) : m4_u32_to_f32(u + 1u);
    }
    return m4_u32_to_f32(u - 1u);
}

M4_HD M4_INLINE uint32_t m4_f32_to_sortable_u32(float f) noexcept {
    uint32_t u = m4_f32_to_u32(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

M4_HD M4_INLINE uint16_t m4_f32_to_fp16_rn_bits(float f) noexcept {
    const uint32_t u     = m4_f32_to_u32(f);
    const uint16_t sign  = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;

    if (abs_u > 0x7F800000u) {
        return static_cast<uint16_t>(sign | 0x7E00u | ((abs_u >> 13) & 0x03FFu) | 1u);
    }
    if (abs_u >= 0x47800000u) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (abs_u < 0x38800000u) {
        if (abs_u <= 0x33000000u) return sign;
        const uint32_t exp   = (abs_u >> 23) & 0xFFu;
        const uint32_t mant  = (abs_u & 0x7FFFFFu) | 0x800000u;
        const uint32_t shift = 126u - exp;
        uint32_t sub         = mant >> shift;
        const uint32_t rem   = mant & ((1u << shift) - 1u);
        const uint32_t half  = 1u << (shift - 1u);
        if (rem > half || (rem == half && (sub & 1u) != 0u)) ++sub;
        return static_cast<uint16_t>(sign | sub);
    }
    uint32_t exp       = ((abs_u >> 23) & 0xFFu) - 112u;
    uint32_t mant      = (abs_u >> 13) & 0x3FFu;
    const uint32_t rem = abs_u & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u) != 0u)) {
        ++mant;
        if (mant == 0x400u) {
            mant = 0u;
            ++exp;
            if (exp >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (exp << 10) | mant);
}

M4_HD M4_INLINE float m4_fp16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t f_bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            f_bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 113u;
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x3FFu;
            f_bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        f_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        f_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return m4_u32_to_f32(f_bits);
}

M4_HD M4_INLINE uint16_t m4_f32_to_fp16_ceil_bits(float x) noexcept {
    if (m4_is_nan(x)) return 0x7E00u;
    if (x == 0.0f) return 0x0000u;
    if (x > kM4Fp16MaxFinite) return 0x7C00u;
    if (m4_f32_to_u32(x) == 0xFF800000u) return 0xFC00u;
    if (x < -kM4Fp16MaxFinite) return 0xFBFFu;
    uint16_t h = m4_f32_to_fp16_rn_bits(x);
    if (m4_fp16_bits_to_f32(h) < x) {
        if (h == 0x8000u || h == 0x0000u) {
            h = 0x0001u;
        } else if ((h & 0x8000u) == 0u) {
            h = static_cast<uint16_t>(h + 1u);
        } else {
            h = static_cast<uint16_t>(h - 1u);
        }
    }
    return h;
}

M4_HD M4_INLINE float m4_fp8_e4m3fn_code_to_f32(uint8_t code) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(code) & 0x80u) << 24;
    const uint32_t exp  = (static_cast<uint32_t>(code) >> 3) & 0x0Fu;
    const uint32_t mant = static_cast<uint32_t>(code) & 0x07u;
    if (exp == 0x0Fu && mant == 0x07u) return m4_u32_to_f32(0x7FC00000u);
    if (exp == 0u) {
        if (mant == 0u) return m4_u32_to_f32(sign);
        const float mag = static_cast<float>(mant) * 0.001953125f;
        return (sign != 0u) ? -mag : mag;
    }
    return m4_u32_to_f32(sign | ((exp + 120u) << 23) | (mant << 20));
}

M4_HD M4_INLINE uint8_t m4_f32_to_fp8_e4m3fn_ceil_code(
    float x,
    bool* overflow = nullptr) noexcept
{
    if (overflow != nullptr) *overflow = false;
    const uint32_t u = m4_f32_to_u32(x);
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) return 0x7Fu;
    if (abs_u == 0u) return 0x00u;
    if ((u & 0x80000000u) == 0u) {
        if (abs_u > 0x43E00000u) { // > 448.0f
            if (overflow != nullptr) *overflow = true;
            return 0x7Eu;
        }
        if (abs_u < 0x3C800000u) { // < 2^-6
            if (abs_u <= 0x3B000000u) return 0x01u; // <= 2^-9
            const float scaled = m4_fmul_rn(x, 512.0f);
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
            const uint32_t m = __float2uint_ru(scaled);
#else
            uint32_t m = static_cast<uint32_t>(scaled);
            if (static_cast<float>(m) < scaled) ++m;
#endif
            return static_cast<uint8_t>(m);
        }
        uint32_t e8 = ((abs_u >> 23) & 0xFFu) - 120u;
        uint32_t m3 = (abs_u >> 20) & 0x07u;
        if ((abs_u & 0xFFFFFu) != 0u) {
            ++m3;
            if (m3 == 8u) {
                m3 = 0u;
                ++e8;
            }
        }
        const uint8_t code = static_cast<uint8_t>((e8 << 3) | m3);
        return (code > 0x7Eu) ? 0x7Eu : code;
    }
    if (abs_u >= 0x43E00000u) return 0xFEu;
    if (abs_u < 0x3B000000u) return 0x00u;
    if (abs_u < 0x3C800000u) {
        const float ax = m4_u32_to_f32(abs_u);
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
        const uint32_t m = __float2uint_rd(m4_fmul_rn(ax, 512.0f));
#else
        const uint32_t m = static_cast<uint32_t>(m4_fmul_rn(ax, 512.0f));
#endif
        return static_cast<uint8_t>(0x80u | m);
    }
    const uint32_t e8 = ((abs_u >> 23) & 0xFFu) - 120u;
    const uint32_t m3 = (abs_u >> 20) & 0x07u;
    return static_cast<uint8_t>(0x80u | (e8 << 3) | m3);
}

M4_HD M4_INLINE void m4_norm_pow2_rescale(
    float  amax,
    float& pow2_scale,
    float& inv_scale) noexcept
{
    pow2_scale = 1.0f;
    inv_scale  = 1.0f;
    if (amax > 0.0f && m4_is_finite(amax) &&
        (amax < 8.881784197001252e-16f || amax > 1.125899906842624e15f))
    {
        const uint32_t exp_bits = m4_f32_to_u32(amax) & 0x7F800000u;
        if (exp_bits == 0u) {
            pow2_scale = m4_u32_to_f32(0x00800000u); // 2^-126
            inv_scale  = m4_u32_to_f32(0x7E800000u); // 2^126
        } else {
            const int e  = static_cast<int>(exp_bits >> 23) - 127;
            const int ec = (e < -126) ? -126 : ((e > 126) ? 126 : e);
            pow2_scale = m4_u32_to_f32(static_cast<uint32_t>(ec + 127) << 23);
            inv_scale  = m4_u32_to_f32(static_cast<uint32_t>(-ec + 127) << 23);
        }
    }
}

M4_HD M4_INLINE float m4_finalize_norm_upper_96(
    float sum_sq_scaled,
    float pow2_scale) noexcept
{
    if (!(sum_sq_scaled > 0.0f)) return 0.0f;
    if (!m4_is_finite(sum_sq_scaled)) return m4_u32_to_f32(0x7F800000u);
    const float root_rn  = m4_fsqrt_rn(sum_sq_scaled);
    const float inflated = m4_fmul_rn(root_rn, 1.0f + kM4NormMargin96);
    const float scaled   = m4_fmul_rn(inflated, pow2_scale);
    return m4_f32_next_up_nonneg(scaled);
}

M4_HD M4_INLINE float m4_l2_norm_upper_f32(const float* x, int n) noexcept {
    float amax = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float a = m4_abs_f32(x[i]);
        if (a > amax) amax = a;
    }
    if (!(amax > 0.0f)) return 0.0f;
    if (!m4_is_finite(amax)) return m4_u32_to_f32(0x7F800000u);
    float pow2_scale = 1.0f;
    float inv_scale  = 1.0f;
    m4_norm_pow2_rescale(amax, pow2_scale, inv_scale);
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float v = m4_fmul_rn(x[i], inv_scale);
        ss = m4_fma_rn(v, v, ss);
    }
    return m4_finalize_norm_upper_96(ss, pow2_scale);
}

// Deterministic SplitMix64 +/-1 sign matching wbalsa::deterministic_sign.
M4_HD M4_INLINE float m4_det_sign(uint64_t seed, int idx) noexcept {
    uint64_t z = seed + 0x9E3779B97F4A7C15ULL * (static_cast<uint64_t>(idx) + 1ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return (z & 1ULL) ? 1.0f : -1.0f;
}

M4_HD M4_INLINE void m4_fwht_32(float x[32]) noexcept {
    for (int len = 1; len < 32; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < 32; i += step) {
            for (int j = 0; j < len; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + len];
                x[i + j]       = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 32; ++i) x[i] *= kM4InvSqrt32;
}

M4_HD M4_INLINE void m4_fwht_64(float x[64]) noexcept {
    for (int len = 1; len < 64; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < 64; i += step) {
            for (int j = 0; j < len; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + len];
                x[i + j]       = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 64; ++i) x[i] *= kM4InvSqrt64;
}

// Block-diagonal R-WHT-32 (+) R-WHT-64 (+) R-WHT-32 (ZERO cross-subspace mixing).
M4_HD M4_INLINE void m4_rwht_32_64_32_forward(
    float x[128],
    uint64_t seed_p,
    uint64_t seed_m,
    uint64_t seed_t) noexcept
{
    for (int i = 0; i < 32; ++i) x[i]      *= m4_det_sign(seed_p, i);
    m4_fwht_32(x);
    for (int i = 0; i < 64; ++i) x[32 + i] *= m4_det_sign(seed_m, i);
    m4_fwht_64(x + 32);
    for (int i = 0; i < 32; ++i) x[96 + i] *= m4_det_sign(seed_t, i);
    m4_fwht_32(x + 96);
}

// ----------------------------------------------------------------------------
// RQ-BALSA-28 / RQ-BALSA-18 Helpers & Certified Bounds (Opus P2 #4 Enforced!)
// ----------------------------------------------------------------------------

M4_HD M4_INLINE bool m4_rqbalsa28_is_vault(const RqBalsa28Row& row) noexcept {
    uint16_t tn = 0u;
    m4_memcpy(&tn, &row.tail_norm_fp16, sizeof(uint16_t));
    return (tn & kM4RqBalsaVaultBit) != 0u;
}

M4_HD M4_INLINE void m4_rqbalsa28_set_vault(RqBalsa28Row* row, bool is_vault) noexcept {
    uint16_t tn = 0u;
    m4_memcpy(&tn, &row->tail_norm_fp16, sizeof(uint16_t));
    if (is_vault) {
        tn |= kM4RqBalsaVaultBit;
    } else {
        tn &= static_cast<uint16_t>(~kM4RqBalsaVaultBit);
    }
    m4_memcpy(&row->tail_norm_fp16, &tn, sizeof(uint16_t));
}

M4_HD M4_INLINE float m4_rqbalsa28_raw_residual_norm_ceil(const RqBalsa28Row& row) noexcept {
    uint16_t tn = 0u;
    m4_memcpy(&tn, &row.tail_norm_fp16, sizeof(uint16_t));
    return m4_fp16_bits_to_f32(static_cast<uint16_t>(tn & 0x7FFFu));
}

// Opus P2 #4 safe effective residual norm:
//   - has_exact_tail == true  -> 0.0f (exact tail included in z_vram)
//   - is_vault && !has_exact_tail -> +inf (MUST NOT prune vaulted rows blindly!)
//   - non-vault -> decoded FP16-ceil r_k
M4_HD M4_INLINE float m4_rqbalsa28_effective_residual_norm_ceil(
    const RqBalsa28Row& row,
    bool has_exact_tail) noexcept
{
    if (has_exact_tail) {
        return 0.0f;
    }
    if (m4_rqbalsa28_is_vault(row)) {
        return m4_u32_to_f32(0x7F800000u); // +inf (Opus P2 #4!)
    }
    return m4_rqbalsa28_raw_residual_norm_ceil(row);
}

M4_HD M4_INLINE void m4_quantize_int4_group_midriser(
    const float* src,
    int          n_dims, // 16 or 32
    uint8_t*     packed_out,
    uint16_t*    scale_fp16_out,
    float*       deq_out = nullptr) noexcept
{
    float amax = 0.0f;
    for (int i = 0; i < n_dims; ++i) {
        const float a = m4_abs_f32(src[i]);
        if (a > amax) amax = a;
    }
    const float raw_sc = (amax > 0.0f) ? m4_fmul_rn(amax, 1.0f / 7.5f) : 0.0f;
    const uint16_t h_sc = m4_f32_to_fp16_rn_bits(raw_sc);
    const float sc_f = m4_fp16_bits_to_f32(h_sc);
    const bool valid_sc = (amax > 0.0f && sc_f > 0.0f && m4_is_finite(sc_f));
    const float inv_sc = valid_sc ? (1.0f / sc_f) : 0.0f;
    const float eff_sc = valid_sc ? sc_f : 0.0f;

    m4_memcpy(scale_fp16_out, &h_sc, sizeof(uint16_t));
    const int n_bytes = n_dims >> 1;
    for (int j = 0; j < n_bytes; ++j) {
        const float x0 = src[2 * j];
        const float x1 = src[2 * j + 1];
        int u0 = static_cast<int>(std::floor(m4_fma_rn(x0, inv_sc, 8.0f)));
        int u1 = static_cast<int>(std::floor(m4_fma_rn(x1, inv_sc, 8.0f)));
        u0 = (u0 < 0) ? 0 : ((u0 > 15) ? 15 : u0);
        u1 = (u1 < 0) ? 0 : ((u1 > 15) ? 15 : u1);
        packed_out[j] = static_cast<uint8_t>(u0 | (u1 << 4));
        if (deq_out != nullptr) {
            deq_out[2 * j]     = m4_fmul_rn(static_cast<float>(u0) - 7.5f, eff_sc);
            deq_out[2 * j + 1] = m4_fmul_rn(static_cast<float>(u1) - 7.5f, eff_sc);
        }
    }
}

M4_HD M4_INLINE void m4_dequantize_tail64_96(
    const RQTail64Row& tail_row,
    float              out_96[96]) noexcept
{
    for (int g = 0; g < 3; ++g) {
        uint16_t h_sc = 0u;
        m4_memcpy(&h_sc, &tail_row.tail_sc[g], sizeof(uint16_t));
        const float sc_raw = m4_fp16_bits_to_f32(h_sc);
        const float eff_sc = (sc_raw > 0.0f && m4_is_finite(sc_raw)) ? sc_raw : 0.0f;
        for (int j = 0; j < 16; ++j) {
            const uint8_t b = tail_row.tail_i4[g * 16 + j];
            out_96[g * 32 + 2 * j]     = m4_fmul_rn(static_cast<float>(b & 0x0Fu) - 7.5f, eff_sc);
            out_96[g * 32 + 2 * j + 1] = m4_fmul_rn(static_cast<float>((b >> 4) & 0x0Fu) - 7.5f, eff_sc);
        }
    }
}

M4_HD M4_INLINE void m4_encode_rqbalsa28_with_tail64(
    const float    k_rot[128],
    float          alpha_m,
    RqBalsa28Row*  out_row,
    RQTail64Row*   out_tail = nullptr,
    float          k_hat_out[128] = nullptr,
    float          vault_threshold = 0.0f,
    bool           vault_use_tail32 = false,
    uint32_t       token_pos_tag = 0u) noexcept
{
    float k_hat_local[128];
    float* k_hat = (k_hat_out != nullptr) ? k_hat_out : k_hat_local;

    m4_quantize_int4_group_midriser(k_rot + 0, 32, out_row->prefix_i4, &out_row->prefix_sc, k_hat + 0);

    uint8_t  tail_i4[48];
    uint16_t tail_sc[3];
    m4_quantize_int4_group_midriser(k_rot + 32, 32, tail_i4 +  0, &tail_sc[0], k_hat + 32);
    m4_quantize_int4_group_midriser(k_rot + 64, 32, tail_i4 + 16, &tail_sc[1], k_hat + 64);
    m4_quantize_int4_group_midriser(k_rot + 96, 32, tail_i4 + 32, &tail_sc[2], k_hat + 96);

    uint8_t sbits[8] = {};
    float res_d[96];
    float amax_res = 0.0f;
    const float alpha_eff = (alpha_m >= 0.0f && m4_is_finite(alpha_m)) ? alpha_m : 0.0f;
    for (int i = 0; i < 64; ++i) {
        const bool pos = (k_hat[32 + i] >= 0.0f);
        if (pos) sbits[i >> 3] |= static_cast<uint8_t>(1u << (i & 7));
        const float k_rq = pos ? alpha_eff : -alpha_eff;
        const float d = m4_fsub_rn(k_hat[32 + i], k_rq);
        res_d[i] = d;
        const float ad = m4_abs_f32(d);
        if (ad > amax_res) amax_res = ad;
    }
    for (int i = 0; i < 32; ++i) {
        const float v = k_hat[96 + i];
        res_d[64 + i] = v;
        const float av = m4_abs_f32(v);
        if (av > amax_res) amax_res = av;
    }
    m4_memcpy(out_row->sketch_bits, sbits, 8);

    float rk_upper = 0.0f;
    if (amax_res > 0.0f) {
        if (!m4_is_finite(amax_res)) {
            rk_upper = m4_u32_to_f32(0x7F800000u);
        } else {
            float p2 = 1.0f, inv_p2 = 1.0f;
            m4_norm_pow2_rescale(amax_res, p2, inv_p2);
            float ss = 0.0f;
            for (int i = 0; i < 96; ++i) {
                const float v = m4_fmul_rn(res_d[i], inv_p2);
                ss = m4_fma_rn(v, v, ss);
            }
            rk_upper = m4_finalize_norm_upper_96(ss, p2);
        }
    }

    bool is_vault = false;
    if (vault_threshold > 0.0f && m4_is_finite(vault_threshold)) {
        if (vault_use_tail32) {
            const float t32_norm = m4_l2_norm_upper_f32(k_hat + 96, 32);
            is_vault = (t32_norm > vault_threshold);
        } else {
            is_vault = (rk_upper > vault_threshold);
        }
    }

    uint16_t h_rk = static_cast<uint16_t>(m4_f32_to_fp16_ceil_bits(rk_upper) & 0x7FFFu);
    if (is_vault) h_rk |= kM4RqBalsaVaultBit;
    m4_memcpy(&out_row->tail_norm_fp16, &h_rk, sizeof(uint16_t));

    if (out_tail != nullptr) {
        m4_memcpy(out_tail->tail_i4, tail_i4, 48);
        m4_memcpy(out_tail->tail_sc, tail_sc, 6);
        uint16_t flags = 0u;
        if (is_vault) flags |= kM4RqTailFlagVault;
        bool all_zero = true;
        for (int i = 32; i < 128; ++i) {
            if (k_hat[i] != 0.0f) { all_zero = false; break; }
        }
        if (all_zero) flags |= kM4RqTailFlagZero;
        if (!m4_is_finite(rk_upper)) flags |= kM4RqTailFlagOverflow;
        out_tail->flags = flags;
        out_tail->rk_exact_f32 = rk_upper;
        out_tail->token_pos_tag = token_pos_tag;
    }
}

M4_HD M4_INLINE void m4_encode_rqbalsa18_row(
    const float    k_rot[128],
    float          alpha_m,
    RqBalsa18Row*  out_row,
    bool           force_vault = false) noexcept
{
    float k_hat[128];
    m4_quantize_int4_group_midriser(k_rot + 0, 16, out_row->prefix_i4, &out_row->prefix_sc, k_hat + 0);

    uint8_t  tmp[16];
    uint16_t tmp_sc = 0u;
    m4_quantize_int4_group_midriser(k_rot + 16, 16, tmp, &tmp_sc, k_hat + 16);
    m4_quantize_int4_group_midriser(k_rot + 32, 32, tmp, &tmp_sc, k_hat + 32);
    m4_quantize_int4_group_midriser(k_rot + 64, 32, tmp, &tmp_sc, k_hat + 64);
    m4_quantize_int4_group_midriser(k_rot + 96, 32, tmp, &tmp_sc, k_hat + 96);

    uint8_t sbits[6] = {};
    float res_d[112];
    const float alpha_eff = (alpha_m >= 0.0f && m4_is_finite(alpha_m)) ? alpha_m : 0.0f;
    for (int i = 0; i < 48; ++i) {
        const bool pos = (k_hat[16 + i] >= 0.0f);
        if (pos) sbits[i >> 3] |= static_cast<uint8_t>(1u << (i & 7));
        res_d[i] = m4_fsub_rn(k_hat[16 + i], pos ? alpha_eff : -alpha_eff);
    }
    for (int i = 0; i < 64; ++i) {
        res_d[48 + i] = k_hat[64 + i];
    }
    m4_memcpy(out_row->sketch_bits, sbits, 6);

    const float rk_upper = m4_l2_norm_upper_f32(res_d, 112);
    bool overflow = false;
    out_row->tail_norm_fp8 = m4_f32_to_fp8_e4m3fn_ceil_code(rk_upper, &overflow);
    uint8_t flags = 0u;
    if (overflow || !m4_is_finite(rk_upper)) flags |= kM4Rq18FlagOverflow;
    if (force_vault) flags |= kM4Rq18FlagOodVault;
    if (rk_upper == 0.0f) flags |= kM4Rq18FlagTailZero;
    out_row->flags = flags;
}

// Signed-ReLU single-head upper bound (w_h > 0 -> ReLU(z + e_h), w_h < 0 -> ReLU(z - e_h)).
M4_HD M4_INLINE float m4_head_upper_term_f32(
    float z_base_rn,
    float abs_dot_upper_rn,
    float e_prod_rn,
    float w_h) noexcept
{
    if (w_h == 0.0f) return 0.0f;
    if (m4_is_nan(z_base_rn) || m4_is_nan(abs_dot_upper_rn) ||
        m4_is_nan(e_prod_rn) || m4_is_nan(w_h)) {
        return m4_u32_to_f32(0x7F800000u);
    }
    if (!m4_is_finite(e_prod_rn) || !m4_is_finite(abs_dot_upper_rn) || !m4_is_finite(z_base_rn)) {
        return (w_h > 0.0f) ? m4_u32_to_f32(0x7F800000u) : 0.0f;
    }
    const float e_prod_up = m4_f32_next_up_nonneg(e_prod_rn);
    const float abs_tot   = m4_f32_next_up_nonneg(m4_fadd_rn(abs_dot_upper_rn, e_prod_up));
    const float dot_err   = m4_f32_next_up_nonneg(
        m4_fma_rn(abs_tot, kM4DotErrFactor128, kM4SubFloor128));
    const float e_h = m4_f32_next_up_nonneg(m4_fadd_rn(e_prod_up, dot_err));

    if (w_h > 0.0f) {
        const float hi_arg = m4_f32_next_up(m4_fadd_rn(z_base_rn, e_h));
        if (!(hi_arg > 0.0f)) return 0.0f;
        return m4_f32_next_up_nonneg(m4_fmul_rn(w_h, hi_arg));
    }
    const float lo_arg = m4_f32_next_down(m4_fsub_rn(z_base_rn, e_h));
    if (!(lo_arg > 0.0f)) return 0.0f;
    const float prod_up = m4_f32_next_up(m4_fmul_rn(w_h, lo_arg));
    return (prod_up < 0.0f) ? prod_up : 0.0f;
}

M4_HD M4_INLINE float m4_combine_4head_upper_f32(
    float t0, float t1, float t2, float t3) noexcept
{
    if (!m4_is_finite(t0) || !m4_is_finite(t1) || !m4_is_finite(t2) || !m4_is_finite(t3)) {
        if (m4_is_nan(t0) || m4_is_nan(t1) || m4_is_nan(t2) || m4_is_nan(t3)) {
            return m4_u32_to_f32(0x7F800000u);
        }
        if (t0 > 0.0f || t1 > 0.0f || t2 > 0.0f || t3 > 0.0f) {
            return m4_u32_to_f32(0x7F800000u);
        }
    }
    const float u01 = m4_f32_next_up(m4_fadd_rn(t0, t1));
    const float u23 = m4_f32_next_up(m4_fadd_rn(t2, t3));
    const float u_sum = m4_f32_next_up(m4_fadd_rn(u01, u23));
    const float abs_s = m4_f32_next_up_nonneg(
        m4_fadd_rn(m4_fadd_rn(m4_abs_f32(t0), m4_abs_f32(t1)),
                   m4_fadd_rn(m4_abs_f32(t2), m4_abs_f32(t3))));
    const float sum_slack = m4_f32_next_up_nonneg(
        m4_fma_rn(abs_s, kM4HeadSumSlack4, 4.0f * 1.401298464324817e-45f));
    return m4_f32_next_up(m4_fadd_rn(u_sum, sum_slack));
}

// Certified pure-FP32 upper bound for RQ-BALSA-28 (64-dim 1-bit RaBitQ sketch).
// Opus P2 #4: If row is vaulted AND exact_vault_tail_96 == nullptr, returns +inf!
M4_HD M4_INLINE float m4_rqbalsa28_sign64_upper_f32(
    const float*        q_heads,     // [4 * 128]
    const float*        q_res_norms, // [4] upper bounds on ||q_h[32..127]||_2
    const float*        w_heads,     // [4]
    const RqBalsa28Row& row,
    float               alpha_m,
    const float*        exact_vault_tail_96 = nullptr) noexcept
{
    if (!m4_is_finite(alpha_m) || alpha_m < 0.0f) {
        return m4_u32_to_f32(0x7F800000u);
    }
    const bool has_exact_tail = (exact_vault_tail_96 != nullptr);
    const float r_k = m4_rqbalsa28_effective_residual_norm_ceil(row, has_exact_tail);
    if (!m4_is_finite(r_k)) {
        return m4_u32_to_f32(0x7F800000u);
    }

    uint16_t h_sc = 0u;
    m4_memcpy(&h_sc, &row.prefix_sc, sizeof(uint16_t));
    const float sc_raw = m4_fp16_bits_to_f32(h_sc);
    const float eff_sc = (sc_raw > 0.0f && m4_is_finite(sc_raw)) ? sc_raw : 0.0f;

    float t[4];
    for (int h = 0; h < 4; ++h) {
        const float* qh = q_heads + h * 128;
        float z_v = 0.0f;
        float abs_v = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const uint8_t b = row.prefix_i4[j];
            const float k0 = m4_fmul_rn(static_cast<float>(b & 0x0Fu) - 7.5f, eff_sc);
            const float k1 = m4_fmul_rn(static_cast<float>((b >> 4) & 0x0Fu) - 7.5f, eff_sc);
            const float p0 = m4_fmul_rn(qh[2 * j], k0);
            const float p1 = m4_fmul_rn(qh[2 * j + 1], k1);
            z_v   = m4_fadd_rn(z_v, p0);
            z_v   = m4_fadd_rn(z_v, p1);
            abs_v = m4_fadd_rn(abs_v, m4_abs_f32(p0));
            abs_v = m4_fadd_rn(abs_v, m4_abs_f32(p1));
        }
        if (has_exact_tail) {
            for (int d = 0; d < 96; ++d) {
                const float p = m4_fmul_rn(qh[32 + d], exact_vault_tail_96[d]);
                z_v   = m4_fadd_rn(z_v, p);
                abs_v = m4_fadd_rn(abs_v, m4_abs_f32(p));
            }
        } else {
            for (int d = 0; d < 64; ++d) {
                const bool pos = ((row.sketch_bits[d >> 3] >> (d & 7)) & 1u) != 0u;
                const float kv = pos ? alpha_m : -alpha_m;
                const float p  = m4_fmul_rn(qh[32 + d], kv);
                z_v   = m4_fadd_rn(z_v, p);
                abs_v = m4_fadd_rn(abs_v, m4_abs_f32(p));
            }
        }
        const float e_prod = m4_fmul_rn(q_res_norms[h], r_k);
        t[h] = m4_head_upper_term_f32(z_v, abs_v, e_prod, w_heads[h]);
    }
    return m4_combine_4head_upper_f32(t[0], t[1], t[2], t[3]);
}

// Certified pure-FP32 upper bound for compact RQ-BALSA-18 fallback profile.
// Opus P2 #4: Vaulted row without exact tail OR FP8 overflow returns +inf!
M4_HD M4_INLINE float m4_rqbalsa18_upper_f32(
    const float*        q_heads,      // [4 * 128]
    const float*        q_res_norms,  // [4] upper bounds on ||q_h[16..127]||_2
    const float*        w_heads,      // [4]
    const RqBalsa18Row& row,
    float               alpha_m,
    const float*        exact_vault_tail_112 = nullptr) noexcept
{
    if (!m4_is_finite(alpha_m) || alpha_m < 0.0f) {
        return m4_u32_to_f32(0x7F800000u);
    }
    const bool has_exact_tail = (exact_vault_tail_112 != nullptr);
    float r_k = 0.0f;
    if (!has_exact_tail) {
        if ((row.flags & (kM4Rq18FlagOodVault | kM4Rq18FlagOverflow)) != 0u) {
            return m4_u32_to_f32(0x7F800000u); // +inf
        }
        if ((row.flags & kM4Rq18FlagTailZero) == 0u) {
            r_k = m4_fp8_e4m3fn_code_to_f32(row.tail_norm_fp8);
            if (!m4_is_finite(r_k)) return m4_u32_to_f32(0x7F800000u);
        }
    }

    uint16_t h_sc = 0u;
    m4_memcpy(&h_sc, &row.prefix_sc, sizeof(uint16_t));
    const float sc_raw = m4_fp16_bits_to_f32(h_sc);
    const float eff_sc = (sc_raw > 0.0f && m4_is_finite(sc_raw)) ? sc_raw : 0.0f;

    float t[4];
    for (int h = 0; h < 4; ++h) {
        const float* qh = q_heads + h * 128;
        float z_v = 0.0f;
        float abs_v = 0.0f;
        for (int j = 0; j < 8; ++j) {
            const uint8_t b = row.prefix_i4[j];
            const float p0 = m4_fmul_rn(qh[2 * j],     m4_fmul_rn(static_cast<float>(b & 0x0Fu) - 7.5f, eff_sc));
            const float p1 = m4_fmul_rn(qh[2 * j + 1], m4_fmul_rn(static_cast<float>((b >> 4) & 0x0Fu) - 7.5f, eff_sc));
            z_v   = m4_fadd_rn(z_v, p0);
            z_v   = m4_fadd_rn(z_v, p1);
            abs_v = m4_fadd_rn(abs_v, m4_abs_f32(p0));
            abs_v = m4_fadd_rn(abs_v, m4_abs_f32(p1));
        }
        if (has_exact_tail) {
            for (int d = 0; d < 112; ++d) {
                const float p = m4_fmul_rn(qh[16 + d], exact_vault_tail_112[d]);
                z_v   = m4_fadd_rn(z_v, p);
                abs_v = m4_fadd_rn(abs_v, m4_abs_f32(p));
            }
        } else {
            for (int d = 0; d < 48; ++d) {
                const bool pos = ((row.sketch_bits[d >> 3] >> (d & 7)) & 1u) != 0u;
                const float p = m4_fmul_rn(qh[16 + d], pos ? alpha_m : -alpha_m);
                z_v   = m4_fadd_rn(z_v, p);
                abs_v = m4_fadd_rn(abs_v, m4_abs_f32(p));
            }
        }
        const float e_prod = m4_fmul_rn(q_res_norms[h], r_k);
        t[h] = m4_head_upper_term_f32(z_v, abs_v, e_prod, w_heads[h]);
    }
    return m4_combine_4head_upper_f32(t[0], t[1], t[2], t[3]);
}

// Pure-FP32 exact 128-dim signed-ReLU reference score matching Kernel 3.
M4_HD M4_INLINE float m4_rqbalsa28_exact_score_f32(
    const float*        q_heads,  // [4 * 128]
    const float*        w_heads,  // [4]
    const RqBalsa28Row& rq_row,
    const RQTail64Row*  tail_row) noexcept
{
    uint16_t h_sc0 = 0u;
    m4_memcpy(&h_sc0, &rq_row.prefix_sc, sizeof(uint16_t));
    const float sc0_raw = m4_fp16_bits_to_f32(h_sc0);
    const float eff0 = (sc0_raw > 0.0f && m4_is_finite(sc0_raw)) ? sc0_raw : 0.0f;

    float k_tail[96] = {};
    const bool has_tail = (tail_row != nullptr) && ((tail_row->flags & kM4RqTailFlagZero) == 0u);
    if (has_tail) {
        m4_dequantize_tail64_96(*tail_row, k_tail);
    }

    float total = 0.0f;
    for (int h = 0; h < 4; ++h) {
        const float* qh = q_heads + h * 128;
        float dot = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const uint8_t b = rq_row.prefix_i4[j];
            dot = m4_fma_rn(qh[2 * j],     m4_fmul_rn(static_cast<float>( b       & 0xFu) - 7.5f, eff0), dot);
            dot = m4_fma_rn(qh[2 * j + 1], m4_fmul_rn(static_cast<float>((b >> 4) & 0xFu) - 7.5f, eff0), dot);
        }
        if (has_tail) {
            for (int d = 0; d < 96; ++d) {
                dot = m4_fma_rn(qh[32 + d], k_tail[d], dot);
            }
        }
        if (dot > 0.0f) {
            total = m4_fma_rn(w_heads[h], dot, total);
        }
    }
    return total;
}

// Pure host/device ROCm/hip#3887 1-level slot resolver (matches Kernel 4 bit-for-bit).
M4_HD M4_INLINE bool m4_resolve_hot_slot(
    const DeviceHotSlotTable& table,
    int32_t                   slot_id,
    bool                      check_expected_gen,
    uint64_t                  expected_gen,
    DeviceActiveSlotPointers* out) noexcept
{
    DeviceActiveSlotPointers res{};
    res.slot_id = slot_id;
    res.valid = 0;
    res.stale_error = 1;

    if (slot_id >= 0 && slot_id < kM4MaxHotSlots) {
        const DeviceHotSlotEntry& e = table.slots[slot_id];
        const bool is_valid = (e.active_flags & kM4HotSlotFlagValid) != 0;
        const bool gen_ok   = (!check_expected_gen) || (e.generation == expected_gen);
        if (is_valid && gen_ok) {
            res.kv_base     = e.kv_base;
            res.idx_base    = e.idx_base;
            res.tail_base   = e.tail_base;
            res.gdp_state   = e.gdp_state;
            res.gdp_conv    = e.gdp_conv;
            res.slot_id     = slot_id;
            res.seq_len     = e.seq_len;
            res.valid       = 1;
            res.stale_error = 0;
            res.generation  = e.generation;
            *out = res;
            return true;
        }
    }
    *out = res;
    return false;
}

// ----------------------------------------------------------------------------
// Kernel Launch Declarations (Defined in nemochonk_4m_native.cu)
// All launchers are 100% HIP-graph-capture safe (0 syncs, 0 mallocs, 0 B scratch).
// ----------------------------------------------------------------------------

// Kernel 1: Pack k_raw[M, 128] -> RqBalsa28Row (28 B VRAM) + RQTail64Row (64 B Host-RAM).
void launch_rqbalsa28_pack_store(
    const float*        k_raw,           // [M * 128]
    const float*        tk_matrix,       // optional [128 * 128] row-major balanced basis
    RqBalsa28Row*       out_rows,        // [capacity]
    RQTail64Row*        out_tails,       // optional [capacity] 64B-aligned Host-RAM tails
    int32_t*            out_vault_count, // optional [1] atomic diagnostic counter
    int                 pos_base,
    int                 M,
    const M4PackParams& params,
    M4_STREAM           stream,
    const int32_t*      d_early_stop = nullptr);

// Graph-safe _dpos variant reading start position from *d_pos_ptr on device.
void launch_rqbalsa28_pack_store_dpos(
    const float*        k_raw,
    const float*        tk_matrix,
    RqBalsa28Row*       out_rows,
    RQTail64Row*        out_tails,
    int32_t*            out_vault_count,
    const int32_t*      d_pos_ptr,
    int                 M,
    const M4PackParams& params,
    M4_STREAM           stream,
    const int32_t*      d_early_stop = nullptr);

// Kernel 2: Dedicated M=1..11 Wave32 register scorer + zero-atomic union bitset!
//   - Eliminates 56% WMMA zero-padding at M=7..11.
//   - Emits ceil(seq_len / 32) uint32_t union bitset words (512 KiB @ 4Mi) with ZERO atomics.
//   - Compacts unique survivor indices into out_union_idx[0..max_survivors) with overflow flag.
//   - Vaulted rows (bit 15 == 1) & non-finite residual norms ALWAYS pass through (+inf bound).
//   - Caller MUST zero d_state before launch (e.g., hipMemsetAsync).
void launch_rqbalsa28_m11_register_filter_union(
    const float*          q_heads,            // [M * 4 * 128] (only dims [0..95] read)
    const float*          q_res_norms,        // [M * 4] upper bounds on ||q_{m,h}[32..127]||_2
    const float*          w_heads,            // [M * 4]
    const RqBalsa28Row*   rq_rows,            // [seq_len]
    const uint32_t*       bucket_active_mask, // optional PageBalsaBucket68 active-bucket bitset
    const uint16_t*       token_bucket_ids,   // optional per-token 10-bit (or flat) bucket IDs
    const M4GvrThreshold* d_thresh,           // optional [M] per-row thresholds (nullptr => accept all)
    int                   M,                  // 1..11
    int                   seq_len,
    uint32_t*             out_union_bitset,   // [(seq_len + 31) / 32] uint32_t words
    int32_t*              out_union_idx,      // [params.max_survivors]
    M4UnionFilterState*   d_state,            // [1] zeroed before launch
    const M4FilterParams& params,
    M4_STREAM             stream,
    const int32_t*        d_seq_len    = nullptr,
    const int32_t*        d_early_stop = nullptr);

// Kernel 3: Reads each unique surviving key's 64 B cache-line-aligned RQTail64Row ONCE
// across all M=1..11 verify rows and emits exact 128-dim (sortable_key, idx, score) outputs.
// Automatically falls back to exact full scan [0..seq_len) if d_state == nullptr or overflow != 0.
void launch_rqbalsa28_union_exact_refine_m11(
    const float*              q_heads,           // [M * 4 * 128]
    const float*              w_heads,           // [M * 4]
    const RqBalsa28Row*       rq_rows,           // [seq_len]
    const RQTail64Row*        tail_rows,         // [seq_len] 64B-aligned Host-RAM tails
    const int32_t*            union_survivor_idx,// [max_survivors]
    const M4UnionFilterState* d_state,           // optional nullptr => exact full scan [0..seq_len)
    int                       M,                 // 1..11
    int                       seq_len,
    int                       max_survivors,
    uint32_t*                 out_keys,          // optional [M * out_stride] sortable uint32_t
    int32_t*                  out_idx,           // optional [M * out_stride] token indices
    float*                    out_scores,        // optional [M * out_stride] raw FP32 scores
    int32_t*                  out_count,         // optional [1] total unique keys evaluated
    int32_t*                  out_truncated,     // optional [1] set to 1 if n_eval > out_cap
    int                       out_cap,
    int                       out_stride,        // >= out_cap
    M4_STREAM                 stream,
    const int32_t*            d_seq_len    = nullptr,
    const int32_t*            d_early_stop = nullptr);

// Kernel 4: ROCm/hip#3887 1-level device pointer indirection binder.
// Reads *d_active_slot_idx on device and resolves all session pointers into *d_out_active
// so captured HIP graphs NEVER bake stale session pointers (0 recapture across 4-16 hot slots!).
void launch_hot_slot_indirect_bind(
    const DeviceHotSlotTable* d_table,
    const int32_t*            d_active_slot_idx,
    const uint64_t*           d_expected_gen, // optional nullptr skips generation guard
    DeviceActiveSlotPointers* d_out_active,
    int32_t*                  d_out_seq_len,  // optional nullptr skips seq_len mirror write
    M4_STREAM                 stream,
    const int32_t*            d_early_stop = nullptr);

} // namespace m4_native
} // namespace nemochonk
} // namespace hf
