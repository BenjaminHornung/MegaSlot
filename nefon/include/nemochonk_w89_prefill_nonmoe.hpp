#pragma once

// Wave-89 Track 2 — Non-MoE Prefill Optimizer helpers (pure C++20, zero HIP hard dependency).
// Guarded at runtime by NEFON_PREFILL_W89_NONMOE_OPT (default 0 -> 100% bit-identical legacy).
// Zero conflict with W84-E (routed MoE W1 IU8) or W85-T6 (DSA Box64 / pinned KV-gather).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define NEFON_W89_HD __host__ __device__ __forceinline__
#else
#define NEFON_W89_HD inline
#endif

namespace hf {
namespace nemochonk {
namespace w89_prefill {

// ============================================================================
// Core v7pp exact non-routed-MoE geometry (40 blocks / 72 Megatron sublayers):
//   32x GDP-H3 (4-out 3072->18432 4b, wo 1536->3072 4b, BT=32 WY recurrence)
//   28x SharedExp (w1 3072->4096 5b, w2 4096->3072 5b)
//    4x Dense FFN (w1 3072->12288 5b, w2 12288->3072 5b)
//    8x DSA (wq 3072->4096 5b, wk/wv 3072->256 8b, wo 4096->3072 5b + indexer/MQA)
//   28x MoE wrapper (routed_down 3072->768 8b, routed_up 768->3072 8b, gate 3072->512 BF16)
// ============================================================================
inline constexpr int kCoreV7ppGdpLayers      = 32;
inline constexpr int kCoreV7ppDsaLayers      = 8;
inline constexpr int kCoreV7ppMoeLayers      = 28;
inline constexpr int kCoreV7ppDenseFfnLayers = 4;

// Compact BT=32 GDP-WY scratch slot layout with FP16 T and GP (0-ULP bit-exact to
// baseline stage23's bt32_ld_f32_to_hv() clamp+convert on every WMMA input tile).
inline constexpr int kBt32C         = 32;
inline constexpr int kBt32N         = 3 * kBt32C;      // 96 = 6 * 16
inline constexpr int kBt32TilesN    = kBt32N / 16;     // 6
inline constexpr int kBt32TrilTiles = 21;              // 6 * 7 / 2
inline constexpr int kBt32GpTiles   = 9;               // 3 (t=0..15) + 6 (t=16..31)
inline constexpr int kBt32GMetaF32  = 384;             // 1,536 B (16 B aligned)

inline constexpr size_t kBt32QpElems    = 8ULL * 32ULL * 16ULL;   //  4,096 halves =  8,192 B
inline constexpr size_t kBt32KpElems    = 8ULL * 96ULL * 16ULL;   // 12,288 halves = 24,576 B
inline constexpr size_t kBt32KtElems    = 6ULL * 128ULL * 16ULL;  // 12,288 halves = 24,576 B
inline constexpr size_t kBt32TF16Elems  = 21ULL * 256ULL;         //  5,376 halves = 10,752 B (vs 21,504 B FP32)
inline constexpr size_t kBt32GpF16Elems = 9ULL * 256ULL;          //  2,304 halves =  4,608 B (vs  9,216 B FP32)

inline constexpr size_t kBt32LegacySlotBytes = 89600ULL;
inline constexpr size_t kBt32W89SlotBytes =
    (kBt32QpElems + kBt32KpElems + kBt32KtElems + kBt32TF16Elems + kBt32GpF16Elems) * sizeof(uint16_t) +
    size_t(kBt32GMetaF32) * sizeof(float);

static_assert(kBt32W89SlotBytes == 74240ULL, "W89 compact FP16-T/GP BT=32 slot must be 74,240 B");
static_assert(kBt32LegacySlotBytes - kBt32W89SlotBytes == 15360ULL, "W89 saves exactly 15,360 B/slot (-17.14%)");
static_assert((kBt32W89SlotBytes & 15ULL) == 0ULL, "W89 slot size must stay 16 B aligned");

// Per-region byte offsets for (h_slice * nc_s) slots.
struct Bt32W89ByteOffsets {
    size_t q_p_off    = 0;
    size_t k_p_off    = 0;
    size_t k_t_off    = 0;
    size_t t_f16_off  = 0;
    size_t gp_f16_off = 0;
    size_t g_meta_off = 0;
    size_t total      = 0;
};

NEFON_W89_HD Bt32W89ByteOffsets compute_bt32_w89_offsets(int h_slice, int nc_s) noexcept {
    Bt32W89ByteOffsets o{};
    if (h_slice <= 0 || nc_s <= 0) return o;
    const size_t slots = static_cast<size_t>(h_slice) * static_cast<size_t>(nc_s);
    size_t p = 0;
    o.q_p_off    = p; p += slots * kBt32QpElems * sizeof(uint16_t);
    o.k_p_off    = p; p += slots * kBt32KpElems * sizeof(uint16_t);
    o.k_t_off    = p; p += slots * kBt32KtElems * sizeof(uint16_t);
    o.t_f16_off  = p; p += slots * kBt32TF16Elems * sizeof(uint16_t);
    o.gp_f16_off = p; p += slots * kBt32GpF16Elems * sizeof(uint16_t);
    o.g_meta_off = p; p += slots * static_cast<size_t>(kBt32GMetaF32) * sizeof(float);
    o.total      = p;
    return o;
}

// Infinity-Cache-friendly slice planner matching launch_gdp_wy_wmma_bt32().
// Keeps nc_cap <= 16 (512 tok = 27.19 MiB @ H_V=24 vs 32.81 MiB legacy).
NEFON_W89_HD void plan_bt32_w89_slice(
    size_t scratch_bytes, int h_v, int total_chunks,
    int& out_h_slice, int& out_nc_cap) noexcept
{
    out_h_slice = 0;
    out_nc_cap = 0;
    if (h_v <= 0 || total_chunks <= 0) return;
    const size_t max_slots = scratch_bytes / kBt32W89SlotBytes;
    if (max_slots == 0) return;
    int h_slice = h_v;
    int nc_cap = 16;
    if (static_cast<size_t>(h_slice) > max_slots) {
        h_slice = static_cast<int>(max_slots);
        nc_cap = 1;
    } else {
        const size_t fit_nc = max_slots / static_cast<size_t>(h_slice);
        if (fit_nc < static_cast<size_t>(nc_cap)) nc_cap = static_cast<int>(fit_nc);
        if (nc_cap < 1) nc_cap = 1;
    }
    if (nc_cap > total_chunks) nc_cap = total_chunks;
    out_h_slice = h_slice;
    out_nc_cap = nc_cap;
}

// Bit-exact match to nemochonk_gdp_wy_wmma.cu::bt16_pow2_scale_exp(float).
// NaN-safe: negated strict comparison returns 0.
NEFON_W89_HD int pow2_scale_exp(float mx) noexcept {
    if (!(mx > 4096.0f)) return 0;
    if (mx >= 2.5961484e33f) return 100;  // 2^111 = 2^100 * 2048; guards +Inf UB.
    int e = static_cast<int>(std::ceil(std::log2(mx * (1.0f / 2048.0f))));
    if (e < 0) e = 0;
    if (e > 100) e = 100;
    return e;
}

// Exact FP16 clamp matching bt32_ld_f32_to_hv() ([-65504.0f, 65504.0f]).
inline constexpr float kF16MaxFinite = 65504.0f;
NEFON_W89_HD float clamp_f16(float v) noexcept {
    const float lo = (v < -kF16MaxFinite) ? -kF16MaxFinite : v;
    return (lo > kF16MaxFinite) ? kF16MaxFinite : lo;
}

// Div-free incremental base-3 counter advance for j += 8 (kRV == 3).
// Equivalent to j_next = j + 8; tok = j_next / 3; u = j_next % 3; for all j >= 0.
NEFON_W89_HD void div3_step8(int& tok, int& u) noexcept {
    tok += 2;
    u += 2;
    if (u >= 3) {
        u -= 3;
        ++tok;
    }
}

// Exact arithmetic helper to initialize (tok, u) for j_init in [0, 7] without division.
NEFON_W89_HD void div3_init_0_to_7(int j_init, int& tok, int& u) noexcept {
    if (j_init < 3) {
        tok = 0; u = j_init;
    } else if (j_init < 6) {
        tok = 1; u = j_init - 3;
    } else {
        tok = 2; u = j_init - 6;
    }
}

// Compact W89 dense MR-WHT-I8 eligibility gate:
// Matches exl3_mr_wht_i8_prefill_eligible's shape contract (K_BITS in {4,5,8}, BK=64, BM=256).
NEFON_W89_HD bool dense_mr_wht_w89_eligible(bool flag_on, int bits, int M, int K, int N) noexcept {
    return flag_on &&
           (bits == 4 || bits == 5 || bits == 8) &&
           M >= 256 &&
           K > 0 && K <= 65536 && (K & 127) == 0 &&
           N > 0 && (N & 127) == 0;
}

// W89 BT=32 scratch-traffic savings per 4,096-token super-batch (read+write of T+GP).
NEFON_W89_HD double bt32_w89_saved_bytes_per_sb(int tokens_per_sb, int gdp_layers, int h_v) noexcept {
    const int n_chunks = (tokens_per_sb + kBt32C - 1) / kBt32C;
    const double slots = static_cast<double>(gdp_layers) * static_cast<double>(h_v) * static_cast<double>(n_chunks);
    // Written once by stage1 + read once by stage23 -> 2 * 15,360 B per slot.
    return slots * 2.0 * static_cast<double>(kBt32LegacySlotBytes - kBt32W89SlotBytes);
}

// Projection helper: given measured baseline wall (ms), token count, SB size, and Δms/SB.
NEFON_W89_HD double project_prefill_tps(
    int64_t tokens, double base_wall_ms, int sb_tokens, double delta_ms_per_sb) noexcept
{
    if (tokens <= 0 || base_wall_ms <= 0.0 || sb_tokens <= 0) return 0.0;
    const double n_sb = static_cast<double>(tokens) / static_cast<double>(sb_tokens);
    const double new_wall_ms = base_wall_ms + n_sb * delta_ms_per_sb;
    if (new_wall_ms <= 0.0) return 0.0;
    return static_cast<double>(tokens) / (new_wall_ms * 1e-3);
}

}  // namespace w89_prefill
}  // namespace nemochonk
}  // namespace hf

#undef NEFON_W89_HD
