#pragma once
// ============================================================================
// Wave-112 (W112-Pi1): FastLoop Mixed-Depth M=8 Wavefront Contract Header Draft
//
// Pure C++20, zero GPU/HIP dependencies (host-verifiable under -Wall -Wextra -Werror).
// 1:1 aligned to MegaSlot/nefon/include/:
//   - nemochonk_batch_mtp_slots.hpp (kNumGdpLayers=32, kGdpVHeads=24, kGdpDk=128,
//     kGdpDv=64, kGdpR=3, kGdpC=16896, kGdpConvStateLen=3, kNumV4L3Pairs=8,
//     kDeltaLogRowBytes=122976, kV4GhostM0Bytes=983808)
//   - nemochonk_gdp_wy_shadow.cuh (2-slot S_committed/S_shadow, WY scratch +
//     commit cache + qkv_raw_hist exact 256-byte-aligned byte formulas)
//   - nemochonk_gdp_spectral_anchor.hpp (exact CPU GDP-H3 FMA step & DeltaLog commit)
//   - v4_macro_r2_w91_policy.hpp (rtr_ro read-only V4 macro isolation)
//
// NOTE: Actual deployed MegaSlot Core v7/v8 trunk has 32 GDP-H3 layers (768 heads:
// 79 slow + 689 fast/mid) and 8 NoPE-DSA layers (56 non-DSA Megatron layers total).
// 100% EXL3 mul1 LOCKED.
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace hf {
namespace nemochonk {
namespace fastloop_m8 {

// ---------------------------------------------------------------------------
// Canonical Architecture & Contract Constants (verified vs MegaSlot headers)
// ---------------------------------------------------------------------------
inline constexpr const char* kSchemaVersion = "fastloop_m8_wavefront_v1";
inline constexpr int kWavefrontM = 8;
inline constexpr int kNumGdpLayers = 32;
inline constexpr int kGdpVHeads = 24;
inline constexpr int kGdpQkHeads = 24;
inline constexpr int kGdpDk = 128;
inline constexpr int kGdpDv = 64;
inline constexpr int kGdpR = 3;
inline constexpr int kGdpConvK = 4;
inline constexpr int kGdpConvStateLen = 3;
inline constexpr int kGdpC =
    kGdpQkHeads * kGdpDk + kGdpQkHeads * kGdpR * kGdpDk + kGdpVHeads * kGdpR * kGdpDv; // 16896
inline constexpr int kNumDsaLayers = 8;
inline constexpr int kNonDsaMegatronLayers = 56;
inline constexpr int kNumV4L3Pairs = 8;
inline constexpr int kSlow79Heads = 79;
inline constexpr int kTotalGdpHeads = 768;
inline constexpr size_t kDeltaLogRowBytes = 122976ULL;
inline constexpr size_t kV4GhostM0Bytes = size_t(kNumV4L3Pairs) * kDeltaLogRowBytes; // 983808
inline constexpr size_t kGdpSsmBytesPerSlot =
    size_t(kNumGdpLayers) * size_t(kGdpVHeads) * size_t(kGdpDv) * size_t(kGdpDk) * sizeof(float); // 25165824
inline constexpr size_t kGdpConvBytesPerSlot =
    size_t(kNumGdpLayers) * size_t(kGdpC) * size_t(kGdpConvStateLen) * sizeof(float); // 6488064
inline constexpr size_t kGdpStateBytesPerSlot =
    kGdpSsmBytesPerSlot + kGdpConvBytesPerSlot; // 31653888
inline constexpr size_t kXtxReserveBytesFloor = 32675725ULL; // floor(31.162 * 1024 * 1024)
inline constexpr size_t kWyStreamingScratch1LBytes = 956928ULL; // 0.913 MiB streaming-WY fallback
inline constexpr int kDigGuardSlots = 8;
inline constexpr bool kExl3Mul1Locked = true;

// Full-stack exclusivity & integration contract (N35-Helium58 P0-6 / P1-3):
//   - FastLoop M=8 is strictly B=1 V4/Looper ONLY (mutually exclusive with B=4,
//     FoU-B4, and base_fast_carp_v8 MALL profile).
//   - Every AK5 host-DDR5 restore to S_committed MUST atomically invalidate the
//     FastLoop M=8 WY cache (accept_count = 0, reset d_committed_idx & qkv_raw_hist).
//   - XTX reserve resolution: either LastKV XTX-HOT reclaim (+234.89..274.04 MiB)
//     OR Streaming-WY 1L scratch (956,928 B = 0.913 MiB).
//   - CPU gdp_h3_commit_prefix_2slot is the 0-ULP DeltaLog-equivalent reference
//     for Block-WY commit (conv1d shift & FP64 UT matrix T_wy live in Wave-112
//     nemochonk_gdp_wy_shadow.cuh).
inline constexpr bool kExclusiveB1V4LooperOnly = true;
inline constexpr bool kMutuallyExclusiveWithB4 = true;
inline constexpr bool kMutuallyExclusiveWithFouB4 = true;
inline constexpr bool kMutuallyExclusiveWithCarpMall = true;
inline constexpr bool kRequiresAk5RestoreInvalidation = true;

inline constexpr size_t align256(size_t n) noexcept {
    return (n + 255ULL) & ~255ULL;
}

// ---------------------------------------------------------------------------
// Exact WY-Shadow Byte Calculation (bit-exact parity with nemochonk_gdp_wy_shadow.cuh)
// ---------------------------------------------------------------------------
struct WyShadowMBytes {
    int max_m = 0;
    int max_rank = 0;
    size_t wy_per_layer_scratch_bytes = 0;
    size_t commit_cache_all_layers_bytes = 0;
    size_t qkv_raw_hist_all_layers_bytes = 0;
    size_t total_full_cached_bytes = 0;
    bool fits_xtx_reserve = false;
};

inline constexpr WyShadowMBytes compute_wy_shadow_bytes(
    int m,
    int num_layers = kNumGdpLayers,
    int h_v = kGdpVHeads,
    int dk = kGdpDk,
    int dv = kGdpDv,
    int r = kGdpR,
    int conv_c = kGdpC) noexcept
{
    WyShadowMBytes out{};
    if (m <= 0 || num_layers <= 0 || h_v <= 0 || dk <= 0 || dv <= 0 || r <= 0 || conv_c <= 0) {
        return out;
    }
    out.max_m = m;
    out.max_rank = m * r;
    const size_t hv = size_t(h_v);
    const size_t n = size_t(out.max_rank);
    const size_t ms = size_t(m);

    out.wy_per_layer_scratch_bytes =
        align256(hv * n * size_t(dk) * sizeof(float)) +
        align256(hv * n * size_t(dk) * sizeof(float)) +
        align256(hv * n * size_t(dv) * sizeof(float)) +
        align256(hv * ms * size_t(dk) * sizeof(float)) +
        align256(hv * n * n * sizeof(double)) +
        align256(hv * n * sizeof(double)) +
        align256(hv * ms * sizeof(double)) +
        align256(hv * n * sizeof(double));

    const size_t cc_1l =
        align256(hv * n * size_t(dk) * sizeof(float)) +
        align256(hv * n * size_t(dv) * sizeof(float)) +
        align256(hv * n * sizeof(double));

    out.commit_cache_all_layers_bytes = size_t(num_layers) * cc_1l;
    out.qkv_raw_hist_all_layers_bytes =
        size_t(num_layers) * align256(ms * size_t(conv_c) * sizeof(float));
    out.total_full_cached_bytes =
        out.wy_per_layer_scratch_bytes +
        out.commit_cache_all_layers_bytes +
        out.qkv_raw_hist_all_layers_bytes;
    out.fits_xtx_reserve = (out.total_full_cached_bytes <= kXtxReserveBytesFloor);
    return out;
}

static_assert(compute_wy_shadow_bytes(8).wy_per_layer_scratch_bytes == 956928ULL,
              "WY-Shadow M=8 1L scratch mismatch");
static_assert(compute_wy_shadow_bytes(8).commit_cache_all_layers_bytes == 14303232ULL,
              "WY-Shadow M=8 32L commit cache mismatch");
static_assert(compute_wy_shadow_bytes(8).qkv_raw_hist_all_layers_bytes == 17301504ULL,
              "WY-Shadow M=8 32L qkv raw hist mismatch");
static_assert(compute_wy_shadow_bytes(8).total_full_cached_bytes == 32561664ULL,
              "WY-Shadow M=8 total full cached bytes mismatch");
static_assert(compute_wy_shadow_bytes(8).fits_xtx_reserve,
              "WY-Shadow M=8 must fit XTX 31.162 MiB reserve");
static_assert((kXtxReserveBytesFloor - compute_wy_shadow_bytes(8).total_full_cached_bytes) == 114061ULL,
              "WY-Shadow M=8 exact headroom must be 114,061 B");
static_assert(!compute_wy_shadow_bytes(9).fits_xtx_reserve,
              "WY-Shadow M=9 must overflow XTX 31.162 MiB reserve");

// ---------------------------------------------------------------------------
// Mixed-Depth M=8 Wavefront Slot Descriptor & Validation
// ---------------------------------------------------------------------------
enum class SlotRole : uint8_t {
    R2Anchor = 0,     // m=0 pending verified token at macro depth r=2
    R2Verify = 1,     // verified candidate token at macro depth r=2
    R1Lookahead = 2,  // shallow lookahead draft slot at macro depth r=1 (rtr_ro)
};

struct WavefrontSlotDesc {
    uint8_t slot_idx = 0;
    SlotRole role = SlotRole::R2Verify;
    uint8_t macro_depth = 2;      // 2 for r=2 verify, 1 for r=1 lookahead
    uint8_t deltalog_row = 0;     // 0..7
    uint8_t wy_rank_begin = 0;    // 3 * slot_idx
    uint8_t wy_rank_end = 0;      // 3 * (slot_idx + 1)
    bool rtr_ro_read_only = false;// true for r=1 lookahead (cannot mutate S_committed!)
    bool commit_allowed = true;   // true only for r=2 slots
    uint8_t attn_mask_bits = 0;   // bit j=1 iff this slot may attend to slot j
};

struct WavefrontPlanM8 {
    int n_r2 = 4;
    int n_r1 = 4;
    bool valid = false;
    std::array<WavefrontSlotDesc, kWavefrontM> slots{};
};

inline constexpr WavefrontPlanM8 build_wavefront_plan_m8(int n_r2 = 4) noexcept {
    WavefrontPlanM8 p{};
    if (n_r2 < 1 || n_r2 >= kWavefrontM) return p;
    p.n_r2 = n_r2;
    p.n_r1 = kWavefrontM - n_r2;
    p.valid = true;
    for (int i = 0; i < kWavefrontM; ++i) {
        WavefrontSlotDesc d{};
        d.slot_idx = uint8_t(i);
        d.deltalog_row = uint8_t(i);
        d.wy_rank_begin = uint8_t(i * kGdpR);
        d.wy_rank_end = uint8_t((i + 1) * kGdpR);
        if (i < n_r2) {
            d.role = (i == 0) ? SlotRole::R2Anchor : SlotRole::R2Verify;
            d.macro_depth = 2;
            d.rtr_ro_read_only = false;
            d.commit_allowed = true;
            // Strictly causal inside [0..n_r2-1]
            uint8_t mask = 0;
            for (int j = 0; j <= i; ++j) mask |= uint8_t(1u << j);
            d.attn_mask_bits = mask;
        } else {
            d.role = SlotRole::R1Lookahead;
            d.macro_depth = 1;
            d.rtr_ro_read_only = true;
            d.commit_allowed = false;
            // Attend to full r=2 frontier [0..n_r2-1] plus causal r=1 prefix [n_r2..i]
            uint8_t mask = 0;
            for (int j = 0; j <= i; ++j) mask |= uint8_t(1u << j);
            d.attn_mask_bits = mask;
        }
        p.slots[size_t(i)] = d;
    }
    return p;
}

static_assert(build_wavefront_plan_m8(4).valid, "Default 4+4 M=8 plan must be valid");
static_assert(build_wavefront_plan_m8(0).valid == false, "n_r2=0 must fail closed");
static_assert(build_wavefront_plan_m8(8).valid == false, "n_r2=8 leaves 0 r=1 slots");

// ---------------------------------------------------------------------------
// Deterministic SplitMix64 + Exact Gumbel-Max Coupling (TVD = 0)
// Matches core_v8_fastloop_m8_and_taca_closedloop.py bit-for-bit.
// ---------------------------------------------------------------------------
inline constexpr uint64_t splitmix64_next(uint64_t& state) noexcept {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline constexpr uint64_t derive_slot_seed(uint64_t base_seed, uint64_t step_idx, uint32_t slot_idx) noexcept {
    uint64_t s = base_seed ^ (step_idx * 0xD6E8FEB86659FD93ULL) ^ (uint64_t(slot_idx) * 0xA0761D6478BD642FULL);
    return splitmix64_next(s);
}

inline constexpr double u64_to_unit_open_f64(uint64_t x) noexcept {
    // Upper 53 bits mapped strictly into (0, 1) to avoid log(0).
    constexpr double kInv = 1.0 / 9007199254740992.0; // 2^-53
    const uint64_t mant = (x >> 11);
    return (double(mant) + 0.5) * kInv;
}

inline double gumbel_noise_f64(uint64_t& state) noexcept {
    const double u = u64_to_unit_open_f64(splitmix64_next(state));
    return -std::log(-std::log(u));
}

struct GumbelCoupledResult {
    int draft_token = 0;
    int target_token = 0;
    bool accepted = false;
    int emitted_token = 0;
    bool valid = true;
};

// Exact TVD=0 Gumbel-Max coupled verification (P1-2 fixed: max-logit shift,
// fail-closed NaN/Inf and temperature < 0 guards).
// NOTE (P2-2): For V >= 3, acceptance probability <= beta_max (Leviathan maximal coupling).
inline GumbelCoupledResult gumbel_max_coupled_step(
    const double* target_logits,
    const double* draft_logits,
    int vocab_size,
    double temperature,
    uint64_t base_seed,
    uint64_t step_idx,
    uint32_t slot_idx) noexcept
{
    GumbelCoupledResult res{};
    if (vocab_size <= 0 || target_logits == nullptr || draft_logits == nullptr ||
        !std::isfinite(temperature) || temperature < 0.0) {
        res.valid = false;
        return res;
    }

    // Fail-closed finite check across full vocab for BOTH T==0 and T>0 paths.
    double max_t = target_logits[0];
    double max_d = draft_logits[0];
    if (!std::isfinite(max_t) || !std::isfinite(max_d)) {
        res.valid = false;
        return res;
    }
    int bt_greedy = 0, bd_greedy = 0;
    for (int v = 1; v < vocab_size; ++v) {
        const double vt = target_logits[v];
        const double vd = draft_logits[v];
        if (!std::isfinite(vt) || !std::isfinite(vd)) {
            res.valid = false;
            return res;
        }
        if (vt > max_t) { max_t = vt; bt_greedy = v; }
        if (vd > max_d) { max_d = vd; bd_greedy = v; }
    }

    if (temperature == 0.0) {
        res.target_token = bt_greedy;
        res.draft_token = bd_greedy;
        res.accepted = (bd_greedy == bt_greedy);
        res.emitted_token = bt_greedy;
        res.valid = true;
        return res;
    }

    // Subtract max(logits) BEFORE temperature scaling to prevent underflow/overflow
    // (e.g., [-1e308, -1e307] @ T=1e-10). Argmax is strictly invariant.
    const double inv_t = 1.0 / temperature;
    uint64_t rng = derive_slot_seed(base_seed, step_idx, slot_idx);
    int bt = 0, bd = 0;
    double best_t = -std::numeric_limits<double>::infinity();
    double best_d = -std::numeric_limits<double>::infinity();
    for (int v = 0; v < vocab_size; ++v) {
        const double g = gumbel_noise_f64(rng);
        const double st = (target_logits[v] - max_t) * inv_t + g;
        const double sd = (draft_logits[v] - max_d) * inv_t + g;
        if (st > best_t) { best_t = st; bt = v; }
        if (sd > best_d) { best_d = sd; bd = v; }
    }
    res.target_token = bt;
    res.draft_token = bd;
    res.accepted = (bd == bt);
    res.emitted_token = bt; // Exact TVD=0 invariant!
    res.valid = true;
    return res;
}

// ---------------------------------------------------------------------------
// 2-Slot Shadow GDP-H3 DeltaLog Commit / Rollback (0-ULP Parity w/ MegaSlot)
// ---------------------------------------------------------------------------
struct GdpH3DeltaLogRow {
    float g_exp = 1.0f;
    std::vector<float> kn; // [R * DK]
    std::vector<float> dv; // [R * DV]
};

inline void gdp_h3_step_single_head(
    std::vector<float>& ssm_state, // [DV * DK]
    const float* q,
    const float* k,
    const float* v,
    float g_exp,
    const float* betas, // [R]
    int dk,
    int dv,
    int r,
    float* out_y,
    GdpH3DeltaLogRow* dl_out) noexcept
{
    if (dl_out != nullptr) {
        dl_out->g_exp = g_exp;
        dl_out->kn.assign(k, k + size_t(r) * size_t(dk));
        dl_out->dv.assign(size_t(r) * size_t(dv), 0.0f);
    }
    for (size_t i = 0; i < ssm_state.size(); ++i) ssm_state[i] *= g_exp;
    for (int u = 0; u < r; ++u) {
        const float* ku = k + size_t(u) * size_t(dk);
        const float* vu = v + size_t(u) * size_t(dv);
        const float bu = betas[u];
        for (int row_i = 0; row_i < dv; ++row_i) {
            float* row = ssm_state.data() + size_t(row_i) * size_t(dk);
            float pred = 0.0f;
            for (int col = 0; col < dk; ++col) pred = std::fmaf(row[col], ku[col], pred);
            const float dv_r = bu * (vu[row_i] - pred);
            if (dl_out != nullptr) dl_out->dv[size_t(u) * size_t(dv) + size_t(row_i)] = dv_r;
            for (int col = 0; col < dk; ++col) row[col] = std::fmaf(dv_r, ku[col], row[col]);
        }
    }
    if (out_y != nullptr && q != nullptr) {
        for (int row_i = 0; row_i < dv; ++row_i) {
            const float* row = ssm_state.data() + size_t(row_i) * size_t(dk);
            float acc = 0.0f;
            for (int col = 0; col < dk; ++col) acc = std::fmaf(row[col], q[col], acc);
            out_y[row_i] = acc;
        }
    }
}

inline bool gdp_h3_commit_prefix_2slot(
    const std::vector<float>& s_committed,
    std::vector<float>& s_shadow,
    const std::vector<GdpH3DeltaLogRow>& rows,
    int accept_count,
    int dk,
    int dv,
    int r) noexcept
{
    if (accept_count < 0 || size_t(accept_count) > rows.size()) return false;
    if (accept_count == 0) {
        // NO-OP: S_committed untouched (0 writes, idempotent rollback).
        return true;
    }
    // Replay exact accepted prefix [0..accept_count) from read-only S_committed into S_shadow.
    s_shadow = s_committed;
    for (int m = 0; m < accept_count; ++m) {
        const GdpH3DeltaLogRow& row = rows[size_t(m)];
        for (size_t i = 0; i < s_shadow.size(); ++i) s_shadow[i] *= row.g_exp;
        for (int u = 0; u < r; ++u) {
            const float* ku = row.kn.data() + size_t(u) * size_t(dk);
            const float* dvu = row.dv.data() + size_t(u) * size_t(dv);
            for (int ri = 0; ri < dv; ++ri) {
                float* srow = s_shadow.data() + size_t(ri) * size_t(dk);
                const float dv_r = dvu[ri];
                for (int ci = 0; ci < dk; ++ci) srow[ci] = std::fmaf(dv_r, ku[ci], srow[ci]);
            }
        }
    }
    return true;
}

} // namespace fastloop_m8
} // namespace nemochonk
} // namespace hf
