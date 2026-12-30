#pragma once

// ============================================================================
// Wave-96 T4: Super4096-VRAM (<= 16 MiB @ 8M) 2-Level Exact Coarse Indexer
// & 8M Prefill Ceiling Unlock
//
// Portable C++20/HIP header reusing exact W85 Box64 error-bound math so every
// EvalFormat (ExactF32, WmmaFp16, Bf16Fused, OpusK2Q12, OpusK2Q8) and signed
// head weight w[0..3] achieves a mathematically sound 0-FN upper bound.
//
// Hierarchy:
//   Level 1 (VRAM):       Super4096Summary per 4,096 tokens (64 x Box64)
//                         2,048 superblocks/layer @ 8,388,608 tokens (8 Mi)
//                         8 layers x 2,048 x 544 B = 8.50 MiB (<= 16.00 MiB!)
//   Level 2 (Host-2MiB):  Existing Box64 (136 B / 64-tok block) streamed ONLY
//                         for L1-surviving superblocks (0 B extra VRAM!).
//
// Strictly gated by NEFON_DSA_SUPER4096_8M=1 (default "0").
// ============================================================================

#include "nemochonk_prefill_box64.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
#include <vector>
#endif

namespace hf {
namespace nemochonk {
namespace super4096_8m {

namespace b64 = hf::nemochonk::w85_prefill_box64;

inline constexpr uint32_t kSuperBlockTokens  = 4096u;
inline constexpr uint32_t kBox64Tokens       = 64u;
inline constexpr uint32_t kChildrenPerSuper  = 64u;   // 64 * 64 = 4096
inline constexpr uint32_t kNumIdxLayers8     = 8u;
inline constexpr uint32_t kMax8MTokens       = 8388608u; // 8 Mi
inline constexpr uint32_t kLegacyMax2MTokens = 2097152u; // 2 Mi
inline constexpr uint32_t kMax8MSuperBlocks  = kMax8MTokens / kSuperBlockTokens; // 2,048
inline constexpr size_t   kMaxVramBudgetBytes = 16ULL * 1024ULL * 1024ULL;      // 16.00 MiB

inline constexpr uint32_t kSuperFlagVaultedInf = 1u << 0;
inline constexpr uint32_t kSuperFlagMutable    = 1u << 1;
inline constexpr uint32_t kSuperFlagSinkPin    = 1u << 2;
inline constexpr uint32_t kSuperFlagBuilt      = 1u << 3;

// Per-superblock outward-rounded FP16 [min, max] envelope across all 64 child Box64 blocks.
// Every channel stores exact FP16 floor(min) <= min and FP16 ceil(max) >= max across all
// 4,096 keys, plus the exact maximum L2 norm bound and 64-bit child-built mask.
struct alignas(16) Super4096Summary {
    uint16_t lo_f16[b64::kHeadDim];   // 256 B: outward floor to FP16 per channel
    uint16_t hi_f16[b64::kHeadDim];   // 256 B: outward ceil to FP16 per channel
    uint16_t g_scale_ceil[4];         //   8 B: max child group scale (ceil FP16)
    float    max_k_norm;              //   4 B: upper bound on max ||k||_2 across children
    uint32_t flags;                   //   4 B: kSuperFlag*
    uint32_t built_child_count;       //   4 B: count of valid full Box64 children [0..64]
    uint32_t reserved;                //   4 B
    uint64_t valid_child_mask;        //   8 B: bit c = child c is built & finite
};

static_assert(sizeof(Super4096Summary) == 544u, "Super4096Summary must be 544 B");
static_assert(sizeof(Super4096Summary) <= 1024u, "Super4096Summary must be <= 1024 B");
static_assert(kChildrenPerSuper * kBox64Tokens == kSuperBlockTokens, "64 * 64 == 4096");
static_assert(kMax8MSuperBlocks == 2048u, "8 Mi / 4096 == 2048");
static_assert(
    static_cast<size_t>(kNumIdxLayers8) * static_cast<size_t>(kMax8MSuperBlocks) * sizeof(Super4096Summary)
        <= kMaxVramBudgetBytes,
    "8 layers x 2048 Super4096Summary must fit inside 16.00 MiB VRAM @ 8M");

// Exact VRAM footprint for L1 Super4096 tables (zero outside-arena Box64 bloat).
inline constexpr size_t super4096_vram_bytes(int num_layers, int max_tokens) noexcept {
    if (num_layers <= 0 || max_tokens <= 0) return 0u;
    const uint64_t n_sup = (static_cast<uint64_t>(max_tokens) + kSuperBlockTokens - 1u) / kSuperBlockTokens;
    return static_cast<size_t>(num_layers) * static_cast<size_t>(n_sup) * sizeof(Super4096Summary);
}

// Unlock NEFON_DSA_PREFILL_SID64_MAX_TOKENS ceiling cleanly up to 8,388,608 when
// NEFON_DSA_SUPER4096_8M=1 while keeping default behavior capped at 2,097,152 when OFF.
inline constexpr int resolve_super4096_8m_max_tokens(
    int requested_max_tokens,
    int max_seq_len,
    bool super4096_8m_enabled) noexcept
{
    const int seq_cap = (max_seq_len > 0) ? max_seq_len : static_cast<int>(kLegacyMax2MTokens);
    const int ceiling = super4096_8m_enabled
        ? std::min(seq_cap, static_cast<int>(kMax8MTokens))
        : std::min(seq_cap, static_cast<int>(kLegacyMax2MTokens));
    const int floor_tok = std::min(65536, ceiling);
    const int req = (requested_max_tokens > 0)
        ? requested_max_tokens
        : ceiling;
    return std::clamp(req, floor_tok, ceiling);
}

// Outward-rounded FP16 floor: returns FP16 bits whose decoded float is guaranteed <= x.
// For |x| > 65504 or NaN returns an invalid sentinel via out_ok=false (caller vaults superblock).
W85_BOX64_HD uint16_t s4k_f32_to_fp16_floor_bits(float x, bool& out_ok) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    if (isnan(x) || isinf(x) || x < -65504.0f || x > 65504.0f) { out_ok = false; return 0xFC00u; }
#else
    if (!std::isfinite(x) || x < -65504.0f || x > 65504.0f) { out_ok = false; return 0xFC00u; }
#endif
    if (x == 0.0f) { out_ok = true; return 0x0000u; }
    const uint16_t c_neg = b64::b64_f32_to_fp16_ceil_bits(-x);
    if (c_neg == 0x7C00u || c_neg == 0xFC00u) { out_ok = false; return 0xFC00u; }
    uint16_t h = static_cast<uint16_t>(c_neg ^ 0x8000u);
    if (h == 0x8000u) h = 0x0000u;
    out_ok = (b64::b64_fp16_bits_to_f32(h) <= x);
    return h;
}

W85_BOX64_HD uint16_t s4k_f32_to_fp16_ceil_bits(float x, bool& out_ok) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    if (isnan(x) || isinf(x) || x < -65504.0f || x > 65504.0f) { out_ok = false; return 0x7C00u; }
#else
    if (!std::isfinite(x) || x < -65504.0f || x > 65504.0f) { out_ok = false; return 0x7C00u; }
#endif
    const uint16_t h = b64::b64_f32_to_fp16_ceil_bits(x);
    if (h == 0x7C00u || h == 0xFC00u) { out_ok = false; return 0x7C00u; }
    out_ok = (b64::b64_fp16_bits_to_f32(h) >= x);
    return h;
}

// Build one Super4096Summary strictly from its up to 64 child Box64 entries.
// Any missing, mutable, vaulted, or overflowing child marks the superblock conservatively
// so Stage 1 NEVER drops it (0 false negatives guaranteed).
W85_BOX64_HD void build_super4096_from_box64(
    const uint8_t* box64_minmax_base,
    const b64::Box64Meta8* box64_meta_base,
    int total_box64_blocks,
    int super_idx,
    Super4096Summary& out) noexcept
{
    for (int d = 0; d < b64::kHeadDim; ++d) {
        out.lo_f16[d] = 0xFC00u;
        out.hi_f16[d] = 0x7C00u;
    }
    for (int g = 0; g < 4; ++g) out.g_scale_ceil[g] = 0u;
    out.max_k_norm = 0.0f;
    out.flags = 0u;
    out.built_child_count = 0u;
    out.reserved = 0u;
    out.valid_child_mask = 0ULL;

    const int b0 = super_idx * static_cast<int>(kChildrenPerSuper);
    if (!box64_minmax_base || !box64_meta_base || b0 < 0 || b0 >= total_box64_blocks) {
        out.flags = kSuperFlagMutable | kSuperFlagVaultedInf;
        out.max_k_norm = 3.402823466e+38f;
        return;
    }
    const int b1 = (b0 + static_cast<int>(kChildrenPerSuper) < total_box64_blocks)
        ? (b0 + static_cast<int>(kChildrenPerSuper))
        : total_box64_blocks;

    float lo[b64::kHeadDim];
    float hi[b64::kHeadDim];
    float gm[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    constexpr float kFmax = 3.402823466e+38f;
    for (int d = 0; d < b64::kHeadDim; ++d) { lo[d] = kFmax; hi[d] = -kFmax; }

    float max_child_kn2 = 0.0f;
    bool vaulted = false;
    bool any_mutable = false;
    bool any_sink = false;
    uint32_t built_cnt = 0u;
    uint64_t valid_mask = 0ULL;

    for (int b = b0; b < b1; ++b) {
        const uint32_t c = static_cast<uint32_t>(b - b0);
        const b64::Box64Meta8& meta = box64_meta_base[b];
        if ((meta.g_scale_flags[2] & b64::kBoxFlagSinkPin) != 0u) any_sink = true;
        if ((meta.g_scale_flags[3] & b64::kBoxFlagBuilt) == 0u ||
            (meta.g_scale_flags[1] & b64::kBoxFlagMutable) != 0u) {
            any_mutable = true;
            continue;
        }
        if ((meta.g_scale_flags[0] & b64::kBoxFlagVaultedInf) != 0u) {
            vaulted = true;
            continue;
        }
        float mg[4];
        bool bad_child = false;
        for (int g = 0; g < 4; ++g) {
            mg[g] = b64::b64_fp16_bits_to_f32(static_cast<uint16_t>(meta.g_scale_flags[g] & b64::kBoxScaleMask));
            if (!b64::b64_isfinite(mg[g]) || mg[g] < 0.0f) { bad_child = true; break; }
            if (mg[g] > gm[g]) gm[g] = mg[g];
        }
        if (bad_child) { vaulted = true; continue; }

        const uint8_t* mm = box64_minmax_base + static_cast<size_t>(b) * b64::kHeadDim;
        float child_kn2 = 0.0f;
        for (int d = 0; d < b64::kHeadDim; ++d) {
            const uint8_t p = mm[d];
            const uint32_t lo_n = p & 0xFu;
            const uint32_t hi_n = (p >> 4) & 0xFu;
            if (lo_n > hi_n) { bad_child = true; break; }
            const float sc = mg[d >> 5];
            const float clo = (static_cast<float>(lo_n) - 7.5f) * sc;
            const float chi = (static_cast<float>(hi_n) - 7.5f) * sc;
            if (clo < lo[d]) lo[d] = clo;
            if (chi > hi[d]) hi[d] = chi;
            const float a0 = (clo < 0.0f) ? -clo : clo;
            const float a1 = (chi < 0.0f) ? -chi : chi;
            const float m = (a0 > a1) ? a0 : a1;
            child_kn2 += m * m;
        }
        if (bad_child || !b64::b64_isfinite(child_kn2)) { vaulted = true; continue; }
        if (child_kn2 > max_child_kn2) max_child_kn2 = child_kn2;
        valid_mask |= (1ULL << c);
        ++built_cnt;
    }

    out.built_child_count = built_cnt;
    out.valid_child_mask = valid_mask;
    if (any_sink)    out.flags |= kSuperFlagSinkPin;
    if (any_mutable) out.flags |= kSuperFlagMutable;
    if (vaulted || built_cnt == 0u) {
        out.flags |= kSuperFlagVaultedInf;
        out.max_k_norm = 3.402823466e+38f;
        return;
    }

    for (int g = 0; g < 4; ++g) {
        bool ok_s = false;
        out.g_scale_ceil[g] = s4k_f32_to_fp16_ceil_bits(gm[g], ok_s);
        if (!ok_s) vaulted = true;
    }
    for (int d = 0; d < b64::kHeadDim; ++d) {
        bool ok_lo = false, ok_hi = false;
        const uint16_t hlo = s4k_f32_to_fp16_floor_bits(lo[d], ok_lo);
        const uint16_t hhi = s4k_f32_to_fp16_ceil_bits(hi[d], ok_hi);
        if (!ok_lo || !ok_hi || lo[d] > hi[d]) { vaulted = true; break; }
        out.lo_f16[d] = hlo;
        out.hi_f16[d] = hhi;
    }
    if (vaulted) {
        out.flags |= kSuperFlagVaultedInf;
        out.max_k_norm = 3.402823466e+38f;
        return;
    }
    // Use the exact superblock envelope norm upper bound (tightly >= max child norm).
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    float kn = sqrtf(max_child_kn2) * (1.0f + b64::kRelGuardF32);
#else
    float kn = std::sqrt(max_child_kn2) * (1.0f + b64::kRelGuardF32);
#endif
    if (!b64::b64_isfinite(kn)) {
        out.flags |= kSuperFlagVaultedInf;
        out.max_k_norm = 3.402823466e+38f;
        return;
    }
    out.max_k_norm = b64::b64_step_f32_ulps(kn, 2);
    out.flags |= kSuperFlagBuilt;
}

#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)

// Mathematically sound 0-FN upper bound for ANY key inside the 4,096-token superblock.
// Matches W85 Box64 error budget across all 5 EvalFormats and signed head weights w[0..3].
inline float super4096_compute_ub_0fn(
    const b64::W85PreparedQuery& pq,
    const Super4096Summary& sup,
    int eval_format,
    bool allow_sink_flag) noexcept
{
    constexpr float kInf = std::numeric_limits<float>::infinity();
    const b64::W85EvalErrorSpec spec = b64::w85_make_eval_error_spec(eval_format);
    if (!spec.supported || !pq.all_finite) return kInf;
    if ((sup.flags & kSuperFlagBuilt) == 0u ||
        (sup.flags & kSuperFlagVaultedInf) != 0u ||
        (sup.flags & kSuperFlagMutable) != 0u) {
        return kInf;
    }
    if (!allow_sink_flag && (sup.flags & kSuperFlagSinkPin) != 0u) return kInf;

    float k_lo[b64::kHeadDim];
    float k_hi[b64::kHeadDim];
    float kn2_env = 0.0f;
    for (int d = 0; d < b64::kHeadDim; ++d) {
        k_lo[d] = b64::b64_fp16_bits_to_f32(sup.lo_f16[d]);
        k_hi[d] = b64::b64_fp16_bits_to_f32(sup.hi_f16[d]);
        if (!std::isfinite(k_lo[d]) || !std::isfinite(k_hi[d]) || k_lo[d] > k_hi[d]) return kInf;
        const float m = std::max(std::fabs(k_lo[d]), std::fabs(k_hi[d]));
        kn2_env += m * m;
    }
    if (!std::isfinite(kn2_env) || !std::isfinite(sup.max_k_norm) || sup.max_k_norm < 0.0f) return kInf;
    const float k_norm_env = std::sqrt(kn2_env) * (1.0f + b64::kRelGuardF32);
    const float k_norm = std::max(sup.max_k_norm, k_norm_env);
    if (k_norm > spec.max_k_norm) return kInf;
    const float k_ne = k_norm * (1.0f + 1.0e-5f);

    float ub = 0.0f;
    float sum_abs_w_bound = 0.0f;
    float extra_err = 0.0f;
    for (int h = 0; h < b64::kHeads; ++h) {
        const float wh = pq.w_eval[h];
        if (wh == 0.0f) continue;
        const float aw = std::fabs(wh);
        const int base = h * b64::kHeadDim;
        float dot_ub = 0.0f, dot_lb = 0.0f, sum_abs = 0.0f;
        for (int d = 0; d < b64::kHeadDim; ++d) {
            const float qv = pq.q_eval[base + d];
            const float t0 = qv * k_lo[d];
            const float t1 = qv * k_hi[d];
            dot_ub += (t0 > t1) ? t0 : t1;
            dot_lb += (t0 < t1) ? t0 : t1;
            sum_abs += std::max(std::fabs(t0), std::fabs(t1));
        }
        const float s1 = pq.q_norm[h] * k_ne;
        const float qu_s1 = pq.q_unc_l2[h] * k_ne;
        const float s1_gpu = (s1 + qu_s1) * (1.0f + spec.k_rel_err) +
                             spec.k_abs_err * (pq.q_l1[h] + pq.q_unc_l1[h]);
        if (!std::isfinite(dot_ub) || !std::isfinite(dot_lb) || !std::isfinite(sum_abs) ||
            !std::isfinite(s1_gpu) || s1_gpu > b64::kMaxSafeF32Dot || aw * s1_gpu > b64::kMaxSafeF32Dot) {
            return kInf;
        }
        const float dot_e = b64::kGamma128Rtz * sum_abs + 128.0f * b64::kMinNormalF32;
        const float vh = (wh > 0.0f) ? std::max(0.0f, dot_ub + dot_e)
                                     : std::max(0.0f, dot_lb - dot_e);
        ub += wh * vh;
        sum_abs_w_bound += aw * vh;
        const float k_e  = spec.k_rel_err * s1 + spec.k_abs_err * pq.q_l1[h];
        const float qu_e = qu_s1 * (1.0f + spec.k_rel_err) + spec.k_abs_err * pq.q_unc_l1[h];
        const float a_e  = b64::kGamma128Rtz * s1_gpu + 128.0f * b64::kMinNormalF32;
        const float s_e  = 16.0f * b64::kUnitRoundoffF32 * s1_gpu;
        extra_err += aw * (k_e + qu_e + a_e + s_e);
    }
    ub += b64::kRelGuardF32 * (sum_abs_w_bound + pq.awqn_sum * k_norm) +
          extra_err * (1.0f + 1.0e-5f) + 16.0f * b64::kMinNormalF32 + 1.0e-6f;
    if (spec.out_rel_err > 0.0f || spec.out_abs_err > 0.0f) {
        ub += std::fabs(ub) * spec.out_rel_err + spec.out_abs_err;
    }
    if (!std::isfinite(ub) || std::fabs(ub) > b64::kMaxSafeF32Score) return kInf;
    return b64::b64_step_f32_ulps(ub, 2);
}

struct Super4096PruneResult {
    std::vector<int32_t> surviving_supers;
    std::vector<int32_t> surviving_box64;
    int64_t supers_total     = 0;
    int64_t supers_pruned    = 0;
    int64_t box64_total      = 0;
    int64_t box64_expanded   = 0;
    int64_t box64_pruned_l1  = 0;
    int64_t box64_pruned_l2  = 0;
};

// Exact 2-level pruning algorithm:
//   Stage 1 (VRAM): scans <= 2,048 Super4096 summaries, prunes dead 4,096-token spans (UB < tau).
//   Stage 2 (Host-2MiB-Box64): expands ONLY surviving superblocks into their <= 64 Box64 children
//   and prunes dead 64-token blocks (UB < tau).
inline Super4096PruneResult super4096_prune_and_select(
    const b64::W85PreparedQuery& pq,
    const Super4096Summary* supers,
    int num_supers,
    const uint8_t* box64_minmax,
    const b64::Box64Meta8* box64_meta,
    int total_box64_blocks,
    float tau,
    int eval_format,
    bool allow_sink_flag = true)
{
    Super4096PruneResult res{};
    if (!supers || num_supers <= 0 || total_box64_blocks <= 0) return res;
    res.supers_total = num_supers;
    res.box64_total = total_box64_blocks;
    res.surviving_supers.reserve(static_cast<size_t>(num_supers));

    for (int s = 0; s < num_supers; ++s) {
        const float sup_ub = super4096_compute_ub_0fn(pq, supers[s], eval_format, allow_sink_flag);
        if (sup_ub < tau) {
            ++res.supers_pruned;
            const int b0 = s * static_cast<int>(kChildrenPerSuper);
            const int b1 = std::min(b0 + static_cast<int>(kChildrenPerSuper), total_box64_blocks);
            if (b1 > b0) res.box64_pruned_l1 += static_cast<int64_t>(b1 - b0);
            continue;
        }
        res.surviving_supers.push_back(s);
        const int b0 = s * static_cast<int>(kChildrenPerSuper);
        const int b1 = std::min(b0 + static_cast<int>(kChildrenPerSuper), total_box64_blocks);
        for (int b = b0; b < b1; ++b) {
            ++res.box64_expanded;
            if (!box64_minmax || !box64_meta) {
                res.surviving_box64.push_back(b);
                continue;
            }
            const float blk_ub = b64::w85_box64_compute_ub_0fn(
                pq,
                box64_minmax + static_cast<size_t>(b) * b64::kHeadDim,
                box64_meta[b],
                eval_format,
                allow_sink_flag);
            if (blk_ub < tau) {
                ++res.box64_pruned_l2;
            } else {
                res.surviving_box64.push_back(b);
            }
        }
    }
    return res;
}

#endif // host-only

} // namespace super4096_8m
} // namespace nemochonk
} // namespace hf
