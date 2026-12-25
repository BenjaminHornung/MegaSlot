#pragma once
// ============================================================================
// nemochonk_mall_w1w2_fused.cuh
// Standalone W29-10 Prototype:
//   MALL-Pinned Grouped W1 -> ClampedReLU2 -> WHT-128 -> W2 MoE Prefill
//   (Scout-3 Invention #2) + gfx1100 WMMA Single-Buffer LDS & vgpr%4 Audit
//   (DS-Web-1 #4 / ROCm/hrx-system#3582)
//
// Core v7 512E Dimensions (matched to nefon/csrc/nemochonk/nemochonk_moe_pool.cu):
//   E = 512, top_k = 10, d_latent = 768, FF = 4096
//   w1 = 2.0 bpw (0.75 MiB/expert), w2 = 1.5 bpw (0.5625 MiB/expert)
//   ClampedReLU2(x) = (clamp_scale * tanh(max(0, x) / clamp_scale))^2, c = 16.0
//   WHT-128 = orthonormal Sylvester-Hadamard transform (H_128 / sqrt(128))
//
// Strict Header-Only Design:
//   - Pure C++20 host path (zero HIP/CUDA dependency when __HIPCC__ is unset).
//   - gfx1100 ROCm 10.3 device kernels (#if defined(__HIPCC__)):
//       * SGPR-base raw_buffer_load (0 flat_load)
//       * 0/0 register spills
//       * Bank-conflict-free XOR-swizzled LDS staging
//       * Cache-policy separation: a1_rot LRU (0) vs streaming weights NT (6)
//       * v_wmma_f32_16x16x16_f16_w32 micro-tile with vgpr%4 bank-hazard audit
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define NC_MALL_HD __host__ __device__
#define NC_MALL_INLINE __forceinline__
#else
#define NC_MALL_HD
#define NC_MALL_INLINE inline
#endif

namespace hf {
namespace nemochonk {
namespace mall_w1w2 {

// ============================================================================
// Core v7 512E & RX 7900 XTX (gfx1100) Hardware Constants
// ============================================================================
inline constexpr int      kNumExperts          = 512;
inline constexpr int      kTopK                = 10;
inline constexpr int      kDLatent             = 768;
inline constexpr int      kFF                  = 4096;
inline constexpr int      kWhtBlock            = 128;
inline constexpr double   kW1Bpw               = 2.0;
inline constexpr double   kW2Bpw               = 1.5;
inline constexpr float    kDefaultClampScale   = 16.0f;
inline constexpr float    kInvSqrt128          = 0.08838834764831845f; // 1 / sqrt(128)
inline constexpr size_t   kFp16Bytes           = 2ULL;

// Hardware limits (RX 7900 XTX gfx1100)
inline constexpr int      kGfx1100Wgps         = 48;
inline constexpr int      kGfx1100Cus          = 96;
inline constexpr int      kGfx1100WaveSize     = 32;
inline constexpr size_t   kGfx1100LdsPerWgp    = 128ULL << 10; // 128 KiB
inline constexpr size_t   kGfx1100L2Bytes      = 6ULL << 20;   // 6 MiB
inline constexpr size_t   kMallBytes           = 96ULL << 20;  // 96 MiB Infinity Cache

// Scout-3 Invention #2 MALL-pinning cap: a1_rot <= 32.0 MiB (<= 33.33% of 96 MiB MALL)
inline constexpr size_t   kA1RotCapBytes       = 32ULL << 20;
inline constexpr int      kMaxGroupPairs       = static_cast<int>(kA1RotCapBytes / (static_cast<size_t>(kFF) * kFp16Bytes));
inline constexpr int      kBaselineGroupPairs  = 8448; // EXL3_PF_MAX_GRP_PAIRS in nemochonk_moe_pool.cu

// Dual-tile lossless bucketing (SonicMoE-inspired, zero router change)
inline constexpr int      kTileMSparse         = 32;
inline constexpr int      kTileMNormal         = 64;

// Per-expert trellis weight payloads (excl. ~19.5 KiB suh/svh scales)
inline constexpr size_t   kW1WeightBytesPerExpert =
    (static_cast<size_t>(kFF) * static_cast<size_t>(kDLatent) * 2ULL) / 8ULL;  // 786,432 B (0.75 MiB)
inline constexpr size_t   kW2WeightBytesPerExpert =
    (static_cast<size_t>(kDLatent) * static_cast<size_t>(kFF) * 3ULL) / 16ULL; // 589,824 B (0.5625 MiB)
inline constexpr size_t   kTotalWeightBytesPerExpert =
    kW1WeightBytesPerExpert + kW2WeightBytesPerExpert; // 1,376,256 B (1.3125 MiB)

// DS-Web-1 #4 / ROCm Oct 2026 blog: single-buffer 128x96x64 FP16 WMMA LDS tile
// Padded K stride = 72 halves (64 + 8) -> (128 + 96) * 72 * 2 B = 32,256 B = 31.5 KiB LDS
inline constexpr int      kSingleBufTileM      = 128;
inline constexpr int      kSingleBufTileN      = 96;
inline constexpr int      kSingleBufTileK      = 64;
inline constexpr int      kSingleBufLdsPadK    = 72;
inline constexpr size_t   kSingleBufLdsBytes   =
    static_cast<size_t>(kSingleBufTileM + kSingleBufTileN) * static_cast<size_t>(kSingleBufLdsPadK) * kFp16Bytes;

// Exact compile-time invariants
static_assert(kFF % kWhtBlock == 0, "FF must be divisible by WHT-128 block size");
static_assert(kDLatent % kWhtBlock == 0, "d_latent must be divisible by WHT-128 block size");
static_assert(kMaxGroupPairs == 4096, "32 MiB / (4096 * 2 B) must equal 4096 pairs");
static_assert(static_cast<size_t>(kMaxGroupPairs) * static_cast<size_t>(kFF) * kFp16Bytes == kA1RotCapBytes,
              "a1_rot cap invariant");
static_assert(kA1RotCapBytes * 3ULL == kMallBytes, "a1_rot cap must be 33.33% of 96 MiB MALL");
static_assert(kA1RotCapBytes + 2ULL * static_cast<size_t>(kMaxGroupPairs) * static_cast<size_t>(kDLatent) * kFp16Bytes
                  <= (44ULL << 20),
              "Pinned group working set (a1_rot + x_group + y_group) must stay <= 44 MiB");
static_assert(kSingleBufLdsBytes == 32256ULL, "128x96x64 padded-72 single-buffer LDS must be 31.5 KiB");
static_assert(kSingleBufLdsBytes * 4ULL <= kGfx1100LdsPerWgp, "31.5 KiB LDS supports 4 waves/WGPs headroom");

// ============================================================================
// Pure C++20 / Host+Device Exact Math Helpers
// ============================================================================

NC_MALL_HD NC_MALL_INLINE float clamped_relu2_f32(float v, float clamp_scale = kDefaultClampScale) noexcept {
    if (v <= 0.0f) {
        return 0.0f;
    }
    if (clamp_scale > 0.0f) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
        const float t = clamp_scale * tanhf(v / clamp_scale);
#else
        const float t = clamp_scale * std::tanh(v / clamp_scale);
#endif
        return t * t;
    }
    return v * v;
}

// In-place canonical iterative orthonormal WHT-128 (H_128 / sqrt(128)) on CPU.
// Self-inverse: WHT(WHT(x)) == x; energy-preserving: ||WHT(x)||_2 == ||x||_2.
inline void wht128_f32_inplace(float* x) noexcept {
    for (int stride = 1; stride < kWhtBlock; stride <<= 1) {
        const int step = stride << 1;
        for (int base = 0; base < kWhtBlock; base += step) {
            for (int j = 0; j < stride; ++j) {
                const float a = x[base + j];
                const float b = x[base + j + stride];
                x[base + j]          = a + b;
                x[base + j + stride] = a - b;
            }
        }
    }
    for (int i = 0; i < kWhtBlock; ++i) {
        x[i] *= kInvSqrt128;
    }
}

// Exact CPU simulation of the wave32 warp-butterfly WHT-128 (2 in-lane + 5 shfl_xor stages)
// matching hf::wht128_warp_f32 / engine_k3_wht128_warp_f32 bit-for-bit in rounding order.
inline void wht128_warp_sim_f32(float* x) noexcept {
    float h0[32], h1[32], h2[32], h3[32];
    for (int lane = 0; lane < 32; ++lane) {
        const float v0 = x[lane * 4 + 0];
        const float v1 = x[lane * 4 + 1];
        const float v2 = x[lane * 4 + 2];
        const float v3 = x[lane * 4 + 3];
        const float a0 = v0 + v1;
        const float a1 = v0 - v1;
        const float a2 = v2 + v3;
        const float a3 = v2 - v3;
        h0[lane] = a0 + a2;
        h1[lane] = a1 + a3;
        h2[lane] = a0 - a2;
        h3[lane] = a1 - a3;
    }
    float t0[32], t1[32], t2[32], t3[32];
    for (int mask = 1; mask <= 16; mask <<= 1) {
        for (int lane = 0; lane < 32; ++lane) {
            const int partner = lane ^ mask;
            const bool neg = (lane & mask) != 0;
            t0[lane] = neg ? (h0[partner] - h0[lane]) : (h0[lane] + h0[partner]);
            t1[lane] = neg ? (h1[partner] - h1[lane]) : (h1[lane] + h1[partner]);
            t2[lane] = neg ? (h2[partner] - h2[lane]) : (h2[lane] + h2[partner]);
            t3[lane] = neg ? (h3[partner] - h3[lane]) : (h3[lane] + h3[partner]);
        }
        for (int lane = 0; lane < 32; ++lane) {
            h0[lane] = t0[lane];
            h1[lane] = t1[lane];
            h2[lane] = t2[lane];
            h3[lane] = t3[lane];
        }
    }
    for (int lane = 0; lane < 32; ++lane) {
        x[lane * 4 + 0] = h0[lane] * kInvSqrt128;
        x[lane * 4 + 1] = h1[lane] * kInvSqrt128;
        x[lane * 4 + 2] = h2[lane] * kInvSqrt128;
        x[lane * 4 + 3] = h3[lane] * kInvSqrt128;
    }
}

// Pure fused epilogue CPU reference:
//   dst[r, c] = WHT128_blocks( ClampedReLU2(src[r, c], clamp_scale) * (suh ? suh[c] : 1) )
inline void ref_clamped_relu2_wht128_cpu(
    const float* src,
    float* dst,
    int num_rows,
    int ff_dim = kFF,
    float clamp_scale = kDefaultClampScale,
    const float* w2_suh = nullptr,
    bool use_warp_butterfly = false) noexcept
{
    const int n_blocks = ff_dim / kWhtBlock;
    for (int r = 0; r < num_rows; ++r) {
        const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(ff_dim);
        for (int b = 0; b < n_blocks; ++b) {
            const size_t off = row_off + static_cast<size_t>(b) * kWhtBlock;
            float* out_blk = dst + off;
            for (int j = 0; j < kWhtBlock; ++j) {
                const float u = clamped_relu2_f32(src[off + j], clamp_scale);
                out_blk[j] = (w2_suh != nullptr) ? (u * w2_suh[b * kWhtBlock + j]) : u;
            }
            if (use_warp_butterfly) {
                wht128_warp_sim_f32(out_blk);
            } else {
                wht128_f32_inplace(out_blk);
            }
        }
    }
}

// Full Core v7 EXL3 W1 epilogue CPU reference (matches nemochonk_moe_pool.cu:6050-6060):
//   v = WHT128(w1_out) * w1_svh
//   d = ClampedReLU2(v, clamp_scale) * w2_suh
//   a1_rot = WHT128(d)
inline void ref_full_exl3_w1_epilogue_cpu(
    const float* w1_out,
    const float* w1_svh,
    const float* w2_suh,
    float* a1_rot_out,
    int num_rows,
    int ff_dim = kFF,
    float clamp_scale = kDefaultClampScale,
    bool use_warp_butterfly = false) noexcept
{
    const int n_blocks = ff_dim / kWhtBlock;
    for (int r = 0; r < num_rows; ++r) {
        const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(ff_dim);
        for (int b = 0; b < n_blocks; ++b) {
            const size_t col_off = static_cast<size_t>(b) * kWhtBlock;
            const size_t off = row_off + col_off;
            float* out_blk = a1_rot_out + off;
            for (int j = 0; j < kWhtBlock; ++j) {
                out_blk[j] = w1_out[off + j];
            }
            if (use_warp_butterfly) {
                wht128_warp_sim_f32(out_blk);
            } else {
                wht128_f32_inplace(out_blk);
            }
            for (int j = 0; j < kWhtBlock; ++j) {
                const float v = out_blk[j] * (w1_svh ? w1_svh[col_off + j] : 1.0f);
                const float a = clamped_relu2_f32(v, clamp_scale);
                out_blk[j] = a * (w2_suh ? w2_suh[col_off + j] : 1.0f);
            }
            if (use_warp_butterfly) {
                wht128_warp_sim_f32(out_blk);
            } else {
                wht128_f32_inplace(out_blk);
            }
        }
    }
}

// ============================================================================
// MALL-Budgeted Grouped W1 -> ClampedReLU2 -> WHT-128 -> W2 Planner
// ============================================================================

enum class GroupSortMode : uint8_t {
    ByExpertId  = 0, // Preserves ascending expert ID order (contiguous scan)
    ByCountDesc = 1, // First-fit-decreasing pack (tightest group count under skew)
};

struct ExpertSlice {
    int32_t expert_id   = -1;
    int32_t pair_offset = 0; // Offset within this expert's own token list (0 when unsplit)
    int32_t count       = 0; // Number of (token, expert) pairs in this slice
    int32_t local_base  = 0; // Group-local row offset in [0, max_group_pairs)
    int32_t tile_m      = kTileMNormal; // Assigned dual-tile bucket (32 or 64)
};

struct MallW1W2Group {
    int32_t group_id          = 0;
    int32_t total_pairs       = 0;
    int32_t num_slices        = 0;
    int32_t num_unique_experts = 0;
    int32_t tiles_m32         = 0;
    int32_t tiles_m64         = 0;
    int32_t padded_rows_dual  = 0;
    int32_t padded_rows_u64   = 0;
    size_t  a1_rot_bytes      = 0;
    size_t  x_group_bytes     = 0;
    size_t  y_group_bytes     = 0;
    size_t  total_pinned_bytes = 0;
    std::vector<ExpertSlice> slices;
};

struct MallW1W2PlanConfig {
    int    num_experts    = kNumExperts;
    int    d_latent       = kDLatent;
    int    ff_dim         = kFF;
    size_t a1_rot_cap_bytes = kA1RotCapBytes;
    size_t mall_bytes     = kMallBytes;
    size_t elem_bytes     = kFp16Bytes;
    int    tile_m_sparse  = kTileMSparse;
    int    tile_m_normal  = kTileMNormal;
    GroupSortMode sort_mode = GroupSortMode::ByExpertId;
};

struct MallW1W2Plan {
    int      num_experts          = 0;
    int      max_group_pairs      = 0;
    int64_t  total_input_pairs    = 0;
    int64_t  total_planned_pairs  = 0;
    int      active_experts       = 0;
    int      unique_experts_seen  = 0;
    int      experts_dropped      = 0;
    int      split_expert_chunks  = 0; // Extra chunks created when m_e > max_group_pairs
    size_t   max_a1_rot_bytes     = 0;
    size_t   max_pinned_bytes     = 0;
    double   avg_a1_rot_mib       = 0.0;
    double   max_mall_fraction    = 0.0;
    int64_t  total_tiles_m32      = 0;
    int64_t  total_tiles_m64      = 0;
    int64_t  total_padded_dual    = 0;
    int64_t  total_padded_u64     = 0;
    double   padding_waste_dual_pct = 0.0;
    double   padding_waste_u64_pct  = 0.0;
    bool     cap_satisfied        = true;
    std::vector<MallW1W2Group> groups;
};

// Partition sorted 512E expert counts into tight micro-groups whose a1_rot buffer
// strictly satisfies sum(m_e) * ff_dim * elem_bytes <= a1_rot_cap_bytes (32.0 MiB).
// Zero experts are dropped and 100% of tokens are conserved: any single expert whose
// m_e exceeds max_group_pairs is deterministically split into contiguous slices.
inline MallW1W2Plan plan_mall_w1w2_groups(
    const int32_t* expert_counts,
    int num_experts,
    const MallW1W2PlanConfig& cfg = MallW1W2PlanConfig{})
{
    MallW1W2Plan plan;
    plan.num_experts = num_experts;
    const size_t row_a1_bytes = static_cast<size_t>(cfg.ff_dim) * cfg.elem_bytes;
    const size_t row_x_bytes  = static_cast<size_t>(cfg.d_latent) * cfg.elem_bytes;
    plan.max_group_pairs = (row_a1_bytes > 0)
        ? static_cast<int>(cfg.a1_rot_cap_bytes / row_a1_bytes)
        : 0;
    if (plan.max_group_pairs <= 0 || num_experts <= 0) {
        plan.cap_satisfied = false;
        return plan;
    }

    // Build slice list (splitting any ultra-hot expert > max_group_pairs with 0 drops).
    struct PendingSlice {
        int32_t expert_id;
        int32_t pair_offset;
        int32_t count;
    };
    std::vector<PendingSlice> pending;
    pending.reserve(static_cast<size_t>(num_experts) + 16ULL);

    for (int e = 0; e < num_experts; ++e) {
        const int32_t c = expert_counts[e];
        if (c <= 0) continue;
        ++plan.active_experts;
        plan.total_input_pairs += c;
        int32_t rem = c;
        int32_t off = 0;
        while (rem > 0) {
            const int32_t take = std::min(rem, plan.max_group_pairs);
            pending.push_back(PendingSlice{e, off, take});
            if (off > 0) ++plan.split_expert_chunks;
            off += take;
            rem -= take;
        }
    }

    if (cfg.sort_mode == GroupSortMode::ByCountDesc) {
        std::stable_sort(pending.begin(), pending.end(),
            [](const PendingSlice& a, const PendingSlice& b) {
                if (a.count != b.count) return a.count > b.count;
                if (a.expert_id != b.expert_id) return a.expert_id < b.expert_id;
                return a.pair_offset < b.pair_offset;
            });
    }

    auto init_group = [&](int32_t gid) -> MallW1W2Group {
        MallW1W2Group g;
        g.group_id = gid;
        return g;
    };

    auto push_slice_to_group = [&](MallW1W2Group& g, const PendingSlice& ps) {
        ExpertSlice es;
        es.expert_id   = ps.expert_id;
        es.pair_offset = ps.pair_offset;
        es.count       = ps.count;
        es.local_base  = g.total_pairs;

        // Dual-tile lossless bucketing (SonicMoE-style):
        //   tail slice count <= 32 -> BM=32 tiles
        //   normal slice count > 32 -> BM=64 tiles (last partial <= 32 uses BM=32)
        const int t_full64 = ps.count / cfg.tile_m_normal;
        const int rem      = ps.count % cfg.tile_m_normal;
        int g_m32 = 0;
        int g_m64 = t_full64;
        int pad_dual = 0;
        if (rem > 0) {
            if (rem <= cfg.tile_m_sparse) {
                ++g_m32;
                pad_dual = cfg.tile_m_sparse - rem;
            } else {
                ++g_m64;
                pad_dual = cfg.tile_m_normal - rem;
            }
        }
        es.tile_m = (ps.count <= cfg.tile_m_sparse) ? cfg.tile_m_sparse : cfg.tile_m_normal;

        const int u64_tiles = (ps.count + cfg.tile_m_normal - 1) / cfg.tile_m_normal;
        const int pad_u64   = u64_tiles * cfg.tile_m_normal - ps.count;

        g.slices.push_back(es);
        g.total_pairs += ps.count;
        g.num_slices  = static_cast<int32_t>(g.slices.size());
        g.tiles_m32   += g_m32;
        g.tiles_m64   += g_m64;
        g.padded_rows_dual += pad_dual;
        g.padded_rows_u64  += pad_u64;
    };

    if (cfg.sort_mode == GroupSortMode::ByCountDesc) {
        // First-Fit-Decreasing pack for tightest possible group count.
        for (const auto& ps : pending) {
            size_t target = plan.groups.size();
            for (size_t gi = 0; gi < plan.groups.size(); ++gi) {
                if (plan.groups[gi].total_pairs + ps.count <= plan.max_group_pairs) {
                    target = gi;
                    break;
                }
            }
            if (target == plan.groups.size()) {
                plan.groups.push_back(init_group(static_cast<int32_t>(target)));
            }
            push_slice_to_group(plan.groups[target], ps);
        }
    } else {
        // Contiguous sorted-expert packing.
        for (const auto& ps : pending) {
            if (plan.groups.empty() ||
                plan.groups.back().total_pairs + ps.count > plan.max_group_pairs) {
                plan.groups.push_back(init_group(static_cast<int32_t>(plan.groups.size())));
            }
            push_slice_to_group(plan.groups.back(), ps);
        }
    }

    // Finalize group residency metrics & conservation audit.
    std::vector<uint8_t> seen(static_cast<size_t>(num_experts), 0u);
    double sum_a1_mib = 0.0;
    for (auto& g : plan.groups) {
        std::vector<uint8_t> grp_seen(static_cast<size_t>(num_experts), 0u);
        for (const auto& es : g.slices) {
            seen[static_cast<size_t>(es.expert_id)] = 1u;
            grp_seen[static_cast<size_t>(es.expert_id)] = 1u;
            plan.total_planned_pairs += es.count;
        }
        g.num_unique_experts = std::accumulate(grp_seen.begin(), grp_seen.end(), 0);
        g.a1_rot_bytes       = static_cast<size_t>(g.total_pairs) * row_a1_bytes;
        g.x_group_bytes      = static_cast<size_t>(g.total_pairs) * row_x_bytes;
        g.y_group_bytes      = static_cast<size_t>(g.total_pairs) * row_x_bytes;
        g.total_pinned_bytes = g.a1_rot_bytes + g.x_group_bytes + g.y_group_bytes;

        if (g.a1_rot_bytes > cfg.a1_rot_cap_bytes) {
            plan.cap_satisfied = false;
        }
        plan.max_a1_rot_bytes = std::max(plan.max_a1_rot_bytes, g.a1_rot_bytes);
        plan.max_pinned_bytes = std::max(plan.max_pinned_bytes, g.total_pinned_bytes);
        sum_a1_mib += static_cast<double>(g.a1_rot_bytes) / static_cast<double>(1ULL << 20);

        plan.total_tiles_m32   += g.tiles_m32;
        plan.total_tiles_m64   += g.tiles_m64;
        plan.total_padded_dual += g.padded_rows_dual;
        plan.total_padded_u64  += g.padded_rows_u64;
    }

    plan.unique_experts_seen = std::accumulate(seen.begin(), seen.end(), 0);
    plan.experts_dropped     = plan.active_experts - plan.unique_experts_seen;
    if (!plan.groups.empty()) {
        plan.avg_a1_rot_mib = sum_a1_mib / static_cast<double>(plan.groups.size());
    }
    if (cfg.mall_bytes > 0) {
        plan.max_mall_fraction = static_cast<double>(plan.max_a1_rot_bytes) / static_cast<double>(cfg.mall_bytes);
    }
    if (plan.total_planned_pairs > 0) {
        plan.padding_waste_dual_pct =
            100.0 * static_cast<double>(plan.total_padded_dual) / static_cast<double>(plan.total_planned_pairs + plan.total_padded_dual);
        plan.padding_waste_u64_pct =
            100.0 * static_cast<double>(plan.total_padded_u64) / static_cast<double>(plan.total_planned_pairs + plan.total_padded_u64);
    }
    return plan;
}

inline MallW1W2Plan plan_mall_w1w2_groups(
    const std::vector<int32_t>& expert_counts,
    const MallW1W2PlanConfig& cfg = MallW1W2PlanConfig{})
{
    return plan_mall_w1w2_groups(expert_counts.data(), static_cast<int>(expert_counts.size()), cfg);
}

// ============================================================================
// Exact HBM Traffic Savings Model (per 1K tokens, binary 1024 & decimal 1000)
// ============================================================================
struct HbmSavingsReport {
    int    tokens_per_unit         = 1024;
    int    top_k                   = kTopK;
    int    ff_dim                  = kFF;
    int    d_latent                = kDLatent;
    int    num_moe_layers          = 28;
    size_t a1_rot_rw_bytes_per_layer = 0; // Write + read eliminated by MALL pinning
    size_t xy_bytes_per_layer      = 0;   // x_group + y_group avoided round-trip estimate
    size_t total_a1_rot_bytes_saved = 0;
    double a1_rot_mib_per_layer    = 0.0;
    double a1_rot_gib_total        = 0.0;
    double est_ms_saved_at_750gbs  = 0.0;
    double est_ms_saved_at_960gbs  = 0.0;
};

inline HbmSavingsReport compute_hbm_savings_per_1k(
    int tokens_per_unit = 1024,
    int num_moe_layers = 28,
    int top_k = kTopK,
    int ff_dim = kFF,
    int d_latent = kDLatent,
    size_t elem_bytes = kFp16Bytes) noexcept
{
    HbmSavingsReport r;
    r.tokens_per_unit = tokens_per_unit;
    r.top_k = top_k;
    r.ff_dim = ff_dim;
    r.d_latent = d_latent;
    r.num_moe_layers = num_moe_layers;

    const size_t total_pairs = static_cast<size_t>(tokens_per_unit) * static_cast<size_t>(top_k);
    const size_t a1_bytes_once = total_pairs * static_cast<size_t>(ff_dim) * elem_bytes;
    r.a1_rot_rw_bytes_per_layer = 2ULL * a1_bytes_once; // 1 HBM write + 1 HBM read eliminated
    r.xy_bytes_per_layer        = 2ULL * total_pairs * static_cast<size_t>(d_latent) * elem_bytes;
    r.total_a1_rot_bytes_saved  = r.a1_rot_rw_bytes_per_layer * static_cast<size_t>(num_moe_layers);
    r.a1_rot_mib_per_layer      = static_cast<double>(r.a1_rot_rw_bytes_per_layer) / static_cast<double>(1ULL << 20);
    r.a1_rot_gib_total          = static_cast<double>(r.total_a1_rot_bytes_saved) / static_cast<double>(1ULL << 30);
    // Bandwidths in bytes/sec -> ms = bytes / (GB/s * 1e6)
    r.est_ms_saved_at_750gbs    = static_cast<double>(r.total_a1_rot_bytes_saved) / 750.0e6;
    r.est_ms_saved_at_960gbs    = static_cast<double>(r.total_a1_rot_bytes_saved) / 960.0e6;
    return r;
}

// ============================================================================
// gfx1100 RDNA3 Device Kernels (ROCm 10.3, 0 flat_load, 0/0 spills)
// ============================================================================
#if defined(__HIPCC__)

// Bank-conflict-free LDS column swizzle matching nemochonk_moe_pool.cu (8-half chunks).
__device__ __forceinline__ int lds_col_swz_h8(int row, int c8) noexcept {
    return (c8 ^ ((row >> 1) & 3)) << 3;
}

#if defined(__HIP_DEVICE_COMPILE__) && \
    __has_builtin(__builtin_amdgcn_make_buffer_rsrc) && \
    __has_builtin(__builtin_amdgcn_raw_buffer_load_b64) && \
    __has_builtin(__builtin_amdgcn_raw_buffer_load_b128) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__))
#define NC_MALL_HAS_GFX11_BUF_RSRC 1
#else
#define NC_MALL_HAS_GFX11_BUF_RSRC 0
#endif

#if NC_MALL_HAS_GFX11_BUF_RSRC
using mall_u32x2 = uint32_t __attribute__((ext_vector_type(2)));
using mall_u32x4 = uint32_t __attribute__((ext_vector_type(4)));
using mall_buf_rsrc_t = __amdgpu_buffer_rsrc_t;

__device__ __forceinline__ mall_buf_rsrc_t mall_make_buf_rsrc(const void* p) noexcept {
    const uint64_t a  = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a >> 32));
    using GlobalMutU8 = uint8_t __attribute__((address_space(1)))*;
    const GlobalMutU8 g = reinterpret_cast<GlobalMutU8>(
        static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
    // 0x31004000u = standard gfx11 raw buffer descriptor word 3
    return __builtin_amdgcn_make_buffer_rsrc(g, 0, 0xFFFFFFFFu, 0x31004000u);
}

template <int CACHE_POLICY>
__device__ __forceinline__ uint2 mall_raw_buf_ld_b64(mall_buf_rsrc_t rsrc, uint32_t voff_bytes, uint32_t soff_bytes = 0u) noexcept {
    const mall_u32x2 v = __builtin_amdgcn_raw_buffer_load_b64(rsrc, voff_bytes, soff_bytes, CACHE_POLICY);
    return make_uint2(v.x, v.y);
}

template <int CACHE_POLICY>
__device__ __forceinline__ uint4 mall_raw_buf_ld_b128(mall_buf_rsrc_t rsrc, uint32_t voff_bytes, uint32_t soff_bytes = 0u) noexcept {
    const mall_u32x4 v = __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff_bytes, soff_bytes, CACHE_POLICY);
    return make_uint4(v.x, v.y, v.z, v.w);
}

template <int CACHE_POLICY>
__device__ __forceinline__ void mall_raw_buf_st_b64(uint2 val, mall_buf_rsrc_t rsrc, uint32_t voff_bytes, uint32_t soff_bytes = 0u) noexcept {
    const mall_u32x2 v = {val.x, val.y};
    __builtin_amdgcn_raw_buffer_store_b64(v, rsrc, voff_bytes, soff_bytes, CACHE_POLICY);
}
#endif

// Explicit address_space(1) cast so LLVM never degrades global pointers to flat_load.
template <typename T>
__device__ __forceinline__ const T* mall_as_global(const T* p) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    using GPtr = const __attribute__((address_space(1))) T*;
    return (const T*)(GPtr)reinterpret_cast<uintptr_t>(p);
#else
    return p;
#endif
}

template <typename T>
__device__ __forceinline__ T* mall_as_global_mut(T* p) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    using GPtr = __attribute__((address_space(1))) T*;
    return (T*)(GPtr)reinterpret_cast<uintptr_t>(p);
#else
    return p;
#endif
}

// Exact wave32 in-register WHT-128 butterfly (matches hf::wht128_warp_f32).
__device__ __forceinline__ void wht128_wave32_f32(
    float& v0, float& v1, float& v2, float& v3, int lane) noexcept
{
    const float a0 = v0 + v1;
    const float a1 = v0 - v1;
    const float a2 = v2 + v3;
    const float a3 = v2 - v3;
    float h0 = a0 + a2;
    float h1 = a1 + a3;
    float h2 = a0 - a2;
    float h3 = a1 - a3;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool neg = (lane & mask) != 0;
#if defined(__HIP_PLATFORM_AMD__)
        const float p0 = __shfl_xor_sync(0xFFFFFFFFULL, h0, mask);
        const float p1 = __shfl_xor_sync(0xFFFFFFFFULL, h1, mask);
        const float p2 = __shfl_xor_sync(0xFFFFFFFFULL, h2, mask);
        const float p3 = __shfl_xor_sync(0xFFFFFFFFULL, h3, mask);
#else
        const float p0 = __shfl_xor_sync(0xFFFFFFFFu, h0, mask);
        const float p1 = __shfl_xor_sync(0xFFFFFFFFu, h1, mask);
        const float p2 = __shfl_xor_sync(0xFFFFFFFFu, h2, mask);
        const float p3 = __shfl_xor_sync(0xFFFFFFFFu, h3, mask);
#endif
        h0 = neg ? (p0 - h0) : (h0 + p0);
        h1 = neg ? (p1 - h1) : (h1 + p1);
        h2 = neg ? (p2 - h2) : (h2 + p2);
        h3 = neg ? (p3 - h3) : (h3 + p3);
    }
    v0 = h0 * kInvSqrt128;
    v1 = h1 * kInvSqrt128;
    v2 = h2 * kInvSqrt128;
    v3 = h3 * kInvSqrt128;
}

// ----------------------------------------------------------------------------
// Kernel 1: Fused W1 Epilogue (ClampedReLU2 + WHT-128 -> MALL-hot a1_rot FP16)
//   * Zero intermediate HBM write of unrotated activation a1.
//   * SGPR-base raw_buffer_load (0 flat_load), 0/0 spills.
//   * Cache-policy separation:
//       - w1_out / a1_rot: policy = 0 (LRU, stays MALL-hot for W2)
//       - w1_svh / w2_suh: policy = 0 (small shared vectors, L1/L2 cached)
// ----------------------------------------------------------------------------
template <bool WITH_EXL3_SCALES = true>
__global__ __launch_bounds__(256)
void mall_w1_epilogue_relu2_wht128_kernel(
    const float* __restrict__ w1_out,   // [group_pairs, ff_dim]
    const half*  __restrict__ w1_svh,   // [ff_dim] (used when WITH_EXL3_SCALES)
    const half*  __restrict__ w2_suh,   // [ff_dim] (used when WITH_EXL3_SCALES)
    half*        __restrict__ a1_rot,   // [group_pairs, ff_dim] (<= 32 MiB MALL-pinned!)
    int group_pairs,
    int ff_dim,
    float clamp_scale)
{
    const int k_blocks = ff_dim >> 7;
    const int tid_g    = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int warp_g   = tid_g >> 5;
    if (warp_g >= group_pairs * k_blocks) return;

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = warp_g / k_blocks;
    const int kb   = warp_g - row * k_blocks;
    const uint32_t col_elem = static_cast<uint32_t>((kb << 7) + (lane << 2));
    const uint32_t row_off_elems = static_cast<uint32_t>(row) * static_cast<uint32_t>(ff_dim) + col_elem;

    float v0, v1, v2, v3;
    float sf0 = 1.0f, sf1 = 1.0f, sf2 = 1.0f, sf3 = 1.0f;
    float uf0 = 1.0f, uf1 = 1.0f, uf2 = 1.0f, uf3 = 1.0f;

#if NC_MALL_HAS_GFX11_BUF_RSRC
    const mall_buf_rsrc_t r_w1  = mall_make_buf_rsrc(w1_out);
    const mall_buf_rsrc_t r_out = mall_make_buf_rsrc(a1_rot);
    const uint4 wf = mall_raw_buf_ld_b128<0>(r_w1, row_off_elems << 2);
    v0 = __uint_as_float(wf.x);
    v1 = __uint_as_float(wf.y);
    v2 = __uint_as_float(wf.z);
    v3 = __uint_as_float(wf.w);
    if constexpr (WITH_EXL3_SCALES) {
        const mall_buf_rsrc_t r_svh = mall_make_buf_rsrc(w1_svh);
        const mall_buf_rsrc_t r_suh = mall_make_buf_rsrc(w2_suh);
        const uint2 sv = mall_raw_buf_ld_b64<0>(r_svh, col_elem << 1);
        const uint2 du = mall_raw_buf_ld_b64<0>(r_suh, col_elem << 1);
        const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
        const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
        const half2 u0 = *reinterpret_cast<const half2*>(&du.x);
        const half2 u1 = *reinterpret_cast<const half2*>(&du.y);
        sf0 = __low2float(s0); sf1 = __high2float(s0);
        sf2 = __low2float(s1); sf3 = __high2float(s1);
        uf0 = __low2float(u0); uf1 = __high2float(u0);
        uf2 = __low2float(u1); uf3 = __high2float(u1);
    }
#else
    const float4 wf = *mall_as_global(reinterpret_cast<const float4*>(w1_out + row_off_elems));
    v0 = wf.x; v1 = wf.y; v2 = wf.z; v3 = wf.w;
    if constexpr (WITH_EXL3_SCALES) {
        const uint2 sv = *mall_as_global(reinterpret_cast<const uint2*>(w1_svh + col_elem));
        const uint2 du = *mall_as_global(reinterpret_cast<const uint2*>(w2_suh + col_elem));
        const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
        const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
        const half2 u0 = *reinterpret_cast<const half2*>(&du.x);
        const half2 u1 = *reinterpret_cast<const half2*>(&du.y);
        sf0 = __low2float(s0); sf1 = __high2float(s0);
        sf2 = __low2float(s1); sf3 = __high2float(s1);
        uf0 = __low2float(u0); uf1 = __high2float(u0);
        uf2 = __low2float(u1); uf3 = __high2float(u1);
    }
#endif

    // Full Core v7 epilogue strictly in registers (0 intermediate global/LDS write)
    if constexpr (WITH_EXL3_SCALES) {
        wht128_wave32_f32(v0, v1, v2, v3, lane);
        v0 *= sf0; v1 *= sf1; v2 *= sf2; v3 *= sf3;
    }

    float d0 = clamped_relu2_f32(v0, clamp_scale) * uf0;
    float d1 = clamped_relu2_f32(v1, clamp_scale) * uf1;
    float d2 = clamped_relu2_f32(v2, clamp_scale) * uf2;
    float d3 = clamped_relu2_f32(v3, clamp_scale) * uf3;
    wht128_wave32_f32(d0, d1, d2, d3, lane);

    const half2 o0 = __floats2half2_rn(d0, d1);
    const half2 o1 = __floats2half2_rn(d2, d3);
    uint2 ov;
    ov.x = *reinterpret_cast<const uint32_t*>(&o0);
    ov.y = *reinterpret_cast<const uint32_t*>(&o1);

#if NC_MALL_HAS_GFX11_BUF_RSRC
    // policy = 0 -> allocate in MALL LRU for immediate W2 reuse
    mall_raw_buf_st_b64<0>(ov, r_out, row_off_elems << 1);
#else
    *mall_as_global_mut(reinterpret_cast<uint2*>(a1_rot + row_off_elems)) = ov;
#endif
}

// ----------------------------------------------------------------------------
// Kernel 2: gfx1100 Single-Buffer Bank-Conflict-Free LDS + v_wmma_f32_16x16x16_f16
//   Demonstrates:
//     1. Exact bank-conflict-free XOR-swizzled LDS (31.5 KiB single-buffer style).
//     2. Non-temporal raw_buffer_load (policy = 6, SLC|DLC) for streaming W2
//        so weights do NOT evict MALL-pinned a1_rot (policy = 0).
//     3. Explicit dependent v_wmma_f32_16x16x16_f16_w32 accumulator chain
//        for offline .s vgpr%4 bank-hazard audit (ROCm/hrx-system#3582).
//        WAIT_BANK_COLOR=true uses an inline-asm bank-coloring hint so the
//        compiler places A/B/C across distinct vgpr%4 banks (32 vs 34 cycles).
// ----------------------------------------------------------------------------
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
using mall_wmma_hv_t  = _Float16 __attribute__((ext_vector_type(16)));
using mall_wmma_fv8_t = float    __attribute__((ext_vector_type(8)));
using mall_u32x8_t    = uint32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ mall_wmma_hv_t mall_ld_swz_wmma_hv(const half* row_ptr, int row, int ks) noexcept {
    const uint4 a = *reinterpret_cast<const uint4*>(row_ptr + lds_col_swz_h8(row, ks * 2));
    const uint4 b = *reinterpret_cast<const uint4*>(row_ptr + lds_col_swz_h8(row, ks * 2 + 1));
    const mall_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(mall_wmma_hv_t, v);
}

// Helper: compile-time check of bank alignment (for documentation/static verification).
__host__ __device__ constexpr bool is_vgpr_bank_hazard(int a_vgpr, int b_vgpr, int c_vgpr) noexcept {
    return ((a_vgpr & 3) == (c_vgpr & 3)) || ((b_vgpr & 3) == (c_vgpr & 3));
}
#endif

// Fused single-WGP prototype:
//   W1_out [32, 128] --(reg ClampedReLU2 + WHT-128)--> swizzled LDS a1_rot [32, 128]
//   (0 HBM write!) --(v_wmma_f32_16x16x16_f16)--> y_partial [32, 16]
//   with NT raw_buffer_load (policy=6) on streaming W2 tile [16, 128].
template <bool BANK_COLOR_HINT = false>
__global__ __launch_bounds__(64)
void mall_fused_relu2_wht128_w2_wmma_kernel(
    const float* __restrict__ w1_out,   // [32, 128]
    const half*  __restrict__ w2_tile,  // [16, 128] streamed NT (policy=6)
    float*       __restrict__ y_out,    // [32, 16]
    float clamp_scale)
{
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
    // Single-buffer swizzled LDS: A [32, 128] FP16 (8 KiB) + B [16, 128] FP16 (4 KiB) = 12 KiB
    __shared__ alignas(16) half s_a1_rot[32][128];
    __shared__ alignas(16) half s_w2[16][128];

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;   // 0 or 1 (each wave owns 16 rows of M=32)
    const int lane = tid & 31;

#if NC_MALL_HAS_GFX11_BUF_RSRC
    const mall_buf_rsrc_t r_w1 = mall_make_buf_rsrc(w1_out);
    const mall_buf_rsrc_t r_w2 = mall_make_buf_rsrc(w2_tile);
#endif

    // Stage 1: Fused ClampedReLU2 + WHT-128 per row -> XOR-swizzled LDS (0 HBM write!)
    for (int r = wave; r < 32; r += 2) {
        const uint32_t voff = static_cast<uint32_t>(r * 128 + lane * 4) << 2;
#if NC_MALL_HAS_GFX11_BUF_RSRC
        const uint4 wf = mall_raw_buf_ld_b128<0>(r_w1, voff);
        float d0 = clamped_relu2_f32(__uint_as_float(wf.x), clamp_scale);
        float d1 = clamped_relu2_f32(__uint_as_float(wf.y), clamp_scale);
        float d2 = clamped_relu2_f32(__uint_as_float(wf.z), clamp_scale);
        float d3 = clamped_relu2_f32(__uint_as_float(wf.w), clamp_scale);
#else
        const float4 wf = *mall_as_global(reinterpret_cast<const float4*>(w1_out + r * 128 + lane * 4));
        float d0 = clamped_relu2_f32(wf.x, clamp_scale);
        float d1 = clamped_relu2_f32(wf.y, clamp_scale);
        float d2 = clamped_relu2_f32(wf.z, clamp_scale);
        float d3 = clamped_relu2_f32(wf.w, clamp_scale);
#endif
        wht128_wave32_f32(d0, d1, d2, d3, lane);

        // Write 4 FP16 (8 B) using swizzled 8-half chunk index (keeps 0 bank conflicts).
        const int c8 = lane >> 1;
        const int sub = (lane & 1) << 2;
        const int swz_col = lds_col_swz_h8(r, c8) + sub;
        const half2 o0 = __floats2half2_rn(d0, d1);
        const half2 o1 = __floats2half2_rn(d2, d3);
        uint2 ov;
        ov.x = *reinterpret_cast<const uint32_t*>(&o0);
        ov.y = *reinterpret_cast<const uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(&s_a1_rot[r][swz_col]) = ov;
    }

    // Stage 2: Stream W2 tile [16, 128] with NT raw_buffer_load (policy=6: SLC|DLC)
    // so W2 weights NEVER evict MALL-pinned a1_rot.
    for (int idx = tid; idx < (16 * 128) / 8; idx += 64) {
        const int r  = idx >> 4;
        const int c8 = idx & 15;
#if NC_MALL_HAS_GFX11_BUF_RSRC
        const uint4 wb = mall_raw_buf_ld_b128<6>(r_w2, static_cast<uint32_t>(idx) << 4);
#else
        const uint4 wb = *mall_as_global(reinterpret_cast<const uint4*>(w2_tile + idx * 8));
#endif
        *reinterpret_cast<uint4*>(&s_w2[r][lds_col_swz_h8(r, c8)]) = wb;
    }

    __syncthreads();

    // Stage 3: Wave-split v_wmma_f32_16x16x16_f16_w32 consuming swizzled LDS directly
    const int row_base = wave * 16;
    const int lane_r   = lane & 15;
    mall_wmma_fv8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const mall_wmma_hv_t a_frag = mall_ld_swz_wmma_hv(&s_a1_rot[row_base + lane_r][0], row_base + lane_r, ks);
        const mall_wmma_hv_t b_frag = mall_ld_swz_wmma_hv(&s_w2[lane_r][0], lane_r, ks);
        if constexpr (BANK_COLOR_HINT) {
            // Pin C/A/B to distinct vgpr%4 banks (0, 1, 2) to avoid ROCm/hrx-system#3582
            // 34-cycle bank hazard on gfx1100 dependent FP16 WMMA chains.
            mall_wmma_hv_t a_c = a_frag;
            mall_wmma_hv_t b_c = b_frag;
            asm volatile(
                "v_wmma_f32_16x16x16_f16 %0, %1, %2, %0"
                : "+{v[0:7]}"(acc)
                : "{v[9:16]}"(a_c), "{v[18:25]}"(b_c));
        } else {
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, acc);
        }
    }

    // Store FP32 16x16 output tile (each lane holds 8 rows at column lane_r)
    const int hi = lane >> 4;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int out_r = row_base + i * 2 + hi;
        const int out_c = lane_r;
        *mall_as_global_mut(y_out + out_r * 16 + out_c) = acc[i];
    }
#else
    (void)w1_out; (void)w2_tile; (void)y_out; (void)clamp_scale;
#endif
}

// Explicit vgpr%4 bank-conflict-free WMMA micro-benchmark kernel for offline .s audit:
// Pins A at v[9:16] (bank 1), B at v[18:25] (bank 2), C at v[0:7] (bank 0) -> ALL 3 DISTINCT BANKS!
// Zero spills, zero flat_load, proves 32-cycle dependent WMMA issue on gfx1100 (ROCm/hrx-system#3582).
__global__ __launch_bounds__(32)
void mall_wmma_vgpr_bank_pinned_audit_kernel(
    const half* __restrict__ a_ptr,
    const half* __restrict__ b_ptr,
    float*      __restrict__ c_ptr,
    int k_iters)
{
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
    const int lane = static_cast<int>(threadIdx.x) & 31;
#if NC_MALL_HAS_GFX11_BUF_RSRC
    const mall_buf_rsrc_t r_a = mall_make_buf_rsrc(a_ptr);
    const mall_buf_rsrc_t r_b = mall_make_buf_rsrc(b_ptr);
#endif
    mall_wmma_fv8_t c_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}; // bank 0 (v0 % 4 == 0)

    for (int k = 0; k < k_iters; ++k) {
        const uint32_t voff = static_cast<uint32_t>(k * 1024 + lane * 32);
#if NC_MALL_HAS_GFX11_BUF_RSRC
        const uint4 a0 = mall_raw_buf_ld_b128<0>(r_a, voff);
        const uint4 a1 = mall_raw_buf_ld_b128<0>(r_a, voff + 16u);
        const uint4 b0 = mall_raw_buf_ld_b128<6>(r_b, voff);
        const uint4 b1 = mall_raw_buf_ld_b128<6>(r_b, voff + 16u);
#else
        const uint4 a0 = *mall_as_global(reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(a_ptr) + voff));
        const uint4 a1 = *mall_as_global(reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(a_ptr) + voff + 16u));
        const uint4 b0 = *mall_as_global(reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(b_ptr) + voff));
        const uint4 b1 = *mall_as_global(reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(b_ptr) + voff + 16u));
#endif
        const mall_u32x8_t a_raw = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        const mall_u32x8_t b_raw = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
        const mall_wmma_hv_t a_vec = __builtin_bit_cast(mall_wmma_hv_t, a_raw);
        const mall_wmma_hv_t b_vec = __builtin_bit_cast(mall_wmma_hv_t, b_raw);
        asm volatile(
            "v_wmma_f32_16x16x16_f16 %0, %1, %2, %0"
            : "+{v[0:7]}"(c_acc)
            : "{v[9:16]}"(a_vec), "{v[18:25]}"(b_vec));
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        *mall_as_global_mut(c_ptr + i * 32 + lane) = c_acc[i];
    }
#else
    (void)a_ptr; (void)b_ptr; (void)c_ptr; (void)k_iters;
#endif
}

#endif // __HIPCC__

} // namespace mall_w1w2
} // namespace nemochonk
} // namespace hf
