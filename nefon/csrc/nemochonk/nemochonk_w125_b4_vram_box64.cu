// ============================================================================
// Wave-125-A: 17 MiB Box64 in XTX VRAM for the spilled B=4 DSA indexer
// (NEFON_B4_VRAM_BOX64_INDEX, default OFF). HIP-only TU (compiled with the Wave-85
// Box64 flags: -mllvm -amdgpu-enable-vopd=0 -ffp-contract=off). See
// include/nemochonk_w125_b4_vram_box64.hpp for the design.
//
//   K1 w125_b4_box64_rebuild_kernel : device-range tail / catch-up Box64 rebuild
//                                     (reads the current INT4 rows over PCIe) + zeros the
//                                     tau histogram of this run.
//   K2 w125_b4_box64_tau_score_kernel : exact scores (fast-kernel expression order) of a
//                                     contiguous recent sample window -> per-row histogram.
//   K3 w125_b4_box64_tau_select_kernel : per row tau_m = bin lower bound of the sample's
//                                     topk-th score (pigeonhole 0-FN) + zeroes active count.
//   K4 w125_b4_box64_screen_kernel   : VRAM-only outward 0-FN Box64 screen -> active list.
//   K5 w125_b4_box64_finalize_kernel : <15 % skip bypass / too-long fail-closed + stats.
//
// Graph-safe: fixed grids, no host sync, no memset/memcpy nodes, every range is derived on
// device from *d_past_len; cross-kernel control words use device-scope coherent atomics
// (same helpers as the Wave-92 Sid64 ctrl words on gfx1100).
// ============================================================================
#include "nemochonk_w125_b4_vram_box64.hpp"

#include <cfloat>
#include <cstdint>

#if W125_B4_BOX64_HAS_HIP

namespace hf {
namespace nemochonk {
namespace w125 {
namespace {

// ---------------------------------------------------------------------------
// small device helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ int32_t w125_ld_acq(const int32_t* p) {
    return __scoped_atomic_load_n(p, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
}
__device__ __forceinline__ void w125_st_rel(int32_t* p, int32_t v) {
    __scoped_atomic_store_n(p, v, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
}
__device__ __forceinline__ float w125_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}
// Same mapping as f32_to_sortable_u32() / b64_f32_to_sortable_u32() (lane-0 exact copy).
__device__ __forceinline__ uint32_t w125_sortable(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

constexpr int kTileU4 = 288;  // 64 rows x 72 B = 4,608 B = 288 x uint4

// Full 64-row tile from the slot's single-zone idx pool into LDS: 288 parallel 16 B loads.
// Precondition: tok_lo even (16 B alignment of tok_lo * 72) and all 64 rows exist.
__device__ __forceinline__ void w125_load_tile64_lds(uint4* __restrict__ s_blk,
                                                     const uint8_t* __restrict__ idx_slot_base,
                                                     int tok_lo) {
    const uint4* src = reinterpret_cast<const uint4*>(idx_slot_base + static_cast<size_t>(tok_lo) * kRowBytesI4);
    const int tid = static_cast<int>(threadIdx.x);
    s_blk[tid] = src[tid];
    if (tid < 32) s_blk[256 + tid] = src[256 + tid];
}

// Partial tile (< 64 valid rows): odd rows are 8 B aligned, so use 8 B copies.
__device__ __forceinline__ void w125_load_tile_rows_lds(uint4* __restrict__ s_blk,
                                                        const uint8_t* __restrict__ idx_slot_base,
                                                        int tok_lo, int valid_rows) {
    uint8_t* dst = reinterpret_cast<uint8_t*>(s_blk);
    const int tid = static_cast<int>(threadIdx.x);
    for (int r = tid; r < valid_rows; r += 256) {
        const uint8_t* src = idx_slot_base + static_cast<size_t>(tok_lo + r) * kRowBytesI4;
        uint8_t* d = dst + r * kRowBytesI4;
#pragma unroll
        for (int i = 0; i < kRowBytesI4 / 8; ++i) {
            *reinterpret_cast<uint2*>(d + i * 8) = *reinterpret_cast<const uint2*>(src + i * 8);
        }
    }
}

// ---------------------------------------------------------------------------
// Block builder: 1:1 port of dsa_w85_box64_build_bulk_kernel's math (nemochonk_prefill_box64.cu)
// reading the 64 rows from LDS instead of global memory. Same outward nibble packing,
// same fp16-ceil group scales, same flags -> bit-identical 136 B box for the same rows.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void w125_build_block_from_lds(
    int blk_idx, int total_tokens,
    uint8_t* __restrict__ d_box_minmax, b64::Box64Meta8* __restrict__ d_box_meta,
    const uint4* __restrict__ s_blk,
    float (*s_min)[kHeadDim], float (*s_max)[kHeadDim], float (*s_gmax)[4],
    uint32_t& s_bad, float* s_mg, uint16_t* s_mg_bits)
{
    constexpr int B = kBlockSize;
    constexpr int D = kHeadDim;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane * 4;
    const int g = lane >> 3;
    const int g_off = 64 + g * 2;
    const int tok_lo = blk_idx * B;
    const int tok_hi = min(tok_lo + B, total_tokens);
    const int valid_cnt = (tok_hi > tok_lo) ? (tok_hi - tok_lo) : 0;

    uint8_t* dst = d_box_minmax + static_cast<size_t>(blk_idx) * D;
    const uint16_t sfl = (blk_idx == 0) ? b64::kBoxFlagSinkPin : 0u;
    if (valid_cnt < B) {
        // Partial tail: never trusted (Mutable, not Built). Rows are not read.
        if (tid < D) dst[tid] = 0xF0u;
        if (tid == 0) d_box_meta[blk_idx] = b64::Box64Meta8{{0u, b64::kBoxFlagMutable, sfl, 0u}};
        return;
    }

    if (tid == 0) s_bad = 0u;
    __syncthreads();

    const uint8_t* s_rows = reinterpret_cast<const uint8_t*>(s_blk);
    float lo0 = FLT_MAX, lo1 = FLT_MAX, lo2 = FLT_MAX, lo3 = FLT_MAX;
    float hi0 = -FLT_MAX, hi1 = -FLT_MAX, hi2 = -FLT_MAX, hi3 = -FLT_MAX;
    float gm = 0.0f;
    uint32_t local_bad = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int local_r = warp + 8 * i;      // rows warp, warp+8, ..., warp+56 (as Wave-85)
        const uint8_t* kr = s_rows + local_r * kRowBytesI4;
        uint16_t packed, h_sc;
        packed = *reinterpret_cast<const uint16_t*>(kr + lane * 2);
        h_sc   = *reinterpret_cast<const uint16_t*>(kr + g_off);
        const float g_sc = b64::b64_fp16_bits_to_f32(h_sc);
        if (!isfinite(g_sc) || g_sc < 0.0f || g_sc > 65504.0f) {
            local_bad = 1u;
        } else {
            gm = fmaxf(gm, g_sc);
            const float k0 = (static_cast<float>( packed        & 0xFu) - 7.5f) * g_sc;
            const float k1 = (static_cast<float>((packed >>  4) & 0xFu) - 7.5f) * g_sc;
            const float k2 = (static_cast<float>((packed >>  8) & 0xFu) - 7.5f) * g_sc;
            const float k3 = (static_cast<float>((packed >> 12) & 0xFu) - 7.5f) * g_sc;
            lo0 = fminf(lo0, k0); hi0 = fmaxf(hi0, k0);
            lo1 = fminf(lo1, k1); hi1 = fmaxf(hi1, k1);
            lo2 = fminf(lo2, k2); hi2 = fmaxf(hi2, k2);
            lo3 = fminf(lo3, k3); hi3 = fmaxf(hi3, k3);
        }
    }
    s_min[warp][d0 + 0] = lo0; s_min[warp][d0 + 1] = lo1; s_min[warp][d0 + 2] = lo2; s_min[warp][d0 + 3] = lo3;
    s_max[warp][d0 + 0] = hi0; s_max[warp][d0 + 1] = hi1; s_max[warp][d0 + 2] = hi2; s_max[warp][d0 + 3] = hi3;
    gm = fmaxf(gm, __shfl_xor_sync(0xFFFFFFFFu, gm, 4));
    gm = fmaxf(gm, __shfl_xor_sync(0xFFFFFFFFu, gm, 2));
    gm = fmaxf(gm, __shfl_xor_sync(0xFFFFFFFFu, gm, 1));
    if ((lane & 7) == 0) s_gmax[warp][g] = gm;
    if (local_bad != 0u) atomicOr(&s_bad, 1u);
    __syncthreads();

    if (tid < 4) {
        float m = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_gmax[w][tid]);
        const uint16_t hb = b64::b64_f32_to_fp16_ceil_bits(m);
        const float mf = b64::b64_fp16_bits_to_f32(hb);
        if (!isfinite(mf) || mf < 0.0f || (hb & 0x8000u) != 0u) {
            atomicOr(&s_bad, 1u);
            s_mg_bits[tid] = 0u;
            s_mg[tid] = 0.0f;
        } else {
            s_mg_bits[tid] = hb;
            s_mg[tid] = mf;
        }
    }
    __syncthreads();

    // Snapshot the shared error flag before any lane can publish a packing failure.
    const bool bad_scale = s_bad != 0u;
    __syncthreads();
    if (tid < D) {
        if (bad_scale) {
            dst[tid] = 0xF0u;
        } else {
            float mn = s_min[0][tid];
            float mx = s_max[0][tid];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                mn = fminf(mn, s_min[w][tid]);
                mx = fmaxf(mx, s_max[w][tid]);
            }
            uint8_t pk = 0xF0u;
            if (!b64::b64_pack_outward_nibbles(mn, mx, s_mg[tid >> 5], pk)) {
                atomicOr(&s_bad, 1u);
            }
            dst[tid] = pk;
        }
    }
    __syncthreads();

    if (tid == 0) {
        const uint16_t f0 = (s_bad != 0u) ? b64::kBoxFlagVaultedInf : 0u;
        const uint16_t f3 = b64::kBoxFlagBuilt;
        d_box_meta[blk_idx] = b64::Box64Meta8{{
            static_cast<uint16_t>(s_mg_bits[0] | f0),
            s_mg_bits[1],
            static_cast<uint16_t>(s_mg_bits[2] | sfl),
            static_cast<uint16_t>(s_mg_bits[3] | f3)
        }};
    }
}

// ---------------------------------------------------------------------------
// K1: tail / catch-up rebuild + tau-histogram zero (64 CTAs x 256)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void w125_b4_box64_rebuild_kernel(
    const uint8_t* __restrict__ idx_slot_base,
    const int32_t* __restrict__ d_past_len,
    int M, int max_blocks, int tau_hist_words,
    uint8_t* __restrict__ d_box_minmax,
    b64::Box64Meta8* __restrict__ d_box_meta,
    W125Box64Ctrl* __restrict__ d_ctrl,
    uint32_t* __restrict__ tau_hist)
{
    const int tid = static_cast<int>(threadIdx.x);
    // (a) zero this run's tau histogram (last read by the previous run's K3; stream order).
    for (int i = static_cast<int>(blockIdx.x) * 256 + tid; i < tau_hist_words; i += kRebuildCtas * 256) {
        tau_hist[i] = 0u;
    }
    // (b) device-side plan (graph replay safe: everything from *d_past_len and the ctrl word).
    __shared__ int s_first, s_last, s_total;
    if (tid == 0) {
        const int eff_past = w125_ld_acq(d_past_len);
        const int valid = w125_ld_acq(&d_ctrl->valid_full_blocks);
        const TailPlan plan = plan_tail_rebuild(valid, eff_past, M, max_blocks);
        s_first = plan.first;
        s_last = plan.last_excl;
        s_total = plan.total_tokens;
    }
    __syncthreads();
    const int first = s_first;
    const int last = s_last;
    const int total = s_total;

    __shared__ alignas(16) uint4 s_blk[kTileU4];
    __shared__ float s_min[8][kHeadDim];
    __shared__ float s_max[8][kHeadDim];
    __shared__ float s_gmax[8][4];
    __shared__ uint32_t s_bad;
    __shared__ float s_mg[4];
    __shared__ uint16_t s_mg_bits[4];

    for (int b = first + static_cast<int>(blockIdx.x); b < last; b += kRebuildCtas) {
        const int tok_lo = b * kBlockSize;
        if (tok_lo + kBlockSize <= total) {
            w125_load_tile64_lds(s_blk, idx_slot_base, tok_lo);
            __syncthreads();
        }
        w125_build_block_from_lds(b, total, d_box_minmax, d_box_meta, s_blk,
                                  s_min, s_max, s_gmax, s_bad, s_mg, s_mg_bits);
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// K2: exact scores of the recent sample window (tiles = ceil(tau_tokens / 64) CTAs x 256)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void w125_b4_box64_tau_score_kernel(
    const float* __restrict__ iq,
    const float* __restrict__ iw_scaled,
    const uint8_t* __restrict__ idx_slot_base,
    const int32_t* __restrict__ d_past_len,
    const W125Box64Ctrl* __restrict__ d_ctrl,
    int M, int tau_tokens,
    uint32_t* __restrict__ tau_hist)
{
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0   = lane * 4;
    const int g_off = 64 + (lane >> 3) * 2;

    __shared__ alignas(16) uint4 s_blk[kTileU4];
    __shared__ alignas(16) float s_q[kMaxRunM][kHeads][kHeadDim];
    __shared__ float s_w[kMaxRunM][kHeads];
    __shared__ int s_tile_lo, s_valid, s_skip;
    // Probe backoff: skip the PCIe sample read entirely (K3 then yields tau = -FLT_MAX). The flag is
    // written before the barrier and never touched again => the early return is CTA-uniform.
    if (threadIdx.x == 0) s_skip = (w125_ld_acq(&d_ctrl->probe_backoff) > 0) ? 1 : 0;
    __syncthreads();
    if (s_skip != 0) return;

    for (int i = tid; i < M * kHeads * kHeadDim; i += 256) {
        const int m = i / (kHeads * kHeadDim);
        const int rem = i - m * kHeads * kHeadDim;
        const int h = rem / kHeadDim;
        s_q[m][h][rem - h * kHeadDim] = iq[i];
    }
    for (int i = tid; i < M * kHeads; i += 256) s_w[i / kHeads][i - (i / kHeads) * kHeads] = iw_scaled[i];
    if (tid == 0) {
        const int eff_past = w125_ld_acq(d_past_len);
        const TauWindow win = plan_tau_window(eff_past + 1, tau_tokens);   // vis_min = row 0
        const int tile_lo = win.lo + static_cast<int>(blockIdx.x) * kBlockSize;
        const int rel = tile_lo - win.lo;
        s_tile_lo = tile_lo;
        s_valid = (rel < win.cnt) ? min(kBlockSize, win.cnt - rel) : 0;
    }
    __syncthreads();
    const int tile_lo = s_tile_lo;
    const int valid = s_valid;
    if (valid <= 0) return;

    if (valid == kBlockSize) w125_load_tile64_lds(s_blk, idx_slot_base, tile_lo);
    else                     w125_load_tile_rows_lds(s_blk, idx_slot_base, tile_lo, valid);
    __syncthreads();

    const uint8_t* s_rows = reinterpret_cast<const uint8_t*>(s_blk);
#pragma unroll 1
    for (int r = 0; r < 8; ++r) {
        const int local_r = warp * 8 + r;
        if (local_r >= valid) break;
        const uint8_t* k_row = s_rows + local_r * kRowBytesI4;
        uint16_t packed, h_sc;
        packed = *reinterpret_cast<const uint16_t*>(k_row + lane * 2);
        h_sc   = *reinterpret_cast<const uint16_t*>(k_row + g_off);
        const float g_sc = b64::b64_fp16_bits_to_f32(h_sc);
        const float k0 = (static_cast<float>( packed        & 0xFu) - 7.5f) * g_sc;
        const float k1 = (static_cast<float>((packed >>  4) & 0xFu) - 7.5f) * g_sc;
        const float k2 = (static_cast<float>((packed >>  8) & 0xFu) - 7.5f) * g_sc;
        const float k3 = (static_cast<float>((packed >> 12) & 0xFu) - 7.5f) * g_sc;
        // Identical expression order to dsa_idx_stream_decode_i4_fast_kernel::score_m so the
        // sample keys are bit-identical to the scan's keys for the same (row, token).
#pragma unroll 1
        for (int m = 0; m < kMaxRunM; ++m) {
            if (m >= M) break;
            const float4 q0 = *reinterpret_cast<const float4*>(&s_q[m][0][d0]);
            const float4 q1 = *reinterpret_cast<const float4*>(&s_q[m][1][d0]);
            const float4 q2 = *reinterpret_cast<const float4*>(&s_q[m][2][d0]);
            const float4 q3 = *reinterpret_cast<const float4*>(&s_q[m][3][d0]);
            const float d_0 = w125_warp_sum(fmaf(q0.x, k0, fmaf(q0.y, k1, fmaf(q0.z, k2, q0.w * k3))));
            const float d_1 = w125_warp_sum(fmaf(q1.x, k0, fmaf(q1.y, k1, fmaf(q1.z, k2, q1.w * k3))));
            const float d_2 = w125_warp_sum(fmaf(q2.x, k0, fmaf(q2.y, k1, fmaf(q2.z, k2, q2.w * k3))));
            const float d_3 = w125_warp_sum(fmaf(q3.x, k0, fmaf(q3.y, k1, fmaf(q3.z, k2, q3.w * k3))));
            if (lane == 0) {
                const float total =
                    fmaf(s_w[m][0], fmaxf(0.0f, d_0),
                    fmaf(s_w[m][1], fmaxf(0.0f, d_1),
                    fmaf(s_w[m][2], fmaxf(0.0f, d_2),
                         s_w[m][3] * fmaxf(0.0f, d_3))));
                // Non-finite sample scores are NOT counted; K3 detects sum(hist) != cnt and
                // disables pruning for that row (fail closed).
                if (isfinite(total)) {
                    const uint32_t bin = w125_sortable(total) >> kHistShift;
                    atomicAdd(&tau_hist[m * kHistBins + bin], 1u);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// K3: per-row tau from the histogram (1 CTA x 256) + zero active count / overflow
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void w125_b4_box64_tau_select_kernel(
    const int32_t* __restrict__ d_past_len,
    W125Box64Ctrl* __restrict__ d_ctrl,
    int M, int topk, int tau_tokens, int max_blocks,
    const uint32_t* __restrict__ tau_hist,
    float* __restrict__ d_tau,
    int32_t* __restrict__ d_num_active,
    int32_t* __restrict__ d_overflow_flag)
{
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ int s_cnt;
    __shared__ unsigned s_part[256];
    __shared__ int s_found_t, s_cut;
    __shared__ unsigned s_run;
    if (tid == 0) {
        const int eff_past = w125_ld_acq(d_past_len);
        s_cnt = plan_tau_window(eff_past + 1, tau_tokens).cnt;
        // Every K1 CTA must plan from the same watermark. Publish only after K1 completes.
        const int valid = w125_ld_acq(&d_ctrl->valid_full_blocks);
        w125_st_rel(&d_ctrl->valid_full_blocks, plan_tail_rebuild(valid, eff_past, M, max_blocks).new_valid);
    }
    __syncthreads();
    const int cnt = s_cnt;

    for (int m = 0; m < M; ++m) {
        // Thread t owns bins [2047 - 8t - 7, 2047 - 8t] (t = 0 holds the highest bins).
        unsigned local = 0u;
        const int hi_bin = (kHistBins - 1) - tid * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int b = hi_bin - i;
            if (b >= 0) local += tau_hist[m * kHistBins + b];
        }
        s_part[tid] = local;
        __syncthreads();
        if (tid == 0) {
            s_found_t = -1;
            s_cut = -1;
            unsigned total = 0u;
            for (int t = 0; t < 256; ++t) total += s_part[t];
            // Every sample key is visible to row m (window < vis_min). If any score was
            // non-finite (not counted) or the window holds < topk keys: no tau (fail closed).
            if (total == static_cast<unsigned>(cnt) && cnt >= topk) {
                unsigned run = 0u;
                for (int t = 0; t < 256; ++t) {
                    if (run + s_part[t] >= static_cast<unsigned>(topk)) { s_found_t = t; break; }
                    run += s_part[t];
                }
                s_run = run;
            }
        }
        __syncthreads();
        const int found = s_found_t;
        if (found >= 0 && tid == found) {
            unsigned acc = s_run;
            int cut = -1;
            for (int i = 0; i < 8; ++i) {
                const int b = hi_bin - i;
                if (b < 0) break;
                if (acc + tau_hist[m * kHistBins + b] >= static_cast<unsigned>(topk)) { cut = b; break; }
                acc += tau_hist[m * kHistBins + b];
            }
            s_cut = cut;
        }
        __syncthreads();
        if (tid == 0) {
            float tau = -FLT_MAX;
            if (found >= 0 && s_cut >= 0) {
                tau = tau_from_bin_lower_bound(b64::b64_hist_bin_lower_bound_f32(s_cut));
            }
            d_tau[m] = tau;
        }
        __syncthreads();
    }
    if (tid == 0) {
        // Consumed by K4 (this run) after the previous run's merge finished (stream order).
        w125_st_rel(d_num_active, 0);
        w125_st_rel(d_overflow_flag, 0);
    }
}

// ---------------------------------------------------------------------------
// K4: VRAM-only Box64 screen -> active block list (kScreenCtas CTAs x 256 = 8 warps)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void w125_b4_box64_screen_kernel(
    const float* __restrict__ iq,
    const float* __restrict__ iw_scaled,
    const int32_t* __restrict__ d_past_len,
    int M,
    const uint8_t* __restrict__ d_box_minmax,
    const b64::Box64Meta8* __restrict__ d_box_meta,
    const W125Box64Ctrl* __restrict__ d_ctrl,
    const float* __restrict__ d_tau,
    int32_t* __restrict__ d_active,
    int32_t* __restrict__ d_num_active,
    int32_t* __restrict__ d_overflow_flag,
    int max_active,
    int max_blocks)
{
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0   = lane * 4;

    __shared__ int s_num_blocks, s_valid, s_keep, s_must;
    __shared__ alignas(8) uint64_t s_meta_u64;
    __shared__ uint8_t s_mm[kHeadDim];
    __shared__ float s_tau[kMaxRunM];
    __shared__ float s_qn[kMaxRunM][kHeads];
    __shared__ float s_awqn[kMaxRunM];
    __shared__ float s_w[kMaxRunM][kHeads];
    __shared__ float s_knorm, s_mg[4];

    // Per-row |q_h| norms and awqn (row m handled by warp m; rows >= M idle).
    if (warp < M) {
        const int m = warp;
        float awqn = 0.0f;
#pragma unroll
        for (int h = 0; h < kHeads; ++h) {
            const float4 qv = *reinterpret_cast<const float4*>(iq + (static_cast<size_t>(m) * kHeads + h) * kHeadDim + d0);
            const float n2 = w125_warp_sum(fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w))));
            const float qn = isfinite(n2) ? (sqrtf(n2) * (1.0f + b64::kRelGuardF32)) : INFINITY;
            const float wh = iw_scaled[static_cast<size_t>(m) * kHeads + h];
            if (lane == 0) {
                s_qn[m][h] = qn;
                s_w[m][h] = wh;
                awqn = fmaf(fabsf(wh), qn, awqn);
            }
        }
        if (lane == 0) s_awqn[m] = awqn;
    }
    if (tid == 0) {
        const int eff_past = w125_ld_acq(d_past_len);
        const int total = eff_past + M;
        s_num_blocks = min(max_blocks, (total + kBlockSize - 1) / kBlockSize);
        s_valid = w125_ld_acq(&d_ctrl->valid_full_blocks);
        // Probe backoff: no screen; force the exact linear scan via the overflow flag.
        if (w125_ld_acq(&d_ctrl->probe_backoff) > 0) atomicExch(d_overflow_flag, 1);
    }
    __syncthreads();
    if (w125_ld_acq(d_overflow_flag) != 0) return;
    if (tid < M) s_tau[tid] = b64::b64_u32_to_f32(static_cast<uint32_t>(w125_ld_acq(reinterpret_cast<const int32_t*>(d_tau + tid))));  // coherent float read
    __syncthreads();
    const int num_blocks = s_num_blocks;
    const int valid = s_valid;
    const float knorm_ne_scale = 1.0f + 1.0e-5f;

    const int b_lo = static_cast<int>(blockIdx.x) * kScreenBlocksPerCta;
    const int b_hi = min(b_lo + kScreenBlocksPerCta, num_blocks);

    for (int b = b_lo; b < b_hi; ++b) {
        if (tid == 0) s_meta_u64 = *reinterpret_cast<const uint64_t*>(d_box_meta + b);
        if (tid < kHeadDim) s_mm[tid] = d_box_minmax[static_cast<size_t>(b) * kHeadDim + tid];
        __syncthreads();
        b64::Box64Meta8 meta;
        meta = *reinterpret_cast<const b64::Box64Meta8*>(&s_meta_u64);

        if (tid == 0) {
            // Fail-closed "must keep": block 0 (sink pin), any block at/above the watermark
            // (unbuilt, stale or partial tail), or any non-certified meta.
            bool must = box_must_keep(b, valid, meta);
            for (int g = 0; g < 4; ++g) {
                const float sc = b64::b64_fp16_bits_to_f32(static_cast<uint16_t>(meta.g_scale_flags[g] & b64::kBoxScaleMask));
                if (!isfinite(sc) || sc < 0.0f) must = true;
                s_mg[g] = sc;
            }
            s_must = must ? 1 : 0;
            s_keep = s_must;
        }
        __syncthreads();

        if (s_must == 0) {
            const float sc = s_mg[d0 >> 5];
            float klo0 = 0.0f, klo1 = 0.0f, klo2 = 0.0f, klo3 = 0.0f;
            float khi0 = 0.0f, khi1 = 0.0f, khi2 = 0.0f, khi3 = 0.0f;
            bool ok = true;
            decode_box_dim(s_mm[d0 + 0], sc, klo0, khi0, ok);
            decode_box_dim(s_mm[d0 + 1], sc, klo1, khi1, ok);
            decode_box_dim(s_mm[d0 + 2], sc, klo2, khi2, ok);
            decode_box_dim(s_mm[d0 + 3], sc, klo3, khi3, ok);
            float m2 = fmaxf(fabsf(klo0), fabsf(khi0)); m2 = m2 * m2;
            float t = fmaxf(fabsf(klo1), fabsf(khi1)); m2 = fmaf(t, t, m2);
            t = fmaxf(fabsf(klo2), fabsf(khi2)); m2 = fmaf(t, t, m2);
            t = fmaxf(fabsf(klo3), fabsf(khi3)); m2 = fmaf(t, t, m2);
            const float m2_all = w125_warp_sum(m2);
            const bool all_dims_valid = __ballot_sync(0xFFFFFFFFu, ok) == 0xFFFFFFFFu;
            if (tid == 0) {
                s_knorm = (all_dims_valid && isfinite(m2_all)) ? (sqrtf(m2_all) * (1.0f + b64::kRelGuardF32)) : INFINITY;
            }
            __syncthreads();
            const float knorm = s_knorm;
            if (warp < M && !isfinite(knorm) && lane == 0) atomicExch(&s_keep, 1);   // uncertified box -> keep
            if (warp < M && isfinite(knorm)) {
                const int m = warp;
                const float k_ne = knorm * knorm_ne_scale;
                float ub = 0.0f, sum_aw = 0.0f, extra = 0.0f;
                bool certified = true;
#pragma unroll
                for (int h = 0; h < kHeads && certified; ++h) {
                    const float4 qv = *reinterpret_cast<const float4*>(iq + (static_cast<size_t>(m) * kHeads + h) * kHeadDim + d0);
                    float du, dl, sa;
                    ub_lane_partials(qv.x, qv.y, qv.z, qv.w,
                                     klo0, klo1, klo2, klo3, khi0, khi1, khi2, khi3, du, dl, sa);
                    du = w125_warp_sum(du);
                    dl = w125_warp_sum(dl);
                    sa = w125_warp_sum(sa);
                    certified = ub_head_accumulate(s_w[m][h], du, dl, sa, s_qn[m][h], k_ne, knorm, ub, sum_aw, extra);
                }
                float ubf = b64::kMaxSafeF32Score;
                if (certified) ubf = ub_finish(ub, sum_aw, extra, s_awqn[m], knorm);
                if (lane == 0 && !(ubf < s_tau[m])) atomicExch(&s_keep, 1);
            }
            __syncthreads();
        }

        if (tid == 0 && s_keep != 0) {
            const int pos = atomicAdd(d_num_active, 1);
            if (pos < max_active) d_active[pos] = b;
            else                  atomicExch(d_overflow_flag, 1);
        }
        __syncthreads();
    }
}
// ---------------------------------------------------------------------------
// K5: fail-closed finalize + device stats (1 CTA x 64)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(64)
void w125_b4_box64_finalize_kernel(
    const int32_t* __restrict__ d_past_len,
    W125Box64Ctrl* __restrict__ d_ctrl,          // written: probe_backoff / bypass_streak (device-only state)
    int M, int max_blocks,
    int32_t* __restrict__ d_num_active,
    int32_t* __restrict__ d_overflow_flag,
    W125Box64DevStats* __restrict__ stats)
{
    if (threadIdx.x != 0) return;
    const int eff_past = w125_ld_acq(d_past_len);
    const int total = eff_past + M;
    const int num_blocks = min(max_blocks, (total + kBlockSize - 1) / kBlockSize);
    const int act = w125_ld_acq(d_num_active);
    int ovf = w125_ld_acq(d_overflow_flag);
    const int backoff = w125_ld_acq(&d_ctrl->probe_backoff);
    if (backoff > 0) {
        // Skipped probe: exact linear scan (ovf already set by K4). Exponential backoff countdown.
        int streak = w125_ld_acq(&d_ctrl->bypass_streak);
        const int nb = next_probe_backoff(backoff, streak, /*bypassed=*/true);
        w125_st_rel(&d_ctrl->bypass_streak, streak);
        w125_st_rel(&d_ctrl->probe_backoff, nb);
        atomicAdd(&stats->fb_bypass, 1ULL);
        ovf = 1;
    } else {
        if (ovf != 0) atomicAdd(&stats->fb_overflow, 1ULL);
        if (total > max_blocks * kBlockSize) {
            // Box index would exceed 4,096 blocks: exact linear scan (should be prevented by the host).
            atomicExch(d_overflow_flag, 1);
            atomicAdd(&stats->fb_toolong, 1ULL);
            ovf = 1;
        }
        if (ovf == 0 && !should_keep_active(static_cast<long long>(act), static_cast<long long>(num_blocks))) {
            atomicExch(d_overflow_flag, 1);
            atomicAdd(&stats->fb_bypass, 1ULL);
            ovf = 1;
        }
        // Any exact-linear outcome (overflow, too long, <15 % skip) is a "no prune" step for the
        // exponential probe backoff; a genuinely pruned scan resets the streak.
        int streak = w125_ld_acq(&d_ctrl->bypass_streak);
        const int nb = next_probe_backoff(0, streak, /*bypassed=*/ovf != 0);
        w125_st_rel(&d_ctrl->bypass_streak, streak);
        w125_st_rel(&d_ctrl->probe_backoff, nb);
    }
    atomicAdd(&stats->scans, 1ULL);
    atomicAdd(&stats->blocks_total, static_cast<unsigned long long>(num_blocks));
    atomicAdd(&stats->blocks_active,
              static_cast<unsigned long long>(ovf != 0 ? num_blocks : min(act, num_blocks)));
}

}  // namespace
}  // namespace w125
}  // namespace nemochonk
}  // namespace hf

namespace hf {
namespace nemochonk {
namespace w125 {

bool launch_w125_b4_box64_pruned_scan(
    const float* iq,
    const float* iw_scaled,
    const uint8_t* idx_slot_base,
    float* d_scores_scratch,
    size_t scores_buf_bytes,
    int32_t* d_topk_idx,
    int32_t* d_topk_counts,
    const int32_t* d_past_len,
    int max_seq_cap,
    int M,
    int topk,
    int tau_tokens,
    int max_blocks,
    uint8_t* d_box_minmax_slot,
    b64::Box64Meta8* d_box_meta_slot,
    W125Box64Ctrl* d_ctrl,
    const W125Box64Scratch& scratch,
    b64::StreamHandle stream)
{
    const bool ok_args =
        iq != nullptr && iw_scaled != nullptr && idx_slot_base != nullptr && d_past_len != nullptr &&
        d_scores_scratch != nullptr && d_topk_idx != nullptr && d_topk_counts != nullptr &&
        d_box_minmax_slot != nullptr && d_box_meta_slot != nullptr && d_ctrl != nullptr &&
        scratch.tau_hist != nullptr && scratch.d_tau != nullptr && scratch.d_active != nullptr &&
        scratch.d_num_act != nullptr && scratch.d_ovf != nullptr && scratch.d_stats != nullptr &&
        M > 0 && M <= kMaxRunM && topk > 0 && max_blocks > 0 && max_blocks <= kMaxBlocksPerSlot &&
        tau_tokens > topk && tau_tokens <= kMaxTauTokens && max_seq_cap > 0;
    if (!ok_args) return false;

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int hist_words = static_cast<int>(tau_hist_words());
    const int tiles = (tau_tokens + kBlockSize - 1) / kBlockSize;

    w125_b4_box64_rebuild_kernel<<<dim3(kRebuildCtas), 256, 0, s>>>(
        idx_slot_base, d_past_len, M, max_blocks, hist_words,
        d_box_minmax_slot, d_box_meta_slot, d_ctrl, scratch.tau_hist);
    w125_b4_box64_tau_score_kernel<<<dim3(tiles), 256, 0, s>>>(
        iq, iw_scaled, idx_slot_base, d_past_len, d_ctrl, M, tau_tokens, scratch.tau_hist);
    w125_b4_box64_tau_select_kernel<<<dim3(1), 256, 0, s>>>(
        d_past_len, d_ctrl, M, topk, tau_tokens, max_blocks, scratch.tau_hist, scratch.d_tau,
        scratch.d_num_act, scratch.d_ovf);
    w125_b4_box64_screen_kernel<<<dim3(kScreenCtas), 256, 0, s>>>(
        iq, iw_scaled, d_past_len, M, d_box_minmax_slot, d_box_meta_slot, d_ctrl, scratch.d_tau,
        scratch.d_active, scratch.d_num_act, scratch.d_ovf,
        static_cast<int>(active_list_capacity()), max_blocks);
    w125_b4_box64_finalize_kernel<<<dim3(1), 64, 0, s>>>(
        d_past_len, d_ctrl, M, max_blocks, scratch.d_num_act, scratch.d_ovf, scratch.d_stats);

    if (cudaPeekAtLastError() != cudaSuccess) {
        // A K1..K5 launch failed: the control words are in an unknown state. Never feed them to
        // the scan. Clear the error and run the exact legacy linear scan instead (fail closed).
        (void)cudaGetLastError();
        launch_dsa_idx_stream_decode_i4_fast(
            iq, iw_scaled, idx_slot_base, d_scores_scratch, scores_buf_bytes, d_topk_idx, d_topk_counts,
            /*host_past_len=*/0, d_past_len, max_seq_cap, M, topk, s,
            /*d_early_stop=*/nullptr, /*uniform_prefix_len=*/false,
            /*idx_k_hot=*/nullptr, /*hot_prefix_end=*/0, /*hot_sink_len=*/0, /*hot_ring_cap=*/0,
            /*d_active_blocks=*/nullptr, /*d_num_active=*/nullptr, /*d_overflow_flag=*/nullptr,
            /*active_block_size=*/kBlockSize, /*d_warm_tau=*/nullptr, /*d_prev_topk_out=*/nullptr,
            /*d_anc_bmax_all=*/nullptr, /*d_sid64_ctrl=*/nullptr, /*max_blocks=*/0, /*idx_is_vram=*/0);
        return false;
    }

    // The UNTOUCHED linear kernel, fed with the active-block list (reads only surviving tiles).
    launch_dsa_idx_stream_decode_i4_fast(
        iq, iw_scaled, idx_slot_base, d_scores_scratch, scores_buf_bytes, d_topk_idx, d_topk_counts,
        /*host_past_len=*/0, d_past_len, max_seq_cap, M, topk, s,
        /*d_early_stop=*/nullptr, /*uniform_prefix_len=*/false,
        /*idx_k_hot=*/nullptr, /*hot_prefix_end=*/0, /*hot_sink_len=*/0, /*hot_ring_cap=*/0,
        /*d_active_blocks=*/scratch.d_active, /*d_num_active=*/scratch.d_num_act,
        /*d_overflow_flag=*/scratch.d_ovf,
        /*active_block_size=*/kBlockSize, /*d_warm_tau=*/nullptr, /*d_prev_topk_out=*/nullptr,
        /*d_anc_bmax_all=*/nullptr, /*d_sid64_ctrl=*/nullptr, /*max_blocks=*/0, /*idx_is_vram=*/0);
    return true;
}

}  // namespace w125
}  // namespace nemochonk
}  // namespace hf

#endif  // W125_B4_BOX64_HAS_HIP
