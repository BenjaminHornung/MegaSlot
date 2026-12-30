#pragma once

#include "nemochonk_moe_pool.cuh"
#include "nemochonk_w92_w2_dyn_lds.hpp"
#include "env_compat.hpp"
#include "m56_fast_path.hpp"
#include "arena_allocator.cuh"
#include "graph_any_order.hpp"
#include "exl3_sm86/mcg_codebook.cuh"
#include "hipblaslt_compat.hpp"
#include "nemochonk_mxfp4_cpu.hpp"
#if defined(NEFON_HAS_OPUS_K1_K2_K3) && NEFON_HAS_OPUS_K1_K2_K3
#include "nemochonk_opus_k1_moe_wmma.cuh"
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#include "win_compat.hpp"
#else
#include <sys/mman.h>
#endif

namespace hf::nemochonk {
namespace {

// ===== NC_EXL3_NBLOCK_LAYOUT_BEGIN (extracted verbatim by the Sprint-2A CPU bijection test) =====
// Sprint-2A: N-Block-Outer / K-contiguous EXL3 trellis layout (NEFON_EXL3_MOE_NBLOCK_OUTER=1).
//
//   OLD (K-outer / N-inner):  tile(kt, nt) @ (kt * n_tiles + nt) * TILE_U32
//   NEW (N-block-outer):      [n_blk128][k_grp8][n_tile_in_blk(8)][k_tile_in_grp(8)][TILE_U32]
//
//     nb = nt >> 3 ;  j  = nt & 7       (8 n-tiles = 128 output columns per n-block)
//     kg = kt >> 3 ;  kq = kt & 7       (8 k-tiles = 128 reduction rows per k-group)
//     KGC = k_tiles >> 3 = K / 128
//
//     tile(kt, nt) @ ((((nb * KGC + kg) << 3) + j) * 8 + kq) * TILE_U32
//
// A warp granule (nb, kg, j) is 8 CONTIGUOUS k-tiles = 8 * TILE_U32 u32:
//   512 B for w1 (K_BITS=2,  TILE_U32=16) -> global_load_dwordx4 (32 lanes x 16 B)
//   384 B for w2 (K_BITS=15, TILE_U32=12) -> global_load_dwordx3 (32 lanes x 12 B)
// The mapping is a pure bijection over [0, k_tiles * n_tiles): the total byte count is
// unchanged, so the repack costs 0 B of extra VRAM.
constexpr int NC_EXL3_NB_N = 8;  // n-tiles per 128-column n-block
constexpr int NC_EXL3_NB_K = 8;  // k-tiles per 128-row k-group == warp granule depth

static __host__ __device__ __forceinline__ constexpr bool nc_exl3_nblock_dims_ok(
    int k_tiles, int n_tiles) noexcept
{
    return k_tiles > 0 && n_tiles > 0 &&
           (k_tiles % NC_EXL3_NB_K) == 0 && (n_tiles % NC_EXL3_NB_N) == 0;
}

// Linear tile index (in whole tiles) of tile (kt, nt) under the N-Block-Outer layout.
static __host__ __device__ __forceinline__ constexpr size_t nc_exl3_nblock_tile_index(
    int kt, int nt, int k_tiles) noexcept
{
    const size_t kgc = static_cast<size_t>(k_tiles >> 3);
    const size_t nb  = static_cast<size_t>(nt >> 3);
    const size_t j   = static_cast<size_t>(nt & 7);
    const size_t kg  = static_cast<size_t>(kt >> 3);
    const size_t kq  = static_cast<size_t>(kt & 7);
    return ((((nb * kgc + kg) << 3) + j) << 3) + kq;
}

// u32 offset of tile (kt, nt).
static __host__ __device__ __forceinline__ constexpr size_t nc_exl3_nblock_u32_offset(
    int kt, int nt, int k_tiles, int tile_u32) noexcept
{
    return nc_exl3_nblock_tile_index(kt, nt, k_tiles) * static_cast<size_t>(tile_u32);
}

// u32 offset of the 8-k-tile warp granule containing tile (kt, nt) (kq is forced to 0).
static __host__ __device__ __forceinline__ constexpr size_t nc_exl3_nblock_granule_u32_offset(
    int kt, int nt, int k_tiles, int tile_u32) noexcept
{
    return (nc_exl3_nblock_tile_index(kt, nt, k_tiles) & ~static_cast<size_t>(7)) *
           static_cast<size_t>(tile_u32);
}

// All sliced readers start on a K granule. A pair of adjacent N tiles
// always starts at an even nt, so both belong to the same N block.
template <bool NB_OUTER>
static __host__ __device__ __forceinline__ constexpr size_t nc_exl3_tile_u32_offset(
    int kt, int nt, int n_tiles, int k_tiles, int tile_u32) noexcept
{
    if constexpr (NB_OUTER) return nc_exl3_nblock_u32_offset(kt, nt, k_tiles, tile_u32);
    return (static_cast<size_t>(kt) * n_tiles + nt) * tile_u32;
}

// Advance a pipelined fetch (not the tile currently being consumed).
// At a boundary skip the other seven N columns. Do not jump past the
// allocation after the final fetch. Strides can be in bytes or words.
template <bool NB_OUTER, int Steps = 8, typename T>
static __host__ __device__ __forceinline__ constexpr T nc_exl3_fetch_step(T stride, int remaining) noexcept
{
    if constexpr (NB_OUTER) {
        if (remaining > 1 && (remaining & (Steps - 1)) == 1) return stride * (1 + 7 * Steps);
    }
    return stride;
}

static __host__ __device__ __forceinline__ constexpr int nc_exl3_pair_lane(int lane) noexcept {
    return (lane & 15) + (lane >> 4) * (8 * 16);
}


// Destination-linear permuting copy: sequential 8*TILE_U32-byte granule stores,
// gathered k-strided loads. Emits exactly the order of nc_exl3_nblock_tile_index().
inline void nc_exl3_nblock_repack_host(
    uint8_t* __restrict__ dst, const uint8_t* __restrict__ src,
    int k_tiles, int n_tiles, int tile_u32) noexcept
{
    const size_t tb  = static_cast<size_t>(tile_u32) * sizeof(uint32_t);  // bytes per 16x16 tile
    const size_t ktb = static_cast<size_t>(n_tiles) * tb;                 // source stride of one k-tile row
    const size_t KGC = static_cast<size_t>(k_tiles) >> 3;
    const size_t NBC = static_cast<size_t>(n_tiles) >> 3;
    uint8_t* w = dst;
    for (size_t nb = 0; nb < NBC; ++nb) {
        for (size_t kg = 0; kg < KGC; ++kg) {
            for (size_t j = 0; j < NC_EXL3_NB_N; ++j) {
                const uint8_t* s = src + (kg << 3) * ktb + ((nb << 3) + j) * tb;
                for (size_t kq = 0; kq < NC_EXL3_NB_K; ++kq) {
                    std::memcpy(w, s, tb);
                    w += tb;
                    s += ktb;
                }
            }
        }
    }
}
// Wide granule load/store types. 4-byte alignment is all the EXL3 granule base needs
// (tile_index * TILE_U32 u32, TILE_U32 % 4 == 0) and is what global_load_dwordx3 /
// ds_write_b96 require; dwordx4 / ds_write_b128 get their 16 B from TILE_U32 % 4 == 0.
struct __align__(4) nc_u96  { uint32_t x, y, z; };
struct __align__(16) nc_u128 { uint32_t x, y, z, w; };
// Avoid empty aligned splits: every partial consumed by the reducer must be written.
inline constexpr int nc_exl3_nblock_grid(int groups, int requested) noexcept {
    if (groups <= 0 || requested <= 0) return 1;
    const int per = (groups + requested - 1) / requested;
    return (groups + per - 1) / per;
}
// ===== NC_EXL3_NBLOCK_LAYOUT_END =====

// EXL3_GRP_MAX_PAIRS, EXL3_GRP_MAX_M, EXL3_GRP_PLAN_BYTES, and Exl3GroupPlanDev
// are defined in include/nemochonk_moe_pool.cuh (shared with nemochonk_w81_gdp_router.cu).
static constexpr int EXL3_PF_TILE_M     = 64;  // WMMA/MMA grouped prefill tile size (up to 64 tokens/tile = 4x16 WMMA!)
static constexpr int EXL3_PF_TILE_M_128 = 128; // Shared-LDS DB WMMA grouped prefill tile size (up to 128 tokens/tile = 8x16 WMMA!)
static constexpr int EXL3_PF_FUSED_TILE_M = 32; // Fused W1->W2 grouped prefill tile size (up to 32 tokens/tile = 2x16 WMMA!)
static constexpr int EXL3_PF_MAX_GRP_PAIRS = 8448; // Expert-tile group pair cap: 5 balanced groups @ tp=40960, 77 MiB @ L=768,FF=4096 (inside 96 MiB MALL)
static constexpr int EXL3_PF_MALL_CAP_PAIRS = 4096; // W29-10 opt-in MALL-pinned micro-group cap: <= 32 MiB a1_rot @ FF=4096 (33.3% of 96 MiB MALL)
static constexpr size_t EXL3_PF_MALL_A1_ROT_CAP_BYTES = 32ULL << 20;
static_assert(EXL3_PF_MALL_CAP_PAIRS < EXL3_PF_MAX_GRP_PAIRS,
              "MALL-pinned group cap must never exceed legacy group cap");
static_assert(static_cast<size_t>(EXL3_PF_MALL_CAP_PAIRS) * 4096ULL * sizeof(half) == EXL3_PF_MALL_A1_ROT_CAP_BYTES,
              "4096 pairs x FF=4096 FP16 must equal 32 MiB a1_rot");
static constexpr int EXL3_PF_BUCKETS = 3;            // tile size buckets per group: BM = 64, 128, 256
static constexpr int EXL3_PF_HOT_MIN_PAIRS = 129;     // min pairs of a BM=256 tile (NEFON_EXL3_MOE_PF_BM256=1; override NEFON_EXL3_MOE_PF_HOT_MIN_PAIRS)
static constexpr int EXL3_PREFILL_LDS_MAX_E = 1024;

// Lightweight view shared by M=2..17 (Exl3GroupPlanDev) and M>17 (tiled prefill plan).
struct Exl3GroupPlanView {
    const int32_t* num_uniq;
    const int32_t* uniq_e;
    const int32_t* uniq_cnt;
    const int32_t* uniq_pairs; // [max_tiles, TILE_M] row-major
    const int32_t* uniq_base;  // [max_tiles] exclusive prefix sum of uniq_cnt (for compact tile-blocked layout)
    const int32_t* uniq_idx = nullptr; // optional indirection table for bucketed launches (uniq_m / nm1 / nm2 / nm34)
    const int32_t* uniq_start = nullptr; // optional device-resident starting global tile index for contiguous tile groups
};
// The graph analysis (graph_any_order.hpp) reads this struct as a list of const pointers. Adapt it if a field changes.
static_assert(sizeof(Exl3GroupPlanView) == any_order::kGroupPlanReads * sizeof(void*),
              "graph_any_order.hpp: Exl3GroupPlanView is not a list of const pointers any more");

// Pointers read out of Exl3MoeExpertDev have no known address space, so LLVM emits flat_load for
// them. Flat loads also count in lgkmcnt, which makes LDS reads (staged activations, WMMA inputs)
// wait for the weight fetches. Expert data is always global memory; say so and get global_load.
template <typename T>
static __device__ __forceinline__ const T* nc_exl3_as_global(const T* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    // Via an integer: LLVM folds a direct flat -> global -> flat cast pair away again.
    using GlobalPtr = const __attribute__((address_space(1))) T*;
    return (const T*)(GlobalPtr)reinterpret_cast<uintptr_t>(p);
#else
    return p;
#endif
}

// Wave-98: Opt-in RDNA3 gfx1100 slc+dlc (aux=6) 64-bit load for 1-touch 512E MoE
// w1_svh / w2_suh / w1_suh scale vectors (~11.6 MiB/step).
// uniform_base must be wave-uniform (same expert e across the wave); elem_off_half is per-lane.
// Placed outside #if NC_EXL3_HAS_RAW_BUF_LOAD so Clang's HIP host pass sees the declaration!
template <bool W96_MALL_COLOR_OPT = false>
static __device__ __forceinline__ uint2 nc_exl3_ld_scale_u2(
    const half* uniform_base, uint32_t elem_off_half)
{
    if constexpr (W96_MALL_COLOR_OPT) {
#if defined(__HIP_DEVICE_COMPILE__) && \
    __has_builtin(__builtin_amdgcn_make_buffer_rsrc) && \
    __has_builtin(__builtin_amdgcn_raw_buffer_load_b64) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__))
        const uint64_t a = reinterpret_cast<uint64_t>(uniform_base);
        const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a));
        const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a >> 32));
        using GlobalMutU32 = uint32_t __attribute__((address_space(1)))*;
        const GlobalMutU32 g = reinterpret_cast<GlobalMutU32>(
            static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
        const __amdgpu_buffer_rsrc_t rsrc = __builtin_amdgcn_make_buffer_rsrc(g, 0, 0xFFFFFFFFu, 0x31004000u);
        using u32x2_t = uint32_t __attribute__((ext_vector_type(2)));
        const u32x2_t v = __builtin_amdgcn_raw_buffer_load_b64(rsrc, elem_off_half << 1, 0, 6);
        return make_uint2(v.x, v.y);
#else
        return *nc_exl3_as_global(reinterpret_cast<const uint2*>(uniform_base + elem_off_half));
#endif
    } else {
        return *nc_exl3_as_global(reinterpret_cast<const uint2*>(uniform_base + elem_off_half));
    }
}

// hf::ld_weight for 32-bit trellis words that performs the access itself through a global pointer,
// so the load cannot degrade to flat_load even if the caller's pointer lost its address space.
template <bool NT>
static __device__ __forceinline__ uint32_t nc_exl3_ld_weight_global(const uint32_t* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    const auto* g = (const __attribute__((address_space(1))) uint32_t*)p;
    if constexpr (NT) {
        return __builtin_nontemporal_load(g);
    } else {
        return *g;
    }
#else
    return hf::ld_weight<NT>(p);
#endif
}

static __device__ __forceinline__ float nc_exl3_dot2_f16_acc(uint32_t u, uint32_t v, float acc) {
#if defined(__HIP_PLATFORM_AMD__)
    return hf::dot2_f16_acc(u, v, acc);
#else
    const float2 fu = __half22float2(*reinterpret_cast<const half2*>(&u));
    const float2 fv = __half22float2(*reinterpret_cast<const half2*>(&v));
    return fmaf(fu.x, fv.x, fmaf(fu.y, fv.y, acc));
#endif
}

static __device__ __forceinline__ uint32_t nc_warp_ballot32(bool pred) {
#if defined(__HIP_PLATFORM_AMD__)
    return static_cast<uint32_t>(__ballot(pred) & 0xFFFFFFFFULL);
#else
    return __ballot_sync(0xFFFFFFFFu, pred);
#endif
}

// ============================================================================
// Portable CUDA+HIP Deterministic Last-CTA Epilogue & A1 LDS Staging Helpers
// (Mirrors proven pattern in exl3_sm86/moe_trellis_verify.cu; zero atomics on y_out!)
// ============================================================================
static constexpr int EXL3_W2_DONE_STRIDE = 32; // 128 B/counter -> zero L2 false sharing
static_assert(w92::kW92W2DynCounterStride == EXL3_W2_DONE_STRIDE,
              "W92 dyn counter stride must match EXL3_W2_DONE_STRIDE");

static __device__ __forceinline__ void nc_exl3_epilogue_acquire_fence() {
#if defined(__HIP_PLATFORM_AMD__)
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
#else
    __threadfence();
#endif
}

static __device__ __forceinline__ float4 nc_exl3_ld_coh_f32x4(const float* p) {
#if defined(__HIP_PLATFORM_AMD__)
    return *reinterpret_cast<const float4*>(p);
#elif defined(__CUDA_ARCH__)
    float4 r;
    r.x = __ldcg(p + 0);
    r.y = __ldcg(p + 1);
    r.z = __ldcg(p + 2);
    r.w = __ldcg(p + 3);
    return r;
#else
    return *reinterpret_cast<const float4*>(p);
#endif
}

static __device__ __forceinline__ void nc_exl3_lds_sync() {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

// done_slot is a PERSISTENT device buffer reused by every layer and every decode step (it is
// allocated and zeroed once at pool init), so correctness rests entirely on exactly one arrival
// per nb observing old + n_arr == total_arrivals and storing 0 back. The single-arrival fast
// path below skips both the atomic and that store. It is only reachable when the calling CTA is
// the sole contributor for this nb (so the slot is already 0) and only in compact-worklist mode,
// where total_arrivals == sum(n_arr) exactly because w2_grp_other_n is nullptr. Rather than rely
// on that invariant holding for every future caller, store 0 unconditionally: one relaxed store
// on a cold path buys immunity to the whole "counter poisoned across layers -> the fused reduce
// never fires -> stale y_out_f32" failure class.
static __device__ __forceinline__ int nc_exl3_splitk_arrive_last_n(
    uint32_t* done_slot, int total_arrivals, int n_arr)
{
    if (done_slot == nullptr || n_arr <= 0 || total_arrivals <= 0) return 0;
    int is_last = 1;
    if (total_arrivals > n_arr) {
        const unsigned int n_u = static_cast<unsigned int>(n_arr);
        const unsigned int t_u = static_cast<unsigned int>(total_arrivals);
#if defined(__HIP_PLATFORM_AMD__)
        const unsigned int old = __scoped_atomic_fetch_add(
            done_slot, n_u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
#else
        __threadfence();
        const unsigned int old = atomicAdd(done_slot, n_u);
#endif
        // Overflow-proof single-crossing guard (0 < n_u < t_u <= INT_MAX):
        // (old - (t_u - n_u)) < n_u holds iff (t_u - n_u) <= old < t_u.
        is_last = (static_cast<unsigned int>(old - (t_u - n_u)) < n_u) ? 1 : 0;
    }
    if (is_last) {
#if defined(__HIP_PLATFORM_AMD__)
        __scoped_atomic_store_n(done_slot, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
#else
        *done_slot = 0u;
#endif
    }
    return is_last;
}

static __device__ __forceinline__ int nc_exl3_splitk_arrive_last(
    uint32_t* done_slot, int total_arrivals)
{
    return nc_exl3_splitk_arrive_last_n(done_slot, total_arrivals, 1);
}

// Cooperatively stage cnt rows of a1_rot[pair_ids[m]][k_start*16 .. k_end*16-1] into LDS.
// Requires 128 threads/CTA, slice_u32 = (k_end-k_start)*8 (multiple of 8), row_u32 multiple of 4.
static __device__ __forceinline__ void nc_exl3_stage_a1_lds(
    uint32_t* __restrict__ s_a1_u32,
    const uint32_t* __restrict__ a1_u32,
    const int32_t* pair_ids,
    int cnt,
    int row_u32,
    int k_start_u32,
    int slice_u32)
{
    const int slice_u4 = slice_u32 >> 2;
    const int tid = threadIdx.x;
    for (int m = 0; m < cnt; ++m) {
        const uint4* g_u4 = reinterpret_cast<const uint4*>(
            a1_u32 + static_cast<size_t>(pair_ids[m]) * static_cast<size_t>(row_u32) + k_start_u32);
        uint4* dst_u4 = reinterpret_cast<uint4*>(s_a1_u32 + m * slice_u32);
        for (int c = tid; c < slice_u4; c += 128) {
            dst_u4[c] = __ldg(g_u4 + c);
        }
    }
}

// Exact bit-compatible W2 split-K reduce body executed by the single winning last CTA (4 warps).
// Preserves the exact 8-slot reduction tree of nemochonk_exl3_moe_w2_reduce_kernel.
template <bool W96_MALL_COLOR_OPT = false>
static __device__ __forceinline__ void nc_exl3_w2_reduce_body(
    float s_acc[8][128],
    const float* __restrict__ partials,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const Exl3MoeExpertDev* __restrict__ experts,
    float* __restrict__ y_out_f32,
    int nb, int L, int M, int K, int E, int k_grid,
    bool add_to_y)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int loc  = lane << 2;
    const int col  = (nb << 7) + loc;
    const int total_pairs = M * K;
    const size_t stride_kp = static_cast<size_t>(total_pairs) * static_cast<size_t>(L);
    const int active = min(8, K);

    for (int m = 0; m < M; ++m) {
        for (int slot = warp; slot < active; slot += 4) {
            float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
            for (int ks = slot; ks < K; ks += 8) {
                const int pair = m * K + ks;
                const int e    = topk_ids[pair];
                if (e < 0 || e >= E) continue;
                const Exl3MoeExpertDev& ex = experts[e];
                if (!ex.w2_trellis || !ex.w2_svh) continue;
                const float wt = topk_w[pair];

                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                const float* pp = partials + static_cast<size_t>(pair) * static_cast<size_t>(L) + col;
                if (k_grid == 8) {
                    const float4 f0 = nc_exl3_ld_coh_f32x4(pp + 0 * stride_kp);
                    const float4 f1 = nc_exl3_ld_coh_f32x4(pp + 1 * stride_kp);
                    const float4 f2 = nc_exl3_ld_coh_f32x4(pp + 2 * stride_kp);
                    const float4 f3 = nc_exl3_ld_coh_f32x4(pp + 3 * stride_kp);
                    const float4 f4 = nc_exl3_ld_coh_f32x4(pp + 4 * stride_kp);
                    const float4 f5 = nc_exl3_ld_coh_f32x4(pp + 5 * stride_kp);
                    const float4 f6 = nc_exl3_ld_coh_f32x4(pp + 6 * stride_kp);
                    const float4 f7 = nc_exl3_ld_coh_f32x4(pp + 7 * stride_kp);
                    v0 = ((f0.x + f1.x) + (f2.x + f3.x)) + ((f4.x + f5.x) + (f6.x + f7.x));
                    v1 = ((f0.y + f1.y) + (f2.y + f3.y)) + ((f4.y + f5.y) + (f6.y + f7.y));
                    v2 = ((f0.z + f1.z) + (f2.z + f3.z)) + ((f4.z + f5.z) + (f6.z + f7.z));
                    v3 = ((f0.w + f1.w) + (f2.w + f3.w)) + ((f4.w + f5.w) + (f6.w + f7.w));
                } else if (k_grid == 4) {
                    const float4 f0 = nc_exl3_ld_coh_f32x4(pp + 0 * stride_kp);
                    const float4 f1 = nc_exl3_ld_coh_f32x4(pp + 1 * stride_kp);
                    const float4 f2 = nc_exl3_ld_coh_f32x4(pp + 2 * stride_kp);
                    const float4 f3 = nc_exl3_ld_coh_f32x4(pp + 3 * stride_kp);
                    v0 = (f0.x + f1.x) + (f2.x + f3.x);
                    v1 = (f0.y + f1.y) + (f2.y + f3.y);
                    v2 = (f0.z + f1.z) + (f2.z + f3.z);
                    v3 = (f0.w + f1.w) + (f2.w + f3.w);
                } else {
                    for (int kp = 0; kp < k_grid; ++kp) {
                        const float4 f = nc_exl3_ld_coh_f32x4(pp + static_cast<size_t>(kp) * stride_kp);
                        v0 += f.x; v1 += f.y; v2 += f.z; v3 += f.w;
                    }
                }
                hf::wht128_warp_f32(v0, v1, v2, v3, lane);

                const uint2 sv = nc_exl3_ld_scale_u2<W96_MALL_COLOR_OPT>(ex.w2_svh, static_cast<uint32_t>(col));
                const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
                const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
                sum0 = fmaf(v0 * __low2float(s0),  wt, sum0);
                sum1 = fmaf(v1 * __high2float(s0), wt, sum1);
                sum2 = fmaf(v2 * __low2float(s1),  wt, sum2);
                sum3 = fmaf(v3 * __high2float(s1), wt, sum3);
            }
            *reinterpret_cast<float4*>(&s_acc[slot][loc]) = make_float4(sum0, sum1, sum2, sum3);
        }
        __syncthreads();

        if (warp == 0) {
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            for (int w = 0; w < active; ++w) {
                const float4 f = *reinterpret_cast<const float4*>(&s_acc[w][loc]);
                t0 += f.x; t1 += f.y; t2 += f.z; t3 += f.w;
            }
            float* dst = y_out_f32 + static_cast<size_t>(m) * static_cast<size_t>(L) + col;
            if (add_to_y) {
                const float4 prev = *reinterpret_cast<const float4*>(dst);
                *reinterpret_cast<float4*>(dst) = make_float4(prev.x + t0, prev.y + t1, prev.z + t2, prev.w + t3);
            } else {
                *reinterpret_cast<float4*>(dst) = make_float4(t0, t1, t2, t3);
            }
        }
        if (m + 1 < M) {
            __syncthreads();
        }
    }
}

template <bool W96_MALL_COLOR_OPT = false>
static __device__ __forceinline__ void nc_exl3_w2_fused_epilogue_sacc_n(
    float s_acc[8][128],
    const float* __restrict__ partials,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const Exl3MoeExpertDev* __restrict__ experts,
    float* __restrict__ y_out_f32,
    uint32_t* __restrict__ done_counters,
    int nb, int total_arrivals, int n_arr, int L, int M, int K, int E, int k_grid,
    bool add_to_y)
{
    __syncthreads();
    __shared__ int s_is_last;
    if (threadIdx.x == 0) {
        s_is_last = (total_arrivals > 0 && n_arr > 0 && done_counters != nullptr)
            ? nc_exl3_splitk_arrive_last_n(
                  done_counters + static_cast<uint32_t>(nb) * static_cast<uint32_t>(EXL3_W2_DONE_STRIDE),
                  total_arrivals, n_arr)
            : 0;
    }
    nc_exl3_lds_sync();
    if (!s_is_last) return;
    nc_exl3_epilogue_acquire_fence();
    nc_exl3_w2_reduce_body<W96_MALL_COLOR_OPT>(
        s_acc, partials, topk_ids, topk_w, experts, y_out_f32,
        nb, L, M, K, E, k_grid, add_to_y);
}

static __device__ __forceinline__ void nc_exl3_w2_fused_epilogue_sacc(
    float s_acc[8][128],
    const float* __restrict__ partials,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const Exl3MoeExpertDev* __restrict__ experts,
    float* __restrict__ y_out_f32,
    uint32_t* __restrict__ done_counters,
    int nb, int total_arrivals, int L, int M, int K, int E, int k_grid,
    bool add_to_y)
{
    nc_exl3_w2_fused_epilogue_sacc_n(
        s_acc, partials, topk_ids, topk_w, experts, y_out_f32,
        done_counters, nb, total_arrivals, 1, L, M, K, E, k_grid, add_to_y);
}

static __device__ __forceinline__ void nc_exl3_w2_fused_epilogue_static_n(
    const float* __restrict__ partials,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const Exl3MoeExpertDev* __restrict__ experts,
    float* __restrict__ y_out_f32,
    uint32_t* __restrict__ done_counters,
    int nb, int total_arrivals, int n_arr, int L, int M, int K, int E, int k_grid,
    bool add_to_y)
{
    __shared__ float s_acc[8][128];
    nc_exl3_w2_fused_epilogue_sacc_n(
        s_acc, partials, topk_ids, topk_w, experts, y_out_f32,
        done_counters, nb, total_arrivals, n_arr, L, M, K, E, k_grid, add_to_y);
}

static __device__ __forceinline__ void nc_exl3_w2_fused_epilogue_static(
    const float* __restrict__ partials,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const Exl3MoeExpertDev* __restrict__ experts,
    float* __restrict__ y_out_f32,
    uint32_t* __restrict__ done_counters,
    int nb, int total_arrivals, int L, int M, int K, int E, int k_grid,
    bool add_to_y)
{
    nc_exl3_w2_fused_epilogue_static_n(
        partials, topk_ids, topk_w, experts, y_out_f32,
        done_counters, nb, total_arrivals, 1, L, M, K, E, k_grid, add_to_y);
}

// VOPD-eligible left-shift EXL3 2-bit decode:
// ((val << (16 - r)) >> 16) == (val >> r) & 0xFFFFu for all uint32_t val.
// On gfx11, v_lshlrev_b32 is VOPD-eligible (vs non-VOPD v_lshrrev_b32), and
// BIAS_FREE=true skips the per-pair v_pk_fma_f16 (compensated once post-WHT/per-slice).
template <bool BIAS_FREE = false>
static __device__ __forceinline__ void nc_dq8_2bit_decode_vopd(
    uint32_t val,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3)
{
    if constexpr (BIAS_FREE) {
        a0 = hf::decode_mul1_biasfree_pair_u32<true, true>(val << 2,  val << 4);
        a2 = hf::decode_mul1_biasfree_pair_u32<true, true>(val << 6,  val << 8);
        a1 = hf::decode_mul1_biasfree_pair_u32<true, true>(val << 10, val << 12);
        a3 = hf::decode_mul1_biasfree_pair_u32<true, false>(val << 14, val);
    } else {
        const half2 f00 = hf::decode_mul1_2_u16_hi<true, true>(val << 2,  val << 4);
        const half2 f01 = hf::decode_mul1_2_u16_hi<true, true>(val << 6,  val << 8);
        const half2 f10 = hf::decode_mul1_2_u16_hi<true, true>(val << 10, val << 12);
        const half2 f11 = hf::decode_mul1_2_u16_hi<true, false>(val << 14, val);
        a0 = *reinterpret_cast<const uint32_t*>(&f00);
        a1 = *reinterpret_cast<const uint32_t*>(&f10);
        a2 = *reinterpret_cast<const uint32_t*>(&f01);
        a3 = *reinterpret_cast<const uint32_t*>(&f11);
    }
}

// Direct-L1 zero-shuffle 2-bit VarA decode helper (eliminates 2x __shfl_sync / ds_bpermute per 8 weights!)
template <bool BIAS_FREE = false>
static __device__ __forceinline__ void nc_dq8_2bit_from_words(
    uint32_t u_lo,
    uint32_t u_hi,
    uint32_t sh,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3)
{
    nc_dq8_2bit_decode_vopd<BIAS_FREE>(__funnelshift_r(u_lo, u_hi, sh), a0, a1, a2, a3);
}

template <bool NT, bool BIAS_FREE = false>
static __device__ __forceinline__ void nc_dq8_2bit_vara(
    const uint32_t* __restrict__ tile_ptr,
    uint32_t i_lo,
    uint32_t i_hi,
    uint32_t sh,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3)
{
    const uint32_t u_lo = nc_exl3_ld_weight_global<NT>(tile_ptr + i_lo);
    const uint32_t u_hi = nc_exl3_ld_weight_global<NT>(tile_ptr + i_hi);
    nc_dq8_2bit_from_words<BIAS_FREE>(u_lo, u_hi, sh, a0, a1, a2, a3);
}

// Decode half of a full-warp 2-tile 2-bit register bundle (which=0 -> lanes 0..15, which=1 -> lanes 16..31).
template <int WHICH, bool BIAS_FREE = false>
static __device__ __forceinline__ void nc_dq8_2bit_from_pair(
    uint32_t reg_pair,
    uint32_t i_lo,
    uint32_t i_hi,
    uint32_t sh,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3)
{
    constexpr uint32_t BASE = (WHICH == 0) ? 0u : 16u;
    const uint32_t u_lo = __shfl_sync(0xFFFFFFFFu, reg_pair, BASE + i_lo);
    const uint32_t u_hi = __shfl_sync(0xFFFFFFFFu, reg_pair, BASE + i_hi);
    nc_dq8_2bit_decode_vopd<BIAS_FREE>(__funnelshift_r(u_lo, u_hi, sh), a0, a1, a2, a3);
}

// Decode 3-bit EXL3 tile from already-prefetched (u0, u1, u2) registers (bit-exact with dq8_mul1_3bit_reg_mma_a).
static __device__ __forceinline__ void nc_dq8_3bit_from_regs(
    uint32_t u0, uint32_t u1, uint32_t u2,
    uint32_t sh,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3)
{
    const uint32_t lo  = __funnelshift_r(u2, u1, sh);
    const uint32_t mid = __funnelshift_r(u1, u0, sh);
    uint32_t s, w0, w1, w2, w3, w4, w5, w6, w7;
    HF_FSHF_IMM(s, lo, mid, 18);
    w7 = lo & 0xFFFFu;
    HF_BFE16_IMM(w6, lo, 3);
    HF_BFE16_IMM(w5, lo, 6);
    HF_BFE16_IMM(w4, lo, 9);
    HF_BFE16_IMM(w3, lo, 12);
    HF_BFE16_IMM(w2, lo, 15);
    w1 = s & 0xFFFFu;
    HF_BFE16_IMM(w0, s, 3);
    const half2 f00 = hf::decode_mul1_2_u16(w0, w1);
    const half2 f01 = hf::decode_mul1_2_u16(w2, w3);
    const half2 f10 = hf::decode_mul1_2_u16(w4, w5);
    const half2 f11 = hf::decode_mul1_2_u16(w6, w7);
    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

// Decode half-integer EXL3 tile (KA=2 -> 2.5 bpw) from already-prefetched (u_a7, u_b7, u_a3, u_b3) registers.
// Bit-exact with hf::dq8_half_mul1_mma_a<KA, NT>.
template <int KA>
static __device__ __forceinline__ void nc_dq8_half_from_regs(
    uint32_t u_a7, uint32_t u_b7, uint32_t u_a3, uint32_t u_b3,
    uint32_t s7, uint32_t s3,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3)
{
    const uint32_t t7 = __funnelshift_r(u_b7, u_a7, s7);
    const uint32_t w7 = t7 & 0xFFFFu;
    const uint32_t w6 = hf::exl3_bfe16_const<KA + 1>(t7);
    const uint32_t w5 = hf::exl3_bfe16_const<2 * KA + 1>(t7);
    const uint32_t w4 = hf::exl3_bfe16_const<3 * KA + 2>(t7);

    const uint32_t t3 = __funnelshift_r(u_b3, u_a3, s3);
    const uint32_t w3 = t3 & 0xFFFFu;
    const uint32_t w2 = hf::exl3_bfe16_const<KA + 1>(t3);
    const uint32_t w1 = hf::exl3_bfe16_const<2 * KA + 1>(t3);
    const uint32_t w0 = hf::exl3_bfe16_const<3 * KA + 2>(t3);

    const half2 f00 = hf::decode_mul1_2_u16(w0, w1);
    const half2 f01 = hf::decode_mul1_2_u16(w2, w3);
    const half2 f10 = hf::decode_mul1_2_u16(w4, w5);
    const half2 f11 = hf::decode_mul1_2_u16(w6, w7);

    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

// Bit-exact 2-DWORD K_BITS=15 (1.5 bpw) decode helper matching hf::dq8_half_mul1_mma_a<1, NT>
// and hf::BiasFreeLanePlan<15> (2 ld_weight calls + 1 funnel shift vs 4 loads + 2 shifts).
static __device__ __forceinline__ uint32_t nc_pack_bf15_meta(int lane_id) {
    const hf::BiasFreeLanePlan<15> pl = hf::make_biasfree_lane_plan<15>(lane_id);
    return pl.off[0] | (pl.off[1] << 5) | (pl.sh[0] << 10); // fits in 15 bits (1 VGPR!)
}

template <bool BIAS_FREE = false>
static __device__ __forceinline__ void nc_dq8_15bit_from_2u32(
    uint32_t r0, uint32_t r1, uint32_t sh,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3)
{
    const uint32_t u = __funnelshift_r(r1, r0, sh);
    // VOPD-eligible left-shifts (u << (16 - r)) with HI=true select bits [r+15:r] == (u >> r) & 0xFFFFu.
    if constexpr (BIAS_FREE) {
        a0 = hf::decode_mul1_biasfree_pair_u32<true, true>(u << 5,  u << 7);
        a2 = hf::decode_mul1_biasfree_pair_u32<true, true>(u << 8,  u << 10);
        a1 = hf::decode_mul1_biasfree_pair_u32<true, true>(u << 11, u << 13);
        a3 = hf::decode_mul1_biasfree_pair_u32<true, false>(u << 14, u);
    } else {
        const half2 f00 = hf::decode_mul1_2_u16_hi<true, true>(u << 5,  u << 7);
        const half2 f01 = hf::decode_mul1_2_u16_hi<true, true>(u << 8,  u << 10);
        const half2 f10 = hf::decode_mul1_2_u16_hi<true, true>(u << 11, u << 13);
        const half2 f11 = hf::decode_mul1_2_u16_hi<true, false>(u << 14, u);
        a0 = *reinterpret_cast<const uint32_t*>(&f00);
        a1 = *reinterpret_cast<const uint32_t*>(&f10);
        a2 = *reinterpret_cast<const uint32_t*>(&f01);
        a3 = *reinterpret_cast<const uint32_t*>(&f11);
    }
}

// Warp-uniform sum of packed FP16 activation slice in FP32 for bias-free EXL3 compensation.
template <bool FROM_LDS>
static __device__ __forceinline__ float nc_exl3_sum_x_u32_f16(
    const uint32_t* __restrict__ x_u32,
    int n_u32,
    int lane)
{
    float s = 0.0f;
    for (int i = lane; i < n_u32; i += 32) {
        const uint32_t v = FROM_LDS ? x_u32[i] : __ldg(x_u32 + i);
        s = nc_exl3_dot2_f16_acc(v, 0x3C003C00u, s);
    }
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 16);
    return s;
}

// Post-WHT-128 bias-free compensation for W1 Step D (scales all 128 cols by K_INV, adds K_BIAS at col 0).
static __device__ __forceinline__ void nc_exl3_bf_w1_post_wht(
    float& v0, float& v1, float& v2, float& v3,
    float xsum,
    int lane)
{
    v0 *= hf::EXL3_MUL1_KINV_F32;
    v1 *= hf::EXL3_MUL1_KINV_F32;
    v2 *= hf::EXL3_MUL1_KINV_F32;
    v3 *= hf::EXL3_MUL1_KINV_F32;
    if (lane == 0) {
        v0 = hf::col0_wht_bias_compensation_scaled(v0, xsum * hf::WHT128_RSCALE);
    }
}

// Branchless software-pipelined single-token split-K tile loop (2b 2-deep + optional VarA direct-L1, 1.5b/2.5b/3b 1-deep).
template <int K_BITS, bool NT, bool VARA2 = true>
static __device__ __forceinline__ void nc_exl3_splitk_tile_loop(
    const uint32_t* __restrict__ trellis_u32,
    const uint32_t* __restrict__ x_u32_base,
    int n_tiles,
    int nt,
    int k_start,
    int k_end,
    int lane,
    float& acc0,
    float& acc1)
{
    constexpr int TILE_U32 = hf::exl3_tile_u32(K_BITS);
    const size_t kt_stride = static_cast<size_t>(n_tiles) * static_cast<size_t>(TILE_U32);
    const uint32_t* wp = trellis_u32 + (static_cast<size_t>(k_start) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt)) * static_cast<size_t>(TILE_U32);
    const uint32_t* x_u32 = x_u32_base + (k_start << 3) + (lane & 3);

    if constexpr (K_BITS == 2) {
        const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
        const uint32_t i_hi = (i_lo + 15u) & 15u;
        const uint32_t sh   = (lane & 1) ? 0u : 16u;
        if constexpr (VARA2) {
            const int n_kt = k_end - k_start;
            auto consume_vara = [&](uint32_t lo, uint32_t hi) {
                const uint32_t x0 = __ldg(x_u32);
                const uint32_t x1 = __ldg(x_u32 + 4);
                x_u32 += 8;
                uint32_t a0, a1, a2, a3;
                nc_dq8_2bit_from_words(lo, hi, sh, a0, a1, a2, a3);
                acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
                acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
            };
            if (n_kt >= 2) {
                uint32_t lo0 = nc_exl3_ld_weight_global<NT>(wp + i_lo);
                uint32_t hi0 = nc_exl3_ld_weight_global<NT>(wp + i_hi);
                wp += kt_stride;
                uint32_t lo1 = nc_exl3_ld_weight_global<NT>(wp + i_lo);
                uint32_t hi1 = nc_exl3_ld_weight_global<NT>(wp + i_hi);
                wp += kt_stride;
                for (int kt = 0; kt + 2 < n_kt; ++kt) {
                    const uint32_t lo2 = nc_exl3_ld_weight_global<NT>(wp + i_lo);
                    const uint32_t hi2 = nc_exl3_ld_weight_global<NT>(wp + i_hi);
                    wp += kt_stride;
                    consume_vara(lo0, hi0);
                    lo0 = lo1; hi0 = hi1;
                    lo1 = lo2; hi1 = hi2;
                }
                consume_vara(lo0, hi0);
                consume_vara(lo1, hi1);
            } else if (n_kt == 1) {
                consume_vara(nc_exl3_ld_weight_global<NT>(wp + i_lo), nc_exl3_ld_weight_global<NT>(wp + i_hi));
            }
            return;
        }
        const size_t lane_off = ((lane >= 16) ? kt_stride : 0ULL) + static_cast<size_t>(lane & 15);
        const size_t pair_stride = kt_stride << 1;
        const int n_pairs = (k_end - k_start) >> 1;

        auto consume_pair = [&](uint32_t reg_val) {
            const uint32_t x0 = __ldg(x_u32);
            const uint32_t x1 = __ldg(x_u32 + 4);
            const uint32_t x2 = __ldg(x_u32 + 8);
            const uint32_t x3 = __ldg(x_u32 + 12);
            uint32_t a0, a1, a2, a3;
            nc_dq8_2bit_from_pair<0>(reg_val, i_lo, i_hi, sh, a0, a1, a2, a3);
            acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
            acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
            nc_dq8_2bit_from_pair<1>(reg_val, i_lo, i_hi, sh, a0, a1, a2, a3);
            acc0 = nc_exl3_dot2_f16_acc(a0, x2, nc_exl3_dot2_f16_acc(a2, x3, acc0));
            acc1 = nc_exl3_dot2_f16_acc(a1, x2, nc_exl3_dot2_f16_acc(a3, x3, acc1));
            x_u32 += 16;
        };

        if (n_pairs >= 2) {
            uint32_t reg0 = nc_exl3_ld_weight_global<NT>(wp + lane_off);
            wp += pair_stride;
            uint32_t reg1 = nc_exl3_ld_weight_global<NT>(wp + lane_off);
            wp += pair_stride;
            for (int p = 0; p + 2 < n_pairs; ++p) {
                const uint32_t reg2 = nc_exl3_ld_weight_global<NT>(wp + lane_off);
                wp += pair_stride;
                consume_pair(reg0);
                reg0 = reg1;
                reg1 = reg2;
            }
            consume_pair(reg0);
            consume_pair(reg1);
        } else if (n_pairs == 1) {
            consume_pair(nc_exl3_ld_weight_global<NT>(wp + lane_off));
        }
        if ((k_end - k_start) & 1) {
            const uint32_t* wp_tail = trellis_u32 + (static_cast<size_t>(k_end - 1) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt)) * static_cast<size_t>(TILE_U32);
            const uint32_t reg_b = (lane < 16) ? nc_exl3_ld_weight_global<NT>(wp_tail + lane) : 0u;
            uint32_t a0, a1, a2, a3;
            hf::dq8_mul1_2bit_reg_mma_a(reg_b, lane, a0, a1, a2, a3);
            const uint32_t x0 = __ldg(x_u32);
            const uint32_t x1 = __ldg(x_u32 + 4);
            acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
            acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
        }
        return;
    }

    if constexpr (K_BITS == 3) {
        const hf::Dq3LaneMeta m3(lane);
        const int n_tiles_k = k_end - k_start;
        if (n_tiles_k > 0) {
            uint32_t u0 = nc_exl3_ld_weight_global<NT>(wp + m3.idx0);
            uint32_t u1 = nc_exl3_ld_weight_global<NT>(wp + m3.idx1);
            uint32_t u2 = nc_exl3_ld_weight_global<NT>(wp + m3.idx2);
            wp += kt_stride;
            for (int i = 0; i + 1 < n_tiles_k; ++i) {
                const uint32_t nu0 = nc_exl3_ld_weight_global<NT>(wp + m3.idx0);
                const uint32_t nu1 = nc_exl3_ld_weight_global<NT>(wp + m3.idx1);
                const uint32_t nu2 = nc_exl3_ld_weight_global<NT>(wp + m3.idx2);
                wp += kt_stride;
                const uint32_t x0 = __ldg(x_u32);
                const uint32_t x1 = __ldg(x_u32 + 4);
                uint32_t a0, a1, a2, a3;
                nc_dq8_3bit_from_regs(u0, u1, u2, m3.sh, a0, a1, a2, a3);
                acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
                acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
                x_u32 += 8;
                u0 = nu0; u1 = nu1; u2 = nu2;
            }
            const uint32_t x0 = __ldg(x_u32);
            const uint32_t x1 = __ldg(x_u32 + 4);
            uint32_t a0, a1, a2, a3;
            nc_dq8_3bit_from_regs(u0, u1, u2, m3.sh, a0, a1, a2, a3);
            acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
            acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
        }
        return;
    }

    if constexpr (K_BITS == 15) {
        const uint32_t p15 = nc_pack_bf15_meta(lane);
        const uint32_t off0 = p15 & 31u;
        const uint32_t off1 = (p15 >> 5) & 31u;
        const uint32_t sh   = (p15 >> 10) & 31u;
        const int n_tiles_k = k_end - k_start;
        auto consume_15 = [&](uint32_t r0, uint32_t r1) {
            const uint32_t x0 = __ldg(x_u32);
            const uint32_t x1 = __ldg(x_u32 + 4);
            uint32_t a0, a1, a2, a3;
            nc_dq8_15bit_from_2u32(r0, r1, sh, a0, a1, a2, a3);
            acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
            acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
            x_u32 += 8;
        };
        if (n_tiles_k >= 2) {
            uint32_t u0_0 = nc_exl3_ld_weight_global<NT>(wp + off0);
            uint32_t u1_0 = nc_exl3_ld_weight_global<NT>(wp + off1);
            wp += kt_stride;
            uint32_t u0_1 = nc_exl3_ld_weight_global<NT>(wp + off0);
            uint32_t u1_1 = nc_exl3_ld_weight_global<NT>(wp + off1);
            wp += kt_stride;
            if (n_tiles_k == 2) {
                consume_15(u0_0, u1_0);
                consume_15(u0_1, u1_1);
                return;
            }
            uint32_t u0_2 = nc_exl3_ld_weight_global<NT>(wp + off0);
            uint32_t u1_2 = nc_exl3_ld_weight_global<NT>(wp + off1);
            wp += kt_stride;
            for (int i = 0; i + 3 < n_tiles_k; ++i) {
                const uint32_t nu0 = nc_exl3_ld_weight_global<NT>(wp + off0);
                const uint32_t nu1 = nc_exl3_ld_weight_global<NT>(wp + off1);
                wp += kt_stride;
                consume_15(u0_0, u1_0);
                u0_0 = u0_1; u1_0 = u1_1;
                u0_1 = u0_2; u1_1 = u1_2;
                u0_2 = nu0;  u1_2 = nu1;
            }
            consume_15(u0_0, u1_0);
            consume_15(u0_1, u1_1);
            consume_15(u0_2, u1_2);
        } else if (n_tiles_k == 1) {
            consume_15(nc_exl3_ld_weight_global<NT>(wp + off0),
                       nc_exl3_ld_weight_global<NT>(wp + off1));
        }
        return;
    }

    if constexpr (K_BITS == 25) {
        const uint32_t p0 = hf::DqHalfLaneMeta<2>(lane).p0;
        const uint32_t s7 = (p0 >> 10) & 31u;
        const uint32_t s3 = (p0 >> 25) & 31u;
        auto fetch_25 = [&](const uint32_t* p, uint32_t& a7, uint32_t& b7, uint32_t& a3w, uint32_t& b3w) {
            a7  = nc_exl3_ld_weight_global<NT>(p + (p0 & 31u));
            b7  = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 5) & 31u));
            a3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 15) & 31u));
            b3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 20) & 31u));
        };
        const int n_tiles_k = k_end - k_start;
        if (n_tiles_k > 0) {
            uint32_t u0, u1, u2, u3;
            fetch_25(wp, u0, u1, u2, u3);
            wp += kt_stride;
            for (int i = 0; i + 1 < n_tiles_k; ++i) {
                uint32_t nu0, nu1, nu2, nu3;
                fetch_25(wp, nu0, nu1, nu2, nu3);
                wp += kt_stride;
                const uint32_t x0 = __ldg(x_u32);
                const uint32_t x1 = __ldg(x_u32 + 4);
                uint32_t a0, a1, a2, a3;
                nc_dq8_half_from_regs<2>(u0, u1, u2, u3, s7, s3, a0, a1, a2, a3);
                acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
                acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
                x_u32 += 8;
                u0 = nu0; u1 = nu1; u2 = nu2; u3 = nu3;
            }
            const uint32_t x0 = __ldg(x_u32);
            const uint32_t x1 = __ldg(x_u32 + 4);
            uint32_t a0, a1, a2, a3;
            nc_dq8_half_from_regs<2>(u0, u1, u2, u3, s7, s3, a0, a1, a2, a3);
            acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
            acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
        }
        return;
    }

    const hf::Dq5LaneMeta m5(lane);
    const hf::Dq6LaneMeta m6(lane);
    for (int kt = k_start; kt < k_end; ++kt) {
        uint32_t a0, a1, a2, a3;
        hf::dq8_mul1_bits_mma_a<K_BITS, NT>(wp, lane, m5, m6, a0, a1, a2, a3);
        const uint32_t x0 = __ldg(x_u32);
        const uint32_t x1 = __ldg(x_u32 + 4);
        acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
        acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
        wp += kt_stride;
        x_u32 += 8;
    }
}

// Branchless LDS-backed single-token tile loop (2b 2-deep + optional VarA direct-L1 & prologue pre_reg, 1.5b/2.5b/3b 1-deep).
template <int K_BITS, bool NT, bool HAS_PRE = false, bool VARA2 = true, bool BIAS_FREE = false>
static __device__ __forceinline__ void nc_exl3_lds_tile_loop_m1(
    const uint32_t* __restrict__ trellis_u32,
    const uint32_t* __restrict__ s_x_u32,
    int n_tiles,
    int nt,
    int total_kt,
    int lane,
    float& acc0,
    float& acc1,
    uint32_t pre_reg0 = 0u,
    uint32_t pre_reg1 = 0u,
    uint32_t pre_reg2 = 0u,
    uint32_t pre_reg3 = 0u)
{
    constexpr int TILE_U32 = hf::exl3_tile_u32(K_BITS);
    const size_t kt_stride = static_cast<size_t>(n_tiles) * static_cast<size_t>(TILE_U32);
    const uint32_t* wp = trellis_u32 + static_cast<size_t>(nt) * static_cast<size_t>(TILE_U32);
    const uint32_t* xp = s_x_u32 + (lane & 3);

    if constexpr (K_BITS == 2) {
        const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
        const uint32_t i_hi = (i_lo + 15u) & 15u;
        const uint32_t sh   = (lane & 1) ? 0u : 16u;
        if constexpr (VARA2) {
            auto consume_vara = [&](uint32_t lo, uint32_t hi) {
                const uint32_t x0 = xp[0];
                const uint32_t x1 = xp[4];
                xp += 8;
                uint32_t a0, a1, a2, a3;
                nc_dq8_2bit_from_words<BIAS_FREE>(lo, hi, sh, a0, a1, a2, a3);
                acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
                acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
            };
            if (total_kt >= 2) {
                uint32_t lo0 = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp + i_lo);
                uint32_t hi0 = HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp + i_hi);
                wp += kt_stride;
                uint32_t lo1 = nc_exl3_ld_weight_global<NT>(wp + i_lo);
                uint32_t hi1 = nc_exl3_ld_weight_global<NT>(wp + i_hi);
                wp += kt_stride;
                for (int kt = 0; kt + 2 < total_kt; ++kt) {
                    const uint32_t lo2 = nc_exl3_ld_weight_global<NT>(wp + i_lo);
                    const uint32_t hi2 = nc_exl3_ld_weight_global<NT>(wp + i_hi);
                    wp += kt_stride;
                    consume_vara(lo0, hi0);
                    lo0 = lo1; hi0 = hi1;
                    lo1 = lo2; hi1 = hi2;
                }
                consume_vara(lo0, hi0);
                consume_vara(lo1, hi1);
            } else if (total_kt == 1) {
                consume_vara(HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp + i_lo),
                             HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp + i_hi));
            }
            return;
        }
        (void)pre_reg1;
        const size_t lane_off = ((lane >= 16) ? kt_stride : 0ULL) + static_cast<size_t>(lane & 15);
        const size_t pair_stride = kt_stride << 1;
        const int n_pairs = total_kt >> 1;

        auto consume_pair = [&](uint32_t reg_val) {
            const uint32_t x0 = xp[0];
            const uint32_t x1 = xp[4];
            const uint32_t x2 = xp[8];
            const uint32_t x3 = xp[12];
            uint32_t a0, a1, a2, a3;
            nc_dq8_2bit_from_pair<0, BIAS_FREE>(reg_val, i_lo, i_hi, sh, a0, a1, a2, a3);
            acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
            acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
            nc_dq8_2bit_from_pair<1, BIAS_FREE>(reg_val, i_lo, i_hi, sh, a0, a1, a2, a3);
            acc0 = nc_exl3_dot2_f16_acc(a0, x2, nc_exl3_dot2_f16_acc(a2, x3, acc0));
            acc1 = nc_exl3_dot2_f16_acc(a1, x2, nc_exl3_dot2_f16_acc(a3, x3, acc1));
            xp += 16;
        };

        if (n_pairs >= 2) {
            uint32_t reg0 = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp + lane_off);
            wp += pair_stride;
            uint32_t reg1 = nc_exl3_ld_weight_global<NT>(wp + lane_off);
            wp += pair_stride;
            for (int p = 0; p + 2 < n_pairs; ++p) {
                const uint32_t reg2 = nc_exl3_ld_weight_global<NT>(wp + lane_off);
                wp += pair_stride;
                consume_pair(reg0);
                reg0 = reg1;
                reg1 = reg2;
            }
            consume_pair(reg0);
            consume_pair(reg1);
        } else if (n_pairs == 1) {
            consume_pair(HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp + lane_off));
        }
        return;
    }

    if constexpr (K_BITS == 3) {
        const hf::Dq3LaneMeta m3(lane);
        if (total_kt > 0) {
            uint32_t u0 = nc_exl3_ld_weight_global<NT>(wp + m3.idx0);
            uint32_t u1 = nc_exl3_ld_weight_global<NT>(wp + m3.idx1);
            uint32_t u2 = nc_exl3_ld_weight_global<NT>(wp + m3.idx2);
            wp += kt_stride;
            for (int kt = 0; kt + 1 < total_kt; ++kt) {
                const uint32_t nu0 = nc_exl3_ld_weight_global<NT>(wp + m3.idx0);
                const uint32_t nu1 = nc_exl3_ld_weight_global<NT>(wp + m3.idx1);
                const uint32_t nu2 = nc_exl3_ld_weight_global<NT>(wp + m3.idx2);
                wp += kt_stride;
                uint32_t a0, a1, a2, a3;
                nc_dq8_3bit_from_regs(u0, u1, u2, m3.sh, a0, a1, a2, a3);
                const uint32_t x0 = xp[0];
                const uint32_t x1 = xp[4];
                acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
                acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
                xp += 8;
                u0 = nu0; u1 = nu1; u2 = nu2;
            }
            uint32_t a0, a1, a2, a3;
            nc_dq8_3bit_from_regs(u0, u1, u2, m3.sh, a0, a1, a2, a3);
            const uint32_t x0 = xp[0];
            const uint32_t x1 = xp[4];
            acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
            acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
        }
        return;
    }

    if constexpr (K_BITS == 15) {
        const uint32_t p15 = nc_pack_bf15_meta(lane);
        const uint32_t off0 = p15 & 31u;
        const uint32_t off1 = (p15 >> 5) & 31u;
        const uint32_t sh   = (p15 >> 10) & 31u;
        auto consume_15 = [&](uint32_t r0, uint32_t r1) {
            uint32_t a0, a1, a2, a3;
            nc_dq8_15bit_from_2u32<BIAS_FREE>(r0, r1, sh, a0, a1, a2, a3);
            const uint32_t x0 = xp[0];
            const uint32_t x1 = xp[4];
            acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
            acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
            xp += 8;
        };
        if (total_kt >= 3) {
            uint32_t u0_0 = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp + off0);
            uint32_t u1_0 = HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp + off1);
            wp += kt_stride;
            uint32_t u0_1 = nc_exl3_ld_weight_global<NT>(wp + off0);
            uint32_t u1_1 = nc_exl3_ld_weight_global<NT>(wp + off1);
            wp += kt_stride;
            uint32_t u0_2 = nc_exl3_ld_weight_global<NT>(wp + off0);
            uint32_t u1_2 = nc_exl3_ld_weight_global<NT>(wp + off1);
            wp += kt_stride;
            for (int kt = 0; kt + 3 < total_kt; ++kt) {
                const uint32_t nu0 = nc_exl3_ld_weight_global<NT>(wp + off0);
                const uint32_t nu1 = nc_exl3_ld_weight_global<NT>(wp + off1);
                wp += kt_stride;
                consume_15(u0_0, u1_0);
                u0_0 = u0_1; u1_0 = u1_1;
                u0_1 = u0_2; u1_1 = u1_2;
                u0_2 = nu0;  u1_2 = nu1;
            }
            consume_15(u0_0, u1_0);
            consume_15(u0_1, u1_1);
            consume_15(u0_2, u1_2);
        } else if (total_kt == 2) {
            uint32_t u0_0 = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp + off0);
            uint32_t u1_0 = HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp + off1);
            wp += kt_stride;
            uint32_t u0_1 = nc_exl3_ld_weight_global<NT>(wp + off0);
            uint32_t u1_1 = nc_exl3_ld_weight_global<NT>(wp + off1);
            consume_15(u0_0, u1_0);
            consume_15(u0_1, u1_1);
        } else if (total_kt == 1) {
            consume_15(HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp + off0),
                       HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp + off1));
        }
        return;
    }

    if constexpr (K_BITS == 25) {
        const uint32_t p0 = hf::DqHalfLaneMeta<2>(lane).p0;
        const uint32_t s7 = (p0 >> 10) & 31u;
        const uint32_t s3 = (p0 >> 25) & 31u;
        auto fetch_25 = [&](const uint32_t* p, uint32_t& a7, uint32_t& b7, uint32_t& a3w, uint32_t& b3w) {
            a7  = nc_exl3_ld_weight_global<NT>(p + (p0 & 31u));
            b7  = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 5) & 31u));
            a3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 15) & 31u));
            b3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 20) & 31u));
        };
        if (total_kt > 0) {
            uint32_t u0, u1, u2, u3;
            if constexpr (HAS_PRE) { u0 = pre_reg0; u1 = pre_reg1; u2 = pre_reg2; u3 = pre_reg3; }
            else                   { fetch_25(wp, u0, u1, u2, u3); }
            wp += kt_stride;
            for (int kt = 0; kt + 1 < total_kt; ++kt) {
                uint32_t nu0, nu1, nu2, nu3;
                fetch_25(wp, nu0, nu1, nu2, nu3);
                wp += kt_stride;
                uint32_t a0, a1, a2, a3;
                nc_dq8_half_from_regs<2>(u0, u1, u2, u3, s7, s3, a0, a1, a2, a3);
                const uint32_t x0 = xp[0];
                const uint32_t x1 = xp[4];
                acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
                acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
                xp += 8;
                u0 = nu0; u1 = nu1; u2 = nu2; u3 = nu3;
            }
            uint32_t a0, a1, a2, a3;
            nc_dq8_half_from_regs<2>(u0, u1, u2, u3, s7, s3, a0, a1, a2, a3);
            const uint32_t x0 = xp[0];
            const uint32_t x1 = xp[4];
            acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
            acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
        }
        return;
    }

    const hf::Dq5LaneMeta m5(lane);
    const hf::Dq6LaneMeta m6(lane);
    for (int kt = 0; kt < total_kt; ++kt) {
        uint32_t a0, a1, a2, a3;
        hf::dq8_mul1_bits_mma_a<K_BITS, NT>(wp, lane, m5, m6, a0, a1, a2, a3);
        const uint32_t x0 = xp[0];
        const uint32_t x1 = xp[4];
        acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
        acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
        wp += kt_stride;
        xp += 8;
    }
}

// Branchless exact-CNT LDS-backed tile loop (low VGPR, 1-deep prefetch for CNT>=2, optional VarA direct-L1 & prologue pre_reg).
template <int K_BITS, int CNT, bool NT = false, bool HAS_PRE = false, bool VARA2 = true, bool BIAS_FREE = false>
static __device__ __forceinline__ void nc_exl3_lds_tile_loop_exact(
    const uint32_t* __restrict__ trellis_u32,
    const uint32_t* __restrict__ s_x_u32,
    int x_stride_u32,
    int n_tiles,
    int nt,
    int total_kt,
    int lane,
    float* acc0,
    float* acc1,
    uint32_t pre_reg0 = 0u,
    uint32_t pre_reg1 = 0u,
    uint32_t pre_reg2 = 0u,
    uint32_t pre_reg3 = 0u)
{
    constexpr int TILE_U32 = hf::exl3_tile_u32(K_BITS);
    const size_t kt_stride = static_cast<size_t>(n_tiles) * static_cast<size_t>(TILE_U32);
    const uint32_t* wp = trellis_u32 + static_cast<size_t>(nt) * static_cast<size_t>(TILE_U32);
    int x_off = (lane & 3);

    float r0[CNT], r1[CNT];
#pragma unroll
    for (int m = 0; m < CNT; ++m) { r0[m] = acc0[m]; r1[m] = acc1[m]; }

    auto dot_tile = [&](uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int off) {
#pragma unroll
        for (int m = 0; m < CNT; ++m) {
            const uint32_t* xp = s_x_u32 + m * x_stride_u32 + off;
            const uint32_t b0 = xp[0];
            const uint32_t b1 = xp[4];
            r0[m] = nc_exl3_dot2_f16_acc(a0, b0, nc_exl3_dot2_f16_acc(a2, b1, r0[m]));
            r1[m] = nc_exl3_dot2_f16_acc(a1, b0, nc_exl3_dot2_f16_acc(a3, b1, r1[m]));
        }
    };

    if constexpr (K_BITS == 2) {
        const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
        const uint32_t i_hi = (i_lo + 15u) & 15u;
        const uint32_t sh   = (lane & 1) ? 0u : 16u;
        if constexpr (VARA2) {
            if (total_kt > 0) {
                uint32_t lo_cur = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp + i_lo);
                uint32_t hi_cur = HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp + i_hi);
                wp += kt_stride;
                for (int kt = 0; kt + 1 < total_kt; ++kt) {
                    const uint32_t lo_nxt = nc_exl3_ld_weight_global<NT>(wp + i_lo);
                    const uint32_t hi_nxt = nc_exl3_ld_weight_global<NT>(wp + i_hi);
                    wp += kt_stride;
                    uint32_t a0, a1, a2, a3;
                    nc_dq8_2bit_from_words<BIAS_FREE>(lo_cur, hi_cur, sh, a0, a1, a2, a3);
                    dot_tile(a0, a1, a2, a3, x_off);
                    x_off += 8;
                    lo_cur = lo_nxt; hi_cur = hi_nxt;
                }
                uint32_t a0, a1, a2, a3;
                nc_dq8_2bit_from_words<BIAS_FREE>(lo_cur, hi_cur, sh, a0, a1, a2, a3);
                dot_tile(a0, a1, a2, a3, x_off);
            }
        } else {
            (void)pre_reg1;
            const size_t lane_off = ((lane >= 16) ? kt_stride : 0ULL) + static_cast<size_t>(lane & 15);
            const size_t pair_stride = kt_stride << 1;
            const int n_pairs = total_kt >> 1;

            auto consume_pair = [&](uint32_t reg_val) {
                uint32_t a0, a1, a2, a3;
                nc_dq8_2bit_from_pair<0, BIAS_FREE>(reg_val, i_lo, i_hi, sh, a0, a1, a2, a3);
                dot_tile(a0, a1, a2, a3, x_off);
                nc_dq8_2bit_from_pair<1, BIAS_FREE>(reg_val, i_lo, i_hi, sh, a0, a1, a2, a3);
                dot_tile(a0, a1, a2, a3, x_off + 8);
                x_off += 16;
            };

            if (n_pairs > 0) {
                uint32_t reg_cur = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp + lane_off);
                wp += pair_stride;
                for (int p = 0; p + 1 < n_pairs; ++p) {
                    const uint32_t reg_nxt = nc_exl3_ld_weight_global<NT>(wp + lane_off);
                    wp += pair_stride;
                    consume_pair(reg_cur);
                    reg_cur = reg_nxt;
                }
                consume_pair(reg_cur);
            }
        }
    } else if constexpr (K_BITS == 3) {
        const hf::Dq3LaneMeta m3(lane);
        if (total_kt > 0) {
            uint32_t u0 = nc_exl3_ld_weight_global<NT>(wp + m3.idx0);
            uint32_t u1 = nc_exl3_ld_weight_global<NT>(wp + m3.idx1);
            uint32_t u2 = nc_exl3_ld_weight_global<NT>(wp + m3.idx2);
            wp += kt_stride;
            for (int kt = 0; kt + 1 < total_kt; ++kt) {
                const uint32_t nu0 = nc_exl3_ld_weight_global<NT>(wp + m3.idx0);
                const uint32_t nu1 = nc_exl3_ld_weight_global<NT>(wp + m3.idx1);
                const uint32_t nu2 = nc_exl3_ld_weight_global<NT>(wp + m3.idx2);
                wp += kt_stride;
                uint32_t a0, a1, a2, a3;
                nc_dq8_3bit_from_regs(u0, u1, u2, m3.sh, a0, a1, a2, a3);
                dot_tile(a0, a1, a2, a3, x_off);
                x_off += 8;
                u0 = nu0; u1 = nu1; u2 = nu2;
            }
            uint32_t a0, a1, a2, a3;
            nc_dq8_3bit_from_regs(u0, u1, u2, m3.sh, a0, a1, a2, a3);
            dot_tile(a0, a1, a2, a3, x_off);
        }
    } else if constexpr (K_BITS == 15) {
        const uint32_t p15 = nc_pack_bf15_meta(lane);
        const uint32_t off0 = p15 & 31u;
        const uint32_t off1 = (p15 >> 5) & 31u;
        const uint32_t sh   = (p15 >> 10) & 31u;
        auto consume_15 = [&](uint32_t r0, uint32_t r1) {
            uint32_t a0, a1, a2, a3;
            nc_dq8_15bit_from_2u32<BIAS_FREE>(r0, r1, sh, a0, a1, a2, a3);
            dot_tile(a0, a1, a2, a3, x_off);
            x_off += 8;
        };
        if (total_kt >= 2) {
            uint32_t u0_0 = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp + off0);
            uint32_t u1_0 = HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp + off1);
            wp += kt_stride;
            uint32_t u0_1 = nc_exl3_ld_weight_global<NT>(wp + off0);
            uint32_t u1_1 = nc_exl3_ld_weight_global<NT>(wp + off1);
            wp += kt_stride;
            for (int kt = 0; kt + 2 < total_kt; ++kt) {
                const uint32_t nu0 = nc_exl3_ld_weight_global<NT>(wp + off0);
                const uint32_t nu1 = nc_exl3_ld_weight_global<NT>(wp + off1);
                wp += kt_stride;
                consume_15(u0_0, u1_0);
                u0_0 = u0_1; u1_0 = u1_1;
                u0_1 = nu0;  u1_1 = nu1;
            }
            consume_15(u0_0, u1_0);
            consume_15(u0_1, u1_1);
        } else if (total_kt == 1) {
            consume_15(HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp + off0),
                       HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp + off1));
        }
    } else if constexpr (K_BITS == 25) {
        const uint32_t p0 = hf::DqHalfLaneMeta<2>(lane).p0;
        const uint32_t s7 = (p0 >> 10) & 31u;
        const uint32_t s3 = (p0 >> 25) & 31u;
        auto fetch_25 = [&](const uint32_t* p, uint32_t& a7, uint32_t& b7, uint32_t& a3w, uint32_t& b3w) {
            a7  = nc_exl3_ld_weight_global<NT>(p + (p0 & 31u));
            b7  = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 5) & 31u));
            a3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 15) & 31u));
            b3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 20) & 31u));
        };
        if (total_kt > 0) {
            uint32_t u0, u1, u2, u3;
            if constexpr (HAS_PRE) { u0 = pre_reg0; u1 = pre_reg1; u2 = pre_reg2; u3 = pre_reg3; }
            else                   { fetch_25(wp, u0, u1, u2, u3); }
            wp += kt_stride;
            for (int kt = 0; kt + 1 < total_kt; ++kt) {
                uint32_t nu0, nu1, nu2, nu3;
                fetch_25(wp, nu0, nu1, nu2, nu3);
                wp += kt_stride;
                uint32_t a0, a1, a2, a3;
                nc_dq8_half_from_regs<2>(u0, u1, u2, u3, s7, s3, a0, a1, a2, a3);
                dot_tile(a0, a1, a2, a3, x_off);
                x_off += 8;
                u0 = nu0; u1 = nu1; u2 = nu2; u3 = nu3;
            }
            uint32_t a0, a1, a2, a3;
            nc_dq8_half_from_regs<2>(u0, u1, u2, u3, s7, s3, a0, a1, a2, a3);
            dot_tile(a0, a1, a2, a3, x_off);
        }
    } else {
        const hf::Dq5LaneMeta m5(lane);
        const hf::Dq6LaneMeta m6(lane);
        for (int kt = 0; kt < total_kt; ++kt) {
            uint32_t a0, a1, a2, a3;
            hf::dq8_mul1_bits_mma_a<K_BITS, NT>(wp, lane, m5, m6, a0, a1, a2, a3);
            dot_tile(a0, a1, a2, a3, x_off);
            x_off += 8;
            wp += kt_stride;
        }
    }
#pragma unroll
    for (int m = 0; m < CNT; ++m) { acc0[m] = r0[m]; acc1[m] = r1[m]; }
}

// Multi-token LDS-backed tile loop: specializes cnt==2 (common 50% overlap) + branchless MAX_M clamped!
template <int K_BITS, int MAX_M, bool NT = false, bool HAS_PRE = false, bool VARA2 = true, bool BIAS_FREE = false>
static __device__ __forceinline__ void nc_exl3_lds_tile_loop_grouped(
    const uint32_t* __restrict__ trellis_u32,
    const uint32_t* __restrict__ s_x_u32,
    int x_stride_u32,
    int cnt,
    int n_tiles,
    int nt,
    int total_kt,
    int lane,
    float acc0[MAX_M],
    float acc1[MAX_M],
    uint32_t pre_reg0 = 0u,
    uint32_t pre_reg1 = 0u,
    uint32_t pre_reg2 = 0u,
    uint32_t pre_reg3 = 0u)
{
    if (cnt == 2) {
        nc_exl3_lds_tile_loop_exact<K_BITS, 2, NT, HAS_PRE, VARA2, BIAS_FREE>(trellis_u32, s_x_u32, x_stride_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1, pre_reg2, pre_reg3);
        return;
    }
    if constexpr (MAX_M >= 3) {
        if (cnt == 3) {
            nc_exl3_lds_tile_loop_exact<K_BITS, 3, NT, HAS_PRE, VARA2, BIAS_FREE>(trellis_u32, s_x_u32, x_stride_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1, pre_reg2, pre_reg3);
            return;
        }
    }
    if constexpr (MAX_M >= 4) {
        if (cnt == 4) {
            nc_exl3_lds_tile_loop_exact<K_BITS, 4, NT, HAS_PRE, VARA2, BIAS_FREE>(trellis_u32, s_x_u32, x_stride_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1, pre_reg2, pre_reg3);
            return;
        }
    }

    constexpr int TILE_U32 = hf::exl3_tile_u32(K_BITS);
    const size_t kt_stride = static_cast<size_t>(n_tiles) * static_cast<size_t>(TILE_U32);
    const uint32_t* wp = trellis_u32 + static_cast<size_t>(nt) * static_cast<size_t>(TILE_U32);
    int x_off = (lane & 3);

    int roff[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) roff[m] = ((m < cnt) ? m : 0) * x_stride_u32;

    auto dot_tile = [&](uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int off) {
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            const uint32_t* xp = s_x_u32 + roff[m] + off;
            const uint32_t b0 = xp[0];
            const uint32_t b1 = xp[4];
            acc0[m] = nc_exl3_dot2_f16_acc(a0, b0, nc_exl3_dot2_f16_acc(a2, b1, acc0[m]));
            acc1[m] = nc_exl3_dot2_f16_acc(a1, b0, nc_exl3_dot2_f16_acc(a3, b1, acc1[m]));
        }
    };

    if constexpr (K_BITS == 2) {
        const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
        const uint32_t i_hi = (i_lo + 15u) & 15u;
        const uint32_t sh   = (lane & 1) ? 0u : 16u;
        if constexpr (VARA2) {
            if (total_kt > 0) {
                uint32_t lo_cur = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp + i_lo);
                uint32_t hi_cur = HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp + i_hi);
                wp += kt_stride;
                for (int kt = 0; kt + 1 < total_kt; ++kt) {
                    const uint32_t lo_nxt = nc_exl3_ld_weight_global<NT>(wp + i_lo);
                    const uint32_t hi_nxt = nc_exl3_ld_weight_global<NT>(wp + i_hi);
                    wp += kt_stride;
                    uint32_t a0, a1, a2, a3;
                    nc_dq8_2bit_from_words<BIAS_FREE>(lo_cur, hi_cur, sh, a0, a1, a2, a3);
                    dot_tile(a0, a1, a2, a3, x_off);
                    x_off += 8;
                    lo_cur = lo_nxt; hi_cur = hi_nxt;
                }
                uint32_t a0, a1, a2, a3;
                nc_dq8_2bit_from_words<BIAS_FREE>(lo_cur, hi_cur, sh, a0, a1, a2, a3);
                dot_tile(a0, a1, a2, a3, x_off);
            }
            return;
        }
        (void)pre_reg1;
        const size_t lane_off = ((lane >= 16) ? kt_stride : 0ULL) + static_cast<size_t>(lane & 15);
        const size_t pair_stride = kt_stride << 1;
        const int n_pairs = total_kt >> 1;
        if (n_pairs > 0) {
            uint32_t reg_cur = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp + lane_off);
            wp += pair_stride;
            for (int p = 0; p + 1 < n_pairs; ++p) {
                const uint32_t reg_nxt = nc_exl3_ld_weight_global<NT>(wp + lane_off);
                wp += pair_stride;
                uint32_t a0, a1, a2, a3;
                nc_dq8_2bit_from_pair<0, BIAS_FREE>(reg_cur, i_lo, i_hi, sh, a0, a1, a2, a3);
                dot_tile(a0, a1, a2, a3, x_off);
                nc_dq8_2bit_from_pair<1, BIAS_FREE>(reg_cur, i_lo, i_hi, sh, a0, a1, a2, a3);
                dot_tile(a0, a1, a2, a3, x_off + 8);
                x_off += 16;
                reg_cur = reg_nxt;
            }
            uint32_t a0, a1, a2, a3;
            nc_dq8_2bit_from_pair<0, BIAS_FREE>(reg_cur, i_lo, i_hi, sh, a0, a1, a2, a3);
            dot_tile(a0, a1, a2, a3, x_off);
            nc_dq8_2bit_from_pair<1, BIAS_FREE>(reg_cur, i_lo, i_hi, sh, a0, a1, a2, a3);
            dot_tile(a0, a1, a2, a3, x_off + 8);
        }
        return;
    }

    if constexpr (K_BITS == 3) {
        const hf::Dq3LaneMeta m3(lane);
        if (total_kt > 0) {
            uint32_t u0 = nc_exl3_ld_weight_global<NT>(wp + m3.idx0);
            uint32_t u1 = nc_exl3_ld_weight_global<NT>(wp + m3.idx1);
            uint32_t u2 = nc_exl3_ld_weight_global<NT>(wp + m3.idx2);
            wp += kt_stride;
            for (int kt = 0; kt + 1 < total_kt; ++kt) {
                const uint32_t nu0 = nc_exl3_ld_weight_global<NT>(wp + m3.idx0);
                const uint32_t nu1 = nc_exl3_ld_weight_global<NT>(wp + m3.idx1);
                const uint32_t nu2 = nc_exl3_ld_weight_global<NT>(wp + m3.idx2);
                wp += kt_stride;
                uint32_t a0, a1, a2, a3;
                nc_dq8_3bit_from_regs(u0, u1, u2, m3.sh, a0, a1, a2, a3);
                dot_tile(a0, a1, a2, a3, x_off);
                x_off += 8;
                u0 = nu0; u1 = nu1; u2 = nu2;
            }
            uint32_t a0, a1, a2, a3;
            nc_dq8_3bit_from_regs(u0, u1, u2, m3.sh, a0, a1, a2, a3);
            dot_tile(a0, a1, a2, a3, x_off);
        }
        return;
    }

    if constexpr (K_BITS == 15) {
        const uint32_t p15 = nc_pack_bf15_meta(lane);
        const uint32_t off0 = p15 & 31u;
        const uint32_t off1 = (p15 >> 5) & 31u;
        const uint32_t sh   = (p15 >> 10) & 31u;
        auto consume_15 = [&](uint32_t r0, uint32_t r1) {
            uint32_t a0, a1, a2, a3;
            nc_dq8_15bit_from_2u32<BIAS_FREE>(r0, r1, sh, a0, a1, a2, a3);
            dot_tile(a0, a1, a2, a3, x_off);
            x_off += 8;
        };
        if (total_kt >= 2) {
            uint32_t u0_0 = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp + off0);
            uint32_t u1_0 = HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp + off1);
            wp += kt_stride;
            uint32_t u0_1 = nc_exl3_ld_weight_global<NT>(wp + off0);
            uint32_t u1_1 = nc_exl3_ld_weight_global<NT>(wp + off1);
            wp += kt_stride;
            for (int kt = 0; kt + 2 < total_kt; ++kt) {
                const uint32_t nu0 = nc_exl3_ld_weight_global<NT>(wp + off0);
                const uint32_t nu1 = nc_exl3_ld_weight_global<NT>(wp + off1);
                wp += kt_stride;
                consume_15(u0_0, u1_0);
                u0_0 = u0_1; u1_0 = u1_1;
                u0_1 = nu0;  u1_1 = nu1;
            }
            consume_15(u0_0, u1_0);
            consume_15(u0_1, u1_1);
        } else if (total_kt == 1) {
            consume_15(HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp + off0),
                       HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp + off1));
        }
        return;
    }

    if constexpr (K_BITS == 25) {
        const uint32_t p0 = hf::DqHalfLaneMeta<2>(lane).p0;
        const uint32_t s7 = (p0 >> 10) & 31u;
        const uint32_t s3 = (p0 >> 25) & 31u;
        auto fetch_25 = [&](const uint32_t* p, uint32_t& a7, uint32_t& b7, uint32_t& a3w, uint32_t& b3w) {
            a7  = nc_exl3_ld_weight_global<NT>(p + (p0 & 31u));
            b7  = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 5) & 31u));
            a3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 15) & 31u));
            b3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 20) & 31u));
        };
        if (total_kt > 0) {
            uint32_t u0, u1, u2, u3;
            if constexpr (HAS_PRE) { u0 = pre_reg0; u1 = pre_reg1; u2 = pre_reg2; u3 = pre_reg3; }
            else                   { fetch_25(wp, u0, u1, u2, u3); }
            wp += kt_stride;
            for (int kt = 0; kt + 1 < total_kt; ++kt) {
                uint32_t nu0, nu1, nu2, nu3;
                fetch_25(wp, nu0, nu1, nu2, nu3);
                wp += kt_stride;
                uint32_t a0, a1, a2, a3;
                nc_dq8_half_from_regs<2>(u0, u1, u2, u3, s7, s3, a0, a1, a2, a3);
                dot_tile(a0, a1, a2, a3, x_off);
                x_off += 8;
                u0 = nu0; u1 = nu1; u2 = nu2; u3 = nu3;
            }
            uint32_t a0, a1, a2, a3;
            nc_dq8_half_from_regs<2>(u0, u1, u2, u3, s7, s3, a0, a1, a2, a3);
            dot_tile(a0, a1, a2, a3, x_off);
        }
        return;
    }

    const hf::Dq5LaneMeta m5(lane);
    const hf::Dq6LaneMeta m6(lane);
    for (int kt = 0; kt < total_kt; ++kt) {
        uint32_t a0, a1, a2, a3;
        hf::dq8_mul1_bits_mma_a<K_BITS, NT>(wp, lane, m5, m6, a0, a1, a2, a3);
        dot_tile(a0, a1, a2, a3, x_off);
        x_off += 8;
        wp += kt_stride;
    }
}

// Low-VGPR branchless split-K tile loop for W2 (keeps <=48 VGPRs for max occupancy!):
// Specializes cnt==2 and uses single base pointer + SGPR pair offsets (0 x_ptrs[] VGPR bloat!).
// Supports X_PREFETCH 1-deep register ring and FROM_LDS (zero-bank-conflict broadcast from s_a1).
template <int K_BITS, int CNT, bool NT = false, bool X_PREFETCH = false, bool FROM_LDS = false, bool VARA2 = true>
static __device__ __forceinline__ void nc_exl3_splitk_tile_loop_exact(
    const uint32_t* __restrict__ trellis_u32,
    const uint32_t* __restrict__ in_rot_u32,
    const int32_t* pair_ids,
    int cnt,
    int K_DIM,
    int n_tiles,
    int nt,
    int k_start,
    int k_end,
    int lane,
    float* acc0,
    float* acc1,
    int x_row_u32 = 0)
{
    constexpr int TILE_U32 = hf::exl3_tile_u32(K_BITS);
    const size_t kt_stride = static_cast<size_t>(n_tiles) * static_cast<size_t>(TILE_U32);
    const uint32_t* wp = trellis_u32 + (static_cast<size_t>(k_start) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt)) * static_cast<size_t>(TILE_U32);
    const size_t row_u32 = FROM_LDS ? static_cast<size_t>(x_row_u32) : static_cast<size_t>(K_DIM >> 1);
    const uint32_t* x_base = in_rot_u32 + (FROM_LDS ? 0 : (k_start << 3)) + (lane & 3);
    size_t p_off[CNT];
#pragma unroll
    for (int m = 0; m < CNT; ++m) {
        if constexpr (FROM_LDS) {
            const int rm = (m < cnt) ? m : 0;
            p_off[m] = static_cast<size_t>(rm) * row_u32;
        } else {
            const int pm = (m < cnt) ? pair_ids[m] : pair_ids[0];
            p_off[m] = static_cast<size_t>(pm) * row_u32;
        }
    }

    auto ld_x = [](const uint32_t* p) -> uint32_t {
        if constexpr (FROM_LDS) return *p;
        else                    return __ldg(p);
    };

    float r0[CNT], r1[CNT];
#pragma unroll
    for (int m = 0; m < CNT; ++m) { r0[m] = acc0[m]; r1[m] = acc1[m]; }

    const int n_kt = k_end - k_start;
    uint32_t xb0[CNT], xb1[CNT];
    if constexpr (X_PREFETCH) {
        if (n_kt > 0) {
#pragma unroll
            for (int m = 0; m < CNT; ++m) {
                const uint32_t* xp = x_base + p_off[m];
                xb0[m] = ld_x(xp);
                xb1[m] = ld_x(xp + 4);
            }
        }
    }

    auto dot_tile_off = [&](uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int off, bool prefetch_next) {
        if constexpr (X_PREFETCH) {
            uint32_t b0[CNT], b1[CNT];
#pragma unroll
            for (int m = 0; m < CNT; ++m) { b0[m] = xb0[m]; b1[m] = xb1[m]; }
            if (prefetch_next) {
#pragma unroll
                for (int m = 0; m < CNT; ++m) {
                    const uint32_t* xp = x_base + p_off[m] + off + 8;
                    xb0[m] = ld_x(xp);
                    xb1[m] = ld_x(xp + 4);
                }
            }
#pragma unroll
            for (int m = 0; m < CNT; ++m) {
                r0[m] = nc_exl3_dot2_f16_acc(a0, b0[m], nc_exl3_dot2_f16_acc(a2, b1[m], r0[m]));
                r1[m] = nc_exl3_dot2_f16_acc(a1, b0[m], nc_exl3_dot2_f16_acc(a3, b1[m], r1[m]));
            }
        } else {
            (void)prefetch_next;
#pragma unroll
            for (int m = 0; m < CNT; ++m) {
                const uint32_t* xp = x_base + p_off[m] + off;
                const uint32_t b0 = ld_x(xp);
                const uint32_t b1 = ld_x(xp + 4);
                r0[m] = nc_exl3_dot2_f16_acc(a0, b0, nc_exl3_dot2_f16_acc(a2, b1, r0[m]));
                r1[m] = nc_exl3_dot2_f16_acc(a1, b0, nc_exl3_dot2_f16_acc(a3, b1, r1[m]));
            }
        }
    };

    if constexpr (K_BITS == 2) {
        const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
        const uint32_t i_hi = (i_lo + 15u) & 15u;
        const uint32_t sh   = (lane & 1) ? 0u : 16u;
        if constexpr (VARA2) {
            if (n_kt > 0) {
                uint32_t lo_cur = nc_exl3_ld_weight_global<NT>(wp + i_lo);
                uint32_t hi_cur = nc_exl3_ld_weight_global<NT>(wp + i_hi);
                wp += kt_stride;
                for (int i = 0; i + 1 < n_kt; ++i) {
                    const uint32_t lo_nxt = nc_exl3_ld_weight_global<NT>(wp + i_lo);
                    const uint32_t hi_nxt = nc_exl3_ld_weight_global<NT>(wp + i_hi);
                    wp += kt_stride;
                    uint32_t a0, a1, a2, a3;
                    nc_dq8_2bit_from_words(lo_cur, hi_cur, sh, a0, a1, a2, a3);
                    dot_tile_off(a0, a1, a2, a3, 0, true);
                    x_base += 8;
                    lo_cur = lo_nxt; hi_cur = hi_nxt;
                }
                uint32_t a0, a1, a2, a3;
                nc_dq8_2bit_from_words(lo_cur, hi_cur, sh, a0, a1, a2, a3);
                dot_tile_off(a0, a1, a2, a3, 0, false);
            }
        } else {
            const size_t lane_off = ((lane >= 16) ? kt_stride : 0ULL) + static_cast<size_t>(lane & 15);
            const size_t pair_stride = kt_stride << 1;
            const int n_pairs = n_kt >> 1;
            const bool has_tail = (n_kt & 1) != 0;

            auto consume_pair = [&](uint32_t reg_val, bool has_next_after_pair) {
                uint32_t a0, a1, a2, a3;
                nc_dq8_2bit_from_pair<0>(reg_val, i_lo, i_hi, sh, a0, a1, a2, a3);
                dot_tile_off(a0, a1, a2, a3, 0, true);
                nc_dq8_2bit_from_pair<1>(reg_val, i_lo, i_hi, sh, a0, a1, a2, a3);
                dot_tile_off(a0, a1, a2, a3, 8, has_next_after_pair);
                x_base += 16;
            };

            if (n_pairs > 0) {
                uint32_t reg_cur = nc_exl3_ld_weight_global<NT>(wp + lane_off);
                wp += pair_stride;
                for (int p = 0; p + 1 < n_pairs; ++p) {
                    const uint32_t reg_nxt = nc_exl3_ld_weight_global<NT>(wp + lane_off);
                    wp += pair_stride;
                    consume_pair(reg_cur, true);
                    reg_cur = reg_nxt;
                }
                consume_pair(reg_cur, has_tail);
            }
            if (has_tail) {
                const uint32_t* wp_tail = trellis_u32 + (static_cast<size_t>(k_end - 1) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt)) * static_cast<size_t>(TILE_U32);
                const uint32_t reg_b = (lane < 16) ? nc_exl3_ld_weight_global<NT>(wp_tail + lane) : 0u;
                uint32_t a0, a1, a2, a3;
                hf::dq8_mul1_2bit_reg_mma_a(reg_b, lane, a0, a1, a2, a3);
                dot_tile_off(a0, a1, a2, a3, 0, false);
            }
        }
    } else if constexpr (K_BITS == 3) {
        const hf::Dq3LaneMeta m3(lane);
        if (n_kt > 0) {
            uint32_t u0 = nc_exl3_ld_weight_global<NT>(wp + m3.idx0);
            uint32_t u1 = nc_exl3_ld_weight_global<NT>(wp + m3.idx1);
            uint32_t u2 = nc_exl3_ld_weight_global<NT>(wp + m3.idx2);
            wp += kt_stride;
            for (int i = 0; i + 1 < n_kt; ++i) {
                const uint32_t nu0 = nc_exl3_ld_weight_global<NT>(wp + m3.idx0);
                const uint32_t nu1 = nc_exl3_ld_weight_global<NT>(wp + m3.idx1);
                const uint32_t nu2 = nc_exl3_ld_weight_global<NT>(wp + m3.idx2);
                wp += kt_stride;
                uint32_t a0, a1, a2, a3;
                nc_dq8_3bit_from_regs(u0, u1, u2, m3.sh, a0, a1, a2, a3);
                dot_tile_off(a0, a1, a2, a3, 0, true);
                x_base += 8;
                u0 = nu0; u1 = nu1; u2 = nu2;
            }
            uint32_t a0, a1, a2, a3;
            nc_dq8_3bit_from_regs(u0, u1, u2, m3.sh, a0, a1, a2, a3);
            dot_tile_off(a0, a1, a2, a3, 0, false);
        }
    } else if constexpr (K_BITS == 15) {
        const uint32_t p15 = nc_pack_bf15_meta(lane);
        const uint32_t off0 = p15 & 31u;
        const uint32_t off1 = (p15 >> 5) & 31u;
        const uint32_t sh   = (p15 >> 10) & 31u;
        auto consume_15 = [&](uint32_t r0, uint32_t r1, bool pref) {
            uint32_t a0, a1, a2, a3;
            nc_dq8_15bit_from_2u32(r0, r1, sh, a0, a1, a2, a3);
            dot_tile_off(a0, a1, a2, a3, 0, pref);
            x_base += 8;
        };
        if (n_kt >= 2) {
            uint32_t u0_0 = nc_exl3_ld_weight_global<NT>(wp + off0);
            uint32_t u1_0 = nc_exl3_ld_weight_global<NT>(wp + off1);
            wp += kt_stride;
            uint32_t u0_1 = nc_exl3_ld_weight_global<NT>(wp + off0);
            uint32_t u1_1 = nc_exl3_ld_weight_global<NT>(wp + off1);
            wp += kt_stride;
            for (int i = 0; i + 2 < n_kt; ++i) {
                const uint32_t nu0 = nc_exl3_ld_weight_global<NT>(wp + off0);
                const uint32_t nu1 = nc_exl3_ld_weight_global<NT>(wp + off1);
                wp += kt_stride;
                consume_15(u0_0, u1_0, true);
                u0_0 = u0_1; u1_0 = u1_1;
                u0_1 = nu0;  u1_1 = nu1;
            }
            consume_15(u0_0, u1_0, true);
            consume_15(u0_1, u1_1, false);
        } else if (n_kt == 1) {
            consume_15(nc_exl3_ld_weight_global<NT>(wp + off0),
                       nc_exl3_ld_weight_global<NT>(wp + off1), false);
        }
    } else if constexpr (K_BITS == 25) {
        const uint32_t p0 = hf::DqHalfLaneMeta<2>(lane).p0;
        const uint32_t s7 = (p0 >> 10) & 31u;
        const uint32_t s3 = (p0 >> 25) & 31u;
        auto fetch_25 = [&](const uint32_t* p, uint32_t& a7, uint32_t& b7, uint32_t& a3w, uint32_t& b3w) {
            a7  = nc_exl3_ld_weight_global<NT>(p + (p0 & 31u));
            b7  = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 5) & 31u));
            a3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 15) & 31u));
            b3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 20) & 31u));
        };
        if (n_kt > 0) {
            uint32_t u0, u1, u2, u3;
            fetch_25(wp, u0, u1, u2, u3);
            wp += kt_stride;
            for (int i = 0; i + 1 < n_kt; ++i) {
                uint32_t nu0, nu1, nu2, nu3;
                fetch_25(wp, nu0, nu1, nu2, nu3);
                wp += kt_stride;
                uint32_t a0, a1, a2, a3;
                nc_dq8_half_from_regs<2>(u0, u1, u2, u3, s7, s3, a0, a1, a2, a3);
                dot_tile_off(a0, a1, a2, a3, 0, true);
                x_base += 8;
                u0 = nu0; u1 = nu1; u2 = nu2; u3 = nu3;
            }
            uint32_t a0, a1, a2, a3;
            nc_dq8_half_from_regs<2>(u0, u1, u2, u3, s7, s3, a0, a1, a2, a3);
            dot_tile_off(a0, a1, a2, a3, 0, false);
        }
    } else {
        const hf::Dq5LaneMeta m5(lane);
        const hf::Dq6LaneMeta m6(lane);
        for (int i = 0; i < n_kt; ++i) {
            uint32_t a0, a1, a2, a3;
            hf::dq8_mul1_bits_mma_a<K_BITS, NT>(wp, lane, m5, m6, a0, a1, a2, a3);
            dot_tile_off(a0, a1, a2, a3, 0, i + 1 < n_kt);
            x_base += 8;
            wp += kt_stride;
        }
    }
#pragma unroll
    for (int m = 0; m < CNT; ++m) { acc0[m] = r0[m]; acc1[m] = r1[m]; }
}

template <int K_BITS, int MAX_M, bool NT = false, bool X_PREFETCH = false, bool FROM_LDS = false, bool VARA2 = true>
static __device__ __forceinline__ void nc_exl3_splitk_tile_loop_grouped(
    const uint32_t* __restrict__ trellis_u32,
    const uint32_t* __restrict__ in_rot_u32,
    const int32_t pair_ids[MAX_M],
    int cnt,
    int K_DIM,
    int n_tiles,
    int nt,
    int k_start,
    int k_end,
    int lane,
    float acc0[MAX_M],
    float acc1[MAX_M],
    int x_row_u32 = 0)
{
    if (cnt == 2) {
        nc_exl3_splitk_tile_loop_exact<K_BITS, 2, NT, X_PREFETCH, FROM_LDS, VARA2>(
            trellis_u32, in_rot_u32, pair_ids, 2, K_DIM, n_tiles, nt, k_start, k_end, lane, acc0, acc1, x_row_u32);
        return;
    }
    if constexpr (MAX_M >= 3) {
        if (cnt == 3) {
            nc_exl3_splitk_tile_loop_exact<K_BITS, 3, NT, X_PREFETCH, FROM_LDS, VARA2>(
                trellis_u32, in_rot_u32, pair_ids, 3, K_DIM, n_tiles, nt, k_start, k_end, lane, acc0, acc1, x_row_u32);
            return;
        }
    }
    nc_exl3_splitk_tile_loop_exact<K_BITS, MAX_M, NT, X_PREFETCH, FROM_LDS, VARA2>(
        trellis_u32, in_rot_u32, pair_ids, cnt, K_DIM, n_tiles, nt, k_start, k_end, lane, acc0, acc1, x_row_u32);
}

// 2-N-Tile/Warp Grouped Split-K W2 Loop for M=2..4:
//   - Loads a1_rot ONCE per (k-tile, m) and reuses across BOTH nt0 and nt0+1!
//   - 2-bit: VarA direct-L1 (zero __shfl_sync / ds_bpermute) or 128B shuffle pair!
//   - 3-bit: 1-deep prefetch across both nt0 & nt0+1!
//   - X_PREFETCH: 1-deep activation register ring overlapping loads with weight dq8 & MACs!
//   - FROM_LDS: zero-bank-conflict broadcast from cooperatively staged s_a1 slice!
//   - HALF the CTAs (L>>7 vs L>>6) and HALF the global a1_rot traffic!
template <int K_BITS, int CNT, bool NT = false, bool X_PREFETCH = false, bool FROM_LDS = false, bool VARA2 = true, bool BIAS_FREE = false, bool NB_OUTER = false>
static __device__ __forceinline__ void nc_exl3_splitk_tile_loop_2n_exact(
    const uint32_t* __restrict__ trellis_u32,
    const uint32_t* __restrict__ in_rot_u32,
    const int32_t* pair_ids,
    int cnt,
    int K_DIM,
    int n_tiles,
    int nt0,
    int k_start,
    int k_end,
    int lane,
    float* acc0_0, float* acc1_0,
    float* acc0_1, float* acc1_1,
    int x_row_u32 = 0)
{
    constexpr int TILE_U32 = hf::exl3_tile_u32(K_BITS);
    static_assert(!NB_OUTER || K_BITS == 2 || K_BITS == 15);
    const size_t kt_stride = NB_OUTER ? TILE_U32 : static_cast<size_t>(n_tiles) * TILE_U32;
    const uint32_t* wp0 = trellis_u32 +
        nc_exl3_tile_u32_offset<NB_OUTER>(k_start, nt0, n_tiles, K_DIM >> 4, TILE_U32);
    constexpr int nt1_delta = (NB_OUTER ? 8 : 1) * TILE_U32;
    const size_t row_u32 = FROM_LDS ? static_cast<size_t>(x_row_u32) : static_cast<size_t>(K_DIM >> 1);
    const uint32_t* x_base = in_rot_u32 + (FROM_LDS ? 0 : (k_start << 3)) + (lane & 3);
    const int n_kt = k_end - k_start;

    constexpr bool STREAM_X = (CNT > 4);
    constexpr bool EFF_XP   = X_PREFETCH && !STREAM_X;
    using OffT = std::conditional_t<STREAM_X, uint32_t, size_t>;
    OffT p_off[STREAM_X ? 1 : CNT];
    if constexpr (!STREAM_X) {
#pragma unroll
        for (int m = 0; m < CNT; ++m) {
            if constexpr (FROM_LDS) {
                const int rm = (m < cnt) ? m : 0;
                p_off[m] = static_cast<OffT>(static_cast<size_t>(rm) * row_u32);
            } else {
                const int pm = (m < cnt) ? pair_ids[m] : pair_ids[0];
                p_off[m] = static_cast<OffT>(static_cast<size_t>(pm) * row_u32);
            }
        }
    }

    auto ld_x = [](const uint32_t* p) -> uint32_t {
        if constexpr (FROM_LDS) return *p;
        else                    return __ldg(p);
    };

    float r0_0[CNT], r1_0[CNT], r0_1[CNT], r1_1[CNT];
#pragma unroll
    for (int m = 0; m < CNT; ++m) {
        r0_0[m] = acc0_0[m]; r1_0[m] = acc1_0[m];
        r0_1[m] = acc0_1[m]; r1_1[m] = acc1_1[m];
    }

    uint32_t xb0[EFF_XP ? CNT : 1], xb1[EFF_XP ? CNT : 1];
    if constexpr (EFF_XP) {
        if (n_kt > 0) {
#pragma unroll
            for (int m = 0; m < CNT; ++m) {
                const uint32_t* xp = x_base + p_off[m];
                xb0[m] = ld_x(xp);
                xb1[m] = ld_x(xp + 4);
            }
        }
    }

    auto load_and_prefetch = [&](uint32_t b0[CNT], uint32_t b1[CNT], bool has_next) {
        if constexpr (STREAM_X) {
            (void)b0; (void)b1; (void)has_next;
            return;
        } else if constexpr (EFF_XP) {
#pragma unroll
            for (int m = 0; m < CNT; ++m) { b0[m] = xb0[m]; b1[m] = xb1[m]; }
            if (has_next) {
#pragma unroll
                for (int m = 0; m < CNT; ++m) {
                    const uint32_t* xp = x_base + p_off[m] + 8;
                    xb0[m] = ld_x(xp);
                    xb1[m] = ld_x(xp + 4);
                }
            }
        } else {
            (void)has_next;
#pragma unroll
            for (int m = 0; m < CNT; ++m) {
                const uint32_t* xp = x_base + p_off[m];
                b0[m] = ld_x(xp);
                b1[m] = ld_x(xp + 4);
            }
        }
        x_base += 8;
    };

    auto dot_2n_regs = [&](uint32_t a0_0, uint32_t a1_0, uint32_t a2_0, uint32_t a3_0,
                           uint32_t a0_1, uint32_t a1_1, uint32_t a2_1, uint32_t a3_1,
                           const uint32_t b0[CNT], const uint32_t b1[CNT]) {
        if constexpr (STREAM_X) {
            (void)b0; (void)b1;
#pragma unroll
            for (int m = 0; m < CNT; ++m) {
                const uint32_t* xp;
                if constexpr (FROM_LDS) {
                    const int rm = (m < cnt) ? m : 0;
                    xp = x_base + static_cast<size_t>(rm) * row_u32;
                } else {
                    const int pm = (m < cnt) ? pair_ids[m] : pair_ids[0];
                    xp = x_base + static_cast<size_t>(pm) * row_u32;
                }
                const uint32_t b0m = ld_x(xp);
                const uint32_t b1m = ld_x(xp + 4);
                r0_0[m] = nc_exl3_dot2_f16_acc(a0_0, b0m, nc_exl3_dot2_f16_acc(a2_0, b1m, r0_0[m]));
                r1_0[m] = nc_exl3_dot2_f16_acc(a1_0, b0m, nc_exl3_dot2_f16_acc(a3_0, b1m, r1_0[m]));
                r0_1[m] = nc_exl3_dot2_f16_acc(a0_1, b0m, nc_exl3_dot2_f16_acc(a2_1, b1m, r0_1[m]));
                r1_1[m] = nc_exl3_dot2_f16_acc(a1_1, b0m, nc_exl3_dot2_f16_acc(a3_1, b1m, r1_1[m]));
            }
            x_base += 8;
        } else {
#pragma unroll
            for (int m = 0; m < CNT; ++m) {
                r0_0[m] = nc_exl3_dot2_f16_acc(a0_0, b0[m], nc_exl3_dot2_f16_acc(a2_0, b1[m], r0_0[m]));
                r1_0[m] = nc_exl3_dot2_f16_acc(a1_0, b0[m], nc_exl3_dot2_f16_acc(a3_0, b1[m], r1_0[m]));
                r0_1[m] = nc_exl3_dot2_f16_acc(a0_1, b0[m], nc_exl3_dot2_f16_acc(a2_1, b1[m], r0_1[m]));
                r1_1[m] = nc_exl3_dot2_f16_acc(a1_1, b0[m], nc_exl3_dot2_f16_acc(a3_1, b1[m], r1_1[m]));
            }
        }
    };

    if constexpr (K_BITS == 2) {
        const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
        const uint32_t i_hi = (i_lo + 15u) & 15u;
        const uint32_t sh   = (lane & 1) ? 0u : 16u;
        if constexpr (VARA2) {
            if (n_kt > 0) {
                const uint32_t* wp1 = wp0 + nt1_delta;
                uint32_t lo0 = nc_exl3_ld_weight_global<NT>(wp0 + i_lo);
                uint32_t hi0 = nc_exl3_ld_weight_global<NT>(wp0 + i_hi);
                uint32_t lo1 = nc_exl3_ld_weight_global<NT>(wp1 + i_lo);
                uint32_t hi1 = nc_exl3_ld_weight_global<NT>(wp1 + i_hi);
                wp0 += kt_stride;
                for (int kt = 0; kt + 1 < n_kt; ++kt) {
                    uint32_t b0[CNT], b1[CNT];
                    load_and_prefetch(b0, b1, true);
                    const uint32_t* np1 = wp0 + nt1_delta;
                    const uint32_t nlo0 = nc_exl3_ld_weight_global<NT>(wp0 + i_lo);
                    const uint32_t nhi0 = nc_exl3_ld_weight_global<NT>(wp0 + i_hi);
                    const uint32_t nlo1 = nc_exl3_ld_weight_global<NT>(np1 + i_lo);
                    const uint32_t nhi1 = nc_exl3_ld_weight_global<NT>(np1 + i_hi);
                    wp0 += nc_exl3_fetch_step<NB_OUTER>(kt_stride, n_kt - kt - 1);
                    uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
                    nc_dq8_2bit_from_words<BIAS_FREE>(lo0, hi0, sh, a0_0, a1_0, a2_0, a3_0);
                    nc_dq8_2bit_from_words<BIAS_FREE>(lo1, hi1, sh, a0_1, a1_1, a2_1, a3_1);
                    dot_2n_regs(a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1, b0, b1);
                    lo0 = nlo0; hi0 = nhi0;
                    lo1 = nlo1; hi1 = nhi1;
                }
                uint32_t b0[CNT], b1[CNT];
                load_and_prefetch(b0, b1, false);
                uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
                nc_dq8_2bit_from_words<BIAS_FREE>(lo0, hi0, sh, a0_0, a1_0, a2_0, a3_0);
                nc_dq8_2bit_from_words<BIAS_FREE>(lo1, hi1, sh, a0_1, a1_1, a2_1, a3_1);
                dot_2n_regs(a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1, b0, b1);
            }
        } else {
            auto consume_2n = [&](uint32_t reg_val, bool has_next) {
                uint32_t b0[CNT], b1[CNT];
                load_and_prefetch(b0, b1, has_next);
                uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
                nc_dq8_2bit_from_pair<0, BIAS_FREE>(reg_val, i_lo, i_hi, sh, a0_0, a1_0, a2_0, a3_0);
                nc_dq8_2bit_from_pair<1, BIAS_FREE>(reg_val, i_lo, i_hi, sh, a0_1, a1_1, a2_1, a3_1);
                dot_2n_regs(a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1, b0, b1);
            };

            if (n_kt >= 2) {
                uint32_t reg0 = nc_exl3_ld_weight_global<NT>(wp0 + (NB_OUTER ? nc_exl3_pair_lane(lane) : lane)); wp0 += kt_stride;
                uint32_t reg1 = nc_exl3_ld_weight_global<NT>(wp0 + (NB_OUTER ? nc_exl3_pair_lane(lane) : lane)); wp0 += kt_stride;
                for (int kt = 0; kt + 2 < n_kt; ++kt) {
                    const uint32_t reg2 = nc_exl3_ld_weight_global<NT>(wp0 + (NB_OUTER ? nc_exl3_pair_lane(lane) : lane));
                    wp0 += nc_exl3_fetch_step<NB_OUTER>(kt_stride, n_kt - kt - 2);
                    consume_2n(reg0, true);
                    reg0 = reg1;
                    reg1 = reg2;
                }
                consume_2n(reg0, true);
                consume_2n(reg1, false);
            } else if (n_kt == 1) {
                consume_2n(nc_exl3_ld_weight_global<NT>(wp0 + (NB_OUTER ? nc_exl3_pair_lane(lane) : lane)), false);
            }
        }
    } else if constexpr (K_BITS == 3) {
        const hf::Dq3LaneMeta m3(lane);
        if (n_kt > 0) {
            const uint32_t* wp1 = wp0 + TILE_U32;
            uint32_t u0_0 = nc_exl3_ld_weight_global<NT>(wp0 + m3.idx0);
            uint32_t u1_0 = nc_exl3_ld_weight_global<NT>(wp0 + m3.idx1);
            uint32_t u2_0 = nc_exl3_ld_weight_global<NT>(wp0 + m3.idx2);
            uint32_t u0_1 = nc_exl3_ld_weight_global<NT>(wp1 + m3.idx0);
            uint32_t u1_1 = nc_exl3_ld_weight_global<NT>(wp1 + m3.idx1);
            uint32_t u2_1 = nc_exl3_ld_weight_global<NT>(wp1 + m3.idx2);
            wp0 += kt_stride;
            for (int kt = 0; kt + 1 < n_kt; ++kt) {
                uint32_t b0[CNT], b1[CNT];
                load_and_prefetch(b0, b1, true);
                const uint32_t* np1 = wp0 + TILE_U32;
                const uint32_t nu0_0 = nc_exl3_ld_weight_global<NT>(wp0 + m3.idx0);
                const uint32_t nu1_0 = nc_exl3_ld_weight_global<NT>(wp0 + m3.idx1);
                const uint32_t nu2_0 = nc_exl3_ld_weight_global<NT>(wp0 + m3.idx2);
                const uint32_t nu0_1 = nc_exl3_ld_weight_global<NT>(np1 + m3.idx0);
                const uint32_t nu1_1 = nc_exl3_ld_weight_global<NT>(np1 + m3.idx1);
                const uint32_t nu2_1 = nc_exl3_ld_weight_global<NT>(np1 + m3.idx2);
                wp0 += kt_stride;
                uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
                nc_dq8_3bit_from_regs(u0_0, u1_0, u2_0, m3.sh, a0_0, a1_0, a2_0, a3_0);
                nc_dq8_3bit_from_regs(u0_1, u1_1, u2_1, m3.sh, a0_1, a1_1, a2_1, a3_1);
                dot_2n_regs(a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1, b0, b1);
                u0_0 = nu0_0; u1_0 = nu1_0; u2_0 = nu2_0;
                u0_1 = nu0_1; u1_1 = nu1_1; u2_1 = nu2_1;
            }
            uint32_t b0[CNT], b1[CNT];
            load_and_prefetch(b0, b1, false);
            uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
            nc_dq8_3bit_from_regs(u0_0, u1_0, u2_0, m3.sh, a0_0, a1_0, a2_0, a3_0);
            nc_dq8_3bit_from_regs(u0_1, u1_1, u2_1, m3.sh, a0_1, a1_1, a2_1, a3_1);
            dot_2n_regs(a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1, b0, b1);
        }
    } else if constexpr (K_BITS == 15) {
        const uint32_t p15 = nc_pack_bf15_meta(lane);
        const uint32_t off0 = p15 & 31u;
        const uint32_t off1 = (p15 >> 5) & 31u;
        const uint32_t sh   = (p15 >> 10) & 31u;
        if (n_kt > 0) {
            const uint32_t* wp1 = wp0 + nt1_delta;
            uint32_t u0_0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
            uint32_t u1_0 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
            uint32_t u0_1 = nc_exl3_ld_weight_global<NT>(wp1 + off0);
            uint32_t u1_1 = nc_exl3_ld_weight_global<NT>(wp1 + off1);
            wp0 += kt_stride;
            for (int kt = 0; kt + 1 < n_kt; ++kt) {
                uint32_t b0[CNT], b1[CNT];
                load_and_prefetch(b0, b1, true);
                const uint32_t* np1 = wp0 + nt1_delta;
                const uint32_t nu0_0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
                const uint32_t nu1_0 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
                const uint32_t nu0_1 = nc_exl3_ld_weight_global<NT>(np1 + off0);
                const uint32_t nu1_1 = nc_exl3_ld_weight_global<NT>(np1 + off1);
                wp0 += nc_exl3_fetch_step<NB_OUTER>(kt_stride, n_kt - kt - 1);
                uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
                nc_dq8_15bit_from_2u32<BIAS_FREE>(u0_0, u1_0, sh, a0_0, a1_0, a2_0, a3_0);
                nc_dq8_15bit_from_2u32<BIAS_FREE>(u0_1, u1_1, sh, a0_1, a1_1, a2_1, a3_1);
                dot_2n_regs(a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1, b0, b1);
                u0_0 = nu0_0; u1_0 = nu1_0;
                u0_1 = nu0_1; u1_1 = nu1_1;
            }
            uint32_t b0[CNT], b1[CNT];
            load_and_prefetch(b0, b1, false);
            uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
            nc_dq8_15bit_from_2u32<BIAS_FREE>(u0_0, u1_0, sh, a0_0, a1_0, a2_0, a3_0);
            nc_dq8_15bit_from_2u32<BIAS_FREE>(u0_1, u1_1, sh, a0_1, a1_1, a2_1, a3_1);
            dot_2n_regs(a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1, b0, b1);
        }
    } else if constexpr (K_BITS == 25) {
        const uint32_t p0 = hf::DqHalfLaneMeta<2>(lane).p0;
        const uint32_t s7 = (p0 >> 10) & 31u;
        const uint32_t s3 = (p0 >> 25) & 31u;
        auto fetch_25 = [&](const uint32_t* p, uint32_t& a7, uint32_t& b7, uint32_t& a3w, uint32_t& b3w) {
            a7  = nc_exl3_ld_weight_global<NT>(p + (p0 & 31u));
            b7  = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 5) & 31u));
            a3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 15) & 31u));
            b3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 20) & 31u));
        };
        if (n_kt > 0) {
            const uint32_t* wp1 = wp0 + TILE_U32;
            uint32_t u0_0, u1_0, u2_0, u3_0, u0_1, u1_1, u2_1, u3_1;
            fetch_25(wp0, u0_0, u1_0, u2_0, u3_0);
            fetch_25(wp1, u0_1, u1_1, u2_1, u3_1);
            wp0 += kt_stride;
            for (int kt = 0; kt + 1 < n_kt; ++kt) {
                uint32_t b0[CNT], b1[CNT];
                load_and_prefetch(b0, b1, true);
                const uint32_t* np1 = wp0 + TILE_U32;
                uint32_t nu0_0, nu1_0, nu2_0, nu3_0, nu0_1, nu1_1, nu2_1, nu3_1;
                fetch_25(wp0, nu0_0, nu1_0, nu2_0, nu3_0);
                fetch_25(np1, nu0_1, nu1_1, nu2_1, nu3_1);
                wp0 += kt_stride;
                uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
                nc_dq8_half_from_regs<2>(u0_0, u1_0, u2_0, u3_0, s7, s3, a0_0, a1_0, a2_0, a3_0);
                nc_dq8_half_from_regs<2>(u0_1, u1_1, u2_1, u3_1, s7, s3, a0_1, a1_1, a2_1, a3_1);
                dot_2n_regs(a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1, b0, b1);
                u0_0 = nu0_0; u1_0 = nu1_0; u2_0 = nu2_0; u3_0 = nu3_0;
                u0_1 = nu0_1; u1_1 = nu1_1; u2_1 = nu2_1; u3_1 = nu3_1;
            }
            uint32_t b0[CNT], b1[CNT];
            load_and_prefetch(b0, b1, false);
            uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
            nc_dq8_half_from_regs<2>(u0_0, u1_0, u2_0, u3_0, s7, s3, a0_0, a1_0, a2_0, a3_0);
            nc_dq8_half_from_regs<2>(u0_1, u1_1, u2_1, u3_1, s7, s3, a0_1, a1_1, a2_1, a3_1);
            dot_2n_regs(a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1, b0, b1);
        }
    } else {
        const hf::Dq5LaneMeta m5(lane);
        const hf::Dq6LaneMeta m6(lane);
        for (int kt = 0; kt < n_kt; ++kt) {
            uint32_t b0[CNT], b1[CNT];
            load_and_prefetch(b0, b1, kt + 1 < n_kt);
            uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
            hf::dq8_mul1_bits_mma_a<K_BITS, NT>(wp0, lane, m5, m6, a0_0, a1_0, a2_0, a3_0);
            hf::dq8_mul1_bits_mma_a<K_BITS, NT>(wp0 + TILE_U32, lane, m5, m6, a0_1, a1_1, a2_1, a3_1);
            dot_2n_regs(a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1, b0, b1);
            wp0 += kt_stride;
        }
    }

#pragma unroll
    for (int m = 0; m < CNT; ++m) {
        acc0_0[m] = r0_0[m]; acc1_0[m] = r1_0[m];
        acc0_1[m] = r0_1[m]; acc1_1[m] = r1_1[m];
    }
}

template <int K_BITS, int MAX_M, bool NT = false, bool X_PREFETCH = false, bool FROM_LDS = false, bool VARA2 = true, bool BIAS_FREE = false, bool NB_OUTER = false>
static __device__ __forceinline__ void nc_exl3_splitk_tile_loop_2n_grouped(
    const uint32_t* __restrict__ trellis_u32,
    const uint32_t* __restrict__ in_rot_u32,
    const int32_t* pair_ids,
    int cnt,
    int K_DIM,
    int n_tiles,
    int nt0,
    int k_start,
    int k_end,
    int lane,
    float acc0_0[MAX_M], float acc1_0[MAX_M],
    float acc0_1[MAX_M], float acc1_1[MAX_M],
    int x_row_u32 = 0)
{
    if (cnt == 2) {
        nc_exl3_splitk_tile_loop_2n_exact<K_BITS, 2, NT, X_PREFETCH, FROM_LDS, VARA2, BIAS_FREE, NB_OUTER>(
            trellis_u32, in_rot_u32, pair_ids, 2, K_DIM, n_tiles, nt0, k_start, k_end, lane,
            acc0_0, acc1_0, acc0_1, acc1_1, x_row_u32);
        return;
    }
    if constexpr (MAX_M == 3 || MAX_M == 4) {
        if (cnt == 3) {
            nc_exl3_splitk_tile_loop_2n_exact<K_BITS, 3, NT, X_PREFETCH, FROM_LDS, VARA2, BIAS_FREE, NB_OUTER>(
                trellis_u32, in_rot_u32, pair_ids, 3, K_DIM, n_tiles, nt0, k_start, k_end, lane,
                acc0_0, acc1_0, acc0_1, acc1_1, x_row_u32);
            return;
        }
    }
    if constexpr (MAX_M >= 4) {
        if (cnt <= 4) {
            nc_exl3_splitk_tile_loop_2n_exact<K_BITS, 4, NT, X_PREFETCH, FROM_LDS, VARA2, BIAS_FREE, NB_OUTER>(
                trellis_u32, in_rot_u32, pair_ids, (MAX_M == 4) ? 4 : cnt, K_DIM, n_tiles, nt0, k_start, k_end, lane,
                acc0_0, acc1_0, acc0_1, acc1_1, x_row_u32);
            return;
        }
    }
    nc_exl3_splitk_tile_loop_2n_exact<K_BITS, MAX_M, NT, X_PREFETCH, FROM_LDS, VARA2, BIAS_FREE, NB_OUTER>(
        trellis_u32, in_rot_u32, pair_ids, cnt, K_DIM, n_tiles, nt0, k_start, k_end, lane,
        acc0_0, acc1_0, acc0_1, acc1_1, x_row_u32);
}

// ============================================================================
// Contiguous-128B 2-N-Tile/Warp (4 warps/CTA = 128 threads, 128 cols/CTA)
// EXL3-v5 MoE Split-K W2 Loop & Kernel for M=1 Decode:
//   - 2-bit: ONE contiguous 128-byte load (wp0 + lane) covers BOTH nt0 & nt0+1!
//   - 3-bit: 1-deep branchless prefetch across both nt0 & nt0+1!
//   - Activations a1_rot loaded ONCE per k-tile and reused across 2 N-tiles!
//   - HALF the CTAs (L>>7 vs L>>6) and HALF the global a1_rot traffic!
// ============================================================================
template <int K_BITS, bool NT, bool VARA2 = true, bool DEEP15 = true, bool BIAS_FREE = false,
          bool NB_OUTER = false, int NB_WARPS = 4>
static __device__ __forceinline__ void nc_exl3_splitk_tile_loop_2n(
    const uint32_t* __restrict__ trellis_u32,
    const uint32_t* __restrict__ x_u32_base,
    int n_tiles,
    int nt0,
    int k_start,
    int k_end,
    int lane,
    float& acc0_0, float& acc1_0,
    float& acc0_1, float& acc1_1,
    int k_tiles_total = 0)
{
    static_assert(!NB_OUTER || K_BITS == 2 || K_BITS == 15);
    if constexpr (NB_OUTER && K_BITS == 2) {
        const int32_t pair = 0;
        nc_exl3_splitk_tile_loop_2n_exact<2, 1, NT, false, false, VARA2, BIAS_FREE, true>(
            trellis_u32, x_u32_base, &pair, 1, k_tiles_total << 4, n_tiles, nt0, k_start, k_end, lane,
            &acc0_0, &acc1_0, &acc0_1, &acc1_1);
        return;
    }
    constexpr int TILE_U32 = hf::exl3_tile_u32(K_BITS);
    const size_t kt_stride = static_cast<size_t>(n_tiles) * static_cast<size_t>(TILE_U32);
    const uint32_t* wp0 = trellis_u32 + (static_cast<size_t>(k_start) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt0)) * static_cast<size_t>(TILE_U32);
    const uint32_t* x_u32 = x_u32_base + (k_start << 3) + (lane & 3);
    const int n_kt = k_end - k_start;

    if constexpr (K_BITS == 2) {
        const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
        const uint32_t i_hi = (i_lo + 15u) & 15u;
        const uint32_t sh   = (lane & 1) ? 0u : 16u;
        if constexpr (VARA2) {
            if (n_kt > 0) {
                const uint32_t* wp1 = wp0 + TILE_U32;
                uint32_t lo0 = nc_exl3_ld_weight_global<NT>(wp0 + i_lo);
                uint32_t hi0 = nc_exl3_ld_weight_global<NT>(wp0 + i_hi);
                uint32_t lo1 = nc_exl3_ld_weight_global<NT>(wp1 + i_lo);
                uint32_t hi1 = nc_exl3_ld_weight_global<NT>(wp1 + i_hi);
                wp0 += kt_stride;
                for (int kt = 0; kt + 1 < n_kt; ++kt) {
                    const uint32_t x0 = __ldg(x_u32);
                    const uint32_t x1 = __ldg(x_u32 + 4);
                    x_u32 += 8;
                    const uint32_t* np1 = wp0 + TILE_U32;
                    const uint32_t nlo0 = nc_exl3_ld_weight_global<NT>(wp0 + i_lo);
                    const uint32_t nhi0 = nc_exl3_ld_weight_global<NT>(wp0 + i_hi);
                    const uint32_t nlo1 = nc_exl3_ld_weight_global<NT>(np1 + i_lo);
                    const uint32_t nhi1 = nc_exl3_ld_weight_global<NT>(np1 + i_hi);
                    wp0 += kt_stride;
                    uint32_t a0, a1, a2, a3;
                    nc_dq8_2bit_from_words<BIAS_FREE>(lo0, hi0, sh, a0, a1, a2, a3);
                    acc0_0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_0));
                    acc1_0 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_0));
                    nc_dq8_2bit_from_words<BIAS_FREE>(lo1, hi1, sh, a0, a1, a2, a3);
                    acc0_1 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_1));
                    acc1_1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_1));
                    lo0 = nlo0; hi0 = nhi0;
                    lo1 = nlo1; hi1 = nhi1;
                }
                const uint32_t x0 = __ldg(x_u32);
                const uint32_t x1 = __ldg(x_u32 + 4);
                uint32_t a0, a1, a2, a3;
                nc_dq8_2bit_from_words<BIAS_FREE>(lo0, hi0, sh, a0, a1, a2, a3);
                acc0_0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_0));
                acc1_0 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_0));
                nc_dq8_2bit_from_words<BIAS_FREE>(lo1, hi1, sh, a0, a1, a2, a3);
                acc0_1 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_1));
                acc1_1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_1));
            }
            return;
        }

        auto consume_2n = [&](uint32_t reg_val) {
            const uint32_t x0 = __ldg(x_u32);
            const uint32_t x1 = __ldg(x_u32 + 4);
            x_u32 += 8;
            uint32_t a0, a1, a2, a3;
            nc_dq8_2bit_from_pair<0, BIAS_FREE>(reg_val, i_lo, i_hi, sh, a0, a1, a2, a3);
            acc0_0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_0));
            acc1_0 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_0));
            nc_dq8_2bit_from_pair<1, BIAS_FREE>(reg_val, i_lo, i_hi, sh, a0, a1, a2, a3);
            acc0_1 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_1));
            acc1_1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_1));
        };

        if (n_kt >= 2) {
            uint32_t reg0 = nc_exl3_ld_weight_global<NT>(wp0 + lane); wp0 += kt_stride;
            uint32_t reg1 = nc_exl3_ld_weight_global<NT>(wp0 + lane); wp0 += kt_stride;
            for (int kt = 0; kt + 2 < n_kt; ++kt) {
                const uint32_t reg2 = nc_exl3_ld_weight_global<NT>(wp0 + lane);
                wp0 += kt_stride;
                consume_2n(reg0);
                reg0 = reg1;
                reg1 = reg2;
            }
            consume_2n(reg0);
            consume_2n(reg1);
        } else if (n_kt == 1) {
            consume_2n(nc_exl3_ld_weight_global<NT>(wp0 + lane));
        }
        return;
    }

    if constexpr (K_BITS == 3) {
        const hf::Dq3LaneMeta m3(lane);
        if (n_kt > 0) {
            const uint32_t* wp1 = wp0 + TILE_U32;
            uint32_t u0_0 = nc_exl3_ld_weight_global<NT>(wp0 + m3.idx0);
            uint32_t u1_0 = nc_exl3_ld_weight_global<NT>(wp0 + m3.idx1);
            uint32_t u2_0 = nc_exl3_ld_weight_global<NT>(wp0 + m3.idx2);
            uint32_t u0_1 = nc_exl3_ld_weight_global<NT>(wp1 + m3.idx0);
            uint32_t u1_1 = nc_exl3_ld_weight_global<NT>(wp1 + m3.idx1);
            uint32_t u2_1 = nc_exl3_ld_weight_global<NT>(wp1 + m3.idx2);
            wp0 += kt_stride;
            for (int kt = 0; kt + 1 < n_kt; ++kt) {
                const uint32_t x0 = __ldg(x_u32);
                const uint32_t x1 = __ldg(x_u32 + 4);
                x_u32 += 8;
                const uint32_t* np1 = wp0 + TILE_U32;
                const uint32_t nu0_0 = nc_exl3_ld_weight_global<NT>(wp0 + m3.idx0);
                const uint32_t nu1_0 = nc_exl3_ld_weight_global<NT>(wp0 + m3.idx1);
                const uint32_t nu2_0 = nc_exl3_ld_weight_global<NT>(wp0 + m3.idx2);
                const uint32_t nu0_1 = nc_exl3_ld_weight_global<NT>(np1 + m3.idx0);
                const uint32_t nu1_1 = nc_exl3_ld_weight_global<NT>(np1 + m3.idx1);
                const uint32_t nu2_1 = nc_exl3_ld_weight_global<NT>(np1 + m3.idx2);
                wp0 += kt_stride;
                uint32_t a0, a1, a2, a3;
                nc_dq8_3bit_from_regs(u0_0, u1_0, u2_0, m3.sh, a0, a1, a2, a3);
                acc0_0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_0));
                acc1_0 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_0));
                nc_dq8_3bit_from_regs(u0_1, u1_1, u2_1, m3.sh, a0, a1, a2, a3);
                acc0_1 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_1));
                acc1_1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_1));
                u0_0 = nu0_0; u1_0 = nu1_0; u2_0 = nu2_0;
                u0_1 = nu0_1; u1_1 = nu1_1; u2_1 = nu2_1;
            }
            const uint32_t x0 = __ldg(x_u32);
            const uint32_t x1 = __ldg(x_u32 + 4);
            uint32_t a0, a1, a2, a3;
            nc_dq8_3bit_from_regs(u0_0, u1_0, u2_0, m3.sh, a0, a1, a2, a3);
            acc0_0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_0));
            acc1_0 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_0));
            nc_dq8_3bit_from_regs(u0_1, u1_1, u2_1, m3.sh, a0, a1, a2, a3);
            acc0_1 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_1));
            acc1_1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_1));
        }
        return;
    }

    if constexpr (K_BITS == 15) {
        const uint32_t p15 = nc_pack_bf15_meta(lane);
        const uint32_t off0 = p15 & 31u;
        const uint32_t off1 = (p15 >> 5) & 31u;
        const uint32_t sh   = (p15 >> 10) & 31u;
        auto consume_15_2n = [&](uint32_t r0_0, uint32_t r1_0, uint32_t r0_1, uint32_t r1_1) {
            const uint32_t x0 = __ldg(x_u32);
            const uint32_t x1 = __ldg(x_u32 + 4);
            x_u32 += 8;
            uint32_t a0, a1, a2, a3;
            nc_dq8_15bit_from_2u32<BIAS_FREE>(r0_0, r1_0, sh, a0, a1, a2, a3);
            acc0_0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_0));
            acc1_0 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_0));
            nc_dq8_15bit_from_2u32<BIAS_FREE>(r0_1, r1_1, sh, a0, a1, a2, a3);
            acc0_1 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_1));
            acc1_1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_1));
        };
        if constexpr (NB_OUTER) {
            // ---- Sprint-2A: N-Block-Outer coalesced granule staging (1.5 bpw / dwordx3) ----
            // In the N-Block-Outer layout the 8 k-tiles of one n-tile are CONTIGUOUS, and the
            // granules of n-tiles nt0 and nt0+1 are adjacent (nt0 is even and both share an
            // n-block), so one warp covers both with 2 x global_load_dwordx3 (2 x 384 B,
            // perfectly coalesced) instead of 64 scattered global_load_dword. The pair is
            // staged into WARP-PRIVATE LDS (no __syncthreads, s_waitcnt lgkmcnt only) and
            // replayed with 8 x ds_read2_b32 whose immediates (0, TILE_U32) are compile-time.
            constexpr int GU  = 8 * TILE_U32;   // 96 u32 = 384 B per 8-k-tile granule
            constexpr int PGU = 2 * GU;         // 192 u32 = 768 B per (nt0, nt0+1) granule pair
            static_assert(PGU % 32 == 0, "granule pair must divide evenly across the warp");
            // The ds_read2_b32 pair uses a runtime base (slot + k-tile + lane off) plus the
            // compile-time dword immediates {0, TILE_U32}; both must fit the 8-bit field.
            static_assert(TILE_U32 <= 255, "ds_read2_b32 dword immediate must fit 8 bits");
            static_assert(GU == 32 * 3, "one 8-k-tile granule must be exactly 32 lanes x dwordx3");
            __shared__ __align__(16) uint32_t s_nb[NB_WARPS][2 * PGU];   // SW_SLOTS = 2
            uint32_t* const s_me = s_nb[threadIdx.x >> 5];

            // k_start/k_end are 8-aligned under NB_OUTER (the kernel rounds kt_per to 8).
            const int kg0  = k_start >> 3;
            const int n_kg = (k_end - k_start) >> 3;
            if (n_kg <= 0) return;

            auto stage = [&](int g) {
                const uint32_t* src = trellis_u32 + nc_exl3_nblock_granule_u32_offset(
                    (kg0 + g) << 3, nt0, k_tiles_total, TILE_U32);
                uint32_t* dst = s_me + (g & 1) * PGU;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const nc_u96 v = *(reinterpret_cast<const nc_u96*>(src + h * GU) + lane);
                    *(reinterpret_cast<nc_u96*>(dst + h * GU) + lane) = v;
                }
            };

            stage(0);
            for (int g = 0; g < n_kg; ++g) {
                if (g + 1 < n_kg) stage(g + 1);   // prefetch into the other slot (warp-private)
                const uint32_t* __restrict__ s_cur = s_me + (g & 1) * PGU;
#pragma unroll
                for (int t = 0; t < 8; t += 2) {
                    const uint32_t* b0 = s_cur + t * TILE_U32;
                    const uint32_t* b1 = b0 + GU;
                    const uint32_t u0_a = b0[off0];
                    const uint32_t u0_b = b0[off0 + TILE_U32];
                    const uint32_t v0_a = b0[off1];
                    const uint32_t v0_b = b0[off1 + TILE_U32];
                    const uint32_t u1_a = b1[off0];
                    const uint32_t u1_b = b1[off0 + TILE_U32];
                    const uint32_t v1_a = b1[off1];
                    const uint32_t v1_b = b1[off1 + TILE_U32];
                    consume_15_2n(u0_a, v0_a, u1_a, v1_a);
                    consume_15_2n(u0_b, v0_b, u1_b, v1_b);
                }
            }
            return;
        }
        if constexpr (DEEP15) {
            if (n_kt >= 3) {
                const uint32_t* wp1 = wp0 + TILE_U32;
                uint32_t u0_0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
                uint32_t u1_0 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
                uint32_t u0_1 = nc_exl3_ld_weight_global<NT>(wp1 + off0);
                uint32_t u1_1 = nc_exl3_ld_weight_global<NT>(wp1 + off1);
                wp0 += kt_stride; wp1 = wp0 + TILE_U32;
                uint32_t v0_0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
                uint32_t v1_0 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
                uint32_t v0_1 = nc_exl3_ld_weight_global<NT>(wp1 + off0);
                uint32_t v1_1 = nc_exl3_ld_weight_global<NT>(wp1 + off1);
                wp0 += kt_stride; wp1 = wp0 + TILE_U32;
                uint32_t w0_0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
                uint32_t w1_0 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
                uint32_t w0_1 = nc_exl3_ld_weight_global<NT>(wp1 + off0);
                uint32_t w1_1 = nc_exl3_ld_weight_global<NT>(wp1 + off1);
                wp0 += kt_stride;
                for (int kt = 0; kt + 3 < n_kt; ++kt) {
                    const uint32_t* np1 = wp0 + TILE_U32;
                    const uint32_t nu0_0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
                    const uint32_t nu1_0 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
                    const uint32_t nu0_1 = nc_exl3_ld_weight_global<NT>(np1 + off0);
                    const uint32_t nu1_1 = nc_exl3_ld_weight_global<NT>(np1 + off1);
                    wp0 += kt_stride;
                    consume_15_2n(u0_0, u1_0, u0_1, u1_1);
                    u0_0 = v0_0; u1_0 = v1_0; u0_1 = v0_1; u1_1 = v1_1;
                    v0_0 = w0_0; v1_0 = w1_0; v0_1 = w0_1; v1_1 = w1_1;
                    w0_0 = nu0_0; w1_0 = nu1_0; w0_1 = nu0_1; w1_1 = nu1_1;
                }
                consume_15_2n(u0_0, u1_0, u0_1, u1_1);
                consume_15_2n(v0_0, v1_0, v0_1, v1_1);
                consume_15_2n(w0_0, w1_0, w0_1, w1_1);
            } else if (n_kt == 2) {
                const uint32_t* wp1 = wp0 + TILE_U32;
                uint32_t u0_0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
                uint32_t u1_0 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
                uint32_t u0_1 = nc_exl3_ld_weight_global<NT>(wp1 + off0);
                uint32_t u1_1 = nc_exl3_ld_weight_global<NT>(wp1 + off1);
                wp0 += kt_stride; wp1 = wp0 + TILE_U32;
                uint32_t v0_0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
                uint32_t v1_0 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
                uint32_t v0_1 = nc_exl3_ld_weight_global<NT>(wp1 + off0);
                uint32_t v1_1 = nc_exl3_ld_weight_global<NT>(wp1 + off1);
                consume_15_2n(u0_0, u1_0, u0_1, u1_1);
                consume_15_2n(v0_0, v1_0, v0_1, v1_1);
            } else if (n_kt == 1) {
                const uint32_t* wp1 = wp0 + TILE_U32;
                consume_15_2n(nc_exl3_ld_weight_global<NT>(wp0 + off0),
                              nc_exl3_ld_weight_global<NT>(wp0 + off1),
                              nc_exl3_ld_weight_global<NT>(wp1 + off0),
                              nc_exl3_ld_weight_global<NT>(wp1 + off1));
            }
        } else if (n_kt > 0) {
            const uint32_t* wp1 = wp0 + TILE_U32;
            uint32_t u0_0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
            uint32_t u1_0 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
            uint32_t u0_1 = nc_exl3_ld_weight_global<NT>(wp1 + off0);
            uint32_t u1_1 = nc_exl3_ld_weight_global<NT>(wp1 + off1);
            wp0 += kt_stride;
            for (int kt = 0; kt + 1 < n_kt; ++kt) {
                const uint32_t x0 = __ldg(x_u32);
                const uint32_t x1 = __ldg(x_u32 + 4);
                x_u32 += 8;
                const uint32_t* np1 = wp0 + TILE_U32;
                const uint32_t nu0_0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
                const uint32_t nu1_0 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
                const uint32_t nu0_1 = nc_exl3_ld_weight_global<NT>(np1 + off0);
                const uint32_t nu1_1 = nc_exl3_ld_weight_global<NT>(np1 + off1);
                wp0 += kt_stride;
                uint32_t a0, a1, a2, a3;
                nc_dq8_15bit_from_2u32<BIAS_FREE>(u0_0, u1_0, sh, a0, a1, a2, a3);
                acc0_0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_0));
                acc1_0 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_0));
                nc_dq8_15bit_from_2u32<BIAS_FREE>(u0_1, u1_1, sh, a0, a1, a2, a3);
                acc0_1 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_1));
                acc1_1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_1));
                u0_0 = nu0_0; u1_0 = nu1_0;
                u0_1 = nu0_1; u1_1 = nu1_1;
            }
            consume_15_2n(u0_0, u1_0, u0_1, u1_1);
        }
        return;
    }

    if constexpr (K_BITS == 25) {
        const uint32_t p0 = hf::DqHalfLaneMeta<2>(lane).p0;
        const uint32_t s7 = (p0 >> 10) & 31u;
        const uint32_t s3 = (p0 >> 25) & 31u;
        auto fetch_25 = [&](const uint32_t* p, uint32_t& a7, uint32_t& b7, uint32_t& a3w, uint32_t& b3w) {
            a7  = nc_exl3_ld_weight_global<NT>(p + (p0 & 31u));
            b7  = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 5) & 31u));
            a3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 15) & 31u));
            b3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 20) & 31u));
        };
        if (n_kt > 0) {
            const uint32_t* wp1 = wp0 + TILE_U32;
            uint32_t u0_0, u1_0, u2_0, u3_0, u0_1, u1_1, u2_1, u3_1;
            fetch_25(wp0, u0_0, u1_0, u2_0, u3_0);
            fetch_25(wp1, u0_1, u1_1, u2_1, u3_1);
            wp0 += kt_stride;
            for (int kt = 0; kt + 1 < n_kt; ++kt) {
                const uint32_t x0 = __ldg(x_u32);
                const uint32_t x1 = __ldg(x_u32 + 4);
                x_u32 += 8;
                const uint32_t* np1 = wp0 + TILE_U32;
                uint32_t nu0_0, nu1_0, nu2_0, nu3_0, nu0_1, nu1_1, nu2_1, nu3_1;
                fetch_25(wp0, nu0_0, nu1_0, nu2_0, nu3_0);
                fetch_25(np1, nu0_1, nu1_1, nu2_1, nu3_1);
                wp0 += kt_stride;
                uint32_t a0, a1, a2, a3;
                nc_dq8_half_from_regs<2>(u0_0, u1_0, u2_0, u3_0, s7, s3, a0, a1, a2, a3);
                acc0_0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_0));
                acc1_0 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_0));
                nc_dq8_half_from_regs<2>(u0_1, u1_1, u2_1, u3_1, s7, s3, a0, a1, a2, a3);
                acc0_1 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_1));
                acc1_1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_1));
                u0_0 = nu0_0; u1_0 = nu1_0; u2_0 = nu2_0; u3_0 = nu3_0;
                u0_1 = nu0_1; u1_1 = nu1_1; u2_1 = nu2_1; u3_1 = nu3_1;
            }
            const uint32_t x0 = __ldg(x_u32);
            const uint32_t x1 = __ldg(x_u32 + 4);
            uint32_t a0, a1, a2, a3;
            nc_dq8_half_from_regs<2>(u0_0, u1_0, u2_0, u3_0, s7, s3, a0, a1, a2, a3);
            acc0_0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_0));
            acc1_0 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_0));
            nc_dq8_half_from_regs<2>(u0_1, u1_1, u2_1, u3_1, s7, s3, a0, a1, a2, a3);
            acc0_1 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_1));
            acc1_1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_1));
        }
        return;
    }

    const hf::Dq5LaneMeta m5(lane);
    const hf::Dq6LaneMeta m6(lane);
    for (int kt = 0; kt < n_kt; ++kt) {
        const uint32_t x0 = __ldg(x_u32);
        const uint32_t x1 = __ldg(x_u32 + 4);
        x_u32 += 8;
        uint32_t a0, a1, a2, a3;
        hf::dq8_mul1_bits_mma_a<K_BITS, NT>(wp0, lane, m5, m6, a0, a1, a2, a3);
        acc0_0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_0));
        acc1_0 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_0));
        hf::dq8_mul1_bits_mma_a<K_BITS, NT>(wp0 + TILE_U32, lane, m5, m6, a0, a1, a2, a3);
        acc0_1 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_1));
        acc1_1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_1));
        wp0 += kt_stride;
    }
}

// ============================================================================
// Wave-73 Track 1: Opt-in 2n Grid & Coalesced 4-Deep Tuned Loops
//   NEFON_EXL3_MOE_2N_GRID : 0 = legacy (persist_target_ctas=192)
//                            1 = auto (4 * persist_target_ctas, e.g. 768 @ 48 WGPs)
//                            N>=48 = explicit target CTA count clamped [48, 2048]
//   NEFON_EXL3_MOE_2N_TUNED: 0 = legacy kernels (default)
//                            1 = 1-load coalesced 128B(2b)/96B(1.5b) + 4-deep ring +
//                                dot_1t 4-reg reuse + uint32 p_off + no DEEP15 cliff
// ============================================================================
inline int nc_exl3_env_moe_2n_grid() {
    static const int v = []() {
        const char* s = hf::env::get("NEFON_EXL3_MOE_2N_GRID");
        if (!s || !s[0]) return 0;
        const int x = std::atoi(s);
        if (x <= 0) return 0;
        if (x == 1) return 1;
        return std::clamp(x, 48, 2048);
    }();
    return v;
}

inline bool nc_exl3_env_moe_2n_tuned() {
    static const bool v = []() {
        const char* s = hf::env::get("NEFON_EXL3_MOE_2N_TUNED");
        return (s && s[0]) ? (std::atoi(s) != 0) : false;
    }();
    return v;
}

// Wave-75 Track 1 env switches (bisected on gfx1100 silicon: SORT_CNT_DESC=1 winner;
// W2_2N_ALL_LDS & W1_2N_V2 defaulted 0 after silicon A/B showed +0.13/+0.14 ms):
inline bool nc_exl3_env_bool_default1(const char* name) {
    const char* s = hf::env::get(name);
    if (!s || !s[0]) return true;
    return !(s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F' ||
             std::strcmp(s, "off") == 0 || std::strcmp(s, "OFF") == 0);
}
inline bool nc_exl3_env_bool_default0(const char* name) {
    const char* s = hf::env::get(name);
    if (!s || !s[0]) return false;
    return !(s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F' ||
             std::strcmp(s, "off") == 0 || std::strcmp(s, "OFF") == 0);
}
inline bool nc_exl3_env_moe_w2_2n_all_lds() {
    static const bool v = nc_exl3_env_bool_default0("NEFON_EXL3_MOE_W2_2N_ALL_LDS");
    return v;
}
inline bool nc_exl3_env_moe_w2_2n_unified() {
    static const bool v = nc_exl3_env_bool_default0("NEFON_EXL3_MOE_W2_2N_UNIFIED");
    return v;
}
inline bool nc_exl3_env_moe_w2_2n_pipe() {
    static const bool v = nc_exl3_env_bool_default0("NEFON_EXL3_MOE_W2_2N_PIPE");
    return v;
}
inline int nc_exl3_env_moe_w2_w92_dyn_lds() {
    static const int v = w92::parse_w92_w2_dyn_lds_str(hf::env::get(w92::kW92W2DynLdsEnvName));
    return v;
}
inline bool nc_exl3_env_moe_sort_cnt_desc() {
    static const bool v = nc_exl3_env_bool_default1("NEFON_EXL3_MOE_SORT_CNT_DESC");
    return v;
}
inline bool nc_exl3_env_moe_w1_2n_v2() {
    static const bool v = nc_exl3_env_bool_default0("NEFON_EXL3_MOE_W1_2N_V2");
    return v;
}
inline bool nc_exl3_env_moe_w1_2n_pipe() {
    static const bool v = nc_exl3_env_bool_default0("NEFON_EXL3_MOE_W1_2N_PIPE");
    return v;
}
inline bool nc_exl3_env_w96_mall_color_opt() {
    static const bool v = nc_exl3_env_bool_default0("NEFON_W96_MALL_COLOR_OPT");
    return v;
}

inline int nc_exl3_resolve_2n_target_ctas(int persist_target_ctas, int env_grid) noexcept {
    if (env_grid <= 0) return persist_target_ctas;
    if (env_grid == 1) return std::clamp(persist_target_ctas * 4, 192, 1536);
    return std::clamp(env_grid, 48, 2048);
}

inline int nc_exl3_resolve_2n_w1_grid(
    int grp_u_cap, int n_nb_w1, int persist_target_ctas, int env_grid) noexcept
{
    const int target = nc_exl3_resolve_2n_target_ctas(persist_target_ctas, env_grid);
    return std::max(1, std::min(grp_u_cap * n_nb_w1, target));
}

inline int nc_exl3_resolve_2n_w2_uk_grid(
    int k_grid2, int grp_u_cap, int n_nb_w2, int persist_target_ctas, int env_grid) noexcept
{
    const int target = nc_exl3_resolve_2n_target_ctas(persist_target_ctas, env_grid);
    return std::max(1, std::min(k_grid2 * grp_u_cap, std::max(1, target / std::max(1, n_nb_w2))));
}

// Single coalesced global load per K-tile covering BOTH adjacent N-tiles (nt0, nt0+1):
//   K_BITS==2 : 32 lanes x 4 B = 128 B exact (1 full gfx1100 cache line, 1/4 LSU ops vs VarA)
//   K_BITS==15: 24 unique words =  96 B exact (3 contiguous 32 B sectors; min(lane, 23) is
//               100% branchless, zero s_cbranch_execz, zero exec-mask SGPR spill, zero OOB,
//               and lanes 24..31 coalesce into the same sector as lane 23!)
template <int K_BITS, bool NT>
static __device__ __forceinline__ uint32_t nc_exl3_ld_pair_2n(
    const uint32_t* __restrict__ wp0,
    int lane)
{
    static_assert(K_BITS == 2 || K_BITS == 15, "nc_exl3_ld_pair_2n supports 2b and 1.5b");
    if constexpr (K_BITS == 2) {
        return nc_exl3_ld_weight_global<NT>(wp0 + lane);
    } else {
        return nc_exl3_ld_weight_global<NT>(wp0 + (lane < 24 ? lane : 23));
    }
}

template <int K_BITS, int WHICH, bool BIAS_FREE>
static __device__ __forceinline__ void nc_exl3_dq8_2n_from_pair(
    uint32_t reg_pair,
    uint32_t meta_lo,
    uint32_t meta_hi,
    uint32_t sh,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3)
{
    if constexpr (K_BITS == 2) {
        nc_dq8_2bit_from_pair<WHICH, BIAS_FREE>(reg_pair, meta_lo, meta_hi, sh, a0, a1, a2, a3);
    } else {
        constexpr uint32_t BASE = (WHICH == 0) ? 0u : 12u;
        const uint32_t r0 = __shfl_sync(0xFFFFFFFFu, reg_pair, BASE + meta_lo);
        const uint32_t r1 = __shfl_sync(0xFFFFFFFFu, reg_pair, BASE + meta_hi);
        nc_dq8_15bit_from_2u32<BIAS_FREE>(r0, r1, sh, a0, a1, a2, a3);
    }
}

// Helper macro: prevent LLVM scheduler from hoisting/interleaving decode+dot bodies across pipeline slots.
#if defined(__HIP_DEVICE_COMPILE__)
#define NC_EXL3_SCHED_BARRIER() __builtin_amdgcn_sched_barrier(0)
#else
#define NC_EXL3_SCHED_BARRIER() do {} while (0)
#endif

// Prefetch up to 2 K-tiles of contiguous (nt0, nt0+1) weights ahead of LDS barriers (W2 DEPTH=2).
template <int K_BITS, bool NT>
static __device__ __forceinline__ void nc_exl3_prefetch2_pair_2n(
    const uint32_t* __restrict__ wp0,
    size_t kt_stride,
    int n_kt,
    int lane,
    uint32_t& pre0, uint32_t& pre1)
{
    pre0 = (n_kt > 0) ? nc_exl3_ld_pair_2n<K_BITS, NT>(wp0, lane) : 0u;
    pre1 = (n_kt > 1) ? nc_exl3_ld_pair_2n<K_BITS, NT>(wp0 + kt_stride, lane) : 0u;
}

// Prefetch up to 4 K-tiles of contiguous (nt0, nt0+1) weights ahead of Step-A/LDS barriers.
template <int K_BITS, bool NT>
static __device__ __forceinline__ void nc_exl3_prefetch4_pair_2n(
    const uint32_t* __restrict__ wp0,
    size_t kt_stride,
    int n_kt,
    int lane,
    uint32_t& pre0, uint32_t& pre1, uint32_t& pre2, uint32_t& pre3)
{
    pre0 = (n_kt > 0) ? nc_exl3_ld_pair_2n<K_BITS, NT>(wp0, lane) : 0u;
    pre1 = (n_kt > 1) ? nc_exl3_ld_pair_2n<K_BITS, NT>(wp0 + kt_stride, lane) : 0u;
    pre2 = (n_kt > 2) ? nc_exl3_ld_pair_2n<K_BITS, NT>(wp0 + 2 * kt_stride, lane) : 0u;
    pre3 = (n_kt > 3) ? nc_exl3_ld_pair_2n<K_BITS, NT>(wp0 + 3 * kt_stride, lane) : 0u;
}

// 2-wide batched uint4 LDS staging for W2 (keeps VGPR pressure <= 8 regs while overlapping loads).
static __device__ __forceinline__ void nc_exl3_stage_a1_lds_tuned(
    uint32_t* __restrict__ s_a1_u32,
    const uint32_t* __restrict__ a1_u32,
    const int32_t* pair_ids,
    int cnt,
    int row_u32,
    int k_start_u32,
    int slice_u32)
{
    const int slice_u4 = slice_u32 >> 2;
    const int tid = threadIdx.x;
    if (slice_u4 == 128 && cnt == 1) {
        const uint4* g0 = reinterpret_cast<const uint4*>(
            a1_u32 + static_cast<size_t>(pair_ids[0]) * static_cast<size_t>(row_u32) + k_start_u32);
        reinterpret_cast<uint4*>(s_a1_u32)[tid] = __ldg(g0 + tid);
        return;
    }
    if (slice_u4 == 128 && cnt >= 2 && cnt <= 4) {
        uint4* dst = reinterpret_cast<uint4*>(s_a1_u32);
        const uint4* g0 = reinterpret_cast<const uint4*>(
            a1_u32 + static_cast<size_t>(pair_ids[0]) * static_cast<size_t>(row_u32) + k_start_u32);
        const uint4* g1 = reinterpret_cast<const uint4*>(
            a1_u32 + static_cast<size_t>(pair_ids[1]) * static_cast<size_t>(row_u32) + k_start_u32);
        const uint4 v0 = __ldg(g0 + tid);
        const uint4 v1 = __ldg(g1 + tid);
        dst[tid] = v0;
        dst[128 + tid] = v1;
        if (cnt >= 3) {
            const uint4* g2 = reinterpret_cast<const uint4*>(
                a1_u32 + static_cast<size_t>(pair_ids[2]) * static_cast<size_t>(row_u32) + k_start_u32);
            const uint4 v2 = __ldg(g2 + tid);
            if (cnt >= 4) {
                const uint4* g3 = reinterpret_cast<const uint4*>(
                    a1_u32 + static_cast<size_t>(pair_ids[3]) * static_cast<size_t>(row_u32) + k_start_u32);
                const uint4 v3 = __ldg(g3 + tid);
                dst[256 + tid] = v2;
                dst[384 + tid] = v3;
            } else {
                dst[256 + tid] = v2;
            }
        }
        return;
    }
    nc_exl3_stage_a1_lds(s_a1_u32, a1_u32, pair_ids, cnt, row_u32, k_start_u32, slice_u32);
}

// Unified 4-deep software-pipelined coalesced 1-load 2n tile loop for BOTH W1 and W2 (K_BITS in {2, 15}).
// - 4-slot ring with NO v_mov shifts + NC_EXL3_SCHED_BARRIER() between slots -> true s_waitcnt vmcnt(3)
//   (384-512 B [2b] / 288-384 B [1.5b] genuinely in flight in hardware, zero VGPR interleaving blowup!)
// - 1 global_load_b32 slc dlc per k-tile (eliminates 2x duplicate VarA/1.5b sector requests)
// - Refills the slot immediately after 4x ds_bpermute reads it so all 4 future loads overlap decode+MAC
// - dot_1t reuses 4 decoded weight VGPRs sequentially across nt0 then nt0+1 (-4 VGPRs)
// - Single #pragma unroll 1 tail loop (eliminates straight-line unroll VGPR explosion in W2!)
// - uint32_t p_off when FROM_LDS or CNT<=4 (overflow-free for EXL3_GRP_MAX_PAIRS=272, FF<=16384)
// - Exact ascending k-tile accumulation order 0..n_kt-1 (100% bit-exact with legacy 2n loops)
template <int K_BITS, int CNT, bool NT, bool FROM_LDS, bool BIAS_FREE, bool HAS_PRE = false, int DEPTH = 4>
static __device__ __forceinline__ void nc_exl3_splitk_tile_loop_2n_tuned(
    const uint32_t* __restrict__ trellis_u32,
    const uint32_t* __restrict__ in_rot_u32,
    const int32_t* pair_ids,
    int cnt,
    int K_DIM,
    int n_tiles,
    int nt0,
    int k_start,
    int k_end,
    int lane,
    float* acc0_0, float* acc1_0,
    float* acc0_1, float* acc1_1,
    int x_row_u32 = 0,
    uint32_t pre0 = 0u, uint32_t pre1 = 0u, uint32_t pre2 = 0u, uint32_t pre3 = 0u)
{
    static_assert(K_BITS == 2 || K_BITS == 15, "tuned 2n loop supports 2b and 1.5b");
    static_assert(DEPTH == 2 || DEPTH == 4, "tuned 2n loop supports DEPTH 2 or 4");
    constexpr int TILE_U32 = hf::exl3_tile_u32(K_BITS);
    const int n_kt = k_end - k_start;
    if (n_kt <= 0) return;

    const size_t kt_stride = static_cast<size_t>(n_tiles) * static_cast<size_t>(TILE_U32);
    const uint32_t* wp = trellis_u32 +
        (static_cast<size_t>(k_start) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt0)) *
        static_cast<size_t>(TILE_U32);
    const size_t row_u32 = FROM_LDS ? static_cast<size_t>(x_row_u32) : static_cast<size_t>(K_DIM >> 1);
    const uint32_t* x_base = in_rot_u32 + (FROM_LDS ? 0 : (k_start << 3)) + (lane & 3);
    int x_off = 0;

    constexpr bool STREAM_X = (CNT > 4) || (!FROM_LDS && DEPTH == 2);
    uint32_t p_off32[STREAM_X ? 1 : CNT];
    if constexpr (!STREAM_X) {
#pragma unroll
        for (int m = 0; m < CNT; ++m) {
            if constexpr (FROM_LDS) {
                const int rm = (m < cnt) ? m : 0;
                p_off32[m] = static_cast<uint32_t>(rm) * static_cast<uint32_t>(row_u32);
            } else {
                const int pm = (m < cnt) ? pair_ids[m] : pair_ids[0];
                p_off32[m] = static_cast<uint32_t>(pm) * static_cast<uint32_t>(row_u32);
            }
        }
    }

    float r0_0[CNT], r1_0[CNT], r0_1[CNT], r1_1[CNT];
#pragma unroll
    for (int m = 0; m < CNT; ++m) {
        r0_0[m] = acc0_0[m]; r1_0[m] = acc1_0[m];
        r0_1[m] = acc0_1[m]; r1_1[m] = acc1_1[m];
    }

    uint32_t meta_lo, meta_hi, sh;
    if constexpr (K_BITS == 2) {
        meta_lo = static_cast<uint32_t>(lane >> 1);
        meta_hi = (meta_lo + 15u) & 15u;
        sh      = (lane & 1) ? 0u : 16u;
    } else {
        const uint32_t p15 = nc_pack_bf15_meta(lane);
        meta_lo = p15 & 31u;
        meta_hi = (p15 >> 5) & 31u;
        sh      = (p15 >> 10) & 31u;
    }

    auto dot_1t = [&](float (&a0_arr)[CNT], float (&a1_arr)[CNT],
                      uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int off) {
#pragma unroll
        for (int m = 0; m < CNT; ++m) {
            const uint32_t* xp;
            if constexpr (STREAM_X) {
                if constexpr (FROM_LDS) {
                    const int rm = (m < cnt) ? m : 0;
                    xp = x_base + static_cast<size_t>(rm) * row_u32 + off;
                } else {
                    const int pm = (m < cnt) ? pair_ids[m] : pair_ids[0];
                    xp = x_base + static_cast<size_t>(pm) * row_u32 + off;
                }
            } else {
                xp = x_base + p_off32[m] + off;
            }
            const uint32_t b0 = FROM_LDS ? xp[0] : __ldg(xp);
            const uint32_t b1 = FROM_LDS ? xp[4] : __ldg(xp + 4);
            a0_arr[m] = nc_exl3_dot2_f16_acc(a0, b0, nc_exl3_dot2_f16_acc(a2, b1, a0_arr[m]));
            a1_arr[m] = nc_exl3_dot2_f16_acc(a1, b0, nc_exl3_dot2_f16_acc(a3, b1, a1_arr[m]));
        }
    };

    auto consume_and_refill = [&](uint32_t& slot_reg, bool do_refill) {
        // Burst all 4 ds_bpermute reads first so slot_reg dies immediately and refill
        // overlaps ALL of decode + dot_1t (keeping 4 loads in flight during MACs!).
        constexpr uint32_t BASE1 = (K_BITS == 2) ? 16u : 12u;
        const uint32_t u0_lo = __shfl_sync(0xFFFFFFFFu, slot_reg, meta_lo);
        const uint32_t u0_hi = __shfl_sync(0xFFFFFFFFu, slot_reg, meta_hi);
        const uint32_t u1_lo = __shfl_sync(0xFFFFFFFFu, slot_reg, BASE1 + meta_lo);
        const uint32_t u1_hi = __shfl_sync(0xFFFFFFFFu, slot_reg, BASE1 + meta_hi);
        if (do_refill) {
            slot_reg = nc_exl3_ld_pair_2n<K_BITS, NT>(wp, lane);
            wp += kt_stride;
        }
        uint32_t a0, a1, a2, a3;
        if constexpr (K_BITS == 2) {
            nc_dq8_2bit_from_words<BIAS_FREE>(u0_lo, u0_hi, sh, a0, a1, a2, a3);
            dot_1t(r0_0, r1_0, a0, a1, a2, a3, x_off);
            nc_dq8_2bit_from_words<BIAS_FREE>(u1_lo, u1_hi, sh, a0, a1, a2, a3);
            dot_1t(r0_1, r1_1, a0, a1, a2, a3, x_off);
        } else {
            nc_dq8_15bit_from_2u32<BIAS_FREE>(u0_lo, u0_hi, sh, a0, a1, a2, a3);
            dot_1t(r0_0, r1_0, a0, a1, a2, a3, x_off);
            nc_dq8_15bit_from_2u32<BIAS_FREE>(u1_lo, u1_hi, sh, a0, a1, a2, a3);
            dot_1t(r0_1, r1_1, a0, a1, a2, a3, x_off);
        }
        x_off += 8;
        NC_EXL3_SCHED_BARRIER();
    };

    if constexpr (DEPTH == 2) {
        (void)pre2; (void)pre3;
        uint32_t reg0, reg1;
        if constexpr (HAS_PRE) {
            reg0 = pre0; reg1 = pre1;
            wp += 2 * kt_stride;
        } else {
            reg0 = nc_exl3_ld_pair_2n<K_BITS, NT>(wp, lane); wp += kt_stride;
            reg1 = (n_kt > 1) ? nc_exl3_ld_pair_2n<K_BITS, NT>(wp, lane) : 0u; wp += kt_stride;
        }
        NC_EXL3_SCHED_BARRIER();

        int kt = 0;
        if (n_kt >= 2) {
#pragma unroll 1
            for (; kt + 4 <= n_kt; kt += 2) {
                consume_and_refill(reg0, true);
                consume_and_refill(reg1, true);
            }
        }
        const int rem = n_kt - kt;
#pragma unroll 1
        for (int t = 0; t < rem; ++t) {
            const uint32_t nxt = (t + 2 < rem) ? nc_exl3_ld_pair_2n<K_BITS, NT>(wp, lane) : 0u;
            if (t + 2 < rem) wp += kt_stride;
            consume_and_refill(reg0, false);
            reg0 = reg1;
            reg1 = nxt;
        }
    } else {
        uint32_t reg0, reg1, reg2, reg3;
        if constexpr (HAS_PRE) {
            reg0 = pre0; reg1 = pre1; reg2 = pre2; reg3 = pre3;
            wp += 4 * kt_stride;
        } else {
            reg0 = nc_exl3_ld_pair_2n<K_BITS, NT>(wp, lane); wp += kt_stride;
            reg1 = (n_kt > 1) ? nc_exl3_ld_pair_2n<K_BITS, NT>(wp, lane) : 0u; wp += kt_stride;
            reg2 = (n_kt > 2) ? nc_exl3_ld_pair_2n<K_BITS, NT>(wp, lane) : 0u; wp += kt_stride;
            reg3 = (n_kt > 3) ? nc_exl3_ld_pair_2n<K_BITS, NT>(wp, lane) : 0u; wp += kt_stride;
        }
        NC_EXL3_SCHED_BARRIER();

        int kt = 0;
        if (n_kt >= 4) {
#pragma unroll 1
            for (; kt + 8 <= n_kt; kt += 4) {
                consume_and_refill(reg0, true);
                consume_and_refill(reg1, true);
                consume_and_refill(reg2, true);
                consume_and_refill(reg3, true);
            }
        }
        // Single non-unrolled drain loop handles ALL remaining 1..7 tiles (zero tail VGPR blowup!).
        const int rem = n_kt - kt;
#pragma unroll 1
        for (int t = 0; t < rem; ++t) {
            const uint32_t nxt = (t + 4 < rem) ? nc_exl3_ld_pair_2n<K_BITS, NT>(wp, lane) : 0u;
            if (t + 4 < rem) wp += kt_stride;
            consume_and_refill(reg0, false);
            reg0 = reg1;
            reg1 = reg2;
            reg2 = reg3;
            reg3 = nxt;
        }
    }

#pragma unroll
    for (int m = 0; m < CNT; ++m) {
        acc0_0[m] = r0_0[m]; acc1_0[m] = r1_0[m];
        acc0_1[m] = r0_1[m]; acc1_1[m] = r1_1[m];
    }
}

// Raw buffer resource load helpers for gfx11/gfx12 (shared by decode 2n V2 loops & prefill WMMA):
// keeps trellis base in an SGPR 4-dword buffer descriptor via readfirstlane,
// uses 32-bit unsigned byte voffset + SGPR soffset (0 v_add_co / 0 64-bit VGPR address pairs),
// preserves s_clause, and keeps NT cache policy (SLC|DLC = 6 matching global_load slc dlc).
// 0x31004000u matches AMD CK CK_BUFFER_RESOURCE_3RD_DWORD for gfx11 & gfx12.
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_make_buffer_rsrc) && \
    __has_builtin(__builtin_amdgcn_raw_buffer_load_b32) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__) || \
     defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
#define NC_EXL3_HAS_RAW_BUF_LOAD 1
#else
#define NC_EXL3_HAS_RAW_BUF_LOAD 0
#endif

#if NC_EXL3_HAS_RAW_BUF_LOAD
using nc_exl3_buf_rsrc_t = __amdgpu_buffer_rsrc_t;

static __device__ __forceinline__ nc_exl3_buf_rsrc_t nc_exl3_make_buf_rsrc(const uint32_t* p) {
    const uint64_t a = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a >> 32));
    using GlobalMutU32 = uint32_t __attribute__((address_space(1)))*;
    const GlobalMutU32 g = reinterpret_cast<GlobalMutU32>(
        static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
    return __builtin_amdgcn_make_buffer_rsrc(g, 0, 0xFFFFFFFFu, 0x31004000u);
}

template <bool NT>
static __device__ __forceinline__ uint32_t nc_exl3_buf_load_u32_rsrc(
    nc_exl3_buf_rsrc_t rsrc, uint32_t dword_off, uint32_t soff_bytes = 0u)
{
    return __builtin_amdgcn_raw_buffer_load_b32(rsrc, dword_off << 2, soff_bytes, NT ? 6 : 0);
}

template <int K_BITS, bool NT>
static __device__ __forceinline__ uint32_t nc_exl3_ld_pair_2n_rsrc(
    nc_exl3_buf_rsrc_t rsrc, uint32_t soff_bytes, uint32_t lane_dw)
{
    static_assert(K_BITS == 2 || K_BITS == 15, "nc_exl3_ld_pair_2n_rsrc supports 2b and 1.5b");
    return nc_exl3_buf_load_u32_rsrc<NT>(rsrc, lane_dw, soff_bytes);
}
#endif

// Wave-75 Track 1: raw_buffer_load_b32-backed 2n pair fetch & V2 tuned loops (W1 & W2).
template <int K_BITS, bool NT>
static __device__ __forceinline__ void nc_exl3_prefetch4_pair_2n_v2(
    const uint32_t* __restrict__ wp0,
    size_t kt_stride,
    int n_kt,
    int lane,
    uint32_t& pre0, uint32_t& pre1, uint32_t& pre2, uint32_t& pre3)
{
#if NC_EXL3_HAS_RAW_BUF_LOAD
    const nc_exl3_buf_rsrc_t rsrc = nc_exl3_make_buf_rsrc(wp0);
    const uint32_t lane_dw = (K_BITS == 2) ? static_cast<uint32_t>(lane)
                                           : static_cast<uint32_t>(lane < 24 ? lane : 23);
    const uint32_t stride_b = static_cast<uint32_t>(kt_stride << 2);
    pre0 = (n_kt > 0) ? nc_exl3_ld_pair_2n_rsrc<K_BITS, NT>(rsrc, 0u, lane_dw) : 0u;
    pre1 = (n_kt > 1) ? nc_exl3_ld_pair_2n_rsrc<K_BITS, NT>(rsrc, stride_b, lane_dw) : 0u;
    pre2 = (n_kt > 2) ? nc_exl3_ld_pair_2n_rsrc<K_BITS, NT>(rsrc, stride_b * 2u, lane_dw) : 0u;
    pre3 = (n_kt > 3) ? nc_exl3_ld_pair_2n_rsrc<K_BITS, NT>(rsrc, stride_b * 3u, lane_dw) : 0u;
#else
    nc_exl3_prefetch4_pair_2n<K_BITS, NT>(wp0, kt_stride, n_kt, lane, pre0, pre1, pre2, pre3);
#endif
}

// SWZ_B64=true expects s_x laid out as adjacent uint2 pairs (w[l4], w[l4+4]) at kt*4 + l4
// via swz(k) = ((k & 3) << 1) | (k >> 2), enabling single conflict-free ds_load_b64 per token.
// PAIR_REFILL=true batches two refills back-to-back (s_clause 0x1) after consuming two slots.
template <int K_BITS, int CNT, bool NT, bool FROM_LDS, bool BIAS_FREE, bool HAS_PRE = false,
          int DEPTH = 4, bool SWZ_B64 = false, bool REUSE_B = false, bool PAIR_REFILL = false>
static __device__ __forceinline__ void nc_exl3_splitk_tile_loop_2n_v2(
    const uint32_t* __restrict__ trellis_u32,
    const uint32_t* __restrict__ in_rot_u32,
    const int32_t* pair_ids,
    int cnt,
    int K_DIM,
    int n_tiles,
    int nt0,
    int k_start,
    int k_end,
    int lane,
    float* acc0_0, float* acc1_0,
    float* acc0_1, float* acc1_1,
    int x_row_u32 = 0,
    uint32_t pre0 = 0u, uint32_t pre1 = 0u, uint32_t pre2 = 0u, uint32_t pre3 = 0u)
{
    static_assert(K_BITS == 2 || K_BITS == 15, "v2 2n loop supports 2b and 1.5b");
    static_assert(DEPTH == 2 || DEPTH == 4, "v2 2n loop supports DEPTH 2 or 4");
    static_assert(!SWZ_B64 || FROM_LDS, "SWZ_B64 requires FROM_LDS");
    static_assert(!PAIR_REFILL || DEPTH == 4, "PAIR_REFILL requires DEPTH == 4");
    constexpr int TILE_U32 = hf::exl3_tile_u32(K_BITS);
    const int n_kt = k_end - k_start;
    if (n_kt <= 0) return;

    const size_t kt_stride = static_cast<size_t>(n_tiles) * static_cast<size_t>(TILE_U32);
    const uint32_t* wp = trellis_u32 +
        (static_cast<size_t>(k_start) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt0)) *
        static_cast<size_t>(TILE_U32);
#if NC_EXL3_HAS_RAW_BUF_LOAD
    const nc_exl3_buf_rsrc_t wp_rsrc = nc_exl3_make_buf_rsrc(wp);
    const uint32_t lane_dw = (K_BITS == 2) ? static_cast<uint32_t>(lane)
                                           : static_cast<uint32_t>(lane < 24 ? lane : 23);
    const uint32_t kt_stride_bytes = static_cast<uint32_t>(kt_stride << 2);
    uint32_t soff_bytes = 0u;
#endif
    auto ld_next = [&]() -> uint32_t {
#if NC_EXL3_HAS_RAW_BUF_LOAD
        const uint32_t v = nc_exl3_ld_pair_2n_rsrc<K_BITS, NT>(wp_rsrc, soff_bytes, lane_dw);
        soff_bytes += kt_stride_bytes;
        return v;
#else
        const uint32_t v = nc_exl3_ld_pair_2n<K_BITS, NT>(wp, lane);
        wp += kt_stride;
        return v;
#endif
    };
    auto adv_wp = [&](uint32_t steps) {
#if NC_EXL3_HAS_RAW_BUF_LOAD
        soff_bytes += kt_stride_bytes * steps;
#else
        wp += static_cast<size_t>(steps) * kt_stride;
#endif
    };

    const size_t row_u32 = FROM_LDS ? static_cast<size_t>(x_row_u32) : static_cast<size_t>(K_DIM >> 1);
    const uint32_t* x_base = in_rot_u32 + (FROM_LDS ? 0 : (k_start << 3)) + (SWZ_B64 ? ((lane & 3) << 1) : (lane & 3));
    int x_off = 0;

    constexpr bool STREAM_X = (CNT > 4) || (!FROM_LDS && DEPTH == 2);
    uint32_t p_off32[STREAM_X ? 1 : CNT];
    if constexpr (!STREAM_X) {
#pragma unroll
        for (int m = 0; m < CNT; ++m) {
            if constexpr (FROM_LDS) {
                const int rm = (m < cnt) ? m : 0;
                p_off32[m] = static_cast<uint32_t>(rm) * static_cast<uint32_t>(row_u32);
            } else {
                const int pm = (m < cnt) ? pair_ids[m] : pair_ids[0];
                p_off32[m] = static_cast<uint32_t>(pm) * static_cast<uint32_t>(row_u32);
            }
        }
    }

    float r0_0[CNT], r1_0[CNT], r0_1[CNT], r1_1[CNT];
#pragma unroll
    for (int m = 0; m < CNT; ++m) {
        r0_0[m] = acc0_0[m]; r1_0[m] = acc1_0[m];
        r0_1[m] = acc0_1[m]; r1_1[m] = acc1_1[m];
    }

    uint32_t meta_lo, meta_hi, sh;
    if constexpr (K_BITS == 2) {
        meta_lo = static_cast<uint32_t>(lane >> 1);
        meta_hi = (meta_lo + 15u) & 15u;
        sh      = (lane & 1) ? 0u : 16u;
    } else {
        const uint32_t p15 = nc_pack_bf15_meta(lane);
        meta_lo = p15 & 31u;
        meta_hi = (p15 >> 5) & 31u;
        sh      = (p15 >> 10) & 31u;
    }

    auto load_b = [&](int m, int off, uint32_t& b0, uint32_t& b1) {
        const uint32_t* xp;
        if constexpr (STREAM_X) {
            if constexpr (FROM_LDS) {
                const int rm = (m < cnt) ? m : 0;
                xp = x_base + static_cast<size_t>(rm) * row_u32 + off;
            } else {
                const int pm = (m < cnt) ? pair_ids[m] : pair_ids[0];
                xp = x_base + static_cast<size_t>(pm) * row_u32 + off;
            }
        } else {
            xp = x_base + p_off32[m] + off;
        }
        if constexpr (SWZ_B64) {
            const uint2 pair = *reinterpret_cast<const uint2*>(xp);
            b0 = pair.x;
            b1 = pair.y;
        } else {
            b0 = FROM_LDS ? xp[0] : __ldg(xp);
            b1 = FROM_LDS ? xp[4] : __ldg(xp + 4);
        }
    };

    auto dot_1t = [&](float (&a0_arr)[CNT], float (&a1_arr)[CNT],
                      uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int off) {
#pragma unroll
        for (int m = 0; m < CNT; ++m) {
            uint32_t b0, b1;
            load_b(m, off, b0, b1);
            a0_arr[m] = nc_exl3_dot2_f16_acc(a0, b0, nc_exl3_dot2_f16_acc(a2, b1, a0_arr[m]));
            a1_arr[m] = nc_exl3_dot2_f16_acc(a1, b0, nc_exl3_dot2_f16_acc(a3, b1, a1_arr[m]));
        }
    };

    auto consume_body = [&](uint32_t u0_lo, uint32_t u0_hi, uint32_t u1_lo, uint32_t u1_hi) {
        if constexpr (REUSE_B && CNT <= 2) {
            uint32_t b0[CNT], b1[CNT];
#pragma unroll
            for (int m = 0; m < CNT; ++m) load_b(m, x_off, b0[m], b1[m]);
            uint32_t a0, a1, a2, a3;
            if constexpr (K_BITS == 2) nc_dq8_2bit_from_words<BIAS_FREE>(u0_lo, u0_hi, sh, a0, a1, a2, a3);
            else                       nc_dq8_15bit_from_2u32<BIAS_FREE>(u0_lo, u0_hi, sh, a0, a1, a2, a3);
#pragma unroll
            for (int m = 0; m < CNT; ++m) {
                r0_0[m] = nc_exl3_dot2_f16_acc(a0, b0[m], nc_exl3_dot2_f16_acc(a2, b1[m], r0_0[m]));
                r1_0[m] = nc_exl3_dot2_f16_acc(a1, b0[m], nc_exl3_dot2_f16_acc(a3, b1[m], r1_0[m]));
            }
            if constexpr (K_BITS == 2) nc_dq8_2bit_from_words<BIAS_FREE>(u1_lo, u1_hi, sh, a0, a1, a2, a3);
            else                       nc_dq8_15bit_from_2u32<BIAS_FREE>(u1_lo, u1_hi, sh, a0, a1, a2, a3);
#pragma unroll
            for (int m = 0; m < CNT; ++m) {
                r0_1[m] = nc_exl3_dot2_f16_acc(a0, b0[m], nc_exl3_dot2_f16_acc(a2, b1[m], r0_1[m]));
                r1_1[m] = nc_exl3_dot2_f16_acc(a1, b0[m], nc_exl3_dot2_f16_acc(a3, b1[m], r1_1[m]));
            }
        } else if constexpr (REUSE_B && CNT <= 4) {
            uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
            if constexpr (K_BITS == 2) {
                nc_dq8_2bit_from_words<BIAS_FREE>(u0_lo, u0_hi, sh, a0, a1, a2, a3);
                nc_dq8_2bit_from_words<BIAS_FREE>(u1_lo, u1_hi, sh, c0, c1, c2, c3);
            } else {
                nc_dq8_15bit_from_2u32<BIAS_FREE>(u0_lo, u0_hi, sh, a0, a1, a2, a3);
                nc_dq8_15bit_from_2u32<BIAS_FREE>(u1_lo, u1_hi, sh, c0, c1, c2, c3);
            }
#pragma unroll
            for (int m = 0; m < CNT; ++m) {
                uint32_t b0, b1;
                load_b(m, x_off, b0, b1);
                r0_0[m] = nc_exl3_dot2_f16_acc(a0, b0, nc_exl3_dot2_f16_acc(a2, b1, r0_0[m]));
                r1_0[m] = nc_exl3_dot2_f16_acc(a1, b0, nc_exl3_dot2_f16_acc(a3, b1, r1_0[m]));
                r0_1[m] = nc_exl3_dot2_f16_acc(c0, b0, nc_exl3_dot2_f16_acc(c2, b1, r0_1[m]));
                r1_1[m] = nc_exl3_dot2_f16_acc(c1, b0, nc_exl3_dot2_f16_acc(c3, b1, r1_1[m]));
            }
        } else {
            uint32_t a0, a1, a2, a3;
            if constexpr (K_BITS == 2) {
                nc_dq8_2bit_from_words<BIAS_FREE>(u0_lo, u0_hi, sh, a0, a1, a2, a3);
                dot_1t(r0_0, r1_0, a0, a1, a2, a3, x_off);
                nc_dq8_2bit_from_words<BIAS_FREE>(u1_lo, u1_hi, sh, a0, a1, a2, a3);
                dot_1t(r0_1, r1_1, a0, a1, a2, a3, x_off);
            } else {
                nc_dq8_15bit_from_2u32<BIAS_FREE>(u0_lo, u0_hi, sh, a0, a1, a2, a3);
                dot_1t(r0_0, r1_0, a0, a1, a2, a3, x_off);
                nc_dq8_15bit_from_2u32<BIAS_FREE>(u1_lo, u1_hi, sh, a0, a1, a2, a3);
                dot_1t(r0_1, r1_1, a0, a1, a2, a3, x_off);
            }
        }
        x_off += 8;
        NC_EXL3_SCHED_BARRIER();
    };

    auto consume_and_refill = [&](uint32_t& slot_reg, bool do_refill) {
        constexpr uint32_t BASE1 = (K_BITS == 2) ? 16u : 12u;
        const uint32_t u0_lo = __shfl_sync(0xFFFFFFFFu, slot_reg, meta_lo);
        const uint32_t u0_hi = __shfl_sync(0xFFFFFFFFu, slot_reg, meta_hi);
        const uint32_t u1_lo = __shfl_sync(0xFFFFFFFFu, slot_reg, BASE1 + meta_lo);
        const uint32_t u1_hi = __shfl_sync(0xFFFFFFFFu, slot_reg, BASE1 + meta_hi);
        if (do_refill) slot_reg = ld_next();
        consume_body(u0_lo, u0_hi, u1_lo, u1_hi);
    };

    if constexpr (DEPTH == 2) {
        (void)pre2; (void)pre3;
        uint32_t reg0, reg1;
        if constexpr (HAS_PRE) {
            reg0 = pre0; reg1 = pre1;
            adv_wp(2u);
        } else {
            reg0 = ld_next();
            reg1 = (n_kt > 1) ? ld_next() : 0u;
        }
        NC_EXL3_SCHED_BARRIER();

        int kt = 0;
        if (n_kt >= 2) {
#pragma unroll 1
            for (; kt + 4 <= n_kt; kt += 2) {
                consume_and_refill(reg0, true);
                consume_and_refill(reg1, true);
            }
        }
        const int rem = n_kt - kt;
#pragma unroll 1
        for (int t = 0; t < rem; ++t) {
            const uint32_t nxt = (t + 2 < rem) ? ld_next() : 0u;
            consume_and_refill(reg0, false);
            reg0 = reg1;
            reg1 = nxt;
        }
    } else {
        uint32_t reg0, reg1, reg2, reg3;
        if constexpr (HAS_PRE) {
            reg0 = pre0; reg1 = pre1; reg2 = pre2; reg3 = pre3;
            adv_wp(4u);
        } else {
            reg0 = ld_next();
            reg1 = (n_kt > 1) ? ld_next() : 0u;
            reg2 = (n_kt > 2) ? ld_next() : 0u;
            reg3 = (n_kt > 3) ? ld_next() : 0u;
        }
        NC_EXL3_SCHED_BARRIER();

        int kt = 0;
        if (n_kt >= 4) {
#pragma unroll 1
            for (; kt + 8 <= n_kt; kt += 4) {
                if constexpr (PAIR_REFILL) {
                    // Consume two slots then issue 2 adjacent raw_buffer_load_b32s -> s_clause 0x1!
                    consume_and_refill(reg0, false);
                    consume_and_refill(reg1, false);
                    reg0 = ld_next();
                    reg1 = ld_next();
                    NC_EXL3_SCHED_BARRIER();
                    consume_and_refill(reg2, false);
                    consume_and_refill(reg3, false);
                    reg2 = ld_next();
                    reg3 = ld_next();
                    NC_EXL3_SCHED_BARRIER();
                } else {
                    consume_and_refill(reg0, true);
                    consume_and_refill(reg1, true);
                    consume_and_refill(reg2, true);
                    consume_and_refill(reg3, true);
                }
            }
        }
        const int rem = n_kt - kt;
#pragma unroll 1
        for (int t = 0; t < rem; ++t) {
            const uint32_t nxt = (t + 4 < rem) ? ld_next() : 0u;
            consume_and_refill(reg0, false);
            reg0 = reg1;
            reg1 = reg2;
            reg2 = reg3;
            reg3 = nxt;
        }
    }

#pragma unroll
    for (int m = 0; m < CNT; ++m) {
        acc0_0[m] = r0_0[m]; acc1_0[m] = r1_0[m];
        acc0_1[m] = r0_1[m]; acc1_1[m] = r1_1[m];
    }
}

// Wave-85 T4: Pipelined raw_buffer_load_b32 4-deep clamped-soffset ring 2n tile loop for W1.
// Fixes all 4 regressions of W1_2N_V2 while eliminating V2=F's 64-bit global_load & loop VALUs:
//   1. Clamped-soffset 4-deep ring (for kt+4 < n_kt; kt += 4): 0 redundant loads when (n_kt&3)==0,
//      single #pragma unroll 1 drain loop for 1..4 remaining tiles, 0 vmcnt(0) in steady loop.
//   2. SGPR 4-dword buffer descriptor + SGPR soffset (0 v_add_co, 0 s_lshl_b64, 0 64-bit ptr pair).
//   3. Immediate single-slot refill right after 4x ds_bpermute (fixes V2's PAIR_REFILL stall!).
//   4. Pre-shifted bperm byte addresses (bp_lo0/hi0/lo1/hi1) via __builtin_amdgcn_ds_bpermute
//      (eliminates 3x loop-invariant v_lshlrev_b32 per k-tile = -12 dead VALUs per 4-tile iter!).
//   5. Linear s_x reads (SWZ_B64=false): avoids V2 Step A shfl_xor & lgkmcnt(0) doubling (4->8).
// Exact ascending k-tile accumulation 0..n_kt-1 (0-ULP bit-exact with legacy/tuned 2n).
template <int K_BITS, int CNT, bool NT, bool BIAS_FREE, bool HAS_PRE = true>
static __device__ __forceinline__ void w85_exl3_splitk_tile_loop_2n_pipe(
    const uint32_t* __restrict__ trellis_u32,
    const uint32_t* __restrict__ s_x_u32,
    int cnt,
    int n_tiles,
    int nt0,
    int n_kt,
    int lane,
    float* acc0_0, float* acc1_0,
    float* acc0_1, float* acc1_1,
    int x_row_u32,
    uint32_t pre0, uint32_t pre1, uint32_t pre2, uint32_t pre3)
{
    static_assert(K_BITS == 2 || K_BITS == 15, "w85 2n pipe loop supports 2b and 1.5b");
    if (n_kt <= 0) return;

    constexpr int TILE_U32 = hf::exl3_tile_u32(K_BITS);
    const size_t kt_stride = static_cast<size_t>(n_tiles) * static_cast<size_t>(TILE_U32);
    const uint32_t* wp = trellis_u32 + static_cast<size_t>(nt0) * static_cast<size_t>(TILE_U32);
#if NC_EXL3_HAS_RAW_BUF_LOAD
    const nc_exl3_buf_rsrc_t wp_rsrc = nc_exl3_make_buf_rsrc(wp);
    const uint32_t lane_dw = (K_BITS == 2) ? static_cast<uint32_t>(lane)
                                           : static_cast<uint32_t>(lane < 24 ? lane : 23);
    const uint32_t step_b = static_cast<uint32_t>(kt_stride << 2);
    const uint32_t last_soff_b = static_cast<uint32_t>(n_kt - 1) * step_b;
    uint32_t soff_b = step_b * 4u;
    auto next_soff = [&]() __attribute__((always_inline)) -> uint32_t {
        const uint32_t cur = (soff_b < last_soff_b) ? soff_b : last_soff_b;
        soff_b = (soff_b < last_soff_b) ? (soff_b + step_b) : last_soff_b;
        return cur;
    };
#else
    const uint32_t* wp_seq = wp + (HAS_PRE ? (4 * kt_stride) : 0);
    int kt_ld_seq = HAS_PRE ? 4 : 0;
#endif

    const uint32_t row_u32 = static_cast<uint32_t>(x_row_u32);
    const uint32_t* x_base = s_x_u32 + (lane & 3);
    uint32_t p_off32[CNT];
#pragma unroll
    for (int m = 0; m < CNT; ++m) {
        p_off32[m] = static_cast<uint32_t>((m < cnt) ? m : 0) * row_u32;
    }

    float r0_0[CNT], r1_0[CNT], r0_1[CNT], r1_1[CNT];
#pragma unroll
    for (int m = 0; m < CNT; ++m) {
        r0_0[m] = acc0_0[m]; r1_0[m] = acc1_0[m];
        r0_1[m] = acc0_1[m]; r1_1[m] = acc1_1[m];
    }

    uint32_t meta_lo, meta_hi, sh;
    if constexpr (K_BITS == 2) {
        meta_lo = static_cast<uint32_t>(lane >> 1);
        meta_hi = (meta_lo + 15u) & 15u;
        sh      = (lane & 1) ? 0u : 16u;
    } else {
        const uint32_t p15 = nc_pack_bf15_meta(lane);
        meta_lo = p15 & 31u;
        meta_hi = (p15 >> 5) & 31u;
        sh      = (p15 >> 10) & 31u;
    }
    constexpr uint32_t BASE1 = (K_BITS == 2) ? 16u : 12u;
    const uint32_t bp_lo0 = meta_lo << 2;
    const uint32_t bp_hi0 = meta_hi << 2;
    const uint32_t bp_lo1 = (BASE1 + meta_lo) << 2;
    const uint32_t bp_hi1 = (BASE1 + meta_hi) << 2;
    int x_off = 0;

    auto dot_1t = [&](float (&a0_arr)[CNT], float (&a1_arr)[CNT],
                      uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int off) __attribute__((always_inline)) {
#pragma unroll
        for (int m = 0; m < CNT; ++m) {
            const uint32_t* xp = x_base + p_off32[m] + off;
            const uint32_t b0 = xp[0];
            const uint32_t b1 = xp[4];
            a0_arr[m] = nc_exl3_dot2_f16_acc(a0, b0, nc_exl3_dot2_f16_acc(a2, b1, a0_arr[m]));
            a1_arr[m] = nc_exl3_dot2_f16_acc(a1, b0, nc_exl3_dot2_f16_acc(a3, b1, a1_arr[m]));
        }
    };

    auto consume_and_refill = [&](uint32_t& slot_reg, bool do_refill) __attribute__((always_inline)) {
        const uint32_t old = slot_reg;
#if defined(__HIP_DEVICE_COMPILE__)
        const uint32_t u0_lo = __builtin_amdgcn_ds_bpermute(static_cast<int>(bp_lo0), static_cast<int>(old));
        const uint32_t u0_hi = __builtin_amdgcn_ds_bpermute(static_cast<int>(bp_hi0), static_cast<int>(old));
        const uint32_t u1_lo = __builtin_amdgcn_ds_bpermute(static_cast<int>(bp_lo1), static_cast<int>(old));
        const uint32_t u1_hi = __builtin_amdgcn_ds_bpermute(static_cast<int>(bp_hi1), static_cast<int>(old));
#else
        const uint32_t u0_lo = __shfl_sync(0xFFFFFFFFu, old, bp_lo0 >> 2);
        const uint32_t u0_hi = __shfl_sync(0xFFFFFFFFu, old, bp_hi0 >> 2);
        const uint32_t u1_lo = __shfl_sync(0xFFFFFFFFu, old, bp_lo1 >> 2);
        const uint32_t u1_hi = __shfl_sync(0xFFFFFFFFu, old, bp_hi1 >> 2);
#endif
        if (do_refill) {
#if NC_EXL3_HAS_RAW_BUF_LOAD
            slot_reg = nc_exl3_ld_pair_2n_rsrc<K_BITS, NT>(wp_rsrc, next_soff(), lane_dw);
#else
            if (kt_ld_seq < n_kt) {
                slot_reg = nc_exl3_ld_pair_2n<K_BITS, NT>(wp_seq, lane);
                wp_seq += kt_stride;
                ++kt_ld_seq;
            }
#endif
        }
        uint32_t a0, a1, a2, a3;
        if constexpr (K_BITS == 2) {
            nc_dq8_2bit_from_words<BIAS_FREE>(u0_lo, u0_hi, sh, a0, a1, a2, a3);
            dot_1t(r0_0, r1_0, a0, a1, a2, a3, x_off);
            nc_dq8_2bit_from_words<BIAS_FREE>(u1_lo, u1_hi, sh, a0, a1, a2, a3);
            dot_1t(r0_1, r1_1, a0, a1, a2, a3, x_off);
        } else {
            nc_dq8_15bit_from_2u32<BIAS_FREE>(u0_lo, u0_hi, sh, a0, a1, a2, a3);
            dot_1t(r0_0, r1_0, a0, a1, a2, a3, x_off);
            nc_dq8_15bit_from_2u32<BIAS_FREE>(u1_lo, u1_hi, sh, a0, a1, a2, a3);
            dot_1t(r0_1, r1_1, a0, a1, a2, a3, x_off);
        }
        x_off += 8;
        NC_EXL3_SCHED_BARRIER();
    };

    uint32_t reg0, reg1, reg2, reg3;
    int kt = 0;
    if constexpr (HAS_PRE) {
        reg0 = pre0; reg1 = pre1; reg2 = pre2; reg3 = pre3;
        NC_EXL3_SCHED_BARRIER();
        if (n_kt > 4) {
#pragma unroll 1
            for (; kt + 4 < n_kt; kt += 4) {
                consume_and_refill(reg0, true);
                consume_and_refill(reg1, true);
                consume_and_refill(reg2, true);
                consume_and_refill(reg3, true);
            }
        }
    } else {
        if (n_kt > 4) {
#if NC_EXL3_HAS_RAW_BUF_LOAD
            reg0 = nc_exl3_ld_pair_2n_rsrc<K_BITS, NT>(wp_rsrc, 0u, lane_dw);
            reg1 = nc_exl3_ld_pair_2n_rsrc<K_BITS, NT>(wp_rsrc, step_b, lane_dw);
            reg2 = nc_exl3_ld_pair_2n_rsrc<K_BITS, NT>(wp_rsrc, step_b * 2u, lane_dw);
            reg3 = nc_exl3_ld_pair_2n_rsrc<K_BITS, NT>(wp_rsrc, step_b * 3u, lane_dw);
#else
            reg0 = nc_exl3_ld_pair_2n<K_BITS, NT>(wp_seq, lane); wp_seq += kt_stride; ++kt_ld_seq;
            reg1 = nc_exl3_ld_pair_2n<K_BITS, NT>(wp_seq, lane); wp_seq += kt_stride; ++kt_ld_seq;
            reg2 = nc_exl3_ld_pair_2n<K_BITS, NT>(wp_seq, lane); wp_seq += kt_stride; ++kt_ld_seq;
            reg3 = nc_exl3_ld_pair_2n<K_BITS, NT>(wp_seq, lane); wp_seq += kt_stride; ++kt_ld_seq;
#endif
            NC_EXL3_SCHED_BARRIER();
#pragma unroll 1
            for (; kt + 4 < n_kt; kt += 4) {
                consume_and_refill(reg0, true);
                consume_and_refill(reg1, true);
                consume_and_refill(reg2, true);
                consume_and_refill(reg3, true);
            }
        } else {
#if NC_EXL3_HAS_RAW_BUF_LOAD
            reg0 = nc_exl3_ld_pair_2n_rsrc<K_BITS, NT>(wp_rsrc, 0u, lane_dw);
            reg1 = (n_kt > 1) ? nc_exl3_ld_pair_2n_rsrc<K_BITS, NT>(wp_rsrc, step_b, lane_dw) : 0u;
            reg2 = (n_kt > 2) ? nc_exl3_ld_pair_2n_rsrc<K_BITS, NT>(wp_rsrc, step_b * 2u, lane_dw) : 0u;
            reg3 = (n_kt > 3) ? nc_exl3_ld_pair_2n_rsrc<K_BITS, NT>(wp_rsrc, step_b * 3u, lane_dw) : 0u;
#else
            reg0 = nc_exl3_ld_pair_2n<K_BITS, NT>(wp_seq, lane); wp_seq += kt_stride; ++kt_ld_seq;
            reg1 = (n_kt > 1) ? nc_exl3_ld_pair_2n<K_BITS, NT>(wp_seq, lane) : 0u; wp_seq += kt_stride; ++kt_ld_seq;
            reg2 = (n_kt > 2) ? nc_exl3_ld_pair_2n<K_BITS, NT>(wp_seq, lane) : 0u; wp_seq += kt_stride; ++kt_ld_seq;
            reg3 = (n_kt > 3) ? nc_exl3_ld_pair_2n<K_BITS, NT>(wp_seq, lane) : 0u; wp_seq += kt_stride; ++kt_ld_seq;
#endif
            NC_EXL3_SCHED_BARRIER();
        }
    }
    const int rem = n_kt - kt;
#pragma unroll 1
    for (int t = 0; t < rem; ++t) {
        consume_and_refill(reg0, false);
        reg0 = reg1;
        reg1 = reg2;
        reg2 = reg3;
    }

#pragma unroll
    for (int m = 0; m < CNT; ++m) {
        acc0_0[m] = r0_0[m]; acc1_0[m] = r1_0[m];
        acc0_1[m] = r0_1[m]; acc1_1[m] = r1_1[m];
    }
}


#ifdef NC_POOL_PREFILL
// ============================================================================
// Portable CUDA (2x mma_m16n8k16) + HIP (RDNA3/4 wmma_f16_f32_16x16x16)
// TILE_M = 64 (Dynamic NM = 1..4 x 16-token WMMA!), 8 Warps x 1 N-Tile/Warp:
//   - Hot experts (up to 64 tokens) decoded ONCE instead of 4x (541 -> ~448 tiles!)
//   - 2-bit: ONE coalesced load per 2 k-tiles (lanes 0..15 -> kt, 16..31 -> kt+1), 2-deep prefetch!
//   - 100% branchless activation loads (mb < NM-1 guaranteed in-bounds, mb == NM-1 clamped!)
//   - W1 LDS = max(s_w[8][16][12]=6KB, s_out[16][128]=8KB) = 8 KB (full 16 waves/SIMD!)
// ============================================================================
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
// ============================================================================
// W17-1: Centered Zero-FP Bias-Free EXL3 Dequant + Local LDS Barrier +
//        Bank-Conflict-Free STRIDE_K=32 XOR-Swizzled DB WMMA Primitives
//   - Reuses hf::decode_mul1_biasfree_pair_u32 & hf::BiasFreeLanePlan from mcg_codebook.cuh
//   - Exact FP16 centering: (0x6400 + s) + 0xE600 = s - 512 in [-512, +508]
//     (0 v_pk_fma_f16 in K-loop, 886x smaller col-0 DC cancellation vs uncentered!)
//   - Exact IEEE affine residual: K_BIAS + 1536 * K_INV = 3/256 = 0.01171875f exact!
//     * Pre-WHT (W2 partials): fmaf(x_sum, 0.01171875f, val * K_INV)
//     * Post-WHT col-0 (W1):   fmaf(x_sum, 1.5f * WHT128_RSCALE * svh0, val * K_INV * svh0)
//   - 2-DWORD global loads for BOTH K_BITS=25 (4->2 loads, -50%) and K_BITS=3 (3->2 loads, -33%)!
// ============================================================================
static constexpr uint32_t NC_EXL3_CENTER_NEG_H2 = 0xE600E600u; // half2{-1536.0f, -1536.0f} exact
static constexpr float NC_EXL3_CENTERED_BIAS_PRE_WHT = 0.01171875f; // 3/256 = K_BIAS + 1536 * K_INV exact
static constexpr float NC_EXL3_CENTERED_BIAS_POST_WHT_COL0 = 1.5f * hf::WHT128_RSCALE; // 128*(3/256)/sqrt(128)

static __device__ __forceinline__ void nc_cta_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(NEFON_HIP_WMMA_GFX11) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
    defined(NEFON_HIP_WMMA_GFX12) || defined(__gfx1200__) || defined(__gfx1201__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

static __device__ __forceinline__ hf::wmma_fv8_t nc_wmma_f16_f32_fast(
    hf::wmma_hv_t a, hf::wmma_hv_t b, hf::wmma_fv8_t c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(NEFON_HIP_WMMA_GFX11) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__))
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#elif defined(__HIP_DEVICE_COMPILE__) && (defined(NEFON_HIP_WMMA_GFX12) || defined(__gfx1200__) || defined(__gfx1201__))
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    return hf::wmma_f16_f32_16x16x16(a, b, c);
#endif
}

// ROCm/hrx-system#3582 bank-conflict-free v_wmma_f32_16x16x16_f16 for DB MoE prefill (2x4 tile):
// Staggers {C%4, (C+1)%4, A%4, B%4} across all 4 gfx11 VGPR banks {0, 1, 2, 3}:
//   C/D: wacc[0..1][0..3] in v[0:63]   (8-VGPR aligned -> bank 0; C+1 -> bank 1)
//   A  : fa[0..1]         in v[66:81]  (v[66:73], v[74:81] -> bank 2)
//   B  : fb[0..3]         in v[83:114] (v[83:90]..v[107:114] -> bank 3)
// Keeps v64, v65, v82 free as scalar gaps and preserves all 4 B-fragment ds_load_b128 slots.
#define NC_EXL3_DB_WMMA_BF_CASE(MVAL, NVAL, AVAL, BVAL, CR, AR, BR) \
    if constexpr (MI == (MVAL) && NI == (NVAL) && A_SLOT == (AVAL) && B_SLOT == (BVAL)) { \
        asm("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+{" CR "}"(c) : "{" AR "}"(a), "{" BR "}"(b)); \
    }

template <int MI, int NI, int A_SLOT = MI, int B_SLOT = NI>
static __device__ __forceinline__ hf::wmma_fv8_t nc_wmma_f16_f32_db_bank_free(
    hf::wmma_hv_t a, hf::wmma_hv_t b, hf::wmma_fv8_t c) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(NEFON_DISABLE_WMMA_BANK_COLOR) && ( \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__))
    static_assert(MI >= 0 && MI < 2 && NI >= 0 && NI < 4 && A_SLOT >= 0 && A_SLOT < 2 && B_SLOT >= 0 && B_SLOT < 4,
                  "Invalid DB WMMA bank-colored register slot");
    NC_EXL3_DB_WMMA_BF_CASE(0, 0, 0, 0, "v[0:7]",   "v[66:73]", "v[83:90]")
    else NC_EXL3_DB_WMMA_BF_CASE(0, 1, 0, 1, "v[8:15]",  "v[66:73]", "v[91:98]")
    else NC_EXL3_DB_WMMA_BF_CASE(0, 2, 0, 2, "v[16:23]", "v[66:73]", "v[99:106]")
    else NC_EXL3_DB_WMMA_BF_CASE(0, 3, 0, 3, "v[24:31]", "v[66:73]", "v[107:114]")
    else NC_EXL3_DB_WMMA_BF_CASE(1, 0, 1, 0, "v[32:39]", "v[74:81]", "v[83:90]")
    else NC_EXL3_DB_WMMA_BF_CASE(1, 1, 1, 1, "v[40:47]", "v[74:81]", "v[91:98]")
    else NC_EXL3_DB_WMMA_BF_CASE(1, 2, 1, 2, "v[48:55]", "v[74:81]", "v[99:106]")
    else NC_EXL3_DB_WMMA_BF_CASE(1, 3, 1, 3, "v[56:63]", "v[74:81]", "v[107:114]")
    else NC_EXL3_DB_WMMA_BF_CASE(0, 1, 1, 0, "v[8:15]",  "v[74:81]", "v[83:90]")
    else NC_EXL3_DB_WMMA_BF_CASE(0, 2, 0, 0, "v[16:23]", "v[66:73]", "v[83:90]")
    else NC_EXL3_DB_WMMA_BF_CASE(1, 0, 0, 0, "v[32:39]", "v[66:73]", "v[83:90]")
    else NC_EXL3_DB_WMMA_BF_CASE(1, 1, 1, 0, "v[40:47]", "v[74:81]", "v[83:90]")
    else NC_EXL3_DB_WMMA_BF_CASE(1, 2, 0, 0, "v[48:55]", "v[66:73]", "v[83:90]")
    else { c = nc_wmma_f16_f32_fast(a, b, c); }
    return c;
#else
    return nc_wmma_f16_f32_fast(a, b, c);
#endif
}
#undef NC_EXL3_DB_WMMA_BF_CASE

static __device__ __forceinline__ int nc_exl3_db_col_swz(int row, int c8) {
    return (c8 ^ ((row >> 1) & 3)) << 3;
}

static __device__ __forceinline__ hf::wmma_hv_t nc_ld_wmma_hv_swz(const half* row_ptr, int row, int ks) {
#if defined(NEFON_HIP_WMMA_GFX12) || defined(__gfx1200__) || defined(__gfx1201__)
    const int hi = (static_cast<int>(threadIdx.x) & 31) >> 4;
    const uint4 a = *reinterpret_cast<const uint4*>(row_ptr + nc_exl3_db_col_swz(row, ks * 2 + hi));
    return __builtin_bit_cast(hf::wmma_hv_t, a);
#else
    const uint4 a = *reinterpret_cast<const uint4*>(row_ptr + nc_exl3_db_col_swz(row, ks * 2));
    const uint4 b = *reinterpret_cast<const uint4*>(row_ptr + nc_exl3_db_col_swz(row, ks * 2 + 1));
    const hf::wmma_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(hf::wmma_hv_t, v);
#endif
}

static __device__ __forceinline__ float nc_exl3_sum_u4_f16(uint4 v, float acc) {
    constexpr uint32_t kOnesH2 = 0x3C003C00u;
    acc = hf::dot2_f16_acc(v.x, kOnesH2, acc);
    acc = hf::dot2_f16_acc(v.y, kOnesH2, acc);
    acc = hf::dot2_f16_acc(v.z, kOnesH2, acc);
    acc = hf::dot2_f16_acc(v.w, kOnesH2, acc);
    return acc;
}

static __device__ __forceinline__ float nc_exl3_sum_wmma_hv_f16(const hf::wmma_hv_t& hv, float acc) {
    constexpr uint32_t kOnesH2 = 0x3C003C00u;
#if defined(NEFON_HIP_WMMA_GFX12) || defined(__gfx1200__) || defined(__gfx1201__)
    const uint4 u = __builtin_bit_cast(uint4, hv);
    acc = nc_exl3_sum_u4_f16(u, acc);
#else
    const hf::wmma_u32x8_t u = __builtin_bit_cast(hf::wmma_u32x8_t, hv);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc = hf::dot2_f16_acc(u[i], kOnesH2, acc);
    }
#endif
    return acc;
}

// Centered zero-FP-FMA bias-free pair decode: reuses mcg_codebook.cuh W15-4 integer hash/sad_hi,
// then emits single full-rate v_pk_add_f16(-1536.0) for exact [s0 - 512 | s1 - 512].
template <bool H0 = false, bool H1 = false>
static __device__ __forceinline__ uint32_t nc_bf_pair_centered(uint32_t w0, uint32_t w1) {
    using nc_h2_vec = _Float16 __attribute__((ext_vector_type(2)));
    const uint32_t raw_h2 = hf::decode_mul1_biasfree_pair_u32<H0, H1>(w0, w1);
    const nc_h2_vec v = __builtin_bit_cast(nc_h2_vec, raw_h2);
    const nc_h2_vec c = __builtin_bit_cast(nc_h2_vec, NC_EXL3_CENTER_NEG_H2);
    return __builtin_bit_cast(uint32_t, v + c);
}

template <bool NT>
static __device__ __forceinline__ uint32_t nc_exl3_buf_load_u32(const uint32_t* base, uint32_t dword_off) {
#if NC_EXL3_HAS_RAW_BUF_LOAD
    return nc_exl3_buf_load_u32_rsrc<NT>(nc_exl3_make_buf_rsrc(base), dword_off, 0u);
#else
    return nc_exl3_ld_weight_global<NT>(base + dword_off);
#endif
}

#if NC_EXL3_HAS_RAW_BUF_LOAD
template <int K_BITS, bool NT>
static __device__ __forceinline__ void nc_exl3_bf_prefetch_1tile_rsrc(
    nc_exl3_buf_rsrc_t rsrc, uint32_t soff_bytes, int lane_id, const hf::BiasFreeLanePlan<K_BITS>& pl,
    uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3)
{
    if constexpr (K_BITS == 2) {
        d0 = (lane_id < 16) ? nc_exl3_buf_load_u32_rsrc<NT>(rsrc, static_cast<uint32_t>(lane_id), soff_bytes) : 0u;
    } else if constexpr (K_BITS == 15 || K_BITS == 25 || K_BITS == 3) {
        // pl.off[2] is always either pl.off[0] (sh[0] >= 14) or pl.off[1] (sh[0] < 14); K_BITS==15 uses only off[0..1]: 2 DWORD loads only!
        d0 = nc_exl3_buf_load_u32_rsrc<NT>(rsrc, pl.off[0], soff_bytes);
        d1 = nc_exl3_buf_load_u32_rsrc<NT>(rsrc, pl.off[1], soff_bytes);
    } else if constexpr (K_BITS == 4) {
        d0 = nc_exl3_buf_load_u32_rsrc<NT>(rsrc, static_cast<uint32_t>(lane_id), soff_bytes);
    } else {
        (void)rsrc; (void)soff_bytes; (void)lane_id; (void)pl; (void)d0; (void)d1; (void)d2; (void)d3;
    }
}

template <int K_BITS, bool NT>
static __device__ __forceinline__ void nc_exl3_bf_prefetch_2tile_rsrc(
    nc_exl3_buf_rsrc_t rsrc, uint32_t soff0, uint32_t kt_stride_bytes, int lane_id, const hf::BiasFreeLanePlan<K_BITS>& pl,
    uint32_t& bw0, uint32_t& bw1, uint32_t& c00, uint32_t& c01)
{
    const uint32_t soff1 = soff0 + kt_stride_bytes;
    if constexpr (K_BITS == 2) {
        bw0 = (lane_id < 16) ? nc_exl3_buf_load_u32_rsrc<NT>(rsrc, static_cast<uint32_t>(lane_id), soff0) : 0u;
        bw1 = (lane_id < 16) ? nc_exl3_buf_load_u32_rsrc<NT>(rsrc, static_cast<uint32_t>(lane_id), soff1) : 0u;
    } else if constexpr (K_BITS == 15 || K_BITS == 25 || K_BITS == 3) {
        bw0 = nc_exl3_buf_load_u32_rsrc<NT>(rsrc, pl.off[0], soff0);
        bw1 = nc_exl3_buf_load_u32_rsrc<NT>(rsrc, pl.off[1], soff0);
        c00 = nc_exl3_buf_load_u32_rsrc<NT>(rsrc, pl.off[0], soff1);
        c01 = nc_exl3_buf_load_u32_rsrc<NT>(rsrc, pl.off[1], soff1);
    } else if constexpr (K_BITS == 4) {
        bw0 = nc_exl3_buf_load_u32_rsrc<NT>(rsrc, static_cast<uint32_t>(lane_id), soff0);
        bw1 = nc_exl3_buf_load_u32_rsrc<NT>(rsrc, static_cast<uint32_t>(lane_id), soff1);
    } else {
        (void)rsrc; (void)soff0; (void)soff1; (void)lane_id; (void)pl;
        (void)bw0; (void)bw1; (void)c00; (void)c01;
    }
}
#endif

template <int K_BITS, bool NT>
static __device__ __forceinline__ void nc_exl3_bf_prefetch_1tile(
    const uint32_t* tp, int lane_id, const hf::BiasFreeLanePlan<K_BITS>& pl,
    uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3)
{
#if NC_EXL3_HAS_RAW_BUF_LOAD
    nc_exl3_bf_prefetch_1tile_rsrc<K_BITS, NT>(nc_exl3_make_buf_rsrc(tp), 0u, lane_id, pl, d0, d1, d2, d3);
#else
    if constexpr (K_BITS == 2) {
        d0 = (lane_id < 16) ? nc_exl3_ld_weight_global<NT>(tp + lane_id) : 0u;
    } else if constexpr (K_BITS == 15 || K_BITS == 25 || K_BITS == 3) {
        // pl.off[2] is always either pl.off[0] (sh[0] >= 14) or pl.off[1] (sh[0] < 14); K_BITS==15 uses only off[0..1]: 2 DWORD loads only!
        d0 = nc_exl3_ld_weight_global<NT>(tp + pl.off[0]);
        d1 = nc_exl3_ld_weight_global<NT>(tp + pl.off[1]);
    } else if constexpr (K_BITS == 4) {
        d0 = nc_exl3_ld_weight_global<NT>(tp + lane_id);
    } else {
        (void)tp; (void)lane_id; (void)pl; (void)d0; (void)d1; (void)d2; (void)d3;
    }
#endif
}

template <int K_BITS, bool NT>
static __device__ __forceinline__ void nc_exl3_bf_prefetch_2tile(
    const uint32_t* tp, size_t kt_stride_u32, int lane_id, const hf::BiasFreeLanePlan<K_BITS>& pl,
    uint32_t& bw0, uint32_t& bw1, uint32_t& c00, uint32_t& c01)
{
#if NC_EXL3_HAS_RAW_BUF_LOAD
    nc_exl3_bf_prefetch_2tile_rsrc<K_BITS, NT>(
        nc_exl3_make_buf_rsrc(tp), 0u, static_cast<uint32_t>(kt_stride_u32 << 2), lane_id, pl, bw0, bw1, c00, c01);
#else
    const uint32_t* tp1 = tp + kt_stride_u32;
    if constexpr (K_BITS == 2) {
        bw0 = (lane_id < 16) ? nc_exl3_ld_weight_global<NT>(tp  + lane_id) : 0u;
        bw1 = (lane_id < 16) ? nc_exl3_ld_weight_global<NT>(tp1 + lane_id) : 0u;
    } else if constexpr (K_BITS == 15 || K_BITS == 25 || K_BITS == 3) {
        bw0 = nc_exl3_ld_weight_global<NT>(tp  + pl.off[0]); bw1 = nc_exl3_ld_weight_global<NT>(tp  + pl.off[1]);
        c00 = nc_exl3_ld_weight_global<NT>(tp1 + pl.off[0]); c01 = nc_exl3_ld_weight_global<NT>(tp1 + pl.off[1]);
    } else if constexpr (K_BITS == 4) {
        bw0 = nc_exl3_ld_weight_global<NT>(tp  + lane_id);
        bw1 = nc_exl3_ld_weight_global<NT>(tp1 + lane_id);
    } else {
        (void)tp; (void)kt_stride_u32; (void)lane_id; (void)pl;
        (void)bw0; (void)bw1; (void)c00; (void)c01;
    }
#endif
}

template <int K_BITS>
static __device__ __forceinline__ void nc_exl3_bf_decode_1tile(
    uint32_t d0, uint32_t d1,
    int lane_id, const hf::BiasFreeLanePlan<K_BITS>& pl,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3)
{
    if constexpr (K_BITS == 2) {
        (void)d1; (void)pl;
        const uint32_t i_lo = static_cast<uint32_t>(lane_id >> 1);
        const uint32_t i_hi = (i_lo + 15u) & 15u;
        const uint32_t u_lo = __shfl_sync(0xFFFFFFFFu, d0, i_lo);
        const uint32_t u_hi = __shfl_sync(0xFFFFFFFFu, d0, i_hi);
        const uint32_t sh   = (lane_id & 1) ? 0u : 16u;
        const uint32_t val  = __funnelshift_r(u_lo, u_hi, sh);
        a0 = nc_bf_pair_centered<false, false>(val >> 14, val >> 12);
        a2 = nc_bf_pair_centered<false, false>(val >> 10, val >> 8);
        a1 = nc_bf_pair_centered<false, false>(val >> 6,  val >> 4);
        a3 = nc_bf_pair_centered<false, false>(val >> 2,  val);
    } else if constexpr (K_BITS == 15) {
        (void)lane_id;
        const uint32_t u = __funnelshift_r(d1, d0, pl.sh[0]);
        a0 = nc_bf_pair_centered<false, false>(u >> 11, u >> 9);
        a2 = nc_bf_pair_centered<false, false>(u >> 8,  u >> 6);
        a1 = nc_bf_pair_centered<false, false>(u >> 5,  u >> 3);
        a3 = nc_bf_pair_centered<false, false>(u >> 2,  u);
    } else if constexpr (K_BITS == 25) {
        (void)lane_id;
        const uint32_t r2 = (pl.sh[0] >= 14u) ? d0 : d1;
        const uint32_t u  = __funnelshift_r(d1, d0, pl.sh[0]);
        const uint32_t v  = __funnelshift_r(r2, d0, pl.sh[1]);
        a0 = nc_bf_pair_centered<false, false>(v, u >> 15);
        a2 = nc_bf_pair_centered<false, false>(u >> 13, u >> 10);
        a1 = nc_bf_pair_centered<false, false>(u >> 8,  u >> 5);
        a3 = nc_bf_pair_centered<false, false>(u >> 3,  u);
    } else if constexpr (K_BITS == 3) {
        (void)lane_id;
        const uint32_t r2 = (pl.sh[0] >= 14u) ? d0 : d1;
        const uint32_t u  = __funnelshift_r(d1, d0, pl.sh[0]);
        const uint32_t v  = __funnelshift_r(r2, d0, pl.sh[1]);
        a0 = nc_bf_pair_centered<false, false>(v >> 3,  v);
        a2 = nc_bf_pair_centered<false, false>(u >> 15, u >> 12);
        a1 = nc_bf_pair_centered<false, false>(u >> 9,  u >> 6);
        a3 = nc_bf_pair_centered<false, false>(u >> 3,  u);
    } else if constexpr (K_BITS == 4) {
        (void)d1; (void)pl;
        const uint32_t u0 = __shfl_sync(0xFFFFFFFFu, d0, (lane_id + 31) & 31);
        const uint32_t v  = __funnelshift_r(d0, u0, 20u);
        a0 = nc_bf_pair_centered<false, false>(v >> 8,  v >> 4);
        a2 = nc_bf_pair_centered<false, true>(v, d0);
        a1 = nc_bf_pair_centered<false, false>(d0 >> 12, d0 >> 8);
        a3 = nc_bf_pair_centered<false, false>(d0 >> 4,  d0);
    } else {
        (void)d0; (void)d1; (void)lane_id; (void)pl;
        a0 = a1 = a2 = a3 = 0u;
    }
}

template <int K_BITS, int NM, bool NT, bool VARA2 = true, int SW_SLOTS = 2, bool BIAS_FREE = false, bool NB_OUTER = false>
static __device__ __forceinline__ void nc_exl3_hip_wmma16_tile_loop_1n(
    const uint32_t* __restrict__ trellis_u32,
    const half* __restrict__ tile_x_base, // tile_x + (kb_start * cnt + wcol) * 128 (valid for mb < NM-1)
    const half* __restrict__ tile_x_last, // tile_x + (kb_start * cnt + clamped_last_row) * 128 (ALWAYS valid)
    int cnt,
    int whi,
    int n_tiles,
    int nt,
    int k_start,
    int k_end,
    int lane,
#if defined(NEFON_HIP_WMMA_GFX11)
    uint32_t (&s_w_warp)[SW_SLOTS][16][12],
#endif
    hf::wmma_fv8_t wacc[NM],
    size_t kb_stride_override = 0ULL,
    float* out_xsum = nullptr, int k_tiles_total = 0)
{
    if (k_start >= k_end) return;
    constexpr int TILE_U32 = hf::exl3_tile_u32(K_BITS);
    constexpr bool USE_BF = BIAS_FREE && (K_BITS == 15 || K_BITS == 25 || K_BITS == 3);
    static_assert(!NB_OUTER || K_BITS == 2 || K_BITS == 15);
    const size_t kt_stride = NB_OUTER ? TILE_U32 : static_cast<size_t>(n_tiles) * TILE_U32;
    const uint32_t* wp = trellis_u32 +
        nc_exl3_tile_u32_offset<NB_OUTER>(k_start, nt, n_tiles, k_tiles_total, TILE_U32);
    const int wr  = lane >> 2;
    const int wc  = lane & 3;
    const int l16 = lane & 15;
    const size_t kb_stride_half = (kb_stride_override != 0ULL) ? kb_stride_override : (static_cast<size_t>(cnt) * 128ULL);
    float xsum_acc[NM];
    if constexpr (USE_BF) {
#pragma unroll
        for (int mb = 0; mb < NM; ++mb) xsum_acc[mb] = 0.0f;
    }

    auto store_sw = [&](int slot, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
#if defined(NEFON_HIP_WMMA_GFX11)
        const int s = (SW_SLOTS == 1) ? 0 : slot;
        s_w_warp[s][wr][wc]         = a0;
        s_w_warp[s][wr + 8][wc]     = a1;
        s_w_warp[s][wr][wc + 4]     = a2;
        s_w_warp[s][wr + 8][wc + 4] = a3;
#else
        (void)slot; (void)a0; (void)a1; (void)a2; (void)a3;
#endif
    };
    // Low-VGPR software-pipelined WMMA step: prefetches b_{mb+1} before wmma(b_mb)
    // to overlap global/LDS activation loads with v_wmma for NM >= 2!
    auto wmma_from_ahv = [&](const hf::wmma_hv_t& a_hv, const hf::wmma_hv_t& b0,
                             const half* x_b_sub, const half* x_l_sub) {
        if constexpr (USE_BF) {
            xsum_acc[0] = nc_exl3_sum_wmma_hv_f16(b0, xsum_acc[0]);
        }
        if constexpr (NM == 1) {
            wacc[0] = hf::wmma_f16_f32_16x16x16(a_hv, b0, wacc[0]);
        } else {
            const half* p1 = (NM == 2) ? x_l_sub : (x_b_sub + 2048ULL);
            hf::wmma_hv_t b_cur = hf::ld_wmma_hv(p1, whi);
            wacc[0] = hf::wmma_f16_f32_16x16x16(a_hv, b0, wacc[0]);
#pragma unroll
            for (int mb = 1; mb < NM; ++mb) {
                if constexpr (USE_BF) {
                    xsum_acc[mb] = nc_exl3_sum_wmma_hv_f16(b_cur, xsum_acc[mb]);
                }
                hf::wmma_hv_t b_nxt{};
                if (mb + 1 < NM) {
                    const half* pn = (mb + 1 == NM - 1) ? x_l_sub : (x_b_sub + static_cast<size_t>(mb + 1) * 2048ULL);
                    b_nxt = hf::ld_wmma_hv(pn, whi);
                }
                wacc[mb] = hf::wmma_f16_f32_16x16x16(a_hv, b_cur, wacc[mb]);
                b_cur = b_nxt;
            }
        }
    };
    auto flush_xsum = [&]() {
        if constexpr (USE_BF) {
            if (out_xsum) {
#pragma unroll
                for (int mb = 0; mb < NM; ++mb) out_xsum[mb] = xsum_acc[mb];
            }
        }
    };

    const int n_kt = k_end - k_start;
    const int n_kb = n_kt >> 3;
    if (n_kb <= 0) return;

    auto x_ptr_for = [&](int kb_i, int sub_i, bool is_last) -> const half* {
        return (is_last ? tile_x_last : tile_x_base) + static_cast<size_t>(kb_i) * kb_stride_half + (sub_i << 4);
    };

    // True cross-iteration s_w ping-pong (SW_SLOTS==2): overlaps store_sw(nxt) + b_nxt + weight prefetch
    // with wmma(cur), removing lgkmcnt(0) drain stalls between ks=0 and ks=1 in the same 12 KiB LDS!
    if constexpr (K_BITS == 2) {
        const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
        const uint32_t i_hi = (i_lo + 15u) & 15u;
        const uint32_t sh   = (lane & 1) ? 0u : 16u;

        if constexpr (VARA2) {
#if NC_EXL3_HAS_RAW_BUF_LOAD
            const nc_exl3_buf_rsrc_t wp_rsrc = nc_exl3_make_buf_rsrc(wp);
            const uint32_t kt_stride_b = static_cast<uint32_t>(kt_stride << 2);
            uint32_t wp_soff = 0u;
            uint32_t lo0 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, i_lo, wp_soff);
            uint32_t hi0 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, i_hi, wp_soff);
            wp_soff += kt_stride_b;
            uint32_t lo1 = (n_kt > 1) ? nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, i_lo, wp_soff) : 0u;
            uint32_t hi1 = (n_kt > 1) ? nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, i_hi, wp_soff) : 0u;
            if (n_kt > 1) wp_soff += kt_stride_b;
#else
            uint32_t lo0 = nc_exl3_ld_weight_global<NT>(wp + i_lo);
            uint32_t hi0 = nc_exl3_ld_weight_global<NT>(wp + i_hi);
            wp += kt_stride;
            uint32_t lo1 = (n_kt > 1) ? nc_exl3_ld_weight_global<NT>(wp + i_lo) : 0u;
            uint32_t hi1 = (n_kt > 1) ? nc_exl3_ld_weight_global<NT>(wp + i_hi) : 0u;
            if (n_kt > 1) wp += kt_stride;
#endif
            int rem_fetch = n_kt - 2;

            uint32_t a0, a1, a2, a3;
            nc_dq8_2bit_from_words(lo0, hi0, sh, a0, a1, a2, a3);
            lo0 = lo1; hi0 = hi1;
            const half* xb0 = x_ptr_for(0, 0, false);
            const half* xl0 = x_ptr_for(0, 0, true);
            hf::wmma_hv_t b_cur = hf::ld_wmma_hv((NM == 1) ? xl0 : xb0, whi);
            store_sw(0, a0, a1, a2, a3);
#if defined(NEFON_HIP_WMMA_GFX11)
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            hf::wmma_hv_t a_cur = hf::ld_wmma_hv(&s_w_warp[0][l16][0], whi);
            if constexpr (SW_SLOTS == 1) asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
            hf::wmma_hv_t a_cur = hf::mma_a_to_wmma_hv(a0, a1, a2, a3, lane);
#endif
            int cur = 0;
            for (int kb = 0; kb < n_kb; ++kb) {
                for (int sub = 0; sub < 8; ++sub) {
                    const half* xb = x_ptr_for(kb, sub, false);
                    const half* xl = x_ptr_for(kb, sub, true);
                    const bool has_nxt = (kb + 1 < n_kb) || (sub < 7);
                    if (has_nxt) {
                        const int n_kb_i  = (sub < 7) ? kb : (kb + 1);
                        const int n_sub_i = (sub < 7) ? (sub + 1) : 0;
                        const half* nxb = x_ptr_for(n_kb_i, n_sub_i, false);
                        const half* nxl = x_ptr_for(n_kb_i, n_sub_i, true);
                        const hf::wmma_hv_t b_nxt = hf::ld_wmma_hv((NM == 1) ? nxl : nxb, whi);
                        uint32_t nl = 0u, nh = 0u;
                        if (rem_fetch > 0) {
#if NC_EXL3_HAS_RAW_BUF_LOAD
                            nl = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, i_lo, wp_soff);
                            nh = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, i_hi, wp_soff);
                            wp_soff += nc_exl3_fetch_step<NB_OUTER>(kt_stride_b, rem_fetch);
#else
                            nl = nc_exl3_ld_weight_global<NT>(wp + i_lo);
                            nh = nc_exl3_ld_weight_global<NT>(wp + i_hi);
                            wp += nc_exl3_fetch_step<NB_OUTER>(kt_stride, rem_fetch);
#endif
                            --rem_fetch;
                        }
                        const int nxt = cur ^ 1;
                        uint32_t na0, na1, na2, na3;
                        nc_dq8_2bit_from_words(lo0, hi0, sh, na0, na1, na2, na3);
                        lo0 = nl; hi0 = nh;
#if defined(NEFON_HIP_WMMA_GFX11)
                        if constexpr (SW_SLOTS == 2) {
                            store_sw(nxt, na0, na1, na2, na3);
                            wmma_from_ahv(a_cur, b_cur, xb, xl);
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                            a_cur = hf::ld_wmma_hv(&s_w_warp[nxt][l16][0], whi);
                        } else {
                            wmma_from_ahv(a_cur, b_cur, xb, xl);
                            store_sw(0, na0, na1, na2, na3);
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                            a_cur = hf::ld_wmma_hv(&s_w_warp[0][l16][0], whi);
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        }
#else
                        wmma_from_ahv(a_cur, b_cur, xb, xl);
                        a_cur = hf::mma_a_to_wmma_hv(na0, na1, na2, na3, lane);
#endif
                        b_cur = b_nxt;
                        cur = nxt;
                    } else {
                        wmma_from_ahv(a_cur, b_cur, xb, xl);
                    }
                }
            }
            return;
        }

        // Shuffle-pair 2-bit path with cross-iteration s_w ping-pong (NEFON_EXL3_MOE_2B_VARA=0)
        const size_t lane_off    = ((lane >= 16) ? kt_stride : 0ULL) + static_cast<size_t>(lane & 15);
        const size_t pair_stride = kt_stride << 1;
        int rem_pairs = (n_kt >> 1) - 2;
#if NC_EXL3_HAS_RAW_BUF_LOAD
        const nc_exl3_buf_rsrc_t wp_rsrc = nc_exl3_make_buf_rsrc(wp);
        const uint32_t lane_off_u32 = static_cast<uint32_t>(lane_off);
        const uint32_t pair_stride_b = static_cast<uint32_t>(pair_stride << 2);
        uint32_t wp_soff = 0u;
        uint32_t reg0 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, lane_off_u32, wp_soff); wp_soff += pair_stride_b;
        uint32_t reg1 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, lane_off_u32, wp_soff); wp_soff += pair_stride_b;
#else
        uint32_t reg0 = nc_exl3_ld_weight_global<NT>(wp + lane_off); wp += pair_stride;
        uint32_t reg1 = nc_exl3_ld_weight_global<NT>(wp + lane_off); wp += pair_stride;
#endif

        uint32_t a0, a1, a2, a3;
        nc_dq8_2bit_from_pair<0>(reg0, i_lo, i_hi, sh, a0, a1, a2, a3);
        const half* xb0 = x_ptr_for(0, 0, false);
        const half* xl0 = x_ptr_for(0, 0, true);
        hf::wmma_hv_t b_cur = hf::ld_wmma_hv((NM == 1) ? xl0 : xb0, whi);
        store_sw(0, a0, a1, a2, a3);
#if defined(NEFON_HIP_WMMA_GFX11)
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        hf::wmma_hv_t a_cur = hf::ld_wmma_hv(&s_w_warp[0][l16][0], whi);
        if constexpr (SW_SLOTS == 1) asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
        hf::wmma_hv_t a_cur = hf::mma_a_to_wmma_hv(a0, a1, a2, a3, lane);
#endif
        int cur = 0;
        for (int kb = 0; kb < n_kb; ++kb) {
            for (int sub = 0; sub < 8; ++sub) {
                const half* xb = x_ptr_for(kb, sub, false);
                const half* xl = x_ptr_for(kb, sub, true);
                const bool has_nxt = (kb + 1 < n_kb) || (sub < 7);
                if (has_nxt) {
                    const int n_kb_i  = (sub < 7) ? kb : (kb + 1);
                    const int n_sub_i = (sub < 7) ? (sub + 1) : 0;
                    const half* nxb = x_ptr_for(n_kb_i, n_sub_i, false);
                    const half* nxl = x_ptr_for(n_kb_i, n_sub_i, true);
                    const hf::wmma_hv_t b_nxt = hf::ld_wmma_hv((NM == 1) ? nxl : nxb, whi);
                    const int nxt = cur ^ 1;
                    uint32_t na0, na1, na2, na3;
                    if ((n_sub_i & 1) != 0) {
                        nc_dq8_2bit_from_pair<1>(reg0, i_lo, i_hi, sh, na0, na1, na2, na3);
                        reg0 = reg1;
                        if (rem_pairs > 0) {
#if NC_EXL3_HAS_RAW_BUF_LOAD
                            reg1 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, lane_off_u32, wp_soff);
                            wp_soff += nc_exl3_fetch_step<NB_OUTER, 4>(pair_stride_b, rem_pairs);
#else
                            reg1 = nc_exl3_ld_weight_global<NT>(wp + lane_off);
                            wp += nc_exl3_fetch_step<NB_OUTER, 4>(pair_stride, rem_pairs);
#endif
                            --rem_pairs;
                        }
                    } else {
                        nc_dq8_2bit_from_pair<0>(reg0, i_lo, i_hi, sh, na0, na1, na2, na3);
                    }
#if defined(NEFON_HIP_WMMA_GFX11)
                    if constexpr (SW_SLOTS == 2) {
                        store_sw(nxt, na0, na1, na2, na3);
                        wmma_from_ahv(a_cur, b_cur, xb, xl);
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        a_cur = hf::ld_wmma_hv(&s_w_warp[nxt][l16][0], whi);
                    } else {
                        wmma_from_ahv(a_cur, b_cur, xb, xl);
                        store_sw(0, na0, na1, na2, na3);
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        a_cur = hf::ld_wmma_hv(&s_w_warp[0][l16][0], whi);
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    }
#else
                    wmma_from_ahv(a_cur, b_cur, xb, xl);
                    a_cur = hf::mma_a_to_wmma_hv(na0, na1, na2, na3, lane);
#endif
                    b_cur = b_nxt;
                    cur = nxt;
                } else {
                    wmma_from_ahv(a_cur, b_cur, xb, xl);
                }
            }
        }
        return;
    }

    if constexpr (K_BITS == 3) {
        if constexpr (USE_BF) {
            // W17-1: 2-DWORD global loads (3->2, -33%) + zero-FP-FMA centered bias-free decode
            const hf::BiasFreeLanePlan<3> bf_pl = hf::make_biasfree_lane_plan<3>(lane);
            uint32_t u0 = 0u, u1 = 0u, d2 = 0u, d3 = 0u;
#if NC_EXL3_HAS_RAW_BUF_LOAD
            const nc_exl3_buf_rsrc_t wp_rsrc = nc_exl3_make_buf_rsrc(wp);
            const uint32_t kt_stride_b = static_cast<uint32_t>(kt_stride << 2);
            uint32_t wp_soff = 0u;
            nc_exl3_bf_prefetch_1tile_rsrc<3, NT>(wp_rsrc, wp_soff, lane, bf_pl, u0, u1, d2, d3);
            wp_soff += kt_stride_b;
            uint32_t pu0 = 0u, pu1 = 0u;
            if (n_kt > 1) {
                nc_exl3_bf_prefetch_1tile_rsrc<3, NT>(wp_rsrc, wp_soff, lane, bf_pl, pu0, pu1, d2, d3);
                wp_soff += kt_stride_b;
            }
#else
            nc_exl3_bf_prefetch_1tile<3, NT>(wp, lane, bf_pl, u0, u1, d2, d3);
            wp += kt_stride;
            uint32_t pu0 = 0u, pu1 = 0u;
            if (n_kt > 1) {
                nc_exl3_bf_prefetch_1tile<3, NT>(wp, lane, bf_pl, pu0, pu1, d2, d3);
                wp += kt_stride;
            }
#endif
            int rem_fetch = n_kt - 2;
            uint32_t a0, a1, a2, a3;
            nc_exl3_bf_decode_1tile<3>(u0, u1, lane, bf_pl, a0, a1, a2, a3);
            u0 = pu0; u1 = pu1;
            const half* xb0 = x_ptr_for(0, 0, false);
            const half* xl0 = x_ptr_for(0, 0, true);
            hf::wmma_hv_t b_cur = hf::ld_wmma_hv((NM == 1) ? xl0 : xb0, whi);
            store_sw(0, a0, a1, a2, a3);
#if defined(NEFON_HIP_WMMA_GFX11)
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            hf::wmma_hv_t a_cur = hf::ld_wmma_hv(&s_w_warp[0][l16][0], whi);
            if constexpr (SW_SLOTS == 1) asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
            hf::wmma_hv_t a_cur = hf::mma_a_to_wmma_hv(a0, a1, a2, a3, lane);
#endif
            int cur = 0;
            for (int kb = 0; kb < n_kb; ++kb) {
                for (int sub = 0; sub < 8; ++sub) {
                    const half* xb = x_ptr_for(kb, sub, false);
                    const half* xl = x_ptr_for(kb, sub, true);
                    const bool has_nxt = (kb + 1 < n_kb) || (sub < 7);
                    if (has_nxt) {
                        const int n_kb_i  = (sub < 7) ? kb : (kb + 1);
                        const int n_sub_i = (sub < 7) ? (sub + 1) : 0;
                        const half* nxb = x_ptr_for(n_kb_i, n_sub_i, false);
                        const half* nxl = x_ptr_for(n_kb_i, n_sub_i, true);
                        const hf::wmma_hv_t b_nxt = hf::ld_wmma_hv((NM == 1) ? nxl : nxb, whi);
                        uint32_t nu0 = 0u, nu1 = 0u;
                        if (rem_fetch > 0) {
#if NC_EXL3_HAS_RAW_BUF_LOAD
                            nc_exl3_bf_prefetch_1tile_rsrc<3, NT>(wp_rsrc, wp_soff, lane, bf_pl, nu0, nu1, d2, d3);
                            wp_soff += kt_stride_b;
#else
                            nc_exl3_bf_prefetch_1tile<3, NT>(wp, lane, bf_pl, nu0, nu1, d2, d3);
                            wp += kt_stride;
#endif
                            --rem_fetch;
                        }
                        const int nxt = cur ^ 1;
                        uint32_t na0, na1, na2, na3;
                        nc_exl3_bf_decode_1tile<3>(u0, u1, lane, bf_pl, na0, na1, na2, na3);
                        u0 = nu0; u1 = nu1;
#if defined(NEFON_HIP_WMMA_GFX11)
                        if constexpr (SW_SLOTS == 2) {
                            store_sw(nxt, na0, na1, na2, na3);
                            wmma_from_ahv(a_cur, b_cur, xb, xl);
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                            a_cur = hf::ld_wmma_hv(&s_w_warp[nxt][l16][0], whi);
                        } else {
                            wmma_from_ahv(a_cur, b_cur, xb, xl);
                            store_sw(0, na0, na1, na2, na3);
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                            a_cur = hf::ld_wmma_hv(&s_w_warp[0][l16][0], whi);
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        }
#else
                        wmma_from_ahv(a_cur, b_cur, xb, xl);
                        a_cur = hf::mma_a_to_wmma_hv(na0, na1, na2, na3, lane);
#endif
                        b_cur = b_nxt;
                        cur = nxt;
                    } else {
                        wmma_from_ahv(a_cur, b_cur, xb, xl);
                    }
                }
            }
            flush_xsum();
            return;
        }
        const hf::Dq3LaneMeta m3(lane);
#if NC_EXL3_HAS_RAW_BUF_LOAD
        const nc_exl3_buf_rsrc_t wp_rsrc = nc_exl3_make_buf_rsrc(wp);
        const uint32_t kt_stride_b = static_cast<uint32_t>(kt_stride << 2);
        uint32_t wp_soff = 0u;
        uint32_t u0 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, m3.idx0, wp_soff);
        uint32_t u1 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, m3.idx1, wp_soff);
        uint32_t u2 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, m3.idx2, wp_soff);
        wp_soff += kt_stride_b;
        uint32_t pu0 = (n_kt > 1) ? nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, m3.idx0, wp_soff) : 0u;
        uint32_t pu1 = (n_kt > 1) ? nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, m3.idx1, wp_soff) : 0u;
        uint32_t pu2 = (n_kt > 1) ? nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, m3.idx2, wp_soff) : 0u;
        if (n_kt > 1) wp_soff += kt_stride_b;
#else
        uint32_t u0 = nc_exl3_ld_weight_global<NT>(wp + m3.idx0);
        uint32_t u1 = nc_exl3_ld_weight_global<NT>(wp + m3.idx1);
        uint32_t u2 = nc_exl3_ld_weight_global<NT>(wp + m3.idx2);
        wp += kt_stride;
        uint32_t pu0 = (n_kt > 1) ? nc_exl3_ld_weight_global<NT>(wp + m3.idx0) : 0u;
        uint32_t pu1 = (n_kt > 1) ? nc_exl3_ld_weight_global<NT>(wp + m3.idx1) : 0u;
        uint32_t pu2 = (n_kt > 1) ? nc_exl3_ld_weight_global<NT>(wp + m3.idx2) : 0u;
        if (n_kt > 1) wp += kt_stride;
#endif
        int rem_fetch = n_kt - 2;

        uint32_t a0, a1, a2, a3;
        nc_dq8_3bit_from_regs(u0, u1, u2, m3.sh, a0, a1, a2, a3);
        u0 = pu0; u1 = pu1; u2 = pu2;
        const half* xb0 = x_ptr_for(0, 0, false);
        const half* xl0 = x_ptr_for(0, 0, true);
        hf::wmma_hv_t b_cur = hf::ld_wmma_hv((NM == 1) ? xl0 : xb0, whi);
        store_sw(0, a0, a1, a2, a3);
#if defined(NEFON_HIP_WMMA_GFX11)
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        hf::wmma_hv_t a_cur = hf::ld_wmma_hv(&s_w_warp[0][l16][0], whi);
        if constexpr (SW_SLOTS == 1) asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
        hf::wmma_hv_t a_cur = hf::mma_a_to_wmma_hv(a0, a1, a2, a3, lane);
#endif
        int cur = 0;
        for (int kb = 0; kb < n_kb; ++kb) {
            for (int sub = 0; sub < 8; ++sub) {
                const half* xb = x_ptr_for(kb, sub, false);
                const half* xl = x_ptr_for(kb, sub, true);
                const bool has_nxt = (kb + 1 < n_kb) || (sub < 7);
                if (has_nxt) {
                    const int n_kb_i  = (sub < 7) ? kb : (kb + 1);
                    const int n_sub_i = (sub < 7) ? (sub + 1) : 0;
                    const half* nxb = x_ptr_for(n_kb_i, n_sub_i, false);
                    const half* nxl = x_ptr_for(n_kb_i, n_sub_i, true);
                    const hf::wmma_hv_t b_nxt = hf::ld_wmma_hv((NM == 1) ? nxl : nxb, whi);
                    uint32_t nu0 = 0u, nu1 = 0u, nu2 = 0u;
                    if (rem_fetch > 0) {
#if NC_EXL3_HAS_RAW_BUF_LOAD
                        nu0 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, m3.idx0, wp_soff);
                        nu1 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, m3.idx1, wp_soff);
                        nu2 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, m3.idx2, wp_soff);
                        wp_soff += kt_stride_b;
#else
                        nu0 = nc_exl3_ld_weight_global<NT>(wp + m3.idx0);
                        nu1 = nc_exl3_ld_weight_global<NT>(wp + m3.idx1);
                        nu2 = nc_exl3_ld_weight_global<NT>(wp + m3.idx2);
                        wp += kt_stride;
#endif
                        --rem_fetch;
                    }
                    const int nxt = cur ^ 1;
                    uint32_t na0, na1, na2, na3;
                    nc_dq8_3bit_from_regs(u0, u1, u2, m3.sh, na0, na1, na2, na3);
                    u0 = nu0; u1 = nu1; u2 = nu2;
#if defined(NEFON_HIP_WMMA_GFX11)
                    if constexpr (SW_SLOTS == 2) {
                        store_sw(nxt, na0, na1, na2, na3);
                        wmma_from_ahv(a_cur, b_cur, xb, xl);
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        a_cur = hf::ld_wmma_hv(&s_w_warp[nxt][l16][0], whi);
                    } else {
                        wmma_from_ahv(a_cur, b_cur, xb, xl);
                        store_sw(0, na0, na1, na2, na3);
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        a_cur = hf::ld_wmma_hv(&s_w_warp[0][l16][0], whi);
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    }
#else
                    wmma_from_ahv(a_cur, b_cur, xb, xl);
                    a_cur = hf::mma_a_to_wmma_hv(na0, na1, na2, na3, lane);
#endif
                    b_cur = b_nxt;
                    cur = nxt;
                } else {
                    wmma_from_ahv(a_cur, b_cur, xb, xl);
                }
            }
        }
        return;
    }

    if constexpr (K_BITS == 15 || K_BITS == 25) {
        if constexpr (USE_BF) {
            // W17-1/W19-1: 2-DWORD global loads (4->2, -50%) + zero-FP-FMA centered bias-free decode
            const hf::BiasFreeLanePlan<K_BITS> bf_pl = hf::make_biasfree_lane_plan<K_BITS>(lane);
            uint32_t u0 = 0u, u1 = 0u, d2 = 0u, d3 = 0u;
#if NC_EXL3_HAS_RAW_BUF_LOAD
            const nc_exl3_buf_rsrc_t wp_rsrc = nc_exl3_make_buf_rsrc(wp);
            const uint32_t kt_stride_b = static_cast<uint32_t>(kt_stride << 2);
            uint32_t wp_soff = 0u;
            nc_exl3_bf_prefetch_1tile_rsrc<K_BITS, NT>(wp_rsrc, wp_soff, lane, bf_pl, u0, u1, d2, d3);
            wp_soff += kt_stride_b;
            uint32_t pu0 = 0u, pu1 = 0u;
            if (n_kt > 1) {
                nc_exl3_bf_prefetch_1tile_rsrc<K_BITS, NT>(wp_rsrc, wp_soff, lane, bf_pl, pu0, pu1, d2, d3);
                wp_soff += kt_stride_b;
            }
#else
            nc_exl3_bf_prefetch_1tile<K_BITS, NT>(wp, lane, bf_pl, u0, u1, d2, d3);
            wp += kt_stride;
            uint32_t pu0 = 0u, pu1 = 0u;
            if (n_kt > 1) {
                nc_exl3_bf_prefetch_1tile<K_BITS, NT>(wp, lane, bf_pl, pu0, pu1, d2, d3);
                wp += kt_stride;
            }
#endif
            int rem_fetch = n_kt - 2;
            uint32_t a0, a1, a2, a3;
            nc_exl3_bf_decode_1tile<K_BITS>(u0, u1, lane, bf_pl, a0, a1, a2, a3);
            u0 = pu0; u1 = pu1;
            const half* xb0 = x_ptr_for(0, 0, false);
            const half* xl0 = x_ptr_for(0, 0, true);
            hf::wmma_hv_t b_cur = hf::ld_wmma_hv((NM == 1) ? xl0 : xb0, whi);
            store_sw(0, a0, a1, a2, a3);
#if defined(NEFON_HIP_WMMA_GFX11)
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            hf::wmma_hv_t a_cur = hf::ld_wmma_hv(&s_w_warp[0][l16][0], whi);
            if constexpr (SW_SLOTS == 1) asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
            hf::wmma_hv_t a_cur = hf::mma_a_to_wmma_hv(a0, a1, a2, a3, lane);
#endif
            int cur = 0;
            for (int kb = 0; kb < n_kb; ++kb) {
                for (int sub = 0; sub < 8; ++sub) {
                    const half* xb = x_ptr_for(kb, sub, false);
                    const half* xl = x_ptr_for(kb, sub, true);
                    const bool has_nxt = (kb + 1 < n_kb) || (sub < 7);
                    if (has_nxt) {
                        const int n_kb_i  = (sub < 7) ? kb : (kb + 1);
                        const int n_sub_i = (sub < 7) ? (sub + 1) : 0;
                        const half* nxb = x_ptr_for(n_kb_i, n_sub_i, false);
                        const half* nxl = x_ptr_for(n_kb_i, n_sub_i, true);
                        const hf::wmma_hv_t b_nxt = hf::ld_wmma_hv((NM == 1) ? nxl : nxb, whi);
                        uint32_t nu0 = 0u, nu1 = 0u;
                        if (rem_fetch > 0) {
#if NC_EXL3_HAS_RAW_BUF_LOAD
                            nc_exl3_bf_prefetch_1tile_rsrc<K_BITS, NT>(wp_rsrc, wp_soff, lane, bf_pl, nu0, nu1, d2, d3);
                            wp_soff += nc_exl3_fetch_step<NB_OUTER>(kt_stride_b, rem_fetch);
#else
                            nc_exl3_bf_prefetch_1tile<K_BITS, NT>(wp, lane, bf_pl, nu0, nu1, d2, d3);
                            wp += nc_exl3_fetch_step<NB_OUTER>(kt_stride, rem_fetch);
#endif
                            --rem_fetch;
                        }
                        const int nxt = cur ^ 1;
                        uint32_t na0, na1, na2, na3;
                        nc_exl3_bf_decode_1tile<K_BITS>(u0, u1, lane, bf_pl, na0, na1, na2, na3);
                        u0 = nu0; u1 = nu1;
#if defined(NEFON_HIP_WMMA_GFX11)
                        if constexpr (SW_SLOTS == 2) {
                            store_sw(nxt, na0, na1, na2, na3);
                            wmma_from_ahv(a_cur, b_cur, xb, xl);
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                            a_cur = hf::ld_wmma_hv(&s_w_warp[nxt][l16][0], whi);
                        } else {
                            wmma_from_ahv(a_cur, b_cur, xb, xl);
                            store_sw(0, na0, na1, na2, na3);
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                            a_cur = hf::ld_wmma_hv(&s_w_warp[0][l16][0], whi);
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        }
#else
                        wmma_from_ahv(a_cur, b_cur, xb, xl);
                        a_cur = hf::mma_a_to_wmma_hv(na0, na1, na2, na3, lane);
#endif
                        b_cur = b_nxt;
                        cur = nxt;
                    } else {
                        wmma_from_ahv(a_cur, b_cur, xb, xl);
                    }
                }
            }
            flush_xsum();
            return;
        }
        if constexpr (K_BITS == 15) {
            // Non-BF 2-DWORD pipelined 1.5 bpw fallback (e.g. fused W1W2 or BIAS_FREE=false)
            const uint32_t p15 = nc_pack_bf15_meta(lane);
            const uint32_t off0 = p15 & 31u;
            const uint32_t off1 = (p15 >> 5) & 31u;
            const uint32_t sh   = (p15 >> 10) & 31u;
#if NC_EXL3_HAS_RAW_BUF_LOAD
            const nc_exl3_buf_rsrc_t wp_rsrc = nc_exl3_make_buf_rsrc(wp);
            const uint32_t kt_stride_b = static_cast<uint32_t>(kt_stride << 2);
            uint32_t wp_soff = 0u;
            uint32_t u0 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, off0, wp_soff);
            uint32_t u1 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, off1, wp_soff);
            wp_soff += kt_stride_b;
            uint32_t pu0 = 0u, pu1 = 0u;
            if (n_kt > 1) {
                pu0 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, off0, wp_soff);
                pu1 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, off1, wp_soff);
                wp_soff += kt_stride_b;
            }
#else
            uint32_t u0 = nc_exl3_ld_weight_global<NT>(wp + off0);
            uint32_t u1 = nc_exl3_ld_weight_global<NT>(wp + off1);
            wp += kt_stride;
            uint32_t pu0 = 0u, pu1 = 0u;
            if (n_kt > 1) {
                pu0 = nc_exl3_ld_weight_global<NT>(wp + off0);
                pu1 = nc_exl3_ld_weight_global<NT>(wp + off1);
                wp += kt_stride;
            }
#endif
            int rem_fetch = n_kt - 2;
            uint32_t a0, a1, a2, a3;
            nc_dq8_15bit_from_2u32(u0, u1, sh, a0, a1, a2, a3);
            u0 = pu0; u1 = pu1;
            const half* xb0 = x_ptr_for(0, 0, false);
            const half* xl0 = x_ptr_for(0, 0, true);
            hf::wmma_hv_t b_cur = hf::ld_wmma_hv((NM == 1) ? xl0 : xb0, whi);
            store_sw(0, a0, a1, a2, a3);
#if defined(NEFON_HIP_WMMA_GFX11)
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            hf::wmma_hv_t a_cur = hf::ld_wmma_hv(&s_w_warp[0][l16][0], whi);
            if constexpr (SW_SLOTS == 1) asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
            hf::wmma_hv_t a_cur = hf::mma_a_to_wmma_hv(a0, a1, a2, a3, lane);
#endif
            int cur = 0;
            for (int kb = 0; kb < n_kb; ++kb) {
                for (int sub = 0; sub < 8; ++sub) {
                    const half* xb = x_ptr_for(kb, sub, false);
                    const half* xl = x_ptr_for(kb, sub, true);
                    const bool has_nxt = (kb + 1 < n_kb) || (sub < 7);
                    if (has_nxt) {
                        const int n_kb_i  = (sub < 7) ? kb : (kb + 1);
                        const int n_sub_i = (sub < 7) ? (sub + 1) : 0;
                        const half* nxb = x_ptr_for(n_kb_i, n_sub_i, false);
                        const half* nxl = x_ptr_for(n_kb_i, n_sub_i, true);
                        const hf::wmma_hv_t b_nxt = hf::ld_wmma_hv((NM == 1) ? nxl : nxb, whi);
                        uint32_t nu0 = 0u, nu1 = 0u;
                        if (rem_fetch > 0) {
#if NC_EXL3_HAS_RAW_BUF_LOAD
                            nu0 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, off0, wp_soff);
                            nu1 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, off1, wp_soff);
                            wp_soff += nc_exl3_fetch_step<NB_OUTER>(kt_stride_b, rem_fetch);
#else
                            nu0 = nc_exl3_ld_weight_global<NT>(wp + off0);
                            nu1 = nc_exl3_ld_weight_global<NT>(wp + off1);
                            wp += nc_exl3_fetch_step<NB_OUTER>(kt_stride, rem_fetch);
#endif
                            --rem_fetch;
                        }
                        const int nxt = cur ^ 1;
                        uint32_t na0, na1, na2, na3;
                        nc_dq8_15bit_from_2u32(u0, u1, sh, na0, na1, na2, na3);
                        u0 = nu0; u1 = nu1;
#if defined(NEFON_HIP_WMMA_GFX11)
                        if constexpr (SW_SLOTS == 2) {
                            store_sw(nxt, na0, na1, na2, na3);
                            wmma_from_ahv(a_cur, b_cur, xb, xl);
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                            a_cur = hf::ld_wmma_hv(&s_w_warp[nxt][l16][0], whi);
                        } else {
                            wmma_from_ahv(a_cur, b_cur, xb, xl);
                            store_sw(0, na0, na1, na2, na3);
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                            a_cur = hf::ld_wmma_hv(&s_w_warp[0][l16][0], whi);
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        }
#else
                        wmma_from_ahv(a_cur, b_cur, xb, xl);
                        a_cur = hf::mma_a_to_wmma_hv(na0, na1, na2, na3, lane);
#endif
                        b_cur = b_nxt;
                        cur = nxt;
                    } else {
                        wmma_from_ahv(a_cur, b_cur, xb, xl);
                    }
                }
            }
            return;
        } else {
            // Software-pipelined 2.5 bpw (71.9% of Core-v6 experts):
        //   - Keeps DqHalfLaneMeta<2> packed in 1 VGPR (p0) to stay off gfx1100 VGPR cliffs.
        //   - 1-deep global prefetch overlaps 4x u32 trellis loads with dequant + WMMA.
        //   - Cross-iteration SW_SLOTS==2 LDS ping-pong eliminates 2x lgkmcnt(0) drains.
        const uint32_t p0 = hf::DqHalfLaneMeta<2>(lane).p0;
        const uint32_t s7 = (p0 >> 10) & 31u;
        const uint32_t s3 = (p0 >> 25) & 31u;
#if NC_EXL3_HAS_RAW_BUF_LOAD
        const nc_exl3_buf_rsrc_t wp_rsrc = nc_exl3_make_buf_rsrc(wp);
        const uint32_t kt_stride_b = static_cast<uint32_t>(kt_stride << 2);
        uint32_t wp_soff = 0u;
        auto fetch_25 = [&](uint32_t soff, uint32_t& a7, uint32_t& b7, uint32_t& a3w, uint32_t& b3w) {
            a7  = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, p0 & 31u, soff);
            b7  = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, (p0 >> 5) & 31u, soff);
            a3w = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, (p0 >> 15) & 31u, soff);
            b3w = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, (p0 >> 20) & 31u, soff);
        };
        uint32_t u0, u1, u2, u3;
        fetch_25(wp_soff, u0, u1, u2, u3);
        wp_soff += kt_stride_b;
        uint32_t pu0 = 0u, pu1 = 0u, pu2 = 0u, pu3 = 0u;
        if (n_kt > 1) {
            fetch_25(wp_soff, pu0, pu1, pu2, pu3);
            wp_soff += kt_stride_b;
        }
#else
        auto fetch_25 = [&](const uint32_t* p, uint32_t& a7, uint32_t& b7, uint32_t& a3w, uint32_t& b3w) {
            a7  = nc_exl3_ld_weight_global<NT>(p + (p0 & 31u));
            b7  = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 5) & 31u));
            a3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 15) & 31u));
            b3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 20) & 31u));
        };
        uint32_t u0, u1, u2, u3;
        fetch_25(wp, u0, u1, u2, u3);
        wp += kt_stride;
        uint32_t pu0 = 0u, pu1 = 0u, pu2 = 0u, pu3 = 0u;
        if (n_kt > 1) {
            fetch_25(wp, pu0, pu1, pu2, pu3);
            wp += kt_stride;
        }
#endif
        int rem_fetch = n_kt - 2;

        uint32_t a0, a1, a2, a3;
        nc_dq8_half_from_regs<2>(u0, u1, u2, u3, s7, s3, a0, a1, a2, a3);
        u0 = pu0; u1 = pu1; u2 = pu2; u3 = pu3;
        const half* xb0 = x_ptr_for(0, 0, false);
        const half* xl0 = x_ptr_for(0, 0, true);
        hf::wmma_hv_t b_cur = hf::ld_wmma_hv((NM == 1) ? xl0 : xb0, whi);
        store_sw(0, a0, a1, a2, a3);
#if defined(NEFON_HIP_WMMA_GFX11)
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        hf::wmma_hv_t a_cur = hf::ld_wmma_hv(&s_w_warp[0][l16][0], whi);
        if constexpr (SW_SLOTS == 1) asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
        hf::wmma_hv_t a_cur = hf::mma_a_to_wmma_hv(a0, a1, a2, a3, lane);
#endif
        int cur = 0;
        for (int kb = 0; kb < n_kb; ++kb) {
            for (int sub = 0; sub < 8; ++sub) {
                const half* xb = x_ptr_for(kb, sub, false);
                const half* xl = x_ptr_for(kb, sub, true);
                const bool has_nxt = (kb + 1 < n_kb) || (sub < 7);
                if (has_nxt) {
                    const int n_kb_i  = (sub < 7) ? kb : (kb + 1);
                    const int n_sub_i = (sub < 7) ? (sub + 1) : 0;
                    const half* nxb = x_ptr_for(n_kb_i, n_sub_i, false);
                    const half* nxl = x_ptr_for(n_kb_i, n_sub_i, true);
                    const hf::wmma_hv_t b_nxt = hf::ld_wmma_hv((NM == 1) ? nxl : nxb, whi);
                    uint32_t nu0 = 0u, nu1 = 0u, nu2 = 0u, nu3 = 0u;
                    if (rem_fetch > 0) {
#if NC_EXL3_HAS_RAW_BUF_LOAD
                        fetch_25(wp_soff, nu0, nu1, nu2, nu3);
                        wp_soff += kt_stride_b;
#else
                        fetch_25(wp, nu0, nu1, nu2, nu3);
                        wp += kt_stride;
#endif
                        --rem_fetch;
                    }
                    const int nxt = cur ^ 1;
                    uint32_t na0, na1, na2, na3;
                    nc_dq8_half_from_regs<2>(u0, u1, u2, u3, s7, s3, na0, na1, na2, na3);
                    u0 = nu0; u1 = nu1; u2 = nu2; u3 = nu3;
#if defined(NEFON_HIP_WMMA_GFX11)
                    if constexpr (SW_SLOTS == 2) {
                        store_sw(nxt, na0, na1, na2, na3);
                        wmma_from_ahv(a_cur, b_cur, xb, xl);
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        a_cur = hf::ld_wmma_hv(&s_w_warp[nxt][l16][0], whi);
                    } else {
                        wmma_from_ahv(a_cur, b_cur, xb, xl);
                        store_sw(0, na0, na1, na2, na3);
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        a_cur = hf::ld_wmma_hv(&s_w_warp[0][l16][0], whi);
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    }
#else
                    wmma_from_ahv(a_cur, b_cur, xb, xl);
                    a_cur = hf::mma_a_to_wmma_hv(na0, na1, na2, na3, lane);
#endif
                    b_cur = b_nxt;
                    cur = nxt;
                } else {
                    wmma_from_ahv(a_cur, b_cur, xb, xl);
                }
            }
        }
        }
        return;
    }

    const hf::Dq5LaneMeta m5(lane);
    const hf::Dq6LaneMeta m6(lane);
    uint32_t a0, a1, a2, a3;
    hf::dq8_mul1_bits_mma_a<K_BITS, NT>(wp, lane, m5, m6, a0, a1, a2, a3);
    wp += kt_stride;
    const half* xb0 = x_ptr_for(0, 0, false);
    const half* xl0 = x_ptr_for(0, 0, true);
    hf::wmma_hv_t b_cur = hf::ld_wmma_hv((NM == 1) ? xl0 : xb0, whi);
    store_sw(0, a0, a1, a2, a3);
#if defined(NEFON_HIP_WMMA_GFX11)
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    hf::wmma_hv_t a_cur = hf::ld_wmma_hv(&s_w_warp[0][l16][0], whi);
    if constexpr (SW_SLOTS == 1) asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
    hf::wmma_hv_t a_cur = hf::mma_a_to_wmma_hv(a0, a1, a2, a3, lane);
#endif
    int cur = 0;
    for (int kb = 0; kb < n_kb; ++kb) {
        for (int sub = 0; sub < 8; ++sub) {
            const half* xb = x_ptr_for(kb, sub, false);
            const half* xl = x_ptr_for(kb, sub, true);
            const bool has_nxt = (kb + 1 < n_kb) || (sub < 7);
            if (has_nxt) {
                const int n_kb_i  = (sub < 7) ? kb : (kb + 1);
                const int n_sub_i = (sub < 7) ? (sub + 1) : 0;
                const half* nxb = x_ptr_for(n_kb_i, n_sub_i, false);
                const half* nxl = x_ptr_for(n_kb_i, n_sub_i, true);
                const hf::wmma_hv_t b_nxt = hf::ld_wmma_hv((NM == 1) ? nxl : nxb, whi);
                const int nxt = cur ^ 1;
                uint32_t na0, na1, na2, na3;
                hf::dq8_mul1_bits_mma_a<K_BITS, NT>(wp, lane, m5, m6, na0, na1, na2, na3);
                wp += kt_stride;
#if defined(NEFON_HIP_WMMA_GFX11)
                if constexpr (SW_SLOTS == 2) {
                    store_sw(nxt, na0, na1, na2, na3);
                    wmma_from_ahv(a_cur, b_cur, xb, xl);
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    a_cur = hf::ld_wmma_hv(&s_w_warp[nxt][l16][0], whi);
                } else {
                    wmma_from_ahv(a_cur, b_cur, xb, xl);
                    store_sw(0, na0, na1, na2, na3);
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    a_cur = hf::ld_wmma_hv(&s_w_warp[0][l16][0], whi);
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                }
#else
                wmma_from_ahv(a_cur, b_cur, xb, xl);
                a_cur = hf::mma_a_to_wmma_hv(na0, na1, na2, na3, lane);
#endif
                b_cur = b_nxt;
                cur = nxt;
            } else {
                wmma_from_ahv(a_cur, b_cur, xb, xl);
            }
        }
    }
}
#else
// Portable CUDA Tensor-Core MMA (m16n8k16) loop for 8/16 warps x 1 N-tile, up to 64 tokens (NM8 = 1..8 x 8-token MMA!).
template <int K_BITS, int NM8, bool NT, bool VARA2 = true>
static __device__ __forceinline__ void nc_exl3_cuda_mma16_tile_loop_1n(
    const uint32_t* __restrict__ trellis_u32,
    const half* __restrict__ tile_x,
    int cnt,
    int n_tiles,
    int nt,
    int k_start,
    int k_end,
    int lane,
    float d0[NM8], float d1[NM8], float d2[NM8], float d3[NM8],
    size_t row_stride_half = 128ULL,
    size_t kb_stride_override = 0ULL)
{
    if (k_start >= k_end) return;
    constexpr int TILE_U32 = hf::exl3_tile_u32(K_BITS);
    const size_t kt_stride = static_cast<size_t>(n_tiles) * static_cast<size_t>(TILE_U32);
    const uint32_t* wp = trellis_u32 + (static_cast<size_t>(k_start) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt)) * static_cast<size_t>(TILE_U32);
    const size_t kb_stride_u32 = (kb_stride_override != 0ULL) ? (kb_stride_override >> 1) : (static_cast<size_t>(cnt) * 64ULL);
    const int n_kb = (k_end - k_start) >> 3;
    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int k_off0   = tid_in_g * 2;

    const uint32_t* x_ptrs[NM8];
    bool valid_r[NM8];
#pragma unroll
    for (int mb = 0; mb < NM8; ++mb) {
        const int r = mb * 8 + group_id;
        valid_r[mb] = (r < cnt);
        x_ptrs[mb]  = valid_r[mb] ? reinterpret_cast<const uint32_t*>(tile_x + static_cast<size_t>(r) * row_stride_half + k_off0) : nullptr;
    }

    const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
    const uint32_t i_hi = (i_lo + 15u) & 15u;
    const uint32_t sh   = (lane & 1) ? 0u : 16u;
    const hf::Dq5LaneMeta m5(lane);
    const hf::Dq6LaneMeta m6(lane);
    for (int kb = 0; kb < n_kb; ++kb) {
        const size_t kb_u32 = static_cast<size_t>(kb) * kb_stride_u32;
        for (int sub = 0; sub < 8; ++sub) {
            uint32_t a0, a1, a2, a3;
            if constexpr (K_BITS == 2 && VARA2) {
                nc_dq8_2bit_vara<NT>(wp, i_lo, i_hi, sh, a0, a1, a2, a3);
            } else {
                hf::dq8_mul1_bits_mma_a<K_BITS, NT>(wp, lane, m5, m6, a0, a1, a2, a3);
            }
#pragma unroll
            for (int mb = 0; mb < NM8; ++mb) {
                const uint32_t b0 = valid_r[mb] ? __ldg(x_ptrs[mb] + kb_u32 + (sub << 3))     : 0u;
                const uint32_t b1 = valid_r[mb] ? __ldg(x_ptrs[mb] + kb_u32 + (sub << 3) + 4) : 0u;
                hf::mma_m16n8k16_f32_f16(d0[mb], d1[mb], d2[mb], d3[mb], a0, a1, a2, a3, b0, b1);
            }
            wp += kt_stride;
        }
    }
}
#endif

// ============================================================================
// W17-1: Double-Buffered XOR-Swizzled Shared-LDS MoE Prefill Kernels (gfx11/gfx12)
//   - Ported from 108.5-TF gemm_trellis_prefill.cu (exl3_prefill_gemm_hip_db_kernel)!
//   - BM in {64, 128}, BN = 128, BK = 32, STRIDE_K = 32 (XOR-swizzled 1-way bank-conflict-free!)
//   - LDS = 32,768 B exact (BM=128: A[2][128][32]+B[2][128][32] = 32 KiB; ep[64][128] = 32 KiB)
//   - Shared s_X eliminates 8x redundant global activation loads across the 8 warps!
//   - Each warp computes BM_TILES x 4 = 4 (BM=64) or 8 (BM=128) WMMAs per k16 step (2x-8x AI!)
//   - 2-DWORD global loads for BOTH K_BITS=25 (4->2) & K_BITS=3 (3->2) + zero-FP-FMA centered decode!
//   - Single local-scope nc_cta_lds_barrier() per BK=32 (0 buffer_gl0_inv, 0 lgkmcnt(0) drains!)
//   - W1: coalesced uint2 writes; W2: coalesced float4 writes to partials (eliminates scalar scatter!)
// ============================================================================
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
// Row geometry per CTA. A row block is what one accumulator column set covers.
//   BM=64 : 1 x 64 rows,  8 warps, 24 KiB LDS (5 CTAs/WGP = 10 waves/SIMD at <= 144 VGPRs)
//   BM=128: 2 x 64 rows,  8 warps, 32 KiB LDS (4 CTAs/WGP =  8 waves/SIMD at <= 192 VGPRs)
//   BM=256: 2 x 128 rows, 16 warps, 48 KiB LDS (2 CTAs/WGP = 8 waves/SIMD at <= 192 VGPRs);
//           the blocks are two adjacent TILE_M=128 plan tiles of the same expert.
template <int BM>
struct Exl3MoeDbGeom {
    static_assert(BM == 64 || BM == 128 || BM == 256, "BM must be 64, 128 or 256");
    static constexpr int WARPS      = (BM == 256) ? 16 : 8;
    static constexpr int BLOCK_ROWS = WARPS * 8;
    static constexpr int BLOCKS     = BM / BLOCK_ROWS;
    // Rows staged at once for the WHT epilogue (512 B per FP32 row); more phases keep it from
    // growing LDS beyond the GEMM buffers.
    static constexpr int EP_ROWS    = (BM == 64) ? 32 : 64;
    static constexpr int EP_WARPS   = EP_ROWS / 8;
    static constexpr int EP_PHASES  = WARPS / EP_WARPS;
};

template <int BM>
struct Exl3MoeDbRows {
    const half* src[Exl3MoeDbGeom<BM>::BLOCKS];     // row 0 of the block at the first K-block
    int         n[Exl3MoeDbGeom<BM>::BLOCKS];       // valid rows (may be <= 0 or > BLOCK_ROWS)
    ptrdiff_t   kb_stride[Exl3MoeDbGeom<BM>::BLOCKS]; // halves between K-blocks
};

// Blocks of one plan entry whose layout is [kb][cnt][128]; tile1/cnt1 only matter for BM=256.
template <int BM>
static __device__ __forceinline__ Exl3MoeDbRows<BM> nc_exl3_db_rows(
    const half* tile0, int cnt0, const half* tile1, int cnt1)
{
    Exl3MoeDbRows<BM> r;
#pragma unroll
    for (int mi = 0; mi < Exl3MoeDbGeom<BM>::BLOCKS; ++mi) {
        if constexpr (BM == 256) {
            r.src[mi] = mi ? tile1 : tile0;
            r.n[mi]   = mi ? cnt1 : cnt0;
        } else {
            r.src[mi] = (mi * 64 < cnt0) ? (tile0 + static_cast<size_t>(mi) * 64ULL * 128ULL) : tile0;
            r.n[mi]   = cnt0 - mi * 64;
        }
        r.kb_stride[mi] = static_cast<ptrdiff_t>((BM == 256 && mi) ? cnt1 : cnt0) * 128;
    }
    return r;
}

static __device__ __forceinline__ void nc_exl3_db_sched_fence() {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
    __builtin_amdgcn_sched_barrier(0);
#endif
}

// A register with unspecified contents (no instruction, no undefined behaviour).
template <typename T>
static __device__ __forceinline__ T nc_exl3_undef_reg() {
#if defined(__HIP_DEVICE_COMPILE__)
    T v;
    __asm__("" : "=v"(v));
    return v;
#else
    return T{};
#endif
}

// atomicAdd for plain (coarse-grained) VRAM: global_atomic_add_f32 instead of the CAS loop that
// atomicAdd has to emit for memory of unknown kind.
static __device__ __forceinline__ void nc_exl3_atomic_add_vram(float* p, float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    (void)unsafeAtomicAdd(p, v);
#else
    (void)atomicAdd(p, v);
#endif
}

// Value of lane src (wave-uniform) as a scalar.
template <typename T>
static __device__ __forceinline__ T nc_exl3_readlane(T v, int src) {
    static_assert(sizeof(T) == 4, "32-bit values only");
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(T, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), src));
#else
    return __shfl_sync(0xFFFFFFFFu, v, src);
#endif
}

// Strip balancing (STRIP_BAL kernels). By default a warp owns one 16-row strip and all 4 of its
// N-tiles, so a partially filled tail block leaves warps idle:
//   - BM=64/128 (64-row block, 4 warp_m): swap axes for 1..3 strips (1..48 rows); each warp owns
//     ni = warp_m and all valid strips (wacc[LB][0..2]).
//   - BM=256 (128-row tail block, 8 warp_m): swap axes for 1..6 strips (1..96 rows); each warp owns
//     ni = warp_m & 3 and half of the strips s = (warp_m >> 2) + 2*k (wacc[LB][0..2]).
// Each accumulator still sees the same A row x B column products in the same K order, so results are
// bit-identical; weights are still read and decoded once. Returns the strip count of a block to swap,
// or 0 to keep the default mapping.
static __host__ __device__ __forceinline__ int nc_exl3_db_swap_strips(int n_rows, int block_rows = 64) {
    const int max_swap = (block_rows == 128) ? 96 : 48;
    return (n_rows > 0 && n_rows <= max_swap) ? ((n_rows + 15) >> 4) : 0;
}

template <int K_BITS, int BM, bool NT, bool BIAS_FREE, bool STRIP_BAL = false, bool NB_OUTER = false>
static __device__ __forceinline__ void nc_exl3_moe_db_gemm_core(
    const Exl3MoeDbRows<BM>& rows,        // per row block: source, valid rows, K-block stride
    const uint32_t* __restrict__ trellis_u32,
    int n_tiles_total,
    int nt_base,
    int kb_start,
    int kb_end,
    int tid, int warp_id, int lane_id,
    half (&s_A)[2][BM][32],
    half (&s_B)[2][128][32],
    hf::wmma_fv8_t wacc[Exl3MoeDbGeom<BM>::BLOCKS][4],
    float a_sum[Exl3MoeDbGeom<BM>::BLOCKS], int k_tiles_total)
{
    using Geom = Exl3MoeDbGeom<BM>;
    const int n_kb = kb_end - kb_start;
    if (n_kb <= 0) return;

    constexpr int BK = 32;
    constexpr int BM_TILES = Geom::BLOCKS;
    constexpr int STRIP    = Geom::BLOCK_ROWS;
    // BM=256: 16 warps cover the 8 x 2 (128 N x 32 K) weight tiles, so each warp decodes one tile
    // per K-step instead of two.
    constexpr bool ONE_KT  = (Geom::WARPS == 16);
    constexpr int TILE_U32 = hf::exl3_tile_u32(K_BITS);
    constexpr bool USE_BF = BIAS_FREE && (K_BITS == 2 || K_BITS == 15 || K_BITS == 25 || K_BITS == 3 || K_BITS == 4);
    static_assert(!ONE_KT || USE_BF, "BM=256 supports the bias-free bit widths only");

    const int warp_m   = warp_id >> 1; // 0..3 (0..7 for BM=256)
    const int warp_n   = warp_id & 1;  // 0..1
    const int dq_n     = warp_id & 7;  // decoded N-tile
    const int dq_k     = ONE_KT ? (warp_id >> 3) : 0; // decoded K-tile (BM=256)
    const int l16      = lane_id & 15;
    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;

    const hf::Dq3LaneMeta m3(lane_id);
    const hf::Dq5LaneMeta m5(lane_id);
    const hf::Dq6LaneMeta m6(lane_id);
    constexpr int HALF_KA = (K_BITS == 15) ? 1 : ((K_BITS == 35) ? 3 : 2);
    const hf::DqHalfLaneMeta<HALF_KA> mh(lane_id);
    constexpr int BF_BITS = (K_BITS == 2 || K_BITS == 15 || K_BITS == 25 || K_BITS == 3 || K_BITS == 4) ? K_BITS : 2;
    const hf::BiasFreeLanePlan<BF_BITS> bf_pl = hf::make_biasfree_lane_plan<BF_BITS>(lane_id);
    (void)m3; (void)m5; (void)m6; (void)mh; (void)bf_pl;

    const int bn0    = dq_n * 16 + group_id;
    const int bn1    = bn0 + 8;
    const int k_in8  = tid_in_g * 2;
    const int b_col0 = nc_exl3_db_col_swz(bn0, dq_k * 2 + 0) + k_in8;
    const int b_col1 = nc_exl3_db_col_swz(bn0, dq_k * 2 + 1) + k_in8;
    const int b_col2 = nc_exl3_db_col_swz(bn0, 2) + k_in8;
    const int b_col3 = nc_exl3_db_col_swz(bn0, 3) + k_in8;

    static_assert(!NB_OUTER || K_BITS == 2 || K_BITS == 15);
    size_t kt_stride_u32 = NB_OUTER ? TILE_U32 : static_cast<size_t>(n_tiles_total) * TILE_U32;
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (NB_OUTER) {
        // Keep per-width strides local to this entry, like tid_opaque in the caller.
        uint32_t stride = TILE_U32;
        __asm__ volatile("" : "+s"(stride));
        kt_stride_u32 = stride;
    }
#endif
    const size_t kt_stride_2 = kt_stride_u32 << 1;
    // nt_base is 8*nb. Each of the kb_start preceding granules spans 64 tiles.
    const uint32_t* tp_col = trellis_u32 + (NB_OUTER
        ? (static_cast<size_t>(nt_base) * k_tiles_total + static_cast<size_t>(kb_start) * 64
           + dq_n * 8 + dq_k) * TILE_U32
        : nc_exl3_tile_u32_offset<false>((kb_start << 3) + dq_k, nt_base + dq_n,
                                          n_tiles_total, k_tiles_total, TILE_U32));
#if NC_EXL3_HAS_RAW_BUF_LOAD
    const nc_exl3_buf_rsrc_t tp_rsrc = nc_exl3_make_buf_rsrc(tp_col);
    const uint32_t kt_stride_b   = static_cast<uint32_t>(kt_stride_u32 << 2);
    const uint32_t kt_stride_2_b = static_cast<uint32_t>(kt_stride_2 << 2);
#endif

    const int r0_a  = tid >> 2;  // 0..63 (0..127 for BM=256)
    const int c_a8  = tid & 3;   // 0..3
    const int c_a   = c_a8 << 3; // 0, 8, 16, 24
    const int a_swz = nc_exl3_db_col_swz(r0_a, c_a8);

    bool v_a[BM_TILES];
    const half* a_ptr[BM_TILES];
#pragma unroll
    for (int mi = 0; mi < BM_TILES; ++mi) {
        v_a[mi] = (r0_a < rows.n[mi]);
        a_ptr[mi] = rows.src[mi] + (v_a[mi] ? (static_cast<size_t>(r0_a) * 128ULL + c_a) : 0ULL);
    }

    auto prefetch_2tile = [&](const uint32_t* tp, uint32_t soff,
                              uint32_t& bw0, uint32_t& bw1,
                              uint32_t& c00, uint32_t& c01, uint32_t& c02,
                              uint32_t& c10, uint32_t& c11, uint32_t& c12) {
#if NC_EXL3_HAS_RAW_BUF_LOAD
        (void)tp;
        if constexpr (ONE_KT) {
            uint32_t d2 = 0u, d3 = 0u;
            (void)c00; (void)c01; (void)c02; (void)c10; (void)c11; (void)c12;
            nc_exl3_bf_prefetch_1tile_rsrc<BF_BITS, NT>(tp_rsrc, soff, lane_id, bf_pl, bw0, bw1, d2, d3);
        } else if constexpr (USE_BF) {
            (void)c02; (void)c10; (void)c11; (void)c12;
            nc_exl3_bf_prefetch_2tile_rsrc<BF_BITS, NT>(tp_rsrc, soff, kt_stride_b, lane_id, bf_pl, bw0, bw1, c00, c01);
        } else if constexpr (K_BITS == 2) {
            const uint32_t soff1 = soff + kt_stride_b;
            bw0 = (lane_id < 16) ? nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, static_cast<uint32_t>(lane_id), soff)  : 0u;
            bw1 = (lane_id < 16) ? nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, static_cast<uint32_t>(lane_id), soff1) : 0u;
        } else if constexpr (K_BITS == 3) {
            const uint32_t soff1 = soff + kt_stride_b;
            c00 = nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, m3.idx0, soff);  c01 = nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, m3.idx1, soff);  c02 = nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, m3.idx2, soff);
            c10 = nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, m3.idx0, soff1); c11 = nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, m3.idx1, soff1); c12 = nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, m3.idx2, soff1);
        } else if constexpr (K_BITS == 4) {
            const uint32_t soff1 = soff + kt_stride_b;
            bw0 = nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, static_cast<uint32_t>(lane_id), soff);
            bw1 = nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, static_cast<uint32_t>(lane_id), soff1);
        } else if constexpr (K_BITS == 25 || K_BITS == 15 || K_BITS == 35) {
            const uint32_t soff1 = soff + kt_stride_b;
            const uint32_t lo7 = mh.p0 & 31u;
            const uint32_t hi7 = (mh.p0 >> 5) & 31u;
            const uint32_t lo3 = (mh.p0 >> 15) & 31u;
            const uint32_t hi3 = (mh.p0 >> 20) & 31u;
            bw0 = nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, lo7, soff);  bw1 = nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, hi7, soff);
            c00 = nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, lo3, soff);  c01 = nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, hi3, soff);
            c02 = nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, lo7, soff1); c10 = nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, hi7, soff1);
            c11 = nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, lo3, soff1); c12 = nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, hi3, soff1);
        } else {
            (void)soff; (void)bw0; (void)bw1; (void)c00; (void)c01; (void)c02; (void)c10; (void)c11; (void)c12;
        }
#else
        (void)soff;
        if constexpr (ONE_KT) {
            uint32_t d2 = 0u, d3 = 0u;
            (void)c00; (void)c01; (void)c02; (void)c10; (void)c11; (void)c12;
            nc_exl3_bf_prefetch_1tile<BF_BITS, NT>(tp, lane_id, bf_pl, bw0, bw1, d2, d3);
        } else if constexpr (USE_BF) {
            (void)c02; (void)c10; (void)c11; (void)c12;
            nc_exl3_bf_prefetch_2tile<BF_BITS, NT>(tp, kt_stride_u32, lane_id, bf_pl, bw0, bw1, c00, c01);
        } else if constexpr (K_BITS == 2) {
            bw0 = (lane_id < 16) ? nc_exl3_ld_weight_global<NT>(tp + 0 * kt_stride_u32 + lane_id) : 0u;
            bw1 = (lane_id < 16) ? nc_exl3_ld_weight_global<NT>(tp + 1 * kt_stride_u32 + lane_id) : 0u;
        } else if constexpr (K_BITS == 3) {
            const uint32_t* tp1 = tp + kt_stride_u32;
            c00 = nc_exl3_ld_weight_global<NT>(tp  + m3.idx0); c01 = nc_exl3_ld_weight_global<NT>(tp  + m3.idx1); c02 = nc_exl3_ld_weight_global<NT>(tp  + m3.idx2);
            c10 = nc_exl3_ld_weight_global<NT>(tp1 + m3.idx0); c11 = nc_exl3_ld_weight_global<NT>(tp1 + m3.idx1); c12 = nc_exl3_ld_weight_global<NT>(tp1 + m3.idx2);
        } else if constexpr (K_BITS == 4) {
            bw0 = nc_exl3_ld_weight_global<NT>(tp + 0 * kt_stride_u32 + lane_id);
            bw1 = nc_exl3_ld_weight_global<NT>(tp + 1 * kt_stride_u32 + lane_id);
        } else if constexpr (K_BITS == 25 || K_BITS == 15 || K_BITS == 35) {
            const uint32_t* tp1 = tp + kt_stride_u32;
            const uint32_t lo7 = mh.p0 & 31u;
            const uint32_t hi7 = (mh.p0 >> 5) & 31u;
            const uint32_t lo3 = (mh.p0 >> 15) & 31u;
            const uint32_t hi3 = (mh.p0 >> 20) & 31u;
            bw0 = nc_exl3_ld_weight_global<NT>(tp  + lo7); bw1 = nc_exl3_ld_weight_global<NT>(tp  + hi7);
            c00 = nc_exl3_ld_weight_global<NT>(tp  + lo3); c01 = nc_exl3_ld_weight_global<NT>(tp  + hi3);
            c02 = nc_exl3_ld_weight_global<NT>(tp1 + lo7); c10 = nc_exl3_ld_weight_global<NT>(tp1 + hi7);
            c11 = nc_exl3_ld_weight_global<NT>(tp1 + lo3); c12 = nc_exl3_ld_weight_global<NT>(tp1 + hi3);
        } else {
            (void)tp; (void)bw0; (void)bw1; (void)c00; (void)c01; (void)c02; (void)c10; (void)c11; (void)c12;
        }
#endif
    };

    auto dequant_store_b = [&](int buf, const uint32_t* tp_base,
                               uint32_t bw0, uint32_t bw1,
                               uint32_t c00, uint32_t c01, uint32_t c02,
                               uint32_t c10, uint32_t c11, uint32_t c12) {
        uint32_t a0, a1, a2, a3;
        if constexpr (USE_BF) {
            (void)tp_base; (void)c02; (void)c10; (void)c11; (void)c12;
            if constexpr (K_BITS == 15 || K_BITS == 25 || K_BITS == 3) {
                nc_exl3_bf_decode_1tile<BF_BITS>(bw0, bw1, lane_id, bf_pl, a0, a1, a2, a3);
            } else {
                nc_exl3_bf_decode_1tile<BF_BITS>(bw0, 0u, lane_id, bf_pl, a0, a1, a2, a3);
            }
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col1]) = a3;
            if constexpr (ONE_KT) { (void)c00; (void)c01; return; }
            if constexpr (K_BITS == 15 || K_BITS == 25 || K_BITS == 3) {
                nc_exl3_bf_decode_1tile<BF_BITS>(c00, c01, lane_id, bf_pl, a0, a1, a2, a3);
            } else {
                nc_exl3_bf_decode_1tile<BF_BITS>(bw1, 0u, lane_id, bf_pl, a0, a1, a2, a3);
            }
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col3]) = a3;
        } else if constexpr (K_BITS == 2) {
            (void)tp_base; (void)c00; (void)c01; (void)c02; (void)c10; (void)c11; (void)c12;
            hf::dq8_mul1_2bit_reg_mma_a(bw0, lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col1]) = a3;
            hf::dq8_mul1_2bit_reg_mma_a(bw1, lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col3]) = a3;
        } else if constexpr (K_BITS == 3) {
            (void)tp_base; (void)bw0; (void)bw1;
            nc_dq8_3bit_from_regs(c00, c01, c02, m3.sh, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col1]) = a3;
            nc_dq8_3bit_from_regs(c10, c11, c12, m3.sh, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col3]) = a3;
        } else if constexpr (K_BITS == 4) {
            (void)tp_base; (void)c00; (void)c01; (void)c02; (void)c10; (void)c11; (void)c12;
            hf::dq8_mul1_4bit_reg_mma_a(bw0, lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col1]) = a3;
            hf::dq8_mul1_4bit_reg_mma_a(bw1, lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col3]) = a3;
        } else if constexpr (K_BITS == 25 || K_BITS == 15 || K_BITS == 35) {
            (void)tp_base;
            const uint32_t s7 = (mh.p0 >> 10) & 31u;
            const uint32_t s3 = (mh.p0 >> 25) & 31u;
            nc_dq8_half_from_regs<HALF_KA>(bw0, bw1, c00, c01, s7, s3, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col1]) = a3;
            nc_dq8_half_from_regs<HALF_KA>(c02, c10, c11, c12, s7, s3, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col3]) = a3;
        } else {
            (void)bw0; (void)bw1; (void)c00; (void)c01; (void)c02; (void)c10; (void)c11; (void)c12;
            hf::dq8_mul1_bits_mma_a<K_BITS, NT>(tp_base, lane_id, m5, m6, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col1]) = a3;
            hf::dq8_mul1_bits_mma_a<K_BITS, NT>(tp_base + kt_stride_u32, lane_id, m5, m6, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col3]) = a3;
        }
    };

    // W40-C4: Double-buffer a_reg + b_reg with compile-time ping-pong (step += 2) so Stage D
    // (global loads for step+2) has ZERO WAR hazard with Stage C (LDS stores of step+1) and
    // hoists cleanly ABOVE Stage B (ks=0 WMMA), eliminating the mid-step wwSSSSGGGG stall
    // without dynamic array indexing or back-edge register-copy waits.
    using ARow = uint32_t __attribute__((ext_vector_type(4)));
    struct NcDbBRegs {
        uint32_t bw0 = 0u, bw1 = 0u, c00 = 0u, c01 = 0u, c02 = 0u, c10 = 0u, c11 = 0u, c12 = 0u;
    };
    ARow a_reg0[BM_TILES], a_reg1[BM_TILES];
    NcDbBRegs b_reg0, b_reg1;
    const int n_steps = n_kb * 4;

    // Prologue: load & dequant (kb_rel = 0, step = 0) into buf = 0
    {
#pragma unroll
        for (int mi = 0; mi < BM_TILES; ++mi) {
            uint4 av = make_uint4(0u, 0u, 0u, 0u);
            if (v_a[mi]) av = *reinterpret_cast<const uint4*>(a_ptr[mi]);
            *reinterpret_cast<uint4*>(&s_A[0][mi * STRIP + r0_a][a_swz]) = av;
            if constexpr (USE_BF) a_sum[mi] = nc_exl3_sum_u4_f16(av, a_sum[mi]);
        }
        prefetch_2tile(tp_col, 0u,
                       b_reg0.bw0, b_reg0.bw1, b_reg0.c00, b_reg0.c01,
                       b_reg0.c02, b_reg0.c10, b_reg0.c11, b_reg0.c12);
        dequant_store_b(0, tp_col,
                        b_reg0.bw0, b_reg0.bw1, b_reg0.c00, b_reg0.c01,
                        b_reg0.c02, b_reg0.c10, b_reg0.c11, b_reg0.c12);
    }
    nc_cta_lds_barrier();

    const int ar0 = warp_m * 16 + l16;
    const int br0 = warp_n * 64 + l16;

    // W17-1/W17-2: Single-step runtime buf^=1 loop + FULL_M fast-path + sched_barrier(0)
    // (eliminates LLVM 4x-unroll live-range blowup, cuts code size 4x, keeps BM=128 at 0/0 spills
    // and <= 192 VGPRs for max WGP occupancy on gfx1100!).
    //
    // W18-2: NACT = number of 64-row tiles whose 16-row strip for THIS warp holds real tokens.
    // Partial tiles used to run WMMA on all BM rows; now padding strips only stage A/B, so WMMA
    // work follows ceil(cnt / 16) instead of ceil(cnt / 64). Padding rows are never read back.
    auto wmma_ks = [&]<int NACT>(int cur, int ks) {
        if constexpr (NACT > 0) {
            hf::wmma_hv_t fa[NACT];
#pragma unroll
            for (int mi = 0; mi < NACT; ++mi) {
                fa[mi] = nc_ld_wmma_hv_swz(&s_A[cur][mi * STRIP + ar0][0], l16, ks);
            }
            hf::wmma_hv_t fb[4];
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                fb[ni] = nc_ld_wmma_hv_swz(&s_B[cur][br0 + ni * 16][0], l16, ks);
            }
            wacc[0][0] = nc_wmma_f16_f32_db_bank_free<0, 0>(fa[0], fb[0], wacc[0][0]);
            if constexpr (NACT > 1) wacc[1][0] = nc_wmma_f16_f32_db_bank_free<1, 0>(fa[1], fb[0], wacc[1][0]);
            wacc[0][1] = nc_wmma_f16_f32_db_bank_free<0, 1>(fa[0], fb[1], wacc[0][1]);
            if constexpr (NACT > 1) wacc[1][1] = nc_wmma_f16_f32_db_bank_free<1, 1>(fa[1], fb[1], wacc[1][1]);
            wacc[0][2] = nc_wmma_f16_f32_db_bank_free<0, 2>(fa[0], fb[2], wacc[0][2]);
            if constexpr (NACT > 1) wacc[1][2] = nc_wmma_f16_f32_db_bank_free<1, 2>(fa[1], fb[2], wacc[1][2]);
            wacc[0][3] = nc_wmma_f16_f32_db_bank_free<0, 3>(fa[0], fb[3], wacc[0][3]);
            if constexpr (NACT > 1) wacc[1][3] = nc_wmma_f16_f32_db_bank_free<1, 3>(fa[1], fb[3], wacc[1][3]);
        }
    };
    int n_act = 0;
#pragma unroll
    for (int mi = 0; mi < BM_TILES; ++mi) {
        if (warp_m * 16 < rows.n[mi]) n_act = mi + 1;
    }
#if defined(__HIP_DEVICE_COMPILE__)
    n_act = __builtin_amdgcn_readfirstlane(n_act); // warp-uniform: keeps this a scalar branch
#endif
    auto wmma_dyn = [&](int cur, int ks) {
        if (n_act == BM_TILES) wmma_ks.template operator()<BM_TILES>(cur, ks);
        else                   wmma_ks.template operator()<BM_TILES - 1>(cur, ks);
    };
    // Strip-balanced K-step: full blocks as usual, then the xs_n (1..3) strips of the last block
    // against this warp's own N-tile. A single runtime-scalar loop (readfirstlane xs_n) avoids 3x
    // loop-copy I-cache bloat, and sched fences keep fa/fb, fbx/fx, and peeled ks=0/ks=1 operand
    // live ranges disjoint so VGPRs stay near the default <= 160 level (4 CTAs/WGP on gfx1100).
    auto wmma_ks_bal = [&](int xs_n, int cur, int ks) {
        constexpr int LB = BM_TILES - 1;
        if constexpr (LB > 0) {
            const hf::wmma_hv_t fa = nc_ld_wmma_hv_swz(&s_A[cur][ar0][0], l16, ks);
            hf::wmma_hv_t fb[4];
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                fb[ni] = nc_ld_wmma_hv_swz(&s_B[cur][br0 + ni * 16][0], l16, ks);
            }
            wacc[0][0] = nc_wmma_f16_f32_db_bank_free<0, 0>(fa, fb[0], wacc[0][0]);
            wacc[0][1] = nc_wmma_f16_f32_db_bank_free<0, 1>(fa, fb[1], wacc[0][1]);
            wacc[0][2] = nc_wmma_f16_f32_db_bank_free<0, 2>(fa, fb[2], wacc[0][2]);
            wacc[0][3] = nc_wmma_f16_f32_db_bank_free<0, 3>(fa, fb[3], wacc[0][3]);
            nc_exl3_db_sched_fence();
        }
        if constexpr (BM == 256) {
            // 16 warps have warp_m in 0..7: (warp_m & 3) selects the N-tile, (warp_m >> 2) splits
            // xs_n (1..6) extra 16-row strips across the two 4-warp halves (s = s0, s0+2, s0+4).
            int s0 = warp_m >> 2;
#if defined(__HIP_DEVICE_COMPILE__)
            s0 = __builtin_amdgcn_readfirstlane(s0);
#endif
            if (s0 < xs_n) {
                const hf::wmma_hv_t fbx = nc_ld_wmma_hv_swz(&s_B[cur][br0 + (warp_m & 3) * 16][0], l16, ks);
                hf::wmma_hv_t fx[2];
                fx[0] = nc_ld_wmma_hv_swz(&s_A[cur][LB * STRIP + s0 * 16 + l16][0], l16, ks);
                if (s0 + 2 < xs_n) fx[1] = nc_ld_wmma_hv_swz(&s_A[cur][LB * STRIP + (s0 + 2) * 16 + l16][0], l16, ks);
                wacc[LB][0] = nc_wmma_f16_f32_db_bank_free<LB, 0, 0, 0>(fx[0], fbx, wacc[LB][0]);
                if (s0 + 2 < xs_n) {
                    if (s0 + 4 < xs_n) fx[0] = nc_ld_wmma_hv_swz(&s_A[cur][LB * STRIP + (s0 + 4) * 16 + l16][0], l16, ks);
                    wacc[LB][1] = nc_wmma_f16_f32_db_bank_free<LB, 1, 1, 0>(fx[1], fbx, wacc[LB][1]);
                    if (s0 + 4 < xs_n) wacc[LB][2] = nc_wmma_f16_f32_db_bank_free<LB, 2, 0, 0>(fx[0], fbx, wacc[LB][2]);
                }
            }
        } else {
            const hf::wmma_hv_t fbx = nc_ld_wmma_hv_swz(&s_B[cur][br0 + warp_m * 16][0], l16, ks);
            hf::wmma_hv_t fx[2];
            fx[0] = nc_ld_wmma_hv_swz(&s_A[cur][LB * STRIP + l16][0], l16, ks);
            if (xs_n > 1) fx[1] = nc_ld_wmma_hv_swz(&s_A[cur][LB * STRIP + 16 + l16][0], l16, ks);
            wacc[LB][0] = nc_wmma_f16_f32_db_bank_free<LB, 0, 0, 0>(fx[0], fbx, wacc[LB][0]);
            if (xs_n > 1) {
                if (xs_n > 2) fx[0] = nc_ld_wmma_hv_swz(&s_A[cur][LB * STRIP + 32 + l16][0], l16, ks);
                wacc[LB][1] = nc_wmma_f16_f32_db_bank_free<LB, 1, 1, 0>(fx[1], fbx, wacc[LB][1]);
                if (xs_n > 2) wacc[LB][2] = nc_wmma_f16_f32_db_bank_free<LB, 2, 0, 0>(fx[0], fbx, wacc[LB][2]);
            }
        }
    };
    auto run_loop = [&]<bool FULL_M, int NACT, bool BAL = false>(int xs_n = 0) {
        auto wmma_step = [&](int cur, int ks) {
            if constexpr (BAL) wmma_ks_bal(xs_n, cur, ks);
            else               wmma_ks.template operator()<NACT>(cur, ks);
        };
        const half* ap[BM_TILES];
        const uint32_t* tp_n = tp_col + kt_stride_2;
#if NC_EXL3_HAS_RAW_BUF_LOAD
        uint32_t tp_soff = kt_stride_2_b;
#else
        uint32_t tp_soff = 0u;
#endif
        auto issue_loads = [&](ARow (&a_dst)[BM_TILES], NcDbBRegs& b_dst) {
#pragma unroll
            for (int mi = 0; mi < BM_TILES; ++mi) {
                if (FULL_M || v_a[mi]) a_dst[mi] = *reinterpret_cast<const ARow*>(ap[mi]);
                else a_dst[mi] = nc_exl3_undef_reg<ARow>();
            }
            prefetch_2tile(tp_n, tp_soff,
                           b_dst.bw0, b_dst.bw1, b_dst.c00, b_dst.c01,
                           b_dst.c02, b_dst.c10, b_dst.c11, b_dst.c12);
        };
        auto run_step = [&](int cur, int nxt,
                            const ARow (&a_use)[BM_TILES], const NcDbBRegs& b_use,
                            ARow (&a_ld)[BM_TILES], NcDbBRegs& b_ld,
                            bool do_ld, int s) {
            const uint32_t* tp_store = tp_n;
            if (do_ld) {
                // Stage D (hoisted above Stage B): load step + 2 into disjoint (a_ld, b_ld)
                // while (a_use, b_use) stays intact for Stage C below.
                const bool next_kb = (((s + 2) & 3) == 0);
#pragma unroll
                for (int mi = 0; mi < BM_TILES; ++mi) {
                    const ptrdiff_t adv = next_kb ? (rows.kb_stride[mi] - static_cast<ptrdiff_t>(3 * BK)) : static_cast<ptrdiff_t>(BK);
                    ap[mi] += adv;
                }
                // The last pair to the next granule is 64 - 6 = 58 tiles.
                tp_n += (NB_OUTER && next_kb) ? 29 * kt_stride_2 : kt_stride_2;
#if NC_EXL3_HAS_RAW_BUF_LOAD
                tp_soff += (NB_OUTER && next_kb) ? 29 * kt_stride_2_b : kt_stride_2_b;
#endif
                issue_loads(a_ld, b_ld);
                nc_exl3_db_sched_fence();
            }

            // Stage B: ks = 0 WMMA on cur buffer (step + 2 loads already in flight!)
            wmma_step(cur, 0);
            nc_exl3_db_sched_fence();

            // Stage C: Store A[nxt] (+ row sum) + dequant B[nxt] from (a_use, b_use) (step + 1)
#pragma unroll
            for (int mi = 0; mi < BM_TILES; ++mi) {
                *reinterpret_cast<ARow*>(&s_A[nxt][mi * STRIP + r0_a][a_swz]) = a_use[mi];
                if constexpr (USE_BF) {
                    a_sum[mi] = nc_exl3_sum_u4_f16(__builtin_bit_cast(uint4, a_use[mi]), a_sum[mi]);
#if defined(__HIP_DEVICE_COMPILE__)
                    __asm__ volatile("" : "+v"(a_sum[mi])); // keep the sum ahead of the a_reg reload
#endif
                }
            }
            dequant_store_b(nxt, tp_store,
                            b_use.bw0, b_use.bw1, b_use.c00, b_use.c01,
                            b_use.c02, b_use.c10, b_use.c11, b_use.c12);
            nc_exl3_db_sched_fence();

            // Stage E: ks = 1 WMMA on cur buffer
            wmma_step(cur, 1);
            nc_cta_lds_barrier();
        };

#pragma unroll
        for (int mi = 0; mi < BM_TILES; ++mi) ap[mi] = a_ptr[mi] + BK;
        issue_loads(a_reg0, b_reg0); // step 1 (n_steps >= 4)

        // n_steps = n_kb * 4 is always even and >= 4: ping-pong compile-time (0,1)/(1,0).
        int step = 0;
        for (; step + 2 < n_steps; step += 2) {
            run_step(0, 1, a_reg0, b_reg0, a_reg1, b_reg1, true, step);
            run_step(1, 0, a_reg1, b_reg1, a_reg0, b_reg0, true, step + 1);
        }
        // Final even step (step == n_steps - 2): stores step n_steps - 1 into buf = 1, no further loads.
        run_step(0, 1, a_reg0, b_reg0, a_reg1, b_reg1, false, step);
        if constexpr (BAL) { // peeled final step, see below
            wmma_step(1, 0);
            nc_exl3_db_sched_fence();
            wmma_step(1, 1);
        }
    };
    if constexpr (STRIP_BAL) {
        static_assert(BM == 64 || BM == 128 || BM == 256, "strip balancing covers BM=64, BM=128 and BM=256");
        int xs = nc_exl3_db_swap_strips(rows.n[BM_TILES - 1], STRIP);
        if constexpr (BM == 256) {
            if (rows.n[0] < STRIP) xs = 0;
        }
#if defined(__HIP_DEVICE_COMPILE__)
        xs = __builtin_amdgcn_readfirstlane(xs);
#endif
        if (xs > 0) {
            run_loop.template operator()<false, BM_TILES, true>(xs);
            nc_cta_lds_barrier();
            return;
        }
    }
    // BM=64 tiles are rarely full, so they skip the FULL_M copy of the loop (code size).
    if (BM_TILES > 1 && rows.n[BM_TILES - 1] >= STRIP) {
        if constexpr (BM_TILES > 1) run_loop.template operator()<true, BM_TILES>();
    } else if (n_act == BM_TILES) run_loop.template operator()<false, BM_TILES>();
    else                          run_loop.template operator()<false, BM_TILES - 1>();
    // Peeled final step (n_steps - 1, odd => always lives in buf = 1)
    wmma_dyn(1, 0);
    wmma_dyn(1, 1);
    nc_cta_lds_barrier();
}

template <int BMX>
union alignas(16) Exl3MoeDbSmem {
    struct {
        half A[2][BMX][32];
        half B[2][128][32];
    } gemm;                 // 24 KiB (BMX=64) or 32 KiB (BMX=128)
    struct {
        half A[2][64][32];
        half B[2][128][32];
    } gemm64;               // 24 KiB: BM=0 kernels on tiles with cnt <= 64
    float ep[Exl3MoeDbGeom<BMX>::EP_ROWS][128]; // 16 KiB (BMX=64) or 32 KiB
};
static_assert(sizeof(Exl3MoeDbSmem<64>)  == 24576, "BM=64 must stay at 5 CTAs/WGP");
static_assert(sizeof(Exl3MoeDbSmem<128>) == 32768, "BM=128 must stay at 4 CTAs/WGP");
static_assert(sizeof(Exl3MoeDbSmem<256>) == 49152, "BM=256 must stay at 2 CTAs/WGP");

// Transposes the accumulators of each row block through LDS and calls fn(mi, row, rr, f) for every
// valid row owned by this warp, where f holds this lane's 4 of the 128 columns and rr = row & 7.
// The row loop is not unrolled: 8-16 inlined WHT-128 bodies per kernel overflowed the I-cache.
// STRIP_BAL must match the core that filled wacc (see nc_exl3_db_swap_strips).
template <int BM, bool STRIP_BAL = false, typename Fn>
static __device__ __forceinline__ void nc_exl3_db_epilogue(
    float (&ep)[Exl3MoeDbGeom<BM>::EP_ROWS][128],
    const hf::wmma_fv8_t (&wacc)[Exl3MoeDbGeom<BM>::BLOCKS][4],
    const Exl3MoeDbRows<BM>& rows, int warp_id, int lane_id, Fn&& fn)
{
    using Geom = Exl3MoeDbGeom<BM>;
    const int warp_m   = warp_id >> 1;
    const int warp_n   = warp_id & 1;
    const int l16      = lane_id & 15;
    const int hi       = lane_id >> 4;
    const int my_phase = warp_id / Geom::EP_WARPS;
    const int ep_warp  = warp_id % Geom::EP_WARPS;
    bool first = true;
#pragma unroll
    for (int mi = 0; mi < Geom::BLOCKS; ++mi) {
#pragma unroll
        for (int ph = 0; ph < Geom::EP_PHASES; ++ph) {
            if (ph * Geom::EP_ROWS >= rows.n[mi]) break; // CTA-uniform
            if (!first) nc_cta_lds_barrier();            // previous phase was still reading ep
            first = false;
            bool swapped = false;
            if constexpr (STRIP_BAL) {
                int xs = 0;
                if constexpr (BM == 256) {
                    if (mi == 1 && rows.n[0] >= Geom::BLOCK_ROWS) {
                        xs = nc_exl3_db_swap_strips(rows.n[mi], Geom::BLOCK_ROWS);
                    }
                } else {
                    xs = nc_exl3_db_swap_strips(rows.n[mi], Geom::BLOCK_ROWS);
                }
#if defined(__HIP_DEVICE_COMPILE__)
                xs = __builtin_amdgcn_readfirstlane(xs);
#endif
                swapped = (xs > 0);
                if (swapped) {
                    if constexpr (BM == 256) {
                        const int s0 = warp_m >> 2;
                        const int c  = warp_n * 64 + (warp_m & 3) * 16 + l16;
#pragma unroll
                        for (int k = 0; k < 3; ++k) {
                            const int s = s0 + k * 2;
                            if (s * 16 / Geom::EP_ROWS != ph || s >= xs) continue;
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                ep[s * 16 + hf::wmma_acc_row(i, hi) - ph * Geom::EP_ROWS][c] = wacc[mi][k][i];
                            }
                        }
                    } else {
                        const int c = warp_n * 64 + warp_m * 16 + l16;
#pragma unroll
                        for (int s = 0; s < 3; ++s) {
                            if (s * 16 / Geom::EP_ROWS != ph || s >= xs) continue;
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                ep[s * 16 + hf::wmma_acc_row(i, hi) - ph * Geom::EP_ROWS][c] = wacc[mi][s][i];
                            }
                        }
                    }
                }
            }
            if (!swapped && my_phase == ph) {
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int c = warp_n * 64 + ni * 16 + l16;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int r = warp_m * 16 + hf::wmma_acc_row(i, hi) - ph * Geom::EP_ROWS;
                        ep[r][c] = wacc[mi][ni][i];
                    }
                }
            }
            nc_cta_lds_barrier();
            if (my_phase == ph) {
                int n_mine = min(8, rows.n[mi] - warp_id * 8);
#if defined(__HIP_DEVICE_COMPILE__)
                n_mine = __builtin_amdgcn_readfirstlane(n_mine);
#endif
#pragma unroll 1
                for (int rr = 0; rr < n_mine; ++rr) {
                    fn(mi, warp_id * 8 + rr, rr,
                       *reinterpret_cast<const float4*>(&ep[ep_warp * 8 + rr][lane_id << 2]));
                }
            }
        }
    }
}

// W17-1 Shared-LDS DB W2 Prefill Kernel (BM in {64, 128}, BN = 128, BK = 32, coalesced float4 writes!)
// Processes one plan entry; the kernel below grid-strides over all entries.
// Exl3W2Out selects what the epilogue does with each finished 128-column row.
enum Exl3W2Out : int {
    EXL3_W2_OUT_F32      = 0, // raw pre-WHT FP32 partials
    EXL3_W2_OUT_F16      = 1, // WHT-128 + w2_svh applied, FP16 partials
    EXL3_W2_OUT_F16_NT   = 2, // same, stored non-temporally: written once, read once by the reduce
                              // after all groups, so they must not evict a1_rot/x_rot from the MALL
    EXL3_W2_OUT_ATOMIC_Y = 3  // WHT-128 + w2_svh * topk_w added straight into y (order-dependent)
};
#endif
#endif // NC_POOL_PREFILL

// BM=256 has no combined-bits (mode 0) or non-bias-free kernels; use_bm256 excludes both.
inline void with_bits(int mode, auto bm_tag, auto&& launch) {
    constexpr int BM = decltype(bm_tag)::value;
    switch (mode) {
        case 2:   launch(std::integral_constant<int, 2>{}, bm_tag);   break;
        case 3:   launch(std::integral_constant<int, 3>{}, bm_tag);   break;
        case 15:  launch(std::integral_constant<int, 15>{}, bm_tag);  break;
        case 23:  launch(std::integral_constant<int, 23>{}, bm_tag);  break;
        case 215: launch(std::integral_constant<int, 215>{}, bm_tag); break;
        case 253: launch(std::integral_constant<int, 253>{}, bm_tag); break;
        default:
            if constexpr (BM != 256) launch(std::integral_constant<int, 0>{}, bm_tag);
            break;
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

} // namespace

namespace pool_detail {

// Host-only transport. Keep the kernel ABI's anonymous plan type local to each TU.
struct Plan {
    const int32_t* num_uniq;
    const int32_t* uniq_e;
    const int32_t* uniq_cnt;
    const int32_t* uniq_pairs; // [max_tiles, TILE_M] row-major
    const int32_t* uniq_base;  // [max_tiles] exclusive prefix sum of uniq_cnt (for compact tile-blocked layout)
    const int32_t* uniq_idx = nullptr; // optional indirection table for bucketed launches (uniq_m / nm1 / nm2 / nm34)
    const int32_t* uniq_start = nullptr; // optional device-resident starting global tile index for contiguous tile groups
};

static inline Plan pack(const Exl3GroupPlanView& p) {
    return {p.num_uniq, p.uniq_e, p.uniq_cnt, p.uniq_pairs, p.uniq_base, p.uniq_idx, p.uniq_start};
}

static inline Exl3GroupPlanView unpack(const Plan& p) {
    return {p.num_uniq, p.uniq_e, p.uniq_cnt, p.uniq_pairs, p.uniq_base, p.uniq_idx, p.uniq_start};
}

struct DecodeM1 {
    const float* d_x_f32;
    float* d_y_out_f32;
    const int32_t* d_topk_ids;
    const float* d_topk_weights;
    const Exl3MoeExpertDev* d_experts;
    half* a1_rot;
    float* d_partials;
    uint32_t* done;
    int L;
    int FF;
    int K;
    int E;
    int k_grid2;
    int w1_mode;
    int w2_mode;
    float clamp_scale;
    bool add_to_y;
    bool use_nblock_outer;
    bool use_2n_w1;
    bool use_bf_decode;
    cudaStream_t compute_stream;
    const int32_t* d_early_stop;
    size_t smem_bytes;
    dim3 g_w1;
    bool use_2n_w2_m1;
};

struct DecodeGroup {
    const float* d_x_f32;
    float* d_y_out_f32;
    const int32_t* d_topk_ids;
    const float* d_topk_weights;
    const Exl3MoeExpertDev* d_experts;
    half* a1_rot;
    float* d_partials;
    uint32_t* done;
    int L;
    int FF;
    int K;
    int E;
    int k_grid2;
    int w1_mode;
    int w2_mode;
    float clamp_scale;
    bool add_to_y;
    bool use_nblock_outer;
    bool use_2n_w1;
    bool use_bf_decode;
    cudaStream_t compute_stream;
    int M;
    int total_pairs;
    int grp_max_m;
    int n_nb_w2;
    int grp_u_cap;
    int persist_target_ctas;
    Plan plan;
    const int32_t* num_uniq1;
    const int32_t* uniq1_e;
    const int32_t* uniq1_pair;
    const half* d_x_rot_verify;
    dim3 g_w1;
    dim3 g_w1_1;
    dim3 g_w2;
    dim3 g_w2_1_1n;
    size_t grp_smem_bytes;
    size_t u1_smem_bytes;
    size_t w2_grp_smem;
    const int32_t* w2_u1_other_n;
    const int32_t* w2_grp_other_n;
    int w2_u1_other_m;
    int w2_grp_other_m;
    bool use_verify_prerot;
    bool eff_twobucket;
    bool use_2n_w2_u1;
    bool use_2n_w2_mb;
    bool use_bf_w1_uniq1;
    bool use_bf_w2_uniq1;
    bool use_persist_w1;
    bool use_persist_w2;
    bool use_a1_lds;
    bool xpref;
    uint32_t* dyn_counters = nullptr;
};

template<bool NT, bool FUSED, bool VARA2>
void launch_m1(const DecodeM1& args);

template<class F>
inline void dispatch_mm(int grp_max_m, F&& fn) {
    const int tier = hf::m56::resolve_moe_dispatch_mm(grp_max_m, hf::m56::m56_fast_path_enabled());
    if (tier == 2)      fn(std::integral_constant<int, 2>{});
    else if (tier == 3) fn(std::integral_constant<int, 3>{});
    else if (tier == 4) fn(std::integral_constant<int, 4>{});
    else if (tier == 5) fn(std::integral_constant<int, 5>{});
    else if (tier == 6) fn(std::integral_constant<int, 6>{});
    else                fn(std::integral_constant<int, EXL3_GRP_MAX_M>{});
}

template<bool NT, bool FUSED, bool VARA2>
void launch_w2_group(const DecodeGroup& args);

template<bool NT, bool FUSED, bool VARA2>
void launch_w2_group_2n(const DecodeGroup& args);

template<bool NT, bool FUSED, bool VARA2>
void launch_grp(const DecodeGroup& args);

struct SplitW1 {
    const int32_t* d_topk_ids;
    const Exl3MoeExpertDev* d_experts;
    float* d_partials;
    int L;
    int FF;
    int total_pairs;
    int E;
    cudaStream_t compute_stream;
    half* d_exl3_x_rot_;
    int k_grid1;
};

void launch_split_w1(const SplitW1& args);

struct SplitW2Fused {
    const int32_t* d_topk_ids;
    const Exl3MoeExpertDev* d_experts;
    float* d_partials;
    int L;
    int FF;
    int total_pairs;
    int E;
    cudaStream_t compute_stream;
    half* d_exl3_a1_rot_;
    int k_grid2;
    const float* d_topk_weights;
    float* d_y_out_f32;
    uint32_t* d_exl3_w2_done_;
    int M;
    int K;
    bool add_to_y;
};

void launch_split_w2_fused(const SplitW2Fused& args);

struct SplitW2 {
    const int32_t* d_topk_ids;
    const Exl3MoeExpertDev* d_experts;
    float* d_partials;
    int L;
    int FF;
    int total_pairs;
    int E;
    cudaStream_t compute_stream;
    half* d_exl3_a1_rot_;
    int k_grid2;
};

void launch_split_w2(const SplitW2& args);

struct ScalarW1 {
    Plan plan;
    const Exl3MoeExpertDev* d_experts;
    half* d_a1_rot;
    int L;
    int FF;
    int E;
    cudaStream_t compute_stream;
    int K;
    int w1_mode;
    const float* x_slice;
    float clamp_scale_pf;
    dim3 g_w1;
    size_t grp_smem_bytes;
};

void launch_scalar_w1(const ScalarW1& args);

struct ScalarW2 {
    Plan plan;
    const Exl3MoeExpertDev* d_experts;
    half* d_a1_rot;
    int L;
    int FF;
    int E;
    cudaStream_t compute_stream;
    int tp;
    int k_grid2;
    int w2_mode;
    float* d_partials;
    dim3 g_w2;
};

void launch_scalar_w2(const ScalarW2& args);

struct DbW1 {
    Plan plan;
    int grid_u;
    const Exl3MoeExpertDev* d_experts;
    int L;
    int FF;
    int E;
    bool use_nblock_outer;
    cudaStream_t compute_stream;
    half* d_x_rot_grp;
    half* d_a1_rot_grp;
    int w1_mode;
    float clamp_scale_pf;
    bool use_strip_bal;
};

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
template<bool NT, bool BF, int Block, bool I8>
void launch_db_w1(const DbW1& args);
#endif

struct DbW2 {
    Plan plan;
    int grid_u;
    const Exl3MoeExpertDev* d_experts;
    int L;
    int FF;
    int E;
    bool use_nblock_outer;
    cudaStream_t compute_stream;
    half* d_a1_rot_grp;
    float* d_w2_dst;
    int tp;
    int k_grid2;
    int w2_mode;
    int w2_out;
    int K;
    const float* w_slice;
    bool use_strip_bal;
};

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
template<bool NT, bool BF, int Block>
void launch_db_w2(const DbW2& args);
#endif

struct BucketW1 {
    Plan plan;
    int grid_u;
    const Exl3MoeExpertDev* d_experts;
    int L;
    int FF;
    int E;
    bool use_nblock_outer;
    cudaStream_t compute_stream;
    half* d_x_rot_pf;
    half* d_a1_rot;
    int w1_mode;
    float clamp_scale_pf;
};

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
template<bool NT, bool BF, int Block>
void launch_bucket_w1(const BucketW1& args);
#endif

struct BucketW2 {
    Plan plan;
    int grid_u;
    const Exl3MoeExpertDev* d_experts;
    int L;
    int FF;
    int E;
    bool use_nblock_outer;
    cudaStream_t compute_stream;
    half* d_a1_rot;
    float* d_partials;
    int tp;
    int k_grid2;
    int w2_mode;
};

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
template<bool NT, bool BF, int Block>
void launch_bucket_w2(const BucketW2& args);
#endif

struct PrefillW2 {
    Plan plan;
    int grid_u;
    const Exl3MoeExpertDev* d_experts;
    int L;
    int FF;
    int E;
    bool use_nblock_outer;
    cudaStream_t compute_stream;
    half* d_a1_rot;
    float* d_partials;
    int tp;
    int k_grid2;
    int w2_mode;
};

template<bool NT, bool VARA2, bool BF, int MNM, int TM>
void launch_prefill_w2(const PrefillW2& args);

void launch_m1_w1w2_fused_2b(const DecodeM1& args, bool use_nt = false, bool w96_mall_color = false);

} // namespace pool_detail
} // namespace hf::nemochonk
