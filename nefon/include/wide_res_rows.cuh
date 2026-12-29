#pragma once
// Native-Linux pack / J: device code of the residual update for H = 3072 and three streams.
//
// Same arithmetic in the same order as wide_res_write_and_dual_read_rmsnorm_f4_fp24_kernel<3, false>, so the bits are the same
// (tests/test_wide_res_rows_cpu.cpp runs both). Only the memory accesses differ. The old kernel loops over a number of streams
// it does not know at compile time, so each of the 3 x 3 passes waits for its own loads: about 19 round trips to memory, one
// after the other. Here a row asks for everything at once and waits once.
#include "wide_res_fp24.cuh"
#include "wide_res_tail.hpp"

namespace hf::wide_res_rows {

__device__ __forceinline__ float sigmoid(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + __expf(-x))) : (__expf(x) / (1.0f + __expf(x)));
}
__device__ __forceinline__ float sigmoid_neg(float x) {
    return (x >= 0.0f) ? (__expf(-x) / (1.0f + __expf(-x))) : (1.0f / (1.0f + __expf(x)));
}
__device__ __forceinline__ float reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}
__device__ __forceinline__ float4 unpack(ushort4 h, uchar4 l) {
    return make_float4(nemochonk::wide_res_fp24_to_fp32(static_cast<uint16_t>(h.x), static_cast<uint8_t>(l.x)),
                       nemochonk::wide_res_fp24_to_fp32(static_cast<uint16_t>(h.y), static_cast<uint8_t>(l.y)),
                       nemochonk::wide_res_fp24_to_fp32(static_cast<uint16_t>(h.z), static_cast<uint8_t>(l.z)),
                       nemochonk::wide_res_fp24_to_fp32(static_cast<uint16_t>(h.w), static_cast<uint8_t>(l.w)));
}
__device__ __forceinline__ void pack(float4 v, ushort4& h, uchar4& l) {
    uint16_t hx, hy, hz, hw;
    uint8_t lx, ly, lz, lw;
    nemochonk::wide_res_fp32_to_fp24_rne(v.x, hx, lx);
    nemochonk::wide_res_fp32_to_fp24_rne(v.y, hy, ly);
    nemochonk::wide_res_fp32_to_fp24_rne(v.z, hz, lz);
    nemochonk::wide_res_fp32_to_fp24_rne(v.w, hw, lw);
    h.x = hx; h.y = hy; h.z = hz; h.w = hw;
    l.x = lx; l.y = ly; l.z = lz; l.w = lw;
}

// Address = uniform base + 32-bit offset of the lane + constant. The compiler can then keep the base in scalar registers and
// needs three vector registers for all addresses of a row instead of two for each access. The pointers come out of a struct, so the
// compiler does not know that they are global addresses. The cast tells it, otherwise it uses the slower flat instructions.
#if defined(__HIP_DEVICE_COMPILE__) && defined(__HIP_PLATFORM_AMD__)
template <int BYTES> struct Raw;
template <> struct Raw<4> { typedef uint32_t type; };
template <> struct Raw<8> { typedef uint32_t type __attribute__((ext_vector_type(2))); };
template <> struct Raw<16> { typedef uint32_t type __attribute__((ext_vector_type(4))); };
#endif
template <typename T>
__device__ __forceinline__ T load(const void* base, uint32_t lane_off, int c) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__HIP_PLATFORM_AMD__)
    typedef typename Raw<sizeof(T)>::type R;
    const R r = *(const __attribute__((address_space(1))) R*)((const __attribute__((address_space(1))) char*)base + lane_off + c);
    T v;
    __builtin_memcpy(&v, &r, sizeof(T));
    return v;
#else
    return *reinterpret_cast<const T*>(reinterpret_cast<const char*>(base) + lane_off + c);
#endif
}
template <typename T>
__device__ __forceinline__ void store(void* base, uint32_t lane_off, int c, T v) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__HIP_PLATFORM_AMD__)
    typedef typename Raw<sizeof(T)>::type R;
    R r;
    __builtin_memcpy(&r, &v, sizeof(T));
    *(__attribute__((address_space(1))) R*)((__attribute__((address_space(1))) char*)base + lane_off + c) = r;
#else
    *reinterpret_cast<T*>(reinterpret_cast<char*>(base) + lane_off + c) = v;
#endif
}
// A value that is the same in all lanes, moved to a scalar register.
__device__ __forceinline__ float uniform(float v) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__HIP_PLATFORM_AMD__)
    return __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(v)));
#else
    return v;
#endif
}
__device__ __forceinline__ int uniform_i32(int v) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__HIP_PLATFORM_AMD__)
    return static_cast<int>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v)));
#else
    return v;
#endif
}
template <typename T>
__device__ __forceinline__ T* uniform_ptr(T* p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__HIP_PLATFORM_AMD__)
    const uint64_t u = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u >> 32));
    return reinterpret_cast<T*>(static_cast<uintptr_t>(static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32)));
#else
    return p;
#endif
}

// Keeps a pointer in scalar registers and hides it from loop strength reduction, which would turn every address of the row loop
// into its own 64-bit vector register pair.
template <typename T>
__device__ __forceinline__ T* scalar(T* p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__HIP_PLATFORM_AMD__)
    asm("" : "+s"(p));
#endif
    return p;
}

// Rows [m0, m1), called by all 256 lanes of a workgroup. __restrict__ tells the compiler that a store to the streams cannot
// change a later load.
template <bool HAS_OUT2>
__device__ __forceinline__ void run_rows(
    uint16_t* __restrict__ streams_hi, uint8_t* __restrict__ streams_lo,
    const float* __restrict__ update, const float* __restrict__ extra_update,
    const float* __restrict__ write_logit, const float* __restrict__ retention_logit, float max_forget,
    const float* __restrict__ read_logit1, const float* __restrict__ norm_w1, float* __restrict__ out1,
    const float* __restrict__ read_logit2, const float* __restrict__ norm_w2, float* __restrict__ out2,
    int m0, int m1, int H, float eps)
{
    constexpr int R = kWideResTailStreams, IT = 3, W = kWideResTailH;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    // One lane holds 4 values: 16 bytes of float, 8 bytes of the high plane, 4 bytes of the low plane.
    const uint32_t o16 = static_cast<uint32_t>(tid) << 4, o8 = static_cast<uint32_t>(tid) << 3, o4 = static_cast<uint32_t>(tid) << 2;
    __shared__ float s_gate[4][R]; // write, retention, read 1, read 2
    __shared__ float s_red1[8];
    __shared__ float s_red2[8];
    if (tid < R) {
        const float w = load<float>(write_logit, tid * 4u, 0), r = load<float>(retention_logit, tid * 4u, 0), a = load<float>(read_logit1, tid * 4u, 0);
        const float b = HAS_OUT2 ? load<float>(read_logit2, tid * 4u, 0) : 0.0f;
        s_gate[0][tid] = 2.0f * sigmoid(w);
        s_gate[1][tid] = 1.0f - max_forget * sigmoid_neg(r);
        s_gate[2][tid] = sigmoid(a);
        s_gate[3][tid] = HAS_OUT2 ? sigmoid(b) : 0.0f;
    }
    __syncthreads();
    float g[4][R];
#pragma unroll
    for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int s = 0; s < R; ++s) g[k][s] = uniform(s_gate[k][s]);

    for (int m = m0; m < m1; ++m) {
        const size_t tok = static_cast<size_t>(m) * W;
        uint16_t* const hi = scalar(streams_hi + tok * R + 1024); // the middle block, so that all constants fit into the instruction
        uint8_t* const lo = scalar(streams_lo + tok * R);
        const float* const pu = scalar(update + tok + 1024);
        const float* const pe = extra_update ? scalar(extra_update + tok + 1024) : nullptr;
        // 1. ask for everything
        float4 u[IT], eu[IT];
        ushort4 h[IT][R];
        uchar4 l[IT][R];
#pragma unroll
        for (int it = 0; it < IT; ++it) {
            u[it] = load<float4>(it < 2 ? pu : pu + 1024, o16, it < 2 ? (it - 1) * 4096 : 0);
            eu[it] = pe ? load<float4>(it < 2 ? pe : pe + 1024, o16, it < 2 ? (it - 1) * 4096 : 0) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int s = 0; s < R; ++s) {
#pragma unroll
            for (int it = 0; it < IT; ++it) {
                h[it][s] = load<ushort4>(hi + s * W, o8, (it - 1) * 2048);
                l[it][s] = load<uchar4>(lo + s * W, o4, it * 1024);
            }
        }
        // 2. residual update and the two mixtures
        float4 mix1[IT], mix2[IT];
        float sq1 = 0.0f, sq2 = 0.0f;
#pragma unroll
        for (int it = 0; it < IT; ++it) {
            float4 x = u[it];
            if (pe) { x.x += eu[it].x; x.y += eu[it].y; x.z += eu[it].z; x.w += eu[it].w; }
            float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f), b = a;
#pragma unroll
            for (int s = 0; s < R; ++s) {
                const float4 old = unpack(h[it][s], l[it][s]);
                const float4 upd = make_float4(
                    fmaf(old.x, g[1][s], x.x * g[0][s]), fmaf(old.y, g[1][s], x.y * g[0][s]),
                    fmaf(old.z, g[1][s], x.z * g[0][s]), fmaf(old.w, g[1][s], x.w * g[0][s]));
                pack(upd, h[it][s], l[it][s]);
                store<ushort4>(hi + s * W, o8, (it - 1) * 2048, h[it][s]);
                store<uchar4>(lo + s * W, o4, it * 1024, l[it][s]);
                a.x = fmaf(g[2][s], upd.x, a.x); a.y = fmaf(g[2][s], upd.y, a.y);
                a.z = fmaf(g[2][s], upd.z, a.z); a.w = fmaf(g[2][s], upd.w, a.w);
                if constexpr (HAS_OUT2) {
                    b.x = fmaf(g[3][s], upd.x, b.x); b.y = fmaf(g[3][s], upd.y, b.y);
                    b.z = fmaf(g[3][s], upd.z, b.z); b.w = fmaf(g[3][s], upd.w, b.w);
                }
            }
            mix1[it] = a;
            mix2[it] = b;
            sq1 = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, sq1))));
            if constexpr (HAS_OUT2) sq2 = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, sq2))));
        }
        // 3. ask for the norm weights, their latency hides behind the sums
        float4 nw1[IT], nw2[IT];
#pragma unroll
        for (int it = 0; it < IT; ++it) {
            nw1[it] = norm_w1 ? load<float4>(scalar(norm_w1 + it * 1024), o16, 0) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            nw2[it] = (HAS_OUT2 && norm_w2) ? load<float4>(scalar(norm_w2 + it * 1024), o16, 0) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        }
        sq1 = reduce_sum(sq1);
        if constexpr (HAS_OUT2) sq2 = reduce_sum(sq2);
        if (lane == 0) { s_red1[warp] = sq1; s_red2[warp] = sq2; }
        __syncthreads();
        if (warp == 0) {
            const float t1 = reduce_sum((lane < 8) ? s_red1[lane] : 0.0f);
            const float t2 = HAS_OUT2 ? reduce_sum((lane < 8) ? s_red2[lane] : 0.0f) : 0.0f;
            if (lane == 0) {
                s_red1[0] = rsqrtf(t1 / static_cast<float>(H) + eps);
                if constexpr (HAS_OUT2) s_red2[0] = rsqrtf(t2 / static_cast<float>(H) + eps);
            }
        }
        __syncthreads();
        const float i1 = uniform(s_red1[0]), i2 = HAS_OUT2 ? uniform(s_red2[0]) : 0.0f;
        // 4. normalised inputs of the next block
#pragma unroll
        for (int it = 0; it < IT; ++it) {
            store<float4>(scalar(out1 + tok + it * 1024), o16, 0, make_float4(
                mix1[it].x * i1 * nw1[it].x, mix1[it].y * i1 * nw1[it].y, mix1[it].z * i1 * nw1[it].z, mix1[it].w * i1 * nw1[it].w));
            if constexpr (HAS_OUT2)
                store<float4>(scalar(out2 + tok + it * 1024), o16, 0, make_float4(
                    mix2[it].x * i2 * nw2[it].x, mix2[it].y * i2 * nw2[it].y, mix2[it].z * i2 * nw2[it].z, mix2[it].w * i2 * nw2[it].w));
        }
        if (m + 1 < m1) __syncthreads(); // s_red1/2 are reused by the next row
    }
}

// Wave-82 Patch-J G2: stream update only (no mix / norm / out stores). Same loads and per-element
// arithmetic order as wide_res_write_f4_fp24_kernel<3, false>, so the FP24 planes are bit-identical.
__device__ __forceinline__ void write_only_rows(
    uint16_t* __restrict__ streams_hi, uint8_t* __restrict__ streams_lo,
    const float* __restrict__ update, const float* __restrict__ extra_update,
    const float* __restrict__ write_logit, const float* __restrict__ retention_logit, float max_forget,
    int m0, int m1)
{
    constexpr int R = kWideResTailStreams, IT = 3, W = kWideResTailH;
    const int tid = threadIdx.x;
    const uint32_t o16 = static_cast<uint32_t>(tid) << 4, o8 = static_cast<uint32_t>(tid) << 3, o4 = static_cast<uint32_t>(tid) << 2;
    __shared__ float s_gate[2][R];
    if (tid < R) {
        const float w = load<float>(write_logit, tid * 4u, 0), r = load<float>(retention_logit, tid * 4u, 0);
        s_gate[0][tid] = 2.0f * sigmoid(w);
        s_gate[1][tid] = 1.0f - max_forget * sigmoid_neg(r);
    }
    __syncthreads();
    float g[2][R];
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int s = 0; s < R; ++s) g[k][s] = uniform(s_gate[k][s]);
    for (int m = m0; m < m1; ++m) {
        const size_t tok = static_cast<size_t>(m) * W;
        uint16_t* const hi = scalar(streams_hi + tok * R + 1024);
        uint8_t* const lo = scalar(streams_lo + tok * R);
        const float* const pu = scalar(update + tok + 1024);
        const float* const pe = extra_update ? scalar(extra_update + tok + 1024) : nullptr;
        float4 u[IT], eu[IT];
        ushort4 h[IT][R];
        uchar4 l[IT][R];
#pragma unroll
        for (int it = 0; it < IT; ++it) {
            u[it] = load<float4>(it < 2 ? pu : pu + 1024, o16, it < 2 ? (it - 1) * 4096 : 0);
            eu[it] = pe ? load<float4>(it < 2 ? pe : pe + 1024, o16, it < 2 ? (it - 1) * 4096 : 0) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int s = 0; s < R; ++s) {
#pragma unroll
            for (int it = 0; it < IT; ++it) {
                h[it][s] = load<ushort4>(hi + s * W, o8, (it - 1) * 2048);
                l[it][s] = load<uchar4>(lo + s * W, o4, it * 1024);
            }
        }
#pragma unroll
        for (int it = 0; it < IT; ++it) {
            float4 x = u[it];
            if (pe) { x.x += eu[it].x; x.y += eu[it].y; x.z += eu[it].z; x.w += eu[it].w; }
#pragma unroll
            for (int s = 0; s < R; ++s) {
                const float4 old = unpack(h[it][s], l[it][s]);
                const float4 upd = make_float4(
                    fmaf(old.x, g[1][s], x.x * g[0][s]), fmaf(old.y, g[1][s], x.y * g[0][s]),
                    fmaf(old.z, g[1][s], x.z * g[0][s]), fmaf(old.w, g[1][s], x.w * g[0][s]));
                pack(upd, h[it][s], l[it][s]);
                store<ushort4>(hi + s * W, o8, (it - 1) * 2048, h[it][s]);
                store<uchar4>(lo + s * W, o4, it * 1024, l[it][s]);
            }
        }
    }
}

__device__ __forceinline__ void run(const WideResTail& t, int m0, int m1) {
    if (!t.out1) {
        write_only_rows(t.streams_hi, t.streams_lo, t.update, t.extra_update, t.write_logit, t.retention_logit, t.max_forget, m0, m1);
        return;
    }
    if (t.out2 && t.read_logit2)
        run_rows<true>(t.streams_hi, t.streams_lo, t.update, t.extra_update, t.write_logit, t.retention_logit, t.max_forget,
                       t.read_logit1, t.norm_w1, t.out1, t.read_logit2, t.norm_w2, t.out2, m0, m1, t.H, t.eps);
    else
        run_rows<false>(t.streams_hi, t.streams_lo, t.update, t.extra_update, t.write_logit, t.retention_logit, t.max_forget,
                        t.read_logit1, t.norm_w1, t.out1, nullptr, nullptr, nullptr, m0, m1, t.H, t.eps);
}

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__) || defined(__CUDACC__) || defined(__HIPCC__) || defined(HF_WIDE_RES_FUSED_CPU_TEST)
// Wave-82 Patch-J G1: dedicated Decensor tail path kept OUT of wide_res_rows::run() / arrive_and_run()
// so the 48 non-hotspot HAS_TAIL=true producers and nefon_lora_stage1_kernel retain 84 VGPR and <32 KiB L0 I-cache.
__device__ __forceinline__ void run_decensor(const WideResTail& t, int m0, int m1) {
    const WideResDecensorDesc& dc = *reinterpret_cast<const WideResDecensorDesc*>(uniform_ptr(t.arrivals) + 2);
    uint16_t* const d_hi = uniform_ptr(t.streams_hi);
    uint8_t* const d_lo = uniform_ptr(t.streams_lo);
    const float* const d_up = uniform_ptr(t.update);
    const float* const d_ex = uniform_ptr(t.extra_update);
    const float* const d_wl = uniform_ptr(t.write_logit);
    const float* const d_rl = uniform_ptr(t.retention_logit);
    const float* const d_dirs = uniform_ptr(dc.dirs);
    const float* const d_taus = uniform_ptr(dc.taus);
    const float* const d_lw = uniform_ptr(dc.layer_w);
    const float* const d_ms = uniform_ptr(dc.mode_s);
    const int d_K = uniform_i32(dc.K);
    const float d_ts = uniform(dc.threshold_scale);
    const bool has1 = (t.out1 && t.read_logit1);
    const bool has2 = (has1 && t.out2 && t.read_logit2);
    for (int m = m0; m < m1; ++m) {
        if (has2) {
            nemochonk::w74_fused::write_decensor_and_dual_read_h3072_r3_fp24_row<true, true, 4>(
                d_hi, d_lo, d_up, d_ex, d_wl, d_rl, t.max_forget,
                d_dirs, d_taus, d_lw, d_ms, d_K, d_ts,
                t.read_logit1, t.norm_w1, t.out1, t.read_logit2, t.norm_w2, t.out2, m, t.eps);
        } else if (has1) {
            nemochonk::w74_fused::write_decensor_and_dual_read_h3072_r3_fp24_row<true, false, 4>(
                d_hi, d_lo, d_up, d_ex, d_wl, d_rl, t.max_forget,
                d_dirs, d_taus, d_lw, d_ms, d_K, d_ts,
                t.read_logit1, t.norm_w1, t.out1, nullptr, nullptr, nullptr, m, t.eps);
        } else {
            nemochonk::w74_fused::write_decensor_and_dual_read_h3072_r3_fp24_row<false, false, 4>(
                d_hi, d_lo, d_up, d_ex, d_wl, d_rl, t.max_forget,
                d_dirs, d_taus, d_lw, d_ms, d_K, d_ts,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, m, t.eps);
        }
        if (m + 1 < m1) __syncthreads(); // shared buffers inside row helper are reused across rows
    }
}

__device__ __forceinline__ void arrive_and_run_decensor(const WideResTail& t, unsigned int done = 1u) {
    __syncthreads();
    __shared__ int s_go;
    if (threadIdx.x == 0) {
#if defined(__HIP_PLATFORM_AMD__)
        const unsigned int old = __scoped_atomic_fetch_add(t.arrivals, done, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
#else
        __threadfence();
        const unsigned int old = atomicAdd(t.arrivals, done);
#endif
        s_go = old + done == static_cast<unsigned int>(t.total);
        if (s_go) {
#if defined(__HIP_PLATFORM_AMD__)
            __scoped_atomic_store_n(t.arrivals, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
#else
            *t.arrivals = 0u;
#endif
        }
    }
    __syncthreads();
    if (!s_go) return;
#if defined(__HIP_PLATFORM_AMD__)
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
#else
    __threadfence();
#endif
    run_decensor(t, 0, t.rows);
}
#endif

// The tail of a projection. Called by the workgroup that has just stored `done` finished 128-column blocks, at least one. The one
// that finishes the last block of all projections feeding this update runs the update for every row.
__device__ __forceinline__ void arrive_and_run(const WideResTail& t, unsigned int done = 1u) {
    __syncthreads(); // all waves of this group have stored their part of the result
    __shared__ int s_go;
    if (threadIdx.x == 0) {
#if defined(__HIP_PLATFORM_AMD__)
        const unsigned int old = __scoped_atomic_fetch_add(t.arrivals, done, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
#else
        __threadfence();
        const unsigned int old = atomicAdd(t.arrivals, done);
#endif
        s_go = old + done == static_cast<unsigned int>(t.total);
        if (s_go) {
#if defined(__HIP_PLATFORM_AMD__)
            __scoped_atomic_store_n(t.arrivals, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
#else
            *t.arrivals = 0u;
#endif
        }
    }
    __syncthreads();
    if (!s_go) return;
#if defined(__HIP_PLATFORM_AMD__)
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE); // every wave drops its stale cache lines
#else
    __threadfence();
#endif
    run(t, 0, t.rows);
}

} // namespace hf::wide_res_rows
