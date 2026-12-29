// Native-Linux pack / J: CPU test of include/wide_res_rows.cuh.
//   1. the new row function writes the same bytes as the old kernel, for random inputs and every optional argument
//   2. the arrival counter: two projections finish their column blocks in random order, the update runs exactly once, after the
//      last block, and the counter is zero again for the next use
#include "cpu_lanes.hpp"

#include "wide_res_rows.cuh"

#include <cstdio>
#include <cstdlib>
#include <random>

// ---------------------------------------------------------------- the old kernel, copied verbatim from nemochonk_kernels.cu
#define MEGA_EARLY_EXIT_IF_STOPPED(p) do { if ((p) != nullptr && *(p) != 0) return; } while (0)
namespace hf::nemochonk {
static inline float sigmoid_safe(float x) { return (x >= 0.0f) ? (1.0f / (1.0f + __expf(-x))) : (__expf(x) / (1.0f + __expf(x))); }
static inline float sigmoid_neg_safe(float x) { return (x >= 0.0f) ? (__expf(-x) / (1.0f + __expf(-x))) : (1.0f / (1.0f + __expf(x))); }
static inline float warp_reduce_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}
struct WideResFP24IO {
    __device__ __forceinline__ static float4 load4(const uint16_t* hi, const uint8_t* lo) {
        const ushort4 h4 = *reinterpret_cast<const ushort4*>(hi);
        const uchar4 l4 = *reinterpret_cast<const uchar4*>(lo);
        return make_float4(
            wide_res_fp24_to_fp32(static_cast<uint16_t>(h4.x), static_cast<uint8_t>(l4.x)),
            wide_res_fp24_to_fp32(static_cast<uint16_t>(h4.y), static_cast<uint8_t>(l4.y)),
            wide_res_fp24_to_fp32(static_cast<uint16_t>(h4.z), static_cast<uint8_t>(l4.z)),
            wide_res_fp24_to_fp32(static_cast<uint16_t>(h4.w), static_cast<uint8_t>(l4.w)));
    }
    __device__ __forceinline__ static void store4(uint16_t* hi, uint8_t* lo, float4 v) {
        uint16_t hx, hy, hz, hw;
        uint8_t lx, ly, lz, lw;
        wide_res_fp32_to_fp24_rne(v.x, hx, lx);
        wide_res_fp32_to_fp24_rne(v.y, hy, ly);
        wide_res_fp32_to_fp24_rne(v.z, hz, lz);
        wide_res_fp32_to_fp24_rne(v.w, hw, lw);
        ushort4 h4;
        h4.x = hx; h4.y = hy; h4.z = hz; h4.w = hw;
        uchar4 l4;
        l4.x = lx; l4.y = ly; l4.z = lz; l4.w = lw;
        *reinterpret_cast<ushort4*>(hi) = h4;
        *reinterpret_cast<uchar4*>(lo) = l4;
    }
    __device__ __forceinline__ static float load1(const uint16_t* hi, const uint8_t* lo) {
        return wide_res_fp24_to_fp32(*hi, *lo);
    }
    __device__ __forceinline__ static void store1(uint16_t* hi, uint8_t* lo, float v) {
        uint16_t h;
        uint8_t l;
        wide_res_fp32_to_fp24_rne(v, h, l);
        *hi = h;
        *lo = l;
    }
};
template <int F4_ITERS, bool CHECK_BOUNDS>
__global__ __launch_bounds__(256)
void wide_res_write_and_dual_read_rmsnorm_f4_fp24_kernel(
    uint16_t* __restrict__ streams_hi,
    uint8_t* __restrict__ streams_lo,
    const float* __restrict__ update,
    const float* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    const float* __restrict__ read_logit1,
    const float* __restrict__ norm_w1,
    float* __restrict__ out1,
    const float* __restrict__ read_logit2,
    const float* __restrict__ norm_w2,
    float* __restrict__ out2,
    int M, int H, int num_res, float eps,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int H4 = H >> 2;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = blockDim.x >> 5;
    const bool has_out2 = (out2 != nullptr && read_logit2 != nullptr);

    __shared__ float s_w[32];
    __shared__ float s_ret[32];
    __shared__ float s_r1[32];
    __shared__ float s_r2[32];
    __shared__ float s_red1[8];
    __shared__ float s_red2[8];

    if (tid < num_res && tid < 32) {
        s_w[tid]   = 2.0f * sigmoid_safe(write_logit[tid]);
        s_ret[tid] = 1.0f - max_forget * sigmoid_neg_safe(retention_logit[tid]);
        s_r1[tid]  = sigmoid_safe(read_logit1[tid]);
        if (has_out2) s_r2[tid] = sigmoid_safe(read_logit2[tid]);
    }
    __syncthreads();

    const size_t tok_off = static_cast<size_t>(m) * static_cast<size_t>(H);
    const size_t base_off = static_cast<size_t>(m) * static_cast<size_t>(num_res) * static_cast<size_t>(H);
    uint16_t* hi_base = streams_hi + base_off;
    uint8_t*  lo_base = streams_lo + base_off;
    float4 mix1[F4_ITERS];
    float4 mix2[F4_ITERS];
    float sq1 = 0.0f;
    float sq2 = 0.0f;

#pragma unroll
    for (int it = 0; it < F4_ITERS; ++it) {
        const int idx4 = tid + it * 256;
        mix1[it] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        mix2[it] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (!CHECK_BOUNDS || idx4 < H4) {
            const int d4 = idx4 << 2;
            float4 u = update ? *reinterpret_cast<const float4*>(update + tok_off + d4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (extra_update) {
                const float4 eu = *reinterpret_cast<const float4*>(extra_update + tok_off + d4);
                u.x += eu.x; u.y += eu.y; u.z += eu.z; u.w += eu.w;
            }
            float4 m1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 m2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int s = 0; s < num_res; ++s) {
                const float w_s   = (s < 32) ? s_w[s]   : (2.0f * sigmoid_safe(write_logit[s]));
                const float ret_s = (s < 32) ? s_ret[s] : (1.0f - max_forget * sigmoid_neg_safe(retention_logit[s]));
                const float r1_s  = (s < 32) ? s_r1[s]  : sigmoid_safe(read_logit1[s]);
                const size_t off = static_cast<size_t>(s) * static_cast<size_t>(H) + static_cast<size_t>(d4);
                const float4 oldv = WideResFP24IO::load4(hi_base + off, lo_base + off);
                const float4 upd = make_float4(
                    fmaf(oldv.x, ret_s, u.x * w_s),
                    fmaf(oldv.y, ret_s, u.y * w_s),
                    fmaf(oldv.z, ret_s, u.z * w_s),
                    fmaf(oldv.w, ret_s, u.w * w_s));
                WideResFP24IO::store4(hi_base + off, lo_base + off, upd);
                m1.x = fmaf(r1_s, upd.x, m1.x);
                m1.y = fmaf(r1_s, upd.y, m1.y);
                m1.z = fmaf(r1_s, upd.z, m1.z);
                m1.w = fmaf(r1_s, upd.w, m1.w);
                if (has_out2) {
                    const float r2_s = (s < 32) ? s_r2[s] : sigmoid_safe(read_logit2[s]);
                    m2.x = fmaf(r2_s, upd.x, m2.x);
                    m2.y = fmaf(r2_s, upd.y, m2.y);
                    m2.z = fmaf(r2_s, upd.z, m2.z);
                    m2.w = fmaf(r2_s, upd.w, m2.w);
                }
            }
            mix1[it] = m1;
            sq1 = fmaf(m1.x, m1.x, fmaf(m1.y, m1.y, fmaf(m1.z, m1.z, fmaf(m1.w, m1.w, sq1))));
            if (has_out2) {
                mix2[it] = m2;
                sq2 = fmaf(m2.x, m2.x, fmaf(m2.y, m2.y, fmaf(m2.z, m2.z, fmaf(m2.w, m2.w, sq2))));
            }
        }
    }

    sq1 = warp_reduce_sum(sq1);
    if (lane == 0) s_red1[warp] = sq1;
    if (has_out2) {
        sq2 = warp_reduce_sum(sq2);
        if (lane == 0) s_red2[warp] = sq2;
    }
    __syncthreads();
    if (warp == 0) {
        float t1 = warp_reduce_sum((lane < nwarps) ? s_red1[lane] : 0.0f);
        if (lane == 0) s_red1[0] = rsqrtf(t1 / static_cast<float>(H) + eps);
        if (has_out2) {
            float t2 = warp_reduce_sum((lane < nwarps) ? s_red2[lane] : 0.0f);
            if (lane == 0) s_red2[0] = rsqrtf(t2 / static_cast<float>(H) + eps);
        }
    }
    __syncthreads();

    const float inv1 = s_red1[0];
    const float inv2 = has_out2 ? s_red2[0] : 0.0f;
#pragma unroll
    for (int it = 0; it < F4_ITERS; ++it) {
        const int idx4 = tid + it * 256;
        if (!CHECK_BOUNDS || idx4 < H4) {
            const int d4 = idx4 << 2;
            const float4 nw1 = norm_w1 ? *reinterpret_cast<const float4*>(norm_w1 + d4) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            *reinterpret_cast<float4*>(out1 + tok_off + d4) = make_float4(
                mix1[it].x * inv1 * nw1.x, mix1[it].y * inv1 * nw1.y, mix1[it].z * inv1 * nw1.z, mix1[it].w * inv1 * nw1.w);
            if (has_out2) {
                const float4 nw2 = norm_w2 ? *reinterpret_cast<const float4*>(norm_w2 + d4) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
                *reinterpret_cast<float4*>(out2 + tok_off + d4) = make_float4(
                    mix2[it].x * inv2 * nw2.x, mix2[it].y * inv2 * nw2.y, mix2[it].z * inv2 * nw2.z, mix2[it].w * inv2 * nw2.w);
            }
        }
    }
}
} // namespace hf::nemochonk

using namespace hf;
static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...) do { ++g_checks; if (!(c)) { ++g_fail; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static constexpr int H = kWideResTailH, R = kWideResTailStreams;
struct Data {
    int M;
    std::vector<uint16_t> hi;
    std::vector<uint8_t> lo;
    std::vector<float> up, ex, w, r, r1, r2, n1, n2, o1, o2;
    bool operator==(const Data& b) const {
        return hi == b.hi && lo == b.lo && !std::memcmp(o1.data(), b.o1.data(), o1.size() * 4) && !std::memcmp(o2.data(), b.o2.data(), o2.size() * 4);
    }
};
static Data make(int M, std::mt19937& g, float scale) {
    std::normal_distribution<float> N(0.f, 1.f);
    Data d;
    d.M = M;
    const size_t n = size_t(M) * H;
    d.hi.resize(n * R); d.lo.resize(n * R);
    for (size_t i = 0; i < n * R; ++i) nemochonk::wide_res_fp32_to_fp24_rne(N(g) * scale, d.hi[i], d.lo[i]);
    auto fill = [&](std::vector<float>& v, size_t k, float s) { v.resize(k); for (auto& x : v) x = N(g) * s; };
    fill(d.up, n, scale); fill(d.ex, n, scale * 0.3f);
    fill(d.w, R, 2.f); fill(d.r, R, 3.f); fill(d.r1, R, 2.f); fill(d.r2, R, 2.f);
    fill(d.n1, H, 1.f); fill(d.n2, H, 1.f);
    d.o1.assign(n, -7.f); d.o2.assign(n, -7.f);
    return d;
}
struct Opt { bool extra, second, norm; };
static WideResTail tail_of(Data& d, Opt o) {
    WideResTail t;
    t.streams_hi = d.hi.data(); t.streams_lo = d.lo.data(); t.update = d.up.data(); t.extra_update = o.extra ? d.ex.data() : nullptr;
    t.write_logit = d.w.data(); t.retention_logit = d.r.data(); t.max_forget = 0.25f; t.eps = 1e-6f;
    t.read_logit1 = d.r1.data(); t.norm_w1 = o.norm ? d.n1.data() : nullptr; t.out1 = d.o1.data();
    t.read_logit2 = o.second ? d.r2.data() : nullptr; t.norm_w2 = (o.second && o.norm) ? d.n2.data() : nullptr;
    t.out2 = o.second ? d.o2.data() : nullptr;
    t.rows = d.M; t.H = H;
    return t;
}
static void old_kernel(Data& d, Opt o) {
    const WideResTail t = tail_of(d, o);
    for (int m = 0; m < d.M; ++m)
        lanes::run(256, {m, 0, 0}, [&] {
            nemochonk::wide_res_write_and_dual_read_rmsnorm_f4_fp24_kernel<3, false>(
                t.streams_hi, t.streams_lo, t.update, t.extra_update, t.write_logit, t.retention_logit, t.max_forget, t.read_logit1, t.norm_w1,
                t.out1, t.read_logit2, t.norm_w2, t.out2, d.M, H, R, t.eps, nullptr);
        });
}

int main() {
    std::mt19937 g(7);
    for (int k = 0; k < 24; ++k) {
        const Opt o{(k & 1) != 0, (k & 2) != 0, (k & 4) == 0};
        const int M = 1 + k % 4;
        const float scale = k < 8 ? 1.f : k < 16 ? 1e-18f : 1e17f; // the last ones reach denormals and saturation
        const Data in = make(M, g, scale);
        Data a = in, b = in, c = in;
        old_kernel(a, o);
        const WideResTail tb = tail_of(b, o), tc = tail_of(c, o);
        for (int m = 0; m < M; ++m) lanes::run(256, {m, 0, 0}, [&] { wide_res_rows::run(tb, m, m + 1); });
        lanes::run(256, {0, 0, 0}, [&] { wide_res_rows::run(tc, 0, M); });
        CHECK(a == b, "one row per group differs from the old kernel (extra %d second %d norm %d scale %g)", o.extra, o.second, o.norm, double(scale));
        CHECK(a == c, "all rows in one group differ from the old kernel (extra %d second %d norm %d scale %g)", o.extra, o.second, o.norm, double(scale));
        CHECK(!(a == in), "the update did nothing");
    }
    // Arrival counter. Block b of producer p copies its 128 columns and arrives, like a workgroup of the projection kernel.
    uint32_t counter = 0;
    for (int k = 0; k < 12; ++k) {
        const bool two = k & 1;
        const Opt o{two, (k & 2) != 0, true};
        const Data in = make(1 + k % 3, g, 1.f);
        Data want = in, got = in;
        old_kernel(want, o);
        std::fill(got.up.begin(), got.up.end(), 1e9f); // not computed yet
        if (two) std::fill(got.ex.begin(), got.ex.end(), 1e9f);
        WideResTail t = tail_of(got, o);
        t.arrivals = &counter;
        t.total = two ? 48 : 24;
        std::vector<int> order(size_t(t.total));
        for (size_t i = 0; i < order.size(); ++i) order[i] = int(i);
        std::shuffle(order.begin(), order.end(), g);
        for (size_t i = 0; i < order.size(); ++i) {
            const auto& src = order[i] < 24 ? in.up : in.ex;
            auto& dst = order[i] < 24 ? got.up : got.ex;
            const int col = (order[i] % 24) * 128;
            lanes::run(256, {0, 0, 0}, [&] {
                const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
                if (warp < got.M) std::memcpy(&dst[size_t(warp) * H + size_t(col + lane * 4)], &src[size_t(warp) * H + size_t(col + lane * 4)], 16);
                wide_res_rows::arrive_and_run(t);
            });
            if (i + 1 < order.size()) CHECK(got.hi == in.hi && counter == i + 1, "update ran after %zu of %d blocks", i + 1, t.total);
        }
        CHECK(want == got, "tail result differs (two producers %d)", two);
        CHECK(counter == 0, "counter is %u after use", counter);
    }
    std::printf("%s: %d checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
    return g_fail != 0;
}
