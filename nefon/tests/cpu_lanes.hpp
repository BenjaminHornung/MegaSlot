#pragma once
// Runs one workgroup of a CUDA/HIP kernel on the CPU. Every lane is a fiber, so __syncthreads() and the wave shuffles really wait
// for the other lanes. Good enough to compare results bit by bit, no statement about speed or about the memory model.
#include <ucontext.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <vector>

struct float4 { float x, y, z, w; };
struct ushort4 { uint16_t x, y, z, w; };
struct uchar4 { uint8_t x, y, z, w; };
struct char4 { int8_t x, y, z, w; };
struct float2 { float x, y; };
struct uint2 { uint32_t x, y; };
struct half2 { uint16_t x, y; }; // FP16 bits
using half = uint16_t;
using __half2 = half2;
using std::min;
static inline uint2 make_uint2(uint32_t x, uint32_t y) { return {x, y}; }
static inline uint32_t __float_as_uint(float v) { uint32_t u; std::memcpy(&u, &v, 4); return u; }
static inline float __uint_as_float(uint32_t u) { float v; std::memcpy(&v, &u, 4); return v; }
static inline float half_to_float(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;
    if (e == 0) return __uint_as_float(__float_as_uint(float(m) * 0x1p-24f) | sign);
    return __uint_as_float(sign | (e == 31 ? 0x7F800000u : (e + 112u) << 23) | (m << 13));
}
static inline uint16_t float_to_half(float v) { // round to nearest, ties to even
    const uint32_t u = __float_as_uint(v), a = u & 0x7FFFFFFFu;
    const uint16_t sign = uint16_t((u >> 16) & 0x8000u);
    if (a > 0x7F800000u) return uint16_t(sign | 0x7E00u);
    if (a >= 0x477FF000u) return uint16_t(sign | 0x7C00u);
    if (a < 0x38800000u) return uint16_t(sign | uint16_t(std::nearbyint(__uint_as_float(a) * 0x1p24f)));
    const uint32_t r = a - 0x38000000u, low = r & 0x1FFFu, h = r >> 13;
    return uint16_t(sign | (h + (low > 0x1000u || (low == 0x1000u && (h & 1u)))));
}
static inline float2 __half22float2(half2 h) { return {half_to_float(h.x), half_to_float(h.y)}; }
static inline half2 __floats2half2_rn(float a, float b) { return {float_to_half(a), float_to_half(b)}; }
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }

#define __device__
#define __host__
#define __global__
#define __forceinline__ inline
#define __launch_bounds__(x)
#define __shared__ static
#define __restrict__ __restrict

namespace lanes {
struct Dim { int x = 0, y = 0, z = 0; };
struct Lane {
    ucontext_t ctx;
    std::vector<char> stack;
    bool done = true;
    Dim thread;
    const int* wait_on = nullptr; // barrier generation this lane waits for, so that nobody switches to it in vain
    int wait_gen = 0;
    bool ready() const { return !done && (!wait_on || *wait_on != wait_gen); }
};
struct Group {
    int n = 0, cur = 0, wg_count = 0, wg_gen = 0;
    std::vector<int> wave_count, wave_gen;
    std::vector<std::unique_ptr<Lane>> lane;
    std::vector<float> ex[2];
    std::vector<int> phase;
    ucontext_t main;
    Dim block, size;
    std::function<void()> fn;
    uint64_t rng = 1;
};
inline Group g;
// The next lane is picked at random, mostly from the same wave, so that waves run far ahead of each other as on a GPU. A missing
// barrier then shows up as a wrong result.
inline void yield() {
    const int from = g.cur;
    for (long tries = 0;; ++tries) {
        if (tries > 50000000) { std::fputs("cpu_lanes: a barrier waits for lanes that have already left\n", stderr); std::abort(); }
        g.rng = g.rng * 6364136223846793005ULL + 1442695040888963407ULL;
        const unsigned r = static_cast<unsigned>(g.rng >> 33);
        const int to = (r & 63u) != 0 ? (from & ~31) + int((r >> 6) & 31u) : int((r >> 6) % static_cast<unsigned>(g.n));
        if (to == from || !g.lane[size_t(to)]->ready()) continue;
        g.cur = to;
        swapcontext(&g.lane[size_t(from)]->ctx, &g.lane[size_t(to)]->ctx);
        return;
    }
}
inline void entry() {
    g.fn();
    const int me = g.cur;
    g.lane[size_t(me)]->done = true;
    for (int i = 1; i < g.n; ++i) {
        const int to = (me + i) % g.n;
        if (!g.lane[size_t(to)]->done) { g.cur = to; setcontext(&g.lane[size_t(to)]->ctx); }
    }
    setcontext(&g.main);
}
inline void run(int n, Dim block, std::function<void()> fn) {
    g.n = n;
    g.block = block;
    g.size = {n, 1, 1};
    g.fn = std::move(fn);
    g.wg_count = 0;
    g.wave_count.assign(size_t(n / 32 + 1), 0);
    g.wave_gen.assign(size_t(n / 32 + 1), 0);
    for (auto& e : g.ex) e.assign(size_t(n), 0.0f);
    g.phase.assign(size_t(n), 0);
    while (int(g.lane.size()) < n) { g.lane.push_back(std::make_unique<Lane>()); g.lane.back()->stack.resize(64 << 10); }
    for (int i = 0; i < n; ++i) {
        Lane& l = *g.lane[size_t(i)];
        getcontext(&l.ctx);
        l.ctx.uc_stack.ss_sp = l.stack.data();
        l.ctx.uc_stack.ss_size = l.stack.size();
        l.ctx.uc_link = nullptr;
        makecontext(&l.ctx, reinterpret_cast<void (*)()>(entry), 0);
        l.done = false;
        l.wait_on = nullptr;
        l.thread = {i, 0, 0};
    }
    g.cur = 0;
    swapcontext(&g.main, &g.lane[0]->ctx);
}
inline void wait_for(int& count, int& gen, int all) {
    if (++count == all) { count = 0; ++gen; return; }
    Lane& me = *g.lane[size_t(g.cur)];
    me.wait_on = &gen;
    me.wait_gen = gen;
    while (gen == me.wait_gen) yield();
    me.wait_on = nullptr;
}
inline void barrier() { wait_for(g.wg_count, g.wg_gen, g.n); }
inline void wave_barrier(int w) { wait_for(g.wave_count[size_t(w)], g.wave_gen[size_t(w)], 32); }
inline std::function<void(const uint32_t*)> on_atomic; // a test can look at the memory at the moment a counter changes
// Value of lane `from` of the same wave, own value if there is no such lane.
template <typename T>
inline T shfl(T v, int from) {
    static_assert(sizeof(T) == 4);
    const int me = g.cur;
    auto& e = g.ex[size_t(g.phase[size_t(me)] ^= 1)];
    std::memcpy(&e[size_t(me)], &v, 4);
    wave_barrier(me >> 5);
    T r = v;
    if (from >= 0 && from < 32) std::memcpy(&r, &e[size_t((me & ~31) + from)], 4);
    wave_barrier(me >> 5);
    return r;
}
} // namespace lanes

#define threadIdx (lanes::g.lane[size_t(lanes::g.cur)]->thread)
#define blockIdx (lanes::g.block)
#define blockDim (lanes::g.size)
static inline void __syncthreads() { lanes::barrier(); }
static inline void __threadfence() {}
template <typename T> static inline T __shfl_down_sync(unsigned, T v, int off, int = 32) { return lanes::shfl(v, (lanes::g.cur & 31) + off); }
template <typename T> static inline T __shfl_xor_sync(unsigned, T v, int off, int = 32) { return lanes::shfl(v, (lanes::g.cur & 31) ^ off); }
template <typename T> static inline T __shfl_sync(unsigned, T v, int lane, int = 32) { return lanes::shfl(v, lane & 31); }
template <typename T> static inline T __shfl_down(T v, int off, int) { return __shfl_down_sync(0xFFFFFFFFu, v, off); }
template <typename T> static inline T __shfl_xor(T v, int off, int) { return __shfl_xor_sync(0xFFFFFFFFu, v, off); }
static inline void __syncwarp() { lanes::wave_barrier(lanes::g.cur >> 5); }
#define __expf(x) std::exp(static_cast<float>(x)) // glibc declares a function of this name
#define rsqrtf(x) (1.0f / std::sqrt(static_cast<float>(x))) // glibc/libm declares a function of this name
static inline unsigned atomicAdd(uint32_t* p, unsigned v) {
    if (lanes::on_atomic) lanes::on_atomic(p);
    const unsigned o = *p;
    *p = o + v;
    return o;
}
