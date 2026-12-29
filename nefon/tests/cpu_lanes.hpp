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
struct Lane { ucontext_t ctx; std::vector<char> stack; bool done = true; Dim thread; };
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
        if (to == from || g.lane[size_t(to)]->done) continue;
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
        l.thread = {i, 0, 0};
    }
    g.cur = 0;
    swapcontext(&g.main, &g.lane[0]->ctx);
}
inline void barrier() {
    const int gen = g.wg_gen;
    if (++g.wg_count == g.n) { g.wg_count = 0; ++g.wg_gen; return; }
    while (g.wg_gen == gen) yield();
}
inline void wave_barrier(int w) {
    const int gen = g.wave_gen[size_t(w)];
    if (++g.wave_count[size_t(w)] == 32) { g.wave_count[size_t(w)] = 0; ++g.wave_gen[size_t(w)]; return; }
    while (g.wave_gen[size_t(w)] == gen) yield();
}
inline float shfl_down(float v, int off) {
    const int me = g.cur, lane = me & 31;
    auto& e = g.ex[size_t(g.phase[size_t(me)] ^= 1)];
    e[size_t(me)] = v;
    wave_barrier(me >> 5);
    const float r = lane + off < 32 ? e[size_t(me + off)] : v;
    wave_barrier(me >> 5);
    return r;
}
} // namespace lanes

#define threadIdx (lanes::g.lane[size_t(lanes::g.cur)]->thread)
#define blockIdx (lanes::g.block)
#define blockDim (lanes::g.size)
static inline void __syncthreads() { lanes::barrier(); }
static inline void __threadfence() {}
static inline float __shfl_down_sync(unsigned, float v, int off) { return lanes::shfl_down(v, off); }
#define __expf(x) std::exp(static_cast<float>(x)) // glibc declares a function of this name
#define rsqrtf(x) (1.0f / std::sqrt(static_cast<float>(x))) // glibc/libm declares a function of this name
static inline unsigned atomicAdd(uint32_t* p, unsigned v) { const unsigned o = *p; *p = o + v; return o; }
