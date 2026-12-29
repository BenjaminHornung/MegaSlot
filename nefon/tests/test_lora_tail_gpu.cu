// Native-Linux pack / L: GPU test, runs in a few seconds.
//   1. The LoRA kernels in use today and the new pair (stage 1 beside the projection, stage 2 as its tail) must write the same bytes:
//      BF16 with one to three slots, INT8 with and without group scales, plain add and activation + WHT, 1 to 8 rows
//   2. What does a target cost? 500 targets in a row, old and new, behind a small stand-in for the projection
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "lora_rows.cuh"
#include "nemochonk_runtime_lora.cuh"

using namespace hf;
using namespace hf::nemochonk;
static int g_fail = 0;
#define OK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("error %s at line %d\n", cudaGetErrorString(e_), __LINE__); return 2; } } while (0)

// Stands for a projection: group b stores 128 finished columns of every row and arrives. `spin` makes it slower than stage 1.
__global__ __launch_bounds__(256) void column_block_kernel(const float* src, float* dst, int M, int N, int spin, LoraTail lora) {
    const int lane = threadIdx.x & 31, m = threadIdx.x >> 5;
    if (m < M) {
        const size_t at = size_t(m) * N + blockIdx.x * 128 + lane * 4;
        float4 v = *reinterpret_cast<const float4*>(src + at);
        for (int i = 0; i < spin; ++i) v.x = v.x * 1.0000001f + 1e-20f;
        if (spin) v.x = src[at];
        *reinterpret_cast<float4*>(dst + at) = v;
    }
    if (lora.arrivals) lora_rows::arrive_and_run(lora, blockIdx.x);
}
template <bool INT8, bool WIDE, int ROWS, int CH>
__global__ __launch_bounds__(256) void stage1_kernel(LoraTail lora, WideResTail next) {
    if constexpr (INT8) lora_rows::stage1_int8<ROWS, CH>(lora, blockIdx.x);
    else lora_rows::stage1_bf16<WIDE, ROWS, CH>(lora, blockIdx.x);
    lora_rows::finish_stage1<INT8 ? 1 : 0>(lora, 0, next, sizeof(LoraTail));
}
__global__ void nothing_kernel() {}

static cudaError_t launch(const void* f, unsigned groups, void** args, cudaStream_t s, bool barrier) {
#if defined(__HIP_PLATFORM_AMD__)
    if (!barrier) return hipExtLaunchKernel(f, dim3(groups), dim3(256), args, 0, s, nullptr, nullptr, hipExtAnyOrderLaunch);
    return hipLaunchKernel(f, dim3(groups), dim3(256), args, 0, s);
#else
    (void)barrier;
    return cudaLaunchKernel(f, dim3(groups), dim3(256), args, 0, s);
#endif
}
static cudaError_t launch_stage1(LoraTail t, cudaStream_t s) {
#define K(...) reinterpret_cast<const void*>(&stage1_kernel<__VA_ARGS__>)
    const void* f = (t.kind & LoraTail::Int8) ? (t.M == 1 ? K(true, false, 1, 3) : t.M <= 4 ? K(true, false, 4, 3) : K(true, false, 8, 1))
                  : (t.kind & LoraTail::Wide) ? K(false, true, 1, 4)
                  : t.M == 1 ? K(false, false, 1, 4) : t.M <= 4 ? K(false, false, 4, 2) : K(false, false, 8, 1);
#undef K
    WideResTail next;
    void* args[] = {&t, &next};
    return launch(f, unsigned(t.groups), args, s, true);
}

constexpr int kMaxM = 8, kIn = 3072, kOut = 4096, kRank = 64;
static uint16_t bf16(float v) { uint32_t u; std::memcpy(&u, &v, 4); return uint16_t(u >> 16); }

int main() {
    std::mt19937 g(3);
    std::normal_distribution<float> N(0.f, 1.f);
    const auto up = [](auto** d, const auto& v) { // copy to a new device buffer
        const size_t n = v.size() * sizeof(v[0]);
        if (cudaMalloc(reinterpret_cast<void**>(d), n) != cudaSuccess) return cudaErrorMemoryAllocation;
        return cudaMemcpy(*d, v.data(), n, cudaMemcpyHostToDevice);
    };
    std::vector<float> x(size_t(kMaxM) * kIn), y(size_t(kMaxM) * kOut), scale(kRank * 40);
    std::vector<uint16_t> a(size_t(3) * kRank * kIn), b(size_t(3) * kRank * kOut);
    std::vector<int8_t> a8(size_t(kRank) * kIn), b8(size_t(kRank) * kOut);
    std::vector<half> suh(kOut);
    std::vector<uint8_t> phase = {0, 1, 2, 1, 2, 0, 1, 2};
    for (float& v : x) v = N(g);
    for (float& v : y) v = N(g);
    for (float& v : scale) v = 0.01f * std::fabs(N(g));
    for (uint16_t& v : a) v = bf16(0.05f * N(g));
    for (uint16_t& v : b) v = bf16(0.05f * N(g));
    for (int8_t& v : a8) v = int8_t(int(g() % 255) - 127);
    for (int8_t& v : b8) v = int8_t(int(g() % 255) - 127);
    for (half& v : suh) v = __float2half((g() & 1) ? 1.0f : -1.0f);
    float *d_x, *d_y, *d_scale, *d_done, *d_out, *d_h;
    uint16_t *d_a, *d_b;
    int8_t *d_a8, *d_b8;
    half *d_suh, *d_rot;
    uint8_t* d_phase;
    uint32_t* d_count;
    OK(up(&d_x, x)); OK(up(&d_y, y)); OK(up(&d_scale, scale)); OK(up(&d_a, a)); OK(up(&d_b, b)); OK(up(&d_a8, a8)); OK(up(&d_b8, b8));
    OK(up(&d_suh, suh)); OK(up(&d_phase, phase)); OK(up(&d_done, y)); OK(up(&d_out, y));
    OK(cudaMalloc(&d_h, size_t(3) * kMaxM * kRank * 4)); OK(cudaMalloc(&d_rot, size_t(kMaxM) * kOut * 2));
    OK(cudaMalloc(&d_count, 512)); OK(cudaMemset(d_count, 0, 512));

    // one table per slot, three rows: row k has rank ranks[k]
    const int ranks[3] = {32, 13, kRank};
    std::vector<RuntimeLoRASlotDesc> t16[3];
    RuntimeLoRASlotDesc* d_t16[3];
    for (int s = 0; s < 3; ++s) {
        t16[s].resize(3);
        for (int k = 0; k < 3; ++k) {
            RuntimeLoRASlotDesc& d = t16[s][size_t(k)];
            d.a = reinterpret_cast<const __nv_bfloat16*>(d_a + size_t(s) * kRank * kIn);
            d.b = reinterpret_cast<const __nv_bfloat16*>(d_b + size_t(s) * kRank * kOut);
            d.scale = 0.7f + 0.2f * float(s);
            d.rank = ranks[(k + s) % 3];
            d.phase_gate = k == 2 ? uint32_t(s) : 0u;
        }
        OK(up(&d_t16[s], t16[s]));
    }
    std::vector<const RuntimeLoRASlotDesc*> third = {d_t16[2]};
    const RuntimeLoRASlotDesc** d_third;
    OK(up(&d_third, third));
    std::vector<RuntimeLoRAInt8SlotDesc> t8(3);
    for (int k = 0; k < 3; ++k) {
        RuntimeLoRAInt8SlotDesc& d = t8[size_t(k)];
        d.a_i8 = d_a8; d.b_i8 = d_b8; d.a_sc = d_scale; d.b_sc_eff = d_scale + kRank; d.rank = ranks[k];
        if (k == 1) { d.a_gsc = d_scale + 7; d.b_gsc = d_scale + 11; d.a_group = d.b_group = 128; }
        if (k == 2) d.phase_gate = 1u;
    }
    RuntimeLoRAInt8SlotDesc* d_t8;
    OK(up(&d_t8, t8));
    cudaStream_t s;
    OK(cudaStreamCreate(&s));

    const auto make = [&](int kind, int slots, int M, int in, int out, int row, bool gate) {
        LoraTail t;
        t.arrivals = d_count;
        t.groups_done = d_count + kLoraTailMaxBlocks;
        t.kind = kind | ((kind & LoraTail::Int8) == 0 && M == 1 && in >= 2048 ? LoraTail::Wide : 0);
        if (kind & LoraTail::Int8) t.table[0] = d_t8;
        else for (int k = 0; k < 3; ++k) if (slots >> k & 1) t.table[k] = k == 2 ? static_cast<const void*>(d_third) : d_t16[k];
        t.x = d_x; t.h = d_h; t.y = d_out; t.w2_suh = d_suh; t.rotated = d_rot; t.phase = gate ? d_phase : nullptr;
        t.clamp = 4.0f; t.slot = row; t.M = M; t.in_dim = in; t.out_dim = out; t.stride = kRank;
        t.groups = lora_stage1_groups(t.kind, t.stride);
        return t;
    };
    const auto today = [&](const LoraTail& t) {
        const bool act = t.kind & LoraTail::Relu2Wht, keep = t.kind & LoraTail::KeepAct;
        const auto* t0 = static_cast<const RuntimeLoRASlotDesc*>(t.table[0]);
        const auto* t1 = static_cast<const RuntimeLoRASlotDesc*>(t.table[1]);
        const auto* t2 = static_cast<const RuntimeLoRASlotDesc* const*>(t.table[2]);
        const auto* q = static_cast<const RuntimeLoRAInt8SlotDesc*>(t.table[0]);
        if (t.kind & LoraTail::Int8)
            return act ? launch_nemochonk_runtime_lora_i8_relu2_wht128(q, t.slot, t.x, t.y, d_suh, d_rot, t.h, t.M, t.in_dim, t.out_dim, t.clamp, t.stride, s, t.phase)
                       : launch_nemochonk_runtime_lora_i8_add(q, t.slot, t.x, t.y, t.M, t.in_dim, t.out_dim, t.h, t.stride, s, 0, t.phase);
        if (act) return launch_nemochonk_runtime_lora_3slot_clamped_relu2_wht128_f16(t0, t1, t2, t.slot, t.x, t.y, d_suh, d_rot, t.M, t.in_dim, t.out_dim, t.clamp, keep, t.h, t.stride, s, t.phase);
        launch_nemochonk_runtime_lora_add_3slot(t0, t1, t2, t.slot, t.x, t.y, t.M, t.in_dim, t.out_dim, t.h, t.stride, s, 0, t.phase);
        return true;
    };
    const auto projection = [&](LoraTail t, int spin, bool barrier, bool with_tail) {
        const float* src = d_done;
        float* dst = d_out;
        if (!with_tail) t.arrivals = nullptr;
        void* args[] = {&src, &dst, &t.M, &t.out_dim, &spin, &t};
        return launch(reinterpret_cast<const void*>(&column_block_kernel), unsigned(t.out_dim / 128), args, s, barrier);
    };
    const int kinds[] = {0, LoraTail::Relu2Wht, LoraTail::Relu2Wht | LoraTail::KeepAct, LoraTail::Int8, LoraTail::Int8 | LoraTail::Relu2Wht | LoraTail::KeepAct};
    long cases = 0;
    std::vector<float> want_y(size_t(kMaxM) * kOut), got_y(want_y.size());
    std::vector<uint16_t> want_r(size_t(kMaxM) * kOut), got_r(want_r.size());
    for (int kind : kinds)
        for (int slots = 1; slots < ((kind & LoraTail::Int8) ? 2 : 8); ++slots)
            for (int M : {1, 2, 3, 4, 6, 8})
                for (int shape = 0; shape < 3; ++shape)
                    for (int row = 0; row < 3; ++row) {
                        const int in = shape == 1 ? 768 : kIn, out = shape == 0 ? 3072 : shape == 1 ? 768 : kOut;
                        const LoraTail t = make(kind, slots, M, in, out, row, row == 2);
                        for (int mode = -1; mode < 3; ++mode) { // -1 today, then stage 1 first, both at once, a slow projection
                            OK(cudaMemset(d_out, 0x7f, size_t(kMaxM) * kOut * 4)); OK(cudaMemset(d_rot, 0x55, size_t(kMaxM) * kOut * 2));
                            OK(cudaMemset(d_h, 0x7f, size_t(3) * kMaxM * kRank * 4));
                            if (mode < 0) { OK(projection(t, 0, true, false)); if (!today(t)) { std::printf("the engine refuses kind %d\n", kind); return 2; } }
                            else { OK(launch_stage1(t, s)); OK(projection(t, mode == 2 ? 20000 : 0, mode == 0, true)); nothing_kernel<<<1, 1, 0, s>>>(); }
                            OK(cudaPeekAtLastError()); OK(cudaStreamSynchronize(s));
                            auto& gy = mode < 0 ? want_y : got_y;
                            auto& gr = mode < 0 ? want_r : got_r;
                            OK(cudaMemcpy(gy.data(), d_out, gy.size() * 4, cudaMemcpyDeviceToHost)); OK(cudaMemcpy(gr.data(), d_rot, gr.size() * 2, cudaMemcpyDeviceToHost));
                            if (mode < 0) continue;
                            long dy = 0, dr = 0;
                            for (size_t i = 0; i < gy.size(); ++i) dy += std::memcmp(&want_y[i], &got_y[i], 4) != 0;
                            for (size_t i = 0; i < gr.size(); ++i) dr += want_r[i] != got_r[i];
                            ++cases;
                            if ((dy || dr) && ++g_fail < 20)
                                std::printf("FAIL kind %d slots %d M %d %d -> %d rank %d mode %d: %ld results and %ld rotated values differ\n", kind, slots, M, in, out, ranks[row], mode, dy, dr);
                        }
                    }
    uint32_t left[128];
    OK(cudaMemcpy(left, d_count, 512, cudaMemcpyDeviceToHost));
    for (int i = 0; i < 128; ++i) if (left[i]) { ++g_fail; std::printf("FAIL counter %d is %u after the last run\n", i, left[i]); }

    for (int kind : {0, int(LoraTail::Relu2Wht) | int(LoraTail::KeepAct), int(LoraTail::Int8)})
        for (int M : {1, 4}) {
            const LoraTail t = make(kind, 2, M, kIn, (kind & LoraTail::Relu2Wht) ? kOut : 3072, 0, false);
            double us[3] = {};
            for (int how = 0; how < 3; ++how) // projection alone, with the kernels of today, with the new ones
                for (int rep = 0; rep < 3; ++rep) {
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int i = 0; i < 500; ++i) {
                        if (how == 2) { OK(launch_stage1(t, s)); OK(projection(t, 0, false, true)); }
                        else { OK(projection(t, 0, true, false)); if (how == 1) (void)today(t); }
                    }
                    nothing_kernel<<<1, 1, 0, s>>>();
                    OK(cudaStreamSynchronize(s));
                    us[how] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 500.0;
                }
            std::printf("kind %d, M=%d: a target adds %.1f us today, %.1f us with the tail\n", kind, M, us[1] - us[0], us[2] - us[0]);
        }
    std::printf("%s: %ld cases, %d failures\n", g_fail ? "FAIL" : "PASS", cases, g_fail);
    return g_fail != 0;
}
