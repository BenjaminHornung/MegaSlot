// Native-Linux pack / J: GPU test, runs in about a second.
// The residual kernel in use today, the new row function and the tail of two counting kernels must write the same bytes.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "nemochonk_kernels.cuh"
#include "wide_res_rows.cuh"

using hf::WideResTail;
static constexpr int H = hf::kWideResTailH, R = hf::kWideResTailStreams, kMaxM = 8;
static int g_fail = 0;
#define OK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("error %s at line %d\n", cudaGetErrorString(e_), __LINE__); return 2; } } while (0)

__global__ __launch_bounds__(256) void row_per_group_kernel(WideResTail t) { hf::wide_res_rows::run(t, blockIdx.x, blockIdx.x + 1); }
__global__ __launch_bounds__(256) void all_rows_kernel(WideResTail t) { hf::wide_res_rows::run(t, 0, t.rows); }
// Stands for a projection: group b stores 128 finished columns of every row and arrives.
__global__ __launch_bounds__(256) void column_block_kernel(const float* src, float* dst, WideResTail t) {
    const int lane = threadIdx.x & 31;
    for (int m = threadIdx.x >> 5; m < t.rows; m += 8) {
        const size_t at = size_t(m) * H + blockIdx.x * 128 + lane * 4;
        *reinterpret_cast<float4*>(dst + at) = *reinterpret_cast<const float4*>(src + at);
    }
    hf::wide_res_rows::arrive_and_run(t);
}
__global__ void nothing_kernel() {}

struct Set { std::vector<uint16_t> hi; std::vector<uint8_t> lo; std::vector<float> o1, o2; };
static long differences(const Set& a, const Set& b) {
    long n = 0;
    for (size_t i = 0; i < a.hi.size(); ++i) n += a.hi[i] != b.hi[i] || a.lo[i] != b.lo[i];
    for (size_t i = 0; i < a.o1.size(); ++i) n += std::memcmp(&a.o1[i], &b.o1[i], 4) != 0;
    for (size_t i = 0; i < a.o2.size(); ++i) n += std::memcmp(&a.o2[i], &b.o2[i], 4) != 0;
    return n;
}

int main() {
    std::mt19937 g(5);
    std::normal_distribution<float> N(0.f, 1.f);
    constexpr size_t kRow = size_t(kMaxM) * H;
    std::vector<uint16_t> hi(kRow * R);
    std::vector<uint8_t> lo(kRow * R);
    std::vector<float> up(kRow), ex(kRow), gates(4 * R), norms(2 * H), poison(kRow, 1e9f);
    for (size_t i = 0; i < kRow * R; ++i) hf::nemochonk::wide_res_fp32_to_fp24_rne(N(g), hi[i], lo[i]);
    for (auto& x : up) x = N(g);
    for (auto& x : ex) x = 0.3f * N(g);
    for (auto& x : gates) x = 2.f * N(g);
    for (auto& x : norms) x = N(g);
    uint16_t* d_hi;
    uint8_t* d_lo;
    float *d_up, *d_ex, *d_up2, *d_ex2, *d_g, *d_n, *d_o1, *d_o2;
    uint32_t* d_count;
    OK(cudaMalloc(&d_hi, kRow * R * 2)); OK(cudaMalloc(&d_lo, kRow * R)); OK(cudaMalloc(&d_count, 4)); OK(cudaMemset(d_count, 0, 4));
    for (float** p : {&d_up, &d_ex, &d_up2, &d_ex2, &d_o1, &d_o2}) OK(cudaMalloc(p, kRow * 4));
    OK(cudaMalloc(&d_g, 4 * R * 4)); OK(cudaMalloc(&d_n, 2 * H * 4));
    OK(cudaMemcpy(d_up, up.data(), kRow * 4, cudaMemcpyHostToDevice)); OK(cudaMemcpy(d_ex, ex.data(), kRow * 4, cudaMemcpyHostToDevice));
    OK(cudaMemcpy(d_g, gates.data(), 4 * R * 4, cudaMemcpyHostToDevice)); OK(cudaMemcpy(d_n, norms.data(), 2 * H * 4, cudaMemcpyHostToDevice));
    cudaStream_t s;
    OK(cudaStreamCreate(&s));
    const char* names[] = {"one row per group", "all rows in one group", "tail, one projection after the other", "tail, both projections at once"};
    for (int M = 1; M <= kMaxM; ++M)
        for (int opt = 0; opt < 4; ++opt) {
            const bool two = opt & 1, second = opt & 2;
            Set want;
            for (int mode = -1; mode < 4; ++mode) { // -1 = the kernel in use today
                OK(cudaMemcpy(d_hi, hi.data(), kRow * R * 2, cudaMemcpyHostToDevice)); OK(cudaMemcpy(d_lo, lo.data(), kRow * R, cudaMemcpyHostToDevice));
                OK(cudaMemset(d_o1, 0, kRow * 4)); OK(cudaMemset(d_o2, 0, kRow * 4));
                OK(cudaMemcpy(d_up2, poison.data(), kRow * 4, cudaMemcpyHostToDevice)); OK(cudaMemcpy(d_ex2, poison.data(), kRow * 4, cudaMemcpyHostToDevice));
                WideResTail t;
                t.streams_hi = d_hi; t.streams_lo = d_lo; t.out1 = d_o1; t.out2 = second ? d_o2 : nullptr;
                t.update = mode >= 2 ? d_up2 : d_up; t.extra_update = !two ? nullptr : mode >= 2 ? d_ex2 : d_ex;
                t.write_logit = d_g; t.retention_logit = d_g + R; t.read_logit1 = d_g + 2 * R; t.read_logit2 = second ? d_g + 3 * R : nullptr;
                t.norm_w1 = d_n; t.norm_w2 = second ? d_n + H : nullptr;
                t.max_forget = 0.1f; t.eps = 1e-6f; t.rows = M; t.H = H; t.total = two ? 48 : 24; t.arrivals = d_count;
                if (mode == -1)
                    hf::nemochonk::launch_wide_res_write_and_dual_read_rmsnorm_fp24(t.streams_hi, t.streams_lo, t.update, t.extra_update, t.write_logit,
                        t.retention_logit, t.max_forget, t.read_logit1, t.norm_w1, t.out1, t.read_logit2, t.norm_w2, t.out2, M, H, R, t.eps, s);
                else if (mode == 0) row_per_group_kernel<<<M, 256, 0, s>>>(t);
                else if (mode == 1) all_rows_kernel<<<1, 256, 0, s>>>(t);
                else {
                    if (two) column_block_kernel<<<24, 256, 0, s>>>(d_ex, d_ex2, t);
#if defined(__HIP_PLATFORM_AMD__)
                    if (mode == 3) {
                        float *src = d_up, *dst = d_up2;
                        void* args[] = {&src, &dst, &t};
                        OK(hipExtLaunchKernel(reinterpret_cast<const void*>(&column_block_kernel), dim3(24), dim3(256), args, 0, s, nullptr, nullptr, hipExtAnyOrderLaunch));
                        nothing_kernel<<<1, 1, 0, s>>>(); // waits for both
                    } else
#endif
                        column_block_kernel<<<24, 256, 0, s>>>(d_up, d_up2, t);
                }
                OK(cudaPeekAtLastError());
                OK(cudaStreamSynchronize(s));
                Set got{std::vector<uint16_t>(kRow * R), std::vector<uint8_t>(kRow * R), std::vector<float>(kRow), std::vector<float>(kRow)};
                OK(cudaMemcpy(got.hi.data(), d_hi, kRow * R * 2, cudaMemcpyDeviceToHost)); OK(cudaMemcpy(got.lo.data(), d_lo, kRow * R, cudaMemcpyDeviceToHost));
                OK(cudaMemcpy(got.o1.data(), d_o1, kRow * 4, cudaMemcpyDeviceToHost)); OK(cudaMemcpy(got.o2.data(), d_o2, kRow * 4, cudaMemcpyDeviceToHost));
                if (mode == -1) { want = got; continue; }
                const long n = differences(want, got);
                if (n) { ++g_fail; std::printf("FAIL M=%d, extra summand %d, second output %d, %s: %ld values differ\n", M, two, second, names[mode], n); }
            }
        }
    uint32_t left = 1;
    OK(cudaMemcpy(&left, d_count, 4, cudaMemcpyDeviceToHost));
    if (left) { ++g_fail; std::printf("FAIL the counter is %u after the last run\n", left); }
    std::printf("%s: %d failures\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail != 0;
}
