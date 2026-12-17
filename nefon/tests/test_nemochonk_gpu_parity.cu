#include "nemochonk_kernels.cuh"
#include "nemochonk_mxfp4_cpu.hpp"
#include "nemochonk_quant.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fail;
    } else {
        std::printf("[PASS] %s\n", msg);
        ++g_pass;
    }
}

void chk(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[CUDA/HIP ERR] %s: %d (%s)\n",
                     what, static_cast<int>(err), cudaGetErrorString(err));
        ++g_fail;
    }
}

void chk_cublas(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "[cuBLAS/hipBLAS ERR] %s: %d\n", what, static_cast<int>(st));
        ++g_fail;
    }
}

uint8_t pack_e2m1_pair(uint8_t lo, uint8_t hi) {
    return static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

void fill_mxfp4_weights(std::vector<uint8_t>& w_q, std::vector<uint8_t>& w_s, int N, int K, int seed) {
    const int ng = K / 32;
    w_q.resize(static_cast<size_t>(N) * (K / 2));
    w_s.resize(static_cast<size_t>(N) * ng);
    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < ng; ++g) {
            w_s[static_cast<size_t>(n) * ng + g] = static_cast<uint8_t>(125 + ((seed + n + g) % 4));
        }
        for (int i = 0; i < K / 2; ++i) {
            const uint8_t lo = static_cast<uint8_t>((seed * 3 + n * 5 + i) & 15);
            const uint8_t hi = static_cast<uint8_t>((seed * 7 + n * 11 + i * 3) & 15);
            w_q[static_cast<size_t>(n) * (K / 2) + i] = pack_e2m1_pair(lo, hi);
        }
    }
}

void quant_act_int8_cpu_ref(
    const float* x_f32,
    std::vector<int8_t>& x_q,
    std::vector<float>& x_s,
    int M,
    int K)
{
    const int ng = K / 32;
    x_q.resize(static_cast<size_t>(M) * K);
    x_s.resize(static_cast<size_t>(M) * ng);
    for (int m = 0; m < M; ++m) {
        for (int g = 0; g < ng; ++g) {
            float amax = 0.0f;
            const size_t base = static_cast<size_t>(m) * K + static_cast<size_t>(g) * 32;
            for (int i = 0; i < 32; ++i) {
                amax = std::max(amax, std::fabs(x_f32[base + i]));
            }
            const float sc = std::max(amax / 127.0f, 1e-12f);
            x_s[static_cast<size_t>(m) * ng + g] = sc;
            const float inv = 1.0f / sc;
            for (int i = 0; i < 32; ++i) {
                long qi = std::lrint(x_f32[base + i] * inv);
                qi = std::max<long>(-127, std::min<long>(127, qi));
                x_q[base + i] = static_cast<int8_t>(qi);
            }
        }
    }
}

std::vector<float> dequant_int8_act(const std::vector<int8_t>& x_q, const std::vector<float>& x_s, int M, int K) {
    const int ng = K / 32;
    std::vector<float> out(static_cast<size_t>(M) * K);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            out[static_cast<size_t>(m) * K + k] =
                static_cast<float>(x_q[static_cast<size_t>(m) * K + k]) * x_s[static_cast<size_t>(m) * ng + k / 32];
        }
    }
    return out;
}

// 1. MXFP4 INT8 activation quant + W4A8 GEMV + MXFP4 BF16 dequant
void test_mxfp4_quant_and_w4a8_gemv() {
    using namespace hf::nemochonk;
    const int M = 4, N = 20, K = 128;
    const int ng = K / 32;

    std::vector<float> h_x(M * K);
    for (int i = 0; i < M * K; ++i) {
        h_x[i] = std::sin(0.17f * i) * 2.5f - 0.3f * std::cos(0.05f * i);
    }

    std::vector<int8_t> ref_xq;
    std::vector<float> ref_xs;
    quant_act_int8_cpu_ref(h_x.data(), ref_xq, ref_xs, M, K);

    std::vector<uint8_t> h_wq, h_ws;
    fill_mxfp4_weights(h_wq, h_ws, N, K, 11);

    float *d_x = nullptr, *d_xs = nullptr, *d_y = nullptr;
    int8_t* d_xq = nullptr;
    uint8_t *d_wq = nullptr, *d_ws = nullptr;
    uint16_t* d_deq_bf16 = nullptr;

    chk(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc d_x");
    chk(cudaMalloc(&d_xq, ref_xq.size() * sizeof(int8_t)), "malloc d_xq");
    chk(cudaMalloc(&d_xs, ref_xs.size() * sizeof(float)), "malloc d_xs");
    chk(cudaMalloc(&d_wq, h_wq.size()), "malloc d_wq");
    chk(cudaMalloc(&d_ws, h_ws.size()), "malloc d_ws");
    chk(cudaMalloc(&d_y, M * N * sizeof(float)), "malloc d_y");
    chk(cudaMalloc(&d_deq_bf16, N * K * sizeof(uint16_t)), "malloc d_deq_bf16");

    chk(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d x");
    chk(cudaMemcpy(d_wq, h_wq.data(), h_wq.size(), cudaMemcpyHostToDevice), "h2d wq");
    chk(cudaMemcpy(d_ws, h_ws.data(), h_ws.size(), cudaMemcpyHostToDevice), "h2d ws");

    launch_mxfp4_quant_act_int8(d_x, d_xq, d_xs, M, K, nullptr);
    chk(cudaDeviceSynchronize(), "sync quant_act");

    std::vector<int8_t> got_xq(ref_xq.size());
    std::vector<float> got_xs(ref_xs.size());
    chk(cudaMemcpy(got_xq.data(), d_xq, got_xq.size(), cudaMemcpyDeviceToHost), "d2h xq");
    chk(cudaMemcpy(got_xs.data(), d_xs, got_xs.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h xs");
    int max_q_diff = 0;
    for (size_t i = 0; i < got_xq.size(); ++i) {
        max_q_diff = std::max(max_q_diff, std::abs(int(got_xq[i]) - int(ref_xq[i])));
    }
    check(max_q_diff <= 1 && max_abs_diff(got_xs, ref_xs) < 1e-6f,
          "GPU launch_mxfp4_quant_act_int8 matches CPU INT8 per-32 quant");

    // Reference W4A8 output using quantized x_q/x_s
    const std::vector<float> x_deq = dequant_int8_act(got_xq, got_xs, M, K);
    std::vector<float> ref_y(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        mxfp4_gemv_scalar(h_wq.data(), h_ws.data(), x_deq.data() + m * K, ref_y.data() + m * N, N, K);
    }

    // M=1 test (add_to_y=false)
    launch_mxfp4_w4a8_gemv(d_xq, d_xs, d_wq, d_ws, d_y, 1, N, K, false, 1.0f, nullptr);
    std::vector<float> got_y1(N);
    chk(cudaMemcpy(got_y1.data(), d_y, N * sizeof(float), cudaMemcpyDeviceToHost), "d2h y1");
    std::vector<float> ref_y1(ref_y.begin(), ref_y.begin() + N);
    check(max_abs_diff(got_y1, ref_y1) < 1e-3f,
          "GPU launch_mxfp4_w4a8_gemv M=1 matches CPU W4A8 reference");

    // M=4 test (add_to_y=true with scale=0.5f)
    std::vector<float> init_y(M * N, 1.25f);
    chk(cudaMemcpy(d_y, init_y.data(), init_y.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d init_y");
    launch_mxfp4_w4a8_gemv(d_xq, d_xs, d_wq, d_ws, d_y, M, N, K, true, 0.5f, nullptr);
    std::vector<float> got_y4(M * N);
    chk(cudaMemcpy(got_y4.data(), d_y, got_y4.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h y4");
    for (size_t i = 0; i < ref_y.size(); ++i) ref_y[i] = 1.25f + 0.5f * ref_y[i];
    check(max_abs_diff(got_y4, ref_y) < 1e-3f,
          "GPU launch_mxfp4_w4a8_gemv M=4 (add_to_y=true, scale=0.5) matches CPU W4A8 reference");

    // MXFP4 -> BF16 dequant
    launch_mxfp4_dequant_bf16(d_wq, d_ws, reinterpret_cast<__nv_bfloat16*>(d_deq_bf16), N, K, nullptr);
    std::vector<uint16_t> got_bf16(N * K);
    chk(cudaMemcpy(got_bf16.data(), d_deq_bf16, got_bf16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "d2h deq");
    float deq_err = 0.0f;
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            const uint8_t b = h_wq[n * (K / 2) + k / 2];
            const uint8_t nib = ((k & 1) == 0) ? (b & 0xFu) : ((b >> 4) & 0xFu);
            const float ref = nemochonk_fp4_e2m1_to_f32(nib) * nemochonk_ue8m0_to_f32(h_ws[n * ng + k / 32]);
            deq_err = std::max(deq_err, std::fabs(nemochonk_bf16_bits_to_f32(got_bf16[n * K + k]) - ref));
        }
    }
    check(deq_err < 1e-2f, "GPU launch_mxfp4_dequant_bf16 matches E2M1*UE8M0 reference");

    chk(cudaFree(d_x), "free");
    chk(cudaFree(d_xq), "free");
    chk(cudaFree(d_xs), "free");
    chk(cudaFree(d_wq), "free");
    chk(cudaFree(d_ws), "free");
    chk(cudaFree(d_y), "free");
    chk(cudaFree(d_deq_bf16), "free");
}

// 2. MXFP8 & BF16 Linear + Quantize + Argmax
void test_mxfp8_bf16_linear_and_argmax() {
    using namespace hf::nemochonk;
    const int M = 12, N = 24, K = 64;
    const int ng = K / 32;

    std::vector<uint16_t> h_w_bf16(N * K);
    std::vector<float> h_qscale(N * ng);
    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < ng; ++g) {
            h_qscale[n * ng + g] = (g == 0) ? 0.0625f : 0.125f;
        }
        for (int k = 0; k < K; ++k) {
            const float v = std::sin(0.11f * n + 0.19f * k) * 4.0f;
            h_w_bf16[n * K + k] = nemochonk_f32_to_bf16_bits(v);
        }
    }

    std::vector<uint8_t> ref_fp8_qs(N * K), ref_e8_qs(N * ng);
    std::vector<uint8_t> ref_fp8_on(N * K), ref_e8_on(N * ng);
    quantize_bf16_with_qscale_to_mxfp8_cpu(h_w_bf16.data(), h_qscale.data(), ref_fp8_qs.data(), ref_e8_qs.data(), N, K);
    quantize_bf16_online_to_mxfp8_cpu(h_w_bf16.data(), ref_fp8_on.data(), ref_e8_on.data(), N, K);

    uint16_t* d_w_bf16 = nullptr;
    float* d_qscale = nullptr;
    uint8_t *d_fp8 = nullptr, *d_e8 = nullptr;
    chk(cudaMalloc(&d_w_bf16, h_w_bf16.size() * sizeof(uint16_t)), "malloc w_bf16");
    chk(cudaMalloc(&d_qscale, h_qscale.size() * sizeof(float)), "malloc qscale");
    chk(cudaMalloc(&d_fp8, N * K), "malloc fp8");
    chk(cudaMalloc(&d_e8, N * ng), "malloc e8");
    chk(cudaMemcpy(d_w_bf16, h_w_bf16.data(), h_w_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d w");
    chk(cudaMemcpy(d_qscale, h_qscale.data(), h_qscale.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d qs");

    launch_quantize_bf16_with_qscale_to_mxfp8(d_w_bf16, d_qscale, d_fp8, d_e8, N, K, nullptr);
    std::vector<uint8_t> got_fp8(N * K), got_e8(N * ng);
    chk(cudaMemcpy(got_fp8.data(), d_fp8, N * K, cudaMemcpyDeviceToHost), "d2h fp8");
    chk(cudaMemcpy(got_e8.data(), d_e8, N * ng, cudaMemcpyDeviceToHost), "d2h e8");
    check(got_fp8 == ref_fp8_qs && got_e8 == ref_e8_qs,
          "GPU launch_quantize_bf16_with_qscale_to_mxfp8 bit-exact vs CPU");

    launch_quantize_bf16_online_to_mxfp8(d_w_bf16, d_fp8, d_e8, N, K, nullptr);
    chk(cudaMemcpy(got_fp8.data(), d_fp8, N * K, cudaMemcpyDeviceToHost), "d2h fp8_on");
    chk(cudaMemcpy(got_e8.data(), d_e8, N * ng, cudaMemcpyDeviceToHost), "d2h e8_on");
    check(got_fp8 == ref_fp8_on && got_e8 == ref_e8_on,
          "GPU launch_quantize_bf16_online_to_mxfp8 bit-exact vs CPU");

    std::vector<float> h_x(M * K);
    for (int i = 0; i < M * K; ++i) h_x[i] = std::cos(0.13f * i) * 1.3f;

    // CPU references using exact dequantized FP8 weights and BF16 weights
    std::vector<float> ref_mxfp8_y(M * N, 0.0f), ref_bf16_y(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double s_fp8 = 0.0, s_bf = 0.0;
            for (int k = 0; k < K; ++k) {
                const float w_fp8 = nemochonk_fp8_e4m3fn_to_f32(ref_fp8_on[n * K + k]) *
                                    nemochonk_ue8m0_to_f32(ref_e8_on[n * ng + k / 32]);
                const float w_bf = nemochonk_bf16_bits_to_f32(h_w_bf16[n * K + k]);
                s_fp8 += static_cast<double>(h_x[m * K + k]) * static_cast<double>(w_fp8);
                s_bf += static_cast<double>(h_x[m * K + k]) * static_cast<double>(w_bf);
            }
            ref_mxfp8_y[m * N + n] = static_cast<float>(s_fp8);
            ref_bf16_y[m * N + n] = static_cast<float>(s_bf);
        }
    }

    float *d_x = nullptr, *d_y = nullptr, *d_argmax_scratch = nullptr;
    int32_t* d_argmax = nullptr;
    __nv_bfloat16* d_scratch_bf16 = nullptr;
    cublasHandle_t cublas = nullptr;
    chk_cublas(cublasCreate(&cublas), "cublasCreate");

    chk(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc d_x");
    chk(cudaMalloc(&d_y, M * N * sizeof(float)), "malloc d_y");
    chk(cudaMalloc(&d_scratch_bf16, (size_t(M) * K + size_t(N) * K) * sizeof(uint16_t)), "malloc scratch");
    chk(cudaMalloc(&d_argmax_scratch, ((N + 3) / 4) * 2 * sizeof(float)), "malloc argmax scratch");
    chk(cudaMalloc(&d_argmax, sizeof(int32_t)), "malloc argmax");
    chk(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d x");

    std::vector<float> got_y(M * N);
    // M=1, M=4, M=12 for MXFP8 linear
    for (int bm : {1, 4, 12}) {
        launch_mxfp8_linear(d_fp8, d_e8, d_x, d_y, bm, N, K, false, d_scratch_bf16, cublas, nullptr);
        chk(cudaMemcpy(got_y.data(), d_y, bm * N * sizeof(float), cudaMemcpyDeviceToHost), "d2h mxfp8 y");
        std::vector<float> got_sub(got_y.begin(), got_y.begin() + bm * N);
        std::vector<float> ref_sub(ref_mxfp8_y.begin(), ref_mxfp8_y.begin() + bm * N);
        check(max_abs_diff(got_sub, ref_sub) < 5e-2f,
              bm == 1 ? "GPU launch_mxfp8_linear M=1 matches CPU ref"
                      : (bm == 4 ? "GPU launch_mxfp8_linear M=4 matches CPU ref"
                                 : "GPU launch_mxfp8_linear M=12 (cuBLAS/hipBLAS) matches CPU ref"));
    }

    // M=1, M=4, M=12 for BF16 linear
    for (int bm : {1, 4, 12}) {
        launch_bf16_linear(d_w_bf16, d_x, d_y, bm, N, K, false, d_scratch_bf16, cublas, nullptr);
        chk(cudaMemcpy(got_y.data(), d_y, bm * N * sizeof(float), cudaMemcpyDeviceToHost), "d2h bf16 y");
        std::vector<float> got_sub(got_y.begin(), got_y.begin() + bm * N);
        std::vector<float> ref_sub(ref_bf16_y.begin(), ref_bf16_y.begin() + bm * N);
        check(max_abs_diff(got_sub, ref_sub) < 5e-2f,
              bm == 1 ? "GPU launch_bf16_linear M=1 matches CPU ref"
                      : (bm == 4 ? "GPU launch_bf16_linear M=4 matches CPU ref"
                                 : "GPU launch_bf16_linear M=12 (cuBLAS/hipBLAS) matches CPU ref"));
    }

    // Argmax fast-paths (M=1)
    int32_t ref_arg_fp8 = static_cast<int32_t>(
        std::max_element(ref_mxfp8_y.begin(), ref_mxfp8_y.begin() + N) - ref_mxfp8_y.begin());
    int32_t ref_arg_bf = static_cast<int32_t>(
        std::max_element(ref_bf16_y.begin(), ref_bf16_y.begin() + N) - ref_bf16_y.begin());

    int32_t got_arg = -1;
    launch_mxfp8_gemv_argmax_f32(d_fp8, d_e8, d_x, d_argmax_scratch, d_argmax, N, K, nullptr);
    chk(cudaMemcpy(&got_arg, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h argmax fp8");
    check(got_arg == ref_arg_fp8, "GPU launch_mxfp8_gemv_argmax_f32 matches CPU argmax");

    got_arg = -1;
    launch_bf16_gemv_argmax_f32(d_w_bf16, d_x, d_argmax_scratch, d_argmax, N, K, nullptr);
    chk(cudaMemcpy(&got_arg, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h argmax bf16");
    check(got_arg == ref_arg_bf, "GPU launch_bf16_gemv_argmax_f32 matches CPU argmax");

    chk_cublas(cublasDestroy(cublas), "cublasDestroy");
    chk(cudaFree(d_w_bf16), "free");
    chk(cudaFree(d_qscale), "free");
    chk(cudaFree(d_fp8), "free");
    chk(cudaFree(d_e8), "free");
    chk(cudaFree(d_x), "free");
    chk(cudaFree(d_y), "free");
    chk(cudaFree(d_scratch_bf16), "free");
    chk(cudaFree(d_argmax_scratch), "free");
    chk(cudaFree(d_argmax), "free");
}

// 3. Wide Residual & Elementwise Primitives
void test_wide_residual_and_elementwise() {
    using namespace hf::nemochonk;
    const int M = 4, H = 64, num_res = 3;
    const float max_forget = 0.1f, eps = 1e-5f;

    std::vector<float> h_emb(M * H), h_upd(M * H), h_extra(M * H);
    std::vector<float> h_wlog = {-0.4f, 0.3f, 1.0f};
    std::vector<float> h_rlog = {4.5f, 0.0f, -2.0f};
    std::vector<float> h_read1 = {0.6f, -0.2f, 1.1f};
    std::vector<float> h_read2 = {-0.8f, 0.5f, 0.1f};
    std::vector<float> h_nw1(H), h_nw2(H);

    for (int i = 0; i < M * H; ++i) {
        h_emb[i] = std::sin(0.11f * i) * 1.5f;
        h_upd[i] = std::cos(0.17f * i) * 0.7f;
        h_extra[i] = std::sin(0.29f * i) * 0.3f;
    }
    for (int d = 0; d < H; ++d) {
        h_nw1[d] = 0.8f + 0.01f * d;
        h_nw2[d] = 1.1f - 0.004f * d;
    }

    std::vector<float> ref_streams(M * num_res * H);
    std::vector<float> ref_out1(M * H), ref_out2(M * H);
    cpu_ref::wide_res_init_cpu(h_emb.data(), ref_streams.data(), M, H, num_res);
    cpu_ref::wide_res_write_and_dual_read_rmsnorm_cpu(
        ref_streams.data(), h_upd.data(), h_extra.data(),
        h_wlog.data(), h_rlog.data(), max_forget,
        h_read1.data(), h_nw1.data(), ref_out1.data(),
        h_read2.data(), h_nw2.data(), ref_out2.data(),
        M, H, num_res, eps);

    float *d_emb = nullptr, *d_streams = nullptr, *d_upd = nullptr, *d_extra = nullptr;
    float *d_wlog = nullptr, *d_rlog = nullptr, *d_read1 = nullptr, *d_read2 = nullptr;
    float *d_nw1 = nullptr, *d_nw2 = nullptr, *d_out1 = nullptr, *d_out2 = nullptr;

    chk(cudaMalloc(&d_emb, M * H * sizeof(float)), "malloc emb");
    chk(cudaMalloc(&d_streams, M * num_res * H * sizeof(float)), "malloc streams");
    chk(cudaMalloc(&d_upd, M * H * sizeof(float)), "malloc upd");
    chk(cudaMalloc(&d_extra, M * H * sizeof(float)), "malloc extra");
    chk(cudaMalloc(&d_wlog, num_res * sizeof(float)), "malloc wlog");
    chk(cudaMalloc(&d_rlog, num_res * sizeof(float)), "malloc rlog");
    chk(cudaMalloc(&d_read1, num_res * sizeof(float)), "malloc read1");
    chk(cudaMalloc(&d_read2, num_res * sizeof(float)), "malloc read2");
    chk(cudaMalloc(&d_nw1, H * sizeof(float)), "malloc nw1");
    chk(cudaMalloc(&d_nw2, H * sizeof(float)), "malloc nw2");
    chk(cudaMalloc(&d_out1, M * H * sizeof(float)), "malloc out1");
    chk(cudaMalloc(&d_out2, M * H * sizeof(float)), "malloc out2");

    chk(cudaMemcpy(d_emb, h_emb.data(), M * H * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    chk(cudaMemcpy(d_upd, h_upd.data(), M * H * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    chk(cudaMemcpy(d_extra, h_extra.data(), M * H * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    chk(cudaMemcpy(d_wlog, h_wlog.data(), num_res * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    chk(cudaMemcpy(d_rlog, h_rlog.data(), num_res * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    chk(cudaMemcpy(d_read1, h_read1.data(), num_res * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    chk(cudaMemcpy(d_read2, h_read2.data(), num_res * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    chk(cudaMemcpy(d_nw1, h_nw1.data(), H * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    chk(cudaMemcpy(d_nw2, h_nw2.data(), H * sizeof(float), cudaMemcpyHostToDevice), "h2d");

    launch_wide_res_init(d_emb, d_streams, M, H, num_res, nullptr);
    launch_wide_res_write(d_streams, d_upd, d_extra, d_wlog, d_rlog, max_forget, M, H, num_res, nullptr);
    launch_wide_res_read_rmsnorm(d_streams, d_read1, d_nw1, d_out1, M, H, num_res, eps, nullptr);

    std::vector<float> got_streams(M * num_res * H), got_out1(M * H), got_out2(M * H);
    chk(cudaMemcpy(got_streams.data(), d_streams, got_streams.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
    chk(cudaMemcpy(got_out1.data(), d_out1, got_out1.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
    check(max_abs_diff(got_streams, ref_streams) < 1e-5f && max_abs_diff(got_out1, ref_out1) < 1e-5f,
          "GPU launch_wide_res_init + write + read_rmsnorm match cpu_ref (<1e-5)");

    // Fused write + dual read parity
    launch_wide_res_init(d_emb, d_streams, M, H, num_res, nullptr);
    launch_wide_res_write_and_dual_read_rmsnorm(
        d_streams, d_upd, d_extra, d_wlog, d_rlog, max_forget,
        d_read1, d_nw1, d_out1, d_read2, d_nw2, d_out2, M, H, num_res, eps, nullptr);
    chk(cudaMemcpy(got_out1.data(), d_out1, got_out1.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
    chk(cudaMemcpy(got_out2.data(), d_out2, got_out2.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
    check(max_abs_diff(got_out1, ref_out1) < 1e-5f && max_abs_diff(got_out2, ref_out2) < 1e-5f,
          "GPU launch_wide_res_write_and_dual_read_rmsnorm matches cpu_ref (<1e-5)");

    // Clamped ReLU2, RMSNorm, LayerNorm, VecAdd
    std::vector<float> ref_cr = h_emb, ref_rms(M * H), ref_ln(M * H), ref_add(M * H);
    cpu_ref::clamped_relu2_cpu(ref_cr.data(), ref_cr.size(), 16.0f);
    cpu_ref::rmsnorm_f32_cpu(h_emb.data(), h_nw1.data(), ref_rms.data(), M, H, eps);
    cpu_ref::layernorm_f32_cpu(h_emb.data(), h_nw1.data(), h_nw2.data(), ref_ln.data(), M, H, eps);
    cpu_ref::vec_add_f32_cpu(h_emb.data(), h_upd.data(), ref_add.data(), M * H);

    launch_clamped_relu2_inplace(d_emb, M * H, 16.0f, nullptr);
    launch_rmsnorm_f32(d_upd, d_nw1, d_out1, M, H, eps, nullptr); // test rmsnorm on h_upd too? reuse d_emb copy first:
    chk(cudaMemcpy(got_out1.data(), d_emb, M * H * sizeof(float), cudaMemcpyDeviceToHost), "d2h cr");
    check(max_abs_diff(got_out1, ref_cr) < 1e-5f, "GPU launch_clamped_relu2_inplace matches cpu_ref");

    chk(cudaMemcpy(d_emb, h_emb.data(), M * H * sizeof(float), cudaMemcpyHostToDevice), "h2d emb");
    launch_rmsnorm_f32(d_emb, d_nw1, d_out1, M, H, eps, nullptr);
    launch_layernorm_f32(d_emb, d_nw1, h_nw2.size() ? d_nw2 : nullptr, d_out2, M, H, eps, nullptr);
    chk(cudaMemcpy(got_out1.data(), d_out1, M * H * sizeof(float), cudaMemcpyDeviceToHost), "d2h rms");
    chk(cudaMemcpy(got_out2.data(), d_out2, M * H * sizeof(float), cudaMemcpyDeviceToHost), "d2h ln");
    check(max_abs_diff(got_out1, ref_rms) < 1e-5f && max_abs_diff(got_out2, ref_ln) < 1e-5f,
          "GPU launch_rmsnorm_f32 & launch_layernorm_f32 match cpu_ref (<1e-5)");

    launch_vec_add_f32(d_emb, d_upd, d_out1, M * H, nullptr);
    chk(cudaMemcpy(got_out1.data(), d_out1, M * H * sizeof(float), cudaMemcpyDeviceToHost), "d2h add");
    check(max_abs_diff(got_out1, ref_add) < 1e-6f, "GPU launch_vec_add_f32 matches cpu_ref");

    chk(cudaFree(d_emb), "free");
    chk(cudaFree(d_streams), "free");
    chk(cudaFree(d_upd), "free");
    chk(cudaFree(d_extra), "free");
    chk(cudaFree(d_wlog), "free");
    chk(cudaFree(d_rlog), "free");
    chk(cudaFree(d_read1), "free");
    chk(cudaFree(d_read2), "free");
    chk(cudaFree(d_nw1), "free");
    chk(cudaFree(d_nw2), "free");
    chk(cudaFree(d_out1), "free");
    chk(cudaFree(d_out2), "free");
}

// 4. GDP Parity (general + fast DK=128/DV=64, M=1 decode & prefill Householder-3)
void run_gdp_case(int M, int H_QK, int H_V, int DK, int DV, int R, const char* label) {
    using namespace hf::nemochonk;
    const int conv_k = 4;
    const int q_dim = H_QK * DK;
    const int k_dim = H_QK * R * DK;
    const int v_dim = H_V * R * DV;
    const int C = q_dim + k_dim + v_dim;

    std::vector<float> h_qkv(M * C), h_conv_w(C * conv_k), h_conv_st(C * (conv_k - 1), 0.0f);
    std::vector<float> h_decay(M * H_V), h_beta_raw(M * H_V * R), h_alog(H_V), h_dt(H_V);
    std::vector<float> h_z(M * H_V * DV), h_onw(H_V * DV);

    for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = std::sin(0.07f * i) * 0.8f;
    for (size_t i = 0; i < h_conv_w.size(); ++i) h_conv_w[i] = std::cos(0.11f * i) * 0.25f;
    for (size_t i = 0; i < h_decay.size(); ++i) h_decay[i] = -1.0f + 0.5f * static_cast<float>(i % 7);
    for (size_t i = 0; i < h_beta_raw.size(); ++i) h_beta_raw[i] = std::sin(0.23f * i);
    for (int h = 0; h < H_V; ++h) {
        h_alog[h] = -0.4f + 0.1f * h;
        h_dt[h] = 0.2f * h;
    }
    for (size_t i = 0; i < h_z.size(); ++i) h_z[i] = std::cos(0.19f * i) * 1.2f;
    for (size_t i = 0; i < h_onw.size(); ++i) h_onw[i] = 0.9f + 0.01f * static_cast<float>(i % 19);

    // CPU reference pipeline
    std::vector<float> ref_qkv = h_qkv, ref_conv_st = h_conv_st;
    std::vector<float> ref_g(M * H_V), ref_beta(M * H_V * R);
    std::vector<float> ref_state(H_V * DV * DK, 0.0f), ref_out(M * H_V * DV, 0.0f);
    cpu_ref::gdp_conv1d_silu_cpu(ref_qkv.data(), h_conv_w.data(), ref_conv_st.data(), M, C, conv_k);
    cpu_ref::gdp_compute_gates_cpu(h_decay.data(), h_beta_raw.data(), h_alog.data(), h_dt.data(),
                                   true, -5.0f, ref_g.data(), ref_beta.data(), M, H_V, R);
    cpu_ref::gdp_recurrence_h3_cpu(ref_qkv.data(), ref_g.data(), ref_beta.data(),
                                   ref_state.data(), ref_out.data(), M, H_QK, H_V, DK, DV, R);
    cpu_ref::gdp_mamba2_gate_and_norm_cpu(ref_out.data(), h_z.data(), h_onw.data(), M, H_V, DV, 1e-5f);

    float *d_qkv = nullptr, *d_cw = nullptr, *d_cst = nullptr;
    float *d_dec = nullptr, *d_braw = nullptr, *d_alog = nullptr, *d_dt = nullptr;
    float *d_g = nullptr, *d_beta = nullptr, *d_st = nullptr, *d_out = nullptr;
    float *d_z = nullptr, *d_onw = nullptr;

    chk(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(float)), "malloc qkv");
    chk(cudaMalloc(&d_cw, h_conv_w.size() * sizeof(float)), "malloc cw");
    chk(cudaMalloc(&d_cst, h_conv_st.size() * sizeof(float)), "malloc cst");
    chk(cudaMalloc(&d_dec, h_decay.size() * sizeof(float)), "malloc dec");
    chk(cudaMalloc(&d_braw, h_beta_raw.size() * sizeof(float)), "malloc braw");
    chk(cudaMalloc(&d_alog, h_alog.size() * sizeof(float)), "malloc alog");
    chk(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)), "malloc dt");
    chk(cudaMalloc(&d_g, ref_g.size() * sizeof(float)), "malloc g");
    chk(cudaMalloc(&d_beta, ref_beta.size() * sizeof(float)), "malloc beta");
    chk(cudaMalloc(&d_st, ref_state.size() * sizeof(float)), "malloc st");
    chk(cudaMalloc(&d_out, ref_out.size() * sizeof(float)), "malloc out");
    chk(cudaMalloc(&d_z, h_z.size() * sizeof(float)), "malloc z");
    chk(cudaMalloc(&d_onw, h_onw.size() * sizeof(float)), "malloc onw");

    chk(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    chk(cudaMemcpy(d_cw, h_conv_w.data(), h_conv_w.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    chk(cudaMemset(d_cst, 0, h_conv_st.size() * sizeof(float)), "memset");
    chk(cudaMemcpy(d_dec, h_decay.data(), h_decay.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    chk(cudaMemcpy(d_braw, h_beta_raw.data(), h_beta_raw.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    chk(cudaMemcpy(d_alog, h_alog.data(), h_alog.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    chk(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    chk(cudaMemset(d_st, 0, ref_state.size() * sizeof(float)), "memset");
    chk(cudaMemcpy(d_z, h_z.data(), h_z.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    chk(cudaMemcpy(d_onw, h_onw.data(), h_onw.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");

    launch_gdp_conv1d_silu(d_qkv, d_cw, d_cst, M, C, conv_k, nullptr);
    launch_gdp_compute_gates(d_dec, d_braw, d_alog, d_dt, true, -5.0f, d_g, d_beta, M, H_V, R, nullptr);
    launch_gdp_recurrence_h3(d_qkv, d_g, d_beta, d_st, d_out, M, H_QK, H_V, DK, DV, R, nullptr);
    launch_gdp_mamba2_gate_and_norm(d_out, d_z, d_onw, M, H_V, DV, 1e-5f, nullptr);

    std::vector<float> got_out(ref_out.size()), got_state(ref_state.size());
    chk(cudaMemcpy(got_out.data(), d_out, got_out.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h out");
    chk(cudaMemcpy(got_state.data(), d_st, got_state.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h st");
    check(max_abs_diff(got_out, ref_out) < 1e-4f && max_abs_diff(got_state, ref_state) < 1e-4f, label);

    chk(cudaFree(d_qkv), "free");
    chk(cudaFree(d_cw), "free");
    chk(cudaFree(d_cst), "free");
    chk(cudaFree(d_dec), "free");
    chk(cudaFree(d_braw), "free");
    chk(cudaFree(d_alog), "free");
    chk(cudaFree(d_dt), "free");
    chk(cudaFree(d_g), "free");
    chk(cudaFree(d_beta), "free");
    chk(cudaFree(d_st), "free");
    chk(cudaFree(d_out), "free");
    chk(cudaFree(d_z), "free");
    chk(cudaFree(d_onw), "free");
}

void test_gdp_parity() {
    run_gdp_case(1, 2, 4, 16, 8, 3, "GPU GDP M=1 decode (general DK=16,DV=8,R=3) matches cpu_ref");
    run_gdp_case(4, 2, 4, 16, 8, 3, "GPU GDP M=4 prefill (general DK=16,DV=8,R=3) matches cpu_ref");
    run_gdp_case(1, 2, 2, 128, 64, 3, "GPU GDP M=1 decode (fast DK=128,DV=64,R=3) matches cpu_ref");
    run_gdp_case(3, 2, 2, 128, 64, 3, "GPU GDP M=3 prefill (fast DK=128,DV=64,R=3) matches cpu_ref");
}

// 5. DSA Parity (indexer + sparse MQA)
void run_dsa_case(int past_len, int M, int n_heads, int D, int idx_h, int idx_d, int topk, const char* label) {
    using namespace hf::nemochonk;
    const int max_seq = past_len + M;
    const size_t kv_bytes = static_cast<size_t>(max_seq) * dsa_kv_row_bytes(D);
    const size_t idx_bytes = static_cast<size_t>(max_seq) * dsa_idx_k_row_bytes(idx_d);

    std::vector<float> h_k(max_seq * D), h_v(max_seq * D), h_ik(max_seq * idx_d);
    std::vector<float> h_kw(idx_d), h_kb(idx_d);
    std::vector<float> h_q(M * n_heads * D), h_iq(M * idx_h * idx_d), h_iw(M * idx_h);

    for (size_t i = 0; i < h_k.size(); ++i) h_k[i] = std::sin(0.09f * i);
    for (size_t i = 0; i < h_v.size(); ++i) h_v[i] = std::cos(0.11f * i);
    for (size_t i = 0; i < h_ik.size(); ++i) h_ik[i] = std::sin(0.13f * i) + ((i / idx_d) % 3 == 0 ? 1.5f : 0.0f);
    for (int d = 0; d < idx_d; ++d) {
        h_kw[d] = 0.85f + 0.002f * d;
        h_kb[d] = 0.05f - 0.001f * d;
    }
    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = std::cos(0.07f * i);
    for (size_t i = 0; i < h_iq.size(); ++i) h_iq[i] = std::sin(0.15f * i);
    for (size_t i = 0; i < h_iw.size(); ++i) h_iw[i] = 0.8f + 0.1f * static_cast<float>(i % 5);

    std::vector<uint8_t> ref_kv(kv_bytes, 0), ref_idx_k(idx_bytes, 0);
    std::vector<float> ref_iq(M * idx_h * idx_d), ref_iws(M * idx_h);
    std::vector<int32_t> ref_idx(M * topk, -1), ref_cnt(M, 0);
    std::vector<float> ref_out(M * n_heads * D, 0.0f);
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    cpu_ref::dsa_kv_quant_store_fp8_cpu(h_k.data(), h_v.data(), ref_kv.data(), 0, max_seq, max_seq, D);
    cpu_ref::dsa_idx_k_quant_store_fp8_cpu(
        h_ik.data(), h_kw.data(), h_kb.data(), 1e-6f, ref_idx_k.data(), 0, max_seq, max_seq, idx_d);
    cpu_ref::dsa_idx_q_prepare_cpu(h_iq.data(), h_iw.data(), ref_iq.data(), ref_iws.data(), M, idx_h, idx_d);
    cpu_ref::dsa_idx_score_topk_cpu(
        ref_iq.data(), ref_iws.data(), ref_idx_k.data(), nullptr,
        ref_idx.data(), ref_cnt.data(), past_len, M, idx_h, idx_d, topk);
    cpu_ref::dsa_sparse_mqa_cpu(
        h_q.data(), ref_kv.data(), ref_idx.data(), ref_cnt.data(),
        ref_out.data(), past_len, M, n_heads, D, topk, scale);

    float *d_k = nullptr, *d_v = nullptr, *d_ik = nullptr, *d_kw = nullptr, *d_kb = nullptr;
    float *d_q = nullptr, *d_iq = nullptr, *d_iw = nullptr, *d_iq_out = nullptr, *d_iws = nullptr;
    float *d_scores = nullptr, *d_out = nullptr;
    uint8_t *d_kv_cache = nullptr, *d_idx_cache = nullptr;
    int32_t *d_idx = nullptr, *d_cnt = nullptr;

    chk(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "malloc k");
    chk(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "malloc v");
    chk(cudaMalloc(&d_ik, h_ik.size() * sizeof(float)), "malloc ik");
    chk(cudaMalloc(&d_kw, h_kw.size() * sizeof(float)), "malloc kw");
    chk(cudaMalloc(&d_kb, h_kb.size() * sizeof(float)), "malloc kb");
    chk(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "malloc q");
    chk(cudaMalloc(&d_iq, h_iq.size() * sizeof(float)), "malloc iq");
    chk(cudaMalloc(&d_iw, h_iw.size() * sizeof(float)), "malloc iw");
    chk(cudaMalloc(&d_iq_out, h_iq.size() * sizeof(float)), "malloc iq_out");
    chk(cudaMalloc(&d_iws, h_iw.size() * sizeof(float)), "malloc iws");
    chk(cudaMalloc(&d_scores, M * max_seq * sizeof(float)), "malloc scores");
    chk(cudaMalloc(&d_out, ref_out.size() * sizeof(float)), "malloc out");
    chk(cudaMalloc(&d_kv_cache, kv_bytes), "malloc kv_cache");
    chk(cudaMalloc(&d_idx_cache, idx_bytes), "malloc idx_cache");
    chk(cudaMalloc(&d_idx, M * topk * sizeof(int32_t)), "malloc idx");
    chk(cudaMalloc(&d_cnt, M * sizeof(int32_t)), "malloc cnt");

    chk(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    chk(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    chk(cudaMemcpy(d_ik, h_ik.data(), h_ik.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    chk(cudaMemcpy(d_kw, h_kw.data(), h_kw.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    chk(cudaMemcpy(d_kb, h_kb.data(), h_kb.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    chk(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    chk(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    chk(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");

    launch_dsa_kv_quant_store_fp8(d_k, d_v, d_kv_cache, 0, max_seq, max_seq, D, nullptr);
    launch_dsa_idx_k_quant_store_fp8(d_ik, d_kw, d_kb, 1e-6f, d_idx_cache, 0, max_seq, max_seq, idx_d, nullptr);
    launch_dsa_idx_q_prepare(d_iq, d_iw, d_iq_out, d_iws, M, idx_h, idx_d, nullptr);
    launch_dsa_idx_score_topk(d_iq_out, d_iws, d_idx_cache, d_scores, d_idx, d_cnt, past_len, M, idx_h, idx_d, topk, nullptr);
    launch_dsa_sparse_mqa_fp8(d_q, d_kv_cache, d_idx, d_cnt, d_out, past_len, M, n_heads, D, topk, scale, nullptr);

    std::vector<int32_t> got_cnt(M);
    std::vector<float> got_out(ref_out.size());
    chk(cudaMemcpy(got_cnt.data(), d_cnt, M * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h cnt");
    chk(cudaMemcpy(got_out.data(), d_out, got_out.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h out");
    check(got_cnt == ref_cnt && max_abs_diff(got_out, ref_out) < 5e-3f, label);

    chk(cudaFree(d_k), "free");
    chk(cudaFree(d_v), "free");
    chk(cudaFree(d_ik), "free");
    chk(cudaFree(d_kw), "free");
    chk(cudaFree(d_kb), "free");
    chk(cudaFree(d_q), "free");
    chk(cudaFree(d_iq), "free");
    chk(cudaFree(d_iw), "free");
    chk(cudaFree(d_iq_out), "free");
    chk(cudaFree(d_iws), "free");
    chk(cudaFree(d_scores), "free");
    chk(cudaFree(d_out), "free");
    chk(cudaFree(d_kv_cache), "free");
    chk(cudaFree(d_idx_cache), "free");
    chk(cudaFree(d_idx), "free");
    chk(cudaFree(d_cnt), "free");
}

void test_dsa_parity() {
    run_dsa_case(2, 2, 4, 256, 4, 128, 16, "GPU DSA dense D=256 idx_d=128 matches cpu_ref");
    run_dsa_case(10, 2, 4, 256, 4, 128, 4, "GPU DSA sparse topk=4 D=256 idx_d=128 matches cpu_ref");
    run_dsa_case(10, 2, 4, 64, 2, 32, 4, "GPU DSA sparse topk=4 general D=64 idx_d=32 matches cpu_ref");
}

// 6. Router TopK + Fused MoE M=1 & Grouped M=4 Parity
void test_router_and_mxfp4_moe_parity() {
    using namespace hf::nemochonk;

    // 6a. Router Top-K (w32 E=64 and smem E=512)
    for (int E : {64, 512}) {
        const int M = 3, K = 10;
        const float routed_scale = 3.16f;
        std::vector<float> h_logits(M * E), h_bias(E);
        for (int i = 0; i < M * E; ++i) h_logits[i] = std::sin(0.31f * i) * 3.0f;
        for (int e = 0; e < E; ++e) h_bias[e] = 0.25f * std::cos(0.41f * e);

        std::vector<int32_t> ref_ids(M * K), got_ids(M * K);
        std::vector<float> ref_w(M * K), got_w(M * K);
        cpu_ref::router_topk_cpu(h_logits.data(), h_bias.data(), false, routed_scale,
                                 ref_ids.data(), ref_w.data(), M, E, K);

        float *d_logits = nullptr, *d_bias = nullptr, *d_w = nullptr;
        int32_t* d_ids = nullptr;
        chk(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)), "malloc logits");
        chk(cudaMalloc(&d_bias, h_bias.size() * sizeof(float)), "malloc bias");
        chk(cudaMalloc(&d_w, M * K * sizeof(float)), "malloc w");
        chk(cudaMalloc(&d_ids, M * K * sizeof(int32_t)), "malloc ids");
        chk(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");

        launch_nemochonk_router_topk(d_logits, d_bias, false, routed_scale, d_ids, d_w, M, E, K, nullptr);
        chk(cudaMemcpy(got_ids.data(), d_ids, got_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h ids");
        chk(cudaMemcpy(got_w.data(), d_w, got_w.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h w");
        check(got_ids == ref_ids && max_abs_diff(got_w, ref_w) < 1e-5f,
              E == 64 ? "GPU launch_nemochonk_router_topk (E=64 w32) matches cpu_ref"
                      : "GPU launch_nemochonk_router_topk (E=512 smem) matches cpu_ref");

        chk(cudaFree(d_logits), "free");
        chk(cudaFree(d_bias), "free");
        chk(cudaFree(d_w), "free");
        chk(cudaFree(d_ids), "free");
    }

    // 6b. Fused MoE M=1: quant_act_int8_active + w1_clamped_relu2_m1 + w2_accum_m1
    {
        const int max_k = 4, num_active = 3, L = 64, FF = 64;
        const float clamp_scale = 16.0f;
        std::vector<float> h_x(L);
        for (int i = 0; i < L; ++i) h_x[i] = std::sin(0.21f * i) * 1.8f;

        std::vector<int8_t> h_xq;
        std::vector<float> h_xs;
        quant_act_int8_cpu_ref(h_x.data(), h_xq, h_xs, 1, L);
        const std::vector<float> x_deq = dequant_int8_act(h_xq, h_xs, 1, L);

        Mxfp4MoeM1Desc h_desc{};
        std::vector<std::vector<uint8_t>> hw1q(num_active), hw1s(num_active), hw2q(num_active), hw2s(num_active);
        std::vector<uint8_t*> dw1q(num_active), dw1s(num_active), dw2q(num_active), dw2s(num_active);
        for (int k = 0; k < num_active; ++k) {
            fill_mxfp4_weights(hw1q[k], hw1s[k], FF, L, 100 + k);
            fill_mxfp4_weights(hw2q[k], hw2s[k], L, FF, 200 + k);
            chk(cudaMalloc(&dw1q[k], hw1q[k].size()), "malloc w1q");
            chk(cudaMalloc(&dw1s[k], hw1s[k].size()), "malloc w1s");
            chk(cudaMalloc(&dw2q[k], hw2q[k].size()), "malloc w2q");
            chk(cudaMalloc(&dw2s[k], hw2s[k].size()), "malloc w2s");
            chk(cudaMemcpy(dw1q[k], hw1q[k].data(), hw1q[k].size(), cudaMemcpyHostToDevice), "h2d");
            chk(cudaMemcpy(dw1s[k], hw1s[k].data(), hw1s[k].size(), cudaMemcpyHostToDevice), "h2d");
            chk(cudaMemcpy(dw2q[k], hw2q[k].data(), hw2q[k].size(), cudaMemcpyHostToDevice), "h2d");
            chk(cudaMemcpy(dw2s[k], hw2s[k].data(), hw2s[k].size(), cudaMemcpyHostToDevice), "h2d");
            h_desc.w1_q[k] = dw1q[k];
            h_desc.w1_s[k] = dw1s[k];
            h_desc.w2_q[k] = dw2q[k];
            h_desc.w2_s[k] = dw2s[k];
            h_desc.w[k] = 0.5f + 0.4f * k;
        }

        Mxfp4MoeM1Desc* d_desc = nullptr;
        int32_t* d_num_active = nullptr;
        int8_t *d_xq = nullptr, *d_iq = nullptr;
        float *d_xs = nullptr, *d_inter = nullptr, *d_is = nullptr, *d_y = nullptr;
        chk(cudaMalloc(&d_desc, sizeof(Mxfp4MoeM1Desc)), "malloc desc");
        chk(cudaMalloc(&d_num_active, sizeof(int32_t)), "malloc num_active");
        chk(cudaMalloc(&d_xq, L), "malloc xq");
        chk(cudaMalloc(&d_xs, (L / 32) * sizeof(float)), "malloc xs");
        chk(cudaMalloc(&d_inter, max_k * FF * sizeof(float)), "malloc inter");
        chk(cudaMalloc(&d_iq, max_k * FF), "malloc iq");
        chk(cudaMalloc(&d_is, max_k * (FF / 32) * sizeof(float)), "malloc is");
        chk(cudaMalloc(&d_y, L * sizeof(float)), "malloc y");

        chk(cudaMemcpy(d_desc, &h_desc, sizeof(Mxfp4MoeM1Desc), cudaMemcpyHostToDevice), "h2d desc");
        chk(cudaMemcpy(d_num_active, &num_active, sizeof(int32_t), cudaMemcpyHostToDevice), "h2d nact");
        chk(cudaMemcpy(d_xq, h_xq.data(), L, cudaMemcpyHostToDevice), "h2d xq");
        chk(cudaMemcpy(d_xs, h_xs.data(), (L / 32) * sizeof(float), cudaMemcpyHostToDevice), "h2d xs");

        launch_mxfp4_moe_w1_clamped_relu2_m1(
            d_desc, d_num_active, d_xq, d_xs, d_inter, max_k, L, FF, clamp_scale, nullptr);
        launch_mxfp4_quant_act_int8_active(d_inter, d_iq, d_is, d_num_active, max_k, FF, nullptr);
        launch_mxfp4_moe_w2_accum_m1(
            d_desc, d_num_active, d_iq, d_is, d_y, max_k, L, FF, nullptr, false);

        std::vector<float> got_inter(num_active * FF), got_y(L);
        std::vector<int8_t> got_iq(num_active * FF);
        std::vector<float> got_is(num_active * (FF / 32));
        chk(cudaMemcpy(got_inter.data(), d_inter, got_inter.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h inter");
        chk(cudaMemcpy(got_iq.data(), d_iq, got_iq.size(), cudaMemcpyDeviceToHost), "d2h iq");
        chk(cudaMemcpy(got_is.data(), d_is, got_is.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h is");
        chk(cudaMemcpy(got_y.data(), d_y, L * sizeof(float), cudaMemcpyDeviceToHost), "d2h y");

        // CPU reference
        std::vector<float> ref_inter(num_active * FF, 0.0f);
        std::vector<const uint8_t*> w2q_ptrs(num_active), w2s_ptrs(num_active);
        for (int k = 0; k < num_active; ++k) {
            mxfp4_moe_w1_clamped_relu2_rows_cpu(
                hw1q[k].data(), hw1s[k].data(), x_deq.data(),
                ref_inter.data() + k * FF, 0, FF, L, clamp_scale);
            w2q_ptrs[k] = hw2q[k].data();
            w2s_ptrs[k] = hw2s[k].data();
        }
        const std::vector<float> inter_deq = dequant_int8_act(got_iq, got_is, num_active, FF);
        std::vector<float> ref_y(L, 0.0f);
        mxfp4_moe_w2_accum_rows_cpu(
            w2q_ptrs.data(), w2s_ptrs.data(), h_desc.w, inter_deq.data(),
            num_active, ref_y.data(), 0, L, L, FF);

        check(max_abs_diff(got_inter, ref_inter) < 1e-2f && max_abs_diff(got_y, ref_y) < 1e-2f,
              "GPU M=1 fused MoE (w1_clamped_relu2_m1 + quant_act_active + w2_accum_m1) matches CPU ref");

        for (int k = 0; k < num_active; ++k) {
            chk(cudaFree(dw1q[k]), "free");
            chk(cudaFree(dw1s[k]), "free");
            chk(cudaFree(dw2q[k]), "free");
            chk(cudaFree(dw2s[k]), "free");
        }
        chk(cudaFree(d_desc), "free");
        chk(cudaFree(d_num_active), "free");
        chk(cudaFree(d_xq), "free");
        chk(cudaFree(d_xs), "free");
        chk(cudaFree(d_inter), "free");
        chk(cudaFree(d_iq), "free");
        chk(cudaFree(d_is), "free");
        chk(cudaFree(d_y), "free");
    }

    // 6c. Grouped MoE M=4 (W4A32 direct path)
    {
        const int M = 4, num_experts = 2, L = 64, FF = 64;
        const float clamp_scale = 16.0f;
        std::vector<float> h_x(M * L);
        for (int i = 0; i < M * L; ++i) h_x[i] = std::cos(0.13f * i) * 1.4f;

        std::vector<int32_t> h_slots = {0, 2, 1, 3}; // 2 slots for expert 0, 2 slots for expert 1
        std::vector<float> h_weights = {1.5f, 2.0f, 1.2f, 1.8f};
        std::vector<Mxfp4MoeExpertDesc> h_exps(num_experts);
        std::vector<std::vector<uint8_t>> hw1q(num_experts), hw1s(num_experts), hw2q(num_experts), hw2s(num_experts);
        std::vector<uint8_t*> dw1q(num_experts), dw1s(num_experts), dw2q(num_experts), dw2s(num_experts);

        for (int e = 0; e < num_experts; ++e) {
            fill_mxfp4_weights(hw1q[e], hw1s[e], FF, L, 300 + e);
            fill_mxfp4_weights(hw2q[e], hw2s[e], L, FF, 400 + e);
            chk(cudaMalloc(&dw1q[e], hw1q[e].size()), "malloc");
            chk(cudaMalloc(&dw1s[e], hw1s[e].size()), "malloc");
            chk(cudaMalloc(&dw2q[e], hw2q[e].size()), "malloc");
            chk(cudaMalloc(&dw2s[e], hw2s[e].size()), "malloc");
            chk(cudaMemcpy(dw1q[e], hw1q[e].data(), hw1q[e].size(), cudaMemcpyHostToDevice), "h2d");
            chk(cudaMemcpy(dw1s[e], hw1s[e].data(), hw1s[e].size(), cudaMemcpyHostToDevice), "h2d");
            chk(cudaMemcpy(dw2q[e], hw2q[e].data(), hw2q[e].size(), cudaMemcpyHostToDevice), "h2d");
            chk(cudaMemcpy(dw2s[e], hw2s[e].data(), hw2s[e].size(), cudaMemcpyHostToDevice), "h2d");
            h_exps[e].w1_q = dw1q[e];
            h_exps[e].w1_s = dw1s[e];
            h_exps[e].w2_q = dw2q[e];
            h_exps[e].w2_s = dw2s[e];
            h_exps[e].tok_start = e * 2;
            h_exps[e].tok_count = 2;
        }

        Mxfp4MoeExpertDesc* d_exps = nullptr;
        int32_t* d_slots = nullptr;
        float *d_x = nullptr, *d_inter = nullptr, *d_sw = nullptr, *d_y = nullptr;
        chk(cudaMalloc(&d_exps, num_experts * sizeof(Mxfp4MoeExpertDesc)), "malloc");
        chk(cudaMalloc(&d_slots, h_slots.size() * sizeof(int32_t)), "malloc");
        chk(cudaMalloc(&d_sw, h_weights.size() * sizeof(float)), "malloc");
        chk(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc");
        chk(cudaMalloc(&d_inter, h_slots.size() * FF * sizeof(float)), "malloc");
        chk(cudaMalloc(&d_y, M * L * sizeof(float)), "malloc");

        chk(cudaMemcpy(d_exps, h_exps.data(), num_experts * sizeof(Mxfp4MoeExpertDesc), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_sw, h_weights.data(), h_weights.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemset(d_y, 0, M * L * sizeof(float)), "memset");

        launch_mxfp4_moe_grouped_w1_clamped_relu2(
            d_exps, num_experts, d_slots, d_x, d_inter, L, FF, clamp_scale, nullptr);
        launch_mxfp4_moe_grouped_w2_accum(
            d_exps, num_experts, d_slots, d_sw, d_inter, d_y, L, FF, nullptr);

        std::vector<float> got_y(M * L);
        chk(cudaMemcpy(got_y.data(), d_y, M * L * sizeof(float), cudaMemcpyDeviceToHost), "d2h");

        std::vector<float> ref_y(M * L, 0.0f);
        for (int e = 0; e < num_experts; ++e) {
            for (int t = 0; t < h_exps[e].tok_count; ++t) {
                const int slot = h_exps[e].tok_start + t;
                const int tok = h_slots[slot];
                const float w = h_weights[slot];
                std::vector<float> inter(FF, 0.0f), y_tok(L, 0.0f);
                mxfp4_moe_w1_clamped_relu2_rows_cpu(
                    hw1q[e].data(), hw1s[e].data(), h_x.data() + tok * L,
                    inter.data(), 0, FF, L, clamp_scale);
                const uint8_t* w2q_p = hw2q[e].data();
                const uint8_t* w2s_p = hw2s[e].data();
                mxfp4_moe_w2_accum_rows_cpu(&w2q_p, &w2s_p, &w, inter.data(), 1, y_tok.data(), 0, L, L, FF);
                for (int d = 0; d < L; ++d) ref_y[tok * L + d] += y_tok[d];
            }
        }
        check(max_abs_diff(got_y, ref_y) < 1e-3f,
              "GPU launch_mxfp4_moe_grouped_w1_clamped_relu2 + w2_accum M=4 matches CPU ref");

        for (int e = 0; e < num_experts; ++e) {
            chk(cudaFree(dw1q[e]), "free");
            chk(cudaFree(dw1s[e]), "free");
            chk(cudaFree(dw2q[e]), "free");
            chk(cudaFree(dw2s[e]), "free");
        }
        chk(cudaFree(d_exps), "free");
        chk(cudaFree(d_slots), "free");
        chk(cudaFree(d_sw), "free");
        chk(cudaFree(d_x), "free");
        chk(cudaFree(d_inter), "free");
        chk(cudaFree(d_y), "free");
    }
}

} // namespace

int main() {
    test_mxfp4_quant_and_w4a8_gemv();
    test_mxfp8_bf16_linear_and_argmax();
    test_wide_residual_and_elementwise();
    test_gdp_parity();
    test_dsa_parity();
    test_router_and_mxfp4_moe_parity();

    std::printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
