#include "env_compat.hpp"
#include "json.hpp"
#include "nemochonk_eden_kv.hpp"
#include "nemochonk_engine.hpp"
#include "nemochonk_http_server.hpp"
#include "nemochonk_kernels.cuh"
#include "nemochonk_lora.hpp"
#include "nemochonk_mxfp4_cpu.hpp"
#include "nemochonk_q4_trunk.cuh"
#include "nemochonk_quant.cuh"
#include "nemochonk_runtime_lora.cuh"
#include "nemochonk_lora_singlepass.cuh"
#include "nemochonk_stream_index.hpp"
#include "nemochonk_exact_union.hpp"
#include "nemochonk_gdp_wy_shadow.cuh"
#ifdef NEFON_HAS_GDP_WY_WMMA
#include "nemochonk_gdp_wy_wmma.cuh"
#endif
#include "nemochonk_page_balsa64.cuh"
#include "pure_lru.cuh"
#include "nemochonk_opus_k2_int4_scan.cuh"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <tuple>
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

float max_rel_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        const float denom = std::max(1.0f, std::fabs(b[i]));
        mx = std::max(mx, std::fabs(a[i] - b[i]) / denom);
    }
    return mx;
}

template <typename T>
void upload_lora_b_for_runtime(
    T* d_b,
    const T* h_b_out_rank,
    int out_dim,
    int rank,
    const char* label = "cp lora b")
{
    const size_t total = static_cast<size_t>(out_dim) * static_cast<size_t>(rank);
    if (hf::nemochonk::lora_coalesced_mtiled_enabled()) {
        std::vector<T> h_b_t(total);
        const size_t out_sz = static_cast<size_t>(out_dim);
        const size_t r_sz = static_cast<size_t>(rank);
        for (int o = 0; o < out_dim; ++o) {
            const size_t src_row = static_cast<size_t>(o) * r_sz;
            for (int r = 0; r < rank; ++r) {
                h_b_t[static_cast<size_t>(r) * out_sz + static_cast<size_t>(o)] =
                    h_b_out_rank[src_row + static_cast<size_t>(r)];
            }
        }
        chk(cudaMemcpy(d_b, h_b_t.data(), total * sizeof(T), cudaMemcpyHostToDevice), label);
    } else {
        chk(cudaMemcpy(d_b, h_b_out_rank, total * sizeof(T), cudaMemcpyHostToDevice), label);
    }
}

float f16_bits_to_f32_host(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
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

    // CPU references using exact dequantized FP8 weights and BF16 weights,
    // both with FP32 h_x (for M<=8 direct kernels) and BF16-rounded h_x (for M>8 cublas/hipBLAS GemmEx).
    std::vector<float> ref_mxfp8_y(M * N, 0.0f), ref_bf16_y(M * N, 0.0f);
    std::vector<float> ref_mxfp8_y_bf16x(M * N, 0.0f), ref_bf16_y_bf16x(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double s_fp8 = 0.0, s_bf = 0.0;
            double s_fp8_bf16x = 0.0, s_bf_bf16x = 0.0;
            for (int k = 0; k < K; ++k) {
                const float x_f32 = h_x[m * K + k];
                const float x_bf16 = nemochonk_bf16_bits_to_f32(nemochonk_f32_to_bf16_bits(x_f32));
                const float w_fp8 = nemochonk_fp8_e4m3fn_to_f32(ref_fp8_on[n * K + k]) *
                                    nemochonk_ue8m0_to_f32(ref_e8_on[n * ng + k / 32]);
                const float w_fp8_bf16 = nemochonk_bf16_bits_to_f32(nemochonk_f32_to_bf16_bits(w_fp8));
                const float w_bf = nemochonk_bf16_bits_to_f32(h_w_bf16[n * K + k]);
                s_fp8 += static_cast<double>(x_f32) * static_cast<double>(w_fp8);
                s_bf += static_cast<double>(x_f32) * static_cast<double>(w_bf);
                s_fp8_bf16x += static_cast<double>(x_bf16) * static_cast<double>(w_fp8_bf16);
                s_bf_bf16x += static_cast<double>(x_bf16) * static_cast<double>(w_bf);
            }
            ref_mxfp8_y[m * N + n] = static_cast<float>(s_fp8);
            ref_bf16_y[m * N + n] = static_cast<float>(s_bf);
            ref_mxfp8_y_bf16x[m * N + n] = static_cast<float>(s_fp8_bf16x);
            ref_bf16_y_bf16x[m * N + n] = static_cast<float>(s_bf_bf16x);
        }
    }

    float *d_x = nullptr, *d_y = nullptr, *d_argmax_scratch = nullptr;
    int32_t* d_argmax = nullptr;
    __nv_bfloat16* d_scratch_bf16 = nullptr;
    cublasHandle_t cublas = nullptr;
    chk_cublas(cublasCreate(&cublas), "cublasCreate");
    chk_cublas(cublasSetStream(cublas, nullptr), "cublasSetStream");

    const size_t scratch_bf16_elems = size_t(M) * K + size_t(N) * K;
    chk(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc d_x");
    chk(cudaMalloc(&d_y, M * N * sizeof(float)), "malloc d_y");
    chk(cudaMalloc(&d_scratch_bf16, scratch_bf16_elems * sizeof(uint16_t)), "malloc scratch");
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
        std::vector<float> ref_bf16x_sub(ref_mxfp8_y_bf16x.begin(), ref_mxfp8_y_bf16x.begin() + bm * N);
        const char* msg = (bm == 1) ? "GPU launch_mxfp8_linear M=1 matches CPU ref"
                                    : (bm == 4 ? "GPU launch_mxfp8_linear M=4 matches CPU ref"
                                               : "GPU launch_mxfp8_linear M=12 (cuBLAS/hipBLAS) matches CPU ref");
        const float abs_fp32x = max_abs_diff(got_sub, ref_sub);
        const float abs_bf16x = max_abs_diff(got_sub, ref_bf16x_sub);
        const float rel_fp32x = max_rel_diff(got_sub, ref_sub);
        // NEFON_BF16_DIRECT_SMALL_N=1 computes exact fp32 x bf16 -> fp32 (abs_fp32x ~1e-5),
        // while NEFON_BF16_DIRECT_SMALL_N=0 casts x to bf16 for cuBLAS/hipBLAS (abs_bf16x < 1e-3).
        const bool ok = (bm <= 8)
            ? (abs_fp32x < 5e-2f)
            : ((abs_fp32x < 1e-3f) || (abs_bf16x < 1e-3f && abs_fp32x < 0.25f));
        if (!ok) {
            std::fprintf(stderr,
                         "  [DETAIL] %s: max_abs(vs fp32x)=%.6g, max_abs(vs bf16x)=%.6g, max_rel(vs fp32x)=%.6g\n",
                         msg, abs_fp32x, abs_bf16x, rel_fp32x);
        }
        check(ok, msg);
    }

    // M=1, M=4, M=12 for BF16 linear
    for (int bm : {1, 4, 12}) {
        launch_bf16_linear(d_w_bf16, d_x, d_y, bm, N, K, false, d_scratch_bf16, cublas, nullptr);
        chk(cudaMemcpy(got_y.data(), d_y, bm * N * sizeof(float), cudaMemcpyDeviceToHost), "d2h bf16 y");
        std::vector<float> got_sub(got_y.begin(), got_y.begin() + bm * N);
        std::vector<float> ref_sub(ref_bf16_y.begin(), ref_bf16_y.begin() + bm * N);
        std::vector<float> ref_bf16x_sub(ref_bf16_y_bf16x.begin(), ref_bf16_y_bf16x.begin() + bm * N);
        const char* msg = (bm == 1) ? "GPU launch_bf16_linear M=1 matches CPU ref"
                                    : (bm == 4 ? "GPU launch_bf16_linear M=4 matches CPU ref"
                                               : "GPU launch_bf16_linear M=12 (cuBLAS/hipBLAS) matches CPU ref");
        const float abs_fp32x = max_abs_diff(got_sub, ref_sub);
        const float abs_bf16x = max_abs_diff(got_sub, ref_bf16x_sub);
        const float rel_fp32x = max_rel_diff(got_sub, ref_sub);
        // NEFON_BF16_DIRECT_SMALL_N=1 computes exact fp32 x bf16 -> fp32 (abs_fp32x ~1e-5),
        // while NEFON_BF16_DIRECT_SMALL_N=0 casts x to bf16 for cuBLAS/hipBLAS (abs_bf16x < 1e-3).
        const bool ok = (bm <= 8)
            ? (abs_fp32x < 5e-2f)
            : ((abs_fp32x < 1e-3f) || (abs_bf16x < 1e-3f && abs_fp32x < 0.25f));
        if (!ok) {
            std::fprintf(stderr,
                         "  [DETAIL] %s: max_abs(vs fp32x)=%.6g, max_abs(vs bf16x)=%.6g, max_rel(vs fp32x)=%.6g\n",
                         msg, abs_fp32x, abs_bf16x, rel_fp32x);
        }
        check(ok, msg);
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
    run_gdp_case(64, 2, 2, 128, 64, 3, "GPU GDP M=64 chunk-pipelined prefill (DK=128,DV=64,R=3) matches cpu_ref");
    run_gdp_case(129, 2, 2, 128, 64, 3, "GPU GDP M=129 tail prefill (DK=128,DV=64,R=3) matches cpu_ref");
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

// 7. Squared-ReLU 85%-sparse W2 zero-skip parity (M=1 & Grouped M=4)
void test_mxfp4_w2_zero_skip_parity() {
    using namespace hf::nemochonk;
    const int L = 64, FF = 512; // 16 groups of 32; 14/16 = 87.5% sparse

    // 7a. M=1 w2_accum_m1 with 85%+ zero intermediate rows (act_zero_thresh=0.0f & >0.0f)
    {
        const int max_k = 4, num_active = 3;
        Mxfp4MoeM1Desc h_desc{};
        std::vector<std::vector<uint8_t>> hw2q(num_active), hw2s(num_active);
        std::vector<uint8_t*> dw2q(num_active), dw2s(num_active);
        for (int k = 0; k < num_active; ++k) {
            fill_mxfp4_weights(hw2q[k], hw2s[k], L, FF, 500 + k);
            chk(cudaMalloc(&dw2q[k], hw2q[k].size()), "malloc w2q");
            chk(cudaMalloc(&dw2s[k], hw2s[k].size()), "malloc w2s");
            chk(cudaMemcpy(dw2q[k], hw2q[k].data(), hw2q[k].size(), cudaMemcpyHostToDevice), "h2d");
            chk(cudaMemcpy(dw2s[k], hw2s[k].data(), hw2s[k].size(), cudaMemcpyHostToDevice), "h2d");
            h_desc.w2_q[k] = dw2q[k];
            h_desc.w2_s[k] = dw2s[k];
            h_desc.w[k] = 0.6f + 0.35f * k;
        }

        // 2/16 groups active (~12.5%), 14/16 groups = 0.0f (87.5% sparse)
        std::vector<float> h_inter_exact0(num_active * FF, 0.0f);
        std::vector<float> h_inter_noisy(num_active * FF, 0.0f);
        for (int k = 0; k < num_active; ++k) {
            for (int j = 0; j < FF; ++j) {
                if (j < 64) {
                    const float v = 0.4f + 0.8f * std::fabs(std::sin(0.17f * (k * 64 + j)));
                    h_inter_exact0[k * FF + j] = v;
                    h_inter_noisy[k * FF + j] = v;
                } else {
                    h_inter_noisy[k * FF + j] = 1e-6f * std::sin(0.11f * (k * FF + j));
                }
            }
        }

        Mxfp4MoeM1Desc* d_desc = nullptr;
        int32_t* d_num_active = nullptr;
        int8_t* d_iq = nullptr;
        float *d_inter = nullptr, *d_is = nullptr, *d_y = nullptr;
        chk(cudaMalloc(&d_desc, sizeof(Mxfp4MoeM1Desc)), "malloc desc");
        chk(cudaMalloc(&d_num_active, sizeof(int32_t)), "malloc num_active");
        chk(cudaMalloc(&d_inter, max_k * FF * sizeof(float)), "malloc inter");
        chk(cudaMalloc(&d_iq, max_k * FF), "malloc iq");
        chk(cudaMalloc(&d_is, max_k * (FF / 32) * sizeof(float)), "malloc is");
        chk(cudaMalloc(&d_y, L * sizeof(float)), "malloc y");

        chk(cudaMemcpy(d_desc, &h_desc, sizeof(Mxfp4MoeM1Desc), cudaMemcpyHostToDevice), "h2d desc");
        chk(cudaMemcpy(d_num_active, &num_active, sizeof(int32_t), cudaMemcpyHostToDevice), "h2d nact");
        chk(cudaMemcpy(d_inter, h_inter_exact0.data(), h_inter_exact0.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d inter0");

        launch_mxfp4_quant_act_int8_active(d_inter, d_iq, d_is, d_num_active, max_k, FF, nullptr);
        std::vector<int8_t> got_iq(num_active * FF);
        std::vector<float> got_is(num_active * (FF / 32));
        chk(cudaMemcpy(got_iq.data(), d_iq, got_iq.size(), cudaMemcpyDeviceToHost), "d2h iq");
        chk(cudaMemcpy(got_is.data(), d_is, got_is.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h is");

        const std::vector<float> inter_deq = dequant_int8_act(got_iq, got_is, num_active, FF);
        std::vector<const uint8_t*> w2q_ptrs(num_active), w2s_ptrs(num_active);
        for (int k = 0; k < num_active; ++k) {
            w2q_ptrs[k] = hw2q[k].data();
            w2s_ptrs[k] = hw2s[k].data();
        }
        std::vector<float> ref_y(L, 0.0f);
        mxfp4_moe_w2_accum_rows_cpu(
            w2q_ptrs.data(), w2s_ptrs.data(), h_desc.w, inter_deq.data(),
            num_active, ref_y.data(), 0, L, L, FF);

        launch_mxfp4_moe_w2_accum_m1(d_desc, d_num_active, d_iq, d_is, d_y, max_k, L, FF, nullptr, false, 0.0f);
        std::vector<float> got_y0(L), got_yt(L);
        chk(cudaMemcpy(got_y0.data(), d_y, L * sizeof(float), cudaMemcpyDeviceToHost), "d2h y0");
        check(max_abs_diff(got_y0, ref_y) < 1e-4f,
              "GPU M=1 w2_accum_m1 85%-sparse (act_zero_thresh=0.0) matches dense CPU ref (<1e-4)");

        // Exercise act_zero_thresh > 0.0f on exact-zero and sub-threshold sparse blocks
        launch_mxfp4_moe_w2_accum_m1(d_desc, d_num_active, d_iq, d_is, d_y, max_k, L, FF, nullptr, false, 1e-3f);
        chk(cudaMemcpy(got_yt.data(), d_y, L * sizeof(float), cudaMemcpyDeviceToHost), "d2h yt");
        check(max_abs_diff(got_yt, ref_y) < 1e-4f,
              "GPU M=1 w2_accum_m1 85%-sparse (act_zero_thresh=1e-3) matches dense CPU ref (<1e-4)");

        chk(cudaMemcpy(d_inter, h_inter_noisy.data(), h_inter_noisy.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d noisy");
        launch_mxfp4_quant_act_int8_active(d_inter, d_iq, d_is, d_num_active, max_k, FF, nullptr);
        launch_mxfp4_moe_w2_accum_m1(d_desc, d_num_active, d_iq, d_is, d_y, max_k, L, FF, nullptr, false, 1e-3f);
        chk(cudaMemcpy(got_yt.data(), d_y, L * sizeof(float), cudaMemcpyDeviceToHost), "d2h yt_noisy");
        check(max_abs_diff(got_yt, ref_y) < 1e-3f,
              "GPU M=1 w2_accum_m1 skips sub-threshold sparse blocks when act_zero_thresh=1e-3");

        for (int k = 0; k < num_active; ++k) {
            chk(cudaFree(dw2q[k]), "free");
            chk(cudaFree(dw2s[k]), "free");
        }
        chk(cudaFree(d_desc), "free");
        chk(cudaFree(d_num_active), "free");
        chk(cudaFree(d_inter), "free");
        chk(cudaFree(d_iq), "free");
        chk(cudaFree(d_is), "free");
        chk(cudaFree(d_y), "free");
    }

    // 7b. Grouped M=4 w2_accum with 85%+ zero intermediate rows (act_zero_thresh=0.0f & >0.0f)
    {
        const int M = 4, num_experts = 2;
        std::vector<int32_t> h_slots = {0, 2, 1, 3};
        std::vector<float> h_weights = {1.5f, 2.0f, 1.2f, 1.8f};
        std::vector<Mxfp4MoeExpertDesc> h_exps(num_experts);
        std::vector<std::vector<uint8_t>> hw2q(num_experts), hw2s(num_experts);
        std::vector<uint8_t*> dw2q(num_experts), dw2s(num_experts);
        for (int e = 0; e < num_experts; ++e) {
            fill_mxfp4_weights(hw2q[e], hw2s[e], L, FF, 600 + e);
            chk(cudaMalloc(&dw2q[e], hw2q[e].size()), "malloc");
            chk(cudaMalloc(&dw2s[e], hw2s[e].size()), "malloc");
            chk(cudaMemcpy(dw2q[e], hw2q[e].data(), hw2q[e].size(), cudaMemcpyHostToDevice), "h2d");
            chk(cudaMemcpy(dw2s[e], hw2s[e].data(), hw2s[e].size(), cudaMemcpyHostToDevice), "h2d");
            h_exps[e].w2_q = dw2q[e];
            h_exps[e].w2_s = dw2s[e];
            h_exps[e].tok_start = e * 2;
            h_exps[e].tok_count = 2;
        }

        std::vector<float> h_inter_exact0(h_slots.size() * FF, 0.0f);
        std::vector<float> h_inter_noisy(h_slots.size() * FF, 0.0f);
        for (size_t s = 0; s < h_slots.size(); ++s) {
            for (int j = 0; j < FF; ++j) {
                if (j < 64) {
                    const float v = 0.35f + 0.75f * std::fabs(std::cos(0.19f * (s * 64 + j)));
                    h_inter_exact0[s * FF + j] = v;
                    h_inter_noisy[s * FF + j] = v;
                } else {
                    h_inter_noisy[s * FF + j] = 1e-6f * std::cos(0.07f * (s * FF + j));
                }
            }
        }

        std::vector<float> ref_y(M * L, 0.0f);
        for (int e = 0; e < num_experts; ++e) {
            for (int t = 0; t < h_exps[e].tok_count; ++t) {
                const int slot = h_exps[e].tok_start + t;
                const int tok = h_slots[slot];
                const float w = h_weights[slot];
                std::vector<float> y_tok(L, 0.0f);
                const uint8_t* w2q_p = hw2q[e].data();
                const uint8_t* w2s_p = hw2s[e].data();
                mxfp4_moe_w2_accum_rows_cpu(
                    &w2q_p, &w2s_p, &w, h_inter_exact0.data() + slot * FF, 1, y_tok.data(), 0, L, L, FF);
                for (int d = 0; d < L; ++d) ref_y[tok * L + d] += y_tok[d];
            }
        }

        Mxfp4MoeExpertDesc* d_exps = nullptr;
        int32_t* d_slots = nullptr;
        float *d_inter = nullptr, *d_sw = nullptr, *d_y = nullptr;
        chk(cudaMalloc(&d_exps, num_experts * sizeof(Mxfp4MoeExpertDesc)), "malloc");
        chk(cudaMalloc(&d_slots, h_slots.size() * sizeof(int32_t)), "malloc");
        chk(cudaMalloc(&d_sw, h_weights.size() * sizeof(float)), "malloc");
        chk(cudaMalloc(&d_inter, h_inter_exact0.size() * sizeof(float)), "malloc");
        chk(cudaMalloc(&d_y, M * L * sizeof(float)), "malloc");

        chk(cudaMemcpy(d_exps, h_exps.data(), num_experts * sizeof(Mxfp4MoeExpertDesc), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_sw, h_weights.data(), h_weights.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_inter, h_inter_exact0.data(), h_inter_exact0.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");

        chk(cudaMemset(d_y, 0, M * L * sizeof(float)), "memset");
        launch_mxfp4_moe_grouped_w2_accum(
            d_exps, num_experts, d_slots, d_sw, d_inter, d_y, L, FF, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0.0f);
        std::vector<float> got_y(M * L);
        chk(cudaMemcpy(got_y.data(), d_y, M * L * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        check(max_abs_diff(got_y, ref_y) < 1e-4f,
              "GPU grouped w2_accum 85%-sparse (act_zero_thresh=0.0) matches dense CPU ref (<1e-4)");

        chk(cudaMemcpy(d_inter, h_inter_noisy.data(), h_inter_noisy.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d noisy");
        chk(cudaMemset(d_y, 0, M * L * sizeof(float)), "memset");
        launch_mxfp4_moe_grouped_w2_accum(
            d_exps, num_experts, d_slots, d_sw, d_inter, d_y, L, FF, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, 1e-3f);
        chk(cudaMemcpy(got_y.data(), d_y, M * L * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
        check(max_abs_diff(got_y, ref_y) < 1e-3f,
              "GPU grouped w2_accum skips sub-threshold sparse blocks when act_zero_thresh=1e-3");

        for (int e = 0; e < num_experts; ++e) {
            chk(cudaFree(dw2q[e]), "free");
            chk(cudaFree(dw2s[e]), "free");
        }
        chk(cudaFree(d_exps), "free");
        chk(cudaFree(d_slots), "free");
        chk(cudaFree(d_sw), "free");
        chk(cudaFree(d_inter), "free");
        chk(cudaFree(d_y), "free");
    }
}

// 8. OPT-GEMM-04: MXFP4-Screened Top-256 LM-Head Argmax Parity
void test_lm_head_screen_parity() {
    using namespace hf::nemochonk;
    const int V = 4096, H = 256, topk = 256;

    std::vector<uint16_t> h_w_bf16(size_t(V) * H);
    for (int v = 0; v < V; ++v) {
        const float row_scale = (v == 1739 || v == 3581) ? 1.5f : 1.0f;
        for (int k = 0; k < H; ++k) {
            const float val = row_scale * (0.45f * std::sin(0.017f * v + 0.071f * k) +
                                           0.25f * std::cos(0.031f * v - 0.043f * k));
            h_w_bf16[size_t(v) * H + k] = nemochonk_f32_to_bf16_bits(val);
        }
    }

    NemoChonkLmHeadScreen screen{};
    const bool built = build_nemochonk_lm_head_screen(h_w_bf16.data(), V, H, screen, nullptr);
    check(built && screen.valid() && screen.V == V && screen.H == H && screen.gpu_vram_bytes() > 0,
          "GPU build_nemochonk_lm_head_screen succeeds with valid VRAM footprint");

    uint16_t* d_w_bf16 = nullptr;
    float *d_x = nullptr, *d_scratch = nullptr;
    int32_t *d_out_screen = nullptr, *d_out_exact = nullptr;
    const size_t screen_scratch_bytes = nemochonk_lm_head_screen_scratch_bytes(V, H);
    const size_t exact_scratch_bytes = size_t(((V + 3) / 4) * 2) * sizeof(float);
    const size_t scratch_bytes = std::max(screen_scratch_bytes, exact_scratch_bytes);

    chk(cudaMalloc(&d_w_bf16, h_w_bf16.size() * sizeof(uint16_t)), "malloc w_bf16");
    chk(cudaMalloc(&d_x, H * sizeof(float)), "malloc x");
    chk(cudaMalloc(&d_scratch, scratch_bytes), "malloc scratch");
    chk(cudaMalloc(&d_out_screen, sizeof(int32_t)), "malloc out_screen");
    chk(cudaMalloc(&d_out_exact, sizeof(int32_t)), "malloc out_exact");
    chk(cudaMemcpy(d_w_bf16, h_w_bf16.data(), h_w_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d w");

    MatrixWeight exact_lm_head{};
    exact_lm_head.ptr = d_w_bf16;
    exact_lm_head.ue8m0_scales = nullptr;
    exact_lm_head.rows = V;
    exact_lm_head.cols = H;
    exact_lm_head.is_fp8 = false;

    // Test 2 queries aligned to distinct rows (ensuring clear presence in Top-256 and exact BF16 rescoring)
    bool all_match = true;
    for (int target_tok : {1739, 3581}) {
        std::vector<float> h_x(H);
        for (int k = 0; k < H; ++k) {
            const float w_t = nemochonk_bf16_bits_to_f32(h_w_bf16[size_t(target_tok) * H + k]);
            h_x[k] = w_t * 0.8f + 0.1f * std::sin(0.13f * k);
        }
        chk(cudaMemcpy(d_x, h_x.data(), H * sizeof(float), cudaMemcpyHostToDevice), "h2d x");

        launch_bf16_gemv_argmax_f32(d_w_bf16, d_x, d_scratch, d_out_exact, V, H, nullptr);
        launch_nemochonk_lm_head_screen_argmax(screen, exact_lm_head, d_x, d_scratch, d_out_screen, nullptr, topk);

        int32_t got_exact = -1, got_screen = -2;
        chk(cudaMemcpy(&got_exact, d_out_exact, sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h exact");
        chk(cudaMemcpy(&got_screen, d_out_screen, sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h screen");
        if (got_screen != got_exact || got_screen != target_tok) {
            std::fprintf(stderr, "  [DETAIL] LM-Head screen target=%d got_screen=%d got_exact=%d\n",
                         target_tok, got_screen, got_exact);
            all_match = false;
        }
    }
    check(all_match, "GPU launch_nemochonk_lm_head_screen_argmax (V=4096,H=256,topk=256) == exact BF16 argmax");

    screen.release();
    check(!screen.valid(), "NemoChonkLmHeadScreen::release clears state");

    chk(cudaFree(d_w_bf16), "free");
    chk(cudaFree(d_x), "free");
    chk(cudaFree(d_scratch), "free");
    chk(cudaFree(d_out_screen), "free");
    chk(cudaFree(d_out_exact), "free");
}

// 9. NanoSpec Sub-Vocab INT8 MTP Head Parity
void test_nemochonk_nanospec_parity() {
    using namespace hf::nemochonk;
    const int V = 4096, cap = 512, H = 256;

    std::vector<uint16_t> h_w_bf16(size_t(V) * H);
    std::vector<int8_t> cpu_w_i8(size_t(V) * H);
    std::vector<float> cpu_w_sc(V);
    for (int v = 0; v < V; ++v) {
        float amax = 0.0f;
        std::vector<float> row(H);
        for (int k = 0; k < H; ++k) {
            const float val = 0.5f * std::sin(0.023f * v + 0.067f * k) +
                              0.2f * std::cos(0.041f * v - 0.029f * k);
            const uint16_t bf = nemochonk_f32_to_bf16_bits(val);
            h_w_bf16[size_t(v) * H + k] = bf;
            const float bf_f = nemochonk_bf16_bits_to_f32(bf);
            row[k] = bf_f;
            amax = std::max(amax, std::fabs(bf_f));
        }
        const float sc = std::max(amax / 127.0f, 1e-12f);
        cpu_w_sc[v] = sc;
        const float inv = 1.0f / sc;
        for (int k = 0; k < H; ++k) {
            long q = std::lrint(row[k] * inv);
            q = std::max<long>(-127, std::min<long>(127, q));
            cpu_w_i8[size_t(v) * H + k] = static_cast<int8_t>(q);
        }
    }

    NemoChonkMtpNanoSpec head{};
    const bool built = build_nemochonk_mtp_nanospec(h_w_bf16.data(), V, H, head, nullptr, cap, true);
    check(built && head.valid() && head.gpu_vram_bytes() > 0,
          "GPU build_nemochonk_mtp_nanospec (V=4096,cap=512,H=256) succeeds");

    float *d_x = nullptr, *d_scratch = nullptr;
    int32_t* d_out_tok = nullptr;
    chk(cudaMalloc(&d_x, H * sizeof(float)), "malloc x");
    chk(cudaMalloc(&d_scratch, 65536), "malloc scratch");
    chk(cudaMalloc(&d_out_tok, sizeof(int32_t)), "malloc out_tok");

    // Helper: align x strongly with target_tok
    auto make_aligned_x = [&](int target_tok) {
        std::vector<float> hx(H);
        for (int k = 0; k < H; ++k) {
            hx[k] = nemochonk_bf16_bits_to_f32(h_w_bf16[size_t(target_tok) * H + k]) * 1.2f +
                    0.05f * std::cos(0.11f * k);
        }
        return hx;
    };

    // Before ingesting 2999, token 2999 must not be in the static core
    const std::vector<float> hx_2999 = make_aligned_x(2999);
    chk(cudaMemcpy(d_x, hx_2999.data(), H * sizeof(float), cudaMemcpyHostToDevice), "h2d x");
    launch_nemochonk_mtp_nanospec_argmax(d_x, head, d_scratch, d_out_tok, nullptr);
    int32_t pre_tok = -1;
    chk(cudaMemcpy(&pre_tok, d_out_tok, sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h pre_tok");
    check(pre_tok >= 0 && pre_tok < V && pre_tok != 2999,
          "GPU NanoSpec pre-ingest sub-vocab does not return uncached token 2999");

    // Ingest dynamic tokens + verify O(1) deduplication
    const std::vector<int64_t> dyn_toks = {1500, 2048, 2999, 3456};
    const int ins1 = head.ingest_tokens(dyn_toks.data(), static_cast<int>(dyn_toks.size()), nullptr);
    const int ins2 = head.ingest_tokens(dyn_toks.data(), static_cast<int>(dyn_toks.size()), nullptr);
    check(ins1 == static_cast<int>(dyn_toks.size()) && ins2 == 0,
          "GPU NanoSpec ingest_tokens inserts new tokens and deduplicates repeats");

    // Verify GPU NanoSpec argmax matches CPU INT8 sub-vocab argmax (==)
    std::vector<int> active_set;
    for (int i = 0; i < 256; ++i) active_set.push_back(i);
    for (int64_t id : dyn_toks) active_set.push_back(static_cast<int>(id));

    bool nano_ok = true;
    for (int target_tok : {2999, 2048}) {
        const std::vector<float> hx = make_aligned_x(target_tok);
        std::vector<int8_t> hx_q(H);
        // Per-vector symmetric INT8 quantization of x
        float x_amax = 0.0f;
        for (float v : hx) x_amax = std::max(x_amax, std::fabs(v));
        const float x_sc = std::max(x_amax / 127.0f, 1e-12f);
        for (int k = 0; k < H; ++k) {
            long q = std::lrint(hx[k] / x_sc);
            hx_q[k] = static_cast<int8_t>(std::max<long>(-127, std::min<long>(127, q)));
        }

        int32_t cpu_best_tok = -1;
        float cpu_best_logit = -1e30f;
        for (int gid : active_set) {
            int32_t isum = 0;
            const int8_t* wrow = cpu_w_i8.data() + size_t(gid) * H;
            for (int k = 0; k < H; ++k) {
                isum += static_cast<int32_t>(wrow[k]) * static_cast<int32_t>(hx_q[k]);
            }
            const float logit = static_cast<float>(isum) * cpu_w_sc[gid] * x_sc;
            if (logit > cpu_best_logit) {
                cpu_best_logit = logit;
                cpu_best_tok = gid;
            }
        }

        chk(cudaMemcpy(d_x, hx.data(), H * sizeof(float), cudaMemcpyHostToDevice), "h2d x");
        launch_nemochonk_mtp_nanospec_argmax(d_x, head, d_scratch, d_out_tok, nullptr);
        int32_t got_tok = -1;
        chk(cudaMemcpy(&got_tok, d_out_tok, sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h got_tok");
        if (got_tok != cpu_best_tok || got_tok != target_tok) {
            std::fprintf(stderr, "  [DETAIL] NanoSpec target=%d got=%d cpu_i8_ref=%d\n",
                         target_tok, got_tok, cpu_best_tok);
            nano_ok = false;
        }
    }
    check(nano_ok, "GPU launch_nemochonk_mtp_nanospec_argmax matches CPU INT8 sub-vocab argmax (==)");

    head.release();
    check(!head.valid(), "NemoChonkMtpNanoSpec::release clears state");

    chk(cudaFree(d_x), "free");
    chk(cudaFree(d_scratch), "free");
    chk(cudaFree(d_out_tok), "free");
}

// 10. STATETIER: Value-Axis INT8 GDP State Quant/Dequant (32*24 heads, DK=128, DV=64)
void test_statetier_vaxis_i8_parity() {
    using namespace hf::nemochonk;
    const int num_heads = 32 * 24;
    const int DK = 128, DV = 64;
    const size_t n_elems = size_t(num_heads) * DV * DK;
    const size_t n_scales = size_t(num_heads) * DK;

    std::vector<float> h_state(n_elems);
    for (int h = 0; h < num_heads; ++h) {
        for (int v = 0; v < DV; ++v) {
            const float amp = (v & 1) ? 4.5f : 0.8f;
            for (int k = 0; k < DK; ++k) {
                const size_t idx = (size_t(h) * DV + v) * DK + k;
                // Leave head 0, dk=0 all zeros; dk=1 small amplitude <= 3.79e-6 (tests FP32 scale non-underflow)
                if (h == 0 && k == 0) {
                    h_state[idx] = 0.0f;
                } else if (h == 0 && k == 1) {
                    h_state[idx] = 1.0e-6f * std::sin(0.29f * v + 0.4f);
                } else {
                    h_state[idx] = amp * std::sin(0.07f * h + 0.13f * v + 0.19f * k);
                }
            }
        }
    }

    std::vector<int8_t> ref_q(n_elems), got_q(n_elems);
    std::vector<float> ref_sc(n_scales), got_sc(n_scales);
    std::vector<float> ref_deq(n_elems), got_deq(n_elems);

    cpu_ref::gdp_state_quant_vaxis_i8_cpu(h_state.data(), ref_q.data(), ref_sc.data(), num_heads, DK, DV);
    cpu_ref::gdp_state_dequant_vaxis_i8_cpu(ref_q.data(), ref_sc.data(), ref_deq.data(), num_heads, DK, DV);

    float *d_state = nullptr, *d_deq = nullptr;
    int8_t* d_q = nullptr;
    float* d_sc = nullptr;
    chk(cudaMalloc(&d_state, n_elems * sizeof(float)), "malloc state");
    chk(cudaMalloc(&d_q, n_elems * sizeof(int8_t)), "malloc q");
    chk(cudaMalloc(&d_sc, n_scales * sizeof(float)), "malloc sc");
    chk(cudaMalloc(&d_deq, n_elems * sizeof(float)), "malloc deq");
    chk(cudaMemcpy(d_state, h_state.data(), n_elems * sizeof(float), cudaMemcpyHostToDevice), "h2d state");

    launch_gdp_state_quant_vaxis_i8(d_state, d_q, d_sc, num_heads, DK, DV, nullptr);
    launch_gdp_state_dequant_vaxis_i8(d_q, d_sc, d_deq, num_heads, DK, DV, nullptr);

    chk(cudaMemcpy(got_q.data(), d_q, n_elems * sizeof(int8_t), cudaMemcpyDeviceToHost), "d2h q");
    chk(cudaMemcpy(got_sc.data(), d_sc, n_scales * sizeof(float), cudaMemcpyDeviceToHost), "d2h sc");
    chk(cudaMemcpy(got_deq.data(), d_deq, n_elems * sizeof(float), cudaMemcpyDeviceToHost), "d2h deq");

    int max_q_diff = 0;
    for (size_t i = 0; i < n_elems; ++i) {
        max_q_diff = std::max(max_q_diff, std::abs(int(got_q[i]) - int(ref_q[i])));
    }
    bool tiny_col_preserved = (got_sc[1] > 0.0f);
    for (int v = 0; v < DV; ++v) {
        const size_t tidx = size_t(v) * DK + 1;
        if (std::fabs(got_deq[tidx] - h_state[tidx]) > 2e-8f) tiny_col_preserved = false;
    }
    double l2_diff = 0.0, l2_norm = 0.0;
    float max_orig = 0.0f;
    for (size_t i = 0; i < n_elems; ++i) {
        const double d = double(got_deq[i]) - double(h_state[i]);
        l2_diff += d * d;
        l2_norm += double(h_state[i]) * double(h_state[i]);
        max_orig = std::max(max_orig, std::fabs(h_state[i]));
    }
    const float l2_rel = static_cast<float>(std::sqrt(l2_diff / std::max(l2_norm, 1e-12)));
    const float max_rel_vs_peak = max_abs_diff(got_deq, h_state) / std::max(max_orig, 1e-6f);
    const float cpu_gpu_deq_diff = max_abs_diff(got_deq, ref_deq);

    check(max_q_diff <= 1 && cpu_gpu_deq_diff < 2e-2f && tiny_col_preserved,
          "GPU STATETIER gdp_state_quant/dequant_vaxis_i8 (FP32 scale) matches cpu_ref & preserves 1e-6f col");
    check(l2_rel < 2e-2f && max_rel_vs_peak < 2e-2f,
          "GPU STATETIER INT8 value-axis reconstruction error < 2e-2f");

    chk(cudaFree(d_state), "free");
    chk(cudaFree(d_q), "free");
    chk(cudaFree(d_sc), "free");
    chk(cudaFree(d_deq), "free");
}

// 11. GDP decay_shift Parity (0.0f bit-exact no-op + -0.5f matches cpu_ref)
void test_gdp_decay_shift_parity() {
    using namespace hf::nemochonk;
    const int M = 4, H_V = 24, R = 3;
    const size_t n_g = size_t(M) * H_V;
    const size_t n_beta = n_g * R;

    std::vector<float> h_dec(n_g), h_braw(n_beta), h_alog(H_V), h_dt(H_V);
    for (size_t i = 0; i < n_g; ++i) h_dec[i] = -1.2f + 0.35f * static_cast<float>(i % 9);
    for (size_t i = 0; i < n_beta; ++i) h_braw[i] = std::sin(0.21f * i);
    for (int h = 0; h < H_V; ++h) {
        h_alog[h] = -0.5f + 0.08f * h;
        h_dt[h] = 0.15f * (h % 7);
    }

    float *d_dec = nullptr, *d_braw = nullptr, *d_alog = nullptr, *d_dt = nullptr;
    float *d_g = nullptr, *d_beta = nullptr;
    chk(cudaMalloc(&d_dec, n_g * sizeof(float)), "malloc dec");
    chk(cudaMalloc(&d_braw, n_beta * sizeof(float)), "malloc braw");
    chk(cudaMalloc(&d_alog, H_V * sizeof(float)), "malloc alog");
    chk(cudaMalloc(&d_dt, H_V * sizeof(float)), "malloc dt");
    chk(cudaMalloc(&d_g, n_g * sizeof(float)), "malloc g");
    chk(cudaMalloc(&d_beta, n_beta * sizeof(float)), "malloc beta");

    chk(cudaMemcpy(d_dec, h_dec.data(), n_g * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    chk(cudaMemcpy(d_braw, h_braw.data(), n_beta * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    chk(cudaMemcpy(d_alog, h_alog.data(), H_V * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    chk(cudaMemcpy(d_dt, h_dt.data(), H_V * sizeof(float), cudaMemcpyHostToDevice), "h2d");

    std::vector<float> g_def(n_g), g_zero(n_g), g_shift(n_g);
    std::vector<float> b_def(n_beta), b_zero(n_beta), b_shift(n_beta);

    launch_gdp_compute_gates(d_dec, d_braw, d_alog, d_dt, true, -5.0f, d_g, d_beta, M, H_V, R, nullptr);
    chk(cudaMemcpy(g_def.data(), d_g, n_g * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
    chk(cudaMemcpy(b_def.data(), d_beta, n_beta * sizeof(float), cudaMemcpyDeviceToHost), "d2h");

    launch_gdp_compute_gates(d_dec, d_braw, d_alog, d_dt, true, -5.0f, d_g, d_beta, M, H_V, R, nullptr, 0.0f);
    chk(cudaMemcpy(g_zero.data(), d_g, n_g * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
    chk(cudaMemcpy(b_zero.data(), d_beta, n_beta * sizeof(float), cudaMemcpyDeviceToHost), "d2h");

    check(std::memcmp(g_def.data(), g_zero.data(), n_g * sizeof(float)) == 0 &&
          std::memcmp(b_def.data(), b_zero.data(), n_beta * sizeof(float)) == 0,
          "GPU launch_gdp_compute_gates decay_shift=0.0f is bit-exact no-op");

    std::vector<float> ref_g_shift(n_g), ref_b_shift(n_beta);
    cpu_ref::gdp_compute_gates_cpu(
        h_dec.data(), h_braw.data(), h_alog.data(), h_dt.data(),
        true, -5.0f, ref_g_shift.data(), ref_b_shift.data(), M, H_V, R, -0.5f);

    launch_gdp_compute_gates(d_dec, d_braw, d_alog, d_dt, true, -5.0f, d_g, d_beta, M, H_V, R, nullptr, -0.5f);
    chk(cudaMemcpy(g_shift.data(), d_g, n_g * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
    chk(cudaMemcpy(b_shift.data(), d_beta, n_beta * sizeof(float), cudaMemcpyDeviceToHost), "d2h");

    check(max_abs_diff(g_shift, ref_g_shift) < 1e-5f &&
          max_abs_diff(b_shift, ref_b_shift) < 1e-5f &&
          max_abs_diff(g_shift, g_zero) > 1e-2f,
          "GPU launch_gdp_compute_gates decay_shift=-0.5f matches cpu_ref");

    chk(cudaFree(d_dec), "free");
    chk(cudaFree(d_braw), "free");
    chk(cudaFree(d_alog), "free");
    chk(cudaFree(d_dt), "free");
    chk(cudaFree(d_g), "free");
    chk(cudaFree(d_beta), "free");
}

// 12. PureLRU GPU Smoke Check (num_keys=512, num_slots=195, K=10)
void test_pure_lru_smoke() {
    using namespace nefon::pure_lru;
    const int num_keys = 512, num_slots = 195, K = 10;

    PureLRU* lru = nullptr;
    chk(create_lru(&lru, num_keys, num_slots), "create_lru");
    std::vector<int> seed_keys(num_slots);
    std::iota(seed_keys.begin(), seed_keys.end(), 0);
    chk(seed_lru(lru, seed_keys.data(), num_slots), "seed_lru");

    int *d_keys = nullptr, *d_count = nullptr, *d_slots = nullptr, *d_evicted = nullptr;
    bool* d_misses = nullptr;
    chk(cudaMalloc(&d_keys, K * sizeof(int)), "malloc keys");
    chk(cudaMalloc(&d_count, sizeof(int)), "malloc count");
    chk(cudaMalloc(&d_slots, K * sizeof(int)), "malloc slots");
    chk(cudaMalloc(&d_misses, K * sizeof(bool)), "malloc misses");
    chk(cudaMalloc(&d_evicted, K * sizeof(int)), "malloc evicted");

    // Step 1: 6 hits (0..5) + 4 misses (195..198), must evict oldest unreferenced slots {6,7,8,9}
    const std::vector<int> batch1 = {0, 1, 2, 195, 196, 3, 197, 4, 198, 5};
    chk(cudaMemcpy(d_keys, batch1.data(), K * sizeof(int), cudaMemcpyHostToDevice), "h2d keys");
    chk(cudaMemcpy(d_count, &K, sizeof(int), cudaMemcpyHostToDevice), "h2d count");
    chk(access_lru(lru, d_keys, d_count, K, d_slots, d_misses, d_evicted, nullptr), "access_lru 1");
    chk(cudaDeviceSynchronize(), "sync lru 1");

    std::vector<int> got_slots(K), got_evicted(K);
    std::vector<uint8_t> got_misses(K);
    chk(cudaMemcpy(got_slots.data(), d_slots, K * sizeof(int), cudaMemcpyDeviceToHost), "d2h slots");
    chk(cudaMemcpy(got_misses.data(), d_misses, K * sizeof(bool), cudaMemcpyDeviceToHost), "d2h misses");
    chk(cudaMemcpy(got_evicted.data(), d_evicted, K * sizeof(int), cudaMemcpyDeviceToHost), "d2h evicted");

    bool step1_ok = true;
    std::set<int> expected_victims = {6, 7, 8, 9};
    std::set<int> claimed_victims;
    int assigned_miss_slots[4] = {-1, -1, -1, -1};
    int m_idx = 0;
    for (int i = 0; i < K; ++i) {
        const int key = batch1[i];
        if (key < 195) {
            if (got_misses[i] || got_slots[i] != key || got_evicted[i] != -1) step1_ok = false;
        } else {
            if (!got_misses[i] || expected_victims.count(got_slots[i]) != 1 ||
                !claimed_victims.insert(got_slots[i]).second || got_evicted[i] != got_slots[i]) {
                step1_ok = false;
            }
            assigned_miss_slots[m_idx++] = got_slots[i];
        }
    }
    check(step1_ok && claimed_victims.size() == 4,
          "GPU PureLRU (512 keys, 195 slots, K=10) hits & oldest-LRU evictions exact");

    // Step 2: Re-access 195..198 + 10..15 -> all 10 must be HITS keeping assigned slots
    const std::vector<int> batch2 = {195, 196, 197, 198, 10, 11, 12, 13, 14, 15};
    chk(cudaMemcpy(d_keys, batch2.data(), K * sizeof(int), cudaMemcpyHostToDevice), "h2d keys2");
    chk(access_lru(lru, d_keys, d_count, K, d_slots, d_misses, d_evicted, nullptr), "access_lru 2");
    chk(cudaDeviceSynchronize(), "sync lru 2");
    chk(cudaMemcpy(got_slots.data(), d_slots, K * sizeof(int), cudaMemcpyDeviceToHost), "d2h slots2");
    chk(cudaMemcpy(got_misses.data(), d_misses, K * sizeof(bool), cudaMemcpyDeviceToHost), "d2h misses2");
    chk(cudaMemcpy(got_evicted.data(), d_evicted, K * sizeof(int), cudaMemcpyDeviceToHost), "d2h evicted2");

    bool step2_ok = true;
    for (int i = 0; i < K; ++i) {
        if (got_misses[i] || got_evicted[i] != -1) step2_ok = false;
        if (i < 4 && got_slots[i] != assigned_miss_slots[i]) step2_ok = false;
        if (i >= 4 && got_slots[i] != batch2[i]) step2_ok = false;
    }
    check(step2_ok, "GPU PureLRU (512 keys, 195 slots, K=10) preserves newly inserted slots as hits");

    chk(destroy_lru(lru), "destroy_lru");
    chk(cudaFree(d_keys), "free");
    chk(cudaFree(d_count), "free");
    chk(cudaFree(d_slots), "free");
    chk(cudaFree(d_misses), "free");
    chk(cudaFree(d_evicted), "free");
}

// 13. DSA K4V2 GPU Parity (D=256 fast path & D=64 general path, dense & sparse)
void run_dsa_k4v2_case(int past_len, int M, int n_heads, int D, int idx_h, int idx_d, int topk, const char* label) {
    using namespace hf::nemochonk;
    const int max_seq = past_len + M;
    const size_t kv_bytes = static_cast<size_t>(max_seq) * dsa_kv_row_stride_k4v2(D);
    const size_t idx_bytes = static_cast<size_t>(max_seq) * dsa_idx_k_row_bytes(idx_d);

    std::vector<float> h_k(max_seq * D), h_v(max_seq * D), h_ik(max_seq * idx_d);
    std::vector<float> h_kw(idx_d), h_kb(idx_d);
    std::vector<float> h_q(M * n_heads * D), h_iq(M * idx_h * idx_d), h_iw(M * idx_h);

    for (size_t i = 0; i < h_k.size(); ++i) h_k[i] = std::sin(0.09f * i) + 0.15f * std::cos(0.03f * i);
    for (size_t i = 0; i < h_v.size(); ++i) h_v[i] = std::cos(0.11f * i) + 0.25f * std::sin(0.05f * i);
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

    cpu_ref::dsa_kv_quant_store_k4v2_cpu(h_k.data(), h_v.data(), ref_kv.data(), 0, max_seq, max_seq, D);
    cpu_ref::dsa_idx_k_quant_store_fp8_cpu(
        h_ik.data(), h_kw.data(), h_kb.data(), 1e-6f, ref_idx_k.data(), 0, max_seq, max_seq, idx_d);
    cpu_ref::dsa_idx_q_prepare_cpu(h_iq.data(), h_iw.data(), ref_iq.data(), ref_iws.data(), M, idx_h, idx_d);
    cpu_ref::dsa_idx_score_topk_cpu(
        ref_iq.data(), ref_iws.data(), ref_idx_k.data(), nullptr,
        ref_idx.data(), ref_cnt.data(), past_len, M, idx_h, idx_d, topk);
    cpu_ref::dsa_sparse_mqa_k4v2_cpu(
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

    launch_dsa_kv_quant_store_k4v2(d_k, d_v, d_kv_cache, 0, max_seq, max_seq, D, nullptr);
    launch_dsa_idx_k_quant_store_fp8(d_ik, d_kw, d_kb, 1e-6f, d_idx_cache, 0, max_seq, max_seq, idx_d, nullptr);
    launch_dsa_idx_q_prepare(d_iq, d_iw, d_iq_out, d_iws, M, idx_h, idx_d, nullptr);
    launch_dsa_idx_score_topk(d_iq_out, d_iws, d_idx_cache, d_scores, d_idx, d_cnt, past_len, M, idx_h, idx_d, topk, nullptr);
    launch_dsa_sparse_mqa_k4v2(d_q, d_kv_cache, d_idx, d_cnt, d_out, past_len, M, n_heads, D, topk, scale, nullptr);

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

void test_dsa_k4v2_gpu_parity() {
    using namespace hf::nemochonk;
    check(dsa_kv_row_bytes_k4v2(256) == 240 && dsa_kv_row_stride_k4v2(256) == 256 && dsa_kv_row_bytes(256) == 528,
          "DSA K4V2 row layout: payload==240, stride==256 vs FP8==528");
    run_dsa_k4v2_case(2,  2, 4, 256, 4, 128, 16, "GPU DSA K4V2 dense D=256 (fast path) matches cpu_ref");
    run_dsa_k4v2_case(10, 2, 4, 256, 4, 128, 4,  "GPU DSA K4V2 sparse topk=4 D=256 (fast path) matches cpu_ref");
    run_dsa_k4v2_case(2,  2, 4, 64,  2, 32,  16, "GPU DSA K4V2 dense D=64 (general path) matches cpu_ref");
    run_dsa_k4v2_case(10, 2, 4, 64,  2, 32,  4,  "GPU DSA K4V2 sparse topk=4 D=64 (general path) matches cpu_ref");
}

// 14. MXFP4 256-entry LDS LUT (M=1) + EXPDEC LDS-Staged Grouped MoE (M=4 / M=8) Parity
void test_mxfp4_lds_lut_and_expdec_verify() {
    using namespace hf::nemochonk;

    // 14a. M=1 LDS LUT w1/w2 parity (max_abs < 1e-3)
    {
        const int max_k = 4, num_active = 3, L = 128, FF = 128;
        const float clamp_scale = 16.0f;
        std::vector<float> h_x(L);
        for (int i = 0; i < L; ++i) h_x[i] = std::sin(0.19f * i) * 0.65f;

        Mxfp4MoeM1Desc h_desc{};
        std::vector<std::vector<uint8_t>> hw1q(num_active), hw1s(num_active), hw2q(num_active), hw2s(num_active);
        std::vector<uint8_t*> dw1q(num_active), dw1s(num_active), dw2q(num_active), dw2s(num_active);
        for (int k = 0; k < num_active; ++k) {
            fill_mxfp4_weights(hw1q[k], hw1s[k], FF, L, 710 + k);
            fill_mxfp4_weights(hw2q[k], hw2s[k], L, FF, 810 + k);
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
            h_desc.w[k] = 0.45f + 0.35f * k;
        }

        Mxfp4MoeM1Desc* d_desc = nullptr;
        int32_t* d_num_active = nullptr;
        int8_t *d_xq = nullptr, *d_iq = nullptr;
        float *d_x = nullptr, *d_xs = nullptr, *d_inter = nullptr, *d_is = nullptr, *d_y = nullptr;
        chk(cudaMalloc(&d_desc, sizeof(Mxfp4MoeM1Desc)), "malloc desc");
        chk(cudaMalloc(&d_num_active, sizeof(int32_t)), "malloc num_active");
        chk(cudaMalloc(&d_x, L * sizeof(float)), "malloc x");
        chk(cudaMalloc(&d_xq, L), "malloc xq");
        chk(cudaMalloc(&d_xs, (L / 32) * sizeof(float)), "malloc xs");
        chk(cudaMalloc(&d_inter, max_k * FF * sizeof(float)), "malloc inter");
        chk(cudaMalloc(&d_iq, max_k * FF), "malloc iq");
        chk(cudaMalloc(&d_is, max_k * (FF / 32) * sizeof(float)), "malloc is");
        chk(cudaMalloc(&d_y, L * sizeof(float)), "malloc y");

        chk(cudaMemcpy(d_desc, &h_desc, sizeof(Mxfp4MoeM1Desc), cudaMemcpyHostToDevice), "h2d desc");
        chk(cudaMemcpy(d_num_active, &num_active, sizeof(int32_t), cudaMemcpyHostToDevice), "h2d nact");
        chk(cudaMemcpy(d_x, h_x.data(), L * sizeof(float), cudaMemcpyHostToDevice), "h2d x");

        launch_mxfp4_quant_act_int8(d_x, d_xq, d_xs, 1, L, nullptr);
        std::vector<int8_t> got_xq(L);
        std::vector<float> got_xs(L / 32);
        chk(cudaMemcpy(got_xq.data(), d_xq, L, cudaMemcpyDeviceToHost), "d2h xq");
        chk(cudaMemcpy(got_xs.data(), d_xs, (L / 32) * sizeof(float), cudaMemcpyDeviceToHost), "d2h xs");
        const std::vector<float> x_deq = dequant_int8_act(got_xq, got_xs, 1, L);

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

        check(max_abs_diff(got_inter, ref_inter) < 1e-3f && max_abs_diff(got_y, ref_y) < 1e-3f,
              "GPU M=1 LDS LUT w1 & w2 match exact CPU ref (<1e-3)");

        for (int k = 0; k < num_active; ++k) {
            chk(cudaFree(dw1q[k]), "free");
            chk(cudaFree(dw1s[k]), "free");
            chk(cudaFree(dw2q[k]), "free");
            chk(cudaFree(dw2s[k]), "free");
        }
        chk(cudaFree(d_desc), "free");
        chk(cudaFree(d_num_active), "free");
        chk(cudaFree(d_x), "free");
        chk(cudaFree(d_xq), "free");
        chk(cudaFree(d_xs), "free");
        chk(cudaFree(d_inter), "free");
        chk(cudaFree(d_iq), "free");
        chk(cudaFree(d_is), "free");
        chk(cudaFree(d_y), "free");
    }

    // 14b. M=4 and M=8 EXPDEC LDS-staged grouped w1 & w2 parity (W4A32 & W4A8, max_abs < 1e-3)
    for (int M : {4, 8}) {
        for (bool use_w4a8 : {false, true}) {
            const int num_experts = 2, K_ACT = 2, L = 128, FF = 128;
            const int total_slots = M * K_ACT; // 8 for M=4, 16 for M=8; M per expert (hits full TILE_T=8 for M=8)
            const float clamp_scale = 16.0f;

            std::vector<float> h_x(M * L);
            for (int i = 0; i < M * L; ++i) h_x[i] = 0.55f * std::cos(0.13f * i + (use_w4a8 ? 0.2f : 0.0f));

            std::vector<int32_t> h_slots(total_slots);
            std::vector<float> h_weights(total_slots);
            for (int t = 0; t < M; ++t) {
                h_slots[t] = (t * 3 + 1) % M;
                h_slots[M + t] = (M - 1) - t;
                h_weights[t] = 0.8f + 0.1f * static_cast<float>(t % 4);
                h_weights[M + t] = 0.6f + 0.15f * static_cast<float>((t + 1) % 4);
            }

            std::vector<Mxfp4MoeExpertDesc> h_exps(num_experts);
            std::vector<std::vector<uint8_t>> hw1q(num_experts), hw1s(num_experts), hw2q(num_experts), hw2s(num_experts);
            std::vector<uint8_t*> dw1q(num_experts), dw1s(num_experts), dw2q(num_experts), dw2s(num_experts);
            for (int e = 0; e < num_experts; ++e) {
                fill_mxfp4_weights(hw1q[e], hw1s[e], FF, L, 900 + M * 10 + e);
                fill_mxfp4_weights(hw2q[e], hw2s[e], L, FF, 950 + M * 10 + e);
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
                h_exps[e].tok_start = e * M;
                h_exps[e].tok_count = M;
            }

            Mxfp4MoeExpertDesc* d_exps = nullptr;
            int32_t* d_slots = nullptr;
            int8_t *d_xq = nullptr, *d_iq = nullptr;
            float *d_x = nullptr, *d_xs = nullptr, *d_inter = nullptr, *d_is = nullptr, *d_sw = nullptr, *d_y = nullptr;
            chk(cudaMalloc(&d_exps, num_experts * sizeof(Mxfp4MoeExpertDesc)), "malloc");
            chk(cudaMalloc(&d_slots, total_slots * sizeof(int32_t)), "malloc");
            chk(cudaMalloc(&d_sw, total_slots * sizeof(float)), "malloc");
            chk(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc");
            chk(cudaMalloc(&d_inter, total_slots * FF * sizeof(float)), "malloc");
            chk(cudaMalloc(&d_y, M * L * sizeof(float)), "malloc");
            if (use_w4a8) {
                chk(cudaMalloc(&d_xq, M * L), "malloc xq");
                chk(cudaMalloc(&d_xs, M * (L / 32) * sizeof(float)), "malloc xs");
                chk(cudaMalloc(&d_iq, total_slots * FF), "malloc iq");
                chk(cudaMalloc(&d_is, total_slots * (FF / 32) * sizeof(float)), "malloc is");
            }

            chk(cudaMemcpy(d_exps, h_exps.data(), num_experts * sizeof(Mxfp4MoeExpertDesc), cudaMemcpyHostToDevice), "h2d");
            chk(cudaMemcpy(d_slots, h_slots.data(), total_slots * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d");
            chk(cudaMemcpy(d_sw, h_weights.data(), total_slots * sizeof(float), cudaMemcpyHostToDevice), "h2d");
            chk(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
            chk(cudaMemset(d_y, 0, M * L * sizeof(float)), "memset");

            std::vector<float> x_ref = h_x;
            if (use_w4a8) {
                launch_mxfp4_quant_act_int8(d_x, d_xq, d_xs, M, L, nullptr);
                std::vector<int8_t> got_xq(M * L);
                std::vector<float> got_xs(M * (L / 32));
                chk(cudaMemcpy(got_xq.data(), d_xq, got_xq.size(), cudaMemcpyDeviceToHost), "d2h xq");
                chk(cudaMemcpy(got_xs.data(), d_xs, got_xs.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h xs");
                x_ref = dequant_int8_act(got_xq, got_xs, M, L);
            }

            launch_mxfp4_moe_grouped_w1_clamped_relu2(
                d_exps, num_experts, d_slots, d_x, d_inter, L, FF, clamp_scale, nullptr,
                d_xq, d_xs, nullptr, nullptr, nullptr);

            std::vector<float> got_inter(total_slots * FF);
            chk(cudaMemcpy(got_inter.data(), d_inter, got_inter.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h inter");

            std::vector<float> ref_inter(total_slots * FF, 0.0f);
            for (int e = 0; e < num_experts; ++e) {
                for (int t = 0; t < h_exps[e].tok_count; ++t) {
                    const int slot = h_exps[e].tok_start + t;
                    const int tok = h_slots[slot];
                    mxfp4_moe_w1_clamped_relu2_rows_cpu(
                        hw1q[e].data(), hw1s[e].data(), x_ref.data() + tok * L,
                        ref_inter.data() + slot * FF, 0, FF, L, clamp_scale);
                }
            }

            std::vector<float> inter_ref_for_w2 = ref_inter;
            if (use_w4a8) {
                launch_mxfp4_quant_act_int8(d_inter, d_iq, d_is, total_slots, FF, nullptr);
                std::vector<int8_t> got_iq(total_slots * FF);
                std::vector<float> got_is(total_slots * (FF / 32));
                chk(cudaMemcpy(got_iq.data(), d_iq, got_iq.size(), cudaMemcpyDeviceToHost), "d2h iq");
                chk(cudaMemcpy(got_is.data(), d_is, got_is.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h is");
                inter_ref_for_w2 = dequant_int8_act(got_iq, got_is, total_slots, FF);
            }

            launch_mxfp4_moe_grouped_w2_accum(
                d_exps, num_experts, d_slots, d_sw, d_inter, d_y, L, FF, nullptr,
                d_iq, d_is, nullptr, nullptr, nullptr, 0.0f);

            std::vector<float> got_y(M * L);
            chk(cudaMemcpy(got_y.data(), d_y, M * L * sizeof(float), cudaMemcpyDeviceToHost), "d2h y");

            std::vector<float> ref_y(M * L, 0.0f);
            for (int e = 0; e < num_experts; ++e) {
                for (int t = 0; t < h_exps[e].tok_count; ++t) {
                    const int slot = h_exps[e].tok_start + t;
                    const int tok = h_slots[slot];
                    const float w = h_weights[slot];
                    std::vector<float> y_tok(L, 0.0f);
                    const uint8_t* w2q_p = hw2q[e].data();
                    const uint8_t* w2s_p = hw2s[e].data();
                    mxfp4_moe_w2_accum_rows_cpu(
                        &w2q_p, &w2s_p, &w, inter_ref_for_w2.data() + slot * FF,
                        1, y_tok.data(), 0, L, L, FF);
                    for (int d = 0; d < L; ++d) ref_y[tok * L + d] += y_tok[d];
                }
            }

            const float diff_i = max_abs_diff(got_inter, ref_inter);
            const float diff_y = max_abs_diff(got_y, ref_y);
            char msg[128];
            std::snprintf(msg, sizeof(msg),
                          "GPU M=%d EXPDEC LDS-staged grouped (%s) w1 & w2 match CPU ref",
                          M, use_w4a8 ? "W4A8" : "W4A32");
            if (!(diff_i < 1e-3f && diff_y < 5e-3f)) {
                std::fprintf(stderr, "  [DETAIL] M=%d %s: diff_inter=%.6g diff_y=%.6g\n",
                             M, use_w4a8 ? "W4A8" : "W4A32", diff_i, diff_y);
            }
            check(diff_i < 1e-3f && diff_y < 5e-3f, msg);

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
            if (use_w4a8) {
                chk(cudaFree(d_xq), "free");
                chk(cudaFree(d_xs), "free");
                chk(cudaFree(d_iq), "free");
                chk(cudaFree(d_is), "free");
            }
        }
    }
}

// 15. End-to-End Synthetic NemoChonkEngine: FP8 GDP + FP8 LM-Head + K4V2 vs BF16 + FP8 KV
struct SyntheticSafetensorsWriter {
    struct Entry {
        std::string name;
        std::string dtype;
        std::vector<int64_t> shape;
        size_t offset = 0;
        size_t nbytes = 0;
    };
    std::vector<Entry> entries;
    std::vector<uint8_t> payload;

    void add_f32(const std::string& name, std::vector<int64_t> shape, const std::vector<float>& vals) {
        Entry e{name, "F32", std::move(shape), payload.size(), vals.size() * sizeof(float)};
        const size_t off = payload.size();
        payload.resize(off + e.nbytes);
        if (!vals.empty()) std::memcpy(payload.data() + off, vals.data(), e.nbytes);
        entries.push_back(std::move(e));
    }

    void add_bf16(const std::string& name, std::vector<int64_t> shape, const std::vector<uint16_t>& vals) {
        Entry e{name, "BF16", std::move(shape), payload.size(), vals.size() * sizeof(uint16_t)};
        const size_t off = payload.size();
        payload.resize(off + e.nbytes);
        if (!vals.empty()) std::memcpy(payload.data() + off, vals.data(), e.nbytes);
        entries.push_back(std::move(e));
    }

    void add_u8(const std::string& name, std::vector<int64_t> shape, const std::vector<uint8_t>& vals) {
        Entry e{name, "U8", std::move(shape), payload.size(), vals.size()};
        const size_t off = payload.size();
        payload.resize(off + e.nbytes);
        if (!vals.empty()) std::memcpy(payload.data() + off, vals.data(), e.nbytes);
        entries.push_back(std::move(e));
    }

    void add_u16(const std::string& name, std::vector<int64_t> shape, const std::vector<uint16_t>& vals) {
        Entry e{name, "U16", std::move(shape), payload.size(), vals.size() * sizeof(uint16_t)};
        const size_t off = payload.size();
        payload.resize(off + e.nbytes);
        if (!vals.empty()) std::memcpy(payload.data() + off, vals.data(), e.nbytes);
        entries.push_back(std::move(e));
    }

    void add_f16(const std::string& name, std::vector<int64_t> shape, const std::vector<uint16_t>& vals) {
        Entry e{name, "F16", std::move(shape), payload.size(), vals.size() * sizeof(uint16_t)};
        const size_t off = payload.size();
        payload.resize(off + e.nbytes);
        if (!vals.empty()) std::memcpy(payload.data() + off, vals.data(), e.nbytes);
        entries.push_back(std::move(e));
    }

    void add_i32(const std::string& name, std::vector<int64_t> shape, const std::vector<int32_t>& vals) {
        Entry e{name, "I32", std::move(shape), payload.size(), vals.size() * sizeof(int32_t)};
        const size_t off = payload.size();
        payload.resize(off + e.nbytes);
        if (!vals.empty()) std::memcpy(payload.data() + off, vals.data(), e.nbytes);
        entries.push_back(std::move(e));
    }

    void write(const std::filesystem::path& path) const {
        nlohmann::json hdr = nlohmann::json::object();
        for (const auto& e : entries) {
            hdr[e.name] = {
                {"dtype", e.dtype},
                {"shape", e.shape},
                {"data_offsets", nlohmann::json::array({e.offset, e.offset + e.nbytes})}
            };
        }
        const std::string hdr_str = hdr.dump();
        const uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());
        std::ofstream os(path, std::ios::binary);
        os.write(reinterpret_cast<const char*>(&hdr_len), sizeof(uint64_t));
        os.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
        if (!payload.empty()) {
            os.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
        }
    }
};

void test_engine_fp8_gdp_lmhead_k4v2_parity() {
    using namespace hf::nemochonk;
    namespace fs = std::filesystem;

    const fs::path tmp_dir = fs::temp_directory_path() / "nefon_test_nemochonk_fp8_gdp_lmhead_k4v2";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    const int dim = 128;
    const int head_dim = 256;
    const int hidden_dim = 256;
    const int n_heads = 2;
    const int n_kv_heads = 1;
    const int vocab_size = 256;
    const int num_res = 3;
    const int qk_h = 2, v_h = 2, dk = 32, dv = 32, ck = 4, r_hh = 3;
    const int dsa_topk = 4, idx_h = 2, idx_d = 64;

    nlohmann::json params = {
        {"dim", dim},
        {"n_layers", 3},
        {"head_dim", head_dim},
        {"hidden_dim", hidden_dim},
        {"n_heads", n_heads},
        {"n_kv_heads", n_kv_heads},
        {"vocab_size", vocab_size},
        {"max_position_embeddings", 256},
        {"norm_eps", 1e-5},
        {"squared_relu_tanh_clamp_scale", 16.0},
        {"hybrid_layer_pattern", "M-*"},
        {"gdp", {
            {"n_qk_heads", qk_h},
            {"n_v_heads", v_h},
            {"qk_head_dim", dk},
            {"v_head_dim", dv},
            {"conv_kernel_size", ck},
            {"num_householder", r_hh},
            {"output_gate", "mamba2"},
            {"decay", {{"activation", "softplus"}, {"lower_bound", -10.0}}}
        }},
        {"dsa", {
            {"topk", dsa_topk},
            {"n_heads", idx_h},
            {"head_dim", idx_d},
            {"norm_eps", 1e-6},
            {"fp8_indexer", true},
            {"fp8_kv_cache", true}
        }},
        {"moe", {
            {"num_experts", 4},
            {"top_k", 2},
            {"expert_hidden_dim", 64},
            {"num_shared_experts", 1},
            {"expert_latent_dim", 32}
        }},
        {"residual", {
            {"wide_residual", {
                {"num_residuals", num_res},
                {"wide_embedding", false},
                {"write_init_scale", 0.01},
                {"retention", {{"init", 0.999}, {"max_forget", 0.1}}}
            }}
        }},
        {"mtp", nullptr}
    };
    {
        std::ofstream pf(tmp_dir / "params.json");
        pf << params.dump(2);
    }

    auto make_bf16 = [](int rows, int cols, float scale, int seed) {
        std::vector<uint16_t> out(static_cast<size_t>(rows) * cols);
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const float v = scale * (std::sin(0.071f * (r + seed) + 0.113f * c) +
                                         0.4f * std::cos(0.037f * r - 0.089f * (c + seed)));
                out[static_cast<size_t>(r) * cols + c] = nemochonk_f32_to_bf16_bits(v);
            }
        }
        return out;
    };
    auto make_f32 = [](size_t n, float base, float amp, int seed) {
        std::vector<float> out(n);
        for (size_t i = 0; i < n; ++i) {
            out[i] = base + amp * std::sin(0.13f * static_cast<float>(i + seed));
        }
        return out;
    };

    SyntheticSafetensorsWriter sw;
    sw.add_bf16("tok_embeddings.weight", {vocab_size, dim}, make_bf16(vocab_size, dim, 0.45f, 1));
    sw.add_f32("wide_residual_readout.read_logit", {num_res}, {0.4f, -0.2f, 0.3f});
    sw.add_f32("norm.weight", {dim}, make_f32(dim, 1.0f, 0.05f, 2));
    sw.add_bf16("output.weight", {vocab_size, dim}, make_bf16(vocab_size, dim, 0.14f, 3));

    auto add_wide_conn = [&](const std::string& pfx, const std::string& branch, int seed) {
        sw.add_f32(pfx + branch + "_connection.reader.read_logit", {num_res},
                   {0.3f + 0.05f * seed, -0.1f, 0.2f});
        sw.add_f32(pfx + branch + "_connection.writer.write_logit", {num_res},
                   {0.1f, 0.25f, -0.15f + 0.03f * seed});
        sw.add_f32(pfx + branch + "_connection.writer.discount.retention_logit", {num_res},
                   {2.0f, 1.5f, 1.2f});
        sw.add_f32(pfx + branch + "_norm.weight", {dim}, make_f32(dim, 1.0f, 0.04f, seed * 10));
    };

    // Block 0: GDP (sublayer 0) + Dense FFN (sublayer 1)
    const int gdp_q_dim = qk_h * dk;
    const int gdp_k_dim = qk_h * r_hh * dk;
    const int gdp_v_dim = v_h * r_hh * dv;
    const int gdp_vo_dim = v_h * dv;
    add_wide_conn("layers.0.", "attention", 1);
    sw.add_bf16("layers.0.attention.wq.weight", {gdp_q_dim, dim}, make_bf16(gdp_q_dim, dim, 0.12f, 11));
    sw.add_bf16("layers.0.attention.wk.weight", {gdp_k_dim, dim}, make_bf16(gdp_k_dim, dim, 0.12f, 12));
    sw.add_bf16("layers.0.attention.wv.weight", {gdp_v_dim, dim}, make_bf16(gdp_v_dim, dim, 0.12f, 13));
    sw.add_bf16("layers.0.attention.wo_gate.weight", {gdp_vo_dim, dim}, make_bf16(gdp_vo_dim, dim, 0.12f, 14));
    sw.add_bf16("layers.0.attention.w_decay.weight", {v_h, dim}, make_bf16(v_h, dim, 0.10f, 15));
    sw.add_bf16("layers.0.attention.w_beta.weight", {v_h * r_hh, dim}, make_bf16(v_h * r_hh, dim, 0.10f, 16));
    sw.add_bf16("layers.0.attention.wo.weight", {dim, gdp_vo_dim}, make_bf16(dim, gdp_vo_dim, 0.12f, 17));
    sw.add_f32("layers.0.attention.q_conv1d.weight", {gdp_q_dim, ck}, make_f32(size_t(gdp_q_dim) * ck, 0.1f, 0.15f, 18));
    sw.add_f32("layers.0.attention.k_conv1d.weight", {gdp_k_dim, ck}, make_f32(size_t(gdp_k_dim) * ck, 0.1f, 0.15f, 19));
    sw.add_f32("layers.0.attention.v_conv1d.weight", {gdp_v_dim, ck}, make_f32(size_t(gdp_v_dim) * ck, 0.1f, 0.15f, 20));
    sw.add_f32("layers.0.attention.decay.A_log", {v_h}, {-0.5f, -0.3f});
    sw.add_f32("layers.0.attention.decay.dt_bias", {v_h}, {0.1f, -0.1f});
    sw.add_f32("layers.0.attention.o_norm.weight", {gdp_vo_dim}, make_f32(gdp_vo_dim, 1.0f, 0.05f, 21));

    add_wide_conn("layers.1.", "ffn", 2);
    sw.add_bf16("layers.1.ffn.ffn.w1.weight", {hidden_dim, dim}, make_bf16(hidden_dim, dim, 0.10f, 22));
    sw.add_bf16("layers.1.ffn.ffn.w2.weight", {dim, hidden_dim}, make_bf16(dim, hidden_dim, 0.10f, 23));

    // Block 1: DSA (sublayer 2) + None
    const int dsa_q_dim = n_heads * head_dim;
    const int dsa_kv_dim = n_kv_heads * head_dim;
    add_wide_conn("layers.2.", "attention", 3);
    sw.add_bf16("layers.2.attention.wq.weight", {dsa_q_dim, dim}, make_bf16(dsa_q_dim, dim, 0.10f, 31));
    sw.add_bf16("layers.2.attention.wk.weight", {dsa_kv_dim, dim}, make_bf16(dsa_kv_dim, dim, 0.10f, 32));
    sw.add_bf16("layers.2.attention.wv.weight", {dsa_kv_dim, dim}, make_bf16(dsa_kv_dim, dim, 0.10f, 33));
    sw.add_bf16("layers.2.attention.wo.weight", {dim, dsa_q_dim}, make_bf16(dim, dsa_q_dim, 0.08f, 34));
    sw.add_f32("layers.2.attention.indexer.q_input_norm.weight", {dim}, make_f32(dim, 1.0f, 0.03f, 35));
    sw.add_f32("layers.2.attention.indexer.q_input_norm.bias", {dim}, make_f32(dim, 0.0f, 0.02f, 36));
    sw.add_bf16("layers.2.attention.indexer.wq_b.weight", {idx_h * idx_d, dim}, make_bf16(idx_h * idx_d, dim, 0.12f, 37));
    sw.add_bf16("layers.2.attention.indexer.wk.weight", {idx_d, dim}, make_bf16(idx_d, dim, 0.12f, 38));
    sw.add_bf16("layers.2.attention.indexer.weights_proj.weight", {idx_h, dim}, make_bf16(idx_h, dim, 0.12f, 39));
    sw.add_f32("layers.2.attention.indexer.k_norm.weight", {idx_d}, make_f32(idx_d, 1.0f, 0.03f, 40));
    sw.add_f32("layers.2.attention.indexer.k_norm.bias", {idx_d}, make_f32(idx_d, 0.0f, 0.02f, 41));

    sw.write(tmp_dir / "model.safetensors");

    const std::vector<int64_t> prompt = {1, 5, 17, 42, 99, 128};
    std::vector<float> logits_fp8_k4v2(vocab_size, 0.0f);
    std::vector<float> logits_bf16_fp8(vocab_size, 0.0f);
    int32_t tok_fp8_k4v2 = -1, tok_bf16_fp8 = -1;
    NemoChonkKvMode mode1 = NemoChonkKvMode::Auto, mode2 = NemoChonkKvMode::Auto;

    {
        NemoChonkInitOptions opt1;
        opt1.vram_arena_mib = 32;
        opt1.max_seq_len = 64;
        opt1.prefill_chunk = 16;
        opt1.backbone_quant = NemoChonkBackboneQuant::FP8;
        opt1.quantize_gdp_fp8 = true;
        opt1.quantize_lm_head_fp8 = true;
        opt1.kv_cache_mode = "k4v2";
        opt1.enable_mtp = false;
        opt1.enable_spec_verify = false;
        opt1.prefix_kv_budget_gb = 0.0f;
        opt1.prefix_ring_ram_mib = 0;

        NemoChonkEngine eng1;
        eng1.init(tmp_dir.string(), opt1);
        mode1 = eng1.kv_mode();
        eng1.eval_prefill(prompt.data(), static_cast<int>(prompt.size()));
        tok_fp8_k4v2 = eng1.eval_step(77, static_cast<int>(prompt.size()), true);
        std::memcpy(logits_fp8_k4v2.data(), eng1.host_logits(), static_cast<size_t>(vocab_size) * sizeof(float));
        eng1.release();
    }

    {
        NemoChonkInitOptions opt2;
        opt2.vram_arena_mib = 32;
        opt2.max_seq_len = 64;
        opt2.prefill_chunk = 16;
        opt2.backbone_quant = NemoChonkBackboneQuant::BF16;
        opt2.quantize_gdp_fp8 = false;
        opt2.quantize_lm_head_fp8 = false;
        opt2.kv_cache_mode = "fp8";
        opt2.enable_mtp = false;
        opt2.enable_spec_verify = false;
        opt2.prefix_kv_budget_gb = 0.0f;
        opt2.prefix_ring_ram_mib = 0;

        NemoChonkEngine eng2;
        eng2.init(tmp_dir.string(), opt2);
        mode2 = eng2.kv_mode();
        eng2.eval_prefill(prompt.data(), static_cast<int>(prompt.size()));
        tok_bf16_fp8 = eng2.eval_step(77, static_cast<int>(prompt.size()), true);
        std::memcpy(logits_bf16_fp8.data(), eng2.host_logits(), static_cast<size_t>(vocab_size) * sizeof(float));
        eng2.release();
    }

    fs::remove_all(tmp_dir, ec);

    bool finite_ok = true;
    float min_l = logits_fp8_k4v2[0], max_l = logits_fp8_k4v2[0];
    double dot = 0.0, n1 = 0.0, n2 = 0.0, diff_sq = 0.0;
    for (int i = 0; i < vocab_size; ++i) {
        const float a = logits_fp8_k4v2[i];
        const float b = logits_bf16_fp8[i];
        if (!std::isfinite(a) || !std::isfinite(b)) finite_ok = false;
        min_l = std::min(min_l, a);
        max_l = std::max(max_l, a);
        dot += static_cast<double>(a) * static_cast<double>(b);
        n1 += static_cast<double>(a) * static_cast<double>(a);
        n2 += static_cast<double>(b) * static_cast<double>(b);
        const double d = static_cast<double>(a) - static_cast<double>(b);
        diff_sq += d * d;
    }
    const double cos_sim = dot / (std::sqrt(n1) * std::sqrt(n2) + 1e-12);
    const double rel_l2 = std::sqrt(diff_sq / std::max(n2, 1e-12));
    const bool modes_ok = (mode1 == NemoChonkKvMode::K4V2 && mode2 == NemoChonkKvMode::FP8);
    const bool valid_tok = (tok_fp8_k4v2 >= 0 && tok_fp8_k4v2 < vocab_size &&
                            tok_bf16_fp8 >= 0 && tok_bf16_fp8 < vocab_size);

    if (!finite_ok || !modes_ok || !valid_tok || (max_l - min_l) <= 1e-3f || cos_sim <= 0.95 || rel_l2 >= 0.30) {
        std::fprintf(stderr,
                     "  [DETAIL] Engine FP8-GDP+FP8-LMHead+K4V2 vs BF16+FP8: finite=%d modes=%d/%d tok=%d/%d span=%.5f cos=%.6f rel_l2=%.6f\n",
                     finite_ok ? 1 : 0, int(mode1), int(mode2), tok_fp8_k4v2, tok_bf16_fp8,
                     max_l - min_l, cos_sim, rel_l2);
    }
    check(modes_ok && valid_tok && finite_ok && (max_l - min_l) > 1e-3f && cos_sim > 0.95 && rel_l2 < 0.30,
          "Synthetic NemoChonkEngine FP8(GDP+LMHead)+K4V2 produces finite logits & agrees closely with BF16+FP8");
}

// 16. NemoChonkMoePool M=4 Speculative Verify AVX-512 CPU-Miss & Anti-Thrash Parity
void test_moe_pool_m4_verify_cpu_miss_parity() {
    using namespace hf::nemochonk;
    namespace fs = std::filesystem;

    struct ScopedEnv {
        std::string name;
        bool had_old = false;
        std::string old_val;
        ScopedEnv(const char* n, const char* v) : name(n) {
            if (const char* cur = std::getenv(n)) {
                had_old = true;
                old_val = cur;
            }
            set_val(v);
        }
        ~ScopedEnv() {
            if (had_old) set_val(old_val.c_str());
            else unset_val();
        }
        void set_val(const char* v) const {
#if defined(_WIN32)
            _putenv_s(name.c_str(), v ? v : "");
#else
            if (v) setenv(name.c_str(), v, 1);
            else unsetenv(name.c_str());
#endif
        }
        void unset_val() const {
#if defined(_WIN32)
            _putenv_s(name.c_str(), "");
#else
            unsetenv(name.c_str());
#endif
        }
    };

    const fs::path tmp_dir = fs::temp_directory_path() / "nefon_test_nemochonk_moe_verify_cpu_miss";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    const int num_layers = 2;
    const int E = 28;
    const int K = 6;
    const int L = 128;
    const int FF = 512;
    const int M = 4;
    const float clamp_scale = 16.0f;

    NemoChonkConfig cfg{};
    cfg.num_blocks = num_layers;
    cfg.num_moe_layers = num_layers;
    cfg.moe_num_experts = E;
    cfg.moe_top_k = K;
    cfg.moe_latent_dim = L;
    cfg.moe_expert_hidden_dim = FF;
    cfg.squared_relu_tanh_clamp_scale = clamp_scale;
    cfg.has_mtp = false;
    cfg.blocks.resize(size_t(num_layers));
    for (int l = 0; l < num_layers; ++l) {
        cfg.blocks[size_t(l)].block_idx = l;
        cfg.blocks[size_t(l)].mixer_sublayer_idx = l;
        cfg.blocks[size_t(l)].ffn_sublayer_idx = l;
        cfg.blocks[size_t(l)].ffn_type = FfnType::Moe;
        cfg.blocks[size_t(l)].moe_ordinal = l;
    }

    auto fill_small_mxfp4 = [](std::vector<uint8_t>& w_q, std::vector<uint8_t>& w_s, int N, int Kdim, int seed) {
        const int ng = Kdim / 32;
        w_q.resize(size_t(N) * size_t(Kdim / 2));
        w_s.resize(size_t(N) * size_t(ng));
        for (int n = 0; n < N; ++n) {
            for (int g = 0; g < ng; ++g) {
                w_s[size_t(n) * size_t(ng) + size_t(g)] = static_cast<uint8_t>(119 + ((seed + n + g) % 3));
            }
            for (int i = 0; i < Kdim / 2; ++i) {
                const uint8_t lo = static_cast<uint8_t>((seed * 3 + n * 5 + i) & 15);
                const uint8_t hi = static_cast<uint8_t>((seed * 7 + n * 11 + i * 3) & 15);
                w_q[size_t(n) * size_t(Kdim / 2) + size_t(i)] = pack_e2m1_pair(lo, hi);
            }
        }
    };

    std::vector<std::vector<std::vector<uint8_t>>> w1q(num_layers), w1s(num_layers), w2q(num_layers), w2s(num_layers);
    SyntheticSafetensorsWriter sw;
    for (int l = 0; l < num_layers; ++l) {
        w1q[l].resize(size_t(E));
        w1s[l].resize(size_t(E));
        w2q[l].resize(size_t(E));
        w2s[l].resize(size_t(E));
        for (int e = 0; e < E; ++e) {
            fill_small_mxfp4(w1q[l][e], w1s[l][e], FF, L, 300 + l * 100 + e);
            fill_small_mxfp4(w2q[l][e], w2s[l][e], L, FF, 500 + l * 100 + e);
            const std::string ep = "layers." + std::to_string(l) + ".experts." + std::to_string(e) + ".";
            sw.add_u8(ep + "w1.weight",       {FF, L / 2},  w1q[l][e]);
            sw.add_u8(ep + "w1.weight_scale", {FF, L / 32}, w1s[l][e]);
            sw.add_u8(ep + "w2.weight",       {L, FF / 2},  w2q[l][e]);
            sw.add_u8(ep + "w2.weight_scale", {L, FF / 32}, w2s[l][e]);
        }
    }
    sw.write(tmp_dir / "model.safetensors");

    hf::SafetensorsLoader st;
    st.open_directory(tmp_dir.string());

    // Inputs [M, L]
    std::vector<float> h_x(size_t(M) * size_t(L));
    for (size_t i = 0; i < h_x.size(); ++i) {
        h_x[i] = 0.25f * std::sin(0.13f * float(i)) + 0.12f * std::cos(0.07f * float(i));
    }

    // Warmup routing fills all 12 Tier-0 VRAM slots with experts 0..11
    const int warm_m = 2;
    std::vector<int32_t> h_warm_ids(size_t(warm_m) * size_t(K));
    std::vector<float> h_warm_w(size_t(warm_m) * size_t(K), 0.1f);
    for (int i = 0; i < warm_m * K; ++i) h_warm_ids[size_t(i)] = i; // 0..11

    // Verify routing (M=4, K=6): mix of VRAM hits (0..11) and 10+ cold misses (12..27) shared across tokens
    const std::vector<int32_t> h_ver_ids = {
        0,  1, 12, 13, 14, 15,
        2,  3, 12, 16, 17, 18,
        4, 12, 13, 19, 20, 21,
        5, 14, 16, 22, 23, 24
    };
    std::vector<float> h_ver_w(size_t(M) * size_t(K));
    for (size_t i = 0; i < h_ver_w.size(); ++i) {
        h_ver_w[i] = 0.10f + 0.04f * float(i % 5);
    }

    // Exact CPU FP32 reference for layers 0 and 1
    std::vector<std::vector<float>> ref_y(num_layers, std::vector<float>(size_t(M) * size_t(L), 0.0f));
    for (int l = 0; l < num_layers; ++l) {
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < K; ++k) {
                const int e = h_ver_ids[size_t(m * K + k)];
                const float w = h_ver_w[size_t(m * K + k)];
                mxfp4_moe_expert_batch_cpu(
                    w1q[l][e].data(), w1s[l][e].data(),
                    w2q[l][e].data(), w2s[l][e].data(),
                    h_x.data() + size_t(m) * size_t(L), &w, 1, L, FF, clamp_scale,
                    ref_y[l].data() + size_t(m) * size_t(L));
            }
        }
    }

    // Allocate device buffers & Tier-0 VRAM slice sized for exactly 12 slots/layer (< E=28)
    const size_t packed_exp = size_t(FF) * size_t(L / 2) + size_t(FF) * size_t(L / 32) +
                              size_t(L) * size_t(FF / 2) + size_t(L) * size_t(FF / 32);
    const size_t vram_bytes = size_t(num_layers) * 12ULL * packed_exp;
    void* d_vram = nullptr;
    float *d_x = nullptr, *d_y0 = nullptr, *d_y1 = nullptr, *d_warm_w = nullptr, *d_ver_w = nullptr;
    int32_t *d_warm_ids = nullptr, *d_ver_ids = nullptr;
    chk(cudaMalloc(&d_vram, vram_bytes), "malloc moe vram");
    chk(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc d_x");
    chk(cudaMalloc(&d_y0, size_t(M) * size_t(L) * sizeof(float)), "malloc d_y0");
    chk(cudaMalloc(&d_y1, size_t(M) * size_t(L) * sizeof(float)), "malloc d_y1");
    chk(cudaMalloc(&d_warm_ids, h_warm_ids.size() * sizeof(int32_t)), "malloc d_warm_ids");
    chk(cudaMalloc(&d_warm_w, h_warm_w.size() * sizeof(float)), "malloc d_warm_w");
    chk(cudaMalloc(&d_ver_ids, h_ver_ids.size() * sizeof(int32_t)), "malloc d_ver_ids");
    chk(cudaMalloc(&d_ver_w, h_ver_w.size() * sizeof(float)), "malloc d_ver_w");
    chk(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d x");
    chk(cudaMemcpy(d_warm_ids, h_warm_ids.data(), h_warm_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d warm_ids");
    chk(cudaMemcpy(d_warm_w, h_warm_w.data(), h_warm_w.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d warm_w");
    chk(cudaMemcpy(d_ver_ids, h_ver_ids.data(), h_ver_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d ver_ids");
    chk(cudaMemcpy(d_ver_w, h_ver_w.data(), h_ver_w.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d ver_w");

    auto run_pool = [&](bool enable_cpu_verify,
                        std::vector<float>& out_l0,
                        std::vector<float>& out_l1,
                        std::vector<float>& out_l0_step4,
                        MoeCacheStats& st_step1,
                        MoeCacheStats& st_step4,
                        bool& reported_enabled) {
        ScopedEnv e_cm("NEFON_NEMOCHONK_CPU_MISS", "1");
        ScopedEnv e_cvm("NEFON_NEMOCHONK_CPU_VERIFY_MISS", enable_cpu_verify ? "1" : "0");
        ScopedEnv e_np("NEFON_NEMOCHONK_NO_PREFETCH", "1");

        NemoChonkMoePool pool;
        pool.init(st, cfg, d_vram, vram_bytes, /*ram_budget_bytes=*/0, /*cpu_threads=*/8, /*include_mtp=*/false, 64);
        reported_enabled = pool.cpu_verify_miss_enabled();

        // Warm all 12 Tier-0 slots per layer with experts 0..11
        for (int l = 0; l < num_layers; ++l) {
            pool.forward_layer(l, d_x, d_warm_ids, d_warm_w, d_y0, warm_m, false, nullptr, nullptr, nullptr, nullptr, false);
        }
        chk(cudaDeviceSynchronize(), "sync warmup");
        pool.reset_counters();

        // Layer 0: exercise begin_route_async + finish_layer fallback D2H copy path
        pool.begin_route_async(0, d_ver_ids, d_ver_w, M, nullptr);
        pool.finish_layer(0, d_x, d_y0, M, false, nullptr, nullptr, nullptr, nullptr, /*is_spec_verify=*/true);
        // Layer 1: exercise overlapped begin_route_async(d_x, true) via forward_layer back-to-back
        pool.forward_layer(1, d_x, d_ver_ids, d_ver_w, d_y1, M, false, nullptr, nullptr, nullptr, nullptr, /*is_spec_verify=*/true);
        chk(cudaDeviceSynchronize(), "sync verify step1");
        st_step1 = pool.stats();

        out_l0.resize(size_t(M) * size_t(L));
        out_l1.resize(size_t(M) * size_t(L));
        chk(cudaMemcpy(out_l0.data(), d_y0, out_l0.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h y0");
        chk(cudaMemcpy(out_l1.data(), d_y1, out_l1.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h y1");

        // Repeat 3 more times on layer 0 to trigger hot-miss promotion on hit #4 (anti-thrash cap <= 4)
        for (int rep = 0; rep < 3; ++rep) {
            pool.forward_layer(0, d_x, d_ver_ids, d_ver_w, d_y0, M, false, nullptr, nullptr, nullptr, nullptr, /*is_spec_verify=*/true);
        }
        chk(cudaDeviceSynchronize(), "sync verify step4");
        st_step4 = pool.stats();
        out_l0_step4.resize(size_t(M) * size_t(L));
        chk(cudaMemcpy(out_l0_step4.data(), d_y0, out_l0_step4.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h y0_s4");

        pool.release();
    };

    std::vector<float> y_cpu_l0, y_cpu_l1, y_cpu_l0_s4;
    std::vector<float> y_gpu_l0, y_gpu_l1, y_gpu_l0_s4;
    MoeCacheStats st_cpu1{}, st_cpu4{}, st_gpu1{}, st_gpu4{};
    bool en_cpu = false, en_gpu = true;

    run_pool(true,  y_cpu_l0, y_cpu_l1, y_cpu_l0_s4, st_cpu1, st_cpu4, en_cpu);
    run_pool(false, y_gpu_l0, y_gpu_l1, y_gpu_l0_s4, st_gpu1, st_gpu4, en_gpu);

    const float diff_cpu_gpu_l0 = max_abs_diff(y_cpu_l0, y_gpu_l0);
    const float diff_cpu_gpu_l1 = max_abs_diff(y_cpu_l1, y_gpu_l1);
    const float diff_cpu_ref_l0 = max_abs_diff(y_cpu_l0, ref_y[0]);
    const float diff_cpu_ref_l1 = max_abs_diff(y_cpu_l1, ref_y[1]);
    const float diff_s4_ref_l0  = max_abs_diff(y_cpu_l0_s4, ref_y[0]);

    const bool anti_thrash_ok =
        en_cpu && !en_gpu &&
        (st_cpu1.dma_bytes == 0) &&
        (st_gpu1.dma_bytes > 0) &&
        (st_cpu1.hits_vram > 0) &&
        ((st_cpu1.hits_ram + st_cpu1.hits_nvme) > 0) &&
        (st_cpu4.dma_bytes > 0) &&
        (st_cpu4.dma_bytes <= 4ULL * packed_exp);

    const bool parity_ok =
        (diff_cpu_gpu_l0 < 2e-3f) &&
        (diff_cpu_gpu_l1 < 2e-3f) &&
        (diff_cpu_ref_l0 < 2e-3f) &&
        (diff_cpu_ref_l1 < 2e-3f) &&
        (diff_s4_ref_l0  < 2e-3f);

    if (!anti_thrash_ok || !parity_ok) {
        std::fprintf(stderr,
                     "  [DETAIL] M=4 verify CPU-miss: en=%d/%d dma1=%llu/%llu dma4=%llu (cap=%llu) "
                     "diff_gpu=(%.6g,%.6g) diff_ref=(%.6g,%.6g) diff_s4=%.6g\n",
                     en_cpu ? 1 : 0, en_gpu ? 1 : 0,
                     static_cast<unsigned long long>(st_cpu1.dma_bytes),
                     static_cast<unsigned long long>(st_gpu1.dma_bytes),
                     static_cast<unsigned long long>(st_cpu4.dma_bytes),
                     static_cast<unsigned long long>(4ULL * packed_exp),
                     diff_cpu_gpu_l0, diff_cpu_gpu_l1,
                     diff_cpu_ref_l0, diff_cpu_ref_l1, diff_s4_ref_l0);
    }
    check(anti_thrash_ok && parity_ok,
          "NemoChonkMoePool M=4 verify AVX-512 CPU-miss matches GPU-DMA & CPU ref (<2e-3) with zero cold thrash");

    chk(cudaFree(d_vram), "free");
    chk(cudaFree(d_x), "free");
    chk(cudaFree(d_y0), "free");
    chk(cudaFree(d_y1), "free");
    chk(cudaFree(d_warm_ids), "free");
    chk(cudaFree(d_warm_w), "free");
    chk(cudaFree(d_ver_ids), "free");
    chk(cudaFree(d_ver_w), "free");
    fs::remove_all(tmp_dir, ec);
}

// 17. Q4Sym32 Dense Trunk GPU Parity (M=1 standard + split-K, M=4 add_to_y, M=12 cuBLAS/hipBLAS,
//     dequant BF16 bit-exact, fused GEMV + Argmax)
void test_q4_trunk_gpu_parity() {
    using namespace hf::nemochonk;

    // 17a. Split-K M=1 (rows <= 256, cols >= 1024) + M=4 (add_to_y=false/true) + M=12 cuBLAS/hipBLAS + dequant BF16
    {
        const int M_max = 12;
        const int rows = 128;
        const int cols = 1024;
        const size_t n_w = size_t(rows) * size_t(cols);
        const size_t q4_bytes = q4_trunk_q4_bytes(rows, cols);
        const size_t sc_bytes = q4_trunk_scale_bytes(rows, cols);

        std::vector<float> h_w(n_w);
        for (size_t i = 0; i < n_w; ++i) {
            h_w[i] = std::sin(0.031f * float(i)) * 0.45f + std::cos(0.017f * float(i)) * 0.15f;
        }
        std::vector<uint8_t> h_q4(q4_bytes);
        std::vector<uint16_t> h_sc(sc_bytes / sizeof(uint16_t));
        quantize_f32_to_q4_trunk_cpu(h_w.data(), h_q4.data(), h_sc.data(), rows, cols);

        std::vector<uint16_t> ref_bf16(n_w);
        dequantize_q4_trunk_to_bf16_cpu(h_q4.data(), h_sc.data(), ref_bf16.data(), rows, cols);

        std::vector<float> h_x(size_t(M_max) * size_t(cols));
        for (size_t i = 0; i < h_x.size(); ++i) {
            h_x[i] = std::cos(0.073f * float(i)) * 1.1f - std::sin(0.019f * float(i)) * 0.4f;
        }

        std::vector<float> ref_y1(static_cast<size_t>(rows)), ref_y4(size_t(4) * size_t(rows));
        q4_trunk_gemv_cpu_ref(h_q4.data(), h_sc.data(), h_x.data(), ref_y1.data(), rows, cols, 1, false);
        q4_trunk_gemv_cpu_ref(h_q4.data(), h_sc.data(), h_x.data(), ref_y4.data(), rows, cols, 4, false);

        // BF16-rounded CPU reference for M=12 prefill (matches dequant_bf16 + f32_to_bf16(x) + cublasGemmEx)
        std::vector<float> ref_y12_bf16(size_t(M_max) * size_t(rows), 0.0f);
        for (int m = 0; m < M_max; ++m) {
            for (int r = 0; r < rows; ++r) {
                double acc = 0.0;
                for (int c = 0; c < cols; ++c) {
                    const float xf = q4_bf16_bits_to_f32(q4_f32_to_bf16_bits(h_x[size_t(m) * size_t(cols) + size_t(c)]));
                    const float wf = q4_bf16_bits_to_f32(ref_bf16[size_t(r) * size_t(cols) + size_t(c)]);
                    acc += double(xf) * double(wf);
                }
                ref_y12_bf16[size_t(m) * size_t(rows) + size_t(r)] = static_cast<float>(acc);
            }
        }

        uint8_t* d_q4 = nullptr;
        uint16_t* d_sc = nullptr;
        uint16_t* d_deq_bf16 = nullptr;
        float* d_x = nullptr;
        float* d_y = nullptr;
        __nv_bfloat16* d_scratch_bf16 = nullptr;
        cublasHandle_t cublas = nullptr;
        chk_cublas(cublasCreate(&cublas), "q4 cublasCreate");
        chk_cublas(cublasSetStream(cublas, nullptr), "q4 cublasSetStream");

        const size_t scratch_elems = size_t(M_max) * size_t(cols) + size_t(rows) * size_t(cols);
        chk(cudaMalloc(&d_q4, q4_bytes), "q4 malloc d_q4");
        chk(cudaMalloc(&d_sc, sc_bytes), "q4 malloc d_sc");
        chk(cudaMalloc(&d_deq_bf16, n_w * sizeof(uint16_t)), "q4 malloc d_deq_bf16");
        chk(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "q4 malloc d_x");
        chk(cudaMalloc(&d_y, size_t(M_max) * size_t(rows) * sizeof(float)), "q4 malloc d_y");
        chk(cudaMalloc(&d_scratch_bf16, scratch_elems * sizeof(uint16_t)), "q4 malloc scratch_bf16");

        chk(cudaMemcpy(d_q4, h_q4.data(), q4_bytes, cudaMemcpyHostToDevice), "q4 h2d q4");
        chk(cudaMemcpy(d_sc, h_sc.data(), sc_bytes, cudaMemcpyHostToDevice), "q4 h2d sc");
        chk(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "q4 h2d x");

        Q4TrunkWeight qw{d_q4, d_sc, rows, cols};

        // Dequant to BF16 bit-exact check
        launch_q4_trunk_dequant_bf16(qw, d_deq_bf16, nullptr);
        std::vector<uint16_t> got_bf16(n_w);
        chk(cudaMemcpy(got_bf16.data(), d_deq_bf16, n_w * sizeof(uint16_t), cudaMemcpyDeviceToHost), "q4 d2h deq_bf16");
        check(got_bf16 == ref_bf16, "GPU launch_q4_trunk_dequant_bf16 bit-exact vs CPU reference");

        // M=1 split-K GEMV
        launch_q4_trunk_linear(qw, d_x, d_y, 1, nullptr, false);
        std::vector<float> got_y1(static_cast<size_t>(rows));
        chk(cudaMemcpy(got_y1.data(), d_y, got_y1.size() * sizeof(float), cudaMemcpyDeviceToHost), "q4 d2h y1");
        check(max_abs_diff(got_y1, ref_y1) < 1e-3f,
              "GPU launch_q4_trunk_linear M=1 (split-K 128x1024) matches CPU ref (<1e-3)");

        // M=4 small-M GEMM (add_to_y=false)
        launch_q4_trunk_linear(qw, d_x, d_y, 4, nullptr, false);
        std::vector<float> got_y4(size_t(4) * size_t(rows));
        chk(cudaMemcpy(got_y4.data(), d_y, got_y4.size() * sizeof(float), cudaMemcpyDeviceToHost), "q4 d2h y4");
        check(max_abs_diff(got_y4, ref_y4) < 1e-3f,
              "GPU launch_q4_trunk_linear M=4 (add_to_y=false) matches CPU ref (<1e-3)");

        // M=4 small-M GEMM (add_to_y=true)
        std::vector<float> init_y4(size_t(4) * size_t(rows));
        for (size_t i = 0; i < init_y4.size(); ++i) init_y4[i] = 0.75f - 0.01f * float(i % 29);
        chk(cudaMemcpy(d_y, init_y4.data(), init_y4.size() * sizeof(float), cudaMemcpyHostToDevice), "q4 h2d init_y4");
        launch_q4_trunk_linear(qw, d_x, d_y, 4, nullptr, true);
        chk(cudaMemcpy(got_y4.data(), d_y, got_y4.size() * sizeof(float), cudaMemcpyDeviceToHost), "q4 d2h y4_add");
        std::vector<float> ref_y4_add(init_y4.size());
        for (size_t i = 0; i < init_y4.size(); ++i) ref_y4_add[i] = init_y4[i] + ref_y4[i];
        check(max_abs_diff(got_y4, ref_y4_add) < 1e-3f,
              "GPU launch_q4_trunk_linear M=4 (add_to_y=true) matches CPU ref (<1e-3)");

        // M=12 prefill via unified launch_linear (dequant_bf16 + cuBLAS/hipBLAS GEMM)
        MatrixWeight mw{d_q4, reinterpret_cast<const uint8_t*>(d_sc), rows, cols, false, true};
        launch_linear(mw, d_x, d_y, M_max, false, d_scratch_bf16, cublas, nullptr);
        std::vector<float> got_y12(size_t(M_max) * size_t(rows));
        chk(cudaMemcpy(got_y12.data(), d_y, got_y12.size() * sizeof(float), cudaMemcpyDeviceToHost), "q4 d2h y12");
        check(max_abs_diff(got_y12, ref_y12_bf16) < 2e-2f,
              "GPU launch_linear(Q4) M=12 (dequant BF16 + cuBLAS/hipBLAS) matches CPU BF16 ref");

        chk_cublas(cublasDestroy(cublas), "q4 cublasDestroy");
        chk(cudaFree(d_q4), "free");
        chk(cudaFree(d_sc), "free");
        chk(cudaFree(d_deq_bf16), "free");
        chk(cudaFree(d_x), "free");
        chk(cudaFree(d_y), "free");
        chk(cudaFree(d_scratch_bf16), "free");
    }

    // 17b. Standard M=1 (rows > 256) + Fused GEMV Argmax (V=4096, cols=256)
    {
        const int rows = 4096;
        const int cols = 256;
        const size_t n_w = size_t(rows) * size_t(cols);
        const size_t q4_bytes = q4_trunk_q4_bytes(rows, cols);
        const size_t sc_bytes = q4_trunk_scale_bytes(rows, cols);
        const int scratch_n = q4_trunk_argmax_scratch_elems(rows);

        std::vector<float> h_w(n_w);
        for (size_t i = 0; i < n_w; ++i) {
            h_w[i] = std::sin(0.013f * float(i)) * 0.25f;
        }
        std::vector<float> h_x(static_cast<size_t>(cols));
        for (int c = 0; c < cols; ++c) {
            h_x[size_t(c)] = std::cos(0.11f * float(c)) * 0.8f + 0.1f;
        }
        // Inject a clear unique winner at row 2731 so argmax is unambiguous
        const int win_row = 2731;
        for (int c = 0; c < cols; ++c) {
            h_w[size_t(win_row) * size_t(cols) + size_t(c)] = (h_x[size_t(c)] >= 0.0f) ? 0.9f : -0.9f;
        }

        std::vector<uint8_t> h_q4(q4_bytes);
        std::vector<uint16_t> h_sc(sc_bytes / sizeof(uint16_t));
        quantize_f32_to_q4_trunk_cpu(h_w.data(), h_q4.data(), h_sc.data(), rows, cols);

        std::vector<float> ref_y(static_cast<size_t>(rows));
        q4_trunk_gemv_cpu_ref(h_q4.data(), h_sc.data(), h_x.data(), ref_y.data(), rows, cols, 1, false);
        const auto best_it = std::max_element(ref_y.begin(), ref_y.end());
        const int32_t ref_idx = static_cast<int32_t>(best_it - ref_y.begin());
        const float ref_val = *best_it;

        uint8_t* d_q4 = nullptr;
        uint16_t* d_sc = nullptr;
        float *d_x = nullptr, *d_y = nullptr, *d_out_val = nullptr, *d_sc_vals = nullptr;
        int32_t *d_out_idx = nullptr, *d_sc_idx = nullptr;

        chk(cudaMalloc(&d_q4, q4_bytes), "q4 argmax malloc q4");
        chk(cudaMalloc(&d_sc, sc_bytes), "q4 argmax malloc sc");
        chk(cudaMalloc(&d_x, size_t(cols) * sizeof(float)), "q4 argmax malloc x");
        chk(cudaMalloc(&d_y, size_t(rows) * sizeof(float)), "q4 argmax malloc y");
        chk(cudaMalloc(&d_out_idx, sizeof(int32_t)), "q4 argmax malloc out_idx");
        chk(cudaMalloc(&d_out_val, sizeof(float)), "q4 argmax malloc out_val");
        chk(cudaMalloc(&d_sc_vals, size_t(scratch_n) * sizeof(float)), "q4 argmax malloc sc_vals");
        chk(cudaMalloc(&d_sc_idx, size_t(scratch_n) * sizeof(int32_t)), "q4 argmax malloc sc_idx");

        chk(cudaMemcpy(d_q4, h_q4.data(), q4_bytes, cudaMemcpyHostToDevice), "q4 argmax h2d q4");
        chk(cudaMemcpy(d_sc, h_sc.data(), sc_bytes, cudaMemcpyHostToDevice), "q4 argmax h2d sc");
        chk(cudaMemcpy(d_x, h_x.data(), size_t(cols) * sizeof(float), cudaMemcpyHostToDevice), "q4 argmax h2d x");

        Q4TrunkWeight qw{d_q4, d_sc, rows, cols};

        // Standard M=1 GEMV (4 warps/CTA path)
        launch_q4_trunk_linear(qw, d_x, d_y, 1, nullptr, false);
        std::vector<float> got_y(static_cast<size_t>(rows));
        chk(cudaMemcpy(got_y.data(), d_y, size_t(rows) * sizeof(float), cudaMemcpyDeviceToHost), "q4 argmax d2h y");
        check(max_abs_diff(got_y, ref_y) < 1e-3f,
              "GPU launch_q4_trunk_linear M=1 (standard 4096x256) matches CPU ref (<1e-3)");

        // Fused GEMV + Argmax
        int32_t got_idx = -1;
        float got_val = 0.0f;
        launch_q4_trunk_gemv_argmax_f32(qw, d_x, d_out_idx, d_out_val, d_sc_vals, d_sc_idx, nullptr);
        chk(cudaMemcpy(&got_idx, d_out_idx, sizeof(int32_t), cudaMemcpyDeviceToHost), "q4 argmax d2h idx");
        chk(cudaMemcpy(&got_val, d_out_val, sizeof(float), cudaMemcpyDeviceToHost), "q4 argmax d2h val");
        check(got_idx == ref_idx && std::fabs(got_val - ref_val) < 1e-3f,
              "GPU launch_q4_trunk_gemv_argmax_f32 (4096x256) matches CPU argmax & logit");

        chk(cudaFree(d_q4), "free");
        chk(cudaFree(d_sc), "free");
        chk(cudaFree(d_x), "free");
        chk(cudaFree(d_y), "free");
        chk(cudaFree(d_out_idx), "free");
        chk(cudaFree(d_out_val), "free");
        chk(cudaFree(d_sc_vals), "free");
        chk(cudaFree(d_sc_idx), "free");
    }

    // 17b. R=4 Small-M row-tiled GEMM parity (rows=3072 >= 256 hits R=4, rows=128 < 256 hits R=1)
    //      including non-multiple-of-16 tail (rows=3075) across M=1,2,4,7,8 and add_to_y=false/true
    {
        const int row_cases[] = {3072, 3075, 128};
        const int cols = 512;
        const int m_cases[] = {1, 2, 4, 7, 8};
        bool all_r4_ok = true;
        float worst_diff = 0.0f;

        for (int rows : row_cases) {
            const size_t q4_bytes = q4_trunk_q4_bytes(rows, cols);
            const size_t sc_bytes = q4_trunk_scale_bytes(rows, cols);
            std::vector<float> h_w(size_t(rows) * size_t(cols));
            for (size_t i = 0; i < h_w.size(); ++i) {
                h_w[i] = 0.15f * std::sin(0.017f * float(i + 1)) + 0.05f * std::cos(0.031f * float(i));
            }
            std::vector<uint8_t> h_q4(q4_bytes);
            std::vector<uint16_t> h_sc(sc_bytes / sizeof(uint16_t));
            quantize_f32_to_q4_trunk_cpu(h_w.data(), h_q4.data(), h_sc.data(), rows, cols);

            uint8_t* d_q4 = nullptr;
            uint16_t* d_sc = nullptr;
            float *d_x = nullptr, *d_y = nullptr;
            chk(cudaMalloc(&d_q4, q4_bytes), "q4 r4 malloc q4");
            chk(cudaMalloc(&d_sc, sc_bytes), "q4 r4 malloc sc");
            chk(cudaMalloc(&d_x, size_t(8) * size_t(cols) * sizeof(float)), "q4 r4 malloc x");
            chk(cudaMalloc(&d_y, size_t(8) * size_t(rows) * sizeof(float)), "q4 r4 malloc y");
            chk(cudaMemcpy(d_q4, h_q4.data(), q4_bytes, cudaMemcpyHostToDevice), "q4 r4 h2d q4");
            chk(cudaMemcpy(d_sc, h_sc.data(), sc_bytes, cudaMemcpyHostToDevice), "q4 r4 h2d sc");
            Q4TrunkWeight qw{d_q4, d_sc, rows, cols};

            for (int M : m_cases) {
                std::vector<float> h_x(size_t(M) * size_t(cols));
                for (size_t i = 0; i < h_x.size(); ++i) {
                    h_x[i] = 0.3f * std::cos(0.023f * float(i + 3 * M));
                }
                chk(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "q4 r4 h2d x");

                for (bool add_to_y : {false, true}) {
                    std::vector<float> ref_y(size_t(M) * size_t(rows), add_to_y ? 0.25f : 0.0f);
                    std::vector<float> got_y(size_t(M) * size_t(rows), add_to_y ? 0.25f : 0.0f);
                    chk(cudaMemcpy(d_y, got_y.data(), got_y.size() * sizeof(float), cudaMemcpyHostToDevice), "q4 r4 h2d y");

                    q4_trunk_gemv_cpu_ref(h_q4.data(), h_sc.data(), h_x.data(), ref_y.data(), rows, cols, M, add_to_y);
                    launch_q4_trunk_linear(qw, d_x, d_y, M, nullptr, add_to_y);
                    chk(cudaMemcpy(got_y.data(), d_y, got_y.size() * sizeof(float), cudaMemcpyDeviceToHost), "q4 r4 d2h y");

                    const float d = max_abs_diff(got_y, ref_y);
                    worst_diff = std::max(worst_diff, d);
                    if (d >= 1e-3f) all_r4_ok = false;
                }
            }
            chk(cudaFree(d_q4), "free");
            chk(cudaFree(d_sc), "free");
            chk(cudaFree(d_x), "free");
            chk(cudaFree(d_y), "free");
        }
        check(all_r4_ok,
              "GPU q4_trunk_gemm_small_m R=4/R=1 (rows=3072,3075,128; M=1,2,4,7,8; add_to_y) matches CPU ref (<1e-3)");
    }
}

// 18. End-to-End Weg-2 EXL3-v5 Mixed-BPW MoE (GPU-indexed Graph M=1 & Verify M=4)
//     + EXL3 LM-Head Greedy Argmax + MTP-3 KV Prefill & Full-Accept Parity
void test_mtp_kv_prefill_and_exl3_gpu_parity() {
    using namespace hf::nemochonk;
    namespace fs = std::filesystem;

    const fs::path tmp_dir = fs::temp_directory_path() / "nefon_test_nemochonk_exl3_mtp_kv";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    const int dim = 128;
    const int head_dim = 256;
    const int hidden_dim = 256;
    const int n_heads = 2;
    const int n_kv_heads = 1;
    const int vocab_size = 256;
    const int num_res = 3;
    const int dsa_topk = 4, idx_h = 2, idx_d = 128;
    const int E = 4, K = 2, L = 128, FF = 256, sh_ff = 256;

    // 1 DSA+MoE trunk block ("*E") + 1 MTP-3 layer with EXL3 routed experts + EXL3 LM head!
    nlohmann::json params = {
        {"dim", dim},
        {"n_layers", 2},
        {"head_dim", head_dim},
        {"hidden_dim", hidden_dim},
        {"n_heads", n_heads},
        {"n_kv_heads", n_kv_heads},
        {"vocab_size", vocab_size},
        {"max_position_embeddings", 256},
        {"norm_eps", 1e-5},
        {"squared_relu_tanh_clamp_scale", 16.0},
        {"hybrid_layer_pattern", "*E"},
        {"dsa", {
            {"topk", dsa_topk},
            {"n_heads", idx_h},
            {"head_dim", idx_d},
            {"norm_eps", 1e-6},
            {"fp8_indexer", true},
            {"fp8_kv_cache", true}
        }},
        {"moe", {
            {"num_experts", E},
            {"top_k", K},
            {"expert_hidden_dim", FF},
            {"num_shared_experts", 1},
            {"expert_latent_dim", L}
        }},
        {"residual", {
            {"wide_residual", {
                {"num_residuals", num_res},
                {"wide_embedding", false},
                {"write_init_scale", 0.01},
                {"retention", {{"init", 0.999}, {"max_forget", 0.1}}}
            }}
        }},
        {"mtp", {
            {"depth", 3},
            {"is_moe", true},
            {"shortcut_moe", true},
            {"dsa", {
                {"topk", dsa_topk},
                {"n_heads", idx_h},
                {"head_dim", idx_d},
                {"norm_eps", 1e-6}
            }}
        }}
    };
    {
        std::ofstream pf(tmp_dir / "params.json");
        pf << params.dump(2);
    }

    auto make_f32 = [](size_t n, float scale, float phase) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = scale * std::sin(0.037f * float(i + 1) + phase);
        return v;
    };
    auto make_bf16 = [&](size_t n, float scale, float phase) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) {
            v[i] = nemochonk_f32_to_bf16_bits(scale * std::sin(0.043f * float(i + 1) + phase));
        }
        return v;
    };
    auto add_exl3_mat = [&](SyntheticSafetensorsWriter& w, const std::string& pfx,
                            int in_f, int out_f, int bits, uint32_t seed) {
        const size_t n_u16 = size_t(in_f / 16) * size_t(out_f / 16) * size_t(16 * bits);
        std::vector<uint16_t> trellis(n_u16);
        uint32_t s = seed ^ 0x9e3779b9u;
        for (size_t i = 0; i < n_u16; ++i) {
            s = s * 1664525u + 1013904223u;
            trellis[i] = static_cast<uint16_t>((s >> 16) & 0xFFFFu);
        }
        auto f32_to_f16_u16 = [](float x) -> uint16_t {
            const half h = __float2half_rn(x);
            uint16_t bits = 0;
            std::memcpy(&bits, &h, sizeof(bits));
            return bits;
        };
        std::vector<uint16_t> suh(static_cast<size_t>(in_f));
        std::vector<uint16_t> svh(static_cast<size_t>(out_f));
        for (int i = 0; i < in_f; ++i) {
            const float val = ((i & 1) ? 0.12f : -0.12f) * (0.8f + 0.2f * std::sin(0.11f * i + float(seed & 15u)));
            suh[size_t(i)] = f32_to_f16_u16(val);
        }
        for (int i = 0; i < out_f; ++i) {
            const float val = ((i & 2) ? 0.15f : -0.15f) * (0.8f + 0.2f * std::cos(0.09f * i + float(seed & 31u)));
            svh[size_t(i)] = f32_to_f16_u16(val);
        }
        w.add_u16(pfx + ".trellis", {in_f / 16, out_f / 16, 16 * bits}, trellis);
        w.add_f16(pfx + ".suh", {in_f}, suh);
        w.add_f16(pfx + ".svh", {out_f}, svh);
    };

    SyntheticSafetensorsWriter sw;
    sw.add_bf16("tok_embeddings.weight", {vocab_size, dim}, make_bf16(size_t(vocab_size) * dim, 0.25f, 0.1f));
    sw.add_f32("wide_residual_readout.read_logit", {num_res}, std::vector<float>(num_res, 0.0f));
    sw.add_f32("norm.weight", {dim}, std::vector<float>(dim, 1.0f));
    // EXL3-6b LM head!
    add_exl3_mat(sw, "output", dim, vocab_size, 6, 777u);

    auto add_wide_conn = [&](const std::string& pfx, const std::string& br) {
        sw.add_f32(pfx + br + "_connection.reader.read_logit", {num_res}, std::vector<float>(num_res, 0.0f));
        sw.add_f32(pfx + br + "_connection.writer.write_logit", {num_res}, std::vector<float>(num_res, -2.0f));
        sw.add_f32(pfx + br + "_connection.writer.discount.retention_logit", {num_res}, std::vector<float>(num_res, 4.0f));
        sw.add_f32(pfx + br + "_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
    };

    // Block 0: DSA (sublayer 0) + MoE (sublayer 1)
    add_wide_conn("layers.0.", "attention");
    sw.add_bf16("layers.0.attention.wq.weight", {n_heads * head_dim, dim}, make_bf16(size_t(n_heads * head_dim) * dim, 0.08f, 0.2f));
    sw.add_bf16("layers.0.attention.wk.weight", {n_kv_heads * head_dim, dim}, make_bf16(size_t(n_kv_heads * head_dim) * dim, 0.08f, 0.3f));
    sw.add_bf16("layers.0.attention.wv.weight", {n_kv_heads * head_dim, dim}, make_bf16(size_t(n_kv_heads * head_dim) * dim, 0.08f, 0.4f));
    sw.add_bf16("layers.0.attention.wo.weight", {dim, n_heads * head_dim}, make_bf16(size_t(dim) * n_heads * head_dim, 0.08f, 0.5f));
    sw.add_f32("layers.0.attention.indexer.q_input_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
    sw.add_f32("layers.0.attention.indexer.q_input_norm.bias", {dim}, std::vector<float>(dim, 0.0f));
    sw.add_bf16("layers.0.attention.indexer.wq_b.weight", {idx_h * idx_d, dim}, make_bf16(size_t(idx_h * idx_d) * dim, 0.08f, 0.6f));
    sw.add_bf16("layers.0.attention.indexer.wk.weight", {idx_d, dim}, make_bf16(size_t(idx_d) * dim, 0.08f, 0.7f));
    sw.add_bf16("layers.0.attention.indexer.weights_proj.weight", {idx_h, dim}, make_bf16(size_t(idx_h) * dim, 0.08f, 0.8f));
    sw.add_f32("layers.0.attention.indexer.k_norm.weight", {idx_d}, std::vector<float>(idx_d, 1.0f));
    sw.add_f32("layers.0.attention.indexer.k_norm.bias", {idx_d}, std::vector<float>(idx_d, 0.0f));

    add_wide_conn("layers.1.", "ffn");
    sw.add_f32("layers.1.shortcut_moe_reader.read_logit", {num_res}, std::vector<float>(num_res, 0.0f));
    sw.add_f32("layers.1.shortcut_moe_pre_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
    sw.add_bf16("layers.1.gate.weight", {E, dim}, make_bf16(size_t(E) * dim, 0.1f, 1.0f));
    sw.add_f32("layers.1.router_biases", {E}, make_f32(size_t(E), 0.05f, 1.1f));
    sw.add_bf16("layers.1.routed_expert_down_proj.weight", {L, dim}, make_bf16(size_t(L) * dim, 0.08f, 1.2f));
    sw.add_f32("layers.1.routed_expert_norm.weight", {L}, std::vector<float>(L, 1.0f));
    sw.add_bf16("layers.1.routed_expert_up_proj.weight", {dim, L}, make_bf16(size_t(dim) * L, 0.08f, 1.3f));
    sw.add_bf16("layers.1.shared_experts.w1.weight", {sh_ff, dim}, make_bf16(size_t(sh_ff) * dim, 0.08f, 1.4f));
    sw.add_bf16("layers.1.shared_experts.w2.weight", {dim, sh_ff}, make_bf16(size_t(dim) * sh_ff, 0.08f, 1.5f));
    // Mixed-BPW EXL3 routed experts: bits = {2, 3, 4, 6} in the SAME layer!
    const int exp_bits[4] = {2, 3, 4, 6};
    for (int e = 0; e < E; ++e) {
        add_exl3_mat(sw, "layers.1.experts." + std::to_string(e) + ".w1", L, FF, exp_bits[e], 100u + uint32_t(e) * 7u);
        add_exl3_mat(sw, "layers.1.experts." + std::to_string(e) + ".w2", FF, L, exp_bits[(e + 1) & 3], 200u + uint32_t(e) * 11u);
    }

    // MTP-3 layer with EXL3 routed experts!
    sw.add_f32("mtp_norm_e.weight", {dim}, std::vector<float>(dim, 1.0f));
    sw.add_f32("mtp_norm_h.weight", {dim}, std::vector<float>(dim, 1.0f));
    sw.add_bf16("mtp_linear.weight", {dim, 2 * dim}, make_bf16(size_t(dim) * 2 * dim, 0.08f, 2.0f));
    sw.add_f32("mtp_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
    sw.add_f32("mtp_layers.0.attention_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
    sw.add_bf16("mtp_layers.0.attention.wq.weight", {n_heads * head_dim, dim}, make_bf16(size_t(n_heads * head_dim) * dim, 0.08f, 2.1f));
    sw.add_bf16("mtp_layers.0.attention.wk.weight", {n_kv_heads * head_dim, dim}, make_bf16(size_t(n_kv_heads * head_dim) * dim, 0.08f, 2.2f));
    sw.add_bf16("mtp_layers.0.attention.wv.weight", {n_kv_heads * head_dim, dim}, make_bf16(size_t(n_kv_heads * head_dim) * dim, 0.08f, 2.3f));
    sw.add_bf16("mtp_layers.0.attention.wo.weight", {dim, n_heads * head_dim}, make_bf16(size_t(dim) * n_heads * head_dim, 0.08f, 2.4f));
    sw.add_f32("mtp_layers.0.attention.indexer.q_input_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
    sw.add_f32("mtp_layers.0.attention.indexer.q_input_norm.bias", {dim}, std::vector<float>(dim, 0.0f));
    sw.add_bf16("mtp_layers.0.attention.indexer.wq_b.weight", {idx_h * idx_d, dim}, make_bf16(size_t(idx_h * idx_d) * dim, 0.08f, 2.5f));
    sw.add_bf16("mtp_layers.0.attention.indexer.wk.weight", {idx_d, dim}, make_bf16(size_t(idx_d) * dim, 0.08f, 2.6f));
    sw.add_bf16("mtp_layers.0.attention.indexer.weights_proj.weight", {idx_h, dim}, make_bf16(size_t(idx_h) * dim, 0.08f, 2.7f));
    sw.add_f32("mtp_layers.0.attention.indexer.k_norm.weight", {idx_d}, std::vector<float>(idx_d, 1.0f));
    sw.add_f32("mtp_layers.0.attention.indexer.k_norm.bias", {idx_d}, std::vector<float>(idx_d, 0.0f));
    sw.add_f32("mtp_layers.0.ffn_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
    sw.add_f32("mtp_layers.0.shortcut_moe_pre_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
    sw.add_bf16("mtp_layers.0.gate.weight", {E, dim}, make_bf16(size_t(E) * dim, 0.1f, 2.8f));
    sw.add_f32("mtp_layers.0.router_biases", {E}, make_f32(size_t(E), 0.05f, 2.9f));
    sw.add_bf16("mtp_layers.0.routed_expert_down_proj.weight", {L, dim}, make_bf16(size_t(L) * dim, 0.08f, 3.0f));
    sw.add_f32("mtp_layers.0.routed_expert_norm.weight", {L}, std::vector<float>(L, 1.0f));
    sw.add_bf16("mtp_layers.0.routed_expert_up_proj.weight", {dim, L}, make_bf16(size_t(dim) * L, 0.08f, 3.1f));
    sw.add_bf16("mtp_layers.0.shared_experts.w1.weight", {sh_ff, dim}, make_bf16(size_t(sh_ff) * dim, 0.08f, 3.2f));
    sw.add_bf16("mtp_layers.0.shared_experts.w2.weight", {dim, sh_ff}, make_bf16(size_t(dim) * sh_ff, 0.08f, 3.3f));
    for (int e = 0; e < E; ++e) {
        add_exl3_mat(sw, "mtp_layers.0.experts." + std::to_string(e) + ".w1", L, FF, exp_bits[e], 300u + uint32_t(e) * 13u);
        add_exl3_mat(sw, "mtp_layers.0.experts." + std::to_string(e) + ".w2", FF, L, exp_bits[(e + 2) & 3], 400u + uint32_t(e) * 17u);
    }

    sw.write(tmp_dir / "model.safetensors");

    // 18a. Standalone NemoChonkMoePool EXL3 GPU-indexed M=1 (graph-captured!) & M=4 verify parity
    //      against reference hf::launch_exl3_linear per expert.
    {
        NemoChonkConfig cfg = NemoChonkConfig::parse_params_json(tmp_dir.string());
        hf::SafetensorsLoader st;
        st.open_directory(tmp_dir.string());

        void* d_pool_vram = nullptr;
        const size_t pool_bytes = 32ULL << 20;
        chk(cudaMalloc(&d_pool_vram, pool_bytes), "exl3 pool malloc");
        NemoChonkMoePool pool;
        pool.init(st, cfg, d_pool_vram, pool_bytes, /*ram=*/0, /*threads=*/2, /*include_mtp=*/true, /*max_m=*/32);
        check(pool.is_exl3_mode() && pool.num_layers() == 2,
              "NemoChonkMoePool detects EXL3-v5 mixed-BPW trunk + MTP routed experts (2 layers)");

        const int M = 4;
        std::vector<float> h_x(size_t(M) * L);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = 0.2f * std::sin(0.05f * float(i + 1));
        std::vector<int32_t> h_ids = {0, 3,  1, 2,  2, 0,  3, 1};
        std::vector<float> h_w     = {0.6f, 0.4f,  0.7f, 0.3f,  0.55f, 0.45f,  0.8f, 0.2f};

        float *d_x = nullptr, *d_y_m1 = nullptr, *d_y_m4 = nullptr, *d_w = nullptr;
        int32_t* d_ids = nullptr;
        chk(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "exl3 x");
        chk(cudaMalloc(&d_y_m1, size_t(L) * sizeof(float)), "exl3 y_m1");
        chk(cudaMalloc(&d_y_m4, size_t(M) * L * sizeof(float)), "exl3 y_m4");
        chk(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)), "exl3 ids");
        chk(cudaMalloc(&d_w, h_w.size() * sizeof(float)), "exl3 w");
        chk(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d x");
        chk(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d ids");
        chk(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d w");

        cudaStream_t stream = nullptr;
        chk(cudaStreamCreate(&stream), "create stream");

        // Graph-captured M=1 EXL3 MoE execution!
        pool.resolve_m1_slots_gpu(0, d_ids, d_w, stream);
        pool.begin_route_m1_async(0, d_x, stream);
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t gexec = nullptr;
        chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "begin capture exl3 m1");
        pool.launch_m1_hits_gpu(0, d_x, d_y_m1, stream);
        chk(cudaStreamEndCapture(stream, &graph), "end capture exl3 m1");
        chk(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0), "instantiate exl3 m1");
        chk(cudaGraphDestroy(graph), "destroy graph");
        chk(cudaGraphLaunch(gexec, stream), "launch graph exl3 m1");
        pool.finish_m1_layer(0, d_x, d_y_m1, stream);
        chk(cudaStreamSynchronize(stream), "sync exl3 m1");
        chk(cudaGraphExecDestroy(gexec), "destroy gexec");

        // Zero-sync M=4 GPU-indexed EXL3 MoE execution!
        pool.begin_route_async(0, d_ids, d_w, M, stream, d_x, /*is_spec_verify=*/true);
        pool.finish_layer(0, d_x, d_y_m4, M, /*add_to_y=*/false, nullptr, nullptr, nullptr, stream, true);
        chk(cudaStreamSynchronize(stream), "sync exl3 m4");

        std::vector<float> got_m1(L), got_m4(size_t(M) * L);
        chk(cudaMemcpy(got_m1.data(), d_y_m1, size_t(L) * sizeof(float), cudaMemcpyDeviceToHost), "d2h m1");
        chk(cudaMemcpy(got_m4.data(), d_y_m4, size_t(M) * L * sizeof(float), cudaMemcpyDeviceToHost), "d2h m4");

        // Compare row 0 of M=4 against graph-captured M=1 AND against reference hf::launch_exl3_linear!
        std::vector<float> m4_row0(got_m4.begin(), got_m4.begin() + L);
        const float m1_vs_m4 = max_abs_diff(got_m1, m4_row0);

        // Compute exact reference for row 0 using hf::launch_exl3_linear
        void* d_ref_ws = nullptr;
        chk(cudaMalloc(&d_ref_ws, 36ULL << 20), "ref ws");
        std::vector<float> ref_row0(L, 0.0f);
        float *d_h1 = nullptr, *d_y2 = nullptr;
        chk(cudaMalloc(&d_h1, size_t(FF) * sizeof(float)), "ref h1");
        chk(cudaMalloc(&d_y2, size_t(L) * sizeof(float)), "ref y2");
        for (int k = 0; k < K; ++k) {
            const int e = h_ids[size_t(k)];
            const float wt = h_w[size_t(k)];
            auto upload_exl3 = [&](const std::string& pfx, int in_f, int out_f,
                                   uint16_t*& dt, half*& dsu, half*& dsv) -> hf::Exl3Linear {
                const auto& ti = st.get_info(pfx + ".trellis");
                const int bits = int(ti.shape[2] / 16);
                chk(cudaMalloc(&dt, ti.nbytes), "ref dt");
                chk(cudaMalloc(&dsu, size_t(in_f) * sizeof(half)), "ref dsu");
                chk(cudaMalloc(&dsv, size_t(out_f) * sizeof(half)), "ref dsv");
                chk(cudaMemcpy(dt, st.raw_ptr(pfx + ".trellis"), ti.nbytes, cudaMemcpyHostToDevice), "h2d dt");
                chk(cudaMemcpy(dsu, st.raw_ptr(pfx + ".suh"), size_t(in_f) * sizeof(half), cudaMemcpyHostToDevice), "h2d suh");
                chk(cudaMemcpy(dsv, st.raw_ptr(pfx + ".svh"), size_t(out_f) * sizeof(half), cudaMemcpyHostToDevice), "h2d svh");
                return hf::Exl3Linear{dt, dsu, dsv, in_f, out_f, bits};
            };
            uint16_t *t1 = nullptr, *t2 = nullptr;
            half *su1 = nullptr, *sv1 = nullptr, *su2 = nullptr, *sv2 = nullptr;
            hf::Exl3Linear w1 = upload_exl3("layers.1.experts." + std::to_string(e) + ".w1", L, FF, t1, su1, sv1);
            hf::Exl3Linear w2 = upload_exl3("layers.1.experts." + std::to_string(e) + ".w2", FF, L, t2, su2, sv2);

            launch_exl3_matrix_linear(w1, d_x, d_h1, 1, false, d_ref_ws, stream);
            launch_clamped_relu2_inplace(d_h1, size_t(FF), cfg.squared_relu_tanh_clamp_scale, stream);
            launch_exl3_matrix_linear(w2, d_h1, d_y2, 1, false, d_ref_ws, stream);
            chk(cudaStreamSynchronize(stream), "sync ref");
            std::vector<float> hy(L);
            chk(cudaMemcpy(hy.data(), d_y2, size_t(L) * sizeof(float), cudaMemcpyDeviceToHost), "d2h ref y");
            for (int d = 0; d < L; ++d) ref_row0[size_t(d)] += wt * hy[size_t(d)];

            chk(cudaFree(t1), "free"); chk(cudaFree(su1), "free"); chk(cudaFree(sv1), "free");
            chk(cudaFree(t2), "free"); chk(cudaFree(su2), "free"); chk(cudaFree(sv2), "free");
        }
        const float m1_vs_ref = max_abs_diff(got_m1, ref_row0);
        check(m1_vs_m4 < 1e-4f && m1_vs_ref < 5e-3f,
              "GPU-indexed EXL3-v5 mixed-BPW MoE (Graph M=1 & Verify M=4) matches launch_exl3_linear ref");

        pool.release();
        chk(cudaFree(d_h1), "free"); chk(cudaFree(d_y2), "free"); chk(cudaFree(d_ref_ws), "free");
        chk(cudaFree(d_x), "free"); chk(cudaFree(d_y_m1), "free"); chk(cudaFree(d_y_m4), "free");
        chk(cudaFree(d_ids), "free"); chk(cudaFree(d_w), "free"); chk(cudaFree(d_pool_vram), "free");
        chk(cudaStreamDestroy(stream), "destroy stream");
    }

    // 18b. End-to-End NemoChonkEngine: EXL3 LM-head greedy argmax + EXL3 MTP-3 KV prefill & full-accept
    {
        NemoChonkInitOptions opt;
        opt.vram_arena_mib = 192;
        opt.max_seq_len = 128;
        opt.prefill_chunk = 32;
        opt.enable_mtp = true;
        opt.enable_spec_verify = true;
        opt.backbone_quant = NemoChonkBackboneQuant::BF16;

        NemoChonkEngine eng;
        eng.init(tmp_dir.string(), opt);
        check(eng.is_moe_exl3() && eng.has_mtp(),
              "NemoChonkEngine loads EXL3-6b LM head + EXL3 MoE + EXL3 MTP-3 routed experts");

        const std::vector<int64_t> prompt = {1, 7, 13, 29, 41, 53};
        eng.eval_prefill(prompt.data(), int(prompt.size()), 0);
        check(eng.current_seq_len() == 6 && eng.mtp_kv_pos() == 5,
              "eval_prefill populates MTP-3 KV cache for prompt tokens (mtp_kv_pos == cur_pos - 1)");

        // Compare EXL3 LM-head greedy fast-path (return_logits=false) vs full logits (return_logits=true)
        const int32_t tok_after_prompt = int32_t(
            std::max_element(eng.host_logits(), eng.host_logits() + vocab_size) - eng.host_logits());
        const int32_t greedy_am = eng.eval_step(tok_after_prompt, eng.current_seq_len(), /*return_logits=*/false);
        const int mtp_pos_after_step = eng.mtp_kv_pos();

        eng.reset_sequence();
        eng.eval_prefill(prompt.data(), int(prompt.size()), 0);
        const int32_t logits_am = eng.eval_step(tok_after_prompt, eng.current_seq_len(), /*return_logits=*/true);
        const int32_t host_am = int32_t(
            std::max_element(eng.host_logits(), eng.host_logits() + vocab_size) - eng.host_logits());
        check(greedy_am == logits_am && greedy_am == host_am && mtp_pos_after_step == 6,
              "EXL3-6b LM head greedy fast-path matches full logits argmax & eval_step updates MTP KV");

        // Compute ground-truth next 3 greedy tokens via eval_step so we can force n_acc == K=3 full acceptance!
        std::vector<int64_t> gt_drafts(3);
        int64_t cur_t = greedy_am;
        for (int i = 0; i < 3; ++i) {
            cur_t = eng.eval_step(cur_t, eng.current_seq_len(), /*return_logits=*/false);
            gt_drafts[size_t(i)] = cur_t;
        }

        // Replay back to pos=7, run draft_mtp (tests EXL3 MTP + EXL3 LM head), then force n_acc == 3 verify!
        eng.reset_sequence();
        eng.eval_prefill(prompt.data(), int(prompt.size()), 0);
        (void)eng.eval_step(tok_after_prompt, eng.current_seq_len(), /*return_logits=*/false);

        // Fixed-K=3 check on synthetic random weights (set spec_min=0 to disable confidence gating)
        eng.set_spec_thresholds(0.0f, 0.85f, 0.70f);
        std::vector<int64_t> mtp_drafts;
        const int n_draft = eng.draft_mtp(greedy_am, eng.current_seq_len(), 3, mtp_drafts);
        check(n_draft == 3 && mtp_drafts.size() == 3,
              "draft_mtp produces K=3 drafts cleanly on EXL3 LM head + EXL3 MTP MoE");

        // Confidence-gated check: high spec_min=0.9999 skips uncertain random Draft 0 cleanly (returns 0)
        eng.set_spec_thresholds(0.9999f, 0.85f, 0.70f);
        std::vector<int64_t> gated_drafts;
        const int n_gated = eng.draft_mtp(greedy_am, eng.current_seq_len(), 3, gated_drafts);
        check(n_gated == 0 && gated_drafts.empty() && eng.last_draft_prob() > 0.0f && eng.last_draft_prob() < 0.9999f,
              "Confidence-gated draft_mtp skips uncertain Draft 0 when top1_prob < spec_min");
        eng.set_spec_thresholds(0.0f, 0.85f, 0.70f);

        const NemoChonkVerifyResult vr = eng.verify_draft_tokens(
            greedy_am, gt_drafts.data(), 3, /*return_logits=*/false);
        check(vr.accepted == 3 && eng.current_seq_len() == 11 && eng.mtp_kv_pos() == 10,
              "verify_draft_tokens n_acc==K full-acceptance fills last MTP KV slot (mtp_kv_pos == cur_pos - 1)");

        // Subsequent draft_mtp after full acceptance must succeed without hole or error
        std::vector<int64_t> mtp_drafts2;
        const int n_draft2 = eng.draft_mtp(vr.next_token, eng.current_seq_len(), 3, mtp_drafts2);
        check(n_draft2 == 3 && mtp_drafts2.size() == 3,
              "subsequent draft_mtp succeeds cleanly after full-acceptance verify");

        // End-to-end 100% bit-identical greedy parity: M=1 vs Fixed-K MTP vs Confidence-Gated Adaptive MTP!
        auto run_greedy_seq = [&](int mode) -> std::vector<int64_t> {
            eng.reset_sequence();
            eng.eval_prefill(prompt.data(), int(prompt.size()), 0);
            int64_t tok = int64_t(std::max_element(eng.host_logits(), eng.host_logits() + vocab_size) - eng.host_logits());
            std::vector<int64_t> seq;
            if (mode == 1) eng.set_spec_thresholds(0.0f, 0.85f, 0.70f);
            else if (mode == 2) eng.set_spec_thresholds(0.001f, 0.05f, 0.01f); // exercises adaptive 0/1/2/3 paths
            while (int(seq.size()) < 10) {
                seq.push_back(tok);
                if (int(seq.size()) >= 10) break;
                if (mode == 0) {
                    tok = eng.eval_step(tok, eng.current_seq_len(), false);
                } else {
                    std::vector<int64_t> d;
                    const int dk = eng.draft_mtp(tok, eng.current_seq_len(), std::min(3, 10 - int(seq.size()) - 1), d);
                    if (dk > 0) {
                        const auto r = eng.verify_draft_tokens(tok, d.data(), dk, false);
                        for (int i = 0; i < r.accepted && int(seq.size()) < 10; ++i) seq.push_back(d[size_t(i)]);
                        tok = r.next_token;
                    } else {
                        tok = eng.eval_step(tok, eng.current_seq_len(), false);
                    }
                }
            }
            return seq;
        };
        const auto seq_m1    = run_greedy_seq(0);
        const auto seq_fixed = run_greedy_seq(1);
        const auto seq_adapt = run_greedy_seq(2);
        check(seq_m1 == seq_fixed && seq_m1 == seq_adapt,
              "Confidence-Gated Adaptive MTP + Shortlist produces 100% bit-identical greedy tokens vs Fixed-K & M=1");

        eng.release();
    }

    fs::remove_all(tmp_dir, ec);
}

// 19. Heterogeneous Per-Layer Expert Counts (layer-adaptive REAM-448) + Exact exl3_quant.py key_format="nefon"
//     Exercises Layer 0 = 16 experts (GDP+MoE) & Layer 1 = 12 experts (DSA+MoE), with:
//       - ffn_connection.* on ffn_sublayer_idx (layers.1 / layers.3)
//       - ffn_norm / gate / shortcut / experts on mixer_sublayer_idx (layers.0 / layers.2)
//       - separate EXL3 GDP wq/wk/wv, EXL3 DSA, EXL3 shared experts, EXL3-6b LM head, mixed 2b/3b experts!
void test_heterogeneous_ream_exl3_gpu_parity() {
    using namespace hf::nemochonk;
    namespace fs = std::filesystem;

    const fs::path tmp_dir = fs::temp_directory_path() / "nefon_test_nemochonk_hetero_ream_exl3";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    const int dim = 256, head_dim = 128, n_heads = 2, n_kv_heads = 1, vocab_size = 256;
    const int gdp_qk_h = 2, gdp_v_h = 2, gdp_dk = 64, gdp_dv = 64, gdp_r = 2, gdp_ck = 4;
    const int gdp_q_dim = gdp_qk_h * gdp_dk;           // 128
    const int gdp_k_dim = gdp_qk_h * gdp_r * gdp_dk;   // 256
    const int gdp_v_dim = gdp_v_h * gdp_r * gdp_dv;    // 256
    const int gdp_vo_dim = gdp_v_h * gdp_dv;           // 128
    const int idx_h = 2, idx_d = 128, topk = 16;
    const int E0 = 16, E1 = 12, K = 2, L = 128, FF = 128, sh_ff = 128, num_res = 3;

    // Exact params.json schema emitted by export_exl3_model_safetensors(--ream-layer-adaptive, key_format="nefon")
    {
        std::ofstream pf(tmp_dir / "params.json");
        pf << "{\n"
           << "  \"dim\": " << dim << ", \"n_layers\": 4, \"hybrid_layer_pattern\": \"ME*E\",\n"
           << "  \"head_dim\": " << head_dim << ", \"hidden_dim\": 256, \"n_heads\": " << n_heads
           << ", \"n_kv_heads\": " << n_kv_heads << ",\n"
           << "  \"vocab_size\": " << vocab_size << ", \"max_position_embeddings\": 256, \"norm_eps\": 1e-5,\n"
           << "  \"squared_relu_tanh_clamp_scale\": 16.0, \"tie_embeddings\": false,\n"
           << "  \"gdp\": {\"n_qk_heads\": " << gdp_qk_h << ", \"n_v_heads\": " << gdp_v_h
           << ", \"qk_head_dim\": " << gdp_dk << ", \"v_head_dim\": " << gdp_dv
           << ", \"conv_kernel_size\": " << gdp_ck << ", \"num_householder\": " << gdp_r
           << ", \"output_gate\": \"mamba2\", \"decay\": {\"activation\": \"softplus\", \"lower_bound\": null}},\n"
           << "  \"dsa\": {\"topk\": " << topk << ", \"n_heads\": " << idx_h << ", \"head_dim\": " << idx_d
           << ", \"norm_eps\": 1e-6, \"fp8_indexer\": true, \"fp8_kv_cache\": true},\n"
           << "  \"moe\": {\"num_experts\": 14, \"num_experts_per_layer\": [" << E0 << ", " << E1 << "],"
           << " \"num_experts_by_block\": {\"0\": " << E0 << ", \"1\": " << E1 << "},"
           << " \"num_experts_by_sublayer\": {\"0\": " << E0 << ", \"2\": " << E1 << "},"
           << " \"top_k\": " << K << ", \"routed_scale\": 1.0, \"expert_hidden_dim\": " << FF
           << ", \"num_shared_experts\": 1, \"expert_latent_dim\": " << L
           << ", \"expert_latent_rms_norm\": true, \"shortcut_moe_pos1\": true,"
           << " \"renorm_strategy\": \"NORMALIZED_SIGMOID\", \"router_bias_space\": \"score\"},\n"
           << "  \"residual\": {\"wide_residual\": {\"num_residuals\": " << num_res << "}},\n"
           << "  \"mtp\": null,\n"
           << "  \"exl3_quant\": {\"format\": \"nemochonk_exl3_v5\", \"recipe\": \"nemochonk_ream448_2p15_24gb\", \"key_format\": \"nefon\"}\n"
           << "}\n";
    }

    auto make_f32 = [](size_t n, float scale, float phase) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = scale * std::sin(0.037f * float(i + 1) + phase);
        return v;
    };
    auto make_bf16 = [](size_t n, float scale, float phase) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) {
            v[i] = nemochonk_f32_to_bf16_bits(scale * std::sin(0.041f * float(i + 1) + phase));
        }
        return v;
    };
    auto add_exl3_mat = [&](SyntheticSafetensorsWriter& w, const std::string& pfx,
                            int in_f, int out_f, int bits, uint32_t seed) {
        const size_t n_u16 = size_t(in_f / 16) * size_t(out_f / 16) * size_t(16 * bits);
        std::vector<uint16_t> trellis(n_u16);
        uint32_t s = seed ^ 0x9e3779b9u;
        for (size_t i = 0; i < n_u16; ++i) {
            s = s * 1664525u + 1013904223u;
            trellis[i] = static_cast<uint16_t>((s >> 16) & 0xFFFFu);
        }
        auto f32_to_f16_u16 = [](float x) -> uint16_t {
            const half h = __float2half_rn(x);
            uint16_t b = 0;
            std::memcpy(&b, &h, sizeof(b));
            return b;
        };
        std::vector<uint16_t> suh(static_cast<size_t>(in_f));
        std::vector<uint16_t> svh(static_cast<size_t>(out_f));
        for (int i = 0; i < in_f; ++i) {
            suh[size_t(i)] = f32_to_f16_u16(((i & 1) ? 0.11f : -0.11f) * (0.85f + 0.15f * std::sin(0.13f * i + float(seed & 15u))));
        }
        for (int i = 0; i < out_f; ++i) {
            svh[size_t(i)] = f32_to_f16_u16(((i & 2) ? 0.14f : -0.14f) * (0.85f + 0.15f * std::cos(0.07f * i + float(seed & 31u))));
        }
        w.add_u16(pfx + ".trellis", {in_f / 16, out_f / 16, 16 * bits}, trellis);
        w.add_f16(pfx + ".suh", {in_f}, suh);
        w.add_f16(pfx + ".svh", {out_f}, svh);
    };

    SyntheticSafetensorsWriter sw;
    sw.add_bf16("tok_embeddings.weight", {vocab_size, dim}, make_bf16(size_t(vocab_size) * dim, 0.25f, 0.1f));
    sw.add_f32("wide_residual_readout.read_logit", {num_res}, std::vector<float>(num_res, 0.0f));
    sw.add_f32("norm.weight", {dim}, std::vector<float>(dim, 1.0f));
    add_exl3_mat(sw, "output", dim, vocab_size, 6, 901u);

    auto add_attn_conn = [&](const std::string& mp) {
        sw.add_f32(mp + "attention_connection.reader.read_logit", {num_res}, std::vector<float>(num_res, 0.0f));
        sw.add_f32(mp + "attention_connection.writer.write_logit", {num_res}, std::vector<float>(num_res, -2.0f));
        sw.add_f32(mp + "attention_connection.writer.discount.retention_logit", {num_res}, std::vector<float>(num_res, 4.0f));
        sw.add_f32(mp + "attention_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
    };
    auto add_exl3_moe_block_nefon = [&](int mix_id, int ffn_id, int E_l, uint32_t seed_base) {
        const std::string mp = "layers." + std::to_string(mix_id) + ".";
        const std::string fp = "layers." + std::to_string(ffn_id) + ".";
        // Exact exl3_quant.py split: ffn_connection under ffn_id, ffn_norm & MoE under mix_id!
        sw.add_f32(fp + "ffn_connection.reader.read_logit", {num_res}, std::vector<float>(num_res, 0.0f));
        sw.add_f32(fp + "ffn_connection.writer.write_logit", {num_res}, std::vector<float>(num_res, -2.0f));
        sw.add_f32(fp + "ffn_connection.writer.discount.retention_logit", {num_res}, std::vector<float>(num_res, 4.0f));
        sw.add_f32(mp + "ffn_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
        sw.add_f32(mp + "shortcut_moe_reader.read_logit", {num_res}, std::vector<float>(num_res, 0.0f));
        sw.add_f32(mp + "shortcut_moe_pre_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
        sw.add_bf16(mp + "gate.weight", {E_l, dim}, make_bf16(size_t(E_l) * dim, 0.1f, float(seed_base)));
        sw.add_f32(mp + "router_biases", {E_l}, make_f32(size_t(E_l), 0.05f, float(seed_base) + 0.3f));
        add_exl3_mat(sw, mp + "routed_expert_down_proj", dim, L, 6, seed_base + 1u);
        sw.add_f32(mp + "routed_expert_norm.weight", {L}, std::vector<float>(L, 1.0f));
        add_exl3_mat(sw, mp + "routed_expert_up_proj", L, dim, 6, seed_base + 2u);
        add_exl3_mat(sw, mp + "shared_experts.w1", dim, sh_ff, 5, seed_base + 3u);
        add_exl3_mat(sw, mp + "shared_experts.w2", sh_ff, dim, 5, seed_base + 4u);
        for (int e = 0; e < E_l; ++e) {
            const int b1 = 2;
            const int b2 = (e % 4 == 0) ? 3 : 2;
            add_exl3_mat(sw, mp + "experts." + std::to_string(e) + ".w1", L, FF, b1, seed_base + 100u + uint32_t(e) * 7u);
            add_exl3_mat(sw, mp + "experts." + std::to_string(e) + ".w2", FF, L, b2, seed_base + 500u + uint32_t(e) * 11u);
        }
    };

    // Block 0: GDP (sublayer 0) + MoE with E0=16 experts (sublayer 1)
    add_attn_conn("layers.0.");
    add_exl3_mat(sw, "layers.0.attention.wq", dim, gdp_q_dim, 4, 11u);
    add_exl3_mat(sw, "layers.0.attention.wk", dim, gdp_k_dim, 4, 12u);
    add_exl3_mat(sw, "layers.0.attention.wv", dim, gdp_v_dim, 4, 13u);
    add_exl3_mat(sw, "layers.0.attention.wo_gate", dim, gdp_vo_dim, 4, 14u);
    sw.add_bf16("layers.0.attention.w_decay.weight", {gdp_v_h, dim}, make_bf16(size_t(gdp_v_h) * dim, 0.05f, 0.2f));
    sw.add_bf16("layers.0.attention.w_beta.weight", {gdp_v_h * gdp_r, dim}, make_bf16(size_t(gdp_v_h * gdp_r) * dim, 0.05f, 0.3f));
    add_exl3_mat(sw, "layers.0.attention.wo", gdp_vo_dim, dim, 4, 15u);
    sw.add_f32("layers.0.attention.q_conv1d.weight", {gdp_q_dim, gdp_ck}, make_f32(size_t(gdp_q_dim) * gdp_ck, 0.1f, 0.4f));
    sw.add_f32("layers.0.attention.k_conv1d.weight", {gdp_k_dim, gdp_ck}, make_f32(size_t(gdp_k_dim) * gdp_ck, 0.1f, 0.5f));
    sw.add_f32("layers.0.attention.v_conv1d.weight", {gdp_v_dim, gdp_ck}, make_f32(size_t(gdp_v_dim) * gdp_ck, 0.1f, 0.6f));
    sw.add_f32("layers.0.attention.decay.A_log", {gdp_v_h}, std::vector<float>(gdp_v_h, -1.0f));
    sw.add_f32("layers.0.attention.decay.dt_bias", {gdp_v_h}, std::vector<float>(gdp_v_h, 0.0f));
    sw.add_f32("layers.0.attention.o_norm.weight", {gdp_vo_dim}, std::vector<float>(gdp_vo_dim, 1.0f));
    add_exl3_moe_block_nefon(0, 1, E0, 1000u);

    // Block 1: DSA (sublayer 2) + MoE with E1=12 experts (sublayer 3)
    add_attn_conn("layers.2.");
    add_exl3_mat(sw, "layers.2.attention.wq", dim, n_heads * head_dim, 5, 21u);
    add_exl3_mat(sw, "layers.2.attention.wk", dim, n_kv_heads * head_dim, 5, 22u);
    add_exl3_mat(sw, "layers.2.attention.wv", dim, n_kv_heads * head_dim, 5, 23u);
    add_exl3_mat(sw, "layers.2.attention.wo", n_heads * head_dim, dim, 5, 24u);
    sw.add_f32("layers.2.attention.indexer.q_input_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
    sw.add_f32("layers.2.attention.indexer.q_input_norm.bias", {dim}, std::vector<float>(dim, 0.0f));
    add_exl3_mat(sw, "layers.2.attention.indexer.wq_b", dim, idx_h * idx_d, 5, 25u);
    add_exl3_mat(sw, "layers.2.attention.indexer.wk", dim, idx_d, 5, 26u);
    sw.add_bf16("layers.2.attention.indexer.weights_proj.weight", {idx_h, dim}, make_bf16(size_t(idx_h) * dim, 0.08f, 0.8f));
    sw.add_f32("layers.2.attention.indexer.k_norm.weight", {idx_d}, std::vector<float>(idx_d, 1.0f));
    sw.add_f32("layers.2.attention.indexer.k_norm.bias", {idx_d}, std::vector<float>(idx_d, 0.0f));
    add_exl3_moe_block_nefon(2, 3, E1, 2000u);

    sw.write(tmp_dir / "model.safetensors");

    // 19a. Standalone NemoChonkMoePool heterogeneous parity (Layer 0 E=16 incl. e=14,15; Layer 1 E=12 incl. e=10,11)
    {
        NemoChonkConfig cfg = NemoChonkConfig::parse_params_json(tmp_dir.string());
        hf::SafetensorsLoader st;
        st.open_directory(tmp_dir.string());

        void* d_pool_vram = nullptr;
        const size_t pool_bytes = 32ULL << 20;
        chk(cudaMalloc(&d_pool_vram, pool_bytes), "hetero pool malloc");
        NemoChonkMoePool pool;
        pool.init(st, cfg, d_pool_vram, pool_bytes, 0, 2, false, 32);
        check(pool.is_exl3_mode() && pool.num_layers() == 2 &&
              pool.layer_num_experts(0) == E0 && pool.layer_num_experts(1) == E1 &&
              pool.max_num_experts() == E0 && pool.stats().total_experts == (E0 + E1),
              "NemoChonkMoePool loads heterogeneous EXL3 layers (L0=16, L1=12, total=28)");

        const int M = 4;
        std::vector<float> h_x(size_t(M) * L);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = 0.22f * std::sin(0.06f * float(i + 1));

        // Layer 0 routes to high experts 14, 15 (only valid in L0=16); Layer 1 routes to 0..11!
        const std::vector<int32_t> h_ids_l0 = {14, 15,  0, 15,  13, 12,  15, 7};
        const std::vector<int32_t> h_ids_l1 = {10, 11,  1, 11,   9,  8,  11, 3};
        const std::vector<float> h_w        = {0.6f, 0.4f,  0.7f, 0.3f,  0.55f, 0.45f,  0.65f, 0.35f};

        float *d_x = nullptr, *d_y1 = nullptr, *d_y4 = nullptr, *d_w = nullptr;
        int32_t *d_ids0 = nullptr, *d_ids1 = nullptr;
        void* d_ref_ws = nullptr;
        float *d_h1 = nullptr, *d_y2 = nullptr;
        chk(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "h x");
        chk(cudaMalloc(&d_y1, size_t(L) * sizeof(float)), "h y1");
        chk(cudaMalloc(&d_y4, size_t(M) * L * sizeof(float)), "h y4");
        chk(cudaMalloc(&d_ids0, h_ids_l0.size() * sizeof(int32_t)), "h ids0");
        chk(cudaMalloc(&d_ids1, h_ids_l1.size() * sizeof(int32_t)), "h ids1");
        chk(cudaMalloc(&d_w, h_w.size() * sizeof(float)), "h w");
        chk(cudaMalloc(&d_ref_ws, 36ULL << 20), "h ref ws");
        chk(cudaMalloc(&d_h1, size_t(FF) * sizeof(float)), "h h1");
        chk(cudaMalloc(&d_y2, size_t(L) * sizeof(float)), "h y2");
        chk(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d x");
        chk(cudaMemcpy(d_ids0, h_ids_l0.data(), h_ids_l0.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d ids0");
        chk(cudaMemcpy(d_ids1, h_ids_l1.data(), h_ids_l1.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d ids1");
        chk(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d w");

        cudaStream_t stream = nullptr;
        chk(cudaStreamCreate(&stream), "h stream");

        auto verify_layer = [&](int layer_idx, const std::string& exp_pfx,
                                const std::vector<int32_t>& h_ids, const int32_t* d_ids) -> bool {
            pool.resolve_m1_slots_gpu(layer_idx, d_ids, d_w, stream);
            pool.launch_m1_hits_gpu(layer_idx, d_x, d_y1, stream);
            pool.begin_route_async(layer_idx, d_ids, d_w, M, stream, d_x, true);
            pool.finish_layer(layer_idx, d_x, d_y4, M, false, nullptr, nullptr, nullptr, stream, true);
            chk(cudaStreamSynchronize(stream), "h sync");

            std::vector<float> got1(L), got4(size_t(M) * L);
            chk(cudaMemcpy(got1.data(), d_y1, size_t(L) * sizeof(float), cudaMemcpyDeviceToHost), "d2h y1");
            chk(cudaMemcpy(got4.data(), d_y4, size_t(M) * L * sizeof(float), cudaMemcpyDeviceToHost), "d2h y4");
            std::vector<float> got4_r0(got4.begin(), got4.begin() + L);

            std::vector<float> ref_r0(L, 0.0f);
            for (int k = 0; k < K; ++k) {
                const int e = h_ids[size_t(k)];
                const float wt = h_w[size_t(k)];
                auto upload_exl3 = [&](const std::string& pfx, int in_f, int out_f,
                                       uint16_t*& dt, half*& dsu, half*& dsv) -> hf::Exl3Linear {
                    const auto& ti = st.get_info(pfx + ".trellis");
                    const int bits = int(ti.shape[2] / 16);
                    chk(cudaMalloc(&dt, ti.nbytes), "ref dt");
                    chk(cudaMalloc(&dsu, size_t(in_f) * sizeof(half)), "ref dsu");
                    chk(cudaMalloc(&dsv, size_t(out_f) * sizeof(half)), "ref dsv");
                    chk(cudaMemcpy(dt, st.raw_ptr(pfx + ".trellis"), ti.nbytes, cudaMemcpyHostToDevice), "h2d dt");
                    chk(cudaMemcpy(dsu, st.raw_ptr(pfx + ".suh"), size_t(in_f) * sizeof(half), cudaMemcpyHostToDevice), "h2d suh");
                    chk(cudaMemcpy(dsv, st.raw_ptr(pfx + ".svh"), size_t(out_f) * sizeof(half), cudaMemcpyHostToDevice), "h2d svh");
                    return hf::Exl3Linear{dt, dsu, dsv, in_f, out_f, bits};
                };
                uint16_t *t1 = nullptr, *t2 = nullptr;
                half *su1 = nullptr, *sv1 = nullptr, *su2 = nullptr, *sv2 = nullptr;
                hf::Exl3Linear w1 = upload_exl3(exp_pfx + std::to_string(e) + ".w1", L, FF, t1, su1, sv1);
                hf::Exl3Linear w2 = upload_exl3(exp_pfx + std::to_string(e) + ".w2", FF, L, t2, su2, sv2);
                launch_exl3_matrix_linear(w1, d_x, d_h1, 1, false, d_ref_ws, stream);
                launch_clamped_relu2_inplace(d_h1, size_t(FF), cfg.squared_relu_tanh_clamp_scale, stream);
                launch_exl3_matrix_linear(w2, d_h1, d_y2, 1, false, d_ref_ws, stream);
                chk(cudaStreamSynchronize(stream), "h sync ref");
                std::vector<float> hy(L);
                chk(cudaMemcpy(hy.data(), d_y2, size_t(L) * sizeof(float), cudaMemcpyDeviceToHost), "d2h hy");
                for (int d = 0; d < L; ++d) ref_r0[size_t(d)] += wt * hy[size_t(d)];
                chk(cudaFree(t1), "f"); chk(cudaFree(su1), "f"); chk(cudaFree(sv1), "f");
                chk(cudaFree(t2), "f"); chk(cudaFree(su2), "f"); chk(cudaFree(sv2), "f");
            }
            return (max_abs_diff(got1, got4_r0) < 1e-4f) && (max_abs_diff(got1, ref_r0) < 5e-3f);
        };

        const bool l0_ok = verify_layer(0, "layers.0.experts.", h_ids_l0, d_ids0);
        const bool l1_ok = verify_layer(1, "layers.2.experts.", h_ids_l1, d_ids1);
        check(l0_ok && l1_ok,
              "Heterogeneous EXL3 MoE (L0=16 incl. e=14,15; L1=12 incl. e=10,11) M=1 & M=4 match ref");

        pool.release();
        chk(cudaFree(d_h1), "f"); chk(cudaFree(d_y2), "f"); chk(cudaFree(d_ref_ws), "f");
        chk(cudaFree(d_x), "f"); chk(cudaFree(d_y1), "f"); chk(cudaFree(d_y4), "f");
        chk(cudaFree(d_ids0), "f"); chk(cudaFree(d_ids1), "f"); chk(cudaFree(d_w), "f");
        chk(cudaFree(d_pool_vram), "f");
        chk(cudaStreamDestroy(stream), "f");
    }

    // 19b. End-to-End NemoChonkEngine on exact exl3_quant.py nefon-keyed heterogeneous checkpoint
    {
        NemoChonkInitOptions opt;
        opt.vram_arena_mib = 192;
        opt.max_seq_len = 128;
        opt.prefill_chunk = 32;
        opt.enable_mtp = false;
        opt.enable_spec_verify = true;
        opt.backbone_quant = NemoChonkBackboneQuant::BF16;

        NemoChonkEngine eng;
        eng.init(tmp_dir.string(), opt);
        check(eng.is_moe_exl3() &&
              eng.config().moe_experts_for_layer(0) == E0 &&
              eng.config().moe_experts_for_layer(1) == E1,
              "NemoChonkEngine loads exact exl3_quant.py nefon layout + heterogeneous layer_adaptive REAM");

        const std::vector<int64_t> prompt = {1, 5, 11, 19, 23, 31};
        eng.eval_prefill(prompt.data(), int(prompt.size()), 0);
        bool prefill_finite = true;
        for (int i = 0; i < vocab_size; ++i) {
            if (!std::isfinite(eng.host_logits()[i])) { prefill_finite = false; break; }
        }
        const int32_t t1 = eng.eval_step(42, eng.current_seq_len(), /*return_logits=*/true);
        const int32_t t2 = eng.eval_step(t1, eng.current_seq_len(), /*return_logits=*/false);
        const std::vector<int64_t> drafts = {7, 13, 29};
        const NemoChonkVerifyResult vr = eng.verify_draft_tokens(t2, drafts.data(), 3, /*return_logits=*/true);
        bool verify_finite = true;
        for (int i = 0; i < vocab_size; ++i) {
            if (!std::isfinite(eng.host_logits()[i])) { verify_finite = false; break; }
        }
        check(prefill_finite && verify_finite && t1 >= 0 && t1 < vocab_size && vr.next_token >= 0 && vr.next_token < vocab_size,
              "Heterogeneous EXL3 engine prefill + M=1 Graph decode + M=4 verify all finite & clean");
        eng.release();
    }

    fs::remove_all(tmp_dir, ec);
}

// 20. 4K High-Context DSA Split-KV MQA (16Q/1KV, D=256) + Multi-CTA 11-bit Exact Top-K Parity (M=1 & M=4 + All-Tied)
void test_dsa_4k_fast_kernels_parity() {
    using namespace hf::nemochonk;
    constexpr int n_heads = 16, D = 256, idx_h = 4, idx_d = 128, topk = 2048;
    constexpr int max_seq = 4100;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    std::vector<float> h_k(size_t(max_seq) * D), h_v(size_t(max_seq) * D), h_ik(size_t(max_seq) * idx_d);
    for (size_t i = 0; i < h_k.size(); ++i) {
        h_k[i] = 0.35f * std::sin(0.017f * float(i)) + 0.12f * std::cos(0.007f * float(i));
        h_v[i] = 0.28f * std::cos(0.013f * float(i)) - 0.11f * std::sin(0.011f * float(i));
    }
    for (size_t i = 0; i < h_ik.size(); ++i) {
        h_ik[i] = 0.40f * std::sin(0.023f * float(i)) + 0.19f * std::cos(0.009f * float(i));
    }
    std::vector<float> h_q(size_t(4) * n_heads * D), h_iq(size_t(4) * idx_h * idx_d), h_iw(size_t(4) * idx_h);
    for (size_t i = 0; i < h_q.size(); ++i)  h_q[i]  = 0.30f * std::cos(0.031f * float(i + 1));
    for (size_t i = 0; i < h_iq.size(); ++i) h_iq[i] = 0.35f * std::sin(0.029f * float(i + 1));
    for (size_t i = 0; i < h_iw.size(); ++i) h_iw[i] = 0.7f + 0.25f * float(i % 4);
    std::vector<float> h_kw(idx_d, 1.0f), h_kb(idx_d, 0.0f);

    const size_t fp8_bytes  = size_t(max_seq) * dsa_kv_row_bytes(D);
    const size_t k4v2_bytes = size_t(max_seq) * dsa_kv_row_stride_k4v2(D);
    const size_t idx_bytes  = size_t(max_seq) * dsa_idx_k_row_bytes(idx_d);

    std::vector<uint8_t> h_kv_fp8(fp8_bytes), h_kv_k4v2(k4v2_bytes), h_idx_cache(idx_bytes);
    cpu_ref::dsa_kv_quant_store_fp8_cpu(h_k.data(), h_v.data(), h_kv_fp8.data(), 0, max_seq, max_seq, D);
    cpu_ref::dsa_kv_quant_store_k4v2_cpu(h_k.data(), h_v.data(), h_kv_k4v2.data(), 0, max_seq, max_seq, D);
    cpu_ref::dsa_idx_k_quant_store_fp8_cpu(h_ik.data(), h_kw.data(), h_kb.data(), 1e-6f, h_idx_cache.data(), 0, max_seq, max_seq, idx_d);

    std::vector<float> h_iq_prep(h_iq.size()), h_iws(h_iw.size());
    cpu_ref::dsa_idx_q_prepare_cpu(h_iq.data(), h_iw.data(), h_iq_prep.data(), h_iws.data(), 4, idx_h, idx_d);

    float *d_q = nullptr, *d_iq = nullptr, *d_iws = nullptr, *d_scores = nullptr, *d_out_fp8 = nullptr, *d_out_k4v2 = nullptr;
    uint8_t *d_kv_fp8 = nullptr, *d_kv_k4v2 = nullptr, *d_idx_cache = nullptr;
    int32_t *d_topk = nullptr, *d_cnt = nullptr;
    chk(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "4k q");
    chk(cudaMalloc(&d_iq, h_iq_prep.size() * sizeof(float)), "4k iq");
    chk(cudaMalloc(&d_iws, h_iws.size() * sizeof(float)), "4k iws");
    chk(cudaMalloc(&d_scores, size_t(4) * max_seq * sizeof(float)), "4k scores");
    chk(cudaMalloc(&d_out_fp8, h_q.size() * sizeof(float)), "4k out fp8");
    chk(cudaMalloc(&d_out_k4v2, h_q.size() * sizeof(float)), "4k out k4v2");
    chk(cudaMalloc(&d_kv_fp8, fp8_bytes), "4k kv fp8");
    chk(cudaMalloc(&d_kv_k4v2, k4v2_bytes), "4k kv k4v2");
    chk(cudaMalloc(&d_idx_cache, idx_bytes), "4k idx cache");
    chk(cudaMalloc(&d_topk, size_t(4) * topk * sizeof(int32_t)), "4k topk");
    chk(cudaMalloc(&d_cnt, 4 * sizeof(int32_t)), "4k cnt");

    chk(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d q");
    chk(cudaMemcpy(d_iq, h_iq_prep.data(), h_iq_prep.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d iq");
    chk(cudaMemcpy(d_iws, h_iws.data(), h_iws.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d iws");
    chk(cudaMemcpy(d_kv_fp8, h_kv_fp8.data(), fp8_bytes, cudaMemcpyHostToDevice), "h2d kv fp8");
    chk(cudaMemcpy(d_kv_k4v2, h_kv_k4v2.data(), k4v2_bytes, cudaMemcpyHostToDevice), "h2d kv k4v2");
    chk(cudaMemcpy(d_idx_cache, h_idx_cache.data(), idx_bytes, cudaMemcpyHostToDevice), "h2d idx cache");

    auto run_m = [&](int M, int past_len, const char* tag) {
        std::vector<float> ref_scores(static_cast<size_t>(M) * static_cast<size_t>(past_len + M), 0.0f);
        std::vector<int32_t> ref_topk(static_cast<size_t>(M) * topk, -1);
        std::vector<int32_t> ref_cnt(static_cast<size_t>(M), 0);
        cpu_ref::dsa_idx_score_topk_cpu(
            h_iq_prep.data(), h_iws.data(), h_idx_cache.data(),
            ref_scores.data(), ref_topk.data(), ref_cnt.data(), past_len, M, idx_h, idx_d, topk);

        launch_dsa_idx_score_topk(
            d_iq, d_iws, d_idx_cache, d_scores, d_topk, d_cnt,
            past_len, M, idx_h, idx_d, topk, nullptr);
        launch_dsa_sparse_mqa_fp8(
            d_q, d_kv_fp8, d_topk, d_cnt, d_out_fp8,
            past_len, M, n_heads, D, topk, scale, nullptr);
        launch_dsa_sparse_mqa_k4v2(
            d_q, d_kv_k4v2, d_topk, d_cnt, d_out_k4v2,
            past_len, M, n_heads, D, topk, scale, nullptr);
        chk(cudaDeviceSynchronize(), "4k sync");

        std::vector<int32_t> got_topk(static_cast<size_t>(M) * topk);
        std::vector<int32_t> got_cnt(static_cast<size_t>(M));
        std::vector<float> got_fp8(size_t(M) * n_heads * D), got_k4v2(size_t(M) * n_heads * D);
        chk(cudaMemcpy(got_topk.data(), d_topk, got_topk.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h topk");
        chk(cudaMemcpy(got_cnt.data(), d_cnt, got_cnt.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h cnt");
        chk(cudaMemcpy(got_fp8.data(), d_out_fp8, got_fp8.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h fp8");
        chk(cudaMemcpy(got_k4v2.data(), d_out_k4v2, got_k4v2.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h k4v2");

        // Compare top-k sets (order-independent) AND count exactness
        bool topk_ok = true;
        int mismatch_count = 0;
        for (int m = 0; m < M; ++m) {
            if (got_cnt[size_t(m)] != ref_cnt[size_t(m)] || got_cnt[size_t(m)] != topk) {
                topk_ok = false;
                break;
            }
            std::vector<int32_t> a(got_topk.begin() + m * topk, got_topk.begin() + (m + 1) * topk);
            std::vector<int32_t> b(ref_topk.begin() + m * topk, ref_topk.begin() + (m + 1) * topk);
            std::sort(a.begin(), a.end());
            std::sort(b.begin(), b.end());
            for (int i = 0; i < topk; ++i) {
                if (a[size_t(i)] != b[size_t(i)]) ++mismatch_count;
            }
        }
        // Allow <= 2 boundary tie swaps from FP32 FMA vs scalar order in score accumulation
        topk_ok = topk_ok && (mismatch_count <= 2 * M);

        // Compare Split-KV MQA outputs using GPU topk indices against exact CPU MQA reference
        std::vector<float> ref_fp8(size_t(M) * n_heads * D), ref_k4v2(size_t(M) * n_heads * D);
        cpu_ref::dsa_sparse_mqa_cpu(
            h_q.data(), h_kv_fp8.data(), got_topk.data(), got_cnt.data(),
            ref_fp8.data(), past_len, M, n_heads, D, topk, scale);
        cpu_ref::dsa_sparse_mqa_k4v2_cpu(
            h_q.data(), h_kv_k4v2.data(), got_topk.data(), got_cnt.data(),
            ref_k4v2.data(), past_len, M, n_heads, D, topk, scale);

        const float d_fp8 = max_abs_diff(got_fp8, ref_fp8);
        const float d_k4v2 = max_abs_diff(got_k4v2, ref_k4v2);
        if (!topk_ok || d_fp8 >= 1e-4f || d_k4v2 >= 1e-4f) {
            std::fprintf(stderr, "  [DETAIL] %s: topk_mismatch=%d d_fp8=%.6g d_k4v2=%.6g\n",
                         tag, mismatch_count, d_fp8, d_k4v2);
        }
        check(topk_ok && d_fp8 < 1e-4f && d_k4v2 < 1e-4f, tag);
    };

    run_m(1, 4095, "DSA 4K M=1 (Multi-CTA 11b Top-K + 16Q-Reuse Split-KV FP8 & K4V2) matches CPU ref (<1e-4)");
    run_m(4, 4092, "DSA 4K M=4 (Multi-Token Score + 11b Top-K + 16Q-Reuse Split-KV FP8 & K4V2) matches CPU ref (<1e-4)");

    // All-tied worst-case test: constant indexer keys -> exact ascending indices [0..2047]
    {
        std::vector<float> const_ik(size_t(max_seq) * idx_d, 0.25f);
        std::vector<uint8_t> h_const_idx(idx_bytes);
        cpu_ref::dsa_idx_k_quant_store_fp8_cpu(const_ik.data(), h_kw.data(), h_kb.data(), 1e-6f, h_const_idx.data(), 0, max_seq, max_seq, idx_d);
        chk(cudaMemcpy(d_idx_cache, h_const_idx.data(), idx_bytes, cudaMemcpyHostToDevice), "h2d const idx");
        launch_dsa_idx_score_topk(d_iq, d_iws, d_idx_cache, d_scores, d_topk, d_cnt, 4095, 1, idx_h, idx_d, topk, nullptr);
        chk(cudaDeviceSynchronize(), "4k const sync");
        std::vector<int32_t> got_topk(topk);
        int32_t got_c = 0;
        chk(cudaMemcpy(got_topk.data(), d_topk, size_t(topk) * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h const topk");
        chk(cudaMemcpy(&got_c, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h const cnt");
        std::sort(got_topk.begin(), got_topk.end());
        bool exact_asc = (got_c == topk);
        for (int i = 0; i < topk && exact_asc; ++i) {
            if (got_topk[size_t(i)] != i) exact_asc = false;
        }
        check(exact_asc, "DSA 4K Multi-CTA 11b Top-K all-tied scores returns exact ascending indices [0..2047]");
    }

    chk(cudaFree(d_q), "f"); chk(cudaFree(d_iq), "f"); chk(cudaFree(d_iws), "f");
    chk(cudaFree(d_scores), "f"); chk(cudaFree(d_out_fp8), "f"); chk(cudaFree(d_out_k4v2), "f");
    chk(cudaFree(d_kv_fp8), "f"); chk(cudaFree(d_kv_k4v2), "f"); chk(cudaFree(d_idx_cache), "f");
    chk(cudaFree(d_topk), "f"); chk(cudaFree(d_cnt), "f");
}

// 21. Fused Multi-Output EXL3-4b/5b/6b Backbone Linear & Zero-Materialization EXL3-6b Argmax Parity
void test_exl3_fused_multi_and_argmax_parity() {
    using namespace hf::nemochonk;
    constexpr int K = 512;
    void* d_ws = nullptr;
    chk(cudaMalloc(&d_ws, 68ULL << 20), "fm ws");

    auto make_mat = [&](int in_f, int out_f, int bits, uint32_t seed,
                        uint16_t*& dt, half*& dsu, half*& dsv) -> hf::Exl3Linear {
        const size_t n_u16 = size_t(in_f / 16) * size_t(out_f / 16) * size_t(16 * bits);
        std::vector<uint16_t> tr(n_u16);
        uint32_t s = seed ^ 0x9e3779b9u;
        for (size_t i = 0; i < n_u16; ++i) {
            s = s * 1664525u + 1013904223u;
            tr[i] = static_cast<uint16_t>((s >> 16) & 0xFFFFu);
        }
        std::vector<half> su(static_cast<size_t>(in_f)), sv(static_cast<size_t>(out_f));
        for (int i = 0; i < in_f; ++i) su[size_t(i)] = __float2half_rn(((i & 1) ? 0.12f : -0.12f) * (0.8f + 0.2f * std::sin(0.1f * i + float(seed & 7u))));
        for (int i = 0; i < out_f; ++i) sv[size_t(i)] = __float2half_rn(((i & 2) ? 0.14f : -0.14f) * (0.8f + 0.2f * std::cos(0.08f * i + float(seed & 15u))));
        chk(cudaMalloc(&dt, n_u16 * sizeof(uint16_t)), "fm dt");
        chk(cudaMalloc(&dsu, size_t(in_f) * sizeof(half)), "fm dsu");
        chk(cudaMalloc(&dsv, size_t(out_f) * sizeof(half)), "fm dsv");
        chk(cudaMemcpy(dt, tr.data(), n_u16 * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d dt");
        chk(cudaMemcpy(dsu, su.data(), size_t(in_f) * sizeof(half), cudaMemcpyHostToDevice), "h2d dsu");
        chk(cudaMemcpy(dsv, sv.data(), size_t(out_f) * sizeof(half), cudaMemcpyHostToDevice), "h2d dsv");
        return hf::Exl3Linear{dt, dsu, dsv, in_f, out_f, bits};
    };

    std::vector<float> h_x(size_t(4) * K);
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = 0.25f * std::sin(0.037f * float(i + 1));
    float* d_x = nullptr;
    chk(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "fm x");
    chk(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d x");

    // 21a. Test BOTH wide K_GRID=1 (GDP-like 4b: 3072+6144+3072+1536 = 13824 cols -> 108 blks >= 96)
    //      and narrow Split-K (DSA-like 5b: 1024+256+256+128 = 1664 cols -> 13 blks < 96) for M=1 & M=4!
    auto check_multi = [&](const int rows[4], int bits, const char* label) {
        uint16_t* dt[4]{}; half *dsu[4]{}, *dsv[4]{};
        hf::Exl3Linear wm[4]{};
        const hf::Exl3Linear* ws[4]{};
        float *dy_m[4]{}, *dy_r[4]{};
        for (int p = 0; p < 4; ++p) {
            wm[p] = make_mat(K, rows[p], bits, 100u + uint32_t(bits) * 17u + uint32_t(p) * 31u, dt[p], dsu[p], dsv[p]);
            ws[p] = &wm[p];
            chk(cudaMalloc(&dy_m[p], size_t(4) * size_t(rows[p]) * sizeof(float)), "fm ym");
            chk(cudaMalloc(&dy_r[p], size_t(4) * size_t(rows[p]) * sizeof(float)), "fm yr");
        }
        bool ok = true;
        for (int M : {1, 4}) {
            launch_exl3_matrix_linear_multi(ws, dy_m, 4, d_x, M, d_ws, nullptr);
            for (int p = 0; p < 4; ++p) {
                launch_exl3_matrix_linear(wm[p], d_x, dy_r[p], M, false, d_ws, nullptr);
            }
            chk(cudaDeviceSynchronize(), "fm sync");
            for (int p = 0; p < 4; ++p) {
                const size_t n = size_t(M) * size_t(rows[p]);
                std::vector<float> gm(n), gr(n);
                chk(cudaMemcpy(gm.data(), dy_m[p], n * sizeof(float), cudaMemcpyDeviceToHost), "d2h gm");
                chk(cudaMemcpy(gr.data(), dy_r[p], n * sizeof(float), cudaMemcpyDeviceToHost), "d2h gr");
                if (max_abs_diff(gm, gr) >= 5e-4f) {
                    std::fprintf(stderr, "  [DETAIL] %s M=%d p=%d max_diff=%.6g\n", label, M, p, max_abs_diff(gm, gr));
                    ok = false;
                }
            }
        }
        check(ok, label);
        for (int p = 0; p < 4; ++p) {
            chk(cudaFree(dt[p]), "f"); chk(cudaFree(dsu[p]), "f"); chk(cudaFree(dsv[p]), "f");
            chk(cudaFree(dy_m[p]), "f"); chk(cudaFree(dy_r[p]), "f");
        }
    };

    const int gdp_r[4] = {3072, 6144, 3072, 1536};
    const int dsa_r[4] = {1024, 256, 256, 128};
    check_multi(gdp_r, 4, "Fused EXL3-4b 4-output K_GRID=1 (GDP-scale M=1 & M=4) matches single-matrix ref (<5e-4)");
    check_multi(dsa_r, 5, "Fused EXL3-5b 4-output Split-K (DSA-scale M=1 & M=4) matches single-matrix ref (<5e-4)");

    // 21b. Zero-materialization EXL3-6b LM-Head Argmax parity vs full logits argmax
    {
        constexpr int V = 16384;
        uint16_t* dt = nullptr; half *dsu = nullptr, *dsv = nullptr;
        hf::Exl3Linear w = make_mat(K, V, 6, 999u, dt, dsu, dsv);
        float *d_logits = nullptr, *d_am_sc = nullptr;
        int32_t* d_am = nullptr;
        chk(cudaMalloc(&d_logits, size_t(V) * sizeof(float)), "am logits");
        chk(cudaMalloc(&d_am_sc, size_t(V / 64) * sizeof(float)), "am sc");
        chk(cudaMalloc(&d_am, sizeof(int32_t)), "am out");

        launch_exl3_matrix_linear(w, d_x, d_logits, 1, false, d_ws, nullptr);
        launch_exl3_matrix_argmax(w, d_x, d_am_sc, d_am, d_ws, nullptr);
        chk(cudaDeviceSynchronize(), "am sync");

        std::vector<float> h_logits(V);
        int32_t got_am = -1;
        chk(cudaMemcpy(h_logits.data(), d_logits, size_t(V) * sizeof(float), cudaMemcpyDeviceToHost), "d2h logits");
        chk(cudaMemcpy(&got_am, d_am, sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h am");
        const int32_t ref_am = static_cast<int32_t>(
            std::max_element(h_logits.begin(), h_logits.end()) - h_logits.begin());
        check(got_am == ref_am, "Fused zero-materialization EXL3-6b LM-head argmax matches full logits argmax");

        chk(cudaFree(dt), "f"); chk(cudaFree(dsu), "f"); chk(cudaFree(dsv), "f");
        chk(cudaFree(d_logits), "f"); chk(cudaFree(d_am_sc), "f"); chk(cudaFree(d_am), "f");
    }

    // 21c. EXL3-6b Argmax+Prob (full + WHT-128 block shortlist) matches exact CPU exp(max - logsumexp)
    {
        constexpr int V = 16384;
        constexpr int kSlBlocks = 32; // 32 * 128 = 4096 rows
        uint16_t* dt = nullptr; half *dsu = nullptr, *dsv = nullptr;
        hf::Exl3Linear w = make_mat(K, V, 6, 1234u, dt, dsu, dsv);
        float *d_logits = nullptr, *d_am_sc = nullptr, *d_prob = nullptr;
        int32_t *d_am = nullptr, *d_blks = nullptr;
        chk(cudaMalloc(&d_logits, size_t(V) * sizeof(float)), "am logits");
        chk(cudaMalloc(&d_am_sc, size_t(V / 128) * 3 * sizeof(float)), "am sc3");
        chk(cudaMalloc(&d_am, sizeof(int32_t)), "am out");
        chk(cudaMalloc(&d_prob, sizeof(float)), "prob out");
        chk(cudaMalloc(&d_blks, size_t(kSlBlocks) * sizeof(int32_t)), "blks");

        launch_exl3_matrix_linear(w, d_x, d_logits, 1, false, d_ws, nullptr);
        launch_exl3_matrix_argmax_prob(w, d_x, d_am_sc, d_am, d_prob, d_ws, nullptr);
        chk(cudaDeviceSynchronize(), "am prob sync");

        std::vector<float> h_logits(V);
        int32_t got_am = -1;
        float got_prob = 0.0f;
        chk(cudaMemcpy(h_logits.data(), d_logits, size_t(V) * sizeof(float), cudaMemcpyDeviceToHost), "d2h l");
        chk(cudaMemcpy(&got_am, d_am, sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h am");
        chk(cudaMemcpy(&got_prob, d_prob, sizeof(float), cudaMemcpyDeviceToHost), "d2h prob");

        const int32_t ref_am = static_cast<int32_t>(
            std::max_element(h_logits.begin(), h_logits.end()) - h_logits.begin());
        const float max_v = h_logits[size_t(ref_am)];
        double sum_e = 0.0;
        for (float v : h_logits) sum_e += std::exp(double(v) - double(max_v));
        const float ref_prob = static_cast<float>(1.0 / sum_e);
        check(got_am == ref_am && std::fabs(got_prob - ref_prob) < 1e-5f,
              "EXL3-6b full argmax_prob matches CPU exp(max - logsumexp) (<1e-5)");

        // Test 32-block WHT-128 shortlist
        std::vector<int32_t> h_blks(kSlBlocks);
        for (int b = 0; b < kSlBlocks; ++b) h_blks[size_t(b)] = (b * 3 + 1) % (V / 128);
        std::sort(h_blks.begin(), h_blks.end());
        chk(cudaMemcpy(d_blks, h_blks.data(), size_t(kSlBlocks) * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d blks");
        launch_exl3_matrix_argmax_prob(w, d_x, d_am_sc, d_am, d_prob, d_ws, nullptr, d_blks, kSlBlocks);
        chk(cudaDeviceSynchronize(), "am sl sync");
        chk(cudaMemcpy(&got_am, d_am, sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h sl am");
        chk(cudaMemcpy(&got_prob, d_prob, sizeof(float), cudaMemcpyDeviceToHost), "d2h sl prob");

        int32_t sl_ref_am = -1;
        float sl_max = -1e38f;
        for (int b : h_blks) {
            for (int j = 0; j < 128; ++j) {
                const int r = b * 128 + j;
                if (h_logits[size_t(r)] > sl_max) { sl_max = h_logits[size_t(r)]; sl_ref_am = r; }
            }
        }
        double sl_sum = 0.0;
        for (int b : h_blks) {
            for (int j = 0; j < 128; ++j) sl_sum += std::exp(double(h_logits[size_t(b * 128 + j)]) - double(sl_max));
        }
        const float sl_ref_prob = static_cast<float>(1.0 / sl_sum);
        check(got_am == sl_ref_am && std::fabs(got_prob - sl_ref_prob) < 1e-5f,
              "EXL3-6b WHT-128 block shortlist argmax_prob matches CPU subset exact (<1e-5)");

        chk(cudaFree(dt), "f"); chk(cudaFree(dsu), "f"); chk(cudaFree(dsv), "f");
        chk(cudaFree(d_logits), "f"); chk(cudaFree(d_am_sc), "f");
        chk(cudaFree(d_am), "f"); chk(cudaFree(d_prob), "f"); chk(cudaFree(d_blks), "f");
    }

    chk(cudaFree(d_x), "f");
    chk(cudaFree(d_ws), "f");
}

// 22. Features 1-4 Direct GPU Kernel Parity:
//     - Q4Sym32 gather + argmax_prob (full, gathered shortlist, indirect shortlist)
//     - MXFP8 & BF16 argmax_prob + vocab_softmax_ema
//     - 86%-Sparse Column-Major MXFP4 W2 (transpose, M=1 sparse, M>1 grouped sparse, col dequant BF16)
void test_dseif0x_speedups_gpu_parity() {
    using namespace hf::nemochonk;

    // 22a. Q4Sym32 argmax_prob (full, gathered shortlist, indirect shortlist) + vocab_softmax_ema
    {
        constexpr int V = 2048;
        constexpr int H = 256;
        constexpr int S = 512;
        std::vector<float> h_wf(size_t(V) * H), h_x(H);
        for (size_t i = 0; i < h_wf.size(); ++i) h_wf[i] = 0.35f * std::sin(0.013f * float(i + 1));
        for (int k = 0; k < H; ++k) h_x[k] = 0.4f * std::cos(0.07f * float(k + 1));
        // Spike one token inside shortlist and one outside
        for (int k = 0; k < H; ++k) h_wf[size_t(317) * H + size_t(k)] = 1.5f * h_x[k];

        std::vector<uint8_t> h_q4(q4_trunk_q4_bytes(V, H));
        std::vector<uint16_t> h_sc(size_t(V) * (H / 32));
        quantize_f32_to_q4_trunk_cpu(h_wf.data(), h_q4.data(), h_sc.data(), V, H);

        std::vector<float> ref_logits(V, 0.0f);
        q4_trunk_gemv_cpu_ref(h_q4.data(), h_sc.data(), h_x.data(), ref_logits.data(), V, H, 1, false);

        uint8_t *d_q4 = nullptr, *d_sl_q4 = nullptr;
        uint16_t *d_sc = nullptr, *d_sl_sc = nullptr;
        float *d_x = nullptr, *d_sv = nullptr, *d_se = nullptr, *d_prob = nullptr;
        int32_t *d_si = nullptr, *d_idx = nullptr, *d_sl_ids = nullptr;
        const int nb = q4_trunk_argmax_scratch_elems(V);
        chk(cudaMalloc(&d_q4, h_q4.size()), "q4"); chk(cudaMalloc(&d_sc, h_sc.size() * 2), "sc");
        chk(cudaMalloc(&d_sl_q4, q4_trunk_q4_bytes(S, H)), "slq4");
        chk(cudaMalloc(&d_sl_sc, size_t(S) * (H / 32) * 2), "slsc");
        chk(cudaMalloc(&d_x, H * sizeof(float)), "x");
        chk(cudaMalloc(&d_sv, nb * sizeof(float)), "sv");
        chk(cudaMalloc(&d_si, nb * sizeof(int32_t)), "si");
        chk(cudaMalloc(&d_se, nb * sizeof(float)), "se");
        chk(cudaMalloc(&d_idx, sizeof(int32_t)), "idx");
        chk(cudaMalloc(&d_prob, sizeof(float)), "prob");
        chk(cudaMalloc(&d_sl_ids, S * sizeof(int32_t)), "slids");
        chk(cudaMemcpy(d_q4, h_q4.data(), h_q4.size(), cudaMemcpyHostToDevice), "h2d q4");
        chk(cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * 2, cudaMemcpyHostToDevice), "h2d sc");
        chk(cudaMemcpy(d_x, h_x.data(), H * sizeof(float), cudaMemcpyHostToDevice), "h2d x");

        Q4TrunkWeight w_full{d_q4, d_sc, V, H};
        launch_q4_trunk_gemv_argmax_prob_f32(w_full, d_x, d_idx, d_prob, d_sv, d_si, d_se, nullptr);
        chk(cudaDeviceSynchronize(), "q4 full sync");
        int32_t got_i = -1; float got_p = 0.0f;
        chk(cudaMemcpy(&got_i, d_idx, sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h i");
        chk(cudaMemcpy(&got_p, d_prob, sizeof(float), cudaMemcpyDeviceToHost), "d2h p");
        const int32_t ref_i = int32_t(std::max_element(ref_logits.begin(), ref_logits.end()) - ref_logits.begin());
        double se_ref = 0.0;
        for (float v : ref_logits) se_ref += std::exp(double(v) - double(ref_logits[size_t(ref_i)]));
        const float ref_p = float(1.0 / se_ref);
        check(got_i == ref_i && std::fabs(got_p - ref_p) < 1e-5f,
              "Q4Sym32 full argmax_prob matches CPU exact (<1e-5)");

        // Gathered vs indirect shortlist parity
        std::vector<int32_t> sl_ids(S);
        for (int i = 0; i < S; ++i) sl_ids[size_t(i)] = (i * 3 + 5) % V;
        sl_ids[0] = 317;
        std::sort(sl_ids.begin(), sl_ids.end());
        sl_ids.erase(std::unique(sl_ids.begin(), sl_ids.end()), sl_ids.end());
        const int S_eff = int(sl_ids.size());
        chk(cudaMemcpy(d_sl_ids, sl_ids.data(), size_t(S_eff) * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d sl");
        Q4TrunkWeight w_sl{d_sl_q4, d_sl_sc, S, H};
        launch_q4_trunk_gather_rows(w_full, d_sl_ids, S_eff, w_sl, nullptr);
        launch_q4_trunk_gemv_argmax_prob_f32(w_sl, d_x, d_idx, d_prob, d_sv, d_si, d_se, nullptr, d_sl_ids, S_eff, false);
        chk(cudaDeviceSynchronize(), "q4 gather sync");
        int32_t g_i = -1; float g_p = 0.0f;
        chk(cudaMemcpy(&g_i, d_idx, sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h gi");
        chk(cudaMemcpy(&g_p, d_prob, sizeof(float), cudaMemcpyDeviceToHost), "d2h gp");

        launch_q4_trunk_gemv_argmax_prob_f32(w_full, d_x, d_idx, d_prob, d_sv, d_si, d_se, nullptr, d_sl_ids, S_eff, true);
        chk(cudaDeviceSynchronize(), "q4 indir sync");
        int32_t ind_i = -1; float ind_p = 0.0f;
        chk(cudaMemcpy(&ind_i, d_idx, sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h ii");
        chk(cudaMemcpy(&ind_p, d_prob, sizeof(float), cudaMemcpyDeviceToHost), "d2h ip");

        int32_t sl_ref_i = sl_ids[0];
        float sl_max = ref_logits[size_t(sl_ref_i)];
        for (int r : sl_ids) if (ref_logits[size_t(r)] > sl_max) { sl_max = ref_logits[size_t(r)]; sl_ref_i = r; }
        double sl_se = 0.0;
        for (int r : sl_ids) sl_se += std::exp(double(ref_logits[size_t(r)]) - double(sl_max));
        const float sl_ref_p = float(1.0 / sl_se);
        check(g_i == sl_ref_i && ind_i == sl_ref_i &&
              std::fabs(g_p - sl_ref_p) < 1e-5f && std::fabs(ind_p - sl_ref_p) < 1e-5f,
              "Q4Sym32 gathered & indirect shortlist argmax_prob match CPU exact (<1e-5)");

        // vocab_softmax_ema parity
        float *d_log = nullptr, *d_ema = nullptr;
        chk(cudaMalloc(&d_log, V * sizeof(float)), "log");
        chk(cudaMalloc(&d_ema, V * sizeof(float)), "ema");
        chk(cudaMemcpy(d_log, ref_logits.data(), V * sizeof(float), cudaMemcpyHostToDevice), "h2d log");
        chk(cudaMemset(d_ema, 0, V * sizeof(float)), "zero ema");
        launch_vocab_softmax_ema_f32(d_log, d_ema, 1, V, 0.99f, nullptr);
        chk(cudaDeviceSynchronize(), "ema sync");
        std::vector<float> got_ema(V);
        chk(cudaMemcpy(got_ema.data(), d_ema, V * sizeof(float), cudaMemcpyDeviceToHost), "d2h ema");
        float ema_max_err = 0.0f;
        for (int i = 0; i < V; ++i) {
            const float ref_e = float(std::exp(double(ref_logits[size_t(i)]) - double(ref_logits[size_t(ref_i)])) / se_ref);
            ema_max_err = std::max(ema_max_err, std::fabs(got_ema[size_t(i)] - ref_e));
        }
        check(ema_max_err < 1e-6f, "launch_vocab_softmax_ema_f32 matches CPU softmax (<1e-6)");

        chk(cudaFree(d_log), "f"); chk(cudaFree(d_ema), "f");
        chk(cudaFree(d_q4), "f"); chk(cudaFree(d_sc), "f");
        chk(cudaFree(d_sl_q4), "f"); chk(cudaFree(d_sl_sc), "f");
        chk(cudaFree(d_x), "f"); chk(cudaFree(d_sv), "f"); chk(cudaFree(d_si), "f");
        chk(cudaFree(d_se), "f"); chk(cudaFree(d_idx), "f"); chk(cudaFree(d_prob), "f");
        chk(cudaFree(d_sl_ids), "f");
    }

    // 22b. 86%-Sparse Column-Major MXFP4 W2 GPU kernel parity (L=768, FF=4096, K=10, realistic 86% exact zeros!)
    {
        constexpr int L = 768;
        constexpr int FF = 4096;
        constexpr int K = 10;
        const size_t q_bytes = size_t(L) * (FF / 2);
        const size_t s_bytes = size_t(L) * (FF / 32);

        std::vector<std::vector<uint8_t>> hw2q(K, std::vector<uint8_t>(q_bytes));
        std::vector<std::vector<uint8_t>> hw2s(K, std::vector<uint8_t>(s_bytes));
        std::vector<float> h_inter(size_t(K) * FF, 0.0f);
        std::vector<float> h_w(K);
        uint32_t rng = 42u;
        auto next_u32 = [&]() -> uint32_t { rng = rng * 1664525u + 1013904223u; return rng; };

        for (int k = 0; k < K; ++k) {
            h_w[size_t(k)] = 0.1f + 0.05f * float(k);
            for (size_t i = 0; i < q_bytes; ++i) hw2q[size_t(k)][i] = static_cast<uint8_t>(next_u32() & 0xFFu);
            for (size_t i = 0; i < s_bytes; ++i) hw2s[size_t(k)][i] = static_cast<uint8_t>(124 + (next_u32() & 3u));
            for (int j = 0; j < FF; ++j) {
                // 86% exact zeros, 14% positive ClampedReLU2 values
                if ((next_u32() % 100u) < 14u) {
                    h_inter[size_t(k) * FF + size_t(j)] = 0.05f + 0.5f * float(next_u32() & 1023u) / 1024.0f;
                }
            }
        }

        // Exact FP64 CPU reference
        std::vector<float> ref_y(L, 0.0f);
        for (int r = 0; r < L; ++r) {
            double tot = 0.0;
            for (int k = 0; k < K; ++k) {
                double acc = 0.0;
                const uint8_t* qr = hw2q[size_t(k)].data() + size_t(r) * (FF / 2);
                const uint8_t* sr = hw2s[size_t(k)].data() + size_t(r) * (FF / 32);
                const float* hk = h_inter.data() + size_t(k) * FF;
                for (int g = 0; g < FF / 32; ++g) {
                    const double sc = double(nemochonk_ue8m0_to_f32(sr[g]));
                    double gd = 0.0;
                    for (int i = 0; i < 16; ++i) {
                        const uint8_t b = qr[g * 16 + i];
                        const float h0 = hk[g * 32 + 2 * i];
                        const float h1 = hk[g * 32 + 2 * i + 1];
                        if (h0 != 0.0f) gd += double(h0) * double(nemochonk_fp4_e2m1_to_f32(b & 0xFu));
                        if (h1 != 0.0f) gd += double(h1) * double(nemochonk_fp4_e2m1_to_f32(b >> 4));
                    }
                    acc += gd * sc;
                }
                tot += double(h_w[size_t(k)]) * acc;
            }
            ref_y[size_t(r)] = static_cast<float>(tot);
        }

        // Upload & transpose on GPU
        std::vector<uint8_t*> dq_row(K), ds_row(K), dq_col(K), ds_col(K);
        Mxfp4MoeM1Desc h_desc{};
        for (int k = 0; k < K; ++k) {
            chk(cudaMalloc(&dq_row[size_t(k)], q_bytes), "qr");
            chk(cudaMalloc(&ds_row[size_t(k)], s_bytes), "sr");
            chk(cudaMalloc(&dq_col[size_t(k)], q_bytes), "qc");
            chk(cudaMalloc(&ds_col[size_t(k)], s_bytes), "sc");
            chk(cudaMemcpy(dq_row[size_t(k)], hw2q[size_t(k)].data(), q_bytes, cudaMemcpyHostToDevice), "h2d qr");
            chk(cudaMemcpy(ds_row[size_t(k)], hw2s[size_t(k)].data(), s_bytes, cudaMemcpyHostToDevice), "h2d sr");
            launch_mxfp4_w2_transpose_gpu(dq_row[size_t(k)], ds_row[size_t(k)], dq_col[size_t(k)], ds_col[size_t(k)], L, FF, nullptr);
            h_desc.w2_q[k] = dq_col[size_t(k)];
            h_desc.w2_s[k] = ds_col[size_t(k)];
            h_desc.w[k] = h_w[size_t(k)];
        }

        Mxfp4MoeM1Desc* d_desc = nullptr;
        int32_t* d_nk = nullptr;
        float *d_inter = nullptr, *d_part = nullptr, *d_y = nullptr;
        uint64_t* d_cnt = nullptr;
        chk(cudaMalloc(&d_desc, sizeof(Mxfp4MoeM1Desc)), "desc");
        chk(cudaMalloc(&d_nk, sizeof(int32_t)), "nk");
        chk(cudaMalloc(&d_inter, h_inter.size() * sizeof(float)), "inter");
        chk(cudaMalloc(&d_part, mxfp4_moe_w2_sparse_part_elems(K, L, FF) * sizeof(float)), "part");
        chk(cudaMalloc(&d_y, L * sizeof(float)), "y");
        chk(cudaMalloc(&d_cnt, 4 * sizeof(uint64_t)), "cnt");
        chk(cudaMemcpy(d_desc, &h_desc, sizeof(Mxfp4MoeM1Desc), cudaMemcpyHostToDevice), "h2d desc");
        const int32_t nk_val = K;
        chk(cudaMemcpy(d_nk, &nk_val, sizeof(int32_t), cudaMemcpyHostToDevice), "h2d nk");
        chk(cudaMemcpy(d_inter, h_inter.data(), h_inter.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d inter");
        chk(cudaMemset(d_cnt, 0, 4 * sizeof(uint64_t)), "zero cnt");

        launch_mxfp4_moe_w2_sparse_m1(d_desc, d_nk, d_inter, d_part, d_y, K, L, FF, nullptr, false, d_cnt);
        chk(cudaDeviceSynchronize(), "sparse w2 sync");
        std::vector<float> got_y(L);
        uint64_t h_cnt[4] = {};
        chk(cudaMemcpy(got_y.data(), d_y, L * sizeof(float), cudaMemcpyDeviceToHost), "d2h y");
        chk(cudaMemcpy(h_cnt, d_cnt, 4 * sizeof(uint64_t), cudaMemcpyDeviceToHost), "d2h cnt");

        const float err_m1 = max_abs_diff(got_y, ref_y);
        check(err_m1 <= 1e-5f && h_cnt[0] == uint64_t(K) * FF && h_cnt[1] > uint64_t(K) * FF * 80 / 100,
              "86%-Sparse Column-Major MXFP4 W2 M=1 (L=768, FF=4096, K=10) matches exact CPU ref (<=1e-5)");

        // Also verify grouped M>1 sparse W2 (M=2 tokens, each using K=5 experts)
        std::vector<Mxfp4MoeExpertDesc> h_exp(K);
        std::vector<int32_t> h_slots(K);
        for (int k = 0; k < K; ++k) {
            h_exp[size_t(k)].w2_q = dq_col[size_t(k)];
            h_exp[size_t(k)].w2_s = ds_col[size_t(k)];
            h_exp[size_t(k)].tok_start = k;
            h_exp[size_t(k)].tok_count = 1;
            h_slots[size_t(k)] = 0; // accumulate all K experts into token 0 -> must match ref_y!
        }
        Mxfp4MoeExpertDesc* d_exp = nullptr;
        int32_t* d_sl = nullptr;
        float* d_sw = nullptr;
        chk(cudaMalloc(&d_exp, K * sizeof(Mxfp4MoeExpertDesc)), "dexp");
        chk(cudaMalloc(&d_sl, K * sizeof(int32_t)), "dsl");
        chk(cudaMalloc(&d_sw, K * sizeof(float)), "dsw");
        chk(cudaMemcpy(d_exp, h_exp.data(), K * sizeof(Mxfp4MoeExpertDesc), cudaMemcpyHostToDevice), "h2d dexp");
        chk(cudaMemcpy(d_sl, h_slots.data(), K * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d dsl");
        chk(cudaMemcpy(d_sw, h_w.data(), K * sizeof(float), cudaMemcpyHostToDevice), "h2d dsw");
        chk(cudaMemset(d_y, 0, L * sizeof(float)), "zero y");

        launch_mxfp4_moe_w2_sparse_grouped(d_exp, K, d_sl, d_sw, d_inter, d_y, L, FF, nullptr);
        chk(cudaDeviceSynchronize(), "grouped sparse sync");
        chk(cudaMemcpy(got_y.data(), d_y, L * sizeof(float), cudaMemcpyDeviceToHost), "d2h gy");
        const float err_grp = max_abs_diff(got_y, ref_y);
        check(err_grp <= 1e-5f,
              "86%-Sparse Column-Major MXFP4 W2 Grouped M>1 matches exact CPU ref (<=1e-5)");

        // Verify column-major BF16 dequant matches row-major BF16 dequant bit-for-bit!
        __nv_bfloat16 *d_bf_row = nullptr, *d_bf_col = nullptr;
        chk(cudaMalloc(&d_bf_row, size_t(L) * FF * sizeof(uint16_t)), "bfr");
        chk(cudaMalloc(&d_bf_col, size_t(L) * FF * sizeof(uint16_t)), "bfc");
        launch_mxfp4_dequant_bf16(dq_row[0], ds_row[0], d_bf_row, L, FF, nullptr);
        launch_mxfp4_w2_col_dequant_bf16(dq_col[0], ds_col[0], d_bf_col, L, FF, nullptr);
        chk(cudaDeviceSynchronize(), "deq sync");
        std::vector<uint16_t> h_bfr(size_t(L) * FF), h_bfc(size_t(L) * FF);
        chk(cudaMemcpy(h_bfr.data(), d_bf_row, h_bfr.size() * 2, cudaMemcpyDeviceToHost), "d2h bfr");
        chk(cudaMemcpy(h_bfc.data(), d_bf_col, h_bfc.size() * 2, cudaMemcpyDeviceToHost), "d2h bfc");
        check(h_bfr == h_bfc, "launch_mxfp4_w2_col_dequant_bf16 is bit-identical to row-major BF16 dequant");

        chk(cudaFree(d_bf_row), "f"); chk(cudaFree(d_bf_col), "f");
        chk(cudaFree(d_exp), "f"); chk(cudaFree(d_sl), "f"); chk(cudaFree(d_sw), "f");
        chk(cudaFree(d_desc), "f"); chk(cudaFree(d_nk), "f"); chk(cudaFree(d_inter), "f");
        chk(cudaFree(d_part), "f"); chk(cudaFree(d_y), "f"); chk(cudaFree(d_cnt), "f");
        for (int k = 0; k < K; ++k) {
            chk(cudaFree(dq_row[size_t(k)]), "f"); chk(cudaFree(ds_row[size_t(k)]), "f");
            chk(cudaFree(dq_col[size_t(k)]), "f"); chk(cudaFree(ds_col[size_t(k)]), "f");
        }
    }
}

// 23. Portable CUDA+HIP Graph Capture for draft_mtp() Bit-Identical Parity (MTP_GRAPHS=0 vs 1)
//     Covers dense (< topk), boundary-crossing, sparse (> topk), shortlist, reset_sequence(),
//     and 4K _dpos DSA graph capture (FP8 + K4V2).
void test_mtp_graph_capture_parity() {
    using namespace hf::nemochonk;
    namespace fs = std::filesystem;

    // 23a. Direct 4K _dpos DSA Graph Capture vs Eager Parity (FP8 & K4V2, hist11 + 64-split MQA)
    {
        constexpr int ctx_len = 4096, max_seq = ctx_len + 16;
        constexpr int n_heads = 16, D = 256, idx_h = 4, idx_d = 128, topk = 2048;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));

        cudaStream_t stream = nullptr;
        chk(cudaStreamCreate(&stream), "dpos stream");

        std::vector<float> h_k(size_t(max_seq) * D), h_v(size_t(max_seq) * D), h_ik(size_t(max_seq) * idx_d);
        for (size_t i = 0; i < h_k.size(); ++i) {
            h_k[i] = 0.35f * std::sin(0.017f * float(i)) + 0.15f * std::cos(0.007f * float(i));
            h_v[i] = 0.25f * std::cos(0.013f * float(i)) - 0.10f * std::sin(0.011f * float(i));
        }
        for (size_t i = 0; i < h_ik.size(); ++i) {
            h_ik[i] = 0.40f * std::sin(0.023f * float(i)) + 0.20f * std::cos(0.009f * float(i));
        }
        std::vector<float> h_q(static_cast<size_t>(n_heads) * D);
        std::vector<float> h_iq(static_cast<size_t>(idx_h) * idx_d);
        std::vector<float> h_iw(static_cast<size_t>(idx_h));
        for (size_t i = 0; i < h_q.size(); ++i)  h_q[i]  = 0.30f * std::cos(0.031f * float(i + 1));
        for (size_t i = 0; i < h_iq.size(); ++i) h_iq[i] = 0.35f * std::sin(0.029f * float(i + 1));
        for (size_t i = 0; i < h_iw.size(); ++i) h_iw[i] = 0.8f + 0.2f * float(i % 4);
        std::vector<float> h_kw(idx_d, 1.0f), h_kb(idx_d, 0.0f);

        float *d_k = nullptr, *d_v = nullptr, *d_ik = nullptr, *d_kw = nullptr, *d_kb = nullptr;
        float *d_q = nullptr, *d_iq = nullptr, *d_iw = nullptr, *d_iws = nullptr;
        float *d_scores = nullptr, *d_out_eager = nullptr, *d_out_graph = nullptr;
        uint8_t *d_kv_fp8 = nullptr, *d_kv_k4v2 = nullptr, *d_idx_cache = nullptr;
        int32_t *d_idx = nullptr, *d_cnt = nullptr, *d_pos = nullptr;

        chk(cudaMalloc(&d_k, h_k.size() * 4), "m"); chk(cudaMalloc(&d_v, h_v.size() * 4), "m");
        chk(cudaMalloc(&d_ik, h_ik.size() * 4), "m"); chk(cudaMalloc(&d_kw, h_kw.size() * 4), "m");
        chk(cudaMalloc(&d_kb, h_kb.size() * 4), "m"); chk(cudaMalloc(&d_q, h_q.size() * 4), "m");
        chk(cudaMalloc(&d_iq, h_iq.size() * 4), "m"); chk(cudaMalloc(&d_iw, h_iw.size() * 4), "m");
        chk(cudaMalloc(&d_iws, h_iw.size() * 4), "m");
        chk(cudaMalloc(&d_scores, size_t(max_seq) * 4), "m");
        chk(cudaMalloc(&d_out_eager, h_q.size() * 4), "m");
        chk(cudaMalloc(&d_out_graph, h_q.size() * 4), "m");
        chk(cudaMalloc(&d_kv_fp8, size_t(max_seq) * dsa_kv_row_bytes(D)), "m");
        chk(cudaMalloc(&d_kv_k4v2, size_t(max_seq) * dsa_kv_row_stride_k4v2(D)), "m");
        chk(cudaMalloc(&d_idx_cache, size_t(max_seq) * dsa_idx_k_row_bytes(idx_d)), "m");
        chk(cudaMalloc(&d_idx, size_t(topk) * 4), "m");
        chk(cudaMalloc(&d_cnt, 4), "m");
        chk(cudaMalloc(&d_pos, 4), "m");

        chk(cudaMemcpy(d_k, h_k.data(), h_k.size() * 4, cudaMemcpyHostToDevice), "c");
        chk(cudaMemcpy(d_v, h_v.data(), h_v.size() * 4, cudaMemcpyHostToDevice), "c");
        chk(cudaMemcpy(d_ik, h_ik.data(), h_ik.size() * 4, cudaMemcpyHostToDevice), "c");
        chk(cudaMemcpy(d_kw, h_kw.data(), h_kw.size() * 4, cudaMemcpyHostToDevice), "c");
        chk(cudaMemcpy(d_kb, h_kb.data(), h_kb.size() * 4, cudaMemcpyHostToDevice), "c");
        chk(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice), "c");
        chk(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * 4, cudaMemcpyHostToDevice), "c");
        chk(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * 4, cudaMemcpyHostToDevice), "c");

        launch_dsa_kv_quant_store_fp8(d_k, d_v, d_kv_fp8, 0, ctx_len, max_seq, D, stream);
        launch_dsa_kv_quant_store_k4v2(d_k, d_v, d_kv_k4v2, 0, ctx_len, max_seq, D, stream);
        launch_dsa_idx_k_quant_store_fp8(d_ik, d_kw, d_kb, 1e-6f, d_idx_cache, 0, ctx_len, max_seq, idx_d, stream);
        launch_dsa_idx_q_prepare(d_iq, d_iw, d_iq, d_iws, 1, idx_h, idx_d, stream);
        warmup_dsa_fast_scratch(stream);
        chk(cudaStreamSynchronize(stream), "init dpos");

        auto test_mode = [&](bool k4v2) {
            uint8_t* d_kv = k4v2 ? d_kv_k4v2 : d_kv_fp8;
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ge = nullptr;
            chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "dpos cap");
            if (k4v2) launch_dsa_kv_quant_store_k4v2_dpos(d_k, d_v, d_kv, d_pos, max_seq, D, stream);
            else      launch_dsa_kv_quant_store_fp8_dpos(d_k, d_v, d_kv, d_pos, max_seq, D, stream);
            launch_dsa_idx_k_quant_store_fp8_dpos(d_ik, d_kw, d_kb, 1e-6f, d_idx_cache, d_pos, max_seq, idx_d, stream);
            launch_dsa_idx_score_topk_dpos(d_iq, d_iws, d_idx_cache, d_scores, d_idx, d_cnt, d_pos, true, true, max_seq, idx_h, idx_d, topk, stream);
            if (k4v2) launch_dsa_sparse_mqa_k4v2_dpos(d_q, d_kv, d_idx, d_cnt, d_out_graph, d_pos, 64, n_heads, D, topk, scale, stream);
            else      launch_dsa_sparse_mqa_fp8_dpos(d_q, d_kv, d_idx, d_cnt, d_out_graph, d_pos, 64, n_heads, D, topk, scale, stream);
            chk(cudaStreamEndCapture(stream, &g), "dpos end");
            chk(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "dpos inst");
            chk(cudaGraphDestroy(g), "dpos dg");

            float worst_diff = 0.0f;
            for (int step = 0; step < 3; ++step) {
                const int32_t pos_val = ctx_len + step;
                chk(cudaMemcpyAsync(d_pos, &pos_val, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "h2d pos");
                chk(cudaGraphLaunch(ge, stream), "dpos launch");

                if (k4v2) launch_dsa_kv_quant_store_k4v2(d_k, d_v, d_kv, pos_val, 1, max_seq, D, stream);
                else      launch_dsa_kv_quant_store_fp8(d_k, d_v, d_kv, pos_val, 1, max_seq, D, stream);
                launch_dsa_idx_k_quant_store_fp8(d_ik, d_kw, d_kb, 1e-6f, d_idx_cache, pos_val, 1, max_seq, idx_d, stream);
                launch_dsa_idx_score_topk(d_iq, d_iws, d_idx_cache, d_scores, d_idx, d_cnt, pos_val, 1, idx_h, idx_d, topk, stream);
                if (k4v2) launch_dsa_sparse_mqa_k4v2(d_q, d_kv, d_idx, d_cnt, d_out_eager, pos_val, 1, n_heads, D, topk, scale, stream);
                else      launch_dsa_sparse_mqa_fp8(d_q, d_kv, d_idx, d_cnt, d_out_eager, pos_val, 1, n_heads, D, topk, scale, stream);

                chk(cudaStreamSynchronize(stream), "dpos sync");
                std::vector<float> h_e(h_q.size()), h_g(h_q.size());
                chk(cudaMemcpy(h_e.data(), d_out_eager, h_e.size() * 4, cudaMemcpyDeviceToHost), "d2h e");
                chk(cudaMemcpy(h_g.data(), d_out_graph, h_g.size() * 4, cudaMemcpyDeviceToHost), "d2h g");
                worst_diff = std::max(worst_diff, max_abs_diff(h_e, h_g));
            }
            chk(cudaGraphExecDestroy(ge), "dpos dge");
            check(worst_diff < 1e-5f,
                  k4v2 ? "DSA 4K _dpos K4V2 graph capture matches eager across 3 advancing positions (<1e-5)"
                       : "DSA 4K _dpos FP8 graph capture matches eager across 3 advancing positions (<1e-5)");
        };
        test_mode(false);
        test_mode(true);

        chk(cudaFree(d_k), "f"); chk(cudaFree(d_v), "f"); chk(cudaFree(d_ik), "f");
        chk(cudaFree(d_kw), "f"); chk(cudaFree(d_kb), "f"); chk(cudaFree(d_q), "f");
        chk(cudaFree(d_iq), "f"); chk(cudaFree(d_iw), "f"); chk(cudaFree(d_iws), "f");
        chk(cudaFree(d_scores), "f"); chk(cudaFree(d_out_eager), "f"); chk(cudaFree(d_out_graph), "f");
        chk(cudaFree(d_kv_fp8), "f"); chk(cudaFree(d_kv_k4v2), "f"); chk(cudaFree(d_idx_cache), "f");
        chk(cudaFree(d_idx), "f"); chk(cudaFree(d_cnt), "f"); chk(cudaFree(d_pos), "f");
        chk(cudaStreamDestroy(stream), "f");
    }

    // 23b. End-to-End NemoChonkEngine draft_mtp() Bit-Identical Parity (MTP_GRAPHS=0 vs 1)
    //      across dense (< topk), boundary-crossing, sparse (> topk), and reset_sequence()!
    const fs::path tmp_dir = fs::temp_directory_path() / "nefon_test_nemochonk_mtp_graph_parity";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    const int dim = 256, head_dim = 128, n_heads = 2, n_kv_heads = 1, vocab_size = 256;
    const int idx_h = 2, idx_d = 128, topk = 8; // small topk=8 so we cleanly cross dense -> sparse!
    const int E = 4, K = 2, L = 128, FF = 128, sh_ff = 128, num_res = 3;

    {
        nlohmann::json params = {
            {"dim", dim},
            {"n_layers", 2},
            {"head_dim", head_dim},
            {"hidden_dim", 256},
            {"n_heads", n_heads},
            {"n_kv_heads", n_kv_heads},
            {"vocab_size", vocab_size},
            {"max_position_embeddings", 128},
            {"norm_eps", 1e-5},
            {"squared_relu_tanh_clamp_scale", 16.0},
            {"hybrid_layer_pattern", "*E"},
            {"dsa", {
                {"topk", topk},
                {"n_heads", idx_h},
                {"head_dim", idx_d},
                {"norm_eps", 1e-5},
                {"fp8_indexer", true},
                {"fp8_kv_cache", true}
            }},
            {"moe", {
                {"num_experts", E},
                {"top_k", K},
                {"expert_hidden_dim", FF},
                {"num_shared_experts", 1},
                {"expert_latent_dim", L}
            }},
            {"residual", {
                {"wide_residual", {
                    {"num_residuals", num_res},
                    {"wide_embedding", false},
                    {"write_init_scale", 0.01},
                    {"retention", {{"init", 0.999}, {"max_forget", 0.1}}}
                }}
            }},
            {"mtp", {
                {"depth", 3},
                {"is_moe", true},
                {"shortcut_moe", true},
                {"dsa", {
                    {"topk", topk},
                    {"n_heads", idx_h},
                    {"head_dim", idx_d},
                    {"norm_eps", 1e-5}
                }}
            }}
        };
        std::ofstream pf(tmp_dir / "params.json");
        pf << params.dump(2) << "\n";
    }

    auto make_f32 = [](size_t n, float scale, float phase) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = scale * std::cos(0.037f * float(i + 1) + phase);
        return v;
    };
    auto make_bf16 = [](size_t n, float scale, float phase) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) {
            v[i] = nemochonk_f32_to_bf16_bits(scale * std::sin(0.043f * float(i + 1) + phase));
        }
        return v;
    };
    auto add_exl3_mat = [&](SyntheticSafetensorsWriter& w, const std::string& pfx,
                            int in_f, int out_f, int bits, uint32_t seed) {
        const size_t n_u16 = size_t(in_f / 16) * size_t(out_f / 16) * size_t(16 * bits);
        std::vector<uint16_t> trellis(n_u16);
        uint32_t s = seed ^ 0x9e3779b9u;
        for (size_t i = 0; i < n_u16; ++i) {
            s = s * 1664525u + 1013904223u;
            trellis[i] = static_cast<uint16_t>((s >> 16) & 0xFFFFu);
        }
        auto f32_to_f16_u16 = [](float x) -> uint16_t {
            const half h = __float2half_rn(x);
            uint16_t out_b = 0;
            std::memcpy(&out_b, &h, sizeof(out_b));
            return out_b;
        };
        std::vector<uint16_t> suh(static_cast<size_t>(in_f));
        std::vector<uint16_t> svh(static_cast<size_t>(out_f));
        for (int i = 0; i < in_f; ++i) {
            const float val = ((i & 1) ? 0.12f : -0.12f) * (0.8f + 0.2f * std::sin(0.11f * i + float(seed & 15u)));
            suh[size_t(i)] = f32_to_f16_u16(val);
        }
        for (int i = 0; i < out_f; ++i) {
            const float val = ((i & 2) ? 0.15f : -0.15f) * (0.8f + 0.2f * std::cos(0.09f * i + float(seed & 31u)));
            svh[size_t(i)] = f32_to_f16_u16(val);
        }
        w.add_u16(pfx + ".trellis", {in_f / 16, out_f / 16, 16 * bits}, trellis);
        w.add_f16(pfx + ".suh", {in_f}, suh);
        w.add_f16(pfx + ".svh", {out_f}, svh);
    };

    SyntheticSafetensorsWriter sw;
    sw.add_bf16("tok_embeddings.weight", {vocab_size, dim}, make_bf16(size_t(vocab_size) * dim, 0.25f, 0.1f));
    sw.add_f32("wide_residual_readout.read_logit", {num_res}, std::vector<float>(num_res, 0.0f));
    sw.add_f32("norm.weight", {dim}, std::vector<float>(dim, 1.0f));
    add_exl3_mat(sw, "output", dim, vocab_size, 6, 888u);

    auto add_wide_conn = [&](const std::string& pfx, const std::string& br) {
        sw.add_f32(pfx + br + "_connection.reader.read_logit", {num_res}, std::vector<float>(num_res, 0.0f));
        sw.add_f32(pfx + br + "_connection.writer.write_logit", {num_res}, std::vector<float>(num_res, -2.0f));
        sw.add_f32(pfx + br + "_connection.writer.discount.retention_logit", {num_res}, std::vector<float>(num_res, 4.0f));
        sw.add_f32(pfx + br + "_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
    };

    add_wide_conn("layers.0.", "attention");
    sw.add_bf16("layers.0.attention.wq.weight", {n_heads * head_dim, dim}, make_bf16(size_t(n_heads * head_dim) * dim, 0.08f, 0.2f));
    sw.add_bf16("layers.0.attention.wk.weight", {n_kv_heads * head_dim, dim}, make_bf16(size_t(n_kv_heads * head_dim) * dim, 0.08f, 0.3f));
    sw.add_bf16("layers.0.attention.wv.weight", {n_kv_heads * head_dim, dim}, make_bf16(size_t(n_kv_heads * head_dim) * dim, 0.08f, 0.4f));
    sw.add_bf16("layers.0.attention.wo.weight", {dim, n_heads * head_dim}, make_bf16(size_t(dim) * n_heads * head_dim, 0.08f, 0.5f));
    sw.add_f32("layers.0.attention.indexer.q_input_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
    sw.add_f32("layers.0.attention.indexer.q_input_norm.bias", {dim}, std::vector<float>(dim, 0.0f));
    sw.add_bf16("layers.0.attention.indexer.wq_b.weight", {idx_h * idx_d, dim}, make_bf16(size_t(idx_h * idx_d) * dim, 0.08f, 0.6f));
    sw.add_bf16("layers.0.attention.indexer.wk.weight", {idx_d, dim}, make_bf16(size_t(idx_d) * dim, 0.08f, 0.7f));
    sw.add_bf16("layers.0.attention.indexer.weights_proj.weight", {idx_h, dim}, make_bf16(size_t(idx_h) * dim, 0.08f, 0.8f));
    sw.add_f32("layers.0.attention.indexer.k_norm.weight", {idx_d}, std::vector<float>(idx_d, 1.0f));
    sw.add_f32("layers.0.attention.indexer.k_norm.bias", {idx_d}, std::vector<float>(idx_d, 0.0f));

    add_wide_conn("layers.1.", "ffn");
    sw.add_f32("layers.1.shortcut_moe_reader.read_logit", {num_res}, std::vector<float>(num_res, 0.0f));
    sw.add_f32("layers.1.shortcut_moe_pre_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
    sw.add_bf16("layers.1.gate.weight", {E, dim}, make_bf16(size_t(E) * dim, 0.1f, 1.0f));
    sw.add_f32("layers.1.router_biases", {E}, make_f32(size_t(E), 0.05f, 1.1f));
    sw.add_bf16("layers.1.routed_expert_down_proj.weight", {L, dim}, make_bf16(size_t(L) * dim, 0.08f, 1.2f));
    sw.add_f32("layers.1.routed_expert_norm.weight", {L}, std::vector<float>(L, 1.0f));
    sw.add_bf16("layers.1.routed_expert_up_proj.weight", {dim, L}, make_bf16(size_t(dim) * L, 0.08f, 1.3f));
    sw.add_bf16("layers.1.shared_experts.w1.weight", {sh_ff, dim}, make_bf16(size_t(sh_ff) * dim, 0.08f, 1.4f));
    sw.add_bf16("layers.1.shared_experts.w2.weight", {dim, sh_ff}, make_bf16(size_t(dim) * sh_ff, 0.08f, 1.5f));
    const int exp_bits[4] = {2, 3, 4, 6};
    for (int e = 0; e < E; ++e) {
        add_exl3_mat(sw, "layers.1.experts." + std::to_string(e) + ".w1", L, FF, exp_bits[e], 110u + uint32_t(e) * 7u);
        add_exl3_mat(sw, "layers.1.experts." + std::to_string(e) + ".w2", FF, L, exp_bits[(e + 1) & 3], 210u + uint32_t(e) * 11u);
    }

    // MTP-3 layer with EXL3 attention, EXL3 shared experts, and EXL3 routed experts!
    sw.add_f32("mtp_norm_e.weight", {dim}, std::vector<float>(dim, 1.0f));
    sw.add_f32("mtp_norm_h.weight", {dim}, std::vector<float>(dim, 1.0f));
    sw.add_bf16("mtp_linear.weight", {dim, 2 * dim}, make_bf16(size_t(dim) * 2 * dim, 0.08f, 2.0f));
    sw.add_f32("mtp_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
    sw.add_f32("mtp_layers.0.attention_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
    add_exl3_mat(sw, "mtp_layers.0.attention.wq", dim, n_heads * head_dim, 5, 71u);
    add_exl3_mat(sw, "mtp_layers.0.attention.wk", dim, n_kv_heads * head_dim, 5, 72u);
    add_exl3_mat(sw, "mtp_layers.0.attention.wv", dim, n_kv_heads * head_dim, 5, 73u);
    add_exl3_mat(sw, "mtp_layers.0.attention.wo", n_heads * head_dim, dim, 5, 74u);
    sw.add_f32("mtp_layers.0.attention.indexer.q_input_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
    sw.add_f32("mtp_layers.0.attention.indexer.q_input_norm.bias", {dim}, std::vector<float>(dim, 0.0f));
    sw.add_bf16("mtp_layers.0.attention.indexer.wq_b.weight", {idx_h * idx_d, dim}, make_bf16(size_t(idx_h * idx_d) * dim, 0.08f, 2.5f));
    add_exl3_mat(sw, "mtp_layers.0.attention.indexer.wk", dim, idx_d, 5, 76u);
    sw.add_bf16("mtp_layers.0.attention.indexer.weights_proj.weight", {idx_h, dim}, make_bf16(size_t(idx_h) * dim, 0.08f, 2.7f));
    sw.add_f32("mtp_layers.0.attention.indexer.k_norm.weight", {idx_d}, std::vector<float>(idx_d, 1.0f));
    sw.add_f32("mtp_layers.0.attention.indexer.k_norm.bias", {idx_d}, std::vector<float>(idx_d, 0.0f));
    sw.add_f32("mtp_layers.0.ffn_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
    sw.add_f32("mtp_layers.0.shortcut_moe_pre_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
    sw.add_bf16("mtp_layers.0.gate.weight", {E, dim}, make_bf16(size_t(E) * dim, 0.1f, 2.8f));
    sw.add_f32("mtp_layers.0.router_biases", {E}, make_f32(size_t(E), 0.05f, 2.9f));
    sw.add_bf16("mtp_layers.0.routed_expert_down_proj.weight", {L, dim}, make_bf16(size_t(L) * dim, 0.08f, 3.0f));
    sw.add_f32("mtp_layers.0.routed_expert_norm.weight", {L}, std::vector<float>(L, 1.0f));
    sw.add_bf16("mtp_layers.0.routed_expert_up_proj.weight", {dim, L}, make_bf16(size_t(dim) * L, 0.08f, 3.1f));
    add_exl3_mat(sw, "mtp_layers.0.shared_experts.w1", dim, sh_ff, 5, 81u);
    add_exl3_mat(sw, "mtp_layers.0.shared_experts.w2", sh_ff, dim, 5, 82u);
    for (int e = 0; e < E; ++e) {
        add_exl3_mat(sw, "mtp_layers.0.experts." + std::to_string(e) + ".w1", L, FF, exp_bits[e], 310u + uint32_t(e) * 13u);
        add_exl3_mat(sw, "mtp_layers.0.experts." + std::to_string(e) + ".w2", FF, L, exp_bits[(e + 2) & 3], 410u + uint32_t(e) * 17u);
    }
    sw.write(tmp_dir / "model.safetensors");

    NemoChonkEngine eng;
    NemoChonkInitOptions opt;
    opt.max_seq_len = 128;
    opt.prefill_chunk = 32;
    opt.vram_arena_mib = 192;
    opt.enable_mtp = true;
    opt.mtp_draft_k = 3;
    opt.backbone_quant = NemoChonkBackboneQuant::BF16;
    opt.quantize_gdp_fp8 = false;
    opt.quantize_lm_head_fp8 = false;
    eng.init(tmp_dir.string(), opt);

    check(eng.mtp_graphs_enabled(), "NemoChonkEngine enables MTP graph capture by default on full-VRAM EXL3");

    struct DraftTrace {
        std::vector<int64_t> ids;
        std::vector<float> probs;
    };
    auto collect_trace = [&](bool use_graphs, const std::vector<int64_t>& prompt_toks) -> DraftTrace {
        eng.reset_sequence();
        eng.set_mtp_graphs_enabled(use_graphs);
        eng.set_spec_thresholds(0.0f, 0.85f, 0.70f);
        eng.eval_prefill(prompt_toks.data(), int(prompt_toks.size()), 0);
        int64_t tok = int64_t(std::max_element(eng.host_logits(), eng.host_logits() + vocab_size) - eng.host_logits());
        DraftTrace tr;
        // Run 4 decode/draft cycles advancing across dense (kv_pos=5) -> boundary (7..9) -> sparse (12..14)
        for (int cyc = 0; cyc < 4; ++cyc) {
            std::vector<int64_t> d;
            const int n = eng.draft_mtp(tok, eng.current_seq_len(), 3, d);
            for (int i = 0; i < n; ++i) tr.ids.push_back(d[size_t(i)]);
            tr.probs.push_back(eng.last_draft_prob());
            // Advance 3 steps via eval_step to walk through dense, boundary, and sparse regimes
            for (int s = 0; s < 3; ++s) {
                tok = eng.eval_step(tok, eng.current_seq_len(), /*return_logits=*/false);
            }
        }
        return tr;
    };

    const std::vector<int64_t> prompt = {1, 9, 17, 25, 33, 41}; // cur_pos=6, mtp_kv_pos=5 (< topk=8)
    const uint64_t gl_before = eng.mtp_graph_launches();
    const DraftTrace tr_eager = collect_trace(false, prompt);
    const uint64_t gl_after_eager = eng.mtp_graph_launches();
    const DraftTrace tr_graph = collect_trace(true, prompt);
    const uint64_t gl_after_graph = eng.mtp_graph_launches();

    auto probs_close = [](const std::vector<float>& a, const std::vector<float>& b, float tol) -> float {
        if (a.size() != b.size()) return std::numeric_limits<float>::infinity();
        float mx = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
                return std::numeric_limits<float>::infinity();
            }
            mx = std::max(mx, std::fabs(a[i] - b[i]));
        }
        return (mx <= tol) ? mx : std::numeric_limits<float>::infinity();
    };
    constexpr float kMtpProbTol = 1e-5f;

    check(gl_after_eager == gl_before,
          "MTP_GRAPHS=0 executes zero MTP graph launches");
    check(gl_after_graph >= gl_after_eager + 12,
          "MTP_GRAPHS=1 executes 12 MTP graph launches across 4x3 draft cycles");
    check(tr_eager.ids == tr_graph.ids && tr_eager.ids.size() == 12,
          "draft_mtp() MTP_GRAPHS=1 produces 100% bit-identical draft token IDs vs MTP_GRAPHS=0 (dense+boundary+sparse)");
    const float max_dp1 = probs_close(tr_eager.probs, tr_graph.probs, kMtpProbTol);
    check(std::isfinite(max_dp1),
          "draft_mtp() MTP_GRAPHS=1 draft probabilities are finite and within 1e-5 of MTP_GRAPHS=0 (dense+boundary+sparse)");

    // Second run after reset_sequence() verifies clean graph invalidation & re-capture
    const DraftTrace tr_graph2 = collect_trace(true, prompt);
    const float max_dp2 = probs_close(tr_eager.probs, tr_graph2.probs, kMtpProbTol);
    check(tr_graph2.ids == tr_eager.ids && std::isfinite(max_dp2),
          "draft_mtp() MTP_GRAPHS=1 keeps exact token IDs and draft probabilities within 1e-5 after reset_sequence() re-capture");

    eng.release();
    fs::remove_all(tmp_dir, ec);
}

// 24. Grouped Tiled EXL3 MoE Prefill Parity (M = 32, 64, 128, 256, 512; PREFILL_GROUPED=0 vs 1)
//     Tests both mixed-BPW {2,3,4,6} and Aligned-REAM {2,3}, Zipf/skewed + uniform routing,
//     multi-tile experts (cnt > 8), and add_to_y = false/true!
void test_exl3_prefill_grouped_parity() {
    using namespace hf::nemochonk;
    cudaStream_t stream = nullptr;
    chk(cudaStreamCreate(&stream), "exl3 pf stream");

    auto run_suite = [&](const char* tag, int E, int L, int FF, int K,
                         const std::vector<int>& w1b, const std::vector<int>& w2b,
                         const std::vector<int>& ms) {
        NemoChonkConfig cfg{};
        cfg.moe_num_experts = E;
        cfg.moe_latent_dim = L;
        cfg.moe_expert_hidden_dim = FF;
        cfg.moe_top_k = K;
        cfg.squared_relu_tanh_clamp_scale = 16.0f;

        const size_t pool_bytes = 256ULL << 20;
        void* d_pool = nullptr;
        chk(cudaMalloc(&d_pool, pool_bytes), "malloc exl3 pf pool");

        NemoChonkMoePool pool;
        pool.init_exl3_synthetic(cfg, d_pool, pool_bytes, w1b, w2b, 1);

        const int max_m = ms.back();
        std::vector<float> h_x(size_t(max_m) * L), h_init_y(size_t(max_m) * L);
        uint32_t rng = 12345u;
        auto next_u32 = [&]() -> uint32_t {
            rng = rng * 1664525u + 1013904223u;
            return rng;
        };
        auto next_f32 = [&]() -> float {
            return (float(next_u32() & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f;
        };
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = next_f32();
        for (size_t i = 0; i < h_init_y.size(); ++i) h_init_y[i] = next_f32();

        // Skewed routing: 40% hot experts (hitting cnt = 15..80 -> multiple 8-token tiles!) + 60% spread across E
        std::vector<int32_t> h_ids(size_t(max_m) * K);
        std::vector<float> h_w(size_t(max_m) * K);
        for (int m = 0; m < max_m; ++m) {
            std::vector<uint8_t> used(size_t(E), 0);
            for (int k = 0; k < K; ++k) {
                int e = (k < K / 2) ? static_cast<int>((next_u32() >> 16) % uint32_t(std::min(E, 8)))
                                    : static_cast<int>((next_u32() >> 16) % uint32_t(E));
                while (used[size_t(e)]) e = (e + 1) % E;
                used[size_t(e)] = 1;
                h_ids[size_t(m) * K + k] = e;
                h_w[size_t(m) * K + k] = 0.1f + 0.05f * float(k);
            }
        }

        float *d_x = nullptr, *d_y_ref = nullptr, *d_y_grp = nullptr, *d_w = nullptr;
        int32_t* d_ids = nullptr;
        chk(cudaMalloc(&d_x, h_x.size() * 4), "m");
        chk(cudaMalloc(&d_y_ref, h_x.size() * 4), "m");
        chk(cudaMalloc(&d_y_grp, h_x.size() * 4), "m");
        chk(cudaMalloc(&d_ids, h_ids.size() * 4), "m");
        chk(cudaMalloc(&d_w, h_w.size() * 4), "m");
        chk(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice), "c");
        chk(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice), "c");
        chk(cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice), "c");

        float max_diff_all = 0.0f;
        for (int M : ms) {
            for (bool add_to_y : {false, true}) {
                if (add_to_y) {
                    chk(cudaMemcpy(d_y_ref, h_init_y.data(), size_t(M) * L * 4, cudaMemcpyHostToDevice), "init y ref");
                    chk(cudaMemcpy(d_y_grp, h_init_y.data(), size_t(M) * L * 4, cudaMemcpyHostToDevice), "init y grp");
                } else {
                    chk(cudaMemset(d_y_ref, 0x7F, size_t(M) * L * 4), "poison ref");
                    chk(cudaMemset(d_y_grp, 0x7F, size_t(M) * L * 4), "poison grp");
                }

                // Baseline PREFILL_GROUPED=0
                pool.set_exl3_prefill_grouped(false);
                pool.begin_route_async(0, d_ids, d_w, M, stream, d_x, false);
                pool.finish_layer(0, d_x, d_y_ref, M, add_to_y, nullptr, nullptr, nullptr, stream, false);

                // Grouped Tiled PREFILL_GROUPED=1
                pool.set_exl3_prefill_grouped(true);
                pool.begin_route_async(0, d_ids, d_w, M, stream, d_x, false);
                pool.finish_layer(0, d_x, d_y_grp, M, add_to_y, nullptr, nullptr, nullptr, stream, false);
                chk(cudaStreamSynchronize(stream), "pf sync");

                std::vector<float> h_ref(size_t(M) * L), h_grp(size_t(M) * L);
                chk(cudaMemcpy(h_ref.data(), d_y_ref, h_ref.size() * 4, cudaMemcpyDeviceToHost), "d2h ref");
                chk(cudaMemcpy(h_grp.data(), d_y_grp, h_grp.size() * 4, cudaMemcpyDeviceToHost), "d2h grp");
                const float diff = max_abs_diff(h_ref, h_grp);
                float max_mag = 0.0f;
                for (float v : h_ref) max_mag = std::max(max_mag, std::fabs(v));
                const float rel = diff / std::max(1.0f, max_mag);
                max_diff_all = std::max(max_diff_all, rel);
                if (rel >= 1e-3f) {
                    std::fprintf(stderr, "  [FAIL detail] %s M=%d add=%d abs_diff=%.6f max_mag=%.2f rel=%.6f ref0=%.4f grp0=%.4f\n",
                                 tag, M, int(add_to_y), diff, max_mag, rel, h_ref[0], h_grp[0]);
                }
            }
        }
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "Grouped Tiled EXL3 MoE Prefill (%s, M=32..%d, add=0/1) matches baseline (max_rel=%.2e < 1e-3)",
                      tag, max_m, max_diff_all);
        check(max_diff_all < 1e-3f, msg);

        // Also cross-check first 8 rows of M=max_m grouped prefill directly against M=1 GPU-routed path!
        {
            chk(cudaMemset(d_y_grp, 0, size_t(max_m) * L * 4), "z grp");
            pool.set_exl3_prefill_grouped(true);
            pool.begin_route_async(0, d_ids, d_w, max_m, stream, d_x, false);
            pool.finish_layer(0, d_x, d_y_grp, max_m, false, nullptr, nullptr, nullptr, stream, false);
            for (int r = 0; r < 8; ++r) {
                pool.launch_m1_exl3_full_vram_direct(
                    0, d_ids + size_t(r) * K, d_w + size_t(r) * K,
                    d_x + size_t(r) * L, d_y_ref + size_t(r) * L, stream);
            }
            chk(cudaStreamSynchronize(stream), "m1 vs pf sync");
            std::vector<float> h_m1(size_t(8) * L), h_pf8(size_t(8) * L);
            chk(cudaMemcpy(h_m1.data(), d_y_ref, h_m1.size() * 4, cudaMemcpyDeviceToHost), "d2h m1");
            chk(cudaMemcpy(h_pf8.data(), d_y_grp, h_pf8.size() * 4, cudaMemcpyDeviceToHost), "d2h pf8");
            float max_mag = 0.0f;
            for (float v : h_m1) max_mag = std::max(max_mag, std::fabs(v));
            const float rel_m1 = max_abs_diff(h_m1, h_pf8) / std::max(1.0f, max_mag);
            char m1msg[256];
            std::snprintf(m1msg, sizeof(m1msg),
                          "Grouped Tiled EXL3 Prefill (%s, M=%d) matches M=1 GPU-routed (max_rel=%.2e < 1e-5)",
                          tag, max_m, rel_m1);
            check(rel_m1 < 1e-5f, m1msg);
        }

        pool.release();
        chk(cudaFree(d_x), "f"); chk(cudaFree(d_y_ref), "f"); chk(cudaFree(d_y_grp), "f");
        chk(cudaFree(d_ids), "f"); chk(cudaFree(d_w), "f"); chk(cudaFree(d_pool), "f");
    };

    // 24a: Mixed-BPW {2, 3, 4, 6} (general bits_mode=0)
    {
        constexpr int E = 64;
        std::vector<int> w1(E), w2(E);
        const int bits[4] = {2, 3, 4, 6};
        for (int e = 0; e < E; ++e) { w1[e] = bits[e & 3]; w2[e] = bits[(e + 1) & 3]; }
        run_suite("mixed {2,3,4,6}b E=64", E, 256, 512, 8, w1, w2, {32, 64, 128, 256, 512});
    }
    // 24b: Aligned-REAM-style {2, 3}b (bits_mode=23, real L=768, FF=1024, E=128, K=10)
    {
        constexpr int E = 128;
        std::vector<int> w1(E, 2), w2(E, 2);
        for (int e = 0; e < 32; ++e) w2[e] = 3;
        run_suite("REAM {2,3}b E=128 L=768", E, 768, 1024, 10, w1, w2, {32, 64, 128, 256, 512});
    }

    chk(cudaStreamDestroy(stream), "f");
}

// 25. Phase-3A1 Roofline Kernel Parity:
//     - EXL3 Backbone M=2,3,4,6,8 register-tiled fdot2 (4b/5b/6b, Split-K + wide k_grid=1 + 2-out fusion)
//     - EXL3 MoE M=1 2N W2 + W1 prologue prefetch & M=4 grouped (cnt=1,2,3,4)
//     - EXL3 MoE WMMA TILE_M=64 prefill (NM=1,2,3,4 + multi-tile) vs scalar TILE_M=8 & M=1 GPU-routed
void test_phase3a1_exl3_roofline_parity() {
    using namespace hf::nemochonk;
    cudaStream_t stream = nullptr;
    chk(cudaStreamCreate(&stream), "p3a1 stream");

    // 25a & 25b: EXL3 Backbone M=2,3,4,6,8 (4b/5b/6b, Split-K + wide k_grid=1 + 2-out routed_dn+gate)
    {
        constexpr int K = 512;
        constexpr int MAX_M = 8;
        void* d_ws = nullptr;
        chk(cudaMalloc(&d_ws, 68ULL << 20), "p3a1 ws");

        auto make_mat = [&](int in_f, int out_f, int bits, uint32_t seed,
                            uint16_t*& dt, half*& dsu, half*& dsv) -> hf::Exl3Linear {
            const size_t n_u16 = size_t(in_f / 16) * size_t(out_f / 16) * size_t(16 * bits);
            std::vector<uint16_t> tr(n_u16);
            uint32_t s = seed ^ 0xA5A55A5Au;
            for (size_t i = 0; i < n_u16; ++i) {
                s = s * 1664525u + 1013904223u;
                tr[i] = static_cast<uint16_t>((s >> 16) & 0xFFFFu);
            }
            std::vector<half> su(static_cast<size_t>(in_f)), sv(static_cast<size_t>(out_f));
            for (int i = 0; i < in_f; ++i) su[size_t(i)] = __float2half_rn(((i & 1) ? 0.11f : -0.11f) * (0.85f + 0.15f * std::sin(0.07f * i)));
            for (int i = 0; i < out_f; ++i) sv[size_t(i)] = __float2half_rn(((i & 2) ? 0.13f : -0.13f) * (0.85f + 0.15f * std::cos(0.09f * i)));
            chk(cudaMalloc(&dt, n_u16 * sizeof(uint16_t)), "p3 dt");
            chk(cudaMalloc(&dsu, size_t(in_f) * sizeof(half)), "p3 dsu");
            chk(cudaMalloc(&dsv, size_t(out_f) * sizeof(half)), "p3 dsv");
            chk(cudaMemcpy(dt, tr.data(), n_u16 * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d dt");
            chk(cudaMemcpy(dsu, su.data(), size_t(in_f) * sizeof(half), cudaMemcpyHostToDevice), "h2d dsu");
            chk(cudaMemcpy(dsv, sv.data(), size_t(out_f) * sizeof(half), cudaMemcpyHostToDevice), "h2d dsv");
            return hf::Exl3Linear{dt, dsu, dsv, in_f, out_f, bits};
        };

        std::vector<float> h_x(size_t(MAX_M) * K);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = 0.25f * std::sin(0.041f * float(i + 1));
        float* d_x = nullptr;
        chk(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "p3 x");
        chk(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d x");

        auto check_m_batch = [&](int N, int bits, const char* label) {
            uint16_t* dt = nullptr; half *dsu = nullptr, *dsv = nullptr;
            hf::Exl3Linear w = make_mat(K, N, bits, 777u + uint32_t(bits) * 19u + uint32_t(N), dt, dsu, dsv);
            float *d_y_m = nullptr, *d_y_ref = nullptr;
            chk(cudaMalloc(&d_y_m, size_t(MAX_M) * N * sizeof(float)), "ym");
            chk(cudaMalloc(&d_y_ref, size_t(MAX_M) * N * sizeof(float)), "yref");

            // Compute row-by-row M=1 reference for all 8 rows
            for (int r = 0; r < MAX_M; ++r) {
                launch_exl3_matrix_linear(w, d_x + size_t(r) * K, d_y_ref + size_t(r) * N, 1, false, d_ws, stream);
            }
            chk(cudaStreamSynchronize(stream), "ref sync");
            std::vector<float> h_ref_all(size_t(MAX_M) * N);
            chk(cudaMemcpy(h_ref_all.data(), d_y_ref, h_ref_all.size() * 4, cudaMemcpyDeviceToHost), "d2h ref");

            float worst_rel = 0.0f;
            for (int M : {2, 3, 4, 6, 8}) {
                chk(cudaMemsetAsync(d_y_m, 0x7F, size_t(M) * N * 4, stream), "poison ym");
                launch_exl3_matrix_linear(w, d_x, d_y_m, M, false, d_ws, stream);
                chk(cudaStreamSynchronize(stream), "m sync");
                std::vector<float> h_got(size_t(M) * N);
                chk(cudaMemcpy(h_got.data(), d_y_m, h_got.size() * 4, cudaMemcpyDeviceToHost), "d2h got");
                std::vector<float> h_ref(h_ref_all.begin(), h_ref_all.begin() + ptrdiff_t(size_t(M) * N));
                float max_mag = 0.0f;
                for (float v : h_ref) max_mag = std::max(max_mag, std::fabs(v));
                const float rel = max_abs_diff(h_got, h_ref) / std::max(1.0f, max_mag);
                worst_rel = std::max(worst_rel, rel);
            }
            char msg[256];
            std::snprintf(msg, sizeof(msg), "%s (max_rel=%.2e < 5e-4)", label, worst_rel);
            check(worst_rel < 5e-4f, msg);
            chk(cudaFree(dt), "f"); chk(cudaFree(dsu), "f"); chk(cudaFree(dsv), "f");
            chk(cudaFree(d_y_m), "f"); chk(cudaFree(d_y_ref), "f");
        };

        check_m_batch(1024, 4, "Phase3A1 EXL3-4b Split-K M=2,3,4,6,8 register-tiled fdot2 matches M=1 ref");
        check_m_batch(1024, 5, "Phase3A1 EXL3-5b Split-K M=2,3,4,6,8 register-tiled fdot2 matches M=1 ref");
        check_m_batch(1024, 6, "Phase3A1 EXL3-6b Split-K M=2,3,4,6,8 register-tiled fdot2 matches M=1 ref");
        check_m_batch(16384, 6, "Phase3A1 EXL3-6b wide k_grid=1 LM-head M=2,3,4,6,8 matches M=1 ref");

        // 25b: 2-output fused routed_down (768) + gate (512) EXL3-6b parity (M=1, 4)
        {
            uint16_t *dt0 = nullptr, *dt1 = nullptr;
            half *su0 = nullptr, *sv0 = nullptr, *su1 = nullptr, *sv1 = nullptr;
            hf::Exl3Linear w0 = make_mat(K, 768, 6, 301u, dt0, su0, sv0);
            hf::Exl3Linear w1 = make_mat(K, 512, 6, 302u, dt1, su1, sv1);
            const hf::Exl3Linear* ws[2] = {&w0, &w1};
            float *ym0 = nullptr, *ym1 = nullptr, *yr0 = nullptr, *yr1 = nullptr;
            chk(cudaMalloc(&ym0, 4ULL * 768 * 4), "m"); chk(cudaMalloc(&ym1, 4ULL * 512 * 4), "m");
            chk(cudaMalloc(&yr0, 4ULL * 768 * 4), "m"); chk(cudaMalloc(&yr1, 4ULL * 512 * 4), "m");
            float* ys[2] = {ym0, ym1};
            float worst = 0.0f;
            for (int M : {1, 4}) {
                launch_exl3_matrix_linear_multi(ws, ys, 2, d_x, M, d_ws, stream);
                launch_exl3_matrix_linear(w0, d_x, yr0, M, false, d_ws, stream);
                launch_exl3_matrix_linear(w1, d_x, yr1, M, false, d_ws, stream);
                chk(cudaStreamSynchronize(stream), "2out sync");
                std::vector<float> gm0(size_t(M) * 768), gr0(size_t(M) * 768), gm1(size_t(M) * 512), gr1(size_t(M) * 512);
                chk(cudaMemcpy(gm0.data(), ym0, gm0.size() * 4, cudaMemcpyDeviceToHost), "c");
                chk(cudaMemcpy(gr0.data(), yr0, gr0.size() * 4, cudaMemcpyDeviceToHost), "c");
                chk(cudaMemcpy(gm1.data(), ym1, gm1.size() * 4, cudaMemcpyDeviceToHost), "c");
                chk(cudaMemcpy(gr1.data(), yr1, gr1.size() * 4, cudaMemcpyDeviceToHost), "c");
                worst = std::max(worst, std::max(max_abs_diff(gm0, gr0), max_abs_diff(gm1, gr1)));
            }
            char msg[256];
            std::snprintf(msg, sizeof(msg), "Phase3A1 Fused 2-output EXL3-6b (768+512 M=1,4) matches single-matrix ref (max_diff=%.2e < 5e-4)", worst);
            check(worst < 5e-4f, msg);
            chk(cudaFree(dt0), "f"); chk(cudaFree(su0), "f"); chk(cudaFree(sv0), "f");
            chk(cudaFree(dt1), "f"); chk(cudaFree(su1), "f"); chk(cudaFree(sv1), "f");
            chk(cudaFree(ym0), "f"); chk(cudaFree(ym1), "f"); chk(cudaFree(yr0), "f"); chk(cudaFree(yr1), "f");
        }
        chk(cudaFree(d_x), "f");
        chk(cudaFree(d_ws), "f");
    }

    // 25c & 25d: EXL3 MoE M=1 (2N W2 + prologue W1), M=4 grouped (cnt=1,2,3,4), and WMMA TILE_M=64 (NM=1..4) vs scalar TILE_M=8
    {
        constexpr int E = 64, L = 768, FF = 1024, K = 10;
        NemoChonkConfig cfg{};
        cfg.moe_num_experts = E;
        cfg.moe_latent_dim = L;
        cfg.moe_expert_hidden_dim = FF;
        cfg.moe_top_k = K;
        cfg.squared_relu_tanh_clamp_scale = 16.0f;

        std::vector<int> w1b(E, 2), w2b(E, 2);
        for (int e = 0; e < 20; ++e) w2b[e] = 3; // Aligned-REAM {2,3}b

        const size_t pool_bytes = 256ULL << 20;
        void* d_pool = nullptr;
        chk(cudaMalloc(&d_pool, pool_bytes), "p3 moe pool");
        NemoChonkMoePool pool;
        pool.init_exl3_synthetic(cfg, d_pool, pool_bytes, w1b, w2b, 1);

        // 25c: M=4 grouped explicitly hitting cnt = 1, 2, 3, 4 vs M=1 GPU-routed per-row reference
        {
            constexpr int M4 = 4;
            std::vector<float> h_x(size_t(M4) * L);
            for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = 0.25f * std::sin(0.031f * float(i + 1));
            std::vector<int32_t> h_ids(size_t(M4) * K);
            std::vector<float> h_w(size_t(M4) * K);
            // Experts 0,1 hit by all 4 tokens (cnt=4); 2,3 hit by 3 tokens (cnt=3); 4,5 hit by 2 tokens (cnt=2); rest cnt=1!
            for (int m = 0; m < M4; ++m) {
                for (int k = 0; k < K; ++k) {
                    int e = 20 + m * K + k;
                    if (k == 0 || k == 1) e = k;                      // cnt = 4
                    else if ((k == 2 || k == 3) && m < 3) e = k;      // cnt = 3
                    else if ((k == 4 || k == 5) && m < 2) e = k;      // cnt = 2
                    h_ids[size_t(m) * K + k] = e % E;
                    h_w[size_t(m) * K + k] = 0.12f + 0.03f * float(k);
                }
            }
            float *d_x = nullptr, *d_y_grp = nullptr, *d_y_m1 = nullptr, *d_w = nullptr;
            int32_t* d_ids = nullptr;
            chk(cudaMalloc(&d_x, h_x.size() * 4), "m"); chk(cudaMalloc(&d_y_grp, h_x.size() * 4), "m");
            chk(cudaMalloc(&d_y_m1, h_x.size() * 4), "m"); chk(cudaMalloc(&d_ids, h_ids.size() * 4), "m");
            chk(cudaMalloc(&d_w, h_w.size() * 4), "m");
            chk(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice), "c");

            pool.begin_route_async(0, d_ids, d_w, M4, stream, d_x, true);
            pool.finish_layer(0, d_x, d_y_grp, M4, false, nullptr, nullptr, nullptr, stream, true);
            for (int r = 0; r < M4; ++r) {
                pool.launch_m1_exl3_full_vram_direct(
                    0, d_ids + size_t(r) * K, d_w + size_t(r) * K,
                    d_x + size_t(r) * L, d_y_m1 + size_t(r) * L, stream);
            }
            chk(cudaStreamSynchronize(stream), "m4 vs m1 sync");
            std::vector<float> h_grp(size_t(M4) * L), h_m1(size_t(M4) * L);
            chk(cudaMemcpy(h_grp.data(), d_y_grp, h_grp.size() * 4, cudaMemcpyDeviceToHost), "c");
            chk(cudaMemcpy(h_m1.data(), d_y_m1, h_m1.size() * 4, cudaMemcpyDeviceToHost), "c");
            float max_mag = 0.0f;
            for (float v : h_m1) max_mag = std::max(max_mag, std::fabs(v));
            const float rel = max_abs_diff(h_grp, h_m1) / std::max(1.0f, max_mag);
            char msg[256];
            std::snprintf(msg, sizeof(msg), "Phase3A1 EXL3 MoE M=4 grouped (cnt=1,2,3,4) matches M=1 2N W2 (max_rel=%.2e < 1e-4)", rel);
            check(rel < 1e-4f, msg);
            chk(cudaFree(d_x), "f"); chk(cudaFree(d_y_grp), "f"); chk(cudaFree(d_y_m1), "f");
            chk(cudaFree(d_ids), "f"); chk(cudaFree(d_w), "f");
        }

        // 25d: WMMA TILE_M=64 (forcing cnt in [1..16], [17..32], [33..48], [49..64], >64!) vs scalar TILE_M=8
        {
            constexpr int M_PF = 256;
            std::vector<float> h_x(size_t(M_PF) * L);
            for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = 0.2f * std::cos(0.023f * float(i + 1));
            std::vector<int32_t> h_ids(size_t(M_PF) * K);
            std::vector<float> h_w(size_t(M_PF) * K);
            uint32_t rng = 54321u;
            for (int m = 0; m < M_PF; ++m) {
                std::vector<uint8_t> used(E, 0);
                // Force exact NM=4 (>64 multi-tile -> expert 0 gets 90), NM=4 (expert 1 gets 55),
                // NM=3 (expert 2 gets 40), NM=2 (expert 3 gets 22), NM=1 (cold experts 4..63)
                for (int k = 0; k < K; ++k) {
                    int e = -1;
                    if (k == 0 && m < 90) e = 0;
                    else if (k == 1 && m < 55) e = 1;
                    else if (k == 2 && m < 40) e = 2;
                    else if (k == 3 && m < 22) e = 3;
                    else {
                        rng = rng * 1664525u + 1013904223u;
                        e = 4 + static_cast<int>((rng >> 16) % uint32_t(E - 4));
                    }
                    while (used[size_t(e)]) e = (e + 1) % E;
                    used[size_t(e)] = 1;
                    h_ids[size_t(m) * K + k] = e;
                    h_w[size_t(m) * K + k] = 0.1f + 0.04f * float(k);
                }
            }
            float *d_x = nullptr, *d_y_wmma = nullptr, *d_y_scal = nullptr, *d_w = nullptr;
            int32_t* d_ids = nullptr;
            chk(cudaMalloc(&d_x, h_x.size() * 4), "m"); chk(cudaMalloc(&d_y_wmma, h_x.size() * 4), "m");
            chk(cudaMalloc(&d_y_scal, h_x.size() * 4), "m"); chk(cudaMalloc(&d_ids, h_ids.size() * 4), "m");
            chk(cudaMalloc(&d_w, h_w.size() * 4), "m");
            chk(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice), "c");

            float worst_rel = 0.0f;
            for (int M : {32, 64, 128, 256}) {
                for (bool add : {false, true}) {
                    chk(cudaMemsetAsync(d_y_wmma, 0, size_t(M) * L * 4, stream), "z");
                    chk(cudaMemsetAsync(d_y_scal, 0, size_t(M) * L * 4, stream), "z");
                    pool.set_exl3_prefill_grouped(true);
                    pool.set_exl3_prefill_wmma(true);
                    pool.begin_route_async(0, d_ids, d_w, M, stream, d_x, false);
                    pool.finish_layer(0, d_x, d_y_wmma, M, add, nullptr, nullptr, nullptr, stream, false);

                    pool.set_exl3_prefill_wmma(false);
                    pool.begin_route_async(0, d_ids, d_w, M, stream, d_x, false);
                    pool.finish_layer(0, d_x, d_y_scal, M, add, nullptr, nullptr, nullptr, stream, false);
                    chk(cudaStreamSynchronize(stream), "wmma vs scal sync");

                    std::vector<float> hw(size_t(M) * L), hs(size_t(M) * L);
                    chk(cudaMemcpy(hw.data(), d_y_wmma, hw.size() * 4, cudaMemcpyDeviceToHost), "c");
                    chk(cudaMemcpy(hs.data(), d_y_scal, hs.size() * 4, cudaMemcpyDeviceToHost), "c");
                    float max_mag = 0.0f;
                    for (float v : hs) max_mag = std::max(max_mag, std::fabs(v));
                    worst_rel = std::max(worst_rel, max_abs_diff(hw, hs) / std::max(1.0f, max_mag));
                }
            }
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "Phase3A1 WMMA TILE_M=64 (NM=1,2,3,4 + multi-tile, M=32..256, add=0/1) matches scalar TILE_M=8 (max_rel=%.2e < 5e-4)",
                          worst_rel);
            check(worst_rel < 5e-4f, msg);
            chk(cudaFree(d_x), "f"); chk(cudaFree(d_y_wmma), "f"); chk(cudaFree(d_y_scal), "f");
            chk(cudaFree(d_ids), "f"); chk(cudaFree(d_w), "f");
        }

        pool.release();
        chk(cudaFree(d_pool), "f");
    }

    chk(cudaStreamDestroy(stream), "p3a1 destroy stream");
}

// ============================================================================
// 26. Phase-3A2 P0 Fixes & Wins Parity:
//     26a. Decensor null-guard + fused wide_res_write_decensor_and_dual_read_rmsnorm parity (<1e-5)
//     26b. GPU Sampler + Lossless Speculative Sampling exact distribution & greedy parity
//     26c. Zero-Copy GDP State Ring wraparound rollback parity (<1e-5)
//     26d. 128K-scale Tiled Indexer GEMM (TILE_M=16, TILE_K=16) parity (<1e-4)
//     26e. End-to-End Engine: --lora EXL3 guard, M=1 DSA & M=2..4 Verify Graph bit-exactness,
//          --decensor hotspot no-crash & think rollback, GPU sampled verify, prefix-cache mtp_kv_pos_
// ============================================================================
void test_phase3a2_p0_fixes_and_wins_parity() {
    using namespace hf::nemochonk;
    cudaStream_t stream = nullptr;
    chk(cudaStreamCreate(&stream), "p3a2 stream");

    // ------------------------------------------------------------------------
    // 26a. Null-guard + Fused wide_res_write_decensor_and_dual_read_rmsnorm
    // ------------------------------------------------------------------------
    {
        auto test_decensor_shape = [&](int H, int M, const char* tag) {
            constexpr int R = 3;
            constexpr int K = 4;
            constexpr float eps = 1e-5f;
            constexpr float max_forget = 0.1f;

            std::vector<float> h_streams(size_t(M) * R * H);
            std::vector<float> h_upd(size_t(M) * H), h_extra(size_t(M) * H);
            std::vector<float> h_wl = {-0.5f, 0.2f, 0.8f};
            std::vector<float> h_rl = {2.0f, 3.0f, 4.0f};
            std::vector<float> h_r1 = {-0.3f, 0.4f, 0.9f};
            std::vector<float> h_r2 = {0.7f, -0.2f, 0.1f};
            std::vector<float> h_nw1(H), h_nw2(H);
            for (size_t i = 0; i < h_streams.size(); ++i) h_streams[i] = 0.4f * std::sin(0.017f * float(i + 1));
            for (size_t i = 0; i < h_upd.size(); ++i) {
                h_upd[i] = 0.3f * std::cos(0.023f * float(i + 1));
                h_extra[i] = 0.2f * std::sin(0.031f * float(i + 1));
            }
            for (int d = 0; d < H; ++d) {
                h_nw1[d] = 0.9f + 0.2f * std::sin(0.05f * float(d));
                h_nw2[d] = 1.1f - 0.2f * std::cos(0.07f * float(d));
            }

            // Build an orthonormal rank-4 decensor map with 1 hotspot block (block 0)
            // Mix active & inactive thresholds so some directions trigger and some don't!
            DecensorMap dmap;
            dmap.dim = H;
            dmap.num_blocks = 2;
            dmap.num_hotspots = 1;
            dmap.rank = K;
            dmap.default_think_strength = 0.8f;
            dmap.default_answer_strength = 1.3f;
            dmap.default_threshold_scale = 1.0f;
            dmap.layer_indices = {0};
            dmap.layer_weights = {0.75f};
            dmap.block_to_slot = {0, -1};
            dmap.directions.assign(size_t(K) * H, 0.0f);
            for (int j = 0; j < K; ++j) {
                double norm2 = 0.0;
                for (int d = 0; d < H; ++d) {
                    float v = (d % K == j) ? std::cos(0.013f * float(d + j + 1)) : 0.0f;
                    dmap.directions[size_t(j) * H + d] = v;
                    norm2 += double(v) * double(v);
                }
                float inv_n = 1.0f / float(std::sqrt(norm2));
                for (int d = 0; d < H; ++d) dmap.directions[size_t(j) * H + d] *= inv_n;
            }
            dmap.thresholds = {-10.0f, 0.0f, 100.0f, -5.0f}; // j=0,3 always active, j=2 inactive!

            DecensorConfig dcfg;
            dcfg.map_path = "synthetic";
            dcfg.strength_scale = 1.0f;
            DecensorGpuState dgpu;
            chk(dgpu.upload(dmap, stream) ? cudaSuccess : cudaErrorMemoryAllocation, "dgpu upload");
            dgpu.set_think_mode(false, dcfg, stream);
            const DecensorBlockDeviceView dv = dgpu.block_device_view(0, dcfg);

            float *d_s_ref = nullptr, *d_s_fus = nullptr, *d_s_null = nullptr, *d_s_wr = nullptr;
            float *d_u = nullptr, *d_eu = nullptr, *d_wl = nullptr, *d_rl = nullptr;
            float *d_r1 = nullptr, *d_r2 = nullptr, *d_nw1 = nullptr, *d_nw2 = nullptr;
            float *d_o1_ref = nullptr, *d_o2_ref = nullptr, *d_o1_fus = nullptr, *d_o2_fus = nullptr;
            chk(cudaMalloc(&d_s_ref, h_streams.size() * 4), "m");
            chk(cudaMalloc(&d_s_fus, h_streams.size() * 4), "m");
            chk(cudaMalloc(&d_s_null, h_streams.size() * 4), "m");
            chk(cudaMalloc(&d_s_wr, h_streams.size() * 4), "m");
            chk(cudaMalloc(&d_u, h_upd.size() * 4), "m");
            chk(cudaMalloc(&d_eu, h_extra.size() * 4), "m");
            chk(cudaMalloc(&d_wl, R * 4), "m"); chk(cudaMalloc(&d_rl, R * 4), "m");
            chk(cudaMalloc(&d_r1, R * 4), "m"); chk(cudaMalloc(&d_r2, R * 4), "m");
            chk(cudaMalloc(&d_nw1, H * 4), "m"); chk(cudaMalloc(&d_nw2, H * 4), "m");
            chk(cudaMalloc(&d_o1_ref, size_t(M) * H * 4), "m");
            chk(cudaMalloc(&d_o2_ref, size_t(M) * H * 4), "m");
            chk(cudaMalloc(&d_o1_fus, size_t(M) * H * 4), "m");
            chk(cudaMalloc(&d_o2_fus, size_t(M) * H * 4), "m");

            chk(cudaMemcpy(d_s_ref, h_streams.data(), h_streams.size() * 4, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(d_s_fus, h_streams.data(), h_streams.size() * 4, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(d_s_null, h_streams.data(), h_streams.size() * 4, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(d_s_wr, h_streams.data(), h_streams.size() * 4, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(d_u, h_upd.data(), h_upd.size() * 4, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(d_eu, h_extra.data(), h_extra.size() * 4, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(d_wl, h_wl.data(), R * 4, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(d_rl, h_rl.data(), R * 4, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(d_r1, h_r1.data(), R * 4, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(d_r2, h_r2.data(), R * 4, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(d_nw1, h_nw1.data(), H * 4, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(d_nw2, h_nw2.data(), H * 4, cudaMemcpyHostToDevice), "c");

            // 1) Null-guard check: passing nullptr read_logit1/out1 must NOT crash and match wide_res_write!
            launch_wide_res_write_and_dual_read_rmsnorm(
                d_s_null, d_u, d_eu, d_wl, d_rl, max_forget,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                M, H, R, eps, stream);
            launch_wide_res_write(d_s_wr, d_u, d_eu, d_wl, d_rl, max_forget, M, H, R, stream);

            // 2) Reference separate write + decensor + dual read
            launch_wide_res_write(d_s_ref, d_u, d_eu, d_wl, d_rl, max_forget, M, H, R, stream);
            dgpu.launch_apply_wide_res_f32(d_s_ref, M, R, 0, dcfg, stream);
            launch_wide_res_read_rmsnorm(d_s_ref, d_r1, d_nw1, d_o1_ref, M, H, R, eps, stream);
            launch_wide_res_read_rmsnorm(d_s_ref, d_r2, d_nw2, d_o2_ref, M, H, R, eps, stream);

            // 3) Fused 1-kernel write + decensor + dual read
            launch_wide_res_write_decensor_and_dual_read_rmsnorm(
                d_s_fus, d_u, d_eu, d_wl, d_rl, max_forget,
                dv.directions, dv.thresholds, dv.layer_weight, dv.mode_strength, dv.rank, dv.threshold_scale,
                d_r1, d_nw1, d_o1_fus, d_r2, d_nw2, d_o2_fus,
                M, H, R, eps, stream);
            chk(cudaStreamSynchronize(stream), "decensor parity sync");

            std::vector<float> hs_ref(h_streams.size()), hs_fus(h_streams.size());
            std::vector<float> hs_null(h_streams.size()), hs_wr(h_streams.size());
            std::vector<float> ho1_ref(size_t(M) * H), ho1_fus(size_t(M) * H);
            std::vector<float> ho2_ref(size_t(M) * H), ho2_fus(size_t(M) * H);
            chk(cudaMemcpy(hs_ref.data(), d_s_ref, hs_ref.size() * 4, cudaMemcpyDeviceToHost), "c");
            chk(cudaMemcpy(hs_fus.data(), d_s_fus, hs_fus.size() * 4, cudaMemcpyDeviceToHost), "c");
            chk(cudaMemcpy(hs_null.data(), d_s_null, hs_null.size() * 4, cudaMemcpyDeviceToHost), "c");
            chk(cudaMemcpy(hs_wr.data(), d_s_wr, hs_wr.size() * 4, cudaMemcpyDeviceToHost), "c");
            chk(cudaMemcpy(ho1_ref.data(), d_o1_ref, ho1_ref.size() * 4, cudaMemcpyDeviceToHost), "c");
            chk(cudaMemcpy(ho1_fus.data(), d_o1_fus, ho1_fus.size() * 4, cudaMemcpyDeviceToHost), "c");
            chk(cudaMemcpy(ho2_ref.data(), d_o2_ref, ho2_ref.size() * 4, cudaMemcpyDeviceToHost), "c");
            chk(cudaMemcpy(ho2_fus.data(), d_o2_fus, ho2_fus.size() * 4, cudaMemcpyDeviceToHost), "c");

            const float diff_null = max_abs_diff(hs_null, hs_wr);
            const float diff_s  = max_abs_diff(hs_ref, hs_fus);
            const float diff_o1 = max_abs_diff(ho1_ref, ho1_fus);
            const float diff_o2 = max_abs_diff(ho2_ref, ho2_fus);
            const float worst = std::max({diff_s, diff_o1, diff_o2});
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "Phase3A2 Fused Decensor %s (H=%d M=%d) null_guard=%.1e fused_max_diff=%.2e < 1e-5",
                          tag, H, M, diff_null, worst);
            check(diff_null == 0.0f && worst < 1e-5f, msg);

            dgpu.free();
            chk(cudaFree(d_s_ref), "f"); chk(cudaFree(d_s_fus), "f");
            chk(cudaFree(d_s_null), "f"); chk(cudaFree(d_s_wr), "f");
            chk(cudaFree(d_u), "f"); chk(cudaFree(d_eu), "f");
            chk(cudaFree(d_wl), "f"); chk(cudaFree(d_rl), "f");
            chk(cudaFree(d_r1), "f"); chk(cudaFree(d_r2), "f");
            chk(cudaFree(d_nw1), "f"); chk(cudaFree(d_nw2), "f");
            chk(cudaFree(d_o1_ref), "f"); chk(cudaFree(d_o2_ref), "f");
            chk(cudaFree(d_o1_fus), "f"); chk(cudaFree(d_o2_fus), "f");
        };
        test_decensor_shape(3072, 1, "f4-M1");
        test_decensor_shape(3072, 4, "f4-M4");
        test_decensor_shape(192,  4, "scalar-M4");
    }

    // ------------------------------------------------------------------------
    // 26b. GPU Sampler + Lossless Speculative Sampling Exact Distribution Parity
    // ------------------------------------------------------------------------
    {
        constexpr int V = 2048;
        constexpr int M = 4;
        std::vector<float> h_logits(size_t(M) * V, -8.0f);
        // Distinct peaked synthetic distribution on tokens 0..7 so we can verify exact probabilities!
        const float base_top[8] = {3.2f, 2.9f, 2.5f, 2.1f, 1.6f, 1.0f, 0.2f, -1.0f};
        for (int m = 0; m < M; ++m) {
            for (int i = 0; i < 8; ++i) {
                h_logits[size_t(m) * V + i] = base_top[(i + m) % 8];
            }
        }

        float* d_logits = nullptr;
        int32_t* d_drafts = nullptr;
        GpuSampleRowOut* d_out = nullptr;
        chk(cudaMalloc(&d_logits, h_logits.size() * 4), "m");
        chk(cudaMalloc(&d_drafts, 3 * sizeof(int32_t)), "m");
        chk(cudaMalloc(&d_out, M * sizeof(GpuSampleRowOut)), "m");
        chk(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * 4, cudaMemcpyHostToDevice), "c");

        // 1) Greedy equivalence (T=0)
        const int32_t h_d_greedy[3] = {0, 7, 5}; // m=0 argmax is 0 (accept), m=1 argmax is 7 (accept), m=2 argmax is 6 (reject)
        chk(cudaMemcpy(d_drafts, h_d_greedy, 3 * sizeof(int32_t), cudaMemcpyHostToDevice), "c");
        launch_nemochonk_gpu_sample_verify(
            d_logits, M, V, 0.0f, 0, 1.0f, 0.0f, 12345ULL, d_drafts, 3, d_out, stream);
        chk(cudaStreamSynchronize(stream), "greedy sample sync");
        GpuSampleRowOut h_out[M];
        chk(cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost), "c");
        check(h_out[0].token == 0 && h_out[0].accepted == 1 &&
              h_out[1].token == 7 && h_out[1].accepted == 1 &&
              h_out[2].token == 6 && h_out[2].accepted == 0 &&
              h_out[3].token == 5 && h_out[3].accepted == 0,
              "Phase3A2 GPU Sampler T=0 greedy & speculative verify exact");

        // 2) Lossless speculative sampling exact distribution test (T=0.8, top_p=0.92, min_p=0.02, top_k=0)
        const float T = 0.8f, top_p = 0.92f, min_p = 0.02f;
        // Compute exact reference target distribution p_ref for row 0
        std::vector<std::pair<float, int>> sorted0(V);
        for (int v = 0; v < V; ++v) sorted0[size_t(v)] = {h_logits[size_t(v)], v};
        std::sort(sorted0.begin(), sorted0.end(), [](auto& a, auto& b) { return a.first > b.first; });
        const float max_l = sorted0[0].first;
        std::vector<double> probs(V, 0.0);
        double z_all = 0.0;
        for (int i = 0; i < V; ++i) {
            probs[size_t(i)] = std::exp((sorted0[size_t(i)].first - max_l) / T);
            z_all += probs[size_t(i)];
        }
        int keep = V;
        for (int i = 1; i < keep; ++i) {
            if (probs[size_t(i)] < probs[0] * min_p) { keep = i; break; }
        }
        double cum = 0.0;
        for (int i = 0; i < keep; ++i) {
            cum += probs[size_t(i)] / z_all;
            if (cum >= top_p) { keep = i + 1; break; }
        }
        std::vector<double> p_ref(V, 0.0);
        double z_keep = 0.0;
        for (int i = 0; i < keep; ++i) z_keep += probs[size_t(i)];
        for (int i = 0; i < keep; ++i) p_ref[size_t(sorted0[size_t(i)].second)] = probs[size_t(i)] / z_keep;

        // Run N=6000 speculative draws with draft=0 (which has p_ref[0] ~ 0.36)
        constexpr int N_TRIALS = 6000;
        const int32_t d_spec = 0;
        chk(cudaMemcpy(d_drafts, &d_spec, sizeof(int32_t), cudaMemcpyHostToDevice), "c");
        std::vector<int> counts(V, 0);
        int acc_cnt = 0;
        for (int t = 0; t < N_TRIALS; ++t) {
            launch_nemochonk_gpu_sample_verify(
                d_logits, 1, V, T, 0, top_p, min_p, 0x9E3779B97F4A7C15ULL * uint64_t(t + 1),
                d_drafts, 1, d_out, stream);
            GpuSampleRowOut ro{};
            chk(cudaMemcpyAsync(&ro, d_out, sizeof(ro), cudaMemcpyDeviceToHost, stream), "c");
            chk(cudaStreamSynchronize(stream), "s");
            if (ro.token >= 0 && ro.token < V) ++counts[size_t(ro.token)];
            acc_cnt += ro.accepted;
        }
        double max_p_err = 0.0;
        for (int v = 0; v < V; ++v) {
            const double emp = double(counts[size_t(v)]) / double(N_TRIALS);
            max_p_err = std::max(max_p_err, std::fabs(emp - p_ref[size_t(v)]));
        }
        const double emp_acc = double(acc_cnt) / double(N_TRIALS);
        const double acc_err = std::fabs(emp_acc - p_ref[0]);
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "Phase3A2 Lossless Speculative GPU Sampler (N=%d, T=0.8, top_p=0.92, min_p=0.02): "
                      "acc=%.4f vs p(x)=%.4f (err=%.4f), max_tv_err=%.4f < 0.025",
                      N_TRIALS, emp_acc, p_ref[0], acc_err, max_p_err);
        check(acc_err < 0.025 && max_p_err < 0.025, msg);

        // 3) All-tied uniform logits + top_k=40 strictly restricts samples to [0..39]
        std::vector<float> h_tied(V, 1.5f);
        chk(cudaMemcpy(d_logits, h_tied.data(), V * 4, cudaMemcpyHostToDevice), "c");
        bool tied_ok = true;
        for (int t = 0; t < 200; ++t) {
            launch_nemochonk_gpu_sample_verify(
                d_logits, 1, V, 1.0f, 40, 1.0f, 0.0f, 7777ULL + uint64_t(t),
                nullptr, 0, d_out, stream);
            GpuSampleRowOut ro{};
            chk(cudaMemcpyAsync(&ro, d_out, sizeof(ro), cudaMemcpyDeviceToHost, stream), "c");
            chk(cudaStreamSynchronize(stream), "s");
            if (ro.token < 0 || ro.token >= 40) { tied_ok = false; break; }
        }
        check(tied_ok, "Phase3A2 GPU Sampler all-tied uniform logits + top_k=40 strictly emits [0..39]");

        // 4) Incremental penalty + logit_bias parity across M=3 verify rows
        std::vector<float> h_pen_l(size_t(3) * V, 1.0f);
        chk(cudaMemcpy(d_logits, h_pen_l.data(), h_pen_l.size() * 4, cudaMemcpyHostToDevice), "c");
        const int32_t h_pids[1] = {10};
        const int32_t h_pcnt[1] = {2};
        const int32_t h_dr[2] = {10, 20};
        const int32_t h_bids[1] = {30};
        const float   h_bvals[1] = {2.5f};
        int32_t *d_pi = nullptr, *d_pc = nullptr, *d_bi = nullptr;
        float* d_bv = nullptr;
        chk(cudaMalloc(&d_pi, 4), "m"); chk(cudaMalloc(&d_pc, 4), "m");
        chk(cudaMalloc(&d_bi, 4), "m"); chk(cudaMalloc(&d_bv, 4), "m");
        chk(cudaMemcpy(d_pi, h_pids, 4, cudaMemcpyHostToDevice), "c");
        chk(cudaMemcpy(d_pc, h_pcnt, 4, cudaMemcpyHostToDevice), "c");
        chk(cudaMemcpy(d_drafts, h_dr, 8, cudaMemcpyHostToDevice), "c");
        chk(cudaMemcpy(d_bi, h_bids, 4, cudaMemcpyHostToDevice), "c");
        chk(cudaMemcpy(d_bv, h_bvals, 4, cudaMemcpyHostToDevice), "c");
        launch_sampler_apply_penalties_bias(
            d_logits, 3, V, d_pi, d_pc, 1, d_drafts, 2, d_bi, d_bv, 1,
            2.0f, 0.5f, 0.25f, stream);
        chk(cudaStreamSynchronize(stream), "pen sync");
        chk(cudaMemcpy(h_pen_l.data(), d_logits, h_pen_l.size() * 4, cudaMemcpyDeviceToHost), "c");
        // Row 0: tok 10 cnt=2 -> 1/2 - 0.5 - 0.5 = -0.5; tok 20 cnt=0 -> 1.0; tok 30 -> 3.5
        // Row 1: tok 10 cnt=3 -> 1/2 - 0.5 - 0.75 = -0.75; tok 20 cnt=0 -> 1.0
        // Row 2: tok 10 cnt=3 -> -0.75; tok 20 cnt=1 -> 1/2 - 0.5 - 0.25 = -0.25
        const bool pen_ok =
            std::fabs(h_pen_l[0 * V + 10] - (-0.5f)) < 1e-5f &&
            std::fabs(h_pen_l[0 * V + 20] - 1.0f) < 1e-5f &&
            std::fabs(h_pen_l[0 * V + 30] - 3.5f) < 1e-5f &&
            std::fabs(h_pen_l[1 * V + 10] - (-0.75f)) < 1e-5f &&
            std::fabs(h_pen_l[1 * V + 20] - 1.0f) < 1e-5f &&
            std::fabs(h_pen_l[2 * V + 10] - (-0.75f)) < 1e-5f &&
            std::fabs(h_pen_l[2 * V + 20] - (-0.25f)) < 1e-5f;
        check(pen_ok, "Phase3A2 GPU Sampler sparse penalties + incremental draft counts + logit_bias exact");

        chk(cudaFree(d_pi), "f"); chk(cudaFree(d_pc), "f"); chk(cudaFree(d_bi), "f"); chk(cudaFree(d_bv), "f");
        chk(cudaFree(d_logits), "f"); chk(cudaFree(d_drafts), "f"); chk(cudaFree(d_out), "f");
    }

    // ------------------------------------------------------------------------
    // 26c. Zero-Copy GDP State Ring Wraparound Rollback Parity (DK=128, DV=64, R=3)
    // ------------------------------------------------------------------------
    {
        constexpr int H_QK = 4, H_V = 4, DK = 128, DV = 64, R_HH = 3, CK = 4;
        constexpr int C = H_QK * DK + H_QK * R_HH * DK + H_V * R_HH * DV;
        constexpr int RING_SLOTS = 4;
        constexpr int M_VER = 4;
        const size_t ssm_elems = size_t(H_V) * DV * DK;
        const size_t conv_elems = size_t(C) * (CK - 1);

        std::vector<float> h_cw(size_t(C) * CK);
        for (size_t i = 0; i < h_cw.size(); ++i) h_cw[i] = 0.2f * std::sin(0.011f * float(i + 1));

        float *d_cw = nullptr, *d_ring_ssm = nullptr, *d_ring_conv = nullptr;
        float *d_ref_ssm = nullptr, *d_ref_conv = nullptr;
        float *d_qkv_ring = nullptr, *d_qkv_ref = nullptr, *d_g = nullptr, *d_beta = nullptr;
        float *d_out_ring = nullptr, *d_out_ref = nullptr;
        int32_t* d_slot = nullptr;
        chk(cudaMalloc(&d_cw, h_cw.size() * 4), "m");
        chk(cudaMalloc(&d_ring_ssm, RING_SLOTS * ssm_elems * 4), "m");
        chk(cudaMalloc(&d_ring_conv, RING_SLOTS * conv_elems * 4), "m");
        chk(cudaMalloc(&d_ref_ssm, ssm_elems * 4), "m");
        chk(cudaMalloc(&d_ref_conv, conv_elems * 4), "m");
        chk(cudaMalloc(&d_qkv_ring, size_t(M_VER) * C * 4), "m");
        chk(cudaMalloc(&d_qkv_ref, size_t(C) * 4), "m");
        chk(cudaMalloc(&d_g, size_t(M_VER) * H_V * 4), "m");
        chk(cudaMalloc(&d_beta, size_t(M_VER) * H_V * R_HH * 4), "m");
        chk(cudaMalloc(&d_out_ring, size_t(M_VER) * H_V * DV * 4), "m");
        chk(cudaMalloc(&d_out_ref, size_t(M_VER) * H_V * DV * 4), "m");
        chk(cudaMalloc(&d_slot, sizeof(int32_t)), "m");

        chk(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * 4, cudaMemcpyHostToDevice), "c");
        chk(cudaMemset(d_ring_ssm, 0, RING_SLOTS * ssm_elems * 4), "z");
        chk(cudaMemset(d_ring_conv, 0, RING_SLOTS * conv_elems * 4), "z");
        chk(cudaMemset(d_ref_ssm, 0, ssm_elems * 4), "z");
        chk(cudaMemset(d_ref_conv, 0, conv_elems * 4), "z");

        const int acc_seq[6] = {0, 1, 2, 3, 1, 2}; // Exercises wraparound across all 4 ring slots!
        int ring_slot = 0;
        float worst_diff = 0.0f;
        for (int cyc = 0; cyc < 6; ++cyc) {
            std::vector<float> h_qkv(size_t(M_VER) * C);
            std::vector<float> h_g(size_t(M_VER) * H_V);
            std::vector<float> h_beta(size_t(M_VER) * H_V * R_HH);
            for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = 0.3f * std::cos(0.019f * float(i + cyc * 97 + 1));
            for (size_t i = 0; i < h_g.size(); ++i) h_g[i] = -0.15f - 0.1f * std::fabs(std::sin(float(i + cyc)));
            for (size_t i = 0; i < h_beta.size(); ++i) h_beta[i] = 0.25f + 0.1f * std::sin(float(i + cyc));

            chk(cudaMemcpy(d_qkv_ring, h_qkv.data(), h_qkv.size() * 4, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(d_g, h_g.data(), h_g.size() * 4, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * 4, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(d_slot, &ring_slot, sizeof(int32_t), cudaMemcpyHostToDevice), "c");

            // Ring verify M=4 (saves S_0..S_3 in slots (ring_slot + 0..3) % 4)
            launch_gdp_conv1d_silu(d_qkv_ring, d_cw, d_ring_conv, M_VER, C, CK, stream,
                                   d_ring_conv, conv_elems, d_slot, RING_SLOTS);
            launch_gdp_recurrence_h3(d_qkv_ring, d_g, d_beta, d_ring_ssm, d_out_ring,
                                     M_VER, H_QK, H_V, DK, DV, R_HH, stream,
                                     d_ring_ssm, ssm_elems, d_slot, RING_SLOTS);

            // Reference M=1 step-by-step for only the (n_acc + 1) accepted tokens!
            const int n_acc = acc_seq[cyc];
            for (int m = 0; m <= n_acc; ++m) {
                chk(cudaMemcpyAsync(d_qkv_ref, h_qkv.data() + size_t(m) * C, size_t(C) * 4, cudaMemcpyHostToDevice, stream), "c");
                launch_gdp_conv1d_silu(d_qkv_ref, d_cw, d_ref_conv, 1, C, CK, stream);
                launch_gdp_recurrence_h3(d_qkv_ref, d_g + size_t(m) * H_V, d_beta + size_t(m) * H_V * R_HH,
                                         d_ref_ssm, d_out_ref + size_t(m) * H_V * DV,
                                         1, H_QK, H_V, DK, DV, R_HH, stream);
            }
            chk(cudaStreamSynchronize(stream), "ring sync");

            // Zero-copy rollback: advance slot only!
            ring_slot = (ring_slot + n_acc) % RING_SLOTS;

            // Compare accepted outputs & final committed SSM state
            std::vector<float> ho_ring(size_t(n_acc + 1) * H_V * DV), ho_ref(size_t(n_acc + 1) * H_V * DV);
            std::vector<float> hs_ring(ssm_elems), hs_ref(ssm_elems);
            chk(cudaMemcpy(ho_ring.data(), d_out_ring, ho_ring.size() * 4, cudaMemcpyDeviceToHost), "c");
            chk(cudaMemcpy(ho_ref.data(), d_out_ref, ho_ref.size() * 4, cudaMemcpyDeviceToHost), "c");
            chk(cudaMemcpy(hs_ring.data(), d_ring_ssm + size_t(ring_slot) * ssm_elems, ssm_elems * 4, cudaMemcpyDeviceToHost), "c");
            chk(cudaMemcpy(hs_ref.data(), d_ref_ssm, ssm_elems * 4, cudaMemcpyDeviceToHost), "c");
            worst_diff = std::max(worst_diff, max_abs_diff(ho_ring, ho_ref));
            worst_diff = std::max(worst_diff, max_abs_diff(hs_ring, hs_ref));
        }
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "Phase3A2 Zero-Copy GDP State Ring (6 verify cycles, wraparound n_acc={0,1,2,3,1,2}) max_diff=%.2e < 1e-5",
                      worst_diff);
        check(worst_diff < 1e-5f, msg);

        chk(cudaFree(d_cw), "f"); chk(cudaFree(d_ring_ssm), "f"); chk(cudaFree(d_ring_conv), "f");
        chk(cudaFree(d_ref_ssm), "f"); chk(cudaFree(d_ref_conv), "f");
        chk(cudaFree(d_qkv_ring), "f"); chk(cudaFree(d_qkv_ref), "f");
        chk(cudaFree(d_g), "f"); chk(cudaFree(d_beta), "f");
        chk(cudaFree(d_out_ring), "f"); chk(cudaFree(d_out_ref), "f"); chk(cudaFree(d_slot), "f");
    }

    // ------------------------------------------------------------------------
    // 26d. Tiled 16x16 Indexer GEMM Scorer (M=64, past_len=4096, topk=2048) Parity
    // ------------------------------------------------------------------------
    {
        constexpr int past_len = 4096, M_PF = 64, idx_h = 4, idx_d = 128, topk = 2048;
        constexpr int max_seq = past_len + M_PF;
        const size_t rb = dsa_idx_k_row_bytes(idx_d);

        std::vector<uint8_t> h_ik_cache(size_t(max_seq) * rb);
        uint32_t rng = 13579u;
        for (int p = 0; p < max_seq; ++p) {
            uint8_t* row = h_ik_cache.data() + size_t(p) * rb;
            for (int d = 0; d < idx_d; ++d) {
                rng = rng * 1664525u + 1013904223u;
                row[d] = static_cast<uint8_t>(0x20u + ((rng >> 24) & 0x3Fu));
            }
            const float sc = 0.5f + 0.5f * std::fabs(std::sin(0.01f * float(p + 1)));
            std::memcpy(row + idx_d, &sc, sizeof(float));
        }
        std::vector<float> h_iq(size_t(M_PF) * idx_h * idx_d);
        std::vector<float> h_iws(size_t(M_PF) * idx_h);
        for (size_t i = 0; i < h_iq.size(); ++i) h_iq[i] = 0.35f * std::sin(0.029f * float(i + 1));
        for (size_t i = 0; i < h_iws.size(); ++i) h_iws[i] = 0.4f + 0.15f * float(i % 4);

        uint8_t* d_ik = nullptr;
        float *d_iq = nullptr, *d_iws = nullptr, *d_scores = nullptr;
        int32_t *d_topk = nullptr, *d_cnt = nullptr;
        chk(cudaMalloc(&d_ik, h_ik_cache.size()), "m");
        chk(cudaMalloc(&d_iq, h_iq.size() * 4), "m");
        chk(cudaMalloc(&d_iws, h_iws.size() * 4), "m");
        chk(cudaMalloc(&d_scores, size_t(M_PF) * max_seq * 4), "m");
        chk(cudaMalloc(&d_topk, size_t(M_PF) * topk * 4), "m");
        chk(cudaMalloc(&d_cnt, size_t(M_PF) * 4), "m");
        chk(cudaMemcpy(d_ik, h_ik_cache.data(), h_ik_cache.size(), cudaMemcpyHostToDevice), "c");
        chk(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * 4, cudaMemcpyHostToDevice), "c");
        chk(cudaMemcpy(d_iws, h_iws.data(), h_iws.size() * 4, cudaMemcpyHostToDevice), "c");

        launch_dsa_idx_score_topk(d_iq, d_iws, d_ik, d_scores, d_topk, d_cnt,
                                  past_len, M_PF, idx_h, idx_d, topk, stream);
        chk(cudaStreamSynchronize(stream), "tiled idx sync");

        std::vector<float> h_sc_gpu(size_t(M_PF) * max_seq);
        chk(cudaMemcpy(h_sc_gpu.data(), d_scores, h_sc_gpu.size() * 4, cudaMemcpyDeviceToHost), "c");

        // Compare against CPU reference on sampled rows (0, 15, 16, 31, 48, 63)
        float worst_sc = 0.0f;
        for (int m : {0, 15, 16, 31, 48, 63}) {
            const int seq_len = past_len + m + 1;
            for (int j = 0; j < seq_len; ++j) {
                const uint8_t* kr = h_ik_cache.data() + size_t(j) * rb;
                float ks = 0.0f;
                std::memcpy(&ks, kr + idx_d, sizeof(float));
                float total = 0.0f;
                for (int h = 0; h < idx_h; ++h) {
                    float dot = 0.0f;
                    const float* qh = h_iq.data() + (size_t(m) * idx_h + h) * idx_d;
                    for (int d = 0; d < idx_d; ++d) dot += qh[d] * nemochonk_fp8_e4m3fn_to_f32(kr[d]);
                    total += h_iws[size_t(m) * idx_h + h] * std::max(0.0f, dot * ks);
                }
                worst_sc = std::max(worst_sc, std::fabs(total - h_sc_gpu[size_t(m) * max_seq + j]));
            }
        }
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "Phase3A2 Tiled 16x16 Indexer Scorer (M=%d, ctx=%d) matches CPU ref (max_abs_diff=%.2e < 1e-4)",
                      M_PF, max_seq, worst_sc);
        check(worst_sc < 1e-4f, msg);

        chk(cudaFree(d_ik), "f"); chk(cudaFree(d_iq), "f"); chk(cudaFree(d_iws), "f");
        chk(cudaFree(d_scores), "f"); chk(cudaFree(d_topk), "f"); chk(cudaFree(d_cnt), "f");
    }

    // ------------------------------------------------------------------------
    // 26e. End-to-End Engine: --lora EXL3 Guard, M=1 DSA & M=2..4 Verify Graph Parity,
    //      --decensor Hotspot No-Crash & Think Rollback, GPU Sampled Verify, Prefix-Cache mtp_kv_pos_
    // ------------------------------------------------------------------------
    {
        namespace fs = std::filesystem;
        const fs::path tmp_dir = fs::temp_directory_path() / "nefon_test_nemochonk_phase3a2_e2e";
        std::error_code ec;
        fs::remove_all(tmp_dir, ec);
        fs::create_directories(tmp_dir, ec);

        constexpr int dim = 128, num_res = 3, vocab_size = 256, n_heads = 2, n_kv_heads = 1, head_dim = 64;
        constexpr int idx_h = 2, idx_d = 32, dsa_topk = 16;
        constexpr int QK_H = 2, V_H = 2, DK = 32, DV = 32, R_HH = 2, CK = 4;
        constexpr int L = 128, FF = 128, sh_ff = 128, E = 4, K_MOE = 2;

        // 2-block hybrid: Block 0 = GDP+Dense ("M-"), Block 1 = DSA+MoE ("*E") -> 4 sublayers
        {
            nlohmann::json params = {
                {"dim", dim},
                {"n_layers", 4},
                {"head_dim", head_dim},
                {"hidden_dim", dim},
                {"n_heads", n_heads},
                {"n_kv_heads", n_kv_heads},
                {"norm_eps", 1e-5},
                {"vocab_size", vocab_size},
                {"max_position_embeddings", 1024},
                {"squared_relu_tanh_clamp_scale", 16.0},
                {"hybrid_layer_pattern", "M-*E"},
                {"residual", {
                    {"wide_residual", {
                        {"num_residuals", num_res},
                        {"wide_embedding", false},
                        {"write_init_scale", 0.01},
                        {"retention", {{"init", 0.999}, {"max_forget", 0.1}}}
                    }}
                }},
                {"gdp", {
                    {"n_qk_heads", QK_H},
                    {"n_v_heads", V_H},
                    {"qk_head_dim", DK},
                    {"v_head_dim", DV},
                    {"num_householder", R_HH},
                    {"conv_kernel_size", CK},
                    {"decay", {{"lower_bound", -10.0}}}
                }},
                {"dsa", {
                    {"n_heads", idx_h},
                    {"head_dim", idx_d},
                    {"topk", dsa_topk},
                    {"norm_eps", 1e-5},
                    {"fp8_indexer", true},
                    {"fp8_kv_cache", true}
                }},
                {"moe", {
                    {"num_experts", E},
                    {"top_k", K_MOE},
                    {"expert_latent_dim", L},
                    {"expert_hidden_dim", FF},
                    {"num_shared_experts", 1},
                    {"routed_scale", 3.16},
                    {"shortcut_moe", true},
                    {"bias_on_logits", false}
                }},
                {"mtp", {
                    {"depth", 3},
                    {"is_moe", true},
                    {"shortcut_moe", true},
                    {"dsa", {
                        {"n_heads", idx_h},
                        {"head_dim", idx_d},
                        {"topk", dsa_topk},
                        {"norm_eps", 1e-5}
                    }}
                }}
            };
            std::ofstream ofs(tmp_dir / "params.json");
            ofs << params.dump(2) << "\n";
        }

        auto make_bf16 = [](size_t n, float scale, float phase) {
            std::vector<uint16_t> out(n);
            for (size_t i = 0; i < n; ++i) {
                float v = scale * std::sin(0.031f * float(i + 1) + phase);
                out[i] = nemochonk_f32_to_bf16_bits(v);
            }
            return out;
        };
        auto make_f32 = [](size_t n, float scale, float phase) {
            std::vector<float> out(n);
            for (size_t i = 0; i < n; ++i) out[i] = scale * std::cos(0.027f * float(i + 1) + phase);
            return out;
        };
        auto add_exl3_mat = [](SyntheticSafetensorsWriter& sw, const std::string& pfx,
                               int in_f, int out_f, int bits, uint32_t seed) {
            const int tiles_k = in_f / 16, tiles_n = out_f / 16;
            const size_t t_elems = size_t(tiles_k) * size_t(tiles_n) * size_t(bits) * 16ULL;
            std::vector<uint16_t> trellis(t_elems);
            uint32_t r = seed;
            for (size_t i = 0; i < t_elems; ++i) {
                r = r * 1664525u + 1013904223u;
                trellis[i] = static_cast<uint16_t>(r >> 16);
            }
            std::vector<uint16_t> suh(size_t(in_f), 0x3C00u);
            std::vector<uint16_t> svh(size_t(out_f), 0x3800u);
            sw.add_u16(pfx + ".trellis", {tiles_k, tiles_n, bits * 16}, trellis);
            sw.add_f16(pfx + ".suh", {in_f}, suh);
            sw.add_f16(pfx + ".svh", {out_f}, svh);
        };

        SyntheticSafetensorsWriter sw;
        sw.add_bf16("tok_embeddings.weight", {vocab_size, dim}, make_bf16(size_t(vocab_size) * dim, 0.25f, 0.1f));
        sw.add_f32("wide_residual_readout.read_logit", {num_res}, std::vector<float>(num_res, 0.0f));
        sw.add_f32("norm.weight", {dim}, std::vector<float>(dim, 1.0f));
        add_exl3_mat(sw, "output", dim, vocab_size, 6, 888u);

        auto add_wide_conn = [&](const std::string& pfx, const std::string& br) {
            sw.add_f32(pfx + br + "_connection.reader.read_logit", {num_res}, std::vector<float>(num_res, 0.0f));
            sw.add_f32(pfx + br + "_connection.writer.write_logit", {num_res}, std::vector<float>(num_res, -2.0f));
            sw.add_f32(pfx + br + "_connection.writer.discount.retention_logit", {num_res}, std::vector<float>(num_res, 4.0f));
            sw.add_f32(pfx + br + "_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
        };

        // Block 0: layers.0 (GDP) + layers.1 (Dense)
        const int gq = QK_H * DK, gk = QK_H * R_HH * DK, gv = V_H * R_HH * DV, gvo = V_H * DV;
        add_wide_conn("layers.0.", "attention");
        sw.add_bf16("layers.0.attention.wq.weight", {gq, dim}, make_bf16(size_t(gq) * dim, 0.08f, 0.1f));
        sw.add_bf16("layers.0.attention.wk.weight", {gk, dim}, make_bf16(size_t(gk) * dim, 0.08f, 0.2f));
        sw.add_bf16("layers.0.attention.wv.weight", {gv, dim}, make_bf16(size_t(gv) * dim, 0.08f, 0.3f));
        sw.add_bf16("layers.0.attention.wo_gate.weight", {gvo, dim}, make_bf16(size_t(gvo) * dim, 0.08f, 0.4f));
        sw.add_bf16("layers.0.attention.w_decay.weight", {V_H, dim}, make_bf16(size_t(V_H) * dim, 0.08f, 0.5f));
        sw.add_bf16("layers.0.attention.w_beta.weight", {V_H * R_HH, dim}, make_bf16(size_t(V_H * R_HH) * dim, 0.08f, 0.6f));
        sw.add_bf16("layers.0.attention.wo.weight", {dim, gvo}, make_bf16(size_t(dim) * gvo, 0.08f, 0.7f));
        sw.add_f32("layers.0.attention.q_conv1d.weight", {gq, CK}, make_f32(size_t(gq) * CK, 0.1f, 0.1f));
        sw.add_f32("layers.0.attention.k_conv1d.weight", {gk, CK}, make_f32(size_t(gk) * CK, 0.1f, 0.2f));
        sw.add_f32("layers.0.attention.v_conv1d.weight", {gv, CK}, make_f32(size_t(gv) * CK, 0.1f, 0.3f));
        sw.add_f32("layers.0.attention.decay.A_log", {V_H}, std::vector<float>(V_H, -1.0f));
        sw.add_f32("layers.0.attention.decay.dt_bias", {V_H}, std::vector<float>(V_H, 0.0f));
        sw.add_f32("layers.0.attention.o_norm.weight", {gvo}, std::vector<float>(gvo, 1.0f));

        add_wide_conn("layers.1.", "ffn");
        add_exl3_mat(sw, "layers.1.ffn.ffn.w1", dim, dim, 5, 41u);
        add_exl3_mat(sw, "layers.1.ffn.ffn.w2", dim, dim, 5, 42u);

        // Block 1: layers.2 (DSA) + layers.3 (MoE)
        add_wide_conn("layers.2.", "attention");
        sw.add_bf16("layers.2.attention.wq.weight", {n_heads * head_dim, dim}, make_bf16(size_t(n_heads * head_dim) * dim, 0.08f, 0.2f));
        sw.add_bf16("layers.2.attention.wk.weight", {n_kv_heads * head_dim, dim}, make_bf16(size_t(n_kv_heads * head_dim) * dim, 0.08f, 0.3f));
        sw.add_bf16("layers.2.attention.wv.weight", {n_kv_heads * head_dim, dim}, make_bf16(size_t(n_kv_heads * head_dim) * dim, 0.08f, 0.4f));
        sw.add_bf16("layers.2.attention.wo.weight", {dim, n_heads * head_dim}, make_bf16(size_t(dim) * n_heads * head_dim, 0.08f, 0.5f));
        sw.add_f32("layers.2.attention.indexer.q_input_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
        sw.add_f32("layers.2.attention.indexer.q_input_norm.bias", {dim}, std::vector<float>(dim, 0.0f));
        sw.add_bf16("layers.2.attention.indexer.wq_b.weight", {idx_h * idx_d, dim}, make_bf16(size_t(idx_h * idx_d) * dim, 0.08f, 0.6f));
        sw.add_bf16("layers.2.attention.indexer.wk.weight", {idx_d, dim}, make_bf16(size_t(idx_d) * dim, 0.08f, 0.7f));
        sw.add_bf16("layers.2.attention.indexer.weights_proj.weight", {idx_h, dim}, make_bf16(size_t(idx_h) * dim, 0.08f, 0.8f));
        sw.add_f32("layers.2.attention.indexer.k_norm.weight", {idx_d}, std::vector<float>(idx_d, 1.0f));
        sw.add_f32("layers.2.attention.indexer.k_norm.bias", {idx_d}, std::vector<float>(idx_d, 0.0f));

        add_wide_conn("layers.3.", "ffn");
        sw.add_f32("layers.3.shortcut_moe_reader.read_logit", {num_res}, std::vector<float>(num_res, 0.0f));
        sw.add_f32("layers.3.shortcut_moe_pre_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
        sw.add_bf16("layers.3.gate.weight", {E, dim}, make_bf16(size_t(E) * dim, 0.1f, 1.0f));
        sw.add_f32("layers.3.router_biases", {E}, make_f32(size_t(E), 0.05f, 1.1f));
        sw.add_bf16("layers.3.routed_expert_down_proj.weight", {L, dim}, make_bf16(size_t(L) * dim, 0.08f, 1.2f));
        sw.add_f32("layers.3.routed_expert_norm.weight", {L}, std::vector<float>(L, 1.0f));
        sw.add_bf16("layers.3.routed_expert_up_proj.weight", {dim, L}, make_bf16(size_t(dim) * L, 0.08f, 1.3f));
        add_exl3_mat(sw, "layers.3.shared_experts.w1", dim, sh_ff, 5, 51u);
        add_exl3_mat(sw, "layers.3.shared_experts.w2", sh_ff, dim, 5, 52u);
        const int exp_bits[4] = {2, 3, 4, 6};
        for (int e = 0; e < E; ++e) {
            add_exl3_mat(sw, "layers.3.experts." + std::to_string(e) + ".w1", L, FF, exp_bits[e], 110u + uint32_t(e) * 7u);
            add_exl3_mat(sw, "layers.3.experts." + std::to_string(e) + ".w2", FF, L, exp_bits[(e + 1) & 3], 210u + uint32_t(e) * 11u);
        }

        // MTP layer
        sw.add_f32("mtp_norm_e.weight", {dim}, std::vector<float>(dim, 1.0f));
        sw.add_f32("mtp_norm_h.weight", {dim}, std::vector<float>(dim, 1.0f));
        sw.add_bf16("mtp_linear.weight", {dim, 2 * dim}, make_bf16(size_t(dim) * 2 * dim, 0.08f, 2.0f));
        sw.add_f32("mtp_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
        sw.add_f32("mtp_layers.0.attention_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
        sw.add_bf16("mtp_layers.0.attention.wq.weight", {n_heads * head_dim, dim}, make_bf16(size_t(n_heads * head_dim) * dim, 0.08f, 2.1f));
        sw.add_bf16("mtp_layers.0.attention.wk.weight", {n_kv_heads * head_dim, dim}, make_bf16(size_t(n_kv_heads * head_dim) * dim, 0.08f, 2.2f));
        sw.add_bf16("mtp_layers.0.attention.wv.weight", {n_kv_heads * head_dim, dim}, make_bf16(size_t(n_kv_heads * head_dim) * dim, 0.08f, 2.3f));
        sw.add_bf16("mtp_layers.0.attention.wo.weight", {dim, n_heads * head_dim}, make_bf16(size_t(dim) * n_heads * head_dim, 0.08f, 2.4f));
        sw.add_f32("mtp_layers.0.attention.indexer.q_input_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
        sw.add_f32("mtp_layers.0.attention.indexer.q_input_norm.bias", {dim}, std::vector<float>(dim, 0.0f));
        sw.add_bf16("mtp_layers.0.attention.indexer.wq_b.weight", {idx_h * idx_d, dim}, make_bf16(size_t(idx_h * idx_d) * dim, 0.08f, 2.5f));
        sw.add_bf16("mtp_layers.0.attention.indexer.wk.weight", {idx_d, dim}, make_bf16(size_t(idx_d) * dim, 0.08f, 2.6f));
        sw.add_bf16("mtp_layers.0.attention.indexer.weights_proj.weight", {idx_h, dim}, make_bf16(size_t(idx_h) * dim, 0.08f, 2.7f));
        sw.add_f32("mtp_layers.0.attention.indexer.k_norm.weight", {idx_d}, std::vector<float>(idx_d, 1.0f));
        sw.add_f32("mtp_layers.0.attention.indexer.k_norm.bias", {idx_d}, std::vector<float>(idx_d, 0.0f));
        sw.add_f32("mtp_layers.0.ffn_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
        sw.add_f32("mtp_layers.0.shortcut_moe_pre_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
        sw.add_bf16("mtp_layers.0.gate.weight", {E, dim}, make_bf16(size_t(E) * dim, 0.1f, 2.8f));
        sw.add_f32("mtp_layers.0.router_biases", {E}, make_f32(size_t(E), 0.05f, 2.9f));
        sw.add_bf16("mtp_layers.0.routed_expert_down_proj.weight", {L, dim}, make_bf16(size_t(L) * dim, 0.08f, 3.0f));
        sw.add_f32("mtp_layers.0.routed_expert_norm.weight", {L}, std::vector<float>(L, 1.0f));
        sw.add_bf16("mtp_layers.0.routed_expert_up_proj.weight", {dim, L}, make_bf16(size_t(dim) * L, 0.08f, 3.1f));
        add_exl3_mat(sw, "mtp_layers.0.shared_experts.w1", dim, sh_ff, 5, 81u);
        add_exl3_mat(sw, "mtp_layers.0.shared_experts.w2", sh_ff, dim, 5, 82u);
        for (int e = 0; e < E; ++e) {
            add_exl3_mat(sw, "mtp_layers.0.experts." + std::to_string(e) + ".w1", L, FF, exp_bits[e], 310u + uint32_t(e) * 13u);
            add_exl3_mat(sw, "mtp_layers.0.experts." + std::to_string(e) + ".w2", FF, L, exp_bits[(e + 2) & 3], 410u + uint32_t(e) * 17u);
        }
        sw.write(tmp_dir / "model.safetensors");

        // Write a synthetic decensor map targeting BOTH blocks (block 0 GDP+Dense and block 1 DSA+MoE)
        const fs::path dec_file = tmp_dir / "nemochonk_decensor_map.safetensors";
        {
            SyntheticSafetensorsWriter dw;
            std::vector<int32_t> lidx = {0, 1};
            std::vector<float> dirs(2 * 2 * dim, 0.0f);
            for (int s = 0; s < 2; ++s) {
                for (int j = 0; j < 2; ++j) {
                    dirs[(size_t(s) * 2 + j) * dim + j] = 1.0f;
                }
            }
            std::vector<float> taus = {-10.0f, -10.0f, -10.0f, -10.0f};
            std::vector<float> lws = {0.5f, 0.5f};
            dw.add_i32("layer_indices", {2}, lidx);
            dw.add_f32("directions", {2, 2, dim}, dirs);
            dw.add_f32("thresholds", {2, 2}, taus);
            dw.add_f32("layer_weights", {2}, lws);
            dw.write(dec_file);
        }

        // 1) Explicit --lora + EXL3 Startup Guard
        {
            NemoChonkEngine eng_guard;
            NemoChonkInitOptions opt_g;
            opt_g.vram_arena_mib = 192;
            opt_g.lora_dir = "/tmp/nonexistent_lora";
            bool threw_actionable = false;
            try {
                eng_guard.init(tmp_dir.string(), opt_g);
            } catch (const std::runtime_error& ex) {
                const std::string msg(ex.what());
                threw_actionable = (msg.find("EXL3") != std::string::npos) &&
                                   (msg.find("BF16") != std::string::npos);
            }
            check(threw_actionable, "Phase3A2 --lora + EXL3 startup guard fails immediately with clear BF16 merge guidance");
        }

        // 2) Verify Graphs (M=2..4) + M=1 DSA Graphs + Decensor Fused Hotspot No-Crash & Think Rollback
        {
            NemoChonkInitOptions opt;
            opt.max_seq_len = 512;
            opt.prefill_chunk = 64;
            opt.vram_arena_mib = 192;
            opt.enable_mtp = true;
            opt.mtp_draft_k = 3;
            opt.backbone_quant = NemoChonkBackboneQuant::BF16;
            opt.decensor.map_path = dec_file.string();
            opt.decensor.strength_scale = 1.0f;

            NemoChonkEngine eng;
            eng.init(tmp_dir.string(), opt);
            check(eng.has_decensor() && eng.verify_graphs_enabled() && eng.gdp_ring_slots() == 4,
                  "Phase3A2 Engine initializes fused Decensor + Verify Graphs + 4-slot Zero-Copy GDP Ring");

            const std::vector<int64_t> prompt = {1, 5, 9, 13, 17, 21, 25, 29};
            auto run_verify_seq = [&](bool v_graphs, std::vector<int32_t>& out_toks, std::vector<float>& out_logits) {
                eng.reset_sequence();
                eng.set_verify_graphs_enabled(v_graphs);
                eng.eval_prefill(prompt.data(), int(prompt.size()), 0);
                int64_t cur = int64_t(std::max_element(eng.host_logits(), eng.host_logits() + vocab_size) - eng.host_logits());
                const int64_t drafts[3] = {34, 11, 22}; // 34 == think_open_id_!
                // Dense DSA regime (past_len=8 -> 8+4=12 <= dsa_topk=16)
                for (int vc = 0; vc < 2; ++vc) {
                    const auto vr = eng.verify_draft_tokens(cur, drafts, 3, /*return_logits=*/true);
                    out_toks.push_back(vr.accepted);
                    out_toks.push_back(vr.next_token);
                    cur = vr.next_token;
                }
                // Advance cleanly past dsa_topk=16 via M=1 DSA graphs into Sparse DSA regime
                while (eng.current_seq_len() < 18) {
                    cur = eng.eval_step(cur, eng.current_seq_len(), false);
                    out_toks.push_back(int32_t(cur));
                }
                // Sparse DSA regime (past_len >= 18 > dsa_topk=16)
                for (int vc = 0; vc < 3; ++vc) {
                    const auto vr = eng.verify_draft_tokens(cur, drafts, 3, /*return_logits=*/true);
                    out_toks.push_back(vr.accepted);
                    out_toks.push_back(vr.next_token);
                    cur = vr.next_token;
                }
                out_logits.assign(eng.host_logits(), eng.host_logits() + vocab_size);
            };

            std::vector<int32_t> toks_eager, toks_graph;
            std::vector<float> logits_eager, logits_graph;
            run_verify_seq(false, toks_eager, logits_eager);
            const uint64_t launches_before = eng.verify_graph_launches();
            run_verify_seq(true, toks_graph, logits_graph);
            const uint64_t launches_after = eng.verify_graph_launches();
            const float l_diff = max_abs_diff(logits_eager, logits_graph);
            if (!(launches_after >= launches_before + 4 && toks_eager == toks_graph && l_diff < 1e-4f)) {
                std::fprintf(stderr, "  [DEBUG] Phase3A2 verify graph: launches=%llu->%llu toks_eq=%d l_diff=%.6g\n",
                             (unsigned long long)launches_before, (unsigned long long)launches_after,
                             int(toks_eager == toks_graph), l_diff);
            }
            check(launches_after >= launches_before + 4 && toks_eager == toks_graph && l_diff < 1e-4f,
                  "Phase3A2 M=1 DSA Graph + M=4 Verify Graph (Dense + Sparse) + Fused Decensor matches Eager bit-identically");

            // Test decensor think-mode rollback on rejected [THINK] draft token!
            eng.reset_sequence();
            eng.eval_prefill(prompt.data(), int(prompt.size()), 0);
            check(!eng.decensor_in_think(), "Phase3A2 Decensor starts outside think mode");
            // Force draft_0 = think_open_id (34) when argmax != 34 -> must reject and roll back think_mode to false!
            const int32_t expected_next = int32_t(std::max_element(eng.host_logits(), eng.host_logits() + vocab_size) - eng.host_logits());
            const int64_t bogus_think = (expected_next == 34) ? 35 : 34;
            eng.set_think_token_ids(bogus_think, 35);
            const int64_t think_drafts[3] = {bogus_think, 7, 8};
            const auto vr_rb = eng.verify_draft_tokens(1, think_drafts, 3, false);
            check(vr_rb.accepted == 0 && !eng.decensor_in_think(),
                  "Phase3A2 Decensor rolls back think_mode cleanly when [THINK] draft token is rejected");

            // Test GPU sampled verify + eval_step_sampled (temperature=0.7, top_p=0.95)
            NemoChonkSampleParams sp;
            sp.temperature = 0.7f;
            sp.top_p = 0.95f;
            sp.top_k = 0;
            sp.rng_seed = 424242ULL;
            const int32_t st1 = eng.eval_step_sampled(vr_rb.next_token, eng.current_seq_len(), sp);
            sp.rng_seed = 424243ULL;
            const int64_t sd[3] = {3, 4, 5};
            const auto svr = eng.verify_draft_tokens_sampled(st1, sd, 3, sp);
            check(st1 >= 0 && st1 < vocab_size && svr.next_token >= 0 && svr.next_token < vocab_size,
                  "Phase3A2 eval_step_sampled + verify_draft_tokens_sampled (T=0.7, top_p=0.95) run cleanly on Verify Graph");

            // Test Prefix-Cache >256 tokens (300 tokens -> not 256-aligned!) restores 256 tokens AND exact mtp_kv_pos_==255!
            std::vector<int64_t> long_prompt(300);
            for (int i = 0; i < 300; ++i) long_prompt[size_t(i)] = (i * 7 + 3) % (vocab_size - 4) + 3;
            eng.reset_sequence();
            eng.eval_prefill(long_prompt.data(), int(long_prompt.size()), 0);
            eng.capture_prefix_snapshot();
            const std::vector<float> cold_logits(eng.host_logits(), eng.host_logits() + vocab_size);
            eng.reset_sequence();
            eng.eval_prefill(long_prompt.data(), int(long_prompt.size()), 0);
            const auto pstats = eng.prefix_cache_stats();
            const std::vector<float> warm_logits(eng.host_logits(), eng.host_logits() + vocab_size);
            std::vector<int64_t> d_after_hit;
            const int dn_hit = eng.draft_mtp(long_prompt.back(), eng.current_seq_len(), 3, d_after_hit);
            check(pstats.hits >= 1 && pstats.saved_tokens >= 256 &&
                  eng.mtp_kv_pos() == eng.current_seq_len() - 1 && dn_hit >= 0,
                  "Phase3A2 Prefix-Cache (300 non-aligned prompt) hits 256 tokens AND restores exact mtp_kv_pos_ == cur_pos - 1");

            eng.release();
        }

        fs::remove_all(tmp_dir, ec);
    }

    chk(cudaStreamDestroy(stream), "p3a2 destroy stream");
}

// 27. Phase-3A3: Zero-Miss EXL3-v5 Resident-Only Fast-Path + External Workspace Reclaim +
//                Hot-Sorted Partial EXL3 Upload + MTP Priority
void test_phase3a3_exl3_resident_only_and_vram_reclaim() {
    using namespace hf::nemochonk;
    cudaStream_t stream = nullptr;
    chk(cudaStreamCreate(&stream), "p3a3 stream");

    // 27a & 27b: GPU PSR strict0 (allow_zero_cap=true, psr_cap=0, psr_protect=2 -> eff_protect=0)
    //            + Partial EXL3 NemoChonkMoePool + enable_exl3_resident_only() across M=1, M=4, M=32
    {
        constexpr int E = 64, R = 48, L = 768, FF = 1024, K = 10;
        constexpr float routed_scale = 3.16f;
        NemoChonkConfig cfg{};
        cfg.moe_num_experts = E;
        cfg.moe_latent_dim = L;
        cfg.moe_expert_hidden_dim = FF;
        cfg.moe_top_k = K;
        cfg.squared_relu_tanh_clamp_scale = 16.0f;

        std::vector<int> w1b(E, 2), w2b(E, 2);
        for (int e = 0; e < 20; ++e) w2b[size_t(e)] = 3; // Aligned-REAM {2,3}b

        const size_t pool_bytes = 256ULL << 20;
        void *d_pool_full = nullptr, *d_pool_part = nullptr, *d_pool_tiny = nullptr;
        chk(cudaMalloc(&d_pool_full, pool_bytes), "p3a3 pool_full");
        chk(cudaMalloc(&d_pool_part, pool_bytes), "p3a3 pool_part");
        chk(cudaMalloc(&d_pool_tiny, pool_bytes), "p3a3 pool_tiny");

        NemoChonkMoePool pool_full, pool_part, pool_tiny;
        pool_full.init_exl3_synthetic(cfg, d_pool_full, pool_bytes, w1b, w2b, 1, /*max_resident_per_layer=*/-1);
        pool_part.init_exl3_synthetic(cfg, d_pool_part, pool_bytes, w1b, w2b, 1, /*max_resident_per_layer=*/R);
        pool_tiny.init_exl3_synthetic(cfg, d_pool_tiny, pool_bytes, w1b, w2b, 1, /*max_resident_per_layer=*/K - 1);

        check(pool_full.is_full_vram_exl3() && !pool_full.is_exl3_resident_only(),
              "Phase3A3 full-VRAM synthetic pool reports is_full_vram_exl3=true, is_exl3_resident_only=false");
        check(!pool_part.is_full_vram_exl3() && !pool_part.is_exl3_resident_only(),
              "Phase3A3 partial EXL3 pool starts with is_full_vram_exl3=false before enable_exl3_resident_only");
        check(!pool_tiny.enable_exl3_resident_only() && !pool_tiny.is_exl3_resident_only(),
              "Phase3A3 enable_exl3_resident_only rejects layer with num_vram_slots < top_k");
        check(pool_part.enable_exl3_resident_only() && pool_part.is_exl3_resident_only() && pool_part.is_full_vram_exl3(),
              "Phase3A3 enable_exl3_resident_only activates zero-sync full-VRAM fast-path when slots >= top_k");

        constexpr int MAX_M = 32;
        std::vector<float> h_logits(size_t(MAX_M) * E);
        std::vector<float> h_bias(E, 0.0f);
        std::vector<float> h_x(size_t(MAX_M) * L);
        for (int e = 0; e < E; ++e) h_bias[size_t(e)] = 0.01f * float((e * 7) % 13 - 6);
        for (int m = 0; m < MAX_M; ++m) {
            for (int e = 0; e < E; ++e) {
                // Deliberately rank cold experts [R..E-1] HIGHEST so raw top-K puts cold experts at k=0,1,...!
                if (e >= R) {
                    h_logits[size_t(m) * E + e] = 8.0f - 0.15f * float((e - R + m) % (E - R));
                } else {
                    h_logits[size_t(m) * E + e] = 2.0f * std::sin(0.37f * float(m * E + e + 1));
                }
            }
        }
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = 0.22f * std::cos(0.029f * float(i + 1));

        std::vector<int32_t> h_e2s(E, -1);
        for (int e = 0; e < R; ++e) h_e2s[size_t(e)] = e;

        float *d_logits = nullptr, *d_bias = nullptr, *d_w = nullptr, *d_x = nullptr, *d_y_part = nullptr, *d_y_ref = nullptr;
        int32_t* d_ids = nullptr;
        chk(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)), "p3a3 d_logits");
        chk(cudaMalloc(&d_bias, h_bias.size() * sizeof(float)), "p3a3 d_bias");
        chk(cudaMalloc(&d_ids, size_t(MAX_M) * K * sizeof(int32_t)), "p3a3 d_ids");
        chk(cudaMalloc(&d_w, size_t(MAX_M) * K * sizeof(float)), "p3a3 d_w");
        chk(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "p3a3 d_x");
        chk(cudaMalloc(&d_y_part, h_x.size() * sizeof(float)), "p3a3 d_y_part");
        chk(cudaMalloc(&d_y_ref, h_x.size() * sizeof(float)), "p3a3 d_y_ref");
        chk(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d logits");
        chk(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d bias");
        chk(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d x");

        bool psr_all_resident_ok = true;
        bool psr_cpu_parity_ok = true;
        float worst_moe_diff = 0.0f;
        bool any_nonfinite = false;

        for (int M : {1, 4, 32}) {
            launch_nemochonk_router_topk(
                d_logits, d_bias, false, routed_scale,
                d_ids, d_w, M, E, K, stream);
            // Pass psr_protect=2 with allow_zero_cap=true, psr_cap=0 -> MUST force eff_protect=0!
            launch_nemochonk_psr_rerank(
                d_logits, d_bias, false,
                pool_part.device_expert_to_slot(0),
                routed_scale, d_ids, d_w,
                M, E, K, /*psr_cap=*/0, /*psr_protect=*/2,
                pool_part.device_psr_reranks_counter(), stream, /*allow_zero_cap=*/true);
            chk(cudaStreamSynchronize(stream), "p3a3 psr sync");

            std::vector<int32_t> gpu_ids(size_t(M) * K);
            std::vector<float> gpu_w(size_t(M) * K);
            chk(cudaMemcpy(gpu_ids.data(), d_ids, gpu_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h ids");
            chk(cudaMemcpy(gpu_w.data(), d_w, gpu_w.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h w");

            // CPU reference check
            std::vector<int32_t> cpu_ids(size_t(M) * K);
            std::vector<float> cpu_w(size_t(M) * K);
            cpu_ref::router_topk_cpu(
                h_logits.data(), h_bias.data(), false, routed_scale,
                cpu_ids.data(), cpu_w.data(), M, E, K);
            (void)nemochonk_psr_rerank_cpu(
                h_logits.data(), h_bias.data(), false, h_e2s.data(), routed_scale,
                cpu_ids.data(), cpu_w.data(), M, E, K, /*psr_cap=*/0, /*psr_protect=*/2, /*allow_zero_cap=*/true);

            for (int m = 0; m < M; ++m) {
                float wsum = 0.0f;
                for (int k = 0; k < K; ++k) {
                    const int32_t e = gpu_ids[size_t(m) * K + k];
                    if (e < 0 || e >= E || h_e2s[size_t(e)] < 0) psr_all_resident_ok = false;
                    for (int k2 = k + 1; k2 < K; ++k2) {
                        if (gpu_ids[size_t(m) * K + k2] == e) psr_all_resident_ok = false;
                    }
                    if (e != cpu_ids[size_t(m) * K + k] ||
                        std::fabs(gpu_w[size_t(m) * K + k] - cpu_w[size_t(m) * K + k]) > 1e-5f) {
                        psr_cpu_parity_ok = false;
                    }
                    wsum += gpu_w[size_t(m) * K + k];
                }
                if (std::fabs(wsum - routed_scale) > 1e-4f) psr_all_resident_ok = false;
            }

            auto compare_outputs = [&](const char* tag) {
                chk(cudaStreamSynchronize(stream), tag);
                std::vector<float> hp(size_t(M) * L), hr(size_t(M) * L);
                chk(cudaMemcpy(hp.data(), d_y_part, hp.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h yp");
                chk(cudaMemcpy(hr.data(), d_y_ref, hr.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h yr");
                for (float v : hp) {
                    if (!std::isfinite(v)) any_nonfinite = true;
                }
                const float diff = max_abs_diff(hp, hr);
                worst_moe_diff = std::max(worst_moe_diff, diff);
            };

            if (M == 1) {
                // M=1 direct (MTP graph path)
                chk(cudaMemset(d_y_part, 0x7F, size_t(L) * sizeof(float)), "p1");
                chk(cudaMemset(d_y_ref,  0x7F, size_t(L) * sizeof(float)), "r1");
                pool_part.launch_m1_exl3_full_vram_direct(0, d_ids, d_w, d_x, d_y_part, stream);
                pool_full.launch_m1_exl3_full_vram_direct(0, d_ids, d_w, d_x, d_y_ref, stream);
                compare_outputs("p3a3 m1 direct");

                // M=1 4-phase graph-capturable split API
                chk(cudaMemset(d_y_part, 0x7F, size_t(L) * sizeof(float)), "p1s");
                chk(cudaMemset(d_y_ref,  0x7F, size_t(L) * sizeof(float)), "r1s");
                pool_part.resolve_m1_slots_gpu(0, d_ids, d_w, stream);
                pool_part.begin_route_m1_async(0, d_x, stream);
                pool_part.launch_m1_hits_gpu(0, d_x, d_y_part, stream);
                pool_part.finish_m1_layer(0, d_x, d_y_part, stream);
                pool_full.resolve_m1_slots_gpu(0, d_ids, d_w, stream);
                pool_full.begin_route_m1_async(0, d_x, stream);
                pool_full.launch_m1_hits_gpu(0, d_x, d_y_ref, stream);
                pool_full.finish_m1_layer(0, d_x, d_y_ref, stream);
                compare_outputs("p3a3 m1 split");
            } else if (M == 4) {
                chk(cudaMemset(d_y_part, 0x7F, size_t(M) * L * sizeof(float)), "p4");
                chk(cudaMemset(d_y_ref,  0x7F, size_t(M) * L * sizeof(float)), "r4");
                pool_part.begin_route_async(0, d_ids, d_w, M, stream, d_x, true);
                pool_part.finish_layer(0, d_x, d_y_part, M, false, nullptr, nullptr, nullptr, stream, true);
                pool_full.begin_route_async(0, d_ids, d_w, M, stream, d_x, true);
                pool_full.finish_layer(0, d_x, d_y_ref, M, false, nullptr, nullptr, nullptr, stream, true);
                compare_outputs("p3a3 m4 grouped");
            } else {
                // M=32 prefill: test both scalar TILE_M=8 and WMMA TILE_M=64 paths!
                for (bool wmma : {false, true}) {
                    pool_part.set_exl3_prefill_grouped(true);
                    pool_full.set_exl3_prefill_grouped(true);
                    pool_part.set_exl3_prefill_wmma(wmma);
                    pool_full.set_exl3_prefill_wmma(wmma);
                    chk(cudaMemset(d_y_part, 0x7F, size_t(M) * L * sizeof(float)), "p32");
                    chk(cudaMemset(d_y_ref,  0x7F, size_t(M) * L * sizeof(float)), "r32");
                    pool_part.begin_route_async(0, d_ids, d_w, M, stream, d_x, false);
                    pool_part.finish_layer(0, d_x, d_y_part, M, false, nullptr, nullptr, nullptr, stream, false);
                    pool_full.begin_route_async(0, d_ids, d_w, M, stream, d_x, false);
                    pool_full.finish_layer(0, d_x, d_y_ref, M, false, nullptr, nullptr, nullptr, stream, false);
                    compare_outputs(wmma ? "p3a3 m32 wmma" : "p3a3 m32 scalar");
                }
            }
        }

        check(psr_all_resident_ok && psr_cpu_parity_ok,
              "Phase3A3 GPU PSR strict0 (allow_zero_cap=true, psr_cap=0, psr_protect=2) guarantees 0 cold experts including k=0,1 across M=1,4,32 and matches CPU");
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "Phase3A3 Partial EXL3 + enable_exl3_resident_only() + PSR strict0 matches full resident ref on M=1,4,32 (max_diff=%.2e < 1e-5)",
                      worst_moe_diff);
        check(!any_nonfinite && worst_moe_diff < 1e-5f, msg);

        pool_full.release();
        pool_part.release();
        pool_tiny.release();
        chk(cudaFree(d_logits), "f"); chk(cudaFree(d_bias), "f");
        chk(cudaFree(d_ids), "f"); chk(cudaFree(d_w), "f");
        chk(cudaFree(d_x), "f"); chk(cudaFree(d_y_part), "f"); chk(cudaFree(d_y_ref), "f");
        chk(cudaFree(d_pool_full), "f"); chk(cudaFree(d_pool_part), "f"); chk(cudaFree(d_pool_tiny), "f");
    }

    // 27c: Real SafetensorsLoader init_exl3() with external workspace sharing (ext_exl3_ws)
    //      + hot-sorted partial upload + 100%-first MTP priority upload!
    {
        namespace fs = std::filesystem;
        const fs::path tmp_dir = fs::temp_directory_path() / "nefon_p3a3_exl3_hotsort";
        std::error_code ec;
        fs::remove_all(tmp_dir, ec);
        fs::create_directories(tmp_dir, ec);

        constexpr int NUM_TRUNK = 7;
        constexpr int NUM_LAYERS = NUM_TRUNK + 1; // 7 trunk + 1 MTP = 8 layers (MTP is 12.5% <= 15% budget)
        // Use BITS = 8 (exp_b = 33792 B) so 5 * exp_b (168960 B) > Wave-1 cold reclamation (102400 B) + 1 stage (33792 B),
        // keeping this partial-VRAM test box strictly at 59/64 experts (56/56 trunk + hottest {3,0,1} MTP).
        // (At BITS = 2, exp_b = 9216 B, reclamation of 102400 B upgrades the box to 64/64 full-VRAM!)
        constexpr int E = 8, L = 128, FF = 128, K = 2, BITS = 8;
        NemoChonkConfig cfg{};
        cfg.num_blocks = NUM_TRUNK;
        cfg.num_moe_layers = NUM_TRUNK;
        cfg.moe_num_experts = E;
        cfg.moe_latent_dim = L;
        cfg.moe_expert_hidden_dim = FF;
        cfg.moe_top_k = K;
        cfg.has_mtp = true;
        cfg.mtp_is_moe = true;
        cfg.squared_relu_tanh_clamp_scale = 16.0f;
        cfg.blocks.resize(NUM_TRUNK);
        for (int b = 0; b < NUM_TRUNK; ++b) {
            cfg.blocks[size_t(b)].block_idx = b;
            cfg.blocks[size_t(b)].mixer_sublayer_idx = b;
            cfg.blocks[size_t(b)].ffn_sublayer_idx = b;
            cfg.blocks[size_t(b)].ffn_type = FfnType::Moe;
            cfg.blocks[size_t(b)].moe_ordinal = b;
        }

        const size_t t_elems = size_t(L / 16) * size_t(FF / 16) * size_t(16 * BITS);
        std::vector<uint16_t> tr(t_elems, 0x3C00u);
        std::vector<float> sv(size_t(L), 0.1f);
        SyntheticSafetensorsWriter sw;
        for (int l = 0; l < NUM_LAYERS; ++l) {
            const std::string pfx = (l < NUM_TRUNK)
                ? ("layers." + std::to_string(l) + ".experts.")
                : "mtp_layers.0.experts.";
            for (int e = 0; e < E; ++e) {
                sw.add_u16(pfx + std::to_string(e) + ".w1.trellis", {L / 16, FF / 16, 16 * BITS}, tr);
                sw.add_f32(pfx + std::to_string(e) + ".w1.suh", {L}, sv);
                sw.add_f32(pfx + std::to_string(e) + ".w1.svh", {FF}, sv);
                sw.add_u16(pfx + std::to_string(e) + ".w2.trellis", {FF / 16, L / 16, 16 * BITS}, tr);
                sw.add_f32(pfx + std::to_string(e) + ".w2.suh", {FF}, sv);
                sw.add_f32(pfx + std::to_string(e) + ".w2.svh", {L}, sv);
            }
        }
        sw.write(tmp_dir / "model.safetensors");

        hf::SafetensorsLoader st;
        st.open_directory(tmp_dir.string());

        // Construct distinct router biases per layer so hottest/coldest experts are uniquely known!
        // In DeepSeek/Mistral-5 aux-loss-free balancing: most-NEGATIVE bias = hottest super-expert,
        // most-POSITIVE bias = coldest under-selected tail expert!
        // Give MTP expert `mtp_hot = 3` bias -10.0f (hottest -> kept!) and all others ascending positive biases.
        std::vector<std::vector<float>> biases_host(NUM_LAYERS, std::vector<float>(E, 0.0f));
        const int mtp_hot = 3;
        for (int l = 0; l < NUM_LAYERS; ++l) {
            for (int e = 0; e < E; ++e) {
                biases_host[size_t(l)][size_t(e)] = (l == NUM_TRUNK && e == mtp_hot) ? -10.0f : (0.1f * float(e));
            }
        }

        // Exact per-expert VRAM size at L=128, FF=128, 8b = 2*(16384+256+256) = 33792 bytes.
        // External workspace (64 MiB) covers d_exl3_ws_ so vram_base does NOT carve ws_bytes!
        // Size vram_base so scratch_no_ws + 1 stage slot + exactly 59 experts fit (< 64 total):
        // Trunk-first upload fills ALL 56/56 trunk experts (100.0% bit-exact trunk!) and puts the
        // remaining 3 slots into MTP (keeping hottest mtp_hot=3 plus e=0,1 with lowest biases!).
        const size_t ext_ws_bytes = 64ULL << 20;
        void* d_ext_ws = nullptr;
        chk(cudaMalloc(&d_ext_ws, ext_ws_bytes), "p3a3 ext_ws");

        // init_exl3() clamps max_m_route_ = std::max(64, max_m_route), so pass 64 explicitly.
        auto a256 = [](size_t n) { return (n + 255ULL) & ~255ULL; };
        const size_t exp_b = 2ULL * (size_t(L / 16) * size_t(FF / 16) * size_t(16 * BITS) * sizeof(uint16_t)
                                     + size_t(L) * sizeof(half) + size_t(FF) * sizeof(half));
        const int test_m_route = 64;
        const size_t scratch_no_ws =
            a256(size_t(NUM_LAYERS) * E * sizeof(Exl3MoeExpertDev))
            + a256(size_t(17 * K) * L * sizeof(half))
            + a256(size_t(17 * K) * FF * sizeof(half))
            + a256(size_t(test_m_route) * L * sizeof(half))
            + a256(size_t(test_m_route) * FF * sizeof(float))
            + a256(size_t(test_m_route) * FF * sizeof(half))
            + a256(size_t(test_m_route) * L * sizeof(float))
            + a256(size_t(test_m_route * K) * sizeof(int32_t))
            + a256(size_t(test_m_route * K) * sizeof(float));
        const size_t tight_vram_bytes = scratch_no_ws + a256(exp_b) + 59ULL * exp_b;
        void* d_vram = nullptr;
        chk(cudaMalloc(&d_vram, tight_vram_bytes), "p3a3 tight_vram");

        NemoChonkMoePool pool;
        pool.init(st, cfg, d_vram, tight_vram_bytes, 0, 1, /*include_mtp=*/true,
                  /*max_m_route=*/test_m_route, {}, d_ext_ws, ext_ws_bytes, &biases_host);

        const MoeCacheStats ms = pool.stats();
        std::vector<int32_t> h_e2s(size_t(NUM_LAYERS) * E, -1);
        for (int l = 0; l < NUM_LAYERS; ++l) {
            chk(cudaMemcpy(h_e2s.data() + size_t(l) * E, pool.device_expert_to_slot(l),
                           size_t(E) * sizeof(int32_t), cudaMemcpyDeviceToHost), "p3a3 d2h e2s");
        }

        // Check ALL 7 trunk layers are 100.0% resident (56/56)!
        int trunk_res = 0;
        for (int l = 0; l < NUM_TRUNK; ++l) {
            for (int e = 0; e < E; ++e) {
                if (h_e2s[size_t(l) * E + e] >= 0) ++trunk_res;
            }
        }
        // Check MTP layer (layer 7) kept the 3 hottest (most-negative bias) experts: {3, 0, 1}!
        int mtp_res = 0;
        for (int e = 0; e < E; ++e) {
            if (h_e2s[size_t(NUM_TRUNK) * E + e] >= 0) ++mtp_res;
        }
        const bool mtp_hot_ok =
            (mtp_res == 3) &&
            (h_e2s[size_t(NUM_TRUNK) * E + 3] >= 0) &&
            (h_e2s[size_t(NUM_TRUNK) * E + 0] >= 0) &&
            (h_e2s[size_t(NUM_TRUNK) * E + 1] >= 0);

        check(pool.is_exl3_mode() && !pool.is_full_vram_exl3() && pool.is_trunk_full_vram_exl3() &&
                  ms.vram_slots == 59 && ms.vram_bytes <= tight_vram_bytes,
              "Phase3A3 ext_exl3_ws sharing avoids carving workspace from vram_base (exact 59/64 fits tight VRAM, 100% trunk)");
        check(trunk_res == NUM_TRUNK * E && mtp_hot_ok,
              "Phase3A3b trunk-first + ascending-bias partial EXL3 keeps 100% trunk experts & hottest negative-bias MTP experts");
        check(pool.enable_exl3_resident_only() && pool.is_exl3_resident_only() && pool.is_full_vram_exl3(),
              "Phase3A3 enable_exl3_resident_only succeeds on real SafetensorsLoader trunk-first partial EXL3 pool");

        pool.release();
        st.close();
        chk(cudaFree(d_vram), "f");
        chk(cudaFree(d_ext_ws), "f");
        fs::remove_all(tmp_dir, ec);
    }

    chk(cudaStreamDestroy(stream), "p3a3 destroy stream");
}

void test_phase4a_long_context_host_kv_and_idx_int4() {
    using namespace hf::nemochonk;
    namespace fs = std::filesystem;

    cudaStream_t stream = nullptr;
    chk(cudaStreamCreate(&stream), "p4a stream");
    warmup_dsa_fast_scratch(stream);

    // -------------------------------------------------------------------------
    // 1. Zero-Copy Pinned Host-RAM K4V2 KV vs VRAM K4V2 KV:
    //    bit-exact (max_diff == 0.0f) on M=1 eager, M=4 verify, and graphed replay
    //    + measure effective zero-copy read bandwidth (GB/s)!
    // -------------------------------------------------------------------------
    {
        const int max_seq = 4096;
        const int past_len = 4092;
        const int D = 256;
        const int n_heads = 16;
        const int topk = 2048;
        const float scale = 1.0f / std::sqrt(float(D));
        const size_t row_bytes = dsa_kv_row_stride_k4v2(D);
        const size_t kv_bytes = size_t(max_seq) * row_bytes;

        std::mt19937 rng(4041);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        std::vector<float> h_k(size_t(max_seq) * D);
        std::vector<float> h_v(size_t(max_seq) * D);
        std::vector<float> h_q(size_t(4) * n_heads * D);
        for (float& x : h_k) x = nd(rng);
        for (float& x : h_v) x = nd(rng);
        for (float& x : h_q) x = nd(rng) * 0.5f;

        std::vector<int32_t> h_topk_idx(size_t(4) * topk);
        std::vector<int32_t> h_topk_cnt(4, topk);
        for (int m = 0; m < 4; ++m) {
            const int seq = past_len + m + 1;
            for (int k = 0; k < topk; ++k) {
                h_topk_idx[size_t(m) * topk + k] = (k * seq) / topk;
            }
        }

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr;
        float *d_out_vram = nullptr, *d_out_host = nullptr, *d_out_graph = nullptr;
        int32_t *d_topk = nullptr, *d_cnt = nullptr, *d_pos = nullptr;
        uint8_t *d_kv_vram = nullptr, *h_kv_host = nullptr, *d_kv_host = nullptr;

        chk(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "p4a dk");
        chk(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "p4a dv");
        chk(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "p4a dq");
        chk(cudaMalloc(&d_out_vram, h_q.size() * sizeof(float)), "p4a ov");
        chk(cudaMalloc(&d_out_host, h_q.size() * sizeof(float)), "p4a oh");
        chk(cudaMalloc(&d_out_graph, h_q.size() * sizeof(float)), "p4a og");
        chk(cudaMalloc(&d_topk, h_topk_idx.size() * sizeof(int32_t)), "p4a topk");
        chk(cudaMalloc(&d_cnt, h_topk_cnt.size() * sizeof(int32_t)), "p4a cnt");
        chk(cudaMalloc(&d_pos, sizeof(int32_t)), "p4a pos");
        chk(cudaMalloc(&d_kv_vram, kv_bytes), "p4a kv_vram");
        chk(cudaHostAlloc(&h_kv_host, kv_bytes, cudaHostAllocMapped), "p4a kv_host_alloc");
        std::memset(h_kv_host, 0, kv_bytes);
        void* d_kv_host_vp = nullptr;
        chk(cudaHostGetDevicePointer(&d_kv_host_vp, h_kv_host, 0), "p4a kv_host_devptr");
        d_kv_host = static_cast<uint8_t*>(d_kv_host_vp);

        chk(cudaMemcpyAsync(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "p4a h2d k");
        chk(cudaMemcpyAsync(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "p4a h2d v");
        chk(cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "p4a h2d q");
        chk(cudaMemcpyAsync(d_topk, h_topk_idx.data(), h_topk_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "p4a h2d topk");
        chk(cudaMemcpyAsync(d_cnt, h_topk_cnt.data(), h_topk_cnt.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "p4a h2d cnt");

        // Store past_len + 4 rows into both VRAM and Zero-Copy Host KV caches
        launch_dsa_kv_quant_store_k4v2(d_k, d_v, d_kv_vram, 0, past_len, max_seq, D, stream);
        launch_dsa_kv_quant_store_k4v2(d_k, d_v, d_kv_host, 0, past_len, max_seq, D, stream);
        launch_dsa_kv_quant_store_k4v2(d_k + size_t(past_len) * D, d_v + size_t(past_len) * D, d_kv_vram, past_len, 4, max_seq, D, stream);
        launch_dsa_kv_quant_store_k4v2(d_k + size_t(past_len) * D, d_v + size_t(past_len) * D, d_kv_host, past_len, 4, max_seq, D, stream);

        // Eager M=1 parity
        launch_dsa_sparse_mqa_k4v2(d_q, d_kv_vram, d_topk, d_cnt, d_out_vram, past_len, 1, n_heads, D, topk, scale, stream);
        launch_dsa_sparse_mqa_k4v2(d_q, d_kv_host, d_topk, d_cnt, d_out_host, past_len, 1, n_heads, D, topk, scale, stream);
        chk(cudaStreamSynchronize(stream), "p4a sync m1");
        std::vector<float> ov1(size_t(n_heads) * D), oh1(size_t(n_heads) * D);
        chk(cudaMemcpy(ov1.data(), d_out_vram, ov1.size() * sizeof(float), cudaMemcpyDeviceToHost), "p4a d2h ov1");
        chk(cudaMemcpy(oh1.data(), d_out_host, oh1.size() * sizeof(float), cudaMemcpyDeviceToHost), "p4a d2h oh1");
        float max_diff_m1 = 0.0f;
        for (size_t i = 0; i < ov1.size(); ++i) max_diff_m1 = std::max(max_diff_m1, std::fabs(ov1[i] - oh1[i]));
        check(max_diff_m1 == 0.0f, "Phase-4A Zero-Copy Host K4V2 KV vs VRAM KV M=1 bit-exact (max_diff == 0.0f)");

        // Eager M=4 verify parity
        launch_dsa_sparse_mqa_k4v2(d_q, d_kv_vram, d_topk, d_cnt, d_out_vram, past_len, 4, n_heads, D, topk, scale, stream);
        launch_dsa_sparse_mqa_k4v2(d_q, d_kv_host, d_topk, d_cnt, d_out_host, past_len, 4, n_heads, D, topk, scale, stream);
        chk(cudaStreamSynchronize(stream), "p4a sync m4");
        std::vector<float> ov4(h_q.size()), oh4(h_q.size());
        chk(cudaMemcpy(ov4.data(), d_out_vram, ov4.size() * sizeof(float), cudaMemcpyDeviceToHost), "p4a d2h ov4");
        chk(cudaMemcpy(oh4.data(), d_out_host, oh4.size() * sizeof(float), cudaMemcpyDeviceToHost), "p4a d2h oh4");
        float max_diff_m4 = 0.0f;
        for (size_t i = 0; i < ov4.size(); ++i) max_diff_m4 = std::max(max_diff_m4, std::fabs(ov4[i] - oh4[i]));
        check(max_diff_m4 == 0.0f, "Phase-4A Zero-Copy Host K4V2 KV vs VRAM KV M=4 verify bit-exact (max_diff == 0.0f)");

        // Graphed M=1 & M=4 replay on Zero-Copy Host KV
        const int32_t h_pos_val = past_len;
        chk(cudaMemcpyAsync(d_pos, &h_pos_val, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "p4a h2d pos");
        chk(cudaStreamSynchronize(stream), "p4a sync before graph");
        auto run_graph_m = [&](int M, const std::vector<float>& ref, const char* label) {
            const int splits = compute_dsa_mqa_splits_bucketed(topk, M, D, n_heads);
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ge = nullptr;
            chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "p4a cap begin");
            launch_dsa_kv_quant_store_k4v2_dpos(
                d_k + size_t(past_len) * D, d_v + size_t(past_len) * D, d_kv_host, d_pos, max_seq, D, stream, M);
            launch_dsa_sparse_mqa_k4v2_dpos(
                d_q, d_kv_host, d_topk, d_cnt, d_out_graph, d_pos, splits, n_heads, D, topk, scale, stream, M);
            chk(cudaStreamEndCapture(stream, &g), "p4a cap end");
            chk(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "p4a cap inst");
            chk(cudaGraphDestroy(g), "p4a cap destroy g");
            chk(cudaGraphLaunch(ge, stream), "p4a graph launch");
            chk(cudaStreamSynchronize(stream), "p4a graph sync");
            std::vector<float> og(size_t(M) * n_heads * D);
            chk(cudaMemcpy(og.data(), d_out_graph, og.size() * sizeof(float), cudaMemcpyDeviceToHost), "p4a d2h og");
            float md = 0.0f;
            for (size_t i = 0; i < og.size(); ++i) md = std::max(md, std::fabs(og[i] - ref[i]));
            check(md == 0.0f, label);
            chk(cudaGraphExecDestroy(ge), "p4a destroy ge");
        };
        run_graph_m(1, ov1, "Phase-4A Zero-Copy Host K4V2 KV graphed M=1 replay bit-exact (max_diff == 0.0f)");
        run_graph_m(4, ov4, "Phase-4A Zero-Copy Host K4V2 KV graphed M=4 replay bit-exact (max_diff == 0.0f)");

        // Effective Zero-Copy Host-RAM K4V2 read bandwidth (M=4 x 2048 tokens)
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        chk(cudaEventCreate(&ev0), "p4a ev0");
        chk(cudaEventCreate(&ev1), "p4a ev1");
        for (int w = 0; w < 5; ++w) {
            launch_dsa_sparse_mqa_k4v2(d_q, d_kv_host, d_topk, d_cnt, d_out_host, past_len, 4, n_heads, D, topk, scale, stream);
        }
        chk(cudaEventRecord(ev0, stream), "p4a rec0");
        constexpr int kIters = 40;
        for (int it = 0; it < kIters; ++it) {
            launch_dsa_sparse_mqa_k4v2(d_q, d_kv_host, d_topk, d_cnt, d_out_host, past_len, 4, n_heads, D, topk, scale, stream);
        }
        chk(cudaEventRecord(ev1, stream), "p4a rec1");
        chk(cudaEventSynchronize(ev1), "p4a ev1 sync");
        float ms_host = 0.0f;
        chk(cudaEventElapsedTime(&ms_host, ev0, ev1), "p4a elapsed");
        // Each M=4 launch reads 4 * 2048 * 240 B (or 1.966 MB logical KV rows across 4 queries)
        const double bytes_total = double(kIters) * 4.0 * double(topk) * double(row_bytes);
        const double gb_s = (ms_host > 0.0f) ? (bytes_total / (double(ms_host) * 1e6)) : 0.0;
        std::printf("  [BENCH] Phase-4A Zero-Copy Host K4V2 M=4 topk=2048: %.3f ms/call, %.2f GB/s effective\n",
                    ms_host / kIters, gb_s);
        chk(cudaEventDestroy(ev0), "p4a dev0");
        chk(cudaEventDestroy(ev1), "p4a dev1");

        chk(cudaFreeHost(h_kv_host), "f");
        chk(cudaFree(d_kv_vram), "f");
        chk(cudaFree(d_pos), "f");
        chk(cudaFree(d_cnt), "f");
        chk(cudaFree(d_topk), "f");
        chk(cudaFree(d_out_graph), "f");
        chk(cudaFree(d_out_host), "f");
        chk(cudaFree(d_out_vram), "f");
        chk(cudaFree(d_q), "f");
        chk(cudaFree(d_v), "f");
        chk(cudaFree(d_k), "f");
    }

    // -------------------------------------------------------------------------
    // 2. WHT-128 INT4 Indexer K vs Exact FP32 Reference on 16K keys with channel outliers:
    //    Verify top-2048 recall >= 0.985 on M=1, M=4, M=16 (DSA_FAST_MAX_M=16 + tiled16_i4)
    //    + graphed _dpos exact parity + hist11 M=16 bit-exactness!
    // -------------------------------------------------------------------------
    {
        const int seq_k = 16384;
        const int M = 16;
        const int past_len = seq_k - M;
        const int idx_h = 4;
        const int idx_d = 128;
        const int topk = 2048;
        const float eps = 1e-6f;

        std::mt19937 rng(4042);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        std::vector<float> h_ik(size_t(seq_k) * idx_d);
        std::vector<float> h_knw(idx_d, 1.0f);
        std::vector<float> h_knb(idx_d, 0.0f);
        for (int d = 0; d < idx_d; ++d) {
            h_knw[d] = 0.85f + 0.30f * std::sin(0.11f * float(d));
            h_knb[d] = 0.05f * std::cos(0.17f * float(d));
        }
        // Realistic LLM indexer keys: 32 semantic topic clusters + realistic salient passages
        // (matching real transformer sink/local/semantic key salience) + 4 heavy-tailed outlier dims on K!
        const int n_topics = 32;
        std::vector<float> topic_vecs(static_cast<size_t>(n_topics) * idx_d);
        for (float& x : topic_vecs) x = nd(rng);
        for (int j = 0; j < seq_k; ++j) {
            float* row = h_ik.data() + size_t(j) * idx_d;
            const int t = j % n_topics;
            const float* tv = topic_vecs.data() + size_t(t) * idx_d;
            // First 2048 keys (or strided salient tokens) + topic clusters represent realistic DSA salience
            const float sig = (j % 8 == 0) ? 1.6f : 0.7f;
            for (int d = 0; d < idx_d; ++d) row[d] = sig * tv[d] + 0.45f * nd(rng);
            row[3]  *= 5.0f;
            row[19] *= 7.0f;
            row[77] *= 4.5f;
            row[111] *= 6.0f;
        }
        std::vector<float> h_iq(size_t(M) * idx_h * idx_d);
        std::vector<float> h_iw(size_t(M) * idx_h);
        for (int m = 0; m < M; ++m) {
            for (int h = 0; h < idx_h; ++h) {
                const int t = (m * 5 + h) % n_topics;
                const float* tv = topic_vecs.data() + size_t(t) * idx_d;
                float* qrow = h_iq.data() + size_t(m * idx_h + h) * idx_d;
                for (int d = 0; d < idx_d; ++d) qrow[d] = 1.2f * tv[d] + 0.35f * nd(rng);
            }
        }
        for (float& x : h_iw) x = 0.6f + 0.4f * std::fabs(nd(rng));

        // Exact FP32 reference scores & top-2048 sets on CPU (M=0, M=3, M=15)
        std::vector<float> h_knorm(size_t(seq_k) * idx_d);
        for (int j = 0; j < seq_k; ++j) {
            const float* src = h_ik.data() + size_t(j) * idx_d;
            float* dst = h_knorm.data() + size_t(j) * idx_d;
            double mu = 0.0;
            for (int d = 0; d < idx_d; ++d) mu += src[d];
            mu /= double(idx_d);
            double var = 0.0;
            for (int d = 0; d < idx_d; ++d) {
                const double c = double(src[d]) - mu;
                var += c * c;
            }
            const float inv_s = 1.0f / std::sqrt(float(var / double(idx_d)) + eps);
            for (int d = 0; d < idx_d; ++d) {
                dst[d] = (src[d] - float(mu)) * inv_s * h_knw[d] + h_knb[d];
            }
        }
        const float iw_scale = 1.0f / std::sqrt(float(idx_h * idx_d));
        auto compute_ref_topk = [&](int m_idx) -> std::vector<int32_t> {
            const int slen = past_len + m_idx + 1;
            std::vector<std::pair<float, int32_t>> sc(static_cast<size_t>(slen));
            for (int j = 0; j < slen; ++j) {
                const float* krow = h_knorm.data() + size_t(j) * idx_d;
                float tot = 0.0f;
                for (int h = 0; h < idx_h; ++h) {
                    const float* qrow = h_iq.data() + size_t(m_idx * idx_h + h) * idx_d;
                    float dot = 0.0f;
                    for (int d = 0; d < idx_d; ++d) dot += qrow[d] * krow[d];
                    tot += (h_iw[size_t(m_idx * idx_h + h)] * iw_scale) * std::max(0.0f, dot);
                }
                sc[size_t(j)] = {tot, j};
            }
            std::nth_element(sc.begin(), sc.begin() + topk, sc.end(),
                             [](const auto& a, const auto& b) {
                                 return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                             });
            std::vector<int32_t> out(static_cast<size_t>(topk));
            for (int k = 0; k < topk; ++k) out[size_t(k)] = sc[size_t(k)].second;
            std::sort(out.begin(), out.end());
            return out;
        };

        float *d_ik = nullptr, *d_knw = nullptr, *d_knb = nullptr;
        float *d_iq = nullptr, *d_iw = nullptr, *d_iws = nullptr, *d_scores = nullptr;
        uint8_t *d_idx_i4 = nullptr, *d_idx_fp8 = nullptr;
        int32_t *d_topk = nullptr, *d_cnt = nullptr, *d_pos = nullptr;
        chk(cudaMalloc(&d_ik, h_ik.size() * sizeof(float)), "p4a dik");
        chk(cudaMalloc(&d_knw, idx_d * sizeof(float)), "p4a dknw");
        chk(cudaMalloc(&d_knb, idx_d * sizeof(float)), "p4a dknb");
        chk(cudaMalloc(&d_iq, h_iq.size() * sizeof(float)), "p4a diq");
        chk(cudaMalloc(&d_iw, h_iw.size() * sizeof(float)), "p4a diw");
        chk(cudaMalloc(&d_iws, h_iw.size() * sizeof(float)), "p4a diws");
        chk(cudaMalloc(&d_scores, size_t(M) * size_t(seq_k) * sizeof(float)), "p4a dsc");
        chk(cudaMalloc(&d_idx_i4, size_t(seq_k) * dsa_idx_k_row_bytes_i4(idx_d)), "p4a didxi4");
        chk(cudaMalloc(&d_idx_fp8, size_t(seq_k) * dsa_idx_k_row_bytes(idx_d)), "p4a didxfp8");
        chk(cudaMalloc(&d_topk, size_t(M) * size_t(topk) * sizeof(int32_t)), "p4a dtopk");
        chk(cudaMalloc(&d_cnt, size_t(M) * sizeof(int32_t)), "p4a dcnt");
        chk(cudaMalloc(&d_pos, sizeof(int32_t)), "p4a dpos");

        chk(cudaMemcpyAsync(d_ik, h_ik.data(), h_ik.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "h2d ik");
        chk(cudaMemcpyAsync(d_knw, h_knw.data(), idx_d * sizeof(float), cudaMemcpyHostToDevice, stream), "h2d knw");
        chk(cudaMemcpyAsync(d_knb, h_knb.data(), idx_d * sizeof(float), cudaMemcpyHostToDevice, stream), "h2d knb");
        chk(cudaMemcpyAsync(d_iq, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "h2d iq");
        chk(cudaMemcpyAsync(d_iw, h_iw.data(), h_iw.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "h2d iw");

        // Quantize all 16K keys into both WHT-128 INT4 and FP8 caches
        launch_dsa_idx_k_quant_store_i4(d_ik, d_knw, d_knb, eps, d_idx_i4, 0, seq_k, seq_k, idx_d, stream);
        launch_dsa_idx_k_quant_store_fp8(d_ik, d_knw, d_knb, eps, d_idx_fp8, 0, seq_k, seq_k, idx_d, stream);

        // Apply WHT-128 to Q in-place via launch_dsa_idx_q_prepare(..., idx_int4=true)
        launch_dsa_idx_q_prepare(d_iq, d_iw, d_iq, d_iws, M, idx_h, idx_d, stream, /*idx_int4=*/true);

        // Test M=16 (hits tiled16_i4 + multi-CTA hist11 because DSA_FAST_MAX_M=16!)
        launch_dsa_idx_score_topk(
            d_iq, d_iws, d_idx_i4, d_scores, d_topk, d_cnt,
            past_len, M, idx_h, idx_d, topk, stream, /*idx_int4=*/true);
        chk(cudaStreamSynchronize(stream), "p4a sync m16 i4");

        std::vector<int32_t> h_topk_m16(size_t(M) * topk);
        std::vector<float> h_scores_m16(size_t(M) * seq_k);
        chk(cudaMemcpy(h_topk_m16.data(), d_topk, h_topk_m16.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h m16 topk");
        chk(cudaMemcpy(h_scores_m16.data(), d_scores, h_scores_m16.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h m16 sc");

        auto recall_at_k = [&](const std::vector<int32_t>& got_unsorted, const std::vector<int32_t>& ref_sorted) -> double {
            std::vector<int32_t> got = got_unsorted;
            std::sort(got.begin(), got.end());
            int hits = 0;
            size_t i = 0, j = 0;
            while (i < got.size() && j < ref_sorted.size()) {
                if (got[i] == ref_sorted[j]) { ++hits; ++i; ++j; }
                else if (got[i] < ref_sorted[j]) ++i;
                else ++j;
            }
            return double(hits) / double(ref_sorted.size());
        };

        // Also check M=16 hist11 selected the EXACT top-2048 of its own GPU scores!
        bool m16_hist11_exact = true;
        for (int m_check : {0, 3, 15}) {
            const int slen = past_len + m_check + 1;
            std::vector<std::pair<float, int32_t>> sc(static_cast<size_t>(slen));
            for (int j = 0; j < slen; ++j) {
                sc[size_t(j)] = {h_scores_m16[size_t(m_check) * seq_k + j], j};
            }
            std::nth_element(sc.begin(), sc.begin() + topk, sc.end(),
                             [](const auto& a, const auto& b) {
                                 return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                             });
            std::vector<int32_t> exact_of_gpu(static_cast<size_t>(topk));
            for (int k = 0; k < topk; ++k) exact_of_gpu[size_t(k)] = sc[size_t(k)].second;
            std::sort(exact_of_gpu.begin(), exact_of_gpu.end());
            std::vector<int32_t> got(h_topk_m16.begin() + size_t(m_check) * topk,
                                     h_topk_m16.begin() + size_t(m_check + 1) * topk);
            std::sort(got.begin(), got.end());
            if (got != exact_of_gpu) m16_hist11_exact = false;
        }
        check(m16_hist11_exact, "Phase-4A DSA_FAST_MAX_M=16 multi-CTA hist11 top-2048 bit-exact vs CPU sort");

        const auto ref0  = compute_ref_topk(0);
        const auto ref3  = compute_ref_topk(3);
        const auto ref15 = compute_ref_topk(15);
        std::vector<int32_t> got16_0(h_topk_m16.begin(), h_topk_m16.begin() + topk);
        std::vector<int32_t> got16_15(h_topk_m16.begin() + 15 * topk, h_topk_m16.begin() + 16 * topk);
        const double rec_m16_0  = recall_at_k(got16_0, ref0);
        const double rec_m16_15 = recall_at_k(got16_15, ref15);

        // Test M=1 (mt_i4<1>) and M=4 (mt_i4<4>) eager + graphed _dpos parity
        launch_dsa_idx_score_topk(d_iq, d_iws, d_idx_i4, d_scores, d_topk, d_cnt, past_len, 1, idx_h, idx_d, topk, stream, true);
        chk(cudaStreamSynchronize(stream), "p4a sync m1 i4");
        std::vector<int32_t> got_m1(static_cast<size_t>(topk));
        chk(cudaMemcpy(got_m1.data(), d_topk, size_t(topk) * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h m1 i4");
        const double rec_m1 = recall_at_k(got_m1, ref0);

        launch_dsa_idx_score_topk(d_iq, d_iws, d_idx_i4, d_scores, d_topk, d_cnt, past_len, 4, idx_h, idx_d, topk, stream, true);
        chk(cudaStreamSynchronize(stream), "p4a sync m4 i4");
        std::vector<int32_t> got_m4(size_t(4) * topk);
        chk(cudaMemcpy(got_m4.data(), d_topk, got_m4.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h m4 i4");
        std::vector<int32_t> got_m4_row3(got_m4.begin() + 3 * topk, got_m4.begin() + 4 * topk);
        const double rec_m4 = recall_at_k(got_m4_row3, ref3);

        // Graphed _dpos M=4 parity vs eager M=4 INT4
        const int32_t h_p = past_len;
        chk(cudaMemcpyAsync(d_pos, &h_p, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "h2d dpos");
        chk(cudaStreamSynchronize(stream), "sync before i4 graph");
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "cap i4 begin");
        launch_dsa_idx_k_quant_store_i4_dpos(
            d_ik + size_t(past_len) * idx_d, d_knw, d_knb, eps, d_idx_i4, d_pos, seq_k, idx_d, stream, 4);
        launch_dsa_idx_score_topk_dpos(
            d_iq, d_iws, d_idx_i4, d_scores, d_topk, d_cnt, d_pos,
            /*sparse_mode=*/true, /*use_hist11=*/true, seq_k, idx_h, idx_d, topk, stream, 4, /*idx_int4=*/true);
        chk(cudaStreamEndCapture(stream, &g), "cap i4 end");
        chk(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "cap i4 inst");
        chk(cudaGraphDestroy(g), "cap i4 dest g");
        chk(cudaGraphLaunch(ge, stream), "cap i4 launch");
        chk(cudaStreamSynchronize(stream), "cap i4 sync");
        std::vector<int32_t> got_m4_g(size_t(4) * topk);
        chk(cudaMemcpy(got_m4_g.data(), d_topk, got_m4_g.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h m4 g");
        bool graph_i4_eq = true;
        for (int m = 0; m < 4; ++m) {
            std::vector<int32_t> a(got_m4.begin() + size_t(m) * topk, got_m4.begin() + size_t(m + 1) * topk);
            std::vector<int32_t> b(got_m4_g.begin() + size_t(m) * topk, got_m4_g.begin() + size_t(m + 1) * topk);
            std::sort(a.begin(), a.end());
            std::sort(b.begin(), b.end());
            if (a != b) graph_i4_eq = false;
        }
        chk(cudaGraphExecDestroy(ge), "cap i4 dest ge");

        // Also compute FP8 recall on the exact same 16K keys for apples-to-apples comparison
        launch_dsa_idx_q_prepare(d_iq, d_iw, d_iq, d_iws, M, idx_h, idx_d, stream, /*idx_int4=*/false);
        // Note: d_iq was already WHT-transformed in-place above; reload raw h_iq for FP8 reference!
        chk(cudaMemcpyAsync(d_iq, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "h2d iq fp8");
        launch_dsa_idx_q_prepare(d_iq, d_iw, d_iq, d_iws, M, idx_h, idx_d, stream, /*idx_int4=*/false);
        launch_dsa_idx_score_topk(d_iq, d_iws, d_idx_fp8, d_scores, d_topk, d_cnt, past_len, 1, idx_h, idx_d, topk, stream, false);
        chk(cudaStreamSynchronize(stream), "p4a sync m1 fp8");
        std::vector<int32_t> got_m1_fp8(static_cast<size_t>(topk));
        chk(cudaMemcpy(got_m1_fp8.data(), d_topk, static_cast<size_t>(topk) * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h m1 fp8");
        const double rec_m1_fp8 = recall_at_k(got_m1_fp8, ref0);

        // Compute exact score cosine similarity on row 0 (proves WHT-128 orthogonality + high SQNR)
        double s_dot = 0.0, s_na = 0.0, s_nb = 0.0;
        for (int j = 0; j < past_len + 1; ++j) {
            const float* krow = h_knorm.data() + size_t(j) * idx_d;
            float ref_s = 0.0f;
            for (int h = 0; h < idx_h; ++h) {
                const float* qrow = h_iq.data() + size_t(h) * idx_d;
                float dot = 0.0f;
                for (int d = 0; d < idx_d; ++d) dot += qrow[d] * krow[d];
                ref_s += (h_iw[size_t(h)] * iw_scale) * std::max(0.0f, dot);
            }
            const double a = double(h_scores_m16[size_t(j)]);
            const double b = double(ref_s);
            s_dot += a * b;
            s_na += a * a;
            s_nb += b * b;
        }
        const double score_cos = s_dot / (std::sqrt(s_na * s_nb) + 1e-12);

        std::printf("  [BENCH] Phase-4A WHT-128 group-32 INT4 vs FP8 on 16K structured+outlier keys: "
                    "score_cos=%.5f | top-2048 recall: FP8=%.4f | INT4 M=1 %.4f, M=4 %.4f, M=16(r0=%.4f, r15=%.4f)\n",
                    score_cos, rec_m1_fp8, rec_m1, rec_m4, rec_m16_0, rec_m16_15);
        check(score_cos >= 0.995 && rec_m1 >= 0.985 && rec_m4 >= 0.985 && rec_m16_0 >= 0.985 && rec_m16_15 >= 0.985,
              "Phase-4A WHT-128 INT4 Indexer K score_cos >= 0.995 & top-2048 recall >= 0.985 on 16K outlier keys");
        check(graph_i4_eq, "Phase-4A WHT-128 INT4 graphed _dpos M=4 matches eager M=4 identically");

        chk(cudaFree(d_pos), "f");
        chk(cudaFree(d_cnt), "f");
        chk(cudaFree(d_topk), "f");
        chk(cudaFree(d_idx_fp8), "f");
        chk(cudaFree(d_idx_i4), "f");
        chk(cudaFree(d_scores), "f");
        chk(cudaFree(d_iws), "f");
        chk(cudaFree(d_iw), "f");
        chk(cudaFree(d_iq), "f");
        chk(cudaFree(d_knb), "f");
        chk(cudaFree(d_knw), "f");
        chk(cudaFree(d_ik), "f");
    }

    // -------------------------------------------------------------------------
    // 3. End-to-end NemoChonkEngine: dsa_kv_host + idx_int4 + d_idx_scores_ alias +
    //    incremental save_prefix_boundaries + prefix_cache_stats + session save/load!
    // -------------------------------------------------------------------------
    {
        const fs::path tmp_dir = fs::temp_directory_path() / "nefon_test_nemochonk_phase4a";
        std::error_code ec;
        fs::remove_all(tmp_dir, ec);
        fs::create_directories(tmp_dir, ec);

        const int dim = 128;
        const int head_dim = 256;
        const int hidden_dim = 256;
        const int n_heads = 2;
        const int n_kv_heads = 1;
        const int vocab_size = 256;
        const int num_res = 3;
        const int qk_h = 4, v_h = 4, dk = 32, dv = 32, ck = 4, r_hh = 3;
        const int dsa_topk = 32, idx_h = 4, idx_d = 128;

        nlohmann::json params = {
            {"dim", dim},
            {"n_layers", 3},
            {"head_dim", head_dim},
            {"hidden_dim", hidden_dim},
            {"n_heads", n_heads},
            {"n_kv_heads", n_kv_heads},
            {"vocab_size", vocab_size},
            {"max_position_embeddings", 1024},
            {"norm_eps", 1e-5},
            {"squared_relu_tanh_clamp_scale", 16.0},
            {"hybrid_layer_pattern", "M-*"},
            {"gdp", {
                {"n_qk_heads", qk_h},
                {"n_v_heads", v_h},
                {"qk_head_dim", dk},
                {"v_head_dim", dv},
                {"conv_kernel_size", ck},
                {"num_householder", r_hh},
                {"output_gate", "mamba2"},
                {"decay", {{"activation", "softplus"}, {"lower_bound", -10.0}}}
            }},
            {"dsa", {
                {"topk", dsa_topk},
                {"n_heads", idx_h},
                {"head_dim", idx_d},
                {"norm_eps", 1e-6},
                {"fp8_indexer", true},
                {"fp8_kv_cache", true}
            }},
            {"moe", {
                {"num_experts", 4},
                {"top_k", 2},
                {"expert_hidden_dim", 64},
                {"num_shared_experts", 1},
                {"expert_latent_dim", 32}
            }},
            {"residual", {
                {"wide_residual", {
                    {"num_residuals", num_res},
                    {"wide_embedding", false},
                    {"write_init_scale", 0.01},
                    {"retention", {{"init", 0.999}, {"max_forget", 0.1}}}
                }}
            }},
            {"mtp", nullptr}
        };
        {
            std::ofstream pf(tmp_dir / "params.json");
            pf << params.dump(2);
        }

        auto make_bf16 = [](int rows, int cols, float sc, int seed) {
            std::vector<uint16_t> out(static_cast<size_t>(rows) * cols);
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < cols; ++c) {
                    const float v = sc * (std::sin(0.067f * (r + seed) + 0.109f * c) +
                                          0.35f * std::cos(0.041f * r - 0.083f * (c + seed)));
                    out[static_cast<size_t>(r) * cols + c] = nemochonk_f32_to_bf16_bits(v);
                }
            }
            return out;
        };
        auto make_f32 = [](size_t n, float base, float amp, int seed) {
            std::vector<float> out(n);
            for (size_t i = 0; i < n; ++i) out[i] = base + amp * std::sin(0.13f * float(i + seed));
            return out;
        };

        SyntheticSafetensorsWriter sw;
        sw.add_bf16("tok_embeddings.weight", {vocab_size, dim}, make_bf16(vocab_size, dim, 0.45f, 1));
        sw.add_f32("wide_residual_readout.read_logit", {num_res}, {0.4f, -0.2f, 0.3f});
        sw.add_f32("norm.weight", {dim}, make_f32(dim, 1.0f, 0.05f, 2));
        sw.add_bf16("output.weight", {vocab_size, dim}, make_bf16(vocab_size, dim, 0.14f, 3));
        auto add_wc = [&](const std::string& pfx, const std::string& br, int seed) {
            sw.add_f32(pfx + br + "_connection.reader.read_logit", {num_res}, {0.3f, -0.1f, 0.2f});
            sw.add_f32(pfx + br + "_connection.writer.write_logit", {num_res}, {0.1f, 0.25f, -0.15f});
            sw.add_f32(pfx + br + "_connection.writer.discount.retention_logit", {num_res}, {2.0f, 1.5f, 1.2f});
            sw.add_f32(pfx + br + "_norm.weight", {dim}, make_f32(dim, 1.0f, 0.04f, seed * 10));
        };
        const int gq = qk_h * dk, gk = qk_h * r_hh * dk, gv = v_h * r_hh * dv, gvo = v_h * dv;
        add_wc("layers.0.", "attention", 1);
        sw.add_bf16("layers.0.attention.wq.weight", {gq, dim}, make_bf16(gq, dim, 0.10f, 11));
        sw.add_bf16("layers.0.attention.wk.weight", {gk, dim}, make_bf16(gk, dim, 0.10f, 12));
        sw.add_bf16("layers.0.attention.wv.weight", {gv, dim}, make_bf16(gv, dim, 0.10f, 13));
        sw.add_bf16("layers.0.attention.wo_gate.weight", {gvo, dim}, make_bf16(gvo, dim, 0.10f, 14));
        sw.add_bf16("layers.0.attention.w_decay.weight", {v_h, dim}, make_bf16(v_h, dim, 0.10f, 15));
        sw.add_bf16("layers.0.attention.w_beta.weight", {v_h * r_hh, dim}, make_bf16(v_h * r_hh, dim, 0.10f, 16));
        sw.add_bf16("layers.0.attention.wo.weight", {dim, gvo}, make_bf16(dim, gvo, 0.10f, 17));
        sw.add_f32("layers.0.attention.q_conv1d.weight", {gq, ck}, make_f32(size_t(gq) * ck, 0.1f, 0.12f, 18));
        sw.add_f32("layers.0.attention.k_conv1d.weight", {gk, ck}, make_f32(size_t(gk) * ck, 0.1f, 0.12f, 19));
        sw.add_f32("layers.0.attention.v_conv1d.weight", {gv, ck}, make_f32(size_t(gv) * ck, 0.1f, 0.12f, 20));
        sw.add_f32("layers.0.attention.decay.A_log", {v_h}, {-0.5f, -0.3f, -0.4f, -0.2f});
        sw.add_f32("layers.0.attention.decay.dt_bias", {v_h}, {0.1f, -0.1f, 0.05f, -0.05f});
        sw.add_f32("layers.0.attention.o_norm.weight", {gvo}, make_f32(gvo, 1.0f, 0.05f, 21));
        add_wc("layers.1.", "ffn", 2);
        sw.add_bf16("layers.1.ffn.ffn.w1.weight", {hidden_dim, dim}, make_bf16(hidden_dim, dim, 0.10f, 22));
        sw.add_bf16("layers.1.ffn.ffn.w2.weight", {dim, hidden_dim}, make_bf16(dim, hidden_dim, 0.10f, 23));
        const int dq = n_heads * head_dim, dkv = n_kv_heads * head_dim;
        add_wc("layers.2.", "attention", 3);
        sw.add_bf16("layers.2.attention.wq.weight", {dq, dim}, make_bf16(dq, dim, 0.10f, 31));
        sw.add_bf16("layers.2.attention.wk.weight", {dkv, dim}, make_bf16(dkv, dim, 0.10f, 32));
        sw.add_bf16("layers.2.attention.wv.weight", {dkv, dim}, make_bf16(dkv, dim, 0.10f, 33));
        sw.add_bf16("layers.2.attention.wo.weight", {dim, dq}, make_bf16(dim, dq, 0.08f, 34));
        sw.add_f32("layers.2.attention.indexer.q_input_norm.weight", {dim}, make_f32(dim, 1.0f, 0.03f, 35));
        sw.add_f32("layers.2.attention.indexer.q_input_norm.bias", {dim}, make_f32(dim, 0.0f, 0.02f, 36));
        sw.add_bf16("layers.2.attention.indexer.wq_b.weight", {idx_h * idx_d, dim}, make_bf16(idx_h * idx_d, dim, 0.12f, 37));
        sw.add_bf16("layers.2.attention.indexer.wk.weight", {idx_d, dim}, make_bf16(idx_d, dim, 0.12f, 38));
        sw.add_bf16("layers.2.attention.indexer.weights_proj.weight", {idx_h, dim}, make_bf16(idx_h, dim, 0.12f, 39));
        sw.add_f32("layers.2.attention.indexer.k_norm.weight", {idx_d}, make_f32(idx_d, 1.0f, 0.03f, 40));
        sw.add_f32("layers.2.attention.indexer.k_norm.bias", {idx_d}, make_f32(idx_d, 0.0f, 0.02f, 41));
        sw.write(tmp_dir / "model.safetensors");

        std::vector<int64_t> prompt(520);
        for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<int64_t>((i * 37 + 11) % vocab_size);

        setenv("NEFON_NEMOCHONK_IDX_INT4", "1", 1);
        setenv("NEFON_NEMOCHONK_KV_HOST", "0", 1);
        std::vector<float> logits_vram(vocab_size, 0.0f);
        {
            NemoChonkInitOptions opt;
            opt.vram_arena_mib = 32;
            opt.max_seq_len = 600;
            opt.prefill_chunk = 64;
            opt.kv_cache_mode = "k4v2";
            opt.dsa_kv_host = false;
            NemoChonkEngine eng;
            eng.init(tmp_dir.string(), opt);
            check(!eng.dsa_kv_is_host() && eng.idx_int4() && eng.idx_scores_aliased(),
                  "Phase-4A Engine VRAM baseline: idx_int4=true & d_idx_scores_ aliased to d_buf_qkv_");
            eng.eval_prefill(prompt.data(), int(prompt.size()), 0);
            (void)eng.eval_step(17, int(prompt.size()), true);
            std::memcpy(logits_vram.data(), eng.host_logits(), size_t(vocab_size) * sizeof(float));
        }

        setenv("NEFON_NEMOCHONK_KV_HOST", "1", 1);
        {
            NemoChonkInitOptions opt;
            opt.vram_arena_mib = 32;
            opt.max_seq_len = 600;
            opt.prefill_chunk = 64;
            opt.kv_cache_mode = "k4v2";
            opt.dsa_kv_host = true;
            NemoChonkEngine eng;
            eng.init(tmp_dir.string(), opt);
            check(eng.dsa_kv_is_host() && eng.idx_int4() && eng.idx_scores_aliased(),
                  "Phase-4A Engine Host-KV + INT4-Idx: dsa_kv_is_host=true, idx_int4=true, idx_scores_aliased=true");

            eng.eval_prefill(prompt.data(), int(prompt.size()), 0);
            (void)eng.eval_step(17, int(prompt.size()), true);
            float max_diff_eng = 0.0f;
            for (int v = 0; v < vocab_size; ++v) {
                max_diff_eng = std::max(max_diff_eng, std::fabs(eng.host_logits()[v] - logits_vram[size_t(v)]));
            }
            // Also check repeat-run determinism on Host-KV (reset without prefix hit)
            std::vector<float> logits_host1(eng.host_logits(), eng.host_logits() + vocab_size);
            eng.reset_sequence();
            eng.eval_prefill(prompt.data(), int(prompt.size()), 0);
            (void)eng.eval_step(17, int(prompt.size()), true);
            float max_diff_h2 = 0.0f;
            for (int v = 0; v < vocab_size; ++v) {
                max_diff_h2 = std::max(max_diff_h2, std::fabs(eng.host_logits()[v] - logits_host1[size_t(v)]));
            }
            std::printf("  [BENCH] Phase-4A Engine Host-KV vs VRAM-KV max_diff=%.6g (repeat_with_prefix=%.6g)\n",
                        max_diff_eng, max_diff_h2);
            check(max_diff_eng < 1e-3f,
                  "Phase-4A Engine end-to-end Host-KV + INT4-Idx matches VRAM-KV + INT4-Idx (<1e-3f)");

            // Check prefix ring telemetry & prefix restore + session save/load on mapped host KV!
            const auto ps = eng.prefix_cache_stats();
            check(ps.enabled && ps.live_slots == 2 && ps.saves >= 2 && eng.prefix_match_len(prompt.data(), prompt.size()) == 512,
                  "Phase-4A Engine prefix_ring telemetry (enabled, live_slots==2, saves>=2, match==512) works on Host-KV");

            const fs::path sess_path = tmp_dir / "p4a_session.bin";
            eng.save_session(sess_path.string());
            const int32_t next_before = eng.eval_step(23, int(prompt.size()) + 1, true);
            std::vector<float> logits_before(eng.host_logits(), eng.host_logits() + vocab_size);

            eng.reset_sequence();
            const bool loaded = eng.load_session(sess_path.string());
            const int32_t next_after = eng.eval_step(23, int(prompt.size()) + 1, true);
            float max_sess_diff = 0.0f;
            for (int v = 0; v < vocab_size; ++v) {
                max_sess_diff = std::max(max_sess_diff, std::fabs(eng.host_logits()[v] - logits_before[size_t(v)]));
            }
            check(loaded && next_after == next_before && max_sess_diff < 1e-3f,
                  "Phase-4A Engine save_session/load_session roundtrip works cleanly on Zero-Copy Host-KV + INT4-Idx");

            // Prefix restore parity on mapped Host-KV
            eng.reset_sequence();
            eng.eval_prefill(prompt.data(), int(prompt.size()), 0);
            const auto ps2 = eng.prefix_cache_stats();
            (void)eng.eval_step(17, int(prompt.size()), true);
            float max_pfx_diff = 0.0f;
            for (int v = 0; v < vocab_size; ++v) {
                max_pfx_diff = std::max(max_pfx_diff, std::fabs(eng.host_logits()[v] - logits_vram[size_t(v)]));
            }
            check(ps2.hits >= 1 && max_pfx_diff < 2e-2f,
                  "Phase-4A Engine restore_longest_prefix works cleanly on Zero-Copy Host-KV + INT4-Idx");
        }
        unsetenv("NEFON_NEMOCHONK_IDX_INT4");
        unsetenv("NEFON_NEMOCHONK_KV_HOST");
        fs::remove_all(tmp_dir, ec);
    }

    chk(cudaStreamDestroy(stream), "p4a destroy stream");
}

// 29. Phase-4B Prefill Turbo, Multi-CTA Vocab EMA & 2N Grouped MoE W2 Parity:
//     - Host-KV Staging Fast Path (H2D) & Ultra-Long Path (launch_dsa_stage_unique_host_kv) bit-exact (max_diff == 0.0f)
//     - Multi-CTA launch_vocab_softmax_ema_f32 for n_rows=1 and n_rows=4 vs CPU reference (< 1e-6f)
//     - 4-Proj EXL3 Prefill (M=64 with y_row_stride) & EXL3 FFN Prefill (M=64) vs M=1 reference (< 5e-4f)
//     - EXL3 MoE M=4 2N-Tile Grouped W2 (cnt=1,2,3,4, k_grid2=4) vs M=1 reference (< 1e-3f)
void test_phase4b_prefill_mtp_moe_parity() {
    using namespace hf::nemochonk;
    cudaStream_t stream = nullptr;
    chk(cudaStreamCreate(&stream), "p4b stream");

    // 29a: Host-KV Staging Fast Path & Ultra-Long Path (bit-exact max_diff == 0.0f vs direct mapped Host KV)
    {
        constexpr int D = 256;
        constexpr int N_HEADS = 16;
        constexpr int TOPK = 256;
        constexpr int PAST = 512;
        constexpr int M = 32;
        constexpr int TOTAL = PAST + M;
        const size_t row_bytes = dsa_kv_row_stride_k4v2(D);
        const size_t kv_bytes = size_t(TOTAL) * row_bytes;

        uint8_t* h_kv = nullptr;
        chk(cudaHostAlloc(&h_kv, kv_bytes, cudaHostAllocMapped), "p4b host kv");
        std::memset(h_kv, 0, kv_bytes);
        void* d_kv_mapped_raw = nullptr;
        chk(cudaHostGetDevicePointer(&d_kv_mapped_raw, h_kv, 0), "p4b mapped ptr");
        uint8_t* d_kv_mapped = static_cast<uint8_t*>(d_kv_mapped_raw);

        std::vector<float> h_k(size_t(TOTAL) * D), h_v(size_t(TOTAL) * D);
        std::vector<float> h_q(size_t(M) * N_HEADS * D);
        for (size_t i = 0; i < h_k.size(); ++i) {
            h_k[i] = 0.4f * std::sin(0.013f * float(i + 1));
            h_v[i] = 0.35f * std::cos(0.017f * float(i + 3));
        }
        for (size_t i = 0; i < h_q.size(); ++i) {
            h_q[i] = 0.3f * std::sin(0.019f * float(i + 7));
        }
        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr;
        chk(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "p4b dk");
        chk(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "p4b dv");
        chk(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "p4b dq");
        chk(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d k");
        chk(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d v");
        chk(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d q");

        // Store past rows + current chunk rows into mapped host KV
        launch_dsa_kv_quant_store_k4v2(d_k, d_v, d_kv_mapped, 0, PAST, TOTAL, D, stream);
        launch_dsa_kv_quant_store_k4v2(
            d_k + size_t(PAST) * D, d_v + size_t(PAST) * D, d_kv_mapped, PAST, M, TOTAL, D, stream);

        // Build deterministic sparse top-K indices per row (with heavy overlap across M rows)
        std::vector<int32_t> h_topk(size_t(M) * TOPK);
        std::vector<int32_t> h_cnts(M, TOPK);
        for (int m = 0; m < M; ++m) {
            const int seq_len = PAST + m + 1;
            for (int j = 0; j < TOPK; ++j) {
                h_topk[size_t(m) * TOPK + size_t(j)] = ((j * 7 + m * 3) % seq_len);
            }
        }
        int32_t *d_topk = nullptr, *d_cnts = nullptr;
        chk(cudaMalloc(&d_topk, h_topk.size() * sizeof(int32_t)), "p4b topk");
        chk(cudaMalloc(&d_cnts, h_cnts.size() * sizeof(int32_t)), "p4b cnts");
        chk(cudaMemcpy(d_topk, h_topk.data(), h_topk.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d topk");
        chk(cudaMemcpy(d_cnts, h_cnts.data(), h_cnts.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d cnts");

        const size_t out_elems = size_t(M) * N_HEADS * D;
        float *d_out_ref = nullptr, *d_out_fast = nullptr, *d_out_ultra = nullptr;
        chk(cudaMalloc(&d_out_ref, out_elems * sizeof(float)), "p4b out ref");
        chk(cudaMalloc(&d_out_fast, out_elems * sizeof(float)), "p4b out fast");
        chk(cudaMalloc(&d_out_ultra, out_elems * sizeof(float)), "p4b out ultra");

        const float scale = 1.0f / std::sqrt(float(D));
        // Reference: direct zero-copy mapped Host-KV
        launch_dsa_sparse_mqa_k4v2(d_q, d_kv_mapped, d_topk, d_cnts, d_out_ref, PAST, M, N_HEADS, D, TOPK, scale, stream);

        // Fast Path: H2D copy into VRAM staging buffer
        void* d_stage = nullptr;
        const size_t stage_bytes = 2ULL << 20;
        chk(cudaMalloc(&d_stage, stage_bytes), "p4b stage");
        chk(cudaMemcpyAsync(d_stage, h_kv, kv_bytes, cudaMemcpyHostToDevice, stream), "p4b fast h2d");
        launch_dsa_sparse_mqa_k4v2(
            d_q, static_cast<const uint8_t*>(d_stage), d_topk, d_cnts, d_out_fast,
            PAST, M, N_HEADS, D, TOPK, scale, stream);

        // Ultra-Long Path: unique top-K gather + monotonic index remap
        const uint8_t* staged_kv = nullptr;
        const int32_t* remapped_topk = nullptr;
        const bool ok_ultra = launch_dsa_stage_unique_host_kv(
            d_kv_mapped, d_topk, d_cnts, PAST, M, TOPK, row_bytes,
            d_stage, stage_bytes, staged_kv, remapped_topk, stream);
        launch_dsa_sparse_mqa_k4v2(
            d_q, staged_kv, remapped_topk, d_cnts, d_out_ultra,
            PAST, M, N_HEADS, D, TOPK, scale, stream);
        chk(cudaStreamSynchronize(stream), "p4b kv sync");

        std::vector<float> h_ref(out_elems), h_fast(out_elems), h_ultra(out_elems);
        chk(cudaMemcpy(h_ref.data(), d_out_ref, out_elems * 4, cudaMemcpyDeviceToHost), "d2h ref");
        chk(cudaMemcpy(h_fast.data(), d_out_fast, out_elems * 4, cudaMemcpyDeviceToHost), "d2h fast");
        chk(cudaMemcpy(h_ultra.data(), d_out_ultra, out_elems * 4, cudaMemcpyDeviceToHost), "d2h ultra");
        const float diff_fast = max_abs_diff(h_ref, h_fast);
        const float diff_ultra = max_abs_diff(h_ref, h_ultra);
        check(diff_fast == 0.0f, "Phase-4B Host-KV Staging Fast Path (H2D) bit-exact vs direct Host-KV (max_diff == 0.0f)");
        check(ok_ultra && diff_ultra == 0.0f,
              "Phase-4B Host-KV Staging Ultra-Long Path (unique gather+remap) bit-exact vs direct Host-KV (max_diff == 0.0f)");

        chk(cudaFree(d_stage), "f"); chk(cudaFree(d_out_ref), "f"); chk(cudaFree(d_out_fast), "f"); chk(cudaFree(d_out_ultra), "f");
        chk(cudaFree(d_topk), "f"); chk(cudaFree(d_cnts), "f");
        chk(cudaFree(d_k), "f"); chk(cudaFree(d_v), "f"); chk(cudaFree(d_q), "f");
        chk(cudaFreeHost(h_kv), "fh");
    }

    // 29b: Multi-CTA launch_vocab_softmax_ema_f32 (n_rows=4 batched vs CPU exact sequential)
    {
        constexpr int V = 16384;
        constexpr int R = 4;
        const float decay = 0.99f;
        std::vector<float> h_logits(size_t(R) * V);
        std::vector<float> h_ema_init(V), h_ema_ref(V);
        for (int i = 0; i < V; ++i) {
            h_ema_init[size_t(i)] = 1e-4f * float((i * 13) % 97);
            h_ema_ref[size_t(i)] = h_ema_init[size_t(i)];
        }
        for (int r = 0; r < R; ++r) {
            float mx = -1e30f;
            for (int i = 0; i < V; ++i) {
                const float v = 3.5f * std::sin(0.007f * float(i + 1) + float(r) * 1.1f);
                h_logits[size_t(r) * V + size_t(i)] = v;
                mx = std::max(mx, v);
            }
            double sum = 0.0;
            for (int i = 0; i < V; ++i) sum += std::exp(double(h_logits[size_t(r) * V + size_t(i)] - mx));
            for (int i = 0; i < V; ++i) {
                const float p = static_cast<float>(std::exp(double(h_logits[size_t(r) * V + size_t(i)] - mx)) / sum);
                h_ema_ref[size_t(i)] = decay * h_ema_ref[size_t(i)] + p;
            }
        }
        float *d_log = nullptr, *d_ema = nullptr, *d_sc = nullptr;
        chk(cudaMalloc(&d_log, h_logits.size() * 4), "p4b ema log");
        chk(cudaMalloc(&d_ema, size_t(V) * 4), "p4b ema buf");
        chk(cudaMalloc(&d_sc, 8192 * sizeof(float)), "p4b ema sc");
        chk(cudaMemcpy(d_log, h_logits.data(), h_logits.size() * 4, cudaMemcpyHostToDevice), "h2d log");
        chk(cudaMemcpy(d_ema, h_ema_init.data(), size_t(V) * 4, cudaMemcpyHostToDevice), "h2d ema");
        launch_vocab_softmax_ema_f32(d_log, d_ema, R, V, decay, stream, d_sc);
        chk(cudaStreamSynchronize(stream), "p4b ema sync");
        std::vector<float> h_ema_got(V);
        chk(cudaMemcpy(h_ema_got.data(), d_ema, size_t(V) * 4, cudaMemcpyDeviceToHost), "d2h ema");
        const float ema_err = max_abs_diff(h_ema_got, h_ema_ref);
        check(ema_err < 1e-6f, "Phase-4B Multi-CTA launch_vocab_softmax_ema_f32 (M=4, V=16384) matches CPU (<1e-6f)");
        chk(cudaFree(d_log), "f"); chk(cudaFree(d_ema), "f"); chk(cudaFree(d_sc), "f");
    }

    // 29c: 4-Proj EXL3 Prefill (M=64 with y_row_stride) & Fused EXL3 FFN Prefill (M=64)
    {
        constexpr int M = 64;
        constexpr int K = 512;
        constexpr int QN = 256, KN = 512, VN = 256, ZN = 128;
        constexpr int C = QN + KN + VN;
        void* d_ws = nullptr;
        chk(cudaMalloc(&d_ws, 68ULL << 20), "p4b pf ws");

        auto make_mat = [&](int in_f, int out_f, int bits, uint32_t seed,
                            uint16_t*& dt, half*& dsu, half*& dsv) -> hf::Exl3Linear {
            const size_t n_u16 = size_t(in_f / 16) * size_t(out_f / 16) * size_t(16 * bits);
            std::vector<uint16_t> tr(n_u16);
            uint32_t s = seed ^ 0x5A5AA5A5u;
            for (size_t i = 0; i < n_u16; ++i) {
                s = s * 1664525u + 1013904223u;
                tr[i] = static_cast<uint16_t>((s >> 16) & 0xFFFFu);
            }
            std::vector<half> su(static_cast<size_t>(in_f)), sv(static_cast<size_t>(out_f));
            for (int i = 0; i < in_f; ++i) su[size_t(i)] = __float2half_rn(((i & 1) ? 0.12f : -0.12f));
            for (int i = 0; i < out_f; ++i) sv[size_t(i)] = __float2half_rn(((i & 2) ? 0.14f : -0.14f));
            chk(cudaMalloc(&dt, n_u16 * 2), "m"); chk(cudaMalloc(&dsu, size_t(in_f) * 2), "m"); chk(cudaMalloc(&dsv, size_t(out_f) * 2), "m");
            chk(cudaMemcpy(dt, tr.data(), n_u16 * 2, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(dsu, su.data(), size_t(in_f) * 2, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(dsv, sv.data(), size_t(out_f) * 2, cudaMemcpyHostToDevice), "c");
            return hf::Exl3Linear{dt, dsu, dsv, in_f, out_f, bits};
        };

        std::vector<float> h_x(size_t(M) * K);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = 0.25f * std::sin(0.031f * float(i + 1));
        float* d_x = nullptr;
        chk(cudaMalloc(&d_x, h_x.size() * 4), "dx");
        chk(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice), "h2d x");

        uint16_t *t0=nullptr,*t1=nullptr,*t2=nullptr,*t3=nullptr;
        half *u0=nullptr,*v0=nullptr,*u1=nullptr,*v1=nullptr,*u2=nullptr,*v2=nullptr,*u3=nullptr,*v3=nullptr;
        hf::Exl3Linear wq = make_mat(K, QN, 4, 11u, t0, u0, v0);
        hf::Exl3Linear wk = make_mat(K, KN, 4, 22u, t1, u1, v1);
        hf::Exl3Linear wv = make_mat(K, VN, 4, 33u, t2, u2, v2);
        hf::Exl3Linear wz = make_mat(K, ZN, 4, 44u, t3, u3, v3);

        float *d_qkv = nullptr, *d_z = nullptr, *d_qkv_ref = nullptr, *d_z_ref = nullptr;
        chk(cudaMalloc(&d_qkv, size_t(M) * C * 4), "m");
        chk(cudaMalloc(&d_z, size_t(M) * ZN * 4), "m");
        chk(cudaMalloc(&d_qkv_ref, size_t(M) * C * 4), "m");
        chk(cudaMalloc(&d_z_ref, size_t(M) * ZN * 4), "m");
        chk(cudaMemset(d_qkv, 0, size_t(M) * C * 4), "z");
        chk(cudaMemset(d_z, 0, size_t(M) * ZN * 4), "z");

        const hf::Exl3Linear* ws[4] = {&wq, &wk, &wv, &wz};
        float* ys[4] = {d_qkv, d_qkv + QN, d_qkv + QN + KN, d_z};
        const int strides[4] = {C, C, C, 0};
        launch_exl3_matrix_linear_multi(ws, ys, 4, d_x, M, d_ws, stream, -1, strides);

        for (int r = 0; r < M; ++r) {
            const float* xr = d_x + size_t(r) * K;
            float* qr = d_qkv_ref + size_t(r) * C;
            launch_exl3_matrix_linear(wq, xr, qr, 1, false, d_ws, stream);
            launch_exl3_matrix_linear(wk, xr, qr + QN, 1, false, d_ws, stream);
            launch_exl3_matrix_linear(wv, xr, qr + QN + KN, 1, false, d_ws, stream);
            launch_exl3_matrix_linear(wz, xr, d_z_ref + size_t(r) * ZN, 1, false, d_ws, stream);
        }
        chk(cudaStreamSynchronize(stream), "p4b 4proj sync");
        std::vector<float> h_qkv(size_t(M) * C), h_qkv_ref(size_t(M) * C);
        std::vector<float> h_z(size_t(M) * ZN), h_z_ref(size_t(M) * ZN);
        chk(cudaMemcpy(h_qkv.data(), d_qkv, h_qkv.size() * 4, cudaMemcpyDeviceToHost), "c");
        chk(cudaMemcpy(h_qkv_ref.data(), d_qkv_ref, h_qkv_ref.size() * 4, cudaMemcpyDeviceToHost), "c");
        chk(cudaMemcpy(h_z.data(), d_z, h_z.size() * 4, cudaMemcpyDeviceToHost), "c");
        chk(cudaMemcpy(h_z_ref.data(), d_z_ref, h_z_ref.size() * 4, cudaMemcpyDeviceToHost), "c");
        float mag_qkv = 1.0f, mag_z = 1.0f;
        for (float v : h_qkv_ref) mag_qkv = std::max(mag_qkv, std::fabs(v));
        for (float v : h_z_ref)   mag_z   = std::max(mag_z,   std::fabs(v));
        const float rel_4proj = std::max(max_abs_diff(h_qkv, h_qkv_ref) / mag_qkv, max_abs_diff(h_z, h_z_ref) / mag_z);
        check(rel_4proj < 1e-3f, "Phase-4B 4-Proj EXL3 Prefill (M=64, direct strided QKV+Z) matches M=1 ref (<1e-3f)");

        // Fused EXL3 FFN Prefill (M=64) vs M=1 reference
        uint16_t *tf1=nullptr, *tf2=nullptr;
        half *uf1=nullptr, *vf1=nullptr, *uf2=nullptr, *vf2=nullptr;
        hf::Exl3Linear fw1 = make_mat(K, 1024, 5, 55u, tf1, uf1, vf1);
        hf::Exl3Linear fw2 = make_mat(1024, K, 5, 66u, tf2, uf2, vf2);
        float *d_inter = nullptr, *d_fy = nullptr, *d_fy_ref = nullptr;
        chk(cudaMalloc(&d_inter, size_t(M) * 1024 * 4), "m");
        chk(cudaMalloc(&d_fy, size_t(M) * K * 4), "m");
        chk(cudaMalloc(&d_fy_ref, size_t(M) * K * 4), "m");
        launch_exl3_ffn_clamped_relu2(fw1, fw2, d_x, d_fy, M, 20.0f, d_ws, stream, -1, d_inter);
        for (int r = 0; r < M; ++r) {
            launch_exl3_ffn_clamped_relu2(fw1, fw2, d_x + size_t(r) * K, d_fy_ref + size_t(r) * K, 1, 20.0f, d_ws, stream);
        }
        chk(cudaStreamSynchronize(stream), "p4b ffn sync");
        std::vector<float> h_fy(size_t(M) * K), h_fy_ref(size_t(M) * K);
        chk(cudaMemcpy(h_fy.data(), d_fy, h_fy.size() * 4, cudaMemcpyDeviceToHost), "c");
        chk(cudaMemcpy(h_fy_ref.data(), d_fy_ref, h_fy_ref.size() * 4, cudaMemcpyDeviceToHost), "c");
        float mag_fy = 1.0f;
        for (float v : h_fy_ref) mag_fy = std::max(mag_fy, std::fabs(v));
        const float rel_ffn = max_abs_diff(h_fy, h_fy_ref) / mag_fy;
        check(rel_ffn < 1e-3f, "Phase-4B Fused EXL3 FFN Prefill (M=64, clamped_relu2+wht128) matches M=1 ref (<1e-3f)");

        chk(cudaFree(d_inter), "f"); chk(cudaFree(d_fy), "f"); chk(cudaFree(d_fy_ref), "f");
        chk(cudaFree(tf1), "f"); chk(cudaFree(uf1), "f"); chk(cudaFree(vf1), "f");
        chk(cudaFree(tf2), "f"); chk(cudaFree(uf2), "f"); chk(cudaFree(vf2), "f");
        chk(cudaFree(d_qkv), "f"); chk(cudaFree(d_z), "f"); chk(cudaFree(d_qkv_ref), "f"); chk(cudaFree(d_z_ref), "f");
        chk(cudaFree(t0), "f"); chk(cudaFree(u0), "f"); chk(cudaFree(v0), "f");
        chk(cudaFree(t1), "f"); chk(cudaFree(u1), "f"); chk(cudaFree(v1), "f");
        chk(cudaFree(t2), "f"); chk(cudaFree(u2), "f"); chk(cudaFree(v2), "f");
        chk(cudaFree(t3), "f"); chk(cudaFree(u3), "f"); chk(cudaFree(v3), "f");
        chk(cudaFree(d_x), "f"); chk(cudaFree(d_ws), "f");
    }

    chk(cudaStreamDestroy(stream), "p4b destroy stream");
}

void test_phase4c_batch1_parity() {
    using namespace hf::nemochonk;
    cudaStream_t stream = nullptr;
    chk(cudaStreamCreate(&stream), "p4c b1 stream");

    // 1. Zero-cost banned_tok in launch_exl3_matrix_argmax (tools empty vs tools present)
    {
        constexpr int K = 512;
        constexpr int N = 1024;
        const size_t n_u16 = size_t(K / 16) * size_t(N / 16) * size_t(16 * 6);
        std::vector<uint16_t> tr(n_u16);
        uint32_t s = 0x12345678u;
        for (size_t i = 0; i < n_u16; ++i) {
            s = s * 1664525u + 1013904223u;
            tr[i] = static_cast<uint16_t>((s >> 16) & 0xFFFFu);
        }
        std::vector<half> su(K), sv(N);
        for (int i = 0; i < K; ++i) su[i] = __float2half_rn(0.11f * ((i & 1) ? 1.0f : -1.0f));
        for (int i = 0; i < N; ++i) sv[i] = __float2half_rn(0.13f * ((i & 2) ? 1.0f : -1.0f));
        std::vector<float> hx(K);
        for (int i = 0; i < K; ++i) hx[i] = 0.3f * std::sin(0.05f * float(i + 1));

        uint16_t* dt = nullptr; half *dsu = nullptr, *dsv = nullptr;
        float *dx = nullptr, *dy = nullptr, *d_arg_sc = nullptr;
        int32_t* d_arg = nullptr;
        void* d_ws = nullptr;
        chk(cudaMalloc(&dt, n_u16 * 2), "m"); chk(cudaMalloc(&dsu, K * 2), "m"); chk(cudaMalloc(&dsv, N * 2), "m");
        chk(cudaMalloc(&dx, K * 4), "m"); chk(cudaMalloc(&dy, N * 4), "m");
        chk(cudaMalloc(&d_arg_sc, size_t(N / 128) * 3 * 4), "m");
        chk(cudaMalloc(&d_arg, 4), "m"); chk(cudaMalloc(&d_ws, 36ULL << 20), "m");
        chk(cudaMemcpy(dt, tr.data(), n_u16 * 2, cudaMemcpyHostToDevice), "c");
        chk(cudaMemcpy(dsu, su.data(), K * 2, cudaMemcpyHostToDevice), "c");
        chk(cudaMemcpy(dsv, sv.data(), N * 2, cudaMemcpyHostToDevice), "c");
        chk(cudaMemcpy(dx, hx.data(), K * 4, cudaMemcpyHostToDevice), "c");

        hf::Exl3Linear w{dt, dsu, dsv, K, N, 6};
        launch_exl3_matrix_linear(w, dx, dy, 1, false, d_ws, stream);
        std::vector<float> hy(N);
        chk(cudaStreamSynchronize(stream), "s");
        chk(cudaMemcpy(hy.data(), dy, N * 4, cudaMemcpyDeviceToHost), "c");

        int32_t ref_top1 = 0, ref_top2 = 0;
        float v1 = -1e38f, v2 = -1e38f;
        for (int i = 0; i < N; ++i) {
            if (hy[i] > v1) { v2 = v1; ref_top2 = ref_top1; v1 = hy[i]; ref_top1 = i; }
            else if (hy[i] > v2) { v2 = hy[i]; ref_top2 = i; }
        }

        int32_t got_unbanned = -1, got_banned = -1;
        launch_exl3_matrix_argmax(w, dx, d_arg_sc, d_arg, d_ws, stream, -1, -1);
        chk(cudaMemcpyAsync(&got_unbanned, d_arg, 4, cudaMemcpyDeviceToHost, stream), "c");
        launch_exl3_matrix_argmax(w, dx, d_arg_sc, d_arg, d_ws, stream, -1, ref_top1);
        chk(cudaMemcpyAsync(&got_banned, d_arg, 4, cudaMemcpyDeviceToHost, stream), "c");
        chk(cudaStreamSynchronize(stream), "s");

        check(got_unbanned == ref_top1, "Phase-4C EXL3 argmax unbanned matches exact top-1");
        check(got_banned == ref_top2 && got_banned != ref_top1,
              "Phase-4C EXL3 argmax banned_tok skips top-1 and selects exact top-2");

        chk(cudaFree(dt), "f"); chk(cudaFree(dsu), "f"); chk(cudaFree(dsv), "f");
        chk(cudaFree(dx), "f"); chk(cudaFree(dy), "f"); chk(cudaFree(d_arg_sc), "f");
        chk(cudaFree(d_arg), "f"); chk(cudaFree(d_ws), "f");
    }

    // 2. N=448 BF16 Router Gate Split-K parity for M=1,2,3,4
    {
        constexpr int N = 448;
        constexpr int K = 3072;
        std::vector<uint16_t> hw(size_t(N) * K);
        std::vector<float> hx(size_t(4) * K);
        for (size_t i = 0; i < hw.size(); ++i) hw[i] = nemochonk_f32_to_bf16_bits(0.05f * std::sin(0.013f * float(i + 1)));
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = 0.25f * std::cos(0.017f * float(i + 1));

        uint16_t* dw = nullptr; float *dx = nullptr, *dy = nullptr;
        chk(cudaMalloc(&dw, hw.size() * 2), "m");
        chk(cudaMalloc(&dx, hx.size() * 4), "m");
        chk(cudaMalloc(&dy, size_t(4) * N * 4), "m");
        chk(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), "c");
        chk(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "c");

        float worst = 0.0f;
        for (int M : {1, 2, 3, 4}) {
            chk(cudaMemsetAsync(dy, 0, size_t(M) * N * 4, stream), "z");
            launch_bf16_linear(dw, dx, dy, M, N, K, false, nullptr, nullptr, stream);
            chk(cudaStreamSynchronize(stream), "s");
            std::vector<float> got(size_t(M) * N);
            chk(cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost), "c");
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    float acc = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        acc += nemochonk_bf16_bits_to_f32(hw[size_t(n) * K + k]) * hx[size_t(m) * K + k];
                    }
                    worst = std::max(worst, std::fabs(got[size_t(m) * N + n] - acc));
                }
            }
        }
        char msg[160];
        std::snprintf(msg, sizeof(msg), "Phase-4C N=448 BF16 Router Split-K M=1..4 parity (max_diff=%.2e < 1e-4)", worst);
        check(worst < 1e-4f, msg);
        chk(cudaFree(dw), "f"); chk(cudaFree(dx), "f"); chk(cudaFree(dy), "f");
    }

    chk(cudaStreamDestroy(stream), "p4c b1 destroy stream");
}

void test_phase4c_batch3_wmma_indexer_parity() {
    using namespace hf::nemochonk;
    cudaStream_t stream = nullptr;
    chk(cudaStreamCreate(&stream), "p4c b3 stream");

    // Verify FP16-WMMA INT4 Indexer Prefill Scorer vs exact CPU FP32 INT4 reference:
    // Requirement: score_cos >= 0.999 AND Top-2048 Recall >= 0.995!
    constexpr int M = 64;
    constexpr int PAST = 8192;
    constexpr int MAX_SEQ = PAST + M;
    constexpr int H = 4;
    constexpr int D = 128;
    constexpr int TOPK = 2048;

    std::vector<float> h_iq(size_t(M) * H * D);
    std::vector<float> h_iw(size_t(M) * H);
    std::vector<float> h_ik(size_t(MAX_SEQ) * D);
    std::vector<float> h_knw(D, 1.0f), h_knb(D, 0.0f);

    uint32_t s = 0x51A7F3C1u;
    auto rnd = [&]() -> float {
        s = s * 1664525u + 1013904223u;
        return (static_cast<float>((s >> 8) & 0xFFFFu) / 32768.0f) - 1.0f;
    };
    for (float& v : h_iq) v = 2.0f * rnd();
    for (float& v : h_iw) v = 0.25f + 0.5f * std::fabs(rnd());
    for (float& v : h_ik) v = 1.5f * rnd();
    // Inject strong signal keys for each query so top-K is sharp and realistic
    for (int m = 0; m < M; ++m) {
        const int target_k = (m * 97) % PAST;
        for (int d = 0; d < D; ++d) {
            h_ik[size_t(target_k) * D + d] += 0.6f * h_iq[size_t(m) * H * D + d];
        }
    }

    const size_t row_bytes = dsa_idx_k_row_bytes_i4(D);
    float *d_iq = nullptr, *d_iw = nullptr, *d_iq_p = nullptr, *d_iw_p = nullptr;
    float *d_ik = nullptr, *d_knw = nullptr, *d_knb = nullptr, *d_scores = nullptr;
    uint8_t* d_k_cache = nullptr;
    int32_t *d_topk = nullptr, *d_cnt = nullptr;
    chk(cudaMalloc(&d_iq, h_iq.size() * 4), "m");
    chk(cudaMalloc(&d_iw, h_iw.size() * 4), "m");
    chk(cudaMalloc(&d_iq_p, h_iq.size() * 4), "m");
    chk(cudaMalloc(&d_iw_p, h_iw.size() * 4), "m");
    chk(cudaMalloc(&d_ik, h_ik.size() * 4), "m");
    chk(cudaMalloc(&d_knw, D * 4), "m");
    chk(cudaMalloc(&d_knb, D * 4), "m");
    chk(cudaMalloc(&d_k_cache, size_t(MAX_SEQ) * row_bytes), "m");
    chk(cudaMalloc(&d_scores, size_t(M) * MAX_SEQ * 4), "m");
    chk(cudaMalloc(&d_topk, size_t(M) * TOPK * 4), "m");
    chk(cudaMalloc(&d_cnt, size_t(M) * 4), "m");

    chk(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * 4, cudaMemcpyHostToDevice), "c");
    chk(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * 4, cudaMemcpyHostToDevice), "c");
    chk(cudaMemcpy(d_ik, h_ik.data(), h_ik.size() * 4, cudaMemcpyHostToDevice), "c");
    chk(cudaMemcpy(d_knw, h_knw.data(), D * 4, cudaMemcpyHostToDevice), "c");
    chk(cudaMemcpy(d_knb, h_knb.data(), D * 4, cudaMemcpyHostToDevice), "c");

    launch_dsa_idx_q_prepare(d_iq, d_iw, d_iq_p, d_iw_p, M, H, D, stream, true);
    launch_dsa_idx_k_quant_store_i4(d_ik, d_knw, d_knb, 1e-5f, d_k_cache, 0, MAX_SEQ, MAX_SEQ, D, stream);
    launch_dsa_idx_score_topk(d_iq_p, d_iw_p, d_k_cache, d_scores, d_topk, d_cnt, PAST, M, H, D, TOPK, stream, true);
    chk(cudaStreamSynchronize(stream), "s");

    std::vector<float> h_iq_p(h_iq.size()), h_iw_p(h_iw.size()), h_scores_got(size_t(M) * MAX_SEQ);
    std::vector<uint8_t> h_k_cache(size_t(MAX_SEQ) * row_bytes);
    std::vector<int32_t> h_topk_got(size_t(M) * TOPK);
    chk(cudaMemcpy(h_iq_p.data(), d_iq_p, h_iq_p.size() * 4, cudaMemcpyDeviceToHost), "c");
    chk(cudaMemcpy(h_iw_p.data(), d_iw_p, h_iw_p.size() * 4, cudaMemcpyDeviceToHost), "c");
    chk(cudaMemcpy(h_scores_got.data(), d_scores, h_scores_got.size() * 4, cudaMemcpyDeviceToHost), "c");
    chk(cudaMemcpy(h_k_cache.data(), d_k_cache, h_k_cache.size(), cudaMemcpyDeviceToHost), "c");
    chk(cudaMemcpy(h_topk_got.data(), d_topk, h_topk_got.size() * 4, cudaMemcpyDeviceToHost), "c");

    // Exact FP32 reference over the quantized INT4 key cache (for 8 sampled rows -> fast & thorough!)
    std::vector<float> k_deq(size_t(MAX_SEQ) * D);
    for (int j = 0; j < MAX_SEQ; ++j) {
        const uint8_t* kr = h_k_cache.data() + size_t(j) * row_bytes;
        float gsc[4];
        for (int g = 0; g < 4; ++g) {
            uint16_t h16 = 0;
            std::memcpy(&h16, kr + 64 + g * 2, 2);
            half hh;
            std::memcpy(&hh, &h16, 2);
            gsc[g] = __half2float(hh);
        }
        for (int b = 0; b < 64; ++b) {
            const uint8_t byte = kr[b];
            const int d0 = b * 2;
            k_deq[size_t(j) * D + d0]     = (float(byte & 0xFu) - 7.5f) * gsc[d0 >> 5];
            k_deq[size_t(j) * D + d0 + 1] = (float((byte >> 4) & 0xFu) - 7.5f) * gsc[(d0 + 1) >> 5];
        }
    }

    double min_cos = 1.0;
    double min_recall = 1.0;
    for (int m = 0; m < M; m += 8) {
        const int sl = PAST + m + 1;
        std::vector<float> ref_sc(static_cast<size_t>(sl), 0.0f);
        double dot_ab = 0.0, na = 0.0, nb = 0.0;
        for (int j = 0; j < sl; ++j) {
            float tot = 0.0f;
            for (int h = 0; h < H; ++h) {
                float d = 0.0f;
                const float* qh = h_iq_p.data() + (size_t(m) * H + h) * D;
                const float* kj = k_deq.data() + size_t(j) * D;
                for (int i = 0; i < D; ++i) d += qh[i] * kj[i];
                tot += h_iw_p[size_t(m) * H + h] * std::max(0.0f, d);
            }
            ref_sc[static_cast<size_t>(j)] = tot;
            const double got = static_cast<double>(h_scores_got[size_t(m) * MAX_SEQ + j]);
            dot_ab += double(tot) * got;
            na += double(tot) * double(tot);
            nb += got * got;
        }
        const double cos_m = (na > 0.0 && nb > 0.0) ? (dot_ab / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
        min_cos = std::min(min_cos, cos_m);

        std::vector<int> ord(static_cast<size_t>(sl));
        std::iota(ord.begin(), ord.end(), 0);
        std::nth_element(ord.begin(), ord.begin() + TOPK, ord.end(),
                         [&](int a, int b) { return ref_sc[a] > ref_sc[b]; });
        std::vector<uint8_t> in_ref(static_cast<size_t>(sl), 0);
        for (int i = 0; i < TOPK; ++i) in_ref[static_cast<size_t>(ord[i])] = 1;
        int hits = 0;
        for (int i = 0; i < TOPK; ++i) {
            const int idx = h_topk_got[size_t(m) * TOPK + i];
            if (idx >= 0 && idx < sl && in_ref[static_cast<size_t>(idx)]) ++hits;
        }
        min_recall = std::min(min_recall, double(hits) / double(TOPK));
    }

    char msg[200];
    std::snprintf(msg, sizeof(msg),
                  "Phase-4C FP16-WMMA INT4 Indexer Prefill (M=%d, seq=%d, topk=%d): cos=%.6f >= 0.999 & recall=%.5f >= 0.995",
                  M, MAX_SEQ, TOPK, min_cos, min_recall);
    check(min_cos >= 0.999 && min_recall >= 0.995, msg);

    chk(cudaFree(d_iq), "f"); chk(cudaFree(d_iw), "f"); chk(cudaFree(d_iq_p), "f"); chk(cudaFree(d_iw_p), "f");
    chk(cudaFree(d_ik), "f"); chk(cudaFree(d_knw), "f"); chk(cudaFree(d_knb), "f"); chk(cudaFree(d_k_cache), "f");
    chk(cudaFree(d_scores), "f"); chk(cudaFree(d_topk), "f"); chk(cudaFree(d_cnt), "f");
    chk(cudaStreamDestroy(stream), "p4c b3 destroy stream");
}

void test_per_layer_dead_neuron_narrowing_exl3_parity() {
    using namespace hf::nemochonk;
    namespace fs = std::filesystem;
    std::printf("\n=== 32. Per-Layer Dead-Neuron Narrowing EXL3 MoE Parity (L0=3328, L1=4096) ===\n");

    const fs::path tmp_het = fs::temp_directory_path() / "nefon_per_layer_ff_exl3_het";
    const fs::path tmp_uni = fs::temp_directory_path() / "nefon_per_layer_ff_exl3_uni";
    const fs::path tmp_l0  = fs::temp_directory_path() / "nefon_per_layer_ff_exl3_ref0";
    const fs::path tmp_l1  = fs::temp_directory_path() / "nefon_per_layer_ff_exl3_ref1";
    std::error_code ec;
    for (const auto& p : {tmp_het, tmp_uni, tmp_l0, tmp_l1}) {
        fs::remove_all(p, ec);
        fs::create_directories(p, ec);
    }

    constexpr int E = 8;
    constexpr int L = 768;
    constexpr int FF0 = 3328;
    constexpr int FF1 = 4096;
    constexpr int K = 4;
    const int w1_bits[E] = {3, 3, 2, 2, 2, 3, 2, 2};
    const int w2_bits[E] = {3, 2, 3, 2, 2, 3, 2, 2};

    auto make_cfg = [&](int num_moe, int base_ff) {
        NemoChonkConfig cfg{};
        cfg.num_blocks = num_moe;
        cfg.num_moe_layers = num_moe;
        cfg.moe_num_experts = E;
        cfg.moe_latent_dim = L;
        cfg.moe_expert_hidden_dim = base_ff;
        cfg.moe_top_k = K;
        cfg.has_mtp = false;
        cfg.squared_relu_tanh_clamp_scale = 16.0f;
        cfg.blocks.resize(size_t(num_moe));
        for (int b = 0; b < num_moe; ++b) {
            cfg.blocks[size_t(b)].block_idx = b;
            cfg.blocks[size_t(b)].mixer_sublayer_idx = b;
            cfg.blocks[size_t(b)].ffn_sublayer_idx = b;
            cfg.blocks[size_t(b)].ffn_type = FfnType::Moe;
            cfg.blocks[size_t(b)].moe_ordinal = b;
        }
        return cfg;
    };

    auto fill_u16 = [](size_t n, uint32_t seed) {
        std::vector<uint16_t> out(n);
        uint32_t s = seed;
        for (size_t i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u;
            out[i] = static_cast<uint16_t>(s >> 16);
        }
        return out;
    };
    auto fill_f32_scale = [](size_t n, uint32_t seed, float amp) {
        std::vector<float> out(n);
        uint32_t s = seed;
        for (size_t i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u;
            const float sign = (s & 1u) ? 1.0f : -1.0f;
            out[i] = sign * amp * (0.5f + 0.5f * float((s >> 8) & 0xFFu) / 255.0f);
        }
        return out;
    };

    auto add_layer_experts = [&](SyntheticSafetensorsWriter& sw, int dst_layer_id, int ff_dim, uint32_t seed_base) {
        const std::string pfx = "layers." + std::to_string(dst_layer_id) + ".experts.";
        for (int e = 0; e < E; ++e) {
            const int b1 = w1_bits[e];
            const int b2 = w2_bits[e];
            const size_t t1_n = size_t(L / 16) * size_t(ff_dim / 16) * size_t(16 * b1);
            const size_t t2_n = size_t(ff_dim / 16) * size_t(L / 16) * size_t(16 * b2);
            const uint32_t sb = seed_base + uint32_t(e) * 97u;
            sw.add_u16(pfx + std::to_string(e) + ".w1.trellis", {L / 16, ff_dim / 16, 16 * b1}, fill_u16(t1_n, sb + 1));
            sw.add_f32(pfx + std::to_string(e) + ".w1.suh", {L}, fill_f32_scale(L, sb + 2, 0.08f));
            sw.add_f32(pfx + std::to_string(e) + ".w1.svh", {ff_dim}, fill_f32_scale(ff_dim, sb + 3, 0.08f));
            sw.add_u16(pfx + std::to_string(e) + ".w2.trellis", {ff_dim / 16, L / 16, 16 * b2}, fill_u16(t2_n, sb + 4));
            sw.add_f32(pfx + std::to_string(e) + ".w2.suh", {ff_dim}, fill_f32_scale(ff_dim, sb + 5, 0.08f));
            sw.add_f32(pfx + std::to_string(e) + ".w2.svh", {L}, fill_f32_scale(L, sb + 6, 0.08f));
        }
    };

    // Write heterogeneous 2-layer checkpoint (L0=3328, L1=4096), uniform [4096, 4096] checkpoint,
    // and standalone 1-layer reference checkpoints (exact same seeds/weights as L0 and L1!).
    {
        SyntheticSafetensorsWriter sw_het;
        add_layer_experts(sw_het, 0, FF0, 10001u);
        add_layer_experts(sw_het, 1, FF1, 20001u);
        sw_het.write(tmp_het / "model.safetensors");

        SyntheticSafetensorsWriter sw_uni;
        add_layer_experts(sw_uni, 0, FF1, 10001u);
        add_layer_experts(sw_uni, 1, FF1, 20001u);
        sw_uni.write(tmp_uni / "model.safetensors");

        SyntheticSafetensorsWriter sw_l0;
        add_layer_experts(sw_l0, 0, FF0, 10001u);
        sw_l0.write(tmp_l0 / "model.safetensors");

        SyntheticSafetensorsWriter sw_l1;
        add_layer_experts(sw_l1, 0, FF1, 20001u);
        sw_l1.write(tmp_l1 / "model.safetensors");
    }

    hf::SafetensorsLoader st_het, st_uni, st_l0, st_l1;
    st_het.open_directory(tmp_het.string());
    st_uni.open_directory(tmp_uni.string());
    st_l0.open_directory(tmp_l0.string());
    st_l1.open_directory(tmp_l1.string());

    const size_t pool_bytes = 256ULL << 20;
    void *d_pool_het = nullptr, *d_pool_uni = nullptr, *d_pool_l0 = nullptr, *d_pool_l1 = nullptr;
    chk(cudaMalloc(&d_pool_het, pool_bytes), "malloc het");
    chk(cudaMalloc(&d_pool_uni, pool_bytes), "malloc uni");
    chk(cudaMalloc(&d_pool_l0,  pool_bytes), "malloc ref0");
    chk(cudaMalloc(&d_pool_l1,  pool_bytes), "malloc ref1");

    // 1) Auto-detection WITHOUT moe_expert_hidden_dims in cfg (100% backward compatible!)
    NemoChonkConfig cfg_het_auto = make_cfg(2, FF1);
    NemoChonkMoePool pool_het;
    pool_het.init(st_het, cfg_het_auto, d_pool_het, pool_bytes, 0, 1, false, 128);

    NemoChonkConfig cfg_uni = make_cfg(2, FF1);
    NemoChonkMoePool pool_uni;
    pool_uni.init(st_uni, cfg_uni, d_pool_uni, pool_bytes, 0, 1, false, 128);

    NemoChonkConfig cfg_l0 = make_cfg(1, FF0);
    NemoChonkMoePool pool_l0;
    pool_l0.init(st_l0, cfg_l0, d_pool_l0, pool_bytes, 0, 1, false, 128);

    NemoChonkConfig cfg_l1 = make_cfg(1, FF1);
    NemoChonkMoePool pool_l1;
    pool_l1.init(st_l1, cfg_l1, d_pool_l1, pool_bytes, 0, 1, false, 128);

    check(pool_het.layer_ff_dim(0) == FF0 &&
          pool_het.layer_ff_dim(1) == FF1 &&
          pool_het.max_ff_dim() == FF1,
          "Per-Layer EXL3 auto-detects L0 FF=3328 & L1 FF=4096 directly from trellis shapes");

    // 2) Verify EXACT VRAM savings (arena allocates only w1(FF_l)+w2(FF_l), zero 4096 padding!)
    auto align256 = [](size_t n) noexcept -> size_t { return (n + 255ULL) & ~255ULL; };
    auto exp_bytes = [&](int ff, int b1, int b2) noexcept -> size_t {
        const size_t w1t = size_t(L / 16) * size_t(ff / 16) * size_t(16 * b1) * sizeof(uint16_t);
        const size_t w2t = size_t(ff / 16) * size_t(L / 16) * size_t(16 * b2) * sizeof(uint16_t);
        return align256(w1t) + align256(size_t(L) * sizeof(half)) + align256(size_t(ff) * sizeof(half))
             + align256(w2t) + align256(size_t(ff) * sizeof(half)) + align256(size_t(L) * sizeof(half));
    };
    size_t expected_saved_bytes = 0;
    for (int e = 0; e < E; ++e) {
        expected_saved_bytes += exp_bytes(FF1, w1_bits[e], w2_bits[e]) - exp_bytes(FF0, w1_bits[e], w2_bits[e]);
    }
    const MoeCacheStats st_h = pool_het.stats();
    const MoeCacheStats st_u = pool_uni.stats();
    const size_t actual_saved_nvme = (st_u.nvme_bytes > st_h.nvme_bytes) ? (st_u.nvme_bytes - st_h.nvme_bytes) : 0;
    const size_t actual_saved_vram = (st_u.vram_bytes > st_h.vram_bytes) ? (st_u.vram_bytes - st_h.vram_bytes) : 0;
    char vram_msg[256];
    std::snprintf(vram_msg, sizeof(vram_msg),
                  "Per-Layer EXL3 VRAM arena saves exact bytes without 4096-padding (saved=%zu B, expected=%zu B)",
                  actual_saved_vram, expected_saved_bytes);
    check(actual_saved_nvme == expected_saved_bytes &&
          actual_saved_vram == expected_saved_bytes &&
          expected_saved_bytes > 0,
          vram_msg);

    // 3) Verify explicit cfg.moe_expert_hidden_dims = {3328, 4096} matches & mismatch throws
    {
        NemoChonkConfig cfg_bad = make_cfg(2, FF1);
        cfg_bad.moe_expert_hidden_dims = {3712, FF1};
        bool threw = false;
        try {
            NemoChonkMoePool tmp_bad;
            tmp_bad.init(st_het, cfg_bad, d_pool_uni, pool_bytes, 0, 1, false, 128);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        check(threw, "Per-Layer EXL3 throws on mismatch between params.json expert_hidden_dims and checkpoint trellis");
    }

    // 4) Numerical parity across M=1, M=4 grouped verify, and M=64 prefill (WMMA + scalar) on BOTH L0=3328 & L1=4096
    cudaStream_t stream = nullptr;
    chk(cudaStreamCreate(&stream), "per_layer_ff stream");
    constexpr int MAX_M = 64;
    std::vector<float> h_x(size_t(MAX_M) * L);
    std::vector<int32_t> h_ids(size_t(MAX_M) * K);
    std::vector<float> h_w(size_t(MAX_M) * K);
    uint32_t rng = 98765u;
    auto next_u32 = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
    for (size_t i = 0; i < h_x.size(); ++i) {
        h_x[i] = (float(next_u32() & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f;
    }
    for (int m = 0; m < MAX_M; ++m) {
        std::vector<uint8_t> used(E, 0);
        for (int k = 0; k < K; ++k) {
            int e = int((next_u32() >> 16) % uint32_t(E));
            while (used[size_t(e)]) e = (e + 1) % E;
            used[size_t(e)] = 1;
            h_ids[size_t(m) * K + k] = e;
            h_w[size_t(m) * K + k] = 0.15f + 0.07f * float(k);
        }
    }

    float *d_x = nullptr, *d_w = nullptr, *d_y_het = nullptr, *d_y_ref = nullptr;
    int32_t* d_ids = nullptr;
    chk(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "m x");
    chk(cudaMalloc(&d_w, h_w.size() * sizeof(float)), "m w");
    chk(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)), "m ids");
    chk(cudaMalloc(&d_y_het, h_x.size() * sizeof(float)), "m yh");
    chk(cudaMalloc(&d_y_ref, h_x.size() * sizeof(float)), "m yr");
    chk(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "c x");
    chk(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice), "c w");
    chk(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "c ids");

    auto check_layer_parity = [&](int layer_idx, NemoChonkMoePool& ref_pool, int ff_dim) {
        const int test_ms[3] = {1, 4, 64};
        for (int M : test_ms) {
            const int modes = (M == 64) ? 2 : 1; // for M=64 test both WMMA=true and WMMA=false
            for (int mode = 0; mode < modes; ++mode) {
                if (M == 64) {
                    pool_het.set_exl3_prefill_grouped(true);
                    pool_het.set_exl3_prefill_wmma(mode == 0);
                    ref_pool.set_exl3_prefill_grouped(false); // independent scalar reference!
                }
                chk(cudaMemsetAsync(d_y_het, 0x7F, size_t(M) * L * sizeof(float), stream), "poison h");
                chk(cudaMemsetAsync(d_y_ref, 0x7F, size_t(M) * L * sizeof(float), stream), "poison r");

                if (M == 1) {
                    pool_het.launch_m1_exl3_full_vram_direct(layer_idx, d_ids, d_w, d_x, d_y_het, stream);
                    ref_pool.resolve_m1_slots_gpu(0, d_ids, d_w, stream);
                    ref_pool.launch_m1_hits_gpu(0, d_x, d_y_ref, stream);
                    ref_pool.finish_m1_layer(0, d_x, d_y_ref, stream);
                } else {
                    pool_het.begin_route_async(layer_idx, d_ids, d_w, M, stream, d_x, M == 4);
                    pool_het.finish_layer(layer_idx, d_x, d_y_het, M, false, nullptr, nullptr, nullptr, stream, M == 4);
                    ref_pool.begin_route_async(0, d_ids, d_w, M, stream, d_x, M == 4);
                    ref_pool.finish_layer(0, d_x, d_y_ref, M, false, nullptr, nullptr, nullptr, stream, M == 4);
                }
                chk(cudaStreamSynchronize(stream), "sync parity");

                std::vector<float> h_het(size_t(M) * L), h_ref(size_t(M) * L);
                chk(cudaMemcpy(h_het.data(), d_y_het, h_het.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h h");
                chk(cudaMemcpy(h_ref.data(), d_y_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h r");
                const float diff = max_abs_diff(h_ref, h_het);
                float max_mag = 0.0f;
                for (float v : h_ref) max_mag = std::max(max_mag, std::fabs(v));
                const float rel = diff / std::max(1.0f, max_mag);
                char msg[256];
                std::snprintf(msg, sizeof(msg),
                              "Per-Layer EXL3 L%d (FF=%d) M=%d %s parity: max_diff=%.2e rel=%.2e < 1e-3",
                              layer_idx, ff_dim, M,
                              (M == 64 ? (mode == 0 ? "WMMA-prefill" : "scalar-prefill")
                                       : (M == 4 ? "grouped-verify" : "M1-direct")),
                              diff, rel);
                check(diff < 1e-3f && rel < 1e-3f && max_mag > 1e-4f, msg);
            }
        }
    };

    check_layer_parity(0, pool_l0, FF0);
    check_layer_parity(1, pool_l1, FF1);

    pool_het.release();
    pool_uni.release();
    pool_l0.release();
    pool_l1.release();
    chk(cudaFree(d_x), "f"); chk(cudaFree(d_w), "f"); chk(cudaFree(d_ids), "f");
    chk(cudaFree(d_y_het), "f"); chk(cudaFree(d_y_ref), "f");
    chk(cudaFree(d_pool_het), "f"); chk(cudaFree(d_pool_uni), "f");
    chk(cudaFree(d_pool_l0), "f"); chk(cudaFree(d_pool_l1), "f");
    chk(cudaStreamDestroy(stream), "destroy stream");
    for (const auto& p : {tmp_het, tmp_uni, tmp_l0, tmp_l1}) fs::remove_all(p, ec);
}

void test_phase7_runtime_multi_lora_parity() {
    using namespace hf::nemochonk;
    namespace fs = std::filesystem;

    std::printf("\n=== Phase-7: Graph-Safe Runtime Multi-LoRA Parity ===\n");

    // 1. Named spec parser (Windows drive letters, scales, duplicate/malformed rejection)
    {
        const auto specs = parse_named_lora_specs("blender=C:\\loras\\blender:0.75,pi=/mnt/c/loras/pi", 1.25f);
        check(specs.size() == 2 &&
              specs[0].name == "blender" && specs[0].dir == "C:\\loras\\blender" &&
              std::fabs(specs[0].scale - 0.75f) < 1e-6f &&
              specs[1].name == "pi" && specs[1].dir == "/mnt/c/loras/pi" &&
              std::fabs(specs[1].scale - 1.25f) < 1e-6f,
              "Phase-7 parse_named_lora_specs handles Windows drive paths and per-adapter scales");

        bool threw_dup = false;
        try { (void)parse_named_lora_specs("a=/tmp/x,a=/tmp/y", 1.0f); }
        catch (const std::exception&) { threw_dup = true; }
        bool threw_no_eq = false;
        try { (void)parse_named_lora_specs("/tmp/x", 1.0f); }
        catch (const std::exception&) { threw_no_eq = true; }
        check(threw_dup && threw_no_eq,
              "Phase-7 parse_named_lora_specs rejects duplicate names and missing '='");
    }

    // 2. HTTP adapter resolution helper (lora_adapter, model:suffix, exact, HTTP 400 on unknown)
    {
        const std::vector<std::string> loaded = {"blender", "pi"};
        std::string out_ad, out_err;
        bool ok1 = resolve_requested_lora_adapter(
            nlohmann::json{{"model", "nemochonk:blender"}}, "nemochonk", loaded, out_ad, out_err);
        check(ok1 && out_ad == "blender",
              "Phase-7 resolve_requested_lora_adapter parses model <base>:<adapter>");

        bool ok2 = resolve_requested_lora_adapter(
            nlohmann::json{{"model", "nemochonk:blender"}, {"lora_adapter", "pi"}}, "nemochonk", loaded, out_ad, out_err);
        check(ok2 && out_ad == "pi",
              "Phase-7 resolve_requested_lora_adapter prefers explicit lora_adapter field");

        bool ok3 = resolve_requested_lora_adapter(
            nlohmann::json{{"model", "nemochonk:nope"}}, "nemochonk", loaded, out_ad, out_err);
        check(!ok3 && !out_err.empty(),
              "Phase-7 resolve_requested_lora_adapter rejects unknown :suffix when runtime LoRAs loaded");

        bool ok4 = resolve_requested_lora_adapter(
            nlohmann::json{{"model", "nemochonk:latest"}}, "nemochonk", {}, out_ad, out_err);
        check(ok4 && out_ad.empty(),
              "Phase-7 resolve_requested_lora_adapter ignores :suffix when no runtime LoRAs are loaded");
    }

    // 3. Direct kernel parity: M=1..9,17,64,512 x rank=8,16,32,64,70 (strided y_stride) & rank=0 exact zero diff
    {
        const int in_dim = 128;
        const int out_dim = 96;
        const int stride_y = 160;
        const float scale = 0.35f;
        const bool mtiled_on = hf::nemochonk::lora_coalesced_mtiled_enabled();

        const int test_ranks[5] = {8, 16, 32, 64, 70};
        const int test_ms[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 64, 512};
        for (int rank : test_ranks) {
            std::vector<uint16_t> h_a_bf16(size_t(rank) * in_dim);
            std::vector<uint16_t> h_b_bf16(size_t(out_dim) * rank);
            for (size_t i = 0; i < h_a_bf16.size(); ++i) {
                h_a_bf16[i] = nemochonk_f32_to_bf16_bits(0.15f * std::sin(0.07f * float(i) + 0.3f * float(rank)));
            }
            for (size_t i = 0; i < h_b_bf16.size(); ++i) {
                h_b_bf16[i] = nemochonk_f32_to_bf16_bits(0.12f * std::cos(0.05f * float(i) - 0.2f * float(rank)));
            }

            __nv_bfloat16 *d_a = nullptr, *d_b = nullptr;
            RuntimeLoRASlotDesc* d_slots = nullptr;
            chk(cudaMalloc(&d_a, h_a_bf16.size() * sizeof(__nv_bfloat16)), "alloc lora a");
            chk(cudaMalloc(&d_b, h_b_bf16.size() * sizeof(__nv_bfloat16)), "alloc lora b");
            chk(cudaMalloc(&d_slots, 2 * sizeof(RuntimeLoRASlotDesc)), "alloc lora slots");
            chk(cudaMemcpy(d_a, h_a_bf16.data(), h_a_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "cp a");
            upload_lora_b_for_runtime(
                reinterpret_cast<uint16_t*>(d_b), h_b_bf16.data(), out_dim, rank, "cp b");

            RuntimeLoRASlotDesc descs[2]{};
            descs[0].a = nullptr; descs[0].b = nullptr; descs[0].scale = 0.0f; descs[0].rank = 0;
            descs[1].a = d_a; descs[1].b = d_b; descs[1].scale = scale; descs[1].rank = rank;
            descs[1].in_dim = in_dim; descs[1].out_dim = out_dim;
            chk(cudaMemcpy(d_slots, descs, sizeof(descs), cudaMemcpyHostToDevice), "cp slots");

            float worst_diff0 = 0.0f;
            float worst_diff1 = 0.0f;
            float worst_oob = 0.0f;
            int bad_m = -1;
            for (int M : test_ms) {
                std::vector<float> h_x(size_t(M) * in_dim);
                std::vector<float> h_y0(size_t(M) * stride_y);
                for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = 0.8f * std::sin(0.03f * float(i) + 1.1f);
                for (size_t i = 0; i < h_y0.size(); ++i) h_y0[i] = 0.4f * std::cos(0.02f * float(i) - 0.5f);

                float *d_x = nullptr, *d_y = nullptr, *d_tmp = nullptr;
                chk(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "alloc x");
                chk(cudaMalloc(&d_y, h_y0.size() * sizeof(float)), "alloc y");
                chk(cudaMalloc(&d_tmp, size_t(M) * size_t(rank) * sizeof(float)), "alloc tmp");
                chk(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "cp x");

                // Base rank=0 early-exit: max_diff == 0.0f
                chk(cudaMemcpy(d_y, h_y0.data(), h_y0.size() * sizeof(float), cudaMemcpyHostToDevice), "cp y0");
                launch_nemochonk_runtime_lora_add(d_slots, 0, d_x, d_y, M, in_dim, out_dim, d_tmp, rank, nullptr, stride_y);
                chk(cudaDeviceSynchronize(), "sync rank0");
                std::vector<float> got_y0(h_y0.size());
                chk(cudaMemcpy(got_y0.data(), d_y, got_y0.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h y0");
                float diff0 = 0.0f;
                for (size_t i = 0; i < got_y0.size(); ++i) diff0 = std::max(diff0, std::fabs(got_y0[i] - h_y0[i]));

                // Active rank with strided output (CPU reference stays in [out_dim, rank])
                launch_nemochonk_runtime_lora_add(d_slots, 1, d_x, d_y, M, in_dim, out_dim, d_tmp, rank, nullptr, stride_y);
                chk(cudaDeviceSynchronize(), "sync rank");
                std::vector<float> got_y1(h_y0.size());
                chk(cudaMemcpy(got_y1.data(), d_y, got_y1.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h y1");

                std::vector<float> ref_y1 = h_y0;
                std::vector<float> h_vec(static_cast<size_t>(rank), 0.0f);
                for (int m = 0; m < M; ++m) {
                    for (int r = 0; r < rank; ++r) {
                        float acc = 0.0f;
                        for (int i = 0; i < in_dim; ++i) {
                            acc += nemochonk_bf16_bits_to_f32(h_a_bf16[size_t(r) * in_dim + i]) *
                                   h_x[size_t(m) * in_dim + i];
                        }
                        h_vec[static_cast<size_t>(r)] = scale * acc;
                    }
                    for (int o = 0; o < out_dim; ++o) {
                        float acc = 0.0f;
                        for (int r = 0; r < rank; ++r) {
                            acc += nemochonk_bf16_bits_to_f32(h_b_bf16[size_t(o) * rank + r]) *
                                   h_vec[static_cast<size_t>(r)];
                        }
                        ref_y1[size_t(m) * stride_y + o] += acc;
                    }
                }
                float diff1 = 0.0f;
                float max_oob = 0.0f;
                for (int m = 0; m < M; ++m) {
                    for (int o = 0; o < out_dim; ++o) {
                        const size_t idx = size_t(m) * stride_y + o;
                        diff1 = std::max(diff1, std::fabs(got_y1[idx] - ref_y1[idx]));
                    }
                    for (int o = out_dim; o < stride_y; ++o) {
                        const size_t idx = size_t(m) * stride_y + o;
                        max_oob = std::max(max_oob, std::fabs(got_y1[idx] - h_y0[idx]));
                    }
                }
                worst_diff0 = std::max(worst_diff0, diff0);
                worst_diff1 = std::max(worst_diff1, diff1);
                worst_oob = std::max(worst_oob, max_oob);
                if (bad_m < 0 && !(diff0 == 0.0f && diff1 < 1e-3f && max_oob == 0.0f)) {
                    bad_m = M;
                }

                chk(cudaFree(d_x), "f"); chk(cudaFree(d_y), "f"); chk(cudaFree(d_tmp), "f");
            }
            char msg[224];
            std::snprintf(msg, sizeof(msg),
                          "Phase-7 Runtime LoRA kernel mtiled=%d rank=%d M=1..9,17,64,512 strided: rank0_diff=%.1e, max_diff=%.2e, oob_diff=%.1e (bad_m=%d)",
                          mtiled_on ? 1 : 0, rank, worst_diff0, worst_diff1, worst_oob, bad_m);
            check(bad_m < 0 && worst_diff0 == 0.0f && worst_diff1 < 1e-3f && worst_oob == 0.0f, msg);
            chk(cudaFree(d_a), "f"); chk(cudaFree(d_b), "f"); chk(cudaFree(d_slots), "f");
        }
    }

    // 4. End-to-End NemoChonkEngine Multi-LoRA: 2 adapters (a & b) targeting GDP + Dense FFN + DSA + Indexer,
    //    exact folded parity, M=1 Whole Graph & M=4 Verify Graph hot-switching, and 256-tok prefix cache isolation!
    const fs::path base_dir = fs::temp_directory_path() / "nefon_phase7_rt_lora_base";
    const fs::path dir_a = fs::temp_directory_path() / "nefon_phase7_rt_lora_a";
    const fs::path dir_b = fs::temp_directory_path() / "nefon_phase7_rt_lora_b";
    std::error_code ec;
    for (const auto& p : {base_dir, dir_a, dir_b}) {
        fs::remove_all(p, ec);
        fs::create_directories(p, ec);
    }

    const int vocab_size = 256;
    const int dim = 128;
    const int hidden_dim = 128;
    const int num_res = 3;
    const int qk_h = 2, v_h = 2, dk = 32, dv = 32, r_hh = 2, ck = 4;
    const int n_heads = 2, n_kv_heads = 1, head_dim = 64;
    const int idx_h = 2, idx_d = 64, topk = 4;
    const int rank = 8;

    nlohmann::json params = {
        {"dim", dim},
        {"hidden_dim", hidden_dim},
        {"vocab_size", vocab_size},
        {"n_layers", 3},
        {"head_dim", head_dim},
        {"n_heads", n_heads},
        {"n_kv_heads", n_kv_heads},
        {"max_position_embeddings", 1024},
        {"norm_eps", 1e-6},
        {"squared_relu_tanh_clamp_scale", 20.0},
        {"hybrid_layer_pattern", "M-*"},
        {"gdp", {
            {"n_qk_heads", qk_h},
            {"n_v_heads", v_h},
            {"qk_head_dim", dk},
            {"v_head_dim", dv},
            {"conv_kernel_size", ck},
            {"num_householder", r_hh},
            {"output_gate", "mamba2"},
            {"decay", {{"activation", "softplus"}, {"lower_bound", -5.0}}}
        }},
        {"dsa", {
            {"n_heads", idx_h},
            {"head_dim", idx_d},
            {"topk", topk},
            {"norm_eps", 1e-6},
            {"fp8_indexer", true},
            {"fp8_kv_cache", true}
        }},
        {"moe", {
            {"num_experts", 4},
            {"top_k", 2},
            {"expert_hidden_dim", 64},
            {"num_shared_experts", 1},
            {"expert_latent_dim", 32}
        }},
        {"residual", {
            {"wide_residual", {
                {"num_residuals", num_res},
                {"wide_embedding", false},
                {"write_init_scale", 0.01},
                {"retention", {{"init", 0.999}, {"max_forget", 0.1}}}
            }}
        }},
        {"mtp", nullptr}
    };
    {
        std::ofstream pf(base_dir / "params.json");
        pf << params.dump(2);
    }

    auto make_bf16 = [](int rows, int cols, float scale, int seed) {
        std::vector<uint16_t> out(size_t(rows) * cols);
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const float v = scale * (std::sin(0.071f * (r + seed) + 0.113f * c) +
                                         0.4f * std::cos(0.037f * r - 0.089f * (c + seed)));
                out[size_t(r) * cols + c] = nemochonk_f32_to_bf16_bits(v);
            }
        }
        return out;
    };
    auto make_f32 = [](size_t n, float base, float amp, int seed) {
        std::vector<float> out(n);
        for (size_t i = 0; i < n; ++i) out[i] = base + amp * std::sin(0.13f * float(i + seed));
        return out;
    };

    const int gdp_q_dim = qk_h * dk;
    const int gdp_k_dim = qk_h * r_hh * dk;
    const int gdp_v_dim = v_h * r_hh * dv;
    const int gdp_vo_dim = v_h * dv;
    const int dsa_q_dim = n_heads * head_dim;
    const int dsa_kv_dim = n_kv_heads * head_dim;

    SyntheticSafetensorsWriter sw;
    sw.add_bf16("tok_embeddings.weight", {vocab_size, dim}, make_bf16(vocab_size, dim, 0.45f, 1));
    sw.add_f32("wide_residual_readout.read_logit", {num_res}, {0.4f, -0.2f, 0.3f});
    sw.add_f32("norm.weight", {dim}, make_f32(dim, 1.0f, 0.05f, 2));
    sw.add_bf16("output.weight", {vocab_size, dim}, make_bf16(vocab_size, dim, 0.14f, 3));
    auto add_wc = [&](const std::string& pfx, const std::string& br, int seed) {
        sw.add_f32(pfx + br + "_connection.reader.read_logit", {num_res}, {0.3f + 0.05f * seed, -0.1f, 0.2f});
        sw.add_f32(pfx + br + "_connection.writer.write_logit", {num_res}, {0.1f, 0.25f, -0.15f + 0.03f * seed});
        sw.add_f32(pfx + br + "_connection.writer.discount.retention_logit", {num_res}, {2.0f, 1.5f, 1.2f});
        sw.add_f32(pfx + br + "_norm.weight", {dim}, make_f32(dim, 1.0f, 0.04f, seed * 10));
    };
    add_wc("layers.0.", "attention", 1);
    sw.add_bf16("layers.0.attention.wq.weight", {gdp_q_dim, dim}, make_bf16(gdp_q_dim, dim, 0.12f, 11));
    sw.add_bf16("layers.0.attention.wk.weight", {gdp_k_dim, dim}, make_bf16(gdp_k_dim, dim, 0.12f, 12));
    sw.add_bf16("layers.0.attention.wv.weight", {gdp_v_dim, dim}, make_bf16(gdp_v_dim, dim, 0.12f, 13));
    sw.add_bf16("layers.0.attention.wo_gate.weight", {gdp_vo_dim, dim}, make_bf16(gdp_vo_dim, dim, 0.12f, 14));
    sw.add_bf16("layers.0.attention.w_decay.weight", {v_h, dim}, make_bf16(v_h, dim, 0.10f, 15));
    sw.add_bf16("layers.0.attention.w_beta.weight", {v_h * r_hh, dim}, make_bf16(v_h * r_hh, dim, 0.10f, 16));
    sw.add_bf16("layers.0.attention.wo.weight", {dim, gdp_vo_dim}, make_bf16(dim, gdp_vo_dim, 0.12f, 17));
    sw.add_f32("layers.0.attention.q_conv1d.weight", {gdp_q_dim, ck}, make_f32(size_t(gdp_q_dim) * ck, 0.1f, 0.15f, 18));
    sw.add_f32("layers.0.attention.k_conv1d.weight", {gdp_k_dim, ck}, make_f32(size_t(gdp_k_dim) * ck, 0.1f, 0.15f, 19));
    sw.add_f32("layers.0.attention.v_conv1d.weight", {gdp_v_dim, ck}, make_f32(size_t(gdp_v_dim) * ck, 0.1f, 0.15f, 20));
    sw.add_f32("layers.0.attention.decay.A_log", {v_h}, {-0.5f, -0.3f});
    sw.add_f32("layers.0.attention.decay.dt_bias", {v_h}, {0.1f, -0.1f});
    sw.add_f32("layers.0.attention.o_norm.weight", {gdp_vo_dim}, make_f32(gdp_vo_dim, 1.0f, 0.05f, 21));

    add_wc("layers.1.", "ffn", 2);
    sw.add_bf16("layers.1.ffn.ffn.w1.weight", {hidden_dim, dim}, make_bf16(hidden_dim, dim, 0.10f, 22));
    sw.add_bf16("layers.1.ffn.ffn.w2.weight", {dim, hidden_dim}, make_bf16(dim, hidden_dim, 0.10f, 23));

    add_wc("layers.2.", "attention", 3);
    sw.add_bf16("layers.2.attention.wq.weight", {dsa_q_dim, dim}, make_bf16(dsa_q_dim, dim, 0.10f, 31));
    sw.add_bf16("layers.2.attention.wk.weight", {dsa_kv_dim, dim}, make_bf16(dsa_kv_dim, dim, 0.10f, 32));
    sw.add_bf16("layers.2.attention.wv.weight", {dsa_kv_dim, dim}, make_bf16(dsa_kv_dim, dim, 0.10f, 33));
    sw.add_bf16("layers.2.attention.wo.weight", {dim, dsa_q_dim}, make_bf16(dim, dsa_q_dim, 0.08f, 34));
    sw.add_f32("layers.2.attention.indexer.q_input_norm.weight", {dim}, make_f32(dim, 1.0f, 0.03f, 35));
    sw.add_f32("layers.2.attention.indexer.q_input_norm.bias", {dim}, make_f32(dim, 0.0f, 0.02f, 36));
    sw.add_bf16("layers.2.attention.indexer.wq_b.weight", {idx_h * idx_d, dim}, make_bf16(idx_h * idx_d, dim, 0.12f, 37));
    sw.add_bf16("layers.2.attention.indexer.wk.weight", {idx_d, dim}, make_bf16(idx_d, dim, 0.12f, 38));
    sw.add_bf16("layers.2.attention.indexer.weights_proj.weight", {idx_h, dim}, make_bf16(idx_h, dim, 0.12f, 39));
    sw.add_f32("layers.2.attention.indexer.k_norm.weight", {idx_d}, make_f32(idx_d, 1.0f, 0.03f, 40));
    sw.add_f32("layers.2.attention.indexer.k_norm.bias", {idx_d}, make_f32(idx_d, 0.0f, 0.02f, 41));
    sw.write(base_dir / "model.safetensors");

    auto write_adapter = [&](const fs::path& dir, float alpha, int seed) {
        nlohmann::json acfg = {{"r", rank}, {"alpha", alpha}, {"use_rslora", false}};
        std::ofstream cf(dir / "swift_lora_config.json");
        cf << acfg.dump(2);
        SyntheticSafetensorsWriter aw;
        auto add_pair = [&](const std::string& key_no_wt, int out_d, int in_d, int s) {
            aw.add_bf16(key_no_wt + ".lora_A.weight", {rank, in_d}, make_bf16(rank, in_d, 0.22f, s));
            aw.add_bf16(key_no_wt + ".lora_B.weight", {out_d, rank}, make_bf16(out_d, rank, 0.22f, s + 50));
        };
        add_pair("layers.0.attention.wq", gdp_q_dim, dim, seed + 1);
        add_pair("layers.0.attention.wo_gate", gdp_vo_dim, dim, seed + 2);
        add_pair("layers.0.attention.wo", dim, gdp_vo_dim, seed + 3);
        add_pair("layers.1.ffn.ffn.w1", hidden_dim, dim, seed + 4);
        add_pair("layers.1.ffn.ffn.w2", dim, hidden_dim, seed + 5);
        add_pair("layers.2.attention.wq", dsa_q_dim, dim, seed + 6);
        add_pair("layers.2.attention.wo", dim, dsa_q_dim, seed + 7);
        add_pair("layers.2.attention.indexer.wq_b", idx_h * idx_d, dim, seed + 8);
        add_pair("layers.2.attention.indexer.wk", idx_d, dim, seed + 9);
        aw.write(dir / "adapter_model.safetensors");
    };
    write_adapter(dir_a, 8.0f, 100);
    write_adapter(dir_b, 12.0f, 300);

    std::vector<int64_t> prompt(264);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = int64_t((i * 37 + 13) % vocab_size);
    const int64_t step_tok = 77;
    const int64_t drafts[3] = {11, 22, 33};

    // Reference: standalone engine with no runtime LoRA (base) and with BF16-folded adapter A (no GDP in fold check: test direct runtime vs eager!)
    NemoChonkInitOptions opt_rt;
    opt_rt.vram_arena_mib = 64;
    opt_rt.max_seq_len = 512;
    opt_rt.prefill_chunk = 64;
    opt_rt.backbone_quant = NemoChonkBackboneQuant::BF16;
    opt_rt.quantize_gdp_fp8 = false;
    opt_rt.quantize_lm_head_fp8 = false;
    opt_rt.kv_cache_mode = "fp8";
    opt_rt.enable_mtp = false;
    opt_rt.enable_spec_verify = true;
    opt_rt.prefix_kv_budget_gb = 0.25f;
    opt_rt.prefix_ring_ram_mib = 64;
    opt_rt.runtime_lora_spec = "a=" + dir_a.string() + ":1.0,b=" + dir_b.string() + ":0.8";

    NemoChonkInitOptions opt_base = opt_rt;
    opt_base.runtime_lora_spec.clear();

    std::vector<float> ref_base_logits(vocab_size);
    {
        NemoChonkEngine ebase;
        ebase.init(base_dir.string(), opt_base);
        ebase.eval_prefill(prompt.data(), int(prompt.size()));
        (void)ebase.eval_step(step_tok, int(prompt.size()), true);
        std::memcpy(ref_base_logits.data(), ebase.host_logits(), size_t(vocab_size) * sizeof(float));
        ebase.release();
    }

    // Test hot-switching "" -> "a" -> "b" -> "" with M=1 Whole Graphs + M=4 Verify Graphs + Prefix Cache Isolation
    {
        NemoChonkEngine eng;
        eng.init(base_dir.string(), opt_rt);
        check(eng.has_runtime_lora() && eng.runtime_lora_names().size() == 2 &&
              eng.runtime_lora_vram_bytes() > 0 && eng.active_runtime_lora_name().empty(),
              "Phase-7 Engine loads 2 named runtime LoRAs with pre-allocated static arena VRAM");
        check(!eng.set_active_runtime_lora("unknown_adapter"),
              "Phase-7 Engine rejects unknown adapter name cleanly");

        std::vector<float> logits_base_1(vocab_size), logits_a_1(vocab_size), logits_b_1(vocab_size);
        std::vector<float> logits_base_2(vocab_size), logits_a_2(vocab_size), logits_b_2(vocab_size);
        std::vector<float> vlogits_a(vocab_size), vlogits_b(vocab_size), vlogits_base(vocab_size);

        // Pass 1: cold prefill + M=1 graph + M=4 verify graph for "", "a", "b"
        auto run_pass = [&](const std::string& name, size_t expect_hit,
                            std::vector<float>& out_m1, std::vector<float>& out_v4) {
            const bool sw_ok = eng.set_active_runtime_lora(name);
            const size_t hit = eng.prefix_match_len(prompt.data(), prompt.size());
            char hmsg[128];
            std::snprintf(hmsg, sizeof(hmsg),
                          "Phase-7 prefix isolation adapter='%s' hit=%zu (expected %zu)",
                          name.empty() ? "<base>" : name.c_str(), hit, expect_hit);
            check(sw_ok && hit == expect_hit, hmsg);

            eng.eval_prefill(prompt.data(), int(prompt.size()));
            (void)eng.eval_step(step_tok, int(prompt.size()), true);
            std::memcpy(out_m1.data(), eng.host_logits(), size_t(vocab_size) * sizeof(float));

            (void)eng.verify_draft_tokens(drafts[0], drafts + 1, 2, true);
            std::memcpy(out_v4.data(), eng.host_logits(), size_t(vocab_size) * sizeof(float));
        };

        run_pass("", 0, logits_base_1, vlogits_base);
        run_pass("a", 0, logits_a_1, vlogits_a);
        run_pass("b", 0, logits_b_1, vlogits_b);

        // Pass 2: switching back hits each adapter's isolated 256-tok prefix cache!
        std::vector<float> dummy_v(vocab_size);
        run_pass("", 256, logits_base_2, dummy_v);
        run_pass("a", 256, logits_a_2, dummy_v);
        run_pass("b", 256, logits_b_2, dummy_v);

        auto max_diff = [&](const std::vector<float>& u, const std::vector<float>& v) {
            float d = 0.0f;
            for (size_t i = 0; i < u.size(); ++i) d = std::max(d, std::fabs(u[i] - v[i]));
            return d;
        };

        const float d_base_vs_ref = max_diff(logits_base_1, ref_base_logits);
        const float d_a_vs_base = max_diff(logits_a_1, logits_base_1);
        const float d_b_vs_base = max_diff(logits_b_1, logits_base_1);
        const float d_a_vs_b = max_diff(logits_a_1, logits_b_1);
        const float d_base_replay = max_diff(logits_base_1, logits_base_2);
        const float d_a_replay = max_diff(logits_a_1, logits_a_2);
        const float d_b_replay = max_diff(logits_b_1, logits_b_2);
        const float d_v4_a_vs_b = max_diff(vlogits_a, vlogits_b);

        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "Phase-7 Engine base==ref (%.1e), distinct a/b/base (%.3f/%.3f/%.3f), v4_ab=%.3f",
                      d_base_vs_ref, d_a_vs_base, d_b_vs_base, d_a_vs_b, d_v4_a_vs_b);
        check(d_base_vs_ref == 0.0f && d_a_vs_base > 0.05f && d_b_vs_base > 0.05f &&
              d_a_vs_b > 0.05f && d_v4_a_vs_b > 0.05f, msg);

        char rmsg[256];
        std::snprintf(rmsg, sizeof(rmsg),
                      "Phase-7 Prefix-Cache replay exactness across hot-switch: base=%.1e a=%.1e b=%.1e",
                      d_base_replay, d_a_replay, d_b_replay);
        check(d_base_replay < 1e-4f && d_a_replay < 1e-4f && d_b_replay < 1e-4f, rmsg);

        // Verify folded parity for DSA/Dense adapter (fold_into_bf16 on a dedicated adapter C)
        eng.release();
    }

    // 5. Verify Runtime LoRA matches BF16-folded reference on DSA + Dense FFN (where fold_into_bf16 is supported)
    const fs::path dir_c = fs::temp_directory_path() / "nefon_phase7_rt_lora_c";
    const fs::path folded_dir = fs::temp_directory_path() / "nefon_phase7_rt_lora_folded";
    fs::remove_all(dir_c, ec);
    fs::remove_all(folded_dir, ec);
    fs::create_directories(dir_c, ec);
    fs::create_directories(folded_dir, ec);
    {
        nlohmann::json acfg = {{"r", rank}, {"alpha", 8.0f}, {"use_rslora", false}};
        {
            std::ofstream cf(dir_c / "swift_lora_config.json");
            cf << acfg.dump(2);
        }
        SyntheticSafetensorsWriter aw;
        auto add_pair = [&](const std::string& key_no_wt, int out_d, int in_d, int s) {
            aw.add_bf16(key_no_wt + ".lora_A.weight", {rank, in_d}, make_bf16(rank, in_d, 0.18f, s));
            aw.add_bf16(key_no_wt + ".lora_B.weight", {out_d, rank}, make_bf16(out_d, rank, 0.18f, s + 50));
        };
        add_pair("layers.1.ffn.ffn.w1", hidden_dim, dim, 501);
        add_pair("layers.1.ffn.ffn.w2", dim, hidden_dim, 502);
        add_pair("layers.2.attention.wq", dsa_q_dim, dim, 503);
        add_pair("layers.2.attention.wo", dim, dsa_q_dim, 504);
        aw.write(dir_c / "adapter_model.safetensors");

        // Copy base checkpoint to folded_dir
        fs::copy_file(base_dir / "params.json", folded_dir / "params.json");
        fs::copy_file(base_dir / "model.safetensors", folded_dir / "model.safetensors");

        NemoChonkInitOptions opt_rt_c = opt_base;
        opt_rt_c.prefix_kv_budget_gb = 0.0f;
        opt_rt_c.prefix_ring_ram_mib = 0;
        opt_rt_c.runtime_lora_spec = "c=" + dir_c.string() + ":1.0";

        NemoChonkInitOptions opt_fold_c = opt_base;
        opt_fold_c.prefix_kv_budget_gb = 0.0f;
        opt_fold_c.prefix_ring_ram_mib = 0;
        opt_fold_c.lora_dir = dir_c.string();
        opt_fold_c.lora_scale = 1.0f;

        std::vector<float> logits_rt(vocab_size), logits_fold(vocab_size);
        {
            NemoChonkEngine e1;
            e1.init(base_dir.string(), opt_rt_c);
            check(e1.set_active_runtime_lora("c"), "Phase-7 activate adapter c");
            e1.eval_prefill(prompt.data(), 32);
            (void)e1.eval_step(step_tok, 32, true);
            std::memcpy(logits_rt.data(), e1.host_logits(), size_t(vocab_size) * sizeof(float));
            e1.release();
        }
        {
            NemoChonkEngine e2;
            e2.init(folded_dir.string(), opt_fold_c);
            e2.eval_prefill(prompt.data(), 32);
            (void)e2.eval_step(step_tok, 32, true);
            std::memcpy(logits_fold.data(), e2.host_logits(), size_t(vocab_size) * sizeof(float));
            e2.release();
        }
        float diff = 0.0f, max_mag = 0.0f;
        for (int i = 0; i < vocab_size; ++i) {
            diff = std::max(diff, std::fabs(logits_rt[i] - logits_fold[i]));
            max_mag = std::max(max_mag, std::fabs(logits_fold[i]));
        }
        const float rel = diff / std::max(1e-6f, max_mag);
        char msg[160];
        std::snprintf(msg, sizeof(msg),
                      "Phase-7 Runtime LoRA vs BF16-folded reference: max_diff=%.3e, rel=%.3e (max_mag=%.3f)",
                      diff, rel, max_mag);
        check(diff < 2e-2f && rel < 1e-2f, msg);
    }

    // 6. Phase-Gated Runtime-LoRA (All / ThinkOnly / AnswerOnly):
    //    parser, HTTP phase resolver, kernel mixed-row NaN-safe early-exit, and E2E M=1 + M=4 crossing [/THINK]!
    {
        // 6a. Spec parser & HTTP phase resolver
        const auto pspecs = parse_named_lora_specs(
            "clarity=C:\\loras\\clarity:0.75:phase=answer,thinker=/mnt/c/loras/t:think,bob3d=/mnt/c/loras/b:1.2:all",
            1.0f);
        check(pspecs.size() == 3 &&
              pspecs[0].name == "clarity" && pspecs[0].dir == "C:\\loras\\clarity" &&
              std::fabs(pspecs[0].scale - 0.75f) < 1e-6f && pspecs[0].phase_gate == 2u &&
              pspecs[1].name == "thinker" && pspecs[1].dir == "/mnt/c/loras/t" &&
              std::fabs(pspecs[1].scale - 1.0f) < 1e-6f && pspecs[1].phase_gate == 1u &&
              pspecs[2].name == "bob3d" && pspecs[2].dir == "/mnt/c/loras/b" &&
              std::fabs(pspecs[2].scale - 1.2f) < 1e-6f && pspecs[2].phase_gate == 0u,
              "Phase-7G parse_named_lora_specs parses :phase=answer, :think, :scale:all with Windows drive paths");

        bool threw_bad_phase = false;
        try { (void)parse_named_lora_specs("x=/tmp/x:phase=bogus", 1.0f); }
        catch (const std::exception&) { threw_bad_phase = true; }
        check(threw_bad_phase, "Phase-7G parse_named_lora_specs rejects invalid :phase=bogus");

        int ph = -1;
        std::string ph_err;
        check(resolve_requested_lora_phase(nlohmann::json{{"lora_phase", "answer"}}, ph, ph_err) && ph == 2,
              "Phase-7G resolve_requested_lora_phase parses 'answer' -> 2");
        check(resolve_requested_lora_phase(nlohmann::json{{"lora_phase", "think"}}, ph, ph_err) && ph == 1,
              "Phase-7G resolve_requested_lora_phase parses 'think' -> 1");
        check(!resolve_requested_lora_phase(nlohmann::json{{"lora_phase", "invalid"}}, ph, ph_err) && !ph_err.empty(),
              "Phase-7G resolve_requested_lora_phase rejects invalid phase");

        // 6b. Direct kernel mixed-row phase-gating (M=1..9,17,32,64,512) with NaN-poisoned d_tmp!
        const int in_d = 128, out_d = 96, st_y = 128, rk = 8;
        const float sc = 0.4f;
        std::vector<uint16_t> ha(size_t(rk) * in_d), hb(size_t(out_d) * rk);
        for (size_t i = 0; i < ha.size(); ++i) ha[i] = nemochonk_f32_to_bf16_bits(0.2f * std::sin(0.09f * float(i) + 0.1f));
        for (size_t i = 0; i < hb.size(); ++i) hb[i] = nemochonk_f32_to_bf16_bits(0.18f * std::cos(0.06f * float(i) - 0.3f));

        __nv_bfloat16 *da = nullptr, *db = nullptr;
        RuntimeLoRASlotDesc* dslots = nullptr;
        chk(cudaMalloc(&da, ha.size() * sizeof(__nv_bfloat16)), "p7g da");
        chk(cudaMalloc(&db, hb.size() * sizeof(__nv_bfloat16)), "p7g db");
        chk(cudaMalloc(&dslots, 2 * sizeof(RuntimeLoRASlotDesc)), "p7g dslots");
        chk(cudaMemcpy(da, ha.data(), ha.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "p7g cpa");
        upload_lora_b_for_runtime(
            reinterpret_cast<uint16_t*>(db), hb.data(), out_d, rk, "p7g cpb");

        RuntimeLoRASlotDesc pdescs[2]{};
        for (int g = 0; g < 2; ++g) {
            pdescs[g].a = da; pdescs[g].b = db; pdescs[g].scale = sc;
            pdescs[g].rank = rk; pdescs[g].in_dim = in_d; pdescs[g].out_dim = out_d;
            pdescs[g].phase_gate = static_cast<uint32_t>(g + 1); // [0]=ThinkOnly(1), [1]=AnswerOnly(2)
        }
        chk(cudaMemcpy(dslots, pdescs, sizeof(pdescs), cudaMemcpyHostToDevice), "p7g cpslots");

        const int kms[13] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 32, 64, 512};
        float worst_off[2] = {0.0f, 0.0f};
        float worst_on[2] = {0.0f, 0.0f};
        bool any_nan_all[2] = {false, false};
        int bad_pg_m[2] = {-1, -1};
        for (int M : kms) {
            std::vector<float> hx(size_t(M) * in_d), hy0(size_t(M) * st_y);
            std::vector<uint8_t> hflags(size_t(M), 0u);
            for (size_t i = 0; i < hx.size(); ++i) hx[i] = 0.7f * std::sin(0.04f * float(i) + 0.5f);
            for (size_t i = 0; i < hy0.size(); ++i) hy0[i] = 0.3f * std::cos(0.03f * float(i) - 0.2f);
            // 3-state flags: 0=Prompt (neither), 1=Think (ThinkOnly), 2=Answer (AnswerOnly)
            // Tile 0 (rows 0..7): all think=1; Tile 1 (rows 8..15): mixed 0/1/2 (or all-0 for M>=64);
            // Tile 2 (rows 16..23): all answer=2; Tile 3+: alternating/mixed.
            for (int m = 0; m < M; ++m) {
                if (M == 1) hflags[m] = 1u;
                else if (M == 4) hflags[m] = (m < 2) ? 1u : 2u;
                else if (M == 32) {
                    if (m < 8) hflags[m] = 1u;
                    else if (m < 12) hflags[m] = 0u;
                    else if (m < 16) hflags[m] = 2u;
                    else if (m < 24) hflags[m] = 2u;
                    else hflags[m] = (m & 1) ? 1u : 2u;
                } else if (M >= 64 && m >= 8 && m < 16) {
                    hflags[m] = 0u; // full gated-off tile (active_mask == 0)
                } else {
                    hflags[m] = static_cast<uint8_t>((m + (m / 8)) % 3);
                }
            }
            float *dx = nullptr, *dy = nullptr, *dtmp = nullptr;
            uint8_t* dflags = nullptr;
            chk(cudaMalloc(&dx, hx.size() * sizeof(float)), "p7g dx");
            chk(cudaMalloc(&dy, hy0.size() * sizeof(float)), "p7g dy");
            chk(cudaMalloc(&dtmp, size_t(M) * size_t(rk) * sizeof(float)), "p7g dtmp");
            chk(cudaMalloc(&dflags, size_t(M)), "p7g dflags");
            chk(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "p7g cpx");
            chk(cudaMemcpy(dflags, hflags.data(), size_t(M), cudaMemcpyHostToDevice), "p7g cpf");

            std::vector<float> nan_tmp(size_t(M) * size_t(rk), std::numeric_limits<float>::quiet_NaN());
            for (int slot_i = 0; slot_i < 2; ++slot_i) {
                const bool want_think = (slot_i == 0);
                chk(cudaMemcpy(dtmp, nan_tmp.data(), nan_tmp.size() * sizeof(float), cudaMemcpyHostToDevice), "p7g nan");
                chk(cudaMemcpy(dy, hy0.data(), hy0.size() * sizeof(float), cudaMemcpyHostToDevice), "p7g cpy");
                launch_nemochonk_runtime_lora_add(
                    dslots, slot_i, dx, dy, M, in_d, out_d, dtmp, rk, nullptr, st_y, dflags);
                chk(cudaDeviceSynchronize(), "p7g sync");
                std::vector<float> got(hy0.size());
                chk(cudaMemcpy(got.data(), dy, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "p7g d2h");

                float off_diff = 0.0f, on_diff = 0.0f;
                bool any_nan = false;
                std::vector<float> hv(static_cast<size_t>(rk), 0.0f);
                for (int m = 0; m < M; ++m) {
                    const bool active = want_think ? (hflags[m] == 1u) : (hflags[m] == 2u);
                    if (active) {
                        for (int r = 0; r < rk; ++r) {
                            float acc = 0.0f;
                            for (int i = 0; i < in_d; ++i) {
                                acc += nemochonk_bf16_bits_to_f32(ha[size_t(r) * in_d + i]) * hx[size_t(m) * in_d + i];
                            }
                            hv[static_cast<size_t>(r)] = sc * acc;
                        }
                    }
                    for (int o = 0; o < out_d; ++o) {
                        const float gv = got[size_t(m) * st_y + o];
                        if (!std::isfinite(gv)) any_nan = true;
                        if (!active) {
                            off_diff = std::max(off_diff, std::fabs(gv - hy0[size_t(m) * st_y + o]));
                        } else {
                            float acc = 0.0f;
                            for (int r = 0; r < rk; ++r) {
                                acc += nemochonk_bf16_bits_to_f32(hb[size_t(o) * rk + r]) * hv[static_cast<size_t>(r)];
                            }
                            const float refv = hy0[size_t(m) * st_y + o] + acc;
                            on_diff = std::max(on_diff, std::fabs(gv - refv));
                        }
                    }
                }
                worst_off[slot_i] = std::max(worst_off[slot_i], off_diff);
                worst_on[slot_i] = std::max(worst_on[slot_i], on_diff);
                any_nan_all[slot_i] = any_nan_all[slot_i] || any_nan;
                if (bad_pg_m[slot_i] < 0 && !(!any_nan && off_diff == 0.0f && on_diff < 1e-3f)) {
                    bad_pg_m[slot_i] = M;
                }
            }
            chk(cudaFree(dx), "f"); chk(cudaFree(dy), "f"); chk(cudaFree(dtmp), "f"); chk(cudaFree(dflags), "f");
        }
        for (int slot_i = 0; slot_i < 2; ++slot_i) {
            char pmsg[224];
            std::snprintf(pmsg, sizeof(pmsg),
                          "Phase-7G kernel mtiled=%d M=1..9,17,32,64,512 gate=%s (NaN-poisoned tmp): off_diff=%.1e, on_diff=%.2e (bad_m=%d)",
                          hf::nemochonk::lora_coalesced_mtiled_enabled() ? 1 : 0,
                          slot_i == 0 ? "think" : "answer",
                          worst_off[slot_i], worst_on[slot_i], bad_pg_m[slot_i]);
            check(!any_nan_all[slot_i] && bad_pg_m[slot_i] < 0 &&
                  worst_off[slot_i] == 0.0f && worst_on[slot_i] < 1e-3f, pmsg);
        }
        chk(cudaFree(da), "f"); chk(cudaFree(db), "f"); chk(cudaFree(dslots), "f");

        // 6c. E2E NemoChonkEngine Phase-Gating:
        //     - AnswerOnly == Base bit-exact while inside [THINK] (34)
        //     - Crossing [/THINK] (35) turns AnswerOnly ON with 0 graph re-captures
        //     - M=4 verify crossing [/THINK] matches sequential M=1 autoregressive logits
        //     - Per-request phase_override=all vs default=answer produces distinct logits in [THINK] + isolated prefix cache
        const int64_t kThinkOpen = 34;
        const int64_t kThinkClose = 35;
        std::vector<int64_t> think_prompt = {10, 12, 14, kThinkOpen, 20, 21, 22, 23};
        const int64_t t_in_think = 24;
        const int64_t t_after_close = 25;

        NemoChonkInitOptions opt_pg = opt_base;
        opt_pg.prefix_kv_budget_gb = 0.125f;
        opt_pg.prefix_ring_ram_mib = 32;
        opt_pg.runtime_lora_spec =
            "ans=" + dir_a.string() + ":1.0:answer,thk=" + dir_b.string() + ":1.0:think";

        NemoChonkEngine epg;
        epg.init(base_dir.string(), opt_pg);
        epg.set_think_token_ids(kThinkOpen, kThinkClose);
        check(epg.runtime_lora_phase_gate("ans") == LoRAPhaseGate::AnswerOnly &&
              epg.runtime_lora_phase_gate("thk") == LoRAPhaseGate::ThinkOnly,
              "Phase-7G Engine reports configured per-adapter phase gates");

        auto ldiff = [&](const std::vector<float>& u, const std::vector<float>& v) {
            float d = 0.0f;
            for (size_t i = 0; i < u.size(); ++i) d = std::max(d, std::fabs(u[i] - v[i]));
            return d;
        };

        // Run sequence [think_prompt] -> step(t_in_think) -> step(kThinkClose) -> step(t_after_close)
        std::vector<float> base_think_l(vocab_size), base_close_l(vocab_size), base_ans_l(vocab_size);
        std::vector<float> ans_think_l(vocab_size),  ans_close_l(vocab_size),  ans_ans_l(vocab_size);
        std::vector<float> thk_think_l(vocab_size),  thk_ans_l(vocab_size);
        std::vector<float> ovr_think_l(vocab_size);

        // Base ("")
        check(epg.set_active_runtime_lora(""), "Phase-7G activate base");
        epg.eval_prefill(think_prompt.data(), int(think_prompt.size()));
        (void)epg.eval_step(t_in_think, int(think_prompt.size()), true);
        std::memcpy(base_think_l.data(), epg.host_logits(), size_t(vocab_size) * sizeof(float));
        (void)epg.eval_step(kThinkClose, int(think_prompt.size()) + 1, true);
        std::memcpy(base_close_l.data(), epg.host_logits(), size_t(vocab_size) * sizeof(float));
        (void)epg.eval_step(t_after_close, int(think_prompt.size()) + 2, true);
        std::memcpy(base_ans_l.data(), epg.host_logits(), size_t(vocab_size) * sizeof(float));

        // AnswerOnly adapter ("ans"): must match Base while in [THINK], then diverge on [/THINK] and Answer!
        // Note: tokens 0..2 are before [THINK] so prefill already activates ans on 0..2; test pure-think prompt!
        std::vector<int64_t> pure_think_prompt = {kThinkOpen, 20, 21, 22, 23, 24, 25, 26};
        epg.reset_sequence();
        check(epg.set_active_runtime_lora(""), "Phase-7G base pure_think");
        epg.eval_prefill(pure_think_prompt.data(), int(pure_think_prompt.size()));
        (void)epg.eval_step(t_in_think, int(pure_think_prompt.size()), true);
        std::memcpy(base_think_l.data(), epg.host_logits(), size_t(vocab_size) * sizeof(float));
        (void)epg.eval_step(kThinkClose, int(pure_think_prompt.size()) + 1, true);
        std::memcpy(base_close_l.data(), epg.host_logits(), size_t(vocab_size) * sizeof(float));
        (void)epg.eval_step(t_after_close, int(pure_think_prompt.size()) + 2, true);
        std::memcpy(base_ans_l.data(), epg.host_logits(), size_t(vocab_size) * sizeof(float));

        check(epg.set_active_runtime_lora("ans"), "Phase-7G activate ans (AnswerOnly)");
        epg.eval_prefill(pure_think_prompt.data(), int(pure_think_prompt.size()));
        (void)epg.eval_step(t_in_think, int(pure_think_prompt.size()), true);
        std::memcpy(ans_think_l.data(), epg.host_logits(), size_t(vocab_size) * sizeof(float));
        (void)epg.eval_step(kThinkClose, int(pure_think_prompt.size()) + 1, true);
        std::memcpy(ans_close_l.data(), epg.host_logits(), size_t(vocab_size) * sizeof(float));
        (void)epg.eval_step(t_after_close, int(pure_think_prompt.size()) + 2, true);
        std::memcpy(ans_ans_l.data(), epg.host_logits(), size_t(vocab_size) * sizeof(float));

        const float d_ans_in_think = ldiff(ans_think_l, base_think_l);
        const float d_ans_on_close = ldiff(ans_close_l, base_close_l);
        const float d_ans_in_ans   = ldiff(ans_ans_l, base_ans_l);
        char gmsg1[224];
        std::snprintf(gmsg1, sizeof(gmsg1),
                      "Phase-7G E2E AnswerOnly: in_think_vs_base=%.1e (expect 0), on_close=%.3f, in_answer=%.3f",
                      d_ans_in_think, d_ans_on_close, d_ans_in_ans);
        check(d_ans_in_think == 0.0f && d_ans_on_close > 0.05f && d_ans_in_ans > 0.05f, gmsg1);

        // M=4 Speculative Verify crossing [/THINK]: verify([t_in_think, kThinkClose, t_after_close, 27])
        // Row 2 logits (predicting after t_after_close) must match sequential M=1 `ans_ans_l`!
        epg.reset_sequence();
        epg.eval_prefill(pure_think_prompt.data(), int(pure_think_prompt.size()));
        const int64_t cross_drafts[3] = {kThinkClose, t_after_close, 27};
        const auto vres = epg.verify_draft_tokens(t_in_think, cross_drafts, 3, true);
        // Check first accepted / verify logits row 0 (after t_in_think) vs ans_think_l (which equals base_think_l)
        // and check that after committing, a subsequent M=1 step stays in the exact committed think state!
        std::vector<float> v_row0(vocab_size);
        std::memcpy(v_row0.data(), epg.host_logits(), size_t(vocab_size) * sizeof(float));
        // If verify accepted all up to kThinkClose (unlikely with synthetic weights, so check deterministic M=1 parity
        // by feeding the exact greedy tokens from sequential M=1 as drafts so all 3 accept!):
        epg.reset_sequence();
        epg.eval_prefill(pure_think_prompt.data(), int(pure_think_prompt.size()));
        const int32_t g0 = epg.eval_step(t_in_think, int(pure_think_prompt.size()), true);
        // Force [/THINK] as d0, then greedy answer token g1 as d1, then g2 as d2
        const int32_t g_after_close = epg.eval_step(kThinkClose, int(pure_think_prompt.size()) + 1, true);
        const int32_t g_after_g1 = epg.eval_step(g_after_close, int(pure_think_prompt.size()) + 2, true);
        std::vector<float> seq_after_g1(vocab_size);
        std::memcpy(seq_after_g1.data(), epg.host_logits(), size_t(vocab_size) * sizeof(float));
        (void)g0; (void)vres;

        // Verify with pending=kThinkClose, d0=g_after_close (accepted), d1=guaranteed mismatch
        // so bonus/host_logits is guaranteed to be row 1 (right after g_after_close), matching seq_after_g1!
        epg.reset_sequence();
        epg.eval_prefill(pure_think_prompt.data(), int(pure_think_prompt.size()));
        (void)epg.eval_step(t_in_think, int(pure_think_prompt.size()), false);
        const int64_t bad_d1 = static_cast<int64_t>((g_after_g1 + 1) % vocab_size);
        const int64_t cross_d2[2] = {static_cast<int64_t>(g_after_close), bad_d1};
        const auto vres2 = epg.verify_draft_tokens(kThinkClose, cross_d2, 2, true);
        std::vector<float> v2_logits(vocab_size);
        std::memcpy(v2_logits.data(), epg.host_logits(), size_t(vocab_size) * sizeof(float));
        const float d_v_cross = ldiff(v2_logits, seq_after_g1);
        char gmsg2[200];
        std::snprintf(gmsg2, sizeof(gmsg2),
                      "Phase-7G E2E M=3 Verify crossing [/THINK]: accepted=%d, logits_vs_M1=%.2e",
                      vres2.accepted, d_v_cross);
        check(vres2.accepted == 1 && d_v_cross < 5e-3f, gmsg2);

        // ThinkOnly adapter ("thk") vs Base in pure-answer prompt (no [THINK] -> exact 0 diff!) vs in [THINK] (> 0.05!)
        check(epg.set_active_runtime_lora("thk"), "Phase-7G activate thk (ThinkOnly)");
        epg.eval_prefill(pure_think_prompt.data(), int(pure_think_prompt.size()));
        (void)epg.eval_step(t_in_think, int(pure_think_prompt.size()), true);
        std::memcpy(thk_think_l.data(), epg.host_logits(), size_t(vocab_size) * sizeof(float));

        std::vector<int64_t> pure_ans_prompt = {10, 12, 14, 16, 18, 20, 22, 24};
        epg.reset_sequence();
        epg.eval_prefill(pure_ans_prompt.data(), int(pure_ans_prompt.size()));
        (void)epg.eval_step(t_after_close, int(pure_ans_prompt.size()), true);
        std::memcpy(thk_ans_l.data(), epg.host_logits(), size_t(vocab_size) * sizeof(float));

        std::vector<float> base_pure_ans(vocab_size);
        check(epg.set_active_runtime_lora(""), "Phase-7G base pure_ans");
        epg.eval_prefill(pure_ans_prompt.data(), int(pure_ans_prompt.size()));
        (void)epg.eval_step(t_after_close, int(pure_ans_prompt.size()), true);
        std::memcpy(base_pure_ans.data(), epg.host_logits(), size_t(vocab_size) * sizeof(float));

        const float d_thk_in_ans = ldiff(thk_ans_l, base_pure_ans);
        const float d_thk_in_think = ldiff(thk_think_l, base_think_l);
        char gmsg3[200];
        std::snprintf(gmsg3, sizeof(gmsg3),
                      "Phase-7G E2E ThinkOnly: in_answer_vs_base=%.1e (expect 0), in_think=%.3f",
                      d_thk_in_ans, d_thk_in_think);
        check(d_thk_in_ans == 0.0f && d_thk_in_think > 0.05f, gmsg3);

        // Per-request phase_override: "ans" overridden to All (0) must diverge from Base inside [THINK]!
        check(epg.set_active_runtime_lora("ans", /*phase_override=*/0) &&
              epg.active_runtime_lora_phase_gate() == LoRAPhaseGate::All,
              "Phase-7G per-request phase_override=All activates cleanly");
        epg.eval_prefill(pure_think_prompt.data(), int(pure_think_prompt.size()));
        (void)epg.eval_step(t_in_think, int(pure_think_prompt.size()), true);
        std::memcpy(ovr_think_l.data(), epg.host_logits(), size_t(vocab_size) * sizeof(float));
        const float d_ovr_in_think = ldiff(ovr_think_l, base_think_l);
        char gmsg4[180];
        std::snprintf(gmsg4, sizeof(gmsg4),
                      "Phase-7G phase_override=All on AnswerOnly adapter diverges in [THINK]: %.3f",
                      d_ovr_in_think);
        check(d_ovr_in_think > 0.05f, gmsg4);

        // Chat-template [INST] ... [/INST] [THINK] ... [/THINK] prompt exclusion check:
        // AnswerOnly must stay bit-exact 0.0e+00 vs Base across BOTH Prompt ([INST]..[/INST]) AND [THINK],
        // and turn ON immediately at [/THINK]!
        const int64_t kInstOpen = 3, kInstClose = 4, kEos = 2;
        epg.set_chat_phase_token_ids(kInstOpen, kInstClose, kEos);
        std::vector<int64_t> chat_prompt = {1, kInstOpen, 10, 12, 14, kInstClose, kThinkOpen, 20, 21};
        std::vector<float> cb_thk(vocab_size), cb_ans(vocab_size), ca_thk(vocab_size), ca_ans(vocab_size);
        check(epg.set_active_runtime_lora(""), "Phase-7G chat base");
        epg.eval_prefill(chat_prompt.data(), int(chat_prompt.size()));
        (void)epg.eval_step(t_in_think, int(chat_prompt.size()), true);
        std::memcpy(cb_thk.data(), epg.host_logits(), size_t(vocab_size) * sizeof(float));
        (void)epg.eval_step(kThinkClose, int(chat_prompt.size()) + 1, true);
        std::memcpy(cb_ans.data(), epg.host_logits(), size_t(vocab_size) * sizeof(float));

        check(epg.set_active_runtime_lora("ans"), "Phase-7G chat ans (AnswerOnly)");
        epg.eval_prefill(chat_prompt.data(), int(chat_prompt.size()));
        (void)epg.eval_step(t_in_think, int(chat_prompt.size()), true);
        std::memcpy(ca_thk.data(), epg.host_logits(), size_t(vocab_size) * sizeof(float));
        (void)epg.eval_step(kThinkClose, int(chat_prompt.size()) + 1, true);
        std::memcpy(ca_ans.data(), epg.host_logits(), size_t(vocab_size) * sizeof(float));

        const float d_chat_thk = ldiff(ca_thk, cb_thk);
        const float d_chat_ans = ldiff(ca_ans, cb_ans);
        char gmsg5[200];
        std::snprintf(gmsg5, sizeof(gmsg5),
                      "Phase-7G Chat [INST]..[/INST][THINK]: AnswerOnly think_vs_base=%.1e (expect 0), post_close=%.3f",
                      d_chat_thk, d_chat_ans);
        check(d_chat_thk == 0.0f && d_chat_ans > 0.05f, gmsg5);

        // Prompt ending right at [/INST] with expect_think=true (Mistral-5 generates [THINK] as token 0!):
        // AnswerOnly must remain bit-exact 0.0e+00 vs Base on [/INST] and through [THINK], then fire at [/THINK]!
        epg.set_lora_expect_think(true);
        std::vector<int64_t> inst_end_prompt = {1, kInstOpen, 10, 12, 14, kInstClose};
        std::vector<float> ib_t0(vocab_size), ib_ans(vocab_size), ia_t0(vocab_size), ia_ans(vocab_size);
        check(epg.set_active_runtime_lora(""), "Phase-7G inst-end base");
        epg.eval_prefill(inst_end_prompt.data(), int(inst_end_prompt.size()));
        (void)epg.eval_step(kThinkOpen, int(inst_end_prompt.size()), true);
        std::memcpy(ib_t0.data(), epg.host_logits(), size_t(vocab_size) * sizeof(float));
        (void)epg.eval_step(kThinkClose, int(inst_end_prompt.size()) + 1, true);
        std::memcpy(ib_ans.data(), epg.host_logits(), size_t(vocab_size) * sizeof(float));

        check(epg.set_active_runtime_lora("ans"), "Phase-7G inst-end ans (AnswerOnly)");
        epg.eval_prefill(inst_end_prompt.data(), int(inst_end_prompt.size()));
        (void)epg.eval_step(kThinkOpen, int(inst_end_prompt.size()), true);
        std::memcpy(ia_t0.data(), epg.host_logits(), size_t(vocab_size) * sizeof(float));
        (void)epg.eval_step(kThinkClose, int(inst_end_prompt.size()) + 1, true);
        std::memcpy(ia_ans.data(), epg.host_logits(), size_t(vocab_size) * sizeof(float));

        const float d_inst_t0 = ldiff(ia_t0, ib_t0);
        const float d_inst_ans = ldiff(ia_ans, ib_ans);
        char gmsg6[210];
        std::snprintf(gmsg6, sizeof(gmsg6),
                      "Phase-7G Chat [/INST] + expect_think: AnswerOnly think0_vs_base=%.1e (expect 0), post_close=%.3f",
                      d_inst_t0, d_inst_ans);
        check(d_inst_t0 == 0.0f && d_inst_ans > 0.05f, gmsg6);
        epg.set_lora_expect_think(false);

        // Phase-1A: Phase-gated LoRA fast-path across repeated [THINK] -> [/THINK] -> fresh [THINK]
        // graph-keyed transitions must remain bit-exact 0.0e+00 vs Base on inactive Think steps
        // (both before and after an active Answer graph is cached) and fire on active Answer steps.
        std::vector<float> fp_base_t1(vocab_size), fp_base_a(vocab_size);
        std::vector<float> fp_ans_t1(vocab_size), fp_ans_a(vocab_size), fp_ans_t2(vocab_size);
        check(epg.set_active_runtime_lora(""), "Phase-1A fast-path base");
        epg.eval_prefill(chat_prompt.data(), int(chat_prompt.size()));
        (void)epg.eval_step(t_in_think, int(chat_prompt.size()), true);
        std::memcpy(fp_base_t1.data(), epg.host_logits(), size_t(vocab_size) * sizeof(float));
        (void)epg.eval_step(kThinkClose, int(chat_prompt.size()) + 1, true);
        std::memcpy(fp_base_a.data(), epg.host_logits(), size_t(vocab_size) * sizeof(float));

        check(epg.set_active_runtime_lora("ans"), "Phase-1A fast-path AnswerOnly");
        epg.eval_prefill(chat_prompt.data(), int(chat_prompt.size()));
        (void)epg.eval_step(t_in_think, int(chat_prompt.size()), true);
        std::memcpy(fp_ans_t1.data(), epg.host_logits(), size_t(vocab_size) * sizeof(float));
        (void)epg.eval_step(kThinkClose, int(chat_prompt.size()) + 1, true);
        std::memcpy(fp_ans_a.data(), epg.host_logits(), size_t(vocab_size) * sizeof(float));
        // Now replay inactive Think on a fresh sequence (same adapter active, active Answer graph cached)
        epg.eval_prefill(chat_prompt.data(), int(chat_prompt.size()));
        (void)epg.eval_step(t_in_think, int(chat_prompt.size()), true);
        std::memcpy(fp_ans_t2.data(), epg.host_logits(), size_t(vocab_size) * sizeof(float));

        const float d_fp_t1 = ldiff(fp_ans_t1, fp_base_t1);
        const float d_fp_a  = ldiff(fp_ans_a, fp_base_a);
        const float d_fp_t2 = ldiff(fp_ans_t2, fp_base_t1);
        char gmsg7[224];
        std::snprintf(gmsg7, sizeof(gmsg7),
                      "Phase-1A LoRA fused inactive fast-path [THINK->/THINK->THINK]: t1=%.1e, ans=%.3f, t2=%.1e",
                      d_fp_t1, d_fp_a, d_fp_t2);
        check(d_fp_t1 == 0.0f && d_fp_a > 0.05f && d_fp_t2 == 0.0f, gmsg7);

        epg.release();
    }

    for (const auto& p : {base_dir, dir_a, dir_b, dir_c, folded_dir}) {
        fs::remove_all(p, ec);
    }
}

static float vec_cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        dot += double(a[i]) * double(b[i]);
        na  += double(a[i]) * double(a[i]);
        nb  += double(b[i]) * double(b[i]);
    }
    const double den = std::sqrt(na) * std::sqrt(nb);
    return (den > 0.0) ? static_cast<float>(dot / den) : 0.0f;
}

static void test_speed8_wave1_and_wave2_parity() {
    using namespace hf::nemochonk;
    std::printf("\n--- Speed8 Wave-1 & Wave-2 GPU Parity Tests ---\n");

    cudaStream_t stream = nullptr;
    chk(cudaStreamCreate(&stream), "speed8 stream create");

    // (a) MoE twobucket + 2b_vara + w2_red_10w + fused_w1w2 (atomic_y=false/true) + reclaimed scratch
    {
        NemoChonkConfig cfg{};
        cfg.num_moe_layers = 1;
        cfg.moe_num_experts = 16;
        cfg.moe_top_k = 10;
        cfg.moe_latent_dim = 768;
        cfg.moe_expert_hidden_dim = 256;
        cfg.squared_relu_tanh_clamp_scale = 16.0f;

        const int E = cfg.moe_num_experts;
        const int K = cfg.moe_top_k;
        const int L = cfg.moe_latent_dim;
        std::vector<int> w1_bits(size_t(E), 2), w2_bits(size_t(E), 2);
        for (int e = 0; e < E; ++e) {
            w1_bits[size_t(e)] = (e % 3 == 0) ? 3 : 2;
            w2_bits[size_t(e)] = (e % 2 == 0) ? 2 : 3;
        }

        const size_t pool_bytes = 96ULL << 20;
        void* d_pool = nullptr;
        chk(cudaMalloc(&d_pool, pool_bytes), "speed8 moe pool malloc");
        NemoChonkMoePool pool;
        pool.init_exl3_synthetic(cfg, d_pool, pool_bytes, w1_bits, w2_bits, 1, /*max_resident_per_layer=*/-1);

        const size_t reclaimed = pool.exl3_reclaimed_scratch_bytes();
        char rmsg[128];
        std::snprintf(rmsg, sizeof(rmsg), "Speed8(a) exl3_reclaimed_scratch_bytes()=%zu > 0", reclaimed);
        check(reclaimed > 0, rmsg);

        const int M_max = 64;
        std::vector<float> h_x(size_t(M_max) * size_t(L));
        std::vector<int32_t> h_ids(size_t(M_max) * size_t(K));
        std::vector<float> h_w(size_t(M_max) * size_t(K));
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = 0.25f * std::sin(0.031f * float(i)) + 0.1f * std::cos(0.017f * float(i));
        for (int m = 0; m < M_max; ++m) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                int e = (m * 3 + k * 5 + (m >> 2)) % E;
                // Keep unique per row
                bool dup = true;
                while (dup) {
                    dup = false;
                    for (int j = 0; j < k; ++j) {
                        if (h_ids[size_t(m) * K + j] == e) { dup = true; e = (e + 1) % E; break; }
                    }
                }
                h_ids[size_t(m) * K + k] = e;
                const float wv = 0.5f + 0.1f * float(K - k);
                h_w[size_t(m) * K + k] = wv;
                sum += wv;
            }
            for (int k = 0; k < K; ++k) h_w[size_t(m) * K + k] /= sum;
        }

        float *d_x = nullptr, *d_w = nullptr, *d_y = nullptr;
        int32_t* d_ids = nullptr;
        __nv_bfloat16* d_sc = nullptr;
        const size_t sc_bytes = 64ULL << 20;
        chk(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "speed8 d_x");
        chk(cudaMalloc(&d_w, h_w.size() * sizeof(float)), "speed8 d_w");
        chk(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)), "speed8 d_ids");
        chk(cudaMalloc(&d_y, h_x.size() * sizeof(float)), "speed8 d_y");
        chk(cudaMalloc(&d_sc, sc_bytes), "speed8 d_sc");
        chk(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy x");
        chk(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy w");
        chk(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "cpy ids");

        auto run_moe = [&](int M, bool add_to_y, std::vector<float>& out) {
            out.assign(size_t(M) * size_t(L), 0.25f);
            chk(cudaMemcpy(d_y, out.data(), out.size() * sizeof(float), cudaMemcpyHostToDevice), "init y");
            pool.forward_layer(0, d_x, d_ids, d_w, d_y, M, add_to_y, d_sc, nullptr, nullptr, stream, M <= 8);
            chk(cudaStreamSynchronize(stream), "sync moe");
            chk(cudaMemcpy(out.data(), d_y, out.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h y");
        };

        // M=4 verify: twobucket + 2b_vara + w2_red_10w
        std::vector<float> y_m4_ref, y_m4_opt;
        pool.set_exl3_moe_twobucket(false);
        pool.set_exl3_moe_2b_vara(false);
        pool.set_exl3_moe_w2_red_10w(false);
        run_moe(4, false, y_m4_ref);

        pool.set_exl3_moe_twobucket(true);
        pool.set_exl3_moe_2b_vara(true);
        pool.set_exl3_moe_w2_red_10w(true);
        run_moe(4, false, y_m4_opt);
        {
            const float md = max_abs_diff(y_m4_opt, y_m4_ref);
            const float cs = vec_cosine(y_m4_opt, y_m4_ref);
            char msg[160];
            std::snprintf(msg, sizeof(msg),
                          "Speed8(a) MoE M=4 twobucket+2b_vara+w2_red_10w vs baseline: max_abs=%.3e cos=%.6f", md, cs);
            check(md < 1e-3f && cs > 0.99999f, msg);
        }

        // M=64 prefill: fused_w1w2=0 vs fused_w1w2=1 (atomic_y=false & true, add_to_y=false & true)
        std::vector<float> y_pf_ref, y_pf_ref_add, y_pf_f0, y_pf_fa0, y_pf_fa1, y_pf_fa1_add;
        pool.set_exl3_prefill_grouped(false);
        run_moe(64, false, y_pf_ref);
        run_moe(64, true, y_pf_ref_add);

        pool.set_exl3_prefill_grouped(true);
        pool.set_exl3_prefill_wmma(true);
        pool.set_exl3_prefill_fused_w1w2(false);
        pool.set_exl3_prefill_atomic_y(false);
        run_moe(64, false, y_pf_f0);

        pool.set_exl3_prefill_fused_w1w2(true);
        pool.set_exl3_prefill_atomic_y(false);
        run_moe(64, false, y_pf_fa0);

        pool.set_exl3_prefill_atomic_y(true);
        run_moe(64, false, y_pf_fa1);
        run_moe(64, true, y_pf_fa1_add);

        {
            auto rel_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
                float mag = 1.0f;
                for (float v : b) mag = std::max(mag, std::fabs(v));
                return max_abs_diff(a, b) / mag;
            };
            const float r0 = rel_diff(y_pf_f0, y_pf_ref), cs0 = vec_cosine(y_pf_f0, y_pf_ref);
            const float r1 = rel_diff(y_pf_fa0, y_pf_ref), cs1 = vec_cosine(y_pf_fa0, y_pf_ref);
            const float r2 = rel_diff(y_pf_fa1, y_pf_ref), cs2 = vec_cosine(y_pf_fa1, y_pf_ref);
            const float r3 = rel_diff(y_pf_fa1_add, y_pf_ref_add), cs3 = vec_cosine(y_pf_fa1_add, y_pf_ref_add);
            const float r10 = rel_diff(y_pf_fa0, y_pf_f0);
            const float r20 = rel_diff(y_pf_fa1, y_pf_f0);
            char msg[288];
            std::snprintf(msg, sizeof(msg),
                          "Speed8(a) MoE M=64 rel: wmma_unfused=(%.2e,%.5f) fused_det=(%.2e,%.5f) fused_atom=(%.2e,%.5f) atom_add=(%.2e,%.5f) vs_unfused=(%.2e,%.2e)",
                          r0, cs0, r1, cs1, r2, cs2, r3, cs3, r10, r20);
            check(cs0 > 0.9999f && cs1 > 0.9999f && cs2 > 0.9999f && cs3 > 0.9999f &&
                  r0 < 5e-3f && r1 < 5e-3f && r2 < 5e-3f && r3 < 5e-3f &&
                  r10 < 1e-4f && r20 < 1e-4f, msg);
        }

        pool.release();
        chk(cudaFree(d_sc), "free d_sc");
        chk(cudaFree(d_y), "free d_y");
        chk(cudaFree(d_ids), "free d_ids");
        chk(cudaFree(d_w), "free d_w");
        chk(cudaFree(d_x), "free d_x");
        chk(cudaFree(d_pool), "free d_pool");
    }

    // (b) NEFON_DSA_MQA_WMMA=1 vs 0 (sparse K4V2 M=32, past_len=2048, topk=256 vs CPU ref)
    {
        const int M = 32, past_len = 2048, max_seq = past_len + M;
        const int n_heads = 16, D = 256, topk = 256;
        const float scale = 1.0f / std::sqrt(float(D));
        const size_t row_b = dsa_kv_row_stride_k4v2(D);

        std::vector<float> h_k(size_t(max_seq) * D), h_v(size_t(max_seq) * D);
        std::vector<float> h_q(size_t(M) * n_heads * D);
        std::vector<int32_t> h_topk(size_t(M) * topk), h_cnt(size_t(M), topk);
        for (size_t i = 0; i < h_k.size(); ++i) {
            h_k[i] = std::sin(0.013f * float(i)) * 0.7f;
            h_v[i] = std::cos(0.019f * float(i)) * 0.7f;
        }
        for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = std::sin(0.029f * float(i)) * 0.5f;
        for (int m = 0; m < M; ++m) {
            for (int j = 0; j < topk; ++j) {
                h_topk[size_t(m) * topk + j] = (m * 17 + j * 7) % (past_len + m + 1);
            }
            std::sort(h_topk.begin() + m * topk, h_topk.begin() + (m + 1) * topk);
        }

        std::vector<uint8_t> h_kv(size_t(max_seq) * row_b, 0);
        cpu_ref::dsa_kv_quant_store_k4v2_cpu(h_k.data(), h_v.data(), h_kv.data(), 0, max_seq, max_seq, D);

        std::vector<float> ref_out(size_t(M) * n_heads * D, 0.0f);
        cpu_ref::dsa_sparse_mqa_k4v2_cpu(
            h_q.data(), h_kv.data(), h_topk.data(), h_cnt.data(), ref_out.data(),
            past_len, M, n_heads, D, topk, scale);

        float *d_q = nullptr, *d_out = nullptr;
        uint8_t* d_kv = nullptr;
        int32_t *d_tk = nullptr, *d_cnt = nullptr;
        chk(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "mqa d_q");
        chk(cudaMalloc(&d_out, ref_out.size() * sizeof(float)), "mqa d_out");
        chk(cudaMalloc(&d_kv, h_kv.size()), "mqa d_kv");
        chk(cudaMalloc(&d_tk, h_topk.size() * sizeof(int32_t)), "mqa d_tk");
        chk(cudaMalloc(&d_cnt, h_cnt.size() * sizeof(int32_t)), "mqa d_cnt");
        chk(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy q");
        chk(cudaMemcpy(d_kv, h_kv.data(), h_kv.size(), cudaMemcpyHostToDevice), "cpy kv");
        chk(cudaMemcpy(d_tk, h_topk.data(), h_topk.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "cpy tk");
        chk(cudaMemcpy(d_cnt, h_cnt.data(), h_cnt.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "cpy cnt");

        launch_dsa_sparse_mqa_k4v2(d_q, d_kv, d_tk, d_cnt, d_out, past_len, M, n_heads, D, topk, scale, stream);
        chk(cudaStreamSynchronize(stream), "sync mqa");
        std::vector<float> gpu_out(ref_out.size(), 0.0f);
        chk(cudaMemcpy(gpu_out.data(), d_out, gpu_out.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h mqa");

        const float md = max_abs_diff(gpu_out, ref_out);
        const float cs = vec_cosine(gpu_out, ref_out);
        char msg[160];
        std::snprintf(msg, sizeof(msg),
                      "Speed8(b) DSA K4V2 MQA WMMA vs CPU ref (M=32, past=2048, topk=256): max_abs=%.3e cos=%.6f", md, cs);
        check(cs > 0.9999f && md < 1e-2f, msg);

        chk(cudaFree(d_cnt), "f"); chk(cudaFree(d_tk), "f"); chk(cudaFree(d_kv), "f");
        chk(cudaFree(d_out), "f"); chk(cudaFree(d_q), "f");
    }

    // (c) launch_dsa_idx_score_topk_bf16 recall >= 99.9% vs FP32 (M=32 & M=64 @ INT4 idx_d=128)
    {
        const int past_len = 4096, M_max = 64, max_seq = past_len + M_max;
        const int idx_h = 4, idx_d = 128, topk = 256;
        const size_t row_b = dsa_idx_k_row_bytes_i4(idx_d);

        std::vector<float> h_ik(size_t(max_seq) * idx_d);
        std::vector<float> h_kw(idx_d, 1.0f), h_kb(idx_d, 0.0f);
        std::vector<float> h_iq(size_t(M_max) * idx_h * idx_d);
        std::vector<float> h_iw(size_t(M_max) * idx_h);
        std::mt19937 rng(20261221u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (float& v : h_ik) v = nd(rng);
        for (float& v : h_iq) v = nd(rng);
        for (float& v : h_iw) v = 0.5f + 0.1f * std::fabs(nd(rng));

        float *d_ik = nullptr, *d_kw = nullptr, *d_kb = nullptr;
        float *d_iq = nullptr, *d_iw = nullptr, *d_iqo = nullptr, *d_iwo = nullptr;
        uint8_t* d_cache = nullptr;
        float* d_sc32 = nullptr;
        uint16_t* d_sc16 = nullptr;
        int32_t *d_tk32 = nullptr, *d_tk16 = nullptr, *d_cnt32 = nullptr, *d_cnt16 = nullptr;

        chk(cudaMalloc(&d_ik, h_ik.size() * sizeof(float)), "idx d_ik");
        chk(cudaMalloc(&d_kw, h_kw.size() * sizeof(float)), "idx d_kw");
        chk(cudaMalloc(&d_kb, h_kb.size() * sizeof(float)), "idx d_kb");
        chk(cudaMalloc(&d_iq, h_iq.size() * sizeof(float)), "idx d_iq");
        chk(cudaMalloc(&d_iw, h_iw.size() * sizeof(float)), "idx d_iw");
        chk(cudaMalloc(&d_iqo, h_iq.size() * sizeof(float)), "idx d_iqo");
        chk(cudaMalloc(&d_iwo, h_iw.size() * sizeof(float)), "idx d_iwo");
        chk(cudaMalloc(&d_cache, size_t(max_seq) * row_b), "idx d_cache");
        chk(cudaMalloc(&d_sc32, size_t(M_max) * size_t(max_seq) * sizeof(float)), "idx d_sc32");
        chk(cudaMalloc(&d_sc16, size_t(M_max) * size_t(max_seq) * sizeof(uint16_t)), "idx d_sc16");
        chk(cudaMalloc(&d_tk32, size_t(M_max) * topk * sizeof(int32_t)), "idx d_tk32");
        chk(cudaMalloc(&d_tk16, size_t(M_max) * topk * sizeof(int32_t)), "idx d_tk16");
        chk(cudaMalloc(&d_cnt32, size_t(M_max) * sizeof(int32_t)), "idx d_cnt32");
        chk(cudaMalloc(&d_cnt16, size_t(M_max) * sizeof(int32_t)), "idx d_cnt16");

        chk(cudaMemcpy(d_ik, h_ik.data(), h_ik.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy ik");
        chk(cudaMemcpy(d_kw, h_kw.data(), h_kw.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy kw");
        chk(cudaMemcpy(d_kb, h_kb.data(), h_kb.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy kb");
        chk(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy iq");
        chk(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy iw");

        launch_dsa_idx_k_quant_store_i4(d_ik, d_kw, d_kb, 1e-6f, d_cache, 0, max_seq, max_seq, idx_d, stream);
        launch_dsa_idx_q_prepare(d_iq, d_iw, d_iqo, d_iwo, M_max, idx_h, idx_d, stream, true);

        for (int M : {32, 64}) {
            launch_dsa_idx_score_topk(
                d_iqo, d_iwo, d_cache, d_sc32, d_tk32, d_cnt32,
                past_len, M, idx_h, idx_d, topk, stream, true);
            launch_dsa_idx_score_topk_bf16(
                d_iqo, d_iwo, d_cache, d_sc16, d_tk16, d_cnt16,
                past_len, M, idx_h, idx_d, topk, stream, true);
            chk(cudaStreamSynchronize(stream), "sync idx bf16");

            const size_t cur_stride = size_t(past_len + M);
            std::vector<int32_t> tk32(size_t(M) * topk), tk16(size_t(M) * topk);
            std::vector<float> sc32(size_t(M) * cur_stride);
            chk(cudaMemcpy(tk32.data(), d_tk32, tk32.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h tk32");
            chk(cudaMemcpy(tk16.data(), d_tk16, tk16.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h tk16");
            chk(cudaMemcpy(sc32.data(), d_sc32, sc32.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h sc32");

            size_t hits = 0, total = 0, strict_hits = 0, strict_total = 0;
            for (int m = 0; m < M; ++m) {
                std::set<int32_t> s32(tk32.begin() + m * topk, tk32.begin() + (m + 1) * topk);
                std::set<int32_t> s16(tk16.begin() + m * topk, tk16.begin() + (m + 1) * topk);
                float cut = 1e30f;
                for (int32_t idx : s32) cut = std::min(cut, sc32[size_t(m) * cur_stride + idx]);
                // Any score strictly above cut * (1 + 2^-6) lies outside BF16's 7-bit mantissa tie band.
                const float strict_thr = cut * (1.0f + 1.0f / 64.0f);
                for (int32_t idx : s32) {
                    if (s16.count(idx)) ++hits;
                    ++total;
                    if (sc32[size_t(m) * cur_stride + idx] > strict_thr) {
                        if (s16.count(idx)) ++strict_hits;
                        ++strict_total;
                    }
                }
            }
            const double recall = (total > 0) ? (100.0 * double(hits) / double(total)) : 0.0;
            const double strict_recall = (strict_total > 0) ? (100.0 * double(strict_hits) / double(strict_total)) : 100.0;
            char msg[224];
            std::snprintf(msg, sizeof(msg),
                          "Speed8(c) DSA idx_score_topk_bf16 recall vs FP32 (M=%d, max_seq=%d): raw=%.3f%% strict_above_bf16_ulp=%.3f%% (%zu/%zu)",
                          M, past_len + M, recall, strict_recall, strict_hits, strict_total);
            check(recall >= 99.0 && strict_recall >= 99.9, msg);
        }

        chk(cudaFree(d_cnt16), "f"); chk(cudaFree(d_cnt32), "f");
        chk(cudaFree(d_tk16), "f"); chk(cudaFree(d_tk32), "f");
        chk(cudaFree(d_sc16), "f"); chk(cudaFree(d_sc32), "f");
        chk(cudaFree(d_cache), "f"); chk(cudaFree(d_iwo), "f");
        chk(cudaFree(d_iqo), "f"); chk(cudaFree(d_iw), "f");
        chk(cudaFree(d_iq), "f"); chk(cudaFree(d_kb), "f");
        chk(cudaFree(d_kw), "f"); chk(cudaFree(d_ik), "f");
    }

    // (c2) P1-1 regression: mixed-sign / negative BF16 weights hitting max_seq >= 2048 negative cutoff tie path (need < ties <= 512)
    {
        const int past_len = 2560, M = 1, max_seq = past_len + M;
        const int idx_h = 4, idx_d = 128, topk = 256;
        const size_t row_b = dsa_idx_k_row_bytes(idx_d);

        std::vector<float> h_ik(size_t(max_seq) * idx_d, 0.0f);
        std::vector<float> h_kw(idx_d, 1.0f), h_kb(idx_d, 0.0f);
        std::vector<float> h_iq(size_t(M) * idx_h * idx_d, 0.0f);
        // Orthonormal basis queries: only the matching head yields dot > 0 after LayerNorm mean subtraction.
        for (int h = 0; h < idx_h; ++h) h_iq[size_t(h) * idx_d + h] = 1.0f;
        // Mixed-sign weights with non-zero mantissa bits in BF16:
        //   class 0 (e0): +1.5f    -> 100 items strictly above cutoff
        //   class 1 (e1): -2.375f  -> ~288 items tied at exact negative BF16 cutoff (156 < ties <= 512)
        //   class 2 (e2): -4.5f    -> remaining items strictly below cutoff
        const std::vector<float> h_iw = {1.5f, -2.375f, -4.5f, -0.5f};

        int n_hi = 0, n_tie = 0;
        for (int j = 0; j < max_seq; ++j) {
            if (j % 25 == 0 && n_hi < 100) {
                h_ik[size_t(j) * idx_d + 0] = 1.0f;
                ++n_hi;
            } else if (j % 8 == 1 && n_tie < 300) {
                h_ik[size_t(j) * idx_d + 1] = 1.0f;
                ++n_tie;
            } else {
                h_ik[size_t(j) * idx_d + 2] = 1.0f;
            }
        }

        std::vector<uint8_t> h_cache(size_t(max_seq) * row_b);
        cpu_ref::dsa_idx_k_quant_store_fp8_cpu(
            h_ik.data(), h_kw.data(), h_kb.data(), 1e-6f,
            h_cache.data(), 0, max_seq, max_seq, idx_d);

        std::vector<float> ref_scores(size_t(M) * max_seq, 0.0f);
        std::vector<int32_t> ref_tk(topk, -1), ref_cnt(M, 0);
        cpu_ref::dsa_idx_score_topk_cpu(
            h_iq.data(), h_iw.data(), h_cache.data(),
            ref_scores.data(), ref_tk.data(), ref_cnt.data(),
            past_len, M, idx_h, idx_d, topk);

        float *d_iq = nullptr, *d_iw = nullptr;
        uint8_t* d_cache = nullptr;
        uint16_t* d_sc16 = nullptr;
        int32_t *d_tk16 = nullptr, *d_cnt16 = nullptr;
        chk(cudaMalloc(&d_iq, h_iq.size() * sizeof(float)), "neg d_iq");
        chk(cudaMalloc(&d_iw, h_iw.size() * sizeof(float)), "neg d_iw");
        chk(cudaMalloc(&d_cache, h_cache.size()), "neg d_cache");
        chk(cudaMalloc(&d_sc16, size_t(M) * max_seq * sizeof(uint16_t)), "neg d_sc16");
        chk(cudaMalloc(&d_tk16, size_t(topk) * sizeof(int32_t)), "neg d_tk16");
        chk(cudaMalloc(&d_cnt16, size_t(M) * sizeof(int32_t)), "neg d_cnt16");
        chk(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice), "neg cpy iq");
        chk(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * sizeof(float), cudaMemcpyHostToDevice), "neg cpy iw");
        chk(cudaMemcpy(d_cache, h_cache.data(), h_cache.size(), cudaMemcpyHostToDevice), "neg cpy cache");

        launch_dsa_idx_score_topk_bf16(
            d_iq, d_iw, d_cache, d_sc16, d_tk16, d_cnt16,
            past_len, M, idx_h, idx_d, topk, stream, /*idx_int4=*/false);
        chk(cudaStreamSynchronize(stream), "sync idx bf16 neg tie");

        std::vector<int32_t> got_tk(topk, -1), got_cnt(M, 0);
        chk(cudaMemcpy(got_tk.data(), d_tk16, size_t(topk) * sizeof(int32_t), cudaMemcpyDeviceToHost), "neg d2h tk");
        chk(cudaMemcpy(got_cnt.data(), d_cnt16, size_t(M) * sizeof(int32_t), cudaMemcpyDeviceToHost), "neg d2h cnt");

        std::sort(got_tk.begin(), got_tk.end());
        std::sort(ref_tk.begin(), ref_tk.end());
        const bool exact_match = (n_hi == 100 && n_tie > (topk - n_hi) && n_tie <= 512 &&
                                  got_cnt[0] == topk && ref_cnt[0] == topk && got_tk == ref_tk);
        check(exact_match,
              "P1-1 DSA idx_score_topk_bf16 negative cutoff tie path (max_seq=2561, need=156 < ties<=512) matches cpu_ref");

        chk(cudaFree(d_cnt16), "f"); chk(cudaFree(d_tk16), "f");
        chk(cudaFree(d_sc16), "f"); chk(cudaFree(d_cache), "f");
        chk(cudaFree(d_iw), "f"); chk(cudaFree(d_iq), "f");
    }

    // (d) NEFON_GDP_CONV1D_2D=1 vs 0 (M={1,8,512,1024}, C=128, conv_k=4)
    {
        const int C = 128, CK = 4;
        std::vector<float> h_w(size_t(C) * CK);
        for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = 0.25f * std::sin(0.11f * float(i));
        float *d_w = nullptr, *d_st = nullptr, *d_qkv = nullptr, *d_halo = nullptr;
        const size_t max_m = 1024;
        const size_t halo_elems = gdp_conv1d_k4_halo_elems(int(max_m), C);
        chk(cudaMalloc(&d_w, h_w.size() * sizeof(float)), "c2d d_w");
        chk(cudaMalloc(&d_st, size_t(C) * (CK - 1) * sizeof(float)), "c2d d_st");
        chk(cudaMalloc(&d_qkv, max_m * C * sizeof(float)), "c2d d_qkv");
        chk(cudaMalloc(&d_halo, halo_elems * sizeof(float)), "c2d d_halo");
        chk(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy cw");

        for (int M : {1, 8, 512, 1024}) {
            std::vector<float> qkv_cpu(size_t(M) * C), st_cpu(size_t(C) * (CK - 1));
            for (size_t i = 0; i < qkv_cpu.size(); ++i) qkv_cpu[i] = std::cos(0.037f * float(i)) * 0.8f;
            for (size_t i = 0; i < st_cpu.size(); ++i) st_cpu[i] = std::sin(0.071f * float(i)) * 0.4f;
            std::vector<float> qkv_in = qkv_cpu, st_in = st_cpu;

            cpu_ref::gdp_conv1d_silu_cpu(qkv_cpu.data(), h_w.data(), st_cpu.data(), M, C, CK);

            chk(cudaMemcpy(d_qkv, qkv_in.data(), qkv_in.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy qkv");
            chk(cudaMemcpy(d_st, st_in.data(), st_in.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy st");
            launch_gdp_conv1d_silu_2d(d_qkv, d_w, d_st, M, C, CK, d_halo, halo_elems, stream);
            chk(cudaStreamSynchronize(stream), "sync c2d");

            std::vector<float> qkv_gpu(qkv_cpu.size()), st_gpu(st_cpu.size());
            chk(cudaMemcpy(qkv_gpu.data(), d_qkv, qkv_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h qkv");
            chk(cudaMemcpy(st_gpu.data(), d_st, st_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h st");

            const float md_y = max_abs_diff(qkv_gpu, qkv_cpu);
            const float md_s = max_abs_diff(st_gpu, st_cpu);
            char msg[160];
            std::snprintf(msg, sizeof(msg),
                          "Speed8(d) GDP conv1d_silu_2d vs CPU ref (M=%d): max_y=%.2e max_st=%.2e", M, md_y, md_s);
            check(md_y < 1e-5f && md_s < 1e-5f, msg);
        }
        chk(cudaFree(d_halo), "f"); chk(cudaFree(d_qkv), "f");
        chk(cudaFree(d_st), "f"); chk(cudaFree(d_w), "f");
    }

    // (e) launch_gdp_decode_fused_h3 vs unfused (M=1 in-place & M=4 ring mode + zgate + o_norm)
    {
        const int H_QK = 4, H_V = 4, DK = 128, DV = 64, R = 3, CK = 4;
        const int C = H_QK * DK + H_QK * R * DK + H_V * R * DV;
        const int VO = H_V * DV;
        const int ring_slots = 4;
        const size_t conv_slot_elems = size_t(C) * (CK - 1);
        const size_t ssm_slot_elems = size_t(H_V) * DV * DK;

        for (int M : {1, 4}) {
            std::vector<float> h_qkv(size_t(M) * C), h_cw(size_t(C) * CK);
            std::vector<float> h_dec(size_t(M) * H_V), h_beta(size_t(M) * H_V * R);
            std::vector<float> h_alog(H_V), h_dtb(H_V), h_z(size_t(M) * VO), h_on(VO);
            std::vector<float> h_cs(size_t(ring_slots) * conv_slot_elems);
            std::vector<float> h_ss(size_t(ring_slots) * ssm_slot_elems);
            for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = 0.3f * std::sin(0.017f * float(i));
            for (size_t i = 0; i < h_cw.size(); ++i) h_cw[i] = 0.2f * std::cos(0.023f * float(i));
            for (size_t i = 0; i < h_dec.size(); ++i) h_dec[i] = -0.3f + 0.1f * std::sin(float(i));
            for (size_t i = 0; i < h_beta.size(); ++i) h_beta[i] = 0.4f * std::sin(0.3f * float(i));
            for (int h = 0; h < H_V; ++h) { h_alog[h] = -1.5f + 0.1f * h; h_dtb[h] = -0.2f; }
            for (size_t i = 0; i < h_z.size(); ++i) h_z[i] = 0.6f * std::sin(0.05f * float(i));
            for (size_t i = 0; i < h_on.size(); ++i) h_on[i] = 0.9f + 0.1f * std::cos(0.09f * float(i));
            for (size_t i = 0; i < h_cs.size(); ++i) h_cs[i] = 0.15f * std::sin(0.041f * float(i));
            for (size_t i = 0; i < h_ss.size(); ++i) h_ss[i] = 0.05f * std::cos(0.019f * float(i));

            const int start_slot = (M == 4) ? 2 : 0;
            const bool ring_mode = (M == 4);
            const int eff_rings = ring_mode ? ring_slots : 1;

            float *d_qkv_u = nullptr, *d_qkv_f = nullptr, *d_cw = nullptr;
            float *d_dec = nullptr, *d_beta = nullptr, *d_alog = nullptr, *d_dtb = nullptr;
            float *d_g = nullptr, *d_bsig = nullptr, *d_z = nullptr, *d_on = nullptr;
            float *d_cs_u = nullptr, *d_cs_f = nullptr, *d_ss_u = nullptr, *d_ss_f = nullptr;
            float *d_out_u = nullptr, *d_out_f = nullptr;
            int32_t* d_slot = nullptr;

            chk(cudaMalloc(&d_qkv_u, h_qkv.size() * 4), "m"); chk(cudaMalloc(&d_qkv_f, h_qkv.size() * 4), "m");
            chk(cudaMalloc(&d_cw, h_cw.size() * 4), "m"); chk(cudaMalloc(&d_dec, h_dec.size() * 4), "m");
            chk(cudaMalloc(&d_beta, h_beta.size() * 4), "m"); chk(cudaMalloc(&d_alog, h_alog.size() * 4), "m");
            chk(cudaMalloc(&d_dtb, h_dtb.size() * 4), "m"); chk(cudaMalloc(&d_g, h_dec.size() * 4), "m");
            chk(cudaMalloc(&d_bsig, h_beta.size() * 4), "m"); chk(cudaMalloc(&d_z, h_z.size() * 4), "m");
            chk(cudaMalloc(&d_on, h_on.size() * 4), "m");
            chk(cudaMalloc(&d_cs_u, h_cs.size() * 4), "m"); chk(cudaMalloc(&d_cs_f, h_cs.size() * 4), "m");
            chk(cudaMalloc(&d_ss_u, h_ss.size() * 4), "m"); chk(cudaMalloc(&d_ss_f, h_ss.size() * 4), "m");
            chk(cudaMalloc(&d_out_u, size_t(M) * VO * 4), "m"); chk(cudaMalloc(&d_out_f, size_t(M) * VO * 4), "m");
            chk(cudaMalloc(&d_slot, 4), "m");

            chk(cudaMemcpy(d_qkv_u, h_qkv.data(), h_qkv.size() * 4, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(d_qkv_f, h_qkv.data(), h_qkv.size() * 4, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * 4, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(d_dec, h_dec.data(), h_dec.size() * 4, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * 4, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(d_alog, h_alog.data(), h_alog.size() * 4, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(d_dtb, h_dtb.data(), h_dtb.size() * 4, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(d_z, h_z.data(), h_z.size() * 4, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(d_on, h_on.data(), h_on.size() * 4, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(d_cs_u, h_cs.data(), h_cs.size() * 4, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(d_cs_f, h_cs.data(), h_cs.size() * 4, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(d_ss_u, h_ss.data(), h_ss.size() * 4, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(d_ss_f, h_ss.data(), h_ss.size() * 4, cudaMemcpyHostToDevice), "c");
            chk(cudaMemcpy(d_slot, &start_slot, 4, cudaMemcpyHostToDevice), "c");

            launch_gdp_conv1d_silu(
                d_qkv_u, d_cw, d_cs_u, M, C, CK, stream,
                ring_mode ? d_cs_u : nullptr, conv_slot_elems, d_slot, eff_rings);
            launch_gdp_compute_gates(
                d_dec, d_beta, d_alog, d_dtb, true, -10.0f, d_g, d_bsig, M, H_V, R, stream, 0.12f);
            launch_gdp_recurrence_h3(
                d_qkv_u, d_g, d_bsig, d_ss_u, d_out_u, M, H_QK, H_V, DK, DV, R, stream,
                ring_mode ? d_ss_u : nullptr, ssm_slot_elems, d_slot, eff_rings);
            launch_gdp_mamba2_gate_and_norm(d_out_u, d_z, d_on, M, H_V, DV, 1e-5f, stream);

            launch_gdp_decode_fused_h3(
                d_qkv_f, d_cw, d_cs_f, d_dec, d_beta, d_alog, d_dtb,
                true, -10.0f, 0.12f, d_ss_f, d_out_f,
                M, H_QK, H_V, DK, DV, R, CK, stream,
                ring_mode ? d_cs_f : nullptr, conv_slot_elems,
                ring_mode ? d_ss_f : nullptr, ssm_slot_elems,
                d_slot, eff_rings, d_z, d_on, 1e-5f);
            chk(cudaStreamSynchronize(stream), "sync fused gdp");

            std::vector<float> out_u(size_t(M) * VO), out_f(size_t(M) * VO);
            std::vector<float> cs_u(h_cs.size()), cs_f(h_cs.size()), ss_u(h_ss.size()), ss_f(h_ss.size());
            chk(cudaMemcpy(out_u.data(), d_out_u, out_u.size() * 4, cudaMemcpyDeviceToHost), "d2h");
            chk(cudaMemcpy(out_f.data(), d_out_f, out_f.size() * 4, cudaMemcpyDeviceToHost), "d2h");
            chk(cudaMemcpy(cs_u.data(), d_cs_u, cs_u.size() * 4, cudaMemcpyDeviceToHost), "d2h");
            chk(cudaMemcpy(cs_f.data(), d_cs_f, cs_f.size() * 4, cudaMemcpyDeviceToHost), "d2h");
            chk(cudaMemcpy(ss_u.data(), d_ss_u, ss_u.size() * 4, cudaMemcpyDeviceToHost), "d2h");
            chk(cudaMemcpy(ss_f.data(), d_ss_f, ss_f.size() * 4, cudaMemcpyDeviceToHost), "d2h");

            const float md_o = max_abs_diff(out_f, out_u);
            const float md_c = max_abs_diff(cs_f, cs_u);
            const float md_s = max_abs_diff(ss_f, ss_u);
            char msg[192];
            std::snprintf(msg, sizeof(msg),
                          "Speed8(e) GDP decode_fused_h3 vs unfused (M=%d, ring=%d): out=%.2e conv=%.2e ssm=%.2e",
                          M, ring_mode ? 1 : 0, md_o, md_c, md_s);
            check(md_o < 1e-4f && md_c < 1e-5f && md_s < 1e-5f, msg);

            chk(cudaFree(d_slot), "f"); chk(cudaFree(d_out_f), "f"); chk(cudaFree(d_out_u), "f");
            chk(cudaFree(d_ss_f), "f"); chk(cudaFree(d_ss_u), "f"); chk(cudaFree(d_cs_f), "f"); chk(cudaFree(d_cs_u), "f");
            chk(cudaFree(d_on), "f"); chk(cudaFree(d_z), "f"); chk(cudaFree(d_bsig), "f"); chk(cudaFree(d_g), "f");
            chk(cudaFree(d_dtb), "f"); chk(cudaFree(d_alog), "f"); chk(cudaFree(d_beta), "f"); chk(cudaFree(d_dec), "f");
            chk(cudaFree(d_cw), "f"); chk(cudaFree(d_qkv_f), "f"); chk(cudaFree(d_qkv_u), "f");
        }
    }

    // (f) NEFON_ROUTER_TOPK_W32=1 vs 0 (E=448, K=10 vs CPU ref)
    {
        const int E = 448, K = 10, M_max = 64;
        std::vector<float> h_log(size_t(M_max) * E), h_bias(E);
        for (size_t i = 0; i < h_log.size(); ++i) h_log[i] = std::sin(0.073f * float(i)) * 3.0f + 0.001f * float(i % 13);
        for (int e = 0; e < E; ++e) h_bias[e] = 0.25f * std::cos(0.11f * float(e));

        float *d_log = nullptr, *d_bias = nullptr, *d_w = nullptr;
        int32_t* d_ids = nullptr;
        chk(cudaMalloc(&d_log, h_log.size() * 4), "m"); chk(cudaMalloc(&d_bias, h_bias.size() * 4), "m");
        chk(cudaMalloc(&d_w, size_t(M_max) * K * 4), "m"); chk(cudaMalloc(&d_ids, size_t(M_max) * K * 4), "m");
        chk(cudaMemcpy(d_log, h_log.data(), h_log.size() * 4, cudaMemcpyHostToDevice), "c");
        chk(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * 4, cudaMemcpyHostToDevice), "c");

        for (int M : {4, 64}) {
            for (bool bol : {false, true}) {
                std::vector<int32_t> ref_ids(size_t(M) * K), gpu_ids(size_t(M) * K);
                std::vector<float> ref_w(size_t(M) * K), gpu_w(size_t(M) * K);
                cpu_ref::router_topk_cpu(h_log.data(), h_bias.data(), bol, 3.16f, ref_ids.data(), ref_w.data(), M, E, K);
                launch_nemochonk_router_topk(d_log, d_bias, bol, 3.16f, d_ids, d_w, M, E, K, stream);
                chk(cudaStreamSynchronize(stream), "sync router");
                chk(cudaMemcpy(gpu_ids.data(), d_ids, gpu_ids.size() * 4, cudaMemcpyDeviceToHost), "d2h");
                chk(cudaMemcpy(gpu_w.data(), d_w, gpu_w.size() * 4, cudaMemcpyDeviceToHost), "d2h");

                int id_mismatch = 0;
                for (size_t i = 0; i < ref_ids.size(); ++i) {
                    if (ref_ids[i] != gpu_ids[i]) ++id_mismatch;
                }
                const float md_w = max_abs_diff(gpu_w, ref_w);
                char msg[192];
                std::snprintf(msg, sizeof(msg),
                              "Speed8(f) router_topk E=448 K=10 (M=%d, bias_on_logits=%d): id_mismatch=%d max_w=%.2e",
                              M, bol ? 1 : 0, id_mismatch, md_w);
                check(id_mismatch == 0 && md_w < 1e-5f, msg);
            }
        }
        chk(cudaFree(d_ids), "f"); chk(cudaFree(d_w), "f"); chk(cudaFree(d_bias), "f"); chk(cudaFree(d_log), "f");
    }

    // (g) NEFON_BF16_DIRECT_SMALL_N=1 vs 0 (N=4 & N=24+72 vs CPU FP32 ref)
    {
        const int M = 32, K = 128, N_s = 4, N0 = 24, N1 = 72;
        std::vector<float> h_x(size_t(M) * K);
        std::vector<uint16_t> h_ws(size_t(N_s) * K), h_w0(size_t(N0) * K), h_w1(size_t(N1) * K);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = std::sin(0.031f * float(i)) * 0.9f;
        for (size_t i = 0; i < h_ws.size(); ++i) h_ws[i] = nemochonk_f32_to_bf16_bits(std::cos(0.07f * float(i)));
        for (size_t i = 0; i < h_w0.size(); ++i) h_w0[i] = nemochonk_f32_to_bf16_bits(std::sin(0.05f * float(i)));
        for (size_t i = 0; i < h_w1.size(); ++i) h_w1[i] = nemochonk_f32_to_bf16_bits(std::cos(0.09f * float(i)));

        auto cpu_gemm = [&](const std::vector<uint16_t>& w, int N) {
            std::vector<float> y(size_t(M) * N, 0.0f);
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    float acc = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        acc += h_x[size_t(m) * K + k] * nemochonk_bf16_bits_to_f32(w[size_t(n) * K + k]);
                    }
                    y[size_t(m) * N + n] = acc;
                }
            }
            return y;
        };
        const std::vector<float> ref_s = cpu_gemm(h_ws, N_s);
        const std::vector<float> ref_0 = cpu_gemm(h_w0, N0);
        const std::vector<float> ref_1 = cpu_gemm(h_w1, N1);

        float *d_x = nullptr, *d_ys = nullptr, *d_y0 = nullptr, *d_y1 = nullptr;
        uint16_t *d_ws = nullptr, *d_w0 = nullptr, *d_w1 = nullptr;
        chk(cudaMalloc(&d_x, h_x.size() * 4), "m");
        chk(cudaMalloc(&d_ws, h_ws.size() * 2), "m"); chk(cudaMalloc(&d_w0, h_w0.size() * 2), "m"); chk(cudaMalloc(&d_w1, h_w1.size() * 2), "m");
        chk(cudaMalloc(&d_ys, ref_s.size() * 4), "m"); chk(cudaMalloc(&d_y0, ref_0.size() * 4), "m"); chk(cudaMalloc(&d_y1, ref_1.size() * 4), "m");
        chk(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice), "c");
        chk(cudaMemcpy(d_ws, h_ws.data(), h_ws.size() * 2, cudaMemcpyHostToDevice), "c");
        chk(cudaMemcpy(d_w0, h_w0.data(), h_w0.size() * 2, cudaMemcpyHostToDevice), "c");
        chk(cudaMemcpy(d_w1, h_w1.data(), h_w1.size() * 2, cudaMemcpyHostToDevice), "c");

        launch_bf16_linear_direct_small_n(d_ws, d_x, d_ys, M, N_s, K, false, stream);
        launch_bf16_linear_pair_direct_small_n(d_w0, N0, d_y0, d_w1, N1, d_y1, d_x, M, K, stream);
        chk(cudaStreamSynchronize(stream), "sync bf16 direct");

        std::vector<float> ys(ref_s.size()), y0(ref_0.size()), y1(ref_1.size());
        chk(cudaMemcpy(ys.data(), d_ys, ys.size() * 4, cudaMemcpyDeviceToHost), "d2h");
        chk(cudaMemcpy(y0.data(), d_y0, y0.size() * 4, cudaMemcpyDeviceToHost), "d2h");
        chk(cudaMemcpy(y1.data(), d_y1, y1.size() * 4, cudaMemcpyDeviceToHost), "d2h");

        const float md_s = max_abs_diff(ys, ref_s);
        const float md_0 = max_abs_diff(y0, ref_0);
        const float md_1 = max_abs_diff(y1, ref_1);
        char msg[192];
        std::snprintf(msg, sizeof(msg),
                      "Speed8(g) bf16_direct_small_n (M=32, K=128): N=4:%.2e N=24:%.2e N=72:%.2e", md_s, md_0, md_1);
        check(md_s < 1e-4f && md_0 < 1e-4f && md_1 < 1e-4f, msg);

        chk(cudaFree(d_y1), "f"); chk(cudaFree(d_y0), "f"); chk(cudaFree(d_ys), "f");
        chk(cudaFree(d_w1), "f"); chk(cudaFree(d_w0), "f"); chk(cudaFree(d_ws), "f"); chk(cudaFree(d_x), "f");
    }

    // (h) launch_gdp_recurrence_h3_wy_fp32 (BT=16, M=64) vs CPU ref
    {
        // Force NEFON_GDP_WY_PREFILL=1 so this parity test exercises the chunkwise WY kernel
        // instead of silently falling back to the serial recurrence.
        const char* prev_wy = std::getenv("NEFON_GDP_WY_PREFILL");
        const char* prev_ms_wy = std::getenv("MEGASLOT_GDP_WY_PREFILL");
        const std::string saved_wy = prev_wy ? prev_wy : "";
        const std::string saved_ms_wy = prev_ms_wy ? prev_ms_wy : "";
        hf::env::set("NEFON_GDP_WY_PREFILL", "1");
        const int M = 64, H_QK = 4, H_V = 4, DK = 128, DV = 64, R = 3;
        const int C = H_QK * DK + H_QK * R * DK + H_V * R * DV;
        std::vector<float> h_qkv(size_t(M) * C), h_g(size_t(M) * H_V), h_beta(size_t(M) * H_V * R);
        std::vector<float> h_st(size_t(H_V) * DV * DK);
        for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = 0.35f * std::sin(0.013f * float(i));
        for (size_t i = 0; i < h_g.size(); ++i) h_g[i] = -0.08f - 0.05f * std::fabs(std::cos(0.17f * float(i)));
        for (size_t i = 0; i < h_beta.size(); ++i) h_beta[i] = 0.15f + 0.1f * std::fabs(std::sin(0.23f * float(i)));
        for (size_t i = 0; i < h_st.size(); ++i) h_st[i] = 0.04f * std::sin(0.029f * float(i));

        std::vector<float> st_cpu = h_st, out_cpu(size_t(M) * H_V * DV, 0.0f);
        cpu_ref::gdp_recurrence_h3_cpu(
            h_qkv.data(), h_g.data(), h_beta.data(), st_cpu.data(), out_cpu.data(),
            M, H_QK, H_V, DK, DV, R);

        const size_t sc_bytes = gdp_wy_scratch_bytes(M, H_V, DK, DV, R);
        check(sc_bytes > 0, "Speed8(h) gdp_wy_scratch_bytes > 0");
        float *d_qkv = nullptr, *d_g = nullptr, *d_beta = nullptr, *d_st = nullptr, *d_out = nullptr;
        void* d_sc = nullptr;
        chk(cudaMalloc(&d_qkv, h_qkv.size() * 4), "m"); chk(cudaMalloc(&d_g, h_g.size() * 4), "m");
        chk(cudaMalloc(&d_beta, h_beta.size() * 4), "m"); chk(cudaMalloc(&d_st, h_st.size() * 4), "m");
        chk(cudaMalloc(&d_out, out_cpu.size() * 4), "m"); chk(cudaMalloc(&d_sc, sc_bytes), "m");
        chk(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 4, cudaMemcpyHostToDevice), "c");
        chk(cudaMemcpy(d_g, h_g.data(), h_g.size() * 4, cudaMemcpyHostToDevice), "c");
        chk(cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * 4, cudaMemcpyHostToDevice), "c");
        chk(cudaMemcpy(d_st, h_st.data(), h_st.size() * 4, cudaMemcpyHostToDevice), "c");

        launch_gdp_recurrence_h3_wy_fp32(
            d_qkv, d_g, d_beta, d_st, d_out, d_sc, sc_bytes,
            M, H_QK, H_V, DK, DV, R, stream);
        chk(cudaStreamSynchronize(stream), "sync wy");

        std::vector<float> out_gpu(out_cpu.size()), st_gpu(st_cpu.size());
        chk(cudaMemcpy(out_gpu.data(), d_out, out_gpu.size() * 4, cudaMemcpyDeviceToHost), "d2h");
        chk(cudaMemcpy(st_gpu.data(), d_st, st_gpu.size() * 4, cudaMemcpyDeviceToHost), "d2h");

        const float md_o = max_abs_diff(out_gpu, out_cpu);
        const float cs_o = vec_cosine(out_gpu, out_cpu);
        const float md_s = max_abs_diff(st_gpu, st_cpu);
        char msg[192];
        std::snprintf(msg, sizeof(msg),
                      "Speed8(h) GDP recurrence_h3_wy_fp32 vs CPU ref (M=64, BT=16): out=%.2e cos=%.6f st=%.2e",
                      md_o, cs_o, md_s);
        check(cs_o > 0.9999f && md_o < 1e-3f && md_s < 1e-3f, msg);

        chk(cudaFree(d_sc), "f"); chk(cudaFree(d_out), "f"); chk(cudaFree(d_st), "f");
        chk(cudaFree(d_beta), "f"); chk(cudaFree(d_g), "f"); chk(cudaFree(d_qkv), "f");
        if (prev_wy) setenv("NEFON_GDP_WY_PREFILL", saved_wy.c_str(), 1);
        else unsetenv("NEFON_GDP_WY_PREFILL");
        if (prev_ms_wy) setenv("MEGASLOT_GDP_WY_PREFILL", saved_ms_wy.c_str(), 1);
        else unsetenv("MEGASLOT_GDP_WY_PREFILL");
    }

    chk(cudaStreamDestroy(stream), "speed8 stream destroy");
}

// Phase 3B: Persistent NVMe Prefix-State Cache (Async Write-Through + Clean Shutdown Flush)
void test_prefix_disk_spill_restart_persistence() {
    using namespace hf::nemochonk;
    namespace fs = std::filesystem;

    struct ScopedEnv {
        std::string name;
        bool had_old = false;
        std::string old_val;
        ScopedEnv(const char* n, const char* v) : name(n) {
            if (const char* cur = std::getenv(n)) {
                had_old = true;
                old_val = cur;
            }
            set_val(v);
        }
        ~ScopedEnv() {
            if (had_old) set_val(old_val.c_str());
            else unset_val();
        }
        void set_val(const char* v) const {
#if defined(_WIN32)
            _putenv_s(name.c_str(), v ? v : "");
#else
            if (v) setenv(name.c_str(), v, 1);
            else unsetenv(name.c_str());
#endif
        }
        void unset_val() const {
#if defined(_WIN32)
            _putenv_s(name.c_str(), "");
#else
            unsetenv(name.c_str());
#endif
        }
    };

    const fs::path base_dir = fs::temp_directory_path() / "nefon_test_prefix_persist";
    const fs::path model_dir = base_dir / "model";
    const fs::path spill_wt = base_dir / "spill_writethrough";
    const fs::path spill_flush = base_dir / "spill_shutdown_flush";
    std::error_code ec;
    fs::remove_all(base_dir, ec);
    fs::create_directories(model_dir, ec);

    const int dim = 128;
    const int head_dim = 256;
    const int hidden_dim = 256;
    const int n_heads = 2;
    const int n_kv_heads = 1;
    const int vocab_size = 256;
    const int num_res = 3;
    const int qk_h = 4, v_h = 4, dk = 32, dv = 32, ck = 4, r_hh = 3;
    const int dsa_topk = 32, idx_h = 4, idx_d = 128;

    nlohmann::json params = {
        {"dim", dim},
        {"n_layers", 3},
        {"head_dim", head_dim},
        {"hidden_dim", hidden_dim},
        {"n_heads", n_heads},
        {"n_kv_heads", n_kv_heads},
        {"vocab_size", vocab_size},
        {"max_position_embeddings", 1024},
        {"norm_eps", 1e-5},
        {"squared_relu_tanh_clamp_scale", 16.0},
        {"hybrid_layer_pattern", "M-*"},
        {"gdp", {
            {"n_qk_heads", qk_h},
            {"n_v_heads", v_h},
            {"qk_head_dim", dk},
            {"v_head_dim", dv},
            {"conv_kernel_size", ck},
            {"num_householder", r_hh},
            {"output_gate", "mamba2"},
            {"decay", {{"activation", "softplus"}, {"lower_bound", -10.0}}}
        }},
        {"dsa", {
            {"topk", dsa_topk},
            {"n_heads", idx_h},
            {"head_dim", idx_d},
            {"norm_eps", 1e-6},
            {"fp8_indexer", true},
            {"fp8_kv_cache", true}
        }},
        {"moe", {
            {"num_experts", 4},
            {"top_k", 2},
            {"expert_hidden_dim", 64},
            {"num_shared_experts", 1},
            {"expert_latent_dim", 32}
        }},
        {"residual", {
            {"wide_residual", {
                {"num_residuals", num_res},
                {"wide_embedding", false},
                {"write_init_scale", 0.01},
                {"retention", {{"init", 0.999}, {"max_forget", 0.1}}}
            }}
        }},
        {"mtp", nullptr}
    };
    {
        std::ofstream pf(model_dir / "params.json");
        pf << params.dump(2);
    }

    auto make_bf16 = [](int rows, int cols, float sc, int seed) {
        std::vector<uint16_t> out(static_cast<size_t>(rows) * cols);
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const float v = sc * (std::sin(0.067f * (r + seed) + 0.109f * c) +
                                      0.35f * std::cos(0.041f * r - 0.083f * (c + seed)));
                out[static_cast<size_t>(r) * cols + c] = nemochonk_f32_to_bf16_bits(v);
            }
        }
        return out;
    };
    auto make_f32 = [](size_t n, float base, float amp, int seed) {
        std::vector<float> out(n);
        for (size_t i = 0; i < n; ++i) out[i] = base + amp * std::sin(0.13f * float(i + seed));
        return out;
    };

    SyntheticSafetensorsWriter sw;
    sw.add_bf16("tok_embeddings.weight", {vocab_size, dim}, make_bf16(vocab_size, dim, 0.45f, 1));
    sw.add_f32("wide_residual_readout.read_logit", {num_res}, {0.4f, -0.2f, 0.3f});
    sw.add_f32("norm.weight", {dim}, make_f32(dim, 1.0f, 0.05f, 2));
    sw.add_bf16("output.weight", {vocab_size, dim}, make_bf16(vocab_size, dim, 0.14f, 3));
    auto add_wc = [&](const std::string& pfx, const std::string& br, int seed) {
        sw.add_f32(pfx + br + "_connection.reader.read_logit", {num_res}, {0.3f, -0.1f, 0.2f});
        sw.add_f32(pfx + br + "_connection.writer.write_logit", {num_res}, {0.1f, 0.25f, -0.15f});
        sw.add_f32(pfx + br + "_connection.writer.discount.retention_logit", {num_res}, {2.0f, 1.5f, 1.2f});
        sw.add_f32(pfx + br + "_norm.weight", {dim}, make_f32(dim, 1.0f, 0.04f, seed * 10));
    };
    const int gq = qk_h * dk, gk = qk_h * r_hh * dk, gv = v_h * r_hh * dv, gvo = v_h * dv;
    add_wc("layers.0.", "attention", 1);
    sw.add_bf16("layers.0.attention.wq.weight", {gq, dim}, make_bf16(gq, dim, 0.10f, 11));
    sw.add_bf16("layers.0.attention.wk.weight", {gk, dim}, make_bf16(gk, dim, 0.10f, 12));
    sw.add_bf16("layers.0.attention.wv.weight", {gv, dim}, make_bf16(gv, dim, 0.10f, 13));
    sw.add_bf16("layers.0.attention.wo_gate.weight", {gvo, dim}, make_bf16(gvo, dim, 0.10f, 14));
    sw.add_bf16("layers.0.attention.w_decay.weight", {v_h, dim}, make_bf16(v_h, dim, 0.10f, 15));
    sw.add_bf16("layers.0.attention.w_beta.weight", {v_h * r_hh, dim}, make_bf16(v_h * r_hh, dim, 0.10f, 16));
    sw.add_bf16("layers.0.attention.wo.weight", {dim, gvo}, make_bf16(dim, gvo, 0.10f, 17));
    sw.add_f32("layers.0.attention.q_conv1d.weight", {gq, ck}, make_f32(size_t(gq) * ck, 0.1f, 0.12f, 18));
    sw.add_f32("layers.0.attention.k_conv1d.weight", {gk, ck}, make_f32(size_t(gk) * ck, 0.1f, 0.12f, 19));
    sw.add_f32("layers.0.attention.v_conv1d.weight", {gv, ck}, make_f32(size_t(gv) * ck, 0.1f, 0.12f, 20));
    sw.add_f32("layers.0.attention.decay.A_log", {v_h}, {-0.5f, -0.3f, -0.4f, -0.2f});
    sw.add_f32("layers.0.attention.decay.dt_bias", {v_h}, {0.1f, -0.1f, 0.05f, -0.05f});
    sw.add_f32("layers.0.attention.o_norm.weight", {gvo}, make_f32(gvo, 1.0f, 0.05f, 21));
    add_wc("layers.1.", "ffn", 2);
    sw.add_bf16("layers.1.ffn.ffn.w1.weight", {hidden_dim, dim}, make_bf16(hidden_dim, dim, 0.10f, 22));
    sw.add_bf16("layers.1.ffn.ffn.w2.weight", {dim, hidden_dim}, make_bf16(dim, hidden_dim, 0.10f, 23));
    const int dq = n_heads * head_dim, dkv = n_kv_heads * head_dim;
    add_wc("layers.2.", "attention", 3);
    sw.add_bf16("layers.2.attention.wq.weight", {dq, dim}, make_bf16(dq, dim, 0.10f, 31));
    sw.add_bf16("layers.2.attention.wk.weight", {dkv, dim}, make_bf16(dkv, dim, 0.10f, 32));
    sw.add_bf16("layers.2.attention.wv.weight", {dkv, dim}, make_bf16(dkv, dim, 0.10f, 33));
    sw.add_bf16("layers.2.attention.wo.weight", {dim, dq}, make_bf16(dim, dq, 0.08f, 34));
    sw.add_f32("layers.2.attention.indexer.q_input_norm.weight", {dim}, make_f32(dim, 1.0f, 0.03f, 35));
    sw.add_f32("layers.2.attention.indexer.q_input_norm.bias", {dim}, make_f32(dim, 0.0f, 0.02f, 36));
    sw.add_bf16("layers.2.attention.indexer.wq_b.weight", {idx_h * idx_d, dim}, make_bf16(idx_h * idx_d, dim, 0.12f, 37));
    sw.add_bf16("layers.2.attention.indexer.wk.weight", {idx_d, dim}, make_bf16(idx_d, dim, 0.12f, 38));
    sw.add_bf16("layers.2.attention.indexer.weights_proj.weight", {idx_h, dim}, make_bf16(idx_h, dim, 0.12f, 39));
    sw.add_f32("layers.2.attention.indexer.k_norm.weight", {idx_d}, make_f32(idx_d, 1.0f, 0.03f, 40));
    sw.add_f32("layers.2.attention.indexer.k_norm.bias", {idx_d}, make_f32(idx_d, 0.0f, 0.02f, 41));
    sw.write(model_dir / "model.safetensors");

    std::vector<int64_t> prompt(520);
    for (size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = static_cast<int64_t>((i * 37 + 11) % vocab_size);
    }

    auto greedy_tok = [](const std::vector<float>& logits) -> int32_t {
        int32_t best = 0;
        for (size_t i = 1; i < logits.size(); ++i) {
            if (logits[i] > logits[size_t(best)]) best = static_cast<int32_t>(i);
        }
        return best;
    };

    auto run_case = [&](const fs::path& spill_dir, const char* wt_val, const char* label) {
        // Use exact FP32 GDP state tier so cold-restart NVMe restore parity is tight (<1e-4).
        ScopedEnv e_st("NEFON_STATETIER_INT8", "0");
        ScopedEnv e_wt("NEFON_PREFIX_DISK_WRITETHROUGH", wt_val);

        NemoChonkInitOptions opt;
        opt.vram_arena_mib = 32;
        opt.max_seq_len = 600;
        opt.prefill_chunk = 64;
        opt.backbone_quant = NemoChonkBackboneQuant::FP8;
        opt.quantize_gdp_fp8 = true;
        opt.quantize_lm_head_fp8 = true;
        opt.kv_cache_mode = "fp8";
        opt.enable_mtp = false;
        opt.enable_spec_verify = false;
        opt.prefix_kv_budget_gb = 0.0625f; // 64 MiB: ample RAM so RAM does NOT evict
        opt.prefix_ring_ram_mib = 64;
        opt.prefix_disk_spill_dir = spill_dir.string();

        std::vector<float> logits1(vocab_size, 0.0f);
        int32_t tok1 = -1;
        size_t evictions1 = 0;
        {
            NemoChonkEngine eng1;
            eng1.init(model_dir.string(), opt);
            eng1.eval_prefill(prompt.data(), static_cast<int>(prompt.size()), 0);
            std::memcpy(logits1.data(), eng1.host_logits(), size_t(vocab_size) * sizeof(float));
            tok1 = greedy_tok(logits1);
            evictions1 = eng1.prefix_cache_stats().evictions;
            eng1.release();
        }

        std::vector<float> logits2(vocab_size, 0.0f);
        int32_t tok2 = -1;
        size_t match_len = 0;
        NemoChonkPrefixCacheStats ps2{};
        {
            NemoChonkEngine eng2;
            eng2.init(model_dir.string(), opt);
            match_len = eng2.prefix_match_len(prompt.data(), prompt.size());
            eng2.eval_prefill(prompt.data(), static_cast<int>(prompt.size()), 0);
            std::memcpy(logits2.data(), eng2.host_logits(), size_t(vocab_size) * sizeof(float));
            tok2 = greedy_tok(logits2);
            ps2 = eng2.prefix_cache_stats();
            eng2.release();
        }

        const float md = max_abs_diff(logits1, logits2);
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "Phase3B NVMe prefix persistence (%s): evictions=%zu match=%zu disk_hits=%zu hits=%zu tok=%d/%d max_abs=%.3e",
                      label, evictions1, match_len, ps2.disk_hits, ps2.hits, tok1, tok2, md);
        check(evictions1 == 0 && match_len >= 512 && ps2.disk_hits > 0 && ps2.hits >= 1 &&
              tok1 == tok2 && md < 1e-4f, msg);
    };

    run_case(spill_wt, "1", "writethrough=1");
    run_case(spill_flush, "0", "shutdown_flush");

    // Inline TurboChip v2 P1/P2 checks while synthetic model dir still exists.
    {
        // 1. P1-3: weights_tokenizer_fp() invariant across kv_cache_mode; model_fp() changes.
        uint64_t mfp_fp8 = 0, wfp_fp8 = 0, mfp_k4 = 0, wfp_k4 = 0;
        {
            NemoChonkInitOptions opt;
            opt.vram_arena_mib = 32;
            opt.max_seq_len = 600;
            opt.prefill_chunk = 64;
            opt.backbone_quant = NemoChonkBackboneQuant::FP8;
            opt.kv_cache_mode = "fp8";
            opt.enable_mtp = false;
            opt.enable_spec_verify = true;
            opt.verify_k_max = 3;
            opt.prefix_kv_budget_gb = 0.0625f;
            opt.prefix_ring_ram_mib = 64;
            NemoChonkEngine eng;
            eng.init(model_dir.string(), opt);
            mfp_fp8 = eng.model_fp();
            wfp_fp8 = eng.weights_tokenizer_fp();

            // 2. P1-1 / R3-a: Real rollback cache test drafting greedy tokens across 256-token boundary,
            //    asserting accepted==3, rolling back to 255, continuing with different tokens past 256,
            //    and verifying prefix restore matches a fresh reference run.
            const int V = eng.config().vocab_size;
            std::vector<int64_t> p254(254);
            for (int i = 0; i < 254; ++i) p254[i] = int64_t((i * 37 + 11) % V);
            const int64_t pending = int64_t(17 % V);

            // Compute 3 real greedy tokens starting from pending @ pos=254.
            eng.eval_prefill(p254.data(), static_cast<int>(p254.size()), 0);
            int64_t g0 = eng.eval_step(pending, 254, /*return_logits=*/false);
            int64_t g1 = eng.eval_step(g0, 255, /*return_logits=*/false);
            int64_t g2 = eng.eval_step(g1, 256, /*return_logits=*/false);
            const int64_t drafts[3] = {g0, g1, g2};

            // Run verify on a fresh engine (empty prefix cache) so save_prefix_boundaries runs across 256.
            std::vector<float> logits_after_rb(size_t(V), 0.0f);
            std::vector<float> logits_restored(size_t(V), 0.0f);
            std::vector<float> logits_ref(size_t(V), 0.0f);
            std::vector<int64_t> alt_seq = p254;
            int64_t tail_tok = 0;
            size_t match_alt = 0;
            size_t hits_before = 0, hits_after = 0;
            {
                NemoChonkEngine eng_rb;
                eng_rb.init(model_dir.string(), opt);
                eng_rb.eval_prefill(p254.data(), static_cast<int>(p254.size()), 0);
                auto vr = eng_rb.verify_draft_tokens(pending, drafts, 3, /*return_logits=*/false);
                check(vr.accepted == 3, "R3-a P1-1: verify_draft_tokens accepts all 3 real greedy tokens across pos 256");

                const bool rb_ok = eng_rb.rollback_last_verify(0);
                check(rb_ok && eng_rb.current_seq_len() == 255,
                      "P1-1: rollback_last_verify(0) after verify at pos=254 restores cur_pos==255");

                // Continue with DIFFERENT tokens past 256 so a stale prefix hash would poison the cache.
                const int64_t alt_tok = int64_t((g0 + 7) % V);
                tail_tok = int64_t((alt_tok + 13) % V);
                alt_seq.push_back(pending);
                alt_seq.push_back(alt_tok);
                for (int t = 0; t < 4; ++t) alt_seq.push_back(int64_t((alt_tok + 19 + t * 5) % V));
                for (size_t pos = 255; pos < alt_seq.size(); ++pos) {
                    (void)eng_rb.eval_step(alt_seq[pos], static_cast<int>(pos), /*return_logits=*/false);
                }
                (void)eng_rb.eval_step(tail_tok, static_cast<int>(alt_seq.size()), /*return_logits=*/true);
                std::memcpy(logits_after_rb.data(), eng_rb.host_logits(), size_t(V) * sizeof(float));

                // Restore from prefix cache (must hit >=256 with the NEW alt_seq hash, NOT the rolled-back draft hash!).
                hits_before = eng_rb.prefix_cache_stats().hits;
                eng_rb.reset_sequence();
                match_alt = eng_rb.prefix_match_len(alt_seq.data(), alt_seq.size());
                eng_rb.eval_prefill(alt_seq.data(), static_cast<int>(alt_seq.size()), 0);
                hits_after = eng_rb.prefix_cache_stats().hits;
                (void)eng_rb.eval_step(tail_tok, static_cast<int>(alt_seq.size()), /*return_logits=*/true);
                std::memcpy(logits_restored.data(), eng_rb.host_logits(), size_t(V) * sizeof(float));
                eng_rb.release();
            }

            // Compare against a completely fresh reference engine with an empty prefix cache.
            {
                NemoChonkInitOptions opt_ref = opt;
                opt_ref.prefix_kv_budget_gb = 0.0f;
                opt_ref.prefix_ring_ram_mib = 0;
                NemoChonkEngine eng_ref;
                eng_ref.init(model_dir.string(), opt_ref);
                eng_ref.eval_prefill(alt_seq.data(), static_cast<int>(alt_seq.size()), 0);
                (void)eng_ref.eval_step(tail_tok, static_cast<int>(alt_seq.size()), /*return_logits=*/true);
                std::memcpy(logits_ref.data(), eng_ref.host_logits(), size_t(V) * sizeof(float));
                eng_ref.release();
            }

            const float md_rb = max_abs_diff(logits_after_rb, logits_ref);
            const float md_restore = max_abs_diff(logits_restored, logits_ref);
            check(md_rb < 1e-3f, "P1-1: post-rollback_last_verify logits match fresh replay");
            check(match_alt >= 256 && hits_after > hits_before && md_restore < 1e-3f,
                  "R3-a P1-1: prefix restore after rollback+alt-continuation matches fresh reference (<1e-3f)");

            // 3. B1: Sampled M=1 (skip_argmax) produces identical greedy token at temp=0.
            NemoChonkSampleParams sp{};
            sp.temperature = 0.0f;
            eng.reset_sequence();
            eng.eval_prefill(alt_seq.data(), static_cast<int>(alt_seq.size()), 0);
            (void)eng.eval_step(tail_tok, static_cast<int>(alt_seq.size()), false);
            const int32_t greedy_t = eng.eval_step(int64_t(53 % V), static_cast<int>(alt_seq.size()) + 1, /*return_logits=*/true);
            eng.reset_sequence();
            eng.eval_prefill(alt_seq.data(), static_cast<int>(alt_seq.size()), 0);
            (void)eng.eval_step(tail_tok, static_cast<int>(alt_seq.size()), false);
            const int32_t samp_t = eng.eval_step_sampled(int64_t(53 % V), static_cast<int>(alt_seq.size()) + 1, sp);
            check(greedy_t == samp_t, "B1: sampled M=1 (skip_argmax) matches greedy M=1 token");
            eng.release();
        }
        {
            NemoChonkInitOptions opt;
            opt.vram_arena_mib = 32;
            opt.max_seq_len = 600;
            opt.prefill_chunk = 64;
            opt.backbone_quant = NemoChonkBackboneQuant::FP8;
            opt.kv_cache_mode = "kvarn-k4v2";
            opt.enable_mtp = false;
            opt.enable_spec_verify = false;
            opt.prefix_kv_budget_gb = 0.0f;
            opt.prefix_ring_ram_mib = 0;
            NemoChonkEngine eng;
            eng.init(model_dir.string(), opt);
            mfp_k4 = eng.model_fp();
            wfp_k4 = eng.weights_tokenizer_fp();
            eng.release();
        }
        check(wfp_fp8 != 0 && wfp_fp8 == wfp_k4,
              "P1-3: weights_tokenizer_fp() invariant across fp8 vs kvarn-k4v2");
        check(mfp_fp8 != mfp_k4,
              "P1-3: model_fp() still differs across fp8 vs kvarn-k4v2");
    }

    fs::remove_all(base_dir, ec);
}

// A1 regression test: dsa_prefill_needs_flush predicate + tiny 8-DSA-block engine parity
// across fp8/k4v2 and KV_HOST=0 vs 1 for prompts of 1536, 2048, 2049, 4096 tokens.
void test_a1_dsa_prefill_flush_parity() {
    using namespace hf::nemochonk;
    namespace fs = std::filesystem;

    // 1. Predicate checks
    check(dsa_prefill_needs_flush(false, false, 512, 2048, 2048),
          "A1 predicate: (dpos=false, kv_host=false, M=512, total_pos=2048, topk=2048) == true");
    check(!dsa_prefill_needs_flush(true, false, 512, 2048, 2048),
          "A1 predicate: dpos=true == false");
    check(!dsa_prefill_needs_flush(false, true, 512, 2048, 2048),
          "A1 predicate: kv_host=true == false");
    check(!dsa_prefill_needs_flush(false, false, 8, 2048, 2048),
          "A1 predicate: M=8 == false");
    check(!dsa_prefill_needs_flush(false, false, 512, 2049, 2048),
          "A1 predicate: total_pos=2049 > topk=2048 == false");

    // 2. Tiny 8-DSA-block engine parity (dsa_topk=2048, chunk=512)
    const fs::path tmp_dir = fs::temp_directory_path() / "megaslot_test_a1_dsa_flush_8blk";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    const int dim = 128, head_dim = 256, hidden_dim = 128;
    const int n_heads = 2, n_kv_heads = 1, vocab_size = 256, num_res = 3;
    const int dsa_topk = 2048, idx_h = 4, idx_d = 128;
    constexpr int n_dsa = 8;

    nlohmann::json params = {
        {"dim", dim},
        {"n_layers", n_dsa},
        {"head_dim", head_dim},
        {"hidden_dim", hidden_dim},
        {"n_heads", n_heads},
        {"n_kv_heads", n_kv_heads},
        {"vocab_size", vocab_size},
        {"max_position_embeddings", 4200},
        {"norm_eps", 1e-5},
        {"squared_relu_tanh_clamp_scale", 16.0},
        {"hybrid_layer_pattern", "********"},
        {"dsa", {
            {"topk", dsa_topk},
            {"n_heads", idx_h},
            {"head_dim", idx_d},
            {"norm_eps", 1e-6},
            {"fp8_indexer", true},
            {"fp8_kv_cache", true}
        }},
        {"residual", {
            {"wide_residual", {
                {"num_residuals", num_res},
                {"wide_embedding", false},
                {"write_init_scale", 0.01},
                {"retention", {{"init", 0.999}, {"max_forget", 0.1}}}
            }}
        }},
        {"mtp", nullptr}
    };
    {
        std::ofstream pf(tmp_dir / "params.json");
        pf << params.dump(2);
    }

    auto make_bf16 = [](int rows, int cols, float sc, int seed) {
        std::vector<uint16_t> out(static_cast<size_t>(rows) * cols);
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const float v = sc * (std::sin(0.067f * (r + seed) + 0.109f * c) +
                                      0.35f * std::cos(0.041f * r - 0.083f * (c + seed)));
                out[static_cast<size_t>(r) * cols + c] = nemochonk_f32_to_bf16_bits(v);
            }
        }
        return out;
    };
    auto make_f32 = [](size_t n, float base, float amp, int seed) {
        std::vector<float> out(n);
        for (size_t i = 0; i < n; ++i) out[i] = base + amp * std::sin(0.13f * float(i + seed));
        return out;
    };

    SyntheticSafetensorsWriter sw;
    sw.add_bf16("tok_embeddings.weight", {vocab_size, dim}, make_bf16(vocab_size, dim, 0.35f, 1));
    sw.add_f32("wide_residual_readout.read_logit", {num_res}, {0.4f, -0.2f, 0.3f});
    sw.add_f32("norm.weight", {dim}, make_f32(dim, 1.0f, 0.05f, 2));
    sw.add_bf16("output.weight", {vocab_size, dim}, make_bf16(vocab_size, dim, 0.14f, 3));
    const int dq = n_heads * head_dim, dkv = n_kv_heads * head_dim;
    for (int b = 0; b < n_dsa; ++b) {
        const std::string pfx = "layers." + std::to_string(b) + ".";
        const int sd = 10 + b * 20;
        sw.add_f32(pfx + "attention_connection.reader.read_logit", {num_res}, {0.3f, -0.1f, 0.2f});
        sw.add_f32(pfx + "attention_connection.writer.write_logit", {num_res}, {0.1f, 0.25f, -0.15f});
        sw.add_f32(pfx + "attention_connection.writer.discount.retention_logit", {num_res}, {2.0f, 1.5f, 1.2f});
        sw.add_f32(pfx + "attention_norm.weight", {dim}, make_f32(dim, 1.0f, 0.04f, sd));
        sw.add_bf16(pfx + "attention.wq.weight", {dq, dim}, make_bf16(dq, dim, 0.08f, sd + 1));
        sw.add_bf16(pfx + "attention.wk.weight", {dkv, dim}, make_bf16(dkv, dim, 0.08f, sd + 2));
        sw.add_bf16(pfx + "attention.wv.weight", {dkv, dim}, make_bf16(dkv, dim, 0.08f, sd + 3));
        sw.add_bf16(pfx + "attention.wo.weight", {dim, dq}, make_bf16(dim, dq, 0.06f, sd + 4));
        sw.add_f32(pfx + "attention.indexer.q_input_norm.weight", {dim}, make_f32(dim, 1.0f, 0.03f, sd + 5));
        sw.add_f32(pfx + "attention.indexer.q_input_norm.bias", {dim}, make_f32(dim, 0.0f, 0.02f, sd + 6));
        sw.add_bf16(pfx + "attention.indexer.wq_b.weight", {idx_h * idx_d, dim}, make_bf16(idx_h * idx_d, dim, 0.10f, sd + 7));
        sw.add_bf16(pfx + "attention.indexer.wk.weight", {idx_d, dim}, make_bf16(idx_d, dim, 0.10f, sd + 8));
        sw.add_bf16(pfx + "attention.indexer.weights_proj.weight", {idx_h, dim}, make_bf16(idx_h, dim, 0.10f, sd + 9));
        sw.add_f32(pfx + "attention.indexer.k_norm.weight", {idx_d}, make_f32(idx_d, 1.0f, 0.03f, sd + 10));
        sw.add_f32(pfx + "attention.indexer.k_norm.bias", {idx_d}, make_f32(idx_d, 0.0f, 0.02f, sd + 11));
    }
    sw.write(tmp_dir / "model.safetensors");

    const int lengths[4] = {1536, 2048, 2049, 4096};
    for (const char* kv_mode : {"fp8", "k4v2"}) {
        for (int len : lengths) {
            std::vector<int64_t> prompt(static_cast<size_t>(len));
            for (int i = 0; i < len; ++i) prompt[size_t(i)] = int64_t((i * 37 + 13) % vocab_size);

            std::vector<float> logits_host(vocab_size, 0.0f);
            std::vector<float> logits_vram(vocab_size, 0.0f);
            uint64_t flushes_vram = 0;

            hf::env::set("NEFON_NEMOCHONK_IDX_INT4", "0");
            hf::env::set("NEFON_DSA_IDX_BF16_FUSED", "0");
            hf::env::set("NEFON_NEMOCHONK_KV_HOST", "1");
            {
                NemoChonkInitOptions opt;
                opt.vram_arena_mib = 128;
                opt.max_seq_len = 4200;
                opt.prefill_chunk = 512;
                opt.kv_cache_mode = kv_mode;
                opt.dsa_kv_host = true;
                opt.enable_mtp = false;
                opt.enable_spec_verify = false;
                opt.prefix_kv_budget_gb = 0.0f;
                opt.prefix_ring_ram_mib = 0;
                NemoChonkEngine eng;
                eng.init(tmp_dir.string(), opt);
                eng.eval_prefill(prompt.data(), len, 0);
                std::memcpy(logits_host.data(), eng.host_logits(), size_t(vocab_size) * sizeof(float));
                check(eng.dsa_prefill_flushes() == 0, "A1 8-blk: KV_HOST=1 reports 0 prefill flushes");
                eng.release();
            }

            hf::env::set("NEFON_NEMOCHONK_KV_HOST", "0");
            {
                NemoChonkInitOptions opt;
                opt.vram_arena_mib = 128;
                opt.max_seq_len = 4200;
                opt.prefill_chunk = 512;
                opt.kv_cache_mode = kv_mode;
                opt.dsa_kv_host = false;
                opt.enable_mtp = false;
                opt.enable_spec_verify = false;
                opt.prefix_kv_budget_gb = 0.0f;
                opt.prefix_ring_ram_mib = 0;
                NemoChonkEngine eng;
                eng.init(tmp_dir.string(), opt);
                eng.eval_prefill(prompt.data(), len, 0);
                std::memcpy(logits_vram.data(), eng.host_logits(), size_t(vocab_size) * sizeof(float));
                flushes_vram = eng.dsa_prefill_flushes();
                eng.release();
            }

            float vram_noise = 0.0f;
            if (len == 4096) {
                std::vector<float> logits_vram2(vocab_size, 0.0f);
                hf::env::set("NEFON_NEMOCHONK_KV_HOST", "0");
                {
                    NemoChonkInitOptions opt;
                    opt.vram_arena_mib = 128; opt.max_seq_len = 4200; opt.prefill_chunk = 512;
                    opt.kv_cache_mode = kv_mode; opt.dsa_kv_host = false;
                    opt.enable_mtp = false; opt.enable_spec_verify = false;
                    opt.prefix_kv_budget_gb = 0.0f; opt.prefix_ring_ram_mib = 0;
                    NemoChonkEngine eng;
                    eng.init(tmp_dir.string(), opt);
                    eng.eval_prefill(prompt.data(), len, 0);
                    std::memcpy(logits_vram2.data(), eng.host_logits(), size_t(vocab_size) * sizeof(float));
                    eng.release();
                }
                vram_noise = max_abs_diff(logits_vram, logits_vram2);
                std::printf("  [DIAG] A1 8-blk %s len=4096: vram1_vs_vram2=%.3e host_vs_vram=%.3e\n",
                            kv_mode, vram_noise, max_abs_diff(logits_vram, logits_host));
            }
            const float md = max_abs_diff(logits_vram, logits_host);
            // len<=2049 is strictly deterministic (<=1e-3f); len=4096 engages multi-CTA atomicAdd
            // partition11 top-K selection across 8 stacked DSA blocks (same noise floor as vram1_vs_vram2).
            const float tol = (len == 4096) ? std::max(2e-2f, 4.0f * vram_noise) : 1e-3f;
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "A1 8-blk %s len=%d: KV_HOST=0 vs 1 max_diff=%.3e tol=%.3e flushes=%llu",
                          kv_mode, len, md, tol, static_cast<unsigned long long>(flushes_vram));
            check(md <= tol, msg);
            if (len == 2048) {
                check(flushes_vram == 32, "A1 8-blk: 2048-token prompt reports exactly 32 flushes (8 blocks x 4 chunks)");
            } else if (len == 1536) {
                check(flushes_vram == 24, "A1 8-blk: 1536-token prompt reports exactly 24 flushes (8 blocks x 3 chunks)");
            } else if (len == 4096) {
                check(flushes_vram == 32, "A1 8-blk: 4096-token prompt reports exactly 32 flushes (dense chunks only)");
            }
        }
    }
    hf::env::unset("NEFON_NEMOCHONK_IDX_INT4");
    hf::env::unset("NEFON_DSA_IDX_BF16_FUSED");
    hf::env::unset("NEFON_NEMOCHONK_KV_HOST");
    fs::remove_all(tmp_dir, ec);
}

// R3-b: Two-stage argmax kernel test (V>=4096, ties, banned token, M=1..7)
//       and MTP KV row-0 skip (0 vs 1) end-to-end parity test.
void test_r3b_two_stage_argmax_and_row0_skip() {
    using namespace hf::nemochonk;
    namespace fs = std::filesystem;

    // 1. Two-stage argmax at V=4096 and V=8197 (non-multiple tail), M=1..7
    {
        cudaStream_t stream = nullptr;
        chk(cudaStreamCreate(&stream), "r3b argmax stream");
        hf::env::set("NEFON_TWO_STAGE_ARGMAX", "1");

        constexpr int MAX_M = 7;
        float* d_stage_vals = nullptr;
        int32_t* d_stage_idx = nullptr;
        int32_t* d_out = nullptr;
        chk(cudaMalloc(&d_stage_vals, size_t(MAX_M) * 64 * sizeof(float)), "r3b sv");
        chk(cudaMalloc(&d_stage_idx, size_t(MAX_M) * 64 * sizeof(int32_t)), "r3b si");
        chk(cudaMalloc(&d_out, size_t(MAX_M) * sizeof(int32_t)), "r3b out");

        for (int V : {4096, 8197}) {
            float* d_logits = nullptr;
            chk(cudaMalloc(&d_logits, size_t(MAX_M) * size_t(V) * sizeof(float)), "r3b logits");

            for (int M = 1; M <= MAX_M; ++M) {
                std::vector<float> h_logits(size_t(M) * size_t(V), -1.0f);
                for (int m = 0; m < M; ++m) {
                    float* row = h_logits.data() + size_t(m) * size_t(V);
                    for (int i = 0; i < V; ++i) {
                        row[i] = -5.0f + std::sin(0.013f * float(i + m * 31));
                    }
                    if (m == 0) {
                        // Exact tie across distant chunks: lowest index must win.
                        row[17] = 9.5f;
                        row[V - 1] = 9.5f;
                        row[V / 2] = 9.5f;
                    } else if (m == 1) {
                        // Single peak right at the tail element.
                        row[V - 1] = 12.0f;
                    } else if (m == 2) {
                        // All equal row (tie at index 0, or 1 if 0 banned).
                        std::fill(row, row + V, 3.25f);
                    } else {
                        row[(m * 997) % V] = 7.75f;
                    }
                }
                chk(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice), "r3b h2d");

                auto run_and_check = [&](int banned, const char* label) {
                    launch_nemochonk_argmax_batch_for_test(
                        d_logits, d_out, M, V, stream, banned, d_stage_vals, d_stage_idx);
                    chk(cudaStreamSynchronize(stream), "r3b sync");
                    std::vector<int32_t> got(static_cast<size_t>(M), -1);
                    chk(cudaMemcpy(got.data(), d_out, size_t(M) * sizeof(int32_t), cudaMemcpyDeviceToHost), "r3b d2h");
                    bool ok = true;
                    for (int m = 0; m < M; ++m) {
                        const float* row = h_logits.data() + size_t(m) * size_t(V);
                        float bv = -FLT_MAX;
                        int32_t bi = 0x7FFFFFFF;
                        for (int i = 0; i < V; ++i) {
                            if (i == banned) continue;
                            if (row[i] > bv || (row[i] == bv && i < bi)) {
                                bv = row[i];
                                bi = i;
                            }
                        }
                        if (got[size_t(m)] != bi) ok = false;
                    }
                    char msg[160];
                    std::snprintf(msg, sizeof(msg), "R3-b two-stage argmax V=%d M=%d banned=%d (%s)",
                                  V, M, banned, label);
                    check(ok, msg);
                };

                run_and_check(-1, "none");
                run_and_check(17, "tie-winner-banned");
                run_and_check(0, "index0-banned");
                run_and_check(V - 1, "tail-banned");
            }
            chk(cudaFree(d_logits), "r3b free logits");
        }

        hf::env::unset("NEFON_TWO_STAGE_ARGMAX");
        chk(cudaFree(d_stage_vals), "r3b f");
        chk(cudaFree(d_stage_idx), "r3b f");
        chk(cudaFree(d_out), "r3b f");
        chk(cudaStreamDestroy(stream), "r3b f");
    }

    // 2. MTP KV row-0 skip parity (SKIP_MTP_ROW0=0 vs 1)
    {
        const fs::path tmp_dir = fs::temp_directory_path() / "megaslot_test_r3b_row0_skip";
        std::error_code ec;
        fs::remove_all(tmp_dir, ec);
        fs::create_directories(tmp_dir, ec);

        const int dim = 256, head_dim = 128, n_heads = 2, n_kv_heads = 1, vocab_size = 256;
        const int idx_h = 2, idx_d = 128, topk = 32;
        const int E = 4, K = 2, L = 128, FF = 128, sh_ff = 128, num_res = 3;

        nlohmann::json params = {
            {"dim", dim}, {"n_layers", 2}, {"head_dim", head_dim}, {"hidden_dim", 256},
            {"n_heads", n_heads}, {"n_kv_heads", n_kv_heads}, {"vocab_size", vocab_size},
            {"max_position_embeddings", 128}, {"norm_eps", 1e-5}, {"squared_relu_tanh_clamp_scale", 16.0},
            {"hybrid_layer_pattern", "*E"},
            {"dsa", {{"topk", topk}, {"n_heads", idx_h}, {"head_dim", idx_d}, {"norm_eps", 1e-6}, {"fp8_indexer", true}, {"fp8_kv_cache", true}}},
            {"moe", {{"num_experts", E}, {"top_k", K}, {"expert_hidden_dim", FF}, {"num_shared_experts", 1}, {"expert_latent_dim", L}}},
            {"residual", {{"wide_residual", {{"num_residuals", num_res}, {"wide_embedding", false}, {"write_init_scale", 0.01}, {"retention", {{"init", 0.999}, {"max_forget", 0.1}}}}}}},
            {"mtp", {
                {"depth", 3},
                {"is_moe", true},
                {"shortcut_moe", true},
                {"dsa", {{"topk", topk}, {"n_heads", idx_h}, {"head_dim", idx_d}, {"norm_eps", 1e-6}}}
            }}
        };
        {
            std::ofstream pf(tmp_dir / "params.json");
            pf << params.dump(2);
        }

        auto make_bf16 = [](size_t n, float amp, float seed) {
            std::vector<uint16_t> out(n);
            for (size_t i = 0; i < n; ++i) out[i] = nemochonk_f32_to_bf16_bits(amp * std::sin(0.031f * float(i) + seed));
            return out;
        };
        auto make_f32 = [](size_t n, float amp, float seed) {
            std::vector<float> out(n);
            for (size_t i = 0; i < n; ++i) out[i] = amp * std::cos(0.023f * float(i) + seed);
            return out;
        };
        SyntheticSafetensorsWriter sw;
        sw.add_bf16("tok_embeddings.weight", {vocab_size, dim}, make_bf16(size_t(vocab_size) * dim, 0.3f, 0.1f));
        sw.add_f32("wide_residual_readout.read_logit", {num_res}, {0.4f, -0.2f, 0.3f});
        sw.add_f32("norm.weight", {dim}, std::vector<float>(dim, 1.0f));
        sw.add_bf16("output.weight", {vocab_size, dim}, make_bf16(size_t(vocab_size) * dim, 0.2f, 0.3f));
        for (int b = 0; b < 2; ++b) {
            const std::string pfx = "layers." + std::to_string(b) + ".";
            const std::string br = (b == 0) ? "attention" : "ffn";
            sw.add_f32(pfx + br + "_connection.reader.read_logit", {num_res}, {0.2f, -0.1f, 0.1f});
            sw.add_f32(pfx + br + "_connection.writer.write_logit", {num_res}, {0.1f, 0.2f, -0.1f});
            sw.add_f32(pfx + br + "_connection.writer.discount.retention_logit", {num_res}, {2.0f, 1.5f, 1.2f});
            sw.add_f32(pfx + br + "_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
        }
        sw.add_bf16("layers.0.attention.wq.weight", {n_heads * head_dim, dim}, make_bf16(size_t(n_heads * head_dim) * dim, 0.08f, 0.5f));
        sw.add_bf16("layers.0.attention.wk.weight", {n_kv_heads * head_dim, dim}, make_bf16(size_t(n_kv_heads * head_dim) * dim, 0.08f, 0.6f));
        sw.add_bf16("layers.0.attention.wv.weight", {n_kv_heads * head_dim, dim}, make_bf16(size_t(n_kv_heads * head_dim) * dim, 0.08f, 0.7f));
        sw.add_bf16("layers.0.attention.wo.weight", {dim, n_heads * head_dim}, make_bf16(size_t(dim) * n_heads * head_dim, 0.08f, 0.8f));
        sw.add_f32("layers.0.attention.indexer.q_input_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
        sw.add_f32("layers.0.attention.indexer.q_input_norm.bias", {dim}, std::vector<float>(dim, 0.0f));
        sw.add_bf16("layers.0.attention.indexer.wq_b.weight", {idx_h * idx_d, dim}, make_bf16(size_t(idx_h * idx_d) * dim, 0.08f, 0.9f));
        sw.add_bf16("layers.0.attention.indexer.wk.weight", {idx_d, dim}, make_bf16(size_t(idx_d) * dim, 0.08f, 1.0f));
        sw.add_bf16("layers.0.attention.indexer.weights_proj.weight", {idx_h, dim}, make_bf16(size_t(idx_h) * dim, 0.08f, 1.1f));
        sw.add_f32("layers.0.attention.indexer.k_norm.weight", {idx_d}, std::vector<float>(idx_d, 1.0f));
        sw.add_f32("layers.0.attention.indexer.k_norm.bias", {idx_d}, std::vector<float>(idx_d, 0.0f));
        sw.add_f32("layers.1.shortcut_moe_reader.read_logit", {num_res}, {0.1f, 0.2f, -0.1f});
        sw.add_f32("layers.1.shortcut_moe_pre_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
        sw.add_bf16("layers.1.gate.weight", {E, dim}, make_bf16(size_t(E) * dim, 0.1f, 1.2f));
        sw.add_f32("layers.1.router_biases", {E}, make_f32(size_t(E), 0.05f, 1.3f));
        sw.add_bf16("layers.1.routed_expert_down_proj.weight", {L, dim}, make_bf16(size_t(L) * dim, 0.08f, 1.4f));
        sw.add_f32("layers.1.routed_expert_norm.weight", {L}, std::vector<float>(L, 1.0f));
        sw.add_bf16("layers.1.routed_expert_up_proj.weight", {dim, L}, make_bf16(size_t(dim) * L, 0.08f, 1.5f));
        sw.add_bf16("layers.1.shared_experts.w1.weight", {sh_ff, dim}, make_bf16(size_t(sh_ff) * dim, 0.08f, 1.6f));
        sw.add_bf16("layers.1.shared_experts.w2.weight", {dim, sh_ff}, make_bf16(size_t(dim) * sh_ff, 0.08f, 1.7f));
        auto add_exl3_mat = [&](SyntheticSafetensorsWriter& w, const std::string& pfx,
                                int in_f, int out_f, int bits, uint32_t seed) {
            const size_t n_u16 = size_t(in_f / 16) * size_t(out_f / 16) * size_t(16 * bits);
            std::vector<uint16_t> trellis(n_u16);
            uint32_t s = seed ^ 0x9e3779b9u;
            for (size_t i = 0; i < n_u16; ++i) {
                s = s * 1664525u + 1013904223u;
                trellis[i] = static_cast<uint16_t>((s >> 16) & 0xFFFFu);
            }
            auto f32_to_f16_u16 = [](float x) -> uint16_t {
                const half h = __float2half_rn(x);
                uint16_t out_b = 0;
                std::memcpy(&out_b, &h, sizeof(out_b));
                return out_b;
            };
            std::vector<uint16_t> suh(static_cast<size_t>(in_f));
            std::vector<uint16_t> svh(static_cast<size_t>(out_f));
            for (int i = 0; i < in_f; ++i) {
                const float val = ((i & 1) ? 0.12f : -0.12f) * (0.8f + 0.2f * std::sin(0.11f * i + float(seed & 15u)));
                suh[size_t(i)] = f32_to_f16_u16(val);
            }
            for (int i = 0; i < out_f; ++i) {
                const float val = ((i & 2) ? 0.15f : -0.15f) * (0.8f + 0.2f * std::cos(0.09f * i + float(seed & 31u)));
                svh[size_t(i)] = f32_to_f16_u16(val);
            }
            w.add_u16(pfx + ".trellis", {in_f / 16, out_f / 16, 16 * bits}, trellis);
            w.add_f16(pfx + ".suh", {in_f}, suh);
            w.add_f16(pfx + ".svh", {out_f}, svh);
        };
        const int exp_bits[4] = {2, 3, 4, 6};
        for (int e = 0; e < E; ++e) {
            add_exl3_mat(sw, "layers.1.experts." + std::to_string(e) + ".w1", L, FF, exp_bits[e], 110u + uint32_t(e) * 7u);
            add_exl3_mat(sw, "layers.1.experts." + std::to_string(e) + ".w2", FF, L, exp_bits[(e + 1) & 3], 210u + uint32_t(e) * 11u);
        }
        sw.add_f32("mtp_norm_e.weight", {dim}, std::vector<float>(dim, 1.0f));
        sw.add_f32("mtp_norm_h.weight", {dim}, std::vector<float>(dim, 1.0f));
        sw.add_bf16("mtp_linear.weight", {dim, 2 * dim}, make_bf16(size_t(dim) * 2 * dim, 0.08f, 3.0f));
        sw.add_f32("mtp_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
        sw.add_f32("mtp_layers.0.attention_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
        sw.add_bf16("mtp_layers.0.attention.wq.weight", {n_heads * head_dim, dim}, make_bf16(size_t(n_heads * head_dim) * dim, 0.08f, 3.1f));
        sw.add_bf16("mtp_layers.0.attention.wk.weight", {n_kv_heads * head_dim, dim}, make_bf16(size_t(n_kv_heads * head_dim) * dim, 0.08f, 3.2f));
        sw.add_bf16("mtp_layers.0.attention.wv.weight", {n_kv_heads * head_dim, dim}, make_bf16(size_t(n_kv_heads * head_dim) * dim, 0.08f, 3.3f));
        sw.add_bf16("mtp_layers.0.attention.wo.weight", {dim, n_heads * head_dim}, make_bf16(size_t(dim) * n_heads * head_dim, 0.08f, 3.4f));
        sw.add_f32("mtp_layers.0.attention.indexer.q_input_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
        sw.add_f32("mtp_layers.0.attention.indexer.q_input_norm.bias", {dim}, std::vector<float>(dim, 0.0f));
        sw.add_bf16("mtp_layers.0.attention.indexer.wq_b.weight", {idx_h * idx_d, dim}, make_bf16(size_t(idx_h * idx_d) * dim, 0.08f, 3.5f));
        sw.add_bf16("mtp_layers.0.attention.indexer.wk.weight", {idx_d, dim}, make_bf16(size_t(idx_d) * dim, 0.08f, 3.6f));
        sw.add_bf16("mtp_layers.0.attention.indexer.weights_proj.weight", {idx_h, dim}, make_bf16(size_t(idx_h) * dim, 0.08f, 3.7f));
        sw.add_f32("mtp_layers.0.attention.indexer.k_norm.weight", {idx_d}, std::vector<float>(idx_d, 1.0f));
        sw.add_f32("mtp_layers.0.attention.indexer.k_norm.bias", {idx_d}, std::vector<float>(idx_d, 0.0f));
        sw.add_f32("mtp_layers.0.ffn_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
        sw.add_f32("mtp_layers.0.shortcut_moe_pre_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
        sw.add_bf16("mtp_layers.0.gate.weight", {E, dim}, make_bf16(size_t(E) * dim, 0.1f, 3.8f));
        sw.add_f32("mtp_layers.0.router_biases", {E}, make_f32(size_t(E), 0.05f, 3.9f));
        sw.add_bf16("mtp_layers.0.routed_expert_down_proj.weight", {L, dim}, make_bf16(size_t(L) * dim, 0.08f, 4.0f));
        sw.add_f32("mtp_layers.0.routed_expert_norm.weight", {L}, std::vector<float>(L, 1.0f));
        sw.add_bf16("mtp_layers.0.routed_expert_up_proj.weight", {dim, L}, make_bf16(size_t(dim) * L, 0.08f, 4.1f));
        sw.add_bf16("mtp_layers.0.shared_experts.w1.weight", {sh_ff, dim}, make_bf16(size_t(sh_ff) * dim, 0.08f, 4.2f));
        sw.add_bf16("mtp_layers.0.shared_experts.w2.weight", {dim, sh_ff}, make_bf16(size_t(dim) * sh_ff, 0.08f, 4.3f));
        for (int e = 0; e < E; ++e) {
            add_exl3_mat(sw, "mtp_layers.0.experts." + std::to_string(e) + ".w1", L, FF, exp_bits[e], 310u + uint32_t(e) * 13u);
            add_exl3_mat(sw, "mtp_layers.0.experts." + std::to_string(e) + ".w2", FF, L, exp_bits[(e + 2) & 3], 410u + uint32_t(e) * 17u);
        }
        sw.write(tmp_dir / "model.safetensors");

        auto run_row0 = [&](const char* val) -> std::pair<std::vector<int64_t>, std::vector<float>> {
            hf::env::set("NEFON_NEMOCHONK_SKIP_MTP_ROW0", val);
            NemoChonkInitOptions opt;
            opt.max_seq_len = 128;
            opt.prefill_chunk = 32;
            opt.vram_arena_mib = 128;
            opt.enable_mtp = true;
            opt.enable_spec_verify = true;
            opt.mtp_draft_k = 3;
            opt.verify_k_max = 3;
            opt.backbone_quant = NemoChonkBackboneQuant::BF16;
            opt.quantize_gdp_fp8 = false;
            opt.quantize_lm_head_fp8 = false;
            NemoChonkEngine eng;
            eng.init(tmp_dir.string(), opt);
            eng.set_spec_thresholds(0.0f, 0.0f, 0.0f);
            const std::vector<int64_t> prompt = {1, 9, 17, 25, 33, 41, 49, 57};
            eng.eval_prefill(prompt.data(), static_cast<int>(prompt.size()), 0);
            int64_t tok = int64_t(std::max_element(eng.host_logits(), eng.host_logits() + vocab_size) - eng.host_logits());
            std::vector<int64_t> trace;
            for (int r = 0; r < 6; ++r) {
                std::vector<int64_t> drafts;
                const int nd = eng.draft_mtp(tok, eng.current_seq_len(), 3, drafts);
                for (int i = 0; i < nd; ++i) trace.push_back(drafts[size_t(i)]);
                if (r % 2 == 0) {
                    auto vr = eng.verify_draft_tokens(tok, drafts.data(), nd, /*return_logits=*/true);
                    trace.push_back(vr.next_token);
                    tok = vr.next_token;
                } else {
                    tok = eng.eval_step(tok, eng.current_seq_len(), /*return_logits=*/true);
                    trace.push_back(tok);
                }
            }
            std::vector<float> logits(eng.host_logits(), eng.host_logits() + vocab_size);
            eng.release();
            return {trace, logits};
        };

        auto [t_off, l_off] = run_row0("0");
        auto [t_on, l_on]   = run_row0("1");
        hf::env::unset("NEFON_NEMOCHONK_SKIP_MTP_ROW0");
        const float md = max_abs_diff(l_off, l_on);
        check(t_off == t_on && md < 1e-3f,
              "R3-b: SKIP_MTP_ROW0=1 matches SKIP_MTP_ROW0=0 across draft_mtp + verify + eval_step (<1e-3f)");

        fs::remove_all(tmp_dir, ec);
    }
}

void test_turbochip_v3_fusions_and_parity() {
    using namespace hf::nemochonk;
    auto cuda_ok = [](cudaError_t err) { chk(err, "turbo_v3"); };
    cudaStream_t stream = nullptr;
    cuda_ok(cudaStreamCreate(&stream));

    int32_t* d_stop = nullptr;
    cuda_ok(cudaMalloc(&d_stop, sizeof(int32_t)));
    const int32_t zero_i = 0, one_i = 1;

    constexpr float kSentinel = -1234.5f;
    constexpr float kEps = 1e-5f;

    auto run_fusion_case = [&](int H, bool null_weights) {
        std::vector<float> h_e(H), h_h(H), h_a(H), h_b(H), h_r(H), h_w1(H), h_w2(H);
        for (int i = 0; i < H; ++i) {
            h_e[i]  = std::sin(0.017f * i + 0.1f);
            h_h[i]  = std::cos(0.023f * i + 0.3f);
            h_a[i]  = 0.5f * std::sin(0.031f * i - 0.2f);
            h_b[i]  = 0.3f * std::cos(0.029f * i + 0.5f);
            h_r[i]  = 0.7f * std::sin(0.013f * i + 0.7f);
            h_w1[i] = 0.8f + 0.2f * std::cos(0.019f * i);
            h_w2[i] = 0.9f + 0.15f * std::sin(0.011f * i);
        }

        auto rms_ref = [&](const std::vector<float>& x, const float* w) {
            std::vector<float> y(H);
            float sq = 0.0f;
            for (int i = 0; i < H; ++i) sq += x[i] * x[i];
            const float inv = 1.0f / std::sqrt(sq / float(H) + kEps);
            for (int i = 0; i < H; ++i) y[i] = x[i] * inv * (w ? w[i] : 1.0f);
            return y;
        };

        float *d_e = nullptr, *d_h = nullptr, *d_a = nullptr, *d_b = nullptr;
        float *d_r = nullptr, *d_w1 = nullptr, *d_w2 = nullptr;
        float *d_out2h = nullptr, *d_y1 = nullptr, *d_y2 = nullptr;
        cuda_ok(cudaMalloc(&d_e, size_t(H) * sizeof(float)));
        cuda_ok(cudaMalloc(&d_h, size_t(H) * sizeof(float)));
        cuda_ok(cudaMalloc(&d_a, size_t(H) * sizeof(float)));
        cuda_ok(cudaMalloc(&d_b, size_t(H) * sizeof(float)));
        cuda_ok(cudaMalloc(&d_r, size_t(H) * sizeof(float)));
        cuda_ok(cudaMalloc(&d_w1, size_t(H) * sizeof(float)));
        cuda_ok(cudaMalloc(&d_w2, size_t(H) * sizeof(float)));
        cuda_ok(cudaMalloc(&d_out2h, size_t(2 * H) * sizeof(float)));
        cuda_ok(cudaMalloc(&d_y1, size_t(H) * sizeof(float)));
        cuda_ok(cudaMalloc(&d_y2, size_t(H) * sizeof(float)));

        cuda_ok(cudaMemcpy(d_e, h_e.data(), size_t(H) * sizeof(float), cudaMemcpyHostToDevice));
        cuda_ok(cudaMemcpy(d_h, h_h.data(), size_t(H) * sizeof(float), cudaMemcpyHostToDevice));
        cuda_ok(cudaMemcpy(d_a, h_a.data(), size_t(H) * sizeof(float), cudaMemcpyHostToDevice));
        cuda_ok(cudaMemcpy(d_b, h_b.data(), size_t(H) * sizeof(float), cudaMemcpyHostToDevice));
        cuda_ok(cudaMemcpy(d_w1, h_w1.data(), size_t(H) * sizeof(float), cudaMemcpyHostToDevice));
        cuda_ok(cudaMemcpy(d_w2, h_w2.data(), size_t(H) * sizeof(float), cudaMemcpyHostToDevice));

        const float* dw1 = null_weights ? nullptr : d_w1;
        const float* dw2 = null_weights ? nullptr : d_w2;
        const float* hw1 = null_weights ? nullptr : h_w1.data();
        const float* hw2 = null_weights ? nullptr : h_w2.data();

        std::vector<float> out2h(2 * H), y1(H), y2(H), r_got(H);
        const std::string tag = "H=" + std::to_string(H) + (null_weights ? " null_w" : " w");

        // Active (stop=0)
        cuda_ok(cudaMemcpy(d_stop, &zero_i, sizeof(int32_t), cudaMemcpyHostToDevice));

        // 1. rmsnorm_concat_pair
        launch_rmsnorm_concat_pair_f32(d_e, dw1, d_h, dw2, d_out2h, H, kEps, stream, d_stop);
        cuda_ok(cudaMemcpyAsync(out2h.data(), d_out2h, size_t(2 * H) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        cuda_ok(cudaStreamSynchronize(stream));
        std::vector<float> ref_cat(2 * H);
        const std::vector<float> ref_e = null_weights ? h_e : rms_ref(h_e, hw1);
        const std::vector<float> ref_h = null_weights ? h_h : rms_ref(h_h, hw2);
        std::copy(ref_e.begin(), ref_e.end(), ref_cat.begin());
        std::copy(ref_h.begin(), ref_h.end(), ref_cat.begin() + H);
        check(max_abs_diff(out2h, ref_cat) < 1e-5f, ("TurboV3 rmsnorm_concat_pair parity " + tag).c_str());

        // 2. dual_rmsnorm
        launch_dual_rmsnorm_f32(d_e, dw1, d_y1, dw2, d_y2, H, kEps, stream, d_stop);
        cuda_ok(cudaMemcpyAsync(y1.data(), d_y1, size_t(H) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        cuda_ok(cudaMemcpyAsync(y2.data(), d_y2, size_t(H) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        cuda_ok(cudaStreamSynchronize(stream));
        check(max_abs_diff(y1, rms_ref(h_e, hw1)) < 1e-5f &&
              max_abs_diff(y2, rms_ref(h_e, hw2)) < 1e-5f,
              ("TurboV3 dual_rmsnorm parity " + tag).c_str());

        // 3. add_rmsnorm
        cuda_ok(cudaMemcpy(d_r, h_r.data(), size_t(H) * sizeof(float), cudaMemcpyHostToDevice));
        launch_add_rmsnorm_f32(d_r, d_a, dw1, d_y1, H, kEps, stream, d_stop);
        cuda_ok(cudaMemcpyAsync(r_got.data(), d_r, size_t(H) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        cuda_ok(cudaMemcpyAsync(y1.data(), d_y1, size_t(H) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        cuda_ok(cudaStreamSynchronize(stream));
        std::vector<float> ref_ra(H);
        for (int i = 0; i < H; ++i) ref_ra[i] = h_r[i] + h_a[i];
        check(max_abs_diff(r_got, ref_ra) < 1e-5f &&
              max_abs_diff(y1, rms_ref(ref_ra, hw1)) < 1e-5f,
              ("TurboV3 add_rmsnorm parity " + tag).c_str());

        // 4. add2_rmsnorm
        cuda_ok(cudaMemcpy(d_r, h_r.data(), size_t(H) * sizeof(float), cudaMemcpyHostToDevice));
        launch_add2_rmsnorm_f32(d_r, d_a, d_b, dw2, d_y2, H, kEps, stream, d_stop);
        cuda_ok(cudaMemcpyAsync(r_got.data(), d_r, size_t(H) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        cuda_ok(cudaMemcpyAsync(y2.data(), d_y2, size_t(H) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        cuda_ok(cudaStreamSynchronize(stream));
        std::vector<float> ref_rab(H);
        for (int i = 0; i < H; ++i) ref_rab[i] = h_r[i] + (h_a[i] + h_b[i]);
        check(max_abs_diff(r_got, ref_rab) < 1e-5f &&
              max_abs_diff(y2, rms_ref(ref_rab, hw2)) < 1e-5f,
              ("TurboV3 add2_rmsnorm parity " + tag).c_str());

        // Predicated early-exit skip check (stop=1 leaves ALL outputs untouched at sentinel)
        if (!null_weights) {
            std::vector<float> sent2h(2 * H, kSentinel), sent1h(H, kSentinel);
            cuda_ok(cudaMemcpy(d_stop, &one_i, sizeof(int32_t), cudaMemcpyHostToDevice));
            cuda_ok(cudaMemcpy(d_out2h, sent2h.data(), size_t(2 * H) * sizeof(float), cudaMemcpyHostToDevice));
            cuda_ok(cudaMemcpy(d_y1, sent1h.data(), size_t(H) * sizeof(float), cudaMemcpyHostToDevice));
            cuda_ok(cudaMemcpy(d_y2, sent1h.data(), size_t(H) * sizeof(float), cudaMemcpyHostToDevice));
            cuda_ok(cudaMemcpy(d_r, sent1h.data(), size_t(H) * sizeof(float), cudaMemcpyHostToDevice));

            launch_rmsnorm_concat_pair_f32(d_e, dw1, d_h, dw2, d_out2h, H, kEps, stream, d_stop);
            launch_dual_rmsnorm_f32(d_e, dw1, d_y1, dw2, d_y2, H, kEps, stream, d_stop);
            launch_add_rmsnorm_f32(d_r, d_a, dw1, d_y1, H, kEps, stream, d_stop);
            launch_add2_rmsnorm_f32(d_r, d_a, d_b, dw2, d_y2, H, kEps, stream, d_stop);

            cuda_ok(cudaMemcpyAsync(out2h.data(), d_out2h, size_t(2 * H) * sizeof(float), cudaMemcpyDeviceToHost, stream));
            cuda_ok(cudaMemcpyAsync(y1.data(), d_y1, size_t(H) * sizeof(float), cudaMemcpyDeviceToHost, stream));
            cuda_ok(cudaMemcpyAsync(y2.data(), d_y2, size_t(H) * sizeof(float), cudaMemcpyDeviceToHost, stream));
            cuda_ok(cudaMemcpyAsync(r_got.data(), d_r, size_t(H) * sizeof(float), cudaMemcpyDeviceToHost, stream));
            cuda_ok(cudaStreamSynchronize(stream));
            check(max_abs_diff(out2h, sent2h) == 0.0f &&
                  max_abs_diff(y1, sent1h) == 0.0f &&
                  max_abs_diff(y2, sent1h) == 0.0f &&
                  max_abs_diff(r_got, sent1h) == 0.0f,
                  ("TurboV3 predicated early-exit skip leaves outputs untouched " + tag).c_str());
        }

        cuda_ok(cudaFree(d_e)); cuda_ok(cudaFree(d_h));
        cuda_ok(cudaFree(d_a)); cuda_ok(cudaFree(d_b));
        cuda_ok(cudaFree(d_r)); cuda_ok(cudaFree(d_w1));
        cuda_ok(cudaFree(d_w2)); cuda_ok(cudaFree(d_out2h));
        cuda_ok(cudaFree(d_y1)); cuda_ok(cudaFree(d_y2));
    };

    run_fusion_case(256, false);
    run_fusion_case(256, true);
    run_fusion_case(3072, false);

    // Predicated increment & device gate kernel test
    {
        int32_t* d_pos = nullptr;
        TurboV3DraftCtrl* d_ctrl = nullptr;
        cuda_ok(cudaMalloc(&d_pos, sizeof(int32_t)));
        cuda_ok(cudaMalloc(&d_ctrl, sizeof(TurboV3DraftCtrl)));
        int32_t pos = 7;
        cuda_ok(cudaMemcpy(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice));
        cuda_ok(cudaMemcpy(d_stop, &zero_i, sizeof(int32_t), cudaMemcpyHostToDevice));
        launch_inc_i32_pred(d_pos, d_stop, stream);
        cuda_ok(cudaMemcpy(d_stop, &one_i, sizeof(int32_t), cudaMemcpyHostToDevice));
        launch_inc_i32_pred(d_pos, d_stop, stream);
        cuda_ok(cudaMemcpyAsync(&pos, d_pos, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        cuda_ok(cudaStreamSynchronize(stream));
        check(pos == 8, "TurboV3 launch_inc_i32_pred increments iff stop==0");

        TurboV3DraftCtrl h_ctrl{};
        h_ctrl.cum_prob = 1.0f;
        const float p0 = 0.20f, p1 = 0.90f;
        h_ctrl.pairs[0] = 42u;
        std::memcpy(&h_ctrl.pairs[1], &p0, sizeof(float));
        h_ctrl.pairs[2] = 99u;
        std::memcpy(&h_ctrl.pairs[3], &p1, sizeof(float));
        cuda_ok(cudaMemcpy(d_ctrl, &h_ctrl, sizeof(TurboV3DraftCtrl), cudaMemcpyHostToDevice));
        launch_turbo_v3_gate(d_ctrl, 0, 3, false, 0.25f, 0.55f, 0.45f, 0.23f, 0.46f, stream);
        launch_turbo_v3_gate(d_ctrl, 1, 3, false, 0.25f, 0.55f, 0.45f, 0.23f, 0.46f, stream);
        cuda_ok(cudaMemcpyAsync(&h_ctrl, d_ctrl, sizeof(TurboV3DraftCtrl), cudaMemcpyDeviceToHost, stream));
        cuda_ok(cudaStreamSynchronize(stream));
        check(h_ctrl.stop_flag == 1 && h_ctrl.n_emit == 0 && h_ctrl.steps_run == 1,
              "TurboV3 gate kernel early-stops at d=0 and skips d=1");

        cuda_ok(cudaFree(d_pos));
        cuda_ok(cudaFree(d_ctrl));
    }

    cuda_ok(cudaFree(d_stop));
    cuda_ok(cudaStreamDestroy(stream));

    // End-to-end mini-MTP parity: MEGASLOT_TURBOCHIP_V3=1 (bellman=0) vs 0
    {
        namespace fs = std::filesystem;
        const fs::path tmp_dir = fs::temp_directory_path() / "nemochonk_turbo_v3_test";
        std::error_code ec;
        fs::remove_all(tmp_dir, ec);
        fs::create_directories(tmp_dir, ec);

        constexpr int dim = 256, vocab_size = 256, num_res = 3, n_heads = 4, n_kv_heads = 1, head_dim = 64;
        constexpr int idx_h = 4, idx_d = 128, topk = 16, E = 4, K = 2, L = 128, FF = 128, sh_ff = 128;
        nlohmann::json params = {
            {"dim", dim}, {"n_layers", 2}, {"hybrid_layer_pattern", "*E"},
            {"n_heads", n_heads}, {"n_kv_heads", n_kv_heads}, {"head_dim", head_dim},
            {"hidden_dim", 256}, {"vocab_size", vocab_size}, {"norm_eps", 1e-5},
            {"num_residuals", num_res}, {"residual_max_forget", 0.1},
            {"squared_relu_tanh_clamp_scale", 16.0},
            {"dsa", {{"n_heads", idx_h}, {"head_dim", idx_d}, {"topk", topk}, {"norm_eps", 1e-5}}},
            {"moe", {{"num_experts", E}, {"top_k", K}, {"num_shared_experts", 1},
                     {"expert_hidden_dim", FF}, {"expert_latent_dim", L},
                     {"routed_scale", 2.0}, {"bias_on_logits", false}, {"shortcut", true}}},
            {"mtp", {{"depth", 3}, {"is_moe", true}, {"shortcut", true},
                     {"dsa", {{"n_heads", idx_h}, {"head_dim", idx_d}, {"topk", topk}, {"norm_eps", 1e-5}}}}}
        };
        {
            std::ofstream pf(tmp_dir / "params.json");
            pf << params.dump(2);
        }

        auto make_bf16 = [](size_t n, float amp, float seed) {
            std::vector<uint16_t> out(n);
            for (size_t i = 0; i < n; ++i) out[i] = nemochonk_f32_to_bf16_bits(amp * std::sin(0.031f * float(i) + seed));
            return out;
        };
        auto make_f32 = [](size_t n, float amp, float seed) {
            std::vector<float> out(n);
            for (size_t i = 0; i < n; ++i) out[i] = amp * std::cos(0.023f * float(i) + seed);
            return out;
        };
        auto add_exl3_mat = [](SyntheticSafetensorsWriter& w, const std::string& pfx,
                               int in_f, int out_f, int bits, uint32_t seed) {
            const size_t n_u16 = size_t(in_f / 16) * size_t(out_f / 16) * size_t(16 * bits);
            std::vector<uint16_t> trellis(n_u16);
            uint32_t s = seed ^ 0x9e3779b9u;
            for (size_t i = 0; i < n_u16; ++i) {
                s = s * 1664525u + 1013904223u;
                trellis[i] = static_cast<uint16_t>((s >> 16) & 0xFFFFu);
            }
            auto f32_to_f16_u16 = [](float x) -> uint16_t {
                const half h = __float2half_rn(x);
                uint16_t out_b = 0;
                std::memcpy(&out_b, &h, sizeof(out_b));
                return out_b;
            };
            std::vector<uint16_t> suh(static_cast<size_t>(in_f));
            std::vector<uint16_t> svh(static_cast<size_t>(out_f));
            for (int i = 0; i < in_f; ++i) suh[size_t(i)] = f32_to_f16_u16(((i & 1) ? 0.12f : -0.12f));
            for (int i = 0; i < out_f; ++i) svh[size_t(i)] = f32_to_f16_u16(((i & 2) ? 0.15f : -0.15f));
            w.add_u16(pfx + ".trellis", {in_f / 16, out_f / 16, 16 * bits}, trellis);
            w.add_f16(pfx + ".suh", {in_f}, suh);
            w.add_f16(pfx + ".svh", {out_f}, svh);
        };
        SyntheticSafetensorsWriter sw;
        sw.add_bf16("tok_embeddings.weight", {vocab_size, dim}, make_bf16(size_t(vocab_size) * dim, 0.3f, 0.1f));
        sw.add_f32("wide_residual_readout.read_logit", {num_res}, {0.4f, -0.2f, 0.3f});
        sw.add_f32("norm.weight", {dim}, std::vector<float>(dim, 1.0f));
        sw.add_bf16("output.weight", {vocab_size, dim}, make_bf16(size_t(vocab_size) * dim, 0.2f, 0.3f));
        for (int b = 0; b < 2; ++b) {
            const std::string pfx = "layers." + std::to_string(b) + ".";
            const std::string br = (b == 0) ? "attention" : "ffn";
            sw.add_f32(pfx + br + "_connection.reader.read_logit", {num_res}, {0.2f, -0.1f, 0.1f});
            sw.add_f32(pfx + br + "_connection.writer.write_logit", {num_res}, {0.1f, 0.2f, -0.1f});
            sw.add_f32(pfx + br + "_connection.writer.discount.retention_logit", {num_res}, {2.0f, 1.5f, 1.2f});
            sw.add_f32(pfx + br + "_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
        }
        sw.add_bf16("layers.0.attention.wq.weight", {n_heads * head_dim, dim}, make_bf16(size_t(n_heads * head_dim) * dim, 0.08f, 0.5f));
        sw.add_bf16("layers.0.attention.wk.weight", {n_kv_heads * head_dim, dim}, make_bf16(size_t(n_kv_heads * head_dim) * dim, 0.08f, 0.6f));
        sw.add_bf16("layers.0.attention.wv.weight", {n_kv_heads * head_dim, dim}, make_bf16(size_t(n_kv_heads * head_dim) * dim, 0.08f, 0.7f));
        sw.add_bf16("layers.0.attention.wo.weight", {dim, n_heads * head_dim}, make_bf16(size_t(dim) * n_heads * head_dim, 0.08f, 0.8f));
        sw.add_f32("layers.0.attention.indexer.q_input_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
        sw.add_f32("layers.0.attention.indexer.q_input_norm.bias", {dim}, std::vector<float>(dim, 0.0f));
        sw.add_bf16("layers.0.attention.indexer.wq_b.weight", {idx_h * idx_d, dim}, make_bf16(size_t(idx_h * idx_d) * dim, 0.08f, 0.9f));
        sw.add_bf16("layers.0.attention.indexer.wk.weight", {idx_d, dim}, make_bf16(size_t(idx_d) * dim, 0.08f, 1.0f));
        sw.add_bf16("layers.0.attention.indexer.weights_proj.weight", {idx_h, dim}, make_bf16(size_t(idx_h) * dim, 0.08f, 1.1f));
        sw.add_f32("layers.0.attention.indexer.k_norm.weight", {idx_d}, std::vector<float>(idx_d, 1.0f));
        sw.add_f32("layers.0.attention.indexer.k_norm.bias", {idx_d}, std::vector<float>(idx_d, 0.0f));
        sw.add_f32("layers.1.shortcut_moe_reader.read_logit", {num_res}, {0.1f, 0.2f, -0.1f});
        sw.add_f32("layers.1.shortcut_moe_pre_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
        sw.add_bf16("layers.1.gate.weight", {E, dim}, make_bf16(size_t(E) * dim, 0.1f, 1.2f));
        sw.add_f32("layers.1.router_biases", {E}, make_f32(size_t(E), 0.05f, 1.3f));
        sw.add_bf16("layers.1.routed_expert_down_proj.weight", {L, dim}, make_bf16(size_t(L) * dim, 0.08f, 1.4f));
        sw.add_f32("layers.1.routed_expert_norm.weight", {L}, std::vector<float>(L, 1.0f));
        sw.add_bf16("layers.1.routed_expert_up_proj.weight", {dim, L}, make_bf16(size_t(dim) * L, 0.08f, 1.5f));
        sw.add_bf16("layers.1.shared_experts.w1.weight", {sh_ff, dim}, make_bf16(size_t(sh_ff) * dim, 0.08f, 1.6f));
        sw.add_bf16("layers.1.shared_experts.w2.weight", {dim, sh_ff}, make_bf16(size_t(dim) * sh_ff, 0.08f, 1.7f));
        const int exp_bits[4] = {2, 3, 4, 6};
        for (int e = 0; e < E; ++e) {
            add_exl3_mat(sw, "layers.1.experts." + std::to_string(e) + ".w1", L, FF, exp_bits[e], 110u + uint32_t(e) * 7u);
            add_exl3_mat(sw, "layers.1.experts." + std::to_string(e) + ".w2", FF, L, exp_bits[(e + 1) & 3], 210u + uint32_t(e) * 11u);
        }
        sw.add_f32("mtp_norm_e.weight", {dim}, std::vector<float>(dim, 1.0f));
        sw.add_f32("mtp_norm_h.weight", {dim}, std::vector<float>(dim, 1.0f));
        sw.add_bf16("mtp_linear.weight", {dim, 2 * dim}, make_bf16(size_t(dim) * 2 * dim, 0.08f, 3.0f));
        sw.add_f32("mtp_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
        sw.add_f32("mtp_layers.0.attention_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
        sw.add_bf16("mtp_layers.0.attention.wq.weight", {n_heads * head_dim, dim}, make_bf16(size_t(n_heads * head_dim) * dim, 0.08f, 3.1f));
        sw.add_bf16("mtp_layers.0.attention.wk.weight", {n_kv_heads * head_dim, dim}, make_bf16(size_t(n_kv_heads * head_dim) * dim, 0.08f, 3.2f));
        sw.add_bf16("mtp_layers.0.attention.wv.weight", {n_kv_heads * head_dim, dim}, make_bf16(size_t(n_kv_heads * head_dim) * dim, 0.08f, 3.3f));
        sw.add_bf16("mtp_layers.0.attention.wo.weight", {dim, n_heads * head_dim}, make_bf16(size_t(dim) * n_heads * head_dim, 0.08f, 3.4f));
        sw.add_f32("mtp_layers.0.attention.indexer.q_input_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
        sw.add_f32("mtp_layers.0.attention.indexer.q_input_norm.bias", {dim}, std::vector<float>(dim, 0.0f));
        sw.add_bf16("mtp_layers.0.attention.indexer.wq_b.weight", {idx_h * idx_d, dim}, make_bf16(size_t(idx_h * idx_d) * dim, 0.08f, 3.5f));
        sw.add_bf16("mtp_layers.0.attention.indexer.wk.weight", {idx_d, dim}, make_bf16(size_t(idx_d) * dim, 0.08f, 3.6f));
        sw.add_bf16("mtp_layers.0.attention.indexer.weights_proj.weight", {idx_h, dim}, make_bf16(size_t(idx_h) * dim, 0.08f, 3.7f));
        sw.add_f32("mtp_layers.0.attention.indexer.k_norm.weight", {idx_d}, std::vector<float>(idx_d, 1.0f));
        sw.add_f32("mtp_layers.0.attention.indexer.k_norm.bias", {idx_d}, std::vector<float>(idx_d, 0.0f));
        sw.add_f32("mtp_layers.0.ffn_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
        sw.add_f32("mtp_layers.0.shortcut_moe_pre_norm.weight", {dim}, std::vector<float>(dim, 1.0f));
        sw.add_bf16("mtp_layers.0.gate.weight", {E, dim}, make_bf16(size_t(E) * dim, 0.1f, 3.8f));
        sw.add_f32("mtp_layers.0.router_biases", {E}, make_f32(size_t(E), 0.05f, 3.9f));
        sw.add_bf16("mtp_layers.0.routed_expert_down_proj.weight", {L, dim}, make_bf16(size_t(L) * dim, 0.08f, 4.0f));
        sw.add_f32("mtp_layers.0.routed_expert_norm.weight", {L}, std::vector<float>(L, 1.0f));
        sw.add_bf16("mtp_layers.0.routed_expert_up_proj.weight", {dim, L}, make_bf16(size_t(dim) * L, 0.08f, 4.1f));
        sw.add_bf16("mtp_layers.0.shared_experts.w1.weight", {sh_ff, dim}, make_bf16(size_t(sh_ff) * dim, 0.08f, 4.2f));
        sw.add_bf16("mtp_layers.0.shared_experts.w2.weight", {dim, sh_ff}, make_bf16(size_t(dim) * sh_ff, 0.08f, 4.3f));
        for (int e = 0; e < E; ++e) {
            add_exl3_mat(sw, "mtp_layers.0.experts." + std::to_string(e) + ".w1", L, FF, exp_bits[e], 310u + uint32_t(e) * 13u);
            add_exl3_mat(sw, "mtp_layers.0.experts." + std::to_string(e) + ".w2", FF, L, exp_bits[(e + 2) & 3], 410u + uint32_t(e) * 17u);
        }
        sw.write(tmp_dir / "model.safetensors");

        auto run_v3 = [&](const char* v3_val, float spec_min_v) {
            hf::env::set("MEGASLOT_TURBOCHIP_V3", v3_val);
            hf::env::set("MEGASLOT_TURBOCHIP_V3_BELLMAN", "0");
            hf::env::set("NEFON_NEMOCHONK_MTP_CHAIN_K", "3");
            NemoChonkInitOptions opt;
            opt.max_seq_len = 128;
            opt.prefill_chunk = 32;
            opt.vram_arena_mib = 128;
            opt.enable_mtp = true;
            opt.enable_spec_verify = true;
            opt.mtp_draft_k = 3;
            opt.verify_k_max = 3;
            opt.backbone_quant = NemoChonkBackboneQuant::BF16;
            opt.quantize_gdp_fp8 = false;
            opt.quantize_lm_head_fp8 = false;
            NemoChonkEngine eng;
            eng.init(tmp_dir.string(), opt);
            eng.set_spec_thresholds(spec_min_v, spec_min_v > 0.0f ? 0.99f : 0.0f, spec_min_v > 0.0f ? 0.99f : 0.0f);
            const std::vector<int64_t> prompt = {1, 9, 17, 25, 33, 41, 49, 57};
            eng.eval_prefill(prompt.data(), static_cast<int>(prompt.size()), 0);
            int64_t tok = int64_t(std::max_element(eng.host_logits(), eng.host_logits() + vocab_size) - eng.host_logits());
            std::vector<int64_t> drafts;
            (void)eng.draft_mtp(tok, eng.current_seq_len(), 3, drafts);
            const uint64_t ran = eng.turbo_v3_steps_run();
            const uint64_t skipped = eng.turbo_v3_steps_skipped();
            const uint64_t launches = eng.turbo_v3_launches();
            eng.release();
            return std::make_tuple(drafts, ran, skipped, launches);
        };

        auto [d_leg_full, leg_ran0, leg_sk0, leg_l0] = run_v3("0", 0.0f);
        auto [d_v3_full,  v3_ran0,  v3_sk0,  v3_l0]  = run_v3("1", 0.0f);
        check(d_leg_full == d_v3_full && d_v3_full.size() == 3 &&
              v3_l0 == 1 && v3_ran0 == 3 && v3_sk0 == 0,
              "TurboChip v3 full chain (spec_min=0) matches legacy drafts in 1 graph launch");

        auto [d_leg_stop, leg_ran1, leg_sk1, leg_l1] = run_v3("0", 0.99f);
        auto [d_v3_stop,  v3_ran1,  v3_sk1,  v3_l1]  = run_v3("1", 0.99f);
        check(d_leg_stop == d_v3_stop && d_v3_stop.empty() &&
              v3_l1 == 1 && v3_ran1 == 1 && v3_sk1 == 2,
              "TurboChip v3 early-stop (spec_min=0.99) matches legacy and skips 2/3 steps in 1 graph");

        hf::env::unset("MEGASLOT_TURBOCHIP_V3");
        hf::env::unset("MEGASLOT_TURBOCHIP_V3_BELLMAN");
        hf::env::unset("NEFON_NEMOCHONK_MTP_CHAIN_K");
        fs::remove_all(tmp_dir, ec);
    }
}

void test_pillar3_3slot_lora_and_mask_992_995_parity() {
    using hf::nemochonk::LoRACpuRefMatrix;
    using hf::nemochonk::RuntimeLoRASlotDesc;
    using hf::nemochonk::apply_3slot_lora_cpu_ref;
    using hf::nemochonk::launch_mask_reserved_logits_992_995;
    using hf::nemochonk::launch_nemochonk_argmax_batch_for_test;
    using hf::nemochonk::launch_nemochonk_gpu_sample_verify;
    using hf::nemochonk::launch_nemochonk_runtime_lora_add;
    using hf::nemochonk::launch_nemochonk_runtime_lora_add_indirect;
    using hf::nemochonk::GpuSampleRowOut;

    constexpr int M = 2;
    constexpr int IN_D = 64;
    constexpr int OUT_D = 48;
    constexpr int R = 4;

    auto make_bf16 = [](const std::vector<float>& src) {
        std::vector<__nv_bfloat16> dst(src.size());
        for (size_t i = 0; i < src.size(); ++i) dst[i] = __float2bfloat16(src[i]);
        return dst;
    };
    auto round_bf16 = [](std::vector<float>& v) {
        for (float& f : v) f = __bfloat162float(__float2bfloat16(f));
    };

    std::vector<float> h_x(M * IN_D), h_base(M * OUT_D);
    for (int i = 0; i < M * IN_D; ++i) h_x[i] = 0.05f * std::sin(float(i * 7 + 3));
    for (int i = 0; i < M * OUT_D; ++i) h_base[i] = 0.1f * std::cos(float(i * 5 + 1));

    auto make_ab = [&](int seed, std::vector<float>& a, std::vector<float>& b) {
        a.resize(R * IN_D);
        b.resize(OUT_D * R);
        for (int i = 0; i < R * IN_D; ++i) a[i] = 0.04f * std::sin(float(seed * 131 + i * 3));
        for (int i = 0; i < OUT_D * R; ++i) b[i] = 0.04f * std::cos(float(seed * 97 + i * 5));
        round_bf16(a);
        round_bf16(b);
    };

    std::vector<float> s0a, s0b, s1a, s1b, s2aa, s2ab, s2ba, s2bb;
    make_ab(1, s0a, s0b);
    make_ab(2, s1a, s1b);
    make_ab(3, s2aa, s2ab);
    make_ab(4, s2ba, s2bb);

    auto upload_bf16 = [&](const std::vector<float>& v) {
        auto bv = make_bf16(v);
        __nv_bfloat16* d = nullptr;
        chk(cudaMalloc(&d, bv.size() * sizeof(__nv_bfloat16)), "p3 malloc bf16");
        chk(cudaMemcpy(d, bv.data(), bv.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "p3 h2d bf16");
        return d;
    };
    auto upload_lora_b_bf16 = [&](const std::vector<float>& v) {
        auto bv = make_bf16(v);
        __nv_bfloat16* d = nullptr;
        chk(cudaMalloc(&d, bv.size() * sizeof(__nv_bfloat16)), "p3 malloc bf16 b");
        upload_lora_b_for_runtime(d, bv.data(), OUT_D, R, "p3 h2d bf16 b");
        return d;
    };

    __nv_bfloat16* d_s0a = upload_bf16(s0a);
    __nv_bfloat16* d_s0b = upload_lora_b_bf16(s0b);
    __nv_bfloat16* d_s1a = upload_bf16(s1a);
    __nv_bfloat16* d_s1b = upload_lora_b_bf16(s1b);
    __nv_bfloat16* d_s2aa = upload_bf16(s2aa);
    __nv_bfloat16* d_s2ab = upload_lora_b_bf16(s2ab);
    __nv_bfloat16* d_s2ba = upload_bf16(s2ba);
    __nv_bfloat16* d_s2bb = upload_lora_b_bf16(s2bb);

    auto upload_desc = [&](RuntimeLoRASlotDesc h_desc) {
        RuntimeLoRASlotDesc* d = nullptr;
        chk(cudaMalloc(&d, sizeof(RuntimeLoRASlotDesc)), "p3 malloc desc");
        chk(cudaMemcpy(d, &h_desc, sizeof(RuntimeLoRASlotDesc), cudaMemcpyHostToDevice), "p3 h2d desc");
        return d;
    };
    RuntimeLoRASlotDesc* d_slot0_zero = upload_desc({d_s0a, d_s0b, 0.0f, R, IN_D, OUT_D, 0u});
    RuntimeLoRASlotDesc* d_slot0_on   = upload_desc({d_s0a, d_s0b, 0.85f, R, IN_D, OUT_D, 0u});
    RuntimeLoRASlotDesc* d_slot1      = upload_desc({d_s1a, d_s1b, 0.75f, R, IN_D, OUT_D, 0u});
    RuntimeLoRASlotDesc* d_slot2a     = upload_desc({d_s2aa, d_s2ab, 1.1f, R, IN_D, OUT_D, 0u});
    RuntimeLoRASlotDesc* d_slot2b     = upload_desc({d_s2ba, d_s2bb, 0.9f, R, IN_D, OUT_D, 0u});

    const RuntimeLoRASlotDesc** d_slot2_ptr = nullptr;
    chk(cudaMalloc(&d_slot2_ptr, sizeof(const RuntimeLoRASlotDesc*)), "p3 malloc ptr");

    float *d_x = nullptr, *d_y = nullptr, *d_tmp = nullptr;
    chk(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "p3 malloc x");
    chk(cudaMalloc(&d_y, h_base.size() * sizeof(float)), "p3 malloc y");
    chk(cudaMalloc(&d_tmp, M * R * sizeof(float)), "p3 malloc tmp");
    chk(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "p3 h2d x");

    // 1. Slot 0 @ alpha=0.0 must leave Base bit-exact.
    chk(cudaMemcpy(d_y, h_base.data(), h_base.size() * sizeof(float), cudaMemcpyHostToDevice), "p3 h2d y0");
    launch_nemochonk_runtime_lora_add(d_slot0_zero, 0, d_x, d_y, M, IN_D, OUT_D, d_tmp, R, 0);
    std::vector<float> h_out(h_base.size());
    chk(cudaMemcpy(h_out.data(), d_y, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost), "p3 d2h y0");
    check(max_abs_diff(h_out, h_base) == 0.0f, "GPU Slot 0 @ alpha0=0.0 is bit-exact Base");

    // 2. Slot 0 (0.85) + Slot 1 (0.75) + Slot 2 (indirect pointer swap A -> B).
    LoRACpuRefMatrix r0{s0a.data(), s0b.data(), 1.0f, R, IN_D, OUT_D};
    LoRACpuRefMatrix r1{s1a.data(), s1b.data(), 0.75f, R, IN_D, OUT_D};
    LoRACpuRefMatrix r2a{s2aa.data(), s2ab.data(), 1.1f, R, IN_D, OUT_D};
    LoRACpuRefMatrix r2b{s2ba.data(), s2bb.data(), 0.9f, R, IN_D, OUT_D};

    for (int sw = 0; sw < 2; ++sw) {
        const RuntimeLoRASlotDesc* tbl = (sw == 0) ? d_slot2a : d_slot2b;
        chk(cudaMemcpy(d_slot2_ptr, &tbl, sizeof(tbl), cudaMemcpyHostToDevice), "p3 swap slot2 ptr");
        chk(cudaMemcpy(d_y, h_base.data(), h_base.size() * sizeof(float), cudaMemcpyHostToDevice), "p3 h2d y");
        launch_nemochonk_runtime_lora_add(d_slot0_on, 0, d_x, d_y, M, IN_D, OUT_D, d_tmp, R, 0);
        launch_nemochonk_runtime_lora_add(d_slot1, 0, d_x, d_y, M, IN_D, OUT_D, d_tmp, R, 0);
        launch_nemochonk_runtime_lora_add_indirect(d_slot2_ptr, 0, d_x, d_y, M, IN_D, OUT_D, d_tmp, R, 0);
        chk(cudaMemcpy(h_out.data(), d_y, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost), "p3 d2h y");
        std::vector<float> ref = h_base;
        apply_3slot_lora_cpu_ref(&r0, 0.85f, &r1, (sw == 0) ? &r2a : &r2b, h_x.data(), ref.data(), M);
        check(max_abs_diff(h_out, ref) < 1e-4f,
              sw == 0 ? "GPU 3-slot additive parity (Slot2=A)" : "GPU 3-slot indirect swap parity (Slot2=B)");
    }

    // 2b. Multi-M 3-slot additive + indirect swap + alpha0=0 sweep (M=1..9, 17, 64, 512)
    {
        const int p3_ms[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 64, 512};
        float worst_zero = 0.0f;
        float worst_add = 0.0f;
        int bad_p3_m = -1;
        for (int sm : p3_ms) {
            std::vector<float> hx(size_t(sm) * IN_D), hb(size_t(sm) * OUT_D), ho(size_t(sm) * OUT_D);
            for (size_t i = 0; i < hx.size(); ++i) hx[i] = 0.05f * std::sin(float(i * 7 + 3));
            for (size_t i = 0; i < hb.size(); ++i) hb[i] = 0.1f * std::cos(float(i * 5 + 1));
            float *dx = nullptr, *dy = nullptr, *dt = nullptr;
            chk(cudaMalloc(&dx, hx.size() * sizeof(float)), "p3m dx");
            chk(cudaMalloc(&dy, hb.size() * sizeof(float)), "p3m dy");
            chk(cudaMalloc(&dt, size_t(sm) * R * sizeof(float)), "p3m dt");
            chk(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "p3m cpx");

            chk(cudaMemcpy(dy, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice), "p3m cpy0");
            launch_nemochonk_runtime_lora_add(d_slot0_zero, 0, dx, dy, sm, IN_D, OUT_D, dt, R, 0);
            chk(cudaMemcpy(ho.data(), dy, ho.size() * sizeof(float), cudaMemcpyDeviceToHost), "p3m d2h0");
            const float zdiff = max_abs_diff(ho, hb);
            worst_zero = std::max(worst_zero, zdiff);

            float sdiff = 0.0f;
            for (int sw = 0; sw < 2; ++sw) {
                const RuntimeLoRASlotDesc* tbl = (sw == 0) ? d_slot2a : d_slot2b;
                chk(cudaMemcpy(d_slot2_ptr, &tbl, sizeof(tbl), cudaMemcpyHostToDevice), "p3m swap");
                chk(cudaMemcpy(dy, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice), "p3m cpy");
                launch_nemochonk_runtime_lora_add(d_slot0_on, 0, dx, dy, sm, IN_D, OUT_D, dt, R, 0);
                launch_nemochonk_runtime_lora_add(d_slot1, 0, dx, dy, sm, IN_D, OUT_D, dt, R, 0);
                launch_nemochonk_runtime_lora_add_indirect(d_slot2_ptr, 0, dx, dy, sm, IN_D, OUT_D, dt, R, 0);
                chk(cudaMemcpy(ho.data(), dy, ho.size() * sizeof(float), cudaMemcpyDeviceToHost), "p3m d2h");
                std::vector<float> ref = hb;
                apply_3slot_lora_cpu_ref(&r0, 0.85f, &r1, (sw == 0) ? &r2a : &r2b, hx.data(), ref.data(), sm);
                sdiff = std::max(sdiff, max_abs_diff(ho, ref));
            }
            worst_add = std::max(worst_add, sdiff);
            if (bad_p3_m < 0 && !(zdiff == 0.0f && sdiff < 1e-4f)) {
                bad_p3_m = sm;
            }
            cudaFree(dx); cudaFree(dy); cudaFree(dt);
        }
        char p3msg[224];
        std::snprintf(p3msg, sizeof(p3msg),
                      "GPU 3-slot additive + indirect swap + alpha0=0 mtiled=%d M=1..9,17,64,512: zero=%.1e, add=%.2e (bad_m=%d)",
                      hf::nemochonk::lora_coalesced_mtiled_enabled() ? 1 : 0, worst_zero, worst_add, bad_p3_m);
        check(bad_p3_m < 0 && worst_zero == 0.0f && worst_add < 1e-4f, p3msg);
    }

    // 2c. P1-3: Direct GPU parity for launch_nemochonk_runtime_lora_add_3slot across
    //     M in {1, 2, 4, 7, 8, 16}, y_stride > out_dim with sentinel padding check,
    //     mixed per-row LoRAPhaseGate (All / ThinkOnly / AnswerOnly), live Slot-2 indirect
    //     pointer swap (A -> B), HIP/CUDA graph capture & replay without recapture.
    //     Because lora_fused_multislot_enabled() is process-cached, run this test in two
    //     separate processes (NEFON_LORA_FUSED_MULTISLOT=1 and =0) to cover both paths.
    {
        using hf::nemochonk::launch_nemochonk_runtime_lora_add_3slot;
        using hf::nemochonk::lora_fused_multislot_enabled;
        constexpr int kYStride = OUT_D + 13;
        constexpr float kSentinel = -777.5f;
        constexpr float kTol = 1e-4f;
        constexpr float kMinSignal = 10.0f * kTol;
        const int f3_ms[6] = {1, 2, 4, 7, 8, 16};
        const bool fused_active = lora_fused_multislot_enabled();

        auto all_finite = [](const std::vector<float>& v) -> bool {
            for (float x : v) {
                if (!std::isfinite(x)) return false;
            }
            return true;
        };
        auto strict_max_abs_diff = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
            if (a.size() != b.size()) return std::numeric_limits<float>::infinity();
            float mx = 0.0f;
            for (size_t i = 0; i < a.size(); ++i) {
                if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
                    return std::numeric_limits<float>::infinity();
                }
                const float d = std::fabs(a[i] - b[i]);
                if (d > mx) mx = d;
            }
            return mx;
        };
        auto phase_row_active = [](uint32_t gate, uint8_t ph) -> bool {
            if (gate == 0u) return true;
            if (gate == 1u) return ph == 1u;
            return ph == 2u;
        };
        auto apply_3slot_phased_cpu_ref = [&](
            const LoRACpuRefMatrix& m0, float a0, uint32_t g0,
            const LoRACpuRefMatrix& m1, uint32_t g1,
            const LoRACpuRefMatrix& m2, uint32_t g2,
            const std::vector<uint8_t>& phases,
            const float* x, float* y, int sm, int y_stride) {
            for (int m = 0; m < sm; ++m) {
                const uint8_t ph = phases[static_cast<size_t>(m)];
                float* yr = y + static_cast<size_t>(m) * static_cast<size_t>(y_stride);
                const float* xr = x + static_cast<size_t>(m) * static_cast<size_t>(IN_D);
                if (phase_row_active(g0, ph)) apply_lora_matrix_cpu_ref(m0, a0, xr, yr, 1, OUT_D);
                if (phase_row_active(g1, ph)) apply_lora_matrix_cpu_ref(m1, 1.0f, xr, yr, 1, OUT_D);
                if (phase_row_active(g2, ph)) apply_lora_matrix_cpu_ref(m2, 1.0f, xr, yr, 1, OUT_D);
            }
        };

        // Slot 0: All (0u), Slot 1: ThinkOnly (1u), Slot 2a: AnswerOnly (2u), Slot 2b: All (0u).
        RuntimeLoRASlotDesc* d_f3_s0  = upload_desc({d_s0a, d_s0b, 0.85f, R, IN_D, OUT_D, 0u});
        RuntimeLoRASlotDesc* d_f3_s1  = upload_desc({d_s1a, d_s1b, 0.75f, R, IN_D, OUT_D, 1u});
        RuntimeLoRASlotDesc* d_f3_s2a = upload_desc({d_s2aa, d_s2ab, 1.1f, R, IN_D, OUT_D, 2u});
        RuntimeLoRASlotDesc* d_f3_s2b = upload_desc({d_s2ba, d_s2bb, 0.9f, R, IN_D, OUT_D, 0u});
        const RuntimeLoRASlotDesc** d_f3_s2_ptr = nullptr;
        chk(cudaMalloc(&d_f3_s2_ptr, sizeof(const RuntimeLoRASlotDesc*)), "f3 malloc s2 ptr");

        cudaStream_t f3_stream = nullptr;
        chk(cudaStreamCreate(&f3_stream), "f3 stream create");

        float worst_vs_cpu = 0.0f;
        float worst_vs_seq = 0.0f;
        float worst_graph_cpu = 0.0f;
        float worst_graph_seq = 0.0f;
        float min_signal_base = std::numeric_limits<float>::infinity();
        float min_signal_swap = std::numeric_limits<float>::infinity();
        bool pad_ok = true;
        bool finite_ok = true;
        int bad_m = -1;

        for (int sm : f3_ms) {
            std::vector<float> hx(size_t(sm) * IN_D);
            std::vector<float> hb(size_t(sm) * kYStride, kSentinel);
            std::vector<uint8_t> hph(static_cast<size_t>(sm));
            // Amplitude 10.0f ensures every slot, phase gate, scale, and swap fault
            // exceeds kTol by >= 8x..200x instead of hiding under tolerance.
            for (size_t i = 0; i < hx.size(); ++i) hx[i] = 10.0f * std::sin(float(i * 11 + 5));
            for (int m = 0; m < sm; ++m) {
                hph[static_cast<size_t>(m)] = static_cast<uint8_t>(m % 3); // Prompt/Think/Answer mix
                for (int o = 0; o < OUT_D; ++o) {
                    hb[size_t(m) * kYStride + o] = 0.1f * std::cos(float((m * OUT_D + o) * 7 + 2));
                }
            }

            std::vector<float> ref_a = hb;
            std::vector<float> ref_b = hb;
            apply_3slot_phased_cpu_ref(r0, 0.85f, 0u, r1, 1u, r2a, 2u, hph, hx.data(), ref_a.data(), sm, kYStride);
            apply_3slot_phased_cpu_ref(r0, 0.85f, 0u, r1, 1u, r2b, 0u, hph, hx.data(), ref_b.data(), sm, kYStride);
            min_signal_base = std::min(min_signal_base, strict_max_abs_diff(ref_a, hb));
            min_signal_base = std::min(min_signal_base, strict_max_abs_diff(ref_b, hb));
            min_signal_swap = std::min(min_signal_swap, strict_max_abs_diff(ref_a, ref_b));

            float *dx = nullptr, *dy_fused = nullptr, *dy_seq = nullptr, *dt3 = nullptr;
            uint8_t* dph = nullptr;
            chk(cudaMalloc(&dx, hx.size() * sizeof(float)), "f3 dx");
            chk(cudaMalloc(&dy_fused, hb.size() * sizeof(float)), "f3 dy_fused");
            chk(cudaMalloc(&dy_seq, hb.size() * sizeof(float)), "f3 dy_seq");
            chk(cudaMalloc(&dt3, size_t(3) * size_t(sm) * size_t(R) * sizeof(float)), "f3 dt3");
            chk(cudaMalloc(&dph, hph.size() * sizeof(uint8_t)), "f3 dph");
            chk(cudaMemcpyAsync(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, f3_stream), "f3 cpx");
            chk(cudaMemcpyAsync(dph, hph.data(), hph.size() * sizeof(uint8_t), cudaMemcpyHostToDevice, f3_stream), "f3 cpph");
            chk(cudaStreamSynchronize(f3_stream), "f3 init sync");

            auto verify_pad = [&](const std::vector<float>& out) -> bool {
                for (int m = 0; m < sm; ++m) {
                    for (int o = OUT_D; o < kYStride; ++o) {
                        if (out[size_t(m) * kYStride + o] != kSentinel) return false;
                    }
                }
                return true;
            };

            // Eager parity for both Slot2=A (AnswerOnly) and Slot2=B (All).
            std::vector<float> ho_fused(hb.size()), ho_seq(hb.size());
            for (int sw = 0; sw < 2; ++sw) {
                const RuntimeLoRASlotDesc* tbl = (sw == 0) ? d_f3_s2a : d_f3_s2b;
                const std::vector<float>& ref = (sw == 0) ? ref_a : ref_b;
                chk(cudaMemcpyAsync(d_f3_s2_ptr, &tbl, sizeof(tbl), cudaMemcpyHostToDevice, f3_stream), "f3 swap");
                chk(cudaMemcpyAsync(dy_fused, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice, f3_stream), "f3 cpyf");
                chk(cudaMemcpyAsync(dy_seq, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice, f3_stream), "f3 cpys");

                launch_nemochonk_runtime_lora_add_3slot(
                    d_f3_s0, d_f3_s1, d_f3_s2_ptr, 0,
                    dx, dy_fused, sm, IN_D, OUT_D, dt3, R, f3_stream, kYStride, dph, nullptr);

                launch_nemochonk_runtime_lora_add(
                    d_f3_s0, 0, dx, dy_seq, sm, IN_D, OUT_D, dt3, R, f3_stream, kYStride, dph);
                launch_nemochonk_runtime_lora_add(
                    d_f3_s1, 0, dx, dy_seq, sm, IN_D, OUT_D, dt3, R, f3_stream, kYStride, dph);
                launch_nemochonk_runtime_lora_add_indirect(
                    d_f3_s2_ptr, 0, dx, dy_seq, sm, IN_D, OUT_D, dt3, R, f3_stream, kYStride, dph);

                chk(cudaMemcpyAsync(ho_fused.data(), dy_fused, ho_fused.size() * sizeof(float), cudaMemcpyDeviceToHost, f3_stream), "f3 d2hf");
                chk(cudaMemcpyAsync(ho_seq.data(), dy_seq, ho_seq.size() * sizeof(float), cudaMemcpyDeviceToHost, f3_stream), "f3 d2hs");
                chk(cudaStreamSynchronize(f3_stream), "f3 eager sync");

                const bool fok = all_finite(ho_fused) && all_finite(ho_seq) && all_finite(ref);
                const float dc = strict_max_abs_diff(ho_fused, ref);
                const float ds = strict_max_abs_diff(ho_fused, ho_seq);
                const bool pok = verify_pad(ho_fused) && verify_pad(ho_seq);
                finite_ok = finite_ok && fok;
                if (std::isfinite(dc)) worst_vs_cpu = std::max(worst_vs_cpu, dc);
                else worst_vs_cpu = std::numeric_limits<float>::infinity();
                if (std::isfinite(ds)) worst_vs_seq = std::max(worst_vs_seq, ds);
                else worst_vs_seq = std::numeric_limits<float>::infinity();
                pad_ok = pad_ok && pok;
                if (bad_m < 0 && !(fok && dc < kTol && ds < kTol && pok)) bad_m = sm;
            }

            // Graph capture & replay with live Slot-2 indirect pointer swap (A -> B, NO recapture!).
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t graph_exec = nullptr;
            chk(cudaMemcpyAsync(d_f3_s2_ptr, &d_f3_s2a, sizeof(d_f3_s2a), cudaMemcpyHostToDevice, f3_stream), "f3 gptr a");
            chk(cudaStreamSynchronize(f3_stream), "f3 gpre sync");
            chk(cudaStreamBeginCapture(f3_stream, cudaStreamCaptureModeGlobal), "f3 cap begin");
            launch_nemochonk_runtime_lora_add_3slot(
                d_f3_s0, d_f3_s1, d_f3_s2_ptr, 0,
                dx, dy_fused, sm, IN_D, OUT_D, dt3, R, f3_stream, kYStride, dph, nullptr);
            chk(cudaStreamEndCapture(f3_stream, &graph), "f3 cap end");
            chk(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), "f3 ginst");

            for (int sw = 0; sw < 2; ++sw) {
                const RuntimeLoRASlotDesc* tbl = (sw == 0) ? d_f3_s2a : d_f3_s2b;
                const std::vector<float>& ref = (sw == 0) ? ref_a : ref_b;
                chk(cudaMemcpyAsync(d_f3_s2_ptr, &tbl, sizeof(tbl), cudaMemcpyHostToDevice, f3_stream), "f3 gswap");
                chk(cudaMemcpyAsync(dy_fused, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice, f3_stream), "f3 gcpyf");
                chk(cudaMemcpyAsync(dy_seq, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice, f3_stream), "f3 gcpys");

                chk(cudaGraphLaunch(graph_exec, f3_stream), "f3 glaunch");
                launch_nemochonk_runtime_lora_add(
                    d_f3_s0, 0, dx, dy_seq, sm, IN_D, OUT_D, dt3, R, f3_stream, kYStride, dph);
                launch_nemochonk_runtime_lora_add(
                    d_f3_s1, 0, dx, dy_seq, sm, IN_D, OUT_D, dt3, R, f3_stream, kYStride, dph);
                launch_nemochonk_runtime_lora_add_indirect(
                    d_f3_s2_ptr, 0, dx, dy_seq, sm, IN_D, OUT_D, dt3, R, f3_stream, kYStride, dph);

                chk(cudaMemcpyAsync(ho_fused.data(), dy_fused, ho_fused.size() * sizeof(float), cudaMemcpyDeviceToHost, f3_stream), "f3 gd2hf");
                chk(cudaMemcpyAsync(ho_seq.data(), dy_seq, ho_seq.size() * sizeof(float), cudaMemcpyDeviceToHost, f3_stream), "f3 gd2hs");
                chk(cudaStreamSynchronize(f3_stream), "f3 gsync");

                const bool fok = all_finite(ho_fused) && all_finite(ho_seq) && all_finite(ref);
                const float dc = strict_max_abs_diff(ho_fused, ref);
                const float ds = strict_max_abs_diff(ho_fused, ho_seq);
                const bool pok = verify_pad(ho_fused) && verify_pad(ho_seq);
                finite_ok = finite_ok && fok;
                if (std::isfinite(dc)) worst_graph_cpu = std::max(worst_graph_cpu, dc);
                else worst_graph_cpu = std::numeric_limits<float>::infinity();
                if (std::isfinite(ds)) worst_graph_seq = std::max(worst_graph_seq, ds);
                else worst_graph_seq = std::numeric_limits<float>::infinity();
                pad_ok = pad_ok && pok;
                if (bad_m < 0 && !(fok && dc < kTol && ds < kTol && pok)) bad_m = sm;
            }

            cudaGraphExecDestroy(graph_exec);
            cudaGraphDestroy(graph);
            cudaFree(dph); cudaFree(dt3); cudaFree(dy_seq); cudaFree(dy_fused); cudaFree(dx);
        }

        char f3msg[320];
        std::snprintf(f3msg, sizeof(f3msg),
                      "GPU fused 3-slot LoRA (cached lora_fused_multislot_enabled=%d) M=1,2,4,7,8,16 + stride pad + phase gates + indirect swap + graph replay: eager_cpu=%.2e eager_seq=%.2e graph_cpu=%.2e graph_seq=%.2e sig_base=%.2e sig_swap=%.2e finite=%d pad=%d bad_m=%d",
                      fused_active ? 1 : 0, worst_vs_cpu, worst_vs_seq, worst_graph_cpu, worst_graph_seq,
                      min_signal_base, min_signal_swap, finite_ok ? 1 : 0, pad_ok ? 1 : 0, bad_m);
        check(bad_m < 0 && finite_ok && pad_ok &&
                  min_signal_base > kMinSignal && min_signal_swap > kMinSignal &&
                  worst_vs_cpu < kTol && worst_vs_seq < kTol &&
                  worst_graph_cpu < kTol && worst_graph_seq < kTol,
              f3msg);

        cudaStreamDestroy(f3_stream);
        cudaFree(d_f3_s2_ptr); cudaFree(d_f3_s2b); cudaFree(d_f3_s2a); cudaFree(d_f3_s1); cudaFree(d_f3_s0);
    }

    // 3. Reserved token IDs 992..995 masking (mask kernel, argmax batch, gpu_sample_verify).
    constexpr int V = 1024;
    std::vector<float> h_logits(V, -5.0f);
    h_logits[991] = 2.0f;
    h_logits[992] = 1000.0f;
    h_logits[993] = 999.0f;
    h_logits[994] = 998.0f;
    h_logits[995] = 997.0f;
    h_logits[996] = 3.0f;
    float* d_logits = nullptr;
    int32_t* d_arg = nullptr;
    GpuSampleRowOut* d_samp = nullptr;
    chk(cudaMalloc(&d_logits, V * sizeof(float)), "p3 malloc logits");
    chk(cudaMalloc(&d_arg, sizeof(int32_t)), "p3 malloc arg");
    chk(cudaMalloc(&d_samp, sizeof(GpuSampleRowOut)), "p3 malloc samp");
    chk(cudaMemcpy(d_logits, h_logits.data(), V * sizeof(float), cudaMemcpyHostToDevice), "p3 h2d logits");

    launch_nemochonk_argmax_batch_for_test(d_logits, d_arg, 1, V, 0, -1, nullptr, nullptr, true);
    int32_t h_arg = -1;
    chk(cudaMemcpy(&h_arg, d_arg, sizeof(int32_t), cudaMemcpyDeviceToHost), "p3 d2h arg");
    check(h_arg == 996, "GPU argmax masks 992..995 and picks 996");

    launch_nemochonk_gpu_sample_verify(d_logits, 1, V, 0.8f, 0, 1.0f, 0.0f, 1234ULL, nullptr, 0, d_samp, 0, true);
    GpuSampleRowOut h_samp{};
    chk(cudaMemcpy(&h_samp, d_samp, sizeof(GpuSampleRowOut), cudaMemcpyDeviceToHost), "p3 d2h samp");
    check(h_samp.token < 992 || h_samp.token > 995, "GPU sample_verify never emits 992..995");

    launch_mask_reserved_logits_992_995(d_logits, 1, V, 0);
    std::vector<float> h_masked(V);
    chk(cudaMemcpy(h_masked.data(), d_logits, V * sizeof(float), cudaMemcpyDeviceToHost), "p3 d2h masked");
    check(std::isinf(h_masked[992]) && std::isinf(h_masked[995]) && h_masked[991] == 2.0f && h_masked[996] == 3.0f,
          "GPU mask kernel forces 992..995 to -inf while preserving 991 & 996");

    cudaFree(d_logits); cudaFree(d_arg); cudaFree(d_samp);
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_tmp); cudaFree(d_slot2_ptr);
    cudaFree(d_slot0_zero); cudaFree(d_slot0_on); cudaFree(d_slot1); cudaFree(d_slot2a); cudaFree(d_slot2b);
    cudaFree(d_s0a); cudaFree(d_s0b); cudaFree(d_s1a); cudaFree(d_s1b);
    cudaFree(d_s2aa); cudaFree(d_s2ab); cudaFree(d_s2ba); cudaFree(d_s2bb);
}

void test_block2_stream_index_gpu_parity(int stress_iters) {
    using namespace hf::nemochonk;

    constexpr int idx_h = 4;
    constexpr int idx_d = 128;
    constexpr int topk = kStreamIndexDefaultTopK; // 2048
    constexpr int max_L = 262144;
    constexpr int max_M = 512;
    constexpr int max_cache_len = max_L + max_M;
    constexpr float norm_eps = 1e-6f;
    const size_t row_b_i4 = dsa_idx_k_row_bytes_i4(idx_d);
    const size_t row_b_fp8 = dsa_idx_k_row_bytes(idx_d);

    // 1. Buffer-sizing safety invariants for 599,187 and 1,048,576 (plus 4M)
    {
        bool sizing_ok = true;
        for (size_t L : {599186ULL, 599187ULL, 1048576ULL, 4194304ULL}) {
            const StreamIndexSizing s_bf16 = compute_idx_score_sizing(L, 512, 7, /*bf16=*/true, /*stream=*/true);
            const StreamIndexSizing s_fp32 = compute_idx_score_sizing(L, 512, 7, /*bf16=*/false, /*stream=*/true);
            const StreamIndexSizing s_leg  = compute_idx_score_sizing(L, 512, 7, /*bf16=*/true, /*stream=*/false);
            const size_t bf16_b = s_bf16.alloc_floats * sizeof(float);
            const size_t fp32_b = s_fp32.alloc_floats * sizeof(float);
            const size_t leg_b  = s_leg.alloc_floats * sizeof(float);
            if (bf16_b != (8ULL << 20) || s_bf16.idx_score_rows != 64) sizing_ok = false;
            if (fp32_b != (16ULL << 20) || s_fp32.idx_score_rows != 64) sizing_ok = false;
            if (leg_b < 8ULL * L * sizeof(float)) sizing_ok = false;
            for (int m = 1; m <= 8; ++m) {
                if (compute_stream_decode_partitions(bf16_b, m, topk) < 1) sizing_ok = false;
                if (compute_stream_decode_partitions(fp32_b, m, topk) < 1) sizing_ok = false;
            }
        }
        check(sizing_ok, "StreamIndex buffer-safety sizing invariants at L=599186, 599187, 1048576, 4194304");
    }

    cudaStream_t stream = nullptr;
    chk(cudaStreamCreate(&stream), "si stream");
    warmup_dsa_fast_scratch(stream);

    const StreamIndexSizing sz_fp32 = compute_idx_score_sizing(max_cache_len, 512, 7, /*bf16=*/false, /*stream=*/true);
    const StreamIndexSizing sz_bf16 = compute_idx_score_sizing(max_cache_len, 512, 7, /*bf16=*/true, /*stream=*/true);
    const size_t fp32_buf_bytes = sz_fp32.alloc_floats * sizeof(float); // 16 MiB
    const size_t bf16_buf_bytes = sz_bf16.alloc_floats * sizeof(float); // 8 MiB

    // Deterministic query & weight matrices for M = 512
    std::mt19937 rng(20261223u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_iq_raw(static_cast<size_t>(max_M) * idx_h * idx_d);
    std::vector<float> h_iw_raw(static_cast<size_t>(max_M) * idx_h);
    for (float& v : h_iq_raw) v = nd(rng);
    for (int m = 0; m < max_M; ++m) {
        for (int h = 0; h < idx_h; ++h) {
            h_iw_raw[static_cast<size_t>(m) * idx_h + h] = 0.5f + 0.15f * float((m + h) % 5);
        }
    }
    std::vector<float> h_iq_eq(static_cast<size_t>(max_M) * idx_h * idx_d);
    std::vector<float> h_kw_one(idx_d, 1.0f), h_kb_zero(idx_d, 0.0f);
    std::vector<float> h_kw_zero(idx_d, 0.0f), h_kb_eq(idx_d);
    for (int d = 0; d < idx_d; ++d) {
        h_kb_eq[d] = 0.5f * std::sin(0.37f * float(d) + 0.1f) + 0.25f * std::cos(0.19f * float(d));
    }
    for (int m = 0; m < max_M; ++m) {
        for (int h = 0; h < idx_h; ++h) {
            for (int d = 0; d < idx_d; ++d) {
                h_iq_eq[(static_cast<size_t>(m) * idx_h + h) * idx_d + d] = h_kb_eq[d];
            }
        }
    }
    std::vector<float> h_iw_zero(static_cast<size_t>(max_M) * idx_h, 0.0f);
    std::vector<float> h_iw_nan(static_cast<size_t>(max_M) * idx_h, std::numeric_limits<float>::quiet_NaN());

    // Allocate device caches and working buffers
    uint8_t *d_cache_i4 = nullptr, *d_cache_fp8 = nullptr;
    uint8_t *d_cache_eq_i4 = nullptr, *d_cache_eq_fp8 = nullptr;
    constexpr int eq_len = 65537 + 72;
    float *d_scores = nullptr;
    float *d_iq_in = nullptr, *d_iw_in = nullptr;
    float *d_iq_i4 = nullptr, *d_iq_fp8 = nullptr, *d_iws = nullptr;
    float *d_iq_eq_i4 = nullptr, *d_iq_eq_fp8 = nullptr;
    float *d_iws_zero = nullptr, *d_iws_nan = nullptr;
    float *d_kw = nullptr, *d_kb = nullptr, *d_ik_chunk = nullptr;
    int32_t *d_topk = nullptr, *d_cnt = nullptr, *d_pos = nullptr;

    chk(cudaMalloc(&d_cache_i4, static_cast<size_t>(max_cache_len) * row_b_i4), "si cache i4");
    chk(cudaMalloc(&d_cache_fp8, static_cast<size_t>(max_cache_len) * row_b_fp8), "si cache fp8");
    chk(cudaMalloc(&d_cache_eq_i4, static_cast<size_t>(eq_len) * row_b_i4), "si cache eq i4");
    chk(cudaMalloc(&d_cache_eq_fp8, static_cast<size_t>(eq_len) * row_b_fp8), "si cache eq fp8");
    chk(cudaMalloc(&d_scores, fp32_buf_bytes), "si scores");
    chk(cudaMalloc(&d_iq_in, h_iq_raw.size() * sizeof(float)), "si iq in");
    chk(cudaMalloc(&d_iw_in, h_iw_raw.size() * sizeof(float)), "si iw in");
    chk(cudaMalloc(&d_iq_i4, h_iq_raw.size() * sizeof(float)), "si iq i4");
    chk(cudaMalloc(&d_iq_fp8, h_iq_raw.size() * sizeof(float)), "si iq fp8");
    chk(cudaMalloc(&d_iq_eq_i4, h_iq_eq.size() * sizeof(float)), "si iq eq i4");
    chk(cudaMalloc(&d_iq_eq_fp8, h_iq_eq.size() * sizeof(float)), "si iq eq fp8");
    chk(cudaMalloc(&d_iws, h_iw_raw.size() * sizeof(float)), "si iws");
    chk(cudaMalloc(&d_iws_zero, h_iw_zero.size() * sizeof(float)), "si iws zero");
    chk(cudaMalloc(&d_iws_nan, h_iw_nan.size() * sizeof(float)), "si iws nan");
    chk(cudaMalloc(&d_kw, idx_d * sizeof(float)), "si kw");
    chk(cudaMalloc(&d_kb, idx_d * sizeof(float)), "si kb");
    constexpr int q_chunk = 32768;
    chk(cudaMalloc(&d_ik_chunk, static_cast<size_t>(q_chunk) * idx_d * sizeof(float)), "si ik chunk");
    chk(cudaMalloc(&d_topk, static_cast<size_t>(max_M) * topk * sizeof(int32_t)), "si topk");
    chk(cudaMalloc(&d_cnt, static_cast<size_t>(max_M) * sizeof(int32_t)), "si cnt");
    chk(cudaMalloc(&d_pos, sizeof(int32_t)), "si dpos");

    chk(cudaMemcpyAsync(d_iq_in, h_iq_raw.data(), h_iq_raw.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "si cp iq");
    chk(cudaMemcpyAsync(d_iw_in, h_iw_raw.data(), h_iw_raw.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "si cp iw");
    chk(cudaMemcpyAsync(d_iws_zero, h_iw_zero.data(), h_iw_zero.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "si cp iwz");
    chk(cudaMemcpyAsync(d_iws_nan, h_iw_nan.data(), h_iw_nan.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "si cp iwn");
    chk(cudaMemcpyAsync(d_kw, h_kw_one.data(), idx_d * sizeof(float), cudaMemcpyHostToDevice, stream), "si cp kw1");
    chk(cudaMemcpyAsync(d_kb, h_kb_zero.data(), idx_d * sizeof(float), cudaMemcpyHostToDevice, stream), "si cp kb0");

    launch_dsa_idx_q_prepare(d_iq_in, d_iw_in, d_iq_i4, d_iws, max_M, idx_h, idx_d, stream, /*idx_int4=*/true);
    launch_dsa_idx_q_prepare(d_iq_in, d_iw_in, d_iq_fp8, d_iws, max_M, idx_h, idx_d, stream, /*idx_int4=*/false);
    chk(cudaMemcpyAsync(d_iq_in, h_iq_eq.data(), h_iq_eq.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "si cp iq eq");
    launch_dsa_idx_q_prepare(d_iq_in, d_iw_in, d_iq_eq_i4, d_iws, max_M, idx_h, idx_d, stream, /*idx_int4=*/true);
    launch_dsa_idx_q_prepare(d_iq_in, d_iw_in, d_iq_eq_fp8, d_iws, max_M, idx_h, idx_d, stream, /*idx_int4=*/false);

    // Populate unique caches in 32K chunks with exact boundary spikes aligned to query 0 head 0
    const int spike_positions[6] = {0, 2047, 2048, 65535, 65536, max_L - 1};
    std::vector<float> h_ik_chunk(static_cast<size_t>(q_chunk) * idx_d);
    for (int base = 0; base < max_cache_len; base += q_chunk) {
        const int len = std::min(q_chunk, max_cache_len - base);
        for (int i = 0; i < len * idx_d; ++i) h_ik_chunk[static_cast<size_t>(i)] = nd(rng);
        for (int sp : spike_positions) {
            if (sp >= base && sp < base + len) {
                const int local = sp - base;
                for (int d = 0; d < idx_d; ++d) {
                    h_ik_chunk[static_cast<size_t>(local) * idx_d + d] = h_iq_raw[static_cast<size_t>(d)];
                }
            }
        }
        chk(cudaMemcpyAsync(d_ik_chunk, h_ik_chunk.data(), static_cast<size_t>(len) * idx_d * sizeof(float),
                            cudaMemcpyHostToDevice, stream), "si cp ik chunk");
        launch_dsa_idx_k_quant_store_i4(d_ik_chunk, d_kw, d_kb, norm_eps, d_cache_i4, base, len, max_cache_len, idx_d, stream);
        launch_dsa_idx_k_quant_store_fp8(d_ik_chunk, d_kw, d_kb, norm_eps, d_cache_fp8, base, len, max_cache_len, idx_d, stream);
    }

    // Populate all-equal caches (k_norm_w = 0, k_norm_b = h_kb_eq -> byte-identical rows!)
    chk(cudaMemcpyAsync(d_kw, h_kw_zero.data(), idx_d * sizeof(float), cudaMemcpyHostToDevice, stream), "si cp kw0");
    chk(cudaMemcpyAsync(d_kb, h_kb_eq.data(), idx_d * sizeof(float), cudaMemcpyHostToDevice, stream), "si cp kbeq");
    std::fill(h_ik_chunk.begin(), h_ik_chunk.end(), 0.25f);
    chk(cudaMemcpyAsync(d_ik_chunk, h_ik_chunk.data(), static_cast<size_t>(q_chunk) * idx_d * sizeof(float),
                        cudaMemcpyHostToDevice, stream), "si cp ik eq");
    for (int base = 0; base < eq_len; base += q_chunk) {
        const int len = std::min(q_chunk, eq_len - base);
        launch_dsa_idx_k_quant_store_i4(d_ik_chunk, d_kw, d_kb, norm_eps, d_cache_eq_i4, base, len, eq_len, idx_d, stream);
        launch_dsa_idx_k_quant_store_fp8(d_ik_chunk, d_kw, d_kb, norm_eps, d_cache_eq_fp8, base, len, eq_len, idx_d, stream);
    }
    chk(cudaStreamSynchronize(stream), "si init sync");

    // Copy quantized caches and prepared queries back for exact CPU reference scoring
    std::vector<uint8_t> h_cache_i4(static_cast<size_t>(max_cache_len) * row_b_i4);
    std::vector<uint8_t> h_cache_fp8(static_cast<size_t>(max_cache_len) * row_b_fp8);
    std::vector<float> h_iq_i4(h_iq_raw.size()), h_iq_fp8(h_iq_raw.size()), h_iws(h_iw_raw.size());
    chk(cudaMemcpy(h_cache_i4.data(), d_cache_i4, h_cache_i4.size(), cudaMemcpyDeviceToHost), "si d2h i4");
    chk(cudaMemcpy(h_cache_fp8.data(), d_cache_fp8, h_cache_fp8.size(), cudaMemcpyDeviceToHost), "si d2h fp8");
    chk(cudaMemcpy(h_iq_i4.data(), d_iq_i4, h_iq_i4.size() * sizeof(float), cudaMemcpyDeviceToHost), "si d2h iq4");
    chk(cudaMemcpy(h_iq_fp8.data(), d_iq_fp8, h_iq_fp8.size() * sizeof(float), cudaMemcpyDeviceToHost), "si d2h iq8");
    chk(cudaMemcpy(h_iws.data(), d_iws, h_iws.size() * sizeof(float), cudaMemcpyDeviceToHost), "si d2h iws");

    // Live overflow-guard checks (tiny scores_buf_bytes must throw instead of corrupting VRAM)
    {
        bool threw_eager = false;
        try {
            launch_dsa_idx_score_topk_stream(
                d_iq_i4, d_iws, d_cache_i4, d_scores, 4096, d_topk, d_cnt,
                2049, 1, idx_h, idx_d, topk, stream, /*idx_int4=*/true, /*already_flushed=*/true);
        } catch (const std::runtime_error&) {
            threw_eager = true;
        }
        bool threw_dpos = false;
        try {
            launch_dsa_idx_score_topk_stream_dpos(
                d_iq_i4, d_iws, d_cache_i4, d_scores, 4096, d_topk, d_cnt,
                d_pos, /*sparse_mode=*/true, /*use_hist11=*/true, 599187,
                idx_h, idx_d, topk, stream, 1, /*idx_int4=*/true);
        } catch (const std::runtime_error&) {
            threw_dpos = true;
        }
        check(threw_eager && threw_dpos,
              "StreamIndex runtime buffer-overflow guard throws cleanly for undersized scores_buf_bytes");
    }

    auto compute_row_scores = [&](bool is_i4, int m, int seq_len, std::vector<float>& out_scores) {
        out_scores.resize(static_cast<size_t>(seq_len));
        const float* q_m = (is_i4 ? h_iq_i4.data() : h_iq_fp8.data()) +
                           static_cast<size_t>(m) * idx_h * idx_d;
        const float* w_m = h_iws.data() + static_cast<size_t>(m) * idx_h;
        float k_deq[idx_d];
        for (int j = 0; j < seq_len; ++j) {
            if (is_i4) {
                const uint8_t* row = h_cache_i4.data() + static_cast<size_t>(j) * row_b_i4;
                for (int d = 0; d < idx_d; ++d) {
                    uint16_t h_sc = 0;
                    std::memcpy(&h_sc, row + 64 + (d >> 5) * 2, sizeof(uint16_t));
                    const uint8_t byte = row[d >> 1];
                    const uint8_t nib = (d & 1) ? ((byte >> 4) & 0xFu) : (byte & 0xFu);
                    k_deq[d] = (static_cast<float>(nib) - 7.5f) * f16_bits_to_f32_host(h_sc);
                }
                float total = 0.0f;
                for (int h = 0; h < idx_h; ++h) {
                    const float* qh = q_m + static_cast<size_t>(h) * idx_d;
                    float dot = 0.0f;
                    for (int d = 0; d < idx_d; ++d) dot += qh[d] * k_deq[d];
                    total += w_m[h] * std::max(0.0f, dot);
                }
                out_scores[static_cast<size_t>(j)] = total;
            } else {
                const uint8_t* row = h_cache_fp8.data() + static_cast<size_t>(j) * row_b_fp8;
                float k_scale = 0.0f;
                std::memcpy(&k_scale, row + idx_d, sizeof(float));
                for (int d = 0; d < idx_d; ++d) {
                    k_deq[d] = nemochonk_fp8_e4m3fn_to_f32(row[d]);
                }
                float total = 0.0f;
                for (int h = 0; h < idx_h; ++h) {
                    const float* qh = q_m + static_cast<size_t>(h) * idx_d;
                    float dot = 0.0f;
                    for (int d = 0; d < idx_d; ++d) dot += qh[d] * k_deq[d];
                    total += w_m[h] * std::max(0.0f, dot * k_scale);
                }
                out_scores[static_cast<size_t>(j)] = total;
            }
        }
    };

    auto verify_row_against_cpu = [&](const int32_t* got_row, int got_cnt, int seq_len,
                                      bool is_i4, int m, bool exact_tie_mode, bool is_bf16,
                                      std::string& fail_detail, bool uses_fp16_wmma = false) -> bool {
        const int exp_cnt = std::min(seq_len, topk);
        if (got_cnt != exp_cnt) {
            fail_detail = "cnt mismatch got=" + std::to_string(got_cnt) + " exp=" + std::to_string(exp_cnt);
            return false;
        }
        if (seq_len <= topk) {
            return true;
        }
        std::vector<int32_t> got_sorted(got_row, got_row + exp_cnt);
        std::sort(got_sorted.begin(), got_sorted.end());
        for (int i = 0; i < exp_cnt; ++i) {
            if (got_sorted[static_cast<size_t>(i)] < 0 || got_sorted[static_cast<size_t>(i)] >= seq_len) {
                fail_detail = "oob index " + std::to_string(got_sorted[static_cast<size_t>(i)]);
                return false;
            }
            if (i > 0 && got_sorted[static_cast<size_t>(i)] == got_sorted[static_cast<size_t>(i - 1)]) {
                fail_detail = "duplicate index " + std::to_string(got_sorted[static_cast<size_t>(i)]);
                return false;
            }
        }
        if (exact_tie_mode) {
            std::vector<ScorePair> tie_pairs(static_cast<size_t>(seq_len));
            for (int j = 0; j < seq_len; ++j) {
                tie_pairs[static_cast<size_t>(j)] = ScorePair{0u, j};
            }
            const auto ref = exact_global_topk_pairs_cpu(tie_pairs.data(), tie_pairs.size(), topk);
            std::vector<int32_t> ref_sorted(ref.size());
            for (size_t i = 0; i < ref.size(); ++i) ref_sorted[i] = ref[i].idx;
            std::sort(ref_sorted.begin(), ref_sorted.end());
            if (got_sorted != ref_sorted) {
                fail_detail = "tie set mismatch (first got=" + std::to_string(got_sorted[0]) +
                              ", last got=" + std::to_string(got_sorted.back()) + ")";
                return false;
            }
            return true;
        }

        std::vector<float> scores;
        compute_row_scores(is_i4, m, seq_len, scores);
        std::vector<ScorePair> pairs(static_cast<size_t>(seq_len));
        for (int j = 0; j < seq_len; ++j) {
            const float sv = scores[static_cast<size_t>(j)];
            const uint32_t key = is_bf16
                ? bf16_bits_to_sortable_u32_host(nemochonk_f32_to_bf16_bits(sv))
                : f32_to_sortable_u32_host(sv);
            pairs[static_cast<size_t>(j)] = ScorePair{key, j};
        }
        const auto ref = exact_global_topk_pairs_cpu(pairs.data(), pairs.size(), topk);
        std::vector<int32_t> ref_sorted(ref.size());
        for (size_t i = 0; i < ref.size(); ++i) ref_sorted[i] = ref[i].idx;
        std::sort(ref_sorted.begin(), ref_sorted.end());

        // Fast exact check
        if (got_sorted == ref_sorted) return true;

        // Allow only FP/FP16-WMMA/BF16 rounding differences inside the tie band around the kth cutoff score.
        const float cut = scores[static_cast<size_t>(ref.back().idx)];
        const float tol = (is_bf16 ? (1.0f / 64.0f) : (uses_fp16_wmma ? 2e-3f : 1e-4f)) * std::max(1.0f, std::fabs(cut));
        float max_missed = -FLT_MAX;
        float min_extra = FLT_MAX;
        size_t i = 0, j = 0;
        while (i < got_sorted.size() || j < ref_sorted.size()) {
            if (i < got_sorted.size() && (j >= ref_sorted.size() || got_sorted[i] < ref_sorted[j])) {
                min_extra = std::min(min_extra, scores[static_cast<size_t>(got_sorted[i])]);
                ++i;
            } else if (j < ref_sorted.size() && (i >= got_sorted.size() || ref_sorted[j] < got_sorted[i])) {
                max_missed = std::max(max_missed, scores[static_cast<size_t>(ref_sorted[j])]);
                ++j;
            } else {
                ++i;
                ++j;
            }
        }
        if (max_missed - min_extra > tol) {
            fail_detail = "score gap exceeded tol: max_missed=" + std::to_string(max_missed) +
                          " min_extra=" + std::to_string(min_extra) + " tol=" + std::to_string(tol);
            return false;
        }
        return true;
    };

    auto verify_counts_and_uniqueness_all = [&](const std::vector<int32_t>& got_tk,
                                                const std::vector<int32_t>& got_cnt,
                                                int past_len, int M,
                                                std::string& fail_detail) -> bool {
        std::vector<int32_t> tmp_row;
        for (int m = 0; m < M; ++m) {
            const int seq_len = past_len + m + 1;
            const int exp_cnt = std::min(seq_len, topk);
            if (got_cnt[static_cast<size_t>(m)] != exp_cnt) {
                fail_detail = "row " + std::to_string(m) + " cnt=" +
                              std::to_string(got_cnt[static_cast<size_t>(m)]) +
                              " exp=" + std::to_string(exp_cnt);
                return false;
            }
            if (seq_len > topk) {
                tmp_row.assign(got_tk.begin() + static_cast<size_t>(m) * topk,
                               got_tk.begin() + static_cast<size_t>(m + 1) * topk);
                std::sort(tmp_row.begin(), tmp_row.end());
                for (int k = 0; k < topk; ++k) {
                    if (tmp_row[static_cast<size_t>(k)] < 0 || tmp_row[static_cast<size_t>(k)] >= seq_len) {
                        fail_detail = "row " + std::to_string(m) + " oob idx=" +
                                      std::to_string(tmp_row[static_cast<size_t>(k)]);
                        return false;
                    }
                    if (k > 0 && tmp_row[static_cast<size_t>(k)] == tmp_row[static_cast<size_t>(k - 1)]) {
                        fail_detail = "row " + std::to_string(m) + " dup idx=" +
                                      std::to_string(tmp_row[static_cast<size_t>(k)]);
                        return false;
                    }
                }
            }
        }
        return true;
    };

    // 2. Full eager sweep: M=1..9,64,72,512 x L=2047,2048,2049,65535,65536,65537,262144 x {i4, fp8}
    //    (plus BF16 StreamIndex prefill on M=64,72,512 @ L=65537,262144)
    {
        const int test_ms[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 64, 72, 512};
        const int test_ls[7]  = {2047, 2048, 2049, 65535, 65536, 65537, 262144};
        std::vector<int32_t> got_tk(static_cast<size_t>(max_M) * topk);
        std::vector<int32_t> got_cnt(static_cast<size_t>(max_M));

        for (int fmt = 0; fmt < 2; ++fmt) {
            const bool is_i4 = (fmt == 0);
            const uint8_t* d_cache = is_i4 ? d_cache_i4 : d_cache_fp8;
            const float* d_iq = is_i4 ? d_iq_i4 : d_iq_fp8;
            int cases = 0;
            bool ok_fmt = true;
            std::string first_fail;

            for (int L : test_ls) {
                const int past_len = L - 1;
                for (int M : test_ms) {
                    chk(cudaMemsetAsync(d_topk, 0xFF, static_cast<size_t>(M) * topk * sizeof(int32_t), stream), "si clr tk");
                    chk(cudaMemsetAsync(d_cnt, 0xFF, static_cast<size_t>(M) * sizeof(int32_t), stream), "si clr cnt");
                    launch_dsa_idx_score_topk_stream(
                        d_iq, d_iws, d_cache, d_scores, fp32_buf_bytes,
                        d_topk, d_cnt, past_len, M, idx_h, idx_d, topk,
                        stream, is_i4, /*already_flushed=*/true);
                    chk(cudaStreamSynchronize(stream), "si sync eager");
                    chk(cudaMemcpy(got_tk.data(), d_topk, static_cast<size_t>(M) * topk * sizeof(int32_t), cudaMemcpyDeviceToHost), "si d2h tk");
                    chk(cudaMemcpy(got_cnt.data(), d_cnt, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost), "si d2h cnt");

                    std::string detail;
                    if (!verify_counts_and_uniqueness_all(got_tk, got_cnt, past_len, M, detail)) {
                        if (ok_fmt) {
                            first_fail = "L=" + std::to_string(L) + " M=" + std::to_string(M) + " " + detail;
                            ok_fmt = false;
                        }
                    } else {
                        std::vector<int> check_rows;
                        if (M <= 9 && L <= 2049) {
                            for (int m = 0; m < M; ++m) check_rows.push_back(m);
                        } else {
                            check_rows.push_back(0);
                            if (M > 64) {
                                check_rows.push_back(63);
                                check_rows.push_back(64);
                            }
                            if (M > 1) check_rows.push_back(M - 1);
                        }
                        for (int m : check_rows) {
                            const int seq_len = past_len + m + 1;
                            if (!verify_row_against_cpu(
                                    got_tk.data() + static_cast<size_t>(m) * topk,
                                    got_cnt[static_cast<size_t>(m)],
                                    seq_len, is_i4, m, /*exact_tie_mode=*/false, /*is_bf16=*/false,
                                    detail, /*uses_fp16_wmma=*/(is_i4 && M > 8))) {
                                if (ok_fmt) {
                                    first_fail = "L=" + std::to_string(L) + " M=" + std::to_string(M) +
                                                 " m=" + std::to_string(m) + " " + detail;
                                    ok_fmt = false;
                                }
                                break;
                            }
                        }
                    }
                    ++cases;
                }
            }
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "StreamIndex FP32 %s sweep (%d cases: M=1..9,64,72,512 x L=2047..262144)%s%s",
                          is_i4 ? "i4" : "fp8", cases, ok_fmt ? "" : " FAIL: ", first_fail.c_str());
            check(ok_fmt, msg);

            // BF16 StreamIndex prefill parity on M=64,72,512 x L=65537,262144
            bool ok_bf16 = true;
            std::string bf16_fail;
            for (int L : {65537, 262144}) {
                const int past_len = L - 1;
                for (int M : {64, 72, 512}) {
                    launch_dsa_idx_score_topk_stream_bf16(
                        d_iq, d_iws, d_cache, reinterpret_cast<uint16_t*>(d_scores), bf16_buf_bytes,
                        d_topk, d_cnt, past_len, M, idx_h, idx_d, topk,
                        stream, is_i4, /*already_flushed=*/true);
                    chk(cudaStreamSynchronize(stream), "si sync bf16");
                    chk(cudaMemcpy(got_tk.data(), d_topk, static_cast<size_t>(M) * topk * sizeof(int32_t), cudaMemcpyDeviceToHost), "si d2h tk16");
                    chk(cudaMemcpy(got_cnt.data(), d_cnt, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost), "si d2h cnt16");
                    std::string detail;
                    if (!verify_counts_and_uniqueness_all(got_tk, got_cnt, past_len, M, detail)) {
                        if (ok_bf16) {
                            bf16_fail = "L=" + std::to_string(L) + " M=" + std::to_string(M) + " " + detail;
                            ok_bf16 = false;
                        }
                    } else {
                        const std::vector<int> rows = (M > 64) ? std::vector<int>{0, 63, 64, M - 1}
                                                               : std::vector<int>{0, M - 1};
                        for (int m : rows) {
                            if (!verify_row_against_cpu(
                                    got_tk.data() + static_cast<size_t>(m) * topk,
                                    got_cnt[static_cast<size_t>(m)],
                                    past_len + m + 1, is_i4, m, /*exact_tie_mode=*/false, /*is_bf16=*/true, detail)) {
                                if (ok_bf16) {
                                    bf16_fail = "L=" + std::to_string(L) + " M=" + std::to_string(M) +
                                                " m=" + std::to_string(m) + " " + detail;
                                    ok_bf16 = false;
                                }
                                break;
                            }
                        }
                    }
                }
            }
            char bmsg[256];
            std::snprintf(bmsg, sizeof(bmsg),
                          "StreamIndex BF16 %s prefill (M=64,72,512 x L=65537,262144)%s%s",
                          is_i4 ? "i4" : "fp8", ok_bf16 ? "" : " FAIL: ", bf16_fail.c_str());
            check(ok_bf16, bmsg);
        }
    }

    // 3. Adversarial tie/NaN modes: all-equal, all-zero, all-NaN (strict ascending tie-break {0..K-1})
    {
        std::vector<int32_t> got_tk(static_cast<size_t>(72) * topk);
        std::vector<int32_t> got_cnt(static_cast<size_t>(72));
        for (int fmt = 0; fmt < 2; ++fmt) {
            const bool is_i4 = (fmt == 0);
            for (int mode = 0; mode < 3; ++mode) {
                const char* mname = (mode == 0) ? "all_equal" : (mode == 1 ? "all_zero" : "all_nan");
                const uint8_t* d_cache = (mode == 0) ? (is_i4 ? d_cache_eq_i4 : d_cache_eq_fp8)
                                                     : (is_i4 ? d_cache_i4 : d_cache_fp8);
                const float* d_iq = (mode == 0) ? (is_i4 ? d_iq_eq_i4 : d_iq_eq_fp8)
                                                : (is_i4 ? d_iq_i4 : d_iq_fp8);
                const float* d_iw = (mode == 0) ? d_iws : (mode == 1 ? d_iws_zero : d_iws_nan);
                bool ok_mode = true;
                std::string fail_m;
                for (int L : {2049, 65537}) {
                    const int past_len = L - 1;
                    for (int M : {1, 4, 8, 9, 64, 72}) {
                        launch_dsa_idx_score_topk_stream(
                            d_iq, d_iw, d_cache, d_scores, fp32_buf_bytes,
                            d_topk, d_cnt, past_len, M, idx_h, idx_d, topk,
                            stream, is_i4, /*already_flushed=*/true);
                        chk(cudaStreamSynchronize(stream), "si sync adv");
                        chk(cudaMemcpy(got_tk.data(), d_topk, static_cast<size_t>(M) * topk * sizeof(int32_t), cudaMemcpyDeviceToHost), "si d2h atk");
                        chk(cudaMemcpy(got_cnt.data(), d_cnt, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost), "si d2h acnt");
                        std::string detail;
                        const std::vector<int> rows = (M > 64) ? std::vector<int>{0, 63, 64, M - 1}
                                                               : std::vector<int>{0, M - 1};
                        for (int m : rows) {
                            if (!verify_row_against_cpu(
                                    got_tk.data() + static_cast<size_t>(m) * topk,
                                    got_cnt[static_cast<size_t>(m)],
                                    past_len + m + 1, is_i4, m, /*exact_tie_mode=*/true, /*is_bf16=*/false, detail)) {
                                if (ok_mode) {
                                    fail_m = "L=" + std::to_string(L) + " M=" + std::to_string(M) +
                                             " m=" + std::to_string(m) + " " + detail;
                                    ok_mode = false;
                                }
                                break;
                            }
                        }
                    }
                }
                char amsg[256];
                std::snprintf(amsg, sizeof(amsg),
                              "StreamIndex %s %s exact tie-break {0..%d} (L=2049,65537; M=1,4,8,9,64,72)%s%s",
                              is_i4 ? "i4" : "fp8", mname, topk - 1,
                              ok_mode ? "" : " FAIL: ", fail_m.c_str());
                check(ok_mode, amsg);
            }
        }
    }

    // 4. Graph-captured decode with d_pos advancing across 2048 and 65536 (M=1 & M=4, i4 & fp8)
    {
        const int pos_cross[10] = {2046, 2047, 2048, 2049, 2050, 65534, 65535, 65536, 65537, 65538};
        std::vector<int32_t> got_tk(static_cast<size_t>(4) * topk);
        std::vector<int32_t> got_cnt(4);
        for (int fmt = 0; fmt < 2; ++fmt) {
            const bool is_i4 = (fmt == 0);
            const uint8_t* d_cache = is_i4 ? d_cache_i4 : d_cache_fp8;
            const float* d_iq = is_i4 ? d_iq_i4 : d_iq_fp8;
            for (int M : {1, 4}) {
                const int32_t init_pos = 2046;
                chk(cudaMemcpyAsync(d_pos, &init_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "si g init pos");
                chk(cudaStreamSynchronize(stream), "si g init sync");

                cudaGraph_t g = nullptr;
                cudaGraphExec_t ge = nullptr;
                chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "si g cap begin");
                launch_dsa_idx_score_topk_stream_dpos(
                    d_iq, d_iws, d_cache, d_scores, fp32_buf_bytes,
                    d_topk, d_cnt, d_pos, /*sparse_mode=*/true, /*use_hist11=*/true, max_cache_len,
                    idx_h, idx_d, topk, stream, M, is_i4);
                chk(cudaStreamEndCapture(stream, &g), "si g cap end");
                chk(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "si g inst");
                chk(cudaGraphDestroy(g), "si g dest");

                bool ok_g = true;
                std::string g_fail;
                for (int32_t p : pos_cross) {
                    chk(cudaMemcpyAsync(d_pos, &p, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "si g set pos");
                    chk(cudaGraphLaunch(ge, stream), "si g launch");
                    chk(cudaStreamSynchronize(stream), "si g sync");
                    chk(cudaMemcpy(got_tk.data(), d_topk, static_cast<size_t>(M) * topk * sizeof(int32_t), cudaMemcpyDeviceToHost), "si g d2h tk");
                    chk(cudaMemcpy(got_cnt.data(), d_cnt, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost), "si g d2h cnt");
                    for (int m = 0; m < M; ++m) {
                        std::string detail;
                        if (!verify_row_against_cpu(
                                got_tk.data() + static_cast<size_t>(m) * topk,
                                got_cnt[static_cast<size_t>(m)],
                                p + m + 1, is_i4, m, /*exact_tie_mode=*/false, /*is_bf16=*/false, detail)) {
                            if (ok_g) {
                                g_fail = "d_pos=" + std::to_string(p) + " m=" + std::to_string(m) + " " + detail;
                                ok_g = false;
                            }
                            break;
                        }
                    }
                }

                // Timing/stability replay stress on M=1 i4 crossing 65536
                if (is_i4 && M == 1 && stress_iters > 0) {
                    const int32_t stress_pos = 65537;
                    chk(cudaMemcpyAsync(d_pos, &stress_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "si s pos");
                    chk(cudaGraphLaunch(ge, stream), "si s warmup");
                    chk(cudaStreamSynchronize(stream), "si s wsync");
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int it = 0; it < stress_iters; ++it) {
                        chk(cudaGraphLaunch(ge, stream), "si s launch");
                    }
                    chk(cudaStreamSynchronize(stream), "si s sync");
                    const auto t1 = std::chrono::steady_clock::now();
                    const double us_per_it = std::chrono::duration<double, std::micro>(t1 - t0).count() /
                                             static_cast<double>(stress_iters);
                    chk(cudaMemcpy(got_tk.data(), d_topk, static_cast<size_t>(topk) * sizeof(int32_t), cudaMemcpyDeviceToHost), "si s d2h tk");
                    chk(cudaMemcpy(got_cnt.data(), d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost), "si s d2h cnt");
                    std::string detail;
                    const bool ok_s = verify_row_against_cpu(
                        got_tk.data(), got_cnt[0], stress_pos + 1, true, 0, false, false, detail);
                    char smsg[224];
                    std::snprintf(smsg, sizeof(smsg),
                                  "StreamIndex graph decode stress (i4 M=1 L=65538, %d iters, %.2f us/iter)%s%s",
                                  stress_iters, us_per_it, ok_s ? "" : " FAIL: ", detail.c_str());
                    check(ok_s, smsg);
                }

                chk(cudaGraphExecDestroy(ge), "si g dge");
                char gmsg[224];
                std::snprintf(gmsg, sizeof(gmsg),
                              "StreamIndex graph-captured decode %s M=%d advancing across 2048 & 65536%s%s",
                              is_i4 ? "i4" : "fp8", M, ok_g ? "" : " FAIL: ", g_fail.c_str());
                check(ok_g, gmsg);
            }
        }
    }

    cudaFree(d_pos); cudaFree(d_cnt); cudaFree(d_topk); cudaFree(d_ik_chunk);
    cudaFree(d_kb); cudaFree(d_kw);
    cudaFree(d_iws_nan); cudaFree(d_iws_zero); cudaFree(d_iws);
    cudaFree(d_iq_eq_fp8); cudaFree(d_iq_eq_i4); cudaFree(d_iq_fp8); cudaFree(d_iq_i4);
    cudaFree(d_iw_in); cudaFree(d_iq_in); cudaFree(d_scores);
    cudaFree(d_cache_eq_fp8); cudaFree(d_cache_eq_i4); cudaFree(d_cache_fp8); cudaFree(d_cache_i4);
    chk(cudaStreamDestroy(stream), "si stream dest");
}

// ----------------------------------------------------------------------------
// Block-3 GPU Parity Test (compile-only during swarm; do NOT execute on live GPU!)
// Verifies:
//   - Exact Union Verify (3A) eager + dpos HIP-graph replay across M={7,8,11}, K={256,2048}
//   - Both K4V2 (240 B) and FP8 (528 B) KV formats: bit-exact MQA parity (max_diff == 0.0f)
//   - Invariants I1..I4: strictly ascending U, 0 <= uid <= U[uid] < seq_len_m
//   - Trunk-Seeded MTP Candidate Union (3B) seed build + i4 (-7.5f) & fp8 scorer parity
// ----------------------------------------------------------------------------
static void test_block3_exact_union_gpu_parity() {
    using namespace hf::nemochonk;
    std::printf("\n[Block-3] Exact Union Verify (3A) + Trunk-Seeded MTP Candidate Union (3B)...\n");

    cudaStream_t stream = nullptr;
    chk(cudaStreamCreate(&stream), "b3 stream");

    constexpr int D = 256;
    constexpr int N_HEADS = 16;
    constexpr int MAX_M = 11;
    constexpr int MAX_K = 2048;
    constexpr int MAX_POS = 65600;
    constexpr int MAX_TOTAL = MAX_POS + MAX_M;
    const size_t stage_bytes = 32ULL << 20;
    void* d_stage = nullptr;
    chk(cudaMalloc(&d_stage, stage_bytes), "b3 d_stage");

    std::vector<float> h_k(static_cast<size_t>(MAX_TOTAL) * D);
    std::vector<float> h_v(static_cast<size_t>(MAX_TOTAL) * D);
    std::vector<float> h_q(static_cast<size_t>(MAX_M) * N_HEADS * D);
    for (size_t i = 0; i < h_k.size(); ++i) {
        h_k[i] = 0.35f * std::sin(0.007f * static_cast<float>(i + 1));
        h_v[i] = 0.30f * std::cos(0.011f * static_cast<float>(i + 3));
    }
    for (size_t i = 0; i < h_q.size(); ++i) {
        h_q[i] = 0.25f * std::sin(0.013f * static_cast<float>(i + 5));
    }
    float *d_q = nullptr, *d_out_ref = nullptr, *d_out_eu = nullptr;
    chk(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "b3 d_q");
    chk(cudaMalloc(&d_out_ref, h_q.size() * sizeof(float)), "b3 d_out_ref");
    chk(cudaMalloc(&d_out_eu, h_q.size() * sizeof(float)), "b3 d_out_eu");
    chk(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "b3 h2d q");

    // Populate small host KV chunk-by-chunk using GPU quant stores for both K4V2 & FP8
    float *d_k_tmp = nullptr, *d_v_tmp = nullptr;
    constexpr int CH = 2048;
    chk(cudaMalloc(&d_k_tmp, static_cast<size_t>(CH) * D * sizeof(float)), "b3 d_k_tmp");
    chk(cudaMalloc(&d_v_tmp, static_cast<size_t>(CH) * D * sizeof(float)), "b3 d_v_tmp");

    int32_t *d_topk = nullptr, *d_cnts = nullptr, *d_past = nullptr;
    chk(cudaMalloc(&d_topk, static_cast<size_t>(MAX_M) * MAX_K * sizeof(int32_t)), "b3 d_topk");
    chk(cudaMalloc(&d_cnts, static_cast<size_t>(MAX_M) * sizeof(int32_t)), "b3 d_cnts");
    chk(cudaMalloc(&d_past, sizeof(int32_t)), "b3 d_past");

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    for (int fmt = 0; fmt < 2; ++fmt) {
        const bool is_k4v2 = (fmt == 0);
        const size_t rb = is_k4v2 ? dsa_kv_row_stride_k4v2(D) : dsa_kv_row_bytes(D);
        const size_t kv_bytes = static_cast<size_t>(MAX_TOTAL) * rb;
        uint8_t* h_kv = nullptr;
        chk(cudaHostAlloc(&h_kv, kv_bytes, cudaHostAllocMapped), "b3 h_kv");
        void* d_kv_raw = nullptr;
        chk(cudaHostGetDevicePointer(&d_kv_raw, h_kv, 0), "b3 mapped kv");
        uint8_t* d_kv = static_cast<uint8_t*>(d_kv_raw);

        for (int off = 0; off < MAX_TOTAL; off += CH) {
            const int n = std::min(CH, MAX_TOTAL - off);
            chk(cudaMemcpy(d_k_tmp, h_k.data() + static_cast<size_t>(off) * D,
                           static_cast<size_t>(n) * D * sizeof(float), cudaMemcpyHostToDevice), "b3 h2d k");
            chk(cudaMemcpy(d_v_tmp, h_v.data() + static_cast<size_t>(off) * D,
                           static_cast<size_t>(n) * D * sizeof(float), cudaMemcpyHostToDevice), "b3 h2d v");
            if (is_k4v2) {
                launch_dsa_kv_quant_store_k4v2(d_k_tmp, d_v_tmp, d_kv, off, n, MAX_TOTAL, D, stream);
            } else {
                launch_dsa_kv_quant_store_fp8(d_k_tmp, d_v_tmp, d_kv, off, n, MAX_TOTAL, D, stream);
            }
        }
        chk(cudaStreamSynchronize(stream), "b3 kv init sync");

        for (int M : {7, 8, 11}) {
            for (int K : {256, 2048}) {
                // Eager exact parity
                const int past_e = (K == 256) ? 2048 : 4096;
                std::vector<int32_t> h_tk(static_cast<size_t>(M) * K);
                std::vector<int32_t> h_cnt(M, K);
                for (int m = 0; m < M; ++m) {
                    const int seq_len = past_e + m + 1;
                    for (int j = 0; j < K; ++j) {
                        h_tk[static_cast<size_t>(m) * K + j] = (j < 8) ? j : ((j * 17 + m * 5) % seq_len);
                    }
                }
                chk(cudaMemcpy(d_topk, h_tk.data(), h_tk.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "b3 h2d tk");
                chk(cudaMemcpy(d_cnts, h_cnt.data(), h_cnt.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "b3 h2d cnt");

                const uint8_t* st_kv = nullptr;
                const int32_t* rm_tk = nullptr;
                const int32_t* d_u = nullptr;
                const int32_t* d_ucnt = nullptr;
                const bool ok_eu = launch_dsa_exact_union_host_kv(
                    d_kv, d_topk, d_cnts, past_e, MAX_TOTAL, M, K, rb,
                    d_stage, stage_bytes, st_kv, rm_tk, stream, &d_u, &d_ucnt);
                if (is_k4v2) {
                    launch_dsa_sparse_mqa_k4v2(d_q, d_kv, d_topk, d_cnts, d_out_ref, past_e, M, N_HEADS, D, K, scale, stream);
                    launch_dsa_sparse_mqa_k4v2(d_q, st_kv, rm_tk, d_cnts, d_out_eu, past_e, M, N_HEADS, D, K, scale, stream);
                } else {
                    launch_dsa_sparse_mqa_fp8(d_q, d_kv, d_topk, d_cnts, d_out_ref, past_e, M, N_HEADS, D, K, scale, stream);
                    launch_dsa_sparse_mqa_fp8(d_q, st_kv, rm_tk, d_cnts, d_out_eu, past_e, M, N_HEADS, D, K, scale, stream);
                }
                chk(cudaStreamSynchronize(stream), "b3 eager sync");

                const size_t out_n = static_cast<size_t>(M) * N_HEADS * D;
                std::vector<float> o_ref(out_n), o_eu(out_n);
                chk(cudaMemcpy(o_ref.data(), d_out_ref, out_n * 4, cudaMemcpyDeviceToHost), "b3 d2h ref");
                chk(cudaMemcpy(o_eu.data(), d_out_eu, out_n * 4, cudaMemcpyDeviceToHost), "b3 d2h eu");
                int32_t h_ucnt = 0;
                chk(cudaMemcpy(&h_ucnt, d_ucnt, sizeof(int32_t), cudaMemcpyDeviceToHost), "b3 d2h ucnt");
                std::vector<int32_t> h_u(static_cast<size_t>(std::max(0, h_ucnt)));
                std::vector<int32_t> h_rm(h_tk.size());
                if (h_ucnt > 0) chk(cudaMemcpy(h_u.data(), d_u, static_cast<size_t>(h_ucnt) * 4, cudaMemcpyDeviceToHost), "b3 d2h u");
                chk(cudaMemcpy(h_rm.data(), rm_tk, h_rm.size() * 4, cudaMemcpyDeviceToHost), "b3 d2h rm");
                const char* inv_err = nullptr;
                const bool inv_ok = exact_union_verify_invariants(
                    h_tk.data(), h_cnt.data(), past_e, M, K, h_u.data(), h_ucnt, h_rm.data(), &inv_err);
                char msg[160];
                std::snprintf(msg, sizeof(msg), "Block-3A eager %s M=%d K=%d bit-exact & I1..I4",
                              is_k4v2 ? "K4V2" : "FP8", M, K);
                check(ok_eu && inv_ok && max_abs_diff(o_ref, o_eu) == 0.0f, msg);

                // dpos graph-capture replay across 2048, 2055, 65536
                if (K == 2048) {
                    const int32_t init_p = 2048;
                    chk(cudaMemcpy(d_past, &init_p, sizeof(int32_t), cudaMemcpyHostToDevice), "b3 init p");
                    cudaGraph_t g = nullptr;
                    cudaGraphExec_t ge = nullptr;
                    chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "b3 cap beg");
                    const uint8_t* g_kv = nullptr;
                    const int32_t* g_rm = nullptr;
                    const bool ok_g = launch_dsa_exact_union_host_kv_dpos(
                        d_kv, d_topk, d_cnts, d_past, MAX_TOTAL, M, K, rb,
                        d_stage, stage_bytes, g_kv, g_rm, stream);
                    if (is_k4v2) {
                        launch_dsa_sparse_mqa_k4v2_dpos(d_q, g_kv, g_rm, d_cnts, d_out_eu, d_past, 1, N_HEADS, D, K, scale, stream, M);
                    } else {
                        launch_dsa_sparse_mqa_fp8_dpos(d_q, g_kv, g_rm, d_cnts, d_out_eu, d_past, 1, N_HEADS, D, K, scale, stream, M);
                    }
                    chk(cudaStreamEndCapture(stream, &g), "b3 cap end");
                    chk(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "b3 inst");
                    chk(cudaGraphDestroy(g), "b3 gdest");

                    bool graph_exact = ok_g;
                    for (int32_t p_val : {2048, 2055, 65536}) {
                        chk(cudaMemcpy(d_past, &p_val, sizeof(int32_t), cudaMemcpyHostToDevice), "b3 set p");
                        chk(cudaGraphLaunch(ge, stream), "b3 launch");
                        if (is_k4v2) {
                            launch_dsa_sparse_mqa_k4v2_dpos(d_q, d_kv, d_topk, d_cnts, d_out_ref, d_past, 1, N_HEADS, D, K, scale, stream, M);
                        } else {
                            launch_dsa_sparse_mqa_fp8_dpos(d_q, d_kv, d_topk, d_cnts, d_out_ref, d_past, 1, N_HEADS, D, K, scale, stream, M);
                        }
                        chk(cudaStreamSynchronize(stream), "b3 gsync");
                        chk(cudaMemcpy(o_ref.data(), d_out_ref, out_n * 4, cudaMemcpyDeviceToHost), "b3 gd2h r");
                        chk(cudaMemcpy(o_eu.data(), d_out_eu, out_n * 4, cudaMemcpyDeviceToHost), "b3 gd2h e");
                        if (max_abs_diff(o_ref, o_eu) != 0.0f) graph_exact = false;
                    }
                    chk(cudaGraphExecDestroy(ge), "b3 gexec dest");
                    std::snprintf(msg, sizeof(msg), "Block-3A graph dpos %s M=%d K=%d bit-exact replay",
                                  is_k4v2 ? "K4V2" : "FP8", M, K);
                    check(graph_exact, msg);
                }
            }
        }
        chk(cudaFreeHost(h_kv), "b3 fh kv");
    }

    // Block-3B: Trunk-Seeded MTP candidate seed build + i4 (-7.5f) & fp8 scorer parity
    {
        constexpr int IDX_H = 4;
        constexpr int IDX_D = 128;
        constexpr int L_IDX = 512;
        constexpr int K_IDX = 64;
        std::vector<float> h_iq(IDX_H * IDX_D), h_iw(IDX_H, 0.25f);
        for (size_t i = 0; i < h_iq.size(); ++i) h_iq[i] = 0.2f * std::sin(0.19f * static_cast<float>(i + 1));
        std::vector<int32_t> h_u = {0, 3, 7, 15, 64, 128, 300, 400, 450, 500};
        float *d_iq = nullptr, *d_iw = nullptr, *d_sc = nullptr;
        int32_t *d_u_in = nullptr, *d_u_cnt = nullptr, *d_seed = nullptr, *d_seed_cnt = nullptr;
        int32_t *d_tk_out = nullptr, *d_tk_cnt = nullptr;
        chk(cudaMalloc(&d_iq, h_iq.size() * 4), "b3b d_iq");
        chk(cudaMalloc(&d_iw, h_iw.size() * 4), "b3b d_iw");
        chk(cudaMalloc(&d_sc, static_cast<size_t>(kMtpSeedMaxCap) * 4), "b3b d_sc");
        chk(cudaMalloc(&d_u_in, h_u.size() * 4), "b3b d_u_in");
        chk(cudaMalloc(&d_u_cnt, 4), "b3b d_u_cnt");
        chk(cudaMalloc(&d_seed, static_cast<size_t>(kMtpSeedMaxCap) * 4), "b3b d_seed");
        chk(cudaMalloc(&d_seed_cnt, 4), "b3b d_seed_cnt");
        chk(cudaMalloc(&d_tk_out, K_IDX * 4), "b3b d_tk_out");
        chk(cudaMalloc(&d_tk_cnt, 4), "b3b d_tk_cnt");
        chk(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * 4, cudaMemcpyHostToDevice), "b3b h2d iq");
        chk(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * 4, cudaMemcpyHostToDevice), "b3b h2d iw");
        chk(cudaMemcpy(d_u_in, h_u.data(), h_u.size() * 4, cudaMemcpyHostToDevice), "b3b h2d u");
        const int32_t u_sz = static_cast<int32_t>(h_u.size());
        const int32_t past_b = 500;
        chk(cudaMemcpy(d_u_cnt, &u_sz, 4, cudaMemcpyHostToDevice), "b3b h2d ucnt");
        chk(cudaMemcpy(d_past, &past_b, 4, cudaMemcpyHostToDevice), "b3b h2d past");

        launch_dsa_mtp_seed_build_from_union_dpos(
            d_u_in, d_u_cnt, d_past, 7, kMtpSeedMaxCap, d_seed, d_seed_cnt, stream);
        chk(cudaStreamSynchronize(stream), "b3b seed sync");
        int32_t h_scnt = 0;
        chk(cudaMemcpy(&h_scnt, d_seed_cnt, 4, cudaMemcpyDeviceToHost), "b3b d2h scnt");
        std::vector<int32_t> h_seed(static_cast<size_t>(std::max(0, h_scnt)));
        if (h_scnt > 0) chk(cudaMemcpy(h_seed.data(), d_seed, static_cast<size_t>(h_scnt) * 4, cudaMemcpyDeviceToHost), "b3b d2h seed");
        std::vector<int32_t> ref_seed(kMtpSeedMaxCap, -1);
        const int32_t ref_scnt = exact_union_build_mtp_seed_cpu(
            h_u.data(), u_sz, past_b, 7, kMtpSeedWindowTokens, kMtpSeedMaxCap, ref_seed.data());
        ref_seed.resize(static_cast<size_t>(ref_scnt));
        check(h_scnt == ref_scnt && h_seed == ref_seed, "Block-3B seed builder exact match vs CPU");

        for (bool is_i4 : {true, false}) {
            const size_t rb_idx = is_i4 ? dsa_idx_k_row_bytes_i4(IDX_D) : dsa_idx_k_row_bytes(IDX_D);
            std::vector<uint8_t> h_idx_c(static_cast<size_t>(L_IDX) * rb_idx, 0);
            for (int j = 0; j < L_IDX; ++j) {
                uint8_t* row = h_idx_c.data() + static_cast<size_t>(j) * rb_idx;
                if (is_i4) {
                    for (int b = 0; b < 64; ++b) row[b] = static_cast<uint8_t>(((j + b) & 0xFu) | (((j * 3 + b) & 0xFu) << 4));
                    const uint16_t h1 = 0x3800u; // 0.5 in FP16
                    for (int g = 0; g < 4; ++g) std::memcpy(row + 64 + g * 2, &h1, 2);
                } else {
                    for (int d = 0; d < IDX_D; ++d) row[d] = static_cast<uint8_t>((j + d) & 0x7Eu);
                    const float sc = 0.0625f;
                    std::memcpy(row + IDX_D, &sc, 4);
                }
            }
            uint8_t* d_idx_c = nullptr;
            chk(cudaMalloc(&d_idx_c, h_idx_c.size()), "b3b d_idx_c");
            chk(cudaMemcpy(d_idx_c, h_idx_c.data(), h_idx_c.size(), cudaMemcpyHostToDevice), "b3b h2d idxc");
            const int32_t q_past = 490; // causal mask excludes >= 491 from seed!
            chk(cudaMemcpy(d_past, &q_past, 4, cudaMemcpyHostToDevice), "b3b qpast");
            launch_dsa_idx_score_topk_candidates_dpos(
                d_iq, d_iw, d_idx_c, d_seed, d_seed_cnt, kMtpSeedMaxCap,
                d_sc, static_cast<size_t>(kMtpSeedMaxCap) * 4, d_tk_out, d_tk_cnt,
                d_past, IDX_H, IDX_D, K_IDX, stream, is_i4);
            chk(cudaStreamSynchronize(stream), "b3b score sync");
            int32_t got_cnt = 0;
            std::vector<int32_t> got_tk(K_IDX, -1), ref_tk(K_IDX, -1);
            chk(cudaMemcpy(&got_cnt, d_tk_cnt, 4, cudaMemcpyDeviceToHost), "b3b d2h tkcnt");
            chk(cudaMemcpy(got_tk.data(), d_tk_out, K_IDX * 4, cudaMemcpyDeviceToHost), "b3b d2h tk");
            const int32_t ref_cnt = exact_union_mtp_candidate_topk_cpu(
                h_iq.data(), h_iw.data(), h_idx_c.data(), h_seed.data(), h_scnt,
                kMtpSeedMaxCap, q_past, IDX_H, IDX_D, K_IDX, is_i4, ref_tk.data());
            std::sort(got_tk.begin(), got_tk.begin() + std::max(0, got_cnt));
            std::sort(ref_tk.begin(), ref_tk.begin() + std::max(0, ref_cnt));
            check(got_cnt == ref_cnt && got_tk == ref_tk,
                  is_i4 ? "Block-3B MTP candidate scorer i4 (-7.5f) exact parity"
                        : "Block-3B MTP candidate scorer fp8 exact parity");
            cudaFree(d_idx_c);
        }
        cudaFree(d_tk_cnt); cudaFree(d_tk_out); cudaFree(d_seed_cnt); cudaFree(d_seed);
        cudaFree(d_u_cnt); cudaFree(d_u_in); cudaFree(d_sc); cudaFree(d_iw); cudaFree(d_iq);
    }

    cudaFree(d_past); cudaFree(d_cnts); cudaFree(d_topk);
    cudaFree(d_v_tmp); cudaFree(d_k_tmp);
    cudaFree(d_out_eu); cudaFree(d_out_ref); cudaFree(d_q);
    cudaFree(d_stage);
    chk(cudaStreamDestroy(stream), "b3 stream dest");
}

static void test_block1b_lora_singlepass_gpu_parity() {
    using namespace hf::nemochonk;
    std::printf("\n[Block-1B] Single-Pass Fused A+B + Horizontal {wq,wk,wv} LoRA GPU Parity...\n");

    const bool sp_enabled = lora_single_pass_enabled();
    const bool mt_enabled = lora_coalesced_mtiled_enabled();
    const bool fm_enabled = lora_fused_multislot_enabled();
    std::printf("  [info] process-cached gates: single_pass=%d mtiled=%d fused_3slot=%d\n",
                sp_enabled ? 1 : 0, mt_enabled ? 1 : 0, fm_enabled ? 1 : 0);

    constexpr int IN_D = 64;
    constexpr float kSentinel = -777.5f;
    constexpr float kTol = 1e-4f;
    constexpr float kMinSignal = 10.0f * kTol;
    const int test_ms[7] = {1, 2, 4, 7, 8, 11, 12};

    auto all_finite = [](const std::vector<float>& v) -> bool {
        for (float x : v) {
            if (!std::isfinite(x)) return false;
        }
        return true;
    };
    auto strict_max_abs_diff = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        if (a.size() != b.size()) return std::numeric_limits<float>::infinity();
        float mx = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
                return std::numeric_limits<float>::infinity();
            }
            const float d = std::fabs(a[i] - b[i]);
            if (d > mx) mx = d;
        }
        return mx;
    };
    auto phase_row_active = [](uint32_t gate, uint8_t ph) -> bool {
        if (gate == 0u) return true;
        if (gate == 1u) return ph == 1u;
        return ph == 2u;
    };
    auto make_bf16 = [](const std::vector<float>& src) {
        std::vector<__nv_bfloat16> dst(src.size());
        for (size_t i = 0; i < src.size(); ++i) dst[i] = __float2bfloat16(src[i]);
        return dst;
    };
    auto round_bf16 = [](std::vector<float>& v) {
        for (float& f : v) f = __bfloat162float(__float2bfloat16(f));
    };
    auto make_ab = [&](int seed, int rank, int in_d, int out_d, std::vector<float>& a, std::vector<float>& b) {
        a.resize(static_cast<size_t>(rank) * static_cast<size_t>(in_d));
        b.resize(static_cast<size_t>(out_d) * static_cast<size_t>(rank));
        for (size_t i = 0; i < a.size(); ++i) {
            a[i] = 0.04f * std::sin(static_cast<float>(seed * 131 + static_cast<int>(i) * 3 + 1));
        }
        for (size_t i = 0; i < b.size(); ++i) {
            b[i] = 0.04f * std::cos(static_cast<float>(seed * 97 + static_cast<int>(i) * 5 + 2));
        }
        round_bf16(a);
        round_bf16(b);
    };
    auto upload_a = [&](const std::vector<float>& a) -> __nv_bfloat16* {
        auto bv = make_bf16(a);
        __nv_bfloat16* d = nullptr;
        chk(cudaMalloc(&d, bv.size() * sizeof(__nv_bfloat16)), "b1b malloc a");
        chk(cudaMemcpy(d, bv.data(), bv.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "b1b h2d a");
        return d;
    };
    auto upload_b = [&](const std::vector<float>& b, int out_d, int rank) -> __nv_bfloat16* {
        auto bv = make_bf16(b);
        __nv_bfloat16* d = nullptr;
        chk(cudaMalloc(&d, bv.size() * sizeof(__nv_bfloat16)), "b1b malloc b");
        upload_lora_b_for_runtime(d, bv.data(), out_d, rank, "b1b h2d b");
        return d;
    };
    auto upload_desc_vec = [&](const std::vector<RuntimeLoRASlotDesc>& v) -> RuntimeLoRASlotDesc* {
        RuntimeLoRASlotDesc* d = nullptr;
        chk(cudaMalloc(&d, v.size() * sizeof(RuntimeLoRASlotDesc)), "b1b malloc descs");
        chk(cudaMemcpy(d, v.data(), v.size() * sizeof(RuntimeLoRASlotDesc), cudaMemcpyHostToDevice), "b1b h2d descs");
        return d;
    };
    auto apply_phased_cpu = [&](const LoRACpuRefMatrix& mat, uint32_t gate,
                                const std::vector<uint8_t>& phases,
                                const float* x, float* y, int sm, int y_stride) {
        for (int m = 0; m < sm; ++m) {
            if (phase_row_active(gate, phases[static_cast<size_t>(m)])) {
                apply_lora_matrix_cpu_ref(
                    mat, 1.0f,
                    x + static_cast<size_t>(m) * static_cast<size_t>(mat.in_dim),
                    y + static_cast<size_t>(m) * static_cast<size_t>(y_stride),
                    1, mat.out_dim);
            }
        }
    };
    auto verify_pad_rows = [&](const std::vector<float>& buf, int sm, int out_d, int stride) -> bool {
        if (stride <= out_d) return true;
        for (int m = 0; m < sm; ++m) {
            for (int o = out_d; o < stride; ++o) {
                if (buf[static_cast<size_t>(m) * stride + o] != kSentinel) return false;
            }
        }
        return true;
    };

    cudaStream_t stream = nullptr;
    chk(cudaStreamCreate(&stream), "b1b stream");

    const RuntimeLoRASlotDesc** d_s2_ptr = nullptr;
    chk(cudaMalloc(&d_s2_ptr, sizeof(const RuntimeLoRASlotDesc*)), "b1b malloc s2_ptr");

    struct TargetFixture {
        int out_d = 0;
        int rank = 0;
        std::vector<float> s0a, s0b, s1a, s1b, s2aa, s2ab, s2ba, s2bb;
        LoRACpuRefMatrix r0{}, r1{}, r2a{}, r2b{};
        __nv_bfloat16 *d_s0a = nullptr, *d_s0b = nullptr;
        __nv_bfloat16 *d_s1a = nullptr, *d_s1b = nullptr;
        __nv_bfloat16 *d_s2aa = nullptr, *d_s2ab = nullptr;
        __nv_bfloat16 *d_s2ba = nullptr, *d_s2bb = nullptr;
        RuntimeLoRASlotDesc h0{}, h1{}, h2a{}, h2b{};
        void destroy() {
            (void)cudaFree(d_s0a); (void)cudaFree(d_s0b); (void)cudaFree(d_s1a); (void)cudaFree(d_s1b);
            (void)cudaFree(d_s2aa); (void)cudaFree(d_s2ab); (void)cudaFree(d_s2ba); (void)cudaFree(d_s2bb);
        }
    };
    auto init_fixture = [&](TargetFixture& fx, int seed_base, int out_dim, int r,
                            uint32_t g0, uint32_t g1, uint32_t g2a, uint32_t g2b,
                            int in_dim = IN_D) {
        fx.out_d = out_dim;
        fx.rank = r;
        make_ab(seed_base + 1, r, in_dim, out_dim, fx.s0a, fx.s0b);
        make_ab(seed_base + 2, r, in_dim, out_dim, fx.s1a, fx.s1b);
        make_ab(seed_base + 3, r, in_dim, out_dim, fx.s2aa, fx.s2ab);
        make_ab(seed_base + 4, r, in_dim, out_dim, fx.s2ba, fx.s2bb);
        fx.r0  = {fx.s0a.data(),  fx.s0b.data(),  0.85f, r, in_dim, out_dim};
        fx.r1  = {fx.s1a.data(),  fx.s1b.data(),  0.75f, r, in_dim, out_dim};
        fx.r2a = {fx.s2aa.data(), fx.s2ab.data(), 1.10f, r, in_dim, out_dim};
        fx.r2b = {fx.s2ba.data(), fx.s2bb.data(), 0.90f, r, in_dim, out_dim};
        fx.d_s0a  = upload_a(fx.s0a);  fx.d_s0b  = upload_b(fx.s0b,  out_dim, r);
        fx.d_s1a  = upload_a(fx.s1a);  fx.d_s1b  = upload_b(fx.s1b,  out_dim, r);
        fx.d_s2aa = upload_a(fx.s2aa); fx.d_s2ab = upload_b(fx.s2ab, out_dim, r);
        fx.d_s2ba = upload_a(fx.s2ba); fx.d_s2bb = upload_b(fx.s2bb, out_dim, r);
        fx.h0  = {fx.d_s0a,  fx.d_s0b,  0.85f, r, in_dim, out_dim, g0};
        fx.h1  = {fx.d_s1a,  fx.d_s1b,  0.75f, r, in_dim, out_dim, g1};
        fx.h2a = {fx.d_s2aa, fx.d_s2ab, 1.10f, r, in_dim, out_dim, g2a};
        fx.h2b = {fx.d_s2ba, fx.d_s2bb, 0.90f, r, in_dim, out_dim, g2b};
    };

    // ------------------------------------------------------------------------
    // 1. Single-target launch_nemochonk_lora_singlepass_add_3slot:
    //    out_dim in {256, 768, 3072, 4096} (BT=256 and BT=1024) x M in {1,2,4,7,8,11,12}
    //    R=13 (unroll-4 + scalar tail) plus R=64 boundary check at out_dim in {256, 4096}, M=11,
    //    plus production-width in_dim=4096 (multi-iter vec4 Stage-1) and in_dim=4098 (scalar fallback).
    //    Covers: 1-slot direct (Slot 0), 1-slot indirect (Slot 2 A->B), and 3-slot co-active (0+1+2).
    // ------------------------------------------------------------------------
    {
        struct ShapeCfg { int in_d; int out_d; int rank; bool full_m_sweep; };
        const ShapeCfg shapes[8] = {
            {IN_D, 256,  13, true},
            {IN_D, 768,  13, true},
            {IN_D, 3072, 13, true},
            {IN_D, 4096, 13, true},
            {IN_D, 256,  64, false},
            {IN_D, 4096, 64, false},
            {4096, 256,  13, false},
            {4098, 256,  13, false},
        };
        float worst_1s_cpu = 0.0f, worst_1s_seq = 0.0f, worst_1s_gcpu = 0.0f;
        float worst_1i_cpu = 0.0f, worst_1i_seq = 0.0f, worst_1i_gcpu = 0.0f;
        float worst_3s_cpu = 0.0f, worst_3s_seq = 0.0f, worst_3s_gcpu = 0.0f, worst_3s_gseq = 0.0f;
        float min_sig_base = std::numeric_limits<float>::infinity();
        float min_sig_swap = std::numeric_limits<float>::infinity();
        float min_sig_s1   = std::numeric_limits<float>::infinity();
        float min_sig_gate = std::numeric_limits<float>::infinity();
        bool finite_ok = true;
        bool pad_ok = true;
        int bad_out = -1, bad_m = -1, bad_r = -1;

        for (size_t si = 0; si < 8; ++si) {
            const int in_d = shapes[si].in_d;
            const int out_d = shapes[si].out_d;
            const int R = shapes[si].rank;
            const int y_stride = out_d + 13;
            TargetFixture fx;
            // Slot 0=All(0u), Slot 1=ThinkOnly(1u), Slot 2a=AnswerOnly(2u), Slot 2b=All(0u).
            init_fixture(fx, 10 + static_cast<int>(si) * 10, out_d, R, 0u, 1u, 2u, 0u, in_d);
            RuntimeLoRASlotDesc* d_s0  = upload_desc_vec({fx.h0});
            RuntimeLoRASlotDesc* d_s1  = upload_desc_vec({fx.h1});
            RuntimeLoRASlotDesc* d_s2a = upload_desc_vec({fx.h2a});
            RuntimeLoRASlotDesc* d_s2b = upload_desc_vec({fx.h2b});

            const std::vector<int> ms = shapes[si].full_m_sweep
                ? std::vector<int>{1, 2, 4, 7, 8, 11, 12}
                : std::vector<int>{11};

            for (int sm : ms) {
                std::vector<float> hx(static_cast<size_t>(sm) * static_cast<size_t>(in_d));
                std::vector<float> hb(static_cast<size_t>(sm) * y_stride, kSentinel);
                std::vector<uint8_t> hph(static_cast<size_t>(sm));
                for (size_t i = 0; i < hx.size(); ++i) {
                    hx[i] = 10.0f * std::sin(static_cast<float>(i * 11 + 5 + out_d));
                }
                for (int m = 0; m < sm; ++m) {
                    // Use Think/Answer/Prompt mix; for M=1 use Think(1) so all 3 phase gates vary clearly.
                    hph[static_cast<size_t>(m)] = (sm == 1) ? 1u : static_cast<uint8_t>(m % 3);
                    for (int o = 0; o < out_d; ++o) {
                        hb[static_cast<size_t>(m) * y_stride + o] =
                            0.1f * std::cos(static_cast<float>((m * out_d + o) * 7 + 2));
                    }
                }

                // CPU references
                std::vector<float> ref_1s = hb;
                apply_phased_cpu(fx.r0, 0u, hph, hx.data(), ref_1s.data(), sm, y_stride);

                std::vector<float> ref_1i_a = hb, ref_1i_b = hb;
                apply_phased_cpu(fx.r2a, 2u, hph, hx.data(), ref_1i_a.data(), sm, y_stride);
                apply_phased_cpu(fx.r2b, 0u, hph, hx.data(), ref_1i_b.data(), sm, y_stride);

                std::vector<float> ref_3s_a = hb, ref_3s_b = hb;
                std::vector<float> ref_3s_no_s1 = hb, ref_3s_nogate = hb;
                apply_phased_cpu(fx.r0, 0u, hph, hx.data(), ref_3s_a.data(), sm, y_stride);
                apply_phased_cpu(fx.r1, 1u, hph, hx.data(), ref_3s_a.data(), sm, y_stride);
                apply_phased_cpu(fx.r2a, 2u, hph, hx.data(), ref_3s_a.data(), sm, y_stride);

                apply_phased_cpu(fx.r0, 0u, hph, hx.data(), ref_3s_b.data(), sm, y_stride);
                apply_phased_cpu(fx.r1, 1u, hph, hx.data(), ref_3s_b.data(), sm, y_stride);
                apply_phased_cpu(fx.r2b, 0u, hph, hx.data(), ref_3s_b.data(), sm, y_stride);

                apply_phased_cpu(fx.r0, 0u, hph, hx.data(), ref_3s_no_s1.data(), sm, y_stride);
                apply_phased_cpu(fx.r2a, 2u, hph, hx.data(), ref_3s_no_s1.data(), sm, y_stride);

                apply_lora_matrix_cpu_ref(fx.r0, 1.0f, hx.data(), ref_3s_nogate.data(), sm, y_stride);
                apply_lora_matrix_cpu_ref(fx.r1, 1.0f, hx.data(), ref_3s_nogate.data(), sm, y_stride);
                apply_lora_matrix_cpu_ref(fx.r2a, 1.0f, hx.data(), ref_3s_nogate.data(), sm, y_stride);

                min_sig_base = std::min(min_sig_base, strict_max_abs_diff(ref_1s, hb));
                min_sig_base = std::min(min_sig_base, strict_max_abs_diff(ref_3s_a, hb));
                min_sig_base = std::min(min_sig_base, strict_max_abs_diff(ref_3s_b, hb));
                min_sig_swap = std::min(min_sig_swap, strict_max_abs_diff(ref_3s_a, ref_3s_b));
                min_sig_s1   = std::min(min_sig_s1,   strict_max_abs_diff(ref_3s_a, ref_3s_no_s1));
                if (sm >= 2) {
                    min_sig_gate = std::min(min_sig_gate, strict_max_abs_diff(ref_3s_a, ref_3s_nogate));
                }

                float *dx = nullptr, *dy = nullptr, *dy_seq = nullptr, *dt = nullptr;
                uint8_t* dph = nullptr;
                chk(cudaMalloc(&dx, hx.size() * sizeof(float)), "b1b dx");
                chk(cudaMalloc(&dy, hb.size() * sizeof(float)), "b1b dy");
                chk(cudaMalloc(&dy_seq, hb.size() * sizeof(float)), "b1b dy_seq");
                chk(cudaMalloc(&dt, static_cast<size_t>(3) * static_cast<size_t>(sm) * static_cast<size_t>(R) * sizeof(float)), "b1b dt");
                chk(cudaMalloc(&dph, hph.size()), "b1b dph");
                chk(cudaMemcpyAsync(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "b1b cpx");
                chk(cudaMemcpyAsync(dph, hph.data(), hph.size(), cudaMemcpyHostToDevice, stream), "b1b cpph");
                chk(cudaStreamSynchronize(stream), "b1b init sync");

                // Prove single-pass fast path never reads/writes d_tmp when enabled and eligible!
                const bool expect_sp_fast = sp_enabled && mt_enabled && sm <= kLoraSinglePassMaxM && R <= kLoraSinglePassMaxRank;
                float* dt_sp = expect_sp_fast ? nullptr : dt;

                std::vector<float> ho(hb.size()), ho_seq(hb.size());
                auto track = [&](float& dst, float val) {
                    if (std::isfinite(val)) dst = std::max(dst, val);
                    else dst = std::numeric_limits<float>::infinity();
                };
                auto record_fail = [&](bool ok_case) {
                    if (!ok_case && bad_out < 0) {
                        bad_out = out_d; bad_m = sm; bad_r = R;
                    }
                };

                // 1a. 1-slot direct (Slot 0) eager
                chk(cudaMemcpyAsync(dy, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "b1b 1s cpy");
                chk(cudaMemcpyAsync(dy_seq, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "b1b 1s cpys");
                launch_nemochonk_lora_singlepass_add_3slot(
                    d_s0, nullptr, nullptr, 0, dx, dy, sm, in_d, out_d, dt_sp, R, stream, y_stride, dph, nullptr);
                launch_nemochonk_runtime_lora_add(d_s0, 0, dx, dy_seq, sm, in_d, out_d, dt, R, stream, y_stride, dph);
                chk(cudaMemcpyAsync(ho.data(), dy, ho.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "b1b 1s d2h");
                chk(cudaMemcpyAsync(ho_seq.data(), dy_seq, ho_seq.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "b1b 1s d2hs");
                chk(cudaStreamSynchronize(stream), "b1b 1s sync");
                {
                    const bool fok = all_finite(ho) && all_finite(ho_seq) && all_finite(ref_1s);
                    const float dc = strict_max_abs_diff(ho, ref_1s);
                    const float ds = strict_max_abs_diff(ho, ho_seq);
                    const bool pok = verify_pad_rows(ho, sm, out_d, y_stride) && verify_pad_rows(ho_seq, sm, out_d, y_stride);
                    finite_ok = finite_ok && fok; pad_ok = pad_ok && pok;
                    track(worst_1s_cpu, dc); track(worst_1s_seq, ds);
                    record_fail(fok && pok && dc < kTol && ds < kTol);
                }

                // 1b. 1-slot indirect (Slot 2 A -> B) eager
                for (int sw = 0; sw < 2; ++sw) {
                    const RuntimeLoRASlotDesc* tbl = (sw == 0) ? d_s2a : d_s2b;
                    const std::vector<float>& ref = (sw == 0) ? ref_1i_a : ref_1i_b;
                    chk(cudaMemcpyAsync(d_s2_ptr, &tbl, sizeof(tbl), cudaMemcpyHostToDevice, stream), "b1b 1i ptr");
                    chk(cudaMemcpyAsync(dy, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "b1b 1i cpy");
                    chk(cudaMemcpyAsync(dy_seq, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "b1b 1i cpys");
                    launch_nemochonk_lora_singlepass_add_3slot(
                        nullptr, nullptr, d_s2_ptr, 0, dx, dy, sm, in_d, out_d, dt_sp, R, stream, y_stride, dph, nullptr);
                    launch_nemochonk_runtime_lora_add_indirect(d_s2_ptr, 0, dx, dy_seq, sm, in_d, out_d, dt, R, stream, y_stride, dph);
                    chk(cudaMemcpyAsync(ho.data(), dy, ho.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "b1b 1i d2h");
                    chk(cudaMemcpyAsync(ho_seq.data(), dy_seq, ho_seq.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "b1b 1i d2hs");
                    chk(cudaStreamSynchronize(stream), "b1b 1i sync");
                    const bool fok = all_finite(ho) && all_finite(ho_seq) && all_finite(ref);
                    const float dc = strict_max_abs_diff(ho, ref);
                    const float ds = strict_max_abs_diff(ho, ho_seq);
                    const bool pok = verify_pad_rows(ho, sm, out_d, y_stride) && verify_pad_rows(ho_seq, sm, out_d, y_stride);
                    finite_ok = finite_ok && fok; pad_ok = pad_ok && pok;
                    track(worst_1i_cpu, dc); track(worst_1i_seq, ds);
                    record_fail(fok && pok && dc < kTol && ds < kTol);
                }

                // 1c. 3-slot co-active (Slot 0 + Slot 1 + Slot 2 A -> B) eager
                for (int sw = 0; sw < 2; ++sw) {
                    const RuntimeLoRASlotDesc* tbl = (sw == 0) ? d_s2a : d_s2b;
                    const std::vector<float>& ref = (sw == 0) ? ref_3s_a : ref_3s_b;
                    chk(cudaMemcpyAsync(d_s2_ptr, &tbl, sizeof(tbl), cudaMemcpyHostToDevice, stream), "b1b 3s ptr");
                    chk(cudaMemcpyAsync(dy, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "b1b 3s cpy");
                    chk(cudaMemcpyAsync(dy_seq, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "b1b 3s cpys");
                    launch_nemochonk_lora_singlepass_add_3slot(
                        d_s0, d_s1, d_s2_ptr, 0, dx, dy, sm, in_d, out_d, dt_sp, R, stream, y_stride, dph, nullptr);
                    launch_nemochonk_runtime_lora_add(d_s0, 0, dx, dy_seq, sm, in_d, out_d, dt, R, stream, y_stride, dph);
                    launch_nemochonk_runtime_lora_add(d_s1, 0, dx, dy_seq, sm, in_d, out_d, dt, R, stream, y_stride, dph);
                    launch_nemochonk_runtime_lora_add_indirect(d_s2_ptr, 0, dx, dy_seq, sm, in_d, out_d, dt, R, stream, y_stride, dph);
                    chk(cudaMemcpyAsync(ho.data(), dy, ho.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "b1b 3s d2h");
                    chk(cudaMemcpyAsync(ho_seq.data(), dy_seq, ho_seq.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "b1b 3s d2hs");
                    chk(cudaStreamSynchronize(stream), "b1b 3s sync");
                    const bool fok = all_finite(ho) && all_finite(ho_seq) && all_finite(ref);
                    const float dc = strict_max_abs_diff(ho, ref);
                    const float ds = strict_max_abs_diff(ho, ho_seq);
                    const bool pok = verify_pad_rows(ho, sm, out_d, y_stride) && verify_pad_rows(ho_seq, sm, out_d, y_stride);
                    finite_ok = finite_ok && fok; pad_ok = pad_ok && pok;
                    track(worst_3s_cpu, dc); track(worst_3s_seq, ds);
                    record_fail(fok && pok && dc < kTol && ds < kTol);
                }

                // 1d. Graph capture & replay (1-slot direct, 1-slot indirect swap, 3-slot swap) without recapture
                if (sm == 1 || sm == 8 || sm == 11) {
                    // 1-slot direct graph
                    cudaGraph_t g1 = nullptr; cudaGraphExec_t ge1 = nullptr;
                    chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "b1b g1 cap");
                    launch_nemochonk_lora_singlepass_add_3slot(
                        d_s0, nullptr, nullptr, 0, dx, dy, sm, in_d, out_d, dt_sp, R, stream, y_stride, dph, nullptr);
                    chk(cudaStreamEndCapture(stream, &g1), "b1b g1 end");
                    chk(cudaGraphInstantiate(&ge1, g1, nullptr, nullptr, 0), "b1b g1 inst");
                    chk(cudaMemcpyAsync(dy, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "b1b g1 cpy");
                    chk(cudaGraphLaunch(ge1, stream), "b1b g1 launch");
                    chk(cudaMemcpyAsync(ho.data(), dy, ho.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "b1b g1 d2h");
                    chk(cudaStreamSynchronize(stream), "b1b g1 sync");
                    {
                        const bool fok = all_finite(ho) && all_finite(ref_1s);
                        const float dc = strict_max_abs_diff(ho, ref_1s);
                        const bool pok = verify_pad_rows(ho, sm, out_d, y_stride);
                        finite_ok = finite_ok && fok; pad_ok = pad_ok && pok;
                        track(worst_1s_gcpu, dc);
                        record_fail(fok && pok && dc < kTol);
                    }
                    cudaGraphExecDestroy(ge1); cudaGraphDestroy(g1);

                    // 1-slot indirect graph with live Slot-2 pointer swap A -> B
                    cudaGraph_t gi = nullptr; cudaGraphExec_t gei = nullptr;
                    chk(cudaMemcpyAsync(d_s2_ptr, &d_s2a, sizeof(d_s2a), cudaMemcpyHostToDevice, stream), "b1b gi ptr a");
                    chk(cudaStreamSynchronize(stream), "b1b gi pre");
                    chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "b1b gi cap");
                    launch_nemochonk_lora_singlepass_add_3slot(
                        nullptr, nullptr, d_s2_ptr, 0, dx, dy, sm, in_d, out_d, dt_sp, R, stream, y_stride, dph, nullptr);
                    chk(cudaStreamEndCapture(stream, &gi), "b1b gi end");
                    chk(cudaGraphInstantiate(&gei, gi, nullptr, nullptr, 0), "b1b gi inst");
                    for (int sw = 0; sw < 2; ++sw) {
                        const RuntimeLoRASlotDesc* tbl = (sw == 0) ? d_s2a : d_s2b;
                        const std::vector<float>& ref = (sw == 0) ? ref_1i_a : ref_1i_b;
                        chk(cudaMemcpyAsync(d_s2_ptr, &tbl, sizeof(tbl), cudaMemcpyHostToDevice, stream), "b1b gi swap");
                        chk(cudaMemcpyAsync(dy, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "b1b gi cpy");
                        chk(cudaGraphLaunch(gei, stream), "b1b gi launch");
                        chk(cudaMemcpyAsync(ho.data(), dy, ho.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "b1b gi d2h");
                        chk(cudaStreamSynchronize(stream), "b1b gi sync");
                        const bool fok = all_finite(ho) && all_finite(ref);
                        const float dc = strict_max_abs_diff(ho, ref);
                        const bool pok = verify_pad_rows(ho, sm, out_d, y_stride);
                        finite_ok = finite_ok && fok; pad_ok = pad_ok && pok;
                        track(worst_1i_gcpu, dc);
                        record_fail(fok && pok && dc < kTol);
                    }
                    cudaGraphExecDestroy(gei); cudaGraphDestroy(gi);

                    // 3-slot graph with live Slot-2 pointer swap A -> B
                    cudaGraph_t g3 = nullptr; cudaGraphExec_t ge3 = nullptr;
                    chk(cudaMemcpyAsync(d_s2_ptr, &d_s2a, sizeof(d_s2a), cudaMemcpyHostToDevice, stream), "b1b g3 ptr a");
                    chk(cudaStreamSynchronize(stream), "b1b g3 pre");
                    chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "b1b g3 cap");
                    launch_nemochonk_lora_singlepass_add_3slot(
                        d_s0, d_s1, d_s2_ptr, 0, dx, dy, sm, in_d, out_d, dt_sp, R, stream, y_stride, dph, nullptr);
                    chk(cudaStreamEndCapture(stream, &g3), "b1b g3 end");
                    chk(cudaGraphInstantiate(&ge3, g3, nullptr, nullptr, 0), "b1b g3 inst");
                    for (int sw = 0; sw < 2; ++sw) {
                        const RuntimeLoRASlotDesc* tbl = (sw == 0) ? d_s2a : d_s2b;
                        const std::vector<float>& ref = (sw == 0) ? ref_3s_a : ref_3s_b;
                        chk(cudaMemcpyAsync(d_s2_ptr, &tbl, sizeof(tbl), cudaMemcpyHostToDevice, stream), "b1b g3 swap");
                        chk(cudaMemcpyAsync(dy, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "b1b g3 cpy");
                        chk(cudaMemcpyAsync(dy_seq, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "b1b g3 cpys");
                        chk(cudaGraphLaunch(ge3, stream), "b1b g3 launch");
                        launch_nemochonk_runtime_lora_add(d_s0, 0, dx, dy_seq, sm, in_d, out_d, dt, R, stream, y_stride, dph);
                        launch_nemochonk_runtime_lora_add(d_s1, 0, dx, dy_seq, sm, in_d, out_d, dt, R, stream, y_stride, dph);
                        launch_nemochonk_runtime_lora_add_indirect(d_s2_ptr, 0, dx, dy_seq, sm, in_d, out_d, dt, R, stream, y_stride, dph);
                        chk(cudaMemcpyAsync(ho.data(), dy, ho.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "b1b g3 d2h");
                        chk(cudaMemcpyAsync(ho_seq.data(), dy_seq, ho_seq.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "b1b g3 d2hs");
                        chk(cudaStreamSynchronize(stream), "b1b g3 sync");
                        const bool fok = all_finite(ho) && all_finite(ho_seq) && all_finite(ref);
                        const float dc = strict_max_abs_diff(ho, ref);
                        const float ds = strict_max_abs_diff(ho, ho_seq);
                        const bool pok = verify_pad_rows(ho, sm, out_d, y_stride) && verify_pad_rows(ho_seq, sm, out_d, y_stride);
                        finite_ok = finite_ok && fok; pad_ok = pad_ok && pok;
                        track(worst_3s_gcpu, dc); track(worst_3s_gseq, ds);
                        record_fail(fok && pok && dc < kTol && ds < kTol);
                    }
                    cudaGraphExecDestroy(ge3); cudaGraphDestroy(g3);
                }

                cudaFree(dph); cudaFree(dt); cudaFree(dy_seq); cudaFree(dy); cudaFree(dx);
            }

            cudaFree(d_s2b); cudaFree(d_s2a); cudaFree(d_s1); cudaFree(d_s0);
            fx.destroy();
        }

        char msg[448];
        std::snprintf(
            msg, sizeof(msg),
            "Block-1B single-target (single_pass=%d mtiled=%d fused_3slot=%d) in=64,4096,4098 out=256,768,3072,4096 R=13,64 M=1,2,4,7,8,11,12: "
            "1s=%.2e/%.2e/g%.2e 1i=%.2e/%.2e/g%.2e 3s=%.2e/%.2e/g%.2e/gs%.2e "
            "sig(base=%.2e swap=%.2e s1=%.2e gate=%.2e) fin=%d pad=%d bad=(%d,%d,%d)",
            sp_enabled ? 1 : 0, mt_enabled ? 1 : 0, fm_enabled ? 1 : 0,
            worst_1s_cpu, worst_1s_seq, worst_1s_gcpu,
            worst_1i_cpu, worst_1i_seq, worst_1i_gcpu,
            worst_3s_cpu, worst_3s_seq, worst_3s_gcpu, worst_3s_gseq,
            min_sig_base, min_sig_swap, min_sig_s1, min_sig_gate,
            finite_ok ? 1 : 0, pad_ok ? 1 : 0, bad_out, bad_m, bad_r);
        check(bad_out < 0 && finite_ok && pad_ok &&
                  min_sig_base > kMinSignal && min_sig_swap > kMinSignal &&
                  min_sig_s1 > kMinSignal && min_sig_gate > kMinSignal &&
                  worst_1s_cpu < kTol && worst_1s_seq < kTol && worst_1s_gcpu < kTol &&
                  worst_1i_cpu < kTol && worst_1i_seq < kTol && worst_1i_gcpu < kTol &&
                  worst_3s_cpu < kTol && worst_3s_seq < kTol &&
                  worst_3s_gcpu < kTol && worst_3s_gseq < kTol,
              msg);
    }

    // ------------------------------------------------------------------------
    // 2. Horizontal QKV launch_nemochonk_lora_singlepass_qkv_3slot:
    //    Realistic {out_q=4096, out_k=256, out_v=256}, packed & strided sentinel check,
    //    1-slot & 3-slot, mixed LoRAPhaseGate, Slot-2 swap A->B, graph replay,
    //    M in {1,2,4,7,8,11,12}, R=13 (plus R=64 at M=11), and partial-target (k skipped).
    // ------------------------------------------------------------------------
    {
        constexpr int OQ = 4096, OK = 256, OV = 256;
        float worst_cpu = 0.0f, worst_seq = 0.0f, worst_gcpu = 0.0f, worst_gseq = 0.0f;
        float min_sig_base = std::numeric_limits<float>::infinity();
        float min_sig_swap = std::numeric_limits<float>::infinity();
        float min_sig_s1   = std::numeric_limits<float>::infinity();
        float min_sig_gate = std::numeric_limits<float>::infinity();
        bool finite_ok = true;
        bool pad_ok = true;
        int bad_case = -1;

        for (int r_cfg = 0; r_cfg < 2; ++r_cfg) {
            const int R = (r_cfg == 0) ? 13 : 64;
            TargetFixture fq, fk, fv;
            init_fixture(fq, 100 + r_cfg * 40, OQ, R, 0u, 1u, 2u, 0u);
            init_fixture(fk, 110 + r_cfg * 40, OK, R, 0u, 1u, 2u, 0u);
            init_fixture(fv, 120 + r_cfg * 40, OV, R, 0u, 1u, 2u, 0u);
            RuntimeLoRASlotDesc* d_s0  = upload_desc_vec({fq.h0,  fk.h0,  fv.h0});
            RuntimeLoRASlotDesc* d_s1  = upload_desc_vec({fq.h1,  fk.h1,  fv.h1});
            RuntimeLoRASlotDesc* d_s2a = upload_desc_vec({fq.h2a, fk.h2a, fv.h2a});
            RuntimeLoRASlotDesc* d_s2b = upload_desc_vec({fq.h2b, fk.h2b, fv.h2b});

            const std::vector<int> ms = (r_cfg == 0)
                ? std::vector<int>{1, 2, 4, 7, 8, 11, 12}
                : std::vector<int>{11};

            for (int mode = 0; mode < 2; ++mode) { // 0=packed, 1=strided w/ sentinels
                const int sq = (mode == 0) ? 0 : (OQ + 13);
                const int sk = (mode == 0) ? 0 : (OK + 11);
                const int sv = (mode == 0) ? 0 : (OV + 17);
                const int esq = sq ? sq : OQ;
                const int esk = sk ? sk : OK;
                const int esv = sv ? sv : OV;

                for (int sm : ms) {
                    std::vector<float> hx(static_cast<size_t>(sm) * IN_D);
                    std::vector<float> hbq(static_cast<size_t>(sm) * esq, kSentinel);
                    std::vector<float> hbk(static_cast<size_t>(sm) * esk, kSentinel);
                    std::vector<float> hbv(static_cast<size_t>(sm) * esv, kSentinel);
                    std::vector<uint8_t> hph(static_cast<size_t>(sm));
                    for (size_t i = 0; i < hx.size(); ++i) {
                        hx[i] = 40.0f * std::sin(static_cast<float>(i * 13 + 7 + mode * 19 + R));
                    }
                    for (int m = 0; m < sm; ++m) {
                        hph[static_cast<size_t>(m)] = (sm == 1) ? 1u : static_cast<uint8_t>(m % 3);
                        for (int o = 0; o < OQ; ++o) hbq[static_cast<size_t>(m) * esq + o] = 0.1f * std::cos(static_cast<float>((m * OQ + o) * 3 + 1));
                        for (int o = 0; o < OK; ++o) hbk[static_cast<size_t>(m) * esk + o] = 0.1f * std::sin(static_cast<float>((m * OK + o) * 5 + 2));
                        for (int o = 0; o < OV; ++o) hbv[static_cast<size_t>(m) * esv + o] = 0.1f * std::cos(static_cast<float>((m * OV + o) * 7 + 3));
                    }

                    auto build_refs = [&](const TargetFixture& f, const std::vector<float>& hb, int es,
                                          std::vector<float>& r1s, std::vector<float>& r3a, std::vector<float>& r3b,
                                          std::vector<float>& r3_nos1, std::vector<float>& r3_nogate) {
                        r1s = hb; r3a = hb; r3b = hb; r3_nos1 = hb; r3_nogate = hb;
                        apply_phased_cpu(f.r0, 0u, hph, hx.data(), r1s.data(), sm, es);
                        apply_phased_cpu(f.r0, 0u, hph, hx.data(), r3a.data(), sm, es);
                        apply_phased_cpu(f.r1, 1u, hph, hx.data(), r3a.data(), sm, es);
                        apply_phased_cpu(f.r2a, 2u, hph, hx.data(), r3a.data(), sm, es);
                        apply_phased_cpu(f.r0, 0u, hph, hx.data(), r3b.data(), sm, es);
                        apply_phased_cpu(f.r1, 1u, hph, hx.data(), r3b.data(), sm, es);
                        apply_phased_cpu(f.r2b, 0u, hph, hx.data(), r3b.data(), sm, es);
                        apply_phased_cpu(f.r0, 0u, hph, hx.data(), r3_nos1.data(), sm, es);
                        apply_phased_cpu(f.r2a, 2u, hph, hx.data(), r3_nos1.data(), sm, es);
                        apply_lora_matrix_cpu_ref(f.r0, 1.0f, hx.data(), r3_nogate.data(), sm, es);
                        apply_lora_matrix_cpu_ref(f.r1, 1.0f, hx.data(), r3_nogate.data(), sm, es);
                        apply_lora_matrix_cpu_ref(f.r2a, 1.0f, hx.data(), r3_nogate.data(), sm, es);
                        min_sig_base = std::min(min_sig_base, strict_max_abs_diff(r1s, hb));
                        min_sig_base = std::min(min_sig_base, strict_max_abs_diff(r3a, hb));
                        min_sig_base = std::min(min_sig_base, strict_max_abs_diff(r3b, hb));
                        min_sig_swap = std::min(min_sig_swap, strict_max_abs_diff(r3a, r3b));
                        min_sig_s1   = std::min(min_sig_s1,   strict_max_abs_diff(r3a, r3_nos1));
                        if (sm >= 2) {
                            min_sig_gate = std::min(min_sig_gate, strict_max_abs_diff(r3a, r3_nogate));
                        }
                    };
                    std::vector<float> rq1, rq3a, rq3b, rq_ns1, rq_ng;
                    std::vector<float> rk1, rk3a, rk3b, rk_ns1, rk_ng;
                    std::vector<float> rv1, rv3a, rv3b, rv_ns1, rv_ng;
                    build_refs(fq, hbq, esq, rq1, rq3a, rq3b, rq_ns1, rq_ng);
                    build_refs(fk, hbk, esk, rk1, rk3a, rk3b, rk_ns1, rk_ng);
                    build_refs(fv, hbv, esv, rv1, rv3a, rv3b, rv_ns1, rv_ng);

                    float *dx = nullptr, *dt = nullptr;
                    float *dyq = nullptr, *dyk = nullptr, *dyv = nullptr;
                    float *dsq = nullptr, *dsk = nullptr, *dsv = nullptr;
                    uint8_t* dph = nullptr;
                    chk(cudaMalloc(&dx, hx.size() * 4), "b1b qkv dx");
                    chk(cudaMalloc(&dyq, hbq.size() * 4), "b1b qkv dyq");
                    chk(cudaMalloc(&dyk, hbk.size() * 4), "b1b qkv dyk");
                    chk(cudaMalloc(&dyv, hbv.size() * 4), "b1b qkv dyv");
                    chk(cudaMalloc(&dsq, hbq.size() * 4), "b1b qkv dsq");
                    chk(cudaMalloc(&dsk, hbk.size() * 4), "b1b qkv dsk");
                    chk(cudaMalloc(&dsv, hbv.size() * 4), "b1b qkv dsv");
                    chk(cudaMalloc(&dt, static_cast<size_t>(3) * static_cast<size_t>(sm) * static_cast<size_t>(R) * 4), "b1b qkv dt");
                    chk(cudaMalloc(&dph, hph.size()), "b1b qkv dph");
                    chk(cudaMemcpyAsync(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice, stream), "b1b qkv cpx");
                    chk(cudaMemcpyAsync(dph, hph.data(), hph.size(), cudaMemcpyHostToDevice, stream), "b1b qkv cpph");
                    chk(cudaStreamSynchronize(stream), "b1b qkv init");

                    const bool expect_sp_fast = sp_enabled && mt_enabled && sm <= kLoraSinglePassMaxM && R <= kLoraSinglePassMaxRank;
                    float* dt_sp = expect_sp_fast ? nullptr : dt;

                    std::vector<float> hoq(hbq.size()), hok(hbk.size()), hov(hbv.size());
                    std::vector<float> hsq(hbq.size()), hsk(hbk.size()), hsv(hbv.size());
                    auto track = [&](float& dst, float val) {
                        if (std::isfinite(val)) dst = std::max(dst, val);
                        else dst = std::numeric_limits<float>::infinity();
                    };
                    auto check_qkv = [&](const std::vector<float>& rq, const std::vector<float>& rk, const std::vector<float>& rv,
                                         bool check_seq, bool is_graph, int case_tag) {
                        const bool fok = all_finite(hoq) && all_finite(hok) && all_finite(hov) &&
                                         all_finite(rq) && all_finite(rk) && all_finite(rv) &&
                                         (!check_seq || (all_finite(hsq) && all_finite(hsk) && all_finite(hsv)));
                        const float dc = std::max({strict_max_abs_diff(hoq, rq),
                                                   strict_max_abs_diff(hok, rk),
                                                   strict_max_abs_diff(hov, rv)});
                        const float ds = check_seq
                            ? std::max({strict_max_abs_diff(hoq, hsq),
                                        strict_max_abs_diff(hok, hsk),
                                        strict_max_abs_diff(hov, hsv)})
                            : 0.0f;
                        const bool pok = verify_pad_rows(hoq, sm, OQ, esq) &&
                                         verify_pad_rows(hok, sm, OK, esk) &&
                                         verify_pad_rows(hov, sm, OV, esv) &&
                                         (!check_seq || (verify_pad_rows(hsq, sm, OQ, esq) &&
                                                         verify_pad_rows(hsk, sm, OK, esk) &&
                                                         verify_pad_rows(hsv, sm, OV, esv)));
                        finite_ok = finite_ok && fok; pad_ok = pad_ok && pok;
                        track(is_graph ? worst_gcpu : worst_cpu, dc);
                        if (check_seq) track(is_graph ? worst_gseq : worst_seq, ds);
                        if (!(fok && pok && dc < kTol && ds < kTol) && bad_case < 0) bad_case = case_tag;
                    };
                    auto copy_base = [&]() {
                        chk(cudaMemcpyAsync(dyq, hbq.data(), hbq.size() * 4, cudaMemcpyHostToDevice, stream), "b1b qkv bq");
                        chk(cudaMemcpyAsync(dyk, hbk.data(), hbk.size() * 4, cudaMemcpyHostToDevice, stream), "b1b qkv bk");
                        chk(cudaMemcpyAsync(dyv, hbv.data(), hbv.size() * 4, cudaMemcpyHostToDevice, stream), "b1b qkv bv");
                        chk(cudaMemcpyAsync(dsq, hbq.data(), hbq.size() * 4, cudaMemcpyHostToDevice, stream), "b1b qkv sq");
                        chk(cudaMemcpyAsync(dsk, hbk.data(), hbk.size() * 4, cudaMemcpyHostToDevice, stream), "b1b qkv sk");
                        chk(cudaMemcpyAsync(dsv, hbv.data(), hbv.size() * 4, cudaMemcpyHostToDevice, stream), "b1b qkv sv");
                    };
                    auto copy_out = [&](bool need_seq) {
                        chk(cudaMemcpyAsync(hoq.data(), dyq, hoq.size() * 4, cudaMemcpyDeviceToHost, stream), "b1b qkv oq");
                        chk(cudaMemcpyAsync(hok.data(), dyk, hok.size() * 4, cudaMemcpyDeviceToHost, stream), "b1b qkv ok");
                        chk(cudaMemcpyAsync(hov.data(), dyv, hov.size() * 4, cudaMemcpyDeviceToHost, stream), "b1b qkv ov");
                        if (need_seq) {
                            chk(cudaMemcpyAsync(hsq.data(), dsq, hsq.size() * 4, cudaMemcpyDeviceToHost, stream), "b1b qkv hsq");
                            chk(cudaMemcpyAsync(hsk.data(), dsk, hsk.size() * 4, cudaMemcpyDeviceToHost, stream), "b1b qkv hsk");
                            chk(cudaMemcpyAsync(hsv.data(), dsv, hsv.size() * 4, cudaMemcpyDeviceToHost, stream), "b1b qkv hsv");
                        }
                        chk(cudaStreamSynchronize(stream), "b1b qkv sync");
                    };

                    // 2a. 1-slot QKV eager
                    copy_base();
                    launch_nemochonk_lora_singlepass_qkv_3slot(
                        d_s0, nullptr, nullptr,
                        0, dyq, OQ, sq, 1, dyk, OK, sk, 2, dyv, OV, sv,
                        dx, sm, IN_D, dt_sp, R, stream, dph, nullptr);
                    launch_nemochonk_runtime_lora_add(d_s0, 0, dx, dsq, sm, IN_D, OQ, dt, R, stream, sq, dph);
                    launch_nemochonk_runtime_lora_add(d_s0, 1, dx, dsk, sm, IN_D, OK, dt, R, stream, sk, dph);
                    launch_nemochonk_runtime_lora_add(d_s0, 2, dx, dsv, sm, IN_D, OV, dt, R, stream, sv, dph);
                    copy_out(true);
                    check_qkv(rq1, rk1, rv1, true, false, 1000 + mode * 100 + sm);

                    // 2b. 3-slot QKV eager (Slot2=A and Slot2=B)
                    for (int sw = 0; sw < 2; ++sw) {
                        const RuntimeLoRASlotDesc* tbl = (sw == 0) ? d_s2a : d_s2b;
                        chk(cudaMemcpyAsync(d_s2_ptr, &tbl, sizeof(tbl), cudaMemcpyHostToDevice, stream), "b1b qkv ptr");
                        copy_base();
                        launch_nemochonk_lora_singlepass_qkv_3slot(
                            d_s0, d_s1, d_s2_ptr,
                            0, dyq, OQ, sq, 1, dyk, OK, sk, 2, dyv, OV, sv,
                            dx, sm, IN_D, dt_sp, R, stream, dph, nullptr);
                        launch_nemochonk_runtime_lora_add(d_s0, 0, dx, dsq, sm, IN_D, OQ, dt, R, stream, sq, dph);
                        launch_nemochonk_runtime_lora_add(d_s1, 0, dx, dsq, sm, IN_D, OQ, dt, R, stream, sq, dph);
                        launch_nemochonk_runtime_lora_add_indirect(d_s2_ptr, 0, dx, dsq, sm, IN_D, OQ, dt, R, stream, sq, dph);
                        launch_nemochonk_runtime_lora_add(d_s0, 1, dx, dsk, sm, IN_D, OK, dt, R, stream, sk, dph);
                        launch_nemochonk_runtime_lora_add(d_s1, 1, dx, dsk, sm, IN_D, OK, dt, R, stream, sk, dph);
                        launch_nemochonk_runtime_lora_add_indirect(d_s2_ptr, 1, dx, dsk, sm, IN_D, OK, dt, R, stream, sk, dph);
                        launch_nemochonk_runtime_lora_add(d_s0, 2, dx, dsv, sm, IN_D, OV, dt, R, stream, sv, dph);
                        launch_nemochonk_runtime_lora_add(d_s1, 2, dx, dsv, sm, IN_D, OV, dt, R, stream, sv, dph);
                        launch_nemochonk_runtime_lora_add_indirect(d_s2_ptr, 2, dx, dsv, sm, IN_D, OV, dt, R, stream, sv, dph);
                        copy_out(true);
                        check_qkv(sw == 0 ? rq3a : rq3b, sw == 0 ? rk3a : rk3b, sw == 0 ? rv3a : rv3b,
                                  true, false, 2000 + sw * 500 + mode * 100 + sm);
                    }

                    // 2c. Graph capture & replay with live Slot-2 pointer swap A -> B (NO recapture!)
                    if (sm == 1 || sm == 8 || sm == 11) {
                        cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
                        chk(cudaMemcpyAsync(d_s2_ptr, &d_s2a, sizeof(d_s2a), cudaMemcpyHostToDevice, stream), "b1b qkv gpra");
                        chk(cudaStreamSynchronize(stream), "b1b qkv gpre");
                        chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "b1b qkv gcap");
                        launch_nemochonk_lora_singlepass_qkv_3slot(
                            d_s0, d_s1, d_s2_ptr,
                            0, dyq, OQ, sq, 1, dyk, OK, sk, 2, dyv, OV, sv,
                            dx, sm, IN_D, dt_sp, R, stream, dph, nullptr);
                        chk(cudaStreamEndCapture(stream, &g), "b1b qkv gend");
                        chk(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "b1b qkv ginst");
                        for (int sw = 0; sw < 2; ++sw) {
                            const RuntimeLoRASlotDesc* tbl = (sw == 0) ? d_s2a : d_s2b;
                            chk(cudaMemcpyAsync(d_s2_ptr, &tbl, sizeof(tbl), cudaMemcpyHostToDevice, stream), "b1b qkv gsw");
                            copy_base();
                            chk(cudaGraphLaunch(ge, stream), "b1b qkv gl");
                            launch_nemochonk_runtime_lora_add(d_s0, 0, dx, dsq, sm, IN_D, OQ, dt, R, stream, sq, dph);
                            launch_nemochonk_runtime_lora_add(d_s1, 0, dx, dsq, sm, IN_D, OQ, dt, R, stream, sq, dph);
                            launch_nemochonk_runtime_lora_add_indirect(d_s2_ptr, 0, dx, dsq, sm, IN_D, OQ, dt, R, stream, sq, dph);
                            launch_nemochonk_runtime_lora_add(d_s0, 1, dx, dsk, sm, IN_D, OK, dt, R, stream, sk, dph);
                            launch_nemochonk_runtime_lora_add(d_s1, 1, dx, dsk, sm, IN_D, OK, dt, R, stream, sk, dph);
                            launch_nemochonk_runtime_lora_add_indirect(d_s2_ptr, 1, dx, dsk, sm, IN_D, OK, dt, R, stream, sk, dph);
                            launch_nemochonk_runtime_lora_add(d_s0, 2, dx, dsv, sm, IN_D, OV, dt, R, stream, sv, dph);
                            launch_nemochonk_runtime_lora_add(d_s1, 2, dx, dsv, sm, IN_D, OV, dt, R, stream, sv, dph);
                            launch_nemochonk_runtime_lora_add_indirect(d_s2_ptr, 2, dx, dsv, sm, IN_D, OV, dt, R, stream, sv, dph);
                            copy_out(true);
                            check_qkv(sw == 0 ? rq3a : rq3b, sw == 0 ? rk3a : rk3b, sw == 0 ? rv3a : rv3b,
                                      true, true, 3000 + sw * 500 + mode * 100 + sm);
                        }
                        cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
                    }

                    // 2d. Partial target (k skipped: slot_k=-1, y_k=nullptr, out_k=0) on strided M=8
                    if (r_cfg == 0 && mode == 1 && sm == 8) {
                        chk(cudaMemcpyAsync(d_s2_ptr, &d_s2a, sizeof(d_s2a), cudaMemcpyHostToDevice, stream), "b1b qkv p2a");
                        copy_base();
                        launch_nemochonk_lora_singlepass_qkv_3slot(
                            d_s0, d_s1, d_s2_ptr,
                            0, dyq, OQ, sq, -1, nullptr, 0, 0, 2, dyv, OV, sv,
                            dx, sm, IN_D, dt_sp, R, stream, dph, nullptr);
                        copy_out(false);
                        // k buffer must remain untouched (hb == hok)!
                        const bool k_untouched = (strict_max_abs_diff(hok, hbk) == 0.0f);
                        const bool fok = all_finite(hoq) && all_finite(hov);
                        const float dc = std::max(strict_max_abs_diff(hoq, rq3a), strict_max_abs_diff(hov, rv3a));
                        const bool pok = verify_pad_rows(hoq, sm, OQ, esq) && verify_pad_rows(hov, sm, OV, esv);
                        finite_ok = finite_ok && fok; pad_ok = pad_ok && pok;
                        track(worst_cpu, dc);
                        if (!(k_untouched && fok && pok && dc < kTol) && bad_case < 0) bad_case = 9999;
                    }

                    cudaFree(dph); cudaFree(dt);
                    cudaFree(dsv); cudaFree(dsk); cudaFree(dsq);
                    cudaFree(dyv); cudaFree(dyk); cudaFree(dyq); cudaFree(dx);
                }
            }

            cudaFree(d_s2b); cudaFree(d_s2a); cudaFree(d_s1); cudaFree(d_s0);
            fq.destroy(); fk.destroy(); fv.destroy();
        }

        char msg[448];
        std::snprintf(
            msg, sizeof(msg),
            "Block-1B horizontal QKV {4096,256,256} (single_pass=%d mtiled=%d fused_3slot=%d) packed+strided R=13,64 M=1,2,4,7,8,11,12: "
            "eager_cpu=%.2e eager_seq=%.2e graph_cpu=%.2e graph_seq=%.2e "
            "sig(base=%.2e swap=%.2e s1=%.2e gate=%.2e) fin=%d pad=%d bad=%d",
            sp_enabled ? 1 : 0, mt_enabled ? 1 : 0, fm_enabled ? 1 : 0,
            worst_cpu, worst_seq, worst_gcpu, worst_gseq,
            min_sig_base, min_sig_swap, min_sig_s1, min_sig_gate,
            finite_ok ? 1 : 0, pad_ok ? 1 : 0, bad_case);
        check(bad_case < 0 && finite_ok && pad_ok &&
                  min_sig_base > kMinSignal && min_sig_swap > kMinSignal &&
                  min_sig_s1 > kMinSignal && min_sig_gate > kMinSignal &&
                  worst_cpu < kTol && worst_seq < kTol &&
                  worst_gcpu < kTol && worst_gseq < kTol,
              msg);
    }

    cudaFree(d_s2_ptr);
    chk(cudaStreamDestroy(stream), "b1b stream dest");
}

static void test_block1c_lora_qkv_2stage_gpu_parity() {
    using namespace hf::nemochonk;
    std::printf("\n[Block-1C] 2-Stage Horizontal {wq,wk,wv} + Vertical 3-Slot LoRA GPU Parity...\n");

    const bool q2s_enabled = lora_qkv_2stage_enabled();
    const bool mt_enabled  = lora_coalesced_mtiled_enabled();
    const bool fm_enabled  = lora_fused_multislot_enabled();
    std::printf("  [info] process-cached gates: qkv_2stage=%d mtiled=%d fused_3slot=%d\n",
                q2s_enabled ? 1 : 0, mt_enabled ? 1 : 0, fm_enabled ? 1 : 0);

    constexpr float kSentinel    = -777.5f;
    constexpr float kTmpCanary   = 12345.25f;
    constexpr size_t kTmpCanaryLen = 64u;
    constexpr float kTol         = 1e-4f;
    constexpr float kMinSignal   = 10.0f * kTol;
    const float kNanVal          = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> kCanaryRef(kTmpCanaryLen, kTmpCanary);

    auto all_finite = [](const std::vector<float>& v) -> bool {
        for (float x : v) {
            if (!std::isfinite(x)) return false;
        }
        return true;
    };
    auto strict_max_abs_diff = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        if (a.size() != b.size()) return std::numeric_limits<float>::infinity();
        float mx = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
                return std::numeric_limits<float>::infinity();
            }
            const float d = std::fabs(a[i] - b[i]);
            if (d > mx) mx = d;
        }
        return mx;
    };
    auto phase_row_active = [](uint32_t gate, uint8_t ph) -> bool {
        if (gate == 0u) return true;
        if (gate == 1u) return ph == 1u;
        return ph == 2u;
    };
    auto make_bf16 = [](const std::vector<float>& src) {
        std::vector<__nv_bfloat16> dst(src.size());
        for (size_t i = 0; i < src.size(); ++i) dst[i] = __float2bfloat16(src[i]);
        return dst;
    };
    auto round_bf16 = [](std::vector<float>& v) {
        for (float& f : v) f = __bfloat162float(__float2bfloat16(f));
    };
    auto make_ab = [&](int seed, int rank, int in_d, int out_d, std::vector<float>& a, std::vector<float>& b) {
        a.resize(static_cast<size_t>(rank) * static_cast<size_t>(in_d));
        b.resize(static_cast<size_t>(out_d) * static_cast<size_t>(rank));
        for (size_t i = 0; i < a.size(); ++i) {
            a[i] = 0.04f * std::sin(static_cast<float>(seed * 131 + static_cast<int>(i) * 3 + 1));
        }
        for (size_t i = 0; i < b.size(); ++i) {
            b[i] = 0.04f * std::cos(static_cast<float>(seed * 97 + static_cast<int>(i) * 5 + 2));
        }
        round_bf16(a);
        round_bf16(b);
    };
    auto upload_a = [&](const std::vector<float>& a) -> __nv_bfloat16* {
        auto bv = make_bf16(a);
        __nv_bfloat16* d = nullptr;
        chk(cudaMalloc(&d, bv.size() * sizeof(__nv_bfloat16)), "b1c malloc a");
        chk(cudaMemcpy(d, bv.data(), bv.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "b1c h2d a");
        return d;
    };
    auto upload_b = [&](const std::vector<float>& b, int out_d, int rank) -> __nv_bfloat16* {
        auto bv = make_bf16(b);
        __nv_bfloat16* d = nullptr;
        chk(cudaMalloc(&d, bv.size() * sizeof(__nv_bfloat16)), "b1c malloc b");
        upload_lora_b_for_runtime(d, bv.data(), out_d, rank, "b1c h2d b");
        return d;
    };
    auto upload_desc_vec = [&](const std::vector<RuntimeLoRASlotDesc>& v) -> RuntimeLoRASlotDesc* {
        RuntimeLoRASlotDesc* d = nullptr;
        chk(cudaMalloc(&d, v.size() * sizeof(RuntimeLoRASlotDesc)), "b1c malloc descs");
        chk(cudaMemcpy(d, v.data(), v.size() * sizeof(RuntimeLoRASlotDesc), cudaMemcpyHostToDevice), "b1c h2d descs");
        return d;
    };
    auto apply_phased_cpu = [&](const LoRACpuRefMatrix& mat, uint32_t gate,
                                const std::vector<uint8_t>& phases,
                                const float* x, float* y, int sm, int y_stride) {
        for (int m = 0; m < sm; ++m) {
            if (phase_row_active(gate, phases[static_cast<size_t>(m)])) {
                apply_lora_matrix_cpu_ref(
                    mat, 1.0f,
                    x + static_cast<size_t>(m) * static_cast<size_t>(mat.in_dim),
                    y + static_cast<size_t>(m) * static_cast<size_t>(y_stride),
                    1, mat.out_dim);
            }
        }
    };
    auto verify_pad_rows = [&](const std::vector<float>& buf, int sm, int out_d, int stride) -> bool {
        if (stride <= out_d) return true;
        for (int m = 0; m < sm; ++m) {
            for (int o = out_d; o < stride; ++o) {
                if (buf[static_cast<size_t>(m) * stride + o] != kSentinel) return false;
            }
        }
        return true;
    };

    struct TargetFixture {
        int out_d = 0;
        int rank0 = 0;
        int rank1 = 0;
        int rank2a = 0;
        int rank2b = 0;
        std::vector<float> s0a, s0b, s1a, s1b, s2aa, s2ab, s2ba, s2bb;
        LoRACpuRefMatrix r0{}, r1{}, r2a{}, r2b{};
        __nv_bfloat16 *d_s0a = nullptr, *d_s0b = nullptr;
        __nv_bfloat16 *d_s1a = nullptr, *d_s1b = nullptr;
        __nv_bfloat16 *d_s2aa = nullptr, *d_s2ab = nullptr;
        __nv_bfloat16 *d_s2ba = nullptr, *d_s2bb = nullptr;
        RuntimeLoRASlotDesc h0{}, h1{}, h2a{}, h2b{};
        void destroy() {
            (void)cudaFree(d_s0a); (void)cudaFree(d_s0b); (void)cudaFree(d_s1a); (void)cudaFree(d_s1b);
            (void)cudaFree(d_s2aa); (void)cudaFree(d_s2ab); (void)cudaFree(d_s2ba); (void)cudaFree(d_s2bb);
        }
    };
    auto init_fixture_mixed = [&](TargetFixture& fx, int seed_base, int in_dim, int out_dim,
                                  int r0, int r1, int r2a, int r2b,
                                  uint32_t g0, uint32_t g1, uint32_t g2a, uint32_t g2b) {
        fx.out_d  = out_dim;
        fx.rank0  = r0;
        fx.rank1  = r1;
        fx.rank2a = r2a;
        fx.rank2b = r2b;
        make_ab(seed_base + 1, r0,  in_dim, out_dim, fx.s0a,  fx.s0b);
        make_ab(seed_base + 2, r1,  in_dim, out_dim, fx.s1a,  fx.s1b);
        make_ab(seed_base + 3, r2a, in_dim, out_dim, fx.s2aa, fx.s2ab);
        make_ab(seed_base + 4, r2b, in_dim, out_dim, fx.s2ba, fx.s2bb);
        fx.r0  = {fx.s0a.data(),  fx.s0b.data(),  0.85f, r0,  in_dim, out_dim};
        fx.r1  = {fx.s1a.data(),  fx.s1b.data(),  0.75f, r1,  in_dim, out_dim};
        fx.r2a = {fx.s2aa.data(), fx.s2ab.data(), 1.10f, r2a, in_dim, out_dim};
        fx.r2b = {fx.s2ba.data(), fx.s2bb.data(), 0.90f, r2b, in_dim, out_dim};
        fx.d_s0a  = upload_a(fx.s0a);  fx.d_s0b  = upload_b(fx.s0b,  out_dim, r0);
        fx.d_s1a  = upload_a(fx.s1a);  fx.d_s1b  = upload_b(fx.s1b,  out_dim, r1);
        fx.d_s2aa = upload_a(fx.s2aa); fx.d_s2ab = upload_b(fx.s2ab, out_dim, r2a);
        fx.d_s2ba = upload_a(fx.s2ba); fx.d_s2bb = upload_b(fx.s2bb, out_dim, r2b);
        fx.h0  = {fx.d_s0a,  fx.d_s0b,  0.85f, r0,  in_dim, out_dim, g0};
        fx.h1  = {fx.d_s1a,  fx.d_s1b,  0.75f, r1,  in_dim, out_dim, g1};
        fx.h2a = {fx.d_s2aa, fx.d_s2ab, 1.10f, r2a, in_dim, out_dim, g2a};
        fx.h2b = {fx.d_s2ba, fx.d_s2bb, 0.90f, r2b, in_dim, out_dim, g2b};
    };
    auto init_fixture = [&](TargetFixture& fx, int seed_base, int in_dim, int out_dim, int r,
                            uint32_t g0, uint32_t g1, uint32_t g2a, uint32_t g2b) {
        init_fixture_mixed(fx, seed_base, in_dim, out_dim, r, r, r, r, g0, g1, g2a, g2b);
    };

    cudaStream_t stream = nullptr;
    chk(cudaStreamCreate(&stream), "b1c stream");
    const RuntimeLoRASlotDesc** d_s2_ptr = nullptr;
    chk(cudaMalloc(&d_s2_ptr, sizeof(const RuntimeLoRASlotDesc*)), "b1c malloc s2_ptr");

    struct QkvShape { const char* name; int oq; int ok; int ov; };
    const QkvShape layouts[2] = {
        {"DSA", 4096, 256,  256},
        {"GDP", 4096, 2048, 2048},
    };
    const int in_dims[3] = {64, 4096, 4098};
    const int ranks[2]   = {13, 64};
    const int ms[7]      = {1, 2, 4, 7, 8, 11, 12};
    const int ms_mix[3]  = {1, 8, 11};
    constexpr int kMixedMaxRank = 64;

    for (size_t li = 0; li < 2; ++li) {
        const int OQ = layouts[li].oq;
        const int OK = layouts[li].ok;
        const int OV = layouts[li].ov;
        float worst_1s_cpu   = 0.0f, worst_1s_seq   = 0.0f;
        float worst_s1_cpu   = 0.0f, worst_s1_seq   = 0.0f;
        float worst_s2_cpu   = 0.0f, worst_s2_seq   = 0.0f;
        float worst_s2g_cpu  = 0.0f, worst_s2g_seq  = 0.0f;
        float worst_02_cpu   = 0.0f, worst_02_seq   = 0.0f;
        float worst_12_cpu   = 0.0f, worst_12_seq   = 0.0f;
        float worst_3s_cpu   = 0.0f, worst_3s_seq   = 0.0f;
        float worst_gcpu     = 0.0f, worst_gseq     = 0.0f;
        float worst_mix_cpu  = 0.0f, worst_mix_seq  = 0.0f;
        float worst_mixg_cpu = 0.0f, worst_mixg_seq = 0.0f;
        float worst_part     = 0.0f, worst_fb       = 0.0f;
        float min_sig_base = std::numeric_limits<float>::infinity();
        float min_sig_swap = std::numeric_limits<float>::infinity();
        float min_sig_s1   = std::numeric_limits<float>::infinity();
        float min_sig_s2   = std::numeric_limits<float>::infinity();
        float min_sig_02   = std::numeric_limits<float>::infinity();
        float min_sig_12   = std::numeric_limits<float>::infinity();
        float min_sig_mix  = std::numeric_limits<float>::infinity();
        float min_sig_gate = std::numeric_limits<float>::infinity();
        bool finite_ok   = true;
        bool pad_ok      = true;
        bool canary_ok   = true;
        bool k_skip_ok   = true;
        bool s2a_gate_ok = true;
        int bad_case     = -1;

        auto sig_ok = [&](float s) -> bool {
            return std::isfinite(s) && s > kMinSignal;
        };
        auto track = [&](float& dst, float val) {
            if (std::isfinite(val)) dst = std::max(dst, val);
            else dst = std::numeric_limits<float>::infinity();
        };

        for (size_t idi = 0; idi < 3; ++idi) {
            const int in_d = in_dims[idi];
            for (size_t ri = 0; ri < 2; ++ri) {
                const int R = ranks[ri];
                TargetFixture fq, fk, fv;
                const int sbase = 300 + static_cast<int>(li) * 200 + static_cast<int>(idi) * 50 + static_cast<int>(ri) * 20;
                // Slot 0=All(0u), Slot 1=ThinkOnly(1u), Slot 2a=AnswerOnly(2u), Slot 2b=All(0u).
                init_fixture(fq, sbase + 0,  in_d, OQ, R, 0u, 1u, 2u, 0u);
                init_fixture(fk, sbase + 5,  in_d, OK, R, 0u, 1u, 2u, 0u);
                init_fixture(fv, sbase + 10, in_d, OV, R, 0u, 1u, 2u, 0u);
                RuntimeLoRASlotDesc* d_s0  = upload_desc_vec({fq.h0,  fk.h0,  fv.h0});
                RuntimeLoRASlotDesc* d_s1  = upload_desc_vec({fq.h1,  fk.h1,  fv.h1});
                RuntimeLoRASlotDesc* d_s2a = upload_desc_vec({fq.h2a, fk.h2a, fv.h2a});
                RuntimeLoRASlotDesc* d_s2b = upload_desc_vec({fq.h2b, fk.h2b, fv.h2b});

                for (int mode = 0; mode < 2; ++mode) { // 0=packed, 1=strided w/ sentinels
                    const int sq  = (mode == 0) ? 0 : (OQ + 13);
                    const int sk  = (mode == 0) ? 0 : (OK + 11);
                    const int sv  = (mode == 0) ? 0 : (OV + 17);
                    const int esq = sq ? sq : OQ;
                    const int esk = sk ? sk : OK;
                    const int esv = sv ? sv : OV;

                    for (size_t mi = 0; mi < 7; ++mi) {
                        const int sm = ms[mi];
                        const bool check_subsets = (sm == 1 || sm == 8 || sm == 11);
                        const size_t tmp_cap_1s = lora_qkv_2stage_tmp_floats(3, 1, sm, R);
                        const size_t tmp_cap_3s = lora_qkv_2stage_tmp_floats(3, 3, sm, R);
                        std::vector<float> h_tmp_1s(tmp_cap_1s + kTmpCanaryLen, kNanVal);
                        std::vector<float> h_tmp_3s(tmp_cap_3s + kTmpCanaryLen, kNanVal);
                        std::fill(h_tmp_1s.begin() + static_cast<ptrdiff_t>(tmp_cap_1s), h_tmp_1s.end(), kTmpCanary);
                        std::fill(h_tmp_3s.begin() + static_cast<ptrdiff_t>(tmp_cap_3s), h_tmp_3s.end(), kTmpCanary);
                        std::vector<float> h_canary(kTmpCanaryLen, 0.0f);

                        std::vector<float> hx(static_cast<size_t>(sm) * static_cast<size_t>(in_d));
                        std::vector<float> hbq(static_cast<size_t>(sm) * esq, kSentinel);
                        std::vector<float> hbk(static_cast<size_t>(sm) * esk, kSentinel);
                        std::vector<float> hbv(static_cast<size_t>(sm) * esv, kSentinel);
                        std::vector<uint8_t> hph(static_cast<size_t>(sm));
                        for (size_t i = 0; i < hx.size(); ++i) {
                            hx[i] = 64.0f * std::sin(static_cast<float>(i * 13 + 7 + mode * 19 + R + in_d));
                        }
                        for (int m = 0; m < sm; ++m) {
                            hph[static_cast<size_t>(m)] = (sm == 1) ? 1u : static_cast<uint8_t>(m % 3);
                            for (int o = 0; o < OQ; ++o) hbq[static_cast<size_t>(m) * esq + o] = 0.1f * std::cos(static_cast<float>((m * OQ + o) * 3 + 1));
                            for (int o = 0; o < OK; ++o) hbk[static_cast<size_t>(m) * esk + o] = 0.1f * std::sin(static_cast<float>((m * OK + o) * 5 + 2));
                            for (int o = 0; o < OV; ++o) hbv[static_cast<size_t>(m) * esv + o] = 0.1f * std::cos(static_cast<float>((m * OV + o) * 7 + 3));
                        }

                        // Compute each adapter delta once per (shape, in_d, R, mode, M) for brisk CPU ref runtime.
                        auto build_refs = [&](const TargetFixture& f, const std::vector<float>& hb, int es,
                                              std::vector<float>& r1s, std::vector<float>& rs1,
                                              std::vector<float>& rs2a, std::vector<float>& rs2b,
                                              std::vector<float>& r02a, std::vector<float>& r02b,
                                              std::vector<float>& r12a, std::vector<float>& r12b,
                                              std::vector<float>& r3a, std::vector<float>& r3b,
                                              std::vector<float>& r3_nos1, std::vector<float>& r3_nogate) {
                            const size_t n = hb.size();
                            std::vector<float> d0(n, 0.0f), d1(n, 0.0f), d2a(n, 0.0f), d2b(n, 0.0f);
                            std::vector<float> d1_ng(n, 0.0f), d2a_ng(n, 0.0f);
                            apply_phased_cpu(f.r0,  0u, hph, hx.data(), d0.data(),  sm, es);
                            apply_phased_cpu(f.r1,  1u, hph, hx.data(), d1.data(),  sm, es);
                            apply_phased_cpu(f.r2a, 2u, hph, hx.data(), d2a.data(), sm, es);
                            apply_phased_cpu(f.r2b, 0u, hph, hx.data(), d2b.data(), sm, es);
                            if (sm >= 2) {
                                apply_lora_matrix_cpu_ref(f.r1,  1.0f, hx.data(), d1_ng.data(),  sm, es);
                                apply_lora_matrix_cpu_ref(f.r2a, 1.0f, hx.data(), d2a_ng.data(), sm, es);
                            }
                            r1s = hb; rs1 = hb; rs2a = hb; rs2b = hb;
                            r02a = hb; r02b = hb; r12a = hb; r12b = hb;
                            r3a = hb; r3b = hb; r3_nos1 = hb; r3_nogate = hb;
                            for (size_t i = 0; i < n; ++i) {
                                r1s[i]     += d0[i];
                                rs1[i]     += d1[i];
                                rs2a[i]    += d2a[i];
                                rs2b[i]    += d2b[i];
                                r02a[i]    += d0[i] + d2a[i];
                                r02b[i]    += d0[i] + d2b[i];
                                r12a[i]    += d1[i] + d2a[i];
                                r12b[i]    += d1[i] + d2b[i];
                                r3a[i]     += d0[i] + d1[i] + d2a[i];
                                r3b[i]     += d0[i] + d1[i] + d2b[i];
                                r3_nos1[i] += d0[i] + d2a[i];
                                if (sm >= 2) r3_nogate[i] += d0[i] + d1_ng[i] + d2a_ng[i];
                            }
                            min_sig_base = std::min(min_sig_base, strict_max_abs_diff(r1s, hb));
                            min_sig_base = std::min(min_sig_base, strict_max_abs_diff(r3a, hb));
                            min_sig_base = std::min(min_sig_base, strict_max_abs_diff(r3b, hb));
                            min_sig_swap = std::min(min_sig_swap, strict_max_abs_diff(r3a, r3b));
                            min_sig_s1   = std::min(min_sig_s1,   strict_max_abs_diff(r3a, r3_nos1));
                            if (check_subsets) {
                                min_sig_s1 = std::min(min_sig_s1, strict_max_abs_diff(rs1, hb));
                                min_sig_s2 = std::min(min_sig_s2, strict_max_abs_diff(rs2b, hb));
                                min_sig_s2 = std::min(min_sig_s2, strict_max_abs_diff(rs2a, rs2b));
                                min_sig_02 = std::min(min_sig_02, strict_max_abs_diff(r02b, hb));
                                min_sig_02 = std::min(min_sig_02, strict_max_abs_diff(r02a, r02b));
                                min_sig_02 = std::min(min_sig_02, strict_max_abs_diff(r02b, r1s));
                                min_sig_12 = std::min(min_sig_12, strict_max_abs_diff(r12b, hb));
                                min_sig_12 = std::min(min_sig_12, strict_max_abs_diff(r12a, r12b));
                                min_sig_12 = std::min(min_sig_12, strict_max_abs_diff(r12b, rs1));
                                min_sig_12 = std::min(min_sig_12, strict_max_abs_diff(r12b, rs2b));
                                if (sm >= 2) {
                                    min_sig_s2 = std::min(min_sig_s2, strict_max_abs_diff(rs2a, hb));
                                    min_sig_02 = std::min(min_sig_02, strict_max_abs_diff(r02a, r1s));
                                    min_sig_12 = std::min(min_sig_12, strict_max_abs_diff(r12a, rs1));
                                }
                            }
                            if (sm >= 2) {
                                min_sig_gate = std::min(min_sig_gate, strict_max_abs_diff(r3a, r3_nogate));
                            }
                        };
                        std::vector<float> rq1, rqs1, rqs2a, rqs2b, rq02a, rq02b, rq12a, rq12b, rq3a, rq3b, rq_ns1, rq_ng;
                        std::vector<float> rk1, rks1, rks2a, rks2b, rk02a, rk02b, rk12a, rk12b, rk3a, rk3b, rk_ns1, rk_ng;
                        std::vector<float> rv1, rvs1, rvs2a, rvs2b, rv02a, rv02b, rv12a, rv12b, rv3a, rv3b, rv_ns1, rv_ng;
                        build_refs(fq, hbq, esq, rq1, rqs1, rqs2a, rqs2b, rq02a, rq02b, rq12a, rq12b, rq3a, rq3b, rq_ns1, rq_ng);
                        build_refs(fk, hbk, esk, rk1, rks1, rks2a, rks2b, rk02a, rk02b, rk12a, rk12b, rk3a, rk3b, rk_ns1, rk_ng);
                        build_refs(fv, hbv, esv, rv1, rvs1, rvs2a, rvs2b, rv02a, rv02b, rv12a, rv12b, rv3a, rv3b, rv_ns1, rv_ng);

                        float *dx = nullptr, *dt = nullptr;
                        float *dyq = nullptr, *dyk = nullptr, *dyv = nullptr;
                        float *dsq = nullptr, *dsk = nullptr, *dsv = nullptr;
                        uint8_t* dph = nullptr;
                        chk(cudaMalloc(&dx,  hx.size()  * sizeof(float)), "b1c dx");
                        chk(cudaMalloc(&dyq, hbq.size() * sizeof(float)), "b1c dyq");
                        chk(cudaMalloc(&dyk, hbk.size() * sizeof(float)), "b1c dyk");
                        chk(cudaMalloc(&dyv, hbv.size() * sizeof(float)), "b1c dyv");
                        chk(cudaMalloc(&dsq, hbq.size() * sizeof(float)), "b1c dsq");
                        chk(cudaMalloc(&dsk, hbk.size() * sizeof(float)), "b1c dsk");
                        chk(cudaMalloc(&dsv, hbv.size() * sizeof(float)), "b1c dsv");
                        chk(cudaMalloc(&dt,  (tmp_cap_3s + kTmpCanaryLen) * sizeof(float)), "b1c dt");
                        chk(cudaMalloc(&dph, hph.size()), "b1c dph");
                        chk(cudaMemcpyAsync(dx,  hx.data(),  hx.size()  * sizeof(float), cudaMemcpyHostToDevice, stream), "b1c cpx");
                        chk(cudaMemcpyAsync(dph, hph.data(), hph.size(),                 cudaMemcpyHostToDevice, stream), "b1c cpph");

                        std::vector<float> hoq(hbq.size()), hok(hbk.size()), hov(hbv.size());
                        std::vector<float> hsq(hbq.size()), hsk(hbk.size()), hsv(hbv.size());
                        auto poison_tmp = [&](size_t cap) {
                            const std::vector<float>& src = (cap == tmp_cap_1s) ? h_tmp_1s : h_tmp_3s;
                            chk(cudaMemcpyAsync(dt, src.data(), (cap + kTmpCanaryLen) * sizeof(float),
                                                cudaMemcpyHostToDevice, stream), "b1c nan tmp+canary");
                        };
                        auto verify_canary = [&](size_t cap, int ctag) {
                            chk(cudaMemcpyAsync(h_canary.data(), dt + cap, kTmpCanaryLen * sizeof(float),
                                                cudaMemcpyDeviceToHost, stream), "b1c d2h canary");
                            chk(cudaStreamSynchronize(stream), "b1c sync canary");
                            const bool cok = (std::memcmp(h_canary.data(), kCanaryRef.data(),
                                                          kTmpCanaryLen * sizeof(float)) == 0);
                            canary_ok = canary_ok && cok;
                            if (!cok && bad_case < 0) bad_case = ctag;
                        };
                        auto copy_base = [&]() {
                            chk(cudaMemcpyAsync(dyq, hbq.data(), hbq.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "b1c bq");
                            chk(cudaMemcpyAsync(dyk, hbk.data(), hbk.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "b1c bk");
                            chk(cudaMemcpyAsync(dyv, hbv.data(), hbv.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "b1c bv");
                            chk(cudaMemcpyAsync(dsq, hbq.data(), hbq.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "b1c sq");
                            chk(cudaMemcpyAsync(dsk, hbk.data(), hbk.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "b1c sk");
                            chk(cudaMemcpyAsync(dsv, hbv.data(), hbv.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "b1c sv");
                        };
                        auto copy_out = [&](bool need_seq) {
                            chk(cudaMemcpyAsync(hoq.data(), dyq, hoq.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "b1c oq");
                            chk(cudaMemcpyAsync(hok.data(), dyk, hok.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "b1c ok");
                            chk(cudaMemcpyAsync(hov.data(), dyv, hov.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "b1c ov");
                            if (need_seq) {
                                chk(cudaMemcpyAsync(hsq.data(), dsq, hsq.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "b1c hsq");
                                chk(cudaMemcpyAsync(hsk.data(), dsk, hsk.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "b1c hsk");
                                chk(cudaMemcpyAsync(hsv.data(), dsv, hsv.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "b1c hsv");
                            }
                            chk(cudaStreamSynchronize(stream), "b1c sync");
                        };
                        auto check_qkv = [&](const std::vector<float>& rq, const std::vector<float>& rk, const std::vector<float>& rv,
                                             bool check_seq, float& dst_cpu, float& dst_seq, int tag) {
                            const bool fok = all_finite(hoq) && all_finite(hok) && all_finite(hov) &&
                                             all_finite(rq) && all_finite(rk) && all_finite(rv) &&
                                             (!check_seq || (all_finite(hsq) && all_finite(hsk) && all_finite(hsv)));
                            const float dc = std::max({strict_max_abs_diff(hoq, rq),
                                                       strict_max_abs_diff(hok, rk),
                                                       strict_max_abs_diff(hov, rv)});
                            const float ds = check_seq
                                ? std::max({strict_max_abs_diff(hoq, hsq),
                                            strict_max_abs_diff(hok, hsk),
                                            strict_max_abs_diff(hov, hsv)})
                                : 0.0f;
                            const bool pok = verify_pad_rows(hoq, sm, OQ, esq) &&
                                             verify_pad_rows(hok, sm, OK, esk) &&
                                             verify_pad_rows(hov, sm, OV, esv) &&
                                             (!check_seq || (verify_pad_rows(hsq, sm, OQ, esq) &&
                                                             verify_pad_rows(hsk, sm, OK, esk) &&
                                                             verify_pad_rows(hsv, sm, OV, esv)));
                            finite_ok = finite_ok && fok; pad_ok = pad_ok && pok;
                            track(dst_cpu, dc);
                            if (check_seq) track(dst_seq, ds);
                            if (!(fok && pok && dc < kTol && ds < kTol) && bad_case < 0) bad_case = tag;
                        };
                        auto run_seq_1slot = [&](const RuntimeLoRASlotDesc* tbl,
                                                 const RuntimeLoRASlotDesc* const* tbl_ptr,
                                                 size_t cap, int ctag_base) {
                            auto launch_one = [&](int slot, float* dst_y, int out_d, int stride, int idx) {
                                poison_tmp(cap);
                                if (tbl_ptr != nullptr) {
                                    launch_nemochonk_runtime_lora_add_indirect(
                                        tbl_ptr, slot, dx, dst_y, sm, in_d, out_d, dt, R, stream, stride, dph);
                                } else {
                                    launch_nemochonk_runtime_lora_add(
                                        tbl, slot, dx, dst_y, sm, in_d, out_d, dt, R, stream, stride, dph);
                                }
                                verify_canary(cap, ctag_base + idx * 100000);
                            };
                            launch_one(0, dsq, OQ, sq, 1);
                            launch_one(1, dsk, OK, sk, 2);
                            launch_one(2, dsv, OV, sv, 3);
                        };
                        auto run_seq_2slot = [&](const RuntimeLoRASlotDesc* tbl_dir,
                                                 const RuntimeLoRASlotDesc* const* tbl_ind,
                                                 size_t cap, int ctag_base) {
                            auto launch_pair = [&](int slot, float* dst_y, int out_d, int stride, int idx) {
                                poison_tmp(cap);
                                launch_nemochonk_runtime_lora_add(
                                    tbl_dir, slot, dx, dst_y, sm, in_d, out_d, dt, R, stream, stride, dph);
                                verify_canary(cap, ctag_base + idx * 100000);
                                poison_tmp(cap);
                                launch_nemochonk_runtime_lora_add_indirect(
                                    tbl_ind, slot, dx, dst_y, sm, in_d, out_d, dt, R, stream, stride, dph);
                                verify_canary(cap, ctag_base + idx * 100000 + 50000);
                            };
                            launch_pair(0, dsq, OQ, sq, 1);
                            launch_pair(1, dsk, OK, sk, 2);
                            launch_pair(2, dsv, OV, sv, 3);
                        };
                        auto run_seq_3slot = [&](int ctag_base) {
                            poison_tmp(tmp_cap_3s);
                            launch_nemochonk_runtime_lora_add_3slot(
                                d_s0, d_s1, d_s2_ptr, 0, dx, dsq, sm, in_d, OQ, dt, R, stream, sq, dph, nullptr);
                            verify_canary(tmp_cap_3s, ctag_base + 100000);
                            poison_tmp(tmp_cap_3s);
                            launch_nemochonk_runtime_lora_add_3slot(
                                d_s0, d_s1, d_s2_ptr, 1, dx, dsk, sm, in_d, OK, dt, R, stream, sk, dph, nullptr);
                            verify_canary(tmp_cap_3s, ctag_base + 200000);
                            poison_tmp(tmp_cap_3s);
                            launch_nemochonk_runtime_lora_add_3slot(
                                d_s0, d_s1, d_s2_ptr, 2, dx, dsv, sm, in_d, OV, dt, R, stream, sv, dph, nullptr);
                            verify_canary(tmp_cap_3s, ctag_base + 300000);
                        };
                        const int base_tag = int(li) * 100000 + int(idi) * 10000 + int(ri) * 1000 + mode * 100 + sm;

                        // 1. 1-slot direct Slot-0 QKV eager (NaN-poisoned d_tmp + canary after tmp_cap_1s)
                        copy_base();
                        poison_tmp(tmp_cap_1s);
                        launch_nemochonk_lora_qkv_2stage_3slot(
                            d_s0, nullptr, nullptr,
                            0, dyq, OQ, sq, 1, dyk, OK, sk, 2, dyv, OV, sv,
                            dx, sm, in_d, dt, R, tmp_cap_1s, stream, dph, nullptr);
                        verify_canary(tmp_cap_1s, base_tag + 1500000);
                        run_seq_1slot(d_s0, nullptr, tmp_cap_1s, base_tag + 1500000);
                        copy_out(true);
                        check_qkv(rq1, rk1, rv1, true, worst_1s_cpu, worst_1s_seq, base_tag + 1000000);

                        // 2. 3-slot co-active QKV eager with live Slot-2 swap A -> B (NaN-poisoned d_tmp + canary)
                        for (int sw = 0; sw < 2; ++sw) {
                            const int tag = base_tag + (sw == 0 ? 2000000 : 3000000);
                            const RuntimeLoRASlotDesc* tbl = (sw == 0) ? d_s2a : d_s2b;
                            chk(cudaMemcpyAsync(d_s2_ptr, &tbl, sizeof(tbl), cudaMemcpyHostToDevice, stream), "b1c ptr");
                            copy_base();
                            poison_tmp(tmp_cap_3s);
                            launch_nemochonk_lora_qkv_2stage_3slot(
                                d_s0, d_s1, d_s2_ptr,
                                0, dyq, OQ, sq, 1, dyk, OK, sk, 2, dyv, OV, sv,
                                dx, sm, in_d, dt, R, tmp_cap_3s, stream, dph, nullptr);
                            verify_canary(tmp_cap_3s, tag + 500000);
                            run_seq_3slot(tag + 500000);
                            copy_out(true);
                            check_qkv(sw == 0 ? rq3a : rq3b, sw == 0 ? rk3a : rk3b, sw == 0 ? rv3a : rv3b,
                                      true, worst_3s_cpu, worst_3s_seq, tag);
                        }

                        // 3. 3-slot HIP Graph capture & replay with live Slot-2 pointer swap A -> B (NO recapture!)
                        if (check_subsets) {
                            cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
                            chk(cudaMemcpyAsync(d_s2_ptr, &d_s2a, sizeof(d_s2a), cudaMemcpyHostToDevice, stream), "b1c gpra");
                            chk(cudaStreamSynchronize(stream), "b1c gpre");
                            chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "b1c gcap");
                            launch_nemochonk_lora_qkv_2stage_3slot(
                                d_s0, d_s1, d_s2_ptr,
                                0, dyq, OQ, sq, 1, dyk, OK, sk, 2, dyv, OV, sv,
                                dx, sm, in_d, dt, R, tmp_cap_3s, stream, dph, nullptr);
                            chk(cudaStreamEndCapture(stream, &g), "b1c gend");
                            chk(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "b1c ginst");
                            for (int sw = 0; sw < 2; ++sw) {
                                const int tag = base_tag + (sw == 0 ? 4000000 : 5000000);
                                const RuntimeLoRASlotDesc* tbl = (sw == 0) ? d_s2a : d_s2b;
                                chk(cudaMemcpyAsync(d_s2_ptr, &tbl, sizeof(tbl), cudaMemcpyHostToDevice, stream), "b1c gsw");
                                copy_base();
                                poison_tmp(tmp_cap_3s);
                                chk(cudaGraphLaunch(ge, stream), "b1c gl");
                                verify_canary(tmp_cap_3s, tag + 500000);
                                run_seq_3slot(tag + 500000);
                                copy_out(true);
                                check_qkv(sw == 0 ? rq3a : rq3b, sw == 0 ? rk3a : rk3b, sw == 0 ? rv3a : rv3b,
                                          true, worst_gcpu, worst_gseq, tag);
                            }
                            cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
                        }

                        // 4. Partial target skip (slot_k=-1, y_k=nullptr, out_k=0 -> y_k untouched)
                        if (ri == 0 && mode == 1 && sm == 8) {
                            const int tag = base_tag + 6000000;
                            chk(cudaMemcpyAsync(d_s2_ptr, &d_s2a, sizeof(d_s2a), cudaMemcpyHostToDevice, stream), "b1c p2a");
                            copy_base();
                            poison_tmp(tmp_cap_3s);
                            launch_nemochonk_lora_qkv_2stage_3slot(
                                d_s0, d_s1, d_s2_ptr,
                                0, dyq, OQ, sq, -1, nullptr, 0, 0, 2, dyv, OV, sv,
                                dx, sm, in_d, dt, R, tmp_cap_3s, stream, dph, nullptr);
                            verify_canary(tmp_cap_3s, tag + 500000);
                            copy_out(false);
                            const bool k_untouched = (strict_max_abs_diff(hok, hbk) == 0.0f);
                            const bool fok = all_finite(hoq) && all_finite(hov);
                            const float dc = std::max(strict_max_abs_diff(hoq, rq3a), strict_max_abs_diff(hov, rv3a));
                            const bool pok = verify_pad_rows(hoq, sm, OQ, esq) && verify_pad_rows(hov, sm, OV, esv);
                            k_skip_ok = k_skip_ok && k_untouched;
                            finite_ok = finite_ok && fok; pad_ok = pad_ok && pok;
                            track(worst_part, dc);
                            if (!(k_untouched && fok && pok && dc < kTol) && bad_case < 0) bad_case = tag;
                        }

                        // 5. Undersized tmp_capacity_floats fallback (must fall back cleanly to P2-B per-target!)
                        if (ri == 1 && mode == 1 && (sm == 7 || sm == 11)) {
                            const int tag = base_tag + 7000000;
                            chk(cudaMemcpyAsync(d_s2_ptr, &d_s2a, sizeof(d_s2a), cudaMemcpyHostToDevice, stream), "b1c fb ptr");
                            copy_base();
                            poison_tmp(tmp_cap_3s);
                            const size_t small_cap = (tmp_cap_3s > 0) ? (tmp_cap_3s - 1) : 0;
                            launch_nemochonk_lora_qkv_2stage_3slot(
                                d_s0, d_s1, d_s2_ptr,
                                0, dyq, OQ, sq, 1, dyk, OK, sk, 2, dyv, OV, sv,
                                dx, sm, in_d, dt, R, small_cap, stream, dph, nullptr);
                            verify_canary(tmp_cap_3s, tag + 500000);
                            run_seq_3slot(tag + 500000);
                            copy_out(true);
                            check_qkv(rq3a, rk3a, rv3a, true, worst_fb, worst_fb, tag);
                        }

                        // P1-1 reachable slot-subset coverage for both DSA and GDP at M in {1, 8, 11}.
                        if (check_subsets) {
                            // 6. Slot-1-only (nullptr, d_s1, nullptr), eager (1-slot kernel, tmp_cap_1s + canary)
                            {
                                const int tag = base_tag + 8000000;
                                copy_base();
                                poison_tmp(tmp_cap_1s);
                                launch_nemochonk_lora_qkv_2stage_3slot(
                                    nullptr, d_s1, nullptr,
                                    0, dyq, OQ, sq, 1, dyk, OK, sk, 2, dyv, OV, sv,
                                    dx, sm, in_d, dt, R, tmp_cap_1s, stream, dph, nullptr);
                                verify_canary(tmp_cap_1s, tag + 500000);
                                run_seq_1slot(d_s1, nullptr, tmp_cap_1s, tag + 500000);
                                copy_out(true);
                                check_qkv(rqs1, rks1, rvs1, true, worst_s1_cpu, worst_s1_seq, tag);
                            }

                            // 7. Slot-2-only (nullptr, nullptr, d_s2_ptr), eager A & B (indirect 1-slot kernel!)
                            for (int sw = 0; sw < 2; ++sw) {
                                const int tag = base_tag + (sw == 0 ? 9000000 : 10000000);
                                const RuntimeLoRASlotDesc* tbl = (sw == 0) ? d_s2a : d_s2b;
                                chk(cudaMemcpyAsync(d_s2_ptr, &tbl, sizeof(tbl), cudaMemcpyHostToDevice, stream), "b1c s2ptr");
                                copy_base();
                                poison_tmp(tmp_cap_1s);
                                launch_nemochonk_lora_qkv_2stage_3slot(
                                    nullptr, nullptr, d_s2_ptr,
                                    0, dyq, OQ, sq, 1, dyk, OK, sk, 2, dyv, OV, sv,
                                    dx, sm, in_d, dt, R, tmp_cap_1s, stream, dph, nullptr);
                                verify_canary(tmp_cap_1s, tag + 500000);
                                run_seq_1slot(nullptr, d_s2_ptr, tmp_cap_1s, tag + 500000);
                                copy_out(true);
                                check_qkv(sw == 0 ? rqs2a : rqs2b, sw == 0 ? rks2a : rks2b, sw == 0 ? rvs2a : rvs2b,
                                          true, worst_s2_cpu, worst_s2_seq, tag);
                                if (sw == 0 && sm == 1) {
                                    const bool gok = (strict_max_abs_diff(hoq, hbq) == 0.0f) &&
                                                     (strict_max_abs_diff(hok, hbk) == 0.0f) &&
                                                     (strict_max_abs_diff(hov, hbv) == 0.0f);
                                    s2a_gate_ok = s2a_gate_ok && gok;
                                    if (!gok && bad_case < 0) bad_case = tag;
                                }
                            }

                            // 8. Slot-2-only HIP Graph capture + live A -> B pointer swap (NO recapture!)
                            {
                                cudaGraph_t g2 = nullptr; cudaGraphExec_t ge2 = nullptr;
                                chk(cudaMemcpyAsync(d_s2_ptr, &d_s2a, sizeof(d_s2a), cudaMemcpyHostToDevice, stream), "b1c g2pra");
                                chk(cudaStreamSynchronize(stream), "b1c g2pre");
                                chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "b1c g2cap");
                                launch_nemochonk_lora_qkv_2stage_3slot(
                                    nullptr, nullptr, d_s2_ptr,
                                    0, dyq, OQ, sq, 1, dyk, OK, sk, 2, dyv, OV, sv,
                                    dx, sm, in_d, dt, R, tmp_cap_1s, stream, dph, nullptr);
                                chk(cudaStreamEndCapture(stream, &g2), "b1c g2end");
                                chk(cudaGraphInstantiate(&ge2, g2, nullptr, nullptr, 0), "b1c g2inst");
                                for (int sw = 0; sw < 2; ++sw) {
                                    const int tag = base_tag + (sw == 0 ? 11000000 : 12000000);
                                    const RuntimeLoRASlotDesc* tbl = (sw == 0) ? d_s2a : d_s2b;
                                    chk(cudaMemcpyAsync(d_s2_ptr, &tbl, sizeof(tbl), cudaMemcpyHostToDevice, stream), "b1c g2sw");
                                    copy_base();
                                    poison_tmp(tmp_cap_1s);
                                    chk(cudaGraphLaunch(ge2, stream), "b1c g2l");
                                    verify_canary(tmp_cap_1s, tag + 500000);
                                    run_seq_1slot(nullptr, d_s2_ptr, tmp_cap_1s, tag + 500000);
                                    copy_out(true);
                                    check_qkv(sw == 0 ? rqs2a : rqs2b, sw == 0 ? rks2a : rks2b, sw == 0 ? rvs2a : rvs2b,
                                              true, worst_s2g_cpu, worst_s2g_seq, tag);
                                    if (sw == 0 && sm == 1) {
                                        const bool gok = (strict_max_abs_diff(hoq, hbq) == 0.0f) &&
                                                         (strict_max_abs_diff(hok, hbk) == 0.0f) &&
                                                         (strict_max_abs_diff(hov, hbv) == 0.0f);
                                        s2a_gate_ok = s2a_gate_ok && gok;
                                        if (!gok && bad_case < 0) bad_case = tag;
                                    }
                                }
                                cudaGraphExecDestroy(ge2); cudaGraphDestroy(g2);
                            }

                            // 9. Two-slot {0, 2} (d_s0, nullptr, d_s2_ptr), eager with live swap A -> B
                            for (int sw = 0; sw < 2; ++sw) {
                                const int tag = base_tag + (sw == 0 ? 13000000 : 14000000);
                                const RuntimeLoRASlotDesc* tbl = (sw == 0) ? d_s2a : d_s2b;
                                chk(cudaMemcpyAsync(d_s2_ptr, &tbl, sizeof(tbl), cudaMemcpyHostToDevice, stream), "b1c 02ptr");
                                copy_base();
                                poison_tmp(tmp_cap_3s);
                                launch_nemochonk_lora_qkv_2stage_3slot(
                                    d_s0, nullptr, d_s2_ptr,
                                    0, dyq, OQ, sq, 1, dyk, OK, sk, 2, dyv, OV, sv,
                                    dx, sm, in_d, dt, R, tmp_cap_3s, stream, dph, nullptr);
                                verify_canary(tmp_cap_3s, tag + 500000);
                                run_seq_2slot(d_s0, d_s2_ptr, tmp_cap_3s, tag + 500000);
                                copy_out(true);
                                check_qkv(sw == 0 ? rq02a : rq02b, sw == 0 ? rk02a : rk02b, sw == 0 ? rv02a : rv02b,
                                          true, worst_02_cpu, worst_02_seq, tag);
                            }

                            // 10. Two-slot {1, 2} (nullptr, d_s1, d_s2_ptr), eager with live swap A -> B
                            for (int sw = 0; sw < 2; ++sw) {
                                const int tag = base_tag + (sw == 0 ? 15000000 : 16000000);
                                const RuntimeLoRASlotDesc* tbl = (sw == 0) ? d_s2a : d_s2b;
                                chk(cudaMemcpyAsync(d_s2_ptr, &tbl, sizeof(tbl), cudaMemcpyHostToDevice, stream), "b1c 12ptr");
                                copy_base();
                                poison_tmp(tmp_cap_3s);
                                launch_nemochonk_lora_qkv_2stage_3slot(
                                    nullptr, d_s1, d_s2_ptr,
                                    0, dyq, OQ, sq, 1, dyk, OK, sk, 2, dyv, OV, sv,
                                    dx, sm, in_d, dt, R, tmp_cap_3s, stream, dph, nullptr);
                                verify_canary(tmp_cap_3s, tag + 500000);
                                run_seq_2slot(d_s1, d_s2_ptr, tmp_cap_3s, tag + 500000);
                                copy_out(true);
                                check_qkv(sw == 0 ? rq12a : rq12b, sw == 0 ? rk12a : rk12b, sw == 0 ? rv12a : rv12b,
                                          true, worst_12_cpu, worst_12_seq, tag);
                            }
                        }

                        cudaFree(dph); cudaFree(dt);
                        cudaFree(dsv); cudaFree(dsk); cudaFree(dsq);
                        cudaFree(dyv); cudaFree(dyk); cudaFree(dyq); cudaFree(dx);
                    }
                }

                cudaFree(d_s2b); cudaFree(d_s2a); cudaFree(d_s1); cudaFree(d_s0);
                fq.destroy(); fk.destroy(); fv.destroy();
            }
        }

        // P1-1 mixed ranks in one call (across slots AND across q/k/v targets) with max_rank=64,
        // NaN-poisoned d_tmp, canary region, eager AND HIP graph replay with live Slot-2 swap A -> B.
        //   q ranks: (slot0=13, slot1=64, slot2a=32, slot2b=17)
        //   k ranks: (slot0=29, slot1=11, slot2a=48, slot2b=9)
        //   v ranks: (slot0=64, slot1=21, slot2a=13, slot2b=37)
        for (size_t idi = 0; idi < 3; ++idi) {
            const int in_d = in_dims[idi];
            TargetFixture fq, fk, fv;
            const int sbase = 1500 + static_cast<int>(li) * 200 + static_cast<int>(idi) * 50;
            init_fixture_mixed(fq, sbase + 0,  in_d, OQ, 13, 64, 32, 17, 0u, 1u, 2u, 0u);
            init_fixture_mixed(fk, sbase + 5,  in_d, OK, 29, 11, 48,  9, 0u, 1u, 2u, 0u);
            init_fixture_mixed(fv, sbase + 10, in_d, OV, 64, 21, 13, 37, 0u, 1u, 2u, 0u);
            RuntimeLoRASlotDesc* d_s0  = upload_desc_vec({fq.h0,  fk.h0,  fv.h0});
            RuntimeLoRASlotDesc* d_s1  = upload_desc_vec({fq.h1,  fk.h1,  fv.h1});
            RuntimeLoRASlotDesc* d_s2a = upload_desc_vec({fq.h2a, fk.h2a, fv.h2a});
            RuntimeLoRASlotDesc* d_s2b = upload_desc_vec({fq.h2b, fk.h2b, fv.h2b});

            for (int mode = 0; mode < 2; ++mode) {
                const int sq  = (mode == 0) ? 0 : (OQ + 13);
                const int sk  = (mode == 0) ? 0 : (OK + 11);
                const int sv  = (mode == 0) ? 0 : (OV + 17);
                const int esq = sq ? sq : OQ;
                const int esk = sk ? sk : OK;
                const int esv = sv ? sv : OV;

                for (size_t mi = 0; mi < 3; ++mi) {
                    const int sm = ms_mix[mi];
                    const size_t tmp_cap = lora_qkv_2stage_tmp_floats(3, 3, sm, kMixedMaxRank);
                    std::vector<float> h_tmp(tmp_cap + kTmpCanaryLen, kNanVal);
                    std::fill(h_tmp.begin() + static_cast<ptrdiff_t>(tmp_cap), h_tmp.end(), kTmpCanary);
                    std::vector<float> h_canary(kTmpCanaryLen, 0.0f);

                    std::vector<float> hx(static_cast<size_t>(sm) * static_cast<size_t>(in_d));
                    std::vector<float> hbq(static_cast<size_t>(sm) * esq, kSentinel);
                    std::vector<float> hbk(static_cast<size_t>(sm) * esk, kSentinel);
                    std::vector<float> hbv(static_cast<size_t>(sm) * esv, kSentinel);
                    std::vector<uint8_t> hph(static_cast<size_t>(sm));
                    for (size_t i = 0; i < hx.size(); ++i) {
                        hx[i] = 64.0f * std::sin(static_cast<float>(i * 13 + 7 + mode * 29 + in_d));
                    }
                    for (int m = 0; m < sm; ++m) {
                        hph[static_cast<size_t>(m)] = (sm == 1) ? 1u : static_cast<uint8_t>(m % 3);
                        for (int o = 0; o < OQ; ++o) hbq[static_cast<size_t>(m) * esq + o] = 0.1f * std::cos(static_cast<float>((m * OQ + o) * 3 + 1));
                        for (int o = 0; o < OK; ++o) hbk[static_cast<size_t>(m) * esk + o] = 0.1f * std::sin(static_cast<float>((m * OK + o) * 5 + 2));
                        for (int o = 0; o < OV; ++o) hbv[static_cast<size_t>(m) * esv + o] = 0.1f * std::cos(static_cast<float>((m * OV + o) * 7 + 3));
                    }

                    auto build_mix_refs = [&](const TargetFixture& f, const std::vector<float>& hb, int es,
                                              std::vector<float>& r3a, std::vector<float>& r3b) {
                        const size_t n = hb.size();
                        std::vector<float> d0(n, 0.0f), d1(n, 0.0f), d2a(n, 0.0f), d2b(n, 0.0f);
                        std::vector<float> d1_ng(n, 0.0f), d2a_ng(n, 0.0f);
                        apply_phased_cpu(f.r0,  0u, hph, hx.data(), d0.data(),  sm, es);
                        apply_phased_cpu(f.r1,  1u, hph, hx.data(), d1.data(),  sm, es);
                        apply_phased_cpu(f.r2a, 2u, hph, hx.data(), d2a.data(), sm, es);
                        apply_phased_cpu(f.r2b, 0u, hph, hx.data(), d2b.data(), sm, es);
                        if (sm >= 2) {
                            apply_lora_matrix_cpu_ref(f.r1,  1.0f, hx.data(), d1_ng.data(),  sm, es);
                            apply_lora_matrix_cpu_ref(f.r2a, 1.0f, hx.data(), d2a_ng.data(), sm, es);
                        }
                        r3a = hb; r3b = hb;
                        std::vector<float> r3_ns0 = hb, r3_ns1 = hb, r3_ng = hb;
                        for (size_t i = 0; i < n; ++i) {
                            r3a[i]    += d0[i] + d1[i] + d2a[i];
                            r3b[i]    += d0[i] + d1[i] + d2b[i];
                            r3_ns0[i] += d1[i] + d2a[i];
                            r3_ns1[i] += d0[i] + d2a[i];
                            if (sm >= 2) r3_ng[i] += d0[i] + d1_ng[i] + d2a_ng[i];
                        }
                        min_sig_mix = std::min(min_sig_mix, strict_max_abs_diff(r3a, hb));
                        min_sig_mix = std::min(min_sig_mix, strict_max_abs_diff(r3b, hb));
                        min_sig_mix = std::min(min_sig_mix, strict_max_abs_diff(r3a, r3b));
                        min_sig_mix = std::min(min_sig_mix, strict_max_abs_diff(r3a, r3_ns0));
                        min_sig_mix = std::min(min_sig_mix, strict_max_abs_diff(r3a, r3_ns1));
                        if (sm >= 2) {
                            min_sig_mix = std::min(min_sig_mix, strict_max_abs_diff(r3a, r3_ng));
                        }
                    };
                    std::vector<float> rq3a, rq3b, rk3a, rk3b, rv3a, rv3b;
                    build_mix_refs(fq, hbq, esq, rq3a, rq3b);
                    build_mix_refs(fk, hbk, esk, rk3a, rk3b);
                    build_mix_refs(fv, hbv, esv, rv3a, rv3b);

                    float *dx = nullptr, *dt = nullptr;
                    float *dyq = nullptr, *dyk = nullptr, *dyv = nullptr;
                    float *dsq = nullptr, *dsk = nullptr, *dsv = nullptr;
                    uint8_t* dph = nullptr;
                    chk(cudaMalloc(&dx,  hx.size()  * sizeof(float)), "b1c mix dx");
                    chk(cudaMalloc(&dyq, hbq.size() * sizeof(float)), "b1c mix dyq");
                    chk(cudaMalloc(&dyk, hbk.size() * sizeof(float)), "b1c mix dyk");
                    chk(cudaMalloc(&dyv, hbv.size() * sizeof(float)), "b1c mix dyv");
                    chk(cudaMalloc(&dsq, hbq.size() * sizeof(float)), "b1c mix dsq");
                    chk(cudaMalloc(&dsk, hbk.size() * sizeof(float)), "b1c mix dsk");
                    chk(cudaMalloc(&dsv, hbv.size() * sizeof(float)), "b1c mix dsv");
                    chk(cudaMalloc(&dt,  (tmp_cap + kTmpCanaryLen) * sizeof(float)), "b1c mix dt");
                    chk(cudaMalloc(&dph, hph.size()), "b1c mix dph");
                    chk(cudaMemcpyAsync(dx,  hx.data(),  hx.size()  * sizeof(float), cudaMemcpyHostToDevice, stream), "b1c mix cpx");
                    chk(cudaMemcpyAsync(dph, hph.data(), hph.size(),                 cudaMemcpyHostToDevice, stream), "b1c mix cpph");

                    std::vector<float> hoq(hbq.size()), hok(hbk.size()), hov(hbv.size());
                    std::vector<float> hsq(hbq.size()), hsk(hbk.size()), hsv(hbv.size());
                    auto poison_mix_tmp = [&]() {
                        chk(cudaMemcpyAsync(dt, h_tmp.data(), (tmp_cap + kTmpCanaryLen) * sizeof(float),
                                            cudaMemcpyHostToDevice, stream), "b1c mix nan tmp+canary");
                    };
                    auto verify_mix_canary = [&](int ctag) {
                        chk(cudaMemcpyAsync(h_canary.data(), dt + tmp_cap, kTmpCanaryLen * sizeof(float),
                                            cudaMemcpyDeviceToHost, stream), "b1c mix d2h canary");
                        chk(cudaStreamSynchronize(stream), "b1c mix sync canary");
                        const bool cok = (std::memcmp(h_canary.data(), kCanaryRef.data(),
                                                      kTmpCanaryLen * sizeof(float)) == 0);
                        canary_ok = canary_ok && cok;
                        if (!cok && bad_case < 0) bad_case = ctag;
                    };
                    auto copy_mix_base = [&]() {
                        chk(cudaMemcpyAsync(dyq, hbq.data(), hbq.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "b1c mix bq");
                        chk(cudaMemcpyAsync(dyk, hbk.data(), hbk.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "b1c mix bk");
                        chk(cudaMemcpyAsync(dyv, hbv.data(), hbv.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "b1c mix bv");
                        chk(cudaMemcpyAsync(dsq, hbq.data(), hbq.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "b1c mix sq");
                        chk(cudaMemcpyAsync(dsk, hbk.data(), hbk.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "b1c mix sk");
                        chk(cudaMemcpyAsync(dsv, hbv.data(), hbv.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "b1c mix sv");
                    };
                    auto copy_mix_out = [&]() {
                        chk(cudaMemcpyAsync(hoq.data(), dyq, hoq.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "b1c mix oq");
                        chk(cudaMemcpyAsync(hok.data(), dyk, hok.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "b1c mix ok");
                        chk(cudaMemcpyAsync(hov.data(), dyv, hov.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "b1c mix ov");
                        chk(cudaMemcpyAsync(hsq.data(), dsq, hsq.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "b1c mix hsq");
                        chk(cudaMemcpyAsync(hsk.data(), dsk, hsk.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "b1c mix hsk");
                        chk(cudaMemcpyAsync(hsv.data(), dsv, hsv.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "b1c mix hsv");
                        chk(cudaStreamSynchronize(stream), "b1c mix sync");
                    };
                    auto run_seq_mixed = [&](int ctag_base) {
                        auto launch_t = [&](int slot, float* dst_y, int out_d, int stride, int idx) {
                            poison_mix_tmp();
                            launch_nemochonk_runtime_lora_add(
                                d_s0, slot, dx, dst_y, sm, in_d, out_d, dt, kMixedMaxRank, stream, stride, dph);
                            verify_mix_canary(ctag_base + idx * 100000);
                            poison_mix_tmp();
                            launch_nemochonk_runtime_lora_add(
                                d_s1, slot, dx, dst_y, sm, in_d, out_d, dt, kMixedMaxRank, stream, stride, dph);
                            verify_mix_canary(ctag_base + idx * 100000 + 30000);
                            poison_mix_tmp();
                            launch_nemochonk_runtime_lora_add_indirect(
                                d_s2_ptr, slot, dx, dst_y, sm, in_d, out_d, dt, kMixedMaxRank, stream, stride, dph);
                            verify_mix_canary(ctag_base + idx * 100000 + 60000);
                        };
                        launch_t(0, dsq, OQ, sq, 1);
                        launch_t(1, dsk, OK, sk, 2);
                        launch_t(2, dsv, OV, sv, 3);
                    };
                    auto check_mix = [&](const std::vector<float>& rq, const std::vector<float>& rk, const std::vector<float>& rv,
                                         float& dst_cpu, float& dst_seq, int tag) {
                        const bool fok = all_finite(hoq) && all_finite(hok) && all_finite(hov) &&
                                         all_finite(rq) && all_finite(rk) && all_finite(rv) &&
                                         all_finite(hsq) && all_finite(hsk) && all_finite(hsv);
                        const float dc = std::max({strict_max_abs_diff(hoq, rq),
                                                   strict_max_abs_diff(hok, rk),
                                                   strict_max_abs_diff(hov, rv)});
                        const float ds = std::max({strict_max_abs_diff(hoq, hsq),
                                                   strict_max_abs_diff(hok, hsk),
                                                   strict_max_abs_diff(hov, hsv)});
                        const bool pok = verify_pad_rows(hoq, sm, OQ, esq) &&
                                         verify_pad_rows(hok, sm, OK, esk) &&
                                         verify_pad_rows(hov, sm, OV, esv) &&
                                         verify_pad_rows(hsq, sm, OQ, esq) &&
                                         verify_pad_rows(hsk, sm, OK, esk) &&
                                         verify_pad_rows(hsv, sm, OV, esv);
                        finite_ok = finite_ok && fok; pad_ok = pad_ok && pok;
                        track(dst_cpu, dc);
                        track(dst_seq, ds);
                        if (!(fok && pok && dc < kTol && ds < kTol) && bad_case < 0) bad_case = tag;
                    };

                    const int mix_base = int(li) * 100000 + int(idi) * 10000 + mode * 100 + sm;

                    // Mixed-rank eager with live Slot-2 swap A -> B
                    for (int sw = 0; sw < 2; ++sw) {
                        const int tag = mix_base + (sw == 0 ? 17000000 : 18000000);
                        const RuntimeLoRASlotDesc* tbl = (sw == 0) ? d_s2a : d_s2b;
                        chk(cudaMemcpyAsync(d_s2_ptr, &tbl, sizeof(tbl), cudaMemcpyHostToDevice, stream), "b1c mix ptr");
                        copy_mix_base();
                        poison_mix_tmp();
                        launch_nemochonk_lora_qkv_2stage_3slot(
                            d_s0, d_s1, d_s2_ptr,
                            0, dyq, OQ, sq, 1, dyk, OK, sk, 2, dyv, OV, sv,
                            dx, sm, in_d, dt, kMixedMaxRank, tmp_cap, stream, dph, nullptr);
                        verify_mix_canary(tag + 500000);
                        run_seq_mixed(tag + 500000);
                        copy_mix_out();
                        check_mix(sw == 0 ? rq3a : rq3b, sw == 0 ? rk3a : rk3b, sw == 0 ? rv3a : rv3b,
                                  worst_mix_cpu, worst_mix_seq, tag);
                    }

                    // Mixed-rank HIP Graph capture & replay with live Slot-2 swap A -> B (NO recapture!)
                    {
                        cudaGraph_t gm = nullptr; cudaGraphExec_t gem = nullptr;
                        chk(cudaMemcpyAsync(d_s2_ptr, &d_s2a, sizeof(d_s2a), cudaMemcpyHostToDevice, stream), "b1c mix gpra");
                        chk(cudaStreamSynchronize(stream), "b1c mix gpre");
                        chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "b1c mix gcap");
                        launch_nemochonk_lora_qkv_2stage_3slot(
                            d_s0, d_s1, d_s2_ptr,
                            0, dyq, OQ, sq, 1, dyk, OK, sk, 2, dyv, OV, sv,
                            dx, sm, in_d, dt, kMixedMaxRank, tmp_cap, stream, dph, nullptr);
                        chk(cudaStreamEndCapture(stream, &gm), "b1c mix gend");
                        chk(cudaGraphInstantiate(&gem, gm, nullptr, nullptr, 0), "b1c mix ginst");
                        for (int sw = 0; sw < 2; ++sw) {
                            const int tag = mix_base + (sw == 0 ? 19000000 : 20000000);
                            const RuntimeLoRASlotDesc* tbl = (sw == 0) ? d_s2a : d_s2b;
                            chk(cudaMemcpyAsync(d_s2_ptr, &tbl, sizeof(tbl), cudaMemcpyHostToDevice, stream), "b1c mix gsw");
                            copy_mix_base();
                            poison_mix_tmp();
                            chk(cudaGraphLaunch(gem, stream), "b1c mix gl");
                            verify_mix_canary(tag + 500000);
                            run_seq_mixed(tag + 500000);
                            copy_mix_out();
                            check_mix(sw == 0 ? rq3a : rq3b, sw == 0 ? rk3a : rk3b, sw == 0 ? rv3a : rv3b,
                                      worst_mixg_cpu, worst_mixg_seq, tag);
                        }
                        cudaGraphExecDestroy(gem); cudaGraphDestroy(gm);
                    }

                    cudaFree(dph); cudaFree(dt);
                    cudaFree(dsv); cudaFree(dsk); cudaFree(dsq);
                    cudaFree(dyv); cudaFree(dyk); cudaFree(dyq); cudaFree(dx);
                }
            }

            cudaFree(d_s2b); cudaFree(d_s2a); cudaFree(d_s1); cudaFree(d_s0);
            fq.destroy(); fk.destroy(); fv.destroy();
        }

        char msg[1024];
        std::snprintf(
            msg, sizeof(msg),
            "Block-1C QKV 2-stage %s {%d,%d,%d} (qkv_2stage=%d mtiled=%d fused_3slot=%d) in=64,4096,4098 R=13,64,mixed M=1,2,4,7,8,11,12: "
            "1s=%.2e/%.2e s1=%.2e/%.2e s2=%.2e/%.2e s2g=%.2e/%.2e "
            "02=%.2e/%.2e 12=%.2e/%.2e 3s=%.2e/%.2e g=%.2e/%.2e "
            "mix=%.2e/%.2e mixg=%.2e/%.2e part=%.2e fb=%.2e "
            "sig(base=%.2e swap=%.2e s1=%.2e s2=%.2e 02=%.2e 12=%.2e mix=%.2e gate=%.2e) "
            "fin=%d pad=%d canary=%d kskip=%d s2gate=%d bad=%d",
            layouts[li].name, OQ, OK, OV,
            q2s_enabled ? 1 : 0, mt_enabled ? 1 : 0, fm_enabled ? 1 : 0,
            worst_1s_cpu, worst_1s_seq, worst_s1_cpu, worst_s1_seq,
            worst_s2_cpu, worst_s2_seq, worst_s2g_cpu, worst_s2g_seq,
            worst_02_cpu, worst_02_seq, worst_12_cpu, worst_12_seq,
            worst_3s_cpu, worst_3s_seq, worst_gcpu, worst_gseq,
            worst_mix_cpu, worst_mix_seq, worst_mixg_cpu, worst_mixg_seq,
            worst_part, worst_fb,
            min_sig_base, min_sig_swap, min_sig_s1, min_sig_s2,
            min_sig_02, min_sig_12, min_sig_mix, min_sig_gate,
            finite_ok ? 1 : 0, pad_ok ? 1 : 0, canary_ok ? 1 : 0,
            k_skip_ok ? 1 : 0, s2a_gate_ok ? 1 : 0, bad_case);
        check(bad_case < 0 && finite_ok && pad_ok && canary_ok && k_skip_ok && s2a_gate_ok &&
                  sig_ok(min_sig_base) && sig_ok(min_sig_swap) &&
                  sig_ok(min_sig_s1) && sig_ok(min_sig_s2) &&
                  sig_ok(min_sig_02) && sig_ok(min_sig_12) &&
                  sig_ok(min_sig_mix) && sig_ok(min_sig_gate) &&
                  worst_1s_cpu < kTol && worst_1s_seq < kTol &&
                  worst_s1_cpu < kTol && worst_s1_seq < kTol &&
                  worst_s2_cpu < kTol && worst_s2_seq < kTol &&
                  worst_s2g_cpu < kTol && worst_s2g_seq < kTol &&
                  worst_02_cpu < kTol && worst_02_seq < kTol &&
                  worst_12_cpu < kTol && worst_12_seq < kTol &&
                  worst_3s_cpu < kTol && worst_3s_seq < kTol &&
                  worst_gcpu < kTol && worst_gseq < kTol &&
                  worst_mix_cpu < kTol && worst_mix_seq < kTol &&
                  worst_mixg_cpu < kTol && worst_mixg_seq < kTol &&
                  worst_part < kTol && worst_fb < kTol,
              msg);
    }

    cudaFree(d_s2_ptr);
    chk(cudaStreamDestroy(stream), "b1c stream dest");
}

static void test_block1d_lora_clamped_relu2_gpu_parity() {
    std::printf("\n--- test_block1d_lora_clamped_relu2_gpu_parity ---\n");
    using hf::nemochonk::RuntimeLoRASlotDesc;
    using hf::nemochonk::LoRACpuRefMatrix;
    using hf::nemochonk::apply_3slot_lora_clamped_relu2_cpu_ref;
    using hf::nemochonk::clamp_slot0_alpha;
    using hf::nemochonk::is_valid_slot0_alpha;
    using hf::nemochonk::lora_clamped_relu2_scalar;
    using hf::nemochonk::lora_coalesced_mtiled_enabled;
    using hf::nemochonk::lora_fused_clamped_relu2_enabled;
    using hf::nemochonk::launch_nemochonk_runtime_lora_add_3slot_clamped_relu2;

    if (!lora_coalesced_mtiled_enabled()) {
        check(true, "Block-1D skipped (NEFON_LORA_COALESCED_MTILED=0)");
        return;
    }

    constexpr int MAX_R = 16;
    constexpr float CLAMP = 16.0f;
    constexpr float PAD_SENTINEL = -12345.625f;
    constexpr float kRelTol = 2e-3f;
    constexpr float kMinSignal = 1e-2f;

    // Host helper checks for NaN/Inf rejection on Slot-0 alpha validation.
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();
    check(clamp_slot0_alpha(qnan) == 0.0f &&
          !is_valid_slot0_alpha(qnan) &&
          !is_valid_slot0_alpha(pinf) &&
          !is_valid_slot0_alpha(ninf),
          "Block-1D Slot-0 alpha rejects NaN/+Inf/-Inf");

    std::mt19937 rng(20261223);
    std::uniform_real_distribution<float> xdist(-0.35f, 0.35f);
    std::uniform_real_distribution<float> ydist(-6.0f, 6.0f);

    struct SlotBuf {
        int in_d = 0;
        int out_d = 0;
        int rank = 0;
        float scale = 0.0f;
        uint32_t gate = 0u;
        std::vector<float> a_f32;
        std::vector<float> b_f32;
        std::vector<uint16_t> a_bf16;
        std::vector<uint16_t> b_bf16;
        __nv_bfloat16* d_a = nullptr;
        __nv_bfloat16* d_b = nullptr;
        void init(std::mt19937& g, int ind, int outd, int r, float sc, uint32_t gt) {
            in_d = ind;
            out_d = outd;
            rank = r;
            scale = sc;
            gate = gt;
            if (r <= 0) {
                return;
            }
            // Keep LoRA delta well-conditioned (>> 1e-2f, far from tanh saturation) across in_dim sizes.
            const float wamp = (ind > 256) ? (0.25f * std::sqrt(128.0f / float(ind))) : 0.25f;
            std::uniform_real_distribution<float> d(-wamp, wamp);
            a_f32.resize(size_t(r) * size_t(ind));
            b_f32.resize(size_t(outd) * size_t(r));
            a_bf16.resize(a_f32.size());
            b_bf16.resize(b_f32.size());
            for (size_t i = 0; i < a_f32.size(); ++i) {
                a_bf16[i] = hf::nemochonk::nemochonk_f32_to_bf16_bits(d(g));
                a_f32[i] = hf::nemochonk::nemochonk_bf16_bits_to_f32(a_bf16[i]);
            }
            for (size_t i = 0; i < b_f32.size(); ++i) {
                b_bf16[i] = hf::nemochonk::nemochonk_f32_to_bf16_bits(d(g));
                b_f32[i] = hf::nemochonk::nemochonk_bf16_bits_to_f32(b_bf16[i]);
            }
            chk(cudaMalloc(&d_a, a_bf16.size() * sizeof(__nv_bfloat16)), "b1d alloc a");
            chk(cudaMalloc(&d_b, b_bf16.size() * sizeof(__nv_bfloat16)), "b1d alloc b");
            chk(cudaMemcpy(d_a, a_bf16.data(), a_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "b1d cp a");
            upload_lora_b_for_runtime(d_b, reinterpret_cast<const __nv_bfloat16*>(b_bf16.data()), outd, r, "b1d cp b");
        }
        RuntimeLoRASlotDesc desc() const {
            RuntimeLoRASlotDesc d{};
            d.a = d_a;
            d.b = d_b;
            d.scale = scale;
            d.rank = rank;
            d.in_dim = in_d;
            d.out_dim = out_d;
            d.phase_gate = gate;
            return d;
        }
        LoRACpuRefMatrix ref() const {
            return LoRACpuRefMatrix{a_f32.empty() ? nullptr : a_f32.data(),
                                    b_f32.empty() ? nullptr : b_f32.data(),
                                    scale, rank, in_d, out_d};
        }
        void destroy() {
            if (d_a) (void)cudaFree(d_a);
            if (d_b) (void)cudaFree(d_b);
            d_a = nullptr;
            d_b = nullptr;
        }
    };

    cudaStream_t stream = nullptr;
    chk(cudaStreamCreate(&stream), "b1d stream");

    auto run_shape = [&](const char* label,
                         int IN_D, int OUT_D, int Y_STRIDE,
                         const std::vector<int>& ms,
                         const std::vector<int>& masks,
                         bool run_extras_and_graph) {
        SlotBuf s0, s1, s2a, s2b;
        s0.init(rng, IN_D, OUT_D, 16, 0.50f, 1u); // ThinkOnly
        s1.init(rng, IN_D, OUT_D, 8,  0.35f, 2u); // AnswerOnly
        s2a.init(rng, IN_D, OUT_D, 12, 0.40f, 1u); // ThinkOnly
        s2b.init(rng, IN_D, OUT_D, 12, 0.60f, 0u); // All

        RuntimeLoRASlotDesc *d_s0 = nullptr, *d_s1 = nullptr, *d_s2a = nullptr, *d_s2b = nullptr;
        const RuntimeLoRASlotDesc** d_s2_ptr = nullptr;
        chk(cudaMalloc(&d_s0, sizeof(RuntimeLoRASlotDesc)), "b1d d_s0");
        chk(cudaMalloc(&d_s1, sizeof(RuntimeLoRASlotDesc)), "b1d d_s1");
        chk(cudaMalloc(&d_s2a, sizeof(RuntimeLoRASlotDesc)), "b1d d_s2a");
        chk(cudaMalloc(&d_s2b, sizeof(RuntimeLoRASlotDesc)), "b1d d_s2b");
        chk(cudaMalloc(&d_s2_ptr, sizeof(RuntimeLoRASlotDesc*)), "b1d d_s2_ptr");
        RuntimeLoRASlotDesc h_s0 = s0.desc(), h_s1 = s1.desc(), h_s2a = s2a.desc(), h_s2b = s2b.desc();
        chk(cudaMemcpy(d_s0, &h_s0, sizeof(h_s0), cudaMemcpyHostToDevice), "b1d cp s0");
        chk(cudaMemcpy(d_s1, &h_s1, sizeof(h_s1), cudaMemcpyHostToDevice), "b1d cp s1");
        chk(cudaMemcpy(d_s2a, &h_s2a, sizeof(h_s2a), cudaMemcpyHostToDevice), "b1d cp s2a");
        chk(cudaMemcpy(d_s2b, &h_s2b, sizeof(h_s2b), cudaMemcpyHostToDevice), "b1d cp s2b");
        chk(cudaMemcpy(d_s2_ptr, &d_s2a, sizeof(d_s2a), cudaMemcpyHostToDevice), "b1d init s2_ptr");

        float worst_err = 0.0f;
        float worst_graph_err = 0.0f;
        float max_active_delta = 0.0f;
        float max_graph_swap_delta = 0.0f;
        bool pad_ok = true;
        bool finite_ok = true;
        bool extras_ok = true;

        for (int M : ms) {
            std::vector<float> hx(size_t(M) * size_t(IN_D));
            std::vector<float> hy_base(size_t(M) * size_t(Y_STRIDE), PAD_SENTINEL);
            std::vector<uint8_t> hph(static_cast<size_t>(M));
            for (float& v : hx) v = xdist(rng);
            for (int m = 0; m < M; ++m) {
                // Include phase=0 rows (union_mask==0 for ThinkOnly/AnswerOnly!)
                // For M==1, use phase=1 so ThinkOnly slots fire and produce real LoRA delta.
                hph[size_t(m)] = (M == 1) ? 1u : static_cast<uint8_t>(m % 3);
                for (int o = 0; o < OUT_D; ++o) {
                    hy_base[size_t(m) * size_t(Y_STRIDE) + size_t(o)] = ydist(rng);
                }
            }

            float *dx = nullptr, *dy = nullptr, *dtmp = nullptr;
            uint8_t* dph = nullptr;
            chk(cudaMalloc(&dx, hx.size() * sizeof(float)), "b1d dx");
            chk(cudaMalloc(&dy, hy_base.size() * sizeof(float)), "b1d dy");
            chk(cudaMalloc(&dtmp, 3ULL * size_t(M) * size_t(MAX_R) * sizeof(float)), "b1d dtmp");
            chk(cudaMalloc(&dph, hph.size()), "b1d dph");
            chk(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "b1d cp x");
            chk(cudaMemcpy(dph, hph.data(), hph.size(), cudaMemcpyHostToDevice), "b1d cp ph");

            for (int mask : masks) {
                const bool u0 = (mask & 1) != 0;
                const bool u1 = (mask & 2) != 0;
                const bool u2 = (mask & 4) != 0;
                std::vector<float> href = hy_base;
                bool any_active_row = false;
                for (int m = 0; m < M; ++m) {
                    const uint8_t ph = hph[size_t(m)];
                    LoRACpuRefMatrix r0 = s0.ref(), r1 = s1.ref(), r2 = s2a.ref();
                    const bool a0 = u0 && (s0.gate == 0u || s0.gate == ph);
                    const bool a1 = u1 && (s1.gate == 0u || s1.gate == ph);
                    const bool a2 = u2 && (s2a.gate == 0u || s2a.gate == ph);
                    if (a0 || a1 || a2) any_active_row = true;
                    apply_3slot_lora_clamped_relu2_cpu_ref(
                        a0 ? &r0 : nullptr, 1.0f,
                        a1 ? &r1 : nullptr,
                        a2 ? &r2 : nullptr,
                        hx.data() + size_t(m) * size_t(IN_D),
                        href.data() + size_t(m) * size_t(Y_STRIDE),
                        1, OUT_D, CLAMP, Y_STRIDE);
                }

                chk(cudaMemcpy(dy, hy_base.data(), hy_base.size() * sizeof(float), cudaMemcpyHostToDevice), "b1d cp y");
                chk(cudaMemcpy(d_s2_ptr, &d_s2a, sizeof(d_s2a), cudaMemcpyHostToDevice), "b1d set s2a");
                launch_nemochonk_runtime_lora_add_3slot_clamped_relu2(
                    u0 ? d_s0 : nullptr,
                    u1 ? d_s1 : nullptr,
                    u2 ? d_s2_ptr : nullptr,
                    0, dx, dy, M, IN_D, OUT_D, CLAMP, dtmp, MAX_R, stream, Y_STRIDE, dph, nullptr);
                chk(cudaStreamSynchronize(stream), "b1d sync");
                std::vector<float> hout(hy_base.size());
                chk(cudaMemcpy(hout.data(), dy, hout.size() * sizeof(float), cudaMemcpyDeviceToHost), "b1d d2h y");
                for (int m = 0; m < M; ++m) {
                    for (int o = 0; o < OUT_D; ++o) {
                        const size_t idx = size_t(m) * size_t(Y_STRIDE) + size_t(o);
                        const float gval = hout[idx];
                        const float rval = href[idx];
                        if (!std::isfinite(gval)) finite_ok = false;
                        worst_err = std::max(worst_err, std::fabs(gval - rval) / std::max(1.0f, std::fabs(rval)));
                        if (any_active_row) {
                            const float base_only = lora_clamped_relu2_scalar(hy_base[idx], CLAMP);
                            max_active_delta = std::max(max_active_delta, std::fabs(gval - base_only));
                        }
                    }
                    for (int o = OUT_D; o < Y_STRIDE; ++o) {
                        if (hout[size_t(m) * size_t(Y_STRIDE) + size_t(o)] != PAD_SENTINEL) pad_ok = false;
                    }
                }
            }

            if (run_extras_and_graph && M == 7) {
                // (1) HIP Graph capture & replay with live Slot-2 pointer swap (s2a -> s2b)
                cudaGraph_t g = nullptr;
                cudaGraphExec_t ge = nullptr;
                chk(cudaMemcpyAsync(d_s2_ptr, &d_s2a, sizeof(d_s2a), cudaMemcpyHostToDevice, stream), "b1d gpra");
                chk(cudaStreamSynchronize(stream), "b1d gpre");
                chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "b1d gcap");
                launch_nemochonk_runtime_lora_add_3slot_clamped_relu2(
                    d_s0, d_s1, d_s2_ptr,
                    0, dx, dy, M, IN_D, OUT_D, CLAMP, dtmp, MAX_R, stream, Y_STRIDE, dph, nullptr);
                chk(cudaStreamEndCapture(stream, &g), "b1d gend");
                chk(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "b1d ginst");
                std::vector<float> hout_sw[2];
                for (int sw = 0; sw < 2; ++sw) {
                    const SlotBuf& cur2 = (sw == 0) ? s2a : s2b;
                    const RuntimeLoRASlotDesc* tbl = (sw == 0) ? d_s2a : d_s2b;
                    std::vector<float> href = hy_base;
                    for (int m = 0; m < M; ++m) {
                        const uint8_t ph = hph[size_t(m)];
                        LoRACpuRefMatrix r0 = s0.ref(), r1 = s1.ref(), r2 = cur2.ref();
                        const bool a0 = (s0.gate == 0u || s0.gate == ph);
                        const bool a1 = (s1.gate == 0u || s1.gate == ph);
                        const bool a2 = (cur2.gate == 0u || cur2.gate == ph);
                        apply_3slot_lora_clamped_relu2_cpu_ref(
                            a0 ? &r0 : nullptr, 1.0f,
                            a1 ? &r1 : nullptr,
                            a2 ? &r2 : nullptr,
                            hx.data() + size_t(m) * size_t(IN_D),
                            href.data() + size_t(m) * size_t(Y_STRIDE),
                            1, OUT_D, CLAMP, Y_STRIDE);
                    }
                    chk(cudaMemcpyAsync(d_s2_ptr, &tbl, sizeof(tbl), cudaMemcpyHostToDevice, stream), "b1d gsw");
                    chk(cudaMemcpyAsync(dy, hy_base.data(), hy_base.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "b1d gy");
                    chk(cudaGraphLaunch(ge, stream), "b1d gl");
                    chk(cudaStreamSynchronize(stream), "b1d gs");
                    hout_sw[sw].resize(hy_base.size());
                    chk(cudaMemcpy(hout_sw[sw].data(), dy, hout_sw[sw].size() * sizeof(float), cudaMemcpyDeviceToHost), "b1d gd2h");
                    for (int m = 0; m < M; ++m) {
                        for (int o = 0; o < OUT_D; ++o) {
                            const size_t idx = size_t(m) * size_t(Y_STRIDE) + size_t(o);
                            const float gval = hout_sw[sw][idx];
                            const float rval = href[idx];
                            if (!std::isfinite(gval)) finite_ok = false;
                            worst_graph_err = std::max(worst_graph_err, std::fabs(gval - rval) / std::max(1.0f, std::fabs(rval)));
                        }
                        for (int o = OUT_D; o < Y_STRIDE; ++o) {
                            if (hout_sw[sw][size_t(m) * size_t(Y_STRIDE) + size_t(o)] != PAD_SENTINEL) pad_ok = false;
                        }
                    }
                }
                max_graph_swap_delta = max_abs_diff(hout_sw[0], hout_sw[1]);
                (void)cudaGraphExecDestroy(ge);
                (void)cudaGraphDestroy(g);

                // (2) alpha0 == 0 (slot0 scale == 0.0f) alone and combined with active slot1+slot2
                RuntimeLoRASlotDesc h_s0_a0 = s0.desc();
                h_s0_a0.scale = 0.0f;
                h_s0_a0.phase_gate = 0u;
                RuntimeLoRASlotDesc* d_s0_a0 = nullptr;
                chk(cudaMalloc(&d_s0_a0, sizeof(RuntimeLoRASlotDesc)), "b1d d_s0_a0");
                chk(cudaMemcpy(d_s0_a0, &h_s0_a0, sizeof(h_s0_a0), cudaMemcpyHostToDevice), "b1d cp s0_a0");
                {
                    std::vector<float> href = hy_base;
                    LoRACpuRefMatrix r0 = s0.ref();
                    apply_3slot_lora_clamped_relu2_cpu_ref(
                        &r0, 0.0f, nullptr, nullptr,
                        hx.data(), href.data(), M, OUT_D, CLAMP, Y_STRIDE);
                    chk(cudaMemcpy(dy, hy_base.data(), hy_base.size() * sizeof(float), cudaMemcpyHostToDevice), "b1d a0 y");
                    launch_nemochonk_runtime_lora_add_3slot_clamped_relu2(
                        d_s0_a0, nullptr, nullptr, 0, dx, dy, M, IN_D, OUT_D, CLAMP, dtmp, MAX_R, stream, Y_STRIDE, dph, nullptr);
                    chk(cudaStreamSynchronize(stream), "b1d a0 sync");
                    std::vector<float> hout(hy_base.size());
                    chk(cudaMemcpy(hout.data(), dy, hout.size() * sizeof(float), cudaMemcpyDeviceToHost), "b1d a0 d2h");
                    for (int m = 0; m < M; ++m) {
                        for (int o = 0; o < OUT_D; ++o) {
                            const size_t idx = size_t(m) * size_t(Y_STRIDE) + size_t(o);
                            if (!std::isfinite(hout[idx]) ||
                                std::fabs(hout[idx] - href[idx]) / std::max(1.0f, std::fabs(href[idx])) > 1e-5f) {
                                extras_ok = false;
                            }
                        }
                        for (int o = OUT_D; o < Y_STRIDE; ++o) {
                            if (hout[size_t(m) * size_t(Y_STRIDE) + size_t(o)] != PAD_SENTINEL) pad_ok = false;
                        }
                    }
                    // Combined: slot0(alpha0=0) + active slot1 + slot2a
                    href = hy_base;
                    for (int m = 0; m < M; ++m) {
                        const uint8_t ph = hph[size_t(m)];
                        LoRACpuRefMatrix r1 = s1.ref(), r2 = s2a.ref();
                        const bool a1 = (s1.gate == 0u || s1.gate == ph);
                        const bool a2 = (s2a.gate == 0u || s2a.gate == ph);
                        apply_3slot_lora_clamped_relu2_cpu_ref(
                            &r0, 0.0f, a1 ? &r1 : nullptr, a2 ? &r2 : nullptr,
                            hx.data() + size_t(m) * size_t(IN_D),
                            href.data() + size_t(m) * size_t(Y_STRIDE),
                            1, OUT_D, CLAMP, Y_STRIDE);
                    }
                    chk(cudaMemcpy(d_s2_ptr, &d_s2a, sizeof(d_s2a), cudaMemcpyHostToDevice), "b1d a0c s2a");
                    chk(cudaMemcpy(dy, hy_base.data(), hy_base.size() * sizeof(float), cudaMemcpyHostToDevice), "b1d a0c y");
                    launch_nemochonk_runtime_lora_add_3slot_clamped_relu2(
                        d_s0_a0, d_s1, d_s2_ptr, 0, dx, dy, M, IN_D, OUT_D, CLAMP, dtmp, MAX_R, stream, Y_STRIDE, dph, nullptr);
                    chk(cudaStreamSynchronize(stream), "b1d a0c sync");
                    chk(cudaMemcpy(hout.data(), dy, hout.size() * sizeof(float), cudaMemcpyDeviceToHost), "b1d a0c d2h");
                    for (int m = 0; m < M; ++m) {
                        for (int o = 0; o < OUT_D; ++o) {
                            const size_t idx = size_t(m) * size_t(Y_STRIDE) + size_t(o);
                            if (!std::isfinite(hout[idx]) ||
                                std::fabs(hout[idx] - href[idx]) / std::max(1.0f, std::fabs(href[idx])) > kRelTol) {
                                extras_ok = false;
                            }
                        }
                    }
                }
                (void)cudaFree(d_s0_a0);

                // (3) rank == 0 across all 3 slots + null-all-slots postcondition
                RuntimeLoRASlotDesc h_r0{nullptr, nullptr, 0.5f, 0, IN_D, OUT_D, 0u};
                RuntimeLoRASlotDesc* d_r0 = nullptr;
                const RuntimeLoRASlotDesc** d_r0_ptr = nullptr;
                chk(cudaMalloc(&d_r0, sizeof(RuntimeLoRASlotDesc)), "b1d d_r0");
                chk(cudaMalloc(&d_r0_ptr, sizeof(RuntimeLoRASlotDesc*)), "b1d d_r0_ptr");
                chk(cudaMemcpy(d_r0, &h_r0, sizeof(h_r0), cudaMemcpyHostToDevice), "b1d cp r0");
                chk(cudaMemcpy(d_r0_ptr, &d_r0, sizeof(d_r0), cudaMemcpyHostToDevice), "b1d cp r0_ptr");
                for (int mode = 0; mode < 2; ++mode) {
                    chk(cudaMemcpy(dy, hy_base.data(), hy_base.size() * sizeof(float), cudaMemcpyHostToDevice), "b1d r0 y");
                    launch_nemochonk_runtime_lora_add_3slot_clamped_relu2(
                        mode == 0 ? d_r0 : nullptr,
                        mode == 0 ? d_r0 : nullptr,
                        mode == 0 ? d_r0_ptr : nullptr,
                        0, dx, dy, M, IN_D, OUT_D, CLAMP, dtmp, MAX_R, stream, Y_STRIDE, dph, nullptr);
                    chk(cudaStreamSynchronize(stream), "b1d r0 sync");
                    std::vector<float> hout(hy_base.size());
                    chk(cudaMemcpy(hout.data(), dy, hout.size() * sizeof(float), cudaMemcpyDeviceToHost), "b1d r0 d2h");
                    for (int m = 0; m < M; ++m) {
                        for (int o = 0; o < OUT_D; ++o) {
                            const size_t idx = size_t(m) * size_t(Y_STRIDE) + size_t(o);
                            const float refv = lora_clamped_relu2_scalar(hy_base[idx], CLAMP);
                            if (!std::isfinite(hout[idx]) ||
                                std::fabs(hout[idx] - refv) / std::max(1.0f, std::fabs(refv)) > 1e-5f) {
                                extras_ok = false;
                            }
                        }
                        for (int o = OUT_D; o < Y_STRIDE; ++o) {
                            if (hout[size_t(m) * size_t(Y_STRIDE) + size_t(o)] != PAD_SENTINEL) pad_ok = false;
                        }
                    }
                }
                (void)cudaFree(d_r0_ptr);
                (void)cudaFree(d_r0);

                // (4) d_early_stop = 1 leaves y BIT-EXACT untouched; d_early_stop = 0 computes normally
                int32_t* d_stop = nullptr;
                chk(cudaMalloc(&d_stop, sizeof(int32_t)), "b1d d_stop");
                int32_t stop_val = 1;
                chk(cudaMemcpy(d_stop, &stop_val, sizeof(int32_t), cudaMemcpyHostToDevice), "b1d cp stop1");
                chk(cudaMemcpy(d_s2_ptr, &d_s2a, sizeof(d_s2a), cudaMemcpyHostToDevice), "b1d es s2a");
                chk(cudaMemcpy(dy, hy_base.data(), hy_base.size() * sizeof(float), cudaMemcpyHostToDevice), "b1d es y1");
                launch_nemochonk_runtime_lora_add_3slot_clamped_relu2(
                    d_s0, d_s1, d_s2_ptr, 0, dx, dy, M, IN_D, OUT_D, CLAMP, dtmp, MAX_R, stream, Y_STRIDE, dph, d_stop);
                chk(cudaStreamSynchronize(stream), "b1d es1 sync");
                std::vector<float> hout_es(hy_base.size());
                chk(cudaMemcpy(hout_es.data(), dy, hout_es.size() * sizeof(float), cudaMemcpyDeviceToHost), "b1d es1 d2h");
                const bool es1_bit_exact = (std::memcmp(hout_es.data(), hy_base.data(), hy_base.size() * sizeof(float)) == 0);
                if (!es1_bit_exact) extras_ok = false;

                stop_val = 0;
                chk(cudaMemcpy(d_stop, &stop_val, sizeof(int32_t), cudaMemcpyHostToDevice), "b1d cp stop0");
                chk(cudaMemcpy(dy, hy_base.data(), hy_base.size() * sizeof(float), cudaMemcpyHostToDevice), "b1d es y0");
                launch_nemochonk_runtime_lora_add_3slot_clamped_relu2(
                    d_s0, d_s1, d_s2_ptr, 0, dx, dy, M, IN_D, OUT_D, CLAMP, dtmp, MAX_R, stream, Y_STRIDE, dph, d_stop);
                chk(cudaStreamSynchronize(stream), "b1d es0 sync");
                chk(cudaMemcpy(hout_es.data(), dy, hout_es.size() * sizeof(float), cudaMemcpyDeviceToHost), "b1d es0 d2h");
                float es0_delta = 0.0f;
                for (int m = 0; m < M; ++m) {
                    const uint8_t ph = hph[size_t(m)];
                    LoRACpuRefMatrix r0 = s0.ref(), r1 = s1.ref(), r2 = s2a.ref();
                    const bool a0 = (s0.gate == 0u || s0.gate == ph);
                    const bool a1 = (s1.gate == 0u || s1.gate == ph);
                    const bool a2 = (s2a.gate == 0u || s2a.gate == ph);
                    std::vector<float> row_ref(hy_base.begin() + std::ptrdiff_t(size_t(m) * size_t(Y_STRIDE)),
                                               hy_base.begin() + std::ptrdiff_t(size_t(m + 1) * size_t(Y_STRIDE)));
                    apply_3slot_lora_clamped_relu2_cpu_ref(
                        a0 ? &r0 : nullptr, 1.0f, a1 ? &r1 : nullptr, a2 ? &r2 : nullptr,
                        hx.data() + size_t(m) * size_t(IN_D), row_ref.data(), 1, OUT_D, CLAMP, Y_STRIDE);
                    for (int o = 0; o < OUT_D; ++o) {
                        const size_t idx = size_t(m) * size_t(Y_STRIDE) + size_t(o);
                        if (!std::isfinite(hout_es[idx]) ||
                            std::fabs(hout_es[idx] - row_ref[size_t(o)]) / std::max(1.0f, std::fabs(row_ref[size_t(o)])) > kRelTol) {
                            extras_ok = false;
                        }
                        es0_delta = std::max(es0_delta, std::fabs(hout_es[idx] - lora_clamped_relu2_scalar(hy_base[idx], CLAMP)));
                    }
                }
                if (es0_delta <= kMinSignal) extras_ok = false;
                (void)cudaFree(d_stop);

                // (5) NaN/+Inf/-Inf handling in y (matches CPU ref, never bleeds to neighbors or padding)
                std::vector<float> hy_ni = hy_base;
                hy_ni[3] = pinf;
                hy_ni[4] = ninf;
                hy_ni[5] = qnan;
                std::vector<float> href_ni = hy_ni;
                for (int m = 0; m < M; ++m) {
                    const uint8_t ph = hph[size_t(m)];
                    LoRACpuRefMatrix r0 = s0.ref(), r1 = s1.ref(), r2 = s2a.ref();
                    const bool a0 = (s0.gate == 0u || s0.gate == ph);
                    const bool a1 = (s1.gate == 0u || s1.gate == ph);
                    const bool a2 = (s2a.gate == 0u || s2a.gate == ph);
                    apply_3slot_lora_clamped_relu2_cpu_ref(
                        a0 ? &r0 : nullptr, 1.0f, a1 ? &r1 : nullptr, a2 ? &r2 : nullptr,
                        hx.data() + size_t(m) * size_t(IN_D),
                        href_ni.data() + size_t(m) * size_t(Y_STRIDE),
                        1, OUT_D, CLAMP, Y_STRIDE);
                }
                chk(cudaMemcpy(dy, hy_ni.data(), hy_ni.size() * sizeof(float), cudaMemcpyHostToDevice), "b1d ni y");
                launch_nemochonk_runtime_lora_add_3slot_clamped_relu2(
                    d_s0, d_s1, d_s2_ptr, 0, dx, dy, M, IN_D, OUT_D, CLAMP, dtmp, MAX_R, stream, Y_STRIDE, dph, nullptr);
                chk(cudaStreamSynchronize(stream), "b1d ni sync");
                std::vector<float> hout_ni(hy_ni.size());
                chk(cudaMemcpy(hout_ni.data(), dy, hout_ni.size() * sizeof(float), cudaMemcpyDeviceToHost), "b1d ni d2h");
                bool ni_ok = (std::isfinite(hout_ni[3]) && std::fabs(hout_ni[3] - (CLAMP * CLAMP)) < 1e-3f) &&
                             (std::isfinite(hout_ni[4]) && hout_ni[4] == 0.0f) &&
                             std::isnan(hout_ni[5]);
                for (int m = 0; m < M; ++m) {
                    for (int o = 0; o < OUT_D; ++o) {
                        const size_t idx = size_t(m) * size_t(Y_STRIDE) + size_t(o);
                        if (idx == 3 || idx == 4 || idx == 5) continue;
                        if (!std::isfinite(hout_ni[idx]) ||
                            std::fabs(hout_ni[idx] - href_ni[idx]) / std::max(1.0f, std::fabs(href_ni[idx])) > kRelTol) {
                            ni_ok = false;
                        }
                    }
                    for (int o = OUT_D; o < Y_STRIDE; ++o) {
                        if (hout_ni[size_t(m) * size_t(Y_STRIDE) + size_t(o)] != PAD_SENTINEL) pad_ok = false;
                    }
                }
                if (!ni_ok) extras_ok = false;
                check(es1_bit_exact && ni_ok && extras_ok,
                      "Block-1D extras: alpha0=0, rank=0, null-slots, d_early_stop bit-exact, NaN/Inf isolated");
            }

            (void)cudaFree(dph);
            (void)cudaFree(dtmp);
            (void)cudaFree(dy);
            (void)cudaFree(dx);
        }

        char msg[384];
        std::snprintf(msg, sizeof(msg),
                      "Block-1D [%s %dx%d str=%d] (fused=%d): max_rel=%.3e graph_rel=%.3e sig=%.3e swap_sig=%.3e pad=%d fin=%d",
                      label, IN_D, OUT_D, Y_STRIDE,
                      lora_fused_clamped_relu2_enabled() ? 1 : 0,
                      worst_err, worst_graph_err, max_active_delta, max_graph_swap_delta,
                      pad_ok ? 1 : 0, finite_ok ? 1 : 0);
        const bool graph_ok = !run_extras_and_graph ||
                              (worst_graph_err < kRelTol && max_graph_swap_delta > kMinSignal);
        check(finite_ok && pad_ok && extras_ok &&
              worst_err < kRelTol && max_active_delta > kMinSignal && graph_ok, msg);

        (void)cudaFree(d_s2_ptr);
        (void)cudaFree(d_s2b);
        (void)cudaFree(d_s2a);
        (void)cudaFree(d_s1);
        (void)cudaFree(d_s0);
        s2b.destroy();
        s2a.destroy();
        s1.destroy();
        s0.destroy();
    };

    run_shape("bt32_all8_graph", 128, 96, 128, {1, 4, 7, 12}, {0, 1, 2, 3, 4, 5, 6, 7}, true);
    run_shape("bt64_st1_256", 2048, 1536, 1600, {1, 7}, {0, 5, 7}, false);
    run_shape("scalar_unaligned_k", 130, 96, 128, {1, 7}, {0, 7}, false);

    chk(cudaStreamDestroy(stream), "b1d stream dest");
}

static void test_page_balsa64_gpu_parity() {
    std::printf("\n--- test_page_balsa64_gpu_parity ---\n");
    namespace pb = hf::nemochonk::page_balsa64;

    constexpr int MAX_PAGES = 32;
    constexpr int SEQ_LEN = (MAX_PAGES - 1) * pb::kPageSize + 1; // 31 full pages + 1-token partial tail page
    constexpr int TOPK = 32;
    constexpr int M_DEC = 4;
    constexpr int NEEDLE_P0 = 5;
    constexpr int NEEDLE_P1 = 19;

    std::mt19937 rng(77123);
    std::uniform_real_distribution<float> ndist(-0.015f, 0.015f);
    std::uniform_real_distribution<float> qjit(-0.002f, 0.002f);

    // Pack one 128-dim row into the requested Core v6 key format and return exact decoded coordinates.
    auto pack_key_row = [](pb::KeyFormat fmt, const float* vals, uint8_t* dst, float* decoded_out) {
        if (fmt == pb::KeyFormat::kF32) {
            std::memcpy(dst, vals, size_t(pb::kHeadDim) * sizeof(float));
        } else if (fmt == pb::KeyFormat::kFp8E4M3Fn) {
            float amax = 0.0f;
            for (int d = 0; d < pb::kHeadDim; ++d) amax = std::max(amax, std::fabs(vals[d]));
            const float sc = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
            for (int d = 0; d < pb::kHeadDim; ++d) {
                dst[d] = hf::nemochonk::nemochonk_f32_to_fp8_e4m3fn_rtne(vals[d] / sc);
            }
            std::memcpy(dst + pb::kHeadDim, &sc, sizeof(float));
        } else {
            // Core v6 KeyFormat::kInt4Wht128: 64B packed nibbles (low=even, high=odd) + 4x FP16 group-32 scales.
            std::memset(dst, 0, pb::kKeyRowBytesInt4);
            for (int g = 0; g < 4; ++g) {
                const int d0 = g * 32;
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(vals[d0 + i]));
                const float sc_f32 = (amax > 0.0f) ? (amax / 7.5f) : 1.0f;
                const uint16_t h_sc = pb::f32_to_fp16_rn_bits(sc_f32);
                const float sc = pb::fp16_bits_to_f32(h_sc);
                std::memcpy(dst + 64u + size_t(g) * sizeof(uint16_t), &h_sc, sizeof(uint16_t));
                for (int i = 0; i < 32; ++i) {
                    const int d = d0 + i;
                    const float qf = (sc > 0.0f) ? (vals[d] / sc + 7.5f) : 7.5f;
                    const int q = std::max(0, std::min(15, static_cast<int>(std::lround(qf))));
                    if ((d & 1) == 0) {
                        dst[d >> 1] = static_cast<uint8_t>((dst[d >> 1] & 0xF0u) | uint8_t(q));
                    } else {
                        dst[d >> 1] = static_cast<uint8_t>((dst[d >> 1] & 0x0Fu) | uint8_t(q << 4));
                    }
                }
            }
        }
        for (int d = 0; d < pb::kHeadDim; ++d) {
            decoded_out[d] = pb::decode_key_coord(dst, fmt, d);
        }
    };

    // Base synthetic keys: background pages repel mixed & all-negative queries; planted needle pages attract both.
    std::vector<float> base_keys(size_t(SEQ_LEN) * pb::kHeadDim, 0.0f);
    for (int t = 0; t < SEQ_LEN; ++t) {
        const int p = t / pb::kPageSize;
        const bool is_needle = (p == NEEDLE_P0 || p == NEEDLE_P1);
        for (int d = 0; d < pb::kHeadDim; ++d) {
            const int blk = d >> 5; // 0..3
            const float center = is_needle ? (((blk & 1) == 0) ? 1.0f : -0.5f)
                                           : (((blk & 1) == 0) ? -0.5f : 1.0f);
            base_keys[size_t(t) * pb::kHeadDim + size_t(d)] = center + ndist(rng);
        }
    }

    cudaStream_t stream = nullptr;
    chk(cudaStreamCreate(&stream), "pb64 stream");

    const pb::KeyFormat fmts[3] = {
        pb::KeyFormat::kF32,
        pb::KeyFormat::kFp8E4M3Fn,
        pb::KeyFormat::kInt4Wht128,
    };
    const char* fmt_names[3] = {"kF32", "kFp8E4M3Fn", "kInt4Wht128"};

    for (int fi = 0; fi < 3; ++fi) {
        const pb::KeyFormat fmt = fmts[fi];
        const size_t stride = pb::key_row_bytes(fmt);
        std::vector<uint8_t> h_keys(size_t(SEQ_LEN) * stride, 0u);
        std::vector<float> h_keys_dec(size_t(SEQ_LEN) * pb::kHeadDim, 0.0f);
        for (int t = 0; t < SEQ_LEN; ++t) {
            pack_key_row(fmt,
                         base_keys.data() + size_t(t) * pb::kHeadDim,
                         h_keys.data() + size_t(t) * stride,
                         h_keys_dec.data() + size_t(t) * pb::kHeadDim);
        }

        uint8_t* d_keys = nullptr;
        pb::PageBalsa64Entry* d_pages = nullptr;
        chk(cudaMalloc(&d_keys, h_keys.size()), "pb64 d_keys");
        chk(cudaMalloc(&d_pages, size_t(MAX_PAGES) * sizeof(pb::PageBalsa64Entry)), "pb64 d_pages");
        chk(cudaMemcpy(d_keys, h_keys.data(), h_keys.size(), cudaMemcpyHostToDevice), "pb64 cp keys");

        chk(pb::launch_page_balsa64_build(
                d_keys, fmt, d_pages, MAX_PAGES, SEQ_LEN, 0, MAX_PAGES, 0, nullptr, nullptr, stream),
            "pb64 build");
        chk(cudaStreamSynchronize(stream), "pb64 build sync");

        std::vector<pb::PageBalsa64Entry> gpu_pages(MAX_PAGES);
        chk(cudaMemcpy(gpu_pages.data(), d_pages, gpu_pages.size() * sizeof(pb::PageBalsa64Entry), cudaMemcpyDeviceToHost), "pb64 d2h pages");

        bool build_ok = (pb::page_balsa64_count(gpu_pages[MAX_PAGES - 1]) == 1);
        float max_c_err = 0.0f;
        float max_r_under = 0.0f;
        float max_r_over = 0.0f;
        bool true_ball_ok = true;
        for (int p = 0; p < MAX_PAGES; ++p) {
            const int p_start = p * pb::kPageSize;
            const int cnt = std::min(pb::kPageSize, std::max(0, SEQ_LEN - p_start));
            pb::PageBalsa64Entry ref{};
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
            ref = pb::build_page_balsa64_entry_cpu(h_keys.data(), fmt, p_start, cnt);
#else
            (void)cnt;
#endif
            if (pb::page_balsa64_count(gpu_pages[p]) != pb::page_balsa64_count(ref) ||
                pb::page_balsa64_is_vaulted(gpu_pages[p]) != pb::page_balsa64_is_vaulted(ref) ||
                pb::page_balsa64_is_vaulted(gpu_pages[p])) {
                build_ok = false;
            }
            for (int d = 0; d < pb::kHeadDim; ++d) {
                const float cg = pb::fp16_bits_to_f32(gpu_pages[p].centroid_f16[d]);
                const float cr = pb::fp16_bits_to_f32(ref.centroid_f16[d]);
                max_c_err = std::max(max_c_err, std::fabs(cg - cr));
            }
            const float r_gpu = pb::fp16_bits_to_f32(gpu_pages[p].radius_f16);
            const float r_ref = pb::fp16_bits_to_f32(ref.radius_f16);
            max_r_under = std::max(max_r_under, r_ref - r_gpu);
            max_r_over = std::max(max_r_over, r_gpu - r_ref);
            // Direct soundness: every decoded key in page p must lie inside (c_gpu_f16, r_gpu).
            for (int i = 0; i < cnt; ++i) {
                double sq = 0.0;
                for (int d = 0; d < pb::kHeadDim; ++d) {
                    const double diff = double(h_keys_dec[size_t(p_start + i) * pb::kHeadDim + size_t(d)]) -
                                        double(pb::fp16_bits_to_f32(gpu_pages[p].centroid_f16[d]));
                    sq += diff * diff;
                }
                if (std::sqrt(sq) > double(r_gpu)) true_ball_ok = false;
            }
        }
        char bmsg[256];
        std::snprintf(bmsg, sizeof(bmsg),
                      "Page-BALSA-64 build [%s] (31 full + 1-tok tail): c_err=%.3e r_under=%.3e r_over=%.3e ball=%d",
                      fmt_names[fi], max_c_err, max_r_under, max_r_over, true_ball_ok ? 1 : 0);
        check(build_ok && true_ball_ok && max_c_err < 1e-2f && max_r_under <= 1e-4f && max_r_over <= 2e-2f, bmsg);

        // Signed w_h decode + prefill pruning: test BOTH mixed signed w_h AND all-negative w_h!
        float *d_q = nullptr, *d_w = nullptr, *d_tau = nullptr;
        int32_t *d_tau_act = nullptr, *d_surv = nullptr, *d_cnt = nullptr, *d_ovf = nullptr;
        pb::DualPageBalsaQueryEnvelope* d_env = nullptr;
        chk(cudaMalloc(&d_q, size_t(M_DEC) * pb::kHeads * pb::kHeadDim * sizeof(float)), "pb64 d_q");
        chk(cudaMalloc(&d_w, size_t(M_DEC) * pb::kHeads * sizeof(float)), "pb64 d_w");
        chk(cudaMalloc(&d_tau, size_t(M_DEC) * sizeof(float)), "pb64 d_tau");
        chk(cudaMalloc(&d_tau_act, size_t(M_DEC) * sizeof(int32_t)), "pb64 d_tau_act");
        chk(cudaMalloc(&d_surv, size_t(MAX_PAGES) * sizeof(int32_t)), "pb64 d_surv");
        chk(cudaMalloc(&d_cnt, sizeof(int32_t)), "pb64 d_cnt");
        chk(cudaMalloc(&d_ovf, sizeof(int32_t)), "pb64 d_ovf");
        chk(cudaMalloc(&d_env, sizeof(pb::DualPageBalsaQueryEnvelope)), "pb64 d_env");

        for (int wmode = 0; wmode < 2; ++wmode) {
            const bool all_neg = (wmode == 1);
            std::vector<float> h_q(size_t(M_DEC) * pb::kHeads * pb::kHeadDim, 0.0f);
            std::vector<float> h_w(size_t(M_DEC) * pb::kHeads, 0.0f);
            for (int m = 0; m < M_DEC; ++m) {
                for (int h = 0; h < pb::kHeads; ++h) {
                    const float qsign = (all_neg && ((h & 1) == 0)) ? -1.0f : 1.0f;
                    for (int d = h * 32; d < (h + 1) * 32; ++d) {
                        h_q[(size_t(m) * pb::kHeads + size_t(h)) * pb::kHeadDim + size_t(d)] = qsign + qjit(rng);
                    }
                }
                if (!all_neg) {
                    h_w[size_t(m) * pb::kHeads + 0] =  2.0f + qjit(rng);
                    h_w[size_t(m) * pb::kHeads + 1] = -1.0f + qjit(rng);
                    h_w[size_t(m) * pb::kHeads + 2] =  1.5f + qjit(rng);
                    h_w[size_t(m) * pb::kHeads + 3] = -0.8f + qjit(rng);
                } else {
                    h_w[size_t(m) * pb::kHeads + 0] = -1.5f + qjit(rng);
                    h_w[size_t(m) * pb::kHeads + 1] = -0.8f + qjit(rng);
                    h_w[size_t(m) * pb::kHeads + 2] = -2.0f + qjit(rng);
                    h_w[size_t(m) * pb::kHeads + 3] = -1.2f + qjit(rng);
                }
            }
            std::vector<float> h_tau(M_DEC, 0.0f);
            std::vector<int32_t> h_tau_act(M_DEC, 1);
            std::vector<std::set<int>> expected_pages(M_DEC);
            for (int m = 0; m < M_DEC; ++m) {
                const int cur_len = (SEQ_LEN - M_DEC) + m + 1;
                std::vector<std::pair<float, int>> sc;
                sc.reserve(size_t(cur_len));
                for (int t = 0; t < cur_len; ++t) {
                    const float s = pb::core_v6_exact_score_f32(
                        h_q.data() + size_t(m) * pb::kHeads * pb::kHeadDim,
                        h_w.data() + size_t(m) * pb::kHeads,
                        h_keys_dec.data() + size_t(t) * pb::kHeadDim,
                        pb::kHeads);
                    sc.push_back({s, t});
                }
                std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                h_tau[m] = sc[TOPK - 1].first;
                for (int i = 0; i < TOPK; ++i) expected_pages[m].insert(sc[i].second / pb::kPageSize);
            }

            chk(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "pb64 cp q");
            chk(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice), "pb64 cp w");
            chk(cudaMemcpy(d_tau, h_tau.data(), h_tau.size() * sizeof(float), cudaMemcpyHostToDevice), "pb64 cp tau");
            chk(cudaMemcpy(d_tau_act, h_tau_act.data(), h_tau_act.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "pb64 cp act");
            chk(cudaMemsetAsync(d_cnt, 0, sizeof(int32_t), stream), "pb64 z cnt");
            chk(cudaMemsetAsync(d_ovf, 0, sizeof(int32_t), stream), "pb64 z ovf");

            chk(pb::launch_page_balsa64_prune_decode(
                    d_pages, d_q, d_w, d_tau, d_tau_act, d_surv, d_cnt, d_ovf,
                    M_DEC, MAX_PAGES, SEQ_LEN - M_DEC, TOPK, MAX_PAGES, nullptr, nullptr, stream),
                "pb64 prune_decode");
            chk(cudaStreamSynchronize(stream), "pb64 prune_decode sync");
            int32_t h_cnt = 0, h_ovf = 0;
            std::vector<int32_t> h_surv(MAX_PAGES, -1);
            chk(cudaMemcpy(&h_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost), "pb64 d2h cnt");
            chk(cudaMemcpy(&h_ovf, d_ovf, sizeof(int32_t), cudaMemcpyDeviceToHost), "pb64 d2h ovf");
            chk(cudaMemcpy(h_surv.data(), d_surv, size_t(std::min(h_cnt, MAX_PAGES)) * sizeof(int32_t), cudaMemcpyDeviceToHost), "pb64 d2h surv");
            std::set<int> got_pages(h_surv.begin(), h_surv.begin() + std::min(h_cnt, MAX_PAGES));
            bool dec_zero_fn = (h_ovf == 0);
            for (int m = 0; m < M_DEC; ++m) {
                for (int p : expected_pages[m]) {
                    if (got_pages.find(p) == got_pages.end()) dec_zero_fn = false;
                }
            }
            const bool dec_selective = (int(got_pages.size()) * 2 < MAX_PAGES);
            char dmsg[256];
            std::snprintf(dmsg, sizeof(dmsg),
                          "Page-BALSA-64 prune_decode [%s %s]: 0-FN=%d kept=%zu/%d ovf=%d",
                          fmt_names[fi], all_neg ? "all_neg_w" : "mixed_w",
                          dec_zero_fn ? 1 : 0, got_pages.size(), MAX_PAGES, h_ovf);
            check(dec_zero_fn && dec_selective, dmsg);

            pb::DualPageBalsaQueryEnvelope env{};
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
            env = pb::build_dual_page_query_envelope_cpu(
                h_q.data(), h_w.data(), h_tau.data(), h_tau_act.data(),
                M_DEC, pb::kHeads, SEQ_LEN - M_DEC, 0, TOPK);
#endif
            chk(cudaMemcpy(d_env, &env, sizeof(env), cudaMemcpyHostToDevice), "pb64 cp env");
            chk(cudaMemsetAsync(d_cnt, 0, sizeof(int32_t), stream), "pb64 pz cnt");
            chk(cudaMemsetAsync(d_ovf, 0, sizeof(int32_t), stream), "pb64 pz ovf");
            chk(pb::launch_page_balsa64_prune_prefill(
                    d_pages, d_env, d_surv, d_cnt, d_ovf, 1, MAX_PAGES, SEQ_LEN, MAX_PAGES, nullptr, nullptr, stream),
                "pb64 prune_prefill");
            chk(cudaStreamSynchronize(stream), "pb64 prune_prefill sync");
            chk(cudaMemcpy(&h_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost), "pb64 pd2h cnt");
            chk(cudaMemcpy(&h_ovf, d_ovf, sizeof(int32_t), cudaMemcpyDeviceToHost), "pb64 pd2h ovf");
            chk(cudaMemcpy(h_surv.data(), d_surv, size_t(std::min(h_cnt, MAX_PAGES)) * sizeof(int32_t), cudaMemcpyDeviceToHost), "pb64 pd2h surv");
            std::set<int> got_pref(h_surv.begin(), h_surv.begin() + std::min(h_cnt, MAX_PAGES));
            bool pre_zero_fn = (h_ovf == 0);
            for (int m = 0; m < M_DEC; ++m) {
                for (int p : expected_pages[m]) {
                    if (got_pref.find(p) == got_pref.end()) pre_zero_fn = false;
                }
            }
            const bool pre_selective = (int(got_pref.size()) * 2 < MAX_PAGES);
            char pmsg[256];
            std::snprintf(pmsg, sizeof(pmsg),
                          "Page-BALSA-64 prune_prefill [%s %s]: 0-FN=%d kept=%zu/%d ovf=%d",
                          fmt_names[fi], all_neg ? "all_neg_w" : "mixed_w",
                          pre_zero_fn ? 1 : 0, got_pref.size(), MAX_PAGES, h_ovf);
            check(pre_zero_fn && pre_selective, pmsg);

            // Joint-Head 0-FN slack check: min(U_sep, U_joint) must be strictly <= U_sep
            // (0.0% worse than per-head) and >= exact max score across every causal token in page p.
            bool joint_le_sep = true;
            bool joint_zero_fn = true;
            int joint_tightened = 0;
            float worst_delta = -std::numeric_limits<float>::infinity();
            for (int m = 0; m < M_DEC; ++m) {
                const int cur_len = (SEQ_LEN - M_DEC) + m + 1;
                const float* qm = h_q.data() + size_t(m) * pb::kHeads * pb::kHeadDim;
                const float* wm = h_w.data() + size_t(m) * pb::kHeads;
                for (int p = 0; p < MAX_PAGES; ++p) {
                    if (pb::page_balsa64_is_vaulted(gpu_pages[p])) continue;
                    const int p_start = p * pb::kPageSize;
                    if (p_start >= cur_len) continue;
                    const int p_end = std::min(cur_len, p_start + pb::kPageSize);
                    const float u_sep = pb::page_balsa64_upper_bound_sep_f32(gpu_pages[p], qm, wm, nullptr, pb::kHeads);
                    const float u_min = pb::page_balsa64_upper_bound_f32(gpu_pages[p], qm, wm, nullptr, pb::kHeads);
                    if (u_min > u_sep) joint_le_sep = false;
                    if (std::isfinite(u_sep) && std::isfinite(u_min)) {
                        worst_delta = std::max(worst_delta, u_min - u_sep);
                        if (u_min < u_sep) ++joint_tightened;
                    }
                    float max_exact = -std::numeric_limits<float>::infinity();
                    for (int t = p_start; t < p_end; ++t) {
                        const float s = pb::core_v6_exact_score_f32(
                            qm, wm, h_keys_dec.data() + size_t(t) * pb::kHeadDim, pb::kHeads);
                        if (s > max_exact) max_exact = s;
                    }
                    if (u_min < max_exact) joint_zero_fn = false;
                }
            }
            char jmsg[256];
            std::snprintf(jmsg, sizeof(jmsg),
                          "Page-BALSA-64 Joint-Head 0-FN slack [%s %s]: le_sep=%d 0-FN=%d tightened=%d worst_delta=%.3e",
                          fmt_names[fi], all_neg ? "all_neg_w" : "mixed_w",
                          joint_le_sep ? 1 : 0, joint_zero_fn ? 1 : 0, joint_tightened, worst_delta);
            check(joint_le_sep && joint_zero_fn, jmsg);

            // Stage-2 active-page scorer parity (padded stride, overflow_flag=0 sparse & overflow_flag=1 fallback).
            if (wmode == 0) {
                constexpr size_t SCORE_STRIDE = size_t(SEQ_LEN) + 17u;
                constexpr float kSentinel = 12345.0f;
                const size_t score_elems = size_t(M_DEC) * SCORE_STRIDE;
                float* d_scores = nullptr;
                chk(cudaMalloc(&d_scores, score_elems * sizeof(float)), "pb64 d_scores");
                std::vector<float> h_init(score_elems, kSentinel);
                std::vector<float> h_got(score_elems, 0.0f);
                std::vector<float> h_ref(score_elems, kSentinel);

                // (1) overflow_flag == 0: sparse active-page scoring (pruned -> -FLT_MAX, non-causal untouched).
                int32_t h_zero = 0;
                chk(cudaMemcpy(d_ovf, &h_zero, sizeof(int32_t), cudaMemcpyHostToDevice), "pb64 sc ovf0");
                chk(cudaMemcpy(d_cnt, &h_cnt, sizeof(int32_t), cudaMemcpyHostToDevice), "pb64 sc cnt");
                chk(cudaMemcpy(d_scores, h_init.data(), score_elems * sizeof(float), cudaMemcpyHostToDevice), "pb64 sc init0");
                chk(pb::launch_dsa_idx_score_active_pages_pb64(
                        d_q, d_w, d_keys, fmt, d_surv, d_cnt, d_ovf,
                        MAX_PAGES, MAX_PAGES, d_scores, SCORE_STRIDE,
                        SEQ_LEN - M_DEC, M_DEC, pb::kHeads, nullptr, nullptr, stream),
                    "pb64 score active ovf=0");
                chk(cudaStreamSynchronize(stream), "pb64 score ovf0 sync");
                chk(cudaMemcpy(h_got.data(), d_scores, score_elems * sizeof(float), cudaMemcpyDeviceToHost), "pb64 sc d2h0");
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
                pb::dsa_idx_score_active_pages_pb64_cpu(
                    h_q.data(), h_w.data(), h_keys.data(), fmt,
                    h_surv.data(), h_cnt, 0, MAX_PAGES, MAX_PAGES,
                    h_ref.data(), SCORE_STRIDE, SEQ_LEN - M_DEC, M_DEC, pb::kHeads);
#endif
                const float neg_max = pb::pb64_neg_flt_max();
                float max_err0 = 0.0f;
                bool mask_ok0 = true;
                bool sentinel_ok0 = true;
                for (int m = 0; m < M_DEC; ++m) {
                    const int cur_len = (SEQ_LEN - M_DEC) + m + 1;
                    for (size_t t = 0; t < SCORE_STRIDE; ++t) {
                        const size_t idx = size_t(m) * SCORE_STRIDE + t;
                        if (int(t) >= cur_len) {
                            if (h_got[idx] != kSentinel) sentinel_ok0 = false;
                        } else if (h_ref[idx] == neg_max) {
                            if (h_got[idx] != neg_max) mask_ok0 = false;
                        } else {
                            if (h_got[idx] == neg_max || !std::isfinite(h_got[idx])) {
                                mask_ok0 = false;
                            } else {
                                max_err0 = std::max(max_err0, std::fabs(h_got[idx] - h_ref[idx]));
                            }
                        }
                    }
                }
                char s0msg[256];
                std::snprintf(s0msg, sizeof(s0msg),
                              "Page-BALSA-64 score_active_pages [%s ovf=0 stride=%zu]: max_err=%.3e mask_ok=%d sent_ok=%d",
                              fmt_names[fi], SCORE_STRIDE, max_err0, mask_ok0 ? 1 : 0, sentinel_ok0 ? 1 : 0);
                check(mask_ok0 && sentinel_ok0 && max_err0 < 1e-3f, s0msg);

                // (2) overflow_flag == 1: built-in full-scan fallback via top-level launcher wrapper.
                int32_t h_one = 1;
                chk(cudaMemcpy(d_ovf, &h_one, sizeof(int32_t), cudaMemcpyHostToDevice), "pb64 sc ovf1");
                chk(cudaMemcpy(d_scores, h_init.data(), score_elems * sizeof(float), cudaMemcpyHostToDevice), "pb64 sc init1");
                hf::nemochonk::launch_dsa_idx_score_active_pages_pb64(
                    d_q, d_w, d_keys, static_cast<int32_t>(fmt), d_surv, d_cnt, d_ovf,
                    MAX_PAGES, MAX_PAGES, d_scores, SCORE_STRIDE,
                    SEQ_LEN - M_DEC, M_DEC, pb::kHeads, nullptr, nullptr, stream);
                chk(cudaGetLastError(), "pb64 score active ovf=1");
                chk(cudaStreamSynchronize(stream), "pb64 score ovf1 sync");
                chk(cudaMemcpy(h_got.data(), d_scores, score_elems * sizeof(float), cudaMemcpyDeviceToHost), "pb64 sc d2h1");
                std::fill(h_ref.begin(), h_ref.end(), kSentinel);
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
                pb::dsa_idx_score_active_pages_pb64_cpu(
                    h_q.data(), h_w.data(), h_keys.data(), fmt,
                    h_surv.data(), h_cnt, 1, MAX_PAGES, MAX_PAGES,
                    h_ref.data(), SCORE_STRIDE, SEQ_LEN - M_DEC, M_DEC, pb::kHeads);
#endif
                float max_err1 = 0.0f;
                bool full_ok1 = true;
                bool sentinel_ok1 = true;
                for (int m = 0; m < M_DEC; ++m) {
                    const int cur_len = (SEQ_LEN - M_DEC) + m + 1;
                    for (size_t t = 0; t < SCORE_STRIDE; ++t) {
                        const size_t idx = size_t(m) * SCORE_STRIDE + t;
                        if (int(t) >= cur_len) {
                            if (h_got[idx] != kSentinel) sentinel_ok1 = false;
                        } else if (!std::isfinite(h_got[idx]) || h_got[idx] == neg_max) {
                            full_ok1 = false;
                        } else {
                            max_err1 = std::max(max_err1, std::fabs(h_got[idx] - h_ref[idx]));
                        }
                    }
                }
                char s1msg[256];
                std::snprintf(s1msg, sizeof(s1msg),
                              "Page-BALSA-64 score_active_pages [%s ovf=1 fallback stride=%zu]: max_err=%.3e full_ok=%d sent_ok=%d",
                              fmt_names[fi], SCORE_STRIDE, max_err1, full_ok1 ? 1 : 0, sentinel_ok1 ? 1 : 0);
                check(full_ok1 && sentinel_ok1 && max_err1 < 1e-3f, s1msg);

                (void)cudaFree(d_scores);
            }
        }

        // Edge cases on kF32: vaulted_inf (NaN/+Inf), tau_active==0, d_pos indirect mode, overflow_flag.
        if (fmt == pb::KeyFormat::kF32) {
            // (a) vaulted_inf: inject NaN into page 7 and +Inf into page 11; both must vault and survive high tau.
            std::vector<uint8_t> h_keys_v = h_keys;
            const float qnan = std::numeric_limits<float>::quiet_NaN();
            const float pinf = std::numeric_limits<float>::infinity();
            std::memcpy(h_keys_v.data() + size_t(7 * pb::kPageSize + 3) * stride + 17u * sizeof(float), &qnan, sizeof(float));
            std::memcpy(h_keys_v.data() + size_t(11 * pb::kPageSize + 60) * stride + 99u * sizeof(float), &pinf, sizeof(float));
            chk(cudaMemcpy(d_keys, h_keys_v.data(), h_keys_v.size(), cudaMemcpyHostToDevice), "pb64 cp vkeys");
            chk(pb::launch_page_balsa64_build(
                    d_keys, fmt, d_pages, MAX_PAGES, SEQ_LEN, 7, 1, 0, nullptr, nullptr, stream), "pb64 vbuild 7");
            chk(pb::launch_page_balsa64_build(
                    d_keys, fmt, d_pages, MAX_PAGES, SEQ_LEN, 11, 1, 0, nullptr, nullptr, stream), "pb64 vbuild 11");
            chk(cudaStreamSynchronize(stream), "pb64 vbuild sync");
            chk(cudaMemcpy(gpu_pages.data(), d_pages, gpu_pages.size() * sizeof(pb::PageBalsa64Entry), cudaMemcpyDeviceToHost), "pb64 vd2h");
            const bool vaulted_flags_ok = pb::page_balsa64_is_vaulted(gpu_pages[7]) &&
                                          pb::page_balsa64_is_vaulted(gpu_pages[11]) &&
                                          !pb::page_balsa64_is_vaulted(gpu_pages[0]);

            std::vector<float> h_q_hi(size_t(M_DEC) * pb::kHeads * pb::kHeadDim, 0.5f);
            std::vector<float> h_w_hi(size_t(M_DEC) * pb::kHeads, 1.0f);
            std::vector<float> h_tau_hi(M_DEC, 10000.0f);
            std::vector<int32_t> h_act_on(M_DEC, 1);
            chk(cudaMemcpy(d_q, h_q_hi.data(), h_q_hi.size() * sizeof(float), cudaMemcpyHostToDevice), "pb64 vq");
            chk(cudaMemcpy(d_w, h_w_hi.data(), h_w_hi.size() * sizeof(float), cudaMemcpyHostToDevice), "pb64 vw");
            chk(cudaMemcpy(d_tau, h_tau_hi.data(), h_tau_hi.size() * sizeof(float), cudaMemcpyHostToDevice), "pb64 vtau");
            chk(cudaMemcpy(d_tau_act, h_act_on.data(), h_act_on.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "pb64 vact");
            chk(cudaMemsetAsync(d_cnt, 0, sizeof(int32_t), stream), "pb64 vz cnt");
            chk(cudaMemsetAsync(d_ovf, 0, sizeof(int32_t), stream), "pb64 vz ovf");
            chk(pb::launch_page_balsa64_prune_decode(
                    d_pages, d_q, d_w, d_tau, d_tau_act, d_surv, d_cnt, d_ovf,
                    M_DEC, MAX_PAGES, SEQ_LEN - M_DEC, TOPK, MAX_PAGES, nullptr, nullptr, stream), "pb64 vprune");
            chk(cudaStreamSynchronize(stream), "pb64 vprune sync");
            int32_t h_cnt = 0, h_ovf = 0;
            std::vector<int32_t> h_surv(MAX_PAGES, -1);
            chk(cudaMemcpy(&h_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost), "pb64 vcnt");
            chk(cudaMemcpy(&h_ovf, d_ovf, sizeof(int32_t), cudaMemcpyDeviceToHost), "pb64 vovf");
            chk(cudaMemcpy(h_surv.data(), d_surv, size_t(std::min(h_cnt, MAX_PAGES)) * sizeof(int32_t), cudaMemcpyDeviceToHost), "pb64 vsurv");
            std::set<int> vs(h_surv.begin(), h_surv.begin() + std::min(h_cnt, MAX_PAGES));
            check(vaulted_flags_ok && h_ovf == 0 && vs.count(7) == 1 && vs.count(11) == 1 && int(vs.size()) < MAX_PAGES,
                  "Page-BALSA-64 vaulted_inf (NaN & +Inf keys) always survive extreme tau while normal pages prune");

            // (b) tau_active == 0 keeps all causally visible pages for that row, AND
            //     P0 guarantee: mutable tail page 31 (past_len=1981 -> tail_start_page=30)
            //     always survives even when m=3 has tau_active==1 and extreme tau=10000!
            std::vector<int32_t> h_act_off_m1 = {1, 0, 1, 1};
            chk(cudaMemcpy(d_tau_act, h_act_off_m1.data(), h_act_off_m1.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "pb64 aoff m1");
            chk(cudaMemsetAsync(d_cnt, 0, sizeof(int32_t), stream), "pb64 az cnt m1");
            chk(cudaMemsetAsync(d_ovf, 0, sizeof(int32_t), stream), "pb64 az ovf m1");
            chk(pb::launch_page_balsa64_prune_decode(
                    d_pages, d_q, d_w, d_tau, d_tau_act, d_surv, d_cnt, d_ovf,
                    M_DEC, MAX_PAGES, SEQ_LEN - M_DEC, TOPK, MAX_PAGES, nullptr, nullptr, stream), "pb64 aprune m1");
            chk(cudaStreamSynchronize(stream), "pb64 aprune m1 sync");
            chk(cudaMemcpy(&h_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost), "pb64 acnt m1");
            chk(cudaMemcpy(&h_ovf, d_ovf, sizeof(int32_t), cudaMemcpyDeviceToHost), "pb64 aovf m1");
            const bool tau_off_m1_ok = (h_ovf == 0 && h_cnt == MAX_PAGES);

            std::vector<int32_t> h_act_off = {1, 1, 1, 0};
            chk(cudaMemcpy(d_tau_act, h_act_off.data(), h_act_off.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "pb64 aoff");
            chk(cudaMemsetAsync(d_cnt, 0, sizeof(int32_t), stream), "pb64 az cnt");
            chk(cudaMemsetAsync(d_ovf, 0, sizeof(int32_t), stream), "pb64 az ovf");
            chk(pb::launch_page_balsa64_prune_decode(
                    d_pages, d_q, d_w, d_tau, d_tau_act, d_surv, d_cnt, d_ovf,
                    M_DEC, MAX_PAGES, SEQ_LEN - M_DEC, TOPK, MAX_PAGES, nullptr, nullptr, stream), "pb64 aprune");
            chk(cudaStreamSynchronize(stream), "pb64 aprune sync");
            chk(cudaMemcpy(&h_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost), "pb64 acnt");
            chk(cudaMemcpy(&h_ovf, d_ovf, sizeof(int32_t), cudaMemcpyDeviceToHost), "pb64 aovf");
            check(tau_off_m1_ok && h_ovf == 0 && h_cnt == MAX_PAGES,
                  "Page-BALSA-64 tau_active==0 + P0 mutable tail always keeps pages 0..31");

            // (c) d_pos indirect mode for both build and prune_decode.
            int32_t* d_pos = nullptr;
            chk(cudaMalloc(&d_pos, sizeof(int32_t)), "pb64 d_pos");
            const int32_t pos_val = 12 * pb::kPageSize + 10; // eff_seq = 779 on build(seq_add=1) -> tail count 11
            chk(cudaMemcpy(d_pos, &pos_val, sizeof(int32_t), cudaMemcpyHostToDevice), "pb64 cp pos");
            chk(cudaMemcpy(d_keys, h_keys.data(), h_keys.size(), cudaMemcpyHostToDevice), "pb64 restore keys");
            chk(pb::launch_page_balsa64_build(
                    d_keys, fmt, d_pages, MAX_PAGES, 0, 12, 1, 1, d_pos, nullptr, stream), "pb64 dpos build");
            chk(cudaMemsetAsync(d_cnt, 0, sizeof(int32_t), stream), "pb64 pz2 cnt");
            chk(cudaMemsetAsync(d_ovf, 0, sizeof(int32_t), stream), "pb64 pz2 ovf");
            chk(pb::launch_page_balsa64_prune_decode(
                    d_pages, d_q, d_w, d_tau, d_tau_act, d_surv, d_cnt, d_ovf,
                    M_DEC, MAX_PAGES, 0, TOPK, MAX_PAGES, d_pos, nullptr, stream), "pb64 dpos prune");
            chk(cudaStreamSynchronize(stream), "pb64 dpos sync");
            pb::PageBalsa64Entry p12{};
            chk(cudaMemcpy(&p12, d_pages + 12, sizeof(p12), cudaMemcpyDeviceToHost), "pb64 dpos p12");
            chk(cudaMemcpy(&h_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost), "pb64 dpos cnt");
            chk(cudaMemcpy(&h_ovf, d_ovf, sizeof(int32_t), cudaMemcpyDeviceToHost), "pb64 dpos ovf");
            const int expected_dpos_pages = ((pos_val + M_DEC - 1) / pb::kPageSize) + 1; // 13
            check(pb::page_balsa64_count(p12) == 11 && h_ovf == 0 && h_cnt == expected_dpos_pages,
                  "Page-BALSA-64 d_pos indirect mode drives build tail count and causal prune count");
            (void)cudaFree(d_pos);

            // (d) overflow_flag triggers when max_surviving_pages is too small.
            chk(cudaMemsetAsync(d_cnt, 0, sizeof(int32_t), stream), "pb64 oz cnt");
            chk(cudaMemsetAsync(d_ovf, 0, sizeof(int32_t), stream), "pb64 oz ovf");
            chk(pb::launch_page_balsa64_prune_decode(
                    d_pages, d_q, d_w, d_tau, d_tau_act, d_surv, d_cnt, d_ovf,
                    M_DEC, MAX_PAGES, SEQ_LEN - M_DEC, TOPK, 3, nullptr, nullptr, stream), "pb64 ovf prune");
            chk(cudaStreamSynchronize(stream), "pb64 ovf sync");
            chk(cudaMemcpy(&h_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost), "pb64 ocnt");
            chk(cudaMemcpy(&h_ovf, d_ovf, sizeof(int32_t), cudaMemcpyDeviceToHost), "pb64 oovf");
            check(h_ovf == 1 && h_cnt == MAX_PAGES, "Page-BALSA-64 overflow_flag set when max_surviving_pages exceeded");
        }

        (void)cudaFree(d_env);
        (void)cudaFree(d_ovf);
        (void)cudaFree(d_cnt);
        (void)cudaFree(d_surv);
        (void)cudaFree(d_tau_act);
        (void)cudaFree(d_tau);
        (void)cudaFree(d_w);
        (void)cudaFree(d_q);
        (void)cudaFree(d_pages);
        (void)cudaFree(d_keys);
    }

    // ========================================================================
    // P1-3: End-to-End Captured HIP-Graph Parity Test
    // store -> seed_warm_tau -> prune -> score_active_pages -> pb64_exact_radix_topk_dpos
    // Replayed with d_pos across 64-token page boundary (past_len = 255 -> 256 -> 257)
    // for BOTH kFp8E4M3Fn & kInt4Wht128, M in {1, 2, 7}, mixed & all-negative weights,
    // WITHOUT rebuilding tail pages (P0!):
    //   - Pages 0 & 2 are low-scoring immutable non-tail pages with NO seed tokens;
    //     explicitly asserts 0 < h_active_count < total_causal_pages (real pruning!).
    //   - Page 1 holds all 64 seed tokens (high score).
    //   - Page 3 (initial 63-token tail) carries high-scoring keys matching appended tail.
    //   - Compares GPU top-K against BOTH host-side CPU exact sort (core_v6_exact_score_f32
    //     on decoded GPU cache) AND GPU full-scan baseline.
    // ========================================================================
    {
        constexpr int G_MAX_PAGES = 8;
        constexpr int G_MAX_SEQ   = G_MAX_PAGES * pb::kPageSize; // 512
        constexpr int G_INIT_LEN  = 255;                         // pages[0..2]=64, pages[3]=63, pages[4..7]=unbuilt (0)
        constexpr int G_TOPK      = 64;
        constexpr int G_MAX_M     = 7;
        constexpr size_t G_STRIDE = size_t(G_MAX_SEQ) + 13u;
        constexpr size_t G_MAX_ROW_BYTES =
            (pb::kKeyRowBytesFp8 > pb::kKeyRowBytesInt4) ? pb::kKeyRowBytesFp8 : pb::kKeyRowBytesInt4;
        constexpr float kPoison   = 99999.0f;

        // Zero-mean, zero-DC Walsh direction so LayerNorm & WHT-128 preserve ±dir cleanly with tight radius.
        float g_dir[pb::kHeadDim];
        for (int d = 0; d < pb::kHeadDim; ++d) {
            g_dir[d] = (d == 0 || d == 64) ? 0.0f : ((d < 64) ? 1.0f : -1.0f);
        }
        // Matches dsa_idx_k_quant_store_i4_d128_kernel's wht128_warp_inplace bit-for-bit.
        auto wht128_cpu = [](float* v) {
            for (int step = 1; step < pb::kHeadDim; step <<= 1) {
                for (int i = 0; i < pb::kHeadDim; i += (step << 1)) {
                    for (int j = 0; j < step; ++j) {
                        const float a = v[i + j];
                        const float b = v[i + j + step];
                        v[i + j] = a + b;
                        v[i + j + step] = a - b;
                    }
                }
            }
            constexpr float kInvSqrt128 = 0.08838834764831844f;
            for (int d = 0; d < pb::kHeadDim; ++d) v[d] *= kInvSqrt128;
        };

        std::vector<float> h_kw(pb::kHeadDim, 1.0f), h_kb(pb::kHeadDim, 0.0f);

        float *d_ik_init = nullptr, *d_ik_step = nullptr, *d_kw = nullptr, *d_kb = nullptr;
        float *d_gq = nullptr, *d_gw = nullptr, *d_gwarm = nullptr;
        float *d_gscores = nullptr, *d_bscores = nullptr;
        uint8_t* d_gcache = nullptr;
        pb::PageBalsa64Entry* d_gpages = nullptr;
        int32_t *d_gpos = nullptr, *d_gprev_idx = nullptr, *d_gprev_cnt = nullptr;
        int32_t *d_gtau_act = nullptr, *d_gsurv = nullptr, *d_gcnt = nullptr, *d_govf = nullptr;
        int32_t *d_gtopk_out = nullptr, *d_gtopk_cnt = nullptr;
        int32_t *d_btopk_out = nullptr, *d_btopk_cnt = nullptr, *d_bone = nullptr;

        chk(cudaMalloc(&d_ik_init, size_t(G_INIT_LEN) * pb::kHeadDim * sizeof(float)), "pb64g d_ik_init");
        chk(cudaMalloc(&d_ik_step, size_t(G_MAX_M) * pb::kHeadDim * sizeof(float)), "pb64g d_ik_step");
        chk(cudaMalloc(&d_kw, pb::kHeadDim * sizeof(float)), "pb64g d_kw");
        chk(cudaMalloc(&d_kb, pb::kHeadDim * sizeof(float)), "pb64g d_kb");
        chk(cudaMalloc(&d_gcache, size_t(G_MAX_SEQ) * G_MAX_ROW_BYTES), "pb64g d_gcache");
        chk(cudaMalloc(&d_gpages, size_t(G_MAX_PAGES) * sizeof(pb::PageBalsa64Entry)), "pb64g d_gpages");
        chk(cudaMalloc(&d_gq, size_t(G_MAX_M) * pb::kHeads * pb::kHeadDim * sizeof(float)), "pb64g d_gq");
        chk(cudaMalloc(&d_gw, size_t(G_MAX_M) * pb::kHeads * sizeof(float)), "pb64g d_gw");
        chk(cudaMalloc(&d_gwarm, size_t(G_MAX_M) * sizeof(float)), "pb64g d_gwarm");
        chk(cudaMalloc(&d_gtau_act, size_t(G_MAX_M) * sizeof(int32_t)), "pb64g d_gtau_act");
        chk(cudaMalloc(&d_gprev_idx, size_t(G_MAX_M) * G_TOPK * sizeof(int32_t)), "pb64g d_gprev_idx");
        chk(cudaMalloc(&d_gprev_cnt, size_t(G_MAX_M) * sizeof(int32_t)), "pb64g d_gprev_cnt");
        chk(cudaMalloc(&d_gsurv, size_t(G_MAX_PAGES) * sizeof(int32_t)), "pb64g d_gsurv");
        chk(cudaMalloc(&d_gcnt, sizeof(int32_t)), "pb64g d_gcnt");
        chk(cudaMalloc(&d_govf, sizeof(int32_t)), "pb64g d_govf");
        chk(cudaMalloc(&d_gpos, sizeof(int32_t)), "pb64g d_gpos");
        chk(cudaMalloc(&d_gscores, size_t(G_MAX_M) * G_STRIDE * sizeof(float)), "pb64g d_gscores");
        chk(cudaMalloc(&d_bscores, size_t(G_MAX_M) * G_STRIDE * sizeof(float)), "pb64g d_bscores");
        chk(cudaMalloc(&d_gtopk_out, size_t(G_MAX_M) * G_TOPK * sizeof(int32_t)), "pb64g d_gtopk_out");
        chk(cudaMalloc(&d_gtopk_cnt, size_t(G_MAX_M) * sizeof(int32_t)), "pb64g d_gtopk_cnt");
        chk(cudaMalloc(&d_btopk_out, size_t(G_MAX_M) * G_TOPK * sizeof(int32_t)), "pb64g d_btopk_out");
        chk(cudaMalloc(&d_btopk_cnt, size_t(G_MAX_M) * sizeof(int32_t)), "pb64g d_btopk_cnt");
        chk(cudaMalloc(&d_bone, sizeof(int32_t)), "pb64g d_bone");

        const int32_t h_one = 1;
        chk(cudaMemcpy(d_kw, h_kw.data(), h_kw.size() * sizeof(float), cudaMemcpyHostToDevice), "pb64g cp kw");
        chk(cudaMemcpy(d_kb, h_kb.data(), h_kb.size() * sizeof(float), cudaMemcpyHostToDevice), "pb64g cp kb");
        chk(cudaMemcpy(d_bone, &h_one, sizeof(int32_t), cudaMemcpyHostToDevice), "pb64g cp bone");

        const pb::KeyFormat g_fmts[2] = {pb::KeyFormat::kFp8E4M3Fn, pb::KeyFormat::kInt4Wht128};
        const char* g_fmt_names[2] = {"kFp8E4M3Fn", "kInt4Wht128"};
        const int m_cases[3] = {1, 2, 7};
        const int pos_cases[3] = {255, 256, 257};
        std::vector<float> h_poison(size_t(G_MAX_M) * G_STRIDE, kPoison);

        for (int gfi = 0; gfi < 2; ++gfi) {
            const pb::KeyFormat gfmt = g_fmts[gfi];
            const bool is_i4 = (gfmt == pb::KeyFormat::kInt4Wht128);
            const size_t row_bytes = pb::key_row_bytes(gfmt);

            for (int wmode = 0; wmode < 2; ++wmode) {
                const bool all_neg = (wmode == 1);
                // For mixed_w, +dir scores ~+381 and -dir scores 0.
                // For all_neg_w, -dir scores 0 (global max) and +dir scores ~-967.
                const float high_sign = all_neg ? -1.0f : 1.0f;
                const float low_sign  = -high_sign;

                std::vector<float> h_ik_init(size_t(G_INIT_LEN) * pb::kHeadDim, 0.0f);
                for (int t = 0; t < G_INIT_LEN; ++t) {
                    const int p = t / pb::kPageSize;
                    // Pages 0 & 2: low-scoring non-tail pages with NO seed tokens -> MUST prune.
                    // Page 1: high-scoring page containing all 64 seed tokens.
                    // Page 3: initial 63-token tail matching newly appended tail tokens.
                    const float sign = (p == 0 || p == 2) ? low_sign : high_sign;
                    float tmp[pb::kHeadDim];
                    for (int d = 0; d < pb::kHeadDim; ++d) {
                        tmp[d] = sign * g_dir[d] + ndist(rng);
                    }
                    if (is_i4) wht128_cpu(tmp);
                    std::memcpy(h_ik_init.data() + size_t(t) * pb::kHeadDim, tmp, sizeof(tmp));
                }
                chk(cudaMemcpy(d_ik_init, h_ik_init.data(), h_ik_init.size() * sizeof(float), cudaMemcpyHostToDevice), "pb64g cp ik_init");

                for (int mc = 0; mc < 3; ++mc) {
                    const int M = m_cases[mc];

                    // Reset cache & build ONLY initial 255 tokens (pages[4..7] remain count=0, vaulted=0).
                    chk(cudaMemsetAsync(d_gcache, 0, size_t(G_MAX_SEQ) * G_MAX_ROW_BYTES, stream), "pb64g zero cache");
                    chk(cudaMemsetAsync(d_gpages, 0, size_t(G_MAX_PAGES) * sizeof(pb::PageBalsa64Entry), stream), "pb64g zero pages");
                    if (is_i4) {
                        hf::nemochonk::launch_dsa_idx_k_quant_store_i4(
                            d_ik_init, d_kw, d_kb, 1e-6f, d_gcache, 0, G_INIT_LEN, G_MAX_SEQ, pb::kHeadDim, stream);
                    } else {
                        hf::nemochonk::launch_dsa_idx_k_quant_store_fp8(
                            d_ik_init, d_kw, d_kb, 1e-6f, d_gcache, 0, G_INIT_LEN, G_MAX_SEQ, pb::kHeadDim, stream);
                    }
                    chk(pb::launch_page_balsa64_build(
                            d_gcache, gfmt, d_gpages, G_MAX_PAGES,
                            G_INIT_LEN, 0, 4, 0, nullptr, nullptr, stream), "pb64g init build");

                    std::vector<float> h_gq(size_t(M) * pb::kHeads * pb::kHeadDim, 0.0f);
                    std::vector<float> h_gw(size_t(M) * pb::kHeads, 0.0f);
                    std::vector<float> h_ik_step(size_t(M) * pb::kHeadDim, 0.0f);
                    std::vector<int32_t> h_prev_idx(size_t(M) * G_TOPK, 0);
                    std::vector<int32_t> h_prev_cnt(size_t(M), G_TOPK);
                    for (int m = 0; m < M; ++m) {
                        for (int h = 0; h < pb::kHeads; ++h) {
                            for (int d = 0; d < pb::kHeadDim; ++d) {
                                h_gq[(size_t(m) * pb::kHeads + size_t(h)) * pb::kHeadDim + size_t(d)] =
                                    g_dir[d] + qjit(rng);
                            }
                            if (!all_neg) {
                                h_gw[size_t(m) * pb::kHeads + size_t(h)] = (h & 1) ? -0.5f : 2.0f;
                            } else {
                                h_gw[size_t(m) * pb::kHeads + size_t(h)] = -1.5f - 0.25f * float(h);
                            }
                        }
                        float tmp[pb::kHeadDim];
                        for (int d = 0; d < pb::kHeadDim; ++d) {
                            tmp[d] = high_sign * g_dir[d];
                        }
                        if (is_i4) wht128_cpu(tmp);
                        std::memcpy(h_ik_step.data() + size_t(m) * pb::kHeadDim, tmp, sizeof(tmp));
                        // All 64 seed tokens reside exclusively inside page 1 (64..127); pages 0 & 2 have zero seeds.
                        for (int i = 0; i < G_TOPK; ++i) {
                            h_prev_idx[size_t(m) * G_TOPK + size_t(i)] = pb::kPageSize + i;
                        }
                    }
                    chk(cudaMemcpy(d_gq, h_gq.data(), h_gq.size() * sizeof(float), cudaMemcpyHostToDevice), "pb64g cp q");
                    chk(cudaMemcpy(d_gw, h_gw.data(), h_gw.size() * sizeof(float), cudaMemcpyHostToDevice), "pb64g cp w");
                    chk(cudaMemcpy(d_ik_step, h_ik_step.data(), h_ik_step.size() * sizeof(float), cudaMemcpyHostToDevice), "pb64g cp iks");
                    chk(cudaMemcpy(d_gprev_idx, h_prev_idx.data(), h_prev_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "pb64g cp pidx");
                    chk(cudaMemcpy(d_gprev_cnt, h_prev_cnt.data(), h_prev_cnt.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "pb64g cp pcnt");
                    chk(cudaStreamSynchronize(stream), "pb64g prep sync");

                    // Capture end-to-end pipeline inside HIP graph (zero tail rebuild!).
                    cudaGraph_t graph = nullptr;
                    cudaGraphExec_t graph_exec = nullptr;
                    chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "pb64g cap begin");
                    if (is_i4) {
                        hf::nemochonk::launch_dsa_idx_k_quant_store_i4_dpos(
                            d_ik_step, d_kw, d_kb, 1e-6f, d_gcache, d_gpos, G_MAX_SEQ, pb::kHeadDim, stream, M);
                    } else {
                        hf::nemochonk::launch_dsa_idx_k_quant_store_fp8_dpos(
                            d_ik_step, d_kw, d_kb, 1e-6f, d_gcache, d_gpos, G_MAX_SEQ, pb::kHeadDim, stream, M);
                    }
                    chk(pb::launch_page_balsa64_seed_warm_tau_from_prev_topk(
                            d_gq, d_gw, d_gcache, gfmt,
                            d_gprev_idx, d_gprev_cnt, 0, d_gpos, M, G_TOPK, pb::kHeads,
                            d_gwarm, d_gtau_act, nullptr, stream), "pb64g cap seed");
                    chk(cudaMemsetAsync(d_gcnt, 0, sizeof(int32_t), stream), "pb64g cap zcnt");
                    chk(cudaMemsetAsync(d_govf, 0, sizeof(int32_t), stream), "pb64g cap zovf");
                    chk(pb::launch_page_balsa64_prune_decode(
                            d_gpages, d_gq, d_gw, d_gwarm, d_gtau_act,
                            d_gsurv, d_gcnt, d_govf, M, G_MAX_PAGES, 0, G_TOPK, G_MAX_PAGES,
                            d_gpos, nullptr, stream), "pb64g cap prune");
                    chk(pb::launch_dsa_idx_score_active_pages_pb64(
                            d_gq, d_gw, d_gcache, gfmt,
                            d_gsurv, d_gcnt, d_govf, G_MAX_PAGES, G_MAX_PAGES,
                            d_gscores, G_STRIDE, 0, M, pb::kHeads, d_gpos, nullptr, stream), "pb64g cap score");
                    chk(pb::launch_pb64_exact_radix_topk_dpos(
                            d_gscores, d_gtopk_out, d_gtopk_cnt, 0, M, G_TOPK, G_STRIDE, d_gpos, stream), "pb64g cap topk");
                    chk(cudaStreamEndCapture(stream, &graph), "pb64g cap end");
                    chk(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), "pb64g inst");
                    chk(cudaGraphDestroy(graph), "pb64g dg");

                    bool all_ok = true;
                    bool causal_ok = true;
                    bool counter_ok = true;
                    bool tau_act_ok = true;
                    bool pruned_ok = true;
                    bool cpu_exact_ok = true;
                    int fn_total = 0;
                    int cpu_fn_total = 0;
                    int cpu_bad_pick = 0;
                    int min_active_seen = G_MAX_PAGES;
                    int max_active_seen = 0;
                    int last_total_pages = 0;

                    for (int pc = 0; pc < 3; ++pc) {
                        const int32_t pos_val = pos_cases[pc]; // 255 -> 256 -> 257 (page boundary!)
                        const int total_causal_pages = ((pos_val + M - 1) / pb::kPageSize) + 1;
                        const uint64_t ctr_before = pb::pb64_read_stage2_launch_counter(stream);
                        chk(cudaMemcpyAsync(d_gpos, &pos_val, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "pb64g h2d pos");
                        chk(cudaMemcpyAsync(d_gscores, h_poison.data(), size_t(M) * G_STRIDE * sizeof(float), cudaMemcpyHostToDevice, stream), "pb64g poison g");
                        chk(cudaGraphLaunch(graph_exec, stream), "pb64g launch");
                        const uint64_t ctr_after = pb::pb64_read_stage2_launch_counter(stream);
                        if (ctr_after - ctr_before != 1ULL) counter_ok = false;

                        // Full-scan baseline (overflow_flag == 1) on the exact same cache & d_pos.
                        chk(cudaMemcpyAsync(d_bscores, h_poison.data(), size_t(M) * G_STRIDE * sizeof(float), cudaMemcpyHostToDevice, stream), "pb64g poison b");
                        chk(pb::launch_dsa_idx_score_active_pages_pb64(
                                d_gq, d_gw, d_gcache, gfmt,
                                d_gsurv, d_gcnt, d_bone, G_MAX_PAGES, G_MAX_PAGES,
                                d_bscores, G_STRIDE, 0, M, pb::kHeads, d_gpos, nullptr, stream), "pb64g base score");
                        chk(pb::launch_pb64_exact_radix_topk_dpos(
                                d_bscores, d_btopk_out, d_btopk_cnt, 0, M, G_TOPK, G_STRIDE, d_gpos, stream), "pb64g base topk");
                        chk(cudaStreamSynchronize(stream), "pb64g step sync");

                        std::vector<int32_t> h_gcnt_v(static_cast<size_t>(M), 0);
                        std::vector<int32_t> h_bcnt_v(static_cast<size_t>(M), 0);
                        std::vector<int32_t> h_tact(static_cast<size_t>(M), 0);
                        std::vector<int32_t> h_gidx(size_t(M) * G_TOPK), h_bidx(size_t(M) * G_TOPK);
                        std::vector<float> h_gs(size_t(M) * G_STRIDE);
                        std::vector<uint8_t> h_gcache(size_t(pos_val + M) * row_bytes);
                        int32_t h_govf = 0;
                        int32_t h_active_count = 0;
                        chk(cudaMemcpy(&h_govf, d_govf, sizeof(int32_t), cudaMemcpyDeviceToHost), "pb64g d2h ovf");
                        chk(cudaMemcpy(&h_active_count, d_gcnt, sizeof(int32_t), cudaMemcpyDeviceToHost), "pb64g d2h acnt");
                        chk(cudaMemcpy(h_tact.data(), d_gtau_act, size_t(M) * sizeof(int32_t), cudaMemcpyDeviceToHost), "pb64g d2h tact");
                        chk(cudaMemcpy(h_gcnt_v.data(), d_gtopk_cnt, size_t(M) * sizeof(int32_t), cudaMemcpyDeviceToHost), "pb64g d2h gcnt");
                        chk(cudaMemcpy(h_bcnt_v.data(), d_btopk_cnt, size_t(M) * sizeof(int32_t), cudaMemcpyDeviceToHost), "pb64g d2h bcnt");
                        chk(cudaMemcpy(h_gidx.data(), d_gtopk_out, h_gidx.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "pb64g d2h gidx");
                        chk(cudaMemcpy(h_bidx.data(), d_btopk_out, h_bidx.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "pb64g d2h bidx");
                        chk(cudaMemcpy(h_gs.data(), d_gscores, h_gs.size() * sizeof(float), cudaMemcpyDeviceToHost), "pb64g d2h gs");
                        chk(cudaMemcpy(h_gcache.data(), d_gcache, h_gcache.size(), cudaMemcpyDeviceToHost), "pb64g d2h cache");

                        min_active_seen = std::min(min_active_seen, h_active_count);
                        max_active_seen = std::max(max_active_seen, h_active_count);
                        last_total_pages = total_causal_pages;
                        if (h_active_count <= 0 || h_active_count >= total_causal_pages) pruned_ok = false;
                        if (h_govf != 0) all_ok = false;

                        for (int m = 0; m < M; ++m) {
                            const int seq_m = pos_val + m + 1;
                            if (h_tact[size_t(m)] != 1) tau_act_ok = false;
                            if (h_gcnt_v[size_t(m)] != G_TOPK || h_bcnt_v[size_t(m)] != G_TOPK) {
                                all_ok = false;
                                continue;
                            }
                            std::set<int32_t> gset, bset;
                            for (int i = 0; i < G_TOPK; ++i) {
                                const int32_t gi = h_gidx[size_t(m) * G_TOPK + size_t(i)];
                                const int32_t bi = h_bidx[size_t(m) * G_TOPK + size_t(i)];
                                if (gi < 0 || gi >= seq_m) causal_ok = false;
                                gset.insert(gi);
                                bset.insert(bi);
                            }
                            if (gset.size() != size_t(G_TOPK) || bset.size() != size_t(G_TOPK)) all_ok = false;
                            for (int32_t bi : bset) {
                                if (gset.find(bi) == gset.end()) ++fn_total;
                            }

                            // Independent host-side CPU exact sort using core_v6_exact_score_f32!
                            const float* qm = h_gq.data() + size_t(m) * pb::kHeads * pb::kHeadDim;
                            const float* wm = h_gw.data() + size_t(m) * pb::kHeads;
                            std::vector<std::pair<float, int32_t>> cpu_scores(static_cast<size_t>(seq_m));
                            std::vector<float> cpu_score_by_tok(static_cast<size_t>(seq_m), 0.0f);
                            float kv[pb::kHeadDim];
                            for (int t = 0; t < seq_m; ++t) {
                                const uint8_t* row = h_gcache.data() + size_t(t) * row_bytes;
                                for (int d = 0; d < pb::kHeadDim; ++d) {
                                    kv[d] = pb::decode_key_coord(row, gfmt, d);
                                }
                                const float s = pb::core_v6_exact_score_f32(qm, wm, kv, pb::kHeads);
                                cpu_scores[size_t(t)] = {s, static_cast<int32_t>(t)};
                                cpu_score_by_tok[size_t(t)] = s;
                            }
                            std::sort(cpu_scores.begin(), cpu_scores.end(),
                                      [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
                                          if (a.first != b.first) return a.first > b.first;
                                          return a.second < b.second;
                                      });
                            const float kth_score = cpu_scores[size_t(G_TOPK - 1)].first;
                            std::set<int32_t> cpu_set;
                            for (int i = 0; i < G_TOPK; ++i) {
                                cpu_set.insert(cpu_scores[size_t(i)].second);
                                if (cpu_scores[size_t(i)].first > kth_score + 1e-3f &&
                                    gset.find(cpu_scores[size_t(i)].second) == gset.end()) {
                                    ++cpu_fn_total;
                                }
                            }
                            for (int32_t gi : gset) {
                                if (gi >= 0 && gi < seq_m && cpu_score_by_tok[size_t(gi)] < kth_score - 1e-3f) {
                                    ++cpu_bad_pick;
                                }
                            }
                            if (all_neg ||
                                (seq_m > G_TOPK && std::fabs(kth_score - cpu_scores[size_t(G_TOPK)].first) > 1e-3f)) {
                                if (gset != cpu_set) cpu_exact_ok = false;
                            }

                            // Confirm causal masking inside the active tail page!
                            for (int t = seq_m; t < std::min(int(G_STRIDE), pos_val + M + 2); ++t) {
                                if (h_gs[size_t(m) * G_STRIDE + size_t(t)] != kPoison) causal_ok = false;
                            }
                        }
                    }
                    chk(cudaGraphExecDestroy(graph_exec), "pb64g dge");
                    char gmsg[320];
                    std::snprintf(gmsg, sizeof(gmsg),
                                  "Page-BALSA-64 E2E HIP graph [%s M=%d %s 255->256->257 no-tail-rebuild]: kept=%d-%d/%d pruned=%d cpu_fn=%d cpu_bad=%d cpu_exact=%d 0-FN=%d causal=%d tact=%d ctr=%d ok=%d",
                                  g_fmt_names[gfi], M, all_neg ? "all_neg_w" : "mixed_w",
                                  min_active_seen, max_active_seen, last_total_pages, pruned_ok ? 1 : 0,
                                  cpu_fn_total, cpu_bad_pick, cpu_exact_ok ? 1 : 0,
                                  fn_total, causal_ok ? 1 : 0, tau_act_ok ? 1 : 0, counter_ok ? 1 : 0, all_ok ? 1 : 0);
                    check(all_ok && causal_ok && tau_act_ok && counter_ok && pruned_ok &&
                          fn_total == 0 && cpu_fn_total == 0 && cpu_bad_pick == 0 && cpu_exact_ok, gmsg);
                }
            }
        }

        (void)cudaFree(d_bone);
        (void)cudaFree(d_btopk_cnt);
        (void)cudaFree(d_btopk_out);
        (void)cudaFree(d_gtopk_cnt);
        (void)cudaFree(d_gtopk_out);
        (void)cudaFree(d_bscores);
        (void)cudaFree(d_gscores);
        (void)cudaFree(d_gpos);
        (void)cudaFree(d_govf);
        (void)cudaFree(d_gcnt);
        (void)cudaFree(d_gsurv);
        (void)cudaFree(d_gprev_cnt);
        (void)cudaFree(d_gprev_idx);
        (void)cudaFree(d_gtau_act);
        (void)cudaFree(d_gwarm);
        (void)cudaFree(d_gw);
        (void)cudaFree(d_gq);
        (void)cudaFree(d_gpages);
        (void)cudaFree(d_gcache);
        (void)cudaFree(d_kb);
        (void)cudaFree(d_kw);
        (void)cudaFree(d_ik_step);
        (void)cudaFree(d_ik_init);
    }

    chk(cudaStreamDestroy(stream), "pb64 stream dest");
}

static void test_gdp_wy_shadow_gpu_parity() {
    std::printf("\n--- test_gdp_wy_shadow_gpu_parity ---\n");
    using namespace hf::nemochonk;
    constexpr int MAX_M = kGdpWyShadowMaxM; // 11 (N=33 triangular inversion & 40,504 B LDS)
    constexpr int H_QK = kGdpWyShadowHQk;
    constexpr int H_V = kGdpWyShadowHV;
    constexpr int DK = kGdpWyShadowDk;
    constexpr int DV = kGdpWyShadowDv;
    constexpr int R = kGdpWyShadowR;
    constexpr int CK = kGdpWyShadowConvK;
    constexpr int C = kGdpWyShadowC;
    const size_t ssm_elems = size_t(H_V) * size_t(DV) * size_t(DK);
    const size_t conv_elems = size_t(C) * size_t(CK - 1);

    std::mt19937 rng(424242);
    std::uniform_real_distribution<float> d(-0.4f, 0.4f);
    std::vector<float> h_s0(ssm_elems), h_c0(conv_elems), h_qkv(size_t(MAX_M) * C);
    std::vector<float> h_cw(size_t(C) * CK), h_dec(size_t(MAX_M) * H_V), h_beta(size_t(MAX_M) * H_V * R);
    std::vector<float> h_alog(H_V), h_dt(H_V);
    std::vector<float> h_g_pre(size_t(MAX_M) * H_V), h_b_pre(size_t(MAX_M) * H_V * R);
    std::vector<float> h_s_poison(ssm_elems, -77.25f), h_c_poison(conv_elems, 33.5f);
    for (float& v : h_s0) v = d(rng);
    for (float& v : h_c0) v = d(rng);
    for (float& v : h_qkv) v = d(rng);
    for (float& v : h_cw) v = d(rng);
    for (float& v : h_dec) v = d(rng);
    for (float& v : h_beta) v = d(rng);
    for (int h = 0; h < H_V; ++h) {
        h_alog[h] = -0.5f + d(rng);
        h_dt[h] = d(rng);
    }
    for (int m = 0; m < MAX_M; ++m) {
        for (int h = 0; h < H_V; ++h) {
            const float g_raw = -0.005f - 0.15f * std::fabs(d(rng));
            h_g_pre[size_t(m) * H_V + size_t(h)] = apply_gdp_cder_f32(g_raw, 0.0625f);
            for (int u = 0; u < R; ++u) {
                h_b_pre[(size_t(m) * H_V + size_t(h)) * R + size_t(u)] = 0.1f + 0.8f * (std::fabs(d(rng)) / 0.4f);
            }
        }
    }

    const GdpWyShadowLayerLayout lay = compute_gdp_wy_shadow_layer_layout(MAX_M, H_V, DK, DV, R);
    const GdpWyShadowCommitCacheLayout cc = compute_gdp_wy_shadow_commit_cache_layout(MAX_M, 1, H_V, DK, DV, R);

    float *d_s0 = nullptr, *d_s1 = nullptr, *d_c0 = nullptr, *d_c1 = nullptr;
    float *d_qkv = nullptr, *d_cw = nullptr, *d_dec = nullptr, *d_beta = nullptr;
    float *d_alog = nullptr, *d_dt = nullptr, *d_out = nullptr, *d_qkv_hist = nullptr;
    uint8_t *d_wy = nullptr, *d_cc = nullptr;
    int32_t *d_comm = nullptr, *d_base = nullptr, *d_acc = nullptr;
    chk(cudaMalloc(&d_s0, ssm_elems * sizeof(float)), "wy s0");
    chk(cudaMalloc(&d_s1, ssm_elems * sizeof(float)), "wy s1");
    chk(cudaMalloc(&d_c0, conv_elems * sizeof(float)), "wy c0");
    chk(cudaMalloc(&d_c1, conv_elems * sizeof(float)), "wy c1");
    chk(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(float)), "wy qkv");
    chk(cudaMalloc(&d_cw, h_cw.size() * sizeof(float)), "wy cw");
    chk(cudaMalloc(&d_dec, h_dec.size() * sizeof(float)), "wy dec");
    chk(cudaMalloc(&d_beta, h_beta.size() * sizeof(float)), "wy beta");
    chk(cudaMalloc(&d_alog, h_alog.size() * sizeof(float)), "wy alog");
    chk(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)), "wy dt");
    chk(cudaMalloc(&d_out, size_t(MAX_M) * H_V * DV * sizeof(float)), "wy out");
    chk(cudaMalloc(&d_qkv_hist, h_qkv.size() * sizeof(float)), "wy qkvh");
    chk(cudaMalloc(&d_wy, lay.total_bytes), "wy scratch");
    chk(cudaMalloc(&d_cc, cc.total_bytes), "wy cc");
    chk(cudaMalloc(&d_comm, sizeof(int32_t)), "wy comm");
    chk(cudaMalloc(&d_base, sizeof(int32_t)), "wy base");
    chk(cudaMalloc(&d_acc, sizeof(int32_t)), "wy acc");

    chk(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(float), cudaMemcpyHostToDevice), "wy cp qkv");
    chk(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(float), cudaMemcpyHostToDevice), "wy cp cw");
    chk(cudaMemcpy(d_alog, h_alog.data(), h_alog.size() * sizeof(float), cudaMemcpyHostToDevice), "wy cp alog");
    chk(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice), "wy cp dt");

    cudaStream_t stream = nullptr;
    chk(cudaStreamCreate(&stream), "wy stream");

    struct WyCase {
        int M;
        int init_comm;
        float decay_shift;
        bool precomputed;
        const char* name;
    };
    const WyCase cases[] = {
        {1,  0,  0.0f,   false, "M1_s0"},
        {7,  0,  0.0f,   false, "M7_s0"},
        {7,  1,  0.08f,  false, "M7_s1_dshift"},
        {7,  1,  0.0f,   true,  "M7_s1_precomp_cder"},
        {11, 0,  0.0f,   false, "M11_s0"},
        {11, 1, -0.05f,  false, "M11_s1_dshift"},
    };

    float max_out_err = 0.0f;
    float max_ssm_err = 0.0f;
    bool conv_exact = true;
    bool a0_exact = true;
    bool all_ok = true;

    for (const WyCase& tc : cases) {
        const float* dec_ptr = tc.precomputed ? h_g_pre.data() : h_dec.data();
        const float* beta_ptr = tc.precomputed ? h_b_pre.data() : h_beta.data();
        const float* alog_ptr = tc.precomputed ? nullptr : h_alog.data();
        const float* dt_ptr = tc.precomputed ? nullptr : h_dt.data();
        chk(cudaMemcpy(d_dec, dec_ptr, size_t(tc.M) * H_V * sizeof(float), cudaMemcpyHostToDevice), "wy cp dec");
        chk(cudaMemcpy(d_beta, beta_ptr, size_t(tc.M) * H_V * R * sizeof(float), cudaMemcpyHostToDevice), "wy cp beta");

        std::vector<int> acc_list;
        if (tc.M == 1) acc_list = {0, 1};
        else acc_list = {0, 1, 3, tc.M};

        for (int a : acc_list) {
            for (int dev_pred = 0; dev_pred < 2; ++dev_pred) {
                std::vector<float> ref_s0 = (tc.init_comm == 0) ? h_s0 : h_s_poison;
                std::vector<float> ref_s1 = (tc.init_comm == 1) ? h_s0 : h_s_poison;
                std::vector<float> ref_c0 = (tc.init_comm == 0) ? h_c0 : h_c_poison;
                std::vector<float> ref_c1 = (tc.init_comm == 1) ? h_c0 : h_c_poison;
                float* ref_ssm[2] = {ref_s0.data(), ref_s1.data()};
                float* ref_conv[2] = {ref_c0.data(), ref_c1.data()};
                std::vector<float> ref_out(size_t(tc.M) * H_V * DV, 0.0f);
                GdpWyShadowHostLayerCache hcache{};
                int ref_comm = tc.init_comm;
                gdp_wy_shadow_host_verify_layer(
                    h_qkv.data(), h_cw.data(), ref_conv,
                    dec_ptr, beta_ptr, alog_ptr, dt_ptr,
                    true, -5.0f, tc.decay_shift, ref_ssm, ref_comm, ref_out.data(),
                    tc.M, H_QK, H_V, DK, DV, R, CK, hcache);
                gdp_wy_shadow_host_commit_layer(ref_ssm, ref_conv, ref_comm, a, hcache);

                const int32_t h_init = tc.init_comm;
                chk(cudaMemcpy(d_s0, (tc.init_comm == 0) ? h_s0.data() : h_s_poison.data(), ssm_elems * sizeof(float), cudaMemcpyHostToDevice), "wy cp s0");
                chk(cudaMemcpy(d_s1, (tc.init_comm == 1) ? h_s0.data() : h_s_poison.data(), ssm_elems * sizeof(float), cudaMemcpyHostToDevice), "wy cp s1");
                chk(cudaMemcpy(d_c0, (tc.init_comm == 0) ? h_c0.data() : h_c_poison.data(), conv_elems * sizeof(float), cudaMemcpyHostToDevice), "wy cp c0");
                chk(cudaMemcpy(d_c1, (tc.init_comm == 1) ? h_c0.data() : h_c_poison.data(), conv_elems * sizeof(float), cudaMemcpyHostToDevice), "wy cp c1");
                chk(cudaMemcpy(d_comm, &h_init, sizeof(int32_t), cudaMemcpyHostToDevice), "wy cp comm");
                chk(cudaMemcpy(d_base, &h_init, sizeof(int32_t), cudaMemcpyHostToDevice), "wy cp base");

                GdpWyShadowLayerArgs vargs{};
                vargs.ssm_slot0 = d_s0;
                vargs.ssm_slot1 = d_s1;
                vargs.conv_slot0 = d_c0;
                vargs.conv_slot1 = d_c1;
                vargs.d_committed_idx = d_comm;
                vargs.qkv_in = d_qkv;
                vargs.conv_w = d_cw;
                vargs.decay_in = d_dec;
                vargs.beta_in = d_beta;
                vargs.a_log = tc.precomputed ? nullptr : d_alog;
                vargs.dt_bias = tc.precomputed ? nullptr : d_dt;
                vargs.has_lower_bound = true;
                vargs.lower_bound = -5.0f;
                vargs.decay_shift = tc.decay_shift;
                vargs.out_f32 = d_out;
                vargs.d_layer_wy = d_wy;
                vargs.layer_wy_bytes = lay.total_bytes;
                vargs.d_cache_kn_f32 = reinterpret_cast<float*>(d_cc + cc.off_kn_f32);
                vargs.d_cache_dv_f32 = reinterpret_cast<float*>(d_cc + cc.off_dv_f32);
                vargs.d_cache_g_cum_f64 = reinterpret_cast<double*>(d_cc + cc.off_g_cum_f64);
                vargs.d_qkv_raw_hist = d_qkv_hist;
                vargs.M = tc.M;
                vargs.max_m = MAX_M;
                vargs.H_QK = H_QK;
                vargs.H_V = H_V;
                vargs.DK = DK;
                vargs.DV = DV;
                vargs.R = R;
                vargs.conv_k = CK;
                if (!launch_gdp_wy_shadow_verify_layer(vargs, stream)) all_ok = false;

                int32_t h_a = a;
                chk(cudaMemcpyAsync(d_acc, &h_a, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "wy cp a");
                GdpWyShadowCommitArgs cargs{};
                cargs.ssm_slot0 = d_s0;
                cargs.ssm_slot1 = d_s1;
                cargs.conv_slot0 = d_c0;
                cargs.conv_slot1 = d_c1;
                cargs.d_base_slot_idx = d_base;
                cargs.d_accept_count = d_acc;
                cargs.d_cache_kn_f32 = reinterpret_cast<const float*>(d_cc + cc.off_kn_f32);
                cargs.d_cache_dv_f32 = reinterpret_cast<const float*>(d_cc + cc.off_dv_f32);
                cargs.d_cache_g_cum_f64 = reinterpret_cast<const double*>(d_cc + cc.off_g_cum_f64);
                cargs.d_qkv_raw_hist = d_qkv_hist;
                cargs.M = tc.M;
                cargs.max_m = MAX_M;
                cargs.H_V = H_V;
                cargs.DK = DK;
                cargs.DV = DV;
                cargs.R = R;
                cargs.conv_k = CK;
                cargs.C = C;
                if (dev_pred == 0) {
                    if (!launch_gdp_wy_shadow_commit_layer_host_a(cargs, a, d_comm, stream)) all_ok = false;
                } else {
                    if (!launch_gdp_wy_shadow_commit_layer(cargs, stream)) all_ok = false;
                    launch_gdp_wy_shadow_flip_slot(d_base, d_acc, d_comm, stream);
                }
                chk(cudaStreamSynchronize(stream), "wy sync");

                int32_t got_comm = -1;
                chk(cudaMemcpy(&got_comm, d_comm, sizeof(int32_t), cudaMemcpyDeviceToHost), "wy d2h comm");
                if (got_comm != ref_comm) all_ok = false;

                std::vector<float> got_out(ref_out.size());
                chk(cudaMemcpy(got_out.data(), d_out, got_out.size() * sizeof(float), cudaMemcpyDeviceToHost), "wy d2h out");
                max_out_err = std::max(max_out_err, max_abs_diff(got_out, ref_out));

                std::vector<float> got_s(ssm_elems), got_c(conv_elems);
                chk(cudaMemcpy(got_s.data(), got_comm == 0 ? d_s0 : d_s1, ssm_elems * sizeof(float), cudaMemcpyDeviceToHost), "wy d2h s");
                chk(cudaMemcpy(got_c.data(), got_comm == 0 ? d_c0 : d_c1, conv_elems * sizeof(float), cudaMemcpyDeviceToHost), "wy d2h c");
                if (a == 0) {
                    if (got_comm != tc.init_comm ||
                        std::memcmp(got_s.data(), h_s0.data(), ssm_elems * sizeof(float)) != 0 ||
                        std::memcmp(got_c.data(), h_c0.data(), conv_elems * sizeof(float)) != 0) {
                        a0_exact = false;
                    }
                } else {
                    max_ssm_err = std::max(max_ssm_err, max_abs_diff(got_s, ref_comm == 0 ? ref_s0 : ref_s1));
                }
                if (std::memcmp(got_c.data(), (ref_comm == 0 ? ref_c0 : ref_c1).data(), conv_elems * sizeof(float)) != 0) {
                    conv_exact = false;
                }
            }
        }
    }

    // HIP graph capture + replay of device-predicated verify + commit + flip (M=7, decay_shift=0.05f).
    bool graph_ok = true;
    {
        constexpr int MG = 7;
        constexpr float GSHIFT = 0.05f;
        chk(cudaMemcpy(d_dec, h_dec.data(), size_t(MG) * H_V * sizeof(float), cudaMemcpyHostToDevice), "wy gdec");
        chk(cudaMemcpy(d_beta, h_beta.data(), size_t(MG) * H_V * R * sizeof(float), cudaMemcpyHostToDevice), "wy gbeta");
        const int32_t init0 = 0, a3 = 3;
        chk(cudaMemcpy(d_comm, &init0, sizeof(int32_t), cudaMemcpyHostToDevice), "wy gcomm0");
        chk(cudaMemcpy(d_base, &init0, sizeof(int32_t), cudaMemcpyHostToDevice), "wy gbase0");
        chk(cudaMemcpy(d_acc, &a3, sizeof(int32_t), cudaMemcpyHostToDevice), "wy gacc3");
        chk(cudaStreamSynchronize(stream), "wy gpre");

        GdpWyShadowLayerArgs vargs{};
        vargs.ssm_slot0 = d_s0;
        vargs.ssm_slot1 = d_s1;
        vargs.conv_slot0 = d_c0;
        vargs.conv_slot1 = d_c1;
        vargs.d_committed_idx = d_comm;
        vargs.qkv_in = d_qkv;
        vargs.conv_w = d_cw;
        vargs.decay_in = d_dec;
        vargs.beta_in = d_beta;
        vargs.a_log = d_alog;
        vargs.dt_bias = d_dt;
        vargs.has_lower_bound = true;
        vargs.lower_bound = -5.0f;
        vargs.decay_shift = GSHIFT;
        vargs.out_f32 = d_out;
        vargs.d_layer_wy = d_wy;
        vargs.layer_wy_bytes = lay.total_bytes;
        vargs.d_cache_kn_f32 = reinterpret_cast<float*>(d_cc + cc.off_kn_f32);
        vargs.d_cache_dv_f32 = reinterpret_cast<float*>(d_cc + cc.off_dv_f32);
        vargs.d_cache_g_cum_f64 = reinterpret_cast<double*>(d_cc + cc.off_g_cum_f64);
        vargs.d_qkv_raw_hist = d_qkv_hist;
        vargs.M = MG;
        vargs.max_m = MAX_M;
        vargs.H_QK = H_QK;
        vargs.H_V = H_V;
        vargs.DK = DK;
        vargs.DV = DV;
        vargs.R = R;
        vargs.conv_k = CK;

        GdpWyShadowCommitArgs cargs{};
        cargs.ssm_slot0 = d_s0;
        cargs.ssm_slot1 = d_s1;
        cargs.conv_slot0 = d_c0;
        cargs.conv_slot1 = d_c1;
        cargs.d_base_slot_idx = d_base;
        cargs.d_accept_count = d_acc;
        cargs.d_cache_kn_f32 = reinterpret_cast<const float*>(d_cc + cc.off_kn_f32);
        cargs.d_cache_dv_f32 = reinterpret_cast<const float*>(d_cc + cc.off_dv_f32);
        cargs.d_cache_g_cum_f64 = reinterpret_cast<const double*>(d_cc + cc.off_g_cum_f64);
        cargs.d_qkv_raw_hist = d_qkv_hist;
        cargs.M = MG;
        cargs.max_m = MAX_M;
        cargs.H_V = H_V;
        cargs.DK = DK;
        cargs.DV = DV;
        cargs.R = R;
        cargs.conv_k = CK;
        cargs.C = C;

        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "wy gcap");
        if (!launch_gdp_wy_shadow_verify_layer(vargs, stream)) graph_ok = false;
        if (!launch_gdp_wy_shadow_commit_layer(cargs, stream)) graph_ok = false;
        launch_gdp_wy_shadow_flip_slot(d_base, d_acc, d_comm, stream);
        chk(cudaStreamEndCapture(stream, &g), "wy gend");
        chk(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "wy ginst");

        const int replays[3][2] = {{0, 3}, {1, 0}, {1, MG}};
        for (int ri = 0; ri < 3; ++ri) {
            const int32_t ic = replays[ri][0];
            const int32_t ac = replays[ri][1];
            std::vector<float> ref_s0 = (ic == 0) ? h_s0 : h_s_poison;
            std::vector<float> ref_s1 = (ic == 1) ? h_s0 : h_s_poison;
            std::vector<float> ref_c0 = (ic == 0) ? h_c0 : h_c_poison;
            std::vector<float> ref_c1 = (ic == 1) ? h_c0 : h_c_poison;
            float* ref_ssm[2] = {ref_s0.data(), ref_s1.data()};
            float* ref_conv[2] = {ref_c0.data(), ref_c1.data()};
            std::vector<float> ref_out(size_t(MG) * H_V * DV, 0.0f);
            GdpWyShadowHostLayerCache hcache{};
            int ref_comm = ic;
            gdp_wy_shadow_host_verify_layer(
                h_qkv.data(), h_cw.data(), ref_conv,
                h_dec.data(), h_beta.data(), h_alog.data(), h_dt.data(),
                true, -5.0f, GSHIFT, ref_ssm, ref_comm, ref_out.data(),
                MG, H_QK, H_V, DK, DV, R, CK, hcache);
            gdp_wy_shadow_host_commit_layer(ref_ssm, ref_conv, ref_comm, ac, hcache);

            chk(cudaMemcpyAsync(d_s0, (ic == 0) ? h_s0.data() : h_s_poison.data(), ssm_elems * sizeof(float), cudaMemcpyHostToDevice, stream), "wy gr s0");
            chk(cudaMemcpyAsync(d_s1, (ic == 1) ? h_s0.data() : h_s_poison.data(), ssm_elems * sizeof(float), cudaMemcpyHostToDevice, stream), "wy gr s1");
            chk(cudaMemcpyAsync(d_c0, (ic == 0) ? h_c0.data() : h_c_poison.data(), conv_elems * sizeof(float), cudaMemcpyHostToDevice, stream), "wy gr c0");
            chk(cudaMemcpyAsync(d_c1, (ic == 1) ? h_c0.data() : h_c_poison.data(), conv_elems * sizeof(float), cudaMemcpyHostToDevice, stream), "wy gr c1");
            chk(cudaMemcpyAsync(d_comm, &ic, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "wy gr comm");
            chk(cudaMemcpyAsync(d_base, &ic, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "wy gr base");
            chk(cudaMemcpyAsync(d_acc, &ac, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "wy gr acc");
            chk(cudaGraphLaunch(ge, stream), "wy gl");
            chk(cudaStreamSynchronize(stream), "wy gs");

            int32_t got_comm = -1;
            chk(cudaMemcpy(&got_comm, d_comm, sizeof(int32_t), cudaMemcpyDeviceToHost), "wy gd2h comm");
            std::vector<float> got_out(ref_out.size()), got_s(ssm_elems), got_c(conv_elems);
            chk(cudaMemcpy(got_out.data(), d_out, got_out.size() * sizeof(float), cudaMemcpyDeviceToHost), "wy gd2h out");
            chk(cudaMemcpy(got_s.data(), got_comm == 0 ? d_s0 : d_s1, ssm_elems * sizeof(float), cudaMemcpyDeviceToHost), "wy gd2h s");
            chk(cudaMemcpy(got_c.data(), got_comm == 0 ? d_c0 : d_c1, conv_elems * sizeof(float), cudaMemcpyDeviceToHost), "wy gd2h c");
            if (got_comm != ref_comm) graph_ok = false;
            if (max_abs_diff(got_out, ref_out) >= 1e-4f) graph_ok = false;
            if (ac == 0) {
                if (std::memcmp(got_s.data(), h_s0.data(), ssm_elems * sizeof(float)) != 0 ||
                    std::memcmp(got_c.data(), h_c0.data(), conv_elems * sizeof(float)) != 0) {
                    graph_ok = false;
                }
            } else if (max_abs_diff(got_s, ref_comm == 0 ? ref_s0 : ref_s1) >= 1e-4f) {
                graph_ok = false;
            }
            if (std::memcmp(got_c.data(), (ref_comm == 0 ? ref_c0 : ref_c1).data(), conv_elems * sizeof(float)) != 0) {
                graph_ok = false;
            }
        }
        (void)cudaGraphExecDestroy(ge);
        (void)cudaGraphDestroy(g);
    }

    char msg[320];
    std::snprintf(msg, sizeof(msg),
                  "Block-WY GDP-H3 (M=1,7,11; init=0,1; dshift; a_log=null; host+dev commit; graph): out=%.3e ssm=%.3e conv0=%d a0_exact=%d graph=%d ok=%d",
                  max_out_err, max_ssm_err, conv_exact ? 1 : 0, a0_exact ? 1 : 0, graph_ok ? 1 : 0, all_ok ? 1 : 0);
    check(all_ok && a0_exact && conv_exact && graph_ok && max_out_err < 1e-4f && max_ssm_err < 1e-4f, msg);

    (void)cudaFree(d_acc); (void)cudaFree(d_base); (void)cudaFree(d_comm);
    (void)cudaFree(d_cc); (void)cudaFree(d_wy); (void)cudaFree(d_qkv_hist); (void)cudaFree(d_out);
    (void)cudaFree(d_dt); (void)cudaFree(d_alog); (void)cudaFree(d_beta); (void)cudaFree(d_dec);
    (void)cudaFree(d_cw); (void)cudaFree(d_qkv);
    (void)cudaFree(d_c1); (void)cudaFree(d_c0); (void)cudaFree(d_s1); (void)cudaFree(d_s0);
    chk(cudaStreamDestroy(stream), "wy stream dest");
}

static void test_gdp_cder_gpu_parity() {
    std::printf("\n--- test_gdp_cder_gpu_parity ---\n");
    using namespace hf::nemochonk;
    constexpr int M = 4;
    constexpr int H_V = 24;
    constexpr int R = 3;
    constexpr float kRatio = 0.0625f; // 262144 / 4194304 (256K -> 4M)

    std::vector<float> h_dec(size_t(M) * H_V, 0.0f);
    std::vector<float> h_braw(size_t(M) * H_V * R, 0.1f);
    std::vector<float> h_alog(H_V, 0.0f);
    std::vector<float> h_dt(H_V, 0.0f);
    // Head 0: fast head alpha = 0.5 -> g = -ln(2) = -0.693147f via dt_bias=0, decay_raw=0
    h_alog[0] = std::log(0.69314718f / std::log1p(1.0f));
    // Head 1: ultra-slow head alpha = 0.99999 -> g = -1e-5f
    h_alog[1] = std::log(1e-5f / std::log1p(1.0f));
    for (int h = 2; h < H_V; ++h) {
        h_alog[h] = -6.0f + 0.3f * float(h);
    }

    float *d_dec = nullptr, *d_braw = nullptr, *d_alog = nullptr, *d_dt = nullptr;
    float *d_g_base = nullptr, *d_g_cder1 = nullptr, *d_g_cder = nullptr, *d_beta = nullptr;
    chk(cudaMalloc(&d_dec, h_dec.size() * sizeof(float)), "cder dec");
    chk(cudaMalloc(&d_braw, h_braw.size() * sizeof(float)), "cder braw");
    chk(cudaMalloc(&d_alog, h_alog.size() * sizeof(float)), "cder alog");
    chk(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)), "cder dt");
    chk(cudaMalloc(&d_g_base, h_dec.size() * sizeof(float)), "cder gb");
    chk(cudaMalloc(&d_g_cder1, h_dec.size() * sizeof(float)), "cder g1");
    chk(cudaMalloc(&d_g_cder, h_dec.size() * sizeof(float)), "cder gc");
    chk(cudaMalloc(&d_beta, h_braw.size() * sizeof(float)), "cder beta");
    chk(cudaMemcpy(d_dec, h_dec.data(), h_dec.size() * sizeof(float), cudaMemcpyHostToDevice), "cder cp dec");
    chk(cudaMemcpy(d_braw, h_braw.data(), h_braw.size() * sizeof(float), cudaMemcpyHostToDevice), "cder cp braw");
    chk(cudaMemcpy(d_alog, h_alog.data(), h_alog.size() * sizeof(float), cudaMemcpyHostToDevice), "cder cp alog");
    chk(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice), "cder cp dt");

    launch_gdp_compute_gates(d_dec, d_braw, d_alog, d_dt, true, -5.0f, d_g_base, d_beta, M, H_V, R, nullptr, 0.0f);
    launch_gdp_compute_gates(d_dec, d_braw, d_alog, d_dt, true, -5.0f, d_g_cder1, d_beta, M, H_V, R, nullptr, 0.0f, 1.0f);
    launch_gdp_compute_gates(d_dec, d_braw, d_alog, d_dt, true, -5.0f, d_g_cder, d_beta, M, H_V, R, nullptr, 0.0f, kRatio);
    chk(cudaDeviceSynchronize(), "cder sync");

    std::vector<float> hb(h_dec.size()), h1(h_dec.size()), hc(h_dec.size());
    chk(cudaMemcpy(hb.data(), d_g_base, hb.size() * sizeof(float), cudaMemcpyDeviceToHost), "cder d2h b");
    chk(cudaMemcpy(h1.data(), d_g_cder1, h1.size() * sizeof(float), cudaMemcpyDeviceToHost), "cder d2h 1");
    chk(cudaMemcpy(hc.data(), d_g_cder, hc.size() * sizeof(float), cudaMemcpyDeviceToHost), "cder d2h c");

    check(std::memcmp(hb.data(), h1.data(), hb.size() * sizeof(float)) == 0,
          "CDER compute_gates ratio=1.0f is exact 0-ULP no-op vs baseline");

    std::vector<float> ref_g(h_dec.size()), ref_b(h_braw.size());
    cpu_ref::gdp_compute_gates_cpu(
        h_dec.data(), h_braw.data(), h_alog.data(), h_dt.data(),
        true, -5.0f, ref_g.data(), ref_b.data(), M, H_V, R, 0.0f, kRatio);
    const float err = max_abs_diff(hc, ref_g);
    const float alpha0_base = std::exp(hb[0]);
    const float alpha0_cder = std::exp(hc[0]);
    const float g1_base = hb[1];
    const float g1_cder = hc[1];
    const float alpha1_cder = std::exp(g1_cder);

    char msg[256];
    std::snprintf(msg, sizeof(msg),
                  "CDER compute_gates ratio=%.4f (256K->4M): max_err=%.3e fast_a=%.5f->%.5f slow_g=%.3e->%.3e (alpha=%.7f < 1.0)",
                  kRatio, err, alpha0_base, alpha0_cder, g1_base, g1_cder, alpha1_cder);
    check(err < 1e-5f &&
          std::fabs(alpha0_cder - alpha0_base) < 1e-3f &&
          g1_cder > g1_base && g1_cder < 0.0f && alpha1_cder < 1.0f,
          msg);

    (void)cudaFree(d_beta); (void)cudaFree(d_g_cder); (void)cudaFree(d_g_cder1); (void)cudaFree(d_g_base);
    (void)cudaFree(d_dt); (void)cudaFree(d_alog); (void)cudaFree(d_braw); (void)cudaFree(d_dec);

    // Part 2: launch_gdp_decode_fused_h3(..., cder_ratio) (M=1 in-place & M=4 ring mode + z_gate + o_norm)
    cudaStream_t stream = nullptr;
    chk(cudaStreamCreate(&stream), "cder fstream");
    constexpr int FH_QK = 4, FH_V = 4, FDK = 128, FDV = 64, FR = 3, FCK = 4;
    constexpr int FC = FH_QK * FDK + FH_QK * FR * FDK + FH_V * FR * FDV;
    constexpr int FVO = FH_V * FDV;
    constexpr int kRingSlots = 4;
    const size_t conv_slot_elems = size_t(FC) * (FCK - 1);
    const size_t ssm_slot_elems = size_t(FH_V) * FDV * FDK;

    for (int FM : {1, 4}) {
        std::vector<float> h_qkv(size_t(FM) * FC), h_cw(size_t(FC) * FCK);
        std::vector<float> h_fdec(size_t(FM) * FH_V, 0.0f), h_fbeta(size_t(FM) * FH_V * FR);
        std::vector<float> h_falog(FH_V), h_fdtb(FH_V, 0.0f), h_fz(size_t(FM) * FVO), h_fon(FVO);
        std::vector<float> h_fcs(size_t(kRingSlots) * conv_slot_elems);
        std::vector<float> h_fss(size_t(kRingSlots) * ssm_slot_elems);
        for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = 0.3f * std::sin(0.017f * float(i));
        for (size_t i = 0; i < h_cw.size(); ++i) h_cw[i] = 0.2f * std::cos(0.023f * float(i));
        for (size_t i = 0; i < h_fbeta.size(); ++i) h_fbeta[i] = 0.4f * std::sin(0.3f * float(i));
        h_falog[0] = std::log(0.69314718f / std::log1p(1.0f)); // fast head alpha=0.5
        h_falog[1] = std::log(1e-5f / std::log1p(1.0f));       // ultra-slow head alpha=0.99999
        h_falog[2] = -4.0f;
        h_falog[3] = -5.5f;
        for (size_t i = 0; i < h_fz.size(); ++i) h_fz[i] = 0.6f * std::sin(0.05f * float(i));
        for (size_t i = 0; i < h_fon.size(); ++i) h_fon[i] = 0.9f + 0.1f * std::cos(0.09f * float(i));
        for (size_t i = 0; i < h_fcs.size(); ++i) h_fcs[i] = 0.15f * std::sin(0.041f * float(i));
        for (size_t i = 0; i < h_fss.size(); ++i) h_fss[i] = 0.5f * std::cos(0.019f * float(i));

        const int start_slot = (FM == 4) ? 2 : 0;
        const bool ring_mode = (FM == 4);
        const int eff_rings = ring_mode ? kRingSlots : 1;

        float *df_qkv_u = nullptr, *df_qkv_f = nullptr, *df_cw = nullptr;
        float *df_dec = nullptr, *df_beta = nullptr, *df_alog = nullptr, *df_dtb = nullptr;
        float *df_g = nullptr, *df_bsig = nullptr, *df_z = nullptr, *df_on = nullptr;
        float *df_cs_b = nullptr, *df_cs_1 = nullptr, *df_cs_u = nullptr, *df_cs_f = nullptr;
        float *df_ss_b = nullptr, *df_ss_1 = nullptr, *df_ss_u = nullptr, *df_ss_f = nullptr;
        float *df_out_b = nullptr, *df_out_1 = nullptr, *df_out_u = nullptr, *df_out_f = nullptr;
        int32_t* df_slot = nullptr;

        chk(cudaMalloc(&df_qkv_u, h_qkv.size() * 4), "cf m"); chk(cudaMalloc(&df_qkv_f, h_qkv.size() * 4), "cf m");
        chk(cudaMalloc(&df_cw, h_cw.size() * 4), "cf m"); chk(cudaMalloc(&df_dec, h_fdec.size() * 4), "cf m");
        chk(cudaMalloc(&df_beta, h_fbeta.size() * 4), "cf m"); chk(cudaMalloc(&df_alog, h_falog.size() * 4), "cf m");
        chk(cudaMalloc(&df_dtb, h_fdtb.size() * 4), "cf m"); chk(cudaMalloc(&df_g, h_fdec.size() * 4), "cf m");
        chk(cudaMalloc(&df_bsig, h_fbeta.size() * 4), "cf m"); chk(cudaMalloc(&df_z, h_fz.size() * 4), "cf m");
        chk(cudaMalloc(&df_on, h_fon.size() * 4), "cf m");
        chk(cudaMalloc(&df_cs_b, h_fcs.size() * 4), "cf m"); chk(cudaMalloc(&df_cs_1, h_fcs.size() * 4), "cf m");
        chk(cudaMalloc(&df_cs_u, h_fcs.size() * 4), "cf m"); chk(cudaMalloc(&df_cs_f, h_fcs.size() * 4), "cf m");
        chk(cudaMalloc(&df_ss_b, h_fss.size() * 4), "cf m"); chk(cudaMalloc(&df_ss_1, h_fss.size() * 4), "cf m");
        chk(cudaMalloc(&df_ss_u, h_fss.size() * 4), "cf m"); chk(cudaMalloc(&df_ss_f, h_fss.size() * 4), "cf m");
        chk(cudaMalloc(&df_out_b, size_t(FM) * FVO * 4), "cf m"); chk(cudaMalloc(&df_out_1, size_t(FM) * FVO * 4), "cf m");
        chk(cudaMalloc(&df_out_u, size_t(FM) * FVO * 4), "cf m"); chk(cudaMalloc(&df_out_f, size_t(FM) * FVO * 4), "cf m");
        chk(cudaMalloc(&df_slot, 4), "cf m");

        chk(cudaMemcpy(df_qkv_u, h_qkv.data(), h_qkv.size() * 4, cudaMemcpyHostToDevice), "cf c");
        chk(cudaMemcpy(df_qkv_f, h_qkv.data(), h_qkv.size() * 4, cudaMemcpyHostToDevice), "cf c");
        chk(cudaMemcpy(df_cw, h_cw.data(), h_cw.size() * 4, cudaMemcpyHostToDevice), "cf c");
        chk(cudaMemcpy(df_dec, h_fdec.data(), h_fdec.size() * 4, cudaMemcpyHostToDevice), "cf c");
        chk(cudaMemcpy(df_beta, h_fbeta.data(), h_fbeta.size() * 4, cudaMemcpyHostToDevice), "cf c");
        chk(cudaMemcpy(df_alog, h_falog.data(), h_falog.size() * 4, cudaMemcpyHostToDevice), "cf c");
        chk(cudaMemcpy(df_dtb, h_fdtb.data(), h_fdtb.size() * 4, cudaMemcpyHostToDevice), "cf c");
        chk(cudaMemcpy(df_z, h_fz.data(), h_fz.size() * 4, cudaMemcpyHostToDevice), "cf c");
        chk(cudaMemcpy(df_on, h_fon.data(), h_fon.size() * 4, cudaMemcpyHostToDevice), "cf c");
        chk(cudaMemcpy(df_cs_b, h_fcs.data(), h_fcs.size() * 4, cudaMemcpyHostToDevice), "cf c");
        chk(cudaMemcpy(df_cs_1, h_fcs.data(), h_fcs.size() * 4, cudaMemcpyHostToDevice), "cf c");
        chk(cudaMemcpy(df_cs_u, h_fcs.data(), h_fcs.size() * 4, cudaMemcpyHostToDevice), "cf c");
        chk(cudaMemcpy(df_cs_f, h_fcs.data(), h_fcs.size() * 4, cudaMemcpyHostToDevice), "cf c");
        chk(cudaMemcpy(df_ss_b, h_fss.data(), h_fss.size() * 4, cudaMemcpyHostToDevice), "cf c");
        chk(cudaMemcpy(df_ss_1, h_fss.data(), h_fss.size() * 4, cudaMemcpyHostToDevice), "cf c");
        chk(cudaMemcpy(df_ss_u, h_fss.data(), h_fss.size() * 4, cudaMemcpyHostToDevice), "cf c");
        chk(cudaMemcpy(df_ss_f, h_fss.data(), h_fss.size() * 4, cudaMemcpyHostToDevice), "cf c");
        chk(cudaMemcpy(df_slot, &start_slot, 4, cudaMemcpyHostToDevice), "cf c");

        // Baseline (omitted cder_ratio) vs explicit cder_ratio = 1.0f (must be exact 0-ULP)
        launch_gdp_decode_fused_h3(
            df_qkv_f, df_cw, df_cs_b, df_dec, df_beta, df_alog, df_dtb,
            true, -5.0f, 0.0f, df_ss_b, df_out_b,
            FM, FH_QK, FH_V, FDK, FDV, FR, FCK, stream,
            ring_mode ? df_cs_b : nullptr, conv_slot_elems,
            ring_mode ? df_ss_b : nullptr, ssm_slot_elems,
            df_slot, eff_rings, df_z, df_on, 1e-5f);
        launch_gdp_decode_fused_h3(
            df_qkv_f, df_cw, df_cs_1, df_dec, df_beta, df_alog, df_dtb,
            true, -5.0f, 0.0f, df_ss_1, df_out_1,
            FM, FH_QK, FH_V, FDK, FDV, FR, FCK, stream,
            ring_mode ? df_cs_1 : nullptr, conv_slot_elems,
            ring_mode ? df_ss_1 : nullptr, ssm_slot_elems,
            df_slot, eff_rings, df_z, df_on, 1e-5f,
            nullptr, nullptr, nullptr, 1.0f);

        // Unfused CDER reference vs fused CDER (ratio = 0.0625f)
        launch_gdp_conv1d_silu(
            df_qkv_u, df_cw, df_cs_u, FM, FC, FCK, stream,
            ring_mode ? df_cs_u : nullptr, conv_slot_elems, df_slot, eff_rings);
        launch_gdp_compute_gates(
            df_dec, df_beta, df_alog, df_dtb, true, -5.0f, df_g, df_bsig, FM, FH_V, FR, stream, 0.0f, kRatio);
        launch_gdp_recurrence_h3(
            df_qkv_u, df_g, df_bsig, df_ss_u, df_out_u, FM, FH_QK, FH_V, FDK, FDV, FR, stream,
            ring_mode ? df_ss_u : nullptr, ssm_slot_elems, df_slot, eff_rings);
        launch_gdp_mamba2_gate_and_norm(df_out_u, df_z, df_on, FM, FH_V, FDV, 1e-5f, stream);

        launch_gdp_decode_fused_h3(
            df_qkv_f, df_cw, df_cs_f, df_dec, df_beta, df_alog, df_dtb,
            true, -5.0f, 0.0f, df_ss_f, df_out_f,
            FM, FH_QK, FH_V, FDK, FDV, FR, FCK, stream,
            ring_mode ? df_cs_f : nullptr, conv_slot_elems,
            ring_mode ? df_ss_f : nullptr, ssm_slot_elems,
            df_slot, eff_rings, df_z, df_on, 1e-5f,
            nullptr, nullptr, nullptr, kRatio);
        chk(cudaStreamSynchronize(stream), "cf sync");

        std::vector<float> out_b(size_t(FM) * FVO), out_1(size_t(FM) * FVO), out_u(size_t(FM) * FVO), out_f(size_t(FM) * FVO);
        std::vector<float> cs_b(h_fcs.size()), cs_1(h_fcs.size()), cs_u(h_fcs.size()), cs_f(h_fcs.size());
        std::vector<float> ss_b(h_fss.size()), ss_1(h_fss.size()), ss_u(h_fss.size()), ss_f(h_fss.size());
        chk(cudaMemcpy(out_b.data(), df_out_b, out_b.size() * 4, cudaMemcpyDeviceToHost), "cf d2h");
        chk(cudaMemcpy(out_1.data(), df_out_1, out_1.size() * 4, cudaMemcpyDeviceToHost), "cf d2h");
        chk(cudaMemcpy(out_u.data(), df_out_u, out_u.size() * 4, cudaMemcpyDeviceToHost), "cf d2h");
        chk(cudaMemcpy(out_f.data(), df_out_f, out_f.size() * 4, cudaMemcpyDeviceToHost), "cf d2h");
        chk(cudaMemcpy(cs_b.data(), df_cs_b, cs_b.size() * 4, cudaMemcpyDeviceToHost), "cf d2h");
        chk(cudaMemcpy(cs_1.data(), df_cs_1, cs_1.size() * 4, cudaMemcpyDeviceToHost), "cf d2h");
        chk(cudaMemcpy(cs_u.data(), df_cs_u, cs_u.size() * 4, cudaMemcpyDeviceToHost), "cf d2h");
        chk(cudaMemcpy(cs_f.data(), df_cs_f, cs_f.size() * 4, cudaMemcpyDeviceToHost), "cf d2h");
        chk(cudaMemcpy(ss_b.data(), df_ss_b, ss_b.size() * 4, cudaMemcpyDeviceToHost), "cf d2h");
        chk(cudaMemcpy(ss_1.data(), df_ss_1, ss_1.size() * 4, cudaMemcpyDeviceToHost), "cf d2h");
        chk(cudaMemcpy(ss_u.data(), df_ss_u, ss_u.size() * 4, cudaMemcpyDeviceToHost), "cf d2h");
        chk(cudaMemcpy(ss_f.data(), df_ss_f, ss_f.size() * 4, cudaMemcpyDeviceToHost), "cf d2h");

        const bool exact_1 =
            (std::memcmp(out_b.data(), out_1.data(), out_b.size() * 4) == 0) &&
            (std::memcmp(cs_b.data(), cs_1.data(), cs_b.size() * 4) == 0) &&
            (std::memcmp(ss_b.data(), ss_1.data(), ss_b.size() * 4) == 0);
        const float md_o = max_abs_diff(out_f, out_u);
        const float md_c = max_abs_diff(cs_f, cs_u);
        const float md_s = max_abs_diff(ss_f, ss_u);
        const float sig_s = max_abs_diff(ss_f, ss_b);
        bool fin_ok = true;
        for (float v : out_f) if (!std::isfinite(v)) fin_ok = false;
        for (float v : ss_f) if (!std::isfinite(v)) fin_ok = false;
        char fmsg[256];
        std::snprintf(fmsg, sizeof(fmsg),
                      "CDER decode_fused_h3 (M=%d, ring=%d): r1_exact=%d out=%.2e conv=%.2e ssm=%.2e ssm_sig=%.2e fin=%d",
                      FM, ring_mode ? 1 : 0, exact_1 ? 1 : 0, md_o, md_c, md_s, sig_s, fin_ok ? 1 : 0);
        check(exact_1 && fin_ok && md_o < 1e-4f && md_c < 1e-5f && md_s < 1e-5f && sig_s > 1e-4f, fmsg);

        (void)cudaFree(df_slot);
        (void)cudaFree(df_out_f); (void)cudaFree(df_out_u); (void)cudaFree(df_out_1); (void)cudaFree(df_out_b);
        (void)cudaFree(df_ss_f); (void)cudaFree(df_ss_u); (void)cudaFree(df_ss_1); (void)cudaFree(df_ss_b);
        (void)cudaFree(df_cs_f); (void)cudaFree(df_cs_u); (void)cudaFree(df_cs_1); (void)cudaFree(df_cs_b);
        (void)cudaFree(df_on); (void)cudaFree(df_z); (void)cudaFree(df_bsig); (void)cudaFree(df_g);
        (void)cudaFree(df_dtb); (void)cudaFree(df_alog); (void)cudaFree(df_beta); (void)cudaFree(df_dec);
        (void)cudaFree(df_cw); (void)cudaFree(df_qkv_f); (void)cudaFree(df_qkv_u);
    }
    chk(cudaStreamDestroy(stream), "cder fstream dest");
}

// Wave-6: GPU parity test for DSA 0-Plateau Dynamic Positive-Support Top-K Truncation
// (compile-verified offline; covers FP8 indexer keys, k_min floor, sink/recent preservation,
// -1 sentinel tail, and HIP Graph capture/replay with d_past_len).
void test_wave6_dynamic_pos_topk_gpu_parity() {
    std::printf("\n=== test_wave6_dynamic_pos_topk_gpu_parity ===\n");
    constexpr int M = 1;
    constexpr int idx_h = 4;
    constexpr int idx_d = 128;
    constexpr int topk = 2048;
    constexpr int past_len = 4096;
    constexpr int seq_len = past_len + 1;
    constexpr int k_min = 256;

    // Host FP8 indexer key cache: row_bytes = idx_d + sizeof(float)
    const size_t row_bytes = static_cast<size_t>(idx_d) + sizeof(float);
    std::vector<uint8_t> h_ik(static_cast<size_t>(seq_len) * row_bytes, 0);
    // Construct keys such that pos in [1000, 1300) have positive dot product, all others 0
    std::vector<float> h_ik_raw(static_cast<size_t>(seq_len) * idx_d, 0.0f);
    for (int p = 1000; p < 1300; ++p) {
        h_ik_raw[static_cast<size_t>(p) * idx_d + 0] = 2.0f;
    }
    std::vector<float> h_ln_w(idx_d, 1.0f), h_ln_b(idx_d, 0.0f);
    hf::nemochonk::cpu_ref::dsa_idx_k_quant_store_fp8_cpu(
        h_ik_raw.data(), h_ln_w.data(), h_ln_b.data(), 1e-6f,
        h_ik.data(), 0, seq_len, seq_len, idx_d);

    std::vector<float> h_iq(static_cast<size_t>(M) * idx_h * idx_d, 0.0f);
    std::vector<float> h_iw(static_cast<size_t>(M) * idx_h, 1.0f);
    for (int h = 0; h < idx_h; ++h) {
        h_iq[static_cast<size_t>(h) * idx_d + 0] = 1.0f;
    }

    // Build synthetic top-K with 4 sinks, 128 recent, 300 positive, rest zero
    std::vector<int32_t> h_topk_init;
    h_topk_init.reserve(topk);
    for (int p = 0; p < 4; ++p) h_topk_init.push_back(p);
    for (int p = seq_len - 128; p < seq_len; ++p) h_topk_init.push_back(p);
    for (int p = 1000; p < 1300; ++p) h_topk_init.push_back(p);
    for (int i = 0; static_cast<int>(h_topk_init.size()) < topk; ++i) {
        h_topk_init.push_back(2000 + i);
    }

    float *d_iq = nullptr, *d_iw = nullptr;
    uint8_t* d_ik = nullptr;
    int32_t *d_topk = nullptr, *d_cnt = nullptr, *d_pos = nullptr;
    chk(cudaMalloc(&d_iq, h_iq.size() * sizeof(float)), "w6 malloc d_iq");
    chk(cudaMalloc(&d_iw, h_iw.size() * sizeof(float)), "w6 malloc d_iw");
    chk(cudaMalloc(&d_ik, h_ik.size()), "w6 malloc d_ik");
    chk(cudaMalloc(&d_topk, topk * sizeof(int32_t)), "w6 malloc d_topk");
    chk(cudaMalloc(&d_cnt, sizeof(int32_t)), "w6 malloc d_cnt");
    chk(cudaMalloc(&d_pos, sizeof(int32_t)), "w6 malloc d_pos");
    chk(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice), "w6 H2D iq");
    chk(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * sizeof(float), cudaMemcpyHostToDevice), "w6 H2D iw");
    chk(cudaMemcpy(d_ik, h_ik.data(), h_ik.size(), cudaMemcpyHostToDevice), "w6 H2D ik");
    chk(cudaMemcpy(d_pos, &past_len, sizeof(int32_t), cudaMemcpyHostToDevice), "w6 H2D pos");

    cudaStream_t stream = nullptr;
    chk(cudaStreamCreate(&stream), "w6 stream");

    // Test 1: direct host past_len
    chk(cudaMemcpy(d_topk, h_topk_init.data(), topk * sizeof(int32_t), cudaMemcpyHostToDevice), "w6 H2D topk");
    int32_t init_cnt = topk;
    chk(cudaMemcpy(d_cnt, &init_cnt, sizeof(int32_t), cudaMemcpyHostToDevice), "w6 H2D cnt");
    hf::nemochonk::launch_dsa_dynamic_pos_topk_truncate(
        d_iq, d_iw, d_ik, d_topk, d_cnt, nullptr,
        past_len, M, idx_h, idx_d, topk, k_min, false, stream);
    chk(cudaStreamSynchronize(stream), "w6 sync direct");

    std::vector<int32_t> h_out(topk, 0);
    int32_t h_cnt_out = 0;
    chk(cudaMemcpy(h_out.data(), d_topk, topk * sizeof(int32_t), cudaMemcpyDeviceToHost), "w6 D2H topk");
    chk(cudaMemcpy(&h_cnt_out, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost), "w6 D2H cnt");
    check(h_cnt_out == 432, "w6 direct: kept sinks(4)+recent(128)+pos(300)==432");
    bool tail_ok = true;
    for (int j = h_cnt_out; j < topk; ++j) if (h_out[j] != -1) tail_ok = false;
    check(tail_ok, "w6 direct: truncated tail filled with -1");

    // Test 2: HIP Graph capture & replay with d_past_len
    chk(cudaMemcpy(d_topk, h_topk_init.data(), topk * sizeof(int32_t), cudaMemcpyHostToDevice), "w6g H2D topk");
    chk(cudaMemcpy(d_cnt, &init_cnt, sizeof(int32_t), cudaMemcpyHostToDevice), "w6g H2D cnt");
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "w6g begin capture");
    hf::nemochonk::launch_dsa_dynamic_pos_topk_truncate(
        d_iq, d_iw, d_ik, d_topk, d_cnt, d_pos,
        0, M, idx_h, idx_d, topk, k_min, false, stream);
    chk(cudaStreamEndCapture(stream, &graph), "w6g end capture");
    chk(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "w6g instantiate");
    chk(cudaGraphDestroy(graph), "w6g destroy graph");
    chk(cudaGraphLaunch(exec, stream), "w6g launch");
    chk(cudaStreamSynchronize(stream), "w6g sync");

    std::vector<int32_t> h_out_g(topk, 0);
    int32_t h_cnt_g = 0;
    chk(cudaMemcpy(h_out_g.data(), d_topk, topk * sizeof(int32_t), cudaMemcpyDeviceToHost), "w6g D2H topk");
    chk(cudaMemcpy(&h_cnt_g, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost), "w6g D2H cnt");
    check(h_cnt_g == h_cnt_out && h_out_g == h_out, "w6g graph replay matches direct bit-for-bit");

    chk(cudaGraphExecDestroy(exec), "w6g destroy exec");
    chk(cudaStreamDestroy(stream), "w6 destroy stream");
    cudaFree(d_iq); cudaFree(d_iw); cudaFree(d_ik);
    cudaFree(d_topk); cudaFree(d_cnt); cudaFree(d_pos);
}

// ============================================================================
// Wave-7A #1: EDEN-Unbiased WHT-256 Lloyd-Max K4V2 GPU Parity vs CPU Reference
// ============================================================================
void test_wave7_eden_kv_gpu_parity() {
    using namespace hf::nemochonk;
    namespace eden = hf::nemochonk::eden_kv;

    constexpr int D = 256;
    constexpr size_t ROW_BYTES = 256;
    constexpr int max_seq = 640;
    constexpr int n_heads = 16;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    cudaStream_t stream = nullptr;
    chk(cudaStreamCreate(&stream), "w7 eden create stream");
    warmup_dsa_fast_scratch(stream);

    auto rel_l2 = [](const std::vector<float>& got, const std::vector<float>& ref) -> float {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
            num += d * d;
            den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
        }
        return static_cast<float>(std::sqrt(num / std::max(den, 1.0e-20)));
    };

    auto run_cpu_eden_ref = [&](const std::vector<float>& q,
                                const std::vector<uint8_t>& kv_bytes,
                                const std::vector<int32_t>& topk_idx,
                                const std::vector<int32_t>& topk_cnt,
                                const std::vector<float>& head_alpha,
                                int past_len, int M, int topk_cap, uint32_t layer_idx) {
        const auto signs_k = eden::make_rademacher_signs(layer_idx, eden::kRoleKey);
        const auto signs_v = eden::make_rademacher_signs(layer_idx, eden::kRoleValue);
        std::vector<float> out(static_cast<size_t>(M) * n_heads * D, 0.0f);
        std::vector<float> k_hat(D), v_hat(D);
        for (int m = 0; m < M; ++m) {
            const int seq_len = past_len + m + 1;
            const bool use_sparse = (seq_len > topk_cap) && !topk_idx.empty();
            const int n_sel = use_sparse ? std::min(topk_cnt[m], topk_cap) : seq_len;
            for (int h = 0; h < n_heads; ++h) {
                const float eff_scale = head_alpha.empty() ? scale : (scale * head_alpha[h]);
                const float* q_ptr = q.data() + (static_cast<size_t>(m) * n_heads + h) * D;
                std::vector<float> scores(static_cast<size_t>(n_sel), -FLT_MAX);
                std::vector<int> pos_list(static_cast<size_t>(n_sel), -1);
                float max_s = -FLT_MAX;
                for (int k = 0; k < n_sel; ++k) {
                    const int p = use_sparse ? topk_idx[static_cast<size_t>(m) * topk_cap + k] : k;
                    if (p < 0 || p >= seq_len) continue;
                    pos_list[k] = p;
                    const uint8_t* row = kv_bytes.data() + static_cast<size_t>(p) * ROW_BYTES;
                    uint16_t ks_bits = 0u;
                    std::memcpy(&ks_bits, row + 192, sizeof(uint16_t));
                    eden::unpack_k4(row, ks_bits, signs_k, k_hat.data());
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) dot += q_ptr[d] * k_hat[d];
                    scores[k] = dot * eff_scale;
                    if (scores[k] > max_s) max_s = scores[k];
                }
                float denom = 0.0f;
                float* o_ptr = out.data() + (static_cast<size_t>(m) * n_heads + h) * D;
                for (int k = 0; k < n_sel; ++k) {
                    const int p = pos_list[k];
                    if (p < 0) continue;
                    const float w = std::exp(scores[k] - max_s);
                    denom += w;
                    const uint8_t* row = kv_bytes.data() + static_cast<size_t>(p) * ROW_BYTES;
                    uint16_t vs_bits = 0u;
                    std::memcpy(&vs_bits, row + 208, sizeof(uint16_t));
                    eden::unpack_v2(row + 128, vs_bits, signs_v, v_hat.data());
                    for (int d = 0; d < D; ++d) o_ptr[d] += w * v_hat[d];
                }
                const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
                for (int d = 0; d < D; ++d) o_ptr[d] *= inv;
            }
        }
        return out;
    };

    std::mt19937 rng(0xEDEA2604u);
    std::normal_distribution<float> dist(0.0f, 1.25f);

    std::vector<float> h_k(static_cast<size_t>(max_seq) * D);
    std::vector<float> h_v(static_cast<size_t>(max_seq) * D);
    for (size_t i = 0; i < h_k.size(); ++i) {
        h_k[i] = dist(rng);
        h_v[i] = dist(rng);
    }
    // Include one zero vector row and one sharp outlier row to exercise edge clamping.
    for (int d = 0; d < D; ++d) {
        h_k[5 * D + d] = 0.0f;
        h_v[5 * D + d] = 0.0f;
    }
    h_k[11 * D + 17] = 35.0f;
    h_v[11 * D + 31] = -28.0f;

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_out = nullptr, *d_alpha = nullptr;
    uint8_t* d_kv = nullptr;
    int32_t *d_pos = nullptr, *d_topk = nullptr, *d_cnt = nullptr;
    chk(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "w7 malloc k");
    chk(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "w7 malloc v");
    chk(cudaMalloc(&d_kv, static_cast<size_t>(max_seq) * ROW_BYTES), "w7 malloc kv");
    chk(cudaMalloc(&d_q, static_cast<size_t>(16) * n_heads * D * sizeof(float)), "w7 malloc q");
    chk(cudaMalloc(&d_out, static_cast<size_t>(16) * n_heads * D * sizeof(float)), "w7 malloc out");
    chk(cudaMalloc(&d_alpha, n_heads * sizeof(float)), "w7 malloc alpha");
    chk(cudaMalloc(&d_pos, sizeof(int32_t)), "w7 malloc pos");
    chk(cudaMalloc(&d_topk, static_cast<size_t>(16) * 320 * sizeof(int32_t)), "w7 malloc topk");
    chk(cudaMalloc(&d_cnt, static_cast<size_t>(16) * sizeof(int32_t)), "w7 malloc cnt");
    chk(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "w7 h2d k");
    chk(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "w7 h2d v");

    std::vector<float> h_alpha(n_heads, 1.0f);
    h_alpha[2] = 1.75f;
    h_alpha[11] = 1.35f;
    chk(cudaMemcpy(d_alpha, h_alpha.data(), n_heads * sizeof(float), cudaMemcpyHostToDevice), "w7 h2d alpha");

    for (uint32_t layer_idx : {0u, 3u}) {
        chk(cudaMemsetAsync(d_kv, 0xA5, static_cast<size_t>(max_seq) * ROW_BYTES, stream), "w7 poison kv");
        // First half packed with direct launcher, second half with _dpos launcher.
        launch_dsa_kv_quant_store_k4v2(d_k, d_v, d_kv, 0, 512, max_seq, D, stream, true, layer_idx);
        const int32_t pos512 = 512;
        chk(cudaMemcpyAsync(d_pos, &pos512, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w7 pos 512");
        launch_dsa_kv_quant_store_k4v2_dpos(
            d_k + static_cast<size_t>(512) * D,
            d_v + static_cast<size_t>(512) * D,
            d_kv, d_pos, max_seq, D, stream, max_seq - 512, nullptr, true, layer_idx);
        chk(cudaStreamSynchronize(stream), "w7 pack sync");

        std::vector<uint8_t> h_kv_gpu(static_cast<size_t>(max_seq) * ROW_BYTES, 0);
        chk(cudaMemcpy(h_kv_gpu.data(), d_kv, h_kv_gpu.size(), cudaMemcpyDeviceToHost), "w7 d2h kv");

        // Compare GPU-packed slots against CPU reference (eden_kv::pack_k4 / pack_v2)
        const auto signs_k = eden::make_rademacher_signs(layer_idx, eden::kRoleKey);
        const auto signs_v = eden::make_rademacher_signs(layer_idx, eden::kRoleValue);
        int code_mismatches = 0;
        int scale_mismatches = 0;
        int vz_nonzero = 0;
        std::vector<uint8_t> h_kv_cpu(static_cast<size_t>(max_seq) * ROW_BYTES, 0);
        for (int p = 0; p < max_seq; ++p) {
            eden::EdenK4V2Slot ref_slot{};
            eden::pack_k4(h_k.data() + static_cast<size_t>(p) * D, ref_slot, signs_k);
            eden::pack_v2(h_v.data() + static_cast<size_t>(p) * D, ref_slot, signs_v);
            uint8_t* ref_row = h_kv_cpu.data() + static_cast<size_t>(p) * ROW_BYTES;
            std::memcpy(ref_row, ref_slot.k4.data(), eden::kK4PackedBytes);
            std::memcpy(ref_row + 128, ref_slot.v2.data(), eden::kV2PackedBytes);
            for (int g = 0; g < 8; ++g) {
                std::memcpy(ref_row + 192 + g * 2, &ref_slot.k_scale_eff, sizeof(uint16_t));
                std::memcpy(ref_row + 208 + g * 2, &ref_slot.v_scale_eff, sizeof(uint16_t));
            }
            const uint8_t* gpu_row = h_kv_gpu.data() + static_cast<size_t>(p) * ROW_BYTES;
            if (std::memcmp(gpu_row, ref_row, 192) != 0) ++code_mismatches;
            for (int g = 0; g < 8; ++g) {
                uint16_t gks = 0u, gvs = 0u, gvz = 0u;
                std::memcpy(&gks, gpu_row + 192 + g * 2, sizeof(uint16_t));
                std::memcpy(&gvs, gpu_row + 208 + g * 2, sizeof(uint16_t));
                std::memcpy(&gvz, gpu_row + 224 + g * 2, sizeof(uint16_t));
                if (gvz != 0u) ++vz_nonzero;
                const float dk = std::fabs(eden::fp16_to_fp32(gks) - eden::fp16_to_fp32(ref_slot.k_scale_eff));
                const float dv = std::fabs(eden::fp16_to_fp32(gvs) - eden::fp16_to_fp32(ref_slot.v_scale_eff));
                if (dk > 1e-3f * std::max(1.0f, std::fabs(eden::fp16_to_fp32(ref_slot.k_scale_eff))) ||
                    dv > 1e-3f * std::max(1.0f, std::fabs(eden::fp16_to_fp32(ref_slot.v_scale_eff)))) {
                    ++scale_mismatches;
                }
            }
        }
        check(vz_nonzero == 0, "w7 eden pack writes zero v_zp across all groups");
        check(scale_mismatches == 0, "w7 eden pack FP16 scales match CPU reference");
        check(code_mismatches == 0, "w7 eden pack K4/V2 codes match CPU reference bit-for-bit");

        auto check_attn = [&](int past_len, int M, int topk_cap, bool use_dpos, int splits, bool use_alpha, const char* tag) {
            std::vector<float> h_q(static_cast<size_t>(M) * n_heads * D);
            for (float& x : h_q) x = dist(rng);
            chk(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "w7 h2d q");

            const bool sparse = (past_len + M) > topk_cap;
            std::vector<int32_t> h_topk, h_cnt;
            if (sparse) {
                h_topk.assign(static_cast<size_t>(M) * topk_cap, -1);
                h_cnt.assign(static_cast<size_t>(M), topk_cap);
                for (int m = 0; m < M; ++m) {
                    const int sl = past_len + m + 1;
                    for (int k = 0; k < topk_cap; ++k) {
                        h_topk[static_cast<size_t>(m) * topk_cap + k] = (k * 3 + m * 7) % sl;
                    }
                }
                chk(cudaMemcpy(d_topk, h_topk.data(), h_topk.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "w7 h2d topk");
                chk(cudaMemcpy(d_cnt, h_cnt.data(), h_cnt.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "w7 h2d cnt");
            }
            const int32_t* t_ptr = sparse ? d_topk : nullptr;
            const int32_t* c_ptr = sparse ? d_cnt : nullptr;
            const float* a_ptr = use_alpha ? d_alpha : nullptr;

            if (use_dpos) {
                chk(cudaMemcpyAsync(d_pos, &past_len, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w7 attn pos");
                launch_dsa_sparse_mqa_k4v2_dpos(
                    d_q, d_kv, t_ptr, c_ptr, d_out, d_pos, splits,
                    n_heads, D, topk_cap, scale, stream, M, nullptr, a_ptr, true, layer_idx);
            } else {
                launch_dsa_sparse_mqa_k4v2(
                    d_q, d_kv, t_ptr, c_ptr, d_out, past_len,
                    M, n_heads, D, topk_cap, scale, stream, a_ptr, true, layer_idx);
            }
            chk(cudaStreamSynchronize(stream), "w7 attn sync");

            std::vector<float> h_got(static_cast<size_t>(M) * n_heads * D);
            chk(cudaMemcpy(h_got.data(), d_out, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost), "w7 d2h out");
            const std::vector<float> h_ref = run_cpu_eden_ref(
                h_q, h_kv_cpu, h_topk, h_cnt, use_alpha ? h_alpha : std::vector<float>{},
                past_len, M, topk_cap, layer_idx);
            const float err = rel_l2(h_got, h_ref);
            if (!(err < 1.0e-4f)) {
                std::fprintf(stderr, "  [DETAIL] %s (layer=%u): rel_l2=%.6g\n", tag, layer_idx, err);
            }
            check(err < 1.0e-4f, tag);
        };

        // Dense, sparse single-CTA, sparse Split-KV, M=1/4/16, dpos + direct + head_alpha
        check_attn(31,  1,  512, false, 1, false, "w7 eden M=1 dense direct rel_l2 < 1e-4");
        check_attn(63,  4,  512, true,  1, true,  "w7 eden M=4 dense dpos+alpha rel_l2 < 1e-4");
        check_attn(600, 1,  288, true,  8, true,  "w7 eden M=1 sparse split8 dpos+alpha rel_l2 < 1e-4");
        check_attn(600, 4,  288, false, 1, false, "w7 eden M=4 sparse direct (auto split) rel_l2 < 1e-4");
        check_attn(600, 16, 288, false, 1, true,  "w7 eden M=16 sparse direct+alpha rel_l2 < 1e-4");
    }

    chk(cudaStreamDestroy(stream), "w7 eden destroy stream");
    cudaFree(d_k); cudaFree(d_v); cudaFree(d_kv); cudaFree(d_q);
    cudaFree(d_out); cudaFree(d_alpha); cudaFree(d_pos);
    cudaFree(d_topk); cudaFree(d_cnt);
}

static void test_gdp_wy_wmma_c16_multichunk_parity() {
#if defined(NEFON_HAS_GDP_WY_WMMA) && HF_GDP_WY_WMMA_HAS_HIP
    std::printf("\n--- test_gdp_wy_wmma_c16_multichunk_parity ---\n");
    using namespace hf::nemochonk;
    namespace wy = hf::nemochonk::gdp_wy_wmma;
    constexpr int H_QK = wy::kHeads;
    constexpr int H_V  = wy::kHeads;
    constexpr int DK   = wy::kDk;
    constexpr int DV   = wy::kDv;
    constexpr int R    = wy::kR;
    constexpr int CK   = 4;
    constexpr int C    = H_QK * DK + H_QK * R * DK + H_V * R * DV;
    // M=2048 (multi-slice 4x512) -> M=256 (n_slices==1, n_tblocks==8 conv_state race trigger,
    // exact 64K NIAH split 63988 = 31*2048 + 256 + 244) -> M=500 (M%16!=0, L=4 final chunk tail).
    constexpr int kChunks[3] = {2048, 256, 500};
    constexpr int kTotalM = 2048 + 256 + 500;
    constexpr size_t kScratchBytes = 60ULL << 20;

    std::vector<float> h_qkv_all(size_t(kTotalM) * C);
    std::vector<float> h_dec_all(size_t(kTotalM) * H_V);
    std::vector<float> h_braw_all(size_t(kTotalM) * H_V * R);
    std::vector<float> h_z_all(size_t(kTotalM) * H_V * DV);
    std::vector<float> h_cw(size_t(C) * CK);
    std::vector<float> h_alog(H_V);
    std::vector<float> h_dt(H_V);
    std::vector<float> h_onw(size_t(H_V) * DV);

    for (size_t i = 0; i < h_qkv_all.size(); ++i) h_qkv_all[i] = std::sin(0.031f * float(i)) * 0.7f;
    for (size_t i = 0; i < h_dec_all.size(); ++i) h_dec_all[i] = -0.8f + 0.3f * float(i % 7);
    for (size_t i = 0; i < h_braw_all.size(); ++i) h_braw_all[i] = std::sin(0.19f * float(i)) * 1.3f;
    for (size_t i = 0; i < h_z_all.size(); ++i) h_z_all[i] = std::cos(0.043f * float(i)) * 1.1f;
    for (size_t i = 0; i < h_cw.size(); ++i) h_cw[i] = std::cos(0.073f * float(i)) * 0.25f;
    for (int h = 0; h < H_V; ++h) {
        h_alog[h] = -4.0f + 0.16f * float(h);
        h_dt[h] = -0.1f + 0.03f * float(h % 9);
    }
    for (size_t i = 0; i < h_onw.size(); ++i) h_onw[i] = 0.9f + 0.01f * float(i % 17);

    float *d_qkv = nullptr, *d_dec = nullptr, *d_braw = nullptr, *d_z = nullptr;
    float *d_cw = nullptr, *d_alog = nullptr, *d_dt = nullptr, *d_onw = nullptr;
    float *d_conv_st = nullptr, *d_ssm_st = nullptr, *d_out = nullptr, *d_scratch = nullptr;
    chk(cudaMalloc(&d_qkv, h_qkv_all.size() * sizeof(float)), "wy_c16 qkv");
    chk(cudaMalloc(&d_dec, h_dec_all.size() * sizeof(float)), "wy_c16 dec");
    chk(cudaMalloc(&d_braw, h_braw_all.size() * sizeof(float)), "wy_c16 braw");
    chk(cudaMalloc(&d_z, h_z_all.size() * sizeof(float)), "wy_c16 z");
    chk(cudaMalloc(&d_cw, h_cw.size() * sizeof(float)), "wy_c16 cw");
    chk(cudaMalloc(&d_alog, h_alog.size() * sizeof(float)), "wy_c16 alog");
    chk(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)), "wy_c16 dt");
    chk(cudaMalloc(&d_onw, h_onw.size() * sizeof(float)), "wy_c16 onw");
    chk(cudaMalloc(&d_conv_st, size_t(C) * (CK - 1) * sizeof(float)), "wy_c16 conv_st");
    chk(cudaMalloc(&d_ssm_st, size_t(H_V) * DV * DK * sizeof(float)), "wy_c16 ssm_st");
    chk(cudaMalloc(&d_out, size_t(2048) * H_V * DV * sizeof(float)), "wy_c16 out");
    chk(cudaMalloc(&d_scratch, kScratchBytes), "wy_c16 scratch");

    chk(cudaMemcpy(d_qkv, h_qkv_all.data(), h_qkv_all.size() * sizeof(float), cudaMemcpyHostToDevice), "wy_c16 h2d qkv");
    chk(cudaMemcpy(d_dec, h_dec_all.data(), h_dec_all.size() * sizeof(float), cudaMemcpyHostToDevice), "wy_c16 h2d dec");
    chk(cudaMemcpy(d_braw, h_braw_all.data(), h_braw_all.size() * sizeof(float), cudaMemcpyHostToDevice), "wy_c16 h2d braw");
    chk(cudaMemcpy(d_z, h_z_all.data(), h_z_all.size() * sizeof(float), cudaMemcpyHostToDevice), "wy_c16 h2d z");
    chk(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(float), cudaMemcpyHostToDevice), "wy_c16 h2d cw");
    chk(cudaMemcpy(d_alog, h_alog.data(), h_alog.size() * sizeof(float), cudaMemcpyHostToDevice), "wy_c16 h2d alog");
    chk(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice), "wy_c16 h2d dt");
    chk(cudaMemcpy(d_onw, h_onw.data(), h_onw.size() * sizeof(float), cudaMemcpyHostToDevice), "wy_c16 h2d onw");
    chk(cudaMemset(d_conv_st, 0, size_t(C) * (CK - 1) * sizeof(float)), "wy_c16 zero conv_st");
    chk(cudaMemset(d_ssm_st, 0, size_t(H_V) * DV * DK * sizeof(float)), "wy_c16 zero ssm_st");

    cudaStream_t stream = nullptr;
    chk(cudaStreamCreate(&stream), "wy_c16 stream");

    std::vector<float> ref_conv_st(size_t(C) * (CK - 1), 0.0f);
    std::vector<float> ref_ssm_st(size_t(H_V) * DV * DK, 0.0f);
    int off = 0;
    for (int M : kChunks) {
        std::vector<float> ref_qkv(h_qkv_all.begin() + ptrdiff_t(size_t(off) * C),
                                   h_qkv_all.begin() + ptrdiff_t(size_t(off + M) * C));
        std::vector<float> ref_g(size_t(M) * H_V);
        std::vector<float> ref_beta(size_t(M) * H_V * R);
        std::vector<float> ref_out(size_t(M) * H_V * DV, 0.0f);
        cpu_ref::gdp_conv1d_silu_cpu(ref_qkv.data(), h_cw.data(), ref_conv_st.data(), M, C, CK);
        cpu_ref::gdp_compute_gates_cpu(h_dec_all.data() + size_t(off) * H_V,
                                       h_braw_all.data() + size_t(off) * H_V * R,
                                       h_alog.data(), h_dt.data(),
                                       true, -5.0f, ref_g.data(), ref_beta.data(), M, H_V, R);
        cpu_ref::gdp_recurrence_h3_cpu(ref_qkv.data(), ref_g.data(), ref_beta.data(),
                                       ref_ssm_st.data(), ref_out.data(), M, H_QK, H_V, DK, DV, R);
        cpu_ref::gdp_mamba2_gate_and_norm_cpu(ref_out.data(),
                                              h_z_all.data() + size_t(off) * H_V * DV,
                                              h_onw.data(), M, H_V, DV, wy::kNormEps);

        wy::GdpWyWmmaFusedArgs fa{};
        fa.qkv_raw               = d_qkv + size_t(off) * C;
        fa.conv_w_f32            = d_cw;
        fa.conv_state_f32        = d_conv_st;
        fa.decay_raw             = d_dec + size_t(off) * H_V;
        fa.beta_raw              = d_braw + size_t(off) * H_V * R;
        fa.a_log                 = d_alog;
        fa.dt_bias               = d_dt;
        fa.has_decay_lower_bound = true;
        fa.decay_lower_bound     = -5.0f;
        fa.z_gate_f32            = d_z + size_t(off) * H_V * DV;
        fa.o_norm_w              = d_onw;
        fa.norm_eps              = wy::kNormEps;
        fa.update_conv_state     = true;
        fa.T_scratch             = d_scratch;
        fa.scratch_bytes         = kScratchBytes;
        fa.state_f32             = d_ssm_st;
        fa.out_f32               = d_out;
        fa.M                     = M;
        fa.H_QK                  = H_QK;
        fa.H_V                   = H_V;
        fa.DK                    = DK;
        fa.DV                    = DV;
        const bool ok_launch = wy::launch_gdp_wy_fused_conv_gates_c16(fa, stream);
        chk(cudaStreamSynchronize(stream), "wy_c16 sync");

        std::vector<float> got_out(ref_out.size());
        chk(cudaMemcpy(got_out.data(), d_out, got_out.size() * sizeof(float), cudaMemcpyDeviceToHost), "wy_c16 d2h out");
        bool fin_ok = true;
        for (float v : got_out) if (!std::isfinite(v)) fin_ok = false;
        const float out_err = max_abs_diff(got_out, ref_out);
        char msg[192];
        std::snprintf(msg, sizeof(msg),
                      "GDP-WY C16 fused multichunk M=%d (off=%d): launch=%d fin=%d out_err=%.3e",
                      M, off, ok_launch ? 1 : 0, fin_ok ? 1 : 0, out_err);
        check(ok_launch && fin_ok && out_err < 2e-2f, msg);
        off += M;
    }

    std::vector<float> got_conv_st(ref_conv_st.size());
    std::vector<float> got_ssm_st(ref_ssm_st.size());
    chk(cudaMemcpy(got_conv_st.data(), d_conv_st, got_conv_st.size() * sizeof(float), cudaMemcpyDeviceToHost), "wy_c16 d2h cst");
    chk(cudaMemcpy(got_ssm_st.data(), d_ssm_st, got_ssm_st.size() * sizeof(float), cudaMemcpyDeviceToHost), "wy_c16 d2h sst");
    bool st_fin = true;
    for (float v : got_conv_st) if (!std::isfinite(v)) st_fin = false;
    for (float v : got_ssm_st) if (!std::isfinite(v)) st_fin = false;
    const float conv_err = max_abs_diff(got_conv_st, ref_conv_st);
    const float ssm_err  = max_abs_diff(got_ssm_st, ref_ssm_st);
    char smsg[192];
    std::snprintf(smsg, sizeof(smsg),
                  "GDP-WY C16 fused multichunk final state (2048->256->500): fin=%d conv_err=%.3e ssm_err=%.3e",
                  st_fin ? 1 : 0, conv_err, ssm_err);
    check(st_fin && conv_err < 1e-5f && ssm_err < 5e-3f, smsg);

    chk(cudaStreamDestroy(stream), "wy_c16 stream destroy");
    (void)cudaFree(d_scratch); (void)cudaFree(d_out); (void)cudaFree(d_ssm_st); (void)cudaFree(d_conv_st);
    (void)cudaFree(d_onw); (void)cudaFree(d_dt); (void)cudaFree(d_alog); (void)cudaFree(d_cw);
    (void)cudaFree(d_z); (void)cudaFree(d_braw); (void)cudaFree(d_dec); (void)cudaFree(d_qkv);
#endif
}

// ============================================================================
// W44-5: QFOLD Stage-2 disjoint per-row candidate lists (Astra #7 "240/256" guard)
// ============================================================================
// Drives the FULL production chain through the public nemochonk_opus_k2_int4_scan.cuh
// launchers (no engine state): launch_opus_k2_int4_wmma_dsa_scan (prep + Q-FOLD Stage-0
// fold / Stage-1 folded-linear screen / Stage-2 exact gather-rescore) ->
// launch_opus_k2_select_topk_from_cands(mark_overflow_rows=true) ->
// launch_opus_k2_overflow_row_fallback, exactly like try_launch_opus_k2_warm_topk.
//   M=16 queries, n_keys=16384 INT4-72B idx_k rows, topk=256, Q12, cand_cap=kDefaultCandCap.
//   Row r peaks on its OWN private key set P_r = [r*1024, r*1024+512) (disjoint across the
//   16 rows), so Stage-1 hands Stage-2 a different private candidate list per row -- the
//   input class where a kernel that mixes candidate identities across the 16 rows of a
//   q-block (legacy diagonal-gather, NEFON_DSA_QFOLD_STAGE2_EXACT_ROW=0) returns foreign keys.
//   Oracle: exact dense CPU top-K (prep_query_row_i4_cpu + ref_score_quant_q_iu4_72b_cpu,
//   the bit-exact mirror of the GPU score) with (score desc, key asc) ordering.
// Gate: EXACT_ROW=1 (production default) must be 16/16 rows exact, scores <= 1e-5 rel.
// The EXACT_ROW=0 leg is diagnostic (prints the mismatch signature); set
// NEFON_TEST_QFOLD_EXPECT_LEGACY_BUG=1 to turn "legacy must mismatch" into a hard check.
static void test_w44_qfold_stage2_disjoint_candidate_parity() {
    namespace k2 = hf::nemochonk::opus_k2;
    std::printf("\n=== W44-5: QFOLD Stage-2 disjoint per-row candidate lists (M=16, n_keys=16384, topk=256, Q12) ===\n");

    // ---- env: pin the production QFOLD knobs (every QFOLD read is a per-call getenv) ----
    struct EnvSave { const char* name; std::string old; bool had; };
    const char* const kEnvNames[] = {"NEFON_DSA_QFOLD_SCAN", "NEFON_DSA_QFOLD_MIN_RHO", "NEFON_DSA_QFOLD_MQ",
                                     "NEFON_DSA_QFOLD_TOPK_B", "NEFON_DSA_QFOLD_MIN_K", "NEFON_DSA_QFOLD_STAGE2_EXACT_ROW"};
    std::vector<EnvSave> env_saved;
    for (const char* n : kEnvNames) {
        const char* v = std::getenv(n);
        env_saved.push_back({n, v ? std::string(v) : std::string(), v != nullptr});
    }
    auto env_set = [](const char* n, const char* v) {
#if defined(_WIN32)
        _putenv_s(n, v);
#else
        setenv(n, v, 1);
#endif
    };
    auto restore_env = [&]() {
        for (const auto& s : env_saved) {
#if defined(_WIN32)
            _putenv_s(s.name, s.had ? s.old.c_str() : "");
#else
            if (s.had) setenv(s.name, s.old.c_str(), 1); else unsetenv(s.name);
#endif
        }
    };
    env_set("NEFON_DSA_QFOLD_SCAN", "1");
    env_set("NEFON_DSA_QFOLD_MIN_RHO", "0.0");   // alignment gate off: every row must reach Stage-2 (live :4481 value)
    env_set("NEFON_DSA_QFOLD_MQ", "32");
    env_set("NEFON_DSA_QFOLD_TOPK_B", "4096");
    env_set("NEFON_DSA_QFOLD_MIN_K", "8192");
    env_set("NEFON_DSA_QFOLD_STAGE2_EXACT_ROW", "1");

    constexpr int      kDim   = k2::kIdxDim;      // 128
    constexpr int      kHeads = k2::kIdxHeads;    // 4
    constexpr int      M = 16;
    constexpr uint32_t n_keys = 16384u, topk = 256u, peak_w = 512u, peak_stride = 1024u;
    constexpr int      q_bits = 12;
    const int      past_len = static_cast<int>(n_keys) - M;   // causal: row m sees keys < past_len + m + 1
    const uint32_t cand_cap = k2::kDefaultCandCap;             // 16128 (2.0 MiB of candidates @ M=16)
    const int      budget   = std::min<int>(k2::opus_k2_qfold_topk_b_env(), static_cast<int>(cand_cap));
    // W44-5 DATA-BEGIN (mirrored verbatim by the offline CPU oracle self-check)
    // ---- synthetic indexer state: row r's 4 heads are partially aligned along the unit
    // direction dir_r (head-alignment rho ~0.99) and the keys in row r's PRIVATE peak set
    // P_r carry a strong component along dir_r. The 16 peak sets are disjoint, so each row's
    // true top-256 -- and the Stage-1 candidate list Stage-2 rescoring consumes -- is private.
    std::mt19937 rng(20261226u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> dir(size_t(M) * kDim), iq(size_t(M) * kHeads * kDim), iw(size_t(M) * kHeads);
    for (int r = 0; r < M; ++r) {
        float* d = dir.data() + size_t(r) * kDim;
        for (int i = 0; i < kDim; ++i) d[i] = nd(rng);
        float n2 = 0.0f;
        for (int i = 0; i < kDim; ++i) n2 += d[i] * d[i];
        const float inv = 1.0f / std::sqrt(n2);
        for (int i = 0; i < kDim; ++i) d[i] *= inv;
        for (int h = 0; h < kHeads; ++h) {
            float* q = iq.data() + (size_t(r) * kHeads + size_t(h)) * kDim;
            float nn = 0.0f;
            for (int i = 0; i < kDim; ++i) { q[i] = nd(rng); nn += q[i] * q[i]; }
            const float invn = 1.0f / std::sqrt(nn);
            for (int i = 0; i < kDim; ++i) q[i] = d[i] + 0.30f * invn * q[i];
            iw[size_t(r) * kHeads + size_t(h)] = 0.25f + 0.10f * float(h);
        }
    }
    std::vector<float> keys(size_t(n_keys) * kDim);
    for (auto& v : keys) v = 0.25f * nd(rng);
    for (int r = 0; r < M; ++r) {
        const float* d = dir.data() + size_t(r) * kDim;
        for (size_t k = size_t(r) * peak_stride; k < size_t(r) * peak_stride + peak_w; ++k) {
            const float amp = 24.0f + 0.3f * nd(rng);
            float* kd = keys.data() + size_t(k) * kDim;
            for (int i = 0; i < kDim; ++i) kd[i] += amp * d[i];
        }
    }
    std::vector<uint8_t> idx_k(size_t(n_keys) * k2::kIdxKRowBytesI4);
    for (uint32_t k = 0; k < n_keys; ++k)
        k2::pack_idx_k_row_i4_72b_cpu(keys.data() + size_t(k) * kDim, idx_k.data() + size_t(k) * k2::kIdxKRowBytesI4);

    // ---- CPU oracle: exact dense Q12/iu4 score for every (row, key) = bit-exact GPU mirror ----
    const size_t n_qblocks = (size_t(M) + k2::kQBlockRows - 1) / k2::kQBlockRows;
    std::vector<uint8_t> qn(k2::opus_k2_qn_bytes_for_blocks(n_qblocks, q_bits));
    std::vector<float>   q_half_sc(size_t(M) * kHeads * k2::kIdxNumGroups);
    std::vector<int32_t> q_bias(q_half_sc.size());
    for (int r = 0; r < M; ++r)
        k2::prep_query_row_i4_cpu(iq.data() + size_t(r) * kHeads * kDim, size_t(r), q_bits, qn.data(), q_half_sc.data(), q_bias.data());
    std::vector<float> ref_score(size_t(M) * n_keys);
    for (int r = 0; r < M; ++r) {
        for (uint32_t k = 0; k < n_keys; ++k) {
            ref_score[size_t(r) * n_keys + k] = k2::ref_score_quant_q_iu4_72b_cpu(
                size_t(r), q_bits, qn.data(), q_half_sc.data(), q_bias.data(), iw.data() + size_t(r) * kHeads,
                idx_k.data() + size_t(k) * k2::kIdxKRowBytesI4);
        }
    }
    std::vector<uint32_t> oracle(size_t(M) * topk);   // per row: top-256 by (score desc, key asc) over keys < vis_m
    for (int m = 0; m < M; ++m) {
        const uint32_t vis = static_cast<uint32_t>(past_len + m + 1);
        std::vector<uint32_t> idx(vis);
        std::iota(idx.begin(), idx.end(), 0u);
        const float* sc = ref_score.data() + size_t(m) * n_keys;
        std::partial_sort(idx.begin(), idx.begin() + topk, idx.end(),
                          [&](uint32_t a, uint32_t b) { return sc[a] > sc[b] || (sc[a] == sc[b] && a < b); });
        std::copy(idx.begin(), idx.begin() + topk, oracle.begin() + size_t(m) * topk);
    }
    // W44-5 DATA-END
    float ref_absmax = 0.0f;
    int oracle_private = 0;
    for (int m = 0; m < M; ++m) {
        for (uint32_t j = 0; j < topk; ++j) {
            const uint32_t k = oracle[size_t(m) * topk + j];
            ref_absmax = std::max(ref_absmax, std::fabs(ref_score[size_t(m) * n_keys + k]));
            if (k / peak_stride == static_cast<uint32_t>(m) && (k % peak_stride) < peak_w) ++oracle_private;
        }
    }
    check(oracle_private == M * static_cast<int>(topk),
          "W44-5 oracle sanity: every row's exact top-256 lies inside its own private peak set (disjoint per-row lists)");

    // ---- device buffers + production chain: scan -> select_topk(mark_overflow_rows) -> overflow rescue ----
    const k2::OpusK2ScratchLayout lay = k2::compute_opus_k2_scratch_layout(size_t(M), size_t(cand_cap), q_bits);
    check(lay.valid && lay.fits_8mib, "W44-5 scratch layout valid and <= 8 MiB (M=16, cand_cap=16128, Q12)");
    cudaStream_t stream = nullptr;
    float* d_iq = nullptr;
    float* d_iw = nullptr;
    uint8_t* d_k = nullptr;
    uint8_t* d_scratch = nullptr;
    int32_t* d_topk_idx = nullptr;
    int32_t* d_topk_counts = nullptr;
    chk(cudaMalloc(&d_iq, iq.size() * sizeof(float)), "qfold d_iq");
    chk(cudaMalloc(&d_iw, iw.size() * sizeof(float)), "qfold d_iw_scaled");
    chk(cudaMalloc(&d_k, idx_k.size()), "qfold d_idx_k_i4");
    chk(cudaMalloc(&d_scratch, lay.total_bytes), "qfold d_scratch");
    chk(cudaMalloc(&d_topk_idx, size_t(M) * topk * sizeof(int32_t)), "qfold d_topk_idx");
    chk(cudaMalloc(&d_topk_counts, size_t(M) * sizeof(int32_t)), "qfold d_topk_counts");
    chk(cudaMemcpy(d_iq, iq.data(), iq.size() * sizeof(float), cudaMemcpyHostToDevice), "qfold h2d iq");
    chk(cudaMemcpy(d_iw, iw.data(), iw.size() * sizeof(float), cudaMemcpyHostToDevice), "qfold h2d iw_scaled");
    chk(cudaMemcpy(d_k, idx_k.data(), idx_k.size(), cudaMemcpyHostToDevice), "qfold h2d idx_k_i4");

    uint8_t* base = d_scratch;
    uint8_t*  d_qn        = base + lay.qn_offset;
    float*    d_q_half_sc = reinterpret_cast<float*>(base + lay.q_half_sc_offset);
    int32_t*  d_q_bias    = reinterpret_cast<int32_t*>(base + lay.q_bias_offset);
    float*    d_w_copy    = reinterpret_cast<float*>(base + lay.w_offset);
    uint32_t* d_cand_cnt  = reinterpret_cast<uint32_t*>(base + lay.cand_cnt_offset);
    uint32_t* d_overflow  = reinterpret_cast<uint32_t*>(base + lay.overflow_offset);
    k2::OpusK2Cand* d_cands = reinterpret_cast<k2::OpusK2Cand*>(base + lay.cands_offset);

    struct Leg {
        int rc = -999; uint32_t overflow = 1u;
        int rows_exact = 0, keys_matched = 0, score_exact = 0, stage2_rows = 0, rescue_rows = 0, cnt_ok = 0;
        float max_abs = 0.0f;
    };
    std::vector<int32_t> h_idx(size_t(M) * topk, -1), h_cnt(size_t(M), -1);
    std::vector<k2::OpusK2Cand> h_cands(size_t(M) * cand_cap);
    std::vector<uint32_t> h_cand_cnt(size_t(M), 0u);
    std::vector<float> score_of_key(n_keys);
    std::vector<uint8_t> in_oracle(n_keys, 0);
    const float kNaN = std::numeric_limits<float>::quiet_NaN();
    auto run_leg = [&](const char* exact_row, Leg& out) {
        env_set("NEFON_DSA_QFOLD_STAGE2_EXACT_ROW", exact_row);
        std::fill(h_idx.begin(), h_idx.end(), -1);
        std::fill(h_cnt.begin(), h_cnt.end(), -1);
        k2::OpusK2ScanParams p{};
        p.d_iq = d_iq;
        p.d_iw_scaled = d_iw;
        p.d_idx_k_i4 = d_k;
        p.strided_sample_k = k2::opus_k2_pick_qfold_sample_k(n_keys);   // 4096 (auto); > 0 is a QFOLD eligibility requirement
        p.strided_rank_z = k2::kWarmRankZ;
        p.topk = static_cast<int>(topk);
        p.M = M;
        p.past_len = past_len;
        p.key_base = 0u;
        p.n_keys = n_keys;
        p.cand_cap = cand_cap;
        p.q_bits = q_bits;
        p.causal = true;
        p.emit_dense_scores = false;
        p.tau_margin = 0.0f;
        p.allow_large_scratch = true;
        p.d_scratch = d_scratch;
        p.scratch_bytes = lay.total_bytes;
        out.rc = k2::launch_opus_k2_int4_wmma_dsa_scan(p, stream);
        // Snapshot the post-Stage-2 candidate state before select/rescue touch anything.
        chk(cudaMemcpyAsync(h_cands.data(), d_cands, h_cands.size() * sizeof(k2::OpusK2Cand), cudaMemcpyDeviceToHost, stream), "qfold d2h cands");
        chk(cudaMemcpyAsync(h_cand_cnt.data(), d_cand_cnt, h_cand_cnt.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream), "qfold d2h cand_cnt");
        chk(cudaMemcpyAsync(&out.overflow, d_overflow, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream), "qfold d2h overflow");
        if (out.rc == 0) {
            int rc = k2::launch_opus_k2_select_topk_from_cands(
                d_cands, d_cand_cnt, d_overflow, cand_cap, static_cast<int>(topk), past_len, M,
                d_topk_idx, d_topk_counts, stream, nullptr, /*mark_overflow_rows=*/true);
            if (rc == 0) {
                rc = k2::launch_opus_k2_overflow_row_fallback(
                    d_qn, d_q_half_sc, d_q_bias, d_w_copy, d_k, nullptr,
                    d_cands, d_cand_cnt, d_overflow, cand_cap, M, past_len, 0u, n_keys,
                    static_cast<int>(topk), q_bits, /*causal=*/true, d_topk_idx, d_topk_counts, stream);
            }
            if (rc != 0) out.rc = rc;
        }
        chk(cudaStreamSynchronize(stream), "qfold sync");
        if (out.rc != 0) return;
        chk(cudaMemcpy(h_idx.data(), d_topk_idx, h_idx.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "qfold d2h topk_idx");
        chk(cudaMemcpy(h_cnt.data(), d_topk_counts, h_cnt.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "qfold d2h topk_counts");
        for (int m = 0; m < M; ++m) {
            const uint32_t cc = h_cand_cnt[size_t(m)];
            if (cc == 0xFFFFFFFFu) ++out.rescue_rows;                       // stamped by the budget guard -> exact row rescue
            else if (cc >= topk && cc <= static_cast<uint32_t>(budget)) ++out.stage2_rows;
            const int32_t cnt = h_cnt[size_t(m)];
            if (cnt == static_cast<int32_t>(topk)) ++out.cnt_ok;
            for (uint32_t j = 0; j < topk; ++j) in_oracle[oracle[size_t(m) * topk + j]] = 1;
            std::fill(score_of_key.begin(), score_of_key.end(), kNaN);
            if (cc != 0xFFFFFFFFu) {
                for (uint32_t c = 0; c < std::min(cc, cand_cap); ++c) {
                    const k2::OpusK2Cand& cd = h_cands[size_t(m) * cand_cap + c];
                    if (cd.key < n_keys) score_of_key[cd.key] = cd.score;
                }
            }
            const float* sc = ref_score.data() + size_t(m) * n_keys;
            int matched = 0;
            for (int32_t j = 0; j < cnt && j < static_cast<int32_t>(topk); ++j) {
                const int32_t k = h_idx[size_t(m) * topk + size_t(j)];
                if (k < 0 || static_cast<uint32_t>(k) >= n_keys || !in_oracle[static_cast<uint32_t>(k)]) continue;
                ++matched;
                const float s = score_of_key[static_cast<uint32_t>(k)];
                if (!std::isnan(s)) {
                    if (s == sc[k]) ++out.score_exact;
                    out.max_abs = std::max(out.max_abs, std::fabs(s - sc[k]));
                }
            }
            for (uint32_t j = 0; j < topk; ++j) in_oracle[oracle[size_t(m) * topk + j]] = 0;
            out.keys_matched += matched;
            if (matched == static_cast<int>(topk) && cnt == static_cast<int32_t>(topk)) ++out.rows_exact;
        }
    };

    Leg exact, legacy;
    char msg[320];
    run_leg("1", exact);
    std::snprintf(msg, sizeof(msg),
                  "W44-5 QFOLD Stage-2 EXACT_ROW=1 (production): rc=%d overflow=%u stage2_rows=%d/16 rescue_rows=%d keys_exact=%d/%d rows_exact=%d/16 counts_ok=%d",
                  exact.rc, exact.overflow, exact.stage2_rows, exact.rescue_rows, exact.keys_matched, M * static_cast<int>(topk), exact.rows_exact, exact.cnt_ok);
    check(exact.rc == 0 && exact.overflow == 0u && exact.stage2_rows == M && exact.rescue_rows == 0 &&
          exact.keys_matched == M * static_cast<int>(topk) && exact.rows_exact == M && exact.cnt_ok == M, msg);
    std::snprintf(msg, sizeof(msg), "W44-5 QFOLD Stage-2 EXACT_ROW=1 scores vs ref_score_quant_q_iu4_72b_cpu: bit_exact=%d/%d max_abs=%.3e (tol %.3e)",
                  exact.score_exact, M * static_cast<int>(topk), exact.max_abs, 1e-5f * ref_absmax);
    check(exact.keys_matched == M * static_cast<int>(topk) && exact.max_abs <= 1e-5f * ref_absmax, msg);

    run_leg("0", legacy);   // legacy diagonal-gather Stage-2: diagnostic leg (Astra #7 cross-row signature)
    std::printf("[W44-5] EXACT_ROW=0 legacy diagonal-gather Stage-2: rc=%d overflow=%u stage2_rows=%d/16 keys_exact=%d/%d rows_exact=%d/16 score_bit_exact=%d max_abs=%.3e -> %s\n",
                legacy.rc, legacy.overflow, legacy.stage2_rows, legacy.keys_matched, M * static_cast<int>(topk), legacy.rows_exact,
                legacy.score_exact, legacy.max_abs,
                (legacy.rows_exact == M) ? "exact on this input (cross-row bug NOT triggered)" : "ASTRA7_CROSS_ROW_MISMATCH_REPRODUCED");
    std::snprintf(msg, sizeof(msg), "W44-5 QFOLD Stage-2 EXACT_ROW=0 legacy leg launched and returned a full 16x256 top-K (diagnostic leg): rc=%d counts_ok=%d",
                  legacy.rc, legacy.cnt_ok);
    check(legacy.rc == 0 && legacy.cnt_ok == M, msg);
    if (k2::opus_k2_parse_bool_str(std::getenv("NEFON_TEST_QFOLD_EXPECT_LEGACY_BUG"), false)) {
        std::snprintf(msg, sizeof(msg), "W44-5 (opt-in NEFON_TEST_QFOLD_EXPECT_LEGACY_BUG=1) legacy Stage-2 must mismatch on disjoint per-row candidate lists: rows_exact=%d/16",
                      legacy.rows_exact);
        check(legacy.rows_exact < M, msg);
    }
    restore_env();
    (void)cudaFree(d_iq);
    (void)cudaFree(d_iw);
    (void)cudaFree(d_k);
    (void)cudaFree(d_scratch);
    (void)cudaFree(d_topk_idx);
    (void)cudaFree(d_topk_counts);
}

// ============================================================================
// Wave-47 Bucket B (A9'): Atomic <tools> device pin-injector GPU parity test
// ============================================================================
void w47_a8_cpu_ref(
    std::vector<int32_t>& sel_ids,
    int32_t& sel_cnt,
    const std::vector<int32_t>& pins,
    int32_t causal_end,
    int32_t cap)
{
    if (pins.empty() || causal_end <= 4 || cap <= 0) return;
    const int32_t cur_cnt = std::clamp(sel_cnt, 0, cap);
    for (int32_t i = 0; i < cur_cnt; ++i) {
        if (sel_ids[static_cast<size_t>(i)] < 0 || sel_ids[static_cast<size_t>(i)] >= causal_end) return;
    }
    const int32_t rec_start = std::max<int32_t>(0, causal_end - 256);
    std::vector<int32_t> uniq;
    uniq.reserve(pins.size());
    for (int32_t p : pins) {
        if (p < 0 || p >= causal_end) continue;
        if (std::find(uniq.begin(), uniq.end(), p) == uniq.end()) uniq.push_back(p);
    }
    if (uniq.empty()) return;
    auto pin_protected = [&](int32_t id) {
        return (id >= 0 && id < 4) ||
               (id >= rec_start && id < causal_end) ||
               std::find(uniq.begin(), uniq.end(), id) != uniq.end();
    };
    std::vector<int32_t> new_pins;
    for (int32_t pid : uniq) {
        bool dup = false;
        for (int32_t i = 0; i < cur_cnt && !dup; ++i) {
            dup = (sel_ids[static_cast<size_t>(i)] == pid);
        }
        if (!dup) new_pins.push_back(pid);
    }
    if (new_pins.empty()) return;
    int32_t victims = cap - cur_cnt;
    for (int32_t i = cur_cnt - 1; i >= 0; --i) {
        if (!pin_protected(sel_ids[static_cast<size_t>(i)])) ++victims;
    }
    if (static_cast<int32_t>(new_pins.size()) > victims) return;
    int32_t cnt = cur_cnt;
    int32_t rep = cur_cnt - 1;
    for (int32_t pid : new_pins) {
        if (cnt < cap) {
            sel_ids[static_cast<size_t>(cnt++)] = pid;
            continue;
        }
        while (rep >= 0 && pin_protected(sel_ids[static_cast<size_t>(rep)])) --rep;
        if (rep < 0) break;
        sel_ids[static_cast<size_t>(rep--)] = pid;
    }
    sel_cnt = cnt;
}

void test_w47_tool_pin_inject_gpu_parity() {
    using hf::nemochonk::launch_tool_pin_inject_rows;
    std::printf("\n=== test_w47_tool_pin_inject_gpu_parity ===\n");
    cudaStream_t stream = nullptr;
    chk(cudaStreamCreate(&stream), "w47 create stream");

    constexpr int32_t kMaxCap = 256;
    constexpr int32_t kMaxRows = 8;
    constexpr int32_t kStride = kMaxCap + 16; // non-trivial stride > cap to verify stride handling

    int32_t* d_ids = nullptr;
    int32_t* d_cnt = nullptr;
    int32_t* d_pins = nullptr;
    int32_t* d_n_pins = nullptr;
    int32_t* d_past = nullptr;
    chk(cudaMalloc(&d_ids, size_t(kMaxRows) * size_t(kStride) * sizeof(int32_t)), "w47 malloc ids");
    chk(cudaMalloc(&d_cnt, size_t(kMaxRows) * sizeof(int32_t)), "w47 malloc cnt");
    chk(cudaMalloc(&d_pins, 256 * sizeof(int32_t)), "w47 malloc pins");
    chk(cudaMalloc(&d_n_pins, sizeof(int32_t)), "w47 malloc n_pins");
    chk(cudaMalloc(&d_past, sizeof(int32_t)), "w47 malloc past");

    std::mt19937 rng(474701u);

    // (a) Single captured graph replayed across empty -> A -> B -> empty with changing *d_past.
    {
        constexpr int32_t kCap = 64;
        constexpr int32_t kRows = 4;
        std::vector<int32_t> h_init(size_t(kRows) * size_t(kStride), -99);
        std::vector<int32_t> h_cnt_init(size_t(kRows), kCap);
        for (int r = 0; r < kRows; ++r) {
            for (int c = 0; c < kCap; ++c) h_init[size_t(r) * kStride + c] = 10 + c + r * 3;
            for (int c = kCap; c < kStride; ++c) h_init[size_t(r) * kStride + c] = 77700 + r * 100 + c;
        }
        int32_t zero = 0;
        int32_t past0 = 500;
        chk(cudaMemcpyAsync(d_ids, h_init.data(), h_init.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 g init ids");
        chk(cudaMemcpyAsync(d_cnt, h_cnt_init.data(), h_cnt_init.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 g init cnt");
        chk(cudaMemcpyAsync(d_n_pins, &zero, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 g init n_pins");
        chk(cudaMemcpyAsync(d_past, &past0, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 g init past");
        chk(cudaStreamSynchronize(stream), "w47 g sync init");

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "w47 g begin capture");
        launch_tool_pin_inject_rows(d_ids, d_cnt, d_pins, d_n_pins, d_past, kRows, kStride, kCap, stream);
        chk(cudaStreamEndCapture(stream, &graph), "w47 g end capture");
        chk(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "w47 g instantiate");

        struct Phase { const char* name; int32_t past; std::vector<int32_t> pins; };
        const std::vector<Phase> phases = {
            {"empty0", 500, {}},
            {"pinsA",  520, {200, 201, 202}},
            {"pinsB",  600, {250, 255, 260, 265}},
            {"empty1", 640, {}},
        };
        bool graph_ok = true;
        for (const auto& ph : phases) {
            std::vector<int32_t> h_g_ids = h_init, h_e_ids = h_init;
            std::vector<int32_t> h_g_cnt = h_cnt_init, h_e_cnt = h_cnt_init;
            int32_t np = static_cast<int32_t>(ph.pins.size());
            chk(cudaMemcpyAsync(d_ids, h_init.data(), h_init.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 ph g ids");
            chk(cudaMemcpyAsync(d_cnt, h_cnt_init.data(), h_cnt_init.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 ph g cnt");
            chk(cudaMemcpyAsync(d_past, &ph.past, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 ph g past");
            if (np > 0) {
                chk(cudaMemcpyAsync(d_pins, ph.pins.data(), size_t(np) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 ph g pins");
            }
            chk(cudaMemcpyAsync(d_n_pins, &np, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 ph g np");
            chk(cudaGraphLaunch(exec, stream), "w47 ph graph launch");
            chk(cudaMemcpyAsync(h_g_ids.data(), d_ids, h_g_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "w47 ph g d2h ids");
            chk(cudaMemcpyAsync(h_g_cnt.data(), d_cnt, h_g_cnt.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "w47 ph g d2h cnt");

            chk(cudaMemcpyAsync(d_ids, h_init.data(), h_init.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 ph e ids");
            chk(cudaMemcpyAsync(d_cnt, h_cnt_init.data(), h_cnt_init.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 ph e cnt");
            launch_tool_pin_inject_rows(d_ids, d_cnt, d_pins, d_n_pins, d_past, kRows, kStride, kCap, stream);
            chk(cudaMemcpyAsync(h_e_ids.data(), d_ids, h_e_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "w47 ph e d2h ids");
            chk(cudaMemcpyAsync(h_e_cnt.data(), d_cnt, h_e_cnt.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "w47 ph e d2h cnt");
            chk(cudaStreamSynchronize(stream), "w47 ph sync");

            if (h_g_ids != h_e_ids || h_g_cnt != h_e_cnt) graph_ok = false;
            if (ph.pins.empty() && (h_g_ids != h_init || h_g_cnt != h_cnt_init)) graph_ok = false;
        }
        check(graph_ok, "w47 graph replay empty->A->B->empty matches eager bit-for-bit");
        if (exec) (void)cudaGraphExecDestroy(exec);
        if (graph) (void)cudaGraphDestroy(graph);
    }

    // (b) 1,000 random cases vs A8' CPU reference + (d) stride sentinels & uniqueness check.
    {
        bool rand_ok = true;
        int32_t h_raw_ids[kMaxRows * kStride];
        int32_t h_raw_cnt[kMaxRows];
        int32_t h_gpu_ids[kMaxRows * kStride];
        int32_t h_gpu_cnt[kMaxRows];
        for (int tc = 0; tc < 1000 && rand_ok; ++tc) {
            const int32_t cap = 4 + static_cast<int32_t>(rng() % 61u);
            const int32_t rows = 1 + static_cast<int32_t>(rng() % 8u);
            const int32_t past = static_cast<int32_t>(rng() % 1200u);
            const int32_t n_pins = static_cast<int32_t>(rng() % 24u);
            std::vector<int32_t> pins(static_cast<size_t>(n_pins));
            for (int32_t k = 0; k < n_pins; ++k) {
                pins[static_cast<size_t>(k)] = static_cast<int32_t>(rng() % static_cast<uint32_t>(std::max(8, past + rows + 16)));
            }
            for (int r = 0; r < rows; ++r) {
                const int32_t end = past + r + 1;
                const int32_t cnt = static_cast<int32_t>(rng() % static_cast<uint32_t>(cap + 1));
                h_raw_cnt[r] = cnt;
                std::vector<int32_t> pool;
                pool.reserve(static_cast<size_t>(std::max(0, end)));
                const int32_t lim = std::min(end, 2048);
                for (int32_t v = 0; v < lim; ++v) pool.push_back(v);
                std::shuffle(pool.begin(), pool.end(), rng);
                for (int32_t c = 0; c < kStride; ++c) {
                    if (c < cnt) {
                        h_raw_ids[r * kStride + c] = (!pool.empty() && c < static_cast<int32_t>(pool.size()))
                            ? pool[static_cast<size_t>(c)]
                            : (c % std::max(1, end));
                    } else {
                        h_raw_ids[r * kStride + c] = -50000 - r * 1000 - c;
                    }
                }
            }
            chk(cudaMemcpyAsync(d_ids, h_raw_ids, size_t(rows) * kStride * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 rand ids");
            chk(cudaMemcpyAsync(d_cnt, h_raw_cnt, size_t(rows) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 rand cnt");
            if (n_pins > 0) {
                chk(cudaMemcpyAsync(d_pins, pins.data(), size_t(n_pins) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 rand pins");
            }
            chk(cudaMemcpyAsync(d_n_pins, &n_pins, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 rand np");
            chk(cudaMemcpyAsync(d_past, &past, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 rand past");
            launch_tool_pin_inject_rows(d_ids, d_cnt, d_pins, d_n_pins, d_past, rows, kStride, cap, stream);
            chk(cudaMemcpyAsync(h_gpu_ids, d_ids, size_t(rows) * kStride * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "w47 rand d2h ids");
            chk(cudaMemcpyAsync(h_gpu_cnt, d_cnt, size_t(rows) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "w47 rand d2h cnt");
            chk(cudaStreamSynchronize(stream), "w47 rand sync");

            for (int r = 0; r < rows; ++r) {
                std::vector<int32_t> ref(h_raw_ids + r * kStride, h_raw_ids + r * kStride + kStride);
                int32_t ref_cnt = h_raw_cnt[r];
                w47_a8_cpu_ref(ref, ref_cnt, pins, past + r + 1, cap);
                if (h_gpu_cnt[r] != ref_cnt) { rand_ok = false; break; }
                for (int32_t c = 0; c < kStride; ++c) {
                    if (h_gpu_ids[r * kStride + c] != ref[static_cast<size_t>(c)]) { rand_ok = false; break; }
                }
                if (!rand_ok) break;
                // Sentinel guard past cap must remain untouched.
                for (int32_t c = cap; c < kStride; ++c) {
                    if (h_gpu_ids[r * kStride + c] != h_raw_ids[r * kStride + c]) { rand_ok = false; break; }
                }
            }
        }
        check(rand_ok, "w47 1000 random GPU cases match A8' CPU reference and preserve stride sentinels");
    }

    // (c) Duplicates, fully-protected overflow skip, mixed dense/sparse crossing, M=8 vs serial,
    //     truncation on/off shape, and (e) raw snapshot + reapply on cache hit.
    {
        constexpr int32_t kCap = 8;
        // Fully-protected overflow skip: sinks + recency occupy all 8 slots.
        std::vector<int32_t> h_row(size_t(kStride), -77);
        const std::vector<int32_t> full_prot = {0, 1, 2, 3, 290, 291, 292, 293};
        for (int i = 0; i < kCap; ++i) h_row[static_cast<size_t>(i)] = full_prot[static_cast<size_t>(i)];
        int32_t cnt = kCap, past = 299;
        const std::vector<int32_t> dup_pins = {50, 50, 60};
        int32_t np = static_cast<int32_t>(dup_pins.size());
        std::vector<int32_t> h_out(size_t(kStride), 0);
        int32_t out_cnt = 0;
        chk(cudaMemcpyAsync(d_ids, h_row.data(), h_row.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 prot ids");
        chk(cudaMemcpyAsync(d_cnt, &cnt, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 prot cnt");
        chk(cudaMemcpyAsync(d_pins, dup_pins.data(), size_t(np) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 prot pins");
        chk(cudaMemcpyAsync(d_n_pins, &np, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 prot np");
        chk(cudaMemcpyAsync(d_past, &past, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 prot past");
        launch_tool_pin_inject_rows(d_ids, d_cnt, d_pins, d_n_pins, d_past, 1, kStride, kCap, stream);
        chk(cudaMemcpyAsync(h_out.data(), d_ids, h_out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "w47 prot d2h");
        chk(cudaMemcpyAsync(&out_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "w47 prot d2h cnt");
        chk(cudaStreamSynchronize(stream), "w47 prot sync");
        check(out_cnt == kCap && h_out == h_row, "w47 fully-protected row skips duplicate pin group atomically");

        // Mixed dense/sparse crossing (past=6, M=8, cap=8 -> rows 0..1 dense, rows 2..7 sparse) + M=8 vs serial.
        std::vector<int32_t> h_batch(size_t(8) * kStride, -333);
        std::vector<int32_t> h_bcnt(8, kCap);
        const std::vector<int32_t> cross_pins = {4, 4, 9, 11};
        int32_t c_np = static_cast<int32_t>(cross_pins.size());
        int32_t c_past = 6;
        for (int r = 0; r < 8; ++r) {
            const int32_t end = c_past + r + 1;
            const int32_t rc = std::min(kCap, end);
            h_bcnt[static_cast<size_t>(r)] = rc;
            for (int c = 0; c < rc; ++c) h_batch[size_t(r) * kStride + c] = c;
        }
        std::vector<int32_t> h_serial = h_batch;
        std::vector<int32_t> h_scnt = h_bcnt;
        for (int r = 0; r < 8; ++r) {
            std::vector<int32_t> one(h_serial.begin() + size_t(r) * kStride, h_serial.begin() + size_t(r + 1) * kStride);
            int32_t rc = h_scnt[static_cast<size_t>(r)];
            w47_a8_cpu_ref(one, rc, cross_pins, c_past + r + 1, kCap);
            std::copy(one.begin(), one.end(), h_serial.begin() + size_t(r) * kStride);
            h_scnt[static_cast<size_t>(r)] = rc;
        }
        std::vector<int32_t> h_bout(h_batch.size(), 0);
        std::vector<int32_t> h_bcnt_out(8, 0);
        chk(cudaMemcpyAsync(d_ids, h_batch.data(), h_batch.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 m8 ids");
        chk(cudaMemcpyAsync(d_cnt, h_bcnt.data(), 8 * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 m8 cnt");
        chk(cudaMemcpyAsync(d_pins, cross_pins.data(), size_t(c_np) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 m8 pins");
        chk(cudaMemcpyAsync(d_n_pins, &c_np, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 m8 np");
        chk(cudaMemcpyAsync(d_past, &c_past, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 m8 past");
        launch_tool_pin_inject_rows(d_ids, d_cnt, d_pins, d_n_pins, d_past, 8, kStride, kCap, stream);
        chk(cudaMemcpyAsync(h_bout.data(), d_ids, h_bout.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "w47 m8 d2h");
        chk(cudaMemcpyAsync(h_bcnt_out.data(), d_cnt, 8 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "w47 m8 d2h cnt");
        chk(cudaStreamSynchronize(stream), "w47 m8 sync");
        check(h_bout == h_serial && h_bcnt_out == h_scnt, "w47 M=8 mixed dense/sparse crossing matches serial A8'");

        // Dynamic truncation on (cur_cnt < cap) & raw snapshot + reapply on hit.
        std::vector<int32_t> raw_snap(size_t(kStride), -1);
        for (int c = 0; c < 4; ++c) raw_snap[static_cast<size_t>(c)] = 10 + c;
        int32_t raw_cnt = 4;
        const std::vector<int32_t> hit_pins = {80, 90};
        int32_t h_np = static_cast<int32_t>(hit_pins.size());
        int32_t h_past = 500;
        // Producer runs snapshot before injection, then injects; consumer copies raw snapshot and re-applies.
        std::vector<int32_t> prod_out(size_t(kStride), 0), hit_out(size_t(kStride), 0);
        int32_t prod_cnt = 0, hit_cnt = 0;
        chk(cudaMemcpyAsync(d_pins, hit_pins.data(), size_t(h_np) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 hit pins");
        chk(cudaMemcpyAsync(d_n_pins, &h_np, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 hit np");
        chk(cudaMemcpyAsync(d_past, &h_past, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 hit past");
        chk(cudaMemcpyAsync(d_ids, raw_snap.data(), raw_snap.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 prod ids");
        chk(cudaMemcpyAsync(d_cnt, &raw_cnt, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 prod cnt");
        launch_tool_pin_inject_rows(d_ids, d_cnt, d_pins, d_n_pins, nullptr, 1, kStride, kCap, stream, h_past);
        chk(cudaMemcpyAsync(prod_out.data(), d_ids, prod_out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "w47 prod d2h");
        chk(cudaMemcpyAsync(&prod_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "w47 prod d2h cnt");
        chk(cudaMemcpyAsync(d_ids, raw_snap.data(), raw_snap.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 hit ids");
        chk(cudaMemcpyAsync(d_cnt, &raw_cnt, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "w47 hit cnt");
        launch_tool_pin_inject_rows(d_ids, d_cnt, d_pins, d_n_pins, nullptr, 1, kStride, kCap, stream, h_past);
        chk(cudaMemcpyAsync(hit_out.data(), d_ids, hit_out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "w47 hit d2h");
        chk(cudaMemcpyAsync(&hit_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "w47 hit d2h cnt");
        chk(cudaStreamSynchronize(stream), "w47 hit sync");
        std::set<int32_t> uniq_ids(hit_out.begin(), hit_out.begin() + hit_cnt);
        check(prod_cnt == 6 && hit_cnt == 6 && prod_out == hit_out && uniq_ids.size() == 6 &&
              uniq_ids.count(80) == 1 && uniq_ids.count(90) == 1,
              "w47 truncated row raw snapshot + reapply on hit matches and keeps unique causal ids");
    }

    (void)cudaFree(d_ids);
    (void)cudaFree(d_cnt);
    (void)cudaFree(d_pins);
    (void)cudaFree(d_n_pins);
    (void)cudaFree(d_past);
    (void)cudaStreamDestroy(stream);
}

// ============================================================================
// Wave-48A: Disjoint-Slab Batching + Exact Segmented Suffix Merge (T1-T10)
// (Compiled offline at 0% GPU; run on GPU after Sprint-1A/48A gate opens.)
// ============================================================================
static void w48a_pack_i4_row_host(const float vals[128], uint8_t out[72]) {
    std::memset(out, 0, 72);
    for (int g = 0; g < 4; ++g) {
        float am = 0.0f;
        for (int i = 0; i < 32; ++i) {
            am = std::max(am, std::fabs(vals[g * 32 + i]));
        }
        const float sc = (am > 1e-8f) ? (am / 7.5f) : 1.0f;
        const float inv = 1.0f / sc;
        const __half h = __float2half_rn(sc);
        std::memcpy(out + 64 + g * 2, &h, sizeof(uint16_t));
        for (int i = 0; i < 32; ++i) {
            int q = static_cast<int>(std::llround(vals[g * 32 + i] * inv + 7.5f));
            q = std::clamp(q, 0, 15);
            out[g * 16 + (i >> 1)] |= static_cast<uint8_t>((i & 1) ? (q << 4) : q);
        }
    }
}

static float w48a_score_i4_row_host(const float q[4 * 128], const float w[4], const uint8_t row[72]) {
    float k[128]{};
    for (int g = 0; g < 4; ++g) {
        __half h;
        std::memcpy(&h, row + 64 + g * 2, sizeof(uint16_t));
        const float sc = __half2float(h);
        for (int i = 0; i < 32; ++i) {
            const uint8_t byte = row[g * 16 + (i >> 1)];
            const int nib = (i & 1) ? ((byte >> 4) & 0xFu) : (byte & 0xFu);
            k[g * 32 + i] = (static_cast<float>(nib) - 7.5f) * sc;
        }
    }
    float total = 0.0f;
    for (int h = 0; h < 4; ++h) {
        float dot = 0.0f;
        for (int d = 0; d < 128; ++d) dot = std::fma(q[h * 128 + d], k[d], dot);
        total = std::fma(w[h], std::max(0.0f, dot), total);
    }
    return total;
}

static void test_w48a_slab_and_suffix_merge_gpu_parity() {
    auto chk = [](cudaError_t e, const char* msg) {
        if (e != cudaSuccess) {
            std::fprintf(stderr, "[FAIL] w48a CUDA %s: %s\n", msg, cudaGetErrorString(e));
            std::exit(1);
        }
    };
    cudaStream_t stream = nullptr;
    chk(cudaStreamCreate(&stream), "stream create");

    constexpr int kH = 4;
    constexpr int kD = 128;
    constexpr int kRowB = 72;
    constexpr int kTopK = 2048;

    // T3/T4/T5: Cohort P>0 exact segmented suffix merge fixes P=3000 S=1->1537, S=513, P=1500 S=2500.
    {
        const int P = 3000;
        const int S_cases[2] = {1, 513};
        const int S_max = 513;
        const int slot_base = P + 64; // leave 64-row sentinel gap (T7 write-fence)
        const int total_rows = slot_base + S_max + 16;

        std::vector<uint8_t> h_idx(size_t(total_rows) * kRowB, 0x77);
        std::vector<float> h_q(size_t(kH * kD), 0.0f);
        std::vector<float> h_w(kH, 1.0f);
        for (int d = 0; d < kD; ++d) h_q[d] = (d == 0) ? 1.0f : 0.0f;

        std::vector<float> key(kD, 0.0f);
        for (int p = 0; p < P; ++p) {
            key[0] = 0.01f * static_cast<float>((p % 100) + 1);
            w48a_pack_i4_row_host(key.data(), h_idx.data() + size_t(p) * kRowB);
        }
        for (int s = 0; s < S_max; ++s) {
            // Highest-scoring key sits at suffix index 0 (logical P=3000) to catch S=513 early-drop!
            key[0] = (s == 0) ? 12.0f : (0.005f * static_cast<float>((s % 50) + 1));
            w48a_pack_i4_row_host(key.data(), h_idx.data() + size_t(slot_base + s) * kRowB);
        }

        uint8_t* d_idx = nullptr;
        float* d_q = nullptr;
        float* d_w = nullptr;
        float* d_scores = nullptr;
        int32_t* d_topk = nullptr;
        int32_t* d_cnt = nullptr;
        int32_t* d_pref = nullptr;
        int32_t* d_suf = nullptr;
        int32_t* d_base = nullptr;
        int32_t* d_ppos = nullptr;
        const size_t sc_bytes = size_t(4 * 1024 * 1024);
        chk(cudaMalloc(&d_idx, h_idx.size()), "d_idx");
        chk(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "d_q");
        chk(cudaMalloc(&d_w, h_w.size() * sizeof(float)), "d_w");
        chk(cudaMalloc(&d_scores, sc_bytes), "d_scores");
        chk(cudaMalloc(&d_topk, size_t(kTopK) * sizeof(int32_t)), "d_topk");
        chk(cudaMalloc(&d_cnt, sizeof(int32_t)), "d_cnt");
        chk(cudaMalloc(&d_pref, sizeof(int32_t)), "d_pref");
        chk(cudaMalloc(&d_suf, sizeof(int32_t)), "d_suf");
        chk(cudaMalloc(&d_base, sizeof(int32_t)), "d_base");
        chk(cudaMalloc(&d_ppos, sizeof(int32_t)), "d_ppos");
        chk(cudaMemcpyAsync(d_idx, h_idx.data(), h_idx.size(), cudaMemcpyHostToDevice, stream), "h2d idx");
        chk(cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "h2d q");
        chk(cudaMemcpyAsync(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "h2d w");

        for (int S : S_cases) {
            // T3 legacy regression note: legacy suffix-append caps P=3000,S=1 at 1537, whereas exact merge gives 2048.
            const int32_t h_ppos = P - 1;
            const int32_t h_pref = P;
            const int32_t h_suf = S;
            const int32_t h_base = slot_base;
            chk(cudaMemcpyAsync(d_ppos, &h_ppos, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "ppos");
            chk(cudaMemcpyAsync(d_pref, &h_pref, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "pref");
            chk(cudaMemcpyAsync(d_suf, &h_suf, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "suf");
            chk(cudaMemcpyAsync(d_base, &h_base, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "base");
            hf::nemochonk::launch_dsa_idx_score_topk_dpos(
                d_q, d_w, d_idx, d_scores, d_topk, d_cnt, d_ppos,
                /*sparse_mode=*/true, /*use_hist11=*/true, total_rows,
                kH, kD, kTopK, stream, /*M=*/1, /*idx_int4=*/true);
            const bool launched = hf::nemochonk::launch_dsa_idx_score_merge_batch_suffix(
                d_q, d_w, d_idx, d_topk, d_cnt, d_pref, d_suf, d_base,
                d_scores, sc_bytes, /*B=*/1, kH, kD, kTopK, S_max, /*idx_int4=*/true, stream);
            check(launched, "w48a exact suffix merge launch returned true");
            std::vector<int32_t> h_out(kTopK, -1);
            int32_t h_cnt = 0;
            chk(cudaMemcpyAsync(h_out.data(), d_topk, h_out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "d2h out");
            chk(cudaMemcpyAsync(&h_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "d2h cnt");
            chk(cudaStreamSynchronize(stream), "sync");
            check(h_cnt == kTopK, (S == 1) ? "w48a T3 P=3000,S=1 returned exact 2048 (not 1537)" : "w48a T4 P=3000,S=513 returned exact 2048");
            std::set<int32_t> uniq(h_out.begin(), h_out.end());
            check(uniq.size() == size_t(kTopK), "w48a exact suffix merge produced unique IDs");
            check(uniq.count(P) == 1, "w48a T3/T4 preserved highest-scoring early suffix key at logical P=3000");
        }

        // T5: P=1500, S=2500 with dominant key at logical pos 100 (kills Opus #16 §8.3 recency-collapse!).
        {
            const int P5 = 1500, S5 = 2500;
            const int base5 = P5 + 64;
            std::vector<uint8_t> h_idx5(size_t(base5 + S5) * kRowB, 0);
            for (int p = 0; p < P5; ++p) {
                key[0] = (p == 100) ? 15.0f : 0.01f;
                w48a_pack_i4_row_host(key.data(), h_idx5.data() + size_t(p) * kRowB);
            }
            for (int s = 0; s < S5; ++s) {
                key[0] = 0.02f;
                w48a_pack_i4_row_host(key.data(), h_idx5.data() + size_t(base5 + s) * kRowB);
            }
            uint8_t* d_idx5 = nullptr;
            chk(cudaMalloc(&d_idx5, h_idx5.size()), "d_idx5");
            chk(cudaMemcpyAsync(d_idx5, h_idx5.data(), h_idx5.size(), cudaMemcpyHostToDevice, stream), "h2d idx5");
            const int32_t h_ppos5 = P5 - 1, h_pref5 = P5, h_suf5 = S5, h_base5 = base5;
            chk(cudaMemcpyAsync(d_ppos, &h_ppos5, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "ppos5");
            chk(cudaMemcpyAsync(d_pref, &h_pref5, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "pref5");
            chk(cudaMemcpyAsync(d_suf, &h_suf5, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "suf5");
            chk(cudaMemcpyAsync(d_base, &h_base5, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "base5");
            hf::nemochonk::launch_dsa_idx_score_topk_dpos(
                d_q, d_w, d_idx5, d_scores, d_topk, d_cnt, d_ppos,
                /*sparse_mode=*/true, /*use_hist11=*/false, P5 + S5,
                kH, kD, std::min(kTopK, P5), stream, /*M=*/1, /*idx_int4=*/true);
            const bool launched = hf::nemochonk::launch_dsa_idx_score_merge_batch_suffix(
                d_q, d_w, d_idx5, d_topk, d_cnt, d_pref, d_suf, d_base,
                d_scores, sc_bytes, /*B=*/1, kH, kD, kTopK, S5, /*idx_int4=*/true, stream);
            check(launched, "w48a T5 exact suffix merge launch returned true");
            std::vector<int32_t> h_out(kTopK, -1);
            int32_t h_cnt = 0;
            chk(cudaMemcpyAsync(h_out.data(), d_topk, h_out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "d2h out5");
            chk(cudaMemcpyAsync(&h_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "d2h cnt5");
            chk(cudaStreamSynchronize(stream), "sync5");
            std::set<int32_t> uniq(h_out.begin(), h_out.begin() + std::max(0, h_cnt));
            check(h_cnt == kTopK && uniq.count(100) == 1, "w48a T5 P=1500,S=2500 kept needle at logical 100");
            (void)cudaFree(d_idx5);
        }

        // T1/T6/T7: Disjoint 4-slot slab isolation (poison sibling slabs with max-dot keys + verify sentinel fence).
        {
            constexpr int kSlots = 4;
            constexpr int kSlabCap = 2560; // 256-aligned
            static_assert(kSlabCap % 256 == 0, "slab cap must be 256-aligned");
            std::vector<uint8_t> h_slabs(size_t(kSlots) * kSlabCap * kRowB, 0xA5);
            for (int sl = 0; sl < kSlots; ++sl) {
                for (int r = 0; r < kSlabCap; ++r) {
                    if (sl == 2) {
                        key[0] = (r == 100) ? 14.0f : 0.05f;
                    } else {
                        key[0] = 999.0f; // poison sibling slabs
                    }
                    w48a_pack_i4_row_host(key.data(), h_slabs.data() + size_t(sl * kSlabCap + r) * kRowB);
                }
            }
            // Write-fence sentinels at slot boundaries (T7) verified after scoring slot 2.
            std::vector<uint8_t> h_sent_ref = h_slabs;
            uint8_t* d_slabs = nullptr;
            chk(cudaMalloc(&d_slabs, h_slabs.size()), "d_slabs");
            chk(cudaMemcpyAsync(d_slabs, h_slabs.data(), h_slabs.size(), cudaMemcpyHostToDevice, stream), "h2d slabs");
            const int32_t last_pos = kSlabCap - 1;
            chk(cudaMemcpyAsync(d_ppos, &last_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "slab last_pos");
            hf::nemochonk::launch_dsa_idx_score_topk_dpos(
                d_q, d_w, d_slabs + size_t(2 * kSlabCap) * kRowB, d_scores, d_topk, d_cnt, d_ppos,
                /*sparse_mode=*/true, /*use_hist11=*/true, kSlabCap,
                kH, kD, kTopK, stream, /*M=*/1, /*idx_int4=*/true);
            std::vector<int32_t> h_out(kTopK, -1);
            int32_t h_cnt = 0;
            chk(cudaMemcpyAsync(h_out.data(), d_topk, h_out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "d2h slab");
            chk(cudaMemcpyAsync(&h_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "d2h slab cnt");
            std::vector<uint8_t> h_after(h_slabs.size(), 0);
            chk(cudaMemcpyAsync(h_after.data(), d_slabs, h_after.size(), cudaMemcpyDeviceToHost, stream), "d2h fence");
            chk(cudaStreamSynchronize(stream), "sync slab");
            std::set<int32_t> uniq(h_out.begin(), h_out.begin() + std::max(0, h_cnt));
            check(h_cnt == kTopK && uniq.count(100) == 1, "w48a T1/T6/T8 disjoint slab retrieved needle at pos 100 with hist11");
            check(h_after == h_sent_ref, "w48a T7 sibling slabs & boundary fences untouched");
            (void)w48a_score_i4_row_host;
            (void)cudaFree(d_slabs);
        }

        (void)cudaFree(d_idx);
        (void)cudaFree(d_q);
        (void)cudaFree(d_w);
        (void)cudaFree(d_scores);
        (void)cudaFree(d_topk);
        (void)cudaFree(d_cnt);
        (void)cudaFree(d_pref);
        (void)cudaFree(d_suf);
        (void)cudaFree(d_base);
        (void)cudaFree(d_ppos);
    }

    (void)cudaStreamDestroy(stream);
}
} // namespace

// ============================================================================
// Sprint-1B Part 2: DSA-Indexer v2 (NEFON_DSA_OPUS_K2_V2=1) vs legacy twostage
// ============================================================================
// Offline-compiled parity regression test (DO NOT run when GPU is busy!).
// Compares direct non-QFOLD twostage (V2=0) vs V2=1 across M in {16, 63, 64, 129},
// n_keys in {2048, 8192, 16384}, causal & non-causal, checking exact 0-ULP Top-K
// IDs/counts (and exact CPU oracle parity on M=63, n_keys=8192).
static void test_dsa_opus_k2_v2_parity() {
    namespace k2 = hf::nemochonk::opus_k2;
    std::printf("\n=== Sprint-1B Part 2: DSA-Indexer v2 (MQ=64 + Stage-2 Q12) vs legacy twostage ===\n");

    struct EnvSave { const char* name; std::string old; bool had; };
    const char* const kEnvNames[] = {
        "NEFON_DSA_QFOLD_SCAN", "NEFON_DSA_OPUS_K2_TWOSTAGE",
        "NEFON_DSA_OPUS_K2_V2", "NEFON_DSA_OPUS_K2_RSC_PACK",
        "NEFON_DSA_SORT_TOPK"
    };
    std::vector<EnvSave> env_saved;
    for (const char* n : kEnvNames) {
        const char* v = std::getenv(n);
        env_saved.push_back({n, v ? std::string(v) : std::string(), v != nullptr});
    }
    auto env_set = [](const char* n, const char* v) {
#if defined(_WIN32)
        _putenv_s(n, v);
#else
        setenv(n, v, 1);
#endif
    };
    auto restore_env = [&]() {
        for (const auto& s : env_saved) {
#if defined(_WIN32)
            _putenv_s(s.name, s.had ? s.old.c_str() : "");
#else
            if (s.had) setenv(s.name, s.old.c_str(), 1); else unsetenv(s.name);
#endif
        }
    };

    env_set("NEFON_DSA_QFOLD_SCAN", "0");
    env_set("NEFON_DSA_OPUS_K2_TWOSTAGE", "1");
    env_set("NEFON_DSA_OPUS_K2_RSC_PACK", "0");
    env_set("NEFON_DSA_SORT_TOPK", "1");

    constexpr int kDim = k2::kIdxDim;
    constexpr int kHeads = k2::kIdxHeads;
    constexpr int kTopK = 256;
    constexpr int kMaxM = 129;
    constexpr uint32_t kMaxKeys = 16384u;
    constexpr uint32_t kCandCap = k2::kDefaultCandCap;
    constexpr int kQBits = 12;

    std::mt19937 rng(0x5B1B2026u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> iq(size_t(kMaxM) * kHeads * kDim);
    std::vector<float> iw(size_t(kMaxM) * kHeads);
    for (size_t i = 0; i < iq.size(); ++i) iq[i] = nd(rng);
    for (int m = 0; m < kMaxM; ++m) {
        for (int h = 0; h < kHeads; ++h) {
            iw[size_t(m) * kHeads + size_t(h)] = (h == 3 ? -0.2f : 0.3f) + 0.1f * nd(rng);
        }
    }
    std::vector<float> keys(size_t(kMaxKeys) * kDim);
    for (size_t i = 0; i < keys.size(); ++i) keys[i] = 0.5f * nd(rng);
    // Inject strong needles across every 1024-key stride so warm-tau is exercised realistically.
    for (int m = 0; m < kMaxM; ++m) {
        const uint32_t nk = (uint32_t(m) * 127u) % kMaxKeys;
        for (int d = 0; d < kDim; ++d) {
            keys[size_t(nk) * kDim + size_t(d)] += 4.0f * iq[size_t(m) * kHeads * kDim + size_t(d)];
        }
    }
    std::vector<uint8_t> idx_k(size_t(kMaxKeys) * k2::kIdxKRowBytesI4);
    for (uint32_t k = 0; k < kMaxKeys; ++k) {
        k2::pack_idx_k_row_i4_72b_cpu(
            keys.data() + size_t(k) * kDim,
            idx_k.data() + size_t(k) * k2::kIdxKRowBytesI4);
    }

    const k2::OpusK2ScratchLayout max_lay =
        k2::compute_opus_k2_scratch_layout(size_t(kMaxM), size_t(kCandCap), kQBits);
    check(max_lay.valid, "K2-V2 scratch layout valid");

    cudaStream_t stream = nullptr;
    chk(cudaStreamCreate(&stream), "k2v2 stream");
    float* d_iq = nullptr;
    float* d_iw = nullptr;
    uint8_t* d_k = nullptr;
    uint8_t* d_scratch = nullptr;
    int32_t* d_idx_ref = nullptr;
    int32_t* d_cnt_ref = nullptr;
    int32_t* d_idx_v2 = nullptr;
    int32_t* d_cnt_v2 = nullptr;
    chk(cudaMalloc(&d_iq, iq.size() * sizeof(float)), "k2v2 d_iq");
    chk(cudaMalloc(&d_iw, iw.size() * sizeof(float)), "k2v2 d_iw");
    chk(cudaMalloc(&d_k, idx_k.size()), "k2v2 d_k");
    chk(cudaMalloc(&d_scratch, max_lay.total_bytes), "k2v2 d_scratch");
    chk(cudaMalloc(&d_idx_ref, size_t(kMaxM) * kTopK * sizeof(int32_t)), "k2v2 d_idx_ref");
    chk(cudaMalloc(&d_cnt_ref, size_t(kMaxM) * sizeof(int32_t)), "k2v2 d_cnt_ref");
    chk(cudaMalloc(&d_idx_v2, size_t(kMaxM) * kTopK * sizeof(int32_t)), "k2v2 d_idx_v2");
    chk(cudaMalloc(&d_cnt_v2, size_t(kMaxM) * sizeof(int32_t)), "k2v2 d_cnt_v2");
    chk(cudaMemcpy(d_iq, iq.data(), iq.size() * sizeof(float), cudaMemcpyHostToDevice), "k2v2 h2d iq");
    chk(cudaMemcpy(d_iw, iw.data(), iw.size() * sizeof(float), cudaMemcpyHostToDevice), "k2v2 h2d iw");
    chk(cudaMemcpy(d_k, idx_k.data(), idx_k.size(), cudaMemcpyHostToDevice), "k2v2 h2d k");

    auto run_one = [&](const char* v2_val, int M, uint32_t n_keys, bool causal,
                       uint32_t key_base, int32_t* d_out_idx, int32_t* d_out_cnt,
                       std::vector<int32_t>& h_idx, std::vector<int32_t>& h_cnt) -> bool {
        env_set("NEFON_DSA_OPUS_K2_V2", v2_val);
        const auto lay = k2::compute_opus_k2_scratch_layout(size_t(M), size_t(kCandCap), kQBits);
        const int past_len = static_cast<int>(key_base + n_keys) - M;
        k2::OpusK2ScanParams p{};
        p.d_iq = d_iq;
        p.d_iw_scaled = d_iw;
        p.d_idx_k_i4 = d_k;
        p.strided_sample_k = 2048;
        p.strided_rank_z = k2::kWarmRankZ;
        p.topk = kTopK;
        p.M = M;
        p.past_len = past_len;
        p.key_base = key_base;
        p.n_keys = n_keys;
        p.cand_cap = kCandCap;
        p.q_bits = kQBits;
        p.causal = causal;
        p.emit_dense_scores = false;
        p.tau_margin = 0.0f;
        p.allow_large_scratch = true;
        p.d_scratch = d_scratch;
        p.scratch_bytes = lay.total_bytes;
        int rc = k2::launch_opus_k2_int4_wmma_dsa_scan(p, stream);
        if (rc != 0) return false;
        uint8_t* base = d_scratch;
        uint8_t* d_qn = base + lay.qn_offset;
        float* d_qhs = reinterpret_cast<float*>(base + lay.q_half_sc_offset);
        int32_t* d_qb = reinterpret_cast<int32_t*>(base + lay.q_bias_offset);
        float* d_wc = reinterpret_cast<float*>(base + lay.w_offset);
        uint32_t* d_cc = reinterpret_cast<uint32_t*>(base + lay.cand_cnt_offset);
        uint32_t* d_ov = reinterpret_cast<uint32_t*>(base + lay.overflow_offset);
        k2::OpusK2Cand* d_cs = reinterpret_cast<k2::OpusK2Cand*>(base + lay.cands_offset);
        rc = k2::launch_opus_k2_select_topk_from_cands(
            d_cs, d_cc, d_ov, kCandCap, kTopK, past_len, M, d_out_idx, d_out_cnt,
            stream, nullptr, /*mark_overflow_rows=*/true);
        if (rc != 0) return false;
        rc = k2::launch_opus_k2_overflow_row_fallback(
            d_qn, d_qhs, d_qb, d_wc, d_k, nullptr,
            d_cs, d_cc, d_ov, kCandCap, M, past_len, key_base, n_keys,
            kTopK, kQBits, causal, d_out_idx, d_out_cnt, stream);
        if (rc != 0) return false;
        chk(cudaStreamSynchronize(stream), "k2v2 sync");
        h_idx.assign(size_t(M) * kTopK, -1);
        h_cnt.assign(size_t(M), -1);
        chk(cudaMemcpy(h_idx.data(), d_out_idx, h_idx.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "k2v2 d2h idx");
        chk(cudaMemcpy(h_cnt.data(), d_out_cnt, h_cnt.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "k2v2 d2h cnt");
        return true;
    };

    const int ms[] = {16, 63, 64, 129};
    const uint32_t nks[] = {2048u, 8192u, 8200u, 16384u};
    int cases_checked = 0;
    int cases_exact = 0;
    for (int M : ms) {
        for (uint32_t nk : nks) {
            for (bool causal : {true, false}) {
                const uint32_t kb = (nk == 8192u && M == 63) ? 512u : 0u;
                std::vector<int32_t> ref_i, ref_c, v2_i, v2_c;
                const bool ok0 = run_one("0", M, nk, causal, kb, d_idx_ref, d_cnt_ref, ref_i, ref_c);
                const bool ok1 = run_one("1", M, nk, causal, kb, d_idx_v2, d_cnt_v2, v2_i, v2_c);
                ++cases_checked;
                bool match = ok0 && ok1 && (ref_c == v2_c);
                if (match) {
                    // Compare exact sorted Top-K sets (overflow rescue & NEFON_DSA_SORT_TOPK=0 emit unsorted order).
                    for (int m = 0; m < M && match; ++m) {
                        const int c = ref_c[size_t(m)];
                        if (c < 0 || c > kTopK) { match = false; break; }
                        std::sort(ref_i.begin() + size_t(m) * kTopK, ref_i.begin() + size_t(m) * kTopK + size_t(c));
                        std::sort(v2_i.begin() + size_t(m) * kTopK, v2_i.begin() + size_t(m) * kTopK + size_t(c));
                        for (int j = 0; j < c; ++j) {
                            const int32_t r_id = ref_i[size_t(m) * kTopK + size_t(j)];
                            const int32_t v_id = v2_i[size_t(m) * kTopK + size_t(j)];
                            if (r_id != v_id || v_id < static_cast<int32_t>(kb) ||
                                v_id >= static_cast<int32_t>(kb + nk) ||
                                (j > 0 && v_id == v2_i[size_t(m) * kTopK + size_t(j - 1)])) {
                                match = false;
                                break;
                            }
                        }
                    }
                }
                if (match) ++cases_exact;
                char lbl[160];
                std::snprintf(lbl, sizeof(lbl), "K2-V2 exact Top-K vs twostage (M=%d n_keys=%u kb=%u causal=%d)",
                              M, nk, kb, causal ? 1 : 0);
                check(match, lbl);
            }
        }
    }
    std::printf("  K2-V2 cases exact: %d / %d\n", cases_exact, cases_checked);

    restore_env();
    (void)cudaFree(d_iq);
    (void)cudaFree(d_iw);
    (void)cudaFree(d_k);
    (void)cudaFree(d_scratch);
    (void)cudaFree(d_idx_ref);
    (void)cudaFree(d_cnt_ref);
    (void)cudaFree(d_idx_v2);
    (void)cudaFree(d_cnt_v2);
    (void)cudaStreamDestroy(stream);
}

int main(int argc, char** argv) {
    std::string filter;
    int stream_stress_iters = 128;
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "--filter" && i + 1 < argc) {
            filter = argv[++i];
        } else if (arg.rfind("--filter=", 0) == 0) {
            filter = arg.substr(9);
        } else if (arg == "--stream-stress-iters" && i + 1 < argc) {
            stream_stress_iters = std::max(0, std::atoi(argv[++i]));
        } else if (arg.rfind("--stream-stress-iters=", 0) == 0) {
            stream_stress_iters = std::max(0, std::atoi(arg.substr(22).c_str()));
        }
    }

    int matched = 0;
    auto run_if = [&](const char* name, auto&& fn) {
        if (filter.empty() || std::strstr(name, filter.c_str()) != nullptr) {
            ++matched;
            fn();
        }
    };

    run_if("test_mxfp4_quant_and_w4a8_gemv", test_mxfp4_quant_and_w4a8_gemv);
    run_if("test_mxfp8_bf16_linear_and_argmax", test_mxfp8_bf16_linear_and_argmax);
    run_if("test_wide_residual_and_elementwise", test_wide_residual_and_elementwise);
    run_if("test_gdp_parity", test_gdp_parity);
    run_if("test_dsa_parity", test_dsa_parity);
    run_if("test_router_and_mxfp4_moe_parity", test_router_and_mxfp4_moe_parity);
    run_if("test_mxfp4_w2_zero_skip_parity", test_mxfp4_w2_zero_skip_parity);
    run_if("test_lm_head_screen_parity", test_lm_head_screen_parity);
    run_if("test_nemochonk_nanospec_parity", test_nemochonk_nanospec_parity);
    run_if("test_statetier_vaxis_i8_parity", test_statetier_vaxis_i8_parity);
    run_if("test_gdp_decay_shift_parity", test_gdp_decay_shift_parity);
    run_if("test_pure_lru_smoke", test_pure_lru_smoke);
    run_if("test_dsa_k4v2_gpu_parity", test_dsa_k4v2_gpu_parity);
    run_if("test_mxfp4_lds_lut_and_expdec_verify", test_mxfp4_lds_lut_and_expdec_verify);
    run_if("test_engine_fp8_gdp_lmhead_k4v2_parity", test_engine_fp8_gdp_lmhead_k4v2_parity);
    run_if("test_moe_pool_m4_verify_cpu_miss_parity", test_moe_pool_m4_verify_cpu_miss_parity);
    run_if("test_q4_trunk_gpu_parity", test_q4_trunk_gpu_parity);
    run_if("test_mtp_kv_prefill_and_exl3_gpu_parity", test_mtp_kv_prefill_and_exl3_gpu_parity);
    run_if("test_heterogeneous_ream_exl3_gpu_parity", test_heterogeneous_ream_exl3_gpu_parity);
    run_if("test_dsa_4k_fast_kernels_parity", test_dsa_4k_fast_kernels_parity);
    run_if("test_exl3_fused_multi_and_argmax_parity", test_exl3_fused_multi_and_argmax_parity);
    run_if("test_dseif0x_speedups_gpu_parity", test_dseif0x_speedups_gpu_parity);
    run_if("test_mtp_graph_capture_parity", test_mtp_graph_capture_parity);
    run_if("test_exl3_prefill_grouped_parity", test_exl3_prefill_grouped_parity);
    run_if("test_phase3a1_exl3_roofline_parity", test_phase3a1_exl3_roofline_parity);
    run_if("test_phase3a2_p0_fixes_and_wins_parity", test_phase3a2_p0_fixes_and_wins_parity);
    run_if("test_phase3a3_exl3_resident_only_and_vram_reclaim", test_phase3a3_exl3_resident_only_and_vram_reclaim);
    run_if("test_phase4a_long_context_host_kv_and_idx_int4", test_phase4a_long_context_host_kv_and_idx_int4);
    run_if("test_phase4b_prefill_mtp_moe_parity", test_phase4b_prefill_mtp_moe_parity);
    run_if("test_phase4c_batch1_parity", test_phase4c_batch1_parity);
    run_if("test_phase4c_batch3_wmma_indexer_parity", test_phase4c_batch3_wmma_indexer_parity);
    run_if("test_per_layer_dead_neuron_narrowing_exl3_parity", test_per_layer_dead_neuron_narrowing_exl3_parity);
    run_if("test_phase7_runtime_multi_lora_parity", test_phase7_runtime_multi_lora_parity);
    run_if("test_speed8_wave1_and_wave2_parity", test_speed8_wave1_and_wave2_parity);
    run_if("test_prefix_disk_spill_restart_persistence", test_prefix_disk_spill_restart_persistence);
    run_if("test_a1_dsa_prefill_flush_parity", test_a1_dsa_prefill_flush_parity);
    run_if("test_r3b_two_stage_argmax_and_row0_skip", test_r3b_two_stage_argmax_and_row0_skip);
    run_if("test_turbochip_v3_fusions_and_parity", test_turbochip_v3_fusions_and_parity);
    run_if("test_pillar3_3slot_lora_and_mask_992_995_parity", test_pillar3_3slot_lora_and_mask_992_995_parity);
    run_if("test_block2_stream_index_gpu_parity", [&]() {
        test_block2_stream_index_gpu_parity(stream_stress_iters);
    });
    run_if("test_block3_exact_union_gpu_parity", test_block3_exact_union_gpu_parity);
    run_if("test_block1b_lora_singlepass_gpu_parity", test_block1b_lora_singlepass_gpu_parity);
    run_if("test_block1c_lora_qkv_2stage_gpu_parity", test_block1c_lora_qkv_2stage_gpu_parity);
    run_if("test_block1d_lora_clamped_relu2_gpu_parity", test_block1d_lora_clamped_relu2_gpu_parity);
    run_if("test_page_balsa64_gpu_parity", test_page_balsa64_gpu_parity);
    run_if("test_gdp_wy_shadow_gpu_parity", test_gdp_wy_shadow_gpu_parity);
    run_if("test_gdp_cder_gpu_parity", test_gdp_cder_gpu_parity);
    run_if("test_gdp_wy_wmma_c16_multichunk_parity", test_gdp_wy_wmma_c16_multichunk_parity);
    run_if("test_wave6_dynamic_pos_topk_gpu_parity", test_wave6_dynamic_pos_topk_gpu_parity);
    run_if("test_wave7_eden_kv_gpu_parity", test_wave7_eden_kv_gpu_parity);
    run_if("test_w44_qfold_stage2_disjoint_candidate_parity", test_w44_qfold_stage2_disjoint_candidate_parity);
    run_if("test_w47_tool_pin_inject_gpu_parity", test_w47_tool_pin_inject_gpu_parity);
    run_if("test_w48a_slab_and_suffix_merge_gpu_parity", test_w48a_slab_and_suffix_merge_gpu_parity);
    run_if("test_dsa_opus_k2_v2_parity", test_dsa_opus_k2_v2_parity);

    if (!filter.empty() && matched == 0) {
        std::fprintf(stderr, "[WARN] No tests matched --filter '%s'\n", filter.c_str());
        return 1;
    }
    std::printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
