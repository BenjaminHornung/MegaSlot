// Parity test for opt-in PLE per-row symmetric INT8 projection quantization
// (NEFON_PLE_PROJ_INT8): quantizer accuracy + full PLE forward at M = 1, 4, 32
// (FP16 baseline vs INT8 weights) + clean FP16 fallback when *_i8 == nullptr.
#include "kernel_contract.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int K  = hf::ModelConfig::PLE_EMBED_DIM; // 2048
constexpr int NK = hf::ModelConfig::HC_FLAT_DIM;    // 8192
constexpr int NV = hf::ModelConfig::HIDDEN_SIZE;    // 2048
constexpr int HC = hf::ModelConfig::HC_MULT;        // 4
constexpr int S  = hf::ModelConfig::PLE_CONV_STATE_LEN; // 9

template <typename T>
T* upload_vec(const std::vector<T>& h) {
    T* d = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d, h.size() * sizeof(T)));
    if (!h.empty()) {
        HF_CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    return d;
}

template <typename T>
std::vector<T> download_vec(const T* d, size_t n) {
    std::vector<T> h(n);
    if (n > 0) {
        HF_CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    }
    return h;
}

bool test_quantizer(std::mt19937& rng) {
    constexpr int R = 12;
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<half> h_src(static_cast<size_t>(R) * K);
    for (int r = 0; r < R; ++r) {
        const float scale_mul = (r >= 4) ? (0.5f + 0.25f * static_cast<float>(r - 4)) : 1.0f;
        for (int c = 0; c < K; ++c) {
            float v = 0.0f;
            if (r == 0) {
                v = 0.0f; // all-zero row -> scale must be 1.0f, all q = 0
            } else if (r == 1) {
                v = (c == 777) ? -2.5f : (((c & 7) == 0) ? 0.001f : -0.001f); // impulse row
            } else if (r == 2) {
                v = 0.5f; // all +127
            } else if (r == 3) {
                v = -0.25f; // all -127
            } else {
                v = dist(rng) * scale_mul;
            }
            h_src[static_cast<size_t>(r) * K + c] = __float2half(v);
        }
    }

    half* d_src = upload_vec(h_src);
    int8_t* d_q = nullptr;
    float* d_sc = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d_q, static_cast<size_t>(R) * K));
    HF_CUDA_CHECK(cudaMalloc(&d_sc, static_cast<size_t>(R) * sizeof(float)));

    hf::quantize_rowwise_f16_to_i8(d_src, R, K, d_q, d_sc, 0);
    HF_CUDA_CHECK(cudaDeviceSynchronize());

    const auto h_q = download_vec(d_q, static_cast<size_t>(R) * K);
    const auto h_sc = download_vec(d_sc, static_cast<size_t>(R));

    bool ok = true;
    float max_scale_rel = 0.0f;
    float max_dequant_over_scale = 0.0f;
    for (int r = 0; r < R; ++r) {
        float amax = 0.0f;
        for (int c = 0; c < K; ++c) {
            amax = std::max(amax, std::fabs(__half2float(h_src[static_cast<size_t>(r) * K + c])));
        }
        const float expect_scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        const float sc = h_sc[r];
        const float sc_rel = std::fabs(sc - expect_scale) / std::max(expect_scale, 1e-8f);
        max_scale_rel = std::max(max_scale_rel, sc_rel);
        if (!(std::fabs(sc - expect_scale) <= 1e-5f * expect_scale + 1e-8f)) {
            std::fprintf(stderr, "  row %d scale mismatch: got %.9g expected %.9g\n", r, sc, expect_scale);
            ok = false;
        }
        if (r == 0 && sc != 1.0f) {
            std::fprintf(stderr, "  zero row scale must be exactly 1.0f, got %.9g\n", sc);
            ok = false;
        }
        for (int c = 0; c < K; ++c) {
            const int q = static_cast<int>(h_q[static_cast<size_t>(r) * K + c]);
            if (q < -127 || q > 127) {
                std::fprintf(stderr, "  row %d col %d q=%d out of range\n", r, c, q);
                ok = false;
            }
            const float x = __half2float(h_src[static_cast<size_t>(r) * K + c]);
            const float err = std::fabs(x - static_cast<float>(q) * sc);
            max_dequant_over_scale = std::max(max_dequant_over_scale, err / sc);
            if (err > 0.5005f * sc + 1e-6f) {
                std::fprintf(stderr, "  row %d col %d dequant err %.6g > 0.5*scale %.6g\n", r, c, err, sc);
                ok = false;
            }
            if (r == 0 && q != 0) ok = false;
            if (r == 1 && c == 777 && q != -127) ok = false;
            if (r == 2 && q != 127) ok = false;
            if (r == 3 && q != -127) ok = false;
        }
    }
    std::printf("  quantizer R=%d cols=%d max_scale_rel=%.3e max_dequant/scale=%.4f %s\n",
                R, K, max_scale_rel, max_dequant_over_scale, ok ? "ok" : "FAIL");

    HF_CUDA_CHECK(cudaFree(d_src));
    HF_CUDA_CHECK(cudaFree(d_q));
    HF_CUDA_CHECK(cudaFree(d_sc));
    return ok;
}

std::vector<float> run_forward(
    const hf::PLEWeights& ple,
    const std::vector<float>& streams_init,
    int M,
    const int16_t* d_rows,
    const int32_t* d_heads,
    const int32_t* d_inv,
    int num_unique,
    cublasHandle_t cublas,
    void* d_scratch
) {
    const size_t stream_n = static_cast<size_t>(M) * HC * NV;
    std::vector<half> init_conv(static_cast<size_t>(NK) * S, __float2half(0.0f));

    float* d_streams = upload_vec(streams_init);
    half* d_conv0 = upload_vec(init_conv);
    half* d_conv1 = upload_vec(init_conv);

    hf::DualSlotRecurrentState st{};
    st.ple_conv[0] = d_conv0;
    st.ple_conv[1] = d_conv1;
    st.committed = 0;
    st.working = 1;

    hf::launch_ple_engram_forward(
        d_streams, ple, d_rows, d_heads, d_inv, num_unique,
        st, /*speculative_verify=*/false, d_scratch, cublas, M,
        /*stream=*/0, /*reset_per_64=*/false, /*span_reset_mask=*/0xFFFFFFFFu,
        /*d_branch_b_idx=*/nullptr, /*batch_ple_conv_ptrs=*/nullptr);
    HF_CUDA_CHECK(cudaGetLastError());
    HF_CUDA_CHECK(cudaDeviceSynchronize());

    auto out = download_vec(d_streams, stream_n);
    HF_CUDA_CHECK(cudaFree(d_streams));
    HF_CUDA_CHECK(cudaFree(d_conv0));
    HF_CUDA_CHECK(cudaFree(d_conv1));
    return out;
}

bool check_forward_case(
    int M,
    const hf::PLEWeights& w_fp16,
    const hf::PLEWeights& w_int8,
    const int16_t* d_rows,
    const int32_t* d_heads,
    int num_unique,
    cublasHandle_t cublas,
    void* d_scratch,
    std::mt19937& rng
) {
    std::uniform_real_distribution<float> sdist(-0.05f, 0.05f);
    std::vector<float> streams_init(static_cast<size_t>(M) * HC * NV);
    for (auto& x : streams_init) x = sdist(rng);

    std::vector<int32_t> h_inv(static_cast<size_t>(M) * hf::ModelConfig::PLE_NUM_HEADS);
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < hf::ModelConfig::PLE_NUM_HEADS; ++h) {
            h_inv[static_cast<size_t>(m) * hf::ModelConfig::PLE_NUM_HEADS + h] =
                (m * 7 + h) % num_unique;
        }
    }
    int32_t* d_inv = upload_vec(h_inv);

    const auto ref = run_forward(w_fp16, streams_init, M, d_rows, d_heads, d_inv,
                                 num_unique, cublas, d_scratch);
    const auto q = run_forward(w_int8, streams_init, M, d_rows, d_heads, d_inv,
                               num_unique, cublas, d_scratch);

    HF_CUDA_CHECK(cudaFree(d_inv));

    double dot = 0.0, na = 0.0, nb = 0.0, maxabs = 0.0;
    bool finite = true;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = static_cast<double>(ref[i]);
        const double b = static_cast<double>(q[i]);
        if (!std::isfinite(a) || !std::isfinite(b)) finite = false;
        dot += a * b;
        na += a * a;
        nb += b * b;
        maxabs = std::max(maxabs, std::fabs(a - b));
    }
    const bool nonzero = (na > 1e-8 && nb > 1e-8);
    const double cos = nonzero ? (dot / std::sqrt(na * nb)) : 0.0;
    const bool ok = finite && nonzero && cos > 0.999 && maxabs < 0.02;
    std::printf("  M=%2d ref_norm=%.4e int8_norm=%.4e cos=%.6f max_abs_diff=%.3e finite=%d nonzero=%d %s\n",
                M, std::sqrt(na), std::sqrt(nb), cos, maxabs, finite ? 1 : 0, nonzero ? 1 : 0,
                ok ? "ok" : "FAIL");
    return ok;
}

bool check_fp16_fallback(
    const hf::PLEWeights& w_fp16,
    const hf::PLEWeights& w_int8,
    const int16_t* d_rows,
    const int32_t* d_heads,
    int num_unique,
    cublasHandle_t cublas,
    void* d_scratch,
    std::mt19937& rng
) {
    constexpr int M = 4;
    std::uniform_real_distribution<float> sdist(-0.05f, 0.05f);
    std::vector<float> streams_init(static_cast<size_t>(M) * HC * NV);
    for (auto& x : streams_init) x = sdist(rng);
    std::vector<int32_t> h_inv(static_cast<size_t>(M) * hf::ModelConfig::PLE_NUM_HEADS);
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < hf::ModelConfig::PLE_NUM_HEADS; ++h) {
            h_inv[static_cast<size_t>(m) * hf::ModelConfig::PLE_NUM_HEADS + h] =
                (m * 5 + h) % num_unique;
        }
    }
    int32_t* d_inv = upload_vec(h_inv);

    hf::PLEWeights w_fallback = w_int8;
    w_fallback.key_proj_i8 = nullptr;
    w_fallback.key_proj_scale = nullptr;
    w_fallback.value_proj_i8 = nullptr;
    w_fallback.value_proj_scale = nullptr;
    w_fallback.key_proj = w_fp16.key_proj;
    w_fallback.value_proj = w_fp16.value_proj;

    const auto ref = run_forward(w_fp16, streams_init, M, d_rows, d_heads, d_inv,
                                 num_unique, cublas, d_scratch);
    const auto fb = run_forward(w_fallback, streams_init, M, d_rows, d_heads, d_inv,
                                num_unique, cublas, d_scratch);
    HF_CUDA_CHECK(cudaFree(d_inv));

    double maxabs = 0.0, norm = 0.0;
    bool finite = true;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = static_cast<double>(ref[i]);
        const double b = static_cast<double>(fb[i]);
        if (!std::isfinite(a) || !std::isfinite(b)) finite = false;
        maxabs = std::max(maxabs, std::fabs(a - b));
        norm += a * a;
    }
    const bool ok = finite && (norm > 1e-8) && (maxabs == 0.0);
    std::printf("  fallback(*_i8=nullptr) M=%d max_abs_diff=%.3e norm=%.4e %s\n",
                M, maxabs, std::sqrt(norm), ok ? "ok" : "FAIL");
    return ok;
}

} // namespace

int main() {
    std::mt19937 rng(20260512);

    bool ok = true;
    ok &= test_quantizer(rng);

    std::uniform_real_distribution<float> wdist(-0.05f, 0.05f);
    std::uniform_real_distribution<float> ndist(0.8f, 1.2f);
    std::uniform_real_distribution<float> cdist(-0.1f, 0.1f);
    std::uniform_real_distribution<float> bdist(-0.02f, 0.02f);

    std::vector<half> h_key_w(static_cast<size_t>(NK) * K);
    std::vector<half> h_val_w(static_cast<size_t>(NV) * K);
    std::vector<half> h_conv_w(static_cast<size_t>(NK) * 4);
    std::vector<half> h_head_bias(static_cast<size_t>(hf::ModelConfig::PLE_NUM_HEADS) *
                                  hf::ModelConfig::PLE_HEAD_DIM);
    std::vector<float> h_norm_key(NK), h_norm_query(NK), h_norm_conv(NK);
    for (auto& x : h_key_w) x = __float2half(wdist(rng));
    for (auto& x : h_val_w) x = __float2half(wdist(rng));
    for (auto& x : h_conv_w) x = __float2half(cdist(rng));
    for (auto& x : h_head_bias) x = __float2half(bdist(rng));
    for (int i = 0; i < NK; ++i) {
        h_norm_key[i] = ndist(rng);
        h_norm_query[i] = ndist(rng);
        h_norm_conv[i] = ndist(rng);
    }

    constexpr int U = hf::ModelConfig::PLE_NUM_HEADS; // 16 unique ngram rows
    std::vector<int16_t> h_rows(static_cast<size_t>(U) * hf::ModelConfig::PLE_ROW_WORDS);
    std::vector<int32_t> h_heads(U);
    const half row_scale_h = __float2half(0.02f);
    uint16_t row_scale_bits = 0;
    std::memcpy(&row_scale_bits, &row_scale_h, sizeof(row_scale_bits));
    for (int u = 0; u < U; ++u) {
        h_rows[static_cast<size_t>(u) * hf::ModelConfig::PLE_ROW_WORDS] =
            static_cast<int16_t>(row_scale_bits);
        for (int i = 1; i < hf::ModelConfig::PLE_ROW_WORDS; ++i) {
            h_rows[static_cast<size_t>(u) * hf::ModelConfig::PLE_ROW_WORDS + i] =
                static_cast<int16_t>(static_cast<uint16_t>(rng() & 0xFFFFu));
        }
        h_heads[u] = u;
    }

    half* d_key_f16 = upload_vec(h_key_w);
    half* d_val_f16 = upload_vec(h_val_w);
    float* d_norm_key = upload_vec(h_norm_key);
    float* d_norm_query = upload_vec(h_norm_query);
    float* d_norm_conv = upload_vec(h_norm_conv);
    half* d_conv1d = upload_vec(h_conv_w);
    half* d_head_bias = upload_vec(h_head_bias);
    int16_t* d_rows = upload_vec(h_rows);
    int32_t* d_heads = upload_vec(h_heads);

    int8_t* d_key_i8 = nullptr;
    float* d_key_scale = nullptr;
    int8_t* d_val_i8 = nullptr;
    float* d_val_scale = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d_key_i8, static_cast<size_t>(NK) * K));
    HF_CUDA_CHECK(cudaMalloc(&d_key_scale, static_cast<size_t>(NK) * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_val_i8, static_cast<size_t>(NV) * K));
    HF_CUDA_CHECK(cudaMalloc(&d_val_scale, static_cast<size_t>(NV) * sizeof(float)));
    hf::quantize_rowwise_f16_to_i8(d_key_f16, NK, K, d_key_i8, d_key_scale, 0);
    hf::quantize_rowwise_f16_to_i8(d_val_f16, NV, K, d_val_i8, d_val_scale, 0);
    HF_CUDA_CHECK(cudaDeviceSynchronize());

    hf::PLEWeights w_fp16{};
    w_fp16.key_proj = d_key_f16;
    w_fp16.value_proj = d_val_f16;
    w_fp16.norm_key_p1 = d_norm_key;
    w_fp16.norm_query_p1 = d_norm_query;
    w_fp16.norm_conv_p1 = d_norm_conv;
    w_fp16.conv1d = d_conv1d;
    w_fp16.head_bias = d_head_bias;

    hf::PLEWeights w_int8 = w_fp16;
    w_int8.key_proj = nullptr;
    w_int8.value_proj = nullptr;
    w_int8.key_proj_i8 = d_key_i8;
    w_int8.key_proj_scale = d_key_scale;
    w_int8.value_proj_i8 = d_val_i8;
    w_int8.value_proj_scale = d_val_scale;

    cublasHandle_t cublas = nullptr;
    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "FAIL: cublasCreate failed\n");
        return 1;
    }
    void* d_scratch = nullptr;
    const size_t scratch_bytes = 160ULL << 20;
    HF_CUDA_CHECK(cudaMalloc(&d_scratch, scratch_bytes));

    for (int M : {1, 4, 32}) {
        ok &= check_forward_case(M, w_fp16, w_int8, d_rows, d_heads, U,
                                 cublas, d_scratch, rng);
    }
    ok &= check_fp16_fallback(w_fp16, w_int8, d_rows, d_heads, U,
                              cublas, d_scratch, rng);

    (void)cublasDestroy(cublas);
    HF_CUDA_CHECK(cudaFree(d_scratch));
    HF_CUDA_CHECK(cudaFree(d_key_f16));
    HF_CUDA_CHECK(cudaFree(d_val_f16));
    HF_CUDA_CHECK(cudaFree(d_norm_key));
    HF_CUDA_CHECK(cudaFree(d_norm_query));
    HF_CUDA_CHECK(cudaFree(d_norm_conv));
    HF_CUDA_CHECK(cudaFree(d_conv1d));
    HF_CUDA_CHECK(cudaFree(d_head_bias));
    HF_CUDA_CHECK(cudaFree(d_rows));
    HF_CUDA_CHECK(cudaFree(d_heads));
    HF_CUDA_CHECK(cudaFree(d_key_i8));
    HF_CUDA_CHECK(cudaFree(d_key_scale));
    HF_CUDA_CHECK(cudaFree(d_val_i8));
    HF_CUDA_CHECK(cudaFree(d_val_scale));

    if (!ok) {
        std::fprintf(stderr, "FAIL: test_ple_int8_parity\n");
        return 1;
    }
    std::printf("PASS: test_ple_int8_parity\n");
    return 0;
}
