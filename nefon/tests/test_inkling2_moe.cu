#include "inkling2_moe.cuh"
#include "nvfp4_mxfp8.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        g_fail++;
    } else {
        std::printf("[PASS] %s\n", msg);
    }
}

void chk(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[CUDA/HIP ERR] %s: %d\n", what, int(err));
        g_fail++;
    }
}

__nv_bfloat16 to_bf16(float f) { return __float2bfloat16(f); }
float from_bf16(__nv_bfloat16 b) { return __bfloat162float(b); }

float ref_swiglu(float g, float u, float gc, float uc) {
    float g_cap = std::tanh(g / gc) * gc;
    float g_sig = 1.0f / (1.0f + std::exp(-g));
    float u_cap = std::tanh(u / uc) * uc;
    return g_cap * g_sig * u_cap;
}

} // namespace

int main() {
    using namespace hf::inkling2;
    const int T = 2, E = 4, K_TOP = 2, H = 128, INTER = 64;
    const float GATE_CAP = 4.0f, UP_CAP = 25.0f;

    std::vector<__nv_bfloat16> h_x(T * H);
    for (int i = 0; i < T * H; ++i) h_x[i] = to_bf16(0.25f * std::sin(0.17f * i));

    std::vector<int32_t> h_idx = {1, 3, 0, 2};
    std::vector<float> h_w = {3.2f, 4.8f, 5.1f, 2.9f};

    __nv_bfloat16 *d_x, *d_inter, *d_out;
    int32_t* d_idx;
    float* d_tw;
    chk(cudaMalloc(&d_x, T * H * 2), "malloc");
    chk(cudaMalloc(&d_inter, T * K_TOP * INTER * 2), "malloc");
    chk(cudaMalloc(&d_out, T * H * 2), "malloc");
    chk(cudaMalloc(&d_idx, T * K_TOP * 4), "malloc");
    chk(cudaMalloc(&d_tw, T * K_TOP * 4), "malloc");
    chk(cudaMemcpy(d_x, h_x.data(), T * H * 2, cudaMemcpyHostToDevice), "h2d");
    chk(cudaMemcpy(d_idx, h_idx.data(), T * K_TOP * 4, cudaMemcpyHostToDevice), "h2d");
    chk(cudaMemcpy(d_tw, h_w.data(), T * K_TOP * 4, cudaMemcpyHostToDevice), "h2d");

    // 1. NVFP4 MoE parity test
    {
        std::vector<uint8_t> w13(E * (2 * INTER) * (H / 2));
        std::vector<uint8_t> s13(E * (2 * INTER) * (H / 16));
        std::vector<float>   a13 = {1.5f, 2.0f, 1.25f, 1.75f};
        const float denom13 = 16.0f;

        std::vector<uint8_t> w2(E * H * (INTER / 2));
        std::vector<uint8_t> s2(E * H * (INTER / 16));
        std::vector<float>   a2 = {1.0f, 1.5f, 2.0f, 0.75f};
        const float denom2 = 16.0f;

        for (size_t i = 0; i < w13.size(); ++i) w13[i] = uint8_t(((i * 7 + 3) & 0xF) | (((i * 11 + 5) & 0xF) << 4));
        for (size_t i = 0; i < s13.size(); ++i) s13[i] = (i & 1) ? 0x38 : 0x30; // 1.0 or 0.5 in E4M3FN
        for (size_t i = 0; i < w2.size(); ++i) w2[i] = uint8_t(((i * 5 + 1) & 0xF) | (((i * 13 + 7) & 0xF) << 4));
        for (size_t i = 0; i < s2.size(); ++i) s2[i] = (i & 1) ? 0x34 : 0x38; // 0.75 or 1.0 in E4M3FN

        uint8_t *d_w13, *d_s13, *d_w2, *d_s2;
        float *d_a13, *d_a2;
        chk(cudaMalloc(&d_w13, w13.size()), "malloc");
        chk(cudaMalloc(&d_s13, s13.size()), "malloc");
        chk(cudaMalloc(&d_a13, a13.size() * 4), "malloc");
        chk(cudaMalloc(&d_w2, w2.size()), "malloc");
        chk(cudaMalloc(&d_s2, s2.size()), "malloc");
        chk(cudaMalloc(&d_a2, a2.size() * 4), "malloc");
        chk(cudaMemcpy(d_w13, w13.data(), w13.size(), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_s13, s13.data(), s13.size(), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_a13, a13.data(), a13.size() * 4, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_w2, w2.data(), w2.size(), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_s2, s2.data(), s2.size(), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_a2, a2.data(), a2.size() * 4, cudaMemcpyHostToDevice), "h2d");

        Nvfp4ExpertsView view{d_w13, d_s13, d_a13, denom13, true, d_w2, d_s2, d_a2, denom2, true};
        launch_moe_nvfp4_bf16(d_x, d_idx, d_tw, view, d_inter, d_out, T, H, INTER, K_TOP, GATE_CAP, UP_CAP, nullptr);

        std::vector<__nv_bfloat16> h_out(T * H);
        chk(cudaMemcpy(h_out.data(), d_out, T * H * 2, cudaMemcpyDeviceToHost), "d2h");

        // CPU reference
        float max_err = 0.0f;
        for (int t = 0; t < T; ++t) {
            std::vector<float> acc(H, 0.0f);
            for (int ks = 0; ks < K_TOP; ++ks) {
                int e = h_idx[t * K_TOP + ks];
                float rw = h_w[t * K_TOP + ks];
                std::vector<float> mid(INTER, 0.0f);
                for (int r = 0; r < INTER; ++r) {
                    float g = 0.0f, u = 0.0f;
                    for (int k = 0; k < H; ++k) {
                        float xv = from_bf16(h_x[t * H + k]);
                        auto get_w = [&](int row_idx) {
                            uint8_t byte = w13[((e * 2 * INTER + row_idx) * (H / 2)) + (k / 2)];
                            uint32_t nib = (k & 1) ? (byte >> 4) : (byte & 0xF);
                            uint8_t sc = s13[((e * 2 * INTER + row_idx) * (H / 16)) + (k / 16)];
                            return hf::fp4_e2m1_to_f32(nib) * hf::fp8_e4m3fn_to_f32(sc) * (a13[e] / denom13);
                        };
                        g += xv * get_w(r);
                        u += xv * get_w(INTER + r);
                    }
                    mid[r] = from_bf16(to_bf16(ref_swiglu(g, u, GATE_CAP, UP_CAP)));
                }
                for (int r = 0; r < H; ++r) {
                    float d = 0.0f;
                    for (int k = 0; k < INTER; ++k) {
                        uint8_t byte = w2[((e * H + r) * (INTER / 2)) + (k / 2)];
                        uint32_t nib = (k & 1) ? (byte >> 4) : (byte & 0xF);
                        uint8_t sc = s2[((e * H + r) * (INTER / 16)) + (k / 16)];
                        d += mid[k] * hf::fp4_e2m1_to_f32(nib) * hf::fp8_e4m3fn_to_f32(sc) * (a2[e] / denom2);
                    }
                    acc[r] += rw * d;
                }
            }
            for (int r = 0; r < H; ++r) {
                max_err = std::max(max_err, std::fabs(from_bf16(h_out[t * H + r]) - acc[r]));
            }
        }
        check(max_err < 5e-2f, "NVFP4 MoE (w13+SwiGLU+w2) matches FP32 reference");

        // Also test batched WMMA prefill path with MoePrefillScratch (T=18 -> 16-tile + 2-tail)
        {
            const int TB = 18;
            std::vector<__nv_bfloat16> hb_x(TB * H), hb_out(TB * H);
            std::vector<int32_t> hb_idx(TB * K_TOP);
            std::vector<float> hb_w(TB * K_TOP);
            for (int i = 0; i < TB * H; ++i) hb_x[i] = to_bf16(0.2f * std::sin(0.11f * i));
            for (int t = 0; t < TB; ++t) {
                hb_idx[t * K_TOP + 0] = (t % E);
                hb_idx[t * K_TOP + 1] = ((t + 1) % E);
                hb_w[t * K_TOP + 0] = 3.5f;
                hb_w[t * K_TOP + 1] = 4.5f;
            }
            __nv_bfloat16 *db_x, *db_inter, *db_out;
            int32_t *db_idx;
            float *db_tw;
            MoePrefillScratch sc{};
            chk(cudaMalloc(&db_x, TB * H * 2), "malloc");
            chk(cudaMalloc(&db_inter, TB * K_TOP * INTER * 2), "malloc");
            chk(cudaMalloc(&db_out, TB * H * 2), "malloc");
            chk(cudaMalloc(&db_idx, TB * K_TOP * 4), "malloc");
            chk(cudaMalloc(&db_tw, TB * K_TOP * 4), "malloc");
            chk(cudaMalloc(&sc.expert_counts, E * 4), "malloc");
            chk(cudaMalloc(&sc.expert_offsets, (E + 1) * 4), "malloc");
            chk(cudaMalloc(&sc.sorted_pairs, TB * K_TOP * 4), "malloc");
            chk(cudaMalloc(&sc.out_f32, TB * H * 4), "malloc");
            chk(cudaMemcpy(db_x, hb_x.data(), TB * H * 2, cudaMemcpyHostToDevice), "h2d");
            chk(cudaMemcpy(db_idx, hb_idx.data(), TB * K_TOP * 4, cudaMemcpyHostToDevice), "h2d");
            chk(cudaMemcpy(db_tw, hb_w.data(), TB * K_TOP * 4, cudaMemcpyHostToDevice), "h2d");

            // Compare batched WMMA path against per-token decode path (exact parity!)
            std::vector<__nv_bfloat16> hb_ref(TB * H);
            launch_moe_nvfp4_bf16(db_x, db_idx, db_tw, view, db_inter, db_out, TB, H, INTER, K_TOP, GATE_CAP, UP_CAP, nullptr, nullptr, E);
            chk(cudaMemcpy(hb_ref.data(), db_out, TB * H * 2, cudaMemcpyDeviceToHost), "d2h");

            launch_moe_nvfp4_bf16(db_x, db_idx, db_tw, view, db_inter, db_out, TB, H, INTER, K_TOP, GATE_CAP, UP_CAP, nullptr, &sc, E);
            chk(cudaMemcpy(hb_out.data(), db_out, TB * H * 2, cudaMemcpyDeviceToHost), "d2h");

            float b_err = 0.0f;
            for (int i = 0; i < TB * H; ++i) {
                b_err = std::max(b_err, std::fabs(from_bf16(hb_out[i]) - from_bf16(hb_ref[i])));
            }
            check(b_err < 5e-2f, "NVFP4 MoE batched WMMA prefill (T=18) matches decode kernel");

            chk(cudaFree(db_x), "free");
            chk(cudaFree(db_inter), "free");
            chk(cudaFree(db_out), "free");
            chk(cudaFree(db_idx), "free");
            chk(cudaFree(db_tw), "free");
            chk(cudaFree(sc.expert_counts), "free");
            chk(cudaFree(sc.expert_offsets), "free");
            chk(cudaFree(sc.sorted_pairs), "free");
            chk(cudaFree(sc.out_f32), "free");
        }

        chk(cudaFree(d_w13), "free");
        chk(cudaFree(d_s13), "free");
        chk(cudaFree(d_a13), "free");
        chk(cudaFree(d_w2), "free");
        chk(cudaFree(d_s2), "free");
        chk(cudaFree(d_a2), "free");
    }

    // 2. MXFP8 MoE parity test
    {
        std::vector<uint8_t> w13(E * (2 * INTER) * H);
        std::vector<uint8_t> s13(E * ((2 * INTER) / 32) * (H / 32));
        std::vector<uint8_t> w2(E * H * INTER);
        std::vector<uint8_t> s2(E * (H / 32) * (INTER / 32));

        const uint8_t fp8_vals[4] = {0x38, 0xB8, 0x30, 0xB0}; // 1, -1, 0.5, -0.5
        for (size_t i = 0; i < w13.size(); ++i) w13[i] = fp8_vals[(i * 3 + 1) & 3];
        for (size_t i = 0; i < s13.size(); ++i) s13[i] = (i & 1) ? 125 : 126; // 0.25 or 0.5
        for (size_t i = 0; i < w2.size(); ++i) w2[i] = fp8_vals[(i * 5 + 2) & 3];
        for (size_t i = 0; i < s2.size(); ++i) s2[i] = (i & 1) ? 126 : 125;

        uint8_t *d_w13, *d_s13, *d_w2, *d_s2;
        chk(cudaMalloc(&d_w13, w13.size()), "malloc");
        chk(cudaMalloc(&d_s13, s13.size()), "malloc");
        chk(cudaMalloc(&d_w2, w2.size()), "malloc");
        chk(cudaMalloc(&d_s2, s2.size()), "malloc");
        chk(cudaMemcpy(d_w13, w13.data(), w13.size(), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_s13, s13.data(), s13.size(), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_w2, w2.data(), w2.size(), cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_s2, s2.data(), s2.size(), cudaMemcpyHostToDevice), "h2d");

        Mxfp8ExpertsView view{d_w13, d_s13, d_w2, d_s2};
        launch_moe_mxfp8_bf16(d_x, d_idx, d_tw, view, d_inter, d_out, T, H, INTER, K_TOP, GATE_CAP, UP_CAP, nullptr);

        std::vector<__nv_bfloat16> h_out(T * H);
        chk(cudaMemcpy(h_out.data(), d_out, T * H * 2, cudaMemcpyDeviceToHost), "d2h");

        float max_err = 0.0f;
        for (int t = 0; t < T; ++t) {
            std::vector<float> acc(H, 0.0f);
            for (int ks = 0; ks < K_TOP; ++ks) {
                int e = h_idx[t * K_TOP + ks];
                float rw = h_w[t * K_TOP + ks];
                std::vector<float> mid(INTER, 0.0f);
                for (int r = 0; r < INTER; ++r) {
                    float g = 0.0f, u = 0.0f;
                    for (int k = 0; k < H; ++k) {
                        float xv = from_bf16(h_x[t * H + k]);
                        auto get_w = [&](int row_idx) {
                            uint8_t b = w13[(e * 2 * INTER + row_idx) * H + k];
                            uint8_t sc = s13[(e * ((2 * INTER) / 32) + (row_idx / 32)) * (H / 32) + (k / 32)];
                            return hf::fp8_e4m3fn_to_f32(b) * hf::ue8m0_to_f32(sc);
                        };
                        g += xv * get_w(r);
                        u += xv * get_w(INTER + r);
                    }
                    mid[r] = from_bf16(to_bf16(ref_swiglu(g, u, GATE_CAP, UP_CAP)));
                }
                for (int r = 0; r < H; ++r) {
                    float d = 0.0f;
                    for (int k = 0; k < INTER; ++k) {
                        uint8_t b = w2[(e * H + r) * INTER + k];
                        uint8_t sc = s2[(e * (H / 32) + (r / 32)) * (INTER / 32) + (k / 32)];
                        d += mid[k] * hf::fp8_e4m3fn_to_f32(b) * hf::ue8m0_to_f32(sc);
                    }
                    acc[r] += rw * d;
                }
            }
            for (int r = 0; r < H; ++r) {
                max_err = std::max(max_err, std::fabs(from_bf16(h_out[t * H + r]) - acc[r]));
            }
        }
        check(max_err < 5e-2f, "MXFP8 MoE (w13+SwiGLU+w2) matches FP32 reference");

        chk(cudaFree(d_w13), "free");
        chk(cudaFree(d_s13), "free");
        chk(cudaFree(d_w2), "free");
        chk(cudaFree(d_s2), "free");
    }

    chk(cudaFree(d_x), "free");
    chk(cudaFree(d_inter), "free");
    chk(cudaFree(d_out), "free");
    chk(cudaFree(d_idx), "free");
    chk(cudaFree(d_tw), "free");
    return g_fail ? 1 : 0;
}
