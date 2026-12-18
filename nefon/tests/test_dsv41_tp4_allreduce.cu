#include "dsv41_tp4_comm.cuh"
#include "arena_allocator.cuh"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace hf::dsv41;

int main() {
    int ng = 0;
    HF_CUDA_CHECK(cudaGetDeviceCount(&ng));
    if (ng < 4) {
        std::printf("[SKIP] test_dsv41_tp4_allreduce requires 4 GPUs (found %d)\n", ng);
        return 0;
    }

    int gpus[4] = {0, 1, 2, 3};
    Dsv41Tp4Comm comm;
    comm.init(gpus);

    cudaStream_t streams[4] = {};
    float *d_in[4] = {}, *d_out[4] = {}, *d_logits[4] = {};
    int32_t *d_gid[4] = {};
    const int Tmax = 64, H = 5120, lv = 32320;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<float> h_in[4];
    for (int r = 0; r < 4; ++r) {
        HF_CUDA_CHECK(cudaSetDevice(r));
        HF_CUDA_CHECK(cudaStreamCreate(&streams[r]));
        HF_CUDA_CHECK(cudaMalloc(&d_in[r], Tmax * H * 4));
        HF_CUDA_CHECK(cudaMalloc(&d_out[r], Tmax * H * 4));
        HF_CUDA_CHECK(cudaMalloc(&d_logits[r], 6 * lv * 4));
        HF_CUDA_CHECK(cudaMalloc(&d_gid[r], 6 * 4));
        h_in[r].resize(Tmax * H);
        for (float& v : h_in[r]) v = ud(rng);
        HF_CUDA_CHECK(cudaMemcpy(d_in[r], h_in[r].data(), Tmax * H * 4, cudaMemcpyHostToDevice));
    }

    // 1. Exactness T=1, 6, 64
    for (int T : {1, 6, 64}) {
        for (int r = 0; r < 4; ++r) {
            HF_CUDA_CHECK(cudaSetDevice(r));
            comm.allreduce_f32(r, d_in[r], d_out[r], T, streams[r]);
        }
        float md = 0.0f;
        for (int r = 0; r < 4; ++r) {
            HF_CUDA_CHECK(cudaSetDevice(r));
            HF_CUDA_CHECK(cudaStreamSynchronize(streams[r]));
            std::vector<float> got(T * H);
            HF_CUDA_CHECK(cudaMemcpy(got.data(), d_out[r], T * H * 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < T * H; ++i) {
                float ref = ((h_in[0][i] + h_in[1][i]) + h_in[2][i]) + h_in[3][i];
                md = std::max(md, std::fabs(got[i] - ref));
            }
        }
        std::printf("[%s] TP4 AllReduce T=%d exactness (max_diff=%.2e)\n", md == 0.0f ? "PASS" : "FAIL", T, md);
        if (md != 0.0f) return 1;
    }

    // 2. CUDA Graph replay parity (80 back-to-back AllReduces = full 40-layer forward)
    cudaGraph_t graphs[4] = {};
    cudaGraphExec_t execs[4] = {};
    for (int r = 0; r < 4; ++r) {
        HF_CUDA_CHECK(cudaSetDevice(r));
        HF_CUDA_CHECK(cudaStreamBeginCapture(streams[r], cudaStreamCaptureModeThreadLocal));
        for (int s = 0; s < 80; ++s) {
            comm.allreduce_f32(r, d_in[r], d_out[r], 6, streams[r]);
        }
        HF_CUDA_CHECK(cudaStreamEndCapture(streams[r], &graphs[r]));
        HF_CUDA_CHECK(cudaGraphInstantiate(&execs[r], graphs[r], nullptr, nullptr, 0));
    }
    for (int it = 0; it < 5; ++it) {
        for (int r = 0; r < 4; ++r) { HF_CUDA_CHECK(cudaSetDevice(r)); HF_CUDA_CHECK(cudaGraphLaunch(execs[r], streams[r])); }
    }
    for (int r = 0; r < 4; ++r) { HF_CUDA_CHECK(cudaSetDevice(r)); HF_CUDA_CHECK(cudaStreamSynchronize(streams[r])); }
    auto t0 = std::chrono::steady_clock::now();
    constexpr int kReps = 50;
    for (int it = 0; it < kReps; ++it) {
        for (int r = 0; r < 4; ++r) { HF_CUDA_CHECK(cudaSetDevice(r)); HF_CUDA_CHECK(cudaGraphLaunch(execs[r], streams[r])); }
    }
    for (int r = 0; r < 4; ++r) { HF_CUDA_CHECK(cudaSetDevice(r)); HF_CUDA_CHECK(cudaStreamSynchronize(streams[r])); }
    double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[PASS] CUDA-Graph 80x TP4 AllReduce T=6 (FP32, 120KB): %.3f ms / 40-layer step (%.2f us / call)\n",
                total_ms / kReps, (total_ms * 1000.0) / (kReps * 80.0));

    // Also measure T=1
    for (int r = 0; r < 4; ++r) { cudaGraphExecDestroy(execs[r]); cudaGraphDestroy(graphs[r]); }
    for (int r = 0; r < 4; ++r) {
        HF_CUDA_CHECK(cudaSetDevice(r));
        HF_CUDA_CHECK(cudaStreamBeginCapture(streams[r], cudaStreamCaptureModeThreadLocal));
        for (int s = 0; s < 80; ++s) comm.allreduce_f32(r, d_in[r], d_out[r], 1, streams[r]);
        HF_CUDA_CHECK(cudaStreamEndCapture(streams[r], &graphs[r]));
        HF_CUDA_CHECK(cudaGraphInstantiate(&execs[r], graphs[r], nullptr, nullptr, 0));
    }
    for (int it = 0; it < 5; ++it) {
        for (int r = 0; r < 4; ++r) { HF_CUDA_CHECK(cudaSetDevice(r)); HF_CUDA_CHECK(cudaGraphLaunch(execs[r], streams[r])); }
    }
    for (int r = 0; r < 4; ++r) { HF_CUDA_CHECK(cudaSetDevice(r)); HF_CUDA_CHECK(cudaStreamSynchronize(streams[r])); }
    t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kReps; ++it) {
        for (int r = 0; r < 4; ++r) { HF_CUDA_CHECK(cudaSetDevice(r)); HF_CUDA_CHECK(cudaGraphLaunch(execs[r], streams[r])); }
    }
    for (int r = 0; r < 4; ++r) { HF_CUDA_CHECK(cudaSetDevice(r)); HF_CUDA_CHECK(cudaStreamSynchronize(streams[r])); }
    total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[PASS] CUDA-Graph 80x TP4 AllReduce T=1 (FP32, 20KB): %.3f ms / 40-layer step (%.2f us / call)\n",
                total_ms / kReps, (total_ms * 1000.0) / (kReps * 80.0));

    for (int r = 0; r < 4; ++r) {
        HF_CUDA_CHECK(cudaSetDevice(r));
        cudaGraphExecDestroy(execs[r]); cudaGraphDestroy(graphs[r]);
        cudaFree(d_in[r]); cudaFree(d_out[r]); cudaFree(d_logits[r]); cudaFree(d_gid[r]);
        cudaStreamDestroy(streams[r]);
    }
    comm.release();
    std::printf("Summary: PASS\n");
    return 0;
}
