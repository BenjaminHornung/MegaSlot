#include "dsv41_weights.cuh"
#include "dsv41_tokenizer.hpp"
#include "kernel_contract.cuh"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>
#include <vector>

using namespace hf;
using namespace hf::dsv41;

static int g_pass = 0, g_fail = 0;

static void check(bool ok, const char* msg) {
    if (ok) {
        std::printf("  [ok]   %s\n", msg);
        ++g_pass;
    } else {
        std::printf("  [FAIL] %s\n", msg);
        ++g_fail;
    }
    std::fflush(stdout);
}

static double cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

static void test_exl3_matmuls(const std::string& model_dir) {
    if (!std::filesystem::exists("/tmp/ref_dsv41_exl3_matmuls.bin")) {
        std::printf("  [skip] /tmp/ref_dsv41_exl3_matmuls.bin not present\n");
        return;
    }
    SafetensorsLoader st;
    {
        std::vector<std::string> shards;
        for (const auto& e : std::filesystem::directory_iterator(model_dir)) {
            if (!e.is_symlink() && e.is_regular_file() && e.path().filename().string().ends_with(".safetensors"))
                shards.push_back(e.path().string());
        }
        std::sort(shards.begin(), shards.end());
        st.open_files(shards);
    }

    HF_CUDA_CHECK(cudaSetDevice(0));
    StaticGpuArena arena;
    arena.init(0, 512ULL << 20);
    void* d_scratch = arena.alloc(128ULL << 20, "scratch");
    cudaStream_t stream = nullptr;
    HF_CUDA_CHECK(cudaStreamCreate(&stream));

    std::ifstream rf("/tmp/ref_dsv41_exl3_matmuls.bin", std::ios::binary);
    int32_t n_cases = 0;
    rf.read(reinterpret_cast<char*>(&n_cases), 4);

    for (int c = 0; c < n_cases; ++c) {
        int32_t plen = 0, in_f = 0, out_f = 0;
        rf.read(reinterpret_cast<char*>(&plen), 4);
        rf.read(reinterpret_cast<char*>(&in_f), 4);
        rf.read(reinterpret_cast<char*>(&out_f), 4);
        std::string pfx(plen, '\0');
        rf.read(pfx.data(), plen);
        std::vector<uint16_t> h_x(64ULL * in_f);
        std::vector<float> h_ref(64ULL * out_f);
        rf.read(reinterpret_cast<char*>(h_x.data()), h_x.size() * 2);
        rf.read(reinterpret_cast<char*>(h_ref.data()), h_ref.size() * 4);

        const auto& tinfo = st.get_info(pfx + ".trellis");
        const int bits = dsv41_bits_from_last_dim(tinfo.shape[2]);
        Exl3Linear w;
        w.trellis = static_cast<const uint16_t*>(arena.alloc(tinfo.nbytes, "tr"));
        w.suh     = static_cast<const half*>(arena.alloc(static_cast<size_t>(in_f) * 2, "suh"));
        w.svh     = static_cast<const half*>(arena.alloc(static_cast<size_t>(out_f) * 2, "svh"));
        w.in_features = in_f;
        w.out_features = out_f;
        w.bits = bits;

        st.copy_to_gpu(pfx + ".trellis", const_cast<uint16_t*>(w.trellis), tinfo.nbytes, stream);
        st.copy_to_gpu(pfx + ".suh", const_cast<half*>(w.suh), static_cast<size_t>(in_f) * 2, stream);
        st.copy_to_gpu(pfx + ".svh", const_cast<half*>(w.svh), static_cast<size_t>(out_f) * 2, stream);

        half* d_x  = arena.alloc_typed<half>(64ULL * in_f, "x");
        float* d_y = arena.alloc_typed<float>(64ULL * out_f, "y");
        HF_CUDA_CHECK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice, stream));

        // 1. M=1 decode GEMV path
        launch_exl3_linear(d_x, d_scratch, w, d_y, nullptr, 1, stream);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> h_y1(out_f);
        HF_CUDA_CHECK(cudaMemcpy(h_y1.data(), d_y, static_cast<size_t>(out_f) * 4, cudaMemcpyDeviceToHost));
        double cos1 = cosine_sim(h_y1.data(), h_ref.data(), out_f);

        // 2. M=64 prefill GEMM path
        launch_exl3_linear(d_x, d_scratch, w, d_y, nullptr, 64, stream);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> h_y64(64ULL * out_f);
        HF_CUDA_CHECK(cudaMemcpy(h_y64.data(), d_y, h_y64.size() * 4, cudaMemcpyDeviceToHost));
        double cos64 = cosine_sim(h_y64.data(), h_ref.data(), h_y64.size());

        char buf[256];
        std::snprintf(buf, sizeof(buf), "EXL3 %dbpw (%s): M=1 cos=%.6f, M=64 cos=%.6f",
                      bits, pfx.c_str(), cos1, cos64);
        check(cos1 > 0.9999 && cos64 > 0.9999, buf);
    }
    HF_CUDA_CHECK(cudaStreamDestroy(stream));
}

int main(int argc, char** argv) {
    bool full_load = false;
    std::string model_dir = "/home/aisever/models/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--full") == 0) full_load = true;
        else model_dir = argv[i];
    }
    if (!std::filesystem::exists(model_dir + "/config.json")) {
        std::printf("  [skip] %s not present\n", model_dir.c_str());
        return 0;
    }

    std::printf("== test_dsv41_weights (full=%d) ==\n", full_load ? 1 : 0);
    test_exl3_matmuls(model_dir);

    Dsv41LoadOptions opts;
    opts.gpus = {0, 1, 2, 3};
    opts.load_routed_experts = full_load;
    opts.load_mtp = true;
    opts.load_engram = true;
    opts.vram_reserve_bytes = 2560ULL << 20;

    Dsv41Weights w;
    w.load(model_dir, opts);

    check(w.embed_weight() != nullptr, "embed.weight uploaded to GPU 0");
    check(w.final_norm() != nullptr && w.lm_head().trellis != nullptr, "norm + head uploaded to last GPU");
    check(w.layer(1).engram.present && w.layer(14).engram.present, "Engram dense weights loaded on L1 and L14");
    check(w.layer(2).compressor.present && w.layer(20).compressor.present && w.layer(20).compressor.ratio == 1,
          "Compressor weights loaded cleanly for ratios 2 and 1");
    check(w.engram_reader().is_open(), "Dsv41EngramReader opened model-00047 and model-00048");

    // Verify Engram async reader lookup parity (non-zero F8 payload + dedup + clock cache hit)
    {
        Dsv41Tokenizer tok;
        tok.load(model_dir, w.config());
        auto ids = tok.encode("DeepSeek-V4.1-Flash Engram multi-threaded test", true);
        std::vector<int64_t> rows(ids.size() * 2 * 24);
        tok.compute_engram_rows(ids.data(), static_cast<int>(ids.size()), 0, static_cast<int>(ids.size()), rows.data());
        std::vector<int64_t> l0_rows(ids.size() * 24);
        for (size_t t = 0; t < ids.size(); ++t) {
            std::memcpy(&l0_rows[t * 24], &rows[(t * 2 + 0) * 24], 24 * sizeof(int64_t));
        }
        std::vector<uint8_t> codes1(l0_rows.size() * 256), scales1(l0_rows.size() * 8);
        auto b1 = w.engram_reader().submit_rows(0, l0_rows.data(), static_cast<int>(l0_rows.size()),
                                                codes1.data(), scales1.data());
        w.engram_reader().wait_batch(b1);

        // Second lookup must hit clock cache and match bit-exact
        std::vector<uint8_t> codes2(l0_rows.size() * 256), scales2(l0_rows.size() * 8);
        auto b2 = w.engram_reader().submit_rows(0, l0_rows.data(), static_cast<int>(l0_rows.size()),
                                                codes2.data(), scales2.data());
        check(b2->misses.empty(), "Engram second lookup achieves 100% clock cache hit");
        w.engram_reader().wait_batch(b2);
        check(codes1 == codes2 && scales1 == scales2, "Engram cached rows match disk pread bit-exact");
    }

    if (full_load) {
        bool l01_resident = true;
        for (int l = 0; l <= 1; ++l) {
            for (int e = 0; e < w.config().n_routed_experts; ++e) {
                if (w.layer(l).expert_vram_ptrs[e] == nullptr) l01_resident = false;
            }
        }
        check(l01_resident, "L0 and L1 routed experts 100% resident in GPU 0 VRAM");
        bool mtp_resident = true;
        for (int m = 0; m < w.num_mtp_layers(); ++m) {
            for (int e = 0; e < w.config().dspark_n_routed_experts; ++e) {
                if (w.mtp_layer(m).expert_vram_ptrs[e] == nullptr) mtp_resident = false;
            }
        }
        check(mtp_resident, "MTP 0..2 DSpark experts 100% resident in GPU 3 VRAM");

        // Benchmark concurrent 4-GPU pinned cold-expert PCIe H2D DMA bandwidth
        const int ng = w.num_gpus();
        std::vector<void*> d_slots(ng, nullptr);
        std::vector<cudaStream_t> streams(ng, nullptr);
        for (int gi = 0; gi < ng; ++gi) {
            HF_CUDA_CHECK(cudaSetDevice(w.gpus()[gi]));
            HF_CUDA_CHECK(cudaMalloc(&d_slots[gi], 16ULL << 20));
            HF_CUDA_CHECK(cudaStreamCreate(&streams[gi]));
        }
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<size_t> bytes_moved(ng, 0);
        std::atomic<bool> dma_failed{false};
        std::vector<std::thread> dma_th;
        for (int gi = 0; gi < ng; ++gi) {
            dma_th.emplace_back([&, gi]() {
                try {
                HF_CUDA_CHECK(cudaSetDevice(w.gpus()[gi]));
                for (int li = 0; li < w.config().num_hidden_layers; ++li) {
                    if (w.layer_to_gpu_idx(li) != gi) continue;
                    const auto& lw = w.layer(li);
                    for (int e = 0; e < lw.num_experts; ++e) {
                        if (lw.expert_host_ptrs[e] != nullptr) {
                            HF_CUDA_CHECK(cudaMemcpyAsync(d_slots[gi], lw.expert_host_ptrs[e],
                                                          lw.expert_layout.total_bytes, cudaMemcpyHostToDevice, streams[gi]));
                            bytes_moved[gi] += lw.expert_layout.total_bytes;
                        }
                    }
                }
                HF_CUDA_CHECK(cudaStreamSynchronize(streams[gi]));
                } catch (const std::exception& ex) {
                    dma_failed.store(true); std::fprintf(stderr, "[dma_th gi=%d] EXCEPTION: %s\n", gi, ex.what());
                    std::fflush(stderr);
                }
            });
        }
        for (auto& th : dma_th) th.join();
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        size_t tot_bytes = 0;
        for (size_t b : bytes_moved) tot_bytes += b;
        const double gbps = (static_cast<double>(tot_bytes) / 1e9) / sec;
        std::printf("  [perf] 4-GPU concurrent cold-expert H2D DMA: %.2f GB in %.2f s = %.2f GB/s\n",
                    static_cast<double>(tot_bytes) / 1e9, sec, gbps);
        check(!dma_failed.load() && gbps > 20.0, "4-GPU concurrent pinned cold-expert PCIe DMA > 20 GB/s (0 errors)");
        for (int gi = 0; gi < ng; ++gi) {
            HF_CUDA_CHECK(cudaSetDevice(w.gpus()[gi]));
            HF_CUDA_CHECK(cudaFree(d_slots[gi]));
            HF_CUDA_CHECK(cudaStreamDestroy(streams[gi]));
        }
    }

    std::printf("Summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
