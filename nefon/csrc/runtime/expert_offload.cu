#include "expert_offload.cuh"

#include <cstdio>
#include <cstring>
#include <vector>

namespace hf {

ExpertStager*& expert_stager() {
    static ExpertStager* s = nullptr;
    return s;
}

void ExpertStager::init(StaticGpuArena& arena) {
    d_stage_ = static_cast<uint8_t*>(arena.alloc(STAGE_BYTES, "expert_staging_table", 256));
    const size_t T = MoEWeights::HOST_TRELLIS_BYTES;
    const size_t E = static_cast<size_t>(ModelConfig::NUM_EXPERTS);
    const size_t H = static_cast<size_t>(ModelConfig::HIDDEN_SIZE);
    const size_t I = static_cast<size_t>(ModelConfig::MOE_INTERMEDIATE);
    const uint8_t* s = d_stage_ + 3 * T;
    d_gate_tr_  = reinterpret_cast<uint16_t*>(d_stage_ + 0 * T);
    d_up_tr_    = reinterpret_cast<uint16_t*>(d_stage_ + 1 * T);
    d_down_tr_  = reinterpret_cast<uint16_t*>(d_stage_ + 2 * T);
    d_gate_suh_ = reinterpret_cast<half*>(const_cast<uint8_t*>(s));  s += E * H * 2;
    d_gate_svh_ = reinterpret_cast<half*>(const_cast<uint8_t*>(s));  s += E * I * 2;
    d_up_suh_   = reinterpret_cast<half*>(const_cast<uint8_t*>(s));  s += E * H * 2;
    d_up_svh_   = reinterpret_cast<half*>(const_cast<uint8_t*>(s));  s += E * I * 2;
    d_down_suh_ = reinterpret_cast<half*>(const_cast<uint8_t*>(s));  s += E * I * 2;
    d_down_svh_ = reinterpret_cast<half*>(const_cast<uint8_t*>(s));  s += E * H * 2;
    HF_CUDA_CHECK(cudaHostAlloc(&h_ids_, 1024 * sizeof(int32_t), cudaHostAllocDefault));
    std::fprintf(stderr, "[ExpertOffload] Staging table: %.2f MiB VRAM (256 experts x 1.5 MiB trellis + scales)\n",
                 double(STAGE_BYTES) / (1024.0 * 1024.0));
}

void ExpertStager::release() {
    if (h_ids_) { cudaFreeHost(h_ids_); h_ids_ = nullptr; }
    d_stage_ = nullptr;
}

MoEWeights ExpertStager::staged_view(const MoEWeights& moe) const {
    MoEWeights v = moe;
    v.gate_trellis = d_gate_tr_;
    v.up_trellis   = d_up_tr_;
    v.down_trellis = d_down_tr_;
    v.gate_suh = d_gate_suh_;
    v.gate_svh = d_gate_svh_;
    v.up_suh   = d_up_suh_;
    v.up_svh   = d_up_svh_;
    v.down_suh = d_down_suh_;
    v.down_svh = d_down_svh_;
    v.host_experts = nullptr; // the view is self-contained (VRAM)
    return v;
}

void ExpertStager::copy_expert_(const MoEWeights& moe, int e, cudaStream_t stream) {
    const size_t T = MoEWeights::HOST_TRELLIS_BYTES;
    const uint8_t* h = moe.host_experts;
    HF_CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(d_gate_tr_) + e * TR, h + 0 * T + e * TR, TR,
                                  cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(d_up_tr_) + e * TR, h + 1 * T + e * TR, TR,
                                  cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(d_down_tr_) + e * TR, h + 2 * T + e * TR, TR,
                                  cudaMemcpyHostToDevice, stream));
}

MoEWeights ExpertStager::stage_from_ids(const MoEWeights& moe, const int32_t* d_ids, int n, cudaStream_t stream) {
    if (n > 1024) n = 1024;
    HF_CUDA_CHECK(cudaMemcpyAsync(h_ids_, d_ids, static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    bool need[E];
    for (int e = 0; e < E; ++e) need[e] = false;
    int staged = 0;
    for (int i = 0; i < n; ++i) {
        const int e = h_ids_[i];
        if (e >= 0 && e < E && !need[e]) { need[e] = true; ++staged; }
    }
    // Scale rows of all experts travel as one 3.75 MiB copy (cheaper than 6 tiny copies per expert).
    HF_CUDA_CHECK(cudaMemcpyAsync(d_gate_suh_, moe.host_experts + 3 * MoEWeights::HOST_TRELLIS_BYTES,
                                  MoEWeights::HOST_SCALE_BYTES, cudaMemcpyHostToDevice, stream));
    for (int e = 0; e < E; ++e) {
        if (need[e]) copy_expert_(moe, e, stream);
    }
    ++stage_calls_;
    experts_staged_ += static_cast<uint64_t>(staged);
    bytes_staged_ += MoEWeights::HOST_SCALE_BYTES + static_cast<uint64_t>(staged) * 3 * TR;
    return staged_view(moe);
}

MoEWeights ExpertStager::stage_from_counts(const MoEWeights& moe, const int32_t* d_counts, cudaStream_t stream) {
    HF_CUDA_CHECK(cudaMemcpyAsync(h_ids_, d_counts, E * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    int staged = 0;
    HF_CUDA_CHECK(cudaMemcpyAsync(d_gate_suh_, moe.host_experts + 3 * MoEWeights::HOST_TRELLIS_BYTES,
                                  MoEWeights::HOST_SCALE_BYTES, cudaMemcpyHostToDevice, stream));
    for (int e = 0; e < E; ++e) {
        if (h_ids_[e] > 0) { copy_expert_(moe, e, stream); ++staged; }
    }
    ++stage_calls_;
    experts_staged_ += static_cast<uint64_t>(staged);
    bytes_staged_ += MoEWeights::HOST_SCALE_BYTES + static_cast<uint64_t>(staged) * 3 * TR;
    return staged_view(moe);
}

bool ExpertStager::selfcheck(const MoEWeights& moe, int layer, cudaStream_t stream) {
    if (!moe.experts_on_host() || moe.gate_trellis == nullptr) {
        std::fprintf(stderr, "[ExpertOffload][selfcheck] layer %d: skipped (needs host + VRAM copies)\n", layer);
        return false;
    }
    int32_t* d_all = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d_all, E * sizeof(int32_t)));
    for (int e = 0; e < E; ++e) h_ids_[e] = e;
    HF_CUDA_CHECK(cudaMemcpyAsync(d_all, h_ids_, E * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    stage_from_ids(moe, d_all, E, stream);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaFree(d_all);

    const MoEWeights st = staged_view(moe);
    struct Arr { const void* staged; const void* resident; size_t bytes; const char* name; };
    const size_t E57 = static_cast<size_t>(E);
    const size_t H = static_cast<size_t>(ModelConfig::HIDDEN_SIZE), I = static_cast<size_t>(ModelConfig::MOE_INTERMEDIATE);
    const Arr arrs[] = {
        {st.gate_trellis, moe.gate_trellis, MoEWeights::HOST_TRELLIS_BYTES, "gate_trellis"},
        {st.up_trellis,   moe.up_trellis,   MoEWeights::HOST_TRELLIS_BYTES, "up_trellis"},
        {st.down_trellis, moe.down_trellis, MoEWeights::HOST_TRELLIS_BYTES, "down_trellis"},
        {st.gate_suh, moe.gate_suh, E57 * H * 2, "gate_suh"}, {st.gate_svh, moe.gate_svh, E57 * I * 2, "gate_svh"},
        {st.up_suh,   moe.up_suh,   E57 * H * 2, "up_suh"},   {st.up_svh,   moe.up_svh,   E57 * I * 2, "up_svh"},
        {st.down_suh, moe.down_suh, E57 * I * 2, "down_suh"}, {st.down_svh, moe.down_svh, E57 * H * 2, "down_svh"},
    };
    int bad = 0;
    std::vector<uint8_t> a, b;
    for (const Arr& ar : arrs) {
        const size_t bytes = ar.bytes;
        a.resize(bytes); b.resize(bytes);
        HF_CUDA_CHECK(cudaMemcpy(a.data(), ar.staged,   bytes, cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(b.data(), ar.resident, bytes, cudaMemcpyDeviceToHost));
        const bool same = std::memcmp(a.data(), b.data(), bytes) == 0;
        std::fprintf(stderr, "[ExpertOffload][selfcheck] layer %d %-13s %7.2f MiB %s\n", layer, ar.name,
                     double(bytes) / (1024.0 * 1024.0), same ? "IDENTICAL" : "MISMATCH");
        if (!same) ++bad;
    }
    std::fprintf(stderr, "[ExpertOffload][selfcheck] layer %d: %s (%d mismatching arrays)\n", layer,
                 bad == 0 ? "PASS" : "FAIL", bad);
    return bad == 0;
}

} // namespace hf
