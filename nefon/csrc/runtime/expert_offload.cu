#include "expert_offload.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace hf {

namespace {
constexpr size_t E_ = static_cast<size_t>(ModelConfig::NUM_EXPERTS);
constexpr size_t H_ = static_cast<size_t>(ModelConfig::HIDDEN_SIZE);
constexpr size_t I_ = static_cast<size_t>(ModelConfig::MOE_INTERMEDIATE);
constexpr size_t T_ = MoEWeights::HOST_TRELLIS_BYTES;

// Pointers of a 9-array expert table with `rows` rows starting at `base`.
MoEWeights table_view(uint8_t* base, int rows) {
    MoEWeights v;
    const size_t r = static_cast<size_t>(rows);
    uint8_t* p = base;
    const size_t R_ = MoEWeights::EXPERT_TR_BYTES;                    // 512 KiB per row
    v.gate_trellis = reinterpret_cast<uint16_t*>(p);  p += r * R_;
    v.up_trellis   = reinterpret_cast<uint16_t*>(p);  p += r * R_;
    v.down_trellis = reinterpret_cast<uint16_t*>(p);  p += r * R_;
    v.gate_suh = reinterpret_cast<half*>(p);  p += r * H_ * 2;
    v.gate_svh = reinterpret_cast<half*>(p);  p += r * I_ * 2;
    v.up_suh   = reinterpret_cast<half*>(p);  p += r * H_ * 2;
    v.up_svh   = reinterpret_cast<half*>(p);  p += r * I_ * 2;
    v.down_suh = reinterpret_cast<half*>(p);  p += r * I_ * 2;
    v.down_svh = reinterpret_cast<half*>(p);
    return v;
}

// Source offsets of the 9 arrays of expert `e` inside MoEWeights::host_experts.
struct HostRows {
    const uint8_t* gate_tr; const uint8_t* up_tr; const uint8_t* down_tr;
    const uint8_t* gate_suh; const uint8_t* gate_svh; const uint8_t* up_suh;
    const uint8_t* up_svh; const uint8_t* down_suh; const uint8_t* down_svh;
};
HostRows host_rows(const uint8_t* h, int e) {
    const size_t es = static_cast<size_t>(e);
    const uint8_t* s = h + 3 * T_;
    HostRows r;
    constexpr size_t R_ = MoEWeights::EXPERT_TR_BYTES;   // 512 KiB per expert matrix
    r.gate_tr = h + 0 * T_ + es * R_;
    r.up_tr   = h + 1 * T_ + es * R_;
    r.down_tr = h + 2 * T_ + es * R_;
    r.gate_suh = s + E_ * (0) * 2 + es * H_ * 2;                 // [E*H]
    r.gate_svh = s + E_ * H_ * 2 + es * I_ * 2;                  // [E*I]
    r.up_suh   = s + E_ * (H_ + I_) * 2 + es * H_ * 2;           // [E*H]
    r.up_svh   = s + E_ * (2 * H_ + I_) * 2 + es * I_ * 2;       // [E*I]
    r.down_suh = s + E_ * (2 * H_ + 2 * I_) * 2 + es * I_ * 2;   // [E*I]
    r.down_svh = s + E_ * (2 * H_ + 3 * I_) * 2 + es * H_ * 2;   // [E*H]
    return r;
}
} // namespace

ExpertStager*& expert_stager() {
    static ExpertStager* s = nullptr;
    return s;
}

void ExpertStager::set_hot_set(const std::vector<std::vector<int32_t>>& counts_per_layer, int hot_slots) {
    hot_slots_ = std::max(0, std::min(hot_slots, E));
    hot_slot_.assign(static_cast<size_t>(ModelConfig::NUM_LAYERS) * E, -1);
    if (hot_slots_ == 0) return;
    std::vector<int> order(E);
    for (size_t l = 0; l < counts_per_layer.size() && l < static_cast<size_t>(ModelConfig::NUM_LAYERS); ++l) {
        const auto& c = counts_per_layer[l];
        if (c.size() != E) continue;
        for (int e = 0; e < E; ++e) order[e] = e;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return c[a] > c[b]; });
        for (int r = 0; r < hot_slots_; ++r) {
            if (c[order[r]] <= 0) break; // never-routed experts stay cold
            hot_slot_[l * E + order[r]] = r;
        }
    }
}

void ExpertStager::load_hot_table(MoEWeights& moe, int layer, StaticGpuArena& arena, cudaStream_t stream) {
    if (!moe.experts_on_host() || hot_slots_ == 0) return;
    const int rows = hot_slots_ + S;
    moe.hot_table  = static_cast<uint8_t*>(arena.alloc(MoEWeights::hot_table_bytes(hot_slots_, S), "expert_hot_table", 256));
    moe.hot_slots  = hot_slots_;
    MoEWeights tv = table_view(moe.hot_table, rows);
    int loaded = 0;
    for (int e = 0; e < E; ++e) {
        const int slot = hot_slot_of(layer, e);
        if (slot >= 0) { copy_expert_to_slot_(moe, e, tv, slot, stream); ++loaded; }
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    if ((layer % 8) == 0 || layer == ModelConfig::NUM_LAYERS - 1) {
        std::fprintf(stderr, "[ExpertOffload] Layer %d hot table: %d hot experts (+%d staging rows) = %.2f MiB VRAM\n",
                     layer, loaded, S, double(MoEWeights::hot_table_bytes(hot_slots_, S)) / (1024.0 * 1024.0));
    }
}

void ExpertStager::init(StaticGpuArena& arena) {
    d_stage_ = static_cast<uint8_t*>(arena.alloc(STAGE_BYTES, "expert_staging_table", 256));
    MoEWeights v = table_view(d_stage_, E);
    d_gate_tr_  = const_cast<uint16_t*>(v.gate_trellis);
    d_up_tr_    = const_cast<uint16_t*>(v.up_trellis);
    d_down_tr_  = const_cast<uint16_t*>(v.down_trellis);
    d_gate_suh_ = const_cast<half*>(v.gate_suh);
    d_gate_svh_ = const_cast<half*>(v.gate_svh);
    d_up_suh_   = const_cast<half*>(v.up_suh);
    d_up_svh_   = const_cast<half*>(v.up_svh);
    d_down_suh_ = const_cast<half*>(v.down_suh);
    d_down_svh_ = const_cast<half*>(v.down_svh);
    HF_CUDA_CHECK(cudaHostAlloc(&h_ids_, 1024 * sizeof(int32_t), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaMalloc(&d_lut_, E * sizeof(int32_t)));
    std::fprintf(stderr, "[ExpertOffload] Shared staging table: %.2f MiB VRAM (256 experts x 1.5 MiB trellis + scales); "
                 "hot experts per layer: %d\n",
                 double(STAGE_BYTES) / (1024.0 * 1024.0), hot_slots_);
}

void ExpertStager::release() {
    if (h_ids_) { cudaFreeHost(h_ids_); h_ids_ = nullptr; }
    if (d_lut_) { cudaFree(d_lut_); d_lut_ = nullptr; }
    d_stage_ = nullptr;
}

namespace {
// worklist item: int32 expert_id first; stride passed by the caller (sizeof(MoEExpertWorkItem))
__global__ void remap_worklist_expert_ids_kernel(uint8_t* items, size_t stride, const int32_t* num_items, const int32_t* lut) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= *num_items) return;
    int32_t* e = reinterpret_cast<int32_t*>(items + static_cast<size_t>(i) * stride);
    *e = lut[*e];
}
} // namespace

bool ExpertStager::stage_decode_verify(const MoEWeights& moe, int32_t* d_topk_ids, int n, void* d_items, size_t item_stride,
                                       const int32_t* d_num_items, cudaStream_t stream, MoEWeights* out) {
    if (n > 1024) return false;
    ++verify_calls_;
    HF_CUDA_CHECK(cudaMemcpyAsync(h_ids_, d_topk_ids, static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    count_decode_ids(moe, h_ids_, n);
    const MoEWeights tv = hot_view(moe);
    int32_t* lut = h_ids_ + 512;             // pinned scratch: original id -> row
    for (int e = 0; e < E; ++e) lut[e] = -1;
    int miss_expert[S];
    int n_miss = 0;
    for (int i = 0; i < n; ++i) {
        const int e = h_ids_[i];
        int s = (e >= 0 && e < E) ? hot_slot_of(moe.host_layer, e) : -1;
        if (s < 0) {
            int j = 0;
            while (j < n_miss && miss_expert[j] != e) ++j;
            if (j == n_miss) {
                if (n_miss >= S) { ++verify_fallbacks_; return false; }   // too many distinct misses for the hot table
                miss_expert[n_miss++] = e;
                copy_expert_to_slot_(moe, e, tv, moe.hot_slots + j, stream);
            }
            s = moe.hot_slots + j;
        }
        lut[e] = s;
        h_ids_[i] = s;
    }
    ++verify_hot_calls_;
    verify_misses_ += static_cast<uint64_t>(n_miss);
    experts_staged_ += static_cast<uint64_t>(n_miss);
    bytes_staged_ += static_cast<uint64_t>(n_miss) * (3 * TR + MoEWeights::SC_ROW_BYTES);
    HF_CUDA_CHECK(cudaMemcpyAsync(d_topk_ids, h_ids_, static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_lut_, lut, E * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    remap_worklist_expert_ids_kernel<<<(n + 127) / 128, 128, 0, stream>>>(
        static_cast<uint8_t*>(d_items), item_stride, d_num_items, d_lut_);
    *out = tv;
    return true;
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

MoEWeights ExpertStager::hot_view(const MoEWeights& moe) {
    MoEWeights v = table_view(moe.hot_table, moe.hot_slots + S);
    v.router_gate = moe.router_gate;
    v.shared_expert_gate = moe.shared_expert_gate;
    v.shared_gate = moe.shared_gate;
    v.shared_up = moe.shared_up;
    v.shared_down = moe.shared_down;
    return v;
}

void ExpertStager::copy_expert_(const MoEWeights& moe, int e, cudaStream_t stream) {
    copy_expert_to_slot_(moe, e, table_view(d_stage_, E), e, stream);
}

void ExpertStager::copy_expert_to_slot_(const MoEWeights& moe, int e, const MoEWeights& t, int slot, cudaStream_t stream) {
    const HostRows r = host_rows(moe.host_experts, e);
    const size_t s = static_cast<size_t>(slot);
    HF_CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(const_cast<uint16_t*>(t.gate_trellis)) + s * TR, r.gate_tr, TR, cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(const_cast<uint16_t*>(t.up_trellis)) + s * TR, r.up_tr, TR, cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(const_cast<uint16_t*>(t.down_trellis)) + s * TR, r.down_tr, TR, cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(const_cast<half*>(t.gate_suh) + s * H_, r.gate_suh, H_ * 2, cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(const_cast<half*>(t.gate_svh) + s * I_, r.gate_svh, I_ * 2, cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(const_cast<half*>(t.up_suh) + s * H_, r.up_suh, H_ * 2, cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(const_cast<half*>(t.up_svh) + s * I_, r.up_svh, I_ * 2, cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(const_cast<half*>(t.down_suh) + s * I_, r.down_suh, I_ * 2, cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(const_cast<half*>(t.down_svh) + s * H_, r.down_svh, H_ * 2, cudaMemcpyHostToDevice, stream));
}

void ExpertStager::count_decode_ids(const MoEWeights& moe, const int32_t* ids, int n) {
    if (moe.host_layer < 0) return;
    if (cnt_.empty()) cnt_.assign(ModelConfig::NUM_LAYERS, std::vector<uint32_t>(E, 0));
    auto& c = cnt_[static_cast<size_t>(moe.host_layer)];
    for (int i = 0; i < n; ++i) {
        const int e = ids[i];
        if (e >= 0 && e < E) ++c[e];
    }
}

bool ExpertStager::write_counts(const std::string& path) const {
    if (cnt_.empty()) return false;
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) return false;
    for (size_t l = 0; l < cnt_.size(); ++l) {
        uint64_t total = 0;
        for (uint32_t c : cnt_[l]) total += c;
        if (total == 0) continue;
        std::fprintf(f, "L %zu %llu", l, static_cast<unsigned long long>(total));
        for (uint32_t c : cnt_[l]) std::fprintf(f, " %u", c);
        std::fprintf(f, "\n");
    }
    std::fclose(f);
    std::fprintf(stderr, "[ExpertOffload] Wrote decode expert histogram (%zu layers) to %s\n", cnt_.size(), path.c_str());
    return true;
}

MoEWeights ExpertStager::stage_from_ids(const MoEWeights& moe, const int32_t* d_ids, int n, cudaStream_t stream) {
    if (n > 1024) n = 1024;
    HF_CUDA_CHECK(cudaMemcpyAsync(h_ids_, d_ids, static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    count_decode_ids(moe, h_ids_, n);
    bool need[E];
    for (int e = 0; e < E; ++e) need[e] = false;
    int staged = 0;
    for (int i = 0; i < n; ++i) {
        const int e = h_ids_[i];
        if (e >= 0 && e < E && !need[e]) { need[e] = true; ++staged; }
    }
    // Scale rows of all experts travel as one 3.75 MiB copy (cheaper than 6 tiny copies per expert).
    HF_CUDA_CHECK(cudaMemcpyAsync(d_gate_suh_, moe.host_experts + 3 * T_, MoEWeights::HOST_SCALE_BYTES, cudaMemcpyHostToDevice, stream));
    for (int e = 0; e < E; ++e) {
        if (need[e]) copy_expert_(moe, e, stream);
    }
    ++stage_calls_;
    experts_staged_ += static_cast<uint64_t>(staged);
    bytes_staged_ += MoEWeights::HOST_SCALE_BYTES + static_cast<uint64_t>(staged) * 3 * TR;
    return staged_view(moe);
}

MoEWeights ExpertStager::stage_decode_m1(const MoEWeights& moe, int32_t* d_topk_ids, cudaStream_t stream) {
    HF_CUDA_CHECK(cudaMemcpyAsync(h_ids_, d_topk_ids, 8 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    count_decode_ids(moe, h_ids_, 8);
    const MoEWeights tv = hot_view(moe);
    int32_t mapped[8];
    int miss_expert[8];
    int n_miss = 0;
    for (int i = 0; i < 8; ++i) {
        const int e = h_ids_[i];
        int s = (e >= 0 && e < E) ? hot_slot_of(moe.host_layer, e) : -1;
        if (s >= 0) {
            ++m1_hot_hits_;
        } else {
            ++m1_misses_;
            int j = 0;
            while (j < n_miss && miss_expert[j] != e) ++j;
            if (j == n_miss) { // first time in this call: copy into the next staging row
                miss_expert[n_miss++] = e;
                copy_expert_to_slot_(moe, e, tv, moe.hot_slots + j, stream);
            }
            s = moe.hot_slots + j;
        }
        mapped[i] = s;
    }
    ++m1_calls_;
    experts_staged_ += static_cast<uint64_t>(n_miss);
    bytes_staged_ += static_cast<uint64_t>(n_miss) * (3 * TR + MoEWeights::SC_ROW_BYTES);
    std::memcpy(h_ids_, mapped, sizeof(mapped));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_topk_ids, h_ids_, sizeof(mapped), cudaMemcpyHostToDevice, stream));
    return tv;
}

MoEWeights ExpertStager::stage_from_counts(const MoEWeights& moe, const int32_t* d_counts, cudaStream_t stream) {
    HF_CUDA_CHECK(cudaMemcpyAsync(h_ids_, d_counts, E * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    int staged = 0;
    static const bool* dbg = new bool(std::getenv("NEFON_EXPERT_DEBUG") != nullptr);
    if (*dbg) {
        std::fprintf(stderr, "[ExpertOffload][dbg] stage_from_counts layer=%d nonzero=%d d_gate_suh=%p\n",
                     moe.host_layer, (int)std::count_if(h_ids_, h_ids_ + E, [](int32_t c) { return c > 0; }), (void*)d_gate_suh_);
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(d_gate_suh_, moe.host_experts + 3 * T_, MoEWeights::HOST_SCALE_BYTES, cudaMemcpyHostToDevice, stream));
    for (int e = 0; e < E; ++e) {
        if (h_ids_[e] > 0) {
            if (*dbg && (staged % 64) == 0) std::fprintf(stderr, "[ExpertOffload][dbg]   copying expert %d\n", e);
            copy_expert_(moe, e, stream); ++staged;
        }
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
    const Arr arrs[] = {
        {st.gate_trellis, moe.gate_trellis, T_, "gate_trellis"},
        {st.up_trellis,   moe.up_trellis,   T_, "up_trellis"},
        {st.down_trellis, moe.down_trellis, T_, "down_trellis"},
        {st.gate_suh, moe.gate_suh, E_ * H_ * 2, "gate_suh"}, {st.gate_svh, moe.gate_svh, E_ * I_ * 2, "gate_svh"},
        {st.up_suh,   moe.up_suh,   E_ * H_ * 2, "up_suh"},   {st.up_svh,   moe.up_svh,   E_ * I_ * 2, "up_svh"},
        {st.down_suh, moe.down_suh, E_ * I_ * 2, "down_suh"}, {st.down_svh, moe.down_svh, E_ * H_ * 2, "down_svh"},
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
    // Hot table (if any): every hot row must equal the expert it maps to.
    if (moe.hot_table != nullptr) {
        const MoEWeights tv = hot_view(moe);
        int hot_bad = 0, hot_n = 0;
        for (int e = 0; e < E; ++e) {
            const int slot = hot_slot_of(layer, e);
            if (slot < 0) continue;
            ++hot_n;
            const HostRows r = host_rows(moe.host_experts, e);
            const size_t s = static_cast<size_t>(slot);
            const std::pair<const void*, const void*> chk[] = {
                {reinterpret_cast<const uint8_t*>(tv.gate_trellis) + s * TR, r.gate_tr},
                {reinterpret_cast<const uint8_t*>(tv.up_trellis) + s * TR, r.up_tr},
                {reinterpret_cast<const uint8_t*>(tv.down_trellis) + s * TR, r.down_tr},
                {tv.gate_suh + s * H_, r.gate_suh}, {tv.gate_svh + s * I_, r.gate_svh},
                {tv.up_suh + s * H_, r.up_suh}, {tv.up_svh + s * I_, r.up_svh},
                {tv.down_suh + s * I_, r.down_suh}, {tv.down_svh + s * H_, r.down_svh},
            };
            const size_t nb[] = {TR, TR, TR, H_ * 2, I_ * 2, H_ * 2, I_ * 2, I_ * 2, H_ * 2};
            for (int k = 0; k < 9; ++k) {
                a.resize(nb[k]); b.resize(nb[k]);
                HF_CUDA_CHECK(cudaMemcpy(a.data(), chk[k].first, nb[k], cudaMemcpyDeviceToHost));
                std::memcpy(b.data(), chk[k].second, nb[k]);
                if (std::memcmp(a.data(), b.data(), nb[k]) != 0) ++hot_bad;
            }
        }
        std::fprintf(stderr, "[ExpertOffload][selfcheck] layer %d hot table: %d rows checked, %d mismatches\n", layer, hot_n, hot_bad);
        bad += hot_bad;
    }
    std::fprintf(stderr, "[ExpertOffload][selfcheck] layer %d: %s (%d mismatching arrays)\n", layer,
                 bad == 0 ? "PASS" : "FAIL", bad);
    return bad == 0;
}

} // namespace hf
