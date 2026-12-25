#include "nemochonk_engine.hpp"
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__) && defined(__AVX512F__)
#include "nemochonk_avx512_sparse_mqa.hpp"
#define NEFON_ENGINE_HAS_AVX512_MQA_HDR 1
#else
#define NEFON_ENGINE_HAS_AVX512_MQA_HDR 0
#endif
#include "env_compat.hpp"
#include "nemochonk_1m_safety.hpp"
#include "exl3_format.hpp"
#include "mslot_arena_cache.hpp"
#include "nemochonk_kernels.cuh"
#include "nemochonk_draft_head_16k.hpp"
#include "nemochonk_stream_index.hpp"
#include "nemochonk_exact_union.hpp"
#include "nemochonk_longctx_4m_controller.hpp"
#include "settings_registry.hpp"
#ifdef NEFON_HAS_GDP_WY_WMMA
#include "nemochonk_gdp_wy_wmma.cuh"
#endif
#if defined(NEFON_HAS_OPUS_K1_K2_K3) && NEFON_HAS_OPUS_K1_K2_K3
#include "nemochonk_opus_k1_moe_wmma.cuh"
#include "nemochonk_opus_k3_fused_norm_wht.cuh"
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <unordered_map>

#if defined(_WIN32)
#include "win_compat.hpp"
#include <io.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace hf {
Hash128 blake3_128_chain(const Hash128& parent, const int64_t* tokens, int count);
extern cublasHandle_t g_exl3_prefill_cublas;

bool launch_exl3_linear_clamped_relu2_wht128_f16(
    const half* x_rot,
    void* scratch,
    size_t scratch_bytes,
    const Exl3Linear& w1,
    const half* w2_suh,
    float clamp_scale,
    half* a1_rot_out,
    int M,
    cudaStream_t stream);

bool launch_exl3_linear_prefill_cublas_budget(
    const half* x_rot,
    void* scratch,
    size_t scratch_bytes,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream,
    int y_row_stride,
    int min_m);

void launch_exl3_linear_prefill_budget(
    const half* x,
    void* scratch,
    size_t explicit_scratch_bytes,
    const Exl3Linear& w,
    float* y_f32,
    half* y_f16,
    int M,
    cudaStream_t stream,
    bool input_prerotated,
    int y_row_stride);
} // namespace hf

namespace hf {
namespace nemochonk {

// nemochonk_runtime_lora.cu
bool launch_nemochonk_runtime_lora_3slot_clamped_relu2_wht128_f16(
    const RuntimeLoRASlotDesc* d_slot0_table,
    const RuntimeLoRASlotDesc* d_slot1_table,
    const RuntimeLoRASlotDesc* const* d_slot2_ptr,
    int slot_idx,
    const float* x,
    float* y,
    const half* w2_suh,
    half* a1_rot,
    int M,
    int in_dim,
    int out_dim,
    float clamp_scale,
    bool keep_act,
    float* d_tmp,
    int tmp_stride_per_slot,
    cudaStream_t stream,
    const uint8_t* d_row_phase_flags);

// nemochonk_quant.cu
void set_exl3_linear_scratch_limit(const void* begin, const void* end) noexcept;

bool launch_nemochonk_runtime_lora_qkvz_wmma_3slot(
    const RuntimeLoRASlotDesc* d_slot0_table,
    const RuntimeLoRASlotDesc* d_slot1_table,
    const RuntimeLoRASlotDesc* const* d_slot2_ptr,
    const int* slot_idxs,
    float* const* ys,
    const int* out_dims,
    const int* y_strides,
    int num_targets,
    const float* x,
    int M,
    int in_dim,
    float* d_tmp,
    int tmp_stride_per_slot,
    size_t tmp_capacity_floats,
    cudaStream_t stream,
    const uint8_t* d_row_phase_flags,
    const int32_t* d_early_stop);

struct NemoChonkEngine::CpuMqaState {
#if NEFON_ENGINE_HAS_AVX512_MQA_HDR
    std::vector<avx512_mqa::LayerMqaScratch> scratches;
#endif
    uint8_t* h_idx_layer_bounces = nullptr;      // contiguous num_layers * per_layer_bytes mapped pinned host RAM
    uint8_t* d_idx_layer_bounces = nullptr;      // mapped device view of h_idx_layer_bounces
    size_t idx_bounce_per_layer_bytes = 0;       // 4 KiB aligned (<= 8 MiB -> 116,508 i4 rows/layer)
    int idx_bounce_per_layer_rows = 0;
    int idx_bounce_num_layers = 0;
    std::vector<int> pageable_idx_bounce_valid_rows_;

    void release_idx_layer_bounces() noexcept {
        if (h_idx_layer_bounces) {
            (void)cudaFreeHost(h_idx_layer_bounces);
            h_idx_layer_bounces = nullptr;
        }
        d_idx_layer_bounces = nullptr;
        idx_bounce_per_layer_bytes = 0;
        idx_bounce_per_layer_rows = 0;
        idx_bounce_num_layers = 0;
        pageable_idx_bounce_valid_rows_.clear();
    }
    void reset_idx_bounce_valid() noexcept {
        std::fill(pageable_idx_bounce_valid_rows_.begin(), pageable_idx_bounce_valid_rows_.end(), 0);
    }
    uint8_t* h_idx_layer_slice(int idx_o) const noexcept {
        return (h_idx_layer_bounces && idx_o >= 0 && idx_o < idx_bounce_num_layers)
            ? (h_idx_layer_bounces + static_cast<size_t>(idx_o) * idx_bounce_per_layer_bytes)
            : nullptr;
    }
    uint8_t* d_idx_layer_slice(int idx_o) const noexcept {
        return (d_idx_layer_bounces && idx_o >= 0 && idx_o < idx_bounce_num_layers)
            ? (d_idx_layer_bounces + static_cast<size_t>(idx_o) * idx_bounce_per_layer_bytes)
            : nullptr;
    }
    size_t total_idx_layer_bounce_bytes() const noexcept {
        return (h_idx_layer_bounces && idx_bounce_num_layers > 0)
            ? (static_cast<size_t>(idx_bounce_num_layers) * idx_bounce_per_layer_bytes)
            : 0ULL;
    }
    bool has_mqa_scratches() const noexcept {
#if NEFON_ENGINE_HAS_AVX512_MQA_HDR
        return !scratches.empty();
#else
        return false;
#endif
    }
    ~CpuMqaState() { release_idx_layer_bounces(); }
};

namespace {

// W14-4: Unpinned page-aligned host DDR5 allocation (mmap + MADV_HUGEPAGE on Linux,
// VirtualAlloc on Windows) — 0 B pinned RAM, completely bypasses WSL2 6.00 GiB d3dkmthk cap.
inline uint8_t* alloc_unpinned_ddr5_thp(size_t bytes) noexcept {
    if (bytes == 0) return nullptr;
    constexpr size_t kPageAlign = 4096ULL;
    const size_t aligned_bytes = (bytes + kPageAlign - 1ULL) & ~(kPageAlign - 1ULL);
#if defined(_WIN32)
    void* p = ::VirtualAlloc(nullptr, aligned_bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    return static_cast<uint8_t*>(p);
#else
    void* p = ::mmap(nullptr, aligned_bytes, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED || p == nullptr) return nullptr;
#if defined(MADV_HUGEPAGE)
    (void)::madvise(p, aligned_bytes, MADV_HUGEPAGE);
#endif
    return static_cast<uint8_t*>(p);
#endif
}

inline void free_unpinned_ddr5_thp(uint8_t* ptr, size_t bytes) noexcept {
    if (!ptr) return;
#if defined(_WIN32)
    (void)bytes;
    (void)::VirtualFree(ptr, 0, MEM_RELEASE);
#else
    constexpr size_t kPageAlign = 4096ULL;
    const size_t aligned_bytes = (bytes + kPageAlign - 1ULL) & ~(kPageAlign - 1ULL);
    if (aligned_bytes > 0) {
        (void)::munmap(ptr, aligned_bytes);
    }
#endif
}

struct ScopedBlock3AllSparse {
    bool& ref;
    bool prev = false;
    ScopedBlock3AllSparse(bool& target, bool val) noexcept : ref(target), prev(target) {
        ref = val;
    }
    ~ScopedBlock3AllSparse() noexcept {
        ref = prev;
    }
};

template <typename Fn>
void parallel_rows(int n, int max_threads, Fn&& fn) {
    if (n <= 0) return;
    const int nt = std::max(1, std::min(n, max_threads));
    if (nt <= 1) {
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(size_t(nt - 1));
    for (int t = 1; t < nt; ++t) {
        workers.emplace_back([&, t, nt]() {
            const int i0 = (t * n) / nt;
            const int i1 = ((t + 1) * n) / nt;
            for (int i = i0; i < i1; ++i) fn(i);
        });
    }
    const int i1_0 = n / nt;
    for (int i = 0; i < i1_0; ++i) fn(i);
    for (auto& w : workers) w.join();
}

// Note: reuse hf::nemochonk::fp16_bits_to_f32 (from nemochonk_opdiag_shadow.hpp via nemochonk_moe_pool.cuh).

__global__ __launch_bounds__(1)
void nemochonk_gdp_wy_set_scalars_kernel(
    int32_t* __restrict__ d_old,
    int32_t* __restrict__ d_acc,
    int32_t old_val,
    int32_t acc_val)
{
    if (threadIdx.x == 0) {
        if (d_old) *d_old = old_val;
        if (d_acc) *d_acc = acc_val;
    }
}

__global__ __launch_bounds__(1)
void nemochonk_gdp_wy_set_committed_kernel(
    int32_t* __restrict__ d_comm,
    int32_t val)
{
    if (threadIdx.x == 0 && d_comm) {
        *d_comm = val;
    }
}

struct Pb64LogState {
    bool active_logged = false;
    bool inactive_logged = false;
    bool diag_logged = false;
};
static std::mutex g_pb64_log_state_mtx;
static std::unordered_map<const void*, Pb64LogState> g_pb64_log_state_map;

inline bool pb64_mark_inactive_logged(const void* key) {
    std::lock_guard<std::mutex> lk(g_pb64_log_state_mtx);
    Pb64LogState& st = g_pb64_log_state_map[key];
    if (st.inactive_logged) return false;
    st.inactive_logged = true;
    return true;
}

inline bool pb64_mark_active_logged(const void* key) {
    std::lock_guard<std::mutex> lk(g_pb64_log_state_mtx);
    Pb64LogState& st = g_pb64_log_state_map[key];
    if (st.active_logged) return false;
    st.active_logged = true;
    return true;
}

inline bool pb64_mark_diag_logged(const void* key) {
    std::lock_guard<std::mutex> lk(g_pb64_log_state_mtx);
    Pb64LogState& st = g_pb64_log_state_map[key];
    if (st.diag_logged) return false;
    st.diag_logged = true;
    return true;
}

inline void erase_pb64_log_state(const void* key) {
    std::lock_guard<std::mutex> lk(g_pb64_log_state_mtx);
    g_pb64_log_state_map.erase(key);
}

std::string derive_qscale_name(const std::string& weight_name) {
    static constexpr const char kSuffix[] = ".weight";
    if (weight_name.size() >= sizeof(kSuffix) - 1 &&
        weight_name.compare(weight_name.size() - (sizeof(kSuffix) - 1),
                            sizeof(kSuffix) - 1, kSuffix) == 0) {
        return weight_name.substr(0, weight_name.size() - (sizeof(kSuffix) - 1)) + ".qscale_weight";
    }
    return weight_name + ".qscale_weight";
}

__global__ __launch_bounds__(256)
void nemochonk_argmax_batch_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_argmax,
    int M,
    int V,
    int banned_tok,
    bool mask_reserved_992_995,
    int banned_tok2)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* row = logits + size_t(m) * size_t(V);

    float bv = -FLT_MAX;
    int32_t bi = first_unbanned_token(V, banned_tok, banned_tok2);
    for (int i = tid; i < V; i += 256) {
        if (is_argmax_masked_token(i, V, banned_tok, banned_tok2, mask_reserved_992_995)) continue;
        const float v = row[i];
        if (v > bv) {
            bv = v;
            bi = i;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = sv[0];
        int32_t fi = si[0];
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > fv || (sv[w] == fv && si[w] < fi)) {
                fv = sv[w];
                fi = si[w];
            }
        }
        out_argmax[m] = fi;
    }
}

constexpr int ARGMAX_STAGE1_CHUNKS = 64;

__global__ __launch_bounds__(256)
void nemochonk_argmax_stage1_kernel(
    const float* __restrict__ logits,
    float* __restrict__ stage_vals,
    int32_t* __restrict__ stage_idx,
    int M,
    int V,
    int banned_tok,
    bool mask_reserved_992_995,
    int banned_tok2)
{
    const int c = blockIdx.x;
    const int m = blockIdx.y;
    if (m >= M || c >= ARGMAX_STAGE1_CHUNKS) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int chunk_len = (V + ARGMAX_STAGE1_CHUNKS - 1) / ARGMAX_STAGE1_CHUNKS;
    const int start = c * chunk_len;
    const int end = (start + chunk_len < V) ? (start + chunk_len) : V;
    const float* row = logits + size_t(m) * size_t(V);

    float bv = -FLT_MAX;
    int32_t bi = 0x7FFFFFFF;
    for (int i = start + tid; i < end; i += 256) {
        if (is_argmax_masked_token(i, V, banned_tok, banned_tok2, mask_reserved_992_995)) continue;
        const float v = row[i];
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = sv[0];
        int32_t fi = si[0];
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > fv || (sv[w] == fv && si[w] < fi)) {
                fv = sv[w];
                fi = si[w];
            }
        }
        const size_t o = size_t(m) * size_t(ARGMAX_STAGE1_CHUNKS) + size_t(c);
        stage_vals[o] = fv;
        stage_idx[o] = fi;
    }
}

__global__ __launch_bounds__(64)
void nemochonk_argmax_stage2_kernel(
    const float* __restrict__ stage_vals,
    const int32_t* __restrict__ stage_idx,
    int32_t* __restrict__ out_argmax,
    int M,
    int V,
    int banned_tok,
    int banned_tok2)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const size_t o = size_t(m) * size_t(ARGMAX_STAGE1_CHUNKS) + size_t(tid);
    float bv = stage_vals[o];
    int32_t bi = stage_idx[o];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[2];
    __shared__ int32_t si[2];
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = sv[0];
        int32_t fi = si[0];
        if (sv[1] > fv || (sv[1] == fv && si[1] < fi)) {
            fv = sv[1];
            fi = si[1];
        }
        if (fi == 0x7FFFFFFF) {
            fi = first_unbanned_token(V, banned_tok, banned_tok2);
        }
        out_argmax[m] = fi;
    }
}

void launch_argmax_batch(
    const float* logits,
    int32_t* out_argmax,
    int M,
    int V,
    cudaStream_t stream,
    int banned_tok = -1,
    float* stage_vals = nullptr,
    int32_t* stage_idx = nullptr,
    bool mask_reserved_992_995 = false,
    int banned_tok2 = -1)
{
    if (M <= 0 || V <= 0) return;
    static const bool use_two_stage = []() {
        const char* s = hf::env::get("NEFON_TWO_STAGE_ARGMAX");
        if (!s || !s[0]) return true;
        return std::atoi(s) != 0;
    }();
    if (use_two_stage && stage_vals != nullptr && stage_idx != nullptr &&
        M <= (NemoChonkEngine::MAX_SPEC_K + 1) && V >= 4096) {
        const dim3 grid1(ARGMAX_STAGE1_CHUNKS, M);
        nemochonk_argmax_stage1_kernel<<<grid1, 256, 0, stream>>>(
            logits, stage_vals, stage_idx, M, V, banned_tok, mask_reserved_992_995, banned_tok2);
        nemochonk_argmax_stage2_kernel<<<M, 64, 0, stream>>>(stage_vals, stage_idx, out_argmax, M, V, banned_tok, banned_tok2);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    nemochonk_argmax_batch_kernel<<<M, 256, 0, stream>>>(
        logits, out_argmax, M, V, banned_tok, mask_reserved_992_995, banned_tok2);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// 1-CTA Wave32 argmax + exact softmax probability over d_logits[V] (used by draft_mtp when M654 is active).
__global__ __launch_bounds__(256)
void nemochonk_argmax_prob_f32_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_tok,
    float* __restrict__ out_prob,
    int V,
    bool mask_reserved_992_995,
    const int32_t* __restrict__ d_early_stop)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int i = tid; i < V; i += 256) {
        if (mask_reserved_992_995 && i >= kReservedMaskLo && i <= kReservedMaskHi) continue;
        const float v = logits[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    __shared__ float s_max;
    __shared__ int32_t s_arg;
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = s_val[0];
        int32_t fi = s_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) {
                fv = s_val[w];
                fi = s_idx[w];
            }
        }
        s_max = fv;
        s_arg = fi;
    }
    __syncthreads();
    const float mx = s_max;
    float sumexp = 0.0f;
    for (int i = tid; i < V; i += 256) {
        if (mask_reserved_992_995 && i >= kReservedMaskLo && i <= kReservedMaskHi) continue;
        sumexp += __expf(logits[i] - mx);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sumexp += __shfl_down_sync(0xFFFFFFFFu, sumexp, off);
    }
    if (lane == 0) s_val[warp] = sumexp;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_val[w];
        *out_tok = s_arg;
        *out_prob = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
    }
}

void launch_argmax_prob_f32(
    const float* logits,
    int32_t* out_tok,
    float* out_prob,
    int V,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr,
    bool mask_reserved_992_995 = false)
{
    if (V <= 0 || !logits || !out_tok || !out_prob) return;
    nemochonk_argmax_prob_f32_kernel<<<1, 256, 0, stream>>>(
        logits, out_tok, out_prob, V, mask_reserved_992_995, d_early_stop);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ __launch_bounds__(256)
void pack_qkv_rows_f32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int M,
    int q_dim,
    int k_dim,
    int v_dim)
{
    const int C = q_dim + k_dim + v_dim;
    const size_t total = size_t(M) * size_t(C);
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int m = static_cast<int>(idx / size_t(C));
    const int c = static_cast<int>(idx - size_t(m) * size_t(C));
    float val = 0.0f;
    if (c < q_dim) {
        val = q[size_t(m) * size_t(q_dim) + size_t(c)];
    } else if (c < q_dim + k_dim) {
        val = k[size_t(m) * size_t(k_dim) + size_t(c - q_dim)];
    } else {
        val = v[size_t(m) * size_t(v_dim) + size_t(c - q_dim - k_dim)];
    }
    out[idx] = val;
}

void launch_pack_qkv_rows_f32(
    const float* q,
    const float* k,
    const float* v,
    float* out,
    int M,
    int q_dim,
    int k_dim,
    int v_dim,
    cudaStream_t stream)
{
    const size_t total = size_t(M) * size_t(q_dim + k_dim + v_dim);
    if (total == 0) return;
    pack_qkv_rows_f32_kernel<<<int((total + 255) / 256), 256, 0, stream>>>(
        q, k, v, out, M, q_dim, k_dim, v_dim);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ __launch_bounds__(256)
void concat_pair_rows_f32_vec4_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int H4)
{
    const int m = blockIdx.y;
    const int c4 = int(blockIdx.x) * blockDim.x + threadIdx.x;
    const int two_h4 = H4 * 2;
    if (c4 >= two_h4) return;
    const float4* src = (c4 < H4)
        ? (reinterpret_cast<const float4*>(a) + size_t(m) * size_t(H4) + size_t(c4))
        : (reinterpret_cast<const float4*>(b) + size_t(m) * size_t(H4) + size_t(c4 - H4));
    reinterpret_cast<float4*>(out)[size_t(m) * size_t(two_h4) + size_t(c4)] = *src;
}

__global__ __launch_bounds__(256)
void concat_pair_rows_f32_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int M,
    int H)
{
    const int two_h = H * 2;
    const size_t total = size_t(M) * size_t(two_h);
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int m = static_cast<int>(idx / size_t(two_h));
    const int c = static_cast<int>(idx - size_t(m) * size_t(two_h));
    out[idx] = (c < H)
        ? a[size_t(m) * size_t(H) + size_t(c)]
        : b[size_t(m) * size_t(H) + size_t(c - H)];
}

void launch_concat_pair_rows_f32(
    const float* a,
    const float* b,
    float* out,
    int M,
    int H,
    cudaStream_t stream)
{
    if (M <= 0 || H <= 0) return;
    if (((H & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(a) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(b) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u)) {
        const int H4 = H >> 2;
        const dim3 grid(static_cast<unsigned int>((H4 * 2 + 255) / 256), static_cast<unsigned int>(M));
        concat_pair_rows_f32_vec4_kernel<<<grid, 256, 0, stream>>>(a, b, out, H4);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    const size_t total = size_t(M) * size_t(H) * 2ULL;
    concat_pair_rows_f32_kernel<<<int((total + 255) / 256), 256, 0, stream>>>(
        a, b, out, M, H);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ __launch_bounds__(1)
void nemochonk_inc_i32_kernel(int32_t* p) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        p[0] += 1;
    }
}

__global__ __launch_bounds__(1)
void nemochonk_set_dec_i32_kernel(const int32_t* __restrict__ src, int32_t* __restrict__ dst) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        dst[0] = src[0] - 1;
    }
}

__global__ __launch_bounds__(32)
void nemochonk_set_mtp_dig_pos_kernel(
    const int32_t* __restrict__ src_pos,
    int32_t* __restrict__ dst_write_pos,
    int32_t* __restrict__ dst_score_pos,
    int M, int cap,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    if (d_early_stop != nullptr && d_early_stop[0] != 0) return;
    if (cap <= 0) return;
    const int t = static_cast<int>(threadIdx.x);
    const int base = src_pos[0];
    if (t < M && dst_write_pos != nullptr) {
        const int p = base + t;
        dst_write_pos[t] = (p >= 0) ? (p % cap) : 0;
    }
    if (t == 0 && dst_score_pos != nullptr) {
        dst_score_pos[0] = (base < 0) ? 0 : ((base >= cap) ? (cap - 1) : base);
    }
}

// W8-4 (FIX 1) + W9-3 (PF-7 PR-W9-2): Remap DIG-MTP indexer ring-slot topk indices to
// linear KV rows (kv_is_ring=false) or ring slots in d_mtp_kv_cache_ (kv_is_ring=true).
// When base < cap (ring not wrapped), topk indices are already in [0, base] and left untouched.
// When base >= cap and cap <= topk_cap, fills topk[0..cap-1] = {base-i} (linear) or
// {(base-i) % cap} (ring) and sets topk_counts[0] = cap (no stale ring dependency).
// When base >= cap and cap > topk_cap, maps each valid ring slot s in [0, cap) to its latest
// linear KV row base - ((base - s) mod cap) (linear) or preserves s directly (ring);
// invalid slots become -1.
__global__ __launch_bounds__(256)
void nemochonk_remap_mtp_dig_topk_kernel(
    const int32_t* __restrict__ d_pos,
    int host_pos,
    int32_t* __restrict__ topk_idx,
    int32_t* __restrict__ topk_counts,
    int cap,
    int topk_cap,
    const int32_t* __restrict__ d_early_stop = nullptr,
    bool kv_is_ring = false)
{
    if (d_early_stop != nullptr && d_early_stop[0] != 0) return;
    if (cap <= 0 || topk_cap <= 0 || topk_idx == nullptr) return;
    const int base = (d_pos != nullptr) ? d_pos[0] : host_pos;
    if (base < cap) return;
    const int tid = static_cast<int>(threadIdx.x);
    if (cap <= topk_cap) {
        for (int i = tid; i < cap; i += static_cast<int>(blockDim.x)) {
            if (kv_is_ring) {
                int slot = (base - i) % cap;
                if (slot < 0) slot += cap;
                topk_idx[i] = slot;
            } else {
                topk_idx[i] = base - i;
            }
        }
        if (tid == 0 && topk_counts != nullptr) {
            topk_counts[0] = cap;
        }
        return;
    }
    const int raw_n = (topk_counts != nullptr) ? topk_counts[0] : topk_cap;
    const int n = (raw_n < 0) ? 0 : ((raw_n > topk_cap) ? topk_cap : raw_n);
    for (int i = tid; i < n; i += static_cast<int>(blockDim.x)) {
        const int s = topk_idx[i];
        if (s < 0 || s >= cap) {
            topk_idx[i] = -1;
        } else if (kv_is_ring) {
            topk_idx[i] = s;
        } else {
            int diff = (base - s) % cap;
            if (diff < 0) diff += cap;
            const int mapped = base - diff;
            topk_idx[i] = (mapped >= 0 && mapped <= base) ? mapped : -1;
        }
    }
}

__device__ __forceinline__ float fp16_bits_to_f32_dev(uint16_t h) noexcept {
    const uint32_t sign = (uint32_t(h) & 0x8000u) << 16;
    const uint32_t exp = (uint32_t(h) >> 10) & 0x1Fu;
    const uint32_t mant = uint32_t(h) & 0x3FFu;
    uint32_t f_bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            f_bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 113;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3FFu;
            f_bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        f_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return __uint_as_float(f_bits);
}

// Fused speculative MTP input prep inside verify_graph_cache_[M]:
//   e = mapped_embed_lookup(d_tok_ids[m])
//   h = (m == 0) ? d_last_trunk_hidden : d_verify_hiddens[m - 1]
//   d_mtp_cat[m, 0..H-1]   = rmsnorm(e, norm_e, eps)
//   d_mtp_cat[m, H..2H-1]  = rmsnorm(h, norm_h, eps)
// Replaces 2x D2D + 1x H2D + embed_lookup + norm_e + norm_h + concat_pair_rows (7 -> 1 launch!).
template <int DTYPE_CODE>
__global__ __launch_bounds__(256)
void nemochonk_mtp_prep_cat_rmsnorm_kernel(
    const void* __restrict__ emb,
    const int32_t* __restrict__ d_tok_ids,
    const float* __restrict__ d_last_trunk_hidden,
    const float* __restrict__ d_verify_hiddens,
    const float* __restrict__ norm_e,
    const float* __restrict__ norm_h,
    float* __restrict__ d_mtp_cat,
    int H,
    int row_elems,
    int V,
    float eps)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    int32_t tid_tok = d_tok_ids[m];
    if (tid_tok < 0 || tid_tok >= V) tid_tok = 0;

    const float* h_src = (m == 0)
        ? d_last_trunk_hidden
        : (d_verify_hiddens + size_t(m - 1) * size_t(H));
    float* out_e = d_mtp_cat + size_t(m) * size_t(2 * H);
    float* out_h = out_e + H;

    const size_t row_off = size_t(tid_tok) * size_t(row_elems);
    float sq_e = 0.0f;
    float sq_h = 0.0f;

    if constexpr (DTYPE_CODE == 0) {
        const uint16_t* e_src = static_cast<const uint16_t*>(emb) + row_off;
        for (int d = tid; d < H; d += 256) {
            const float ev = __uint_as_float(uint32_t(e_src[d]) << 16);
            const float hv = h_src[d];
            out_e[d] = ev;
            out_h[d] = hv;
            sq_e = fmaf(ev, ev, sq_e);
            sq_h = fmaf(hv, hv, sq_h);
        }
    } else if constexpr (DTYPE_CODE == 1) {
        const float* e_src = static_cast<const float*>(emb) + row_off;
        for (int d = tid; d < H; d += 256) {
            const float ev = e_src[d];
            const float hv = h_src[d];
            out_e[d] = ev;
            out_h[d] = hv;
            sq_e = fmaf(ev, ev, sq_e);
            sq_h = fmaf(hv, hv, sq_h);
        }
    } else {
        const uint16_t* e_src = static_cast<const uint16_t*>(emb) + row_off;
        for (int d = tid; d < H; d += 256) {
            const float ev = fp16_bits_to_f32_dev(e_src[d]);
            const float hv = h_src[d];
            out_e[d] = ev;
            out_h[d] = hv;
            sq_e = fmaf(ev, ev, sq_e);
            sq_h = fmaf(hv, hv, sq_h);
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq_e += __shfl_down_sync(0xFFFFFFFFu, sq_e, off);
        sq_h += __shfl_down_sync(0xFFFFFFFFu, sq_h, off);
    }
    __shared__ float s_e[8];
    __shared__ float s_h[8];
    __shared__ float s_inv_e;
    __shared__ float s_inv_h;
    if (lane == 0) {
        s_e[warp] = sq_e;
        s_h[warp] = sq_h;
    }
    __syncthreads();
    if (tid == 0) {
        float se = 0.0f, sh = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            se += s_e[w];
            sh += s_h[w];
        }
        s_inv_e = rsqrtf(se / float(H) + eps);
        s_inv_h = rsqrtf(sh / float(H) + eps);
    }
    __syncthreads();

    const float inv_e = s_inv_e;
    const float inv_h = s_inv_h;
    if (norm_e != nullptr) {
        for (int d = tid; d < H; d += 256) out_e[d] = out_e[d] * inv_e * norm_e[d];
    }
    if (norm_h != nullptr) {
        for (int d = tid; d < H; d += 256) out_h[d] = out_h[d] * inv_h * norm_h[d];
    }
}

void launch_mtp_prep_cat_rmsnorm(
    const void* d_emb,
    const int32_t* d_tok_ids,
    const float* d_last_trunk_hidden,
    const float* d_verify_hiddens,
    const float* norm_e,
    const float* norm_h,
    float* d_mtp_cat,
    int M,
    int H,
    int row_elems,
    int V,
    float eps,
    int dtype_code,
    cudaStream_t stream)
{
    if (!d_emb || !d_tok_ids || !d_last_trunk_hidden || !d_verify_hiddens || !d_mtp_cat || M <= 0 || H <= 0) {
        return;
    }
    if (dtype_code == 0) {
        nemochonk_mtp_prep_cat_rmsnorm_kernel<0><<<M, 256, 0, stream>>>(
            d_emb, d_tok_ids, d_last_trunk_hidden, d_verify_hiddens,
            norm_e, norm_h, d_mtp_cat, H, row_elems, V, eps);
    } else if (dtype_code == 1) {
        nemochonk_mtp_prep_cat_rmsnorm_kernel<1><<<M, 256, 0, stream>>>(
            d_emb, d_tok_ids, d_last_trunk_hidden, d_verify_hiddens,
            norm_e, norm_h, d_mtp_cat, H, row_elems, V, eps);
    } else {
        nemochonk_mtp_prep_cat_rmsnorm_kernel<2><<<M, 256, 0, stream>>>(
            d_emb, d_tok_ids, d_last_trunk_hidden, d_verify_hiddens,
            norm_e, norm_h, d_mtp_cat, H, row_elems, V, eps);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// On-GPU greedy verify commit (inside verify_graph_cache_[M]):
//   - Computes exact accepted count n_acc in [0..K]
//   - Advances *d_gdp_ring_slot = (*d_gdp_ring_slot + n_acc) % ring_slots
//   - Copies d_verify_hiddens[n_acc] -> d_last_trunk_hidden (float4 vectorized)
// Eliminates post-sync 4B H2D ring update + H-float D2D hidden copy!
__global__ __launch_bounds__(256)
void nemochonk_verify_commit_kernel(
    const int32_t* __restrict__ d_argmax,
    const int32_t* __restrict__ d_toks,
    const float* __restrict__ d_verify_hiddens,
    int32_t* __restrict__ d_gdp_ring_slot,
    float* __restrict__ d_last_trunk_hidden,
    int K,
    int H,
    int ring_slots)
{
    __shared__ int s_n_acc;
    if (threadIdx.x == 0) {
        int n_acc = 0;
        while (n_acc < K && d_argmax[n_acc] == d_toks[1 + n_acc]) {
            ++n_acc;
        }
        s_n_acc = n_acc;
        if (d_gdp_ring_slot != nullptr && ring_slots > 1) {
            d_gdp_ring_slot[0] = (d_gdp_ring_slot[0] + n_acc) % ring_slots;
        }
    }
    __syncthreads();
    if (d_verify_hiddens != nullptr && d_last_trunk_hidden != nullptr) {
        const float* src = d_verify_hiddens + size_t(s_n_acc) * size_t(H);
        if (((H & 3) == 0) &&
            ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(d_last_trunk_hidden) & 15u) == 0u)) {
            const float4* s4 = reinterpret_cast<const float4*>(src);
            float4* d4 = reinterpret_cast<float4*>(d_last_trunk_hidden);
            const int H4 = H >> 2;
            for (int i = threadIdx.x; i < H4; i += 256) {
                d4[i] = s4[i];
            }
        } else {
            for (int i = threadIdx.x; i < H; i += 256) {
                d_last_trunk_hidden[i] = src[i];
            }
        }
    }
}

// Zero-sync device-side embedding lookup from mapped pinned host (or registered mmap) table.
// dtype_code: 0 = BF16, 1 = F32, 2 = F16. Bit-identical to host lookup_embeddings_to_device().
template <int DTYPE_CODE>
__global__ __launch_bounds__(256)
void nemochonk_embed_lookup_rows_kernel(
    const void* __restrict__ emb,
    const int32_t* __restrict__ d_tok_ids,
    float* __restrict__ dst,
    int H,
    int row_elems,
    int V,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int m = blockIdx.x;
    int32_t tid = d_tok_ids[m];
    if (tid < 0 || tid >= V) tid = 0;
    float* out_row = dst + size_t(m) * size_t(H);
    const size_t row_off = size_t(tid) * size_t(row_elems);

    if constexpr (DTYPE_CODE == 0) {
        const uint16_t* src_row = static_cast<const uint16_t*>(emb) + row_off;
        if (((H & 7) == 0) &&
            ((reinterpret_cast<uintptr_t>(src_row) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(out_row) & 15u) == 0u)) {
            const uint4* src_v = reinterpret_cast<const uint4*>(src_row);
            float4* out_v = reinterpret_cast<float4*>(out_row);
            const int n8 = H >> 3;
            for (int i = threadIdx.x; i < n8; i += blockDim.x) {
                const uint4 p = src_v[i];
                float4 o0, o1;
                o0.x = __uint_as_float((p.x & 0xFFFFu) << 16);
                o0.y = __uint_as_float((p.x >> 16) << 16);
                o0.z = __uint_as_float((p.y & 0xFFFFu) << 16);
                o0.w = __uint_as_float((p.y >> 16) << 16);
                o1.x = __uint_as_float((p.z & 0xFFFFu) << 16);
                o1.y = __uint_as_float((p.z >> 16) << 16);
                o1.z = __uint_as_float((p.w & 0xFFFFu) << 16);
                o1.w = __uint_as_float((p.w >> 16) << 16);
                out_v[2 * i]     = o0;
                out_v[2 * i + 1] = o1;
            }
            return;
        }
        for (int d = threadIdx.x; d < H; d += blockDim.x) {
            out_row[d] = __uint_as_float(uint32_t(src_row[d]) << 16);
        }
    } else if constexpr (DTYPE_CODE == 1) {
        const float* src_row = static_cast<const float*>(emb) + row_off;
        if (((H & 3) == 0) &&
            ((reinterpret_cast<uintptr_t>(src_row) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(out_row) & 15u) == 0u)) {
            const float4* src_v = reinterpret_cast<const float4*>(src_row);
            float4* out_v = reinterpret_cast<float4*>(out_row);
            const int n4 = H >> 2;
            for (int i = threadIdx.x; i < n4; i += blockDim.x) {
                out_v[i] = src_v[i];
            }
            return;
        }
        for (int d = threadIdx.x; d < H; d += blockDim.x) {
            out_row[d] = src_row[d];
        }
    } else {
        const uint16_t* src_row = static_cast<const uint16_t*>(emb) + row_off;
        for (int d = threadIdx.x; d < H; d += blockDim.x) {
            out_row[d] = fp16_bits_to_f32_dev(src_row[d]);
        }
    }
}

void launch_embed_lookup_rows(
    const void* d_emb,
    const int32_t* d_tok_ids,
    float* d_dst,
    int M,
    int H,
    int row_elems,
    int V,
    int dtype_code,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr)
{
    if (!d_emb || !d_tok_ids || !d_dst || M <= 0 || H <= 0) return;
    if (dtype_code == 0) {
        nemochonk_embed_lookup_rows_kernel<0><<<M, 256, 0, stream>>>(
            d_emb, d_tok_ids, d_dst, H, row_elems, V, d_early_stop);
    } else if (dtype_code == 1) {
        nemochonk_embed_lookup_rows_kernel<1><<<M, 256, 0, stream>>>(
            d_emb, d_tok_ids, d_dst, H, row_elems, V, d_early_stop);
    } else {
        nemochonk_embed_lookup_rows_kernel<2><<<M, 256, 0, stream>>>(
            d_emb, d_tok_ids, d_dst, H, row_elems, V, d_early_stop);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

struct SessionHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t dim;
    uint32_t num_blocks;
    uint32_t num_gdp_layers;
    uint32_t num_dsa_layers;
    uint32_t num_idx_layers;
    uint32_t vocab_size;
    uint32_t head_dim;
    uint32_t dsa_head_dim;
    int32_t  cur_pos;
    int32_t  mtp_kv_pos;
    uint64_t history_len;
    uint64_t has_mtp;
    uint64_t model_fp;
    uint64_t lora_hash_hi;
    uint64_t lora_hash_lo;
};
constexpr uint64_t kSessionMagic   = 0x3230534B48434D4EULL; // "NMCHKS02" (legacy, no trailer)
constexpr uint64_t kSessionMagicV3 = 0x3330534B48434D4EULL; // "NMCHKS03" (legacy trailer, payload only)
constexpr uint64_t kSessionMagicV4 = 0x3430534B48434D4EULL; // "NMCHKS04" (trailer covers SessionHeader + payload)
constexpr uint64_t kSessionTrailerMagic = 0x31524C544B48434EULL; // "NCHKTML1"

struct SessionTrailer {
    uint64_t magic = 0;
    uint64_t payload_bytes = 0;
    uint64_t hash_hi = 0;
    uint64_t hash_lo = 0;
};

struct SessionChecksum128 {
    uint64_t h1 = 0xcbf29ce484222325ULL;
    uint64_t h2 = 0x9e3779b97f4a7c15ULL;
    uint64_t total = 0;
    uint8_t  tail[8] = {};
    size_t   tail_len = 0;

    static inline uint64_t mix64(uint64_t x) noexcept {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    inline void feed_word(uint64_t w, uint64_t byte_off) noexcept {
        h1 ^= w;
        h1 *= 0x100000001b3ULL;
        h2 = mix64(h2 ^ (w + byte_off));
    }

    void update(const void* data, size_t nbytes) noexcept {
        if (!data || nbytes == 0) return;
        const auto* p = static_cast<const uint8_t*>(data);
        size_t off = 0;
        if (tail_len > 0) {
            const size_t need = std::min(8 - tail_len, nbytes);
            std::memcpy(tail + tail_len, p, need);
            tail_len += need;
            off += need;
            if (tail_len == 8) {
                uint64_t w = 0;
                std::memcpy(&w, tail, 8);
                feed_word(w, total);
                total += 8;
                tail_len = 0;
            }
        }
        while (off + 8 <= nbytes) {
            uint64_t w = 0;
            std::memcpy(&w, p + off, 8);
            feed_word(w, total);
            total += 8;
            off += 8;
        }
        if (off < nbytes) {
            tail_len = nbytes - off;
            std::memcpy(tail, p + off, tail_len);
        }
    }

    Hash128 finish() const noexcept {
        uint64_t f1 = h1;
        uint64_t f2 = h2;
        uint64_t full_total = total + tail_len;
        if (tail_len > 0) {
            uint64_t w = 0;
            std::memcpy(&w, tail, tail_len);
            f1 ^= w;
            f1 *= 0x100000001b3ULL;
            f2 = mix64(f2 ^ (w + total));
        }
        return Hash128{mix64(f1 ^ full_total), mix64(f2 ^ (full_total * 0x9e3779b97f4a7c15ULL))};
    }

    uint64_t bytes_seen() const noexcept { return total + tail_len; }
};

static bool sync_and_close_file(FILE* fp) noexcept {
    if (!fp) return false;
    if (std::fflush(fp) != 0) {
        (void)std::fclose(fp);
        return false;
    }
#if defined(_WIN32)
    const int fd = _fileno(fp);
    const bool synced = (fd >= 0 && _commit(fd) == 0);
#else
    const int fd = fileno(fp);
    const bool synced = (fd >= 0 && ::fsync(fd) == 0);
#endif
    const bool closed = (std::fclose(fp) == 0);
    return synced && closed;
}

Hash128 hash_lora_adapter_content(const SwiftLoRAAdapter& ad) {
    std::vector<uint8_t> bytes;
    bytes.reserve(4096);
    auto push_bytes = [&](const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        bytes.insert(bytes.end(), b, b + n);
    };
    auto push_u32 = [&](uint32_t v) { push_bytes(&v, sizeof(v)); };
    auto push_u64 = [&](uint64_t v) { push_bytes(&v, sizeof(v)); };
    auto push_f32 = [&](float f) {
        if (f == 0.0f) f = 0.0f;
        uint32_t bits = 0;
        std::memcpy(&bits, &f, sizeof(bits));
        push_u32(bits);
    };
    auto push_str = [&](const std::string& s) {
        push_u64(static_cast<uint64_t>(s.size()));
        if (!s.empty()) push_bytes(s.data(), s.size());
    };

    push_str("nemochonk_lora_content_v1");
    push_u32(static_cast<uint32_t>(ad.r));
    push_f32(ad.alpha);
    push_u32(ad.use_rslora ? 1u : 0u);
    push_f32(ad.effective_scale);

    const auto& targets = ad.targets();
    std::vector<size_t> order(targets.size());
    for (size_t i = 0; i < targets.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return targets[a].mistral_weight_name < targets[b].mistral_weight_name;
    });
    push_u64(static_cast<uint64_t>(order.size()));
    for (size_t idx : order) {
        const auto& tp = targets[idx];
        push_str(tp.mistral_weight_name);
        push_u32(static_cast<uint32_t>(tp.out_dim));
        push_u32(static_cast<uint32_t>(tp.in_dim));
        push_u32(static_cast<uint32_t>(tp.rank));
        push_u64(static_cast<uint64_t>(tp.a.size() * sizeof(float)));
        push_u64(tp.a.empty() ? 0ULL : PrefixDiskSpill::compute_payload_checksum(
            tp.a.data(), tp.a.size() * sizeof(float)));
        push_u64(static_cast<uint64_t>(tp.b.size() * sizeof(float)));
        // Hash LoRA B in canonical [out_dim, rank] order so NEFON_LORA_COALESCED_MTILED=0, =1,
        // and older builds produce the exact same prefix-cache adapter hash.
        const size_t expected_b = static_cast<size_t>(tp.out_dim) * static_cast<size_t>(tp.rank);
        if (tp.b_transposed && tp.out_dim > 0 && tp.rank > 0 && tp.b.size() == expected_b) {
            std::vector<float> b_canon(expected_b);
            const size_t out_sz = static_cast<size_t>(tp.out_dim);
            const size_t r_sz = static_cast<size_t>(tp.rank);
            for (int o = 0; o < tp.out_dim; ++o) {
                float* dst_row = b_canon.data() + static_cast<size_t>(o) * r_sz;
                for (int k = 0; k < tp.rank; ++k) {
                    dst_row[static_cast<size_t>(k)] =
                        tp.b[static_cast<size_t>(k) * out_sz + static_cast<size_t>(o)];
                }
            }
            push_u64(PrefixDiskSpill::compute_payload_checksum(
                b_canon.data(), b_canon.size() * sizeof(float)));
        } else {
            push_u64(tp.b.empty() ? 0ULL : PrefixDiskSpill::compute_payload_checksum(
                tp.b.data(), tp.b.size() * sizeof(float)));
        }
        // W8-4 (FIX 2): Include INT8 device payload metadata and tensor checksums so
        // distinct INT8 adapters (or INT8 vs empty FP32) never collide in the prefix cache.
        // Only emitted when populated so existing BF16/FP32 adapter hashes stay unchanged.
        const auto& i8p = tp.int8_payload;
        if (i8p.populated) {
            push_str("nemochonk_lora_int8_payload_v1");
            push_u32(1u);
            push_u32(static_cast<uint32_t>(i8p.b_scale_mode));
            push_u32(static_cast<uint32_t>(i8p.rank_group_size));
            push_u32(i8p.wht_rotated ? 1u : 0u);
            auto push_i8_vec = [&](const auto& v) {
                const size_t nbytes = v.size() * sizeof(v[0]);
                push_u64(static_cast<uint64_t>(nbytes));
                push_u64(nbytes > 0u ? PrefixDiskSpill::compute_payload_checksum(v.data(), nbytes) : 0ULL);
            };
            push_i8_vec(i8p.a_q8);
            push_i8_vec(i8p.a_scales_f16);
            push_i8_vec(i8p.b_q8);
            push_i8_vec(i8p.b_scales_f16);
            push_i8_vec(i8p.b_hi_q8);
            push_i8_vec(i8p.b_hi_scales_f16);
            push_i8_vec(i8p.rank_order);
        }
    }
    const size_t nwords = (bytes.size() + sizeof(int64_t) - 1) / sizeof(int64_t);
    std::vector<int64_t> words(nwords, 0);
    if (!bytes.empty()) std::memcpy(words.data(), bytes.data(), bytes.size());
    return hf::blake3_128_chain(Hash128{}, words.data(), static_cast<int>(words.size()));
}

Hash128 derive_runtime_lora_hash(const Hash128& content_hash, float scale, LoRAPhaseGate gate) {
    if (scale == 0.0f) scale = 0.0f;
    uint32_t scale_bits = 0;
    std::memcpy(&scale_bits, &scale, sizeof(scale_bits));
    uint32_t phase_mask = 0x7u;
    switch (gate) {
        case LoRAPhaseGate::ThinkOnly:  phase_mask = 1u << 1; break;
        case LoRAPhaseGate::AnswerOnly: phase_mask = 1u << 2; break;
        case LoRAPhaseGate::All:
        default:                        phase_mask = 0x7u; break;
    }
    const int64_t words[4] = {
        static_cast<int64_t>(content_hash.hi),
        static_cast<int64_t>(content_hash.lo),
        static_cast<int64_t>((uint64_t(scale_bits) << 32) | uint64_t(phase_mask)),
        static_cast<int64_t>(static_cast<uint32_t>(gate))
    };
    return hf::blake3_128_chain(Hash128{}, words, 4);
}

bool nemochonk_statetier_int8_enabled() {
    const char* s = hf::env::get("NEFON_STATETIER_INT8");
    if (!s || !s[0]) return true; // Default ON: 30.19 -> 12.56 MiB/snapshot
    std::string low(s);
    for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (low == "0" || low == "off" || low == "false" || low == "no") return false;
    return std::atoi(s) != 0 || low == "on" || low == "true" || low == "yes";
}

bool resolve_bool_env(const char* env_name, bool default_val) {
    const char* s = hf::env::get(env_name);
    if (!s || !s[0]) return default_val;
    std::string low(s);
    for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (low == "0" || low == "off" || low == "false" || low == "no") return false;
    if (low == "1" || low == "on" || low == "true" || low == "yes") return true;
    return std::atoi(s) != 0;
}

bool resolve_auto_bool_env(const char* env_name, bool opt_force, bool auto_default) {
    if (opt_force) return true;
    const char* s = hf::env::get(env_name);
    if (!s || !s[0]) return auto_default;
    std::string low(s);
    for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (low == "auto") return auto_default;
    if (low == "0" || low == "off" || low == "false" || low == "no" || low == "n") return false;
    if (low == "1" || low == "on" || low == "true" || low == "yes" || low == "y") return true;
    return std::atoi(s) != 0;
}

NemoChonkKvMode resolve_kv_mode(const std::string& opt_mode, int max_seq_len) {
    const char* env = hf::env::get("NEFON_NEMOCHONK_KV_MODE");
    std::string mode = (env && env[0]) ? std::string(env) : opt_mode;
    for (char& c : mode) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (mode == "k4v2" || mode == "kvarn" || mode == "kvarn-k4v2" || mode == "kvarn_k4v2") {
        return NemoChonkKvMode::K4V2;
    }
    if (mode == "fp8") {
        return NemoChonkKvMode::FP8;
    }
    // Auto (or empty): FP8 for < 64K context, K4V2 for >= 64K context
    return (max_seq_len >= 65536) ? NemoChonkKvMode::K4V2 : NemoChonkKvMode::FP8;
}

size_t detect_available_host_ram_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (::GlobalMemoryStatusEx(&ms)) {
        return static_cast<size_t>(ms.ullAvailPhys);
    }
    return 0ULL;
#else
    std::ifstream is("/proc/meminfo");
    if (is) {
        std::string key;
        uint64_t kb = 0;
        std::string unit;
        while (is >> key >> kb) {
            std::getline(is, unit);
            if (key == "MemAvailable:") {
                return static_cast<size_t>(kb) * 1024ULL;
            }
        }
    }
    const long pages = ::sysconf(_SC_PHYS_PAGES);
    const long psize = ::sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && psize > 0) {
        return static_cast<size_t>(pages) * static_cast<size_t>(psize);
    }
    return 0ULL;
#endif
}

size_t resolve_moe_ram_budget_bytes(float opt_moe_ram_gib) {
    if (const char* s = hf::env::get("NEFON_NEMOCHONK_MOE_RAM_GIB"); s != nullptr && s[0] != '\0') {
        char* end = nullptr;
        const double gib = std::strtod(s, &end);
        if (end != s && std::isfinite(gib) && gib >= 0.0) {
            return static_cast<size_t>(gib * 1024.0 * 1024.0 * 1024.0);
        }
    }
    if (opt_moe_ram_gib > 0.0f) {
        return static_cast<size_t>(double(opt_moe_ram_gib) * 1024.0 * 1024.0 * 1024.0);
    }
    const size_t avail = detect_available_host_ram_bytes();
    constexpr size_t kMinAvail = 24ULL << 30;
    constexpr size_t kCapBytes = 24ULL << 30;
    if (avail >= kMinAvail) {
        return std::min<size_t>(kCapBytes, static_cast<size_t>(double(avail) * 0.55));
    }
    return 0ULL;
}

int resolve_pin_super_experts_env() {
    if (const char* s = hf::env::get("NEFON_NEMOCHONK_PIN_SUPER_EXPERTS"); s != nullptr && s[0] != '\0') {
        return std::max(0, std::atoi(s));
    }
    return 32;
}

int resolve_int_env(const char* env_name, int default_val) noexcept {
    const char* s = hf::env::get(env_name);
    if (!s || !s[0]) return default_val;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end == s) return default_val;
    return static_cast<int>(v);
}

bool is_q4_trunk_eligible(
    const std::string& name, int rows, int cols, bool quantize_fp8, bool allow_lm_head)
{
    if (!quantize_fp8 || rows <= 0 || cols <= 0 || (cols & 31) != 0) {
        return false;
    }
    if (name == "output.weight") {
        return allow_lm_head;
    }
    // Keep sensitive routing, indexer, latent-projection, decay/beta, wide-res, conv1d, and norm matrices at BF16/MXFP8.
    if (name.find("indexer.") != std::string::npos ||
        name == "gate.weight" ||
        name.find(".gate.weight") != std::string::npos ||
        name.find("router") != std::string::npos ||
        name.find("routed_expert_") != std::string::npos ||
        name.find("wide_res") != std::string::npos ||
        name.find("w_decay") != std::string::npos ||
        name.find("w_beta") != std::string::npos ||
        name.find("conv1d") != std::string::npos ||
        name.find("A_log") != std::string::npos ||
        name.find("dt_bias") != std::string::npos ||
        name.find("norm") != std::string::npos) {
        return false;
    }
    return true;
}

// Single-pass dual Wide-Residual read + RMSNorm (reads d_streams_ ONCE instead of twice).
// Bit-exact match to two consecutive launch_wide_res_read_rmsnorm calls for (attn_conn, shortcut_read).
__device__ __forceinline__ float wr_dual_sigmoid_safe(float x) noexcept {
    return (x >= 0.0f) ? (1.0f / (1.0f + __expf(-x)))
                       : (__expf(x) / (1.0f + __expf(x)));
}

__device__ __forceinline__ float wr_dual_warp_sum(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

template <int F4_ITERS, bool CHECK_BOUNDS>
__global__ __launch_bounds__(256)
void wide_res_dual_read_rmsnorm_f4_kernel(
    const float* __restrict__ streams,
    const float* __restrict__ read_logit1,
    const float* __restrict__ norm_w1,
    float* __restrict__ out1,
    const float* __restrict__ read_logit2,
    const float* __restrict__ norm_w2,
    float* __restrict__ out2,
    int M, int H, int num_res, float eps)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int H4 = H >> 2;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = blockDim.x >> 5;

    __shared__ float s_r1[32];
    __shared__ float s_r2[32];
    __shared__ float s_red1[8];
    __shared__ float s_red2[8];
    if (tid < num_res && tid < 32) {
        s_r1[tid] = wr_dual_sigmoid_safe(read_logit1[tid]);
        s_r2[tid] = wr_dual_sigmoid_safe(read_logit2[tid]);
    }
    __syncthreads();

    const float* base = streams + static_cast<size_t>(m) * static_cast<size_t>(num_res) * static_cast<size_t>(H);
    float4 mix1[F4_ITERS];
    float4 mix2[F4_ITERS];
    float sq1 = 0.0f;
    float sq2 = 0.0f;
#pragma unroll
    for (int it = 0; it < F4_ITERS; ++it) {
        const int idx4 = tid + it * 256;
        mix1[it] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        mix2[it] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (!CHECK_BOUNDS || idx4 < H4) {
            const int d4 = idx4 << 2;
            float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 acc2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int s = 0; s < num_res; ++s) {
                const float r1 = (s < 32) ? s_r1[s] : wr_dual_sigmoid_safe(read_logit1[s]);
                const float r2 = (s < 32) ? s_r2[s] : wr_dual_sigmoid_safe(read_logit2[s]);
                const float4 sv = *reinterpret_cast<const float4*>(
                    base + static_cast<size_t>(s) * static_cast<size_t>(H) + d4);
                acc1.x = fmaf(r1, sv.x, acc1.x);
                acc1.y = fmaf(r1, sv.y, acc1.y);
                acc1.z = fmaf(r1, sv.z, acc1.z);
                acc1.w = fmaf(r1, sv.w, acc1.w);
                acc2.x = fmaf(r2, sv.x, acc2.x);
                acc2.y = fmaf(r2, sv.y, acc2.y);
                acc2.z = fmaf(r2, sv.z, acc2.z);
                acc2.w = fmaf(r2, sv.w, acc2.w);
            }
            mix1[it] = acc1;
            mix2[it] = acc2;
            sq1 = fmaf(acc1.x, acc1.x, fmaf(acc1.y, acc1.y, fmaf(acc1.z, acc1.z, fmaf(acc1.w, acc1.w, sq1))));
            sq2 = fmaf(acc2.x, acc2.x, fmaf(acc2.y, acc2.y, fmaf(acc2.z, acc2.z, fmaf(acc2.w, acc2.w, sq2))));
        }
    }

    sq1 = wr_dual_warp_sum(sq1);
    sq2 = wr_dual_warp_sum(sq2);
    if (lane == 0) {
        s_red1[warp] = sq1;
        s_red2[warp] = sq2;
    }
    __syncthreads();
    if (warp == 0) {
        float tot1 = (lane < nwarps) ? s_red1[lane] : 0.0f;
        float tot2 = (lane < nwarps) ? s_red2[lane] : 0.0f;
        tot1 = wr_dual_warp_sum(tot1);
        tot2 = wr_dual_warp_sum(tot2);
        if (lane == 0) {
            s_red1[0] = rsqrtf(tot1 / static_cast<float>(H) + eps);
            s_red2[0] = rsqrtf(tot2 / static_cast<float>(H) + eps);
        }
    }
    __syncthreads();

    const float inv1 = s_red1[0];
    const float inv2 = s_red2[0];
    const size_t tok_off = static_cast<size_t>(m) * static_cast<size_t>(H);
#pragma unroll
    for (int it = 0; it < F4_ITERS; ++it) {
        const int idx4 = tid + it * 256;
        if (!CHECK_BOUNDS || idx4 < H4) {
            const int d4 = idx4 << 2;
            const float4 nw1 = norm_w1 ? *reinterpret_cast<const float4*>(norm_w1 + d4) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const float4 nw2 = norm_w2 ? *reinterpret_cast<const float4*>(norm_w2 + d4) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            *reinterpret_cast<float4*>(out1 + tok_off + d4) = make_float4(
                mix1[it].x * inv1 * nw1.x, mix1[it].y * inv1 * nw1.y,
                mix1[it].z * inv1 * nw1.z, mix1[it].w * inv1 * nw1.w);
            *reinterpret_cast<float4*>(out2 + tok_off + d4) = make_float4(
                mix2[it].x * inv2 * nw2.x, mix2[it].y * inv2 * nw2.y,
                mix2[it].z * inv2 * nw2.z, mix2[it].w * inv2 * nw2.w);
        }
    }
}

__global__ __launch_bounds__(256)
void wide_res_dual_read_rmsnorm_kernel(
    const float* __restrict__ streams,
    const float* __restrict__ read_logit1,
    const float* __restrict__ norm_w1,
    float* __restrict__ out1,
    const float* __restrict__ read_logit2,
    const float* __restrict__ norm_w2,
    float* __restrict__ out2,
    int M, int H, int num_res, float eps)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_r1[32];
    __shared__ float s_r2[32];
    __shared__ float s_red1[8];
    __shared__ float s_red2[8];
    if (tid < num_res && tid < 32) {
        s_r1[tid] = wr_dual_sigmoid_safe(read_logit1[tid]);
        s_r2[tid] = wr_dual_sigmoid_safe(read_logit2[tid]);
    }
    __syncthreads();

    const float* base = streams + static_cast<size_t>(m) * static_cast<size_t>(num_res) * static_cast<size_t>(H);
    constexpr int MAX_REG = 16; // caches up to H = 4096 in registers
    float reg1[MAX_REG];
    float reg2[MAX_REG];
    float sq1 = 0.0f;
    float sq2 = 0.0f;
    int reg_idx = 0;
    for (int d = tid; d < H; d += 256) {
        float mix1 = 0.0f;
        float mix2 = 0.0f;
        for (int s = 0; s < num_res; ++s) {
            const float r1 = (s < 32) ? s_r1[s] : wr_dual_sigmoid_safe(read_logit1[s]);
            const float r2 = (s < 32) ? s_r2[s] : wr_dual_sigmoid_safe(read_logit2[s]);
            const float sv = base[static_cast<size_t>(s) * static_cast<size_t>(H) + d];
            mix1 = fmaf(r1, sv, mix1);
            mix2 = fmaf(r2, sv, mix2);
        }
        if (reg_idx < MAX_REG) {
            reg1[reg_idx] = mix1;
            reg2[reg_idx] = mix2;
        }
        ++reg_idx;
        sq1 = fmaf(mix1, mix1, sq1);
        sq2 = fmaf(mix2, mix2, sq2);
    }

    sq1 = wr_dual_warp_sum(sq1);
    sq2 = wr_dual_warp_sum(sq2);
    if (lane == 0) {
        s_red1[warp] = sq1;
        s_red2[warp] = sq2;
    }
    __syncthreads();
    if (tid == 0) {
        float tot1 = 0.0f, tot2 = 0.0f;
        for (int i = 0; i < 8; ++i) {
            tot1 += s_red1[i];
            tot2 += s_red2[i];
        }
        s_red1[0] = rsqrtf(tot1 / static_cast<float>(H) + eps);
        s_red2[0] = rsqrtf(tot2 / static_cast<float>(H) + eps);
    }
    __syncthreads();

    const float inv1 = s_red1[0];
    const float inv2 = s_red2[0];
    float* dst1 = out1 + static_cast<size_t>(m) * static_cast<size_t>(H);
    float* dst2 = out2 + static_cast<size_t>(m) * static_cast<size_t>(H);
    reg_idx = 0;
    for (int d = tid; d < H; d += 256) {
        float mix1 = 0.0f;
        float mix2 = 0.0f;
        if (reg_idx < MAX_REG) {
            mix1 = reg1[reg_idx];
            mix2 = reg2[reg_idx];
        } else {
            for (int s = 0; s < num_res; ++s) {
                const float r1 = (s < 32) ? s_r1[s] : wr_dual_sigmoid_safe(read_logit1[s]);
                const float r2 = (s < 32) ? s_r2[s] : wr_dual_sigmoid_safe(read_logit2[s]);
                const float sv = base[static_cast<size_t>(s) * static_cast<size_t>(H) + d];
                mix1 = fmaf(r1, sv, mix1);
                mix2 = fmaf(r2, sv, mix2);
            }
        }
        ++reg_idx;
        const float w1 = norm_w1 ? norm_w1[d] : 1.0f;
        const float w2 = norm_w2 ? norm_w2[d] : 1.0f;
        dst1[d] = mix1 * inv1 * w1;
        dst2[d] = mix2 * inv2 * w2;
    }
}

void launch_wide_res_dual_read_rmsnorm_local(
    const float* streams,
    const float* read_logit1,
    const float* norm_w1,
    float* out1,
    const float* read_logit2,
    const float* norm_w2,
    float* out2,
    int M, int H, int num_res, float eps,
    cudaStream_t stream)
{
    if (M <= 0 || H <= 0 || num_res <= 0) return;
    if (!read_logit2 || !out2) {
        launch_wide_res_read_rmsnorm(streams, read_logit1, norm_w1, out1, M, H, num_res, eps, stream);
        return;
    }
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(streams) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out1) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out2) & 15u) == 0u) &&
        (norm_w1 == nullptr || (reinterpret_cast<uintptr_t>(norm_w1) & 15u) == 0u) &&
        (norm_w2 == nullptr || (reinterpret_cast<uintptr_t>(norm_w2) & 15u) == 0u);
    if (aligned16 && H >= 128 && H <= 4096 && (H & 127) == 0) {
        if (H == 3072) {
            wide_res_dual_read_rmsnorm_f4_kernel<3, false><<<M, 256, 0, stream>>>(
                streams, read_logit1, norm_w1, out1, read_logit2, norm_w2, out2, M, H, num_res, eps);
        } else if (H == 4096) {
            wide_res_dual_read_rmsnorm_f4_kernel<4, false><<<M, 256, 0, stream>>>(
                streams, read_logit1, norm_w1, out1, read_logit2, norm_w2, out2, M, H, num_res, eps);
        } else if (H <= 1024) {
            wide_res_dual_read_rmsnorm_f4_kernel<1, false><<<M, H >> 2, 0, stream>>>(
                streams, read_logit1, norm_w1, out1, read_logit2, norm_w2, out2, M, H, num_res, eps);
        } else {
            wide_res_dual_read_rmsnorm_f4_kernel<4, true><<<M, 256, 0, stream>>>(
                streams, read_logit1, norm_w1, out1, read_logit2, norm_w2, out2, M, H, num_res, eps);
        }
    } else {
        wide_res_dual_read_rmsnorm_kernel<<<M, 256, 0, stream>>>(
            streams, read_logit1, norm_w1, out1, read_logit2, norm_w2, out2, M, H, num_res, eps);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// W16-3: Vectorized float4 wide_res_write (eliminates 64-bit idx/H div + 4B scalar loads/stores
// + 12x CTA/barrier overhead of nemochonk_kernels.cu::wide_res_write_kernel!).
// Bit-exact match: fmaf(oldv, 1 - max_forget * sigmoid(-ret), (upd + extra) * 2 * sigmoid(w)).
__device__ __forceinline__ float wr_dual_sigmoid_neg_safe(float x) noexcept {
    return (x >= 0.0f) ? (__expf(-x) / (1.0f + __expf(-x)))
                       : (1.0f / (1.0f + __expf(x)));
}

template <int F4_ITERS, bool CHECK_BOUNDS>
__global__ __launch_bounds__(256)
void wide_res_write_f4_kernel(
    float* __restrict__ streams,
    const float* __restrict__ update,
    const float* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    int M, int H, int num_res)
{
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int H4 = H >> 2;

    __shared__ float s_w[32];
    __shared__ float s_ret[32];
    if (tid < num_res && tid < 32) {
        s_w[tid]   = 2.0f * wr_dual_sigmoid_safe(write_logit[tid]);
        s_ret[tid] = 1.0f - max_forget * wr_dual_sigmoid_neg_safe(retention_logit[tid]);
    }
    __syncthreads();

    const size_t tok_off = static_cast<size_t>(m) * static_cast<size_t>(H);
    float* base = streams + static_cast<size_t>(m) * static_cast<size_t>(num_res) * static_cast<size_t>(H);
#pragma unroll
    for (int it = 0; it < F4_ITERS; ++it) {
        const int idx4 = tid + it * 256;
        if (!CHECK_BOUNDS || idx4 < H4) {
            const int d4 = idx4 << 2;
            float4 u = update
                ? *reinterpret_cast<const float4*>(update + tok_off + d4)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (extra_update) {
                const float4 eu = *reinterpret_cast<const float4*>(extra_update + tok_off + d4);
                u.x += eu.x; u.y += eu.y; u.z += eu.z; u.w += eu.w;
            }
            for (int s = 0; s < num_res; ++s) {
                const float w_s   = (s < 32) ? s_w[s]   : (2.0f * wr_dual_sigmoid_safe(write_logit[s]));
                const float ret_s = (s < 32) ? s_ret[s] : (1.0f - max_forget * wr_dual_sigmoid_neg_safe(retention_logit[s]));
                float4* sp = reinterpret_cast<float4*>(base + static_cast<size_t>(s) * static_cast<size_t>(H) + d4);
                const float4 oldv = *sp;
                *sp = make_float4(
                    fmaf(oldv.x, ret_s, u.x * w_s),
                    fmaf(oldv.y, ret_s, u.y * w_s),
                    fmaf(oldv.z, ret_s, u.z * w_s),
                    fmaf(oldv.w, ret_s, u.w * w_s));
            }
        }
    }
}

void launch_wide_res_write_fast(
    float* streams,
    const float* update,
    const float* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    int M, int H, int num_res,
    cudaStream_t stream)
{
    if (M <= 0 || H <= 0 || num_res <= 0) return;
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(streams) & 15u) == 0u) &&
        (update == nullptr || (reinterpret_cast<uintptr_t>(update) & 15u) == 0u) &&
        (extra_update == nullptr || (reinterpret_cast<uintptr_t>(extra_update) & 15u) == 0u);
    if (aligned16 && H >= 128 && H <= 4096 && (H & 127) == 0) {
        if (H == 3072) {
            wide_res_write_f4_kernel<3, false><<<M, 256, 0, stream>>>(
                streams, update, extra_update, write_logit, retention_logit, max_forget, M, H, num_res);
        } else if (H == 4096) {
            wide_res_write_f4_kernel<4, false><<<M, 256, 0, stream>>>(
                streams, update, extra_update, write_logit, retention_logit, max_forget, M, H, num_res);
        } else if (H <= 1024) {
            wide_res_write_f4_kernel<1, false><<<M, H >> 2, 0, stream>>>(
                streams, update, extra_update, write_logit, retention_logit, max_forget, M, H, num_res);
        } else {
            wide_res_write_f4_kernel<4, true><<<M, 256, 0, stream>>>(
                streams, update, extra_update, write_logit, retention_logit, max_forget, M, H, num_res);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    launch_wide_res_write(
        streams, update, extra_update, write_logit, retention_logit, max_forget, M, H, num_res, stream);
}

// W16-3: Opus K3 (NEFON_OPUS_K3_FUSED_WHT=1, default 0) prefill integration helpers.
// Uses existing EXL3 prerotated / fused-FFN / hipBLASLt entrypoints with zero edits outside owned files.
__device__ __forceinline__ float engine_k3_clamped_relu2(float v, float clamp_scale) noexcept {
    if (v <= 0.0f) return 0.0f;
    if (clamp_scale > 0.0f) {
        const float t = clamp_scale * tanhf(v / clamp_scale);
        return t * t;
    }
    return v * v;
}

__device__ __forceinline__ void engine_k3_wht128_warp_f32(
    float& v0, float& v1, float& v2, float& v3, int lane) noexcept
{
    const float a0 = v0 + v1;
    const float a1 = v0 - v1;
    const float a2 = v2 + v3;
    const float a3 = v2 - v3;
    float h0 = a0 + a2;
    float h1 = a1 + a3;
    float h2 = a0 - a2;
    float h3 = a1 - a3;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool neg = (lane & mask) != 0;
        const float p0 = __shfl_xor_sync(0xFFFFFFFFu, h0, mask);
        const float p1 = __shfl_xor_sync(0xFFFFFFFFu, h1, mask);
        const float p2 = __shfl_xor_sync(0xFFFFFFFFu, h2, mask);
        const float p3 = __shfl_xor_sync(0xFFFFFFFFu, h3, mask);
        h0 = neg ? (p0 - h0) : (h0 + p0);
        h1 = neg ? (p1 - h1) : (h1 + p1);
        h2 = neg ? (p2 - h2) : (h2 + p2);
        h3 = neg ? (p3 - h3) : (h3 + p3);
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    v0 = h0 * kInvSqrt128;
    v1 = h1 * kInvSqrt128;
    v2 = h2 * kInvSqrt128;
    v3 = h3 * kInvSqrt128;
}

__global__ __launch_bounds__(256)
void engine_k3_clamped_relu2_wht128_f32_to_f16_kernel(
    const float* __restrict__ inter_f32,
    const half* __restrict__ suh,
    half* __restrict__ a1_rot,
    int M, int K, float clamp_scale)
{
    const int k_blocks = K >> 7;
    const int warp_g = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) >> 5;
    if (warp_g >= M * k_blocks) return;
    const int m = warp_g / k_blocks;
    const int kb = warp_g - m * k_blocks;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int col = (kb << 7) + (lane << 2);
    const float4 xf = *reinterpret_cast<const float4*>(inter_f32 + static_cast<size_t>(m) * K + col);
    const uint2 sv = *reinterpret_cast<const uint2*>(suh + col);
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
    float v0 = engine_k3_clamped_relu2(xf.x, clamp_scale) * __low2float(s0);
    float v1 = engine_k3_clamped_relu2(xf.y, clamp_scale) * __high2float(s0);
    float v2 = engine_k3_clamped_relu2(xf.z, clamp_scale) * __low2float(s1);
    float v3 = engine_k3_clamped_relu2(xf.w, clamp_scale) * __high2float(s1);
    engine_k3_wht128_warp_f32(v0, v1, v2, v3, lane);
    const half2 o0 = __floats2half2_rn(v0, v1);
    const half2 o1 = __floats2half2_rn(v2, v3);
    uint2 out_v;
    out_v.x = *reinterpret_cast<const uint32_t*>(&o0);
    out_v.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(a1_rot + static_cast<size_t>(m) * K + col) = out_v;
}

__global__ __launch_bounds__(256)
void engine_k3_clamped_relu2_wht128_f16_inplace_kernel(
    half* __restrict__ a1_io,
    const half* __restrict__ suh,
    int M, int K, float clamp_scale)
{
    const int k_blocks = K >> 7;
    const int warp_g = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) >> 5;
    if (warp_g >= M * k_blocks) return;
    const int m = warp_g / k_blocks;
    const int kb = warp_g - m * k_blocks;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int col = (kb << 7) + (lane << 2);
    const size_t off = static_cast<size_t>(m) * K + col;
    const uint2 xv = *reinterpret_cast<const uint2*>(a1_io + off);
    const float2 x0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
    const float2 x1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
    const uint2 sv = *reinterpret_cast<const uint2*>(suh + col);
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
    float v0 = engine_k3_clamped_relu2(x0.x, clamp_scale) * __low2float(s0);
    float v1 = engine_k3_clamped_relu2(x0.y, clamp_scale) * __high2float(s0);
    float v2 = engine_k3_clamped_relu2(x1.x, clamp_scale) * __low2float(s1);
    float v3 = engine_k3_clamped_relu2(x1.y, clamp_scale) * __high2float(s1);
    engine_k3_wht128_warp_f32(v0, v1, v2, v3, lane);
    const half2 o0 = __floats2half2_rn(v0, v1);
    const half2 o1 = __floats2half2_rn(v2, v3);
    uint2 out_v;
    out_v.x = *reinterpret_cast<const uint32_t*>(&o0);
    out_v.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(a1_io + off) = out_v;
}

inline int engine_exl3_cublas_mode() noexcept {
    static const int mode = []() {
        const char* s = std::getenv("HF_EXL3_CUBLAS");
        return s ? std::atoi(s) : 0;
    }();
    return mode;
}

inline bool engine_opus_k3_prefill_enabled() noexcept {
#if defined(NEFON_HAS_OPUS_K1_K2_K3) && NEFON_HAS_OPUS_K1_K2_K3
    static const bool on = hf::nemochonk::opus_k3::opus_k3_fused_wht_enabled();
    return on;
#else
    return false;
#endif
}

inline bool try_launch_opus_k3_wide_res_wht128(
    const float* streams,
    const float* read_logit,
    const float* norm_w,
    const half* suh_f16,
    half* x_wht_out,
    float* x_norm_out,
    int M, int H, int num_res, float eps,
    cudaStream_t stream)
{
#if defined(NEFON_HAS_OPUS_K1_K2_K3) && NEFON_HAS_OPUS_K1_K2_K3
    if (!engine_opus_k3_prefill_enabled() || M < 64 || H < 128 || (H & 127) != 0 ||
        num_res <= 0 || !streams || !read_logit || !suh_f16 || !x_wht_out) {
        return false;
    }
    hf::nemochonk::opus_k3::OpusK3Params kp{};
    kp.streams = streams;
    kp.read_logit = read_logit;
    kp.norm_w = norm_w;
    kp.suh_f16 = reinterpret_cast<const uint16_t*>(suh_f16);
    kp.x_wht_out = reinterpret_cast<uint16_t*>(x_wht_out);
    kp.x_norm_out = x_norm_out;
    kp.xsum_out = nullptr;
    kp.M = M;
    kp.dim = H;
    kp.num_res = num_res;
    kp.eps = eps;
    kp.stream_dtype = hf::nemochonk::opus_k3::K3Dtype::FP32;
    kp.out_dtype = hf::nemochonk::opus_k3::K3Dtype::FP16;
    kp.raw_read_weights = false;
    return hf::nemochonk::opus_k3::launch_opus_k3_fused_res_rmsnorm_wht128(
        kp, stream, /*force_enable=*/true);
#else
    (void)streams; (void)read_logit; (void)norm_w; (void)suh_f16;
    (void)x_wht_out; (void)x_norm_out; (void)M; (void)H; (void)num_res; (void)eps; (void)stream;
    return false;
#endif
}

inline bool opus_k3_weight_ok(const hf::Exl3Linear& w, int M, int H, int num_res) noexcept {
    return engine_opus_k3_prefill_enabled() &&
           M >= 64 && H >= 128 && (H & 127) == 0 && num_res > 0 &&
           w.suh != nullptr &&
           w.in_features == H &&
           (w.in_features & 127) == 0 && (w.out_features & 127) == 0;
}

inline bool opus_k3_ffn_pair_ok(const hf::Exl3Linear& w1, const hf::Exl3Linear& w2) noexcept {
    return w1.svh != nullptr && w2.suh != nullptr && w2.svh != nullptr &&
           w2.in_features == w1.out_features && (w2.out_features & 127) == 0;
}

// One pass over the streams for the attention read and the K3 shortcut read.
inline bool try_launch_opus_k3_dual_read(
    const float* streams,
    const float* attn_read_logit, const float* attn_norm_w, float* attn_out,
    const float* sc_read_logit, const float* sc_norm_w, const half* suh_f16,
    half* x_wht_out, float* sc_norm_out,
    int M, int H, int num_res, float eps, cudaStream_t stream)
{
#if defined(NEFON_HAS_OPUS_K1_K2_K3) && NEFON_HAS_OPUS_K1_K2_K3
    static const bool on = resolve_bool_env("NEFON_OPUS_K3_DUAL_READ", true);
    if (!on || !engine_opus_k3_prefill_enabled() || M < 64) return false;
    hf::nemochonk::opus_k3::OpusK3DualReadParams kp{};
    kp.streams = streams;
    kp.read_logit_attn = attn_read_logit;
    kp.norm_w_attn = attn_norm_w;
    kp.attn_norm_out = attn_out;
    kp.read_logit_sc = sc_read_logit;
    kp.norm_w_sc = sc_norm_w;
    kp.suh_f16 = reinterpret_cast<const uint16_t*>(suh_f16);
    kp.x_wht_out = reinterpret_cast<uint16_t*>(x_wht_out);
    kp.sc_norm_out = sc_norm_out;
    kp.M = M;
    kp.dim = H;
    kp.num_res = num_res;
    kp.eps = eps;
    if (!hf::nemochonk::opus_k3::launch_opus_k3_dual_read(kp, stream)) return false;
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
#else
    (void)streams; (void)attn_read_logit; (void)attn_norm_w; (void)attn_out; (void)sc_read_logit;
    (void)sc_norm_w; (void)suh_f16; (void)x_wht_out; (void)sc_norm_out;
    (void)M; (void)H; (void)num_res; (void)eps; (void)stream;
    return false;
#endif
}

// Wide-residual write followed by the K3 read of the updated streams, in one pass.
inline bool try_launch_opus_k3_write_read(
    float* streams, const float* update,
    const float* write_logit, const float* retention_logit, float max_forget,
    const float* read_logit, const float* norm_w, const half* suh_f16,
    half* x_wht_out, float* x_norm_out,
    int M, int H, int num_res, float eps, cudaStream_t stream)
{
#if defined(NEFON_HAS_OPUS_K1_K2_K3) && NEFON_HAS_OPUS_K1_K2_K3
    static const bool on = resolve_bool_env("NEFON_OPUS_K3_DUAL_READ", true);
    if (!on || !engine_opus_k3_prefill_enabled() || M < 64) return false;
    hf::nemochonk::opus_k3::OpusK3WriteReadParams kp{};
    kp.streams = streams;
    kp.update = update;
    kp.write_logit = write_logit;
    kp.retention_logit = retention_logit;
    kp.max_forget = max_forget;
    kp.read_logit = read_logit;
    kp.norm_w = norm_w;
    kp.suh_f16 = reinterpret_cast<const uint16_t*>(suh_f16);
    kp.x_wht_out = reinterpret_cast<uint16_t*>(x_wht_out);
    kp.x_norm_out = x_norm_out;
    kp.M = M;
    kp.dim = H;
    kp.num_res = num_res;
    kp.eps = eps;
    if (!hf::nemochonk::opus_k3::launch_opus_k3_write_read(kp, stream)) return false;
    HF_CUDA_CHECK(cudaPeekAtLastError());
    return true;
#else
    (void)streams; (void)update; (void)write_logit; (void)retention_logit; (void)max_forget;
    (void)read_logit; (void)norm_w; (void)suh_f16; (void)x_wht_out; (void)x_norm_out;
    (void)M; (void)H; (void)num_res; (void)eps; (void)stream;
    return false;
#endif
}

// Prerotated EXL3 GEMM that never writes past scratch + scratch_bytes. The callee reads 0 as
// "no limit", so an empty budget is passed as 1 byte (single pass, no Split-K partials).
inline void launch_exl3_prerotated_bounded(
    const half* x_rot, void* scratch, size_t scratch_bytes,
    const hf::Exl3Linear& w, float* y_f32, int M, cudaStream_t stream)
{
    if (M > 8) {
        hf::launch_exl3_linear_prefill_budget(
            x_rot, scratch, std::max<size_t>(scratch_bytes, 1ULL), w, y_f32, nullptr, M, stream,
            /*input_prerotated=*/true, /*y_row_stride=*/0);
    } else {
        hf::launch_exl3_linear_prerotated(x_rot, scratch, w, y_f32, nullptr, M, stream, -1);
    }
}

inline void launch_exl3_from_prerotated_w(
    const half* x_rot,
    void* w_rest,
    size_t w_rest_bytes,
    const hf::Exl3Linear& w,
    float* y_f32,
    int M,
    cudaStream_t stream)
{
    const int cm_cublas = engine_exl3_cublas_mode();
    if (!(cm_cublas > 0 && M >= 128 &&
          hf::launch_exl3_linear_prefill_cublas_budget(
              x_rot, w_rest, w_rest_bytes, w, y_f32, nullptr, M, stream, 0, 128))) {
        launch_exl3_prerotated_bounded(x_rot, w_rest, w_rest_bytes, w, y_f32, M, stream);
    }
}

inline void launch_exl3_shexp_from_prerotated(
    const half* x_rot,
    const hf::Exl3Linear& w1,
    const hf::Exl3Linear& w2,
    float* y_f32,
    int M,
    float clamp_scale,
    void* d_scratch,
    float* d_inter_f32,
    size_t scratch_budget_bytes,
    cudaStream_t stream)
{
    auto align256 = [](size_t n) noexcept -> size_t { return (n + 255ULL) & ~255ULL; };
    const int cublas_mode = engine_exl3_cublas_mode();
    uint8_t* base = static_cast<uint8_t*>(d_scratch);
    half* a1_rot = reinterpret_cast<half*>(base);
    const size_t a1_off = align256(static_cast<size_t>(M) * static_cast<size_t>(w1.out_features) * sizeof(half));
    void* w_scratch = static_cast<void*>(base + a1_off);
    if (a1_off > scratch_budget_bytes) {
        throw std::runtime_error("launch_exl3_shexp_from_prerotated: a1_rot exceeds the scratch budget");
    }
    const size_t w_scratch_bytes = scratch_budget_bytes - a1_off;

    if (cublas_mode > 0 && M >= 128 && clamp_scale > 0.0f && clamp_scale <= 255.0f) {
        const size_t kCublasBudget = std::min<size_t>(128ULL << 20, scratch_budget_bytes);
        if (a1_off + 4096ULL < kCublasBudget) {
            const size_t ws_b = kCublasBudget - a1_off;
            if (hf::launch_exl3_linear_prefill_cublas_budget(
                    x_rot, w_scratch, ws_b, w1, nullptr, a1_rot, M, stream, 0, 128)) {
                const int mid_warps = M * (w1.out_features >> 7);
                engine_k3_clamped_relu2_wht128_f16_inplace_kernel<<<(mid_warps + 7) / 8, 256, 0, stream>>>(
                    a1_rot, w2.suh, M, w1.out_features, clamp_scale);
                HF_CUDA_CHECK(cudaPeekAtLastError());
                if (!hf::launch_exl3_linear_prefill_cublas_budget(
                        a1_rot, w_scratch, ws_b, w2, y_f32, nullptr, M, stream, 0, 128)) {
                    launch_exl3_prerotated_bounded(a1_rot, w_scratch, w_scratch_bytes, w2, y_f32, M, stream);
                }
                return;
            }
        }
    }
    if (cublas_mode == 0) {
        const size_t kBudget = std::min<size_t>(64ULL << 20, scratch_budget_bytes);
        if (a1_off + 4096ULL <= kBudget &&
            hf::launch_exl3_linear_clamped_relu2_wht128_f16(
                x_rot, w_scratch, kBudget - a1_off, w1, w2.suh, clamp_scale, a1_rot, M, stream)) {
            launch_exl3_prerotated_bounded(a1_rot, w_scratch, w_scratch_bytes, w2, y_f32, M, stream);
            return;
        }
    }
    if (d_inter_f32 == nullptr) {
        throw std::runtime_error("launch_exl3_shexp_from_prerotated: d_inter_f32 required on fallback");
    }
    launch_exl3_prerotated_bounded(x_rot, d_scratch, scratch_budget_bytes, w1, d_inter_f32, M, stream);
    const int mid_warps = M * (w1.out_features >> 7);
    engine_k3_clamped_relu2_wht128_f32_to_f16_kernel<<<(mid_warps + 7) / 8, 256, 0, stream>>>(
        d_inter_f32, w2.suh, a1_rot, M, w1.out_features, clamp_scale);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    launch_exl3_prerotated_bounded(a1_rot, w_scratch, w_scratch_bytes, w2, y_f32, M, stream);
}


// Copies the emitted token of each sampler row into a dense int32 array.
__global__ __launch_bounds__(32)
void nemochonk_gather_sample_tokens_kernel(
    const GpuSampleRowOut* __restrict__ d_rows,
    int32_t* __restrict__ d_tokens,
    int M)
{
    const int m = static_cast<int>(threadIdx.x);
    if (m < M) d_tokens[m] = d_rows[m].token;
}

// Spreads rows packed at stride k to stride dst_stride (src and dst must not overlap).
__global__ __launch_bounds__(256)
void nemochonk_restride_topk_kernel(
    const int32_t* __restrict__ src,
    int32_t* __restrict__ dst,
    int k,
    int dst_stride)
{
    const int j = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const size_t m = blockIdx.y;
    if (j < k) dst[m * size_t(dst_stride) + size_t(j)] = src[m * size_t(k) + size_t(j)];
}

bool sampler_has_penalty_or_bias(const NemoChonkSampleParams& sp) noexcept {
    return (std::fabs(sp.repetition_penalty - 1.0f) > 1e-5f) ||
           (std::fabs(sp.presence_penalty) > 1e-5f) ||
           (std::fabs(sp.frequency_penalty) > 1e-5f) ||
           (sp.logit_bias_ids && sp.logit_bias_vals && sp.num_logit_bias > 0);
}

// One M-row prefix scan in which every row sees the same prefix [0, *d_prefix_pos].
// Returns false, with nothing launched, if the kernels lack uniform_prefix_len or the score buffer is
// too small for M rows. Output rows are packed at stride topk.
template <typename Query>
bool try_launch_uniform_prefix_idx_topk(
    const Query* iq, const Query* iw_scaled, const uint8_t* idx_k_cache,
    float* d_scores, size_t scores_buf_bytes, bool stream_index,
    int32_t* d_topk, int32_t* d_counts, const int32_t* d_prefix_pos,
    bool use_hist11, int max_seq_cap, int idx_h, int idx_d, int topk,
    cudaStream_t stream, int M, bool idx_int4)
{
    const size_t full_bytes = size_t(M) * size_t(std::max(1, max_seq_cap)) * sizeof(float);
    const int32_t* no_ptr = nullptr;
    if (stream_index) {
        if constexpr (requires {
                launch_dsa_idx_score_topk_stream_dpos(
                    iq, iw_scaled, idx_k_cache, d_scores, scores_buf_bytes, d_topk, d_counts, d_prefix_pos,
                    true, use_hist11, max_seq_cap, idx_h, idx_d, topk, stream, M, idx_int4, no_ptr, true);
            }) {
            const bool fits =
                compute_stream_decode_partitions(scores_buf_bytes, M, topk, kStreamIndexMaxDecodeP,
                                                 size_t(std::max(0, max_seq_cap))) >= 1 ||
                full_bytes <= scores_buf_bytes;
            if (!fits) return false;
            launch_dsa_idx_score_topk_stream_dpos(
                iq, iw_scaled, idx_k_cache, d_scores, scores_buf_bytes, d_topk, d_counts, d_prefix_pos,
                /*sparse_mode=*/true, use_hist11, max_seq_cap, idx_h, idx_d, topk, stream, M, idx_int4,
                /*d_early_stop=*/no_ptr, /*uniform_prefix_len=*/true);
            return true;
        }
    } else {
        if constexpr (requires {
                launch_dsa_idx_score_topk_dpos(
                    iq, iw_scaled, idx_k_cache, d_scores, d_topk, d_counts, d_prefix_pos,
                    true, use_hist11, max_seq_cap, idx_h, idx_d, topk, stream, M, idx_int4, no_ptr, no_ptr, true);
            }) {
            if (full_bytes > scores_buf_bytes) return false;
            launch_dsa_idx_score_topk_dpos(
                iq, iw_scaled, idx_k_cache, d_scores, d_topk, d_counts, d_prefix_pos,
                /*sparse_mode=*/true, use_hist11, max_seq_cap, idx_h, idx_d, topk, stream, M, idx_int4,
                /*d_early_stop=*/no_ptr, /*d_row_lens=*/no_ptr, /*uniform_prefix_len=*/true);
            return true;
        }
    }
    return false;
}

template <typename Pool>
bool moe_pool_mslot_eligible(const Pool& pool) noexcept {
    if constexpr (requires { pool.is_mslot_eligible_exl3(); }) {
        return pool.is_mslot_eligible_exl3();
    } else {
        return pool.is_strict_full_vram_exl3() || pool.is_trunk_full_vram_exl3();
    }
}
} // namespace

void launch_nemochonk_argmax_batch_for_test(
    const float* d_logits,
    int32_t* d_out_argmax,
    int M,
    int V,
    cudaStream_t stream,
    int banned_tok,
    float* d_stage_vals,
    int32_t* d_stage_idx,
    bool mask_reserved_992_995,
    int banned_tok2)
{
    launch_argmax_batch(
        d_logits, d_out_argmax, M, V, stream, banned_tok, d_stage_vals, d_stage_idx,
        mask_reserved_992_995, banned_tok2);
}

int NemoChonkEngine::resolve_runtime_max_spec_k(const char* max_spec_env, const char* infgram_env) noexcept {
    if (max_spec_env != nullptr && max_spec_env[0] != '\0') {
        char* end = nullptr;
        const long v = std::strtol(max_spec_env, &end, 10);
        if (end != max_spec_env && v > 0) {
            return std::clamp(static_cast<int>(v), 1, MAX_SPEC_K);
        }
    }
    if (infgram_env != nullptr && infgram_env[0] != '\0') {
        const char c = infgram_env[0];
        if (c == '1' || c == 'y' || c == 'Y' || c == 't' || c == 'T') {
            return MAX_SPEC_K;
        }
    }
    return DEFAULT_MAX_SPEC_K;
}

int NemoChonkEngine::resolve_mtp_draft_k(int opt_draft_k, int cfg_mtp_depth, const char* env_val) noexcept {
    const int cap = resolve_runtime_max_spec_k(
        hf::env::get("NEFON_MAX_SPEC_K"), hf::env::get("NEFON_INFGRAM_DRAFTER"));
    if (opt_draft_k > 0) {
        return std::clamp(opt_draft_k, 1, cap);
    }
    if (env_val != nullptr && env_val[0] != '\0') {
        char* end = nullptr;
        const long v = std::strtol(env_val, &end, 10);
        if (end != env_val && v > 0) {
            return std::clamp(static_cast<int>(v), 1, cap);
        }
    }
    const int depth_cap = std::clamp((cfg_mtp_depth > 0) ? cfg_mtp_depth : 3, 1, cap);
    return depth_cap;
}

int NemoChonkEngine::resolve_verify_k_max(int opt_verify_k_max, int mtp_draft_k, const char* env_val) noexcept {
    const int cap = resolve_runtime_max_spec_k(
        hf::env::get("NEFON_MAX_SPEC_K"), hf::env::get("NEFON_INFGRAM_DRAFTER"));
    if (opt_verify_k_max > 0) {
        return std::clamp(opt_verify_k_max, 1, cap);
    }
    if (env_val != nullptr && env_val[0] != '\0') {
        char* end = nullptr;
        const long v = std::strtol(env_val, &end, 10);
        if (end != env_val && v > 0) {
            return std::clamp(static_cast<int>(v), 1, cap);
        }
    }
    // Safe auto-sizing: default to mtp_draft_k so extra GDP ring slots (+30.19 MiB/slot)
    // never silently evict 100% MoE VRAM residency on 24 GB GPUs.
    return std::clamp((mtp_draft_k > 0) ? mtp_draft_k : 3, 1, cap);
}

NemoChonkEngine::NemoChonkEngine() = default;

NemoChonkEngine::~NemoChonkEngine() {
    release();
}

void NemoChonkEngine::destroy_mtp_graphs() {
    for (int i = 0; i < MTP_DRAFT_GRAPH_CACHE_SLOTS; ++i) {
        if (mtp_draft_graph_cache_[i].exec) {
            (void)cudaGraphExecDestroy(mtp_draft_graph_cache_[i].exec);
        }
        mtp_draft_graph_cache_[i] = {};
    }
    for (int i = 0; i < MTP_CHAIN_GRAPH_CACHE_SLOTS; ++i) {
        if (mtp_chain_graph_cache_[i].exec) {
            (void)cudaGraphExecDestroy(mtp_chain_graph_cache_[i].exec);
        }
        mtp_chain_graph_cache_[i] = {};
    }
    for (int i = 0; i < TURBO_V3_GRAPH_CACHE_SLOTS; ++i) {
        if (turbo_v3_graph_cache_[i].exec) {
            (void)cudaGraphExecDestroy(turbo_v3_graph_cache_[i].exec);
        }
        turbo_v3_graph_cache_[i] = {};
    }
    mtp_draft_graph_clock_ = 0;
    mtp_chain_graph_clock_ = 0;
    turbo_v3_graph_clock_ = 0;
}

void NemoChonkEngine::dump_mtp_profile() const {
    if (!mtp_profile_enabled_) return;
    const auto& p = mtp_prof_;
    if (p.draft_calls == 0 && p.verify_calls == 0 && p.shortlist_refreshes == 0 && p.mtp_kv_eager_calls == 0) {
        return;
    }
    const double ms_per_call = (p.draft_calls > 0) ? (p.draft_ms / double(p.draft_calls)) : 0.0;
    const double ms_per_step = (p.draft_steps_run > 0) ? (p.draft_ms / double(p.draft_steps_run)) : 0.0;
    const double v_per_call  = (p.verify_calls > 0) ? (p.verify_ms / double(p.verify_calls)) : 0.0;
    std::fprintf(stderr,
        "[nemochonk][mtp-prof] turbo_v3=%d bellman=%d | draft_calls=%llu steps_run=%llu emitted=%llu draft=%.1fms (%.2fms/call %.2fms/step) | sl_ref=%llu (%.1fms) | verify_calls=%llu acc=%llu verify=%.1fms (%.2fms/call) | kv_eager=%llu (%.1fms)\n",
        turbochip_v3_enabled_ ? 1 : 0,
        turbochip_v3_bellman_ ? 1 : 0,
        static_cast<unsigned long long>(p.draft_calls),
        static_cast<unsigned long long>(p.draft_steps_run),
        static_cast<unsigned long long>(p.draft_emitted),
        p.draft_ms, ms_per_call, ms_per_step,
        static_cast<unsigned long long>(p.shortlist_refreshes),
        p.shortlist_ms,
        static_cast<unsigned long long>(p.verify_calls),
        static_cast<unsigned long long>(p.verify_acc),
        p.verify_ms, v_per_call,
        static_cast<unsigned long long>(p.mtp_kv_eager_calls),
        p.mtp_kv_eager_ms);
    std::fflush(stderr);
}

void NemoChonkEngine::set_mtp_graphs_enabled(bool enabled) {
    if (use_mtp_graphs_ != enabled) {
        destroy_mtp_graphs();
        use_mtp_graphs_ = enabled;
    }
}

void NemoChonkEngine::destroy_batch_graphs() {
    for (int b = 0; b <= MAX_BATCH_SLOTS; ++b) {
        for (int s = 0; s < BATCH_GRAPH_CACHE_SLOTS; ++s) {
            if (batch_graph_cache_[b][s].exec) {
                (void)cudaGraphExecDestroy(batch_graph_cache_[b][s].exec);
            }
            batch_graph_cache_[b][s] = {};
        }
    }
    batch_graph_clock_ = 0;
}

void NemoChonkEngine::destroy_verify_graphs() {
    for (int m = 0; m < MAX_SPEC_K + 2; ++m) {
        for (int s = 0; s < VERIFY_GRAPH_CACHE_SLOTS; ++s) {
            if (verify_graph_cache_[m][s].exec) {
                (void)cudaGraphExecDestroy(verify_graph_cache_[m][s].exec);
            }
            verify_graph_cache_[m][s] = {};
        }
    }
    verify_graph_clock_ = 0;
    destroy_batch_graphs();
}

void NemoChonkEngine::destroy_prefill_chunk_graphs() {
    for (int s = 0; s < PREFILL_CHUNK_GRAPH_CACHE_SLOTS; ++s) {
        if (prefill_chunk_graph_cache_[s].exec) {
            (void)cudaGraphExecDestroy(prefill_chunk_graph_cache_[s].exec);
        }
        prefill_chunk_graph_cache_[s] = {};
    }
    prefill_chunk_graph_clock_ = 0;
}

bool NemoChonkEngine::prefill_chunk_graph_segment_ok(
    int start_b, int end_b, int batch_m, int past_len) const noexcept
{
    if (!prefill_chunk_graph_enabled_ || start_b < 0 || end_b <= start_b || end_b > cfg_.num_blocks) {
        return false;
    }
    if (batch_m <= 8 || audit_dumper_.enabled() || prefill_profile_enabled_ ||
        kv_prefetch_active_) {
        return false;
    }
    if (gdp_cder_mode_ == 1 && (past_len + batch_m) > 262144) {
        return false;
    }
    if (cfg_.num_moe_layers > 0 && !moe_pool_.is_trunk_gpu_direct()) {
        return false;
    }
    static const bool env_rocb_g8_pg = resolve_bool_env("NEFON_MOE_EXL3_ROCB_G8", false);
    static const int env_exl3_cublas_pg = resolve_int_env("HF_EXL3_CUBLAS", 0);
    if (env_rocb_g8_pg || env_exl3_cublas_pg > 0) {
        return false;
    }
    static const bool env_pf_grouped = resolve_bool_env("NEFON_EXL3_PREFILL_GROUPED", true);
    const size_t sc_bytes = scratch_bf16_elems_ * sizeof(__nv_bfloat16);
    size_t moe_ws_bytes = sc_bytes;
    if (d_shared_big_ != nullptr && d_scratch_bf16_ != nullptr) {
        const uintptr_t sb_start = reinterpret_cast<uintptr_t>(d_shared_big_);
        const uintptr_t sc_start = reinterpret_cast<uintptr_t>(d_scratch_bf16_);
        if (sc_start >= sb_start && sc_start <= sb_start + shared_big_elems_ * sizeof(float) + 4096ULL) {
            moe_ws_bytes = static_cast<size_t>((sc_start + sc_bytes) - sb_start);
        }
    }
    for (int k = start_b; k < end_b; ++k) {
        const auto& bw = blocks_[k];
        const auto& spec = bw.spec;
        if (!spec.is_gdp) return false;
        if (spec.ffn_type == FfnType::Moe) {
            // Mirrors NemoChonkMoePool::can_use_exl3_prefill_grouped() (private) so we never
            // capture a non-grouped host-copy fallback inside a HIP graph.
            const int E = bw.num_experts;
            const int L = cfg_.moe_latent_dim;
            const int FF = cfg_.moe_expert_hidden_dim;
            const int K = cfg_.moe_top_k;
            if (!env_pf_grouped || batch_m <= 17 || E <= 0 || E > 1024 || K <= 0 ||
                size_t(8) * size_t(L) * sizeof(half) > 32768ULL || d_scratch_bf16_ == nullptr) {
                return false;
            }
            const size_t min_tp = size_t(std::min(batch_m, 16)) * size_t(K);
            const size_t min_mt = std::min(min_tp, size_t(E) + (min_tp >> 3));
            const size_t min_need =
                256ULL + ((min_mt * 10ULL * sizeof(int32_t) + 1023ULL) & ~255ULL) +
                ((min_tp * size_t(FF) * sizeof(half) + 255ULL) & ~255ULL) +
                ((min_tp * size_t(L) * sizeof(float) + 255ULL) & ~255ULL);
            const size_t min_fused_need =
                256ULL + 3ULL * ((min_tp * sizeof(int32_t) + 255ULL) & ~255ULL) +
                ((min_tp * 32ULL * sizeof(int32_t) + 255ULL) & ~255ULL) +
                256ULL + 2ULL * ((min_tp * sizeof(int32_t) + 255ULL) & ~255ULL) +
                ((min_tp * sizeof(int32_t) + 255ULL) & ~255ULL) +
                ((min_tp * size_t(L) * sizeof(float) + 255ULL) & ~255ULL);
            const size_t req_ws = moe_pool_.exl3_prefill_fused_w1w2() ? min_fused_need : min_need;
            if (moe_ws_bytes < req_ws) return false;
        }
    }
    return true;
}

uint32_t NemoChonkEngine::compute_superbatch_lora_mask(int M_wide, int S) const noexcept {
    if (!has_runtime_lora_ || !lora_batch_active_ || active_runtime_lora_idx_ == 0 ||
        !active_lora_row_phase_host_ || S <= 0) {
        return 0u;
    }
    const uint8_t gate_mask = lora_phase_gate_bitmask(active_runtime_lora_phase_gate_);
    uint32_t mask = 0u;
    int idx = 0;
    for (int off = 0; off < M_wide && idx < 32; off += S, ++idx) {
        if (gate_mask == 0x7u) {
            mask |= (1u << idx);
            continue;
        }
        const int cm = std::min(S, M_wide - off);
        for (int m = 0; m < cm; ++m) {
            const uint8_t p = active_lora_row_phase_host_[off + m];
            if (((1u << (p <= 2u ? p : 2u)) & gate_mask) != 0u) {
                mask |= (1u << idx);
                break;
            }
        }
    }
    return mask;
}

void NemoChonkEngine::run_prefill_gdp_segment_graphed(
    int start_b, int end_b, int batch_m, int S, int past_len, bool is_superbatch)
{
    const int n_blocks = cfg_.num_blocks;
    const int gdp_slot_key = gdp_wy_wmma_c16_
        ? (gdp_ring_slot_ % std::max(1, gdp_ring_slots_))
        : 0;
    const int cur_lora_idx = active_runtime_lora_idx_;
    const int cur_lora_var = current_lora_graph_variant();
    const bool cur_lora_active = lora_batch_active_;
    const bool cur_has_think_ptr = (active_lora_row_think_flags_ != nullptr);
    const uint32_t cur_mb_lora_mask = is_superbatch ? compute_superbatch_lora_mask(batch_m, S) : 0u;

    PrefillChunkGraphEntry* entry = nullptr;
    PrefillChunkGraphEntry* victim = &prefill_chunk_graph_cache_[0];
    for (int s = 0; s < PREFILL_CHUNK_GRAPH_CACHE_SLOTS; ++s) {
        auto& e = prefill_chunk_graph_cache_[s];
        if (e.exec &&
            e.start_block == start_b &&
            e.end_block == end_b &&
            e.batch_m == batch_m &&
            e.is_superbatch == is_superbatch &&
            e.gdp_ring_slot == gdp_slot_key &&
            e.active_lora_idx == cur_lora_idx &&
            e.lora_variant == cur_lora_var &&
            e.lora_batch_active == cur_lora_active &&
            e.has_lora_think_ptr == cur_has_think_ptr &&
            e.mb_lora_mask == cur_mb_lora_mask) {
            entry = &e;
            break;
        }
        if (!e.exec || (victim->exec && e.last_use < victim->last_use)) {
            victim = &e;
        }
    }

    if (!entry) {
        entry = victim;
        if (entry->exec) {
            (void)cudaGraphExecDestroy(entry->exec);
            *entry = {};
        }
        cudaGraph_t g = nullptr;
        HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
        try {
            if (is_superbatch) {
                for (int k = start_b; k < end_b; ++k) {
                    run_block_superbatch(k, batch_m, S, past_len, /*next_dsa_qo=*/-1);
                }
            } else {
                for (int k = start_b; k < end_b; ++k) {
                    const float* next_r1 = d_final_read_logit_;
                    const float* next_nw1 = d_final_norm_w_;
                    float* next_out1 = d_mixed_;
                    const float* next_r2 = nullptr;
                    const float* next_nw2 = nullptr;
                    float* next_out2 = nullptr;
                    if (k + 1 < n_blocks) {
                        const auto& nb = blocks_[k + 1];
                        next_r1 = nb.attn_conn.read_logit;
                        next_nw1 = nb.attn_conn.norm_w;
                        next_out1 = d_mixed_;
                        if (nb.spec.ffn_type == FfnType::Moe) {
                            next_r2 = nb.shortcut_read_logit;
                            next_nw2 = nb.shortcut_norm_w;
                            next_out2 = d_sc_in_;
                        }
                    }
                    run_block_multi(
                        k, batch_m, past_len, /*save_spec_hist=*/false,
                        /*read_already_done=*/true,
                        next_r1, next_nw1, next_out1,
                        next_r2, next_nw2, next_out2,
                        false, false, false, 1, /*next_dsa_qo=*/-1);
                }
            }
        } catch (...) {
            cudaGraph_t g_abort = nullptr;
            (void)cudaStreamEndCapture(stream_, &g_abort);
            if (g_abort) (void)cudaGraphDestroy(g_abort);
            throw;
        }
        HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
        HF_CUDA_CHECK(cudaGraphInstantiate(&entry->exec, g, nullptr, nullptr, 0));
        HF_CUDA_CHECK(cudaGraphDestroy(g));
        entry->start_block = start_b;
        entry->end_block = end_b;
        entry->batch_m = batch_m;
        entry->is_superbatch = is_superbatch;
        entry->gdp_ring_slot = gdp_slot_key;
        entry->active_lora_idx = cur_lora_idx;
        entry->lora_variant = cur_lora_var;
        entry->lora_batch_active = cur_lora_active;
        entry->has_lora_think_ptr = cur_has_think_ptr;
        entry->mb_lora_mask = cur_mb_lora_mask;
    }
    entry->last_use = ++prefill_chunk_graph_clock_;
    HF_CUDA_CHECK(cudaGraphLaunch(entry->exec, stream_));
    ++prefill_chunk_graph_launches_;
}

void NemoChonkEngine::set_verify_graphs_enabled(bool enabled) {
    if (use_verify_graphs_ != enabled) {
        destroy_verify_graphs();
        use_verify_graphs_ = enabled;
    }
}

void NemoChonkEngine::destroy_m1_dsa_graphs() {
    for (size_t b = 0; b < blocks_.size(); ++b) {
        if (!blocks_[b].spec.is_gdp && b < m1_graph_b_.size() && m1_graph_b_[b]) {
            (void)cudaGraphExecDestroy(m1_graph_b_[b]);
            m1_graph_b_[b] = nullptr;
        }
    }
    m1_dsa_graph_regime_ = -1;
    m1_dsa_graph_dyn_pos_topk_ = false;
    m1_dsa_graph_dyn_k_min_ = 256;
}

void NemoChonkEngine::destroy_m1_graphs() {
    for (auto& g : m1_graph_a_) {
        if (g) { (void)cudaGraphExecDestroy(g); g = nullptr; }
    }
    for (auto& g : m1_graph_b_) {
        if (g) { (void)cudaGraphExecDestroy(g); g = nullptr; }
    }
    for (auto& g : m1_graph_c_) {
        if (g) { (void)cudaGraphExecDestroy(g); g = nullptr; }
    }
    if (m1_head_logits_graph_) {
        (void)cudaGraphExecDestroy(m1_head_logits_graph_);
        m1_head_logits_graph_ = nullptr;
    }
    m1_head_logits_graph_banned_tok_ = -2;
    m1_head_logits_graph_banned_tok2_ = -2;
    if (m1_head_argmax_graph_) {
        (void)cudaGraphExecDestroy(m1_head_argmax_graph_);
        m1_head_argmax_graph_ = nullptr;
    }
    m1_head_argmax_graph_banned_tok_ = -2;
    m1_head_argmax_graph_banned_tok2_ = -2;
    for (int i = 0; i < 2; ++i) {
        for (int s = 0; s < M1_WHOLE_GRAPH_CACHE_SLOTS; ++s) {
            if (m1_whole_graph_cache_[i][s].exec) {
                (void)cudaGraphExecDestroy(m1_whole_graph_cache_[i][s].exec);
            }
            m1_whole_graph_cache_[i][s] = {};
        }
    }
    m1_whole_graph_clock_ = 0;
    m1_dsa_graph_regime_ = -1;
    m1_dsa_graph_dyn_pos_topk_ = false;
    m1_dsa_graph_dyn_k_min_ = 256;
    m1_gdp_graph_cder_dynamic_ = false;
    m1_lora_graph_variant_ = -1;
    destroy_mtp_graphs();
    destroy_verify_graphs();
    destroy_prefill_chunk_graphs();
}

void NemoChonkEngine::prof_reset_totals() noexcept {
    for (int i = 0; i < kNumProfPhases; ++i) prof_ms_[i] = 0.0;
    prof_tokens_ = 0;
    prof_chunks_ = 0;
    prof_count_ = 0;
    prof_chunk_active_ = false;
}

void NemoChonkEngine::prof_start_chunk() {
    if (!prefill_profile_enabled_ || prof_events_.empty()) return;
    prof_chunk_active_ = true;
    prof_count_ = 0;
    HF_CUDA_CHECK(cudaEventRecord(prof_events_[0], stream_));
    prof_count_ = 1;
}

void NemoChonkEngine::prof_mark(ProfPhase phase) {
    if (!prof_chunk_active_ || prof_events_.empty()) return;
    HF_CUDA_CHECK(cudaEventRecord(prof_events_[prof_count_], stream_));
    if (prof_count_ > 0) {
        prof_phases_[prof_count_ - 1] = phase;
    }
    ++prof_count_;
    if (prof_count_ >= PROF_EVENT_CAP) {
        prof_flush();
        HF_CUDA_CHECK(cudaEventRecord(prof_events_[0], stream_));
        prof_count_ = 1;
    }
}

void NemoChonkEngine::prof_flush() {
    if (!prefill_profile_enabled_ || !prof_chunk_active_ || prof_count_ <= 1) return;
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
    for (int i = 0; i + 1 < prof_count_; ++i) {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, prof_events_[size_t(i)], prof_events_[size_t(i + 1)]) == cudaSuccess) {
            prof_ms_[prof_phases_[i]] += double(ms);
        }
    }
    prof_count_ = 0;
}

void NemoChonkEngine::prof_print_summary() const {
    if (!prefill_profile_enabled_ || prof_chunks_ <= 0) return;
    double total_ms = 0.0;
    for (int i = 0; i < kNumProfPhases; ++i) total_ms += prof_ms_[i];
    const double tok_s = (total_ms > 0.0) ? (1000.0 * double(prof_tokens_) / total_ms) : 0.0;
    const bool full_vram = (cfg_.num_moe_layers == 0 || moe_pool_.is_trunk_gpu_direct());
    std::fprintf(stderr,
        "[nemochonk][prefill-prof] tokens=%d chunks=%d total=%.1fms (%.1f tok/s) full_vram_exl3=%d | "
        "dense=%.1fms moe=%.1fms gdp=%.1fms dsa=%.1fms norms=%.1fms lm_head=%.1fms other=%.1fms\n",
        prof_tokens_, prof_chunks_, total_ms, tok_s, full_vram ? 1 : 0,
        prof_ms_[kProfDense], prof_ms_[kProfMoe], prof_ms_[kProfGdp],
        prof_ms_[kProfDsa], prof_ms_[kProfNorms], prof_ms_[kProfLmHead],
        prof_ms_[kProfOther]);
    std::fflush(stderr);
}

void NemoChonkEngine::release() {
    if (cache_scout_) {
        cache_scout_->stop();
        cache_scout_.reset();
    }
    flush_dirty_prefix_to_disk();
    if (!disk_spill_.flush() && disk_spill_.enabled()) {
        std::fprintf(stderr,
            "[nemochonk][prefix-spill] Warning: final flush failed (%llu write error(s)): %s\n",
            static_cast<unsigned long long>(disk_spill_.write_errors()),
            disk_spill_.last_error().c_str());
        std::fflush(stderr);
    }
    disk_spill_.release();

    {
        std::lock_guard<std::mutex> lk(prefix_mtx_);
        prefix_ring_enabled_ = false;
        prefix_hashed_blocks_ = 0;
        model_fp_ = 0;
        weights_tokenizer_fp_ = 0;
        model_fp_hash_ = {};
        active_opdiag_hash_ = {};
        folded_lora_fp_hash_ = {};
        prefix_rolling_hash_ = {};
        last_prefix_hashes_.clear();
        last_prefix_tokens_.clear();
        last_prefix_adapter_hash_ = {};
        prefix_kv_ring_.clear();
        prefix_state_ring_.clear();
        prefix_kv_bytes_used_ = 0;
        prefix_state_bytes_used_ = 0;
        has_rolling_decode_ckpt_ = false;
        rolling_decode_hash_ = {};
        rolling_decode_pos_ = 0;
        set_current_leaf({});
        prefix_clock_ = 0;
        prefix_hits_ = 0;
        prefix_misses_ = 0;
        prefix_saves_ = 0;
        prefix_saved_tokens_ = 0;
        prefix_evictions_ = 0;
        prefix_disk_hits_ = 0;
    }
    free_parked_session_slots();
    resident_.clear();
    in_guest_mode_ = false;
    guest_parked_slot_ = -1;
    pending_hot_resume_slot_ = -1;
    guest_max_extent_ = 0;
    parking_policy_ = {};

    // Ensure all async work on stream_ finishes before freeing pinned host buffers, events, or arena VRAM.
    wait_clear_kv_prefetch();
    if (stream_) { (void)cudaStreamSynchronize(stream_); }
    destroy_m1_graphs();
    m1_graph_a_.clear();
    m1_graph_b_.clear();
    m1_graph_c_.clear();

    moe_pool_.release();
    lm_head_screen_.release();
    mtp_nanospec_.release();
    decensor_gpu_.free();
    decensor_cfg_ = {};
    decensor_map_name_.clear();
    decensor_vram_kib_ = 0.0;
    decensor_saved_strength_scale_ = 1.0f;
    decensor_map_content_hash_ = {};
    active_decensor_hash_ = {};
    decensor_in_think_ = false;

    if (h_emb_buf_)       { (void)cudaFreeHost(h_emb_buf_); h_emb_buf_ = nullptr; }
    if (h_tok_emb_pinned_) { (void)cudaFreeHost(h_tok_emb_pinned_); h_tok_emb_pinned_ = nullptr; }
    if (tok_emb_reg_ptr_)  { (void)cudaHostUnregister(tok_emb_reg_ptr_); tok_emb_reg_ptr_ = nullptr; tok_emb_reg_bytes_ = 0; }
    d_tok_emb_mapped_ = nullptr;
    if (h_mtp_emb_buf_)   { (void)cudaFreeHost(h_mtp_emb_buf_); h_mtp_emb_buf_ = nullptr; }
    if (h_dsa_kv_cache_)    { (void)cudaFreeHost(h_dsa_kv_cache_); h_dsa_kv_cache_ = nullptr; }
    if (h_mtp_kv_cache_)    { (void)cudaFreeHost(h_mtp_kv_cache_); h_mtp_kv_cache_ = nullptr; }
    if (h_dsa_idx_k_cache_) { (void)cudaFreeHost(h_dsa_idx_k_cache_); h_dsa_idx_k_cache_ = nullptr; }
    if (h_mtp_idx_k_cache_) { (void)cudaFreeHost(h_mtp_idx_k_cache_); h_mtp_idx_k_cache_ = nullptr; }
    if (h_pageable_kv_bounce_)  { (void)cudaFreeHost(h_pageable_kv_bounce_); h_pageable_kv_bounce_ = nullptr; }
    if (h_pageable_idx_bounce_) { (void)cudaFreeHost(h_pageable_idx_bounce_); h_pageable_idx_bounce_ = nullptr; }
    if (cpu_mqa_state_)         { cpu_mqa_state_->release_idx_layer_bounces(); }
    d_pageable_kv_bounce_ = nullptr;
    d_pageable_idx_bounce_ = nullptr;
    pageable_kv_bounce_bytes_ = 0;
    pageable_kv_bounce_rows_ = 0;
    pageable_idx_bounce_bytes_ = 0;
    pageable_idx_bounce_rows_ = 0;
    if (h_dsa_kv_pageable_) {
        free_unpinned_ddr5_thp(h_dsa_kv_pageable_, dsa_kv_pageable_bytes_);
        h_dsa_kv_pageable_ = nullptr;
        dsa_kv_pageable_bytes_ = 0;
    }
    if (h_dsa_idx_k_pageable_) {
        free_unpinned_ddr5_thp(h_dsa_idx_k_pageable_, dsa_idx_k_pageable_bytes_);
        h_dsa_idx_k_pageable_ = nullptr;
        dsa_idx_k_pageable_bytes_ = 0;
    }
    avx512_indexer_.reset();
    cpu_idx_summaries_.clear();
    cpu_idx_built_blocks_.clear();
    if (h_cpu_idx_q_)     { (void)cudaFreeHost(h_cpu_idx_q_); h_cpu_idx_q_ = nullptr; }
    if (h_cpu_idx_w_)     { (void)cudaFreeHost(h_cpu_idx_w_); h_cpu_idx_w_ = nullptr; }
    if (h_cpu_idx_topk_)  { (void)cudaFreeHost(h_cpu_idx_topk_); h_cpu_idx_topk_ = nullptr; }
    if (h_cpu_idx_count_) { (void)cudaFreeHost(h_cpu_idx_count_); h_cpu_idx_count_ = nullptr; }
    dsa_idx_cpu_avx512_ = false;
    dsa_idx_cpu_min_pos_ = 131072;
    dsa_idx_cpu_threads_ = 16;
    cpu_mqa_state_.reset();
    if (h_cpu_mqa_q_)     { (void)cudaFreeHost(h_cpu_mqa_q_); h_cpu_mqa_q_ = nullptr; }
    if (h_cpu_mqa_out_)   { (void)cudaFreeHost(h_cpu_mqa_out_); h_cpu_mqa_out_ = nullptr; }
    if (h_cpu_mqa_topk_)  { (void)cudaFreeHost(h_cpu_mqa_topk_); h_cpu_mqa_topk_ = nullptr; }
    if (h_cpu_mqa_count_) { (void)cudaFreeHost(h_cpu_mqa_count_); h_cpu_mqa_count_ = nullptr; }
    h_cpu_mqa_dense_ids_.clear();
    h_cpu_mqa_prefill_q_.clear();
    h_cpu_mqa_prefill_out_.clear();
    h_cpu_mqa_prefill_idx_q_.clear();
    h_cpu_mqa_prefill_idx_w_.clear();
    h_cpu_mqa_prefill_topk_.clear();
    h_cpu_mqa_prefill_counts_.clear();
    h_dsa_per_head_alpha_.clear();
    dsa_mqa_cpu_avx512_ = false;
    if (d_sid_gpu_summaries_)     { (void)cudaFree(d_sid_gpu_summaries_); d_sid_gpu_summaries_ = nullptr; }
    if (d_sid_gpu_active_blocks_) { (void)cudaFree(d_sid_gpu_active_blocks_); d_sid_gpu_active_blocks_ = nullptr; }
    if (d_sid_gpu_active_count_)  { (void)cudaFree(d_sid_gpu_active_count_); d_sid_gpu_active_count_ = nullptr; }
    sid_gpu_built_blocks_.clear();
    sid_gpu_active_ = false;
    sid_gpu_max_blocks_ = 0;
    sid_gpu_num_layers_ = 0;
    router_thermo_active_ = false;
    router_thermo_layers_folded_ = 0;
    router_thermo_experts_folded_ = 0;
    mslot_v3_lora_ = false;
    lazy_kv_pool_.release_all_chunks();
    lazy_idx_pool_.release_all_chunks();
    longctx_pageable_8m_active_ = false;
    pageable_kv_stage_bytes_ = 0;
    pageable_idx_stage_bytes_ = 0;
    d_dsa_kv_cache_ = nullptr;
    d_mtp_kv_cache_ = nullptr;
    d_dsa_idx_k_cache_ = nullptr;
    d_mtp_idx_k_cache_ = nullptr;
    dsa_kv_is_host_ = false;
    dsa_idx_is_host_ = false;
    has_per_head_alpha_ = false;
    d_dsa_per_head_alpha_ = nullptr;
    dsa_dynamic_pos_topk_ = false;
    dsa_dynamic_k_min_ = hf::settings::kDsaDynamicKMinDefault;
    kv_eden_unbiased_ = false;
    (void)audit_dumper_.close();
    idx_int4_ = false;
    mtp_idx_k_row_bytes_ = 0;
    idx_score_rows_ = 0;
    stream_idx_state_ = {};
    block3_state_ = {};
    erase_pb64_log_state(this);
    if (h_batch_pkt_)     { (void)cudaFreeHost(h_batch_pkt_); h_batch_pkt_ = nullptr; }
    if (d_batch_pkt_)     { (void)cudaFree(d_batch_pkt_); d_batch_pkt_ = nullptr; }
    std::memset(batch_slot_phase_, 0, sizeof(batch_slot_phase_));
    if (h_mtp_ctrl_)      { (void)cudaFreeHost(h_mtp_ctrl_); h_mtp_ctrl_ = nullptr; }
    h_mtp_pos_ = nullptr;
    if (h_turbo_v3_ctrl_) { (void)cudaFreeHost(h_turbo_v3_ctrl_); h_turbo_v3_ctrl_ = nullptr; }
    if (h_dsa_ctrl_)      { (void)cudaFreeHost(h_dsa_ctrl_); h_dsa_ctrl_ = nullptr; }
    h_dsa_pos_ = nullptr;
    if (h_mtp_tok_ids_)   { (void)cudaFreeHost(h_mtp_tok_ids_); h_mtp_tok_ids_ = nullptr; }
    for (int i = 0; i < PF_TOK_RING_SLOTS; ++i) {
        if (ev_pf_tok_ids_[i]) { (void)cudaEventDestroy(ev_pf_tok_ids_[i]); ev_pf_tok_ids_[i] = nullptr; }
        if (h_pf_tok_ids_ring_[i]) { (void)cudaFreeHost(h_pf_tok_ids_ring_[i]); h_pf_tok_ids_ring_[i] = nullptr; }
    }
    d_pf_tok_ids_ = nullptr;
    pf_tok_ids_cap_ = 0;
    pf_tok_ids_slot_ = 0;
    if (h_gdp_ring_slot_) { (void)cudaFreeHost(h_gdp_ring_slot_); h_gdp_ring_slot_ = nullptr; }
    if (h_lora_row_think_flags_) { (void)cudaFreeHost(h_lora_row_think_flags_); h_lora_row_think_flags_ = nullptr; }
    for (size_t t = 1; t < d_slot2_tables_.size(); ++t) {
        if (d_slot2_tables_[t]) { (void)cudaFree(d_slot2_tables_[t]); d_slot2_tables_[t] = nullptr; }
    }
    if (h_slot2_active_table_ptr_) {
        (void)cudaFreeHost(h_slot2_active_table_ptr_);
        h_slot2_active_table_ptr_ = nullptr;
        d_slot2_active_table_ptr_ = nullptr;
    } else if (d_slot2_active_table_ptr_) {
        (void)cudaFree(d_slot2_active_table_ptr_);
        d_slot2_active_table_ptr_ = nullptr;
    }
    slot2_ptr_mapped_ = false;
    if (h_verify_argmax_) { (void)cudaFreeHost(h_verify_argmax_); h_verify_argmax_ = nullptr; }
    if (h_draft_pairs_)   { (void)cudaFreeHost(h_draft_pairs_); h_draft_pairs_ = nullptr; }
    h_draft_pair_ = nullptr;
    if (h_sample_out_)       { (void)cudaFreeHost(h_sample_out_); h_sample_out_ = nullptr; }
    if (h_sample_draft_ids_) { (void)cudaFreeHost(h_sample_draft_ids_); h_sample_draft_ids_ = nullptr; }
    if (h_verify_topk_lp_)    { (void)cudaFreeHost(h_verify_topk_lp_); h_verify_topk_lp_ = nullptr; }
    if (h_sample_row_seeds_)  { (void)cudaFreeHost(h_sample_row_seeds_); h_sample_row_seeds_ = nullptr; }
    if (d_verify_topk_lp_)    { (void)cudaFree(d_verify_topk_lp_); d_verify_topk_lp_ = nullptr; }
    if (d_verify_lp_tgt_ids_) { (void)cudaFree(d_verify_lp_tgt_ids_); d_verify_lp_tgt_ids_ = nullptr; }
    if (d_sample_row_seeds_)  { (void)cudaFree(d_sample_row_seeds_); d_sample_row_seeds_ = nullptr; }
    gpu_topk_logprobs_enabled_ = false;
    sampled_ingraph_wy_ = false;
    sampler_scratch_warm_ = false;
    if (h_sl_ema_pinned_) { (void)cudaFreeHost(h_sl_ema_pinned_); h_sl_ema_pinned_ = nullptr; }
    if (h_sl_ids_pinned_) { (void)cudaFreeHost(h_sl_ids_pinned_); h_sl_ids_pinned_ = nullptr; }
    if (h_prefix_stage_)  { (void)cudaFreeHost(h_prefix_stage_); h_prefix_stage_ = nullptr; }
    h_prefix_stage_bytes_ = 0;
    if (h_idx_stage_)     { (void)cudaFreeHost(h_idx_stage_); h_idx_stage_ = nullptr; }
    h_idx_stage_bytes_ = 0;
    if (d_pen_ids_)       { (void)cudaFree(d_pen_ids_); d_pen_ids_ = nullptr; }
    if (d_pen_counts_)    { (void)cudaFree(d_pen_counts_); d_pen_counts_ = nullptr; }
    if (d_bias_ids_)      { (void)cudaFree(d_bias_ids_); d_bias_ids_ = nullptr; }
    if (d_bias_vals_)     { (void)cudaFree(d_bias_vals_); d_bias_vals_ = nullptr; }
    pen_cap_ = 0;
    bias_cap_ = 0;
    if (cublas_) {
        if (hf::g_exl3_prefill_cublas == cublas_) hf::g_exl3_prefill_cublas = nullptr;
        (void)cublasDestroy(cublas_);
        cublas_ = nullptr;
    }
    for (cudaEvent_t ev : prof_events_) {
        if (ev) (void)cudaEventDestroy(ev);
    }
    prof_events_.clear();
    prof_reset_totals();
    prefill_profile_enabled_ = false;

    if (kv_prefetch_active_ && stream_ && ev_kv_stage_done_) {
        (void)cudaStreamWaitEvent(stream_, ev_kv_stage_done_, 0);
    }
    if (kv_stage_stream_) { (void)cudaStreamSynchronize(kv_stage_stream_); }
    clear_kv_prefetch_state();
    if (ev_kv_stage_start_) { (void)cudaEventDestroy(ev_kv_stage_start_); ev_kv_stage_start_ = nullptr; }
    if (ev_kv_stage_done_)  { (void)cudaEventDestroy(ev_kv_stage_done_);  ev_kv_stage_done_ = nullptr; }
    if (kv_stage_stream_)   { (void)cudaStreamDestroy(kv_stage_stream_);  kv_stage_stream_ = nullptr; }
    if (shexp_stream_)      { (void)cudaStreamSynchronize(shexp_stream_); }
    for (auto& ev : ev_shexp_fork_) { if (ev) (void)cudaEventDestroy(ev); }
    ev_shexp_fork_.clear();
    for (auto& ev : ev_shexp_join_) { if (ev) (void)cudaEventDestroy(ev); }
    ev_shexp_join_.clear();
    if (shexp_stream_)      { (void)cudaStreamDestroy(shexp_stream_);     shexp_stream_ = nullptr; }
    moe_shexp_parallel_dag_ = false;
    d_shexp_scratch_bf16_ = nullptr;
    shexp_scratch_bf16_elems_ = 0;
    d_shexp_lora_tmp_ = nullptr;
    shexp_lora_tmp_rank_ = 0;
    d_shexp_routed_out_ = nullptr;
    gdp_wy_shadow_active_ = false;
    gdp_wy_max_m_ = 0;
    gdp_wy_host_committed_idx_ = 0;
    d_gdp_wy_layer_scratch_ = nullptr;
    gdp_wy_layer_scratch_bytes_ = 0;
    gdp_wy_commit_layout_ = {};
    d_gdp_wy_commit_cache_ = nullptr;
    d_gdp_wy_qkv_raw_hist_ = nullptr;
    gdp_wy_qkv_raw_stride_elems_ = 0;
    d_gdp_wy_committed_idx_ = nullptr;
    d_gdp_wy_old_idx_ = nullptr;
    d_gdp_wy_accept_count_ = nullptr;
    gdp_cder_mode_ = 0;
    page_balsa64_active_ = false;
    pb64_prune_consumer_ready_ = false;
    pb64_max_pages_ = 0;
    pb64_num_layers_ = 0;
    d_pb64_pages_ = nullptr;
    d_pb64_active_pages_ = nullptr;
    d_pb64_active_count_ = nullptr;
    d_pb64_overflow_flag_ = nullptr;
    d_pb64_warm_tau_ = nullptr;
    d_pb64_tau_active_ = nullptr;
    d_pb64_prev_topk_ = nullptr;
    d_pb64_prev_counts_ = nullptr;
    pb64_last_active_count_ = 0;
    pb64_last_pruned_pages_ = 0;
    pb64_prune_calls_ = 0;
    if (stream_)            { (void)cudaStreamDestroy(stream_);           stream_ = nullptr; }

    arena_.release();
    st_.close();
    active_lora_stack_.reset();
    has_lora_ = false;
    has_runtime_lora_ = false;
    runtime_lora_names_.clear();
    runtime_lora_scales_.clear();
    runtime_lora_phase_gates_.clear();
    runtime_lora_index_.clear();
    runtime_lora_hashes_.clear();
    runtime_lora_content_hashes_.clear();
    host_lora_slot_tables_.clear();
    scratch_lora_slot_table_.clear();
    d_active_lora_slots_ = nullptr;
    d_runtime_lora_weights_ = nullptr;
    d_lora_tmp_ = nullptr;
    d_lora_row_think_flags_ = nullptr;
    active_lora_row_think_flags_ = nullptr;
    active_lora_row_phase_host_ = nullptr;
    lora_row_think_cap_ = 0;
    lora_think_ring_slot_ = 0;
    lora_phase_state_ = (inst_open_id_ >= 0 && inst_close_id_ >= 0) ? 0u : 2u;
    lora_batch_phase_mask_ = 0u;
    lora_batch_active_ = false;
    verify_row_phases_count_ = 0;
    verify_row_decensor_count_ = 0;
    m1_lora_graph_variant_ = -1;
    runtime_lora_num_slots_ = 0;
    runtime_lora_max_rank_ = 0;
    {
        std::lock_guard<std::mutex> lk(active_lora_mtx_);
        active_runtime_lora_idx_ = 0;
        active_runtime_lora_phase_gate_ = LoRAPhaseGate::All;
        active_runtime_lora_name_.clear();
    }
    active_runtime_lora_hash_ = {};
    slot2_active_hash_ = {};
    active_prefix_adapter_hash_ = {};
    last_prefix_adapter_hash_ = {};
    runtime_lora_vram_bytes_ = 0;
    has_slot0_ = false;
    slot0_name_.clear();
    slot0_alpha_ = 0.0f;
    slot0_base_scale_ = 1.0f;
    slot0_vram_bytes_ = 0;
    slot0_content_hash_ = {};
    host_slot0_base_table_.clear();
    host_slot0_table_.clear();
    d_slot0_slots_ = nullptr;
    d_slot0_weights_ = nullptr;
    has_slot1_ = false;
    slot1_name_.clear();
    slot1_scale_ = 0.0f;
    slot1_vram_bytes_ = 0;
    slot1_hash_ = {};
    host_slot1_table_.clear();
    d_slot1_slots_ = nullptr;
    d_slot1_weights_ = nullptr;
    lora_hotpool_cap_mib_ = kDefaultLoraHotPoolMiB;
    lora_hotpool_used_bytes_ = 0;
    slot2_resident_.clear();
    d_slot2_tables_.clear();
    d_slot2_active_table_ptr_ = nullptr;
    host_slot2_cold_weights_.clear();
    d_slot2_cold_weights_ = nullptr;
    d_slot2_cold_slots_ = nullptr;
    loaded_cold_slot2_idx_ = -1;
    scratch_slot2_cold_table_.clear();

    blocks_.clear();
    mtp_ = {};
    blk_indexer_ordinal_.clear();
    history_ids_.clear();
    h_logits_.clear();
    h_verify_logits_.clear();
    h_kv_pack_stage_.clear();
    last_draft_ids_.clear();

    tok_emb_ptr_ = nullptr;
    tok_emb_dtype_.clear();
    tok_emb_dtype_code_ = 0;
    tok_emb_wide_ = false;
    set_cur_pos(0);
    mtp_kv_pos_ = 0;
    mtp_dig_window_ = 0;
    mtp_idx_cap_ = 0;
    mtp_kv_cap_ = 0;
    d_mtp_idx_pos_ = nullptr;
    mtp_kv_batch_cap_ = 1;
    mtp_draft_k_ = 3;
    verify_k_max_ = 3;
    runtime_max_spec_k_ = DEFAULT_MAX_SPEC_K;
    verify_buf_rows_ = MIN_VERIFY_BUF_ROWS;
    lm_head_654_rt_.release();
    release_m654_slabs();
    lm_head_654_active_ = false;
    release_draft_head_16k();
    mtp_resident_only_psr_ = false;
    rt_lora_.clear();
    lora_int8_device_enabled_ = false;
    dp_mtp_tree_enabled_ = false;
    dp_mtp_tree_policy_.reset(1);
    psr_cap_ = 0;
    psr_protect_ = 2;
    psr_strict_zero_ = false;
    psr_mtp_enabled_ = false;
    max_seq_len_ = 0;
    max_batch_slots_ = 1;
    slot_suffix_cap_ = 4096;
    kv_row_cap_ = 0;
    m1_graph_launches_ = 0;
    mtp_graph_launches_ = 0;
    mtp_chain_launches_ = 0;
    mtp_chain_k_ = 0;
    turbochip_v3_enabled_ = false;
    turbochip_v3_bellman_ = false;
    turbochip_v3_gate_a_ = 0.23f;
    turbochip_v3_gate_b0_ = 0.46f;
    turbo_v3_launches_ = 0;
    turbo_v3_steps_run_ = 0;
    turbo_v3_steps_skipped_ = 0;
    mtp_profile_enabled_ = false;
    mtp_prof_ = {};
    verify_graph_launches_ = 0;
    prefill_chunk_graph_launches_ = 0;
    prefill_chunk_graph_enabled_ = false;
    use_mtp_graphs_ = false;
    use_verify_graphs_ = false;
    use_graph_cache_ = true;
    ingraph_mtp_kv_ = true;
    skip_mtp_row0_ = true;
    mtp_row0_valid_pos_ = -1;
    mtp_row0_valid_tok_ = -1;
    vocab_ema_stride_ = 4;
    vocab_ema_round_ = 0;
    last_verify_ingraph_mtp_kv_ = false;
    last_verify_ingraph_greedy_commit_ = false;
    last_verify_ingraph_sampled_commit_ = false;
    last_verify_valid_ = false;
    last_verify_base_pos_ = 0;
    last_verify_old_ring_slot_ = 0;
    last_verify_old_mtp_kv_pos_ = 0;
    last_verify_old_hashed_blocks_ = 0;
    last_verify_old_rolling_hash_ = {};
    last_verify_n_acc_ = 0;
    last_verify_m_ = 0;
    last_verify_row_phases_count_ = 0;
    last_verify_row_decensor_count_ = 0;
    gdp_decode_fused_ = true;
    gdp_wy_prefill_ = false;
    gdp_wy_wmma_c16_ = false;
    dsa_idx_bf16_fused_ = true;
    dsa_kv_cross_prefetch_ = true;
    moe_super_batch_ = 0;
    d_shared_big_ = nullptr;
    shared_big_elems_ = 0;
    dsa_host_stage_opt_ = 0;
    prefix_fast_lookup_ = true;
    m1_dsa_graph_regime_ = -1;
    m1_dsa_graph_dyn_pos_topk_ = false;
    m1_dsa_graph_dyn_k_min_ = 256;
    m1_gdp_graph_cder_dynamic_ = false;
    shortcut_overlaps_ = 0;
    dsa_prefill_flushes_ = 0;
    gdp_heads_total_ = 0;
    gdp_ring_slots_ = 1;
    gdp_ring_slot_ = 0;
    d_gdp_ring_slot_ = nullptr;
    gdp_state_q_bytes_ = 0;
    gdp_state_s_bytes_ = 0;
    statetier_int8_ = false;
    gdp_decay_shift_ = 0.0f;
    d_gdp_state_q_ = nullptr;
    d_gdp_state_s_ = nullptr;
    d_gdp_qkv_tmp_ = nullptr;
    gdp_qkv_tmp_chunk_ = 0;
    d_q4_argmax_vals_ = nullptr;
    d_q4_argmax_idx_ = nullptr;
    d_q4_argmax_sumexp_ = nullptr;
    d_draft_pairs_ = nullptr;
    d_draft_pair_ = nullptr;
    d_mtp_ctrl_ = nullptr;
    d_mtp_tok_in_ = nullptr;
    d_mtp_pos_ = nullptr;
    d_turbo_v3_ctrl_ = nullptr;
    d_dsa_ctrl_ = nullptr;
    d_dsa_pos_ = nullptr;
    d_dsa_toks_ = nullptr;
    d_mtp_tok_ids_ = nullptr;
    d_sample_draft_ids_ = nullptr;
    d_sample_out_ = nullptr;
    d_argmax_stage_vals_ = nullptr;
    d_argmax_stage_idx_ = nullptr;
    spec_min_ = 0.30f;
    spec_chain1_ = 0.85f;
    spec_chain2_ = 0.70f;
    spec_always_d0_ = false;
    last_draft_prob_ = 1.0f;
    draft_sl_n_ = 0;
    draft_sl_decay_ = 0.99f;
    if (prefill_profile_enabled_) {
        prof_reset_totals();
    }
    draft_sl_ready_ = false;
    draft_sl_since_ = 0;
    draft_sl_refreshes_ = 0;
    d_vocab_ema_ = nullptr;
    d_sl_ids_ = nullptr;
    d_sl_block_ids_ = nullptr;
    d_sl_q4_ = nullptr;
    d_sl_scales_ = nullptr;
    h_sl_ema_.clear();
    h_sl_ids_.clear();
    use_q4_trunk_ = false;
    use_q4_lm_head_ = false;
    has_exl3_backbone_ = false;
    q4_trunk_matrices_ = 0;
    q4_trunk_vram_bytes_ = 0;
    q4_trunk_mxfp8_equiv_bytes_ = 0;
    kv_mode_ = NemoChonkKvMode::FP8;
    kv_eden_unbiased_ = false;
    initialized_ = false;
}

MatrixWeight NemoChonkEngine::upload_matrix(
    const std::string& name, int rows, int cols, bool quantize_fp8)
{
    const auto& ti = st_.get_info(name);
    const void* raw = st_.raw_ptr(name);
    const size_t ne = size_t(rows) * size_t(cols);
    const std::string qname = derive_qscale_name(name);
    const bool has_qscale = st_.has_tensor(qname);
    const bool has_lora_target = (active_lora_stack_ && active_lora_stack_->has_target(name));

    // Pre-quantized FP8 tensor in checkpoint
    if (ti.dtype == "F8_E4M3" || ti.dtype == "U8") {
        if (has_lora_target) {
            throw std::runtime_error(
                "NemoChonkEngine: cannot fold Swift-LoRA into pre-quantized FP8 tensor '" +
                name + "' (expected BF16/F16/F32 base weight)");
        }
        if (ti.nbytes < ne) {
            throw std::runtime_error("NemoChonkEngine: FP8 size mismatch for " + name);
        }
        uint8_t* d_fp8 = arena_.alloc_typed<uint8_t>(ne, name.c_str(), 256);
        HF_CUDA_CHECK(cudaMemcpy(d_fp8, raw, ne, cudaMemcpyHostToDevice));
        const int ng = cols >> 5;
        uint8_t* d_ue8m0 = arena_.alloc_typed<uint8_t>(size_t(rows) * size_t(ng), qname.c_str(), 256);
        if (has_qscale) {
            const auto& qi = st_.get_info(qname);
            const void* qraw = st_.raw_ptr(qname);
            if (qi.dtype == "U8" && qi.nbytes >= size_t(rows) * size_t(ng)) {
                HF_CUDA_CHECK(cudaMemcpy(d_ue8m0, qraw, size_t(rows) * size_t(ng), cudaMemcpyHostToDevice));
            } else {
                std::vector<uint8_t> h_e8(size_t(rows) * size_t(ng), 127);
                const size_t qcount = std::min<size_t>(size_t(rows) * size_t(ng), qi.nbytes / 4);
                if (qi.dtype == "F32") {
                    const auto* qf = static_cast<const float*>(qraw);
                    for (size_t i = 0; i < qcount; ++i) {
                        uint32_t bits = bitcast_f32_u32(qf[i]);
                        uint32_t e = (bits >> 23) & 0xFFu;
                        if (e < 1u) e = 1u;
                        if (e > 254u) e = 254u;
                        h_e8[i] = static_cast<uint8_t>(e);
                    }
                }
                HF_CUDA_CHECK(cudaMemcpy(d_ue8m0, h_e8.data(), h_e8.size(), cudaMemcpyHostToDevice));
            }
        } else {
            HF_CUDA_CHECK(cudaMemset(d_ue8m0, 127, size_t(rows) * size_t(ng)));
        }
        return MatrixWeight{d_fp8, d_ue8m0, rows, cols, true};
    }

    // Optional Q4Sym32 Dense Trunk (NEFON_NEMOCHONK_Q4_TRUNK=1): quantize eligible
    // BF16 / F32 / F16 (including Swift-LoRA-folded!) trunk matrices into 4.5 bpw Q4Sym32.
    const bool want_q4 =
        use_q4_trunk_ && is_q4_trunk_eligible(name, rows, cols, quantize_fp8, use_q4_lm_head_);
    if (want_q4) {
        const size_t q4_bytes = q4_trunk_q4_bytes(rows, cols);
        const size_t sc_elems = size_t(rows) * size_t(cols >> 5);
        std::vector<uint8_t> h_q4(q4_bytes);
        std::vector<uint16_t> h_sc(sc_elems);

        if (ti.dtype == "BF16") {
            if (ti.nbytes < ne * sizeof(uint16_t)) {
                throw std::runtime_error("NemoChonkEngine: BF16 size mismatch for " + name);
            }
            if (has_lora_target) {
                std::vector<uint16_t> folded_bf16(ne);
                std::memcpy(folded_bf16.data(), raw, ne * sizeof(uint16_t));
                active_lora_stack_->fold_into_bf16(name, folded_bf16.data(), rows, cols, opt_.cpu_threads);
                quantize_bf16_to_q4_trunk_cpu(folded_bf16.data(), h_q4.data(), h_sc.data(), rows, cols);
            } else {
                quantize_bf16_to_q4_trunk_cpu(
                    static_cast<const uint16_t*>(raw), h_q4.data(), h_sc.data(), rows, cols);
            }
        } else if (ti.dtype == "F32") {
            if (ti.nbytes < ne * sizeof(float)) {
                throw std::runtime_error("NemoChonkEngine: F32 size mismatch for " + name);
            }
            if (has_lora_target) {
                std::vector<float> tmp_f32(ne);
                std::memcpy(tmp_f32.data(), raw, ne * sizeof(float));
                active_lora_stack_->fold_into_f32(name, tmp_f32.data(), rows, cols, opt_.cpu_threads);
                quantize_f32_to_q4_trunk_cpu(tmp_f32.data(), h_q4.data(), h_sc.data(), rows, cols);
            } else {
                quantize_f32_to_q4_trunk_cpu(
                    static_cast<const float*>(raw), h_q4.data(), h_sc.data(), rows, cols);
            }
        } else if (ti.dtype == "F16") {
            if (ti.nbytes < ne * sizeof(uint16_t)) {
                throw std::runtime_error("NemoChonkEngine: F16 size mismatch for " + name);
            }
            std::vector<float> tmp_f32(ne);
            if (has_lora_target) {
                std::vector<uint16_t> tmp_f16(ne);
                std::memcpy(tmp_f16.data(), raw, ne * sizeof(uint16_t));
                active_lora_stack_->fold_into_f16(name, tmp_f16.data(), rows, cols, opt_.cpu_threads);
                for (size_t i = 0; i < ne; ++i) tmp_f32[i] = fp16_bits_to_f32(tmp_f16[i]);
            } else {
                const auto* src = static_cast<const uint16_t*>(raw);
                for (size_t i = 0; i < ne; ++i) tmp_f32[i] = fp16_bits_to_f32(src[i]);
            }
            quantize_f32_to_q4_trunk_cpu(tmp_f32.data(), h_q4.data(), h_sc.data(), rows, cols);
        } else {
            throw std::runtime_error("NemoChonkEngine: unsupported dtype '" + ti.dtype + "' for " + name);
        }

        uint8_t* d_q4  = arena_.alloc_typed<uint8_t>(q4_bytes, name.c_str(), 256);
        uint16_t* d_sc = arena_.alloc_typed<uint16_t>(sc_elems, (name + ".q4_scale").c_str(), 256);
        HF_CUDA_CHECK(cudaMemcpy(d_q4, h_q4.data(), q4_bytes, cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_sc, h_sc.data(), sc_elems * sizeof(uint16_t), cudaMemcpyHostToDevice));

        ++q4_trunk_matrices_;
        q4_trunk_vram_bytes_ += q4_trunk_total_bytes(rows, cols);
        q4_trunk_mxfp8_equiv_bytes_ += ne + sc_elems;
        return MatrixWeight{d_q4, reinterpret_cast<const uint8_t*>(d_sc), rows, cols, false, true};
    }

    // Convert source to BF16 host buffer if F16/F32 (or when folding Swift-LoRA into BF16)
    std::vector<uint16_t> converted_bf16;
    const uint16_t* w_bf16 = nullptr;
    if (ti.dtype == "BF16") {
        if (ti.nbytes < ne * sizeof(uint16_t)) {
            throw std::runtime_error("NemoChonkEngine: BF16 size mismatch for " + name);
        }
        if (has_lora_target) {
            converted_bf16.resize(ne);
            std::memcpy(converted_bf16.data(), raw, ne * sizeof(uint16_t));
            active_lora_stack_->fold_into_bf16(name, converted_bf16.data(), rows, cols, opt_.cpu_threads);
            w_bf16 = converted_bf16.data();
        } else {
            w_bf16 = static_cast<const uint16_t*>(raw);
        }
    } else if (ti.dtype == "F32") {
        if (ti.nbytes < ne * sizeof(float)) {
            throw std::runtime_error("NemoChonkEngine: F32 size mismatch for " + name);
        }
        converted_bf16.resize(ne);
        if (has_lora_target) {
            std::vector<float> tmp_f32(ne);
            std::memcpy(tmp_f32.data(), raw, ne * sizeof(float));
            active_lora_stack_->fold_into_f32(name, tmp_f32.data(), rows, cols, opt_.cpu_threads);
            for (size_t i = 0; i < ne; ++i) converted_bf16[i] = nemochonk_f32_to_bf16_bits(tmp_f32[i]);
        } else {
            const auto* src = static_cast<const float*>(raw);
            for (size_t i = 0; i < ne; ++i) converted_bf16[i] = nemochonk_f32_to_bf16_bits(src[i]);
        }
        w_bf16 = converted_bf16.data();
    } else if (ti.dtype == "F16") {
        if (ti.nbytes < ne * sizeof(uint16_t)) {
            throw std::runtime_error("NemoChonkEngine: F16 size mismatch for " + name);
        }
        converted_bf16.resize(ne);
        if (has_lora_target) {
            std::vector<uint16_t> tmp_f16(ne);
            std::memcpy(tmp_f16.data(), raw, ne * sizeof(uint16_t));
            active_lora_stack_->fold_into_f16(name, tmp_f16.data(), rows, cols, opt_.cpu_threads);
            for (size_t i = 0; i < ne; ++i) converted_bf16[i] = nemochonk_f32_to_bf16_bits(fp16_bits_to_f32(tmp_f16[i]));
        } else {
            const auto* src = static_cast<const uint16_t*>(raw);
            for (size_t i = 0; i < ne; ++i) converted_bf16[i] = nemochonk_f32_to_bf16_bits(fp16_bits_to_f32(src[i]));
        }
        w_bf16 = converted_bf16.data();
    } else {
        throw std::runtime_error("NemoChonkEngine: unsupported dtype '" + ti.dtype + "' for " + name);
    }

    if (quantize_fp8 && (cols & 31) == 0) {
        const int ng = cols >> 5;
        const size_t n_blocks = size_t(rows) * size_t(ng);
        std::vector<uint8_t> h_fp8(ne);
        std::vector<uint8_t> h_e8(n_blocks);

        if (has_qscale && !has_lora_target) {
            const auto& qi = st_.get_info(qname);
            const void* qraw = st_.raw_ptr(qname);
            std::vector<float> qscale_f32;
            const float* qs_ptr = nullptr;
            if (qi.dtype == "F32" && qi.nbytes >= n_blocks * sizeof(float)) {
                qs_ptr = static_cast<const float*>(qraw);
            } else {
                qscale_f32.resize(n_blocks, 1.0f);
                if (qi.dtype == "BF16") {
                    const auto* qb = static_cast<const uint16_t*>(qraw);
                    const size_t cnt = std::min(n_blocks, qi.nbytes / sizeof(uint16_t));
                    for (size_t i = 0; i < cnt; ++i) qscale_f32[i] = nemochonk_bf16_bits_to_f32(qb[i]);
                } else if (qi.dtype == "F16") {
                    const auto* qh = static_cast<const uint16_t*>(qraw);
                    const size_t cnt = std::min(n_blocks, qi.nbytes / sizeof(uint16_t));
                    for (size_t i = 0; i < cnt; ++i) qscale_f32[i] = fp16_bits_to_f32(qh[i]);
                } else if (qi.dtype == "U8") {
                    const auto* qu = static_cast<const uint8_t*>(qraw);
                    const size_t cnt = std::min(n_blocks, qi.nbytes);
                    for (size_t i = 0; i < cnt; ++i) qscale_f32[i] = nemochonk_ue8m0_to_f32(qu[i]);
                } else {
                    throw std::runtime_error("NemoChonkEngine: unsupported qscale dtype '" + qi.dtype + "' for " + qname);
                }
                qs_ptr = qscale_f32.data();
            }
            quantize_bf16_with_qscale_to_mxfp8_cpu(w_bf16, qs_ptr, h_fp8.data(), h_e8.data(), rows, cols);
        } else {
            quantize_bf16_online_to_mxfp8_cpu(w_bf16, h_fp8.data(), h_e8.data(), rows, cols);
        }

        uint8_t* d_fp8 = arena_.alloc_typed<uint8_t>(ne, name.c_str(), 256);
        uint8_t* d_e8  = arena_.alloc_typed<uint8_t>(n_blocks, qname.c_str(), 256);
        HF_CUDA_CHECK(cudaMemcpy(d_fp8, h_fp8.data(), ne, cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_e8,  h_e8.data(),  n_blocks, cudaMemcpyHostToDevice));
        return MatrixWeight{d_fp8, d_e8, rows, cols, true};
    }

    uint16_t* d_bf16 = arena_.alloc_typed<uint16_t>(ne, name.c_str(), 256);
    HF_CUDA_CHECK(cudaMemcpy(d_bf16, w_bf16, ne * sizeof(uint16_t), cudaMemcpyHostToDevice));
    return MatrixWeight{d_bf16, nullptr, rows, cols, false};
}

MatrixWeight NemoChonkEngine::upload_matrix_auto(
    const std::string& prefix_no_suffix, int rows, int cols, bool try_fp8)
{
    const std::string tkey = prefix_no_suffix + ".trellis";
    if (st_.has_tensor(tkey)) {
        const auto& ti = st_.get_info(tkey);
        if (ti.shape.size() != 3 ||
            ti.shape[0] != cols / 16 ||
            ti.shape[1] != rows / 16) {
            throw std::runtime_error(
                "NemoChonkEngine: unexpected EXL3 trellis shape for " + tkey);
        }
        const int bits = hf::exl3_code_from_tile_u16(static_cast<int>(ti.shape[2]));
        if (!hf::exl3_is_valid_k_code(bits)) {
            throw std::runtime_error(
                "NemoChonkEngine: unsupported EXL3 tile_u16=" + std::to_string(ti.shape[2]) +
                " for " + tkey);
        }
        if (hf::exl3_is_half_bit_code(bits) &&
            (st_.has_tensor(prefix_no_suffix + ".mcg") ||
             st_.has_tensor(prefix_no_suffix + ".codebook"))) {
            throw std::runtime_error(
                "NemoChonkEngine: half-bit EXL3 requires mul1 codebook only for " + tkey);
        }
        if ((cols & 127) != 0 || (rows & 127) != 0) {
            throw std::runtime_error(
                "NemoChonkEngine: EXL3 matrix dims must be multiples of 128 for " + tkey);
        }
        const size_t trellis_elems = size_t(cols / 16) * size_t(rows / 16) * size_t(hf::exl3_tile_u16(bits));
        const size_t trellis_bytes = trellis_elems * sizeof(uint16_t);
        if (ti.nbytes < trellis_bytes) {
            throw std::runtime_error("NemoChonkEngine: EXL3 trellis size mismatch for " + tkey);
        }
        uint16_t* d_trellis = arena_.alloc_typed<uint16_t>(trellis_elems, tkey.c_str(), 256);
        HF_CUDA_CHECK(cudaMemcpy(d_trellis, st_.raw_ptr(tkey), trellis_bytes, cudaMemcpyHostToDevice));

        auto upload_f16_vec = [&](const std::string& key, size_t expected_elems) -> const half* {
            const auto& fi = st_.get_info(key);
            const void* fraw = st_.raw_ptr(key);
            size_t ne = 1;
            for (int64_t d : fi.shape) ne *= size_t(d);
            if (ne != expected_elems) {
                throw std::runtime_error("NemoChonkEngine: EXL3 scale size mismatch for " + key);
            }
            half* d_h = arena_.alloc_typed<half>(expected_elems, key.c_str(), 256);
            if (fi.dtype == "F16") {
                HF_CUDA_CHECK(cudaMemcpy(d_h, fraw, expected_elems * sizeof(half), cudaMemcpyHostToDevice));
            } else {
                std::vector<half> tmp(expected_elems);
                if (fi.dtype == "BF16") {
                    const auto* s = static_cast<const uint16_t*>(fraw);
                    for (size_t i = 0; i < expected_elems; ++i) {
                        tmp[i] = __float2half_rn(nemochonk_bf16_bits_to_f32(s[i]));
                    }
                } else if (fi.dtype == "F32") {
                    const auto* s = static_cast<const float*>(fraw);
                    for (size_t i = 0; i < expected_elems; ++i) {
                        tmp[i] = __float2half_rn(s[i]);
                    }
                } else {
                    throw std::runtime_error("NemoChonkEngine: unsupported dtype '" + fi.dtype + "' for " + key);
                }
                HF_CUDA_CHECK(cudaMemcpy(d_h, tmp.data(), expected_elems * sizeof(half), cudaMemcpyHostToDevice));
            }
            return d_h;
        };

        const half* d_suh = upload_f16_vec(prefix_no_suffix + ".suh", size_t(cols));
        const half* d_svh = upload_f16_vec(prefix_no_suffix + ".svh", size_t(rows));

        MatrixWeight mw{};
        mw.ptr = d_trellis;
        mw.rows = rows;
        mw.cols = cols;
        mw.is_exl3 = true;
        mw.exl3 = hf::Exl3Linear{d_trellis, d_suh, d_svh, cols, rows, bits};
        has_exl3_backbone_ = true;
        return mw;
    }
    return upload_matrix(prefix_no_suffix + ".weight", rows, cols, try_fp8);
}

MatrixWeight NemoChonkEngine::upload_packed_bf16_3(
    const std::string& n0, int r0,
    const std::string& n1, int r1,
    const std::string& n2, int r2,
    int cols,
    bool quantize_fp8)
{
    const int tot_rows = r0 + r1 + r2;
    const size_t tot_elems = size_t(tot_rows) * size_t(cols);

    const bool want_q4 =
        use_q4_trunk_ && is_q4_trunk_eligible(n0, tot_rows, cols, quantize_fp8, use_q4_lm_head_);
    auto is_prequant_fp8 = [&](const std::string& name) {
        const auto& ti = st_.get_info(name);
        return ti.dtype == "F8_E4M3" || ti.dtype == "U8";
    };
    if (want_q4 && !is_prequant_fp8(n0) && !is_prequant_fp8(n1) && !is_prequant_fp8(n2)) {
        const int ng = cols >> 5;
        const size_t tot_q4_bytes = q4_trunk_q4_bytes(tot_rows, cols);
        const size_t tot_sc_elems = size_t(tot_rows) * size_t(ng);
        uint8_t* d_q4  = arena_.alloc_typed<uint8_t>(tot_q4_bytes, n0.c_str(), 256);
        uint16_t* d_sc = arena_.alloc_typed<uint16_t>(tot_sc_elems, (n0 + ".q4_scale").c_str(), 256);

        auto copy_part_q4 = [&](const std::string& name, int rows, size_t row_off) {
            const auto& ti = st_.get_info(name);
            const void* raw = st_.raw_ptr(name);
            const size_t ne = size_t(rows) * size_t(cols);
            const size_t q4_b = q4_trunk_q4_bytes(rows, cols);
            const size_t sc_e = size_t(rows) * size_t(ng);
            const bool has_lora_target = (active_lora_stack_ && active_lora_stack_->has_target(name));

            std::vector<uint8_t> h_q4(q4_b);
            std::vector<uint16_t> h_sc(sc_e);
            if (ti.dtype == "BF16") {
                if (ti.nbytes < ne * sizeof(uint16_t)) {
                    throw std::runtime_error("NemoChonkEngine: packed BF16 size mismatch for " + name);
                }
                if (has_lora_target) {
                    std::vector<uint16_t> folded(ne);
                    std::memcpy(folded.data(), raw, ne * sizeof(uint16_t));
                    active_lora_stack_->fold_into_bf16(name, folded.data(), rows, cols, opt_.cpu_threads);
                    quantize_bf16_to_q4_trunk_cpu(folded.data(), h_q4.data(), h_sc.data(), rows, cols);
                } else {
                    quantize_bf16_to_q4_trunk_cpu(
                        static_cast<const uint16_t*>(raw), h_q4.data(), h_sc.data(), rows, cols);
                }
            } else if (ti.dtype == "F32") {
                if (ti.nbytes < ne * sizeof(float)) {
                    throw std::runtime_error("NemoChonkEngine: packed F32 size mismatch for " + name);
                }
                if (has_lora_target) {
                    std::vector<float> tmp_f32(ne);
                    std::memcpy(tmp_f32.data(), raw, ne * sizeof(float));
                    active_lora_stack_->fold_into_f32(name, tmp_f32.data(), rows, cols, opt_.cpu_threads);
                    quantize_f32_to_q4_trunk_cpu(tmp_f32.data(), h_q4.data(), h_sc.data(), rows, cols);
                } else {
                    quantize_f32_to_q4_trunk_cpu(
                        static_cast<const float*>(raw), h_q4.data(), h_sc.data(), rows, cols);
                }
            } else if (ti.dtype == "F16") {
                if (ti.nbytes < ne * sizeof(uint16_t)) {
                    throw std::runtime_error("NemoChonkEngine: packed F16 size mismatch for " + name);
                }
                std::vector<float> tmp_f32(ne);
                if (has_lora_target) {
                    std::vector<uint16_t> tmp_f16(ne);
                    std::memcpy(tmp_f16.data(), raw, ne * sizeof(uint16_t));
                    active_lora_stack_->fold_into_f16(name, tmp_f16.data(), rows, cols, opt_.cpu_threads);
                    for (size_t i = 0; i < ne; ++i) tmp_f32[i] = fp16_bits_to_f32(tmp_f16[i]);
                } else {
                    const auto* s = static_cast<const uint16_t*>(raw);
                    for (size_t i = 0; i < ne; ++i) tmp_f32[i] = fp16_bits_to_f32(s[i]);
                }
                quantize_f32_to_q4_trunk_cpu(tmp_f32.data(), h_q4.data(), h_sc.data(), rows, cols);
            } else {
                throw std::runtime_error("NemoChonkEngine: unsupported dtype for packed GDP " + name);
            }

            uint8_t* dst_q4  = d_q4 + row_off * size_t(cols >> 1);
            uint16_t* dst_sc = d_sc + row_off * size_t(ng);
            HF_CUDA_CHECK(cudaMemcpy(dst_q4, h_q4.data(), q4_b, cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dst_sc, h_sc.data(), sc_e * sizeof(uint16_t), cudaMemcpyHostToDevice));
        };

        copy_part_q4(n0, r0, 0);
        copy_part_q4(n1, r1, size_t(r0));
        copy_part_q4(n2, r2, size_t(r0 + r1));

        ++q4_trunk_matrices_;
        q4_trunk_vram_bytes_ += q4_trunk_total_bytes(tot_rows, cols);
        q4_trunk_mxfp8_equiv_bytes_ += tot_elems + tot_sc_elems;
        return MatrixWeight{d_q4, reinterpret_cast<const uint8_t*>(d_sc), tot_rows, cols, false, true};
    }

    if (quantize_fp8 && (cols & 31) == 0) {
        const int ng = cols >> 5;
        const size_t tot_blocks = size_t(tot_rows) * size_t(ng);
        uint8_t* d_fp8 = arena_.alloc_typed<uint8_t>(tot_elems, n0.c_str(), 256);
        uint8_t* d_e8  = arena_.alloc_typed<uint8_t>(tot_blocks, (n0 + ".qscale").c_str(), 256);

        auto copy_part_fp8 = [&](const std::string& name, int rows, size_t row_off) {
            const auto& ti = st_.get_info(name);
            const void* raw = st_.raw_ptr(name);
            const size_t ne = size_t(rows) * size_t(cols);
            const size_t nb = size_t(rows) * size_t(ng);
            const std::string qname = derive_qscale_name(name);
            const bool has_qscale = st_.has_tensor(qname);
            uint8_t* dst_fp8 = d_fp8 + row_off * size_t(cols);
            uint8_t* dst_e8  = d_e8  + row_off * size_t(ng);

            if (ti.dtype == "F8_E4M3" || ti.dtype == "U8") {
                if (ti.nbytes < ne) {
                    throw std::runtime_error("NemoChonkEngine: packed FP8 size mismatch for " + name);
                }
                HF_CUDA_CHECK(cudaMemcpy(dst_fp8, raw, ne, cudaMemcpyHostToDevice));
                if (has_qscale) {
                    const auto& qi = st_.get_info(qname);
                    const void* qraw = st_.raw_ptr(qname);
                    if (qi.dtype == "U8" && qi.nbytes >= nb) {
                        HF_CUDA_CHECK(cudaMemcpy(dst_e8, qraw, nb, cudaMemcpyHostToDevice));
                    } else {
                        std::vector<uint8_t> h_e8(nb, 127);
                        const size_t qcount = std::min<size_t>(nb, qi.nbytes / 4);
                        if (qi.dtype == "F32") {
                            const auto* qf = static_cast<const float*>(qraw);
                            for (size_t i = 0; i < qcount; ++i) {
                                uint32_t bits = bitcast_f32_u32(qf[i]);
                                uint32_t e = (bits >> 23) & 0xFFu;
                                if (e < 1u) e = 1u;
                                if (e > 254u) e = 254u;
                                h_e8[i] = static_cast<uint8_t>(e);
                            }
                        }
                        HF_CUDA_CHECK(cudaMemcpy(dst_e8, h_e8.data(), nb, cudaMemcpyHostToDevice));
                    }
                } else {
                    HF_CUDA_CHECK(cudaMemset(dst_e8, 127, nb));
                }
                return;
            }

            std::vector<uint16_t> converted_bf16;
            const uint16_t* w_bf16 = nullptr;
            if (ti.dtype == "BF16") {
                if (ti.nbytes < ne * sizeof(uint16_t)) {
                    throw std::runtime_error("NemoChonkEngine: packed BF16 size mismatch for " + name);
                }
                w_bf16 = static_cast<const uint16_t*>(raw);
            } else if (ti.dtype == "F32") {
                converted_bf16.resize(ne);
                const auto* s = static_cast<const float*>(raw);
                for (size_t i = 0; i < ne; ++i) converted_bf16[i] = nemochonk_f32_to_bf16_bits(s[i]);
                w_bf16 = converted_bf16.data();
            } else if (ti.dtype == "F16") {
                converted_bf16.resize(ne);
                const auto* s = static_cast<const uint16_t*>(raw);
                for (size_t i = 0; i < ne; ++i) converted_bf16[i] = nemochonk_f32_to_bf16_bits(fp16_bits_to_f32(s[i]));
                w_bf16 = converted_bf16.data();
            } else {
                throw std::runtime_error("NemoChonkEngine: unsupported dtype for packed GDP " + name);
            }

            std::vector<uint8_t> h_fp8(ne);
            std::vector<uint8_t> h_e8(nb);
            if (has_qscale) {
                const auto& qi = st_.get_info(qname);
                const void* qraw = st_.raw_ptr(qname);
                std::vector<float> qscale_f32;
                const float* qs_ptr = nullptr;
                if (qi.dtype == "F32" && qi.nbytes >= nb * sizeof(float)) {
                    qs_ptr = static_cast<const float*>(qraw);
                } else {
                    qscale_f32.resize(nb, 1.0f);
                    if (qi.dtype == "BF16") {
                        const auto* qb = static_cast<const uint16_t*>(qraw);
                        const size_t cnt = std::min(nb, qi.nbytes / sizeof(uint16_t));
                        for (size_t i = 0; i < cnt; ++i) qscale_f32[i] = nemochonk_bf16_bits_to_f32(qb[i]);
                    } else if (qi.dtype == "F16") {
                        const auto* qh = static_cast<const uint16_t*>(qraw);
                        const size_t cnt = std::min(nb, qi.nbytes / sizeof(uint16_t));
                        for (size_t i = 0; i < cnt; ++i) qscale_f32[i] = fp16_bits_to_f32(qh[i]);
                    } else if (qi.dtype == "U8") {
                        const auto* qu = static_cast<const uint8_t*>(qraw);
                        const size_t cnt = std::min(nb, qi.nbytes);
                        for (size_t i = 0; i < cnt; ++i) qscale_f32[i] = nemochonk_ue8m0_to_f32(qu[i]);
                    } else {
                        throw std::runtime_error("NemoChonkEngine: unsupported qscale dtype '" + qi.dtype + "' for " + qname);
                    }
                    qs_ptr = qscale_f32.data();
                }
                quantize_bf16_with_qscale_to_mxfp8_cpu(w_bf16, qs_ptr, h_fp8.data(), h_e8.data(), rows, cols);
            } else {
                quantize_bf16_online_to_mxfp8_cpu(w_bf16, h_fp8.data(), h_e8.data(), rows, cols);
            }
            HF_CUDA_CHECK(cudaMemcpy(dst_fp8, h_fp8.data(), ne, cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(dst_e8,  h_e8.data(),  nb, cudaMemcpyHostToDevice));
        };

        copy_part_fp8(n0, r0, 0);
        copy_part_fp8(n1, r1, size_t(r0));
        copy_part_fp8(n2, r2, size_t(r0 + r1));
        return MatrixWeight{d_fp8, d_e8, tot_rows, cols, true};
    }

    uint16_t* d_dst = arena_.alloc_typed<uint16_t>(tot_elems, n0.c_str(), 256);

    auto copy_part = [&](const std::string& name, int rows, size_t row_off) {
        const auto& ti = st_.get_info(name);
        const void* raw = st_.raw_ptr(name);
        const size_t ne = size_t(rows) * size_t(cols);
        uint16_t* dst = d_dst + row_off * size_t(cols);
        if (ti.dtype == "BF16") {
            HF_CUDA_CHECK(cudaMemcpy(dst, raw, ne * sizeof(uint16_t), cudaMemcpyHostToDevice));
        } else {
            std::vector<uint16_t> tmp(ne);
            if (ti.dtype == "F32") {
                const auto* s = static_cast<const float*>(raw);
                for (size_t i = 0; i < ne; ++i) tmp[i] = nemochonk_f32_to_bf16_bits(s[i]);
            } else if (ti.dtype == "F16") {
                const auto* s = static_cast<const uint16_t*>(raw);
                for (size_t i = 0; i < ne; ++i) tmp[i] = nemochonk_f32_to_bf16_bits(fp16_bits_to_f32(s[i]));
            } else {
                throw std::runtime_error("NemoChonkEngine: unsupported dtype for packed GDP " + name);
            }
            HF_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), ne * sizeof(uint16_t), cudaMemcpyHostToDevice));
        }
    };

    copy_part(n0, r0, 0);
    copy_part(n1, r1, size_t(r0));
    copy_part(n2, r2, size_t(r0 + r1));
    return MatrixWeight{d_dst, nullptr, tot_rows, cols, false};
}

float* NemoChonkEngine::upload_f32(const std::string& name, size_t expected_elems) {
    const auto& ti = st_.get_info(name);
    const void* raw = st_.raw_ptr(name);
    size_t ne = 1;
    for (int64_t d : ti.shape) ne *= size_t(d);
    if (expected_elems > 0 && ne != expected_elems) {
        throw std::runtime_error("NemoChonkEngine: element count mismatch for " + name);
    }
    float* d_dst = arena_.alloc_typed<float>(ne, name.c_str(), 256);
    if (ti.dtype == "F32") {
        HF_CUDA_CHECK(cudaMemcpy(d_dst, raw, ne * sizeof(float), cudaMemcpyHostToDevice));
    } else {
        std::vector<float> tmp(ne);
        if (ti.dtype == "BF16") {
            const auto* s = static_cast<const uint16_t*>(raw);
            for (size_t i = 0; i < ne; ++i) tmp[i] = nemochonk_bf16_bits_to_f32(s[i]);
        } else if (ti.dtype == "F16") {
            const auto* s = static_cast<const uint16_t*>(raw);
            for (size_t i = 0; i < ne; ++i) tmp[i] = fp16_bits_to_f32(s[i]);
        } else {
            throw std::runtime_error("NemoChonkEngine: unsupported dtype '" + ti.dtype + "' for F32 upload " + name);
        }
        HF_CUDA_CHECK(cudaMemcpy(d_dst, tmp.data(), ne * sizeof(float), cudaMemcpyHostToDevice));
    }
    return d_dst;
}

float* NemoChonkEngine::upload_packed_f32_3(
    const std::string& n0, size_t e0,
    const std::string& n1, size_t e1,
    const std::string& n2, size_t e2)
{
    const size_t tot = e0 + e1 + e2;
    std::vector<float> host(tot);
    auto fill = [&](const std::string& name, size_t e, size_t off) {
        const auto& ti = st_.get_info(name);
        const void* raw = st_.raw_ptr(name);
        if (ti.dtype == "F32") {
            std::memcpy(host.data() + off, raw, e * sizeof(float));
        } else if (ti.dtype == "BF16") {
            const auto* s = static_cast<const uint16_t*>(raw);
            for (size_t i = 0; i < e; ++i) host[off + i] = nemochonk_bf16_bits_to_f32(s[i]);
        } else if (ti.dtype == "F16") {
            const auto* s = static_cast<const uint16_t*>(raw);
            for (size_t i = 0; i < e; ++i) host[off + i] = fp16_bits_to_f32(s[i]);
        } else {
            throw std::runtime_error("NemoChonkEngine: unsupported dtype for packed conv1d " + name);
        }
    };
    fill(n0, e0, 0);
    fill(n1, e1, e0);
    fill(n2, e2, e0 + e1);
    float* d_dst = arena_.alloc_typed<float>(tot, n0.c_str(), 256);
    HF_CUDA_CHECK(cudaMemcpy(d_dst, host.data(), tot * sizeof(float), cudaMemcpyHostToDevice));
    return d_dst;
}

void NemoChonkEngine::init(const std::string& model_dir, const NemoChonkInitOptions& opt) {
    init_impl(model_dir, opt, /*allow_mslot=*/true);
}

void NemoChonkEngine::init_impl(const std::string& model_dir, const NemoChonkInitOptions& opt, bool allow_mslot) {
    release();
    opt_ = opt;
    const bool eff_enable_mtp = resolve_bool_env("NEFON_NEMOCHONK_ENABLE_MTP", opt.enable_mtp);
    opt_.enable_mtp = eff_enable_mtp;
    mask_reserved_992_995_ = resolve_bool_env("NEFON_MASK_RESERVED_992_995", opt.mask_reserved_992_995);
    opt_.mask_reserved_992_995 = mask_reserved_992_995_;
    if (opt_.lora_slot0_spec.empty()) {
        if (const char* s0 = hf::env::get("NEFON_LORA_SLOT0"); s0 && s0[0] != '\0') {
            opt_.lora_slot0_spec = s0;
        }
    }
    if (opt_.lora_slot1_spec.empty()) {
        if (const char* s1 = hf::env::get("NEFON_LORA_SLOT1"); s1 && s1[0] != '\0') {
            opt_.lora_slot1_spec = s1;
        }
    }
    if (opt_.opdiag_slot0_spec.empty()) {
        if (const char* od0 = hf::env::get("NEFON_OPDIAG_SLOT0"); od0 && od0[0] != '\0') {
            opt_.opdiag_slot0_spec = od0;
        }
    }
    if (opt_.opdiag_slot1_spec.empty()) {
        if (const char* od1 = hf::env::get("NEFON_OPDIAG_SLOT1"); od1 && od1[0] != '\0') {
            opt_.opdiag_slot1_spec = od1;
        }
    }
    if (opt_.opdiag_slot2_spec.empty()) {
        if (const char* od2 = hf::env::get("NEFON_OPDIAG_SLOT2"); od2 && od2[0] != '\0') {
            opt_.opdiag_slot2_spec = od2;
        }
    }
    {
        size_t hp_mib = opt.lora_hotpool_mib;
        if (const char* hp = hf::env::get("NEFON_LORA_HOTPOOL_MIB"); hp && hp[0] != '\0') {
            char* end = nullptr;
            const long v = std::strtol(hp, &end, 10);
            if (end != hp && v >= 0) {
                hp_mib = static_cast<size_t>(v);
            }
        }
        lora_hotpool_cap_mib_ = std::min(hp_mib, kMaxLoraHotPoolMiB);
        opt_.lora_hotpool_mib = lora_hotpool_cap_mib_;
    }
    // Wire D: opt-in .mslot v3 3-LoRA fast boot (NEFON_MSLOT_V3_LORA=1, default 0)
    // Evaluated BEFORE GATE 1 so --lora-slot0/--lora-slot1 can hit .mslot v3 (W19-R3 F0).
    // Keep lm_head_654 unconditional until m654 fields are serialized in the codec.
    mslot_v3_lora_ = resolve_bool_env("NEFON_MSLOT_V3_LORA", false);
    if (lm_head_654::parse_lm_head_tiered_654_env() ||
        (!mslot_v3_lora_ && (!opt_.lora_slot0_spec.empty() || !opt_.lora_slot1_spec.empty()))) {
        allow_mslot = false;
    }
    HF_CUDA_CHECK(cudaSetDevice(opt.device_id));
    {
        char bus_buf[64] = {};
#if defined(NEFON_USE_HIP)
        if (hipDeviceGetPCIBusId(bus_buf, sizeof(bus_buf), opt.device_id) == hipSuccess) {
            pci_bus_id_.assign(bus_buf);
        } else {
            pci_bus_id_.clear();
            (void)hipGetLastError();
        }
#else
        if (cudaDeviceGetPCIBusId(bus_buf, sizeof(bus_buf), opt.device_id) == cudaSuccess) {
            pci_bus_id_.assign(bus_buf);
        } else {
            pci_bus_id_.clear();
            (void)cudaGetLastError();
        }
#endif
    }
    HF_CUDA_CHECK(cudaStreamCreate(&stream_));
    HF_CUDA_CHECK(cudaStreamCreateWithFlags(&kv_stage_stream_, cudaStreamNonBlocking));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_kv_stage_start_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_kv_stage_done_, cudaEventDisableTiming));
    moe_shexp_parallel_dag_ = resolve_bool_env("NEFON_MOE_SHEXP_PARALLEL_DAG", false);
    if (moe_shexp_parallel_dag_) {
        HF_CUDA_CHECK(cudaStreamCreateWithFlags(&shexp_stream_, cudaStreamNonBlocking));
        std::fprintf(stderr, "[nemochonk] NEFON_MOE_SHEXP_PARALLEL_DAG=1 (2-stream Shared-Expert || MoE DAG enabled)\n");
        std::fflush(stderr);
    }
    if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("NemoChonkEngine: cublasCreate failed");
    }
    cublasSetStream(cublas_, stream_);
    hf::g_exl3_prefill_cublas = cublas_;

    cfg_ = NemoChonkConfig::parse_params_json(model_dir);
    st_.open_directory(model_dir, /*prefetch_shards=*/false);

    // Detect EXL3 checkpoint up front (used for --lora EXL3 startup guard & smart HIP arena reserve)
    bool checkpoint_has_exl3 = false;
    {
        static constexpr const char kTrellisSfx[] = ".trellis";
        for (const auto& kv : st_.tensors()) {
            const std::string& tname = kv.first;
            if (tname.size() >= sizeof(kTrellisSfx) - 1 &&
                tname.compare(tname.size() - (sizeof(kTrellisSfx) - 1),
                              sizeof(kTrellisSfx) - 1, kTrellisSfx) == 0) {
                checkpoint_has_exl3 = true;
                break;
            }
        }
    }

    // Explicit P0 --lora + EXL3 startup guard (no silent no-op or late cryptic failure!)
    if (!opt.lora_dir.empty() && opt.runtime_lora_spec.empty() && checkpoint_has_exl3) {
        throw std::runtime_error(
            "NemoChonkEngine: --lora ('" + opt.lora_dir +
            "') cannot be folded at load time into an EXL3-quantized checkpoint (.trellis tensors detected). "
            "Use --lora-runtime name=dir instead, or merge the LoRA adapter offline into the BF16 checkpoint before EXL3 quantization.");
    }

    opt_.enable_spec_verify = resolve_bool_env("NEFON_NEMOCHONK_SPEC_VERIFY", opt_.enable_spec_verify);
    runtime_max_spec_k_ = resolve_runtime_max_spec_k(
        hf::env::get("NEFON_MAX_SPEC_K"), hf::env::get("NEFON_INFGRAM_DRAFTER"));
    mtp_draft_k_ = resolve_mtp_draft_k(
        opt.mtp_draft_k, cfg_.mtp_depth, hf::env::get("NEFON_NEMOCHONK_DRAFT_K"));
    verify_k_max_ = resolve_verify_k_max(
        opt.verify_k_max, mtp_draft_k_, hf::env::get("NEFON_VERIFY_K_MAX"));
    verify_buf_rows_ = std::max(
        MIN_VERIFY_BUF_ROWS,
        std::min(MAX_SPEC_K + 1, (opt_.enable_spec_verify ? verify_k_max_ : 0) + 1));
    {
        int req_batch = opt_.max_batch_slots;
        if (const char* mb = hf::env::get("NEFON_NEMOCHONK_MAX_BATCH"); mb && mb[0] != '\0') {
            char* end = nullptr;
            const long v = std::strtol(mb, &end, 10);
            if (end != mb && v > 0) req_batch = static_cast<int>(v);
        }
        max_batch_slots_ = std::clamp(req_batch, 1, MAX_BATCH_SLOTS);
        opt_.max_batch_slots = max_batch_slots_;
        slot_suffix_cap_ = std::clamp(resolve_int_env("NEFON_BATCH_SUFFIX_CAP", 4096), 256, 32768);
    }
    psr_cap_ = std::max(0, resolve_int_env("NEFON_NEMOCHONK_PSR_CAP", 0));
    psr_protect_ = std::max(0, resolve_int_env("NEFON_NEMOCHONK_PSR_PROTECT", 2));
    psr_strict_zero_ = resolve_bool_env("NEFON_NEMOCHONK_PSR_STRICT_ZERO", false);
    psr_mtp_enabled_ = resolve_bool_env("NEFON_NEMOCHONK_PSR_MTP", false);
    if (const char* psr_s = hf::env::get("NEFON_NEMOCHONK_PSR_CAP")) {
        if (std::strcmp(psr_s, "strict0") == 0 || std::strcmp(psr_s, "zero") == 0) {
            psr_cap_ = 0;
            psr_strict_zero_ = true;
        }
    }
    if (psr_cap_ > 0 || psr_strict_zero_) {
        std::fprintf(stderr,
            "[nemochonk] PSR Cache-Prior Reranking enabled: cap=%d protect=%d%s\n",
            psr_cap_, psr_protect_, psr_strict_zero_ ? " (strict0)" : "");
        std::fflush(stderr);
    }

    folded_lora_fp_hash_ = {};
    std::chrono::steady_clock::time_point lora_t0{};
    if (!opt.lora_dir.empty()) {
        lora_t0 = std::chrono::steady_clock::now();
        const std::vector<SwiftLoRASpec> specs = parse_lora_specs(opt.lora_dir, opt.lora_scale);
        if (!specs.empty()) {
            active_lora_stack_ = std::make_unique<SwiftLoRAStack>();
            std::string lora_err;
            if (!active_lora_stack_->load_all(specs, cfg_, &lora_err)) {
                throw std::runtime_error(
                    lora_err.empty() ? "SwiftLoRA: failed to load adapter stack" : lora_err);
            }
            Hash128 folded_h{};
            for (const auto& ad : active_lora_stack_->adapters) {
                const Hash128 ah = hash_lora_adapter_content(ad);
                float user_sc = ad.user_scale;
                if (user_sc == 0.0f) user_sc = 0.0f;
                uint32_t user_sc_bits = 0;
                std::memcpy(&user_sc_bits, &user_sc, sizeof(user_sc_bits));
                const int64_t words[3] = {
                    static_cast<int64_t>(ah.hi),
                    static_cast<int64_t>(ah.lo),
                    static_cast<int64_t>(user_sc_bits)
                };
                folded_h = hf::blake3_128_chain(folded_h, words, 3);
            }
            folded_lora_fp_hash_ = folded_h;
        }
    }

    // Optional Q4Sym32 Dense Trunk (NEFON_NEMOCHONK_Q4_TRUNK=1, default off -> bit-exact MXFP8/BF16)
    use_q4_trunk_ = resolve_bool_env("NEFON_NEMOCHONK_Q4_TRUNK", opt.q4_trunk);
    const bool q_lm_head_cfg =
        resolve_bool_env("NEFON_NEMOCHONK_LM_HEAD_FP8", opt.quantize_lm_head_fp8) &&
        (opt.backbone_quant != NemoChonkBackboneQuant::BF16);
    use_q4_lm_head_ = use_q4_trunk_ && q_lm_head_cfg &&
        resolve_bool_env("NEFON_NEMOCHONK_Q4_LM_HEAD", true);

    // Optional LM-Head Screen & MTP NanoSpec (built before cudaMemGetInfo so arena sizing accounts for them)
    // Skip MXFP4 LM-head screen when output.weight itself is quantized to Q4Sym32 (already 4.5 bpw).
    const bool want_lm_screen = nemochonk_lm_screen_env_enabled() && !use_q4_lm_head_;
    const bool want_mtp_nanospec =
        nemochonk_mtp_nanospec_env_enabled() &&
        cfg_.has_mtp && eff_enable_mtp &&
        st_.has_tensor("mtp_linear.weight");
    if ((want_lm_screen || want_mtp_nanospec) && st_.has_tensor("output.weight")) {
        const auto& oi = st_.get_info("output.weight");
        const void* oraw = st_.raw_ptr("output.weight");
        const size_t one = size_t(cfg_.vocab_size) * size_t(cfg_.dim);
        std::vector<uint16_t> out_bf16_tmp;
        const uint16_t* out_bf16_host = nullptr;
        if (oi.dtype == "BF16" && oi.nbytes >= one * sizeof(uint16_t)) {
            out_bf16_host = static_cast<const uint16_t*>(oraw);
        } else if (oi.dtype == "F32" && oi.nbytes >= one * sizeof(float)) {
            out_bf16_tmp.resize(one);
            const auto* s = static_cast<const float*>(oraw);
            for (size_t i = 0; i < one; ++i) out_bf16_tmp[i] = nemochonk_f32_to_bf16_bits(s[i]);
            out_bf16_host = out_bf16_tmp.data();
        } else if (oi.dtype == "F16" && oi.nbytes >= one * sizeof(uint16_t)) {
            out_bf16_tmp.resize(one);
            const auto* s = static_cast<const uint16_t*>(oraw);
            for (size_t i = 0; i < one; ++i) out_bf16_tmp[i] = nemochonk_f32_to_bf16_bits(fp16_bits_to_f32(s[i]));
            out_bf16_host = out_bf16_tmp.data();
        }
        if (out_bf16_host != nullptr) {
            if (want_lm_screen) {
                (void)build_nemochonk_lm_head_screen(
                    out_bf16_host, cfg_.vocab_size, cfg_.dim, lm_head_screen_, stream_);
            }
            if (want_mtp_nanospec) {
                (void)build_nemochonk_mtp_nanospec(
                    out_bf16_host, cfg_.vocab_size, cfg_.dim, mtp_nanospec_, stream_);
            }
        }
    }

    const bool pb64_env_enabled = resolve_bool_env("NEFON_DSA_PAGE_BALSA64", false);
    const bool allow_extrap_ctx = resolve_bool_env("NEFON_ALLOW_EXTRAP_CTX", false);
    const int max_pos_cap = resolve_max_pos_cap(
        opt.max_seq_len,
        cfg_.max_position_embeddings,
        cfg_.nope == "nope",
        pb64_env_enabled,
        allow_extrap_ctx);
    max_seq_len_ = std::max(64, std::min(opt.max_seq_len > 0 ? opt.max_seq_len : 32768, max_pos_cap));
    // With activation buffer aliasing (-28 MiB at MS=512) + Phase-4A Host-KV & INT4 indexer,
    // 256K fits 100.0% full VRAM at S=256 micro-batch + M_wide=1024 MoE super-batch (default on EXL3 <=256K!).
    // NEFON_NEMOCHONK_PREFILL_CHUNK overrides cleanly (clamped to [128, 2048] with arena headroom check).
    ingraph_mtp_kv_        = resolve_bool_env("NEFON_NEMOCHONK_INGRAPH_MTP_KV", true);
    skip_mtp_row0_         = resolve_bool_env("NEFON_NEMOCHONK_SKIP_MTP_ROW0", true);
    mtp_row0_valid_pos_    = -1;
    mtp_row0_valid_tok_    = -1;
    vocab_ema_stride_      = std::max(0, resolve_int_env("NEFON_NEMOCHONK_VOCAB_EMA_STRIDE", 4));
    vocab_ema_round_       = 0;
    gdp_decode_fused_      = resolve_bool_env("NEFON_GDP_DECODE_FUSED", true);
    gdp_wy_prefill_        = resolve_bool_env("NEFON_GDP_WY_PREFILL", false);
    gdp_wy_wmma_c16_       = resolve_bool_env("NEFON_GDP_WY_WMMA_C16", false);
    if (gdp_wy_wmma_c16_) {
#ifdef NEFON_HAS_GDP_WY_WMMA
        std::fprintf(stderr,
            "[nemochonk] NEFON_GDP_WY_WMMA_C16=1 active (W8-10 Split-FP16-3 Block-WY C*=16 for M>=32, M%%16==0, dynamic T-scratch w/ auto-slicing)\n");
#else
        std::fprintf(stderr,
            "[nemochonk] NEFON_GDP_WY_WMMA_C16=1 requested, but built without NEFON_HAS_GDP_WY_WMMA; falling back\n");
#endif
        std::fflush(stderr);
    }
    gdp_cder_mode_         = std::clamp(resolve_int_env("NEFON_GDP_CDER_MODE", 0), 0, 1);
    if (gdp_cder_mode_ != 0) {
        std::fprintf(stderr, "[nemochonk] NEFON_GDP_CDER_MODE=%d (selective slow-head CDER active for L > 262144)\n",
                     gdp_cder_mode_);
        std::fflush(stderr);
    }
    dsa_idx_bf16_fused_    = resolve_bool_env("NEFON_DSA_IDX_BF16_FUSED", true);
    if (resolve_bool_env("NEFON_DSA_OPUS_K2_SCAN", false)) {
        dsa_idx_bf16_fused_ = false;
        std::fprintf(stderr,
            "[nemochonk] NEFON_DSA_OPUS_K2_SCAN=1 (Opus 5.6 K2 INT4-WMMA DSA prefill scan enabled; forcing FP32 StreamIndex scores)\n");
        std::fflush(stderr);
    }
    dsa_kv_cross_prefetch_ = resolve_bool_env("NEFON_DSA_KV_CROSS_PREFETCH", true);
    dsa_prefill_nosync_    = resolve_bool_env("NEFON_DSA_PREFILL_NOSYNC", false);
    if (dsa_prefill_nosync_) {
        std::fprintf(stderr,
            "[nemochonk] NEFON_DSA_PREFILL_NOSYNC=1 (opt-in: skip prefill maybe_sync_dsa_idx_amd when dsa_kv_is_host && !dsa_idx_is_host)\n");
        std::fflush(stderr);
    }
    prefill_chunk_graph_enabled_ = resolve_bool_env("NEFON_PREFILL_CHUNK_GRAPH", false);
    if (prefill_chunk_graph_enabled_) {
        std::fprintf(stderr,
            "[nemochonk] NEFON_PREFILL_CHUNK_GRAPH=1 (opt-in: cached HIP graph replay for contiguous GDP-H3 + MoE/Dense prefill segments between DSA layers)\n");
        std::fflush(stderr);
    }
    if (engine_opus_k3_prefill_enabled()) {
#if defined(NEFON_HAS_OPUS_K1_K2_K3) && NEFON_HAS_OPUS_K1_K2_K3
        std::fprintf(stderr,
            "[nemochonk] NEFON_OPUS_K3_FUSED_WHT=1 (Opus 5.6 K3 fused Wide-Res+RMSNorm+suh+WHT-128 enabled for prefill M>=64: shexp_w1/dense_w1/routed_down)\n");
#else
        std::fprintf(stderr,
            "[nemochonk] NEFON_OPUS_K3_FUSED_WHT=1 requested, but built without NEFON_HAS_OPUS_K1_K2_K3; falling back\n");
#endif
        std::fflush(stderr);
    }

    const bool dsa_stream_index_env = resolve_bool_env("NEFON_DSA_STREAM_INDEX", true);
    const bool b3_exact_union_env   = resolve_bool_env("NEFON_DSA_EXACT_UNION_VERIFY", true);
    const bool b3_mtp_seeded_env    = resolve_bool_env("NEFON_MTP_TRUNK_SEEDED_UNION", false);
    const int preview_max_idx_k = std::max(cfg_.dsa_topk, cfg_.mtp_dsa_topk);
    const bool preview_auto_long_ctx =
        (checkpoint_has_exl3 && (max_seq_len_ >= 131072)) || (max_seq_len_ > 262144);
    const bool preview_dsa_kv_host = resolve_auto_bool_env("NEFON_NEMOCHONK_KV_HOST", opt.dsa_kv_host, preview_auto_long_ctx);
    const bool allow_full_above_256k = allow_full_prefill_defaults_above_256k(
        dsa_stream_index_env, preview_dsa_kv_host, preview_max_idx_k);

    const char* env_sb_str = hf::env::get("NEFON_NEMOCHONK_MOE_SUPER_BATCH");
    const int env_sb = (env_sb_str && env_sb_str[0]) ? std::clamp(std::atoi(env_sb_str), 0, 4096) : 1024;
    const int env_prefill_chunk = resolve_int_env("NEFON_NEMOCHONK_PREFILL_CHUNK", 0);
    const bool auto_use_sb =
        checkpoint_has_exl3 && cfg_.num_moe_layers > 0 &&
        max_seq_len_ >= 1024 && (max_seq_len_ <= 262144 || allow_full_above_256k) &&
        env_sb >= 1024 && env_prefill_chunk == 0 && opt.prefill_chunk == 0;
    const int auto_prefill_chunk =
        (checkpoint_has_exl3 && max_seq_len_ > 262144 && !allow_full_above_256k) ? 256 : 512;
    const int raw_prefill_chunk = (env_prefill_chunk > 0)
        ? std::clamp(env_prefill_chunk, 128, 2048)
        : (opt.prefill_chunk > 0 ? opt.prefill_chunk : auto_prefill_chunk);
    max_chunk_   = std::max(1, std::min(raw_prefill_chunk, max_seq_len_));
    if (auto_use_sb) {
        moe_super_batch_ = std::min(max_seq_len_, std::max(2 * max_chunk_, (env_sb / max_chunk_) * max_chunk_));
    } else if ((env_prefill_chunk > 0 || opt.prefill_chunk > 0) &&
               env_sb_str && env_sb_str[0] &&
               checkpoint_has_exl3 && cfg_.num_moe_layers > 0 &&
               env_sb >= 2 * max_chunk_ && (env_sb % max_chunk_ == 0) &&
               env_sb <= max_seq_len_) {
        moe_super_batch_ = env_sb;
    } else {
        moe_super_batch_ = 0;
    }
    if (env_prefill_chunk > 0 || (opt.prefill_chunk > 0 && opt.prefill_chunk != 512)) {
        const auto chunk_scratch_bytes = [&](int ms) -> size_t {
            const int max_e = cfg_.max_moe_num_experts();
            const int g_c = cfg_.gdp_n_qk_heads * cfg_.gdp_qk_head_dim +
                            cfg_.gdp_n_qk_heads * cfg_.gdp_num_householder * cfg_.gdp_qk_head_dim +
                            cfg_.gdp_n_v_heads * cfg_.gdp_num_householder * cfg_.gdp_v_head_dim;
            const int g_vo = cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim;
            const int i_h = std::max(cfg_.dsa_n_heads, cfg_.mtp_dsa_n_heads);
            const int i_d = std::max(cfg_.dsa_head_dim, cfg_.mtp_dsa_head_dim);
            const size_t act_f =
                size_t(cfg_.residual_dim()) + 4ULL * size_t(cfg_.dim) + size_t(cfg_.hidden_dim) +
                2ULL * size_t(cfg_.moe_latent_dim) + size_t(std::max(1, max_e)) +
                2ULL * size_t(cfg_.moe_top_k) + size_t(g_c) + 2ULL * size_t(g_vo) +
                2ULL * size_t(cfg_.gdp_n_v_heads) + 2ULL * size_t(cfg_.gdp_n_v_heads * cfg_.gdp_num_householder) +
                2ULL * size_t(cfg_.kv_dim()) + size_t(i_h * i_d + i_d + 2 * i_h + 1);
            const int mk = std::max({cfg_.dim, cfg_.hidden_dim, g_vo, cfg_.q_dim(), 2 * cfg_.dim});
            const size_t sc_b = size_t(ms) * size_t(mk) * sizeof(__nv_bfloat16);
            return size_t(ms) * act_f * sizeof(float) + sc_b;
        };
        const double cur_mib = double(chunk_scratch_bytes(max_chunk_)) / (1024.0 * 1024.0);
        const double ref_mib = double(chunk_scratch_bytes(512)) / (1024.0 * 1024.0);
        std::fprintf(stderr,
            "[nemochonk] prefill_chunk=%d (%s, scratch=%.1f MiB, delta vs 512: %+.1f MiB VRAM)\n",
            max_chunk_,
            (env_prefill_chunk > 0) ? "NEFON_NEMOCHONK_PREFILL_CHUNK" : "opt.prefill_chunk",
            cur_mib, cur_mib - ref_mib);
        std::fflush(stderr);
    }

    prefill_profile_enabled_ = resolve_bool_env("NEFON_NEMOCHONK_PREFILL_PROFILE", false);
    if (prefill_profile_enabled_) {
        prof_events_.resize(size_t(PROF_EVENT_CAP), nullptr);
        for (int i = 0; i < PROF_EVENT_CAP; ++i) {
            HF_CUDA_CHECK(cudaEventCreate(&prof_events_[size_t(i)]));
        }
        prof_reset_totals();
    }
    dsa_host_stage_opt_ = std::clamp(resolve_int_env("NEFON_DSA_HOST_STAGE_OPT", 0), 0, 2);
    prefix_fast_lookup_ = resolve_bool_env("NEFON_PREFIX_FAST_LOOKUP", true);
    prefix_disk_writethrough_ = resolve_bool_env("NEFON_PREFIX_DISK_WRITETHROUGH", true);
    session_parking_enabled_ = !resolve_bool_env("NEFON_DISABLE_SESSION_PARKING", false);
    shexp_hoist_ = resolve_bool_env("NEFON_SHEXP_HOIST", true);
    disable_sb_kv_prefetch_fix_ = resolve_bool_env("NEFON_DISABLE_SUPERBATCH_KV_PREFETCH_FIX", false);
    disable_session_checksum_ = resolve_bool_env("NEFON_DISABLE_SESSION_CHECKSUM", false);

    // Allocate Static GPU Arena.
    // For EXL3 checkpoints (static VRAM layout, no dynamic PureLRU bloat),
    // reserve a tight safe 224 MiB with 160 MiB driver headroom so 24 GiB cards maximize
    // usable arena VRAM. Overrideable via NEFON_VRAM_RESERVE_MIB / --vram-arena-mib.
    size_t free_b = 0, total_b = 0;
    HF_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
#if defined(__HIP_PLATFORM_AMD__)
    const size_t default_reserve_mib = checkpoint_has_exl3
        ? 224ULL
        : ((free_b > (4ULL << 30)) ? 1536ULL : 640ULL);
#else
    const size_t default_reserve_mib = checkpoint_has_exl3 ? 224ULL : 640ULL;
#endif
    const int env_reserve_mib = resolve_int_env("NEFON_VRAM_RESERVE_MIB", -1);
    const size_t auto_reserve = (env_reserve_mib >= 0)
        ? (size_t(env_reserve_mib) << 20)
        : (default_reserve_mib << 20);
    size_t arena_bytes = (opt.vram_arena_mib > 0)
        ? (size_t(opt.vram_arena_mib) << 20)
        : ((free_b > auto_reserve + (256ULL << 20)) ? (free_b - auto_reserve) : (free_b * 9 / 10));
    arena_bytes &= ~((1ULL << 20) - 1);
    const size_t driver_headroom_bytes = checkpoint_has_exl3 ? (160ULL << 20) : (320ULL << 20);
    arena_.init(opt.device_id, arena_bytes, driver_headroom_bytes);

    // ---- Pillar #2: .mslot Hashed GPU-Arena Fast Boot (probe & stream before weight upload) ----
    std::string raw_mslot_cache = opt.mslot_cache;
    if (raw_mslot_cache.empty()) {
        if (const char* ms_env = hf::env::get("NEFON_MSLOT_CACHE"); ms_env && ms_env[0] != '\0') {
            raw_mslot_cache = ms_env;
        }
    }
    const bool mslot_verify = resolve_bool_env("NEFON_MSLOT_VERIFY", false);
    const int mslot_staging_mib = mslot::clamp_staging_mib(
        resolve_int_env("NEFON_MSLOT_STAGING_MIB", mslot::kMslotDefaultStagingMiB),
        detect_available_host_ram_bytes());
    const size_t mslot_staging_bytes = size_t(mslot_staging_mib) << 20;

    // Precompute layout-affecting flags used in the .mslot fingerprint (matches Sections 3-5 exactly).
    const NemoChonkKvMode fp_kv_mode = resolve_kv_mode(opt.kv_cache_mode, max_seq_len_);
    const bool fp_auto_long_ctx = checkpoint_has_exl3 && (max_seq_len_ >= 131072);
    const bool fp_dsa_kv_host = resolve_auto_bool_env("NEFON_NEMOCHONK_KV_HOST", opt.dsa_kv_host, fp_auto_long_ctx);
    const bool fp_has_mtp =
        cfg_.has_mtp && eff_enable_mtp &&
        (st_.has_tensor("mtp_linear.weight") || st_.has_tensor("mtp_linear.trellis"));
    const bool fp_idx_d_128 = (cfg_.dsa_head_dim == 128) && (!fp_has_mtp || cfg_.mtp_dsa_head_dim == 128);
    const bool fp_idx_int4 = fp_idx_d_128 && resolve_auto_bool_env("NEFON_NEMOCHONK_IDX_INT4", false, fp_auto_long_ctx);
    const bool fp_dsa_idx_host =
        resolve_dsa_idx_host_policy(max_seq_len_, hf::env::get("NEFON_NEMOCHONK_IDX_HOST"));
    const bool fp_statetier_int8 = nemochonk_statetier_int8_enabled();
    const int fp_gdp_ring_slots = std::max(
        opt_.enable_spec_verify ? std::clamp(verify_k_max_ + 1, 2, MAX_SPEC_K + 1) : 1,
        (max_batch_slots_ > 1) ? max_batch_slots_ : 1);
    const bool fp_out_is_exl3 = st_.has_tensor("output.trellis");
    int fp_draft_sl_n = 0;
    if (fp_has_mtp && !mtp_nanospec_.valid()) {
        int raw_sl = fp_out_is_exl3
            ? ((cfg_.vocab_size <= 163840) ? 16384 : 49152)
            : 32768;
        if (const char* s = hf::env::get("NEFON_NEMOCHONK_DRAFT_SHORTLIST"); s && s[0] != '\0') {
            raw_sl = std::atoi(s);
        }
        if (raw_sl > 0 && raw_sl < cfg_.vocab_size) {
            const int align_n = fp_out_is_exl3 ? 128 : 32;
            const int rounded = (raw_sl / align_n) * align_n;
            if (rounded >= align_n && rounded < cfg_.vocab_size) fp_draft_sl_n = rounded;
        }
    }

    mslot::Hash256 mslot_fp{};
    std::string mslot_path;
    std::string mslot_fp_hex;
    mslot::MslotOpenResult mslot_open;
    bool mslot_hit = false;
    uint64_t weights_end_off = 0;
    bool mtp_has_moe_experts = false;

    auto mslot_encode_ptr = [&](const void* p, uint64_t limit, mslot::MslotPtrRef& out) -> bool {
        return mslot::encode_arena_ptr(p, arena_.base(), limit, out);
    };
    auto mslot_encode_mat = [&](const MatrixWeight& mw, uint64_t limit, mslot::MslotMatrixRef& out) -> bool {
        out = {};
        if (!mslot_encode_ptr(mw.ptr, limit, out.ptr) ||
            !mslot_encode_ptr(mw.ue8m0_scales, limit, out.ue8m0_scales)) {
            return false;
        }
        out.rows = mw.rows;
        out.cols = mw.cols;
        out.is_fp8 = mw.is_fp8 ? 1u : 0u;
        out.is_q4 = mw.is_q4 ? 1u : 0u;
        out.is_exl3 = mw.is_exl3 ? 1u : 0u;
        if (mw.is_exl3) {
            if (!mslot_encode_ptr(mw.exl3.trellis, limit, out.exl3.trellis) ||
                !mslot_encode_ptr(mw.exl3.suh, limit, out.exl3.suh) ||
                !mslot_encode_ptr(mw.exl3.svh, limit, out.exl3.svh)) {
                return false;
            }
            out.exl3.in_features = mw.exl3.in_features;
            out.exl3.out_features = mw.exl3.out_features;
            out.exl3.bits = mw.exl3.bits;
        }
        return true;
    };
    auto mslot_decode_mat = [&](const mslot::MslotMatrixRef& mr, uint64_t limit, MatrixWeight& out) -> bool {
        out = {};
        if (!mslot::decode_arena_ptr_const<void>(mr.ptr, arena_.base(), limit, 0, out.ptr) ||
            !mslot::decode_arena_ptr_const<uint8_t>(mr.ue8m0_scales, arena_.base(), limit, 0, out.ue8m0_scales)) {
            return false;
        }
        out.rows = mr.rows;
        out.cols = mr.cols;
        out.is_fp8 = (mr.is_fp8 != 0);
        out.is_q4 = (mr.is_q4 != 0);
        out.is_exl3 = (mr.is_exl3 != 0);
        if (out.is_exl3) {
            if (!mslot::decode_arena_ptr_const<uint16_t>(mr.exl3.trellis, arena_.base(), limit, 0, out.exl3.trellis) ||
                !mslot::decode_arena_ptr_const<half>(mr.exl3.suh, arena_.base(), limit, 0, out.exl3.suh) ||
                !mslot::decode_arena_ptr_const<half>(mr.exl3.svh, arena_.base(), limit, 0, out.exl3.svh)) {
                return false;
            }
            out.exl3.in_features = mr.exl3.in_features;
            out.exl3.out_features = mr.exl3.out_features;
            out.exl3.bits = mr.exl3.bits;
        }
        return true;
    };

    // Double-buffered pinned staging callbacks for overlapped Disk<->Pinned<->GPU DMA.
    struct MslotGpuIoState {
        void* arena_base = nullptr;
        cudaStream_t stream = nullptr;
        cudaEvent_t ev[2] = {nullptr, nullptr};
        bool ev_armed[2] = {false, false};
        std::vector<std::pair<void*, bool>> allocs; // (ptr, is_pinned)
        ~MslotGpuIoState() {
            for (int i = 0; i < 2; ++i) {
                if (ev[i]) {
                    if (ev_armed[i]) (void)cudaEventSynchronize(ev[i]);
                    (void)cudaEventDestroy(ev[i]);
                }
            }
        }
    };
    auto make_mslot_callbacks = [&](MslotGpuIoState& st_io, bool is_load) -> mslot::MslotIoCallbacks {
        for (int i = 0; i < 2; ++i) {
            (void)cudaEventCreateWithFlags(&st_io.ev[i], cudaEventDisableTiming);
            st_io.ev_armed[i] = false;
        }
        mslot::MslotIoCallbacks cb;
        cb.alloc_buf = [&st_io](size_t bytes) -> void* {
            void* p = nullptr;
            if (cudaHostAlloc(&p, bytes, cudaHostAllocDefault) == cudaSuccess && p != nullptr) {
                st_io.allocs.emplace_back(p, true);
                return p;
            }
            (void)cudaGetLastError();
            p = std::malloc(bytes);
            if (p != nullptr) st_io.allocs.emplace_back(p, false);
            return p;
        };
        cb.free_buf = [&st_io](void* p) {
            if (!p) return;
            for (auto it = st_io.allocs.begin(); it != st_io.allocs.end(); ++it) {
                if (it->first == p) {
                    if (it->second) (void)cudaFreeHost(p);
                    else std::free(p);
                    st_io.allocs.erase(it);
                    return;
                }
            }
            std::free(p);
        };
        if (is_load) {
            cb.transfer_h2d = [&st_io](uint64_t arena_off, const void* src, size_t bytes, int slot) -> bool {
                uint8_t* dst = static_cast<uint8_t*>(st_io.arena_base) + arena_off;
                if (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, st_io.stream) != cudaSuccess) {
                    (void)cudaGetLastError();
                    return false;
                }
                if (st_io.ev[slot] && cudaEventRecord(st_io.ev[slot], st_io.stream) == cudaSuccess) {
                    st_io.ev_armed[slot] = true;
                }
                return true;
            };
        } else {
            cb.transfer_d2h = [&st_io](void* dst, uint64_t arena_off, size_t bytes, int slot) -> bool {
                const uint8_t* src = static_cast<const uint8_t*>(st_io.arena_base) + arena_off;
                if (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, st_io.stream) != cudaSuccess) {
                    (void)cudaGetLastError();
                    return false;
                }
                if (st_io.ev[slot] && cudaEventRecord(st_io.ev[slot], st_io.stream) == cudaSuccess) {
                    st_io.ev_armed[slot] = true;
                }
                return true;
            };
        }
        cb.wait_slot = [&st_io](int slot) -> bool {
            if (slot < 0 || slot > 1 || !st_io.ev_armed[slot] || !st_io.ev[slot]) return true;
            const cudaError_t err = cudaEventSynchronize(st_io.ev[slot]);
            st_io.ev_armed[slot] = false;
            return err == cudaSuccess;
        };
        cb.finalize_stream = [&st_io]() -> bool {
            const cudaError_t err = cudaStreamSynchronize(st_io.stream);
            st_io.ev_armed[0] = false;
            st_io.ev_armed[1] = false;
            return err == cudaSuccess;
        };
        return cb;
    };

    // Wire C: opt-in MoE Router-Thermo overlay (NEFON_ROUTER_THERMO_PATH, default empty = OFF)
    std::string router_thermo_path;
    if (const char* rtp = hf::env::get("NEFON_ROUTER_THERMO_PATH"); rtp && rtp[0] != '\0') {
        router_thermo_path = rtp;
    }
    router_thermo::RouterThermoOverlay router_thermo_overlay;
    if (!router_thermo_path.empty()) {
        std::string rt_err;
        if (!router_thermo::load_router_thermo_file(router_thermo_path, router_thermo_overlay, &rt_err)) {
            throw std::runtime_error(
                "NemoChonkEngine: NEFON_ROUTER_THERMO_PATH validation failed for '" +
                router_thermo_path + "': " + (rt_err.empty() ? "unknown error" : rt_err));
        }
        router_thermo_active_ = true;
    }

    if (!raw_mslot_cache.empty() && !mslot_v3_lora_ &&
        (!opt_.lora_slot0_spec.empty() || !opt_.lora_slot1_spec.empty() || !opt_.runtime_lora_spec.empty())) {
        std::fprintf(stderr,
            "[mslot] Skipping .mslot cache while --lora-slot0/--lora-slot1/--lora-runtime is active "
            "(set NEFON_MSLOT_V3_LORA=1 to enable .mslot v3)\n");
        std::fflush(stderr);
        raw_mslot_cache.clear();
    }
    mslot::MslotV3LoraIdentity mslot_expected_v3{};
    if (!raw_mslot_cache.empty()) {
        mslot::MslotFingerprintInputs fpi;
        fpi.model_dir = model_dir;
        fpi.model_manifest = mslot::collect_model_manifest(model_dir);
        fpi.lora_dir = opt.lora_dir;
        fpi.lora_scale = opt.lora_scale;
        fpi.lora_manifest = mslot::collect_lora_manifest(opt.lora_dir);
        if (mslot_v3_lora_) {
            auto hash_lora_spec_v3 = [](const std::string& spec, const char* tag, size_t extra = 0) -> mslot::Hash256 {
                mslot::b3::Hasher h;
                h.update(tag, std::strlen(tag));
                h.update(spec.data(), spec.size());
                h.update(&extra, sizeof(extra));
                const auto man = mslot::collect_lora_manifest(spec);
                for (const auto& e : man) {
                    h.update(e.rel_path.data(), e.rel_path.size());
                    h.update(&e.size_bytes, sizeof(e.size_bytes));
                    h.update(&e.mtime_ns, sizeof(e.mtime_ns));
                    if (e.has_header_hash) {
                        h.update(e.header_hash.data(), e.header_hash.size());
                    }
                }
                return h.finalize();
            };
            if (!opt_.lora_slot0_spec.empty()) {
                fpi.has_slot0 = true;
                fpi.slot0_fp = hash_lora_spec_v3(opt_.lora_slot0_spec, "slot0:");
            }
            if (!opt_.lora_slot1_spec.empty()) {
                fpi.has_slot1 = true;
                fpi.slot1_fp = hash_lora_spec_v3(opt_.lora_slot1_spec, "slot1:");
            }
            if (!opt_.runtime_lora_spec.empty()) {
                fpi.has_slot2_cold = true;
                fpi.slot2_cold_fp = hash_lora_spec_v3(
                    opt_.runtime_lora_spec, "slot2:", lora_hotpool_cap_mib_);
            }
            if (!opt_.opdiag_slot0_spec.empty()) {
                fpi.has_opdiag1 = true;
                fpi.opdiag1_fp = hash_lora_spec_v3(opt_.opdiag_slot0_spec, "opdiag0:");
            }
            if (!opt_.opdiag_slot1_spec.empty() || !opt_.opdiag_slot2_spec.empty()) {
                fpi.has_opdiag2 = true;
                fpi.opdiag2_fp = hash_lora_spec_v3(
                    opt_.opdiag_slot1_spec + "|" + opt_.opdiag_slot2_spec, "opdiag12:");
            }
            if (opt_.decensor.is_enabled()) {
                fpi.has_decensor = true;
                mslot::b3::Hasher dh;
                dh.update("decensor:", 9);
                dh.update(opt_.decensor.map_path.data(), opt_.decensor.map_path.size());
                dh.update(&opt_.decensor.think_strength, sizeof(opt_.decensor.think_strength));
                dh.update(&opt_.decensor.answer_strength, sizeof(opt_.decensor.answer_strength));
                dh.update(&opt_.decensor.strength_scale, sizeof(opt_.decensor.strength_scale));
                fpi.decensor_fp = dh.finalize();
            }
            mslot_expected_v3 = mslot::build_v3_lora_identity(fpi);
            std::fprintf(stderr,
                "[mslot] v3_lora=ON (flags=0x%x, slot0=%d, slot1=%d, slot2=%d, opdiag1=%d, opdiag2=%d, decensor=%d)\n",
                mslot_expected_v3.flags,
                mslot_expected_v3.has_slot0() ? 1 : 0,
                mslot_expected_v3.has_slot1() ? 1 : 0,
                mslot_expected_v3.has_slot2_cold() ? 1 : 0,
                mslot_expected_v3.has_opdiag1() ? 1 : 0,
                mslot_expected_v3.has_opdiag2() ? 1 : 0,
                mslot_expected_v3.has_decensor() ? 1 : 0);
            std::fflush(stderr);
        }
        fpi.hot_file = opt.hot_file;
        if (fpi.hot_file.empty()) {
            if (const char* hf_env = hf::env::get("NEFON_NEMOCHONK_HOT_FILE"); hf_env && hf_env[0] != '\0') {
                fpi.hot_file = hf_env;
            }
        }
        if (!fpi.hot_file.empty()) {
            fpi.hot_file_exists = mslot::detail::hash_file_blake3(fpi.hot_file, fpi.hot_file_hash);
        }
        cudaDeviceProp dp{};
        if (cudaGetDeviceProperties(&dp, opt.device_id) == cudaSuccess) {
            fpi.gpu_name = dp.name;
            fpi.gpu_cc = dp.major * 10 + dp.minor;
#if defined(__HIP_PLATFORM_AMD__)
            fpi.gpu_arch = dp.gcnArchName;
#else
            fpi.gpu_arch = "sm_" + std::to_string(dp.major) + std::to_string(dp.minor);
#endif
        } else {
            (void)cudaGetLastError();
        }
        fpi.arena_capacity_bytes = (opt.vram_arena_mib > 0)
            ? (uint64_t(opt.vram_arena_mib) << 20)
            : 0ULL;
        fpi.vram_arena_mib = opt.vram_arena_mib;
        fpi.max_seq_len = max_seq_len_;
        fpi.kv_cache_mode = (fp_kv_mode == NemoChonkKvMode::K4V2) ? "k4v2" : "fp8";
        fpi.backbone_quant = static_cast<int32_t>(opt.backbone_quant);
        fpi.quantize_gdp_fp8 = resolve_bool_env("NEFON_NEMOCHONK_GDP_FP8", opt.quantize_gdp_fp8);
        fpi.quantize_lm_head_fp8 = resolve_bool_env("NEFON_NEMOCHONK_LM_HEAD_FP8", opt.quantize_lm_head_fp8);
        fpi.q4_trunk = use_q4_trunk_;
        fpi.use_q4_lm_head = use_q4_lm_head_;
        fpi.enable_mtp = opt_.enable_mtp;
        fpi.enable_spec_verify = opt_.enable_spec_verify;
        fpi.mtp_draft_k = mtp_draft_k_;
        fpi.verify_k_max = verify_k_max_;
        fpi.gdp_ring_slots = fp_gdp_ring_slots;
        fpi.prefill_chunk = max_chunk_;
        fpi.moe_super_batch = moe_super_batch_;
        fpi.dsa_kv_host = fp_dsa_kv_host;
        fpi.idx_int4 = fp_idx_int4;
        fpi.dsa_idx_host = fp_dsa_idx_host;
        fpi.statetier_int8 = fp_statetier_int8;
        fpi.dsa_idx_bf16_fused = dsa_idx_bf16_fused_;
        fpi.moe_ram_gib = opt.moe_ram_gib;
        fpi.runtime_lora_spec = opt.runtime_lora_spec;
        fpi.runtime_lora_scale = opt.runtime_lora_scale;
        fpi.checkpoint_has_exl3 = checkpoint_has_exl3;
        fpi.draft_sl_n = fp_draft_sl_n;
        fpi.lm_screen_enabled = want_lm_screen;
        fpi.mtp_nanospec_enabled = want_mtp_nanospec;
        fpi.exl3_expert_dev_bytes = static_cast<uint32_t>(sizeof(Exl3MoeExpertDev));
        fpi.runtime_lora_desc_bytes = static_cast<uint32_t>(sizeof(RuntimeLoRASlotDesc));
        fpi.dim = cfg_.dim;
        fpi.num_blocks = cfg_.num_blocks;
        fpi.vocab_size = cfg_.vocab_size;
        fpi.num_moe_layers = cfg_.num_moe_layers;
        fpi.num_gdp_layers = cfg_.num_gdp_layers;
        fpi.num_dsa_layers = cfg_.num_dsa_layers;
        fpi.moe_num_experts = cfg_.moe_num_experts;
        fpi.moe_expert_hidden_dim = cfg_.moe_expert_hidden_dim;
        fpi.moe_latent_dim = cfg_.moe_latent_dim;
        fpi.moe_top_k = cfg_.moe_top_k;

        // Capture normalized layout-affecting env vars (excluding pure runtime/logging/spec-gate switches).
        auto is_runtime_only_flag = [](const std::string& k) -> bool {
            static constexpr const char* kSkip[] = {
                "NEFON_NEMOCHONK_MOE_STATS", "NEFON_NEMOCHONK_PREFILL_PROFILE",
                "NEFON_NEMOCHONK_DEBUG_BLOCKS", "NEFON_NEMOCHONK_SPEC_MIN",
                "NEFON_NEMOCHONK_SPEC_CHAIN1", "NEFON_NEMOCHONK_SPEC_CHAIN2",
                "NEFON_NEMOCHONK_SPEC_ALWAYS_D0", "NEFON_NEMOCHONK_MTP_CHAIN_K",
                "NEFON_NEMOCHONK_NO_HIP_GRAPH", "NEFON_NEMOCHONK_MTP_GRAPHS",
                "NEFON_NEMOCHONK_VERIFY_GRAPHS", "NEFON_NEMOCHONK_GRAPH_CACHE",
                "NEFON_NEMOCHONK_FUSE_GRAPH_AC", "NEFON_NEMOCHONK_INGRAPH_MTP_KV",
                "NEFON_NEMOCHONK_SKIP_MTP_ROW0", "NEFON_NEMOCHONK_VOCAB_EMA_STRIDE",
                "NEFON_NEMOCHONK_MAPPED_EMB", "NEFON_NEMOCHONK_EVICT_PLANNER",
                "NEFON_NEMOCHONK_NGRAM_FIRST", "NEFON_NEMOCHONK_SUFFIX_HYBRID",
                "NEFON_NEMOCHONK_ADAEDL_MAX_K", "NEFON_NEMOCHONK_W2_SPARSITY_PROBE",
                "NEFON_NEMOCHONK_HOT_FILE", "NEFON_NEMOCHONK_XC_HALF",
                "NEFON_NEMOCHONK_DRAFT_SHORTLIST_DECAY", "NEFON_NEMOCHONK_PSR_CAP",
                "NEFON_NEMOCHONK_PSR_PROTECT", "NEFON_NEMOCHONK_PSR_STRICT_ZERO",
                "NEFON_NEMOCHONK_PSR_MTP", "NEFON_NEMOCHONK_ASYNC_CPU_DISPATCH",
                "NEFON_NEMOCHONK_ASYNC_DMA_PROMOTE", "NEFON_NEMOCHONK_ASYNC_VERIFY_DISPATCH",
                "NEFON_NEMOCHONK_ASYNC_HIP_REG", "NEFON_NEMOCHONK_ASYNC_PIN_REG",
                "NEFON_NEMOCHONK_BELADY_EVICT", "NEFON_NEMOCHONK_MOE_EVICT",
                "NEFON_NEMOCHONK_EVICT", "NEFON_NEMOCHONK_S2_REDIRECT",
                "NEFON_NEMOCHONK_TAIL_SKIP", "NEFON_NEMOCHONK_CPU_MISS",
                "NEFON_NEMOCHONK_CPU_MISS_CAP", "NEFON_NEMOCHONK_CPU_VERIFY_MISS",
            };
            for (const char* s : kSkip) {
                if (k == s) return true;
            }
            return false;
        };
        const auto norm_env = settings::normalize_environment(settings::current_environment());
        for (const auto& kv : norm_env) {
            const size_t eq = kv.find('=');
            if (eq == std::string::npos) continue;
            const std::string k = kv.substr(0, eq);
            const std::string v = kv.substr(eq + 1);
            const bool is_exl3 = (k.rfind("NEFON_EXL3_", 0) == 0);
            const bool is_nc = (k.rfind("NEFON_NEMOCHONK_", 0) == 0);
            const bool is_layout = (k == "NEFON_VRAM_RESERVE_MIB" || k == "NEFON_STATETIER_INT8" ||
                                    k == "NEFON_DSA_IDX_BF16_FUSED" || k == "NEFON_VERIFY_K_MAX");
            if ((is_exl3 || is_nc || is_layout) && !is_runtime_only_flag(k)) {
                fpi.env_flags.emplace_back(k, v);
            }
        }
        // Hash the effective boolean value of NEFON_DSA_STREAM_INDEX (not just raw env presence)
        // so old pre-StreamIndex caches cleanly miss and unset/=1/=true produce the same key.
        const bool fp_stream_index = dsa_stream_index_env && (preview_max_idx_k <= kStreamIndexMaxTopK);
        fpi.env_flags.emplace_back("NEFON_DSA_STREAM_INDEX", fp_stream_index ? "1" : "0");
        fpi.env_flags.emplace_back("NEFON_LORA_COALESCED_MTILED",
                                   lora_coalesced_mtiled_enabled() ? "1" : "0");
        fpi.env_flags.emplace_back("NEFON_LORA_FUSED_MULTISLOT",
                                   lora_fused_multislot_enabled() ? "1" : "0");
        fpi.env_flags.emplace_back("NEFON_LORA_SINGLE_PASS",
                                   lora_single_pass_enabled() ? "1" : "0");
        fpi.env_flags.emplace_back("NEFON_LORA_QKV_2STAGE",
                                   lora_qkv_2stage_enabled() ? "1" : "0");
        if (router_thermo_active_) {
            fpi.env_flags.emplace_back("NEFON_ROUTER_THERMO_PATH", router_thermo_path);
        }
        if (max_batch_slots_ > 1) {
            fpi.env_flags.emplace_back("NEFON_NEMOCHONK_MAX_BATCH", std::to_string(max_batch_slots_));
            fpi.env_flags.emplace_back("NEFON_BATCH_SUFFIX_CAP", std::to_string(slot_suffix_cap_));
        }

        mslot_fp = mslot::compute_mslot_fingerprint(fpi);
        mslot_fp_hex = mslot::hex16(mslot_fp);
        mslot_path = mslot::resolve_mslot_path(raw_mslot_cache, mslot_fp);

        if (allow_mslot && !mslot_path.empty()) {
            mslot_open = mslot::open_and_validate_mslot(
                mslot_path, mslot_fp, arena_.capacity(),
                mslot_v3_lora_ ? &mslot_expected_v3 : nullptr);
            if (mslot_open.status != mslot::MslotStatus::Hit) {
                std::fprintf(stderr,
                    "[mslot] MISS %s (reason=%s, fp=%s) — loading Safetensors\n",
                    mslot_path.c_str(), mslot_open.reason.c_str(), mslot_fp_hex.c_str());
                std::fflush(stderr);
            } else {
                const auto& mmeta = mslot_open.meta;
                const bool basic_meta_ok =
                    (mmeta.weights_end_off <= arena_.capacity()) &&
                    (mmeta.arena_used_end <= arena_.capacity()) &&
                    (mmeta.blocks.size() == static_cast<size_t>(cfg_.num_blocks)) &&
                    (mmeta.blk_indexer_ordinal.size() == static_cast<size_t>(cfg_.num_blocks)) &&
                    (!mmeta.moe.present || cfg_.num_moe_layers > 0);
                if (!basic_meta_ok) {
                    std::fprintf(stderr,
                        "[mslot] MISS %s (reason=meta_geometry_mismatch, fp=%s) — loading Safetensors\n",
                        mslot_path.c_str(), mslot_fp_hex.c_str());
                    std::fflush(stderr);
                    mslot_open.close();
                } else {
                    MslotGpuIoState io_st;
                    io_st.arena_base = arena_.base();
                    io_st.stream = stream_;
                    auto cb = make_mslot_callbacks(io_st, /*is_load=*/true);
                    mslot::MslotReadStats mslot_read_stats{};
                    const auto io_res = mslot::load_mslot_spans_overlapped(
                        mslot_open.fd, mslot_open.header, mmeta.spans,
                        mslot_staging_bytes, mslot_verify, cb,
                        /*direct_path=*/{}, &mslot_read_stats);
                    mslot_open.close();
                    if (!io_res.ok) {
                        std::fprintf(stderr,
                            "[mslot] MISS %s (reason=%s, fp=%s) — loading Safetensors\n",
                            mslot_path.c_str(), io_res.reason.c_str(), mslot_fp_hex.c_str());
                        std::fflush(stderr);
                    } else {
                        const uint64_t wl = mmeta.weights_end_off;
                        auto dec_f32 = [&](const mslot::MslotPtrRef& pr, float*& dst) -> bool {
                            return mslot::decode_arena_ptr<float>(pr, arena_.base(), wl, 0, dst);
                        };
                        auto dec_conn = [&](const mslot::MslotWideConnRef& cr, WideConnectionWeights& dst) -> bool {
                            return dec_f32(cr.read_logit, dst.read_logit) &&
                                   dec_f32(cr.write_logit, dst.write_logit) &&
                                   dec_f32(cr.retention_logit, dst.retention_logit) &&
                                   dec_f32(cr.norm_w, dst.norm_w);
                        };
                        bool dec_ok =
                            dec_f32(mmeta.d_final_read_logit, d_final_read_logit_) &&
                            dec_f32(mmeta.d_final_norm_w, d_final_norm_w_) &&
                            mslot_decode_mat(mmeta.w_output, wl, w_output_);
                        blocks_.resize(size_t(cfg_.num_blocks));
                        for (int b = 0; dec_ok && b < cfg_.num_blocks; ++b) {
                            auto& bw = blocks_[size_t(b)];
                            const auto& br = mmeta.blocks[size_t(b)];
                            bw = {};
                            bw.spec = cfg_.blocks[size_t(b)];
                            bw.num_experts = br.num_experts;
                            dec_ok =
                                dec_conn(br.attn_conn, bw.attn_conn) &&
                                mslot_decode_mat(br.gdp_wqkv, wl, bw.gdp_wqkv) &&
                                mslot_decode_mat(br.gdp_wq, wl, bw.gdp_wq) &&
                                mslot_decode_mat(br.gdp_wk, wl, bw.gdp_wk) &&
                                mslot_decode_mat(br.gdp_wv, wl, bw.gdp_wv) &&
                                mslot_decode_mat(br.gdp_wo_gate, wl, bw.gdp_wo_gate) &&
                                mslot_decode_mat(br.gdp_w_decay, wl, bw.gdp_w_decay) &&
                                mslot_decode_mat(br.gdp_w_beta, wl, bw.gdp_w_beta) &&
                                mslot_decode_mat(br.gdp_wo, wl, bw.gdp_wo) &&
                                dec_f32(br.gdp_conv_w, bw.gdp_conv_w) &&
                                dec_f32(br.gdp_a_log, bw.gdp_a_log) &&
                                dec_f32(br.gdp_dt_bias, bw.gdp_dt_bias) &&
                                dec_f32(br.gdp_o_norm, bw.gdp_o_norm) &&
                                mslot_decode_mat(br.dsa_wq, wl, bw.dsa_wq) &&
                                mslot_decode_mat(br.dsa_wk, wl, bw.dsa_wk) &&
                                mslot_decode_mat(br.dsa_wv, wl, bw.dsa_wv) &&
                                mslot_decode_mat(br.dsa_wo, wl, bw.dsa_wo) &&
                                dec_f32(br.idx_q_in_norm_w, bw.idx_q_in_norm_w) &&
                                dec_f32(br.idx_q_in_norm_b, bw.idx_q_in_norm_b) &&
                                mslot_decode_mat(br.idx_wq_b, wl, bw.idx_wq_b) &&
                                mslot_decode_mat(br.idx_wk, wl, bw.idx_wk) &&
                                mslot_decode_mat(br.idx_weights_proj, wl, bw.idx_weights_proj) &&
                                dec_f32(br.idx_k_norm_w, bw.idx_k_norm_w) &&
                                dec_f32(br.idx_k_norm_b, bw.idx_k_norm_b) &&
                                dec_conn(br.ffn_conn, bw.ffn_conn) &&
                                mslot_decode_mat(br.dense_w1, wl, bw.dense_w1) &&
                                mslot_decode_mat(br.dense_w2, wl, bw.dense_w2) &&
                                dec_f32(br.shortcut_read_logit, bw.shortcut_read_logit) &&
                                dec_f32(br.shortcut_norm_w, bw.shortcut_norm_w) &&
                                mslot_decode_mat(br.gate, wl, bw.gate) &&
                                dec_f32(br.router_biases, bw.router_biases) &&
                                mslot_decode_mat(br.routed_down, wl, bw.routed_down) &&
                                dec_f32(br.routed_norm, bw.routed_norm) &&
                                mslot_decode_mat(br.routed_up, wl, bw.routed_up) &&
                                mslot_decode_mat(br.shexp_w1, wl, bw.shexp_w1) &&
                                mslot_decode_mat(br.shexp_w2, wl, bw.shexp_w2);
                            bw.lora_slot_gdp_wq = br.lora_slot_gdp_wq;
                            bw.lora_slot_gdp_wk = br.lora_slot_gdp_wk;
                            bw.lora_slot_gdp_wv = br.lora_slot_gdp_wv;
                            bw.lora_slot_gdp_wo_gate = br.lora_slot_gdp_wo_gate;
                            bw.lora_slot_gdp_wo = br.lora_slot_gdp_wo;
                            bw.lora_slot_dsa_wq = br.lora_slot_dsa_wq;
                            bw.lora_slot_dsa_wk = br.lora_slot_dsa_wk;
                            bw.lora_slot_dsa_wv = br.lora_slot_dsa_wv;
                            bw.lora_slot_dsa_wo = br.lora_slot_dsa_wo;
                            bw.lora_slot_idx_wq_b = br.lora_slot_idx_wq_b;
                            bw.lora_slot_idx_wk = br.lora_slot_idx_wk;
                            bw.lora_slot_dense_w1 = br.lora_slot_dense_w1;
                            bw.lora_slot_dense_w2 = br.lora_slot_dense_w2;
                            bw.lora_slot_shexp_w1 = br.lora_slot_shexp_w1;
                            bw.lora_slot_shexp_w2 = br.lora_slot_shexp_w2;
                            bw.lora_slot_routed_down = br.lora_slot_routed_down;
                            bw.lora_slot_routed_up = br.lora_slot_routed_up;
                        }
                        if (dec_ok) {
                            const auto& mr = mmeta.mtp;
                            mtp_ = {};
                            mtp_.loaded = (mr.loaded != 0);
                            mtp_.is_moe = (mr.is_moe != 0);
                            mtp_.has_shortcut = (mr.has_shortcut != 0);
                            mtp_.num_experts = mr.num_experts;
                            mtp_has_moe_experts = (mr.has_moe_experts != 0);
                            dec_ok =
                                dec_f32(mr.norm_e, mtp_.norm_e) &&
                                dec_f32(mr.norm_h, mtp_.norm_h) &&
                                mslot_decode_mat(mr.mtp_linear, wl, mtp_.mtp_linear) &&
                                dec_f32(mr.norm, mtp_.norm) &&
                                dec_f32(mr.attn_norm, mtp_.attn_norm) &&
                                mslot_decode_mat(mr.wq, wl, mtp_.wq) &&
                                mslot_decode_mat(mr.wk, wl, mtp_.wk) &&
                                mslot_decode_mat(mr.wv, wl, mtp_.wv) &&
                                mslot_decode_mat(mr.wo, wl, mtp_.wo) &&
                                dec_f32(mr.idx_q_in_norm_w, mtp_.idx_q_in_norm_w) &&
                                dec_f32(mr.idx_q_in_norm_b, mtp_.idx_q_in_norm_b) &&
                                mslot_decode_mat(mr.idx_wq_b, wl, mtp_.idx_wq_b) &&
                                mslot_decode_mat(mr.idx_wk, wl, mtp_.idx_wk) &&
                                mslot_decode_mat(mr.idx_weights_proj, wl, mtp_.idx_weights_proj) &&
                                dec_f32(mr.idx_k_norm_w, mtp_.idx_k_norm_w) &&
                                dec_f32(mr.idx_k_norm_b, mtp_.idx_k_norm_b) &&
                                dec_f32(mr.ffn_norm, mtp_.ffn_norm) &&
                                dec_f32(mr.shortcut_norm, mtp_.shortcut_norm) &&
                                mslot_decode_mat(mr.gate, wl, mtp_.gate) &&
                                dec_f32(mr.router_biases, mtp_.router_biases) &&
                                mslot_decode_mat(mr.routed_down, wl, mtp_.routed_down) &&
                                dec_f32(mr.routed_norm, mtp_.routed_norm) &&
                                mslot_decode_mat(mr.routed_up, wl, mtp_.routed_up) &&
                                mslot_decode_mat(mr.shexp_w1, wl, mtp_.shexp_w1) &&
                                mslot_decode_mat(mr.shexp_w2, wl, mtp_.shexp_w2) &&
                                mslot_decode_mat(mr.dense_w1, wl, mtp_.dense_w1) &&
                                mslot_decode_mat(mr.dense_w2, wl, mtp_.dense_w2);
                        }
                        if (!dec_ok) {
                            std::fprintf(stderr,
                                "[mslot] MISS %s (reason=meta_ptr_decode_failed, fp=%s) — loading Safetensors\n",
                                mslot_path.c_str(), mslot_fp_hex.c_str());
                            std::fflush(stderr);
                            blocks_.clear();
                            mtp_ = {};
                            w_output_ = {};
                            d_final_read_logit_ = nullptr;
                            d_final_norm_w_ = nullptr;
                            mtp_has_moe_experts = false;
                        } else {
                            mslot_hit = true;
                            weights_end_off = mmeta.weights_end_off;
                            has_exl3_backbone_ = (mmeta.has_exl3_backbone != 0);
                            has_lora_ = (mmeta.has_lora != 0);
                            use_q4_trunk_ = (mmeta.use_q4_trunk != 0);
                            use_q4_lm_head_ = (mmeta.use_q4_lm_head != 0);
                            folded_lora_fp_hash_ = mmeta.folded_lora_fp_hash;
                            q4_trunk_matrices_ = static_cast<size_t>(mmeta.q4_trunk_matrices);
                            q4_trunk_vram_bytes_ = static_cast<size_t>(mmeta.q4_trunk_vram_bytes);
                            q4_trunk_mxfp8_equiv_bytes_ = static_cast<size_t>(mmeta.q4_trunk_mxfp8_equiv_bytes);
                            num_indexer_layers_ = mmeta.num_indexer_layers;
                            blk_indexer_ordinal_ = mmeta.blk_indexer_ordinal;
                            if (!mmeta.cfg_moe_num_experts_per_layer.empty()) {
                                cfg_.moe_num_experts_per_layer = mmeta.cfg_moe_num_experts_per_layer;
                            }
                            if (!mmeta.cfg_moe_expert_hidden_dims.empty()) {
                                cfg_.moe_expert_hidden_dims = mmeta.cfg_moe_expert_hidden_dims;
                            }
                            active_lora_stack_.reset();
                            const double gib = double(io_res.bytes_transferred) / (1024.0 * 1024.0 * 1024.0);
                            const double gbs = (io_res.elapsed_sec > 1e-9)
                                ? (double(io_res.bytes_transferred) / 1e9 / io_res.elapsed_sec)
                                : 0.0;
                            std::fprintf(stderr,
                                "[mslot] HIT %s (%.2f GiB restored in %.2f s, %.1f GB/s, fp=%s, verify=%d, mmap=%d direct=%d res=%.1f%%)\n",
                                mslot_path.c_str(), gib, io_res.elapsed_sec, gbs,
                                mslot_fp_hex.c_str(), mslot_verify ? 1 : 0,
                                mslot_read_stats.used_mmap ? 1 : 0,
                                mslot_read_stats.used_direct_io ? 1 : 0,
                                mslot_read_stats.residency_fraction * 100.0);
                            std::fflush(stderr);
                            (void)arena_.alloc(static_cast<size_t>(weights_end_off), "mslot_weights", 256);
                        }
                    }
                }
            }
        }
    }

    // 1. Token embeddings remain in Host RAM (mmap via SafetensorsLoader)
    //    Optionally expose a zero-copy mapped device pointer so MTP, M=1, and Verify graphs
    //    perform device-side embedding lookup with ZERO CPU loop and ZERO H2D embedding copy!
    {
        const auto& te = st_.get_info("tok_embeddings.weight");
        tok_emb_ptr_ = st_.raw_ptr("tok_embeddings.weight");
        tok_emb_dtype_ = te.dtype;
        tok_emb_dtype_code_ = (te.dtype == "BF16") ? 0 : ((te.dtype == "F32") ? 1 : 2);
        tok_emb_wide_ = (te.shape.size() >= 2 && te.shape[1] == cfg_.residual_dim());

        const bool want_mapped_emb =
            !tok_emb_wide_ &&
            resolve_bool_env("NEFON_NEMOCHONK_MAPPED_EMB", true);
        if (want_mapped_emb && tok_emb_ptr_ && te.nbytes > 0) {
            // Fast path A: zero-extra-RAM in-place read-only mapping (CUDA / Linux KFD)
            const uintptr_t a = reinterpret_cast<uintptr_t>(tok_emb_ptr_);
            const uintptr_t al = a & ~uintptr_t(4095);
            const size_t reg_len = (te.nbytes + size_t(a - al) + 4095ULL) & ~4095ULL;
            if (cudaHostRegister(reinterpret_cast<void*>(al), reg_len,
                                 cudaHostRegisterMapped | cudaHostRegisterReadOnly) == cudaSuccess) {
                void* d_base = nullptr;
                if (cudaHostGetDevicePointer(&d_base, reinterpret_cast<void*>(al), 0) == cudaSuccess && d_base != nullptr) {
                    tok_emb_reg_ptr_ = reinterpret_cast<void*>(al);
                    tok_emb_reg_bytes_ = reg_len;
                    d_tok_emb_mapped_ = static_cast<const uint8_t*>(d_base) + size_t(a - al);
                } else {
                    (void)cudaGetLastError();
                    (void)cudaHostUnregister(reinterpret_cast<void*>(al));
                }
            } else {
                (void)cudaGetLastError();
            }

            // Fast path B: pinned mapped host copy (WSL2 /dev/dxg rejects hostRegister on mmap; capped at 2.5 GiB)
            if (!d_tok_emb_mapped_ && te.nbytes <= (2560ULL << 20)) {
                void* hp = nullptr;
                if (cudaHostAlloc(&hp, te.nbytes, cudaHostAllocMapped) == cudaSuccess && hp != nullptr) {
                    std::memcpy(hp, tok_emb_ptr_, te.nbytes);
                    void* d_ptr = nullptr;
                    if (cudaHostGetDevicePointer(&d_ptr, hp, 0) == cudaSuccess && d_ptr != nullptr) {
                        h_tok_emb_pinned_ = hp;
                        d_tok_emb_mapped_ = d_ptr;
                    } else {
                        (void)cudaGetLastError();
                        (void)cudaFreeHost(hp);
                    }
                } else {
                    (void)cudaGetLastError();
                }
            }
        }

        if (!d_tok_emb_mapped_ && tok_emb_ptr_ && te.nbytes > 0) {
            const uintptr_t a = reinterpret_cast<uintptr_t>(tok_emb_ptr_);
            const uintptr_t al = a & ~uintptr_t(4095);
            (void)madvise(reinterpret_cast<void*>(al), te.nbytes + size_t(a - al), MADV_RANDOM);
        }
        if (d_tok_emb_mapped_) {
            std::fprintf(stderr,
                "[nemochonk] Zero-sync mapped tok_embeddings enabled (%s, %.1f MiB, mode=%s)\n",
                tok_emb_dtype_.c_str(), double(te.nbytes) / (1024.0 * 1024.0),
                tok_emb_reg_ptr_ ? "mmap-register" : "pinned-mapped");
            std::fflush(stderr);
        }
    }
    const size_t emb_row_elems = tok_emb_wide_ ? size_t(cfg_.residual_dim()) : size_t(cfg_.dim);
    HF_CUDA_CHECK(cudaHostAlloc(&h_emb_buf_, size_t(max_chunk_) * emb_row_elems * sizeof(float), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_mtp_ctrl_, 2 * sizeof(int32_t), cudaHostAllocDefault));
    h_mtp_pos_ = h_mtp_ctrl_ + 1;
    HF_CUDA_CHECK(cudaHostAlloc(&h_turbo_v3_ctrl_, sizeof(TurboV3DraftCtrl), cudaHostAllocDefault));
    std::memset(h_turbo_v3_ctrl_, 0, sizeof(TurboV3DraftCtrl));
    HF_CUDA_CHECK(cudaHostAlloc(&h_dsa_ctrl_, size_t(MAX_SPEC_K + 2) * sizeof(int32_t), cudaHostAllocDefault));
    h_dsa_pos_ = h_dsa_ctrl_;
    HF_CUDA_CHECK(cudaHostAlloc(&h_mtp_tok_ids_, size_t(MAX_SPEC_K + 1) * sizeof(int32_t), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_gdp_ring_slot_, sizeof(int32_t), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_verify_argmax_, size_t(MAX_SPEC_K + 1) * sizeof(int32_t), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_draft_pairs_, size_t(2 * MAX_SPEC_K) * sizeof(uint32_t), cudaHostAllocDefault));
    h_draft_pair_ = h_draft_pairs_;
    HF_CUDA_CHECK(cudaHostAlloc(&h_sample_out_, size_t(MAX_SPEC_K + 1) * sizeof(GpuSampleRowOut), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_sample_draft_ids_, size_t(MAX_SPEC_K) * sizeof(int32_t), cudaHostAllocDefault));

    // 2. Upload Top-Level & Block Dense Weights
    const bool q_dsa_and_mtp_lin =
        (opt.backbone_quant == NemoChonkBackboneQuant::FP8 ||
         opt.backbone_quant == NemoChonkBackboneQuant::Auto);
    const bool q_ffn_and_shexp =
        (opt.backbone_quant != NemoChonkBackboneQuant::BF16);
    const bool q_gdp =
        resolve_bool_env("NEFON_NEMOCHONK_GDP_FP8", opt.quantize_gdp_fp8) &&
        (opt.backbone_quant != NemoChonkBackboneQuant::BF16);
    const bool q_lm_head =
        resolve_bool_env("NEFON_NEMOCHONK_LM_HEAD_FP8", opt.quantize_lm_head_fp8) &&
        (opt.backbone_quant != NemoChonkBackboneQuant::BF16);

    if (!mslot_hit) {
        st_.prefetch_all_shards();
        d_final_read_logit_ = upload_f32("wide_residual_readout.read_logit", size_t(cfg_.num_residuals));
        d_final_norm_w_     = upload_f32("norm.weight", size_t(cfg_.dim));
        if (lm_head_654::parse_lm_head_tiered_654_env()) {
            const std::filesystem::path m654_path = std::filesystem::path(model_dir) / "output_654.m654";
            if (!std::filesystem::exists(m654_path)) {
                std::fprintf(stderr,
                    "[nemochonk] NEFON_LM_HEAD_TIERED_654=1: '%s' not found; falling back to w_output_\n",
                    m654_path.string().c_str());
            } else {
                try {
                    const lm_head_654::Tiered654LmHeadHostImage m654_img =
                        lm_head_654::load_m654_file(m654_path);
#if defined(NEFON_HAS_V7_RDNA3_KERNELS) && (defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__HIP__))
                    const auto& mh = m654_img.header;
                    const bool geom_ok =
                        m654_img.validate_buffers() &&
                        mh.vocab_size == uint32_t(cfg_.vocab_size) &&
                        mh.hidden_dim == uint32_t(cfg_.dim) &&
                        mh.rows_per_wg == lm_head_654::kRowsPerWg;
                    if (!geom_ok) {
                        std::fprintf(stderr,
                            "[nemochonk] NEFON_LM_HEAD_TIERED_654=1: geometry mismatch (V=%u D=%u rpw=%u vs model V=%d D=%d); falling back to w_output_\n",
                            mh.vocab_size, mh.hidden_dim, mh.rows_per_wg, cfg_.vocab_size, cfg_.dim);
                    } else {
                        release_m654_slabs();
                        auto upload_slab = [&](auto** dst_ptr, const void* src, size_t bytes) -> bool {
                            if (bytes == 0) { *dst_ptr = nullptr; return true; }
                            void* raw = nullptr;
                            if (cudaMalloc(&raw, bytes) != cudaSuccess || !raw) {
                                (void)cudaGetLastError();
                                return false;
                            }
                            if (cudaMemcpy(raw, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                                (void)cudaGetLastError();
                                (void)cudaFree(raw);
                                return false;
                            }
                            *dst_ptr = reinterpret_cast<std::remove_pointer_t<std::remove_pointer_t<decltype(dst_ptr)>>*>(raw);
                            m654_device_bytes_ += bytes;
                            return true;
                        };
                        const bool ok =
                            upload_slab(&d_m654_w6_, m654_img.w6_buf.data(), static_cast<size_t>(mh.w6_bytes)) &&
                            upload_slab(&d_m654_w5_, m654_img.w5_buf.data(), static_cast<size_t>(mh.w5_bytes)) &&
                            upload_slab(&d_m654_w4_, m654_img.w4_buf.data(), static_cast<size_t>(mh.w4_bytes)) &&
                            upload_slab(&d_m654_row_sc_, m654_img.row_sc.data(), static_cast<size_t>(mh.row_sc_bytes)) &&
                            upload_slab(&d_m654_inv_perm_, m654_img.inv_perm.data(), static_cast<size_t>(mh.inv_perm_bytes));
                        if (!ok) {
                            release_m654_slabs();
                            std::fprintf(stderr,
                                "[nemochonk] NEFON_LM_HEAD_TIERED_654=1: direct slab GPU upload failed; falling back to w_output_\n");
                        } else {
                            m654_header_ = mh;
                            lm_head_654_active_ = true;
                            if (mh.g6_end_wg > 0 && resolve_bool_env("NEFON_LM_HEAD_654_DRAFT_TOP6", true)) {
                                // The Tier-6 kernel never writes the other rows, so -inf is set once here.
                                const std::vector<float> neg_inf(
                                    size_t(cfg_.vocab_size), -std::numeric_limits<float>::infinity());
                                if (!upload_slab(&d_mtp_draft_logits_, neg_inf.data(), neg_inf.size() * sizeof(float))) {
                                    std::fprintf(stderr,
                                        "[nemochonk] NEFON_LM_HEAD_654_DRAFT_TOP6=1: draft logits allocation failed; drafting with the full M654 head\n");
                                }
                            }
                            std::fprintf(stderr,
                                "[nemochonk] NEFON_LM_HEAD_TIERED_654=1 loaded '%s' (%.2f MiB resident, skipped duplicate w_output_ upload [-324.8 MiB VRAM] and redundant rt d_logits_/d_h_)\n",
                                m654_path.string().c_str(),
                                double(m654_device_bytes_) / (1024.0 * 1024.0));
                        }
                    }
#else
                    (void)m654_img;
                    std::fprintf(stderr,
                        "[nemochonk] NEFON_LM_HEAD_TIERED_654=1: GPU upload unavailable (requires HIP + NEFON_HAS_V7_RDNA3_KERNELS); falling back to w_output_\n");
#endif
                } catch (const std::exception& ex) {
                    std::fprintf(stderr,
                        "[nemochonk] NEFON_LM_HEAD_TIERED_654=1: failed to load '%s' (%s); falling back to w_output_\n",
                        m654_path.string().c_str(), ex.what());
                }
            }
            std::fflush(stderr);
        }
        // R13-3 Blocker 3: skip duplicate w_output_ upload (-324.8 MiB VRAM) when M654 slabs are resident.
        if (!lm_head_654_active_) {
            w_output_           = upload_matrix_auto("output", cfg_.vocab_size, cfg_.dim, q_lm_head);
        } else {
            w_output_ = {};
        }
    }

    const int H = cfg_.dim;
    const int R_RES = cfg_.num_residuals;
    const int QK_H = cfg_.gdp_n_qk_heads;
    const int V_H  = cfg_.gdp_n_v_heads;
    const int DK   = cfg_.gdp_qk_head_dim;
    const int DV   = cfg_.gdp_v_head_dim;
    const int R_HH = cfg_.gdp_num_householder;
    const int CK   = cfg_.gdp_conv_kernel_size;
    const int gdp_q_dim  = QK_H * DK;
    const int gdp_k_dim  = QK_H * R_HH * DK;
    const int gdp_v_dim  = V_H * R_HH * DV;
    const int gdp_vo_dim = V_H * DV;
    const int gdp_c_dim  = gdp_q_dim + gdp_k_dim + gdp_v_dim;
    const int dsa_q_dim  = cfg_.q_dim();
    const int dsa_kv_dim = cfg_.kv_dim();
    const int sh_ff      = cfg_.moe_num_shared_experts * cfg_.moe_expert_hidden_dim;

    auto load_wide_conn_split = [&](const std::string& conn_pfx,
                                    const std::string& norm_pfx,
                                    const std::string& branch,
                                    WideConnectionWeights& out) {
        out.read_logit      = upload_f32(conn_pfx + branch + "_connection.reader.read_logit", size_t(R_RES));
        out.write_logit     = upload_f32(conn_pfx + branch + "_connection.writer.write_logit", size_t(R_RES));
        out.retention_logit = upload_f32(conn_pfx + branch + "_connection.writer.discount.retention_logit", size_t(R_RES));
        out.norm_w          = upload_f32(norm_pfx + branch + "_norm.weight", size_t(H));
    };
    auto load_wide_conn = [&](const std::string& pfx, const std::string& branch, WideConnectionWeights& out) {
        load_wide_conn_split(pfx, pfx, branch, out);
    };
    auto detect_gate_num_experts = [&](const std::string& gate_pfx, int fallback_e) -> int {
        if (st_.has_tensor(gate_pfx + ".weight")) {
            const auto& gi = st_.get_info(gate_pfx + ".weight");
            if (!gi.shape.empty() && gi.shape[0] > 0) {
                return static_cast<int>(gi.shape[0]);
            }
        } else if (st_.has_tensor(gate_pfx + ".trellis")) {
            const auto& gi = st_.get_info(gate_pfx + ".trellis");
            if (gi.shape.size() >= 2 && gi.shape[1] > 0) {
                return static_cast<int>(gi.shape[1] * 16);
            }
        }
        return fallback_e;
    };

    auto read_f32_host = [&](const std::string& name, size_t expected_elems) -> std::vector<float> {
        const auto& ti = st_.get_info(name);
        const void* raw = st_.raw_ptr(name);
        size_t ne = 1;
        for (int64_t d : ti.shape) ne *= size_t(d);
        if (expected_elems > 0 && ne != expected_elems) {
            return {};
        }
        std::vector<float> out(ne);
        if (ti.dtype == "F32") {
            std::memcpy(out.data(), raw, ne * sizeof(float));
        } else if (ti.dtype == "BF16") {
            const auto* s = static_cast<const uint16_t*>(raw);
            for (size_t i = 0; i < ne; ++i) out[i] = nemochonk_bf16_bits_to_f32(s[i]);
        } else if (ti.dtype == "F16") {
            const auto* s = static_cast<const uint16_t*>(raw);
            for (size_t i = 0; i < ne; ++i) out[i] = fp16_bits_to_f32(s[i]);
        } else {
            return {};
        }
        return out;
    };

    std::vector<std::vector<float>> moe_router_biases_host(size_t(cfg_.num_moe_layers) + 1);
    if (mslot_hit) {
        if (!mslot_open.meta.moe_router_biases_host.empty()) {
            moe_router_biases_host = mslot_open.meta.moe_router_biases_host;
        }
    } else {
    blocks_.resize(size_t(cfg_.num_blocks));
    blk_indexer_ordinal_.assign(size_t(cfg_.num_blocks), -1);
    num_indexer_layers_ = 0;
    std::vector<int> resolved_moe_counts(size_t(std::max(0, cfg_.num_moe_layers)), cfg_.moe_num_experts);
    bool any_heterogeneous_moe = false;

    for (int b = 0; b < cfg_.num_blocks; ++b) {
        auto& bw = blocks_[b];
        const auto& spec = cfg_.blocks[b];
        bw.spec = spec;
        const std::string mp = "layers." + std::to_string(spec.mixer_sublayer_idx) + ".";
        load_wide_conn(mp, "attention", bw.attn_conn);

        bool any_sep_gdp_qkv = false;
        if (spec.is_gdp) {
            if (st_.has_tensor(mp + "attention.wq.trellis") ||
                st_.has_tensor(mp + "attention.wk.trellis") ||
                st_.has_tensor(mp + "attention.wv.trellis")) {
                bw.gdp_wq = upload_matrix_auto(mp + "attention.wq", gdp_q_dim, H, q_gdp);
                bw.gdp_wk = upload_matrix_auto(mp + "attention.wk", gdp_k_dim, H, q_gdp);
                bw.gdp_wv = upload_matrix_auto(mp + "attention.wv", gdp_v_dim, H, q_gdp);
                any_sep_gdp_qkv = true;
            } else {
                bw.gdp_wqkv = upload_packed_bf16_3(
                    mp + "attention.wq.weight", gdp_q_dim,
                    mp + "attention.wk.weight", gdp_k_dim,
                    mp + "attention.wv.weight", gdp_v_dim,
                    H, q_gdp);
            }
            bw.gdp_wo_gate = upload_matrix_auto(mp + "attention.wo_gate", gdp_vo_dim, H, q_gdp);
            bw.gdp_w_decay = upload_matrix_auto(mp + "attention.w_decay", V_H, H, false);
            bw.gdp_w_beta  = upload_matrix_auto(mp + "attention.w_beta", V_H * R_HH, H, false);
            bw.gdp_wo      = upload_matrix_auto(mp + "attention.wo", H, gdp_vo_dim, q_gdp);
            bw.gdp_conv_w  = upload_packed_f32_3(
                mp + "attention.q_conv1d.weight", size_t(gdp_q_dim) * size_t(CK),
                mp + "attention.k_conv1d.weight", size_t(gdp_k_dim) * size_t(CK),
                mp + "attention.v_conv1d.weight", size_t(gdp_v_dim) * size_t(CK));
            bw.gdp_a_log   = upload_f32(mp + "attention.decay.A_log", size_t(V_H));
            bw.gdp_dt_bias = upload_f32(mp + "attention.decay.dt_bias", size_t(V_H));
            bw.gdp_o_norm  = upload_f32(mp + "attention.o_norm.weight", size_t(gdp_vo_dim));
        } else {
            bw.dsa_wq = upload_matrix_auto(mp + "attention.wq", dsa_q_dim, H, q_dsa_and_mtp_lin);
            bw.dsa_wk = upload_matrix_auto(mp + "attention.wk", dsa_kv_dim, H, q_dsa_and_mtp_lin);
            bw.dsa_wv = upload_matrix_auto(mp + "attention.wv", dsa_kv_dim, H, q_dsa_and_mtp_lin);
            bw.dsa_wo = upload_matrix_auto(mp + "attention.wo", H, dsa_q_dim, q_dsa_and_mtp_lin);
            if (spec.has_indexer) {
                blk_indexer_ordinal_[b] = num_indexer_layers_++;
                bw.idx_q_in_norm_w  = upload_f32(mp + "attention.indexer.q_input_norm.weight", size_t(H));
                bw.idx_q_in_norm_b  = upload_f32(mp + "attention.indexer.q_input_norm.bias", size_t(H));
                bw.idx_wq_b         = upload_matrix_auto(mp + "attention.indexer.wq_b",
                                                         cfg_.dsa_n_heads * cfg_.dsa_head_dim, H, q_dsa_and_mtp_lin);
                bw.idx_wk           = upload_matrix_auto(mp + "attention.indexer.wk", cfg_.dsa_head_dim, H, false);
                bw.idx_weights_proj = upload_matrix_auto(mp + "attention.indexer.weights_proj", cfg_.dsa_n_heads, H, false);
                bw.idx_k_norm_w     = upload_f32(mp + "attention.indexer.k_norm.weight", size_t(cfg_.dsa_head_dim));
                bw.idx_k_norm_b     = upload_f32(mp + "attention.indexer.k_norm.bias", size_t(cfg_.dsa_head_dim));
            }
        }
        (void)any_sep_gdp_qkv;

        if (spec.ffn_type == FfnType::Dense) {
            std::string fp = "layers." + std::to_string(spec.ffn_sublayer_idx) + ".";
            if (!st_.has_tensor(fp + "ffn.ffn.w1.weight") && !st_.has_tensor(fp + "ffn.ffn.w1.trellis")) fp = mp;
            const std::string conn_pfx = st_.has_tensor(fp + "ffn_connection.reader.read_logit") ? fp : mp;
            const std::string norm_pfx = st_.has_tensor(fp + "ffn_norm.weight") ? fp : mp;
            load_wide_conn_split(conn_pfx, norm_pfx, "ffn", bw.ffn_conn);
            bw.dense_w1 = upload_matrix_auto(fp + "ffn.ffn.w1", cfg_.hidden_dim, H, q_ffn_and_shexp);
            bw.dense_w2 = upload_matrix_auto(fp + "ffn.ffn.w2", H, cfg_.hidden_dim, q_ffn_and_shexp);
        } else if (spec.ffn_type == FfnType::Moe) {
            const std::string fp = (spec.ffn_sublayer_idx >= 0)
                ? ("layers." + std::to_string(spec.ffn_sublayer_idx) + ".")
                : mp;
            auto has_gate_at = [&](const std::string& pfx) {
                return st_.has_tensor(pfx + ".weight") || st_.has_tensor(pfx + ".trellis");
            };
            std::string ep = mp;
            std::string gate_pfx = mp + "gate";
            if (has_gate_at(mp + "gate")) {
                ep = mp;
                gate_pfx = mp + "gate";
            } else if (has_gate_at(mp + "feed_forward.gate")) {
                ep = mp;
                gate_pfx = mp + "feed_forward.gate";
            } else if (spec.ffn_sublayer_idx >= 0 && has_gate_at(fp + "gate")) {
                ep = fp;
                gate_pfx = fp + "gate";
            } else if (spec.ffn_sublayer_idx >= 0 && has_gate_at(fp + "feed_forward.gate")) {
                ep = fp;
                gate_pfx = fp + "feed_forward.gate";
            }
            // Note: exl3_quant.py exports MoE ffn_connection under layers.<ffn_sublayer_idx>.*
            // while ffn_norm / gate / shortcut / experts live under layers.<mixer_sublayer_idx>.*.
            // Resolve connection and norm prefixes independently so both Mistral-5 and EXL3 exports load seamlessly.
            const std::string conn_pfx = st_.has_tensor(ep + "ffn_connection.reader.read_logit")
                ? ep
                : (st_.has_tensor(fp + "ffn_connection.reader.read_logit") ? fp : mp);
            const std::string norm_pfx = st_.has_tensor(ep + "ffn_norm.weight")
                ? ep
                : (st_.has_tensor(fp + "ffn_norm.weight") ? fp : mp);
            load_wide_conn_split(conn_pfx, norm_pfx, "ffn", bw.ffn_conn);

            const int cfg_e_l = cfg_.moe_experts_for_layer(spec.moe_ordinal);
            bw.num_experts = detect_gate_num_experts(gate_pfx, cfg_e_l);
            if (spec.moe_ordinal >= 0 && spec.moe_ordinal < cfg_.num_moe_layers) {
                resolved_moe_counts[size_t(spec.moe_ordinal)] = bw.num_experts;
                if (bw.num_experts != cfg_.moe_num_experts) {
                    any_heterogeneous_moe = true;
                }
            }

            bw.shortcut_read_logit = upload_f32(ep + "shortcut_moe_reader.read_logit", size_t(R_RES));
            bw.shortcut_norm_w     = upload_f32(ep + "shortcut_moe_pre_norm.weight", size_t(H));
            const std::string bias_key = st_.has_tensor(ep + "router_biases")
                ? (ep + "router_biases")
                : (ep + "feed_forward.router_biases");
            const bool has_router_bias = st_.has_tensor(bias_key);
            const bool can_fold_thermo =
                router_thermo_active_ &&
                spec.moe_ordinal >= 0 &&
                static_cast<size_t>(spec.moe_ordinal) < router_thermo_overlay.num_layers &&
                bw.num_experts == static_cast<int>(router_thermo_overlay.num_experts);
            if (can_fold_thermo &&
                !st_.has_tensor(gate_pfx + ".trellis") &&
                st_.has_tensor(gate_pfx + ".weight")) {
                // Wire C: zero-overhead boot-time MoE Router-Thermo folding:
                //   W' = inv_tau_l * W,  b' = (b_orig + b_e) * inv_tau_l  (0.000 ms runtime!)
                const std::string gate_key = gate_pfx + ".weight";
                const auto& gti = st_.get_info(gate_key);
                const void* graw = st_.raw_ptr(gate_key);
                const size_t g_ne = size_t(bw.num_experts) * size_t(H);
                std::vector<float> gate_f32(g_ne);
                if (gti.dtype == "F32" && gti.nbytes >= g_ne * sizeof(float)) {
                    std::memcpy(gate_f32.data(), graw, g_ne * sizeof(float));
                } else if (gti.dtype == "BF16" && gti.nbytes >= g_ne * sizeof(uint16_t)) {
                    const auto* s = static_cast<const uint16_t*>(graw);
                    for (size_t i = 0; i < g_ne; ++i) gate_f32[i] = nemochonk_bf16_bits_to_f32(s[i]);
                } else if (gti.dtype == "F16" && gti.nbytes >= g_ne * sizeof(uint16_t)) {
                    const auto* s = static_cast<const uint16_t*>(graw);
                    for (size_t i = 0; i < g_ne; ++i) gate_f32[i] = fp16_bits_to_f32(s[i]);
                } else {
                    throw std::runtime_error(
                        "NemoChonkEngine: router_thermo unsupported gate dtype '" + gti.dtype +
                        "' for " + gate_key);
                }
                std::vector<float> orig_bias;
                if (has_router_bias) {
                    orig_bias = read_f32_host(bias_key, size_t(bw.num_experts));
                }
                std::vector<float> folded_bias(size_t(bw.num_experts), 0.0f);
                std::string fold_err;
                if (!router_thermo::fold_router_thermo_layer_into_gate_weights(
                        router_thermo_overlay,
                        static_cast<size_t>(spec.moe_ordinal),
                        gate_f32.data(),
                        folded_bias.data(),
                        has_router_bias ? orig_bias.data() : nullptr,
                        static_cast<size_t>(H),
                        &fold_err)) {
                    throw std::runtime_error(
                        "NemoChonkEngine: router_thermo fold failed at moe layer " +
                        std::to_string(spec.moe_ordinal) + ": " +
                        (fold_err.empty() ? "unknown error" : fold_err));
                }
                std::vector<uint16_t> gate_bf16(g_ne);
                for (size_t i = 0; i < g_ne; ++i) {
                    gate_bf16[i] = nemochonk_f32_to_bf16_bits(gate_f32[i]);
                }
                uint16_t* d_gate_bf16 = arena_.alloc_typed<uint16_t>(g_ne, gate_key.c_str(), 256);
                HF_CUDA_CHECK(cudaMemcpy(d_gate_bf16, gate_bf16.data(), g_ne * sizeof(uint16_t), cudaMemcpyHostToDevice));
                bw.gate = MatrixWeight{d_gate_bf16, nullptr, bw.num_experts, H, false};

                float* d_folded_bias = arena_.alloc_typed<float>(
                    size_t(bw.num_experts),
                    has_router_bias ? bias_key.c_str() : "router_thermo.folded_bias",
                    256);
                HF_CUDA_CHECK(cudaMemcpy(
                    d_folded_bias, folded_bias.data(),
                    size_t(bw.num_experts) * sizeof(float), cudaMemcpyHostToDevice));
                bw.router_biases = d_folded_bias;
                if (spec.moe_ordinal >= 0 && spec.moe_ordinal < cfg_.num_moe_layers) {
                    moe_router_biases_host[size_t(spec.moe_ordinal)] = std::move(folded_bias);
                }
                ++router_thermo_layers_folded_;
                router_thermo_experts_folded_ += static_cast<size_t>(bw.num_experts);
            } else {
                if (can_fold_thermo && st_.has_tensor(gate_pfx + ".trellis")) {
                    std::fprintf(stderr,
                        "[nemochonk] router_thermo WARN: skipping EXL3 trellis gate at moe layer %d (%s)\n",
                        spec.moe_ordinal, gate_pfx.c_str());
                }
                bw.gate = upload_matrix_auto(gate_pfx, bw.num_experts, H, false);
                if (has_router_bias) {
                    bw.router_biases = upload_f32(bias_key, size_t(bw.num_experts));
                    if (spec.moe_ordinal >= 0 && spec.moe_ordinal < cfg_.num_moe_layers) {
                        moe_router_biases_host[size_t(spec.moe_ordinal)] =
                            read_f32_host(bias_key, size_t(bw.num_experts));
                    }
                }
            }
            bw.routed_down         = upload_matrix_auto(ep + "routed_expert_down_proj", cfg_.moe_latent_dim, H, false);
            bw.routed_norm         = upload_f32(ep + "routed_expert_norm.weight", size_t(cfg_.moe_latent_dim));
            bw.routed_up           = upload_matrix_auto(ep + "routed_expert_up_proj", H, cfg_.moe_latent_dim, false);
            bw.shexp_w1            = upload_matrix_auto(ep + "shared_experts.w1", sh_ff, H, q_ffn_and_shexp);
            bw.shexp_w2            = upload_matrix_auto(ep + "shared_experts.w2", H, sh_ff, q_ffn_and_shexp);
        }
    }
    if (cfg_.num_moe_layers > 0 && (any_heterogeneous_moe || !cfg_.moe_num_experts_per_layer.empty())) {
        cfg_.moe_num_experts_per_layer = resolved_moe_counts;
    }

    if (active_lora_stack_) {
        std::string lora_err;
        if (!active_lora_stack_->verify_all_applied(&lora_err)) {
            throw std::runtime_error(lora_err);
        }
        const double lora_sec = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - lora_t0).count();
        std::fprintf(stderr,
            "[nemochonk] Swift-LoRA stack folded: %zu adapter(s), %zu/%zu targets in %.2f s\n",
            active_lora_stack_->size(),
            active_lora_stack_->applied_count(),
            active_lora_stack_->num_targets(),
            lora_sec);
        for (size_t ai = 0; ai < active_lora_stack_->adapters.size(); ++ai) {
            const auto& ad = active_lora_stack_->adapters[ai];
            std::fprintf(stderr,
                "  adapter[%zu]: %zu/%zu targets (r=%d, alpha=%.4g, rslora=%s, user_scale=%.4g, eff_scale=%.4g)\n",
                ai,
                ad.applied_count(),
                ad.num_targets(),
                ad.r,
                static_cast<double>(ad.alpha),
                ad.use_rslora ? "true" : "false",
                static_cast<double>(ad.user_scale),
                static_cast<double>(ad.effective_scale));
        }
        has_lora_ = (active_lora_stack_->applied_count() > 0);
        active_lora_stack_.reset();
    }

    // 3. Load optional MTP-3 weights
    if (cfg_.has_mtp && eff_enable_mtp &&
        (st_.has_tensor("mtp_linear.weight") || st_.has_tensor("mtp_linear.trellis"))) {
        mtp_.loaded = true;
        mtp_.is_moe = cfg_.mtp_is_moe;
        mtp_.has_shortcut = cfg_.mtp_shortcut_moe && st_.has_tensor("mtp_layers.0.shortcut_moe_pre_norm.weight");
        if (st_.has_tensor("mtp_norm_e.weight")) mtp_.norm_e = upload_f32("mtp_norm_e.weight", size_t(H));
        if (st_.has_tensor("mtp_norm_h.weight")) mtp_.norm_h = upload_f32("mtp_norm_h.weight", size_t(H));
        mtp_.mtp_linear = upload_matrix_auto("mtp_linear", H, 2 * H, q_dsa_and_mtp_lin);
        mtp_.norm       = upload_f32("mtp_norm.weight", size_t(H));

        const std::string p = "mtp_layers.0.";
        mtp_.attn_norm = upload_f32(p + "attention_norm.weight", size_t(H));
        mtp_.wq = upload_matrix_auto(p + "attention.wq", dsa_q_dim, H, q_dsa_and_mtp_lin);
        mtp_.wk = upload_matrix_auto(p + "attention.wk", dsa_kv_dim, H, q_dsa_and_mtp_lin);
        mtp_.wv = upload_matrix_auto(p + "attention.wv", dsa_kv_dim, H, q_dsa_and_mtp_lin);
        mtp_.wo = upload_matrix_auto(p + "attention.wo", H, dsa_q_dim, q_dsa_and_mtp_lin);

        mtp_.idx_q_in_norm_w  = upload_f32(p + "attention.indexer.q_input_norm.weight", size_t(H));
        mtp_.idx_q_in_norm_b  = upload_f32(p + "attention.indexer.q_input_norm.bias", size_t(H));
        mtp_.idx_wq_b         = upload_matrix_auto(p + "attention.indexer.wq_b",
                                                   cfg_.mtp_dsa_n_heads * cfg_.mtp_dsa_head_dim, H, q_dsa_and_mtp_lin);
        mtp_.idx_wk           = upload_matrix_auto(p + "attention.indexer.wk", cfg_.mtp_dsa_head_dim, H, false);
        mtp_.idx_weights_proj = upload_matrix_auto(p + "attention.indexer.weights_proj", cfg_.mtp_dsa_n_heads, H, false);
        mtp_.idx_k_norm_w     = upload_f32(p + "attention.indexer.k_norm.weight", size_t(cfg_.mtp_dsa_head_dim));
        mtp_.idx_k_norm_b     = upload_f32(p + "attention.indexer.k_norm.bias", size_t(cfg_.mtp_dsa_head_dim));
        mtp_.ffn_norm         = upload_f32(p + "ffn_norm.weight", size_t(H));

        if (mtp_.is_moe) {
            if (mtp_.has_shortcut) {
                mtp_.shortcut_norm = upload_f32(p + "shortcut_moe_pre_norm.weight", size_t(H));
            }
            const std::string mtp_gate_pfx =
                (st_.has_tensor(p + "gate.weight") || st_.has_tensor(p + "gate.trellis"))
                    ? (p + "gate")
                    : (p + "feed_forward.gate");
            mtp_.num_experts = detect_gate_num_experts(mtp_gate_pfx, cfg_.moe_num_experts);
            mtp_.gate = upload_matrix_auto(mtp_gate_pfx, mtp_.num_experts, H, false);
            const std::string mtp_bias_key = st_.has_tensor(p + "router_biases")
                ? (p + "router_biases")
                : (p + "feed_forward.router_biases");
            if (st_.has_tensor(mtp_bias_key)) {
                mtp_.router_biases = upload_f32(mtp_bias_key, size_t(mtp_.num_experts));
                moe_router_biases_host[size_t(cfg_.num_moe_layers)] =
                    read_f32_host(mtp_bias_key, size_t(mtp_.num_experts));
            }
            mtp_.routed_down = upload_matrix_auto(p + "routed_expert_down_proj", cfg_.moe_latent_dim, H, false);
            mtp_.routed_norm = upload_f32(p + "routed_expert_norm.weight", size_t(cfg_.moe_latent_dim));
            mtp_.routed_up   = upload_matrix_auto(p + "routed_expert_up_proj", H, cfg_.moe_latent_dim, false);
            mtp_.shexp_w1    = upload_matrix_auto(p + "shared_experts.w1", sh_ff, H, q_ffn_and_shexp);
            mtp_.shexp_w2    = upload_matrix_auto(p + "shared_experts.w2", H, sh_ff, q_ffn_and_shexp);
            mtp_has_moe_experts =
                st_.has_tensor(p + "experts.0.w1.weight") ||
                st_.has_tensor(p + "experts.0.w1.trellis") ||
                st_.has_tensor(p + "feed_forward.experts.0.w1.weight") ||
                st_.has_tensor(p + "feed_forward.experts.0.w1.trellis") ||
                st_.has_tensor("model.mtp_layers.0.ffn.experts.w1_experts.0.trellis");
        } else {
            const std::string w1p = (st_.has_tensor(p + "ffn.ffn.w1.weight") || st_.has_tensor(p + "ffn.ffn.w1.trellis"))
                ? (p + "ffn.ffn.w1") : (p + "feed_forward.w1");
            const std::string w2p = (st_.has_tensor(p + "ffn.ffn.w2.weight") || st_.has_tensor(p + "ffn.ffn.w2.trellis"))
                ? (p + "ffn.ffn.w2") : (p + "feed_forward.w2");
            mtp_.dense_w1 = upload_matrix_auto(w1p, cfg_.hidden_dim, H, q_ffn_and_shexp);
            mtp_.dense_w2 = upload_matrix_auto(w2p, H, cfg_.hidden_dim, q_ffn_and_shexp);
        }
    }
    weights_end_off = arena_.used();
    } // end if (!mslot_hit)

    if (router_thermo_active_) {
        if (mslot_hit) {
            std::fprintf(stderr,
                "[nemochonk] router_thermo=ON path='%s' (restored folded weights from .mslot, payload=%zu B, 0.000 ms runtime overhead)\n",
                router_thermo_path.c_str(), router_thermo_overlay.payload_bytes());
        } else {
            std::fprintf(stderr,
                "[nemochonk] router_thermo=ON path='%s' layers_folded=%zu experts_folded=%zu gated=%zu payload=%zu B (0.000 ms runtime overhead)\n",
                router_thermo_path.c_str(),
                router_thermo_layers_folded_,
                router_thermo_experts_folded_,
                router_thermo_overlay.specialist_gated_count,
                router_thermo_overlay.payload_bytes());
        }
        std::fflush(stderr);
    }

    if (use_q4_trunk_) {
        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
        const double q4_gib = static_cast<double>(q4_trunk_vram_bytes_) / kGiB;
        const double mxfp8_gib = static_cast<double>(q4_trunk_mxfp8_equiv_bytes_) / kGiB;
        std::fprintf(stderr,
            "[NemoChonkQ4Trunk] Enabled: quantized %zu matrices (%.2f GiB vs %.2f GiB MXFP8)\n",
            q4_trunk_matrices_, q4_gib, mxfp8_gib);
        std::fflush(stderr);
    }

    // 4. Allocate Zero-Copy GDP State Ring & DSA FP8/K4V2 KV/Indexer Caches
    statetier_int8_ = nemochonk_statetier_int8_enabled();
    gdp_heads_total_ = cfg_.num_gdp_layers * V_H;
    gdp_state_elems_ = size_t(gdp_heads_total_) * size_t(DV) * size_t(DK);
    gdp_conv_elems_  = size_t(cfg_.num_gdp_layers) * size_t(gdp_c_dim) * size_t(cfg_.gdp_conv_state_len());
    gdp_state_q_bytes_ = gdp_state_elems_ * sizeof(int8_t);
    gdp_state_s_bytes_ = size_t(gdp_heads_total_) * size_t(DK) * sizeof(float);
    // Zero-Copy GDP State Ring: 1 contiguous ring sized to (verify_k_max_ + 1) when spec-verify enabled
    // Decoupled from mtp_draft_k_ so FastMTP can stay at K=3 while suffix/hybrid verifies up to verify_k_max_.
    // Advancing d_gdp_ring_slot_ eliminates the 30.19 MiB D2D rollback copy on every verify step!
    gdp_wy_shadow_active_ =
        opt_.enable_spec_verify &&
        gdp_wy_shadow_enabled() &&
        (verify_k_max_ + 1 <= kGdpWyShadowPrepLdsSafeMaxM) &&
        (QK_H == V_H) &&
        (DK == kGdpWyShadowDk) &&
        (DV == kGdpWyShadowDv) &&
        (R_HH == kGdpWyShadowR) &&
        (cfg_.gdp_conv_kernel_size == kGdpWyShadowConvK);
    gdp_wy_max_m_ = gdp_wy_shadow_active_ ? std::clamp(verify_k_max_ + 1, 2, kGdpWyShadowPrepLdsSafeMaxM) : 0;
    gdp_wy_host_committed_idx_ = 0;
    gdp_ring_slots_ = opt_.enable_spec_verify
        ? (gdp_wy_shadow_active_ ? kGdpWyShadowSlots : std::clamp(verify_k_max_ + 1, 2, MAX_SPEC_K + 1))
        : 1;
    if (max_batch_slots_ > 1) {
        gdp_ring_slots_ = std::max(gdp_ring_slots_, max_batch_slots_);
        HF_CUDA_CHECK(cudaHostAlloc(&h_batch_pkt_, sizeof(BatchDecodePacket), cudaHostAllocDefault));
        std::memset(h_batch_pkt_, 0, sizeof(BatchDecodePacket));
        HF_CUDA_CHECK(cudaMalloc(&d_batch_pkt_, sizeof(BatchDecodePacket)));
        HF_CUDA_CHECK(cudaMemsetAsync(d_batch_pkt_, 0, sizeof(BatchDecodePacket), stream_));
        std::memset(batch_slot_phase_, 0, sizeof(batch_slot_phase_));
    }
    gdp_ring_slot_  = 0;
    {
        const double slot_mib = double((gdp_state_elems_ + gdp_conv_elems_) * sizeof(float)) / (1024.0 * 1024.0);
        const double total_mib = slot_mib * double(gdp_ring_slots_);
        std::fprintf(stderr,
            "[nemochonk] spec capacity: mtp_draft_k=%d verify_k_max=%d gdp_ring_slots=%d (%.2f MiB/slot, total=%.2f MiB)%s%s\n",
            mtp_draft_k_, verify_k_max_, gdp_ring_slots_, slot_mib, total_mib,
            (verify_k_max_ > mtp_draft_k_) ? " [decoupled suffix-verify]" : "",
            gdp_wy_shadow_active_ ? " [Block-WY 2-slot shadow ON]" : "");
        std::fflush(stderr);
    }
    d_gdp_state_      = arena_.alloc_typed<float>(std::max<size_t>(1, size_t(gdp_ring_slots_) * gdp_state_elems_), "gdp_state_ring");
    d_gdp_conv_state_ = arena_.alloc_typed<float>(std::max<size_t>(1, size_t(gdp_ring_slots_) * gdp_conv_elems_), "gdp_conv_ring");
    d_gdp_ring_slot_  = arena_.alloc_typed<int32_t>(1, "gdp_ring_slot");
    if (gdp_wy_shadow_active_) {
        const GdpWyShadowLayerLayout wy_lay =
            compute_gdp_wy_shadow_layer_layout(gdp_wy_max_m_, V_H, DK, DV, R_HH);
        gdp_wy_layer_scratch_bytes_ = wy_lay.total_bytes;
        uint8_t* raw_wy = arena_.alloc_typed<uint8_t>(gdp_wy_layer_scratch_bytes_ + 256ULL, "gdp_wy_layer_scratch");
        const uintptr_t aligned_addr = (reinterpret_cast<uintptr_t>(raw_wy) + 255ULL) & ~uintptr_t(255ULL);
        d_gdp_wy_layer_scratch_ = reinterpret_cast<void*>(aligned_addr);

        gdp_wy_commit_layout_ = compute_gdp_wy_shadow_commit_cache_layout(
            gdp_wy_max_m_, cfg_.num_gdp_layers, V_H, DK, DV, R_HH);
        d_gdp_wy_commit_cache_ = arena_.alloc_typed<uint8_t>(
            std::max<size_t>(1, gdp_wy_commit_layout_.total_bytes), "gdp_wy_commit_cache");

        const size_t qkv_hist_layer_bytes = gdp_wy_align256(size_t(gdp_wy_max_m_) * size_t(gdp_c_dim) * sizeof(float));
        gdp_wy_qkv_raw_stride_elems_ = qkv_hist_layer_bytes / sizeof(float);
        d_gdp_wy_qkv_raw_hist_ = arena_.alloc_typed<float>(
            std::max<size_t>(1, size_t(cfg_.num_gdp_layers) * gdp_wy_qkv_raw_stride_elems_), "gdp_wy_qkv_raw_hist");

        d_gdp_wy_committed_idx_ = arena_.alloc_typed<int32_t>(1, "gdp_wy_committed_idx");
        d_gdp_wy_old_idx_       = arena_.alloc_typed<int32_t>(1, "gdp_wy_old_idx");
        d_gdp_wy_accept_count_  = arena_.alloc_typed<int32_t>(1, "gdp_wy_accept_count");
        HF_CUDA_CHECK(cudaMemsetAsync(d_gdp_wy_committed_idx_, 0, sizeof(int32_t), stream_));
        HF_CUDA_CHECK(cudaMemsetAsync(d_gdp_wy_old_idx_, 0, sizeof(int32_t), stream_));
        HF_CUDA_CHECK(cudaMemsetAsync(d_gdp_wy_accept_count_, 0, sizeof(int32_t), stream_));
        const double wy_mib = double(gdp_wy_layer_scratch_bytes_) / (1024.0 * 1024.0);
        const double cc_mib = double(gdp_wy_commit_layout_.total_bytes +
                                     size_t(cfg_.num_gdp_layers) * qkv_hist_layer_bytes) / (1024.0 * 1024.0);
        std::fprintf(stderr,
            "[nemochonk] Block-WY GDP-H3 2-slot shadow: max_m=%d wy_scratch_1L=%.2f MiB commit_cache_32L=%.2f MiB\n",
            gdp_wy_max_m_, wy_mib, cc_mib);
        std::fflush(stderr);
    }
    if (statetier_int8_ && gdp_state_elems_ > 0) {
        d_gdp_state_q_ = arena_.alloc_typed<int8_t>(gdp_state_elems_, "gdp_state_q");
        d_gdp_state_s_ = arena_.alloc_typed<float>(size_t(gdp_heads_total_) * size_t(DK), "gdp_state_s");
    }

    kv_mode_ = resolve_kv_mode(opt.kv_cache_mode, max_seq_len_);
    const bool want_pageable_8m_early =
        (max_seq_len_ > 1048576) && resolve_bool_env("NEFON_LONGCTX_PAGEABLE_8M", false);
    {
        // W14-4: Auto-enable EDEN-unbiased K4V2 under 4M/8M unpinned DDR5 so W14-1 AVX-512
        // sparse MQA matches the GPU quant-store kernel bit-for-bit (0 B extra, 0.767 ms @ 8M).
        const bool want_eden_kv = resolve_bool_env("NEFON_KV_EDEN_UNBIASED", want_pageable_8m_early);
        kv_eden_unbiased_ = want_eden_kv && (kv_mode_ == NemoChonkKvMode::K4V2) && (cfg_.head_dim == 256);
        if (kv_eden_unbiased_) {
            std::fprintf(stderr,
                "[nemochonk] NEFON_KV_EDEN_UNBIASED ACTIVE: WHT-256 Max-1960 Lloyd-Max + unbiased scale in 240 B/tok K4V2 slot (0 B extra%s)\n",
                want_pageable_8m_early ? ", auto-ON for 4M/8M unpinned DDR5" : "");
            std::fflush(stderr);
        } else if (want_eden_kv) {
            std::fprintf(stderr,
                "[nemochonk] NEFON_KV_EDEN_UNBIASED=1 ignored (requires kv_mode=k4v2 and head_dim=256; got kv_mode=%d head_dim=%d)\n",
                static_cast<int>(kv_mode_), cfg_.head_dim);
            std::fflush(stderr);
        }
    }
    const bool auto_long_ctx =
        (checkpoint_has_exl3 && (max_seq_len_ >= 131072)) || (max_seq_len_ > 262144);
    dsa_kv_is_host_ = resolve_auto_bool_env("NEFON_NEMOCHONK_KV_HOST", opt.dsa_kv_host, auto_long_ctx);
    const bool idx_d_is_128 = (cfg_.dsa_head_dim == 128) && (!mtp_.loaded || cfg_.mtp_dsa_head_dim == 128);
    idx_int4_ = idx_d_is_128 && resolve_auto_bool_env("NEFON_NEMOCHONK_IDX_INT4", false, auto_long_ctx);
    dsa_idx_is_host_ = resolve_dsa_idx_host_policy(max_seq_len_, hf::env::get("NEFON_NEMOCHONK_IDX_HOST"));

    dsa_kv_row_bytes_ = (kv_mode_ == NemoChonkKvMode::K4V2)
        ? dsa_kv_row_bytes_k4v2(cfg_.head_dim)
        : dsa_kv_row_bytes(cfg_.head_dim);
    dsa_idx_k_row_bytes_ = idx_int4_
        ? dsa_idx_k_row_bytes_i4(cfg_.dsa_head_dim)
        : dsa_idx_k_row_bytes(cfg_.dsa_head_dim);
    mtp_idx_k_row_bytes_ = idx_int4_
        ? dsa_idx_k_row_bytes_i4(cfg_.mtp_dsa_head_dim)
        : dsa_idx_k_row_bytes(cfg_.mtp_dsa_head_dim);
    kv_row_cap_ = (max_batch_slots_ > 1)
        ? (max_seq_len_ + max_batch_slots_ * slot_suffix_cap_)
        : max_seq_len_;
    dsa_kv_layer_bytes_    = size_t(kv_row_cap_) * dsa_kv_row_bytes_;
    dsa_idx_k_layer_bytes_ = size_t(kv_row_cap_) * dsa_idx_k_row_bytes_;
    if (max_batch_slots_ > 1) {
        const double suf_kv_mib =
            double(size_t(cfg_.num_dsa_layers) * size_t(max_batch_slots_ * slot_suffix_cap_) * dsa_kv_row_bytes_) /
            (1024.0 * 1024.0);
        const double suf_idx_mib =
            double(size_t(num_indexer_layers_) * size_t(max_batch_slots_ * slot_suffix_cap_) * dsa_idx_k_row_bytes_) /
            (1024.0 * 1024.0);
        std::fprintf(stderr,
            "[nemochonk] batching: max_batch_slots=%d suffix_cap=%d kv_row_cap=%d gdp_ring_slots=%d (+%.2f MiB KV + %.2f MiB idx suffix)\n",
            max_batch_slots_, slot_suffix_cap_, kv_row_cap_, gdp_ring_slots_, suf_kv_mib, suf_idx_mib);
        std::fflush(stderr);
    }

    // R12-2 Pre-Flight 4M/8M Pageable Router (NEFON_LONGCTX_PAGEABLE_8M=0/1)
    const size_t dsa_kv_bytes_req = std::max<size_t>(1, size_t(cfg_.num_dsa_layers) * dsa_kv_layer_bytes_);
    const size_t dsa_idx_bytes_req = std::max<size_t>(1, size_t(num_indexer_layers_) * dsa_idx_k_layer_bytes_);
    const size_t planned_pinned_bytes =
        (dsa_kv_is_host_ ? dsa_kv_bytes_req : 0ULL) +
        (dsa_idx_is_host_ ? dsa_idx_bytes_req : 0ULL);
    const bool want_pageable_8m = resolve_bool_env("NEFON_LONGCTX_PAGEABLE_8M", false);
    longctx_pageable_8m_active_ = false;
    pageable_kv_stage_bytes_ = 0;
    pageable_idx_stage_bytes_ = 0;

    if (max_seq_len_ > 1048576 && want_pageable_8m) {
        // W14-4: REAL unpinned mmap+THP DDR5 allocation (0.00 GiB pinned!) + small pinned
        // bounce buffers (<= 32 MiB total << 6.00 GiB WSL2 d3dkmthk zero-copy cap).
        longctx_pageable_8m_active_ = true;
        constexpr size_t kMaxBounceBytesPerPool = 16ULL * 1024ULL * 1024ULL; // 16 MiB KV + 16 MiB idx = 32 MiB max
        constexpr size_t kPageAlign = 4096ULL;
        const auto align_up_page = [](size_t n) noexcept -> size_t {
            return (n + kPageAlign - 1ULL) & ~(kPageAlign - 1ULL);
        };

        if (dsa_kv_is_host_) {
            h_dsa_kv_pageable_ = alloc_unpinned_ddr5_thp(dsa_kv_bytes_req);
            if (!h_dsa_kv_pageable_) {
                throw std::runtime_error("NemoChonkEngine: failed to mmap unpinned DDR5 pool for DSA KV cache");
            }
            dsa_kv_pageable_bytes_ = dsa_kv_bytes_req;
            const size_t min_kv_rows = std::max<size_t>(
                static_cast<size_t>(std::max(max_chunk_, 512)),
                static_cast<size_t>(std::max(cfg_.dsa_topk, 2048)));
            const size_t desired_kv_bounce = std::max<size_t>(
                min_kv_rows * dsa_kv_row_bytes_,
                std::min<size_t>(dsa_kv_layer_bytes_, kMaxBounceBytesPerPool));
            pageable_kv_bounce_bytes_ = align_up_page(std::min<size_t>(desired_kv_bounce, kMaxBounceBytesPerPool));
            if (pageable_kv_bounce_bytes_ < std::max<size_t>(1, dsa_kv_row_bytes_)) {
                pageable_kv_bounce_bytes_ = align_up_page(dsa_kv_row_bytes_);
            }
            pageable_kv_bounce_rows_ = static_cast<int>(
                std::max<size_t>(1, pageable_kv_bounce_bytes_ / std::max<size_t>(1, dsa_kv_row_bytes_)));
            HF_CUDA_CHECK(cudaHostAlloc(&h_pageable_kv_bounce_, pageable_kv_bounce_bytes_, cudaHostAllocMapped));
            std::memset(h_pageable_kv_bounce_, 0, pageable_kv_bounce_bytes_);
            void* d_bounce = nullptr;
            HF_CUDA_CHECK(cudaHostGetDevicePointer(&d_bounce, h_pageable_kv_bounce_, 0));
            d_pageable_kv_bounce_ = static_cast<uint8_t*>(d_bounce);
            pageable_kv_stage_bytes_ = pageable_kv_bounce_bytes_;
            // Never expose the unpinned pointer or bounce buffer as d_dsa_kv_cache_ / h_dsa_kv_cache_.
            h_dsa_kv_cache_ = nullptr;
            d_dsa_kv_cache_ = nullptr;
        } else {
            d_dsa_kv_cache_ = arena_.alloc_typed<uint8_t>(dsa_kv_bytes_req, "dsa_kv_cache");
        }

        if (dsa_idx_is_host_) {
            h_dsa_idx_k_pageable_ = alloc_unpinned_ddr5_thp(dsa_idx_bytes_req);
            if (!h_dsa_idx_k_pageable_) {
                throw std::runtime_error("NemoChonkEngine: failed to mmap unpinned DDR5 pool for DSA idx K cache");
            }
            dsa_idx_k_pageable_bytes_ = dsa_idx_bytes_req;
            const size_t min_idx_rows = std::max<size_t>(
                static_cast<size_t>(std::max(max_chunk_, 512)),
                static_cast<size_t>(std::max(cfg_.dsa_topk, 2048)));
            const size_t desired_idx_bounce = std::max<size_t>(
                min_idx_rows * dsa_idx_k_row_bytes_,
                std::min<size_t>(dsa_idx_k_layer_bytes_, kMaxBounceBytesPerPool));
            pageable_idx_bounce_bytes_ = align_up_page(std::min<size_t>(desired_idx_bounce, kMaxBounceBytesPerPool));
            if (pageable_idx_bounce_bytes_ < std::max<size_t>(1, dsa_idx_k_row_bytes_)) {
                pageable_idx_bounce_bytes_ = align_up_page(dsa_idx_k_row_bytes_);
            }
            pageable_idx_bounce_rows_ = static_cast<int>(
                std::max<size_t>(1, pageable_idx_bounce_bytes_ / std::max<size_t>(1, dsa_idx_k_row_bytes_)));
            HF_CUDA_CHECK(cudaHostAlloc(&h_pageable_idx_bounce_, pageable_idx_bounce_bytes_, cudaHostAllocMapped));
            std::memset(h_pageable_idx_bounce_, 0, pageable_idx_bounce_bytes_);
            void* d_bounce = nullptr;
            HF_CUDA_CHECK(cudaHostGetDevicePointer(&d_bounce, h_pageable_idx_bounce_, 0));
            d_pageable_idx_bounce_ = static_cast<uint8_t*>(d_bounce);
            pageable_idx_stage_bytes_ = pageable_idx_bounce_bytes_;
            // W18-4B: Per-layer persistent pinned bounce slices (8 layers x 8 MiB = 64 MiB max,
            // 116,508 i4 rows/layer) so decode appends only M new rows instead of memcpy'ing 0..total_pos.
            if (num_indexer_layers_ > 0 && dsa_idx_k_row_bytes_ > 0) {
                constexpr size_t kPerLayerIdxBounceMaxBytes = 8ULL * 1024ULL * 1024ULL;
                constexpr size_t kTotalIdxBounceMaxBytes = 64ULL * 1024ULL * 1024ULL;
                const size_t per_layer_cap = std::min<size_t>(
                    kPerLayerIdxBounceMaxBytes,
                    kTotalIdxBounceMaxBytes / static_cast<size_t>(num_indexer_layers_));
                size_t per_layer_bytes = std::min<size_t>(dsa_idx_k_layer_bytes_, per_layer_cap);
                if (per_layer_bytes >= kPageAlign) {
                    per_layer_bytes &= ~(kPageAlign - 1ULL);
                } else {
                    per_layer_bytes = align_up_page(std::max<size_t>(dsa_idx_k_row_bytes_, 1ULL));
                }
                const size_t total_layer_bounce_bytes =
                    static_cast<size_t>(num_indexer_layers_) * per_layer_bytes;
                if (per_layer_bytes >= dsa_idx_k_row_bytes_ &&
                    total_layer_bounce_bytes <= kTotalIdxBounceMaxBytes) {
                    if (!cpu_mqa_state_) cpu_mqa_state_ = std::make_unique<CpuMqaState>();
                    cpu_mqa_state_->release_idx_layer_bounces();
                    HF_CUDA_CHECK(cudaHostAlloc(
                        &cpu_mqa_state_->h_idx_layer_bounces,
                        total_layer_bounce_bytes,
                        cudaHostAllocMapped));
                    std::memset(cpu_mqa_state_->h_idx_layer_bounces, 0, total_layer_bounce_bytes);
                    void* d_layer_bounces = nullptr;
                    HF_CUDA_CHECK(cudaHostGetDevicePointer(
                        &d_layer_bounces, cpu_mqa_state_->h_idx_layer_bounces, 0));
                    cpu_mqa_state_->d_idx_layer_bounces = static_cast<uint8_t*>(d_layer_bounces);
                    cpu_mqa_state_->idx_bounce_per_layer_bytes = per_layer_bytes;
                    cpu_mqa_state_->idx_bounce_per_layer_rows = static_cast<int>(
                        std::min<size_t>(
                            static_cast<size_t>(std::numeric_limits<int>::max()),
                            per_layer_bytes / dsa_idx_k_row_bytes_));
                    cpu_mqa_state_->idx_bounce_num_layers = num_indexer_layers_;
                    cpu_mqa_state_->pageable_idx_bounce_valid_rows_.assign(
                        static_cast<size_t>(num_indexer_layers_), 0);
                }
            }
            h_dsa_idx_k_cache_ = nullptr;
            d_dsa_idx_k_cache_ = nullptr;
        } else {
            d_dsa_idx_k_cache_ = arena_.alloc_typed<uint8_t>(dsa_idx_bytes_req, "dsa_idx_k_cache");
        }

        const size_t total_idx_layer_bounce =
            cpu_mqa_state_ ? cpu_mqa_state_->total_idx_layer_bounce_bytes() : 0ULL;
        const size_t total_pinned_bounce =
            pageable_kv_bounce_bytes_ + pageable_idx_bounce_bytes_ + total_idx_layer_bounce;
        const size_t total_ddr5_bytes = dsa_kv_pageable_bytes_ + dsa_idx_k_pageable_bytes_;
        std::fprintf(stderr,
            "[nemochonk] 4M/8M Pageable Router: max_seq=%d pinned_bounce=%.1f MiB (idx_layer_slices=%d x %.1f MiB, %d rows/L, <= 1024 MiB << %zu MiB) ddr5=%.2f GiB (unpinned mmap+THP)\n",
            max_seq_len_,
            double(total_pinned_bounce) / (1024.0 * 1024.0),
            cpu_mqa_state_ ? cpu_mqa_state_->idx_bounce_num_layers : 0,
            cpu_mqa_state_ ? (double(cpu_mqa_state_->idx_bounce_per_layer_bytes) / (1024.0 * 1024.0)) : 0.0,
            cpu_mqa_state_ ? cpu_mqa_state_->idx_bounce_per_layer_rows : 0,
            kWsl2ZeroCopyCapBytes >> 20,
            double(total_ddr5_bytes) / (1024.0 * 1024.0 * 1024.0));
        std::fflush(stderr);
    } else {
        if (planned_pinned_bytes > kWsl2ZeroCopyCapBytes) {
            std::fprintf(stderr,
                "[nemochonk] WARNING: planned pinned host alloc (%zu MiB) exceeds WSL2 zero-copy cap (%zu MiB); "
                "for max_seq > 1M set NEFON_LONGCTX_PAGEABLE_8M=1\n",
                planned_pinned_bytes >> 20,
                kWsl2ZeroCopyCapBytes >> 20);
            std::fflush(stderr);
        }
        if (dsa_kv_is_host_) {
            const size_t dsa_kv_bytes = dsa_kv_bytes_req;
            HF_CUDA_CHECK(cudaHostAlloc(&h_dsa_kv_cache_, dsa_kv_bytes, cudaHostAllocMapped));
            std::memset(h_dsa_kv_cache_, 0, dsa_kv_bytes);
            void* d_ptr = nullptr;
            HF_CUDA_CHECK(cudaHostGetDevicePointer(&d_ptr, h_dsa_kv_cache_, 0));
            d_dsa_kv_cache_ = static_cast<uint8_t*>(d_ptr);
        } else {
            d_dsa_kv_cache_ = arena_.alloc_typed<uint8_t>(dsa_kv_bytes_req, "dsa_kv_cache");
        }
        if (dsa_idx_is_host_) {
            const size_t dsa_idx_bytes = dsa_idx_bytes_req;
            HF_CUDA_CHECK(cudaHostAlloc(&h_dsa_idx_k_cache_, dsa_idx_bytes, cudaHostAllocMapped));
            std::memset(h_dsa_idx_k_cache_, 0, dsa_idx_bytes);
            void* d_idx_ptr = nullptr;
            HF_CUDA_CHECK(cudaHostGetDevicePointer(&d_idx_ptr, h_dsa_idx_k_cache_, 0));
            d_dsa_idx_k_cache_ = static_cast<uint8_t*>(d_idx_ptr);
        } else {
            d_dsa_idx_k_cache_ = arena_.alloc_typed<uint8_t>(dsa_idx_bytes_req, "dsa_idx_k_cache");
        }
    }

    if (pb64_env_enabled &&
        num_indexer_layers_ > 0 &&
        cfg_.dsa_head_dim == page_balsa64::kHeadDim &&
        cfg_.dsa_n_heads == page_balsa64::kHeads) {
        page_balsa64_active_ = true;
        pb64_prune_consumer_ready_ = true; // Stage-2 active-page scorer + exact radix top-K consumer wired (opt-in NEFON_DSA_PAGE_BALSA64=1)
        pb64_num_layers_ = num_indexer_layers_;
        pb64_max_pages_ = static_cast<int>(page_balsa64::page_balsa64_num_pages(static_cast<size_t>(max_seq_len_)));
        const size_t pb64_entries = size_t(pb64_num_layers_) * size_t(pb64_max_pages_);
        d_pb64_pages_ = arena_.alloc_typed<page_balsa64::PageBalsa64Entry>(
            std::max<size_t>(1, pb64_entries), "page_balsa64_pages");
        d_pb64_active_pages_ = arena_.alloc_typed<int32_t>(
            std::max<size_t>(1, size_t(pb64_max_pages_)), "page_balsa64_active_pages");
        d_pb64_active_count_ = arena_.alloc_typed<int32_t>(1, "page_balsa64_active_count");
        d_pb64_overflow_flag_ = arena_.alloc_typed<int32_t>(1, "page_balsa64_overflow_flag");
        d_pb64_warm_tau_ = arena_.alloc_typed<float>(size_t(verify_buf_rows_), "page_balsa64_warm_tau");
        d_pb64_tau_active_ = arena_.alloc_typed<int32_t>(size_t(verify_buf_rows_), "page_balsa64_tau_active");
        const size_t pb64_prev_topk_elems =
            size_t(verify_buf_rows_) * size_t(std::max<int>(1, cfg_.dsa_topk));
        d_pb64_prev_topk_ = arena_.alloc_typed<int32_t>(pb64_prev_topk_elems, "page_balsa64_prev_topk");
        d_pb64_prev_counts_ = arena_.alloc_typed<int32_t>(size_t(verify_buf_rows_), "page_balsa64_prev_counts");
        HF_CUDA_CHECK(cudaMemsetAsync(d_pb64_pages_, 0, pb64_entries * sizeof(page_balsa64::PageBalsa64Entry), stream_));
        HF_CUDA_CHECK(cudaMemsetAsync(d_pb64_active_count_, 0, sizeof(int32_t), stream_));
        HF_CUDA_CHECK(cudaMemsetAsync(d_pb64_overflow_flag_, 0, sizeof(int32_t), stream_));
        HF_CUDA_CHECK(cudaMemsetAsync(d_pb64_warm_tau_, 0, size_t(verify_buf_rows_) * sizeof(float), stream_));
        HF_CUDA_CHECK(cudaMemsetAsync(d_pb64_tau_active_, 0, size_t(verify_buf_rows_) * sizeof(int32_t), stream_));
        HF_CUDA_CHECK(cudaMemsetAsync(d_pb64_prev_topk_, 0, pb64_prev_topk_elems * sizeof(int32_t), stream_));
        HF_CUDA_CHECK(cudaMemsetAsync(d_pb64_prev_counts_, 0, size_t(verify_buf_rows_) * sizeof(int32_t), stream_));
        const double pb64_mib =
            double(page_balsa64::page_balsa64_vram_bytes(static_cast<size_t>(max_seq_len_), pb64_num_layers_)) /
            (1024.0 * 1024.0);
        const double pb64_prev_kib =
            double((pb64_prev_topk_elems + size_t(verify_buf_rows_)) * sizeof(int32_t)) / 1024.0;
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
        const longctx4m::LongCtx4MConfig lc_cfg = longctx4m::load_longctx_4m_config_from_env();
        longctx4m::LongCtx4MBudgetRequest lc_req{};
        lc_req.max_seq_len = static_cast<size_t>(max_seq_len_);
        lc_req.max_spec_k = verify_k_max_;
        lc_req.max_chunk = max_chunk_;
        lc_req.bf16_fused = dsa_idx_bf16_fused_;
        const longctx4m::LongCtx4MBudgetPlan lc_plan = longctx4m::compute_longctx_4m_budget(lc_req, lc_cfg);
        std::fprintf(stderr,
            "[nemochonk] Page-BALSA-64 ON: max_seq=%d pages/L=%d layers=%d vram=%.2f MiB (+%.1f KiB prev_topk, LongCtx4M backing=%s, k4v2_9L=%.2f GiB)\n",
            max_seq_len_, pb64_max_pages_, pb64_num_layers_, pb64_mib, pb64_prev_kib,
            longctx4m::kv_backing_mode_name(lc_plan.kv_backing_mode),
            double(lc_plan.k4v2_9l_host_bytes) / (1024.0 * 1024.0 * 1024.0));
        std::fflush(stderr);
#else
        (void)pb64_mib;
        (void)pb64_prev_kib;
#endif
    }

    if (mtp_.loaded) {
        if (const char* dig_env = hf::env::get("NEFON_MTP_DIG_WINDOW"); dig_env && dig_env[0] != '\0') {
            char* endp = nullptr;
            const long long v = std::strtoll(dig_env, &endp, 10);
            if (endp != dig_env && *endp == '\0' && v > 0) {
                mtp_dig_window_ = static_cast<int>(std::clamp<long long>(v, 256, 65536));
            } else {
                mtp_dig_window_ = longctx_pageable_8m_active_ ? 2048 : 0;
            }
        } else {
            // R12-2: auto-enable DIG-MTP=2048 (-72 MiB VRAM + 480 KiB MTP KV ring) under 4M/8M pageable router.
            mtp_dig_window_ = longctx_pageable_8m_active_ ? 2048 : 0;
        }
        mtp_idx_cap_ = (mtp_dig_window_ > 0 && mtp_dig_window_ < max_seq_len_)
            ? mtp_dig_window_
            : max_seq_len_;
        mtp_kv_cap_ = dig_mtp_active() ? mtp_idx_cap_ : max_seq_len_;
        const size_t mtp_kv_bytes = std::max<size_t>(1, size_t(mtp_kv_cap_) * dsa_kv_row_bytes_);
        if (dsa_kv_is_host_ && !mtp_kv_is_ring()) {
            HF_CUDA_CHECK(cudaHostAlloc(&h_mtp_kv_cache_, mtp_kv_bytes, cudaHostAllocMapped));
            std::memset(h_mtp_kv_cache_, 0, mtp_kv_bytes);
            void* d_ptr = nullptr;
            HF_CUDA_CHECK(cudaHostGetDevicePointer(&d_ptr, h_mtp_kv_cache_, 0));
            d_mtp_kv_cache_ = static_cast<uint8_t*>(d_ptr);
        } else {
            d_mtp_kv_cache_ = arena_.alloc_typed<uint8_t>(mtp_kv_bytes, "mtp_kv_cache");
            if (mtp_kv_is_ring()) {
                HF_CUDA_CHECK(cudaMemsetAsync(d_mtp_kv_cache_, 0, mtp_kv_bytes, stream_));
            }
        }
        if (dsa_idx_is_host_) {
            const size_t mtp_idx_bytes = std::max<size_t>(1, size_t(mtp_idx_cap_) * mtp_idx_k_row_bytes_);
            HF_CUDA_CHECK(cudaHostAlloc(&h_mtp_idx_k_cache_, mtp_idx_bytes, cudaHostAllocMapped));
            std::memset(h_mtp_idx_k_cache_, 0, mtp_idx_bytes);
            void* d_mtp_idx_ptr = nullptr;
            HF_CUDA_CHECK(cudaHostGetDevicePointer(&d_mtp_idx_ptr, h_mtp_idx_k_cache_, 0));
            d_mtp_idx_k_cache_ = static_cast<uint8_t*>(d_mtp_idx_ptr);
        } else {
            d_mtp_idx_k_cache_ = arena_.alloc_typed<uint8_t>(size_t(mtp_idx_cap_) * mtp_idx_k_row_bytes_, "mtp_idx_k_cache");
        }
        if (dig_mtp_active()) {
            d_mtp_idx_pos_ = arena_.alloc_typed<int32_t>(size_t(MAX_SPEC_K + 2), "mtp_idx_pos");
            const double dig_idx_saved_mib =
                double(size_t(max_seq_len_ - mtp_idx_cap_) * mtp_idx_k_row_bytes_) / (1024.0 * 1024.0);
            const double dig_kv_saved_mib =
                double(size_t(max_seq_len_ - mtp_kv_cap_) * dsa_kv_row_bytes_) / (1024.0 * 1024.0);
            std::fprintf(stderr,
                "[nemochonk] DIG-MTP window=%d active: MTP idx cap %d->%d (saved %.2f MiB %s), MTP KV ring cap %d->%d (%.1f KiB VRAM, saved %.2f MiB %s)\n",
                mtp_dig_window_, max_seq_len_, mtp_idx_cap_, dig_idx_saved_mib,
                dsa_idx_is_host_ ? "pinned" : "VRAM",
                max_seq_len_, mtp_kv_cap_, double(mtp_kv_bytes) / 1024.0, dig_kv_saved_mib,
                dsa_kv_is_host_ ? "pinned" : "VRAM");
            std::fflush(stderr);
        }
        d_last_trunk_hidden_ = arena_.alloc_typed<float>(size_t(H), "last_trunk_hidden");
        d_mtp_hidden_        = arena_.alloc_typed<float>(size_t(H), "mtp_hidden");
        d_mtp_x_             = arena_.alloc_typed<float>(size_t(H), "mtp_x");
        d_mtp_res_           = arena_.alloc_typed<float>(size_t(H), "mtp_res");
        d_mtp_normed_        = arena_.alloc_typed<float>(size_t(H), "mtp_normed");
        d_mtp_sc_in_         = arena_.alloc_typed<float>(size_t(H), "mtp_sc_in");
        if (opt_.enable_spec_verify) {
            d_verify_hiddens_ = arena_.alloc_typed<float>(size_t(verify_buf_rows_) * size_t(H), "verify_hiddens");
        }
    }

    if (dsa_kv_is_host_ || idx_int4_ || dsa_idx_is_host_) {
        const size_t mtp_kv_host_bytes = (mtp_.loaded && !mtp_kv_is_ring())
            ? (size_t(mtp_kv_cap_) * dsa_kv_row_bytes_)
            : 0ULL;
        const size_t kv_host_bytes =
            size_t(cfg_.num_dsa_layers) * dsa_kv_layer_bytes_ + mtp_kv_host_bytes;
        const double kv_saved_mib = dsa_kv_is_host_
            ? (double(kv_host_bytes) / (1024.0 * 1024.0))
            : 0.0;
        const size_t fp8_idx_bytes =
            size_t(num_indexer_layers_) * size_t(max_seq_len_) * dsa_idx_k_row_bytes(cfg_.dsa_head_dim) +
            (mtp_.loaded ? size_t(max_seq_len_) * dsa_idx_k_row_bytes(cfg_.mtp_dsa_head_dim) : 0ULL);
        const size_t cur_idx_bytes =
            size_t(num_indexer_layers_) * dsa_idx_k_layer_bytes_ +
            (mtp_.loaded ? size_t(mtp_idx_cap_) * mtp_idx_k_row_bytes_ : 0ULL);
        const double idx_saved_mib = (idx_int4_ || dig_mtp_active())
            ? (double(fp8_idx_bytes - cur_idx_bytes) / (1024.0 * 1024.0))
            : 0.0;
        const double mtp_kv_saved_mib = (mtp_.loaded && mtp_kv_is_ring())
            ? (double(size_t(max_seq_len_ - mtp_kv_cap_) * dsa_kv_row_bytes_) / (1024.0 * 1024.0))
            : 0.0;
        std::fprintf(stderr,
            "[nemochonk] Phase-4A long-context VRAM opt (max_seq=%d): kv_host=%s (-%.1f MiB VRAM), idx_int4=%s (-%.1f MiB vs linear FP8, %zu B/row, mtp_idx_cap=%d, mtp_kv_cap=%d [-%.2f MiB MTP KV])\n",
            max_seq_len_,
            dsa_kv_is_host_ ? "ON (zero-copy mapped pinned host RAM)" : "OFF",
            kv_saved_mib,
            idx_int4_ ? "ON (WHT-128 INT4)" : "OFF (FP8)",
            idx_saved_mib,
            dsa_idx_k_row_bytes_,
            mtp_.loaded ? mtp_idx_cap_ : 0,
            mtp_.loaded ? mtp_kv_cap_ : 0,
            mtp_kv_saved_mib);
        std::fflush(stderr);
    }

    if (dsa_idx_is_host_) {
        if (longctx_pageable_8m_active_) {
            const size_t mtp_pinned_bytes =
                (mtp_.loaded && dsa_kv_is_host_ && !mtp_kv_is_ring() ? size_t(mtp_kv_cap_) * dsa_kv_row_bytes_ : 0ULL) +
                (mtp_.loaded ? size_t(mtp_idx_cap_) * mtp_idx_k_row_bytes_ : 0ULL);
            const size_t total_idx_layer_bounce =
                cpu_mqa_state_ ? cpu_mqa_state_->total_idx_layer_bounce_bytes() : 0ULL;
            const size_t actual_pinned =
                pageable_kv_bounce_bytes_ + pageable_idx_bounce_bytes_ + total_idx_layer_bounce + mtp_pinned_bytes;
            std::fprintf(stderr,
                "[nemochonk] NEFON_NEMOCHONK_IDX_HOST=ON (4M/8M unpinned DDR5): idx_k=%.2f GiB mmap+THP, actual_pinned=%.1f MiB, fits_wsl2_cap=%s\n",
                double(dsa_idx_k_pageable_bytes_) / (1024.0 * 1024.0 * 1024.0),
                double(actual_pinned) / (1024.0 * 1024.0),
                (actual_pinned <= kWsl2ZeroCopyCapBytes) ? "yes" : "NO");
            if (actual_pinned > kWsl2ZeroCopyCapBytes) {
                std::fprintf(stderr,
                    "[nemochonk] WARNING: pinned host budget exceeds WSL2 zero-copy cap (%.2f GiB)\n",
                    double(kWsl2ZeroCopyCapBytes) / (1024.0 * 1024.0 * 1024.0));
            }
            std::fflush(stderr);
        } else {
            const LongCtxMemoryBudget budget = compute_longctx_memory_budget_dig(
                max_seq_len_, cfg_.num_dsa_layers, num_indexer_layers_, mtp_.loaded,
                dsa_kv_row_bytes_, dsa_idx_k_row_bytes_, mtp_idx_k_row_bytes_,
                dsa_kv_is_host_, dsa_idx_is_host_,
                mtp_kv_cap_, mtp_idx_cap_, /*mtp_kv_in_vram=*/mtp_kv_is_ring());
            std::fprintf(stderr,
                "[nemochonk] NEFON_NEMOCHONK_IDX_HOST=ON: DSA+MTP indexer K cache in zero-copy pinned host RAM (vram=%zu MiB, host_pinned=%zu MiB, fits_wsl2_cap=%s)\n",
                budget.vram_bytes >> 20, budget.host_pinned_bytes >> 20,
                budget.fits_wsl2_zero_copy_cap ? "yes" : "NO");
            if (!budget.fits_wsl2_zero_copy_cap) {
                std::fprintf(stderr,
                    "[nemochonk] WARNING: pinned host budget exceeds WSL2 zero-copy cap (%.2f GiB)\n",
                    double(kWsl2ZeroCopyCapBytes) / (1024.0 * 1024.0 * 1024.0));
            }
            std::fflush(stderr);
        }
    }

    // Wire A / W14-4: Ryzen 7950X3D AVX-512 0-FN SID-Cache CPU Co-Processor Indexer
    // (opt-in when NEFON_LONGCTX_PAGEABLE_8M=0; auto-ON over unpinned mmap DDR5 when =1).
    {
        const bool env_avx512 = resolve_bool_env("NEFON_DSA_IDX_CPU_AVX512", longctx_pageable_8m_active_);
        dsa_idx_cpu_threads_ = std::clamp(resolve_int_env("NEFON_DSA_IDX_CPU_THREADS", 16), 1, 128);
        const int default_min_pos = longctx_pageable_8m_active_
            ? std::max(256, cfg_.dsa_topk + 1)
            : 131072;
        dsa_idx_cpu_min_pos_ = std::max(256, resolve_int_env("NEFON_DSA_IDX_CPU_MIN_POS", default_min_pos));
        uint8_t* const active_idx_host_ptr =
            h_dsa_idx_k_pageable_ ? h_dsa_idx_k_pageable_ : h_dsa_idx_k_cache_;
        const bool can_avx512 =
            env_avx512 &&
            dsa_idx_is_host_ &&
            idx_int4_ &&
            active_idx_host_ptr != nullptr &&
            num_indexer_layers_ > 0 &&
            cfg_.dsa_n_heads == avx512_idx::kNumHeads &&
            cfg_.dsa_head_dim == avx512_idx::kHeadDim &&
            dsa_idx_k_row_bytes_ == static_cast<size_t>(avx512_idx::kRowBytesI4) &&
            cfg_.dsa_topk > 0 &&
            cfg_.dsa_topk <= avx512_idx::kTopKDefault;
        if (can_avx512) {
            const int32_t max_blks =
                (max_seq_len_ + avx512_idx::kBlockSize - 1) / avx512_idx::kBlockSize;
            avx512_indexer_ = std::make_unique<avx512_idx::Avx512SidIndexer>(
                dsa_idx_cpu_threads_, avx512_idx::kBlockSize, max_blks, cfg_.dsa_topk, /*spin_wait=*/false);
            cpu_idx_summaries_.assign(
                static_cast<size_t>(num_indexer_layers_),
                std::vector<avx512_idx::Avx512BlockSummary>(static_cast<size_t>(max_blks)));
            cpu_idx_built_blocks_.assign(static_cast<size_t>(num_indexer_layers_), 0);
            HF_CUDA_CHECK(cudaHostAlloc(
                &h_cpu_idx_q_,
                static_cast<size_t>(avx512_idx::kNumHeads * avx512_idx::kHeadDim) * sizeof(float),
                cudaHostAllocDefault));
            HF_CUDA_CHECK(cudaHostAlloc(
                &h_cpu_idx_w_,
                static_cast<size_t>(avx512_idx::kNumHeads) * sizeof(float),
                cudaHostAllocDefault));
            HF_CUDA_CHECK(cudaHostAlloc(
                &h_cpu_idx_topk_,
                static_cast<size_t>(avx512_idx::kTopKDefault) * sizeof(int32_t),
                cudaHostAllocDefault));
            HF_CUDA_CHECK(cudaHostAlloc(
                &h_cpu_idx_count_, sizeof(int32_t), cudaHostAllocDefault));
            dsa_idx_cpu_avx512_ = true;
        }
        std::fprintf(stderr,
            "[nemochonk] avx512_idx=%s (threads=%d, min_pos=%d, idx_host=%d, idx_int4=%d, pageable=%d)\n",
            dsa_idx_cpu_avx512_ ? "ON" : "OFF",
            dsa_idx_cpu_threads_,
            dsa_idx_cpu_min_pos_,
            dsa_idx_is_host_ ? 1 : 0,
            idx_int4_ ? 1 : 0,
            h_dsa_idx_k_pageable_ ? 1 : 0);
        std::fflush(stderr);
    }

    // W14-4: W14-1 AVX-512 EDEN-K4V2 CPU Sparse MQA (NEFON_DSA_MQA_CPU_AVX512=0/1; auto-ON when longctx_pageable_8m_active_)
    {
#if NEFON_ENGINE_HAS_AVX512_MQA_HDR
        const bool env_avx512_mqa = resolve_bool_env("NEFON_DSA_MQA_CPU_AVX512", longctx_pageable_8m_active_);
        uint8_t* const active_kv_host_ptr =
            h_dsa_kv_pageable_ ? h_dsa_kv_pageable_ : h_dsa_kv_cache_;
        const bool can_avx512_mqa =
            env_avx512_mqa &&
            dsa_kv_is_host_ &&
            active_kv_host_ptr != nullptr &&
            kv_mode_ == NemoChonkKvMode::K4V2 &&
            kv_eden_unbiased_ &&
            cfg_.head_dim == static_cast<int>(avx512_mqa::kDim) &&
            dsa_kv_row_bytes_ == avx512_mqa::kRowBytes &&
            cfg_.num_dsa_layers > 0 &&
            cfg_.n_heads > 0;
        if (can_avx512_mqa) {
            const size_t n_scratches = static_cast<size_t>(
                std::max(1, std::max(cfg_.num_dsa_layers, dsa_idx_cpu_threads_)));
            if (!cpu_mqa_state_) cpu_mqa_state_ = std::make_unique<CpuMqaState>();
            cpu_mqa_state_->scratches.resize(n_scratches);
            HF_CUDA_CHECK(cudaHostAlloc(
                &h_cpu_mqa_q_,
                static_cast<size_t>(cfg_.n_heads) * static_cast<size_t>(cfg_.head_dim) * sizeof(float),
                cudaHostAllocDefault));
            HF_CUDA_CHECK(cudaHostAlloc(
                &h_cpu_mqa_out_,
                static_cast<size_t>(cfg_.n_heads) * static_cast<size_t>(cfg_.head_dim) * sizeof(float),
                cudaHostAllocDefault));
            HF_CUDA_CHECK(cudaHostAlloc(
                &h_cpu_mqa_topk_,
                static_cast<size_t>(std::max(1, cfg_.dsa_topk)) * sizeof(int32_t),
                cudaHostAllocDefault));
            HF_CUDA_CHECK(cudaHostAlloc(
                &h_cpu_mqa_count_, sizeof(int32_t), cudaHostAllocDefault));
            const int dense_cap = std::max(1, cfg_.dsa_topk);
            h_cpu_mqa_dense_ids_.resize(static_cast<size_t>(dense_cap));
            for (int i = 0; i < dense_cap; ++i) {
                h_cpu_mqa_dense_ids_[static_cast<size_t>(i)] = i;
            }
            dsa_mqa_cpu_avx512_ = true;
        }
#endif
        std::fprintf(stderr,
            "[nemochonk] avx512_mqa=%s (kv_host=%d, eden_k4v2=%d, pageable=%d)\n",
            dsa_mqa_cpu_avx512_ ? "ON" : "OFF",
            dsa_kv_is_host_ ? 1 : 0,
            (kv_mode_ == NemoChonkKvMode::K4V2 && kv_eden_unbiased_) ? 1 : 0,
            h_dsa_kv_pageable_ ? 1 : 0);
        if (longctx_pageable_8m_active_) {
            std::fprintf(stderr,
                "[nemochonk] 4M/8M Unpinned DDR5 Active: kv=%.2f GiB (mmap+THP) idx_k=%.2f GiB (mmap+THP) pinned_bounce=%.1f MiB (total_pinned <= 1024 MiB << %zu MiB) avx512_idx=%s avx512_mqa=%s\n",
                double(dsa_kv_pageable_bytes_) / (1024.0 * 1024.0 * 1024.0),
                double(dsa_idx_k_pageable_bytes_) / (1024.0 * 1024.0 * 1024.0),
                double(pageable_kv_bounce_bytes_ + pageable_idx_bounce_bytes_ +
                       (cpu_mqa_state_ ? cpu_mqa_state_->total_idx_layer_bounce_bytes() : 0ULL)) / (1024.0 * 1024.0),
                kWsl2ZeroCopyCapBytes >> 20,
                dsa_idx_cpu_avx512_ ? "ON" : "OFF",
                dsa_mqa_cpu_avx512_ ? "ON" : "OFF");
        }
        std::fflush(stderr);
    }

    // Wire B: Opt-in Live GPU SID-Cache (SidBlockSummary288 in VRAM via cudaMalloc)
    {
        const bool env_sid_gpu = resolve_bool_env("NEFON_DSA_SID_GPU", false);
        const bool can_sid_gpu =
            env_sid_gpu &&
            idx_int4_ &&
            num_indexer_layers_ > 0 &&
            cfg_.dsa_n_heads == 4 &&
            cfg_.dsa_head_dim == 128 &&
            d_dsa_idx_k_cache_ != nullptr &&
            cfg_.dsa_topk > 0;
        double sid_gpu_mib = 0.0;
        if (can_sid_gpu) {
            sid_gpu_block_size_ = 256;
            sid_gpu_num_layers_ = num_indexer_layers_;
            sid_gpu_max_blocks_ = (max_seq_len_ + sid_gpu_block_size_ - 1) / sid_gpu_block_size_;
            const size_t total_entries =
                static_cast<size_t>(sid_gpu_num_layers_) * static_cast<size_t>(sid_gpu_max_blocks_);
            const size_t sum_bytes = std::max<size_t>(1, total_entries) * sizeof(SidBlockSummary288);
            const size_t act_bytes =
                static_cast<size_t>(std::max(1, sid_gpu_max_blocks_)) * sizeof(int32_t);
            HF_CUDA_CHECK(cudaMalloc(&d_sid_gpu_summaries_, sum_bytes));
            HF_CUDA_CHECK(cudaMalloc(&d_sid_gpu_active_blocks_, act_bytes));
            HF_CUDA_CHECK(cudaMalloc(&d_sid_gpu_active_count_, sizeof(int32_t)));
            HF_CUDA_CHECK(cudaMemsetAsync(d_sid_gpu_summaries_, 0, sum_bytes, stream_));
            HF_CUDA_CHECK(cudaMemsetAsync(d_sid_gpu_active_count_, 0, sizeof(int32_t), stream_));
            sid_gpu_built_blocks_.assign(static_cast<size_t>(sid_gpu_num_layers_), 0);
            sid_gpu_active_ = true;
            sid_gpu_mib = double(sum_bytes + act_bytes + sizeof(int32_t)) / (1024.0 * 1024.0);
        }
        std::fprintf(stderr,
            "[nemochonk] dsa_sid_gpu=%s (block_size=%d, max_blocks=%d, layers=%d, vram=%.2f MiB, min_pos=32768)\n",
            sid_gpu_active_ ? "ON" : "OFF",
            sid_gpu_block_size_,
            sid_gpu_max_blocks_,
            sid_gpu_num_layers_,
            sid_gpu_mib);
        std::fflush(stderr);
    }

    // Wave-4C/6: opt-in per-head alpha_h attention scales (NEFON_DSA_PER_HEAD_ALPHA; preset 'core_v6_8m' or CSV; empty/1.0 = 0-ULP no-op)
    {
        const std::string alpha_expanded =
            hf::settings::expand_dsa_per_head_alpha_preset(hf::env::get("NEFON_DSA_PER_HEAD_ALPHA"));
        const PerHeadAlphaParseResult alpha_res = parse_dsa_per_head_alpha(
            alpha_expanded.c_str(), cfg_.num_dsa_layers, cfg_.n_heads);
        if (!alpha_res.ok) {
            throw std::runtime_error("NemoChonkEngine: invalid NEFON_DSA_PER_HEAD_ALPHA: " + alpha_res.error);
        }
        has_per_head_alpha_ = alpha_res.active;
        dsa_per_head_alpha_n0_ = kPerHeadAlphaDefaultN0;
        if (has_per_head_alpha_) {
            h_dsa_per_head_alpha_ = alpha_res.values;
            const size_t alpha_elems = size_t(cfg_.num_dsa_layers) * size_t(cfg_.n_heads);
            d_dsa_per_head_alpha_ = arena_.alloc_typed<float>(alpha_elems, "dsa_per_head_alpha");
            // Audit A5: synchronous H2D copy — alpha_res.values is a short-lived
            // pageable vector; an async copy could still be in flight after it dies.
            HF_CUDA_CHECK(cudaMemcpy(
                d_dsa_per_head_alpha_, alpha_res.values.data(),
                alpha_elems * sizeof(float), cudaMemcpyHostToDevice));
            std::fprintf(stderr,
                "[nemochonk] NEFON_DSA_PER_HEAD_ALPHA ACTIVE: %zu values (%d layers x %d heads), applied for L > %d\n",
                alpha_elems, cfg_.num_dsa_layers, cfg_.n_heads, dsa_per_head_alpha_n0_);
            std::fflush(stderr);
        }
    }
    // Wave-6: opt-in DSA 0-Plateau dynamic positive-support top-K truncation (default 0 = 0-ULP no-op)
    dsa_dynamic_pos_topk_ = resolve_bool_env("NEFON_DSA_DYNAMIC_POS_TOPK", false);
    dsa_dynamic_k_min_ = std::clamp(
        resolve_int_env("NEFON_DSA_DYNAMIC_K_MIN", hf::settings::kDsaDynamicKMinDefault),
        hf::settings::kDsaDynamicKMinLo,
        hf::settings::kDsaDynamicKMinHi);
    if (dsa_dynamic_pos_topk_) {
        std::fprintf(stderr,
            "[nemochonk] NEFON_DSA_DYNAMIC_POS_TOPK ACTIVE: k_min=%d (sinks=<%d, recent=%d, score>0)\n",
            dsa_dynamic_k_min_, hf::settings::kDsaDynamicSinkTokens, hf::settings::kDsaDynamicRecentWindow);
        std::fflush(stderr);
    }
    // Wave-4C: opt-in Core-v6 activation dump (NEFON_COREV6_AUDIT_DUMP=<dir>; 0 B / 0.00 ms when unset)
    // Audit A5: seed the dumper with the ACTUAL model geometry from cfg_ (the built-in
    // defaults are Core-v6 reference values); only valid positive cfg_ fields override
    // (CoreV6AuditDumper::init rejects zero fields, so non-positive cfg_ fields keep
    // the reference defaults — metadata only, no records are produced for them).
    {
        CoreV6AuditConfig audit_base{};
        if (cfg_.num_dsa_layers > 0)      audit_base.num_dsa_layers  = static_cast<uint32_t>(cfg_.num_dsa_layers);
        if (cfg_.n_heads > 0)             audit_base.n_heads         = static_cast<uint32_t>(cfg_.n_heads);
        if (cfg_.n_kv_heads > 0)          audit_base.n_kv_heads      = static_cast<uint32_t>(cfg_.n_kv_heads);
        if (cfg_.head_dim > 0)            audit_base.head_dim        = static_cast<uint32_t>(cfg_.head_dim);
        if (cfg_.dsa_n_heads > 0)         audit_base.idx_heads       = static_cast<uint32_t>(cfg_.dsa_n_heads);
        if (cfg_.dsa_head_dim > 0)        audit_base.idx_dim         = static_cast<uint32_t>(cfg_.dsa_head_dim);
        if (cfg_.dsa_topk > 0)            audit_base.topk            = static_cast<uint32_t>(cfg_.dsa_topk);
        if (cfg_.num_gdp_layers > 0)      audit_base.num_gdp_layers  = static_cast<uint32_t>(cfg_.num_gdp_layers);
        if (cfg_.gdp_n_qk_heads > 0)      audit_base.gdp_heads       = static_cast<uint32_t>(cfg_.gdp_n_qk_heads);
        if (cfg_.gdp_num_householder > 0) audit_base.gdp_householder = static_cast<uint32_t>(cfg_.gdp_num_householder);
        if (cfg_.num_moe_layers > 0)      audit_base.num_moe_layers  = static_cast<uint32_t>(cfg_.num_moe_layers);
        if (cfg_.moe_num_experts > 0)     audit_base.num_experts     = static_cast<uint32_t>(cfg_.moe_num_experts);
        if (cfg_.moe_top_k > 0)           audit_base.moe_topk        = static_cast<uint32_t>(cfg_.moe_top_k);
        const bool audit_env_requested = !audit_detail::is_disabled_dir_token(
            audit_detail::trim_copy(hf::env::get("NEFON_COREV6_AUDIT_DUMP")));
        if (audit_dumper_.init_from_env(audit_base)) {
            std::fprintf(stderr, "[nemochonk] CoreV6AuditDumper ENABLED (NEFON_COREV6_AUDIT_DUMP=%s)\n",
                         hf::env::get("NEFON_COREV6_AUDIT_DUMP"));
            std::fflush(stderr);
        } else if (audit_env_requested) {
            std::fprintf(stderr,
                "[nemochonk] WARNING: NEFON_COREV6_AUDIT_DUMP=%s requested but CoreV6AuditDumper init failed "
                "(invalid geometry or unwritable directory); audit dump stays OFF\n",
                hf::env::get("NEFON_COREV6_AUDIT_DUMP"));
            std::fflush(stderr);
        }
    }

    // 5. Allocate Activation & GEMM Scratch Buffers (with d_shared_big_ aliasing & S=512/M_wide=1024..4096 super-batch!)
    bool need_gdp_qkv_tmp = false;
    for (const auto& bw : blocks_) {
        const bool gdp_4_exl3 =
            bw.gdp_wq.is_exl3 && bw.gdp_wk.is_exl3 && bw.gdp_wv.is_exl3 && bw.gdp_wo_gate.is_exl3;
        if (bw.spec.is_gdp && bw.gdp_wq.ptr != nullptr && !gdp_4_exl3) {
            need_gdp_qkv_tmp = true;
            break;
        }
    }
    if (need_gdp_qkv_tmp) {
        moe_super_batch_ = 0;
    }

    const size_t arena_used_before_step5 = arena_.used();
    const size_t arena_free_before_step5 =
        (arena_.capacity() > arena_used_before_step5) ? (arena_.capacity() - arena_used_before_step5) : 0ULL;
    const int max_moe_e_est = std::max(cfg_.max_moe_num_experts(), mtp_.num_experts);
    const int max_idx_h_est = std::max(cfg_.dsa_n_heads, cfg_.mtp_dsa_n_heads);
    const int max_idx_d_est = std::max(cfg_.dsa_head_dim, cfg_.mtp_dsa_head_dim);
    const int max_idx_k_est = std::max(cfg_.dsa_topk, cfg_.mtp_dsa_topk);
    const bool use_stream_index_est = dsa_stream_index_env && (max_idx_k_est <= kStreamIndexMaxTopK);
    auto align64_est = [](size_t n) noexcept -> size_t { return (n + 63ULL) & ~63ULL; };
    auto estimate_step5_bytes = [&](int ms, int mw) -> size_t {
        const size_t wide_b =
            size_t(mw) * (size_t(cfg_.residual_dim()) + 2ULL * size_t(cfg_.moe_latent_dim) +
                          2ULL * size_t(cfg_.moe_top_k) + 1ULL) * sizeof(float);
        const size_t chunk_b =
            size_t(ms) * (4ULL * size_t(H) + size_t(std::max(1, max_moe_e_est)) +
                          2ULL * size_t(gdp_vo_dim) + 2ULL * size_t(V_H) +
                          2ULL * size_t(V_H * R_HH) + 2ULL * size_t(dsa_kv_dim) +
                          size_t(max_idx_h_est * max_idx_d_est + max_idx_d_est + 2 * max_idx_h_est + 1)) * sizeof(float);
        const size_t qkv_e = size_t(ms) * size_t(gdp_c_dim);
        const size_t ffn_e = size_t(ms) * size_t(cfg_.hidden_dim);
        const size_t shexp_e = size_t(ms) * size_t(sh_ff);
        const size_t mtp_e = mtp_.loaded ? (size_t(ms) * size_t(2 * H)) : 0ULL;
        const size_t dsa_a_e = align64_est(size_t(ms) * size_t(dsa_q_dim)) +
                               align64_est(size_t(ms) * size_t(dsa_q_dim)) +
                               align64_est(size_t(ms) * size_t(std::max(1, max_idx_k_est)));
        const StreamIndexSizing idx_sz_e = compute_idx_score_sizing(
            static_cast<size_t>(max_seq_len_), ms, verify_buf_rows_ - 1, dsa_idx_bf16_fused_,
            use_stream_index_est,
            need_gdp_qkv_tmp ? (qkv_e * sizeof(float)) : 0ULL,
            need_gdp_qkv_tmp);
        size_t big_b = 0;
        if (!need_gdp_qkv_tmp) {
            big_b = std::max({qkv_e, ffn_e, shexp_e, mtp_e, dsa_a_e + idx_sz_e.alloc_floats}) * sizeof(float);
        } else {
            big_b = (ffn_e + qkv_e + ((shexp_e > ffn_e) ? shexp_e : 0ULL) +
                     ((dsa_a_e > ffn_e) ? dsa_a_e : 0ULL) +
                     ((idx_sz_e.alloc_floats > qkv_e) ? idx_sz_e.alloc_floats : 0ULL)) * sizeof(float);
        }
        const int mk_lin = std::max({H, cfg_.hidden_dim, gdp_vo_dim, dsa_q_dim, 2 * H});
        const int mn_lin = std::max({cfg_.vocab_size, cfg_.hidden_dim, gdp_c_dim, dsa_q_dim, max_moe_e_est});
        const size_t wt_e = std::min<size_t>(8ULL << 20, size_t(mn_lin) * size_t(mk_lin));
        const size_t gemm_sc = size_t(ms) * size_t(mk_lin) + wt_e;
        const int mm_ff = cfg_.max_moe_expert_hidden_dim();
        const size_t moe_sc = size_t(mm_ff) * size_t(cfg_.moe_latent_dim) +
                              size_t(ms) * (size_t(mm_ff) + 2ULL * size_t(cfg_.moe_latent_dim));
        size_t sc_elems = std::max(gemm_sc, moe_sc);
        if (has_exl3_backbone_ || w_output_.is_exl3) {
            const size_t lm_tmp = size_t(verify_buf_rows_) * size_t(cfg_.vocab_size) * sizeof(float);
            const size_t exl3_ws_b = (64ULL << 20) + size_t(ms) * size_t(mk_lin) * sizeof(half) + lm_tmp + 4096ULL;
            sc_elems = std::max(sc_elems, (exl3_ws_b + sizeof(__nv_bfloat16) - 1) / sizeof(__nv_bfloat16));
        }
        const size_t sc_b = sc_elems * sizeof(__nv_bfloat16);
        const size_t dag_b = moe_shexp_parallel_dag_
            ? (std::max<size_t>(8ULL << 20,
                   std::min<size_t>(16ULL << 20, size_t(verify_buf_rows_) * size_t(std::max(H, sh_ff)) * sizeof(float) * 32ULL) +
                   size_t(verify_buf_rows_) * size_t(std::max(H, sh_ff)) * sizeof(uint16_t) + (1ULL << 20)) +
               size_t(verify_buf_rows_) * size_t(H) * sizeof(float))
            : 0ULL;
        // Include ~16 MiB post-Step-5 fixed scratch (logits, argmax, ctrl) margin.
        return wide_b + chunk_b + big_b + sc_b + dag_b + (16ULL << 20);
    };

    const size_t min_moe_headroom = (cfg_.num_moe_layers > 0) ? (64ULL << 20) : (16ULL << 20);
    auto fits_arena = [&](int ms, int mw) -> bool {
        return estimate_step5_bytes(ms, mw) + min_moe_headroom <= arena_free_before_step5;
    };
    while (moe_super_batch_ > 1024 && !fits_arena(max_chunk_, moe_super_batch_)) {
        const int prev_sb = moe_super_batch_;
        moe_super_batch_ = (moe_super_batch_ > 2048) ? 2048 : 1024;
        if (moe_super_batch_ < 2 * max_chunk_) moe_super_batch_ = 0;
        std::fprintf(stderr,
            "[nemochonk] WARNING: stepping down moe_super_batch %d -> %d (est_scratch=%.1f MiB + reserve=%.1f MiB > arena_free=%.1f MiB)\n",
            prev_sb, moe_super_batch_,
            double(estimate_step5_bytes(max_chunk_, prev_sb)) / (1024.0 * 1024.0),
            double(min_moe_headroom) / (1024.0 * 1024.0),
            double(arena_free_before_step5) / (1024.0 * 1024.0));
        std::fflush(stderr);
    }
    while (max_chunk_ > 512 && !fits_arena(max_chunk_, (moe_super_batch_ >= 2 * max_chunk_) ? moe_super_batch_ : max_chunk_)) {
        const int prev_c = max_chunk_;
        max_chunk_ = (max_chunk_ > 1024) ? 1024 : 512;
        if (moe_super_batch_ > 0 && (moe_super_batch_ < 2 * max_chunk_ || (moe_super_batch_ % max_chunk_) != 0)) {
            moe_super_batch_ = 0;
        }
        std::fprintf(stderr,
            "[nemochonk] WARNING: stepping down prefill_chunk %d -> %d (est_scratch=%.1f MiB + reserve=%.1f MiB > arena_free=%.1f MiB)\n",
            prev_c, max_chunk_,
            double(estimate_step5_bytes(prev_c, prev_c)) / (1024.0 * 1024.0),
            double(min_moe_headroom) / (1024.0 * 1024.0),
            double(arena_free_before_step5) / (1024.0 * 1024.0));
        std::fflush(stderr);
    }
    if (moe_super_batch_ > 0 && max_chunk_ > 1024 && !fits_arena(max_chunk_, moe_super_batch_)) {
        const int prev_sb = moe_super_batch_;
        moe_super_batch_ = 0;
        std::fprintf(stderr,
            "[nemochonk] WARNING: disabling moe_super_batch (%d -> 0) for prefill_chunk=%d (insufficient arena_free=%.1f MiB)\n",
            prev_sb, max_chunk_, double(arena_free_before_step5) / (1024.0 * 1024.0));
        std::fflush(stderr);
    }

    const int MS = max_chunk_;
    const int M_wide = (moe_super_batch_ >= 2 * MS) ? moe_super_batch_ : MS;
    if (moe_super_batch_ >= 2 * MS) {
        std::fprintf(stderr,
            "[nemochonk] MoE super-batch enabled: micro_batch S=%d, M_wide=%d (d_shared_big_ aliasing ON)\n",
            MS, M_wide);
        std::fflush(stderr);
    }

    d_streams_       = arena_.alloc_typed<float>(size_t(M_wide) * size_t(cfg_.residual_dim()), "streams");
    d_mixed_         = arena_.alloc_typed<float>(size_t(MS) * size_t(H), "mixed");
    d_sc_in_         = arena_.alloc_typed<float>(size_t(MS) * size_t(H), "sc_in");
    d_ffn_in_        = arena_.alloc_typed<float>(size_t(MS) * size_t(H), "ffn_in");
    d_sublayer_y_    = arena_.alloc_typed<float>(size_t(MS) * size_t(H), "sublayer_y");
    const size_t ffn_inter_elems = size_t(MS) * size_t(cfg_.hidden_dim);
    // Alias d_shexp_out_ = d_sublayer_y_ (shexp runs after mixer sublayer_y is consumed)
    // and d_routed_out_ = d_ffn_in_ (routed_up runs after shexp finishes reading d_ffn_in_) -> saves 12 MiB at MS=512!
    d_shexp_out_     = d_sublayer_y_;
    d_moe_in_        = arena_.alloc_typed<float>(size_t(M_wide) * size_t(cfg_.moe_latent_dim), "moe_in");
    d_moe_out_       = arena_.alloc_typed<float>(size_t(M_wide) * size_t(cfg_.moe_latent_dim), "moe_out");
    d_routed_out_    = d_ffn_in_;
    if (moe_shexp_parallel_dag_) {
        for (auto& ev : ev_shexp_fork_) { if (ev) (void)cudaEventDestroy(ev); }
        ev_shexp_fork_.clear();
        for (auto& ev : ev_shexp_join_) { if (ev) (void)cudaEventDestroy(ev); }
        ev_shexp_join_.clear();
        if (cfg_.num_moe_layers > 0) {
            ev_shexp_fork_.assign(size_t(cfg_.num_moe_layers), nullptr);
            ev_shexp_join_.assign(size_t(cfg_.num_moe_layers), nullptr);
            for (int mo = 0; mo < cfg_.num_moe_layers; ++mo) {
                HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_shexp_fork_[size_t(mo)], cudaEventDisableTiming));
                HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_shexp_join_[size_t(mo)], cudaEventDisableTiming));
            }
        }
        // Size above worst-case M <= MAX_SPEC_K + 1 EXL3 Split-K bump allocator usage
        // (part_cap <= min(16 MiB, 32 * M * max(H, sh_ff) * 4 B) + a1_rot + alignment headroom).
        const size_t max_sh_dim = size_t(std::max(H, sh_ff));
        const size_t max_sh_m = size_t(verify_buf_rows_);
        const size_t dag_sc_bytes = std::max<size_t>(
            8ULL << 20,
            std::min<size_t>(16ULL << 20, max_sh_m * max_sh_dim * sizeof(float) * 32ULL) +
                max_sh_m * max_sh_dim * sizeof(uint16_t) + (1ULL << 20));
        shexp_scratch_bf16_elems_ = (dag_sc_bytes + sizeof(__nv_bfloat16) - 1) / sizeof(__nv_bfloat16);
        d_shexp_scratch_bf16_ = arena_.alloc_typed<__nv_bfloat16>(shexp_scratch_bf16_elems_, "shexp_dag_scratch_bf16");
        d_shexp_routed_out_ = arena_.alloc_typed<float>(size_t(verify_buf_rows_) * size_t(H), "shexp_dag_routed_out");
    }
    const int max_moe_e = std::max(cfg_.max_moe_num_experts(), mtp_.num_experts);
    d_router_logits_ = arena_.alloc_typed<float>(size_t(MS) * size_t(std::max(1, max_moe_e)), "router_logits");
    d_topk_ids_      = arena_.alloc_typed<int32_t>(size_t(M_wide) * size_t(cfg_.moe_top_k), "topk_ids");
    d_topk_weights_  = arena_.alloc_typed<float>(size_t(M_wide) * size_t(cfg_.moe_top_k), "topk_weights");

    const size_t qkv_buf_elems = size_t(MS) * size_t(gdp_c_dim);
    const int max_idx_h = std::max(cfg_.dsa_n_heads, cfg_.mtp_dsa_n_heads);
    const int max_idx_d = std::max(cfg_.dsa_head_dim, cfg_.mtp_dsa_head_dim);
    const int max_idx_k = std::max(cfg_.dsa_topk, cfg_.mtp_dsa_topk);
    auto align64_f = [](size_t n) noexcept -> size_t { return (n + 63ULL) & ~63ULL; };
    const size_t dsa_q_elems    = size_t(MS) * size_t(dsa_q_dim);
    const size_t dsa_out_elems  = size_t(MS) * size_t(dsa_q_dim);
    const size_t idx_topk_elems = size_t(MS) * size_t(std::max(1, max_idx_k));
    const size_t dsa_alias_need = align64_f(dsa_q_elems) + align64_f(dsa_out_elems) + align64_f(idx_topk_elems);

    // Block-2 StreamIndex (NEFON_DSA_STREAM_INDEX, default 1):
    //   - When enabled: key-outer tiling B_K=65536 with fixed M_Q=64 -> 8.00 MiB BF16 (16 MiB FP32)
    //     for ANY max_seq_len_ (256K..16M+); decode uses 0 score writes with partition-merge!
    //   - When disabled (=0): legacy path WITH permanent >599K memory-safety fix
    //     (alloc_bytes >= (MAX_SPEC_K+1) * max_seq_len_ * 4 B always, so FP32 decode can never overflow!).
    const bool use_stream_index = dsa_stream_index_env && (max_idx_k <= kStreamIndexMaxTopK);
    const StreamIndexSizing idx_sz = compute_idx_score_sizing(
        static_cast<size_t>(max_seq_len_), MS, verify_buf_rows_ - 1, dsa_idx_bf16_fused_,
        use_stream_index,
        need_gdp_qkv_tmp ? (qkv_buf_elems * sizeof(float)) : 0ULL,
        need_gdp_qkv_tmp);
    idx_score_rows_ = idx_sz.idx_score_rows;
    const size_t idx_score_elems = idx_sz.alloc_floats;
    stream_idx_state_ = EngineStreamIndexState{use_stream_index, idx_score_elems * sizeof(float)};
    {
        EngineBlock3State b3{};
        b3.exact_union_enabled = b3_exact_union_env;
        b3.mtp_trunk_seeded_enabled = b3_mtp_seeded_env && mtp_.loaded;
        if (b3.mtp_trunk_seeded_enabled) {
            b3.mtp_seed_cap = kMtpSeedMaxCap;
            b3.d_mtp_seed_idx = arena_.alloc_typed<int32_t>(static_cast<size_t>(b3.mtp_seed_cap), "mtp_seed_idx");
            b3.d_mtp_seed_cnt = arena_.alloc_typed<int32_t>(1ULL, "mtp_seed_cnt");
            HF_CUDA_CHECK(cudaMemsetAsync(b3.d_mtp_seed_cnt, 0, sizeof(int32_t), stream_));
        }
        block3_state_ = b3;
        const double b3_mtp_mib = b3.mtp_trunk_seeded_enabled
            ? (double(size_t(b3.mtp_seed_cap + 1) * sizeof(int32_t)) / (1024.0 * 1024.0))
            : 0.0;
        std::fprintf(stderr,
            "[nemochonk] Block-3: exact_union_verify=%s (0.00 MiB extra VRAM, M<=%d, K<=%d), mtp_trunk_seeded=%s (+%.3f MiB VRAM)\n",
            b3.exact_union_enabled ? "ON" : "OFF",
            kExactUnionMaxM, kExactUnionMaxK,
            b3.mtp_trunk_seeded_enabled ? "ON" : "OFF",
            b3_mtp_mib);
        std::fflush(stderr);
    }
    std::fprintf(stderr,
        "[nemochonk] DSA indexer: stream_index=%s (M_Q=%zu, B_K=%zu, score_buf=%.2f MiB, idx_score_rows=%d, prefill_chunk=%d, moe_sb=%d)\n",
        use_stream_index ? "ON" : "OFF (legacy+safe-decode)",
        idx_sz.query_tile,
        idx_sz.key_block_cap,
        double(idx_score_elems * sizeof(float)) / (1024.0 * 1024.0),
        idx_score_rows_,
        max_chunk_,
        moe_super_batch_);
    std::fflush(stderr);

    if (!need_gdp_qkv_tmp) {
        // Lifetime-disjoint on stream_: GDP (buf_qkv) | Dense/ShExp/MTP (ffn_inter) | DSA (dsa_q+attn+topk+idx_scores)
        // Allocated immediately before d_scratch_bf16_ so (d_shared_big_ + d_scratch_bf16_) forms ONE contiguous
        // ~116 MiB workspace for 1-pass M_wide=1024 MoE prefill with ZERO extra VRAM!
        const size_t dsa_total = dsa_alias_need + idx_score_elems;
        const size_t mtp_cat_need = mtp_.loaded ? (size_t(MS) * size_t(2 * H)) : 0ULL;
        const size_t shexp_need = size_t(MS) * size_t(sh_ff);
        shared_big_elems_ = std::max({qkv_buf_elems, ffn_inter_elems, shexp_need, mtp_cat_need, dsa_total});
        d_shared_big_   = arena_.alloc_typed<float>(shared_big_elems_, "shared_qkv_ffn_dsa");
        d_buf_qkv_      = d_shared_big_;
        d_ffn_inter_    = d_shared_big_;
        d_shexp_inter_  = d_shared_big_;
        d_dsa_q_        = d_shared_big_;
        // attn_out sits right before the score tail: it is dead until the MQA writes it, so the prefill
        // indexer can use [attn_out | scores | d_scratch_bf16_) as one contiguous K2 scratch buffer.
        d_idx_topk_     = reinterpret_cast<int32_t*>(d_shared_big_ + align64_f(dsa_q_elems));
        d_dsa_attn_out_ = d_shared_big_ + align64_f(dsa_q_elems) + align64_f(idx_topk_elems);
        d_idx_scores_   = d_shared_big_ + dsa_alias_need;
        if (M_wide > MS) {
            const size_t wide_h_bytes = ((size_t(M_wide) * size_t(H) * sizeof(float)) + 255ULL) & ~255ULL;
            const size_t wide_sh_bytes = ((size_t(M_wide) * size_t(sh_ff) * sizeof(float)) + 255ULL) & ~255ULL;
            const size_t sb_bytes = shared_big_elems_ * sizeof(float);
            const size_t need_fused = 2ULL * wide_h_bytes;
            const size_t need_unfused = wide_h_bytes + std::max(wide_h_bytes, wide_sh_bytes);
            const bool hoist_fits = (need_unfused <= sb_bytes);
            std::fprintf(stderr,
                "[nemochonk] shexp_hoist=%s (1xM_wide=%d, +0.00 MiB VRAM, d_shared_big_=%.2f MiB, need=%.2f MiB fused / %.2f MiB unfused%s)\n",
                (shexp_hoist_ && hoist_fits) ? "ON" : "OFF",
                M_wide,
                double(sb_bytes) / (1024.0 * 1024.0),
                double(need_fused) / (1024.0 * 1024.0),
                double(need_unfused) / (1024.0 * 1024.0),
                shexp_hoist_ ? (hoist_fits ? ", opt-out: NEFON_SHEXP_HOIST=0" : ", fallback: buffer too small") : ", NEFON_SHEXP_HOIST=0");
            std::fflush(stderr);
        }
    } else {
        d_ffn_inter_ = arena_.alloc_typed<float>(ffn_inter_elems, "ffn_inter");
        if (size_t(MS) * size_t(sh_ff) <= ffn_inter_elems) {
            d_shexp_inter_ = d_ffn_inter_;
        } else {
            d_shexp_inter_ = arena_.alloc_typed<float>(size_t(MS) * size_t(sh_ff), "shexp_inter");
        }
        d_buf_qkv_ = arena_.alloc_typed<float>(qkv_buf_elems, "buf_qkv");
        if (MS > 1) {
            if (ffn_inter_elems >= size_t(gdp_c_dim)) {
                d_gdp_qkv_tmp_ = d_ffn_inter_;
                gdp_qkv_tmp_chunk_ = std::min(MS, static_cast<int>(ffn_inter_elems / size_t(gdp_c_dim)));
            } else {
                d_gdp_qkv_tmp_ = arena_.alloc_typed<float>(size_t(gdp_c_dim), "gdp_qkv_tmp");
                gdp_qkv_tmp_chunk_ = 1;
            }
        }
        if (dsa_alias_need <= ffn_inter_elems) {
            d_dsa_q_        = d_ffn_inter_;
            d_dsa_attn_out_ = d_ffn_inter_ + align64_f(dsa_q_elems);
            d_idx_topk_     = reinterpret_cast<int32_t*>(
                d_ffn_inter_ + align64_f(dsa_q_elems) + align64_f(dsa_out_elems));
        } else {
            d_dsa_q_        = arena_.alloc_typed<float>(dsa_q_elems, "dsa_q");
            d_dsa_attn_out_ = arena_.alloc_typed<float>(dsa_out_elems, "dsa_attn_out");
            d_idx_topk_     = arena_.alloc_typed<int32_t>(idx_topk_elems, "idx_topk");
        }
        if (qkv_buf_elems >= idx_score_elems) {
            d_idx_scores_ = d_buf_qkv_;
        } else {
            d_idx_scores_ = arena_.alloc_typed<float>(idx_score_elems, "idx_scores");
        }
    }

    // Allocate d_scratch_bf16_ immediately after d_shared_big_ so they are contiguous in arena_!
    {
        const int max_k_lin = std::max({H, cfg_.hidden_dim, gdp_vo_dim, dsa_q_dim, 2 * H});
        const int max_n_lin = std::max({cfg_.vocab_size, cfg_.hidden_dim, gdp_c_dim, dsa_q_dim, max_moe_e});
        const size_t w_tile_elems = std::min<size_t>(8ULL << 20, size_t(max_n_lin) * size_t(max_k_lin));
        const size_t gemm_scratch = size_t(MS) * size_t(max_k_lin) + w_tile_elems;
        const int max_moe_ff = cfg_.max_moe_expert_hidden_dim();
        const size_t moe_scratch  = size_t(max_moe_ff) * size_t(cfg_.moe_latent_dim) +
                                    size_t(MS) * (size_t(max_moe_ff) + 2ULL * size_t(cfg_.moe_latent_dim));
        scratch_bf16_elems_ = std::max(gemm_scratch, moe_scratch);
        if (has_exl3_backbone_ || w_output_.is_exl3) {
            const size_t lm_head_tmp = size_t(verify_buf_rows_) * size_t(cfg_.vocab_size) * sizeof(float);
            const size_t exl3_ws_bytes =
                (64ULL << 20) +
                size_t(MS) * size_t(max_k_lin) * sizeof(half) +
                lm_head_tmp + 4096ULL;
            const size_t exl3_bf16_elems = (exl3_ws_bytes + sizeof(__nv_bfloat16) - 1) / sizeof(__nv_bfloat16);
            scratch_bf16_elems_ = std::max(scratch_bf16_elems_, exl3_bf16_elems);
        }
        d_scratch_bf16_ = arena_.alloc_typed<__nv_bfloat16>(scratch_bf16_elems_, "scratch_bf16");
    }
    {
        const double wide_mib =
            double(size_t(M_wide) * (size_t(cfg_.residual_dim()) + 2ULL * size_t(cfg_.moe_latent_dim) +
                                     2ULL * size_t(cfg_.moe_top_k)) * sizeof(float)) / (1024.0 * 1024.0);
        const double sb_mib = double(shared_big_elems_ * sizeof(float)) / (1024.0 * 1024.0);
        const double sc_mib = double(scratch_bf16_elems_ * sizeof(__nv_bfloat16)) / (1024.0 * 1024.0);
        double exl3_ws_total_mib = sc_mib;
        if (d_shared_big_ != nullptr && d_scratch_bf16_ != nullptr) {
            const uintptr_t sb_start = reinterpret_cast<uintptr_t>(d_shared_big_);
            const uintptr_t sc_start = reinterpret_cast<uintptr_t>(d_scratch_bf16_);
            if (sc_start >= sb_start && sc_start <= sb_start + shared_big_elems_ * sizeof(float) + 4096ULL) {
                exl3_ws_total_mib = double((sc_start + scratch_bf16_elems_ * sizeof(__nv_bfloat16)) - sb_start) / (1024.0 * 1024.0);
            }
        }
        const double step5_mib =
            double((arena_.used() > arena_used_before_step5) ? (arena_.used() - arena_used_before_step5) : 0ULL) / (1024.0 * 1024.0);
        std::fprintf(stderr,
            "[nemochonk] prefill scratch: prefill_chunk=%d moe_super_batch=%d M_wide=%d | "
            "wide=%.2f MiB shared_big=%.2f MiB scratch_bf16=%.2f MiB exl3_ws=%.2f MiB step5_total=%.2f MiB (arena_free_before=%.1f MiB)\n",
            max_chunk_, moe_super_batch_, M_wide, wide_mib, sb_mib, sc_mib, exl3_ws_total_mib, step5_mib,
            double(arena_free_before_step5) / (1024.0 * 1024.0));
        std::fflush(stderr);
    }

    if (mtp_.loaded) {
        if (size_t(MS) * size_t(2 * H) <= (d_shared_big_ ? shared_big_elems_ : ffn_inter_elems)) {
            mtp_kv_batch_cap_ = MS;
            d_mtp_cat_ = d_ffn_inter_;
        } else {
            mtp_kv_batch_cap_ = std::max(1, std::min(MS, 64));
            d_mtp_cat_ = arena_.alloc_typed<float>(size_t(mtp_kv_batch_cap_) * size_t(2 * H), "mtp_cat");
        }
        HF_CUDA_CHECK(cudaHostAlloc(
            &h_mtp_emb_buf_, size_t(mtp_kv_batch_cap_) * size_t(H) * sizeof(float), cudaHostAllocDefault));
        std::memset(h_mtp_emb_buf_, 0, size_t(mtp_kv_batch_cap_) * size_t(H) * sizeof(float));
    }

    d_buf_zgate_     = arena_.alloc_typed<float>(size_t(MS) * size_t(gdp_vo_dim), "buf_zgate");
    d_buf_decay_     = arena_.alloc_typed<float>(size_t(MS) * size_t(V_H), "buf_decay");
    d_buf_beta_      = arena_.alloc_typed<float>(size_t(MS) * size_t(V_H * R_HH), "buf_beta");
    d_buf_g_         = arena_.alloc_typed<float>(size_t(MS) * size_t(V_H), "buf_g");
    d_buf_beta_sig_  = arena_.alloc_typed<float>(size_t(MS) * size_t(V_H * R_HH), "buf_beta_sig");
    d_buf_gdp_out_   = arena_.alloc_typed<float>(size_t(MS) * size_t(gdp_vo_dim), "buf_gdp_out");
    d_dsa_k_         = arena_.alloc_typed<float>(size_t(MS) * size_t(dsa_kv_dim), "dsa_k");
    d_dsa_v_         = arena_.alloc_typed<float>(size_t(MS) * size_t(dsa_kv_dim), "dsa_v");
    // Alias d_idx_q_in_ = d_ffn_in_ (DSA indexer runs strictly before FFN reads/writes d_ffn_in_) -> saves 6 MiB at MS=512!
    d_idx_q_in_      = d_ffn_in_;
    d_idx_q_         = arena_.alloc_typed<float>(size_t(MS) * size_t(max_idx_h * max_idx_d), "idx_q");
    d_idx_k_         = arena_.alloc_typed<float>(size_t(MS) * size_t(max_idx_d), "idx_k");
    d_idx_w_         = arena_.alloc_typed<float>(size_t(MS) * size_t(max_idx_h), "idx_w");
    d_idx_w_scaled_  = arena_.alloc_typed<float>(size_t(MS) * size_t(max_idx_h), "idx_w_scaled");
    d_idx_counts_    = arena_.alloc_typed<int32_t>(size_t(MS), "idx_counts");

    pf_tok_ids_cap_ = std::max(MAX_SPEC_K + 1, M_wide);
    d_pf_tok_ids_ = arena_.alloc_typed<int32_t>(size_t(pf_tok_ids_cap_), "pf_tok_ids");
    for (int i = 0; i < PF_TOK_RING_SLOTS; ++i) {
        HF_CUDA_CHECK(cudaHostAlloc(
            &h_pf_tok_ids_ring_[i], size_t(pf_tok_ids_cap_) * sizeof(int32_t), cudaHostAllocDefault));
        HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_pf_tok_ids_[i], cudaEventDisableTiming));
    }
    pf_tok_ids_slot_ = 0;

    size_t argmax_sc_bytes = size_t((cfg_.vocab_size + 3) / 4) * 3ULL * sizeof(float);
    if (lm_head_screen_.valid()) {
        argmax_sc_bytes = std::max(
            argmax_sc_bytes, nemochonk_lm_head_screen_scratch_bytes(cfg_.vocab_size, cfg_.dim));
    }
    if (mtp_nanospec_.valid()) {
        argmax_sc_bytes = std::max(argmax_sc_bytes, NemoChonkMtpNanoSpec::SCRATCH_BYTES_MIN);
    }
    const size_t argmax_sc_floats = (argmax_sc_bytes + sizeof(float) - 1) / sizeof(float);
    const int v_buf_k = std::max(1, verify_buf_rows_ - 1);
    d_logits_           = arena_.alloc_typed<float>(size_t(verify_buf_rows_) * size_t(cfg_.vocab_size), "logits");
    d_argmax_scratch_    = arena_.alloc_typed<float>(argmax_sc_floats, "argmax_scratch");
    d_argmax_stage_vals_ = arena_.alloc_typed<float>(size_t(verify_buf_rows_) * size_t(ARGMAX_STAGE1_CHUNKS), "argmax_stage_vals");
    d_argmax_stage_idx_  = arena_.alloc_typed<int32_t>(size_t(verify_buf_rows_) * size_t(ARGMAX_STAGE1_CHUNKS), "argmax_stage_idx");
    d_argmax_            = arena_.alloc_typed<int32_t>(verify_buf_rows_, "argmax");
    d_draft_pairs_      = arena_.alloc_typed<uint32_t>(size_t(2 * v_buf_k), "draft_argmax_prob_pairs");
    d_draft_pair_       = d_draft_pairs_;
    d_dsa_ctrl_         = arena_.alloc_typed<int32_t>(size_t(verify_buf_rows_ + 1), "dsa_ctrl");
    d_dsa_pos_          = d_dsa_ctrl_;
    d_dsa_toks_         = d_dsa_ctrl_ + 1;
    d_sample_draft_ids_ = arena_.alloc_typed<int32_t>(v_buf_k, "sample_draft_ids");
    d_sample_out_       = arena_.alloc_typed<GpuSampleRowOut>(verify_buf_rows_, "sample_out");
    // Small Wave-21 buffers live outside arena_: arena_used_end is part of the .mslot layout check.
    gpu_topk_logprobs_enabled_ = resolve_bool_env("NEFON_GPU_TOPK_LOGPROBS", true);
    if (gpu_topk_logprobs_enabled_) {
        const size_t lp_bytes = size_t(verify_buf_rows_) * sizeof(TopKLogprobRowOut);
        HF_CUDA_CHECK(cudaMalloc(&d_verify_topk_lp_, lp_bytes));
        HF_CUDA_CHECK(cudaMalloc(&d_verify_lp_tgt_ids_, size_t(verify_buf_rows_) * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaHostAlloc(&h_verify_topk_lp_, lp_bytes, cudaHostAllocDefault));
        std::memset(static_cast<void*>(h_verify_topk_lp_), 0, lp_bytes);
    }
    sampled_ingraph_wy_ = resolve_bool_env("NEFON_SAMPLED_INGRAPH_WY", true);
    if (sampled_ingraph_wy_) {
        const size_t seed_bytes = size_t(verify_buf_rows_) * sizeof(uint64_t);
        HF_CUDA_CHECK(cudaMalloc(&d_sample_row_seeds_, seed_bytes));
        HF_CUDA_CHECK(cudaHostAlloc(&h_sample_row_seeds_, seed_bytes, cudaHostAllocDefault));
    }
    d_mtp_ctrl_         = arena_.alloc_typed<int32_t>(2, "mtp_draft_ctrl");
    d_mtp_tok_in_       = d_mtp_ctrl_;
    d_mtp_pos_          = d_mtp_ctrl_ + 1;
    d_turbo_v3_ctrl_    = arena_.alloc_typed<TurboV3DraftCtrl>(1, "turbo_v3_ctrl");
    d_mtp_tok_ids_      = arena_.alloc_typed<int32_t>(size_t(verify_buf_rows_), "mtp_kv_tok_ids");
    if (w_output_.is_q4) {
        const size_t q4_sc = static_cast<size_t>(std::max(1, q4_trunk_argmax_scratch_elems(w_output_.rows)));
        d_q4_argmax_vals_   = arena_.alloc_typed<float>(q4_sc, "q4_argmax_vals");
        d_q4_argmax_idx_    = arena_.alloc_typed<int32_t>(q4_sc, "q4_argmax_idx");
        d_q4_argmax_sumexp_ = arena_.alloc_typed<float>(q4_sc, "q4_argmax_sumexp");
    }

    // Adaptive EMA + Prompt-History MTP Draft Shortlist (Feature 2 + Phase-4B 48K EXL3 Code/DE Recall)
    draft_sl_n_ = 0;
    if (prefill_profile_enabled_) {
        prof_reset_totals();
    }
    draft_sl_ready_ = false;
    draft_sl_since_ = 0;
    draft_sl_refreshes_ = 0;
    draft_sl_decay_ = 0.99f;
    if (const char* s = hf::env::get("NEFON_NEMOCHONK_DRAFT_SHORTLIST_DECAY"); s && s[0] != '\0') {
        const float v = std::strtof(s, nullptr);
        if (std::isfinite(v) && v >= 0.5f && v <= 0.9999f) draft_sl_decay_ = v;
    }
    if (mtp_.loaded && !mtp_nanospec_.valid() && !(lm_head_654_active_ && w_output_.ptr == nullptr)) {
        int raw_sl = w_output_.is_exl3
            ? ((cfg_.vocab_size <= 163840) ? 16384 : 49152)
            : 32768;
        if (const char* s = hf::env::get("NEFON_NEMOCHONK_DRAFT_SHORTLIST"); s && s[0] != '\0') {
            raw_sl = std::atoi(s);
        }
        if (raw_sl > 0 && raw_sl < cfg_.vocab_size) {
            const int align_n = w_output_.is_exl3 ? 128 : 32;
            const int rounded = (raw_sl / align_n) * align_n;
            if (rounded >= align_n && rounded < cfg_.vocab_size) {
                draft_sl_n_ = rounded;
            }
        }
    }

    // Confidence-Gated Adaptive MTP thresholds (Feature 1 + Phase-4B calibrated Weg-2 A/B optimum):
    // Shortlist omits ~81% vocab tail so calibrated (0.25 / 0.55 / 0.45) matches full-vocab (0.15 / 0.35 / 0.25)
    // and avoids wasting M=4 verify cycles on low-confidence draft chains!
    auto parse_prob_env = [](const char* name, float def_val) -> float {
        const char* s = hf::env::get(name);
        if (!s || !s[0]) return def_val;
        char* end = nullptr;
        const float v = std::strtof(s, &end);
        if (end == s || !std::isfinite(v)) return def_val;
        return std::clamp(v, 0.0f, 1.0f);
    };
    const bool weg2_exl3 = (has_exl3_backbone_ || checkpoint_has_exl3);
    const bool weg2_fast_draft = weg2_exl3 && (draft_sl_n_ > 0);
    spec_min_    = parse_prob_env("NEFON_NEMOCHONK_SPEC_MIN",
                                  weg2_fast_draft ? 0.25f : (weg2_exl3 ? 0.15f : 0.30f));
    spec_chain1_ = parse_prob_env("NEFON_NEMOCHONK_SPEC_CHAIN1",
                                  weg2_fast_draft ? 0.55f : (weg2_exl3 ? 0.35f : 0.85f));
    spec_chain2_ = parse_prob_env("NEFON_NEMOCHONK_SPEC_CHAIN2",
                                  weg2_fast_draft ? ((mtp_draft_k_ >= 4) ? 0.35f : 0.45f)
                                                  : (weg2_exl3 ? 0.25f : 0.70f));
    spec_always_d0_ = resolve_bool_env("NEFON_NEMOCHONK_SPEC_ALWAYS_D0", false);

    if (draft_sl_n_ > 0) {
        d_vocab_ema_ = arena_.alloc_typed<float>(size_t(cfg_.vocab_size), "draft_vocab_ema");
        HF_CUDA_CHECK(cudaMemsetAsync(d_vocab_ema_, 0, size_t(cfg_.vocab_size) * sizeof(float), stream_));
        HF_CUDA_CHECK(cudaHostAlloc(
            &h_sl_ema_pinned_, size_t(cfg_.vocab_size) * sizeof(float), cudaHostAllocDefault));
        const size_t sl_ids_cap = w_output_.is_exl3
            ? size_t(std::max(1, draft_sl_n_ >> 7))
            : size_t(std::max(1, draft_sl_n_));
        HF_CUDA_CHECK(cudaHostAlloc(
            &h_sl_ids_pinned_, sl_ids_cap * sizeof(int32_t), cudaHostAllocDefault));
        if (w_output_.is_exl3) {
            const int n_blks = draft_sl_n_ >> 7;
            d_sl_block_ids_ = arena_.alloc_typed<int32_t>(size_t(n_blks), "draft_sl_exl3_blocks");
            std::fprintf(stderr,
                "[NemoChonkMTP] Adaptive EXL3-6b WHT-128 block shortlist enabled (%d rows = %d blocks, 0 MiB extra weight VRAM, spec_min=%.2f chain1=%.2f chain2=%.2f)\n",
                draft_sl_n_, n_blks, spec_min_, spec_chain1_, spec_chain2_);
        } else {
            d_sl_ids_ = arena_.alloc_typed<int32_t>(size_t(draft_sl_n_), "draft_sl_ids");
            if (w_output_.is_q4) {
                d_sl_q4_     = arena_.alloc_typed<uint8_t>(q4_trunk_q4_bytes(draft_sl_n_, H), "draft_sl_q4");
                d_sl_scales_ = arena_.alloc_typed<uint16_t>(size_t(draft_sl_n_) * size_t(H >> 5), "draft_sl_q4_scales");
                std::fprintf(stderr,
                    "[NemoChonkMTP] Adaptive Q4Sym32 draft shortlist enabled (%d/%d rows, %.1f MiB VRAM, spec_min=%.2f chain1=%.2f chain2=%.2f)\n",
                    draft_sl_n_, cfg_.vocab_size,
                    double(q4_trunk_total_bytes(draft_sl_n_, H)) / (1024.0 * 1024.0),
                    spec_min_, spec_chain1_, spec_chain2_);
            } else {
                std::fprintf(stderr,
                    "[NemoChonkMTP] Adaptive indirect draft shortlist enabled (%d/%d rows, 0 MiB extra weight VRAM, spec_min=%.2f chain1=%.2f chain2=%.2f)\n",
                    draft_sl_n_, cfg_.vocab_size, spec_min_, spec_chain1_, spec_chain2_);
            }
        }
        std::fflush(stderr);
    }

    // d_scratch_bf16_ was already allocated immediately after d_shared_big_ above.

    // 5b. Load & upload Graph-Safe Runtime Multi-LoRA adapters into the static arena (0 bytes when unset!)
    uint64_t rt_lora_arena_start = 0;
    uint64_t rt_lora_weights_arena_off = 0;
    uint64_t rt_lora_weights_bytes = 0;
    uint64_t rt_lora_active_slots_off = 0;
    uint64_t rt_lora_tmp_off = 0;
    uint64_t rt_lora_think_flags_off = 0;
    if (mslot_hit && mslot_open.meta.rt_lora.present) {
        const auto& rlm = mslot_open.meta.rt_lora;
        const bool layout_match =
            (arena_.used() == rlm.arena_start_off) &&
            (rlm.num_slots > 0) && (rlm.max_rank > 0) && (rlm.row_think_cap > 0) &&
            (rlm.weights_bytes > 0) &&
            (rlm.names.size() + 1 == rlm.slot_tables.size()) &&
            (rlm.scales.size() == rlm.slot_tables.size()) &&
            (rlm.hashes.size() == rlm.slot_tables.size()) &&
            (rlm.content_hashes.size() == rlm.slot_tables.size()) &&
            (rlm.phase_gates.size() == rlm.names.size()) &&
            (!rlm.has_slot0 && !rlm.has_slot1 && !rlm.has_slot2_cold);
        if (!layout_match) {
            std::fprintf(stderr,
                "[mslot] MISS %s (reason=rt_lora_layout_mismatch, fp=%s) — falling back to Safetensors\n",
                mslot_path.c_str(), mslot_fp_hex.c_str());
            std::fflush(stderr);
            init_impl(model_dir, opt, /*allow_mslot=*/false);
            return;
        }
        rt_lora_arena_start = arena_.used();
        const size_t total_bf16_elems = static_cast<size_t>(rlm.weights_bytes / sizeof(__nv_bfloat16));
        runtime_lora_num_slots_ = rlm.num_slots;
        runtime_lora_max_rank_ = rlm.max_rank;
        lora_row_think_cap_ = rlm.row_think_cap;
        d_runtime_lora_weights_ =
            arena_.alloc_typed<__nv_bfloat16>(total_bf16_elems, "runtime_lora_weights");
        d_active_lora_slots_ =
            arena_.alloc_typed<RuntimeLoRASlotDesc>(size_t(rlm.num_slots), "runtime_lora_slots");
        d_lora_tmp_ =
            arena_.alloc_typed<float>(3 * size_t(max_chunk_) * size_t(rlm.max_rank), "runtime_lora_tmp");
        d_lora_row_think_flags_ =
            arena_.alloc_typed<uint8_t>(size_t(rlm.row_think_cap), "runtime_lora_think_flags");
        rt_lora_weights_arena_off = static_cast<uint64_t>(
            reinterpret_cast<uintptr_t>(d_runtime_lora_weights_) - reinterpret_cast<uintptr_t>(arena_.base()));
        rt_lora_weights_bytes = rlm.weights_bytes;
        rt_lora_active_slots_off = static_cast<uint64_t>(
            reinterpret_cast<uintptr_t>(d_active_lora_slots_) - reinterpret_cast<uintptr_t>(arena_.base()));
        rt_lora_tmp_off = static_cast<uint64_t>(
            reinterpret_cast<uintptr_t>(d_lora_tmp_) - reinterpret_cast<uintptr_t>(arena_.base()));
        rt_lora_think_flags_off = static_cast<uint64_t>(
            reinterpret_cast<uintptr_t>(d_lora_row_think_flags_) - reinterpret_cast<uintptr_t>(arena_.base()));
        bool offs_ok =
            (rt_lora_weights_arena_off == rlm.weights_arena_off) &&
            (rt_lora_active_slots_off == rlm.active_slots_arena_off) &&
            (rt_lora_tmp_off == rlm.tmp_arena_off) &&
            (rt_lora_think_flags_off == rlm.think_flags_arena_off);
        const uint64_t wl_end = rt_lora_weights_arena_off + rt_lora_weights_bytes;
        host_lora_slot_tables_.assign(rlm.slot_tables.size(), std::vector<RuntimeLoRASlotDesc>(size_t(rlm.num_slots)));
        for (size_t t = 0; offs_ok && t < rlm.slot_tables.size(); ++t) {
            if (rlm.slot_tables[t].size() != static_cast<size_t>(rlm.num_slots)) {
                offs_ok = false;
                break;
            }
            for (size_t s = 0; s < rlm.slot_tables[t].size(); ++s) {
                const auto& sr = rlm.slot_tables[t][s];
                auto& dst = host_lora_slot_tables_[t][s];
                dst = {};
                auto dec_rt = [&](const mslot::MslotPtrRef& pr, const __nv_bfloat16*& p_out) -> bool {
                    if (!pr.valid) { p_out = nullptr; return true; }
                    if (pr.arena_off < rt_lora_weights_arena_off || pr.arena_off >= wl_end) return false;
                    p_out = reinterpret_cast<const __nv_bfloat16*>(
                        static_cast<uint8_t*>(arena_.base()) + pr.arena_off);
                    return true;
                };
                if (!dec_rt(sr.a, dst.a) || !dec_rt(sr.b, dst.b)) {
                    offs_ok = false;
                    break;
                }
                dst.scale = sr.scale;
                dst.rank = sr.rank;
                dst.in_dim = sr.in_dim;
                dst.out_dim = sr.out_dim;
                dst.phase_gate = sr.phase_gate;
            }
        }
        if (!offs_ok) {
            std::fprintf(stderr,
                "[mslot] MISS %s (reason=rt_lora_ptr_reloc_failed, fp=%s) — falling back to Safetensors\n",
                mslot_path.c_str(), mslot_fp_hex.c_str());
            std::fflush(stderr);
            init_impl(model_dir, opt, /*allow_mslot=*/false);
            return;
        }
        active_lora_row_think_flags_ = d_lora_row_think_flags_;
        HF_CUDA_CHECK(cudaHostAlloc(
            &h_lora_row_think_flags_,
            size_t(kLoraThinkRingSlots) * size_t(lora_row_think_cap_) * sizeof(uint8_t),
            cudaHostAllocDefault));
        std::memset(
            h_lora_row_think_flags_, 0,
            size_t(kLoraThinkRingSlots) * size_t(lora_row_think_cap_) * sizeof(uint8_t));
        HF_CUDA_CHECK(cudaMemsetAsync(
            d_lora_row_think_flags_, 0, size_t(lora_row_think_cap_) * sizeof(uint8_t), stream_));
        lora_think_ring_slot_ = 0;
        lora_phase_state_ = (inst_open_id_ >= 0 && inst_close_id_ >= 0) ? 0u : 2u;
        runtime_lora_vram_bytes_ = static_cast<size_t>(rlm.total_vram_bytes);
        scratch_lora_slot_table_.resize(size_t(rlm.num_slots));
        runtime_lora_names_ = rlm.names;
        runtime_lora_scales_ = rlm.scales;
        runtime_lora_phase_gates_.clear();
        for (uint8_t g : rlm.phase_gates) {
            runtime_lora_phase_gates_.push_back(static_cast<LoRAPhaseGate>(g));
        }
        runtime_lora_index_.clear();
        for (size_t i = 0; i < runtime_lora_names_.size(); ++i) {
            runtime_lora_index_.emplace(runtime_lora_names_[i], static_cast<int>(i + 1));
        }
        runtime_lora_hashes_ = rlm.hashes;
        runtime_lora_content_hashes_ = rlm.content_hashes;
        // Allocate per-adapter device descriptor tables + fixed table-pointer outside static arena
        // so existing .mslot moe_vram_off/moe_vram_rem stay bit-exact!
        const size_t n_tables = host_lora_slot_tables_.size();
        d_slot2_tables_.assign(n_tables, nullptr);
        d_slot2_tables_[0] = d_active_lora_slots_;
        for (size_t t = 1; t < n_tables; ++t) {
            HF_CUDA_CHECK(cudaMalloc(&d_slot2_tables_[t], size_t(rlm.num_slots) * sizeof(RuntimeLoRASlotDesc)));
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_slot2_tables_[t], host_lora_slot_tables_[t].data(),
                size_t(rlm.num_slots) * sizeof(RuntimeLoRASlotDesc),
                cudaMemcpyHostToDevice, stream_));
        }
        slot2_resident_.assign(n_tables, true);
        lora_hotpool_used_bytes_ = static_cast<size_t>(rlm.weights_bytes);
        {
            void* hp = nullptr;
            if (cudaHostAlloc(&hp, sizeof(RuntimeLoRASlotDesc*), cudaHostAllocMapped) == cudaSuccess && hp != nullptr) {
                void* dp = nullptr;
                if (cudaHostGetDevicePointer(&dp, hp, 0) == cudaSuccess && dp != nullptr) {
                    h_slot2_active_table_ptr_ = reinterpret_cast<const RuntimeLoRASlotDesc**>(hp);
                    d_slot2_active_table_ptr_ = reinterpret_cast<const RuntimeLoRASlotDesc**>(dp);
                    *h_slot2_active_table_ptr_ = d_slot2_tables_[0];
                    slot2_ptr_mapped_ = true;
                } else {
                    (void)cudaGetLastError();
                    (void)cudaFreeHost(hp);
                }
            } else {
                (void)cudaGetLastError();
            }
            if (!d_slot2_active_table_ptr_) {
                HF_CUDA_CHECK(cudaMalloc(&d_slot2_active_table_ptr_, sizeof(RuntimeLoRASlotDesc*)));
                const RuntimeLoRASlotDesc* p0 = d_slot2_tables_[0];
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_slot2_active_table_ptr_, &p0, sizeof(p0), cudaMemcpyHostToDevice, stream_));
            }
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_active_lora_slots_, host_lora_slot_tables_[0].data(),
            size_t(rlm.num_slots) * sizeof(RuntimeLoRASlotDesc),
            cudaMemcpyHostToDevice, stream_));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        has_runtime_lora_ = true;
        {
            std::lock_guard<std::mutex> lk(active_lora_mtx_);
            active_runtime_lora_idx_ = 0;
            active_runtime_lora_phase_gate_ = LoRAPhaseGate::All;
            active_runtime_lora_name_.clear();
            slot2_active_hash_ = {};
            recompute_combined_lora_hash_locked();
        }
        active_prefix_adapter_hash_ = {};
        std::fprintf(stderr,
            "[lora-hotpool] %zu Slot-2 adapters resident (%.1f/%zu MiB VRAM, 0 us swap)\n",
            runtime_lora_names_.size(),
            double(lora_hotpool_used_bytes_) / (1024.0 * 1024.0),
            lora_hotpool_cap_mib_);
        std::fprintf(stderr,
            "[nemochonk] Runtime LoRA dispatch: mtiled=%d fused_3slot=%d qkv_2stage=%d single_pass=%d\n",
            lora_coalesced_mtiled_enabled() ? 1 : 0,
            lora_fused_multislot_enabled() ? 1 : 0,
            lora_qkv_2stage_enabled() ? 1 : 0,
            lora_single_pass_enabled() ? 1 : 0);
        std::fflush(stderr);
    } else if ((!mslot_hit || (mslot_v3_lora_ && !mslot_open.meta.rt_lora.present)) &&
               (!opt_.lora_slot0_spec.empty() || !opt_.lora_slot1_spec.empty() || !opt_.runtime_lora_spec.empty())) {
        if (mslot_hit && mslot_v3_lora_) {
            // Re-bind all runtime LoRA slot indices cleanly after restoring the base .mslot v3 arena.
            for (auto& bw : blocks_) {
                bw.lora_slot_gdp_wq = -1;
                bw.lora_slot_gdp_wk = -1;
                bw.lora_slot_gdp_wv = -1;
                bw.lora_slot_gdp_wo_gate = -1;
                bw.lora_slot_gdp_wo = -1;
                bw.lora_slot_dsa_wq = -1;
                bw.lora_slot_dsa_wk = -1;
                bw.lora_slot_dsa_wv = -1;
                bw.lora_slot_dsa_wo = -1;
                bw.lora_slot_idx_wq_b = -1;
                bw.lora_slot_idx_wk = -1;
                bw.lora_slot_dense_w1 = -1;
                bw.lora_slot_dense_w2 = -1;
                bw.lora_slot_shexp_w1 = -1;
                bw.lora_slot_shexp_w2 = -1;
                bw.lora_slot_routed_down = -1;
                bw.lora_slot_routed_up = -1;
            }
        }
        rt_lora_arena_start = arena_.used();
        const auto rt_t0 = std::chrono::steady_clock::now();
        const std::vector<NamedLoRASpec> rt_specs = opt_.runtime_lora_spec.empty()
            ? std::vector<NamedLoRASpec>{}
            : parse_named_lora_specs(opt_.runtime_lora_spec, opt_.runtime_lora_scale);
        const std::vector<SwiftLoRASpec> s0_specs = opt_.lora_slot0_spec.empty()
            ? std::vector<SwiftLoRASpec>{}
            : parse_lora_specs(opt_.lora_slot0_spec, 1.0f);
        const std::vector<SwiftLoRASpec> s1_specs = opt_.lora_slot1_spec.empty()
            ? std::vector<SwiftLoRASpec>{}
            : parse_lora_specs(opt_.lora_slot1_spec, 1.0f);
        if (s0_specs.size() > 1) {
            throw std::runtime_error("SwiftLoRA(--lora-slot0): expected exactly one adapter dir[:scale]");
        }
        if (s1_specs.size() > 1) {
            throw std::runtime_error("SwiftLoRA(--lora-slot1): expected exactly one adapter dir[:scale]");
        }
        if (!s0_specs.empty() || !s1_specs.empty() || !rt_specs.empty()) {
            // Map every supported canonical weight name in blocks_ to its (slot_ref, out_dim, in_dim).
            struct TargetBinding {
                int* slot_ptr = nullptr;
                int out_dim = 0;
                int in_dim = 0;
            };
            std::unordered_map<std::string, TargetBinding> bindings;
            auto bind_mat = [&](const std::string& key, int* slot_ptr, int rows, int cols) {
                bindings.emplace(key, TargetBinding{slot_ptr, rows, cols});
            };
            for (auto& bw : blocks_) {
                const auto& sp = bw.spec;
                const std::string mp = "layers." + std::to_string(sp.mixer_sublayer_idx) + ".";
                if (sp.is_gdp) {
                    bind_mat(mp + "attention.wq.weight",      &bw.lora_slot_gdp_wq,      gdp_q_dim,  H);
                    bind_mat(mp + "attention.wk.weight",      &bw.lora_slot_gdp_wk,      gdp_k_dim,  H);
                    bind_mat(mp + "attention.wv.weight",      &bw.lora_slot_gdp_wv,      gdp_v_dim,  H);
                    bind_mat(mp + "attention.wo_gate.weight", &bw.lora_slot_gdp_wo_gate, gdp_vo_dim, H);
                    bind_mat(mp + "attention.wo.weight",      &bw.lora_slot_gdp_wo,      H,          gdp_vo_dim);
                } else {
                    bind_mat(mp + "attention.wq.weight", &bw.lora_slot_dsa_wq, dsa_q_dim,  H);
                    bind_mat(mp + "attention.wk.weight", &bw.lora_slot_dsa_wk, dsa_kv_dim, H);
                    bind_mat(mp + "attention.wv.weight", &bw.lora_slot_dsa_wv, dsa_kv_dim, H);
                    bind_mat(mp + "attention.wo.weight", &bw.lora_slot_dsa_wo, H,          dsa_q_dim);
                    if (sp.has_indexer) {
                        bind_mat(mp + "attention.indexer.wq_b.weight", &bw.lora_slot_idx_wq_b,
                                 cfg_.dsa_n_heads * cfg_.dsa_head_dim, H);
                        bind_mat(mp + "attention.indexer.wk.weight",   &bw.lora_slot_idx_wk,
                                 cfg_.dsa_head_dim, H);
                    }
                }
                if (sp.ffn_type == FfnType::Dense) {
                    const std::string fp = "layers." + std::to_string(sp.ffn_sublayer_idx) + ".";
                    bind_mat(fp + "ffn.ffn.w1.weight", &bw.lora_slot_dense_w1, cfg_.hidden_dim, H);
                    bind_mat(fp + "ffn.ffn.w2.weight", &bw.lora_slot_dense_w2, H, cfg_.hidden_dim);
                } else if (sp.ffn_type == FfnType::Moe) {
                    bind_mat(mp + "shared_experts.w1.weight",        &bw.lora_slot_shexp_w1,    sh_ff, H);
                    bind_mat(mp + "shared_experts.w2.weight",        &bw.lora_slot_shexp_w2,    H, sh_ff);
                    bind_mat(mp + "routed_expert_down_proj.weight",  &bw.lora_slot_routed_down, cfg_.moe_latent_dim, H);
                    bind_mat(mp + "routed_expert_up_proj.weight",    &bw.lora_slot_routed_up,   H, cfg_.moe_latent_dim);
                }
            }

            // Load all adapters on CPU with allow_gdp=true.
            struct LoadedRtAdapter {
                NamedLoRASpec spec;
                SwiftLoRAAdapter adapter;
                Hash128 content_hash{};
                Hash128 hash{};
                size_t weight_elems = 0;
            };
            std::unordered_map<std::string, int> key_to_slot;
            std::vector<std::string> slot_keys;
            int max_rank = 0;
            auto align16 = [](size_t n) -> size_t { return (n + 15ULL) & ~15ULL; };
            auto register_adapter_targets = [&](const std::string& label, const SwiftLoRAAdapter& ad) -> size_t {
                size_t elems = 0;
                for (const auto& tp : ad.targets()) {
                    auto bit = bindings.find(tp.mistral_weight_name);
                    if (bit == bindings.end()) {
                        throw std::runtime_error(
                            "SwiftLoRA(" + label + "): target '" +
                            tp.mistral_weight_name + "' does not match any supported matrix in model");
                    }
                    const TargetBinding& tb = bit->second;
                    if (tp.out_dim != tb.out_dim || tp.in_dim != tb.in_dim) {
                        throw std::runtime_error(
                            "SwiftLoRA(" + label + "): shape mismatch for '" +
                            tp.mistral_weight_name + "': adapter [" + std::to_string(tp.out_dim) +
                            "," + std::to_string(tp.in_dim) + "] != model [" +
                            std::to_string(tb.out_dim) + "," + std::to_string(tb.in_dim) + "]");
                    }
                    auto sit = key_to_slot.find(tp.mistral_weight_name);
                    if (sit == key_to_slot.end()) {
                        const int new_slot = static_cast<int>(slot_keys.size());
                        key_to_slot.emplace(tp.mistral_weight_name, new_slot);
                        slot_keys.push_back(tp.mistral_weight_name);
                        *tb.slot_ptr = new_slot;
                    }
                    elems += align16(size_t(tp.rank) * size_t(tp.in_dim)) +
                             align16(size_t(tp.out_dim) * size_t(tp.rank));
                }
                return elems;
            };
            auto adapter_display_name = [](const std::string& dir) -> std::string {
                std::filesystem::path p(dir);
                std::string nm = p.filename().string();
                if (nm.empty() && p.has_parent_path()) nm = p.parent_path().filename().string();
                return nm.empty() ? dir : nm;
            };

            // Slot 0 (OPSDC Always-On Reversible Adapter, alpha0 in [0.0, 1.15])
            LoadedRtAdapter loaded_s0;
            bool s0_present = false;
            if (!s0_specs.empty()) {
                loaded_s0.spec.name = adapter_display_name(s0_specs[0].dir);
                loaded_s0.spec.dir = s0_specs[0].dir;
                loaded_s0.spec.scale = clamp_slot0_alpha(s0_specs[0].scale);
                loaded_s0.adapter.load(s0_specs[0].dir, cfg_, /*user_lora_scale=*/1.0f, /*allow_gdp=*/true);
                loaded_s0.content_hash = hash_lora_adapter_content(loaded_s0.adapter);
                max_rank = std::max(max_rank, loaded_s0.adapter.r);
                loaded_s0.weight_elems = register_adapter_targets("--lora-slot0", loaded_s0.adapter);
                s0_present = (loaded_s0.weight_elems > 0);
            }

            // Slot 1 (Living Core delta_t Locked Always-On Adapter)
            LoadedRtAdapter loaded_s1;
            bool s1_present = false;
            if (!s1_specs.empty()) {
                loaded_s1.spec.name = adapter_display_name(s1_specs[0].dir);
                loaded_s1.spec.dir = s1_specs[0].dir;
                loaded_s1.spec.scale = s1_specs[0].scale;
                loaded_s1.adapter.load(s1_specs[0].dir, cfg_, s1_specs[0].scale, /*allow_gdp=*/true);
                loaded_s1.content_hash = hash_lora_adapter_content(loaded_s1.adapter);
                loaded_s1.hash = derive_runtime_lora_hash(
                    loaded_s1.content_hash, s1_specs[0].scale, LoRAPhaseGate::All);
                max_rank = std::max(max_rank, loaded_s1.adapter.r);
                loaded_s1.weight_elems = register_adapter_targets("--lora-slot1", loaded_s1.adapter);
                s1_present = (loaded_s1.weight_elems > 0);
            }

            // Slot 2 (Domain Cartridge Hot-Pool)
            std::vector<LoadedRtAdapter> loaded;
            loaded.reserve(rt_specs.size());
            std::vector<size_t> s2_weight_bytes;
            s2_weight_bytes.reserve(rt_specs.size());
            for (const auto& sp : rt_specs) {
                LoadedRtAdapter la;
                la.spec = sp;
                la.adapter.load(sp.dir, cfg_, sp.scale, /*allow_gdp=*/true);
                la.content_hash = hash_lora_adapter_content(la.adapter);
                la.hash = derive_runtime_lora_hash(
                    la.content_hash, sp.scale, static_cast<LoRAPhaseGate>(sp.phase_gate));
                max_rank = std::max(max_rank, la.adapter.r);
                la.weight_elems = register_adapter_targets("--lora-runtime '" + sp.name + "'", la.adapter);
                s2_weight_bytes.push_back(la.weight_elems * sizeof(__nv_bfloat16));
                loaded.push_back(std::move(la));
            }

            const HotPoolPlan hp = plan_slot2_hotpool(s2_weight_bytes, lora_hotpool_cap_mib_);
            size_t total_resident_s2_elems = 0;
            size_t max_cold_s2_elems = 0;
            for (size_t ai = 0; ai < loaded.size(); ++ai) {
                if (hp.resident[ai]) total_resident_s2_elems += loaded[ai].weight_elems;
                else max_cold_s2_elems = std::max(max_cold_s2_elems, loaded[ai].weight_elems);
            }

            const int num_slots = static_cast<int>(slot_keys.size());
            if (num_slots > 0 && max_rank > 0) {
                runtime_lora_num_slots_ = num_slots;
                runtime_lora_max_rank_ = max_rank;
                lora_row_think_cap_ = std::max(max_chunk_, std::max(moe_super_batch_, 16));
                // Match warm .mslot restore allocation order exactly:
                //   weights -> active_slots -> tmp -> think_flags (before optional slot0/slot1).
                if (!loaded.empty()) {
                    if (total_resident_s2_elems > 0) {
                        d_runtime_lora_weights_ =
                            arena_.alloc_typed<__nv_bfloat16>(total_resident_s2_elems, "runtime_lora_weights");
                    }
                    d_active_lora_slots_ =
                        arena_.alloc_typed<RuntimeLoRASlotDesc>(size_t(num_slots), "runtime_lora_slots");
                }
                d_lora_tmp_ =
                    arena_.alloc_typed<float>(3 * size_t(max_chunk_) * size_t(max_rank), "runtime_lora_tmp");
                d_lora_row_think_flags_ =
                    arena_.alloc_typed<uint8_t>(size_t(lora_row_think_cap_), "runtime_lora_think_flags");
                active_lora_row_think_flags_ = d_lora_row_think_flags_;
                HF_CUDA_CHECK(cudaHostAlloc(
                    &h_lora_row_think_flags_,
                    size_t(kLoraThinkRingSlots) * size_t(lora_row_think_cap_) * sizeof(uint8_t),
                    cudaHostAllocDefault));
                std::memset(
                    h_lora_row_think_flags_, 0,
                    size_t(kLoraThinkRingSlots) * size_t(lora_row_think_cap_) * sizeof(uint8_t));
                HF_CUDA_CHECK(cudaMemsetAsync(
                    d_lora_row_think_flags_, 0, size_t(lora_row_think_cap_) * sizeof(uint8_t), stream_));
                lora_think_ring_slot_ = 0;
                lora_phase_state_ = (inst_open_id_ >= 0 && inst_close_id_ >= 0) ? 0u : 2u;

                auto pack_tp_ab_bf16 = [](
                    const SwiftLoRAAdapter::TargetPair& tp,
                    uint16_t* dst_a,
                    uint16_t* dst_b,
                    const char* ctx)
                {
                    if (tp.rank < 0 || tp.in_dim < 0 || tp.out_dim < 0) {
                        throw std::runtime_error(
                            "SwiftLoRA(" + std::string(ctx) + "): target '" +
                            tp.mistral_weight_name + "' has negative dimensions");
                    }
                    const size_t a_ne = size_t(tp.rank) * size_t(tp.in_dim);
                    const size_t b_ne = size_t(tp.out_dim) * size_t(tp.rank);
                    if (tp.a.size() < a_ne || tp.b.size() < b_ne) {
                        if (tp.int8_payload.populated) {
                            throw std::runtime_error(
                                "SwiftLoRA(" + std::string(ctx) + "): target '" +
                                tp.mistral_weight_name +
                                "' carries INT8 device payload (NEFON_LORA_INT8_DEVICE=1) without FP32 A/B buffers; "
                                "refusing OOB read during BF16 runtime upload");
                        }
                        throw std::runtime_error(
                            "SwiftLoRA(" + std::string(ctx) + "): target '" +
                            tp.mistral_weight_name + "' has truncated FP32 A/B buffers (a=" +
                            std::to_string(tp.a.size()) + "/" + std::to_string(a_ne) +
                            ", b=" + std::to_string(tp.b.size()) + "/" + std::to_string(b_ne) + ")");
                    }
                    for (size_t i = 0; i < a_ne; ++i) dst_a[i] = nemochonk_f32_to_bf16_bits(tp.a[i]);
                    for (size_t i = 0; i < b_ne; ++i) dst_b[i] = nemochonk_f32_to_bf16_bits(tp.b[i]);
                };

                auto pack_and_upload_fixed_slot = [&](
                    const LoadedRtAdapter& la,
                    float alpha_mult,
                    __nv_bfloat16*& d_w_out,
                    RuntimeLoRASlotDesc*& d_desc_out,
                    std::vector<RuntimeLoRASlotDesc>& base_tbl_out,
                    std::vector<RuntimeLoRASlotDesc>& active_tbl_out,
                    size_t& vram_bytes_out,
                    const char* w_tag,
                    const char* d_tag)
                {
                    d_w_out = arena_.alloc_typed<__nv_bfloat16>(la.weight_elems, w_tag);
                    d_desc_out = arena_.alloc_typed<RuntimeLoRASlotDesc>(size_t(num_slots), d_tag);
                    std::vector<uint16_t> h_pack(la.weight_elems, 0u);
                    base_tbl_out.assign(size_t(num_slots), RuntimeLoRASlotDesc{});
                    active_tbl_out.assign(size_t(num_slots), RuntimeLoRASlotDesc{});
                    size_t cur = 0;
                    for (const auto& tp : la.adapter.targets()) {
                        const int slot = key_to_slot.at(tp.mistral_weight_name);
                        const size_t a_off = cur;
                        const size_t a_ne = size_t(tp.rank) * size_t(tp.in_dim);
                        cur += align16(a_ne);
                        const size_t b_off = cur;
                        const size_t b_ne = size_t(tp.out_dim) * size_t(tp.rank);
                        cur += align16(b_ne);
                        pack_tp_ab_bf16(tp, h_pack.data() + a_off, h_pack.data() + b_off, w_tag);

                        RuntimeLoRASlotDesc desc;
                        desc.a = d_w_out + a_off;
                        desc.b = d_w_out + b_off;
                        desc.scale = la.adapter.effective_scale;
                        desc.rank = tp.rank;
                        desc.in_dim = tp.in_dim;
                        desc.out_dim = tp.out_dim;
                        desc.phase_gate = static_cast<uint32_t>(LoRAPhaseGate::All);
                        base_tbl_out[size_t(slot)] = desc;
                        if (alpha_mult > 0.0f) {
                            desc.scale = la.adapter.effective_scale * alpha_mult;
                        } else {
                            desc.scale = 0.0f;
                            desc.rank = 0;
                        }
                        active_tbl_out[size_t(slot)] = desc;
                    }
                    HF_CUDA_CHECK(cudaMemcpyAsync(
                        d_w_out, h_pack.data(), la.weight_elems * sizeof(__nv_bfloat16),
                        cudaMemcpyHostToDevice, stream_));
                    HF_CUDA_CHECK(cudaMemcpyAsync(
                        d_desc_out, active_tbl_out.data(),
                        size_t(num_slots) * sizeof(RuntimeLoRASlotDesc),
                        cudaMemcpyHostToDevice, stream_));
                    vram_bytes_out = la.weight_elems * sizeof(__nv_bfloat16) +
                                     size_t(num_slots) * sizeof(RuntimeLoRASlotDesc);
                };

                if (s0_present) {
                    slot0_alpha_ = loaded_s0.spec.scale;
                    slot0_base_scale_ = 1.0f;
                    slot0_name_ = loaded_s0.spec.name;
                    slot0_content_hash_ = loaded_s0.content_hash;
                    pack_and_upload_fixed_slot(
                        loaded_s0, slot0_alpha_,
                        d_slot0_weights_, d_slot0_slots_,
                        host_slot0_base_table_, host_slot0_table_,
                        slot0_vram_bytes_, "slot0_lora_weights", "slot0_lora_slots");
                    has_slot0_ = true;
                    std::fprintf(stderr,
                        "[nemochonk] Slot 0 (OPSDC) loaded: '%s', alpha0=%.2f, r=%d, %zu targets, %.2f MiB VRAM\n",
                        slot0_name_.c_str(), slot0_alpha_, loaded_s0.adapter.r,
                        loaded_s0.adapter.num_targets(), double(slot0_vram_bytes_) / (1024.0 * 1024.0));
                }

                if (s1_present) {
                    slot1_scale_ = loaded_s1.spec.scale;
                    slot1_name_ = loaded_s1.spec.name;
                    slot1_hash_ = loaded_s1.hash;
                    std::vector<RuntimeLoRASlotDesc> s1_base_unused;
                    pack_and_upload_fixed_slot(
                        loaded_s1, 1.0f,
                        d_slot1_weights_, d_slot1_slots_,
                        s1_base_unused, host_slot1_table_,
                        slot1_vram_bytes_, "slot1_lora_weights", "slot1_lora_slots");
                    has_slot1_ = true;
                    std::fprintf(stderr,
                        "[nemochonk] Slot 1 (Living Core) loaded: '%s', scale=%.2f, r=%d, %zu targets, %.2f MiB VRAM\n",
                        slot1_name_.c_str(), slot1_scale_, loaded_s1.adapter.r,
                        loaded_s1.adapter.num_targets(), double(slot1_vram_bytes_) / (1024.0 * 1024.0));
                }

                // W11-3 Blocker 5: opt-in K1s_int8 device staging into rt_lora_ (NEFON_LORA_INT8_DEVICE=1).
                lora_int8_device_enabled_ = hf::nemochonk::lora_int8_device_enabled();
                rt_lora_.clear();
                if (lora_int8_device_enabled_ && (s0_present || s1_present || !loaded.empty())) {
                    std::unordered_map<std::string, const SwiftLoRAAdapter::TargetPair*> s0_map, s1_map, s2_map;
                    if (s0_present) {
                        for (const auto& tp : loaded_s0.adapter.targets()) s0_map[tp.mistral_weight_name] = &tp;
                    }
                    if (s1_present) {
                        for (const auto& tp : loaded_s1.adapter.targets()) s1_map[tp.mistral_weight_name] = &tp;
                    }
                    if (!loaded.empty()) {
                        for (const auto& tp : loaded[0].adapter.targets()) s2_map[tp.mistral_weight_name] = &tp;
                    }
                    size_t k1s_ok = 0;
                    for (size_t s = 0; s < slot_keys.size(); ++s) {
                        const auto& key = slot_keys[s];
                        const auto* p0 = s0_map.count(key) ? s0_map[key] : nullptr;
                        const auto* p1 = s1_map.count(key) ? s1_map[key] : nullptr;
                        const auto* p2 = s2_map.count(key) ? s2_map[key] : nullptr;
                        const auto* ref = p0 ? p0 : (p1 ? p1 : p2);
                        if (!ref) continue;
                        std::string k1s_err;
                        const float sc0 = s0_present ? loaded_s0.adapter.effective_scale : 0.0f;
                        const float sc1 = s1_present ? loaded_s1.adapter.effective_scale : 0.0f;
                        const float sc2 = (!loaded.empty()) ? loaded[0].adapter.effective_scale : 0.0f;
                        if (rt_lora_.prepare_k1s_int8_3slot_pairs(
                                static_cast<int>(s), ref->out_dim,
                                p0, sc0, p1, sc1, p2, sc2,
                                /*enable_dual_hi=*/false, 0, &k1s_err)) {
                            ++k1s_ok;
                        }
                    }
                    if (k1s_ok > 0) {
                        rt_lora_.log_k1s_int8_staging_summary();
                    }
                }

                if (!loaded.empty()) {
                    runtime_lora_vram_bytes_ =
                        total_resident_s2_elems * sizeof(__nv_bfloat16) +
                        size_t(num_slots) * sizeof(RuntimeLoRASlotDesc) +
                        3 * size_t(max_chunk_) * size_t(max_rank) * sizeof(float) +
                        size_t(lora_row_think_cap_) * sizeof(uint8_t);
                    rt_lora_weights_arena_off = d_runtime_lora_weights_
                        ? static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_runtime_lora_weights_) - reinterpret_cast<uintptr_t>(arena_.base()))
                        : 0;
                    rt_lora_weights_bytes = static_cast<uint64_t>(total_resident_s2_elems * sizeof(__nv_bfloat16));
                    rt_lora_active_slots_off = static_cast<uint64_t>(
                        reinterpret_cast<uintptr_t>(d_active_lora_slots_) - reinterpret_cast<uintptr_t>(arena_.base()));
                    rt_lora_tmp_off = static_cast<uint64_t>(
                        reinterpret_cast<uintptr_t>(d_lora_tmp_) - reinterpret_cast<uintptr_t>(arena_.base()));
                    rt_lora_think_flags_off = static_cast<uint64_t>(
                        reinterpret_cast<uintptr_t>(d_lora_row_think_flags_) - reinterpret_cast<uintptr_t>(arena_.base()));

                    std::vector<uint16_t> h_bf16_pack(total_resident_s2_elems, 0u);
                    host_lora_slot_tables_.assign(loaded.size() + 1, std::vector<RuntimeLoRASlotDesc>(size_t(num_slots)));
                    host_slot2_cold_weights_.assign(loaded.size() + 1, {});
                    slot2_resident_.assign(loaded.size() + 1, false);
                    slot2_resident_[0] = true;
                    d_slot2_tables_.assign(loaded.size() + 1, nullptr);
                    d_slot2_tables_[0] = d_active_lora_slots_;
                    scratch_lora_slot_table_.resize(size_t(num_slots));
                    scratch_slot2_cold_table_.resize(size_t(num_slots));
                    runtime_lora_names_.clear();
                    runtime_lora_scales_.clear();
                    runtime_lora_scales_.push_back(0.0f);
                    runtime_lora_phase_gates_.clear();
                    runtime_lora_index_.clear();
                    runtime_lora_hashes_.clear();
                    runtime_lora_hashes_.push_back(Hash128{}); // index 0 = base ""
                    runtime_lora_content_hashes_.clear();
                    runtime_lora_content_hashes_.push_back(Hash128{}); // index 0 = base ""

                    if (max_cold_s2_elems > 0) {
                        d_slot2_cold_weights_ =
                            arena_.alloc_typed<__nv_bfloat16>(max_cold_s2_elems, "slot2_cold_weights");
                        d_slot2_cold_slots_ =
                            arena_.alloc_typed<RuntimeLoRASlotDesc>(size_t(num_slots), "slot2_cold_slots");
                    }

                    size_t cursor = 0;
                    for (size_t ai = 0; ai < loaded.size(); ++ai) {
                        const auto& la = loaded[ai];
                        const int tbl_idx = static_cast<int>(ai + 1);
                        const LoRAPhaseGate gate = static_cast<LoRAPhaseGate>(la.spec.phase_gate);
                        runtime_lora_names_.push_back(la.spec.name);
                        runtime_lora_scales_.push_back(la.spec.scale);
                        runtime_lora_phase_gates_.push_back(gate);
                        runtime_lora_index_.emplace(la.spec.name, tbl_idx);
                        runtime_lora_hashes_.push_back(la.hash);
                        runtime_lora_content_hashes_.push_back(la.content_hash);

                        auto& table = host_lora_slot_tables_[size_t(tbl_idx)];
                        if (hp.resident[ai]) {
                            slot2_resident_[size_t(tbl_idx)] = true;
                            for (const auto& tp : la.adapter.targets()) {
                                const int slot = key_to_slot.at(tp.mistral_weight_name);
                                const size_t a_off = cursor;
                                const size_t a_ne = size_t(tp.rank) * size_t(tp.in_dim);
                                cursor += align16(a_ne);

                                const size_t b_off = cursor;
                                const size_t b_ne = size_t(tp.out_dim) * size_t(tp.rank);
                                cursor += align16(b_ne);
                                pack_tp_ab_bf16(
                                    tp, h_bf16_pack.data() + a_off, h_bf16_pack.data() + b_off,
                                    la.spec.name.c_str());

                                RuntimeLoRASlotDesc desc;
                                desc.a = d_runtime_lora_weights_ + a_off;
                                desc.b = d_runtime_lora_weights_ + b_off;
                                desc.scale = la.adapter.effective_scale;
                                desc.rank = tp.rank;
                                desc.in_dim = tp.in_dim;
                                desc.out_dim = tp.out_dim;
                                desc.phase_gate = static_cast<uint32_t>(gate);
                                table[size_t(slot)] = desc;
                            }
                            HF_CUDA_CHECK(cudaMalloc(
                                &d_slot2_tables_[size_t(tbl_idx)],
                                size_t(num_slots) * sizeof(RuntimeLoRASlotDesc)));
                            HF_CUDA_CHECK(cudaMemcpyAsync(
                                d_slot2_tables_[size_t(tbl_idx)], table.data(),
                                size_t(num_slots) * sizeof(RuntimeLoRASlotDesc),
                                cudaMemcpyHostToDevice, stream_));
                        } else {
                            // Cold host-side adapter exceeding hot-pool budget; stages into d_slot2_cold_weights_ on switch.
                            auto& cold_pack = host_slot2_cold_weights_[size_t(tbl_idx)];
                            cold_pack.assign(la.weight_elems, 0u);
                            size_t ccur = 0;
                            for (const auto& tp : la.adapter.targets()) {
                                const int slot = key_to_slot.at(tp.mistral_weight_name);
                                const size_t a_off = ccur;
                                const size_t a_ne = size_t(tp.rank) * size_t(tp.in_dim);
                                ccur += align16(a_ne);
                                const size_t b_off = ccur;
                                const size_t b_ne = size_t(tp.out_dim) * size_t(tp.rank);
                                ccur += align16(b_ne);
                                pack_tp_ab_bf16(
                                    tp, cold_pack.data() + a_off, cold_pack.data() + b_off,
                                    la.spec.name.c_str());
                                RuntimeLoRASlotDesc desc;
                                desc.a = d_slot2_cold_weights_ + a_off;
                                desc.b = d_slot2_cold_weights_ + b_off;
                                desc.scale = la.adapter.effective_scale;
                                desc.rank = tp.rank;
                                desc.in_dim = tp.in_dim;
                                desc.out_dim = tp.out_dim;
                                desc.phase_gate = static_cast<uint32_t>(gate);
                                table[size_t(slot)] = desc;
                            }
                            std::fprintf(stderr,
                                "[lora-hotpool] '%s' (%.1f MiB) exceeds hot-pool cap (%zu MiB) — kept host-side\n",
                                la.spec.name.c_str(),
                                double(s2_weight_bytes[ai]) / (1024.0 * 1024.0),
                                lora_hotpool_cap_mib_);
                        }
                    }

                    if (total_resident_s2_elems > 0) {
                        HF_CUDA_CHECK(cudaMemcpyAsync(
                            d_runtime_lora_weights_, h_bf16_pack.data(),
                            total_resident_s2_elems * sizeof(__nv_bfloat16),
                            cudaMemcpyHostToDevice, stream_));
                    }
                    // Initialize active descriptor table to base ("", all rank=0).
                    HF_CUDA_CHECK(cudaMemcpyAsync(
                        d_active_lora_slots_, host_lora_slot_tables_[0].data(),
                        size_t(num_slots) * sizeof(RuntimeLoRASlotDesc),
                        cudaMemcpyHostToDevice, stream_));
                    // Zero-copy mapped host pointer for 0 us resident Slot-2 pointer swap.
                    {
                        void* hp_ptr = nullptr;
                        if (cudaHostAlloc(&hp_ptr, sizeof(RuntimeLoRASlotDesc*), cudaHostAllocMapped) == cudaSuccess && hp_ptr != nullptr) {
                            void* dp_ptr = nullptr;
                            if (cudaHostGetDevicePointer(&dp_ptr, hp_ptr, 0) == cudaSuccess && dp_ptr != nullptr) {
                                h_slot2_active_table_ptr_ = reinterpret_cast<const RuntimeLoRASlotDesc**>(hp_ptr);
                                d_slot2_active_table_ptr_ = reinterpret_cast<const RuntimeLoRASlotDesc**>(dp_ptr);
                                *h_slot2_active_table_ptr_ = d_slot2_tables_[0];
                                slot2_ptr_mapped_ = true;
                            } else {
                                (void)cudaGetLastError();
                                (void)cudaFreeHost(hp_ptr);
                            }
                        } else {
                            (void)cudaGetLastError();
                        }
                        if (!d_slot2_active_table_ptr_) {
                            HF_CUDA_CHECK(cudaMalloc(&d_slot2_active_table_ptr_, sizeof(RuntimeLoRASlotDesc*)));
                            const RuntimeLoRASlotDesc* p0 = d_slot2_tables_[0];
                            HF_CUDA_CHECK(cudaMemcpyAsync(
                                d_slot2_active_table_ptr_, &p0, sizeof(p0), cudaMemcpyHostToDevice, stream_));
                        }
                    }
                    lora_hotpool_used_bytes_ = hp.used_bytes;
                    has_runtime_lora_ = true;
                    std::fprintf(stderr,
                        "[lora-hotpool] %d Slot-2 adapters resident (%.1f/%zu MiB VRAM, 0 us swap)\n",
                        hp.resident_count,
                        double(hp.used_bytes) / (1024.0 * 1024.0),
                        lora_hotpool_cap_mib_);
                }
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_));

                {
                    std::lock_guard<std::mutex> lk(active_lora_mtx_);
                    active_runtime_lora_idx_ = 0;
                    active_runtime_lora_phase_gate_ = LoRAPhaseGate::All;
                    active_runtime_lora_name_.clear();
                    slot2_active_hash_ = {};
                    recompute_combined_lora_hash_locked();
                }
                active_prefix_adapter_hash_ = {};

                const double rt_sec = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - rt_t0).count();
                std::fprintf(stderr,
                    "[nemochonk] 3-Slot Runtime Multi-LoRA loaded: slot0=%s slot1=%s slot2=%zu adapter(s), "
                    "%d target slot(s), max_rank=%d, total=%.2f MiB VRAM in %.2f s\n",
                    has_slot0_ ? slot0_name_.c_str() : "none",
                    has_slot1_ ? slot1_name_.c_str() : "none",
                    loaded.size(), num_slots, max_rank,
                    double(slot0_vram_bytes_ + slot1_vram_bytes_ + runtime_lora_vram_bytes_) / (1024.0 * 1024.0),
                    rt_sec);
                std::fprintf(stderr,
                    "[nemochonk] Runtime LoRA dispatch: mtiled=%d fused_3slot=%d qkv_2stage=%d single_pass=%d\n",
                    lora_coalesced_mtiled_enabled() ? 1 : 0,
                    lora_fused_multislot_enabled() ? 1 : 0,
                    lora_qkv_2stage_enabled() ? 1 : 0,
                    lora_single_pass_enabled() ? 1 : 0);
                for (size_t ai = 0; ai < loaded.size(); ++ai) {
                    const auto& la = loaded[ai];
                    std::fprintf(stderr,
                        "  runtime_lora[%zu] '%s': %zu targets, r=%d, alpha=%.4g, rslora=%s, eff_scale=%.4g, phase=%s, %.2f MiB (%s)\n",
                        ai, la.spec.name.c_str(), la.adapter.num_targets(), la.adapter.r,
                        static_cast<double>(la.adapter.alpha),
                        la.adapter.use_rslora ? "true" : "false",
                        static_cast<double>(la.adapter.effective_scale),
                        lora_phase_gate_cstr(la.spec.phase_gate),
                        double(la.weight_elems * sizeof(__nv_bfloat16)) / (1024.0 * 1024.0),
                        hp.resident[ai] ? "hotpool" : "host-cold");
                }
                std::fflush(stderr);
            }
        }
    }

    // Allocate dedicated 2-stream Shared-Expert LoRA scratch BEFORE MoE pool carving & arena_.freeze().
    if (moe_shexp_parallel_dag_ && runtime_lora_max_rank_ > 0) {
        shexp_lora_tmp_rank_ = runtime_lora_max_rank_;
        d_shexp_lora_tmp_ = arena_.alloc_typed<float>(
            3ULL * size_t(verify_buf_rows_) * size_t(shexp_lora_tmp_rank_), "shexp_dag_lora_tmp");
    }

    // 6. Hand ALL remaining Static GPU Arena VRAM to NemoChonkMoePool (Tier-0 MXFP4 LRU+LFU)
    uint64_t moe_vram_off_saved = 0;
    size_t moe_vram_rem_saved = 0;
    void* moe_vram_base_saved = nullptr;
    void* moe_ws_ptr_saved = nullptr;
    if (cfg_.num_moe_layers > 0) {
        const uint64_t expected_moe_off = static_cast<uint64_t>(align_up(arena_.used(), 256));
        const size_t max_moe_rem = (arena_.capacity() > expected_moe_off)
            ? ((arena_.capacity() - expected_moe_off) & ~255ULL)
            : 0;
        size_t moe_vram_rem = (arena_.capacity() > arena_.used() + 4096)
            ? ((arena_.capacity() - arena_.used() - 4096) & ~255ULL)
            : 0;
        if (mslot_hit &&
            mslot_open.meta.moe_vram_off == expected_moe_off &&
            mslot_open.meta.moe_vram_rem <= max_moe_rem &&
            mslot_open.meta.arena_used_end <= arena_.capacity()) {
            // Honor the saved MoE span size so small runtime arena_capacity jitter (e.g. Windows DWM)
            // stays a warm .mslot hit instead of failing moe_vram_rem / arena_used equality checks.
            moe_vram_rem = static_cast<size_t>(mslot_open.meta.moe_vram_rem);
        }
        moe_vram_off_saved = expected_moe_off;
        moe_vram_rem_saved = moe_vram_rem;
        void* moe_vram_base = arena_.alloc(moe_vram_rem, "moe_tier0_vram_cache", 256);
        moe_vram_base_saved = moe_vram_base;
        const size_t moe_ram_bytes = resolve_moe_ram_budget_bytes(opt.moe_ram_gib);
        void* moe_ws_ptr = d_scratch_bf16_;
        size_t moe_ws_bytes = scratch_bf16_elems_ * sizeof(__nv_bfloat16);
        if (d_shared_big_ != nullptr && d_scratch_bf16_ != nullptr) {
            const uintptr_t sb_start = reinterpret_cast<uintptr_t>(d_shared_big_);
            const uintptr_t sc_start = reinterpret_cast<uintptr_t>(d_scratch_bf16_);
            const uintptr_t sc_end   = sc_start + moe_ws_bytes;
            if (sc_start >= sb_start && sc_start <= sb_start + shared_big_elems_ * sizeof(float) + 4096ULL) {
                moe_ws_ptr   = d_shared_big_;
                moe_ws_bytes = static_cast<size_t>(sc_end - sb_start);
            }
        }
        moe_ws_ptr_saved = moe_ws_ptr;
        if (mslot_hit) {
            std::string m_err;
            const bool layout_ok =
                (moe_vram_off_saved == mslot_open.meta.moe_vram_off) &&
                (moe_vram_rem_saved == mslot_open.meta.moe_vram_rem) &&
                (arena_.used() == mslot_open.meta.arena_used_end) &&
                moe_pool_.init_exl3_from_mslot(
                    cfg_, arena_.base(), arena_.capacity(), moe_vram_base, moe_vram_rem,
                    opt.cpu_threads, M_wide, opt.hot_file, moe_ws_ptr, moe_ws_bytes,
                    mslot_open.meta.moe, &m_err);
            if (!layout_ok) {
                std::fprintf(stderr,
                    "[mslot] MISS %s (reason=%s, fp=%s) — falling back to Safetensors\n",
                    mslot_path.c_str(),
                    m_err.empty() ? "moe_arena_layout_mismatch" : m_err.c_str(),
                    mslot_fp_hex.c_str());
                std::fflush(stderr);
                init_impl(model_dir, opt, /*allow_mslot=*/false);
                return;
            }
        } else {
            moe_pool_.init(st_, cfg_, moe_vram_base, moe_vram_rem, moe_ram_bytes,
                           opt.cpu_threads, mtp_has_moe_experts, M_wide, opt.hot_file,
                           moe_ws_ptr, moe_ws_bytes,
                           &moe_router_biases_host);
        }
        if (moe_pool_.num_layers() >= cfg_.num_moe_layers) {
            std::vector<int> resolved_ff(static_cast<size_t>(cfg_.num_moe_layers), cfg_.moe_expert_hidden_dim);
            bool any_hetero_ff = false;
            for (int l = 0; l < cfg_.num_moe_layers; ++l) {
                const int ff_l = moe_pool_.layer_ff_dim(l);
                if (ff_l > 0) {
                    resolved_ff[static_cast<size_t>(l)] = ff_l;
                    if (ff_l != cfg_.moe_expert_hidden_dim) any_hetero_ff = true;
                }
            }
            if (any_hetero_ff || !cfg_.moe_expert_hidden_dims.empty()) {
                cfg_.moe_expert_hidden_dims = std::move(resolved_ff);
            }
        }
        if (moe_pool_.is_exl3_mode() && !moe_pool_.is_full_vram_exl3()) {
            const char* env_sz  = hf::env::get("NEFON_NEMOCHONK_PSR_STRICT_ZERO");
            const char* env_cap = hf::env::get("NEFON_NEMOCHONK_PSR_CAP");
            const bool explicit_strict_zero_env =
                (env_sz != nullptr && env_sz[0] != '\0') ||
                (env_cap != nullptr && (std::strcmp(env_cap, "strict0") == 0 || std::strcmp(env_cap, "zero") == 0));
            const bool explicit_disable =
                (env_sz != nullptr && (env_sz[0] == '0' || env_sz[0] == 'n' || env_sz[0] == 'N' || env_sz[0] == 'f' || env_sz[0] == 'F'));
            const MoeCacheStats ms = moe_pool_.stats();
            const double residency_pct =
                100.0 * double(ms.vram_slots) / double(std::max<int>(1, ms.total_experts));
            if (verify_k_max_ > mtp_draft_k_) {
                std::fprintf(stderr,
                    "[nemochonk] WARNING: verify_k_max=%d > mtp_draft_k=%d added %d GDP ring slot(s) "
                    "and MoE residency is %.1f%% (%d/%d experts). Consider --verify-k-max %d to keep 100%% VRAM residency.\n",
                    verify_k_max_, mtp_draft_k_, verify_k_max_ - mtp_draft_k_,
                    residency_pct, ms.vram_slots, ms.total_experts, mtp_draft_k_);
                std::fflush(stderr);
            }
            if (moe_pool_.is_trunk_full_vram_exl3() && !explicit_disable) {
                // 100.0% of trunk experts are in VRAM! Only MTP drafter is partial ->
                // keep trunk 100% bit-exact (0 trunk PSR calls!) and apply PSR strict0 ONLY to MTP.
                // Lossless speculative verification guarantees mathematically bit-identical outputs!
                if (moe_pool_.enable_exl3_resident_only()) {
                    mtp_resident_only_psr_ = true;
                    std::fprintf(stderr,
                        "[nemochonk] EXL3 100%%-Lossless Trunk + Resident-Only MTP Fast-Path ENABLED "
                        "(%.1f%% total VRAM, %d/%d experts, 0 trunk PSR): "
                        "100%% bit-exact trunk + M=1/Verify/MTP Graphs + WMMA Prefill active!\n",
                        residency_pct, ms.vram_slots, ms.total_experts);
                    std::fflush(stderr);
                }
            } else if (psr_strict_zero_ || (!explicit_strict_zero_env && residency_pct >= 92.0)) {
                if (moe_pool_.enable_exl3_resident_only()) {
                    psr_strict_zero_ = true;
                    psr_cap_ = 0;
                    psr_protect_ = 0;
                    psr_mtp_enabled_ = true;
                    mtp_resident_only_psr_ = true;
                    std::fprintf(stderr,
                        "[nemochonk] EXL3 Resident-Only Fast-Path ENABLED (%.1f%% VRAM, %d/%d experts, PSR strict0): "
                        "100%% zero-sync GPU MoE + M=1/Verify/MTP Graphs + WMMA Prefill active!\n",
                        residency_pct, ms.vram_slots, ms.total_experts);
                    std::fflush(stderr);
                }
            }
        }
        if (opt.moe_tail_skip > 0.0f && moe_pool_.tail_skip_thresh() <= 0.0f) {
            moe_pool_.set_tail_skip_thresh(opt.moe_tail_skip);
        }

        // Pin top-K_pin highest-prior-bias experts per MoE layer via super-expert protection mask
        const int num_pool_layers = moe_pool_.num_layers();
        const int tier0_slots_per_layer =
            (num_pool_layers > 0) ? (moe_pool_.stats().vram_slots / num_pool_layers) : 0;
        const int raw_k_pin = resolve_pin_super_experts_env();
        if (raw_k_pin > 0 && tier0_slots_per_layer >= 2) {
            std::vector<int> order;
            for (int l = 0; l < num_pool_layers; ++l) {
                if (size_t(l) >= moe_router_biases_host.size()) break;
                const auto& biases = moe_router_biases_host[size_t(l)];
                const int e_l = static_cast<int>(biases.size());
                if (e_l <= 0) continue;
                const int k_pin = std::min({raw_k_pin, tier0_slots_per_layer / 2, e_l, 512});
                if (k_pin <= 0) continue;
                order.resize(size_t(e_l));
                std::iota(order.begin(), order.end(), 0);
                std::partial_sort(
                    order.begin(), order.begin() + k_pin, order.end(),
                    [&biases](int a, int b) {
                        if (biases[size_t(a)] != biases[size_t(b)]) {
                            return biases[size_t(a)] > biases[size_t(b)];
                        }
                        return a < b;
                    });
                uint32_t mask[16] = {};
                for (int i = 0; i < k_pin; ++i) {
                    const int e = order[size_t(i)];
                    if (e >= 0 && e < 512) {
                        mask[e >> 5] |= (1u << (e & 31));
                    }
                }
                moe_pool_.set_super_expert_mask(l, mask);
            }
        }
    } else if (mslot_hit && arena_.used() != mslot_open.meta.arena_used_end) {
        std::fprintf(stderr,
            "[mslot] MISS %s (reason=arena_used_mismatch, fp=%s) — falling back to Safetensors\n",
            mslot_path.c_str(), mslot_fp_hex.c_str());
        std::fflush(stderr);
        init_impl(model_dir, opt, /*allow_mslot=*/false);
        return;
    }
    if (mslot_hit && cfg_.num_moe_layers > 0 && moe_pool_.stats().ram_experts > 0 &&
        !moe_pool_.is_exl3_resident_only()) {
        // The .mslot file has no weights for RAM-resident MTP experts; only resident-only mode never reads them.
        std::fprintf(stderr,
            "[mslot] MISS %s (reason=cold_mtp_experts_need_resident_only, fp=%s) — falling back to Safetensors\n",
            mslot_path.c_str(), mslot_fp_hex.c_str());
        std::fflush(stderr);
        init_impl(model_dir, opt, /*allow_mslot=*/false);
        return;
    }
    arena_.freeze();

    // ---- Pillar #2: Cold-boot atomic .mslot save (100%-VRAM EXL3, 100%-VRAM trunk + resident-only MTP, or dense-only) ----
    if (!mslot_hit && !allow_mslot && !mslot_path.empty()) {
        std::fprintf(stderr,
            "[mslot] save skipped %s (reason=mslot_bypassed, fp=%s)\n",
            mslot_path.c_str(), mslot_fp_hex.c_str());
        std::fflush(stderr);
    } else if (!mslot_hit && allow_mslot && !mslot_path.empty()) {
        const bool eligible_moe =
            (cfg_.num_moe_layers == 0) ||
            (moe_pool_mslot_eligible(moe_pool_) &&
             (moe_pool_.stats().ram_experts == 0 || moe_pool_.is_exl3_resident_only()));
        if (!eligible_moe) {
            const MoeCacheStats ms = moe_pool_.stats();
            std::fprintf(stderr,
                "[mslot] bypass save %s (MoE pool is neither 100%% VRAM-resident EXL3 nor 100%% trunk + resident-only MTP: mode=%s, resident=%d/%d, ram_experts=%d)\n",
                mslot_path.c_str(),
                moe_pool_.is_exl3_mode() ? "exl3" : "mxfp4",
                ms.vram_slots, ms.total_experts, ms.ram_experts);
            std::fflush(stderr);
        } else {
            mslot::MslotEngineMeta sm;
            sm.weights_end_off = weights_end_off;
            sm.moe_vram_off = moe_vram_off_saved;
            sm.moe_vram_rem = moe_vram_rem_saved;
            sm.arena_capacity = arena_.capacity();
            sm.arena_used_end = arena_.used();
            sm.has_exl3_backbone = has_exl3_backbone_ ? 1u : 0u;
            sm.has_lora = has_lora_ ? 1u : 0u;
            sm.use_q4_trunk = use_q4_trunk_ ? 1u : 0u;
            sm.use_q4_lm_head = use_q4_lm_head_ ? 1u : 0u;
            sm.folded_lora_fp_hash = folded_lora_fp_hash_;
            sm.q4_trunk_matrices = q4_trunk_matrices_;
            sm.q4_trunk_vram_bytes = q4_trunk_vram_bytes_;
            sm.q4_trunk_mxfp8_equiv_bytes = q4_trunk_mxfp8_equiv_bytes_;
            sm.num_indexer_layers = num_indexer_layers_;
            sm.blk_indexer_ordinal.assign(blk_indexer_ordinal_.begin(), blk_indexer_ordinal_.end());
            sm.cfg_moe_num_experts_per_layer.assign(
                cfg_.moe_num_experts_per_layer.begin(), cfg_.moe_num_experts_per_layer.end());
            sm.cfg_moe_expert_hidden_dims.assign(
                cfg_.moe_expert_hidden_dims.begin(), cfg_.moe_expert_hidden_dims.end());
            sm.moe_router_biases_host = moe_router_biases_host;

            const uint64_t wl = weights_end_off;
            auto enc_f32 = [&](const float* p, mslot::MslotPtrRef& out) -> bool {
                return mslot_encode_ptr(p, wl, out);
            };
            auto enc_conn = [&](const WideConnectionWeights& c, mslot::MslotWideConnRef& out) -> bool {
                return enc_f32(c.read_logit, out.read_logit) &&
                       enc_f32(c.write_logit, out.write_logit) &&
                       enc_f32(c.retention_logit, out.retention_logit) &&
                       enc_f32(c.norm_w, out.norm_w);
            };
            bool enc_ok =
                enc_f32(d_final_read_logit_, sm.d_final_read_logit) &&
                enc_f32(d_final_norm_w_, sm.d_final_norm_w) &&
                mslot_encode_mat(w_output_, wl, sm.w_output);
            sm.blocks.resize(blocks_.size());
            for (size_t b = 0; enc_ok && b < blocks_.size(); ++b) {
                const auto& bw = blocks_[b];
                auto& br = sm.blocks[b];
                br.num_experts = bw.num_experts;
                enc_ok =
                    enc_conn(bw.attn_conn, br.attn_conn) &&
                    mslot_encode_mat(bw.gdp_wqkv, wl, br.gdp_wqkv) &&
                    mslot_encode_mat(bw.gdp_wq, wl, br.gdp_wq) &&
                    mslot_encode_mat(bw.gdp_wk, wl, br.gdp_wk) &&
                    mslot_encode_mat(bw.gdp_wv, wl, br.gdp_wv) &&
                    mslot_encode_mat(bw.gdp_wo_gate, wl, br.gdp_wo_gate) &&
                    mslot_encode_mat(bw.gdp_w_decay, wl, br.gdp_w_decay) &&
                    mslot_encode_mat(bw.gdp_w_beta, wl, br.gdp_w_beta) &&
                    mslot_encode_mat(bw.gdp_wo, wl, br.gdp_wo) &&
                    enc_f32(bw.gdp_conv_w, br.gdp_conv_w) &&
                    enc_f32(bw.gdp_a_log, br.gdp_a_log) &&
                    enc_f32(bw.gdp_dt_bias, br.gdp_dt_bias) &&
                    enc_f32(bw.gdp_o_norm, br.gdp_o_norm) &&
                    mslot_encode_mat(bw.dsa_wq, wl, br.dsa_wq) &&
                    mslot_encode_mat(bw.dsa_wk, wl, br.dsa_wk) &&
                    mslot_encode_mat(bw.dsa_wv, wl, br.dsa_wv) &&
                    mslot_encode_mat(bw.dsa_wo, wl, br.dsa_wo) &&
                    enc_f32(bw.idx_q_in_norm_w, br.idx_q_in_norm_w) &&
                    enc_f32(bw.idx_q_in_norm_b, br.idx_q_in_norm_b) &&
                    mslot_encode_mat(bw.idx_wq_b, wl, br.idx_wq_b) &&
                    mslot_encode_mat(bw.idx_wk, wl, br.idx_wk) &&
                    mslot_encode_mat(bw.idx_weights_proj, wl, br.idx_weights_proj) &&
                    enc_f32(bw.idx_k_norm_w, br.idx_k_norm_w) &&
                    enc_f32(bw.idx_k_norm_b, br.idx_k_norm_b) &&
                    enc_conn(bw.ffn_conn, br.ffn_conn) &&
                    mslot_encode_mat(bw.dense_w1, wl, br.dense_w1) &&
                    mslot_encode_mat(bw.dense_w2, wl, br.dense_w2) &&
                    enc_f32(bw.shortcut_read_logit, br.shortcut_read_logit) &&
                    enc_f32(bw.shortcut_norm_w, br.shortcut_norm_w) &&
                    mslot_encode_mat(bw.gate, wl, br.gate) &&
                    enc_f32(bw.router_biases, br.router_biases) &&
                    mslot_encode_mat(bw.routed_down, wl, br.routed_down) &&
                    enc_f32(bw.routed_norm, br.routed_norm) &&
                    mslot_encode_mat(bw.routed_up, wl, br.routed_up) &&
                    mslot_encode_mat(bw.shexp_w1, wl, br.shexp_w1) &&
                    mslot_encode_mat(bw.shexp_w2, wl, br.shexp_w2);
                br.lora_slot_gdp_wq = bw.lora_slot_gdp_wq;
                br.lora_slot_gdp_wk = bw.lora_slot_gdp_wk;
                br.lora_slot_gdp_wv = bw.lora_slot_gdp_wv;
                br.lora_slot_gdp_wo_gate = bw.lora_slot_gdp_wo_gate;
                br.lora_slot_gdp_wo = bw.lora_slot_gdp_wo;
                br.lora_slot_dsa_wq = bw.lora_slot_dsa_wq;
                br.lora_slot_dsa_wk = bw.lora_slot_dsa_wk;
                br.lora_slot_dsa_wv = bw.lora_slot_dsa_wv;
                br.lora_slot_dsa_wo = bw.lora_slot_dsa_wo;
                br.lora_slot_idx_wq_b = bw.lora_slot_idx_wq_b;
                br.lora_slot_idx_wk = bw.lora_slot_idx_wk;
                br.lora_slot_dense_w1 = bw.lora_slot_dense_w1;
                br.lora_slot_dense_w2 = bw.lora_slot_dense_w2;
                br.lora_slot_shexp_w1 = bw.lora_slot_shexp_w1;
                br.lora_slot_shexp_w2 = bw.lora_slot_shexp_w2;
                br.lora_slot_routed_down = bw.lora_slot_routed_down;
                br.lora_slot_routed_up = bw.lora_slot_routed_up;
            }
            if (enc_ok) {
                auto& mr = sm.mtp;
                mr.loaded = mtp_.loaded ? 1u : 0u;
                mr.is_moe = mtp_.is_moe ? 1u : 0u;
                mr.has_shortcut = mtp_.has_shortcut ? 1u : 0u;
                mr.has_moe_experts = mtp_has_moe_experts ? 1u : 0u;
                mr.num_experts = mtp_.num_experts;
                enc_ok =
                    enc_f32(mtp_.norm_e, mr.norm_e) &&
                    enc_f32(mtp_.norm_h, mr.norm_h) &&
                    mslot_encode_mat(mtp_.mtp_linear, wl, mr.mtp_linear) &&
                    enc_f32(mtp_.norm, mr.norm) &&
                    enc_f32(mtp_.attn_norm, mr.attn_norm) &&
                    mslot_encode_mat(mtp_.wq, wl, mr.wq) &&
                    mslot_encode_mat(mtp_.wk, wl, mr.wk) &&
                    mslot_encode_mat(mtp_.wv, wl, mr.wv) &&
                    mslot_encode_mat(mtp_.wo, wl, mr.wo) &&
                    enc_f32(mtp_.idx_q_in_norm_w, mr.idx_q_in_norm_w) &&
                    enc_f32(mtp_.idx_q_in_norm_b, mr.idx_q_in_norm_b) &&
                    mslot_encode_mat(mtp_.idx_wq_b, wl, mr.idx_wq_b) &&
                    mslot_encode_mat(mtp_.idx_wk, wl, mr.idx_wk) &&
                    mslot_encode_mat(mtp_.idx_weights_proj, wl, mr.idx_weights_proj) &&
                    enc_f32(mtp_.idx_k_norm_w, mr.idx_k_norm_w) &&
                    enc_f32(mtp_.idx_k_norm_b, mr.idx_k_norm_b) &&
                    enc_f32(mtp_.ffn_norm, mr.ffn_norm) &&
                    enc_f32(mtp_.shortcut_norm, mr.shortcut_norm) &&
                    mslot_encode_mat(mtp_.gate, wl, mr.gate) &&
                    enc_f32(mtp_.router_biases, mr.router_biases) &&
                    mslot_encode_mat(mtp_.routed_down, wl, mr.routed_down) &&
                    enc_f32(mtp_.routed_norm, mr.routed_norm) &&
                    mslot_encode_mat(mtp_.routed_up, wl, mr.routed_up) &&
                    mslot_encode_mat(mtp_.shexp_w1, wl, mr.shexp_w1) &&
                    mslot_encode_mat(mtp_.shexp_w2, wl, mr.shexp_w2) &&
                    mslot_encode_mat(mtp_.dense_w1, wl, mr.dense_w1) &&
                    mslot_encode_mat(mtp_.dense_w2, wl, mr.dense_w2);
            }
            if (mslot_v3_lora_) {
                sm.v3_lora_id = mslot_expected_v3;
            }
            if (enc_ok && has_runtime_lora_ && !mslot_v3_lora_) {
                auto& rlm = sm.rt_lora;
                rlm.present = 1u;
                rlm.num_slots = runtime_lora_num_slots_;
                rlm.max_rank = runtime_lora_max_rank_;
                rlm.row_think_cap = lora_row_think_cap_;
                rlm.arena_start_off = rt_lora_arena_start;
                rlm.weights_arena_off = rt_lora_weights_arena_off;
                rlm.weights_bytes = rt_lora_weights_bytes;
                rlm.active_slots_arena_off = rt_lora_active_slots_off;
                rlm.tmp_arena_off = rt_lora_tmp_off;
                rlm.think_flags_arena_off = rt_lora_think_flags_off;
                rlm.total_vram_bytes = runtime_lora_vram_bytes_;
                rlm.names = runtime_lora_names_;
                rlm.scales = runtime_lora_scales_;
                for (auto g : runtime_lora_phase_gates_) rlm.phase_gates.push_back(static_cast<uint8_t>(g));
                rlm.hashes = runtime_lora_hashes_;
                rlm.content_hashes = runtime_lora_content_hashes_;
                rlm.slot_tables.resize(host_lora_slot_tables_.size());
                const uint64_t wl_end = rt_lora_weights_arena_off + rt_lora_weights_bytes;
                for (size_t t = 0; enc_ok && t < host_lora_slot_tables_.size(); ++t) {
                    rlm.slot_tables[t].resize(host_lora_slot_tables_[t].size());
                    for (size_t s = 0; enc_ok && s < host_lora_slot_tables_[t].size(); ++s) {
                        const auto& src = host_lora_slot_tables_[t][s];
                        auto& dst = rlm.slot_tables[t][s];
                        enc_ok =
                            mslot_encode_ptr(src.a, wl_end, dst.a) &&
                            mslot_encode_ptr(src.b, wl_end, dst.b);
                        dst.scale = src.scale;
                        dst.rank = src.rank;
                        dst.in_dim = src.in_dim;
                        dst.out_dim = src.out_dim;
                        dst.phase_gate = src.phase_gate;
                    }
                }
            }
            if (enc_ok && cfg_.num_moe_layers > 0) {
                enc_ok = moe_pool_.export_exl3_mslot_meta(
                    arena_.base(), arena_.capacity(), moe_vram_base_saved, moe_vram_rem_saved,
                    moe_ws_ptr_saved, sm.moe);
                if (enc_ok && sm.moe.present) {
                    const uint64_t min_moe_end = std::max<uint64_t>(
                        sm.moe.experts_rel_end, sm.moe.stats_vram_bytes);
                    const uint64_t tight_moe_rem = align_up(static_cast<size_t>(min_moe_end), 256);
                    if (tight_moe_rem <= sm.moe_vram_rem) {
                        // Trim unused tail headroom so a slightly smaller arena on warm boot still fits.
                        sm.moe_vram_rem = tight_moe_rem;
                        sm.arena_used_end = sm.moe_vram_off + tight_moe_rem;
                    }
                }
            }
            if (enc_ok) {
                if (weights_end_off > 0) {
                    sm.spans.push_back(mslot::MslotSpan{0, weights_end_off});
                }
                if (sm.rt_lora.present && sm.rt_lora.weights_bytes > 0) {
                    sm.spans.push_back(mslot::MslotSpan{sm.rt_lora.weights_arena_off, sm.rt_lora.weights_bytes});
                }
                if (sm.moe.present && sm.moe.experts_rel_end > sm.moe.experts_rel_start) {
                    sm.spans.push_back(mslot::MslotSpan{
                        sm.moe_vram_off + sm.moe.experts_rel_start,
                        sm.moe.experts_rel_end - sm.moe.experts_rel_start});
                }
                MslotGpuIoState io_st;
                io_st.arena_base = arena_.base();
                io_st.stream = stream_;
                auto cb = make_mslot_callbacks(io_st, /*is_load=*/false);
                const auto sv_res = mslot::save_mslot_atomic(
                    mslot_path, mslot_fp, sm, mslot_staging_bytes, cb);
                if (sv_res.ok) {
                    const double gib = double(sv_res.bytes_transferred) / (1024.0 * 1024.0 * 1024.0);
                    const double gbs = (sv_res.elapsed_sec > 1e-9)
                        ? (double(sv_res.bytes_transferred) / 1e9 / sv_res.elapsed_sec)
                        : 0.0;
                    std::fprintf(stderr,
                        "[mslot] saved %s (%.2f GiB in %.2f s, %.1f GB/s, fp=%s)\n",
                        mslot_path.c_str(), gib, sv_res.elapsed_sec, gbs, mslot_fp_hex.c_str());
                } else {
                    std::fprintf(stderr,
                        "[mslot] WARN save failed %s (reason=%s, fp=%s) — continuing normally\n",
                        mslot_path.c_str(), sv_res.reason.c_str(), mslot_fp_hex.c_str());
                }
                std::fflush(stderr);
            } else {
                std::fprintf(stderr,
                    "[mslot] WARN save skipped %s (reason=meta_encode_failed, fp=%s)\n",
                    mslot_path.c_str(), mslot_fp_hex.c_str());
                std::fflush(stderr);
            }
        }
    }

    // ---- W3A-2: OP-Diag EXL3 Scale-Shadow Delta Slots (applied after .mslot load/save) ----
    // Applying post-save keeps .mslot strictly clean base weights and covers both cold & warm boots.
    {
        auto parse_opdiag_spec = [](const std::string& spec, std::string& out_path, float& out_scale) {
            out_path = spec;
            out_scale = 1.0f;
            const size_t sep = spec.rfind(':');
            // Avoid splitting Windows drive letters (e.g. "C:\foo\delta.safetensors" where sep == 1).
            if (sep != std::string::npos && sep > 2 && sep + 1 < spec.size()) {
                const std::string suffix = spec.substr(sep + 1);
                if (!std::isspace(static_cast<unsigned char>(suffix[0]))) {
                    char* end = nullptr;
                    const float sc = std::strtof(suffix.c_str(), &end);
                    if (end == suffix.c_str() + suffix.size() && std::isfinite(sc)) {
                        out_path = spec.substr(0, sep);
                        out_scale = sc;
                    }
                }
            }
        };
        const std::string* od_specs[3] = {
            &opt_.opdiag_slot0_spec,
            &opt_.opdiag_slot1_spec,
            &opt_.opdiag_slot2_spec,
        };
        for (int slot_idx = 0; slot_idx < 3; ++slot_idx) {
            if (od_specs[slot_idx]->empty()) continue;
            std::string od_path;
            float od_scale = 1.0f;
            parse_opdiag_spec(*od_specs[slot_idx], od_path, od_scale);
            if (od_path.empty()) {
                throw std::runtime_error(
                    "Invalid OP-Diag slot" + std::to_string(slot_idx) +
                    " spec '" + *od_specs[slot_idx] + "': empty path");
            }
            std::string od_err;
            if (!moe_pool_.apply_opdiag_slot_from_file(slot_idx, od_path, od_scale, stream_, &od_err)) {
                throw std::runtime_error(
                    "Failed to apply OP-Diag slot" + std::to_string(slot_idx) +
                    " ('" + od_path + "'): " + (od_err.empty() ? "unknown error" : od_err));
            }
            const OpDiagPoolStatus od_st = moe_pool_.opdiag_status();
            std::fprintf(stderr,
                "[nemochonk] OP-Diag slot%d applied: '%s' (scale=%.2f, host_shadow=%.2f MiB, 0.00 MiB VRAM)\n",
                slot_idx, od_path.c_str(),
                static_cast<double>(od_scale),
                double(od_st.total_host_bytes) / (1024.0 * 1024.0));
            std::fflush(stderr);
        }
    }

    // ---- W19-C07 / W21-5: Core-v7 16K L3-Resident Draft-Head (outside arena, fail-closed) ----
    // Loaded after .mslot load/save & arena_.freeze() so arena layout and .mslot stay untouched.
    release_draft_head_16k();
    if (draft_head_16k::parse_draft_head_16k_env()) {
        std::filesystem::path dh_path;
        std::string explicit_dh_path;
        if (const char* p = hf::env::get("NEFON_DRAFT_HEAD_16K_PATH"); p && p[0] != '\0') {
            explicit_dh_path = p;
        }
        if (!explicit_dh_path.empty()) {
            std::error_code ec;
            const std::filesystem::path cand(explicit_dh_path);
            if (std::filesystem::is_regular_file(cand, ec) && !ec) {
                dh_path = cand;
            } else {
                std::fprintf(stderr,
                    "[nemochonk] NEFON_DRAFT_HEAD_16K=1: NEFON_DRAFT_HEAD_16K_PATH='%s' not found; falling back to w_output_/M654\n",
                    explicit_dh_path.c_str());
            }
        } else {
            const std::filesystem::path mdir(model_dir);
            const std::filesystem::path candidates[4] = {
                mdir / "companion" / "draft_head_16k.safetensors",
                mdir / "draft_head_16k.safetensors",
                mdir / "companion" / "draft_head_16k.dh16",
                mdir / "draft_head_16k.dh16",
            };
            for (const auto& cand : candidates) {
                std::error_code ec;
                if (std::filesystem::is_regular_file(cand, ec) && !ec) {
                    dh_path = cand;
                    break;
                }
            }
            if (dh_path.empty()) {
                std::fprintf(stderr,
                    "[nemochonk] NEFON_DRAFT_HEAD_16K=1: no draft_head_16k.{safetensors,dh16} found under '%s' or companion/; falling back to w_output_/M654\n",
                    model_dir.c_str());
            }
        }
        if (!dh_path.empty()) {
            std::string ext = dh_path.extension().string();
            for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            const bool is_dh16 = (ext == ".dh16");
            draft_head_16k::DraftHead16kHostImage dh_img{};
            draft_head_16k::ValidationOptions val_opt{};
            std::string dh_err;
            // Both loaders validate the image via draft_head_16k::validate_image(img, val_opt, &err).
            const draft_head_16k::Status dh_st = is_dh16
                ? draft_head_16k::load_dh16_file(dh_path, dh_img, val_opt, &dh_err)
                : draft_head_16k::load_draft_head_safetensors_file(dh_path, dh_img, val_opt, &dh_err);
            if (dh_st != draft_head_16k::Status::Ok) {
                const std::string_view sn = draft_head_16k::status_name(dh_st);
                std::fprintf(stderr,
                    "[nemochonk] NEFON_DRAFT_HEAD_16K=1: failed to load/validate '%s' (%.*s: %s); falling back to w_output_/M654\n",
                    dh_path.string().c_str(),
                    static_cast<int>(sn.size()), sn.data(),
                    dh_err.empty() ? "validation failed" : dh_err.c_str());
            } else {
                const bool has_scale = draft_head_16k::format_has_row_scale(dh_img.format);
                const bool geom_ok =
                    (dh_img.full_vocab == uint32_t(cfg_.vocab_size)) &&
                    (dh_img.hidden_dim == uint32_t(cfg_.dim)) &&
                    (dh_img.draft_vocab > 0u) &&
                    (dh_img.draft_vocab <= uint32_t(cfg_.vocab_size)) &&
                    !dh_img.weight_bytes.empty() &&
                    (dh_img.local_to_global.size() == dh_img.draft_vocab) &&
                    (has_scale ? (dh_img.row_scale.size() == dh_img.draft_vocab)
                               : dh_img.row_scale.empty());
                if (!geom_ok) {
                    std::fprintf(stderr,
                        "[nemochonk] NEFON_DRAFT_HEAD_16K=1: geometry mismatch in '%s' (V=%u->%u D=%u vs model V=%d D=%d); falling back to w_output_/M654\n",
                        dh_path.string().c_str(),
                        dh_img.full_vocab, dh_img.draft_vocab, dh_img.hidden_dim,
                        cfg_.vocab_size, cfg_.dim);
                } else {
#if defined(NEFON_HAS_V7_RDNA3_KERNELS) && (defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__HIP__))
                    auto upload_dh_buf = [&](auto** dst_ptr, const void* src, size_t bytes) -> bool {
                        if (bytes == 0) { *dst_ptr = nullptr; return true; }
                        void* raw = nullptr;
                        if (cudaMalloc(&raw, bytes) != cudaSuccess || !raw) {
                            (void)cudaGetLastError();
                            return false;
                        }
                        if (cudaMemcpy(raw, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                            (void)cudaGetLastError();
                            (void)cudaFree(raw);
                            return false;
                        }
                        *dst_ptr = reinterpret_cast<std::remove_pointer_t<std::remove_pointer_t<decltype(dst_ptr)>>*>(raw);
                        dh16_device_bytes_ += bytes;
                        return true;
                    };
                    const bool up_ok =
                        upload_dh_buf(&d_dh16_weights_, dh_img.weight_bytes.data(), dh_img.weight_bytes.size()) &&
                        upload_dh_buf(&d_dh16_row_scale_,
                                      dh_img.row_scale.empty() ? nullptr : dh_img.row_scale.data(),
                                      dh_img.row_scale.size() * sizeof(float)) &&
                        upload_dh_buf(&d_dh16_local_to_global_,
                                      dh_img.local_to_global.data(),
                                      dh_img.local_to_global.size() * sizeof(uint32_t));
                    if (!up_ok) {
                        release_draft_head_16k();
                        std::fprintf(stderr,
                            "[nemochonk] NEFON_DRAFT_HEAD_16K=1: GPU allocation/upload failed for '%s'; falling back to w_output_/M654\n",
                            dh_path.string().c_str());
                    } else {
                        dh16_format_code_ = static_cast<int>(dh_img.format);
                        dh16_draft_vocab_ = static_cast<int>(dh_img.draft_vocab);
                        draft_head_16k_active_ = true;
                        draft_sl_n_ = 0;
                        draft_sl_ready_ = false;
                        const std::string_view fn = draft_head_16k::format_name(dh_img.format);
                        std::fprintf(stderr,
                            "[nemochonk] NEFON_DRAFT_HEAD_16K=1 loaded '%s' (fmt=%.*s, draft_vocab=%u/%u, D=%u, %.2f MiB GPU resident)\n",
                            dh_path.string().c_str(),
                            static_cast<int>(fn.size()), fn.data(),
                            dh_img.draft_vocab, dh_img.full_vocab, dh_img.hidden_dim,
                            double(dh16_device_bytes_) / (1024.0 * 1024.0));
                    }
#else
                    std::fprintf(stderr,
                        "[nemochonk] NEFON_DRAFT_HEAD_16K=1: GPU upload unavailable (requires HIP + NEFON_HAS_V7_RDNA3_KERNELS); falling back to w_output_/M654\n");
#endif
                }
            }
        }
        std::fflush(stderr);
    }

    // 7. Setup M=1, MTP & M=2..7 Verify HIP/CUDA Graphs & Host Buffers
    use_m1_graphs_ = (hf::env::get("NEFON_NEMOCHONK_NO_HIP_GRAPH") == nullptr);
    const bool mtp_default_graphs = use_m1_graphs_ &&
        (!mtp_has_moe_experts || moe_pool_.is_strict_full_vram_exl3() ||
         (moe_pool_.is_full_vram_exl3() && mtp_resident_only_psr_));
    use_mtp_graphs_ = use_m1_graphs_ && resolve_bool_env("NEFON_NEMOCHONK_MTP_GRAPHS", mtp_default_graphs);
    // R13-3 Blocker 4 (Option 4C): enable chained MTP (K=6) & TurboChip v3 defaults when graph-safe;
    // explicit NEFON_MTP_CHAIN_K / NEFON_NEMOCHONK_MTP_CHAIN_K / NEFON_TURBOCHIP_V3 always override.
    const bool mtp_graphs_effective = use_mtp_graphs_ && !audit_dumper_.enabled();
    const bool mtp_chain_auto = resolve_bool_env("NEFON_MTP_CHAIN_AUTO", true);
    const int default_mtp_chain_k = (mtp_graphs_effective && mtp_chain_auto)
        ? std::min(6, runtime_max_spec_k_)
        : 1;
    const char* chain_env_new = hf::env::get("NEFON_MTP_CHAIN_K");
    const char* chain_env_old = hf::env::get("NEFON_NEMOCHONK_MTP_CHAIN_K");
    const int raw_mtp_chain_k = (chain_env_new && chain_env_new[0] != '\0')
        ? resolve_int_env("NEFON_MTP_CHAIN_K", default_mtp_chain_k)
        : ((chain_env_old && chain_env_old[0] != '\0')
               ? resolve_int_env("NEFON_NEMOCHONK_MTP_CHAIN_K", default_mtp_chain_k)
               : default_mtp_chain_k);
    mtp_chain_k_ = std::clamp(raw_mtp_chain_k, 0, runtime_max_spec_k_);
    turbochip_v3_enabled_ = resolve_bool_env("NEFON_TURBOCHIP_V3", mtp_graphs_effective);
    turbochip_v3_bellman_ = resolve_bool_env("NEFON_TURBOCHIP_V3_BELLMAN", false);
    // W11-3 Blocker 5: opt-in DP-MTP Tree policy (NEFON_DP_MTP_TREE=0/1, default 0).
    dp_mtp_tree_enabled_ = resolve_bool_env("NEFON_DP_MTP_TREE", false);
    if (dp_mtp_tree_enabled_) {
        dp_mtp_tree_policy_.reset(1);
        std::fprintf(stderr,
            "[nemochonk] NEFON_DP_MTP_TREE=1 enabled (topo_id=%u, M=%u, zero_extra_vram=%s)\n",
            static_cast<unsigned>(dp_mtp_tree_policy_.current_topo_id()),
            static_cast<unsigned>(dp_mtp_tree_policy_.current_topology().num_nodes),
            dp_mtp_tree_policy_.current_topology().has_zero_extra_vram() ? "yes" : "no");
        std::fflush(stderr);
    }
    {
        auto resolve_float_env_clamped = [](const char* name, float def_val) -> float {
            const char* s = hf::env::get(name);
            if (!s || !s[0]) return def_val;
            char* end = nullptr;
            const float v = std::strtof(s, &end);
            if (end == s || !std::isfinite(v)) return def_val;
            return std::clamp(v, 0.0f, 1.0f);
        };
        turbochip_v3_gate_a_ = resolve_float_env_clamped("NEFON_TURBOCHIP_V3_GATE_A", 0.23f);
        turbochip_v3_gate_b0_ = resolve_float_env_clamped("NEFON_TURBOCHIP_V3_GATE_B0", 0.46f);
    }
    mtp_profile_enabled_ = resolve_bool_env("NEFON_MTP_PROFILE", false);
    mtp_prof_ = {};
    if (turbochip_v3_enabled_ || mtp_profile_enabled_) {
        std::fprintf(stderr,
            "[nemochonk] TurboChip v3=%d bellman=%d (gate_a=%.2f gate_b0=%.2f) mtp_profile=%d\n",
            turbochip_v3_enabled_ ? 1 : 0,
            turbochip_v3_bellman_ ? 1 : 0,
            turbochip_v3_gate_a_,
            turbochip_v3_gate_b0_,
            mtp_profile_enabled_ ? 1 : 0);
        std::fflush(stderr);
    }
    const bool verify_default_graphs =
        use_m1_graphs_ && (cfg_.num_moe_layers == 0 || moe_pool_.is_trunk_gpu_direct());
    use_verify_graphs_ = use_m1_graphs_ && resolve_bool_env("NEFON_NEMOCHONK_VERIFY_GRAPHS", verify_default_graphs);
    // Audit A3: the audit-dump hooks do D2H copies + cudaStreamSynchronize, which are
    // illegal inside graph capture -> force all graph paths off while the dumper is
    // enabled (opt-in; zero impact when the dumper is off). Use-site gates below also
    // check audit_dumper_.enabled() so runtime re-enable cannot reintroduce capture.
    if (audit_dumper_.enabled() && (use_m1_graphs_ || use_mtp_graphs_ || use_verify_graphs_)) {
        std::fprintf(stderr,
            "[nemochonk] CoreV6AuditDumper active: disabling M1/MTP/verify CUDA graphs (audit hooks synchronize inside capture)\n");
        std::fflush(stderr);
        use_m1_graphs_ = false;
        use_mtp_graphs_ = false;
        use_verify_graphs_ = false;
    }
    use_graph_cache_ = resolve_bool_env("NEFON_NEMOCHONK_GRAPH_CACHE", true);
    fuse_graph_ac_ = resolve_bool_env("NEFON_NEMOCHONK_FUSE_GRAPH_AC", true);
    m1_dsa_graph_regime_ = -1;
    m1_dsa_graph_dyn_pos_topk_ = false;
    m1_dsa_graph_dyn_k_min_ = 256;
    m1_gdp_graph_cder_dynamic_ = false;
    m1_graph_a_.assign(size_t(cfg_.num_blocks), nullptr);
    m1_graph_b_.assign(size_t(cfg_.num_blocks), nullptr);
    m1_graph_c_.assign(size_t(cfg_.num_blocks), nullptr);
    destroy_verify_graphs();
    destroy_mtp_graphs();
    for (int i = 0; i < 2; ++i) {
        for (int s = 0; s < M1_WHOLE_GRAPH_CACHE_SLOTS; ++s) {
            m1_whole_graph_cache_[i][s] = {};
        }
    }
    m1_whole_graph_clock_ = 0;

    h_logits_.resize(size_t(cfg_.vocab_size), 0.0f);
    h_verify_logits_.resize(size_t(verify_buf_rows_) * size_t(cfg_.vocab_size), 0.0f);

    // 8. Setup Host-RAM Prefix Ring Cache + Disk Spill + CacheScout
    const size_t mtp_kv_block_bytes = has_mtp()
        ? (size_t(PREFIX_BLOCK_TOKENS) * dsa_kv_row_bytes_ +
           size_t(PREFIX_BLOCK_TOKENS) * mtp_idx_k_row_bytes_)
        : 0ULL;
    kv_block_payload_bytes_ =
        size_t(cfg_.num_dsa_layers) * size_t(PREFIX_BLOCK_TOKENS) * dsa_kv_row_bytes_ +
        size_t(num_indexer_layers_) * size_t(PREFIX_BLOCK_TOKENS) * dsa_idx_k_row_bytes_ +
        mtp_kv_block_bytes;
    const size_t gdp_snap_bytes = (statetier_int8_ && gdp_state_elems_ > 0)
        ? (gdp_state_q_bytes_ + gdp_state_s_bytes_)
        : (gdp_state_elems_ * sizeof(float));
    const size_t mtp_h_snap_bytes = has_mtp() ? (size_t(cfg_.dim) * sizeof(float)) : 0ULL;
    state_payload_bytes_ = gdp_snap_bytes + gdp_conv_elems_ * sizeof(float) + mtp_h_snap_bytes;

    const bool no_prefix_env = resolve_bool_env("NEFON_NO_PREFIX_CACHE", false);
    prefix_kv_bytes_budget_ = (!no_prefix_env && opt.prefix_kv_budget_gb > 0.0f)
        ? static_cast<size_t>(double(opt.prefix_kv_budget_gb) * 1024.0 * 1024.0 * 1024.0)
        : 0ULL;
    prefix_state_bytes_budget_ = (!no_prefix_env && opt.prefix_ring_ram_mib > 0)
        ? (opt.prefix_ring_ram_mib << 20)
        : 0ULL;
    prefix_ring_enabled_ = (prefix_kv_bytes_budget_ > 0 || prefix_state_bytes_budget_ > 0);
    h_kv_pack_stage_.resize(prefix_ring_enabled_ ? kv_block_payload_bytes_ : 0ULL);
    if (prefix_ring_enabled_) {
        const size_t stage_need = std::max(state_payload_bytes_, kv_block_payload_bytes_);
        if (stage_need > 0) {
            HF_CUDA_CHECK(cudaHostAlloc(&h_prefix_stage_, stage_need, cudaHostAllocDefault));
            h_prefix_stage_bytes_ = stage_need;
        }
        const size_t max_idx_rb = std::max<size_t>(dsa_idx_k_row_bytes_, has_mtp() ? mtp_idx_k_row_bytes_ : size_t(0));
        const size_t n_idx_planes = static_cast<size_t>(num_indexer_layers_ + (has_mtp() ? 1 : 0));
        if (max_idx_rb > 0 && n_idx_planes > 0) {
            const size_t full_idx_need = n_idx_planes * static_cast<size_t>(max_seq_len_) * max_idx_rb;
            const size_t idx_cap = 192ULL << 20; // 1 copy/layer up to 256K INT4 (~162 MiB pinned DDR5)
            const size_t idx_need = std::min(full_idx_need, idx_cap);
            if (cudaHostAlloc(&h_idx_stage_, idx_need, cudaHostAllocDefault) == cudaSuccess && h_idx_stage_) {
                h_idx_stage_bytes_ = idx_need;
            } else {
                h_idx_stage_ = nullptr;
                h_idx_stage_bytes_ = 0;
            }
        }
    }
    resident_.init(max_seq_len_);

    // 8b. Optional Runtime Conditional Decensoring (nemochonk_decensor_v1)
    // Loaded whenever --decensor <map> is passed (even with --decensor-strength 0)
    // so the hardware DIP-switch in the Web UI / POST /api/decensor can toggle live
    // without restarting or re-capturing HIP/CUDA graphs.
    decensor_cfg_ = opt.decensor;
    decensor_map_name_.clear();
    decensor_vram_kib_ = 0.0;
    decensor_saved_strength_scale_ = (decensor_cfg_.strength_scale > 0.0f) ? decensor_cfg_.strength_scale : 1.0f;
    decensor_map_content_hash_ = {};
    active_decensor_hash_ = {};
    decensor_in_think_ = false;
    DecensorMap loaded_dmap;
    if (decensor_cfg_.has_map()) {
        std::string derr;
        if (!loaded_dmap.load_from_path(decensor_cfg_.map_path, &derr)) {
            throw std::runtime_error("NemoChonkEngine: failed to load decensor map: " + derr);
        }
        if (loaded_dmap.dim != cfg_.dim) {
            throw std::runtime_error(
                "NemoChonkEngine: decensor map dim mismatch (" +
                std::to_string(loaded_dmap.dim) + " != " + std::to_string(cfg_.dim) + ")");
        }
        if (loaded_dmap.num_blocks > cfg_.num_blocks) {
            throw std::runtime_error(
                "NemoChonkEngine: decensor map num_blocks (" + std::to_string(loaded_dmap.num_blocks) +
                ") exceeds model blocks (" + std::to_string(cfg_.num_blocks) + ")");
        }
        if (!decensor_gpu_.upload(loaded_dmap, stream_)) {
            throw std::runtime_error("NemoChonkEngine: failed to upload decensor map to GPU");
        }
        decensor_gpu_.set_think_mode(false, decensor_cfg_, stream_);
        std::error_code pec;
        const std::filesystem::path in_dp(decensor_cfg_.map_path);
        const std::filesystem::path resolved_dp = std::filesystem::is_directory(in_dp, pec) && !pec
            ? (in_dp / "nemochonk_decensor_map.safetensors")
            : in_dp;
        decensor_map_name_ = resolved_dp.filename().string();
        if (decensor_map_name_.empty()) decensor_map_name_ = decensor_cfg_.map_path;
        decensor_vram_kib_ = double(loaded_dmap.directions.size() * sizeof(float)) / 1024.0;

        const uint64_t dc_words[6] = {
            (uint64_t(uint32_t(loaded_dmap.dim)) << 32) | uint64_t(uint32_t(loaded_dmap.num_blocks)),
            (uint64_t(uint32_t(loaded_dmap.num_hotspots)) << 32) | uint64_t(uint32_t(loaded_dmap.rank)),
            PrefixDiskSpill::compute_payload_checksum(
                loaded_dmap.layer_indices.data(), loaded_dmap.layer_indices.size() * sizeof(int32_t)),
            PrefixDiskSpill::compute_payload_checksum(
                loaded_dmap.directions.data(), loaded_dmap.directions.size() * sizeof(float)),
            PrefixDiskSpill::compute_payload_checksum(
                loaded_dmap.thresholds.data(), loaded_dmap.thresholds.size() * sizeof(float)),
            PrefixDiskSpill::compute_payload_checksum(
                loaded_dmap.layer_weights.data(), loaded_dmap.layer_weights.size() * sizeof(float))
        };
        decensor_map_content_hash_ = hf::blake3_128_chain(
            Hash128{}, reinterpret_cast<const int64_t*>(dc_words), 6);
        recompute_decensor_hash();

        const DecensorRuntimeStatus dst = decensor_status();
        std::fprintf(stderr,
            "[nemochonk] Runtime Decensor loaded (%s): %d/%d hotspot blocks, rank=%d, "
            "enabled=%s, think_strength=%.3f, answer_strength=%.3f, threshold_scale=%.3f (%.1f KiB VRAM)\n",
            dst.map_name.c_str(), dst.hotspots, cfg_.num_blocks, dst.rank,
            dst.enabled ? "ON" : "OFF",
            dst.think_strength, dst.answer_strength, dst.threshold_scale, dst.vram_kib);
        std::fflush(stderr);
    }

    // 8c. Compute deterministic model + tokenizer + decensor + layout fingerprint for prefix cache isolation
    const uint32_t spill_tag =
        (statetier_int8_ ? 0x38u : 0u) |
        ((kv_mode_ == NemoChonkKvMode::K4V2) ? 0x4200u : 0u) |
        (has_mtp() ? 0x10000u : 0u) |
        (idx_int4_ ? 0x20000u : 0u) |
        (kv_eden_unbiased_ ? 0x40000u : 0u);
    {
        namespace fs = std::filesystem;
        std::vector<uint8_t> fp_bytes;
        fp_bytes.reserve(4096);
        auto push_bytes = [&](const void* p, size_t n) {
            const auto* b = static_cast<const uint8_t*>(p);
            fp_bytes.insert(fp_bytes.end(), b, b + n);
        };
        auto push_u64 = [&](uint64_t v) { push_bytes(&v, sizeof(v)); };
        auto push_u32 = [&](uint32_t v) { push_bytes(&v, sizeof(v)); };
        auto push_f32 = [&](float f) {
            if (f == 0.0f) f = 0.0f; // normalize -0.0f
            uint32_t bits = 0;
            std::memcpy(&bits, &f, sizeof(bits));
            push_u32(bits);
        };
        auto push_str = [&](const std::string& s) {
            push_u64(static_cast<uint64_t>(s.size()));
            if (!s.empty()) push_bytes(s.data(), s.size());
        };
        struct MetaFileHash {
            std::string label;
            bool exists = false;
            uint64_t fsz = 0;
            bool opened = false;
            uint64_t acc = 0;
        };
        std::vector<MetaFileHash> meta_hashes;
        meta_hashes.reserve(6);
        auto hash_file_stream = [&](const fs::path& p, const std::string& label) {
            MetaFileHash mh;
            mh.label = label;
            std::error_code ec;
            if (!fs::exists(p, ec) || ec || !fs::is_regular_file(p, ec) || ec) {
                push_str(label);
                push_u32(0u);
                meta_hashes.push_back(std::move(mh));
                return;
            }
            mh.exists = true;
            mh.fsz = static_cast<uint64_t>(fs::file_size(p, ec));
            push_str(label);
            push_u32(1u);
            push_u64(mh.fsz);
            std::ifstream ifs(p, std::ios::binary);
            if (!ifs) {
                push_u32(0u);
                meta_hashes.push_back(std::move(mh));
                return;
            }
            mh.opened = true;
            std::vector<uint8_t> chunk(1u << 20);
            uint64_t acc = 0x9E3779B97F4A7C15ULL;
            while (ifs) {
                ifs.read(reinterpret_cast<char*>(chunk.data()), static_cast<std::streamsize>(chunk.size()));
                const std::streamsize got = ifs.gcount();
                if (got <= 0) break;
                const uint64_t c = PrefixDiskSpill::compute_payload_checksum(chunk.data(), static_cast<size_t>(got));
                acc ^= c + 0x9E3779B97F4A7C15ULL + (acc << 6) + (acc >> 2);
            }
            mh.acc = acc;
            push_u64(acc);
            meta_hashes.push_back(std::move(mh));
        };

        push_str("nemochonk_prefix_fp_v2");
        push_u32(static_cast<uint32_t>(PREFIX_BLOCK_TOKENS));
        push_u64(static_cast<uint64_t>(kv_block_payload_bytes_));
        push_u64(static_cast<uint64_t>(state_payload_bytes_));
        push_u32(spill_tag);
        // Effective inference settings that alter KV/state representation or values
        push_u32(static_cast<uint32_t>(kv_mode_));
        push_u32(kv_eden_unbiased_ ? 1u : 0u);
        push_u32(statetier_int8_ ? 1u : 0u);
        push_u32(idx_int4_ ? 1u : 0u);
        push_f32(gdp_decay_shift_);
        push_u32(static_cast<uint32_t>(cfg_.dim));
        push_u32(static_cast<uint32_t>(cfg_.num_blocks));
        push_u32(static_cast<uint32_t>(cfg_.vocab_size));
        push_u32(static_cast<uint32_t>(cfg_.num_gdp_layers));
        push_u32(static_cast<uint32_t>(cfg_.num_dsa_layers));
        push_u32(static_cast<uint32_t>(num_indexer_layers_));
        push_u32(static_cast<uint32_t>(cfg_.head_dim));
        push_u32(static_cast<uint32_t>(cfg_.dsa_head_dim));
        push_u32(has_mtp() ? 1u : 0u);
        push_u32(use_q4_trunk_ ? 1u : 0u);
        push_u64(folded_lora_fp_hash_.hi);
        push_u64(folded_lora_fp_hash_.lo);

        const fs::path mdir(model_dir);
        hash_file_stream(mdir / "params.json", "params.json");
        hash_file_stream(mdir / "exl3_manifest.json", "exl3_manifest.json");
        hash_file_stream(mdir / "model.safetensors.index.json", "model.safetensors.index.json");
        hash_file_stream(mdir / "exl3_v5_summary.json", "exl3_v5_summary.json");
        hash_file_stream(mdir / "tekken.json", "tekken.json");
        hash_file_stream(mdir / "vocab_trim_map.json", "vocab_trim_map.json");

        auto hash_shard_sample = [&](const fs::path& p, uint64_t fsz) {
            constexpr uint64_t kSampleWin = 65536ULL;
            constexpr uint64_t kMaxHdrBytes = 16ULL << 20;
            std::ifstream ifs(p, std::ios::binary);
            if (!ifs) {
                push_u32(0u);
                return;
            }
            push_u32(1u);
            auto sample_range = [&](uint64_t off, uint64_t len) {
                if (off >= fsz || len == 0) {
                    push_u64(off);
                    push_u64(0ULL);
                    return;
                }
                const uint64_t want = std::min<uint64_t>(len, fsz - off);
                std::vector<uint8_t> buf(static_cast<size_t>(want));
                ifs.clear();
                ifs.seekg(static_cast<std::streamoff>(off), std::ios::beg);
                ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(want));
                const std::streamsize got = ifs.gcount();
                push_u64(off);
                push_u64(static_cast<uint64_t>(got > 0 ? got : 0));
                if (got > 0) {
                    push_u64(PrefixDiskSpill::compute_payload_checksum(buf.data(), static_cast<size_t>(got)));
                } else {
                    push_u64(0ULL);
                }
            };
            // Hash safetensors JSON header length + JSON header (capped to kMaxHdrBytes)
            uint64_t hdr_len = 0;
            if (fsz >= sizeof(uint64_t)) {
                uint8_t len_buf[8] = {};
                ifs.read(reinterpret_cast<char*>(len_buf), 8);
                if (ifs.gcount() == 8) {
                    std::memcpy(&hdr_len, len_buf, sizeof(hdr_len));
                    push_u64(hdr_len);
                    const uint64_t read_hdr = std::min<uint64_t>({hdr_len, kMaxHdrBytes, fsz - 8ULL});
                    sample_range(8ULL, read_hdr);
                } else {
                    push_u64(0ULL);
                }
            } else {
                push_u64(0ULL);
            }
            // First 64 KiB of tensor data (or start of file if header is absent/invalid)
            const uint64_t data_off = (hdr_len > 0 && hdr_len <= kMaxHdrBytes && 8ULL + hdr_len < fsz)
                ? (8ULL + hdr_len)
                : 0ULL;
            sample_range(data_off, kSampleWin);
            // Middle 64 KiB and last 64 KiB
            if (fsz > kSampleWin) {
                sample_range((fsz - kSampleWin) / 2ULL, kSampleWin);
                sample_range(fsz - kSampleWin, kSampleWin);
            }
        };

        std::vector<std::pair<fs::path, uint64_t>> shards;
        std::error_code dec;
        for (const auto& ent : fs::directory_iterator(mdir, dec)) {
            if (!ent.is_regular_file(dec) || dec) continue;
            const std::string fname = ent.path().filename().string();
            const std::string ext = ".safetensors";
            if (fname.size() > ext.size() &&
                fname.compare(fname.size() - ext.size(), ext.size(), ext) == 0) {
                std::error_code sec;
                const uint64_t sz = static_cast<uint64_t>(ent.file_size(sec));
                shards.emplace_back(ent.path(), sec ? 0ULL : sz);
            }
        }
        std::sort(shards.begin(), shards.end(), [](const auto& a, const auto& b) {
            return a.first.filename().string() < b.first.filename().string();
        });
        push_u64(static_cast<uint64_t>(shards.size()));
        for (const auto& sh : shards) {
            push_str(sh.first.filename().string());
            push_u64(sh.second);
            hash_shard_sample(sh.first, sh.second);
        }

        // P1-3: Compute dedicated weights+tokenizer-only fingerprint (excludes KV/state/decensor/LoRA settings).
        std::vector<uint8_t> wt_bytes;
        wt_bytes.reserve(2048);
        auto wt_push_bytes = [&](const void* p, size_t n) {
            const auto* b = static_cast<const uint8_t*>(p);
            wt_bytes.insert(wt_bytes.end(), b, b + n);
        };
        auto wt_push_u64 = [&](uint64_t v) { wt_push_bytes(&v, sizeof(v)); };
        auto wt_push_u32 = [&](uint32_t v) { wt_push_bytes(&v, sizeof(v)); };
        auto wt_push_str = [&](const std::string& s) {
            wt_push_u64(static_cast<uint64_t>(s.size()));
            if (!s.empty()) wt_push_bytes(s.data(), s.size());
        };
        // Replay cached metadata file hashes (avoids reading/hashing tekken.json + 5 JSONs twice).
        wt_push_str("nemochonk_wt_fp_v1");
        wt_push_u32(static_cast<uint32_t>(cfg_.dim));
        wt_push_u32(static_cast<uint32_t>(cfg_.num_blocks));
        wt_push_u32(static_cast<uint32_t>(cfg_.vocab_size));
        wt_push_u32(static_cast<uint32_t>(cfg_.num_gdp_layers));
        wt_push_u32(static_cast<uint32_t>(cfg_.num_dsa_layers));
        wt_push_u32(static_cast<uint32_t>(num_indexer_layers_));
        wt_push_u32(static_cast<uint32_t>(cfg_.head_dim));
        wt_push_u32(static_cast<uint32_t>(cfg_.dsa_head_dim));
        for (const auto& mh : meta_hashes) {
            wt_push_str(mh.label);
            if (!mh.exists) {
                wt_push_u32(0u);
            } else {
                wt_push_u32(1u);
                wt_push_u64(mh.fsz);
                if (!mh.opened) {
                    wt_push_u32(0u);
                } else {
                    wt_push_u64(mh.acc);
                }
            }
        }
        wt_push_u64(static_cast<uint64_t>(shards.size()));
        for (const auto& sh : shards) {
            wt_push_str(sh.first.filename().string());
            wt_push_u64(sh.second);
        }
        const size_t wt_nwords = (wt_bytes.size() + sizeof(int64_t) - 1) / sizeof(int64_t);
        std::vector<int64_t> wt_words(wt_nwords, 0);
        if (!wt_bytes.empty()) {
            std::memcpy(wt_words.data(), wt_bytes.data(), wt_bytes.size());
        }
        const Hash128 wt_h = hf::blake3_128_chain(Hash128{}, wt_words.data(), static_cast<int>(wt_words.size()));
        weights_tokenizer_fp_ = wt_h.hi ^ (wt_h.lo * 0x9E3779B97F4A7C15ULL);

        // Runtime decensor state is isolated dynamically via active_decensor_hash_
        // inside active_prefix_seed_hash() so live ON/OFF toggles preserve clean base
        // prefix caches and never cross-contaminate KV/state blocks.
        push_u32(0u);

        const size_t nwords = (fp_bytes.size() + sizeof(int64_t) - 1) / sizeof(int64_t);
        std::vector<int64_t> fp_words(nwords, 0);
        if (!fp_bytes.empty()) {
            std::memcpy(fp_words.data(), fp_bytes.data(), fp_bytes.size());
        }
        model_fp_hash_ = hf::blake3_128_chain(Hash128{}, fp_words.data(), static_cast<int>(fp_words.size()));
        // Mix active OP-Diag state (loaded post-.mslot above) into model_fp_hash_ and
        // model_fp_ so prefix-spill directories, in-RAM prefix chains, classify_session_request,
        // and save_session/load_session hdr.model_fp isolate active OP-Diag configs symmetrically.
        // Dormant OP-Diag yields 0ULL, keeping hashes 100% bit-exact unchanged.
        const uint64_t opdiag_xor = compute_opdiag_prefix_seed_xor(moe_pool_.opdiag_status());
        active_opdiag_hash_ = (opdiag_xor != 0ULL)
            ? Hash128{opdiag_xor, opdiag_splitmix64(opdiag_xor)}
            : Hash128{};
        model_fp_hash_.hi ^= active_opdiag_hash_.hi;
        model_fp_hash_.lo ^= active_opdiag_hash_.lo;
        if (dig_mtp_active()) {
            // Isolate DIG-MTP rolling MTP idx + KV ring window from full-capacity prefix/session caches.
            // Disabled (NEFON_MTP_DIG_WINDOW=0) leaves model_fp_hash_/model_fp_ bit-exact unchanged.
            const uint64_t dig_mix = opdiag_splitmix64(
                0x4449474D54503131ULL ^ static_cast<uint64_t>(static_cast<uint32_t>(mtp_idx_cap_)));
            model_fp_hash_.hi ^= dig_mix;
            model_fp_hash_.lo ^= opdiag_splitmix64(dig_mix ^ 0x9E3779B97F4A7C15ULL);
        }
        model_fp_ = model_fp_hash_.hi ^ (model_fp_hash_.lo * 0x9E3779B97F4A7C15ULL);
    }

    if (prefix_ring_enabled_ && !opt.prefix_disk_spill_dir.empty() && kv_block_payload_bytes_ > 0) {
        const size_t disk_budget = (opt.prefix_disk_spill_gib > 0.0f)
            ? static_cast<size_t>(double(opt.prefix_disk_spill_gib) * 1024.0 * 1024.0 * 1024.0)
            : std::max<size_t>(4ULL << 30, prefix_kv_bytes_budget_ * 4ULL);
        char fp_hex[24];
        std::snprintf(fp_hex, sizeof(fp_hex), "%016llx", static_cast<unsigned long long>(model_fp_));
        const std::string spill_subdir = (std::filesystem::path(opt.prefix_disk_spill_dir) / fp_hex).string();
        std::fprintf(stderr,
            "[nemochonk] PrefixDiskSpill fingerprint=%s dir=%s budget=%.2f GiB\n",
            fp_hex, spill_subdir.c_str(), double(disk_budget) / (1024.0 * 1024.0 * 1024.0));
        std::fflush(stderr);
        disk_spill_.init(spill_subdir, disk_budget,
                         kv_block_payload_bytes_, state_payload_bytes_, spill_tag, model_fp_,
                         /*scan_siblings=*/true);
    }

    if (disk_spill_.enabled() && cache_scout_env_enabled() && prefix_kv_bytes_budget_ > 0) {
        cache_scout_ = std::make_unique<CacheScout>([this](const Hash128& h, const std::atomic<bool>& stop) {
            if (stop.load(std::memory_order_relaxed)) return;
            {
                std::lock_guard<std::mutex> lk(prefix_mtx_);
                if (prefix_kv_ring_.find(h) != prefix_kv_ring_.end()) return;
            }
            PrefixDiskSpill::KvDiskMeta meta{};
            if (!disk_spill_.has_kv(h, &meta)) return;
            std::vector<uint8_t> buf(kv_block_payload_bytes_);
            if (!disk_spill_.read_kv(h, buf.data(), kv_block_payload_bytes_, &meta)) return;
            std::vector<EvictedKvVictim> kv_victims;
            {
                std::lock_guard<std::mutex> lk(prefix_mtx_);
                if (prefix_kv_ring_.find(h) != prefix_kv_ring_.end()) return;
                evict_prefix_kv_if_needed(buf.size(), &kv_victims);
                if (prefix_kv_bytes_used_ + buf.size() <= prefix_kv_bytes_budget_) {
                    prefix_kv_bytes_used_ += buf.size();
                    PrefixKvChunk chunk;
                    chunk.data = std::make_shared<std::vector<uint8_t>>(std::move(buf));
                    chunk.last_use = ++prefix_clock_;
                    chunk.dirty_spill = false;
                    prefix_kv_ring_.emplace(h, std::move(chunk));
                }
            }
            flush_evicted_kv_victims(kv_victims);
        });
    }

    reset_sequence();
    initialized_ = true;
}

void NemoChonkEngine::recompute_decensor_hash() noexcept {
    if (!decensor_gpu_.is_uploaded() || !decensor_cfg_.is_enabled()) {
        active_decensor_hash_ = {};
        return;
    }
    const float th = (decensor_cfg_.think_strength >= 0.0f)
        ? decensor_cfg_.think_strength : decensor_gpu_.default_think_strength();
    const float an = (decensor_cfg_.answer_strength >= 0.0f)
        ? decensor_cfg_.answer_strength : decensor_gpu_.default_answer_strength();
    const float eff_th = decensor_cfg_.strength_scale * std::max(0.0f, th);
    const float eff_an = decensor_cfg_.strength_scale * std::max(0.0f, an);
    if (eff_th <= 0.0f && eff_an <= 0.0f) {
        active_decensor_hash_ = {};
        return;
    }
    const float eff_tau = (decensor_cfg_.threshold_scale >= 0.0f)
        ? decensor_cfg_.threshold_scale : decensor_gpu_.default_threshold_scale();
    uint32_t f_th = 0, f_an = 0, f_tau = 0;
    std::memcpy(&f_th, &eff_th, sizeof(uint32_t));
    std::memcpy(&f_an, &eff_an, sizeof(uint32_t));
    std::memcpy(&f_tau, &eff_tau, sizeof(uint32_t));
    const uint64_t words[4] = {
        0x444543454E534F52ULL, // "DECENSOR"
        decensor_map_content_hash_.hi ^ decensor_map_content_hash_.lo,
        (uint64_t(f_th) << 32) | uint64_t(f_an),
        uint64_t(f_tau)
    };
    active_decensor_hash_ = hf::blake3_128_chain(
        decensor_map_content_hash_, reinterpret_cast<const int64_t*>(words), 4);
}

DecensorRuntimeStatus NemoChonkEngine::decensor_status() const {
    DecensorRuntimeStatus st;
    st.loaded = decensor_gpu_.is_uploaded();
    st.map_name = decensor_map_name_;
    if (!st.loaded) {
        return st;
    }
    st.hotspots = decensor_gpu_.num_hotspots();
    st.rank = decensor_gpu_.rank();
    st.vram_kib = std::round(decensor_vram_kib_ * 10.0) / 10.0;
    st.strength_scale = decensor_cfg_.strength_scale;
    st.think_strength = (decensor_cfg_.think_strength >= 0.0f)
        ? decensor_cfg_.think_strength : decensor_gpu_.default_think_strength();
    st.answer_strength = (decensor_cfg_.answer_strength >= 0.0f)
        ? decensor_cfg_.answer_strength : decensor_gpu_.default_answer_strength();
    st.threshold_scale = (decensor_cfg_.threshold_scale >= 0.0f)
        ? decensor_cfg_.threshold_scale : decensor_gpu_.default_threshold_scale();
    st.enabled = decensor_cfg_.is_enabled() && (st.think_strength > 0.0f || st.answer_strength > 0.0f);
    return st;
}

bool NemoChonkEngine::set_decensor_runtime(
    bool enabled, float think_strength, float answer_strength, float strength_scale)
{
    if (!decensor_gpu_.is_uploaded()) {
        return false;
    }
    const Hash128 old_hash = active_decensor_hash_;
    if (think_strength >= 0.0f) {
        decensor_cfg_.think_strength = std::clamp(think_strength, 0.0f, 10.0f);
    }
    if (answer_strength >= 0.0f) {
        decensor_cfg_.answer_strength = std::clamp(answer_strength, 0.0f, 10.0f);
    }
    if (!enabled) {
        if (decensor_cfg_.strength_scale > 0.0f) {
            decensor_saved_strength_scale_ = decensor_cfg_.strength_scale;
        }
        decensor_cfg_.strength_scale = 0.0f;
    } else {
        if (strength_scale > 0.0f) {
            decensor_cfg_.strength_scale = std::clamp(strength_scale, 0.0f, 10.0f);
            decensor_saved_strength_scale_ = decensor_cfg_.strength_scale;
        } else if (decensor_cfg_.strength_scale <= 0.0f) {
            decensor_cfg_.strength_scale = (decensor_saved_strength_scale_ > 0.0f)
                ? decensor_saved_strength_scale_ : 1.0f;
        }
    }
    recompute_decensor_hash();
    decensor_gpu_.set_think_mode(decensor_in_think_, decensor_cfg_, stream_);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
    if (active_decensor_hash_ != old_hash) {
        reset_sequence();
    }
    return true;
}

void NemoChonkEngine::set_decensor_think_mode(bool in_think_mode) {
    decensor_in_think_ = in_think_mode;
    if (in_think_mode) {
        lora_phase_state_ = 1u;
    } else if (lora_phase_state_ == 1u) {
        lora_phase_state_ = 2u;
    }
    if (has_decensor_loaded()) {
        decensor_gpu_.set_think_mode(in_think_mode, decensor_cfg_, stream_);
    }
}

void NemoChonkEngine::sync_decensor_think_mode_from_history() {
    if (!has_decensor_loaded() && !has_any_runtime_lora()) return;
    bool in_think = false;
    const bool has_chat_markers = (inst_open_id_ >= 0 && inst_close_id_ >= 0);
    uint8_t ph = has_chat_markers ? 0u : 2u;
    const size_t n = history_ids_.size();
    for (size_t i = 0; i < n; ++i) {
        const int64_t tid = history_ids_[i];
        if (think_open_id_ >= 0 && tid == think_open_id_) {
            in_think = true;
            ph = 1u;
        } else if (think_close_id_ >= 0 && tid == think_close_id_) {
            in_think = false;
            ph = 2u;
        } else if (has_chat_markers) {
            if (tid == inst_open_id_ || (phase_eos_id_ >= 0 && tid == phase_eos_id_)) {
                ph = 0u;
                in_think = false;
            } else if (tid == inst_close_id_) {
                const bool next_is_think =
                    lora_expect_think_ ||
                    (think_open_id_ >= 0 && (i + 1 < n) && history_ids_[i + 1] == think_open_id_);
                ph = next_is_think ? 0u : 2u;
                in_think = false;
            }
        }
    }
    lora_phase_state_ = ph;
    decensor_in_think_ = in_think;
    if (has_decensor_loaded()) {
        decensor_gpu_.set_think_mode(in_think, decensor_cfg_, stream_);
    }
}

void NemoChonkEngine::restore_committed_verify_phase(int n_acc, const int64_t* toks) {
    if (!has_decensor_loaded() && !has_any_runtime_lora()) {
        verify_row_phases_count_ = 0;
        verify_row_decensor_count_ = 0;
        return;
    }
    const bool has_chat_markers = (inst_open_id_ >= 0 && inst_close_id_ >= 0);
    bool need_full_rescan = false;
    if (has_any_runtime_lora()) {
        // Rare [/INST] boundary with a rejected draft lookahead token: rescan history for exact semantics.
        const bool inst_close_lookahead_ambig =
            has_chat_markers && toks && n_acc >= 0 &&
            toks[n_acc] == inst_close_id_ && (n_acc + 1 < verify_row_phases_count_);
        if (verify_row_phases_count_ > n_acc && n_acc >= 0 && !inst_close_lookahead_ambig) {
            lora_phase_state_ = verify_row_phases_[n_acc];
        } else {
            need_full_rescan = true;
        }
    }
    if (!need_full_rescan && has_decensor_loaded()) {
        if (verify_row_decensor_count_ > n_acc && n_acc >= 0) {
            decensor_in_think_ = verify_row_decensor_think_[n_acc];
            decensor_gpu_.set_think_mode(decensor_in_think_, decensor_cfg_, stream_);
        } else {
            need_full_rescan = true;
        }
    }
    verify_row_phases_count_ = 0;
    verify_row_decensor_count_ = 0;
    if (need_full_rescan) {
        sync_decensor_think_mode_from_history();
    }
}

void NemoChonkEngine::stage_runtime_lora_think_flags(
    const int64_t* tokens, int M, bool save_spec_hist, int64_t peek_next_tok)
{
    if (!has_any_runtime_lora() || !d_lora_row_think_flags_ || !h_lora_row_think_flags_ || M <= 0) {
        lora_batch_phase_mask_ = 0u;
        lora_batch_active_ = false;
        active_lora_row_phase_host_ = nullptr;
        verify_row_phases_count_ = 0;
        return;
    }
    const int n = std::min(M, lora_row_think_cap_);
    uint8_t* h_dst = h_lora_row_think_flags_ +
        size_t(lora_think_ring_slot_) * size_t(lora_row_think_cap_);
    lora_think_ring_slot_ = (lora_think_ring_slot_ + 1) & (kLoraThinkRingSlots - 1);

    const bool has_chat_markers = (inst_open_id_ >= 0 && inst_close_id_ >= 0);
    uint8_t ph = lora_phase_state_;
    uint8_t committed_ph = lora_phase_state_;
    uint8_t batch_mask = 0u;
    const int rec_n = save_spec_hist ? std::min(n, MAX_SPEC_K + 1) : 0;
    for (int m = 0; m < n; ++m) {
        const int64_t tid = tokens[m];
        if (think_open_id_ >= 0 && tid == think_open_id_) {
            ph = 1u;
        } else if (think_close_id_ >= 0 && tid == think_close_id_) {
            ph = 2u;
        } else if (has_chat_markers) {
            if (tid == inst_open_id_ || (phase_eos_id_ >= 0 && tid == phase_eos_id_)) {
                ph = 0u;
            } else if (tid == inst_close_id_) {
                const int64_t next_t = (m + 1 < M) ? tokens[m + 1] : peek_next_tok;
                const bool next_is_think =
                    lora_expect_think_ || (think_open_id_ >= 0 && next_t == think_open_id_);
                ph = next_is_think ? 0u : 2u;
            }
        }
        h_dst[m] = ph;
        batch_mask |= static_cast<uint8_t>(1u << (ph <= 2u ? ph : 2u));
        if (m < rec_n) {
            verify_row_phases_[m] = ph;
        }
        if (!save_spec_hist || m == 0) {
            committed_ph = ph;
        }
    }
    verify_row_phases_count_ = rec_n;
    lora_phase_state_ = committed_ph;
    lora_batch_phase_mask_ = batch_mask;
    lora_batch_active_ =
        (active_runtime_lora_idx_ != 0) &&
        ((batch_mask & lora_phase_gate_bitmask(active_runtime_lora_phase_gate_)) != 0u);
    active_lora_row_think_flags_ = d_lora_row_think_flags_;
    active_lora_row_phase_host_ = h_dst;
    if (lora_batch_active_) {
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_lora_row_think_flags_, h_dst, size_t(n) * sizeof(uint8_t),
            cudaMemcpyHostToDevice, stream_));
    }
}

void NemoChonkEngine::sync_gdp_ring_slot_to_device() {
    gdp_wy_host_committed_idx_ = gdp_ring_slot_ & 1;
    if (d_gdp_ring_slot_ && h_gdp_ring_slot_) {
        *h_gdp_ring_slot_ = static_cast<int32_t>(gdp_ring_slot_);
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_gdp_ring_slot_, h_gdp_ring_slot_, sizeof(int32_t),
            cudaMemcpyHostToDevice, stream_));
    }
    if (gdp_wy_shadow_active_ && d_gdp_wy_committed_idx_) {
        nemochonk_gdp_wy_set_committed_kernel<<<1, 1, 0, stream_>>>(
            d_gdp_wy_committed_idx_, static_cast<int32_t>(gdp_wy_host_committed_idx_));
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }
}

void NemoChonkEngine::commit_gdp_wy_shadow_verify(int old_slot, int M, int accept_count) {
    if (!gdp_wy_shadow_active_ || !d_gdp_wy_committed_idx_ || !d_gdp_wy_old_idx_ ||
        !d_gdp_wy_accept_count_) {
        return;
    }
    const int base = old_slot & 1;
    nemochonk_gdp_wy_set_scalars_kernel<<<1, 1, 0, stream_>>>(
        d_gdp_wy_old_idx_, d_gdp_wy_accept_count_,
        static_cast<int32_t>(base), static_cast<int32_t>(accept_count));
    HF_CUDA_CHECK(cudaPeekAtLastError());

    if (accept_count <= 0) {
        gdp_wy_host_committed_idx_ = base;
        gdp_ring_slot_ = base;
        sync_gdp_ring_slot_to_device();
        return;
    }

    const int QK_H = cfg_.gdp_n_qk_heads;
    const int V_H  = cfg_.gdp_n_v_heads;
    const int DK   = cfg_.gdp_qk_head_dim;
    const int DV   = cfg_.gdp_v_head_dim;
    const int R_HH = cfg_.gdp_num_householder;
    const int CK   = cfg_.gdp_conv_kernel_size;
    const int C    = QK_H * DK + QK_H * R_HH * DK + V_H * R_HH * DV;
    const size_t ssm_layer_elems = size_t(V_H) * size_t(DV) * size_t(DK);
    const size_t conv_layer_elems = size_t(C) * size_t(cfg_.gdp_conv_state_len());

    for (int g = 0; g < cfg_.num_gdp_layers; ++g) {
        GdpWyShadowCommitArgs cargs{};
        cargs.ssm_slot0 = d_gdp_state_ + size_t(g) * ssm_layer_elems;
        cargs.ssm_slot1 = cargs.ssm_slot0 + gdp_state_elems_;
        cargs.conv_slot0 = d_gdp_conv_state_ + size_t(g) * conv_layer_elems;
        cargs.conv_slot1 = cargs.conv_slot0 + gdp_conv_elems_;
        cargs.d_base_slot_idx = d_gdp_wy_old_idx_;
        cargs.d_accept_count = d_gdp_wy_accept_count_;
        uint8_t* cc_base = d_gdp_wy_commit_cache_ + size_t(g) * gdp_wy_commit_layout_.per_layer_bytes;
        cargs.d_cache_kn_f32 = reinterpret_cast<const float*>(cc_base + gdp_wy_commit_layout_.off_kn_f32);
        cargs.d_cache_dv_f32 = reinterpret_cast<const float*>(cc_base + gdp_wy_commit_layout_.off_dv_f32);
        cargs.d_cache_g_cum_f64 = reinterpret_cast<const double*>(cc_base + gdp_wy_commit_layout_.off_g_cum_f64);
        cargs.d_qkv_raw_hist = d_gdp_wy_qkv_raw_hist_ + size_t(g) * gdp_wy_qkv_raw_stride_elems_;
        cargs.M = M;
        cargs.max_m = gdp_wy_max_m_;
        cargs.H_V = V_H;
        cargs.DK = DK;
        cargs.DV = DV;
        cargs.R = R_HH;
        cargs.conv_k = CK;
        cargs.C = C;
        int32_t* flip_dst = (g + 1 == cfg_.num_gdp_layers) ? d_gdp_wy_committed_idx_ : nullptr;
        if (!launch_gdp_wy_shadow_commit_layer_host_a(cargs, accept_count, flip_dst, stream_)) {
            throw std::runtime_error("NemoChonkEngine: launch_gdp_wy_shadow_commit_layer_host_a failed");
        }
    }
    // launch_gdp_wy_shadow_commit_layer_host_a already flips d_gdp_wy_committed_idx_ to base ^ 1
    // on the final GDP layer for accept_count > 0; avoid overwriting d_gdp_wy_committed_idx_.
    gdp_wy_host_committed_idx_ = base ^ 1;
    gdp_ring_slot_ = gdp_wy_host_committed_idx_;
    if (d_gdp_ring_slot_ && h_gdp_ring_slot_) {
        *h_gdp_ring_slot_ = static_cast<int32_t>(gdp_ring_slot_);
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_gdp_ring_slot_, h_gdp_ring_slot_, sizeof(int32_t),
            cudaMemcpyHostToDevice, stream_));
    }
    if (cfg_.num_gdp_layers == 0) {
        nemochonk_gdp_wy_set_committed_kernel<<<1, 1, 0, stream_>>>(
            d_gdp_wy_committed_idx_, static_cast<int32_t>(gdp_wy_host_committed_idx_));
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }
}

void NemoChonkEngine::release_m654_slabs() noexcept {
    auto free_slab = [](auto*& p) noexcept {
        if (p != nullptr) {
            (void)cudaFree(p);
            p = nullptr;
        }
    };
    free_slab(d_m654_w6_);
    free_slab(d_m654_w5_);
    free_slab(d_m654_w4_);
    free_slab(d_m654_row_sc_);
    free_slab(d_m654_inv_perm_);
    free_slab(d_mtp_draft_logits_);
    m654_device_bytes_ = 0u;
    m654_header_ = {};
}

void NemoChonkEngine::release_draft_head_16k() noexcept {
    if (d_dh16_weights_ != nullptr) {
        (void)cudaFree(d_dh16_weights_);
        d_dh16_weights_ = nullptr;
    }
    if (d_dh16_row_scale_ != nullptr) {
        (void)cudaFree(d_dh16_row_scale_);
        d_dh16_row_scale_ = nullptr;
    }
    if (d_dh16_local_to_global_ != nullptr) {
        (void)cudaFree(d_dh16_local_to_global_);
        d_dh16_local_to_global_ = nullptr;
    }
    dh16_format_code_ = -1;
    dh16_draft_vocab_ = 0;
    dh16_device_bytes_ = 0u;
    draft_head_16k_active_ = false;
}

void NemoChonkEngine::dispatch_lm_head_m654(const float* x_f32, float* d_logits_out, int M) const {
    if (!lm_head_654_active_ || M <= 0 || !x_f32 || !d_logits_out) return;
    const int H = cfg_.dim;
    const int V = cfg_.vocab_size;
    half* h_in = reinterpret_cast<half*>(d_scratch_bf16_);
    launch_f32_to_f16(x_f32, h_in, size_t(M) * size_t(H), stream_);
#if defined(NEFON_HAS_V7_RDNA3_KERNELS) && (defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__HIP__))
    v7_rdna3::LmHeadTiered654Params p{};
    p.h_in_f16 = reinterpret_cast<const uint16_t*>(h_in);
    p.w6_buf = d_m654_w6_;
    p.w5_buf = d_m654_w5_;
    p.w4_buf = d_m654_w4_;
    p.row_sc = d_m654_row_sc_;
    p.inv_perm = d_m654_inv_perm_;
    p.logits = d_logits_out;
    p.g6_end_wg = m654_header_.g6_end_wg;
    p.g5_end_wg = m654_header_.g5_end_wg;
    if (M > 1) {
#if defined(NEFON_HAS_M654_BATCHED)
        if (v7_rdna3::launch_lm_head_tiered_654_batched(p, M, H, V, stream_) != cudaSuccess) {
            throw std::runtime_error("NemoChonkEngine: launch_lm_head_tiered_654_batched failed");
        }
#else
        for (int m = 0; m < M; ++m) {
            v7_rdna3::LmHeadTiered654Params pm = p;
            pm.h_in_f16 = p.h_in_f16 + size_t(m) * size_t(H);
            pm.logits = p.logits + size_t(m) * size_t(V);
            if (!v7_rdna3::launch_lm_head_tiered_654_1dispatch(pm, stream_)) {
                throw std::runtime_error("NemoChonkEngine: launch_lm_head_tiered_654_1dispatch failed");
            }
        }
#endif
    } else {
        if (!v7_rdna3::launch_lm_head_tiered_654_1dispatch(p, stream_)) {
            throw std::runtime_error("NemoChonkEngine: launch_lm_head_tiered_654_1dispatch failed");
        }
    }
#else
    (void)V;
    throw std::runtime_error("NemoChonkEngine: M654 dispatch invoked without NEFON_HAS_V7_RDNA3_KERNELS");
#endif
}

void NemoChonkEngine::dispatch_lm_head_m654_draft_top6(const float* x_f32) const {
    if (!lm_head_654_active_ || !x_f32 || !d_mtp_draft_logits_) return;
#if defined(NEFON_HAS_V7_RDNA3_KERNELS) && (defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__HIP__))
    half* h_in = reinterpret_cast<half*>(d_scratch_bf16_);
    launch_f32_to_f16(x_f32, h_in, size_t(cfg_.dim), stream_);
    v7_rdna3::LmHeadTiered654Params p{};
    p.h_in_f16 = reinterpret_cast<const uint16_t*>(h_in);
    p.w6_buf = d_m654_w6_;
    p.w5_buf = d_m654_w5_;
    p.w4_buf = d_m654_w4_;
    p.row_sc = d_m654_row_sc_;
    p.inv_perm = d_m654_inv_perm_;
    p.logits = d_mtp_draft_logits_;
    p.g6_end_wg = m654_header_.g6_end_wg;
    p.g5_end_wg = m654_header_.g5_end_wg;
    if (v7_rdna3::launch_lm_head_tiered_654_top6_only(p, 1, cfg_.dim, cfg_.vocab_size, stream_) != cudaSuccess) {
        throw std::runtime_error("NemoChonkEngine: launch_lm_head_tiered_654_top6_only failed");
    }
#else
    throw std::runtime_error("NemoChonkEngine: M654 dispatch invoked without NEFON_HAS_V7_RDNA3_KERNELS");
#endif
}

bool NemoChonkEngine::apply_k1s_int8_stage2_if_active(
    int slot,
    const float* d_acc_base_in,
    const uint16_t* d_svh_f16,
    const int32_t* d_s_q8,
    const float* d_s_scales,
    float* d_y_out,
    uint32_t M) const
{
    if (!lora_int8_device_enabled_) return false;
    const DeviceK1sInt8Target* tgt = rt_lora_.find_k1s_target(slot);
    if (!tgt) return false;
    return dispatch_k1s_int8_stage2(
        *tgt, d_acc_base_in, d_svh_f16, d_s_q8, d_s_scales, d_y_out, M, slot0_alpha_, stream_);
}

void NemoChonkEngine::refresh_page_balsa64_tail_pages(int start_tok, int count) {
    if (!page_balsa64_active_ || !d_pb64_pages_ || !d_dsa_idx_k_cache_ || count <= 0 || pb64_max_pages_ <= 0) {
        return;
    }
    const int end_tok_excl = std::min(max_seq_len_, start_tok + count);
    if (end_tok_excl <= start_tok || start_tok < 0) {
        return;
    }
    const bool log_pb64 = resolve_bool_env("NEFON_DSA_PAGE_BALSA64_LOG", false);
    const bool emit_diag =
        pb64_prune_consumer_ready_ && pb64_prune_calls_ > 0 &&
        start_tok >= 65536 && count <= verify_buf_rows_ &&
        d_pb64_active_count_ != nullptr && d_pb64_overflow_flag_ != nullptr &&
        d_pb64_tau_active_ != nullptr &&
        (log_pb64 || pb64_mark_diag_logged(this));
    if (emit_diag) {
        int32_t h_active_pages = 0;
        int32_t h_ovf = 0;
        int32_t h_tau_active[MAX_SPEC_K + 1] = {};
        const cudaError_t e1 = cudaMemcpyAsync(
            &h_active_pages, d_pb64_active_count_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        const cudaError_t e2 = cudaMemcpyAsync(
            &h_ovf, d_pb64_overflow_flag_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        const cudaError_t e3 = cudaMemcpyAsync(
            h_tau_active, d_pb64_tau_active_, size_t(count) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        if (e1 == cudaSuccess && e2 == cudaSuccess && e3 == cudaSuccess &&
            cudaStreamSynchronize(stream_) == cudaSuccess) {
            const int total_causal_pages =
                static_cast<int>(page_balsa64::page_balsa64_num_pages(static_cast<size_t>(end_tok_excl)));
            int tau_on = 0;
            for (int m = 0; m < count; ++m) {
                if (h_tau_active[m] != 0) ++tau_on;
            }
            pb64_last_active_count_ = h_active_pages;
            pb64_last_pruned_pages_ = std::max(0, total_causal_pages - h_active_pages);
            std::fprintf(stderr,
                "[nemochonk] Page-BALSA-64 diag: past_len=%d M=%d tau_active=%d/%d active_pages=%d/%d pruned=%d ovf=%d\n",
                start_tok, count, tau_on, count, h_active_pages, total_causal_pages,
                pb64_last_pruned_pages_, h_ovf);
            std::fflush(stderr);
        }
    }
    const int p0 = std::clamp(start_tok / page_balsa64::kPageSize, 0, pb64_max_pages_ - 1);
    const int p1 = std::clamp((end_tok_excl - 1) / page_balsa64::kPageSize, p0, pb64_max_pages_ - 1);
    const int n_pages = p1 - p0 + 1;
    const page_balsa64::KeyFormat pb_fmt =
        idx_int4_ ? page_balsa64::KeyFormat::kInt4Wht128 : page_balsa64::KeyFormat::kFp8E4M3Fn;
    for (int idx_o = 0; idx_o < pb64_num_layers_; ++idx_o) {
        uint8_t* idx_k_cache = d_dsa_idx_k_cache_ + size_t(idx_o) * dsa_idx_k_layer_bytes_;
        page_balsa64::PageBalsa64Entry* layer_pages =
            d_pb64_pages_ + size_t(idx_o) * size_t(pb64_max_pages_);
        HF_CUDA_CHECK(page_balsa64::launch_page_balsa64_build(
            idx_k_cache, pb_fmt, layer_pages, pb64_max_pages_,
            end_tok_excl, p0, n_pages, 0, nullptr, nullptr, stream_));
    }
}

LoRAPhaseGate NemoChonkEngine::runtime_lora_phase_gate(const std::string& name) const noexcept {
    auto it = runtime_lora_index_.find(name);
    if (it == runtime_lora_index_.end() || it->second <= 0) {
        return LoRAPhaseGate::All;
    }
    const size_t idx = static_cast<size_t>(it->second - 1);
    return (idx < runtime_lora_phase_gates_.size()) ? runtime_lora_phase_gates_[idx] : LoRAPhaseGate::All;
}

void NemoChonkEngine::set_mask_reserved_992_995(bool enabled) {
    if (mask_reserved_992_995_ != enabled) {
        mask_reserved_992_995_ = enabled;
        destroy_m1_graphs();
        destroy_verify_graphs();
        destroy_mtp_graphs();
    }
}

Slot0Status NemoChonkEngine::slot0_status() const {
    std::lock_guard<std::mutex> lk(active_lora_mtx_);
    Slot0Status st;
    st.loaded = has_slot0_;
    st.name = slot0_name_;
    st.alpha = has_slot0_ ? slot0_alpha_ : 0.0f;
    st.vram_mib = double(slot0_vram_bytes_) / (1024.0 * 1024.0);
    return st;
}

Slot1Status NemoChonkEngine::slot1_status() const {
    std::lock_guard<std::mutex> lk(active_lora_mtx_);
    Slot1Status st;
    st.loaded = has_slot1_;
    st.name = slot1_name_;
    st.scale = has_slot1_ ? slot1_scale_ : 0.0f;
    st.vram_mib = double(slot1_vram_bytes_) / (1024.0 * 1024.0);
    return st;
}

Slot2Status NemoChonkEngine::slot2_status(const std::string& pinned_name) const {
    std::lock_guard<std::mutex> lk(active_lora_mtx_);
    Slot2Status st;
    st.active = active_runtime_lora_name_;
    st.pinned = pinned_name;
    st.hotpool_mib = double(lora_hotpool_used_bytes_) / (1024.0 * 1024.0);
    st.hotpool_cap_mib = lora_hotpool_cap_mib_;
    st.adapters = runtime_lora_names_;
    return st;
}

bool NemoChonkEngine::set_slot0_alpha(float alpha) {
    if (!has_slot0_ || !is_valid_slot0_alpha(alpha)) {
        return false;
    }
    const float next_alpha = (quantize_slot0_alpha_u32(alpha) == 0u) ? 0.0f : alpha;
    {
        std::lock_guard<std::mutex> lk(active_lora_mtx_);
        if (quantize_slot0_alpha_u32(next_alpha) == quantize_slot0_alpha_u32(slot0_alpha_) &&
            (next_alpha == 0.0f) == (slot0_alpha_ == 0.0f)) {
            slot0_alpha_ = next_alpha;
            return true;
        }
        slot0_alpha_ = next_alpha;
        for (size_t s = 0; s < host_slot0_table_.size(); ++s) {
            const auto& base = host_slot0_base_table_[s];
            auto& dst = host_slot0_table_[s];
            dst = base;
            if (base.rank > 0 && next_alpha > 0.0f) {
                dst.scale = base.scale * next_alpha;
            } else {
                dst.scale = 0.0f;
                dst.rank = 0;
            }
        }
        if (d_slot0_slots_ && !host_slot0_table_.empty()) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_slot0_slots_, host_slot0_table_.data(),
                host_slot0_table_.size() * sizeof(RuntimeLoRASlotDesc),
                cudaMemcpyHostToDevice, stream_));
        }
        recompute_combined_lora_hash_locked();
    }
    // Live KV/GDP states belong to the previous alpha0; clear sequence so eval_prefill
    // restores the newly selected (slot0, alpha0, slot1, slot2) isolated cached prefix.
    reset_sequence();
    return true;
}

bool NemoChonkEngine::set_active_runtime_lora(const std::string& name, int phase_override) {
    if (!has_runtime_lora_) {
        return name.empty();
    }
    int target_idx = 0;
    if (!name.empty()) {
        auto it = runtime_lora_index_.find(name);
        if (it == runtime_lora_index_.end()) {
            return false;
        }
        target_idx = it->second;
    }
    LoRAPhaseGate eff_phase = LoRAPhaseGate::All;
    if (target_idx > 0) {
        if (phase_override >= 0 && phase_override <= 2) {
            eff_phase = static_cast<LoRAPhaseGate>(phase_override);
        } else if (phase_override > 2) {
            return false;
        } else {
            eff_phase = runtime_lora_phase_gates_[size_t(target_idx - 1)];
        }
    }
    if (target_idx == active_runtime_lora_idx_ && eff_phase == active_runtime_lora_phase_gate_) {
        return true;
    }
    const auto& base_table = host_lora_slot_tables_[size_t(target_idx)];
    Hash128 new_s2_hash = runtime_lora_hashes_[size_t(target_idx)];
    const bool phase_changed =
        (target_idx > 0 && eff_phase != runtime_lora_phase_gates_[size_t(target_idx - 1)]);
    if (phase_changed) {
        new_s2_hash = derive_runtime_lora_hash(
            runtime_lora_content_hashes_[size_t(target_idx)],
            runtime_lora_scales_[size_t(target_idx)],
            eff_phase);
    }

    const bool is_resident =
        (size_t(target_idx) < slot2_resident_.size()) && slot2_resident_[size_t(target_idx)];
    if (is_resident && !phase_changed &&
        size_t(target_idx) < d_slot2_tables_.size() &&
        d_slot2_tables_[size_t(target_idx)] != nullptr &&
        d_slot2_active_table_ptr_ != nullptr) {
        // 0 us hot-pool pointer swap (zero H2D weight/descriptor re-upload!).
        const RuntimeLoRASlotDesc* next_ptr = d_slot2_tables_[size_t(target_idx)];
        if (slot2_ptr_mapped_ && h_slot2_active_table_ptr_ != nullptr) {
            if (*h_slot2_active_table_ptr_ != next_ptr) {
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
                *h_slot2_active_table_ptr_ = next_ptr;
            }
        } else {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_slot2_active_table_ptr_, &next_ptr, sizeof(next_ptr),
                cudaMemcpyHostToDevice, stream_));
        }
    } else if (!is_resident && d_slot2_cold_weights_ != nullptr && d_slot2_cold_slots_ != nullptr) {
        if (loaded_cold_slot2_idx_ != target_idx) {
            const auto& cold_pack = host_slot2_cold_weights_[size_t(target_idx)];
            if (!cold_pack.empty()) {
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_slot2_cold_weights_, cold_pack.data(),
                    cold_pack.size() * sizeof(__nv_bfloat16),
                    cudaMemcpyHostToDevice, stream_));
            }
            loaded_cold_slot2_idx_ = target_idx;
        }
        const RuntimeLoRASlotDesc* tbl_src = base_table.data();
        if (phase_changed) {
            scratch_slot2_cold_table_ = base_table;
            for (auto& desc : scratch_slot2_cold_table_) {
                desc.phase_gate = static_cast<uint32_t>(eff_phase);
            }
            tbl_src = scratch_slot2_cold_table_.data();
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_slot2_cold_slots_, tbl_src,
            size_t(runtime_lora_num_slots_) * sizeof(RuntimeLoRASlotDesc),
            cudaMemcpyHostToDevice, stream_));
        if (d_slot2_active_table_ptr_ != nullptr) {
            const RuntimeLoRASlotDesc* next_ptr = d_slot2_cold_slots_;
            if (slot2_ptr_mapped_ && h_slot2_active_table_ptr_ != nullptr) {
                if (*h_slot2_active_table_ptr_ != next_ptr) {
                    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
                    *h_slot2_active_table_ptr_ = next_ptr;
                }
            } else {
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_slot2_active_table_ptr_, &next_ptr, sizeof(next_ptr),
                    cudaMemcpyHostToDevice, stream_));
            }
        }
    } else {
        const RuntimeLoRASlotDesc* src_ptr = base_table.data();
        if (phase_changed) {
            scratch_lora_slot_table_ = base_table;
            for (auto& desc : scratch_lora_slot_table_) {
                desc.phase_gate = static_cast<uint32_t>(eff_phase);
            }
            src_ptr = scratch_lora_slot_table_.data();
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_active_lora_slots_, src_ptr,
            size_t(runtime_lora_num_slots_) * sizeof(RuntimeLoRASlotDesc),
            cudaMemcpyHostToDevice, stream_));
        if (d_slot2_active_table_ptr_ != nullptr) {
            const RuntimeLoRASlotDesc* next_ptr = d_active_lora_slots_;
            if (slot2_ptr_mapped_ && h_slot2_active_table_ptr_ != nullptr) {
                if (*h_slot2_active_table_ptr_ != next_ptr) {
                    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
                    *h_slot2_active_table_ptr_ = next_ptr;
                }
            } else {
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_slot2_active_table_ptr_, &next_ptr, sizeof(next_ptr),
                    cudaMemcpyHostToDevice, stream_));
            }
        }
    }
    {
        std::lock_guard<std::mutex> lk(active_lora_mtx_);
        active_runtime_lora_idx_ = target_idx;
        active_runtime_lora_phase_gate_ = eff_phase;
        active_runtime_lora_name_ = (target_idx == 0) ? std::string{} : runtime_lora_names_[size_t(target_idx - 1)];
        slot2_active_hash_ = new_s2_hash;
        recompute_combined_lora_hash_locked();
    }
    // Live KV/GDP states belong to the previous adapter/phase; clear sequence so eval_prefill
    // restores the newly selected adapter+phase's isolated cached prefix from the RAM ring.
    reset_sequence();
    return true;
}

bool NemoChonkEngine::is_initialized() const { return initialized_; }
const NemoChonkConfig& NemoChonkEngine::config() const { return cfg_; }
void NemoChonkEngine::set_batch_slot_phase(int slot, uint8_t phase) {
    if (slot < 0 || slot >= MAX_BATCH_SLOTS) return;
    batch_slot_phase_[slot] = (phase <= 2u) ? phase : 2u;
}

void NemoChonkEngine::fork_batch_slots_from_live(const int32_t* slot_ids, int B) {
    if (!initialized_) {
        throw std::runtime_error("NemoChonkEngine::fork_batch_slots_from_live: engine not initialized");
    }
    if (max_batch_slots_ <= 1) {
        throw std::runtime_error("NemoChonkEngine::fork_batch_slots_from_live: batching disabled (max_batch_slots == 1)");
    }
    if (!slot_ids || B <= 0 || B > max_batch_slots_) {
        throw std::invalid_argument("NemoChonkEngine::fork_batch_slots_from_live: invalid slot_ids or B");
    }
    const int src_slot = gdp_ring_slot_;
    if (src_slot < 0 || src_slot >= gdp_ring_slots_) {
        throw std::runtime_error("NemoChonkEngine::fork_batch_slots_from_live: invalid live gdp_ring_slot");
    }
    const size_t ssm_bytes = gdp_state_elems_ * sizeof(float);
    const size_t conv_bytes = gdp_conv_elems_ * sizeof(float);
    const float* src_ssm = d_gdp_state_ ? (d_gdp_state_ + size_t(src_slot) * gdp_state_elems_) : nullptr;
    const float* src_conv = d_gdp_conv_state_ ? (d_gdp_conv_state_ + size_t(src_slot) * gdp_conv_elems_) : nullptr;
    for (int b = 0; b < B; ++b) {
        const int dst_slot = slot_ids[b];
        if (dst_slot < 0 || dst_slot >= gdp_ring_slots_ || dst_slot >= MAX_BATCH_SLOTS) {
            throw std::invalid_argument("NemoChonkEngine::fork_batch_slots_from_live: slot id out of range");
        }
        batch_slot_phase_[dst_slot] = lora_phase_state_;
        if (dst_slot == src_slot) continue;
        if (src_ssm && ssm_bytes > 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_gdp_state_ + size_t(dst_slot) * gdp_state_elems_,
                src_ssm, ssm_bytes, cudaMemcpyDeviceToDevice, stream_));
        }
        if (src_conv && conv_bytes > 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_gdp_conv_state_ + size_t(dst_slot) * gdp_conv_elems_,
                src_conv, conv_bytes, cudaMemcpyDeviceToDevice, stream_));
        }
    }
}

void NemoChonkEngine::forward_batch_decode(
    const int32_t* slot_ids,
    const int64_t* tokens,
    const int32_t* suffix_lens,
    int shared_prefix_len,
    int B,
    bool all_greedy,
    const NemoChonkSampleParams* row_sp,
    int32_t* out_tokens,
    bool return_logits)
{
    if (!initialized_) {
        throw std::runtime_error("NemoChonkEngine::forward_batch_decode: engine not initialized");
    }
    if (max_batch_slots_ <= 1 || !h_batch_pkt_ || !d_batch_pkt_) {
        throw std::runtime_error("NemoChonkEngine::forward_batch_decode: batching disabled (max_batch_slots == 1)");
    }
    if (!slot_ids || !tokens || !suffix_lens || !out_tokens || B <= 0 || B > max_batch_slots_) {
        throw std::invalid_argument("NemoChonkEngine::forward_batch_decode: invalid arguments or B out of range");
    }
    if (!all_greedy && row_sp == nullptr) {
        throw std::invalid_argument("NemoChonkEngine::forward_batch_decode: row_sp required when !all_greedy");
    }
    if (shared_prefix_len < 0 || shared_prefix_len > max_seq_len_) {
        throw std::invalid_argument("NemoChonkEngine::forward_batch_decode: shared_prefix_len out of range");
    }
    if (B > max_chunk_ || B > verify_buf_rows_) {
        throw std::runtime_error("NemoChonkEngine::forward_batch_decode: B exceeds scratch/verify buffer rows");
    }
    if (longctx_pageable_8m_active_ || dsa_mqa_cpu_avx512_ ||
        (cfg_.num_dsa_layers > 0 && d_dsa_kv_cache_ == nullptr) ||
        (num_indexer_layers_ > 0 && d_dsa_idx_k_cache_ == nullptr)) {
        throw std::runtime_error("NemoChonkEngine::forward_batch_decode: requires GPU-accessible KV/idx caches (non-pageable)");
    }
    if (cfg_.num_gdp_layers > 0 &&
        !(cfg_.gdp_conv_kernel_size == 4 &&
          cfg_.gdp_n_qk_heads == cfg_.gdp_n_v_heads &&
          cfg_.gdp_qk_head_dim == 128 &&
          cfg_.gdp_v_head_dim == 64 &&
          cfg_.gdp_num_householder <= 8 &&
          d_buf_zgate_ != nullptr)) {
        throw std::runtime_error("NemoChonkEngine::forward_batch_decode: GDP shape unsupported by multi-slot fused kernel");
    }

    last_verify_valid_ = false;
    wait_clear_kv_prefetch();

    const int S_base = max_seq_len_;
    const int S_cap = slot_suffix_cap_;
    int max_suf_in_batch = 0;
    int max_row_len = 0;
    std::memset(h_batch_pkt_, 0, sizeof(BatchDecodePacket));
    h_batch_pkt_->shared_prefix_pos = std::max(0, shared_prefix_len - 1);
    for (int b = 0; b < MAX_BATCH_SLOTS; ++b) {
        h_batch_pkt_->gdp_slots[b] = -1;
    }
    for (int b = 0; b < B; ++b) {
        const int slot = slot_ids[b];
        if (slot < 0 || slot >= max_batch_slots_ || slot >= gdp_ring_slots_) {
            throw std::invalid_argument("NemoChonkEngine::forward_batch_decode: slot_id out of range");
        }
        const int suf = suffix_lens[b];
        if (suf < 0 || suf + 1 > S_cap) {
            throw std::invalid_argument("NemoChonkEngine::forward_batch_decode: suffix_len exceeds slot_suffix_cap");
        }
        int64_t tid = tokens[b];
        if (tid < 0 || tid >= cfg_.vocab_size) tid = 0;
        const int phys_base = S_base + slot * S_cap;
        const int row_len = shared_prefix_len + suf + 1;
        h_batch_pkt_->token_ids[b] = static_cast<int32_t>(tid);
        h_batch_pkt_->gdp_slots[b] = slot;
        h_batch_pkt_->write_pos[b] = phys_base + suf;
        h_batch_pkt_->row_lens[b] = row_len;
        h_batch_pkt_->prefix_lens[b] = shared_prefix_len;
        h_batch_pkt_->slot_phys_base[b] = phys_base;
        h_batch_pkt_->suffix_lens[b] = suf + 1;
        h_batch_pkt_->row_seeds[b] = (!all_greedy && row_sp != nullptr) ? row_sp[b].rng_seed : 0ULL;
        max_suf_in_batch = std::max(max_suf_in_batch, suf + 1);
        max_row_len = std::max(max_row_len, row_len);
    }

    // Per-slot LoRA phase gating (leaves single-stream lora_phase_state_ untouched).
    // The phases travel inside BatchDecodePacket, so the step needs a single H2D copy.
    struct RestoreLoraFlagsPtr {
        const uint8_t*& ptr;
        const uint8_t* single_stream;
        ~RestoreLoraFlagsPtr() { ptr = single_stream; }
    } restore_lora_flags{active_lora_row_think_flags_, d_lora_row_think_flags_};
    if (has_any_runtime_lora() && d_lora_row_think_flags_ && h_lora_row_think_flags_) {
        uint8_t* h_dst = h_batch_pkt_->lora_phase;
        const bool has_chat_markers = (inst_open_id_ >= 0 && inst_close_id_ >= 0);
        uint8_t batch_mask = 0u;
        for (int b = 0; b < B; ++b) {
            const int slot = slot_ids[b];
            uint8_t ph = batch_slot_phase_[slot];
            const int64_t tid = tokens[b];
            if (think_open_id_ >= 0 && tid == think_open_id_) {
                ph = 1u;
            } else if (think_close_id_ >= 0 && tid == think_close_id_) {
                ph = 2u;
            } else if (has_chat_markers) {
                if (tid == inst_open_id_ || (phase_eos_id_ >= 0 && tid == phase_eos_id_)) {
                    ph = 0u;
                } else if (tid == inst_close_id_) {
                    ph = lora_expect_think_ ? 0u : 2u;
                }
            }
            batch_slot_phase_[slot] = ph;
            h_dst[b] = ph;
            batch_mask |= static_cast<uint8_t>(1u << (ph <= 2u ? ph : 2u));
        }
        lora_batch_phase_mask_ = batch_mask;
        lora_batch_active_ =
            (active_runtime_lora_idx_ != 0) &&
            ((batch_mask & lora_phase_gate_bitmask(active_runtime_lora_phase_gate_)) != 0u);
        active_lora_row_think_flags_ = d_batch_pkt_->lora_phase;
        active_lora_row_phase_host_ = h_dst;
    } else {
        lora_batch_phase_mask_ = 0u;
        lora_batch_active_ = false;
        active_lora_row_think_flags_ = nullptr;
        active_lora_row_phase_host_ = nullptr;
    }

    warmup_dsa_fast_scratch(stream_);
    HF_CUDA_CHECK(cudaMemcpyAsync(
        d_batch_pkt_, h_batch_pkt_, sizeof(BatchDecodePacket), cudaMemcpyHostToDevice, stream_));

    const int H = cfg_.dim;
    const int V = cfg_.vocab_size;
    const int R_RES = cfg_.num_residuals;
    const int n_blocks = cfg_.num_blocks;
    const int topk_cap = std::max(1, cfg_.dsa_topk);
    const bool use_sparse_mqa = (cfg_.num_dsa_layers > 0) && (max_row_len > topk_cap);
    int batch_max_suf_append = 0;
    int batch_prefix_k = 0;
    if (use_sparse_mqa) {
        const int rounded_suf = ((max_suf_in_batch + 255) / 256) * 256;
        batch_max_suf_append = std::min(topk_cap, std::max(std::min(512, topk_cap / 2), rounded_suf));
        batch_prefix_k = std::max(0, topk_cap - batch_max_suf_append);
        if (batch_prefix_k >= shared_prefix_len) {
            batch_prefix_k = 0;
            batch_max_suf_append = topk_cap;
        }
    }
    const bool use_hist11 = use_sparse_mqa && (shared_prefix_len >= 2048);
    const int est_sel = use_sparse_mqa ? topk_cap : max_row_len;
    const int mqa_splits = (cfg_.num_dsa_layers > 0)
        ? compute_dsa_mqa_splits_bucketed(est_sel, B, cfg_.head_dim, cfg_.n_heads)
        : 1;
    const bool cder_dynamic_active = (gdp_cder_mode_ == 1 && max_row_len > 262144);
    // Trunk-only batch decode stays 100% GPU-direct whenever all trunk MoE layers are in VRAM
    // (is_trunk_gpu_direct()), even if MTP has <10 VRAM experts.
    const bool can_batch_graph =
        use_verify_graphs_ && !audit_dumper_.enabled() && !cder_dynamic_active &&
        (d_tok_emb_mapped_ != nullptr) && !tok_emb_wide_ &&
        (cfg_.num_moe_layers == 0 || moe_pool_.is_trunk_gpu_direct());

    auto run_batch_trunk_and_head = [&](bool dev_emb) {
        if (dev_emb) {
            launch_embed_lookup_rows(
                d_tok_emb_mapped_, d_batch_pkt_->token_ids, d_mixed_, B, H, H,
                V, tok_emb_dtype_code_, stream_);
            launch_wide_res_init(d_mixed_, d_streams_, B, H, R_RES, stream_);
        }
        if (n_blocks > 0) {
            const auto& b0 = blocks_[0];
            if (b0.spec.ffn_type == FfnType::Moe) {
                launch_wide_res_dual_read_rmsnorm_local(
                    d_streams_,
                    b0.attn_conn.read_logit, b0.attn_conn.norm_w, d_mixed_,
                    b0.shortcut_read_logit, b0.shortcut_norm_w, d_sc_in_,
                    B, H, R_RES, cfg_.norm_eps, stream_);
            } else {
                launch_wide_res_read_rmsnorm(
                    d_streams_, b0.attn_conn.read_logit, b0.attn_conn.norm_w,
                    d_mixed_, B, H, R_RES, cfg_.norm_eps, stream_);
            }
        }
        for (int b = 0; b < n_blocks; ++b) {
            const float* next_r1 = d_final_read_logit_;
            const float* next_nw1 = d_final_norm_w_;
            float* next_out1 = d_mixed_;
            const float* next_r2 = nullptr;
            const float* next_nw2 = nullptr;
            float* next_out2 = nullptr;
            if (b + 1 < n_blocks) {
                const auto& nb = blocks_[b + 1];
                next_r1 = nb.attn_conn.read_logit;
                next_nw1 = nb.attn_conn.norm_w;
                next_out1 = d_mixed_;
                if (nb.spec.ffn_type == FfnType::Moe) {
                    next_r2 = nb.shortcut_read_logit;
                    next_nw2 = nb.shortcut_norm_w;
                    next_out2 = d_sc_in_;
                }
            }
            run_block_multi(
                b, B, shared_prefix_len, /*save_spec_hist=*/false, /*read_already_done=*/true,
                next_r1, next_nw1, next_out1,
                next_r2, next_nw2, next_out2,
                /*dsa_use_dpos=*/true, use_sparse_mqa, use_hist11, mqa_splits, /*next_dsa_qo=*/-1,
                d_batch_pkt_, batch_prefix_k, batch_max_suf_append, max_row_len);
        }
        if (n_blocks == 0) {
            launch_wide_res_read_rmsnorm(
                d_streams_, d_final_read_logit_, d_final_norm_w_,
                d_mixed_, B, H, R_RES, cfg_.norm_eps, stream_);
        }
        if (lm_head_654_active_) {
            dispatch_lm_head_m654(d_mixed_, d_logits_, B);
        } else {
            launch_linear(w_output_, d_mixed_, d_logits_, B, false, d_scratch_bf16_, cublas_, stream_);
        }
        if (mask_reserved_992_995_) {
            launch_mask_reserved_logits_992_995(d_logits_, B, V, stream_);
        }
    };

    if (can_batch_graph) {
        const int cur_lora_var = current_lora_graph_variant();
        const int b_regime =
            (use_sparse_mqa ? 1 : 0) |
            (use_hist11 ? 2 : 0) |
            ((dsa_alpha_regime_bit(has_per_head_alpha_, 0, max_row_len, dsa_per_head_alpha_n0_) != 0) ? 4 : 0) |
            (stream_idx_state_.enabled ? 8 : 0) |
            (mqa_splits << 4);
        BatchGraphEntry* b_entry = nullptr;
        const int b_cap = use_graph_cache_ ? BATCH_GRAPH_CACHE_SLOTS : 1;
        for (int s = 0; s < b_cap; ++s) {
            auto& e = batch_graph_cache_[B][s];
            if (e.exec && e.regime == b_regime &&
                e.prefix_k == batch_prefix_k &&
                e.max_suf_append == batch_max_suf_append &&
                e.lora_variant == cur_lora_var &&
                e.lora_active == lora_batch_active_ &&
                e.mask_reserved == mask_reserved_992_995_) {
                b_entry = &e;
                break;
            }
        }
        if (!b_entry) {
            int pick = 0;
            uint64_t oldest = UINT64_MAX;
            for (int s = 0; s < b_cap; ++s) {
                auto& e = batch_graph_cache_[B][s];
                if (!e.exec) { pick = s; break; }
                if (e.last_use < oldest) { oldest = e.last_use; pick = s; }
            }
            b_entry = &batch_graph_cache_[B][pick];
            if (b_entry->exec) {
                (void)cudaGraphExecDestroy(b_entry->exec);
                *b_entry = {};
            }
            cudaGraph_t g = nullptr;
            HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
            run_batch_trunk_and_head(/*dev_emb=*/true);
            HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
            HF_CUDA_CHECK(cudaGraphInstantiate(&b_entry->exec, g, nullptr, nullptr, 0));
            HF_CUDA_CHECK(cudaGraphDestroy(g));
            b_entry->regime = b_regime;
            b_entry->prefix_k = batch_prefix_k;
            b_entry->max_suf_append = batch_max_suf_append;
            b_entry->lora_variant = cur_lora_var;
            b_entry->lora_active = lora_batch_active_;
            b_entry->mask_reserved = mask_reserved_992_995_;
        }
        b_entry->last_use = ++batch_graph_clock_;
        HF_CUDA_CHECK(cudaGraphLaunch(b_entry->exec, stream_));
    } else {
        const bool use_dev_emb = (d_tok_emb_mapped_ != nullptr) && !tok_emb_wide_;
        if (!use_dev_emb) {
            lookup_embeddings_to_device(tokens, B, d_mixed_);
        }
        run_batch_trunk_and_head(use_dev_emb);
    }

    if (cfg_.num_moe_layers > 0) {
        moe_pool_.record_tokens_processed(static_cast<uint64_t>(B));
    }

    if (return_logits && h_verify_logits_.size() >= size_t(B) * size_t(V)) {
        HF_CUDA_CHECK(cudaMemcpyAsync(
            h_verify_logits_.data(), d_logits_,
            size_t(B) * size_t(V) * sizeof(float),
            cudaMemcpyDeviceToHost, stream_));
        last_logits_rows_ = B;
        last_logits_selected_row_ = 0;
    }

    if (all_greedy) {
        launch_argmax_batch(
            d_logits_, d_argmax_, B, V, stream_,
            greedy_banned_tok_, d_argmax_stage_vals_, d_argmax_stage_idx_,
            mask_reserved_992_995_, greedy_banned_tok2_);
        if (h_verify_argmax_) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                h_verify_argmax_, d_argmax_, size_t(B) * sizeof(int32_t),
                cudaMemcpyDeviceToHost, stream_));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
            std::memcpy(out_tokens, h_verify_argmax_, size_t(B) * sizeof(int32_t));
        } else {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                out_tokens, d_argmax_, size_t(B) * sizeof(int32_t),
                cudaMemcpyDeviceToHost, stream_));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
        return;
    }

    bool any_pen_or_bias = false;
    for (int b = 0; b < B; ++b) {
        const auto& sp = row_sp[b];
        const bool has_pen_coeff =
            (std::fabs(sp.repetition_penalty - 1.0f) > 1e-5f) ||
            (std::fabs(sp.presence_penalty) > 1e-5f) ||
            (std::fabs(sp.frequency_penalty) > 1e-5f);
        const int n_pen = (has_pen_coeff && sp.penalty_token_ids && sp.penalty_token_counts && sp.num_penalty_tokens > 0)
            ? sp.num_penalty_tokens : 0;
        const int n_bias = (sp.logit_bias_ids && sp.logit_bias_vals && sp.num_logit_bias > 0)
            ? sp.num_logit_bias : 0;
        if (n_pen == 0 && n_bias == 0) continue;
        any_pen_or_bias = true;
        if (n_pen > pen_cap_) {
            if (d_pen_ids_) (void)cudaFree(d_pen_ids_);
            if (d_pen_counts_) (void)cudaFree(d_pen_counts_);
            pen_cap_ = std::max(n_pen, std::max(256, pen_cap_ * 2));
            HF_CUDA_CHECK(cudaMalloc(&d_pen_ids_, size_t(pen_cap_) * sizeof(int32_t)));
            HF_CUDA_CHECK(cudaMalloc(&d_pen_counts_, size_t(pen_cap_) * sizeof(int32_t)));
        }
        if (n_bias > bias_cap_) {
            if (d_bias_ids_) (void)cudaFree(d_bias_ids_);
            if (d_bias_vals_) (void)cudaFree(d_bias_vals_);
            bias_cap_ = std::max(n_bias, std::max(64, bias_cap_ * 2));
            HF_CUDA_CHECK(cudaMalloc(&d_bias_ids_, size_t(bias_cap_) * sizeof(int32_t)));
            HF_CUDA_CHECK(cudaMalloc(&d_bias_vals_, size_t(bias_cap_) * sizeof(float)));
        }
        if (n_pen > 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(d_pen_ids_, sp.penalty_token_ids, size_t(n_pen) * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream_));
            HF_CUDA_CHECK(cudaMemcpyAsync(d_pen_counts_, sp.penalty_token_counts, size_t(n_pen) * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream_));
        }
        if (n_bias > 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(d_bias_ids_, sp.logit_bias_ids, size_t(n_bias) * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream_));
            HF_CUDA_CHECK(cudaMemcpyAsync(d_bias_vals_, sp.logit_bias_vals, size_t(n_bias) * sizeof(float),
                                          cudaMemcpyHostToDevice, stream_));
        }
        launch_sampler_apply_penalties_bias(
            d_logits_ + size_t(b) * size_t(V), 1, V,
            d_pen_ids_, d_pen_counts_, n_pen,
            /*d_draft_ids=*/nullptr, /*n_drafts=*/0,
            d_bias_ids_, d_bias_vals_, n_bias,
            sp.repetition_penalty, sp.presence_penalty, sp.frequency_penalty,
            stream_);
    }
    if (any_pen_or_bias && mask_reserved_992_995_) {
        launch_mask_reserved_logits_992_995(d_logits_, B, V, stream_);
    }

    bool uniform_sp = true;
    const auto& sp0 = row_sp[0];
    for (int b = 1; b < B; ++b) {
        const auto& sp = row_sp[b];
        if (sp.temperature != sp0.temperature || sp.top_k != sp0.top_k ||
            sp.top_p != sp0.top_p || sp.min_p != sp0.min_p) {
            uniform_sp = false;
            break;
        }
    }
    if (uniform_sp) {
        launch_nemochonk_gpu_sample_verify(
            d_logits_, B, V,
            sp0.temperature, sp0.top_k, sp0.top_p, sp0.min_p, sp0.rng_seed,
            /*d_draft_ids=*/nullptr, /*n_drafts=*/0,
            d_sample_out_, stream_, mask_reserved_992_995_,
            /*d_row_seeds=*/d_batch_pkt_->row_seeds);
    } else {
        for (int b = 0; b < B; ++b) {
            const auto& sp = row_sp[b];
            launch_nemochonk_gpu_sample_verify(
                d_logits_ + size_t(b) * size_t(V), 1, V,
                sp.temperature, sp.top_k, sp.top_p, sp.min_p, sp.rng_seed,
                /*d_draft_ids=*/nullptr, /*n_drafts=*/0,
                d_sample_out_ + b, stream_, mask_reserved_992_995_,
                /*d_row_seeds=*/d_batch_pkt_->row_seeds + b);
        }
    }
    if (h_sample_out_) {
        HF_CUDA_CHECK(cudaMemcpyAsync(
            h_sample_out_, d_sample_out_, size_t(B) * sizeof(GpuSampleRowOut),
            cudaMemcpyDeviceToHost, stream_));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        for (int b = 0; b < B; ++b) out_tokens[b] = h_sample_out_[b].token;
    } else {
        std::vector<GpuSampleRowOut> tmp_out(static_cast<size_t>(B));
        HF_CUDA_CHECK(cudaMemcpyAsync(
            tmp_out.data(), d_sample_out_, size_t(B) * sizeof(GpuSampleRowOut),
            cudaMemcpyDeviceToHost, stream_));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        for (int b = 0; b < B; ++b) out_tokens[b] = tmp_out[size_t(b)].token;
    }
}

int NemoChonkEngine::max_seq_len() const { return max_seq_len_; }
int NemoChonkEngine::current_seq_len() const { return cur_pos_atomic_.load(std::memory_order_relaxed); }
bool NemoChonkEngine::has_mtp() const { return cfg_.has_mtp && opt_.enable_mtp && mtp_.loaded; }
float NemoChonkEngine::last_logits_top1_prob() {
    if (!initialized_ || last_logits_rows_ <= 0 || !d_logits_ || !d_argmax_scratch_ || !d_draft_pair_) {
        return -1.0f;
    }
    const int row = std::clamp(last_logits_selected_row_, 0, last_logits_rows_ - 1);
    const float* d_row = d_logits_ + size_t(row) * size_t(cfg_.vocab_size);
    float* d_prob_out = reinterpret_cast<float*>(d_draft_pair_ + 1);
    launch_logits_row_top1_prob_f32(d_row, cfg_.vocab_size, d_argmax_scratch_, d_prob_out, stream_);
    float prob = -1.0f;
    if (h_draft_pair_) {
        HF_CUDA_CHECK(cudaMemcpyAsync(h_draft_pair_ + 1, d_prob_out, sizeof(float),
                                      cudaMemcpyDeviceToHost, stream_));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        std::memcpy(&prob, h_draft_pair_ + 1, sizeof(float));
    } else {
        HF_CUDA_CHECK(cudaMemcpyAsync(&prob, d_prob_out, sizeof(float),
                                      cudaMemcpyDeviceToHost, stream_));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    return prob;
}

const float* NemoChonkEngine::host_logits() const { return h_logits_.data(); }

NemoChonkPrefixCacheStats NemoChonkEngine::prefix_cache_stats() const {
    std::lock_guard<std::mutex> lk(prefix_mtx_);
    NemoChonkPrefixCacheStats s;
    s.enabled       = prefix_ring_enabled_;
    s.live_slots    = static_cast<int>(prefix_kv_ring_.size());
    s.max_slots     = (kv_block_payload_bytes_ > 0 && prefix_kv_bytes_budget_ > 0)
        ? static_cast<int>(prefix_kv_bytes_budget_ / kv_block_payload_bytes_)
        : 0;
    s.hits          = prefix_hits_;
    s.misses        = prefix_misses_;
    s.saves         = prefix_saves_;
    s.cached_tokens = prefix_kv_ring_.size() * size_t(PREFIX_BLOCK_TOKENS);
    s.saved_tokens  = prefix_saved_tokens_;
    s.evictions     = prefix_evictions_;
    s.disk_hits     = prefix_disk_hits_;
    s.ram_bytes     = prefix_kv_bytes_used_ + prefix_state_bytes_used_;
    return s;
}

NemoChonkMoeStats NemoChonkEngine::convert_moe_cache_stats(
    const MoeCacheStats& ms, uint64_t m1_graphs, uint64_t shortcut_overlaps) noexcept
{
    NemoChonkMoeStats s;
    s.hits_vram          = ms.hits_vram;
    s.hits_ram           = ms.hits_ram;
    s.hits_nvme          = ms.hits_nvme;
    s.m1_graphs          = m1_graphs;
    s.shortcut_overlaps  = shortcut_overlaps;
    s.s2_redirects       = ms.s2_redirects;
    s.tail_skips         = ms.tail_skips;
    s.total_routed_slots = ms.total_routed_slots;
    s.total_vram_hits    = ms.total_vram_hits;
    s.total_ram_misses   = ms.total_ram_misses;
    s.total_psr_reranks  = ms.total_psr_reranks;
    s.dma_bytes          = ms.dma_bytes;
    s.vram_bytes         = ms.vram_bytes;
    s.ram_bytes          = ms.ram_bytes;
    s.nvme_bytes         = ms.nvme_bytes;
    s.total_experts      = ms.total_experts;
    s.vram_slots         = ms.vram_slots;
    s.ram_experts        = ms.ram_experts;
    return s;
}

NemoChonkMoeStats NemoChonkEngine::moe_stats() const {
    return convert_moe_cache_stats(moe_pool_.stats(), m1_graph_launches_, shortcut_overlaps_);
}

void NemoChonkEngine::refresh_moe_stats_snapshot() noexcept {
    moe_pool_.refresh_cached_stats();
    cached_m1_graphs_.store(m1_graph_launches_, std::memory_order_relaxed);
    cached_shortcut_overlaps_.store(shortcut_overlaps_, std::memory_order_relaxed);
}

NemoChonkMoeStats NemoChonkEngine::cached_moe_stats() const noexcept {
    return convert_moe_cache_stats(
        moe_pool_.cached_stats(),
        cached_m1_graphs_.load(std::memory_order_relaxed),
        cached_shortcut_overlaps_.load(std::memory_order_relaxed));
}

void NemoChonkEngine::set_gdp_decay_shift(float shift) {
    if (shift == gdp_decay_shift_) return;
    if (initialized_) {
        if (stream_) (void)cudaStreamSynchronize(stream_);
        for (auto& g : m1_graph_b_) {
            if (g) { (void)cudaGraphExecDestroy(g); g = nullptr; }
        }
        m1_gdp_graph_cder_dynamic_ = false;
        destroy_prefill_chunk_graphs();
        for (int i = 0; i < 2; ++i) {
            for (int s = 0; s < M1_WHOLE_GRAPH_CACHE_SLOTS; ++s) {
                if (m1_whole_graph_cache_[i][s].exec) {
                    (void)cudaGraphExecDestroy(m1_whole_graph_cache_[i][s].exec);
                }
                m1_whole_graph_cache_[i][s] = {};
            }
        }
        m1_whole_graph_clock_ = 0;
        destroy_verify_graphs();
    }
    gdp_decay_shift_ = shift;
}

void NemoChonkEngine::check_cancelled(const std::function<bool()>& cancel_check) {
    if (cancel_check && cancel_check()) {
        wait_clear_kv_prefetch();
        if (stream_) (void)cudaStreamSynchronize(stream_);
        reset_sequence();
        throw NemoChonkCancelled{};
    }
}

void NemoChonkEngine::wait_clear_kv_prefetch() {
    if (kv_prefetch_active_) {
        if (stream_ && ev_kv_stage_done_) {
            (void)cudaStreamWaitEvent(stream_, ev_kv_stage_done_, 0);
        }
        clear_kv_prefetch_state();
    }
}

void NemoChonkEngine::clear_kv_prefetch_state() noexcept {
    kv_prefetch_active_ = false;
    kv_prefetch_qo_ = -1;
    kv_prefetch_past_len_ = -1;
    kv_prefetch_m_ = 0;
    kv_prefetch_ptr_ = nullptr;
    kv_prefetch_safe_bottom_ = 0;
    set_exl3_linear_scratch_limit(nullptr, nullptr);
}

size_t NemoChonkEngine::moe_prefill_scratch_high_water(const BlockWeights& bw, int M) const {
    constexpr size_t kUnbounded = std::numeric_limits<size_t>::max();
    // Mirrors the workspace sizing in nemochonk_moe_pool.cu (nc_exl3_wmma_prefill_body). Every other
    // MoE path uses the whole workspace or its tail.
    static const bool other_path =
        engine_exl3_cublas_mode() != 0 ||
        resolve_bool_env("NEFON_MOE_EXL3_ROCB_G8", false)
#if defined(NEFON_HAS_OPUS_K1_K2_K3) && NEFON_HAS_OPUS_K1_K2_K3
        || opus_k1::opus_k1_wmma_env_enabled()
#endif
        ;
    constexpr int kGroupedMinM = 18; // EXL3_GPU_BATCH_MAX_M + 1
    const int E = bw.num_experts;
    const int L = cfg_.moe_latent_dim;
    const int FF = cfg_.moe_expert_hidden_dim_for_layer(bw.spec.moe_ordinal);
    const int K = cfg_.moe_top_k;
    if (other_path || M < kGroupedMinM || E <= 0 || E > 1024 || L <= 0 || FF <= 0 || K <= 0 ||
        !moe_pool_.is_trunk_gpu_direct() || !moe_pool_.exl3_prefill_grouped() ||
        !moe_pool_.exl3_prefill_wmma() ||
        int64_t(M) * int64_t(K) * 2 < int64_t(E) * 5) {
        return kUnbounded;
    }

    const size_t sc_bytes = scratch_bf16_elems_ * sizeof(__nv_bfloat16);
    size_t prefix = 0; // part of the pool workspace that lies below d_scratch_bf16_
    if (d_shared_big_ != nullptr && d_scratch_bf16_ != nullptr) {
        const uintptr_t sb = reinterpret_cast<uintptr_t>(d_shared_big_);
        const uintptr_t sc = reinterpret_cast<uintptr_t>(d_scratch_bf16_);
        if (sc >= sb && sc <= sb + shared_big_elems_ * sizeof(float) + 4096ULL) {
            prefix = static_cast<size_t>(sc - sb);
        }
    }
    const size_t ws = prefix + sc_bytes;

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    constexpr bool kGfx11 = true;
#else
    constexpr bool kGfx11 = false;
#endif
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
    static const bool env_tm128 = resolve_bool_env("NEFON_EXL3_MOE_PF_TM128", kGfx11);
#else
    constexpr bool env_tm128 = false;
#endif
    static const bool env_pf16 = resolve_bool_env("NEFON_EXL3_MOE_PF_PARTIALS_F16", kGfx11);
    static const int env_kg2 = std::clamp(resolve_int_env("NEFON_EXL3_KG2_PREFILL", 0), 0, 8);
    static const int env_max_gp = std::clamp(resolve_int_env("NEFON_EXL3_PF_MAX_GRP_PAIRS", 8448), 1024, 16384);
    static const int env_tiled = []() {
        const char* v = hf::env::get("NEFON_MOE_PREFILL_TILED_GROUPS");
        return (!v || !v[0]) ? -1 : (resolve_bool_env("NEFON_MOE_PREFILL_TILED_GROUPS", false) ? 1 : 0);
    }();

    const bool fused = moe_pool_.exl3_prefill_fused_w1w2() && L == 768 && (FF & 127) == 0 && env_kg2 <= 1;
    const bool atomic_y = fused && moe_pool_.exl3_prefill_atomic_y();
    const bool tm128 = env_tm128 && !fused && (L & 127) == 0 && (FF & 127) == 0 && M >= 1024;
    const size_t tile_m = fused ? 32 : (tm128 ? 128 : 64);
    const int tile_shift = fused ? 5 : (tm128 ? 7 : 6);
    const size_t partial_b = (env_pf16 && tm128) ? sizeof(half) : sizeof(float);
    auto al = [](size_t n) noexcept -> size_t { return (n + 255ULL) & ~255ULL; };
    auto tiles = [&](size_t tp) noexcept { return std::min(tp, size_t(E) + (tp >> tile_shift)); };
    auto untiled_ws = [&](int mc, int kg2) noexcept -> size_t {
        const size_t tp = size_t(mc) * size_t(K);
        const size_t mt = tiles(tp);
        const size_t plan = al(4) + 3 * al(mt * 4) + al(mt * tile_m * 4);
        if (fused) {
            const size_t x_rot = al(tp * size_t(L) * sizeof(half));
            return plan + al(12) + 2 * al(mt * 4) +
                   (atomic_y ? x_rot : al(tp * 4) + al(tp * size_t(L) * sizeof(float)));
        }
        const size_t n_bkt = tm128 ? 4 : 3;
        return plan + al(n_bkt * 4) + n_bkt * al(mt * 4) + al(tp * size_t(FF) * sizeof(half)) +
               al(size_t(kg2) * tp * size_t(L) * sizeof(float));
    };
    auto tiled_ws = [&](int mc, int kg2, size_t gp_cap) noexcept -> size_t {
        const size_t tp = size_t(mc) * size_t(K);
        const size_t mt = tiles(tp);
        const size_t slack = tile_m - 1;
        const size_t full = std::max<size_t>(1, std::max(gp_cap, tile_m) - slack);
        const size_t n = 1 + (std::max<size_t>(tp, 1) - 1) / full;
        const size_t gp = std::min(tp, (tp + n - 1) / n + slack);
        return al(4) + 4 * al(mt * 4) + al(mt * tile_m * 4) + 2 * al(n * 4) +
               al(gp * size_t(L) * sizeof(half)) + al(gp * size_t(FF) * sizeof(half)) +
               al(size_t(kg2) * tp * size_t(L) * partial_b);
    };

    int kg2 = fused ? 1 : (env_kg2 > 0 ? env_kg2 : (M <= 128 ? 2 : 1));
    kg2 = std::min(kg2, std::max(1, FF >> 7));
    size_t need = untiled_ws(M, kg2);
    if (kg2 > 1 && need > ws) need = std::max(untiled_ws(M, 1), need);
    if (need > ws) {
        // Untiled does not fit in one pass. Only the single-pass tiled plan has a known size here;
        // multi-pass plans may fill the workspace.
        const bool allow_tiled = !fused && (env_tiled == 1 || (env_tiled < 0 && M >= 2048));
        need = kUnbounded;
        for (const int cap : {env_max_gp, std::min(env_max_gp, 4096), std::min(env_max_gp, 3072)}) {
            const size_t gp_cap = std::max<size_t>(size_t(cap), tile_m);
            if (!allow_tiled || size_t(M) * size_t(K) <= gp_cap) continue;
            const size_t t = std::min(tiled_ws(M, kg2, gp_cap), ws + 1);
            const size_t t1 = (t <= ws) ? t : tiled_ws(M, 1, gp_cap);
            if (t1 <= ws) need = t1;
            // The pool stops at the first cap that beats the untiled pass count, even if multi-pass.
            break;
        }
        if (need == kUnbounded) return kUnbounded;
    }
    need += 2ULL << 20;
    return (need > prefix) ? std::min(need - prefix, sc_bytes) : 0;
}

size_t NemoChonkEngine::kv_prefetch_scratch_floor(int first_block, int M_moe) const {
    const size_t S = size_t(std::max(1, max_chunk_));
    const size_t H = size_t(cfg_.dim);
    const size_t sh_ff = size_t(cfg_.moe_num_shared_experts) * size_t(cfg_.moe_expert_hidden_dim);
    // Largest rotated FP16 GEMM input at the scratch base: the 4-output QKV rotation (capped at 48 MiB
    // by the callee), any S-row input, and the M_wide shared-expert inputs.
    const size_t qkv4 = std::min<size_t>(48ULL << 20, 4 * S * H * sizeof(half));
    const size_t row = std::max({size_t(cfg_.hidden_dim), size_t(cfg_.q_dim()), 2 * H, sh_ff});
    const size_t wide = size_t(std::max(M_moe, 1)) * std::max(H, sh_ff) * sizeof(half);
    const size_t gemm = std::max({qkv4, S * row * sizeof(half), wide}) + (4ULL << 20);
    size_t floor_b = std::max<size_t>((max_chunk_ > 256) ? (48ULL << 20) : (32ULL << 20), gemm);
    for (size_t b = size_t(std::max(0, first_block)); b < blocks_.size(); ++b) {
        const auto& bw = blocks_[b];
        if (b > size_t(std::max(0, first_block)) && !bw.spec.is_gdp) break; // next DSA block consumes the copy
        if (bw.spec.ffn_type != FfnType::Moe) continue;
        const size_t hw = moe_prefill_scratch_high_water(bw, M_moe);
        if (hw == std::numeric_limits<size_t>::max()) return hw;
        floor_b = std::max(floor_b, hw);
    }
    return (floor_b + 255ULL) & ~255ULL;
}

bool NemoChonkEngine::try_lora_relu2_wht_w2(
    int slot_w1, int slot_w2, const MatrixWeight& w2,
    const float* x, float* inter, float* y, int M, int in_dim, int ff_dim,
    size_t scratch_avail_bytes, bool lora_tmp_in_scratch) const
{
    static const bool on = parse_lora_env_flag("NEFON_LORA_FUSED_RELU2_WHT", true);
    const bool s0 = slot0_slot_active(slot_w1);
    const bool s1 = slot1_slot_active(slot_w1);
    const bool s2 = slot2_slot_active(slot_w1);
    if (!on || (!s0 && !s1 && !s2) || (s2 && d_slot2_active_table_ptr_ == nullptr) ||
        !w2.is_exl3 || w2.exl3.suh == nullptr || w2.exl3.svh == nullptr ||
        w2.exl3.in_features != ff_dim || (ff_dim & 127) != 0 || (w2.exl3.out_features & 127) != 0 ||
        d_scratch_bf16_ == nullptr || runtime_lora_max_rank_ <= 0) {
        return false;
    }
    // Scratch: [a1_rot][LoRA stage-1 output, then w2 GEMM scratch].
    uint8_t* base = reinterpret_cast<uint8_t*>(d_scratch_bf16_);
    const size_t a1_bytes = ((size_t(M) * size_t(ff_dim) * sizeof(half)) + 255ULL) & ~255ULL;
    const size_t tmp_bytes = lora_tmp_in_scratch
        ? 3ULL * size_t(M) * size_t(runtime_lora_max_rank_) * sizeof(float) : 0ULL;
    if (a1_bytes + tmp_bytes > scratch_avail_bytes) return false;
    half* a1_rot = reinterpret_cast<half*>(base);
    float* tmp = lora_tmp_in_scratch ? reinterpret_cast<float*>(base + a1_bytes) : d_lora_tmp_;
    if (!launch_nemochonk_runtime_lora_3slot_clamped_relu2_wht128_f16(
            s0 ? d_slot0_slots_ : nullptr,
            s1 ? d_slot1_slots_ : nullptr,
            s2 ? d_slot2_active_table_ptr_ : nullptr,
            slot_w1, x, inter, w2.exl3.suh, a1_rot, M, in_dim, ff_dim,
            cfg_.squared_relu_tanh_clamp_scale, /*keep_act=*/runtime_lora_slot_active(slot_w2),
            tmp, runtime_lora_max_rank_, stream_, active_lora_row_think_flags_)) {
        return false;
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
    launch_exl3_from_prerotated_w(
        a1_rot, base + a1_bytes, scratch_avail_bytes - a1_bytes, w2.exl3, y, M, stream_);
    return true;
}

void NemoChonkEngine::stage_prefill_token_ids(const int64_t* tokens, int count) {
    const int slot = pf_tok_ids_slot_;
    pf_tok_ids_slot_ = (pf_tok_ids_slot_ + 1) % PF_TOK_RING_SLOTS;
    if (ev_pf_tok_ids_[slot] != nullptr) {
        HF_CUDA_CHECK(cudaEventSynchronize(ev_pf_tok_ids_[slot]));
    }
    int32_t* h_dst = h_pf_tok_ids_ring_[slot];
    const int V = cfg_.vocab_size;
    for (int i = 0; i < count; ++i) {
        int64_t tid = tokens[i];
        if (tid < 0 || tid >= V) tid = 0;
        h_dst[i] = static_cast<int32_t>(tid);
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(
        d_pf_tok_ids_, h_dst, size_t(count) * sizeof(int32_t),
        cudaMemcpyHostToDevice, stream_));
    if (ev_pf_tok_ids_[slot] != nullptr) {
        HF_CUDA_CHECK(cudaEventRecord(ev_pf_tok_ids_[slot], stream_));
    }
}

void NemoChonkEngine::invalidate_sid_block_summaries() noexcept {
    std::fill(cpu_idx_built_blocks_.begin(), cpu_idx_built_blocks_.end(), 0);
    std::fill(sid_gpu_built_blocks_.begin(), sid_gpu_built_blocks_.end(), 0);
    if (cpu_mqa_state_) {
        cpu_mqa_state_->reset_idx_bounce_valid();
    }
}

void NemoChonkEngine::reset_sequence() {
    wait_clear_kv_prefetch();
    invalidate_sid_block_summaries();
    set_cur_pos(0);
    mtp_kv_pos_ = 0;
    mtp_row0_valid_pos_ = -1;
    mtp_row0_valid_tok_ = -1;
    gdp_ring_slot_ = 0;
    vocab_ema_round_ = 0;
    last_verify_ingraph_mtp_kv_ = false;
    last_verify_ingraph_greedy_commit_ = false;
    last_verify_ingraph_sampled_commit_ = false;
    last_verify_valid_ = false;
    last_verify_old_hashed_blocks_ = 0;
    last_verify_old_rolling_hash_ = {};
    prefix_hashed_blocks_ = 0;
    prefix_rolling_hash_ = active_prefix_seed_hash();
    active_prefix_adapter_hash_ = active_adapter_state_hash();
    has_rolling_decode_ckpt_ = false;
    rolling_decode_hash_ = {};
    rolling_decode_pos_ = 0;
    set_current_leaf({});
    history_ids_.clear();
    last_draft_ids_.clear();
    last_draft_d0_tok_ = -1;
    last_draft_d0_prob_ = 0.0f;
    last_logits_rows_ = 0;
    last_logits_selected_row_ = 0;
    lora_phase_state_ = (inst_open_id_ >= 0 && inst_close_id_ >= 0) ? 0u : 2u;
    lora_batch_phase_mask_ = 0u;
    lora_batch_active_ = false;
    active_lora_row_phase_host_ = nullptr;
    verify_row_phases_count_ = 0;
    verify_row_decensor_count_ = 0;
    set_decensor_think_mode(false);
    sync_gdp_ring_slot_to_device();
    if (gdp_wy_shadow_active_) {
        if (d_gdp_wy_old_idx_) {
            HF_CUDA_CHECK(cudaMemsetAsync(d_gdp_wy_old_idx_, 0, sizeof(int32_t), stream_));
        }
        if (d_gdp_wy_accept_count_) {
            HF_CUDA_CHECK(cudaMemsetAsync(d_gdp_wy_accept_count_, 0, sizeof(int32_t), stream_));
        }
    }
    if (page_balsa64_active_) {
        if (d_pb64_active_count_) {
            HF_CUDA_CHECK(cudaMemsetAsync(d_pb64_active_count_, 0, sizeof(int32_t), stream_));
        }
        if (d_pb64_overflow_flag_) {
            HF_CUDA_CHECK(cudaMemsetAsync(d_pb64_overflow_flag_, 0, sizeof(int32_t), stream_));
        }
        if (d_pb64_tau_active_) {
            HF_CUDA_CHECK(cudaMemsetAsync(d_pb64_tau_active_, 0, size_t(verify_buf_rows_) * sizeof(int32_t), stream_));
        }
        if (d_pb64_prev_counts_) {
            HF_CUDA_CHECK(cudaMemsetAsync(d_pb64_prev_counts_, 0, size_t(verify_buf_rows_) * sizeof(int32_t), stream_));
        }
        pb64_last_active_count_ = 0;
        pb64_last_pruned_pages_ = 0;
        pb64_prune_calls_ = 0;
    }
    if (d_gdp_state_ && gdp_state_elems_ > 0) {
        HF_CUDA_CHECK(cudaMemsetAsync(d_gdp_state_, 0, gdp_state_elems_ * sizeof(float), stream_));
    }
    if (d_gdp_conv_state_ && gdp_conv_elems_ > 0) {
        HF_CUDA_CHECK(cudaMemsetAsync(d_gdp_conv_state_, 0, gdp_conv_elems_ * sizeof(float), stream_));
    }
    if (d_last_trunk_hidden_) {
        HF_CUDA_CHECK(cudaMemsetAsync(d_last_trunk_hidden_, 0, size_t(cfg_.dim) * sizeof(float), stream_));
    }
    if (d_mtp_hidden_) {
        HF_CUDA_CHECK(cudaMemsetAsync(d_mtp_hidden_, 0, size_t(cfg_.dim) * sizeof(float), stream_));
    }
    if (d_vocab_ema_) {
        HF_CUDA_CHECK(cudaMemsetAsync(d_vocab_ema_, 0, size_t(cfg_.vocab_size) * sizeof(float), stream_));
    }
    if (block3_state_.d_mtp_seed_cnt != nullptr) {
        HF_CUDA_CHECK(cudaMemsetAsync(block3_state_.d_mtp_seed_cnt, 0, sizeof(int32_t), stream_));
    }
    if (prefill_profile_enabled_) {
        prof_reset_totals();
    }
    draft_sl_ready_ = false;
    draft_sl_since_ = 0;
    draft_sl_refreshes_ = 0;
    if (!use_graph_cache_) {
        destroy_mtp_graphs();
    }
    if (stream_) HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

bool NemoChonkEngine::rollback_last_verify(int consumed) {
    if (!initialized_ || !last_verify_valid_) return false;
    if (consumed < 0 || consumed > last_verify_n_acc_) return false;
    const int target_pos = last_verify_base_pos_ + 1 + consumed;
    if (target_pos == cur_pos_) return true;
    if (target_pos > cur_pos_) return false;

    mtp_row0_valid_pos_ = -1;
    mtp_row0_valid_tok_ = -1;
    if (gdp_wy_shadow_active_) {
        commit_gdp_wy_shadow_verify(last_verify_old_ring_slot_, last_verify_m_, consumed + 1);
    } else {
        gdp_ring_slot_ = (last_verify_old_ring_slot_ + consumed) % gdp_ring_slots_;
        sync_gdp_ring_slot_to_device();
    }

    // P1-1: Rewind incremental prefix rolling hash if save_prefix_boundaries hashed past target_pos.
    if (prefix_hashed_blocks_ * PREFIX_BLOCK_TOKENS > target_pos) {
        prefix_hashed_blocks_ = last_verify_old_hashed_blocks_;
        prefix_rolling_hash_ = last_verify_old_rolling_hash_;
    }

    if (mtp_.loaded && d_last_trunk_hidden_ && d_verify_hiddens_) {
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_last_trunk_hidden_, d_verify_hiddens_ + size_t(consumed) * size_t(cfg_.dim),
            size_t(cfg_.dim) * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
    }

    if (has_mtp()) {
        const int added_first = (last_verify_base_pos_ > 0) ? 1 : 0;
        const int next_mtp = last_verify_old_mtp_kv_pos_ + added_first + consumed;
        mtp_kv_pos_ = std::max(0, std::min(next_mtp, std::min(max_seq_len_, std::max(0, target_pos - 1))));
    } else {
        mtp_kv_pos_ = 0;
    }

    set_cur_pos(target_pos);
    if (cpu_mqa_state_) {
        for (int& v : cpu_mqa_state_->pageable_idx_bounce_valid_rows_) {
            if (target_pos < v) v = 0;
        }
    }
    if (history_ids_.size() > size_t(cur_pos_)) {
        history_ids_.resize(size_t(cur_pos_));
    }
    if (has_decensor_loaded() || has_runtime_lora_) {
        std::memcpy(verify_row_phases_, last_verify_row_phases_, size_t(MAX_SPEC_K + 1));
        verify_row_phases_count_ = last_verify_row_phases_count_;
        std::memcpy(verify_row_decensor_think_, last_verify_row_decensor_, size_t(MAX_SPEC_K + 1) * sizeof(bool));
        verify_row_decensor_count_ = last_verify_row_decensor_count_;
        restore_committed_verify_phase(consumed, last_verify_toks_);
    }
    last_verify_n_acc_ = consumed;
    return true;
}

void NemoChonkEngine::truncate_to(int new_len) {
    if (!initialized_) return;
    const int target = std::max(0, std::min(new_len, cur_pos_));
    if (target == cur_pos_) return;
    if (target == 0) {
        reset_sequence();
        return;
    }
    // A1: Fast O(1) partial verify burst rollback when target falls inside the last verify burst.
    if (last_verify_valid_ && target >= last_verify_base_pos_ + 1) {
        const int keep_drafts = target - (last_verify_base_pos_ + 1);
        if (keep_drafts >= 0 && keep_drafts <= last_verify_n_acc_) {
            if (rollback_last_verify(keep_drafts)) return;
        }
    }
    std::vector<int64_t> keep(history_ids_.begin(), history_ids_.begin() + target);
    reset_sequence();
    const int restored = restore_longest_prefix(keep.data(), target);
    if (restored < target) {
        const int rem = target - restored;
        for (int off = 0; off < rem; off += max_chunk_) {
            const int m = std::min(max_chunk_, rem - off);
            forward_chunk(keep.data() + restored + off, m, false, false, false, false, nullptr, nullptr);
        }
    }
    mtp_kv_pos_ = std::min(mtp_kv_pos_, target);
    mtp_row0_valid_pos_ = -1;
    mtp_row0_valid_tok_ = -1;
    sync_decensor_think_mode_from_history();
}

void NemoChonkEngine::lookup_embeddings_to_device(const int64_t* tokens, int M, float* d_dst) {
    const int row_elems = tok_emb_wide_ ? cfg_.residual_dim() : cfg_.dim;
    const int V = cfg_.vocab_size;

    if (d_tok_emb_mapped_ != nullptr && !tok_emb_wide_ &&
        d_pf_tok_ids_ != nullptr && M <= pf_tok_ids_cap_) {
        stage_prefill_token_ids(tokens, M);
        launch_embed_lookup_rows(
            d_tok_emb_mapped_, d_pf_tok_ids_, d_dst, M, cfg_.dim, row_elems,
            V, tok_emb_dtype_code_, stream_);
        launch_wide_res_init(d_dst, d_streams_, M, cfg_.dim, cfg_.num_residuals, stream_);
        return;
    }

    parallel_rows(M, (M >= 16) ? 8 : 1, [&](int m) {
        int64_t tid = tokens[m];
        if (tid < 0 || tid >= V) tid = 0;
        float* dst = h_emb_buf_ + size_t(m) * size_t(row_elems);
        if (tok_emb_dtype_ == "BF16") {
            const uint16_t* src = static_cast<const uint16_t*>(tok_emb_ptr_) + size_t(tid) * size_t(row_elems);
            for (int d = 0; d < row_elems; ++d) dst[d] = nemochonk_bf16_bits_to_f32(src[d]);
        } else if (tok_emb_dtype_ == "F32") {
            const float* src = static_cast<const float*>(tok_emb_ptr_) + size_t(tid) * size_t(row_elems);
            std::memcpy(dst, src, size_t(row_elems) * sizeof(float));
        } else {
            const uint16_t* src = static_cast<const uint16_t*>(tok_emb_ptr_) + size_t(tid) * size_t(row_elems);
            for (int d = 0; d < row_elems; ++d) dst[d] = fp16_bits_to_f32(src[d]);
        }
    });

    if (tok_emb_wide_) {
        HF_CUDA_CHECK(cudaMemcpyAsync(d_streams_, h_emb_buf_,
                                      size_t(M) * size_t(row_elems) * sizeof(float),
                                      cudaMemcpyHostToDevice, stream_));
    } else {
        HF_CUDA_CHECK(cudaMemcpyAsync(d_dst, h_emb_buf_,
                                      size_t(M) * size_t(row_elems) * sizeof(float),
                                      cudaMemcpyHostToDevice, stream_));
        launch_wide_res_init(d_dst, d_streams_, M, cfg_.dim, cfg_.num_residuals, stream_);
    }
}

void NemoChonkEngine::run_mixer(
    const BlockWeights& bw, int M, int past_len, bool save_spec_hist,
    bool dsa_use_dpos, bool dsa_sparse_mode, bool dsa_use_hist11, int dsa_mqa_splits,
    int next_dsa_qo, bool sb_first_mb, bool sb_last_mb, int sb_total_m,
    const BatchDecodePacket* d_batch_pkt,
    int batch_prefix_k,
    int batch_max_suf_append,
    int batch_max_row_len)
{
    const auto& spec = bw.spec;
    const int H = cfg_.dim;

    if (spec.is_gdp) {
        const int QK_H = cfg_.gdp_n_qk_heads;
        const int V_H  = cfg_.gdp_n_v_heads;
        const int DK   = cfg_.gdp_qk_head_dim;
        const int DV   = cfg_.gdp_v_head_dim;
        const int R_HH = cfg_.gdp_num_householder;
        const int CK   = cfg_.gdp_conv_kernel_size;
        const int C    = QK_H * DK + QK_H * R_HH * DK + V_H * R_HH * DV;

        const size_t conv_off = size_t(spec.gdp_ordinal) * size_t(C) * size_t(cfg_.gdp_conv_state_len());
        const size_t ssm_off  = size_t(spec.gdp_ordinal) * size_t(V_H) * size_t(DV) * size_t(DK);
        float* conv_st = d_gdp_conv_state_ + conv_off;
        float* ssm_st  = d_gdp_state_ + ssm_off;
        float* conv_hist = (save_spec_hist && gdp_ring_slots_ > 1) ? conv_st : nullptr;
        float* ssm_hist  = (save_spec_hist && gdp_ring_slots_ > 1) ? ssm_st  : nullptr;

        const int q_dim = QK_H * DK;
        const int k_dim = QK_H * R_HH * DK;
        const int v_dim = V_H * R_HH * DV;
        bool gdp_zgate_done = false;
        if (bw.gdp_wq.ptr != nullptr) {
            const bool all_4_exl3 =
                bw.gdp_wq.is_exl3 && bw.gdp_wk.is_exl3 && bw.gdp_wv.is_exl3 && bw.gdp_wo_gate.is_exl3;
            const bool can_fuse_4 =
                all_4_exl3 &&
                ((M > 8) ||
                 ((bw.gdp_wq.exl3.bits == bw.gdp_wk.exl3.bits) &&
                  (bw.gdp_wq.exl3.bits == bw.gdp_wv.exl3.bits) &&
                  (bw.gdp_wq.exl3.bits == bw.gdp_wo_gate.exl3.bits)));
            if (can_fuse_4) {
                // Order largest-N first (wk=9216, wv=4608, wq=3072, wo_gate=1536).
                const hf::Exl3Linear* ws[4] = {
                    &bw.gdp_wk.exl3, &bw.gdp_wv.exl3, &bw.gdp_wq.exl3, &bw.gdp_wo_gate.exl3};
                float* ys[4] = {d_buf_qkv_ + q_dim, d_buf_qkv_ + q_dim + k_dim, d_buf_qkv_, d_buf_zgate_};
                if (M == 1) {
                    launch_exl3_matrix_linear_multi(ws, ys, 4, d_mixed_, 1, d_scratch_bf16_, stream_);
                } else {
                    // Direct strided write into packed d_buf_qkv_[M, C] for BOTH M=2..8 AND prefill M>8!
                    // Eliminates 186+70 chunk split (2x 832 MB weight reads!), 32x pack_qkv_rows_f32, and 3x d_mixed_ reads!
                    const int strides[4] = {C, C, C, 0};
                    launch_exl3_matrix_linear_multi(ws, ys, 4, d_mixed_, M, d_scratch_bf16_, stream_, -1, strides);
                }
                gdp_zgate_done = true;
            } else if (M == 1) {
                launch_linear(bw.gdp_wq, d_mixed_, d_buf_qkv_,                 1, false, d_scratch_bf16_, cublas_, stream_);
                launch_linear(bw.gdp_wk, d_mixed_, d_buf_qkv_ + q_dim,         1, false, d_scratch_bf16_, cublas_, stream_);
                launch_linear(bw.gdp_wv, d_mixed_, d_buf_qkv_ + q_dim + k_dim, 1, false, d_scratch_bf16_, cublas_, stream_);
            } else {
                const int chunk_m = std::max(1, gdp_qkv_tmp_chunk_);
                for (int off = 0; off < M; off += chunk_m) {
                    const int cm = std::min(chunk_m, M - off);
                    const float* x_sl = d_mixed_ + size_t(off) * size_t(H);
                    float* q_tmp = d_gdp_qkv_tmp_;
                    float* k_tmp = q_tmp + size_t(cm) * size_t(q_dim);
                    float* v_tmp = k_tmp + size_t(cm) * size_t(k_dim);
                    launch_linear(bw.gdp_wq, x_sl, q_tmp, cm, false, d_scratch_bf16_, cublas_, stream_);
                    launch_linear(bw.gdp_wk, x_sl, k_tmp, cm, false, d_scratch_bf16_, cublas_, stream_);
                    launch_linear(bw.gdp_wv, x_sl, v_tmp, cm, false, d_scratch_bf16_, cublas_, stream_);
                    launch_pack_qkv_rows_f32(
                        q_tmp, k_tmp, v_tmp, d_buf_qkv_ + size_t(off) * size_t(C),
                        cm, q_dim, k_dim, v_dim, stream_);
                }
            }
        } else {
            launch_linear(bw.gdp_wqkv, d_mixed_, d_buf_qkv_, M, false, d_scratch_bf16_, cublas_, stream_);
        }
        bool gdp_qkvz_lora_done = false;
        if (M >= 16 && runtime_lora_effective_active() && runtime_lora_max_rank_ > 0 && d_scratch_bf16_ != nullptr) {
            const int n_cand = gdp_zgate_done ? 4 : 3;
            const int cand_slots[4] = {
                bw.lora_slot_gdp_wq, bw.lora_slot_gdp_wk, bw.lora_slot_gdp_wv, bw.lora_slot_gdp_wo_gate};
            float* const cand_ys[4] = {
                d_buf_qkv_, d_buf_qkv_ + q_dim, d_buf_qkv_ + q_dim + k_dim, d_buf_zgate_};
            const int cand_outs[4] = {q_dim, k_dim, v_dim, V_H * DV};
            const int cand_strs[4] = {C, C, C, 0};
            bool any_s0 = false, any_s1 = false, any_s2 = false;
            int act_cnt = 0;
            for (int ti = 0; ti < n_cand; ++ti) {
                const bool s0 = slot0_slot_active(cand_slots[ti]);
                const bool s1 = slot1_slot_active(cand_slots[ti]);
                const bool s2 = slot2_slot_active(cand_slots[ti]);
                any_s0 = any_s0 || s0;
                any_s1 = any_s1 || s1;
                any_s2 = any_s2 || s2;
                if (s0 || s1 || s2) ++act_cnt;
            }
            if (act_cnt >= 2 && (!any_s2 || d_slot2_active_table_ptr_ != nullptr)) {
                const size_t avail_sc = kv_prefetch_active_
                    ? kv_prefetch_safe_bottom_
                    : (scratch_bf16_elems_ * sizeof(__nv_bfloat16));
                const size_t tmp_cap_f = avail_sc / sizeof(float);
                if (launch_nemochonk_runtime_lora_qkvz_wmma_3slot(
                        any_s0 ? d_slot0_slots_ : nullptr,
                        any_s1 ? d_slot1_slots_ : nullptr,
                        any_s2 ? d_slot2_active_table_ptr_ : nullptr,
                        cand_slots, cand_ys, cand_outs, cand_strs, n_cand,
                        d_mixed_, M, H,
                        reinterpret_cast<float*>(d_scratch_bf16_), runtime_lora_max_rank_,
                        tmp_cap_f, stream_, active_lora_row_think_flags_, nullptr)) {
                    gdp_qkvz_lora_done = true;
                }
            }
        }
        if (!gdp_qkvz_lora_done) {
            apply_runtime_lora_qkv_if_targeted(
                bw.lora_slot_gdp_wq, d_buf_qkv_,                 q_dim, C,
                bw.lora_slot_gdp_wk, d_buf_qkv_ + q_dim,         k_dim, C,
                bw.lora_slot_gdp_wv, d_buf_qkv_ + q_dim + k_dim, v_dim, C,
                d_mixed_, M, H);
        }
        if (!gdp_zgate_done) {
            launch_linear(bw.gdp_wo_gate, d_mixed_, d_buf_zgate_, M, false, d_scratch_bf16_, cublas_, stream_);
        }
        if (!gdp_qkvz_lora_done || !gdp_zgate_done) {
            apply_runtime_lora_if_targeted(bw.lora_slot_gdp_wo_gate, d_mixed_, d_buf_zgate_, M, H, V_H * DV);
        }
        if (!bw.gdp_w_decay.is_exl3 && !bw.gdp_w_decay.is_q4 && !bw.gdp_w_decay.is_fp8 &&
            !bw.gdp_w_beta.is_exl3 && !bw.gdp_w_beta.is_q4 && !bw.gdp_w_beta.is_fp8 &&
            bw.gdp_w_decay.cols == bw.gdp_w_beta.cols) {
            // Fused 96-CTA (24+72) BF16 GEMV pair sharing d_mixed_ (eliminates 32 launches/tok!)
            // Also handles prefill M>8 via launch_bf16_linear_pair_direct_small_n (Patch 0005).
            launch_bf16_linear_pair(
                static_cast<const uint16_t*>(bw.gdp_w_decay.ptr), bw.gdp_w_decay.rows, d_buf_decay_,
                static_cast<const uint16_t*>(bw.gdp_w_beta.ptr),  bw.gdp_w_beta.rows,  d_buf_beta_,
                d_mixed_, M, bw.gdp_w_decay.cols, d_scratch_bf16_, cublas_, stream_);
        } else {
            launch_linear(bw.gdp_w_decay, d_mixed_, d_buf_decay_, M, false, d_scratch_bf16_, cublas_, stream_);
            launch_linear(bw.gdp_w_beta,  d_mixed_, d_buf_beta_,  M, false, d_scratch_bf16_, cublas_, stream_);
        }

        const int total_pos_for_cder = (d_batch_pkt != nullptr) ? batch_max_row_len : (past_len + M);
        const float cder_ratio = (gdp_cder_mode_ == 1 && total_pos_for_cder > 262144)
            ? (262144.0f / static_cast<float>(total_pos_for_cder))
            : 1.0f;

        if (d_batch_pkt != nullptr) {
            launch_gdp_decode_fused_h3(
                d_buf_qkv_, bw.gdp_conv_w, conv_st,
                d_buf_decay_, d_buf_beta_, bw.gdp_a_log, bw.gdp_dt_bias,
                cfg_.gdp_has_decay_lower_bound, cfg_.gdp_decay_lower_bound,
                gdp_decay_shift_,
                ssm_st, d_buf_gdp_out_,
                M, QK_H, V_H, DK, DV, R_HH, CK, stream_,
                /*conv_state_hist=*/nullptr, gdp_conv_elems_,
                /*ssm_state_hist=*/nullptr, gdp_state_elems_,
                /*d_ring_slot=*/nullptr, gdp_ring_slots_,
                d_buf_zgate_, bw.gdp_o_norm, cfg_.norm_eps,
                d_buf_qkv_, d_buf_g_, d_buf_beta_sig_, cder_ratio,
                /*d_gdp_slot_ids=*/d_batch_pkt->gdp_slots);
            if (prof_chunk_active_) prof_mark(kProfGdp);
        } else if (gdp_wy_shadow_active_ && save_spec_hist && M >= 1 && M <= gdp_wy_max_m_ &&
            d_gdp_wy_layer_scratch_ != nullptr && d_gdp_wy_commit_cache_ != nullptr &&
            d_gdp_wy_qkv_raw_hist_ != nullptr) {
            const float* wy_decay_in = d_buf_decay_;
            const float* wy_beta_in  = d_buf_beta_;
            const float* wy_a_log    = bw.gdp_a_log;
            const float* wy_dt_bias  = bw.gdp_dt_bias;
            if (cder_ratio < 1.0f) {
                launch_gdp_compute_gates(
                    d_buf_decay_, d_buf_beta_, bw.gdp_a_log, bw.gdp_dt_bias,
                    cfg_.gdp_has_decay_lower_bound, cfg_.gdp_decay_lower_bound,
                    d_buf_g_, d_buf_beta_sig_, M, V_H, R_HH, stream_,
                    gdp_decay_shift_, cder_ratio);
                wy_decay_in = d_buf_g_;
                wy_beta_in  = d_buf_beta_sig_;
                wy_a_log    = nullptr;
                wy_dt_bias  = nullptr;
            }
            GdpWyShadowLayerArgs wy_args{};
            wy_args.ssm_slot0 = ssm_st;
            wy_args.ssm_slot1 = ssm_st + gdp_state_elems_;
            wy_args.conv_slot0 = conv_st;
            wy_args.conv_slot1 = conv_st + gdp_conv_elems_;
            wy_args.d_committed_idx = d_gdp_wy_committed_idx_;
            wy_args.qkv_in = d_buf_qkv_;
            wy_args.conv_w = bw.gdp_conv_w;
            wy_args.decay_in = wy_decay_in;
            wy_args.beta_in = wy_beta_in;
            wy_args.a_log = wy_a_log;
            wy_args.dt_bias = wy_dt_bias;
            wy_args.has_lower_bound = cfg_.gdp_has_decay_lower_bound;
            wy_args.lower_bound = cfg_.gdp_decay_lower_bound;
            wy_args.decay_shift = gdp_decay_shift_;
            wy_args.out_f32 = d_buf_gdp_out_;
            wy_args.d_layer_wy = d_gdp_wy_layer_scratch_;
            wy_args.layer_wy_bytes = gdp_wy_layer_scratch_bytes_;
            uint8_t* cc_base = d_gdp_wy_commit_cache_ +
                size_t(spec.gdp_ordinal) * gdp_wy_commit_layout_.per_layer_bytes;
            wy_args.d_cache_kn_f32 = reinterpret_cast<float*>(cc_base + gdp_wy_commit_layout_.off_kn_f32);
            wy_args.d_cache_dv_f32 = reinterpret_cast<float*>(cc_base + gdp_wy_commit_layout_.off_dv_f32);
            wy_args.d_cache_g_cum_f64 = reinterpret_cast<double*>(cc_base + gdp_wy_commit_layout_.off_g_cum_f64);
            wy_args.d_qkv_raw_hist = d_gdp_wy_qkv_raw_hist_ +
                size_t(spec.gdp_ordinal) * gdp_wy_qkv_raw_stride_elems_;
            wy_args.M = M;
            wy_args.max_m = gdp_wy_max_m_;
            wy_args.H_QK = QK_H;
            wy_args.H_V = V_H;
            wy_args.DK = DK;
            wy_args.DV = DV;
            wy_args.R = R_HH;
            wy_args.conv_k = CK;
            if (!launch_gdp_wy_shadow_verify_layer(wy_args, stream_)) {
                throw std::runtime_error("NemoChonkEngine: launch_gdp_wy_shadow_verify_layer failed");
            }
            launch_gdp_mamba2_gate_and_norm(d_buf_gdp_out_, d_buf_zgate_, bw.gdp_o_norm, M, V_H, DV, cfg_.norm_eps, stream_);
            if (prof_chunk_active_) prof_mark(kProfGdp);
        } else if (gdp_decode_fused_ && M <= 8 && CK == 4 && QK_H == V_H &&
                   DK == 128 && DV == 64 && R_HH <= 8 &&
                   bw.gdp_o_norm != nullptr && d_buf_zgate_ != nullptr) {
            launch_gdp_decode_fused_h3(
                d_buf_qkv_, bw.gdp_conv_w, conv_st,
                d_buf_decay_, d_buf_beta_, bw.gdp_a_log, bw.gdp_dt_bias,
                cfg_.gdp_has_decay_lower_bound, cfg_.gdp_decay_lower_bound,
                gdp_decay_shift_,
                ssm_st, d_buf_gdp_out_,
                M, QK_H, V_H, DK, DV, R_HH, CK, stream_,
                conv_hist, gdp_conv_elems_,
                ssm_hist, gdp_state_elems_,
                d_gdp_ring_slot_, gdp_ring_slots_,
                d_buf_zgate_, bw.gdp_o_norm, cfg_.norm_eps,
                d_buf_qkv_, d_buf_g_, d_buf_beta_sig_, cder_ratio);
            if (prof_chunk_active_) prof_mark(kProfGdp);
        } else {
            const size_t avail_sc_bytes = kv_prefetch_active_
                ? kv_prefetch_safe_bottom_
                : (scratch_bf16_elems_ * sizeof(__nv_bfloat16));
            float* conv_halo = (M > 8 && conv_hist == nullptr && d_scratch_bf16_ != nullptr)
                ? reinterpret_cast<float*>(d_scratch_bf16_)
                : nullptr;
            const size_t conv_halo_elems = (conv_halo != nullptr) ? (avail_sc_bytes / sizeof(float)) : 0ULL;
            if (prof_chunk_active_) prof_mark(kProfDense); // QKV/gate GEMMs end here
            launch_gdp_conv1d_silu_2d(
                d_buf_qkv_, bw.gdp_conv_w, conv_st, M, C, CK,
                conv_halo, conv_halo_elems, stream_,
                conv_hist, gdp_conv_elems_, d_gdp_ring_slot_, gdp_ring_slots_);
            launch_gdp_compute_gates(
                d_buf_decay_, d_buf_beta_, bw.gdp_a_log, bw.gdp_dt_bias,
                cfg_.gdp_has_decay_lower_bound, cfg_.gdp_decay_lower_bound,
                d_buf_g_, d_buf_beta_sig_, M, V_H, R_HH, stream_,
                gdp_decay_shift_, cder_ratio);
            if (prof_chunk_active_) prof_mark(kProfGdp);
            bool wy_wmma_dispatched = false;
#ifdef NEFON_HAS_GDP_WY_WMMA
            if (gdp_wy_wmma_c16_ && M >= 32 && (M % gdp_wy_wmma::kChunkC) == 0 &&
                QK_H == gdp_wy_wmma::kHeads && V_H == gdp_wy_wmma::kHeads &&
                DK == gdp_wy_wmma::kDk && DV == gdp_wy_wmma::kDv && R_HH == gdp_wy_wmma::kR &&
                ssm_hist == nullptr && d_scratch_bf16_ != nullptr) {
                const size_t wy_wmma_need = gdp_wy_wmma::gdp_wy_wmma_scratch_bytes(M, V_H);
                const uintptr_t sc_raw = reinterpret_cast<uintptr_t>(d_scratch_bf16_);
                const uintptr_t sc_aln = (sc_raw + 15ULL) & ~uintptr_t(15ULL);
                const size_t sc_pad = size_t(sc_aln - sc_raw);
                const size_t avail_after_pad = (avail_sc_bytes > sc_pad) ? (avail_sc_bytes - sc_pad) : 0ULL;
                const size_t bytes_per_c16 = size_t(V_H) * gdp_wy_wmma::kTSlotBytes;
                const size_t max_c16_slices = (bytes_per_c16 > 0) ? (avail_after_pad / bytes_per_c16) : 0ULL;
                // kScratchBytesPerLayer (6.75 MiB) is only the M=512 reference size; the kernel
                // supports any nc <= kGpuMaxChunks. Slice to multiples of kChunkC=16 only when
                // avail_sc_bytes cannot hold the full M (e.g. under active kv_prefetch or M > 4K).
                if (wy_wmma_need > 0 && max_c16_slices >= 2) {
                    const int slice_cap = (wy_wmma_need <= avail_after_pad)
                        ? M
                        : static_cast<int>(std::min<size_t>(
                              static_cast<size_t>(M),
                              max_c16_slices * static_cast<size_t>(gdp_wy_wmma::kChunkC)));
                    const int cur_slot = (d_gdp_ring_slot_ != nullptr)
                        ? (gdp_ring_slot_ % std::max(1, gdp_ring_slots_))
                        : 0;
                    float* st_ptr = ssm_st + size_t(cur_slot) * gdp_state_elems_;
                    for (int off = 0; off < M; off += slice_cap) {
                        const int sm = std::min(slice_cap, M - off);
                        gdp_wy_wmma::GdpWyWmmaArgs wa{};
                        wa.qkv_convolved = d_buf_qkv_ + size_t(off) * size_t(C);
                        wa.g_f32         = d_buf_g_ + size_t(off) * size_t(V_H);
                        wa.beta_f32      = d_buf_beta_sig_ + size_t(off) * size_t(V_H) * size_t(R_HH);
                        wa.T_scratch     = reinterpret_cast<float*>(sc_aln);
                        wa.scratch_bytes = avail_after_pad;
                        wa.state_f32     = st_ptr;
                        wa.out_f32       = d_buf_gdp_out_ + size_t(off) * size_t(V_H) * size_t(DV);
                        wa.M    = sm;
                        wa.H_QK = QK_H;
                        wa.H_V  = V_H;
                        wa.DK   = DK;
                        wa.DV   = DV;
                        if (!gdp_wy_wmma::launch_gdp_wy_stage1_T(wa, stream_) ||
                            !gdp_wy_wmma::launch_gdp_wy_stage23_fused_wmma(wa, stream_)) {
                            throw std::runtime_error("NemoChonkEngine: GDP-H3 WY WMMA C16 launch failed");
                        }
                    }
                    wy_wmma_dispatched = true;
                }
            }
#endif
            if (wy_wmma_dispatched) {
                // Handled by W8-10 Split-FP16-3 Block-WY C*=16 kernels above.
            } else if (gdp_wy_prefill_ && M >= 32 && ssm_hist == nullptr && d_scratch_bf16_ != nullptr) {
                launch_gdp_recurrence_h3_wy_fp32(
                    d_buf_qkv_, d_buf_g_, d_buf_beta_sig_, ssm_st, d_buf_gdp_out_,
                    d_scratch_bf16_, avail_sc_bytes,
                    M, QK_H, V_H, DK, DV, R_HH, stream_,
                    gdp_state_elems_, d_gdp_ring_slot_, gdp_ring_slots_);
            } else {
                launch_gdp_recurrence_h3(
                    d_buf_qkv_, d_buf_g_, d_buf_beta_sig_, ssm_st, d_buf_gdp_out_,
                    M, QK_H, V_H, DK, DV, R_HH, stream_,
                    ssm_hist, gdp_state_elems_, d_gdp_ring_slot_, gdp_ring_slots_);
            }
            launch_gdp_mamba2_gate_and_norm(d_buf_gdp_out_, d_buf_zgate_, bw.gdp_o_norm, M, V_H, DV, cfg_.norm_eps, stream_);
            if (prof_chunk_active_) prof_mark(kProfGdp);
        }
        launch_linear(bw.gdp_wo, d_buf_gdp_out_, d_sublayer_y_, M, false, d_scratch_bf16_, cublas_, stream_);
        apply_runtime_lora_if_targeted(bw.lora_slot_gdp_wo, d_buf_gdp_out_, d_sublayer_y_, M, V_H * DV, H);
        if (prof_chunk_active_) prof_mark(kProfDense);
        return;
    }

    // DSA Sparse MQA
    const int qo = spec.dsa_ordinal;
    const int D = cfg_.head_dim;
    const int n_heads = cfg_.n_heads;
    const float dsa_scale = 1.0f / std::sqrt(float(D));
    const bool kv_pageable = (h_dsa_kv_pageable_ != nullptr) && dsa_kv_is_host_;
    const bool idx_pageable = (h_dsa_idx_k_pageable_ != nullptr) && dsa_idx_is_host_;
    uint8_t* kv_cache = d_dsa_kv_cache_ ? (d_dsa_kv_cache_ + size_t(qo) * dsa_kv_layer_bytes_) : nullptr;
    const int total_pos = (d_batch_pkt != nullptr) ? batch_max_row_len : (past_len + M);
    const float* dsa_head_alpha =
        (has_per_head_alpha_ && total_pos > dsa_per_head_alpha_n0_)
            ? (d_dsa_per_head_alpha_ + size_t(qo) * size_t(n_heads))
            : nullptr;
    const float* cpu_head_alpha =
        (has_per_head_alpha_ && total_pos > dsa_per_head_alpha_n0_ &&
         h_dsa_per_head_alpha_.size() >= size_t(qo + 1) * size_t(n_heads))
            ? (h_dsa_per_head_alpha_.data() + size_t(qo) * size_t(n_heads))
            : nullptr;
    if (dsa_prefill_needs_flush(dsa_use_dpos, dsa_kv_is_host_, M, total_pos, cfg_.dsa_topk)) {
        launch_dsa_prefill_flush(stream_, M);
        ++dsa_prefill_flushes_;
    }
    const bool sparse_all_rows = spec.use_sparse && (past_len >= cfg_.dsa_topk);
    const bool allow_full_prefix_stage = (dsa_host_stage_opt_ == 0) || !sparse_all_rows;

    bool idx_wk_fused = false;
    if (bw.dsa_wq.is_exl3 && bw.dsa_wk.is_exl3 && bw.dsa_wv.is_exl3 &&
        ((M > 8) ||
         (bw.dsa_wq.exl3.bits == bw.dsa_wk.exl3.bits &&
          bw.dsa_wq.exl3.bits == bw.dsa_wv.exl3.bits))) {
        const bool fuse_idx_wk =
            spec.has_indexer && bw.idx_wk.is_exl3 &&
            ((M > 8) || (bw.idx_wk.exl3.bits == bw.dsa_wq.exl3.bits));
        const hf::Exl3Linear* ws[4] = {
            &bw.dsa_wq.exl3, &bw.dsa_wk.exl3, &bw.dsa_wv.exl3,
            fuse_idx_wk ? &bw.idx_wk.exl3 : nullptr};
        float* ys[4] = {d_dsa_q_, d_dsa_k_, d_dsa_v_, fuse_idx_wk ? d_idx_k_ : nullptr};
        launch_exl3_matrix_linear_multi(ws, ys, fuse_idx_wk ? 4 : 3, d_mixed_, M, d_scratch_bf16_, stream_);
        idx_wk_fused = fuse_idx_wk;
    } else {
        launch_linear(bw.dsa_wq, d_mixed_, d_dsa_q_, M, false, d_scratch_bf16_, cublas_, stream_);
        launch_linear(bw.dsa_wk, d_mixed_, d_dsa_k_, M, false, d_scratch_bf16_, cublas_, stream_);
        launch_linear(bw.dsa_wv, d_mixed_, d_dsa_v_, M, false, d_scratch_bf16_, cublas_, stream_);
    }
    bool dsa_qkvz_lora_done = false;
    if (M >= 16 && runtime_lora_effective_active() && runtime_lora_max_rank_ > 0 && d_scratch_bf16_ != nullptr) {
        const int n_cand = idx_wk_fused ? 4 : 3;
        const int cand_slots[4] = {
            bw.lora_slot_dsa_wq, bw.lora_slot_dsa_wk, bw.lora_slot_dsa_wv, bw.lora_slot_idx_wk};
        float* const cand_ys[4] = {d_dsa_q_, d_dsa_k_, d_dsa_v_, d_idx_k_};
        const int cand_outs[4] = {cfg_.q_dim(), cfg_.kv_dim(), cfg_.kv_dim(), cfg_.dsa_head_dim};
        const int cand_strs[4] = {0, 0, 0, 0};
        bool any_s0 = false, any_s1 = false, any_s2 = false;
        int act_cnt = 0;
        for (int ti = 0; ti < n_cand; ++ti) {
            const bool s0 = slot0_slot_active(cand_slots[ti]);
            const bool s1 = slot1_slot_active(cand_slots[ti]);
            const bool s2 = slot2_slot_active(cand_slots[ti]);
            any_s0 = any_s0 || s0;
            any_s1 = any_s1 || s1;
            any_s2 = any_s2 || s2;
            if (s0 || s1 || s2) ++act_cnt;
        }
        if (act_cnt >= 2 && (!any_s2 || d_slot2_active_table_ptr_ != nullptr)) {
            const size_t avail_sc = kv_prefetch_active_
                ? kv_prefetch_safe_bottom_
                : (scratch_bf16_elems_ * sizeof(__nv_bfloat16));
            const size_t tmp_cap_f = avail_sc / sizeof(float);
            if (launch_nemochonk_runtime_lora_qkvz_wmma_3slot(
                    any_s0 ? d_slot0_slots_ : nullptr,
                    any_s1 ? d_slot1_slots_ : nullptr,
                    any_s2 ? d_slot2_active_table_ptr_ : nullptr,
                    cand_slots, cand_ys, cand_outs, cand_strs, n_cand,
                    d_mixed_, M, H,
                    reinterpret_cast<float*>(d_scratch_bf16_), runtime_lora_max_rank_,
                    tmp_cap_f, stream_, active_lora_row_think_flags_, nullptr)) {
                dsa_qkvz_lora_done = true;
            }
        }
    }
    if (!dsa_qkvz_lora_done) {
        apply_runtime_lora_qkv_if_targeted(
            bw.lora_slot_dsa_wq, d_dsa_q_, cfg_.q_dim(),  0,
            bw.lora_slot_dsa_wk, d_dsa_k_, cfg_.kv_dim(), 0,
            bw.lora_slot_dsa_wv, d_dsa_v_, cfg_.kv_dim(), 0,
            d_mixed_, M, H);
    }
    if (idx_wk_fused && !dsa_qkvz_lora_done) {
        apply_runtime_lora_if_targeted(bw.lora_slot_idx_wk, d_mixed_, d_idx_k_, M, H, cfg_.dsa_head_dim);
    }
    if (prof_chunk_active_) prof_mark(kProfDense);
    if (!dsa_use_dpos) {
        dirty_kv_write(past_len, M);
    }

    // W14-4: Unpinned mmap+THP 4M/8M DDR5 path (0 B pinned cache; <= 32 MiB pinned bounce only).
    if (kv_pageable || idx_pageable) {
        const size_t q_row_elems = static_cast<size_t>(n_heads) * static_cast<size_t>(D);
        const size_t q_total_bytes = static_cast<size_t>(M) * q_row_elems * sizeof(float);
        uint8_t* const h_kv_layer = kv_pageable
            ? (h_dsa_kv_pageable_ + static_cast<size_t>(qo) * dsa_kv_layer_bytes_)
            : nullptr;

        // Helper: quant-store M KV rows via pinned bounce buffer into unpinned mmap DDR5.
        auto store_kv_pageable = [&]() {
            if (!kv_pageable) {
                if (kv_mode_ == NemoChonkKvMode::K4V2) {
                    launch_dsa_kv_quant_store_k4v2(
                        d_dsa_k_, d_dsa_v_, kv_cache, past_len, M, max_seq_len_, D, stream_,
                        kv_eden_unbiased_, static_cast<uint32_t>(qo));
                } else {
                    launch_dsa_kv_quant_store_fp8(
                        d_dsa_k_, d_dsa_v_, kv_cache, past_len, M, max_seq_len_, D, stream_);
                }
                return;
            }
            const int step = std::max(1, pageable_kv_bounce_rows_);
            for (int off = 0; off < M; off += step) {
                const int bm = std::min(step, M - off);
                if (kv_mode_ == NemoChonkKvMode::K4V2) {
                    launch_dsa_kv_quant_store_k4v2(
                        d_dsa_k_ + static_cast<size_t>(off) * static_cast<size_t>(D),
                        d_dsa_v_ + static_cast<size_t>(off) * static_cast<size_t>(D),
                        d_pageable_kv_bounce_, 0, bm, step, D, stream_,
                        kv_eden_unbiased_, static_cast<uint32_t>(qo));
                } else {
                    launch_dsa_kv_quant_store_fp8(
                        d_dsa_k_ + static_cast<size_t>(off) * static_cast<size_t>(D),
                        d_dsa_v_ + static_cast<size_t>(off) * static_cast<size_t>(D),
                        d_pageable_kv_bounce_, 0, bm, step, D, stream_);
                }
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
                std::memcpy(
                    h_kv_layer + static_cast<size_t>(past_len + off) * dsa_kv_row_bytes_,
                    h_pageable_kv_bounce_,
                    static_cast<size_t>(bm) * dsa_kv_row_bytes_);
            }
        };

        // Fast single-sync path when M fits completely in the KV bounce buffer (normal case: M <= 2048 << 69K).
        const bool kv_fits_one_shot = kv_pageable && (M <= pageable_kv_bounce_rows_);
        if (kv_fits_one_shot) {
            if (kv_mode_ == NemoChonkKvMode::K4V2) {
                launch_dsa_kv_quant_store_k4v2(
                    d_dsa_k_, d_dsa_v_, d_pageable_kv_bounce_, 0, M, pageable_kv_bounce_rows_, D, stream_,
                    kv_eden_unbiased_, static_cast<uint32_t>(qo));
            } else {
                launch_dsa_kv_quant_store_fp8(
                    d_dsa_k_, d_dsa_v_, d_pageable_kv_bounce_, 0, M, pageable_kv_bounce_rows_, D, stream_);
            }
        } else {
            store_kv_pageable();
        }

        static const bool env_cpu_mqa_prefill =
            resolve_bool_env("NEFON_DSA_MQA_CPU_PREFILL", false);
        const bool use_cpu_mqa_here =
            kv_pageable && dsa_mqa_cpu_avx512_ &&
            h_cpu_mqa_q_ != nullptr && h_cpu_mqa_out_ != nullptr &&
            cpu_mqa_state_ != nullptr &&
            cpu_mqa_state_->has_mqa_scratches() &&
            (env_cpu_mqa_prefill || (M <= 16) || (total_pos > pageable_kv_bounce_rows_));
        const bool need_q_d2h_now = use_cpu_mqa_here;
        float* q_d2h_dst = nullptr;
        if (need_q_d2h_now) {
            if (M == 1) {
                q_d2h_dst = h_cpu_mqa_q_;
            } else {
                if (h_cpu_mqa_prefill_q_.size() < static_cast<size_t>(M) * q_row_elems) {
                    h_cpu_mqa_prefill_q_.resize(static_cast<size_t>(M) * q_row_elems);
                }
                if (h_cpu_mqa_prefill_out_.size() < static_cast<size_t>(M) * q_row_elems) {
                    h_cpu_mqa_prefill_out_.resize(static_cast<size_t>(M) * q_row_elems);
                }
                q_d2h_dst = h_cpu_mqa_prefill_q_.data();
            }
            HF_CUDA_CHECK(cudaMemcpyAsync(q_d2h_dst, d_dsa_q_, q_total_bytes, cudaMemcpyDeviceToHost, stream_));
        }

        const int topk_cap = std::max(1, cfg_.dsa_topk);
        const int32_t* host_sel_matrix = nullptr;
        const int32_t* host_sel_counts = nullptr;
        bool need_sync = kv_fits_one_shot || need_q_d2h_now;

        if (spec.has_indexer) {
            const int idx_o = blk_indexer_ordinal_[spec.block_idx];
            const int idx_h = cfg_.dsa_n_heads;
            const int idx_d = cfg_.dsa_head_dim;
            uint8_t* idx_k_cache = d_dsa_idx_k_cache_
                ? (d_dsa_idx_k_cache_ + static_cast<size_t>(idx_o) * dsa_idx_k_layer_bytes_)
                : nullptr;
            uint8_t* const h_idx_layer = idx_pageable
                ? (h_dsa_idx_k_pageable_ + static_cast<size_t>(idx_o) * dsa_idx_k_layer_bytes_)
                : (h_dsa_idx_k_cache_ ? (h_dsa_idx_k_cache_ + static_cast<size_t>(idx_o) * dsa_idx_k_layer_bytes_) : nullptr);

            launch_layernorm_f32(d_mixed_, bw.idx_q_in_norm_w, bw.idx_q_in_norm_b, d_idx_q_in_, M, H, cfg_.dsa_norm_eps, stream_);
            launch_linear(bw.idx_wq_b, d_idx_q_in_, d_idx_q_, M, false, d_scratch_bf16_, cublas_, stream_);
            apply_runtime_lora_if_targeted(bw.lora_slot_idx_wq_b, d_idx_q_in_, d_idx_q_, M, H, idx_h * idx_d);
            if (!idx_wk_fused) {
                launch_linear(bw.idx_wk, d_mixed_, d_idx_k_, M, false, d_scratch_bf16_, cublas_, stream_);
                apply_runtime_lora_if_targeted(bw.lora_slot_idx_wk, d_mixed_, d_idx_k_, M, H, idx_d);
            }
            launch_linear(bw.idx_weights_proj, d_mixed_, d_idx_w_, M, false, d_scratch_bf16_, cublas_, stream_);

            if (audit_dumper_.enabled() && M > 0) {
                std::vector<float> h_idx_k(size_t(M) * size_t(idx_d));
                std::vector<float> h_k(size_t(M) * size_t(cfg_.kv_dim()));
                std::vector<float> h_v(size_t(M) * size_t(cfg_.kv_dim()));
                std::vector<float> h_k_norm_w;
                std::vector<float> h_k_norm_b;
                if (bw.idx_k_norm_w != nullptr) {
                    h_k_norm_w.resize(size_t(idx_d));
                    HF_CUDA_CHECK(cudaMemcpyAsync(h_k_norm_w.data(), bw.idx_k_norm_w, h_k_norm_w.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
                }
                if (bw.idx_k_norm_b != nullptr) {
                    h_k_norm_b.resize(size_t(idx_d));
                    HF_CUDA_CHECK(cudaMemcpyAsync(h_k_norm_b.data(), bw.idx_k_norm_b, h_k_norm_b.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
                }
                HF_CUDA_CHECK(cudaMemcpyAsync(h_idx_k.data(), d_idx_k_, h_idx_k.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
                HF_CUDA_CHECK(cudaMemcpyAsync(h_k.data(), d_dsa_k_, h_k.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
                HF_CUDA_CHECK(cudaMemcpyAsync(h_v.data(), d_dsa_v_, h_v.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
                apply_layernorm_f32_host(h_idx_k.data(), M, idx_d,
                                         h_k_norm_w.empty() ? nullptr : h_k_norm_w.data(),
                                         h_k_norm_b.empty() ? nullptr : h_k_norm_b.data(),
                                         cfg_.dsa_norm_eps);
                audit_dumper_.record_dsa_keys(qo, static_cast<int64_t>(past_len), M,
                                              h_idx_k.data(), h_k.data(), h_v.data());
                std::vector<float> h_idx_q(size_t(M) * size_t(idx_h) * size_t(idx_d));
                std::vector<float> h_idx_w(size_t(M) * size_t(idx_h));
                std::vector<float> h_attn_q(size_t(M) * size_t(cfg_.q_dim()));
                HF_CUDA_CHECK(cudaMemcpyAsync(h_idx_q.data(), d_idx_q_, h_idx_q.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
                HF_CUDA_CHECK(cudaMemcpyAsync(h_idx_w.data(), d_idx_w_, h_idx_w.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
                HF_CUDA_CHECK(cudaMemcpyAsync(h_attn_q.data(), d_dsa_q_, h_attn_q.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
                audit_dumper_.record_dsa_queries(qo, M, h_idx_q.data(), h_idx_w.data(), h_attn_q.data());
            }

            launch_dsa_idx_q_prepare(d_idx_q_, d_idx_w_, d_idx_q_, d_idx_w_scaled_, M, idx_h, idx_d, stream_, idx_int4_);

            uint8_t* const h_idx_layer_bounce =
                (idx_pageable && cpu_mqa_state_) ? cpu_mqa_state_->h_idx_layer_slice(idx_o) : nullptr;
            uint8_t* const d_idx_layer_bounce =
                (idx_pageable && cpu_mqa_state_) ? cpu_mqa_state_->d_idx_layer_slice(idx_o) : nullptr;
            const int idx_layer_bounce_rows =
                (h_idx_layer_bounce && d_idx_layer_bounce && cpu_mqa_state_)
                    ? cpu_mqa_state_->idx_bounce_per_layer_rows
                    : 0;
            int* const idx_layer_valid_ptr =
                (h_idx_layer_bounce && cpu_mqa_state_ &&
                 idx_o >= 0 && static_cast<size_t>(idx_o) < cpu_mqa_state_->pageable_idx_bounce_valid_rows_.size())
                    ? &cpu_mqa_state_->pageable_idx_bounce_valid_rows_[static_cast<size_t>(idx_o)]
                    : nullptr;
            bool idx_use_layer_bounce = false;
            if (idx_layer_valid_ptr != nullptr && idx_layer_bounce_rows > 0) {
                if (past_len == 0 || past_len < *idx_layer_valid_ptr || past_len != *idx_layer_valid_ptr) {
                    *idx_layer_valid_ptr = 0;
                }
                idx_use_layer_bounce =
                    (total_pos <= idx_layer_bounce_rows) && (past_len == *idx_layer_valid_ptr);
            }
            const bool idx_fits_one_shot = idx_pageable && (idx_use_layer_bounce || (M <= pageable_idx_bounce_rows_));
            if (idx_use_layer_bounce) {
                if (idx_int4_) {
                    launch_dsa_idx_k_quant_store_i4(
                        d_idx_k_, bw.idx_k_norm_w, bw.idx_k_norm_b, cfg_.dsa_norm_eps,
                        d_idx_layer_bounce, past_len, M, idx_layer_bounce_rows, idx_d, stream_);
                } else {
                    launch_dsa_idx_k_quant_store_fp8(
                        d_idx_k_, bw.idx_k_norm_w, bw.idx_k_norm_b, cfg_.dsa_norm_eps,
                        d_idx_layer_bounce, past_len, M, idx_layer_bounce_rows, idx_d, stream_);
                }
                need_sync = true;
            } else if (idx_fits_one_shot) {
                if (idx_layer_valid_ptr != nullptr) *idx_layer_valid_ptr = 0;
                if (idx_int4_) {
                    launch_dsa_idx_k_quant_store_i4(
                        d_idx_k_, bw.idx_k_norm_w, bw.idx_k_norm_b, cfg_.dsa_norm_eps,
                        d_pageable_idx_bounce_, 0, M, pageable_idx_bounce_rows_, idx_d, stream_);
                } else {
                    launch_dsa_idx_k_quant_store_fp8(
                        d_idx_k_, bw.idx_k_norm_w, bw.idx_k_norm_b, cfg_.dsa_norm_eps,
                        d_pageable_idx_bounce_, 0, M, pageable_idx_bounce_rows_, idx_d, stream_);
                }
                need_sync = true;
            } else if (idx_pageable) {
                if (idx_layer_valid_ptr != nullptr) *idx_layer_valid_ptr = 0;
                const int step = std::max(1, pageable_idx_bounce_rows_);
                for (int off = 0; off < M; off += step) {
                    const int bm = std::min(step, M - off);
                    if (idx_int4_) {
                        launch_dsa_idx_k_quant_store_i4(
                            d_idx_k_ + static_cast<size_t>(off) * static_cast<size_t>(idx_d),
                            bw.idx_k_norm_w, bw.idx_k_norm_b, cfg_.dsa_norm_eps,
                            d_pageable_idx_bounce_, 0, bm, step, idx_d, stream_);
                    } else {
                        launch_dsa_idx_k_quant_store_fp8(
                            d_idx_k_ + static_cast<size_t>(off) * static_cast<size_t>(idx_d),
                            bw.idx_k_norm_w, bw.idx_k_norm_b, cfg_.dsa_norm_eps,
                            d_pageable_idx_bounce_, 0, bm, step, idx_d, stream_);
                    }
                    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
                    std::memcpy(
                        h_idx_layer + static_cast<size_t>(past_len + off) * dsa_idx_k_row_bytes_,
                        h_pageable_idx_bounce_,
                        static_cast<size_t>(bm) * dsa_idx_k_row_bytes_);
                }
                if (kv_fits_one_shot) {
                    // Already drained stream_ above.
                    need_sync = false;
                }
            } else if (idx_k_cache != nullptr) {
                if (idx_int4_) {
                    launch_dsa_idx_k_quant_store_i4(
                        d_idx_k_, bw.idx_k_norm_w, bw.idx_k_norm_b, cfg_.dsa_norm_eps,
                        idx_k_cache, past_len, M, max_seq_len_, idx_d, stream_);
                } else {
                    launch_dsa_idx_k_quant_store_fp8(
                        d_idx_k_, bw.idx_k_norm_w, bw.idx_k_norm_b, cfg_.dsa_norm_eps,
                        idx_k_cache, past_len, M, max_seq_len_, idx_d, stream_);
                }
            }

            const bool cpu_idx_needed_for_pos =
                (idx_pageable && total_pos > pageable_idx_bounce_rows_) ||
                ((M <= 16) && (total_pos >= dsa_idx_cpu_min_pos_));
            const bool use_cpu_idx_here =
                spec.use_sparse &&
                (total_pos > cfg_.dsa_topk) &&
                dsa_idx_cpu_avx512_ &&
                cpu_idx_needed_for_pos &&
                avx512_indexer_ != nullptr &&
                idx_int4_ &&
                h_idx_layer != nullptr &&
                h_cpu_idx_q_ != nullptr && h_cpu_idx_w_ != nullptr &&
                h_cpu_idx_topk_ != nullptr && h_cpu_idx_count_ != nullptr &&
                idx_o >= 0 && static_cast<size_t>(idx_o) < cpu_idx_summaries_.size() &&
                idx_h == avx512_idx::kNumHeads && idx_d == avx512_idx::kHeadDim &&
                dsa_idx_k_row_bytes_ == static_cast<size_t>(avx512_idx::kRowBytesI4) &&
                cfg_.dsa_topk > 0 && cfg_.dsa_topk <= avx512_idx::kTopKDefault;

            float* iq_d2h_dst = nullptr;
            float* iw_d2h_dst = nullptr;
            if (use_cpu_idx_here) {
                if (M == 1) {
                    iq_d2h_dst = h_cpu_idx_q_;
                    iw_d2h_dst = h_cpu_idx_w_;
                } else {
                    const size_t iq_elems = static_cast<size_t>(M) * static_cast<size_t>(idx_h * idx_d);
                    const size_t iw_elems = static_cast<size_t>(M) * static_cast<size_t>(idx_h);
                    if (h_cpu_mqa_prefill_idx_q_.size() < iq_elems) h_cpu_mqa_prefill_idx_q_.resize(iq_elems);
                    if (h_cpu_mqa_prefill_idx_w_.size() < iw_elems) h_cpu_mqa_prefill_idx_w_.resize(iw_elems);
                    if (h_cpu_mqa_prefill_topk_.size() < static_cast<size_t>(M) * static_cast<size_t>(topk_cap)) {
                        h_cpu_mqa_prefill_topk_.resize(static_cast<size_t>(M) * static_cast<size_t>(topk_cap));
                    }
                    if (h_cpu_mqa_prefill_counts_.size() < static_cast<size_t>(M)) {
                        h_cpu_mqa_prefill_counts_.resize(static_cast<size_t>(M));
                    }
                    iq_d2h_dst = h_cpu_mqa_prefill_idx_q_.data();
                    iw_d2h_dst = h_cpu_mqa_prefill_idx_w_.data();
                }
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    iq_d2h_dst, d_idx_q_,
                    static_cast<size_t>(M) * static_cast<size_t>(idx_h * idx_d) * sizeof(float),
                    cudaMemcpyDeviceToHost, stream_));
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    iw_d2h_dst, d_idx_w_scaled_,
                    static_cast<size_t>(M) * static_cast<size_t>(idx_h) * sizeof(float),
                    cudaMemcpyDeviceToHost, stream_));
                need_sync = true;
            }

            if (need_sync) {
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
                need_sync = false;
            }
            if (kv_fits_one_shot) {
                std::memcpy(
                    h_kv_layer + static_cast<size_t>(past_len) * dsa_kv_row_bytes_,
                    h_pageable_kv_bounce_,
                    static_cast<size_t>(M) * dsa_kv_row_bytes_);
            }
            if (idx_fits_one_shot) {
                if (idx_use_layer_bounce) {
                    std::memcpy(
                        h_idx_layer + static_cast<size_t>(past_len) * dsa_idx_k_row_bytes_,
                        h_idx_layer_bounce + static_cast<size_t>(past_len) * dsa_idx_k_row_bytes_,
                        static_cast<size_t>(M) * dsa_idx_k_row_bytes_);
                    if (idx_layer_valid_ptr != nullptr) {
                        *idx_layer_valid_ptr = total_pos;
                    }
                } else {
                    std::memcpy(
                        h_idx_layer + static_cast<size_t>(past_len) * dsa_idx_k_row_bytes_,
                        h_pageable_idx_bounce_,
                        static_cast<size_t>(M) * dsa_idx_k_row_bytes_);
                }
            }

            if (use_cpu_idx_here) {
                auto& layer_sums = cpu_idx_summaries_[static_cast<size_t>(idx_o)];
                const int32_t blk_sz = avx512_idx::kBlockSize;
                int32_t& built = cpu_idx_built_blocks_[static_cast<size_t>(idx_o)];
                const int32_t n_full_final = std::min<int32_t>(
                    static_cast<int32_t>(layer_sums.size()), total_pos / blk_sz);
                if (built > n_full_final) built = 0;

                if (M == 1) {
                    for (int32_t blk = built; blk < n_full_final; ++blk) {
                        avx512_idx::build_block_summary_i4(
                            h_idx_layer, total_pos, blk, blk_sz,
                            layer_sums[static_cast<size_t>(blk)], /*is_vaulted=*/false);
                    }
                    built = n_full_final;
                    const int32_t expected_blks = std::min<int32_t>(
                        static_cast<int32_t>(layer_sums.size()), (total_pos + blk_sz - 1) / blk_sz);
                    if (expected_blks > n_full_final) {
                        auto& tail_sum = layer_sums[static_cast<size_t>(n_full_final)];
                        tail_sum.valid_count = static_cast<uint32_t>(total_pos - n_full_final * blk_sz);
                        tail_sum.flags = avx512_idx::kFlagMutableTail;
                    }
                    avx512_idx::QueryStats qstats;
                    const int32_t out_cnt = avx512_indexer_->query_topk_single_layer(
                        h_cpu_idx_q_, h_cpu_idx_w_, h_idx_layer, layer_sums.data(),
                        total_pos, expected_blks, cfg_.dsa_topk,
                        h_cpu_idx_topk_, nullptr, &qstats,
                        avx512_idx::ScoreMode::ExactF32,
                        /*enable_sid_skip=*/true,
                        /*include_eps_i4=*/false);
                    *h_cpu_idx_count_ = out_cnt;
                    host_sel_matrix = h_cpu_idx_topk_;
                    host_sel_counts = h_cpu_idx_count_;
                } else {
                    for (int m = 0; m < M; ++m) {
                        const int32_t row_pos = past_len + m + 1;
                        int32_t* dst_ids = h_cpu_mqa_prefill_topk_.data() + static_cast<size_t>(m) * static_cast<size_t>(topk_cap);
                        if (row_pos <= cfg_.dsa_topk) {
                            for (int32_t j = 0; j < row_pos; ++j) dst_ids[j] = j;
                            h_cpu_mqa_prefill_counts_[static_cast<size_t>(m)] = row_pos;
                            continue;
                        }
                        const int32_t row_full_blks = std::min<int32_t>(
                            static_cast<int32_t>(layer_sums.size()), row_pos / blk_sz);
                        for (int32_t blk = built; blk < row_full_blks; ++blk) {
                            avx512_idx::build_block_summary_i4(
                                h_idx_layer, row_pos, blk, blk_sz,
                                layer_sums[static_cast<size_t>(blk)], /*is_vaulted=*/false);
                        }
                        if (row_full_blks > built) built = row_full_blks;
                        const int32_t expected_blks = std::min<int32_t>(
                            static_cast<int32_t>(layer_sums.size()), (row_pos + blk_sz - 1) / blk_sz);
                        if (expected_blks > row_full_blks) {
                            auto& tail_sum = layer_sums[static_cast<size_t>(row_full_blks)];
                            tail_sum.valid_count = static_cast<uint32_t>(row_pos - row_full_blks * blk_sz);
                            tail_sum.flags = avx512_idx::kFlagMutableTail;
                        }
                        avx512_idx::QueryStats qstats;
                        const int32_t out_cnt = avx512_indexer_->query_topk_single_layer(
                            iq_d2h_dst + static_cast<size_t>(m) * static_cast<size_t>(idx_h * idx_d),
                            iw_d2h_dst + static_cast<size_t>(m) * static_cast<size_t>(idx_h),
                            h_idx_layer, layer_sums.data(),
                            row_pos, expected_blks, cfg_.dsa_topk,
                            dst_ids, nullptr, &qstats,
                            avx512_idx::ScoreMode::ExactF32,
                            /*enable_sid_skip=*/true,
                            /*include_eps_i4=*/false);
                        h_cpu_mqa_prefill_counts_[static_cast<size_t>(m)] = out_cnt;
                    }
                    host_sel_matrix = h_cpu_mqa_prefill_topk_.data();
                    host_sel_counts = h_cpu_mqa_prefill_counts_.data();
                }

                // If MQA will run on GPU (fallback), upload computed Top-K indices now.
                if (!use_cpu_mqa_here) {
                    if (M == 1) {
                        const int32_t cnt = *host_sel_counts;
                        if (cnt > 0) {
                            HF_CUDA_CHECK(cudaMemcpyAsync(
                                d_idx_topk_, host_sel_matrix,
                                static_cast<size_t>(cnt) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream_));
                        }
                        HF_CUDA_CHECK(cudaMemcpyAsync(
                            d_idx_counts_, h_cpu_idx_count_, sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream_));
                    } else {
                        HF_CUDA_CHECK(cudaMemcpyAsync(
                            d_idx_topk_, host_sel_matrix,
                            static_cast<size_t>(M) * static_cast<size_t>(topk_cap) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream_));
                        HF_CUDA_CHECK(cudaMemcpyAsync(
                            d_idx_counts_, host_sel_counts,
                            static_cast<size_t>(M) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream_));
                    }
                }
            } else if (spec.use_sparse && total_pos > cfg_.dsa_topk) {
                // Fallback when avx512_idx is disabled: stage through pinned bounce buffer if it fits.
                const uint8_t* scorer_idx_ptr = idx_k_cache;
                if (idx_pageable) {
                    if (idx_use_layer_bounce) {
                        // Fast path: rows [0..past_len) are already persistent in this layer's pinned slice,
                        // and rows [past_len..total_pos) were just quant-stored directly into it.
                        scorer_idx_ptr = d_idx_layer_bounce;
                    } else if (idx_layer_valid_ptr != nullptr && total_pos <= idx_layer_bounce_rows) {
                        // One-time seed after reset/restore/rollback; subsequent contiguous steps are zero-copy.
                        std::memcpy(
                            h_idx_layer_bounce, h_idx_layer,
                            static_cast<size_t>(total_pos) * dsa_idx_k_row_bytes_);
                        *idx_layer_valid_ptr = total_pos;
                        scorer_idx_ptr = d_idx_layer_bounce;
                    } else {
                        if (total_pos > pageable_idx_bounce_rows_) {
                            throw std::runtime_error(
                                "NemoChonkEngine: 4M/8M unpinned DDR5 indexer requires NEFON_DSA_IDX_CPU_AVX512=1 "
                                "and NEFON_NEMOCHONK_IDX_INT4=1 beyond pinned bounce capacity");
                        }
                        std::memcpy(
                            h_pageable_idx_bounce_, h_idx_layer,
                            static_cast<size_t>(total_pos) * dsa_idx_k_row_bytes_);
                        scorer_idx_ptr = d_pageable_idx_bounce_;
                    }
                }
                const EngineStreamIndexState si_state = stream_idx_state_;
                if (si_state.enabled && dsa_idx_bf16_fused_) {
                    launch_dsa_idx_score_topk_stream_bf16(
                        d_idx_q_, d_idx_w_scaled_, scorer_idx_ptr,
                        reinterpret_cast<uint16_t*>(d_idx_scores_), si_state.scores_buf_bytes,
                        d_idx_topk_, d_idx_counts_,
                        past_len, M, idx_h, idx_d, cfg_.dsa_topk, stream_, idx_int4_, /*already_flushed=*/false);
                } else if (si_state.enabled) {
                    launch_dsa_idx_score_topk_stream(
                        d_idx_q_, d_idx_w_scaled_, scorer_idx_ptr,
                        d_idx_scores_, si_state.scores_buf_bytes,
                        d_idx_topk_, d_idx_counts_,
                        past_len, M, idx_h, idx_d, cfg_.dsa_topk, stream_, idx_int4_, /*already_flushed=*/false);
                } else {
                    launch_dsa_idx_score_topk(
                        d_idx_q_, d_idx_w_scaled_, scorer_idx_ptr,
                        d_idx_scores_, d_idx_topk_, d_idx_counts_,
                        past_len, M, idx_h, idx_d, cfg_.dsa_topk, stream_, idx_int4_, /*already_flushed=*/false);
                }
                if (use_cpu_mqa_here) {
                    if (M == 1) {
                        HF_CUDA_CHECK(cudaMemcpyAsync(
                            h_cpu_mqa_topk_, d_idx_topk_,
                            static_cast<size_t>(topk_cap) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, stream_));
                        HF_CUDA_CHECK(cudaMemcpyAsync(
                            h_cpu_mqa_count_, d_idx_counts_, sizeof(int32_t),
                            cudaMemcpyDeviceToHost, stream_));
                        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
                        host_sel_matrix = h_cpu_mqa_topk_;
                        host_sel_counts = h_cpu_mqa_count_;
                    } else {
                        if (h_cpu_mqa_prefill_topk_.size() < static_cast<size_t>(M) * static_cast<size_t>(topk_cap)) {
                            h_cpu_mqa_prefill_topk_.resize(static_cast<size_t>(M) * static_cast<size_t>(topk_cap));
                        }
                        if (h_cpu_mqa_prefill_counts_.size() < static_cast<size_t>(M)) {
                            h_cpu_mqa_prefill_counts_.resize(static_cast<size_t>(M));
                        }
                        HF_CUDA_CHECK(cudaMemcpyAsync(
                            h_cpu_mqa_prefill_topk_.data(), d_idx_topk_,
                            static_cast<size_t>(M) * static_cast<size_t>(topk_cap) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, stream_));
                        HF_CUDA_CHECK(cudaMemcpyAsync(
                            h_cpu_mqa_prefill_counts_.data(), d_idx_counts_,
                            static_cast<size_t>(M) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, stream_));
                        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
                        host_sel_matrix = h_cpu_mqa_prefill_topk_.data();
                        host_sel_counts = h_cpu_mqa_prefill_counts_.data();
                    }
                }
            }
        }

        if (need_sync) {
            HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
            if (kv_fits_one_shot) {
                std::memcpy(
                    h_kv_layer + static_cast<size_t>(past_len) * dsa_kv_row_bytes_,
                    h_pageable_kv_bounce_,
                    static_cast<size_t>(M) * dsa_kv_row_bytes_);
            }
        }

        if (use_cpu_mqa_here) {
#if NEFON_ENGINE_HAS_AVX512_MQA_HDR
            const int dense_need = std::min(total_pos, cfg_.dsa_topk);
            if (static_cast<int>(h_cpu_mqa_dense_ids_.size()) < total_pos &&
                (!spec.use_sparse || total_pos <= cfg_.dsa_topk)) {
                const size_t old_sz = h_cpu_mqa_dense_ids_.size();
                h_cpu_mqa_dense_ids_.resize(static_cast<size_t>(total_pos));
                for (size_t i = old_sz; i < static_cast<size_t>(total_pos); ++i) {
                    h_cpu_mqa_dense_ids_[i] = static_cast<int32_t>(i);
                }
            }
            (void)dense_need;

            if (M == 1) {
                std::span<const int32_t> sel_span;
                if (spec.use_sparse && total_pos > cfg_.dsa_topk &&
                    host_sel_matrix != nullptr && host_sel_counts != nullptr) {
                    const int cnt = std::clamp(*host_sel_counts, 0, topk_cap);
                    sel_span = std::span<const int32_t>(host_sel_matrix, static_cast<size_t>(cnt));
                } else {
                    sel_span = std::span<const int32_t>(
                        h_cpu_mqa_dense_ids_.data(), static_cast<size_t>(total_pos));
                }
                const size_t s_idx = static_cast<size_t>(qo) % cpu_mqa_state_->scratches.size();
                avx512_mqa::compute_sparse_mqa_eden_avx512_2pass(
                    h_cpu_mqa_q_, static_cast<size_t>(n_heads),
                    h_kv_layer, sel_span, total_pos,
                    static_cast<uint32_t>(qo), dsa_scale, cpu_head_alpha,
                    h_cpu_mqa_out_, cpu_mqa_state_->scratches[s_idx]);
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_dsa_attn_out_, h_cpu_mqa_out_, q_total_bytes,
                    cudaMemcpyHostToDevice, stream_));
            } else {
                const int max_workers = std::max(1, std::min({
                    M, dsa_idx_cpu_threads_, static_cast<int>(cpu_mqa_state_->scratches.size())}));
                std::atomic<int> next_row{0};
                auto worker = [&](int wid) {
                    auto& scratch = cpu_mqa_state_->scratches[static_cast<size_t>(wid)];
                    for (;;) {
                        const int m = next_row.fetch_add(1, std::memory_order_relaxed);
                        if (m >= M) break;
                        const int row_pos = past_len + m + 1;
                        std::span<const int32_t> sel_span;
                        if (spec.use_sparse && row_pos > cfg_.dsa_topk &&
                            host_sel_matrix != nullptr && host_sel_counts != nullptr) {
                            const int cnt = std::clamp(host_sel_counts[m], 0, topk_cap);
                            sel_span = std::span<const int32_t>(
                                host_sel_matrix + static_cast<size_t>(m) * static_cast<size_t>(topk_cap),
                                static_cast<size_t>(cnt));
                        } else {
                            sel_span = std::span<const int32_t>(
                                h_cpu_mqa_dense_ids_.data(), static_cast<size_t>(row_pos));
                        }
                        avx512_mqa::compute_sparse_mqa_eden_avx512_2pass(
                            h_cpu_mqa_prefill_q_.data() + static_cast<size_t>(m) * q_row_elems,
                            static_cast<size_t>(n_heads),
                            h_kv_layer, sel_span, row_pos,
                            static_cast<uint32_t>(qo), dsa_scale, cpu_head_alpha,
                            h_cpu_mqa_prefill_out_.data() + static_cast<size_t>(m) * q_row_elems,
                            scratch);
                    }
                };
                if (max_workers > 1) {
                    std::vector<std::thread> threads;
                    threads.reserve(static_cast<size_t>(max_workers - 1));
                    for (int w = 1; w < max_workers; ++w) {
                        threads.emplace_back(worker, w);
                    }
                    worker(0);
                    for (auto& th : threads) th.join();
                } else {
                    worker(0);
                }
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_dsa_attn_out_, h_cpu_mqa_prefill_out_.data(), q_total_bytes,
                    cudaMemcpyHostToDevice, stream_));
            }
#endif
        } else if (kv_pageable) {
            // Non-EDEN / opt-out CPU MQA / prefill bounce path (<= 16 MiB).
            const size_t full_bytes = static_cast<size_t>(total_pos) * dsa_kv_row_bytes_;
            const bool pass_sparse_mqa = spec.use_sparse && (total_pos > cfg_.dsa_topk);
            if (full_bytes <= pageable_kv_bounce_bytes_) {
                if (!(kv_fits_one_shot && past_len == 0)) {
                    std::memcpy(h_pageable_kv_bounce_, h_kv_layer, full_bytes);
                }
                const uint8_t* mqa_kv_src = d_pageable_kv_bounce_;
                const size_t sc_bytes_avail = scratch_bf16_elems_ * sizeof(__nv_bfloat16);
                if (!kv_prefetch_active_ && d_scratch_bf16_ != nullptr && full_bytes <= sc_bytes_avail) {
                    uint8_t* d_kv_stage = reinterpret_cast<uint8_t*>(d_scratch_bf16_);
                    HF_CUDA_CHECK(cudaMemcpyAsync(
                        d_kv_stage, h_pageable_kv_bounce_, full_bytes,
                        cudaMemcpyHostToDevice, stream_));
                    mqa_kv_src = d_kv_stage;
                }
                if (kv_mode_ == NemoChonkKvMode::K4V2) {
                    launch_dsa_sparse_mqa_k4v2(
                        d_dsa_q_, mqa_kv_src,
                        pass_sparse_mqa ? d_idx_topk_ : nullptr,
                        pass_sparse_mqa ? d_idx_counts_ : nullptr,
                        d_dsa_attn_out_, past_len, M, n_heads, D, cfg_.dsa_topk,
                        dsa_scale, stream_, dsa_head_alpha,
                        kv_eden_unbiased_, static_cast<uint32_t>(qo));
                } else {
                    launch_dsa_sparse_mqa_fp8(
                        d_dsa_q_, mqa_kv_src,
                        pass_sparse_mqa ? d_idx_topk_ : nullptr,
                        pass_sparse_mqa ? d_idx_counts_ : nullptr,
                        d_dsa_attn_out_, past_len, M, n_heads, D, cfg_.dsa_topk,
                        dsa_scale, stream_, dsa_head_alpha);
                }
            } else if (M == 1 && spec.use_sparse && host_sel_matrix != nullptr && host_sel_counts != nullptr &&
                       h_cpu_mqa_topk_ != nullptr && h_cpu_mqa_count_ != nullptr) {
                const int cnt = std::clamp(*host_sel_counts, 0,
                    std::min(topk_cap, pageable_kv_bounce_rows_));
                for (int i = 0; i < cnt; ++i) {
                    const int32_t src_id = host_sel_matrix[i];
                    uint8_t* dst_row = h_pageable_kv_bounce_ + static_cast<size_t>(i) * dsa_kv_row_bytes_;
                    if (src_id >= 0 && src_id < total_pos) {
                        std::memcpy(dst_row,
                            h_kv_layer + static_cast<size_t>(src_id) * dsa_kv_row_bytes_,
                            dsa_kv_row_bytes_);
                    } else {
                        std::memset(dst_row, 0, dsa_kv_row_bytes_);
                    }
                    h_cpu_mqa_topk_[i] = i;
                }
                *h_cpu_mqa_count_ = cnt;
                if (cnt > 0) {
                    HF_CUDA_CHECK(cudaMemcpyAsync(
                        d_idx_topk_, h_cpu_mqa_topk_,
                        static_cast<size_t>(cnt) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream_));
                }
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_idx_counts_, h_cpu_mqa_count_, sizeof(int32_t),
                    cudaMemcpyHostToDevice, stream_));
                if (kv_mode_ == NemoChonkKvMode::K4V2) {
                    launch_dsa_sparse_mqa_k4v2(
                        d_dsa_q_, d_pageable_kv_bounce_, d_idx_topk_, d_idx_counts_,
                        d_dsa_attn_out_, cnt - 1, 1, n_heads, D, cfg_.dsa_topk,
                        dsa_scale, stream_, dsa_head_alpha,
                        kv_eden_unbiased_, static_cast<uint32_t>(qo));
                } else {
                    launch_dsa_sparse_mqa_fp8(
                        d_dsa_q_, d_pageable_kv_bounce_, d_idx_topk_, d_idx_counts_,
                        d_dsa_attn_out_, cnt - 1, 1, n_heads, D, cfg_.dsa_topk,
                        dsa_scale, stream_, dsa_head_alpha);
                }
            } else {
                throw std::runtime_error(
                    "NemoChonkEngine: 4M/8M unpinned DDR5 MQA beyond pinned bounce capacity requires "
                    "NEFON_DSA_MQA_CPU_AVX512=1 and NEFON_KV_EDEN_UNBIASED=1");
            }
        } else {
            if (kv_mode_ == NemoChonkKvMode::K4V2) {
                launch_dsa_sparse_mqa_k4v2(
                    d_dsa_q_, kv_cache,
                    spec.use_sparse ? d_idx_topk_ : nullptr,
                    spec.use_sparse ? d_idx_counts_ : nullptr,
                    d_dsa_attn_out_, past_len, M, n_heads, D, cfg_.dsa_topk,
                    dsa_scale, stream_, dsa_head_alpha,
                    kv_eden_unbiased_, static_cast<uint32_t>(qo));
            } else {
                launch_dsa_sparse_mqa_fp8(
                    d_dsa_q_, kv_cache,
                    spec.use_sparse ? d_idx_topk_ : nullptr,
                    spec.use_sparse ? d_idx_counts_ : nullptr,
                    d_dsa_attn_out_, past_len, M, n_heads, D, cfg_.dsa_topk,
                    dsa_scale, stream_, dsa_head_alpha);
            }
        }
        if (prof_chunk_active_) prof_mark(kProfDsa);
        launch_linear(bw.dsa_wo, d_dsa_attn_out_, d_sublayer_y_, M, false, d_scratch_bf16_, cublas_, stream_);
        apply_runtime_lora_if_targeted(bw.lora_slot_dsa_wo, d_dsa_attn_out_, d_sublayer_y_, M, cfg_.q_dim(), H);
        if (prof_chunk_active_) prof_mark(kProfDense);
        return;
    }
    if (d_batch_pkt != nullptr) {
        if (kv_mode_ == NemoChonkKvMode::K4V2) {
            launch_dsa_kv_quant_store_k4v2_dpos(
                d_dsa_k_, d_dsa_v_, kv_cache, &d_batch_pkt->shared_prefix_pos, kv_row_cap_, D, stream_, M,
                nullptr, kv_eden_unbiased_, static_cast<uint32_t>(qo), d_batch_pkt->write_pos);
        } else {
            launch_dsa_kv_quant_store_fp8_dpos(
                d_dsa_k_, d_dsa_v_, kv_cache, &d_batch_pkt->shared_prefix_pos, kv_row_cap_, D, stream_, M,
                nullptr, d_batch_pkt->write_pos);
        }
    } else if (dsa_use_dpos) {
        if (kv_mode_ == NemoChonkKvMode::K4V2) {
            launch_dsa_kv_quant_store_k4v2_dpos(
                d_dsa_k_, d_dsa_v_, kv_cache, d_dsa_pos_, max_seq_len_, D, stream_, M,
                nullptr, kv_eden_unbiased_, static_cast<uint32_t>(qo));
        } else {
            launch_dsa_kv_quant_store_fp8_dpos(d_dsa_k_, d_dsa_v_, kv_cache, d_dsa_pos_, max_seq_len_, D, stream_, M);
        }
    } else {
        if (kv_mode_ == NemoChonkKvMode::K4V2) {
            launch_dsa_kv_quant_store_k4v2(
                d_dsa_k_, d_dsa_v_, kv_cache, past_len, M, max_seq_len_, D, stream_,
                kv_eden_unbiased_, static_cast<uint32_t>(qo));
        } else {
            launch_dsa_kv_quant_store_fp8(d_dsa_k_, d_dsa_v_, kv_cache, past_len, M, max_seq_len_, D, stream_);
        }
    }

    const bool kv_cross_hit =
        kv_prefetch_active_ &&
        !dsa_use_dpos &&
        (qo == kv_prefetch_qo_) &&
        (kv_prefetch_ptr_ != nullptr) &&
        (past_len >= kv_prefetch_past_len_) &&
        (past_len + M <= kv_prefetch_past_len_ + kv_prefetch_m_);
    bool kv_stage_async_started = false;
    if (spec.has_indexer) {
        const int idx_o = blk_indexer_ordinal_[spec.block_idx];
        const int idx_h = cfg_.dsa_n_heads;
        const int idx_d = cfg_.dsa_head_dim;
        uint8_t* idx_k_cache = d_dsa_idx_k_cache_ + size_t(idx_o) * dsa_idx_k_layer_bytes_;

        launch_layernorm_f32(d_mixed_, bw.idx_q_in_norm_w, bw.idx_q_in_norm_b, d_idx_q_in_, M, H, cfg_.dsa_norm_eps, stream_);
        launch_linear(bw.idx_wq_b, d_idx_q_in_, d_idx_q_, M, false, d_scratch_bf16_, cublas_, stream_);
        apply_runtime_lora_if_targeted(bw.lora_slot_idx_wq_b, d_idx_q_in_, d_idx_q_, M, H, idx_h * idx_d);
        if (!idx_wk_fused) {
            launch_linear(bw.idx_wk, d_mixed_, d_idx_k_, M, false, d_scratch_bf16_, cublas_, stream_);
            apply_runtime_lora_if_targeted(bw.lora_slot_idx_wk, d_mixed_, d_idx_k_, M, H, idx_d);
        }
        launch_linear(bw.idx_weights_proj, d_mixed_, d_idx_w_, M, false, d_scratch_bf16_, cublas_, stream_);

        // Phase-4C 2-Stream Host-KV Staging Overlap (0 extra VRAM!):
        // Skip full-prefix copy if cross-layer prefetch already staged this layer at top of d_scratch_bf16_!
        if (!kv_cross_hit && !kv_prefetch_active_ &&
            allow_full_prefix_stage && !dsa_use_dpos && dsa_kv_is_host_ && M > 8 &&
            d_scratch_bf16_ != nullptr && h_dsa_kv_cache_ != nullptr &&
            kv_stage_stream_ != nullptr && ev_kv_stage_start_ != nullptr && ev_kv_stage_done_ != nullptr) {
            const size_t need_bytes = size_t(total_pos) * dsa_kv_row_bytes_;
            const size_t staging_bytes = scratch_bf16_elems_ * sizeof(__nv_bfloat16);
            if (need_bytes > 0 && need_bytes <= staging_bytes) {
                uint8_t* d_kv_stage = reinterpret_cast<uint8_t*>(d_scratch_bf16_);
                const uint8_t* h_kv_layer = h_dsa_kv_cache_ + size_t(qo) * dsa_kv_layer_bytes_;
                HF_CUDA_CHECK(cudaEventRecord(ev_kv_stage_start_, stream_));
                HF_CUDA_CHECK(cudaStreamWaitEvent(kv_stage_stream_, ev_kv_stage_start_, 0));
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_kv_stage, h_kv_layer, need_bytes, cudaMemcpyHostToDevice, kv_stage_stream_));
                HF_CUDA_CHECK(cudaEventRecord(ev_kv_stage_done_, kv_stage_stream_));
                kv_stage_async_started = true;
            }
        }

        if (audit_dumper_.enabled() && M > 0) {
            std::vector<float> h_idx_k(size_t(M) * size_t(idx_d));
            std::vector<float> h_k(size_t(M) * size_t(cfg_.kv_dim()));
            std::vector<float> h_v(size_t(M) * size_t(cfg_.kv_dim()));
            // Audit A4: the live indexer-K cache applies LayerNorm (bw.idx_k_norm_w/b,
            // cfg_.dsa_norm_eps) inside the quant-store kernel before scoring, so the
            // dump must contain the SAME normalized keys (otherwise Gate 1/3 evaluate a
            // different score function). Copy the norm params to host and apply the
            // identical device FP32 formula host-side (apply_layernorm_f32_host).
            std::vector<float> h_k_norm_w;
            std::vector<float> h_k_norm_b;
            if (bw.idx_k_norm_w != nullptr) {
                h_k_norm_w.resize(size_t(idx_d));
                HF_CUDA_CHECK(cudaMemcpyAsync(h_k_norm_w.data(), bw.idx_k_norm_w, h_k_norm_w.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            }
            if (bw.idx_k_norm_b != nullptr) {
                h_k_norm_b.resize(size_t(idx_d));
                HF_CUDA_CHECK(cudaMemcpyAsync(h_k_norm_b.data(), bw.idx_k_norm_b, h_k_norm_b.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            }
            HF_CUDA_CHECK(cudaMemcpyAsync(h_idx_k.data(), d_idx_k_, h_idx_k.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            HF_CUDA_CHECK(cudaMemcpyAsync(h_k.data(), d_dsa_k_, h_k.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            HF_CUDA_CHECK(cudaMemcpyAsync(h_v.data(), d_dsa_v_, h_v.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
            apply_layernorm_f32_host(h_idx_k.data(), M, idx_d,
                                     h_k_norm_w.empty() ? nullptr : h_k_norm_w.data(),
                                     h_k_norm_b.empty() ? nullptr : h_k_norm_b.data(),
                                     cfg_.dsa_norm_eps);
            audit_dumper_.record_dsa_keys(qo, static_cast<int64_t>(past_len), M,
                                          h_idx_k.data(), h_k.data(), h_v.data());
            std::vector<float> h_idx_q(size_t(M) * size_t(idx_h) * size_t(idx_d));
            std::vector<float> h_idx_w(size_t(M) * size_t(idx_h));
            std::vector<float> h_attn_q(size_t(M) * size_t(cfg_.q_dim()));
            HF_CUDA_CHECK(cudaMemcpyAsync(h_idx_q.data(), d_idx_q_, h_idx_q.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            HF_CUDA_CHECK(cudaMemcpyAsync(h_idx_w.data(), d_idx_w_, h_idx_w.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            HF_CUDA_CHECK(cudaMemcpyAsync(h_attn_q.data(), d_dsa_q_, h_attn_q.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
            audit_dumper_.record_dsa_queries(qo, M, h_idx_q.data(), h_idx_w.data(), h_attn_q.data());
        }

        launch_dsa_idx_q_prepare(d_idx_q_, d_idx_w_, d_idx_q_, d_idx_w_scaled_, M, idx_h, idx_d, stream_, idx_int4_);
        const EngineStreamIndexState si_state = stream_idx_state_;
        if (d_batch_pkt != nullptr) {
            if (idx_int4_) {
                launch_dsa_idx_k_quant_store_i4_dpos(
                    d_idx_k_, bw.idx_k_norm_w, bw.idx_k_norm_b, cfg_.dsa_norm_eps,
                    idx_k_cache, &d_batch_pkt->shared_prefix_pos, kv_row_cap_, idx_d, stream_, M,
                    nullptr, d_batch_pkt->write_pos);
            } else {
                launch_dsa_idx_k_quant_store_fp8_dpos(
                    d_idx_k_, bw.idx_k_norm_w, bw.idx_k_norm_b, cfg_.dsa_norm_eps,
                    idx_k_cache, &d_batch_pkt->shared_prefix_pos, kv_row_cap_, idx_d, stream_, M,
                    nullptr, d_batch_pkt->write_pos);
            }
            if (dsa_sparse_mode) {
                const int topk_cap = std::max(1, cfg_.dsa_topk);
                // All rows share one prefix, so one M-row scan replaces M single-row scans. It packs rows at
                // stride batch_prefix_k, so scan into the unused tail of d_idx_topk_ and spread to topk_cap.
                bool prefix_scanned = false;
                if (batch_prefix_k > 0 && M > 1 &&
                    size_t(M) * size_t(topk_cap + batch_prefix_k) <= size_t(max_chunk_) * size_t(topk_cap)) {
                    int32_t* d_packed = d_idx_topk_ + size_t(M) * size_t(topk_cap);
                    prefix_scanned = try_launch_uniform_prefix_idx_topk(
                        d_idx_q_, d_idx_w_scaled_, idx_k_cache, d_idx_scores_, si_state.scores_buf_bytes,
                        si_state.enabled, d_packed, d_idx_counts_, &d_batch_pkt->shared_prefix_pos,
                        dsa_use_hist11, kv_row_cap_, idx_h, idx_d, batch_prefix_k, stream_, M, idx_int4_);
                    if (prefix_scanned) {
                        const dim3 grid(static_cast<unsigned int>((batch_prefix_k + 255) / 256),
                                        static_cast<unsigned int>(M));
                        nemochonk_restride_topk_kernel<<<grid, 256, 0, stream_>>>(
                            d_packed, d_idx_topk_, batch_prefix_k, topk_cap);
                        HF_CUDA_CHECK(cudaPeekAtLastError());
                    }
                }
                if (prefix_scanned) {
                    // done above
                } else if (batch_prefix_k > 0) {
                    for (int sb = 0; sb < M; ++sb) {
                        const float* iq_sb = d_idx_q_ + size_t(sb) * size_t(idx_h * idx_d);
                        const float* iw_sb = d_idx_w_scaled_ + size_t(sb) * size_t(idx_h);
                        int32_t* topk_sb = d_idx_topk_ + size_t(sb) * size_t(topk_cap);
                        int32_t* cnt_sb = d_idx_counts_ + sb;
                        if (si_state.enabled) {
                            launch_dsa_idx_score_topk_stream_dpos(
                                iq_sb, iw_sb, idx_k_cache, d_idx_scores_, si_state.scores_buf_bytes,
                                topk_sb, cnt_sb, &d_batch_pkt->shared_prefix_pos,
                                /*sparse_mode=*/true, dsa_use_hist11, kv_row_cap_,
                                idx_h, idx_d, batch_prefix_k, stream_, /*M=*/1, idx_int4_);
                        } else {
                            launch_dsa_idx_score_topk_dpos(
                                iq_sb, iw_sb, idx_k_cache, d_idx_scores_,
                                topk_sb, cnt_sb, &d_batch_pkt->shared_prefix_pos,
                                /*sparse_mode=*/true, dsa_use_hist11, kv_row_cap_,
                                idx_h, idx_d, batch_prefix_k, stream_, /*M=*/1, idx_int4_);
                        }
                    }
                } else {
                    HF_CUDA_CHECK(cudaMemsetAsync(d_idx_counts_, 0, size_t(M) * sizeof(int32_t), stream_));
                }
                launch_dsa_append_batch_suffix_topk(
                    d_idx_topk_, d_idx_counts_, d_batch_pkt->prefix_lens, d_batch_pkt->suffix_lens,
                    M, topk_cap, batch_max_suf_append, stream_);
            }
        } else if (dsa_use_dpos) {
            if (idx_int4_) {
                launch_dsa_idx_k_quant_store_i4_dpos(
                    d_idx_k_, bw.idx_k_norm_w, bw.idx_k_norm_b, cfg_.dsa_norm_eps,
                    idx_k_cache, d_dsa_pos_, max_seq_len_, idx_d, stream_, M);
            } else {
                launch_dsa_idx_k_quant_store_fp8_dpos(
                    d_idx_k_, bw.idx_k_norm_w, bw.idx_k_norm_b, cfg_.dsa_norm_eps,
                    idx_k_cache, d_dsa_pos_, max_seq_len_, idx_d, stream_, M);
            }
            // Stage-2 Page-BALSA-64 consumer (opt-in NEFON_DSA_PAGE_BALSA64=1; zero change when =0).
            // Guarded by scores_buf_bytes capacity check so StreamIndex-sized buffers never overflow.
            const size_t pb64_score_stride = static_cast<size_t>(std::max(1, max_seq_len_));
            const bool pb64_scores_fit =
                (d_idx_scores_ != nullptr) && (M > 0) &&
                (pb64_score_stride <= (si_state.scores_buf_bytes / sizeof(float)) / static_cast<size_t>(M));
            if (page_balsa64_active_ && dsa_sparse_mode && past_len >= 65536 && !pb64_scores_fit) {
                if (pb64_mark_inactive_logged(this)) {
                    std::fprintf(stderr,
                        "[nemochonk] Page-BALSA-64 Stage-2 inactive: %s=%zu < need=%zu (M=%d * max_seq_len=%d * 4 B); falling back to %s\n",
                        (d_idx_scores_ == nullptr) ? "d_idx_scores(null)"
                            : (si_state.enabled ? "NEFON_DSA_STREAM_INDEX=1 scores_buf_bytes" : "scores_buf_bytes"),
                        si_state.scores_buf_bytes,
                        static_cast<size_t>(std::max(0, M)) * pb64_score_stride * sizeof(float),
                        M, max_seq_len_,
                        si_state.enabled ? "StreamIndex" : "full_dpos");
                    std::fflush(stderr);
                }
            }
            const bool use_pb64_stage2 =
                page_balsa64_active_ && pb64_prune_consumer_ready_ &&
                dsa_sparse_mode && pb64_scores_fit &&
                past_len >= 65536 && M <= page_balsa64::kMaxVerifyM &&
                M <= (MAX_SPEC_K + 1) && idx_h == page_balsa64::kHeads &&
                cfg_.dsa_topk > 0 &&
                idx_o >= 0 && idx_o < pb64_num_layers_ && d_pb64_pages_ != nullptr &&
                d_pb64_active_pages_ != nullptr && d_pb64_active_count_ != nullptr &&
                d_pb64_overflow_flag_ != nullptr && d_pb64_warm_tau_ != nullptr &&
                d_pb64_tau_active_ != nullptr &&
                d_pb64_prev_topk_ != nullptr && d_pb64_prev_counts_ != nullptr &&
                d_idx_topk_ != nullptr && d_idx_counts_ != nullptr;
            if (use_pb64_stage2) {
                if (pb64_mark_active_logged(this)) {
                    std::fprintf(stderr,
                        "[nemochonk] Page-BALSA-64 Stage-2 ACTIVE: past_len=%d M=%d stride=%zu topk=%d max_pages=%d\n",
                        past_len, M, pb64_score_stride, cfg_.dsa_topk, pb64_max_pages_);
                    std::fflush(stderr);
                }
                const page_balsa64::KeyFormat pb_fmt = idx_int4_
                    ? page_balsa64::KeyFormat::kInt4Wht128
                    : page_balsa64::KeyFormat::kFp8E4M3Fn;
                if (spec.dsa_ordinal == 0 || idx_o == 0) {
                    // Layer 0 keeps all causally visible pages (seeds dedicated d_pb64_prev_topk_ for layer 1+).
                    HF_CUDA_CHECK(cudaMemsetAsync(d_pb64_tau_active_, 0, size_t(M) * sizeof(int32_t), stream_));
                } else {
                    // Graph-safe cross-layer warm-start tau_k from previous DSA layer's non-aliased snapshot.
                    HF_CUDA_CHECK(page_balsa64::launch_page_balsa64_seed_warm_tau_from_prev_topk(
                        d_idx_q_, d_idx_w_scaled_, idx_k_cache, pb_fmt,
                        d_pb64_prev_topk_, d_pb64_prev_counts_, past_len, d_dsa_pos_,
                        M, cfg_.dsa_topk, idx_h,
                        d_pb64_warm_tau_, d_pb64_tau_active_, nullptr, stream_));
                }
                page_balsa64::PageBalsa64Entry* layer_pages =
                    d_pb64_pages_ + size_t(idx_o) * size_t(pb64_max_pages_);
                HF_CUDA_CHECK(cudaMemsetAsync(d_pb64_active_count_, 0, sizeof(int32_t), stream_));
                HF_CUDA_CHECK(cudaMemsetAsync(d_pb64_overflow_flag_, 0, sizeof(int32_t), stream_));
                HF_CUDA_CHECK(page_balsa64::launch_page_balsa64_prune_decode(
                    layer_pages, d_idx_q_, d_idx_w_scaled_,
                    d_pb64_warm_tau_, d_pb64_tau_active_,
                    d_pb64_active_pages_, d_pb64_active_count_, d_pb64_overflow_flag_,
                    M, pb64_max_pages_, past_len, cfg_.dsa_topk, pb64_max_pages_,
                    d_dsa_pos_, nullptr, stream_));
                ++pb64_prune_calls_;
                HF_CUDA_CHECK(page_balsa64::launch_dsa_idx_score_active_pages_pb64(
                    d_idx_q_, d_idx_w_scaled_, idx_k_cache, pb_fmt,
                    d_pb64_active_pages_, d_pb64_active_count_, d_pb64_overflow_flag_,
                    pb64_max_pages_, pb64_max_pages_,
                    d_idx_scores_, pb64_score_stride,
                    past_len, M, idx_h, d_dsa_pos_, nullptr, stream_));
                HF_CUDA_CHECK(page_balsa64::launch_pb64_exact_radix_topk_dpos(
                    d_idx_scores_, d_idx_topk_, d_idx_counts_,
                    past_len, M, cfg_.dsa_topk, pb64_score_stride, d_dsa_pos_, stream_));
                // Snapshot exact top-K into dedicated non-aliased buffer (d_idx_topk_ aliases
                // d_shared_big_ / d_ffn_inter_ and is overwritten by GDP/FFN/MoE before layer l+1).
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_pb64_prev_topk_, d_idx_topk_,
                    size_t(M) * size_t(cfg_.dsa_topk) * sizeof(int32_t),
                    cudaMemcpyDeviceToDevice, stream_));
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_pb64_prev_counts_, d_idx_counts_,
                    size_t(M) * sizeof(int32_t),
                    cudaMemcpyDeviceToDevice, stream_));
            } else if (si_state.enabled) {
                launch_dsa_idx_score_topk_stream_dpos(
                    d_idx_q_, d_idx_w_scaled_, idx_k_cache, d_idx_scores_, si_state.scores_buf_bytes,
                    d_idx_topk_, d_idx_counts_, d_dsa_pos_, dsa_sparse_mode, dsa_use_hist11, max_seq_len_,
                    idx_h, idx_d, cfg_.dsa_topk, stream_, M, idx_int4_);
            } else {
                launch_dsa_idx_score_topk_dpos(
                    d_idx_q_, d_idx_w_scaled_, idx_k_cache, d_idx_scores_, d_idx_topk_, d_idx_counts_,
                    d_dsa_pos_, dsa_sparse_mode, dsa_use_hist11, max_seq_len_,
                    idx_h, idx_d, cfg_.dsa_topk, stream_, M, idx_int4_);
            }
        } else {
            if (idx_int4_) {
                launch_dsa_idx_k_quant_store_i4(
                    d_idx_k_, bw.idx_k_norm_w, bw.idx_k_norm_b, cfg_.dsa_norm_eps,
                    idx_k_cache, past_len, M, max_seq_len_, idx_d, stream_);
            } else {
                launch_dsa_idx_k_quant_store_fp8(
                    d_idx_k_, bw.idx_k_norm_w, bw.idx_k_norm_b, cfg_.dsa_norm_eps,
                    idx_k_cache, past_len, M, max_seq_len_, idx_d, stream_);
            }
            if (page_balsa64_active_ && idx_o >= 0 && idx_o < pb64_num_layers_ &&
                d_pb64_pages_ != nullptr && pb64_max_pages_ > 0) {
                const int p0 = std::clamp(past_len / page_balsa64::kPageSize, 0, pb64_max_pages_ - 1);
                const int p1 = std::clamp((past_len + M - 1) / page_balsa64::kPageSize, p0, pb64_max_pages_ - 1);
                const page_balsa64::KeyFormat pb_fmt =
                    idx_int4_ ? page_balsa64::KeyFormat::kInt4Wht128 : page_balsa64::KeyFormat::kFp8E4M3Fn;
                page_balsa64::PageBalsa64Entry* layer_pages =
                    d_pb64_pages_ + size_t(idx_o) * size_t(pb64_max_pages_);
                HF_CUDA_CHECK(page_balsa64::launch_page_balsa64_build(
                    idx_k_cache, pb_fmt, layer_pages, pb64_max_pages_,
                    past_len + M, p0, p1 - p0 + 1, 0, nullptr, nullptr, stream_));
            }

            // One WSL2/DXG drain per layer and micro-batch instead of one per scorer chunk (Patch 0001).
            // NOTE (PF-3 / W8-8): Do NOT blindly flip already_flushed=true here! On WSL2 /dev/dxg
            // (no /dev/kfd) and Windows WDDM, maybe_sync_dsa_idx_amd() works around a real ROCr/DXG
            // recycled AQL queue HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION fault (see
            // nemochonk_kernels.cu). Native Linux KFD and CUDA already skip this sync (min_sync_m=0),
            // and decode/verify (M<=8) also skip it on WSL2 (min_sync_m=9).
            // Explicit override remains available via NEFON_DSA_IDX_SYNC=0/1.
            static const bool sync_each_chunk = resolve_bool_env("NEFON_DSA_IDX_SYNC_EACH_CHUNK", false);
            const bool use_wire_a_avx512 =
                (M == 1) &&
                dsa_idx_cpu_avx512_ &&
                avx512_indexer_ != nullptr &&
                dsa_idx_is_host_ &&
                idx_int4_ &&
                h_dsa_idx_k_cache_ != nullptr &&
                h_cpu_idx_q_ != nullptr &&
                h_cpu_idx_w_ != nullptr &&
                h_cpu_idx_topk_ != nullptr &&
                h_cpu_idx_count_ != nullptr &&
                total_pos >= dsa_idx_cpu_min_pos_ &&
                idx_o >= 0 &&
                static_cast<size_t>(idx_o) < cpu_idx_summaries_.size() &&
                idx_h == avx512_idx::kNumHeads &&
                idx_d == avx512_idx::kHeadDim &&
                dsa_idx_k_row_bytes_ == static_cast<size_t>(avx512_idx::kRowBytesI4) &&
                cfg_.dsa_topk > 0 &&
                cfg_.dsa_topk <= avx512_idx::kTopKDefault;
            const size_t sid_score_stride = static_cast<size_t>(std::max(1, max_seq_len_));
            const bool sid_scores_fit =
                (d_idx_scores_ != nullptr) &&
                (sid_score_stride <= (si_state.scores_buf_bytes / sizeof(float)));
            const bool use_wire_b_sid_gpu =
                !use_wire_a_avx512 &&
                (M == 1) &&
                sid_gpu_active_ &&
                idx_int4_ &&
                total_pos >= 32768 &&
                idx_o >= 0 &&
                idx_o < sid_gpu_num_layers_ &&
                d_sid_gpu_summaries_ != nullptr &&
                d_sid_gpu_active_blocks_ != nullptr &&
                d_sid_gpu_active_count_ != nullptr &&
                sid_scores_fit &&
                idx_h == 4 &&
                idx_d == 128 &&
                cfg_.dsa_topk > 0;
            const bool skip_dsa_prefill_sync =
                dsa_prefill_nosync_ && dsa_kv_is_host_ && !dsa_idx_is_host_;
            if (use_wire_a_avx512) {
                // Wire A: Copy only 2 KiB q_idx + 16 B iw_scaled D2H, run 7950X3D AVX-512 0-FN SID-Cache,
                // and upload only <= 8 KiB topk_idx + 4 B topk_count H2D!
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    h_cpu_idx_q_, d_idx_q_,
                    static_cast<size_t>(idx_h * idx_d) * sizeof(float),
                    cudaMemcpyDeviceToHost, stream_));
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    h_cpu_idx_w_, d_idx_w_scaled_,
                    static_cast<size_t>(idx_h) * sizeof(float),
                    cudaMemcpyDeviceToHost, stream_));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_));

                const uint8_t* h_idx_layer = h_dsa_idx_k_cache_ + size_t(idx_o) * dsa_idx_k_layer_bytes_;
                auto& layer_sums = cpu_idx_summaries_[static_cast<size_t>(idx_o)];
                const int32_t blk_sz = avx512_idx::kBlockSize;
                const int32_t n_full_blks = std::min<int32_t>(
                    static_cast<int32_t>(layer_sums.size()), total_pos / blk_sz);
                const int32_t expected_blks = std::min<int32_t>(
                    static_cast<int32_t>(layer_sums.size()), (total_pos + blk_sz - 1) / blk_sz);
                int32_t& built = cpu_idx_built_blocks_[static_cast<size_t>(idx_o)];
                if (built > n_full_blks) {
                    built = 0;
                }
                for (int32_t blk = built; blk < n_full_blks; ++blk) {
                    avx512_idx::build_block_summary_i4(
                        h_idx_layer, total_pos, blk, blk_sz,
                        layer_sums[static_cast<size_t>(blk)], /*is_vaulted=*/false);
                }
                built = n_full_blks;
                if (expected_blks > n_full_blks) {
                    auto& tail_sum = layer_sums[static_cast<size_t>(n_full_blks)];
                    tail_sum.valid_count = static_cast<uint32_t>(total_pos - n_full_blks * blk_sz);
                    tail_sum.flags = avx512_idx::kFlagMutableTail;
                }
                avx512_idx::QueryStats qstats;
                const int32_t out_cnt = avx512_indexer_->query_topk_single_layer(
                    h_cpu_idx_q_, h_cpu_idx_w_, h_idx_layer, layer_sums.data(),
                    total_pos, expected_blks, cfg_.dsa_topk,
                    h_cpu_idx_topk_, nullptr, &qstats,
                    avx512_idx::ScoreMode::ExactF32,
                    /*enable_sid_skip=*/true,
                    /*include_eps_i4=*/false);
                *h_cpu_idx_count_ = out_cnt;
                if (out_cnt > 0) {
                    HF_CUDA_CHECK(cudaMemcpyAsync(
                        d_idx_topk_, h_cpu_idx_topk_,
                        static_cast<size_t>(out_cnt) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream_));
                }
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_idx_counts_, h_cpu_idx_count_, sizeof(int32_t),
                    cudaMemcpyHostToDevice, stream_));
            } else if (use_wire_b_sid_gpu) {
                // Wire B: Live GPU SID-Cache (SidBlockSummary288) — rebuild only dirty blocks,
                // run Stage-1 0-FN block screening + Stage-2 exact INT4 scoring + exact radix Top-K.
                SidBlockSummary288* layer_sums =
                    d_sid_gpu_summaries_ + size_t(idx_o) * size_t(sid_gpu_max_blocks_);
                int32_t& built = sid_gpu_built_blocks_[static_cast<size_t>(idx_o)];
                const int32_t last_blk = std::min(
                    sid_gpu_max_blocks_ - 1, (total_pos - 1) / sid_gpu_block_size_);
                int32_t first_blk = built;
                if (first_blk > last_blk) {
                    first_blk = last_blk;
                }
                const int32_t num_dirty = last_blk - first_blk + 1;
                if (num_dirty > 0) {
                    launch_dsa_sid_build_block_summaries_i4(
                        idx_k_cache, layer_sums, first_blk, num_dirty,
                        sid_gpu_block_size_, total_pos, stream_);
                }
                built = std::min(sid_gpu_max_blocks_, total_pos / sid_gpu_block_size_);
                const int32_t live_blks = std::min(
                    sid_gpu_max_blocks_, (total_pos + sid_gpu_block_size_ - 1) / sid_gpu_block_size_);
                launch_dsa_idx_score_sid_skip_stage1(
                    d_idx_q_, d_idx_w_scaled_, layer_sums,
                    d_sid_gpu_active_blocks_, d_sid_gpu_active_count_,
                    sid_gpu_max_blocks_, live_blks, sid_gpu_block_size_,
                    past_len, 1, cfg_.dsa_topk, stream_);
                launch_dsa_idx_score_sid_skip_i4(
                    d_idx_q_, d_idx_w_scaled_, idx_k_cache,
                    d_sid_gpu_active_blocks_, d_sid_gpu_active_count_,
                    sid_gpu_max_blocks_, live_blks, sid_gpu_block_size_,
                    d_idx_scores_, sid_score_stride, past_len, 1, idx_h, cfg_.dsa_topk, stream_);
                HF_CUDA_CHECK(page_balsa64::launch_pb64_exact_radix_topk_dpos(
                    d_idx_scores_, d_idx_topk_, d_idx_counts_,
                    past_len, 1, cfg_.dsa_topk, sid_score_stride, nullptr, stream_));
            } else if (si_state.enabled) {
                // Prefill gives the scorer every free byte around the score tail so K2 needs fewer key
                // sweeps: dead d_dsa_attn_out_, the tail itself, and the part of d_scratch_bf16_ that no
                // KV copy targets (the async stage writes from its base, the cross-layer prefetch at its top).
                static const bool k2_wide_scratch = resolve_bool_env("NEFON_DSA_K2_WIDE_SCRATCH", true);
                float* score_buf = d_idx_scores_;
                size_t score_buf_bytes = si_state.scores_buf_bytes;
                if (k2_wide_scratch && M > 8 && d_shared_big_ != nullptr &&
                    reinterpret_cast<const float*>(d_idx_topk_) < d_dsa_attn_out_ &&
                    d_dsa_attn_out_ < d_idx_scores_) {
                    const uintptr_t lo = reinterpret_cast<uintptr_t>(d_dsa_attn_out_);
                    const uintptr_t sb_end = reinterpret_cast<uintptr_t>(d_shared_big_ + shared_big_elems_);
                    const uintptr_t sc = reinterpret_cast<uintptr_t>(d_scratch_bf16_);
                    uintptr_t hi = sb_end;
                    if (!kv_stage_async_started && sc >= sb_end && sc <= sb_end + 4096ULL) {
                        hi = sc + (kv_prefetch_active_ ? kv_prefetch_safe_bottom_
                                                       : scratch_bf16_elems_ * sizeof(__nv_bfloat16));
                    }
                    if (hi - lo > score_buf_bytes) {
                        score_buf = d_dsa_attn_out_;
                        score_buf_bytes = (hi - lo) & ~size_t(255);
                    }
                }
                if (sync_each_chunk) {
                    const int score_chunk = std::min(M, kStreamIndexQueryTile);
                    for (int off = 0; off < M; off += score_chunk) {
                        const int sm = std::min(score_chunk, M - off);
                        if (dsa_idx_bf16_fused_) {
                            launch_dsa_idx_score_topk_stream_bf16(
                                d_idx_q_ + size_t(off) * size_t(idx_h * idx_d),
                                d_idx_w_scaled_ + size_t(off) * size_t(idx_h),
                                idx_k_cache,
                                reinterpret_cast<uint16_t*>(score_buf), score_buf_bytes,
                                d_idx_topk_ + size_t(off) * size_t(cfg_.dsa_topk),
                                d_idx_counts_ + off,
                                past_len + off, sm, idx_h, idx_d, cfg_.dsa_topk, stream_, idx_int4_, skip_dsa_prefill_sync);
                        } else {
                            launch_dsa_idx_score_topk_stream(
                                d_idx_q_ + size_t(off) * size_t(idx_h * idx_d),
                                d_idx_w_scaled_ + size_t(off) * size_t(idx_h),
                                idx_k_cache,
                                score_buf, score_buf_bytes,
                                d_idx_topk_ + size_t(off) * size_t(cfg_.dsa_topk),
                                d_idx_counts_ + off,
                                past_len + off, sm, idx_h, idx_d, cfg_.dsa_topk, stream_, idx_int4_, skip_dsa_prefill_sync);
                        }
                    }
                } else if (dsa_idx_bf16_fused_) {
                    launch_dsa_idx_score_topk_stream_bf16(
                        d_idx_q_, d_idx_w_scaled_, idx_k_cache,
                        reinterpret_cast<uint16_t*>(score_buf), score_buf_bytes,
                        d_idx_topk_, d_idx_counts_,
                        past_len, M, idx_h, idx_d, cfg_.dsa_topk, stream_, idx_int4_, skip_dsa_prefill_sync);
                } else {
                    launch_dsa_idx_score_topk_stream(
                        d_idx_q_, d_idx_w_scaled_, idx_k_cache,
                        score_buf, score_buf_bytes,
                        d_idx_topk_, d_idx_counts_,
                        past_len, M, idx_h, idx_d, cfg_.dsa_topk, stream_, idx_int4_, skip_dsa_prefill_sync);
                }
            } else {
                // Legacy path (NEFON_DSA_STREAM_INDEX=0): score buffer holds idx_score_rows_ rows at max_seq_len_.
                const int safe_total_pos = std::max(1, total_pos);
                const size_t live_rows = (size_t(idx_score_rows_) * size_t(max_seq_len_)) / size_t(safe_total_pos);
                const int score_rows = std::max(idx_score_rows_, int(std::min<size_t>(live_rows, size_t(DSA_FAST_MAX_M_PUBLIC))));
                const int score_chunk = std::min(M, std::max(1, score_rows));
                for (int off = 0; off < M; off += score_chunk) {
                    const int sm = std::min(score_chunk, M - off);
                    // The dense early-out (past + rows <= topk) returns before the drain, so it never counts as one.
                    const bool flushed = skip_dsa_prefill_sync || (!sync_each_chunk && off > 0 && (past_len + off > cfg_.dsa_topk));
                    if (dsa_idx_bf16_fused_) {
                        launch_dsa_idx_score_topk_bf16(
                            d_idx_q_ + size_t(off) * size_t(idx_h * idx_d),
                            d_idx_w_scaled_ + size_t(off) * size_t(idx_h),
                            idx_k_cache,
                            reinterpret_cast<uint16_t*>(d_idx_scores_),
                            d_idx_topk_ + size_t(off) * size_t(cfg_.dsa_topk),
                            d_idx_counts_ + off,
                            past_len + off, sm, idx_h, idx_d, cfg_.dsa_topk, stream_, idx_int4_, flushed);
                    } else {
                        launch_dsa_idx_score_topk(
                            d_idx_q_ + size_t(off) * size_t(idx_h * idx_d),
                            d_idx_w_scaled_ + size_t(off) * size_t(idx_h),
                            idx_k_cache,
                            d_idx_scores_,
                            d_idx_topk_ + size_t(off) * size_t(cfg_.dsa_topk),
                            d_idx_counts_ + off,
                            past_len + off, sm, idx_h, idx_d, cfg_.dsa_topk, stream_, idx_int4_, flushed);
                    }
                }
            }
        }
        // Wave-6: opt-in DSA 0-Plateau dynamic positive-support top-K truncation.
        // Default OFF (0-ULP no-op). Runs after indexer top-K and before host-KV staging / sparse MQA.
        if (d_batch_pkt == nullptr && dsa_dynamic_pos_topk_ && spec.use_sparse && cfg_.dsa_topk > 0 &&
            d_idx_topk_ != nullptr && d_idx_counts_ != nullptr) {
            if (!dsa_use_dpos || dsa_sparse_mode) {
                launch_dsa_dynamic_pos_topk_truncate(
                    d_idx_q_, d_idx_w_scaled_, idx_k_cache,
                    d_idx_topk_, d_idx_counts_,
                    dsa_use_dpos ? d_dsa_pos_ : nullptr,
                    past_len, M, idx_h, idx_d, cfg_.dsa_topk,
                    dsa_dynamic_k_min_, idx_int4_, stream_);
            }
        }
    }

    const EngineBlock3State b3_st = block3_state_;
    const bool is_last_trunk_dsa = (qo == cfg_.num_dsa_layers - 1);
    const size_t staging_bytes_all = scratch_bf16_elems_ * sizeof(__nv_bfloat16);

    if (d_batch_pkt != nullptr) {
        if (kv_mode_ == NemoChonkKvMode::K4V2) {
            launch_dsa_sparse_mqa_k4v2_dpos(
                d_dsa_q_, kv_cache,
                dsa_sparse_mode ? d_idx_topk_ : nullptr,
                dsa_sparse_mode ? d_idx_counts_ : nullptr,
                d_dsa_attn_out_, &d_batch_pkt->shared_prefix_pos, dsa_mqa_splits, n_heads, D, cfg_.dsa_topk,
                dsa_scale, stream_, M, nullptr, dsa_head_alpha,
                kv_eden_unbiased_, static_cast<uint32_t>(qo),
                d_batch_pkt->row_lens, d_batch_pkt->prefix_lens, d_batch_pkt->slot_phys_base, kv_row_cap_);
        } else {
            launch_dsa_sparse_mqa_fp8_dpos(
                d_dsa_q_, kv_cache,
                dsa_sparse_mode ? d_idx_topk_ : nullptr,
                dsa_sparse_mode ? d_idx_counts_ : nullptr,
                d_dsa_attn_out_, &d_batch_pkt->shared_prefix_pos, dsa_mqa_splits, n_heads, D, cfg_.dsa_topk,
                dsa_scale, stream_, M, nullptr, dsa_head_alpha,
                d_batch_pkt->row_lens, d_batch_pkt->prefix_lens, d_batch_pkt->slot_phys_base, kv_row_cap_);
        }
    } else if (dsa_use_dpos) {
        const uint8_t* mqa_kv_ptr = kv_cache;
        const int32_t* mqa_topk_ptr = spec.use_sparse ? d_idx_topk_ : nullptr;
        const int32_t* eu_unique_pos = nullptr;
        const int32_t* eu_d_union_count = nullptr;
        if (b3_st.exact_union_enabled && b3_st.dsa_all_sparse_ctx && dsa_kv_is_host_ &&
            spec.use_sparse && d_idx_topk_ != nullptr && d_scratch_bf16_ != nullptr &&
            M >= kExactUnionMinM && M <= kExactUnionMaxM) {
            const uint8_t* staged_kv = nullptr;
            const int32_t* remapped_topk = nullptr;
            if (launch_dsa_exact_union_host_kv_dpos(
                    kv_cache, d_idx_topk_, d_idx_counts_,
                    d_dsa_pos_, max_seq_len_, M, cfg_.dsa_topk, dsa_kv_row_bytes_,
                    d_scratch_bf16_, staging_bytes_all,
                    staged_kv, remapped_topk, stream_,
                    &eu_unique_pos, &eu_d_union_count)) {
                mqa_kv_ptr = staged_kv;
                mqa_topk_ptr = remapped_topk;
            }
        }
        if (kv_mode_ == NemoChonkKvMode::K4V2) {
            launch_dsa_sparse_mqa_k4v2_dpos(
                d_dsa_q_, mqa_kv_ptr,
                mqa_topk_ptr,
                spec.use_sparse ? d_idx_counts_ : nullptr,
                d_dsa_attn_out_, d_dsa_pos_, dsa_mqa_splits, n_heads, D, cfg_.dsa_topk, dsa_scale, stream_, M, nullptr, dsa_head_alpha,
                kv_eden_unbiased_, static_cast<uint32_t>(qo));
        } else {
            launch_dsa_sparse_mqa_fp8_dpos(
                d_dsa_q_, mqa_kv_ptr,
                mqa_topk_ptr,
                spec.use_sparse ? d_idx_counts_ : nullptr,
                d_dsa_attn_out_, d_dsa_pos_, dsa_mqa_splits, n_heads, D, cfg_.dsa_topk, dsa_scale, stream_, M, nullptr, dsa_head_alpha);
        }
        if (b3_st.mtp_trunk_seeded_enabled && is_last_trunk_dsa && spec.has_indexer && spec.use_sparse &&
            dsa_sparse_mode && b3_st.d_mtp_seed_idx && b3_st.d_mtp_seed_cnt && d_scratch_bf16_) {
            if (eu_unique_pos && eu_d_union_count) {
                launch_dsa_mtp_seed_build_from_union_dpos(
                    eu_unique_pos, eu_d_union_count, d_dsa_pos_, M,
                    b3_st.mtp_seed_cap, b3_st.d_mtp_seed_idx, b3_st.d_mtp_seed_cnt, stream_);
            } else if (d_idx_topk_ != nullptr && M >= 1 && M <= kExactUnionMaxM) {
                (void)launch_dsa_mtp_seed_build_from_topk_dpos(
                    d_idx_topk_, d_idx_counts_, d_dsa_pos_, max_seq_len_, M, cfg_.dsa_topk,
                    d_scratch_bf16_, staging_bytes_all,
                    b3_st.mtp_seed_cap, b3_st.d_mtp_seed_idx, b3_st.d_mtp_seed_cnt, stream_);
            }
        }
    } else {
        const uint8_t* mqa_kv_ptr = kv_cache;
        const int32_t* mqa_topk_ptr = spec.use_sparse ? d_idx_topk_ : nullptr;
        const int32_t* eu_unique_pos = nullptr;
        const int32_t* eu_d_union_count = nullptr;
        bool mqa_dispatched = false;
        if (kv_cross_hit) {
            if (sb_first_mb) {
                HF_CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_kv_stage_done_, 0));
            }
            // Dual-write the new M rows into the staged device KV buffer (no PCIe readback!).
            if (kv_mode_ == NemoChonkKvMode::K4V2) {
                launch_dsa_kv_quant_store_k4v2(
                    d_dsa_k_, d_dsa_v_, kv_prefetch_ptr_, past_len, M,
                    kv_prefetch_past_len_ + kv_prefetch_m_, D, stream_,
                    kv_eden_unbiased_, static_cast<uint32_t>(qo));
            } else {
                launch_dsa_kv_quant_store_fp8(
                    d_dsa_k_, d_dsa_v_, kv_prefetch_ptr_, past_len, M,
                    kv_prefetch_past_len_ + kv_prefetch_m_, D, stream_);
            }
            mqa_kv_ptr = kv_prefetch_ptr_;
        } else if (kv_stage_async_started) {
            HF_CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_kv_stage_done_, 0));
            mqa_kv_ptr = reinterpret_cast<const uint8_t*>(d_scratch_bf16_);
        } else if (!kv_prefetch_active_ && dsa_kv_is_host_ && b3_st.exact_union_enabled &&
                   sparse_all_rows && d_idx_topk_ != nullptr && d_scratch_bf16_ != nullptr &&
                   M >= kExactUnionMinM && M <= kExactUnionMaxM && total_pos > cfg_.dsa_topk) {
            const uint8_t* staged_kv = nullptr;
            const int32_t* remapped_topk = nullptr;
            if (launch_dsa_exact_union_host_kv(
                    kv_cache, d_idx_topk_, d_idx_counts_,
                    past_len, max_seq_len_, M, cfg_.dsa_topk, dsa_kv_row_bytes_,
                    d_scratch_bf16_, staging_bytes_all,
                    staged_kv, remapped_topk, stream_,
                    &eu_unique_pos, &eu_d_union_count)) {
                mqa_kv_ptr = staged_kv;
                mqa_topk_ptr = remapped_topk;
            }
        } else if (!kv_prefetch_active_ && dsa_kv_is_host_ && M > 8 &&
                   d_scratch_bf16_ != nullptr && h_dsa_kv_cache_ != nullptr) {
            const size_t need_bytes = size_t(total_pos) * dsa_kv_row_bytes_;
            const size_t staging_bytes = staging_bytes_all;
            if (allow_full_prefix_stage && need_bytes > 0 && need_bytes <= staging_bytes) {
                uint8_t* d_kv_stage = reinterpret_cast<uint8_t*>(d_scratch_bf16_);
                const uint8_t* h_kv_layer = h_dsa_kv_cache_ + size_t(qo) * dsa_kv_layer_bytes_;
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_kv_stage, h_kv_layer, need_bytes, cudaMemcpyHostToDevice, stream_));
                mqa_kv_ptr = d_kv_stage;
            } else if (dsa_host_stage_opt_ != 2 && sparse_all_rows && d_idx_topk_ != nullptr && total_pos > cfg_.dsa_topk) {
                static const bool force_stage_unique_sync = []() {
                    const char* s = hf::env::get("NEFON_DSA_STAGE_UNIQUE_SYNC");
                    return (s && s[0] && (s[0] == '1' || s[0] == 'y' || s[0] == 'Y' || s[0] == 't' || s[0] == 'T'));
                }();
                if (force_stage_unique_sync) {
                    const uint8_t* staged_kv = nullptr;
                    const int32_t* remapped_topk = nullptr;
                    if (launch_dsa_stage_unique_host_kv(
                            kv_cache, d_idx_topk_, d_idx_counts_,
                            past_len, M, cfg_.dsa_topk, dsa_kv_row_bytes_,
                            d_scratch_bf16_, staging_bytes,
                            staged_kv, remapped_topk, stream_)) {
                        mqa_kv_ptr = staged_kv;
                        mqa_topk_ptr = remapped_topk;
                    }
                } else {
                    const int max_sub_m = dsa_stage_unique_max_sub_m(
                        total_pos, cfg_.dsa_topk, dsa_kv_row_bytes_, staging_bytes);
                    if (max_sub_m >= M) {
                        const uint8_t* staged_kv = nullptr;
                        const int32_t* remapped_topk = nullptr;
                        if (launch_dsa_stage_unique_host_kv_nosync(
                                kv_cache, /*d_cur_kv=*/nullptr, 0, 0,
                                d_idx_topk_, d_idx_counts_,
                                past_len, M, cfg_.dsa_topk, dsa_kv_row_bytes_,
                                d_scratch_bf16_, staging_bytes,
                                staged_kv, remapped_topk, stream_)) {
                            mqa_kv_ptr = staged_kv;
                            mqa_topk_ptr = remapped_topk;
                        }
                    } else if (max_sub_m > 0) {
                        const size_t q_row_stride = size_t(n_heads) * size_t(D);
                        for (int sub_off = 0; sub_off < M; sub_off += max_sub_m) {
                            const int sub_m = std::min(max_sub_m, M - sub_off);
                            const int32_t* sub_topk = d_idx_topk_ + size_t(sub_off) * size_t(cfg_.dsa_topk);
                            const int32_t* sub_counts = d_idx_counts_ ? (d_idx_counts_ + sub_off) : nullptr;
                            const uint8_t* sub_kv = kv_cache;
                            const int32_t* sub_mqa_topk = sub_topk;
                            const uint8_t* staged_kv = nullptr;
                            const int32_t* remapped_topk = nullptr;
                            if (launch_dsa_stage_unique_host_kv_nosync(
                                    kv_cache, /*d_cur_kv=*/nullptr, 0, 0,
                                    sub_topk, sub_counts,
                                    past_len + sub_off, sub_m, cfg_.dsa_topk, dsa_kv_row_bytes_,
                                    d_scratch_bf16_, staging_bytes,
                                    staged_kv, remapped_topk, stream_)) {
                                sub_kv = staged_kv;
                                sub_mqa_topk = remapped_topk;
                            }
                            const float* sub_q = d_dsa_q_ + size_t(sub_off) * q_row_stride;
                            float* sub_out = d_dsa_attn_out_ + size_t(sub_off) * q_row_stride;
                            if (kv_mode_ == NemoChonkKvMode::K4V2) {
                                launch_dsa_sparse_mqa_k4v2(
                                    sub_q, sub_kv, sub_mqa_topk, sub_counts,
                                    sub_out, past_len + sub_off, sub_m, n_heads, D, cfg_.dsa_topk,
                                    dsa_scale, stream_, dsa_head_alpha,
                                    kv_eden_unbiased_, static_cast<uint32_t>(qo));
                            } else {
                                launch_dsa_sparse_mqa_fp8(
                                    sub_q, sub_kv, sub_mqa_topk, sub_counts,
                                    sub_out, past_len + sub_off, sub_m, n_heads, D, cfg_.dsa_topk,
                                    dsa_scale, stream_, dsa_head_alpha);
                            }
                        }
                        mqa_dispatched = true;
                    }
                }
            }
        }
        if (!mqa_dispatched) {
#if NEFON_ENGINE_HAS_AVX512_MQA_HDR
            const bool use_optin_cpu_mqa_pinned =
                (M == 1) && dsa_mqa_cpu_avx512_ && dsa_kv_is_host_ &&
                h_dsa_kv_cache_ != nullptr && h_cpu_mqa_q_ != nullptr &&
                h_cpu_mqa_out_ != nullptr && cpu_mqa_state_ != nullptr &&
                !cpu_mqa_state_->scratches.empty();
            if (use_optin_cpu_mqa_pinned) {
                const size_t q_bytes = static_cast<size_t>(n_heads) * static_cast<size_t>(D) * sizeof(float);
                HF_CUDA_CHECK(cudaMemcpyAsync(h_cpu_mqa_q_, d_dsa_q_, q_bytes, cudaMemcpyDeviceToHost, stream_));
                std::span<const int32_t> sel_span;
                const bool use_sparse_sel = spec.use_sparse && total_pos > cfg_.dsa_topk && d_idx_topk_ != nullptr;
                if (use_sparse_sel) {
                    const int topk_cap = std::max(1, cfg_.dsa_topk);
                    HF_CUDA_CHECK(cudaMemcpyAsync(
                        h_cpu_mqa_topk_, d_idx_topk_,
                        static_cast<size_t>(topk_cap) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, stream_));
                    if (d_idx_counts_ != nullptr) {
                        HF_CUDA_CHECK(cudaMemcpyAsync(
                            h_cpu_mqa_count_, d_idx_counts_, sizeof(int32_t),
                            cudaMemcpyDeviceToHost, stream_));
                    }
                    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
                    const int cnt = (d_idx_counts_ != nullptr)
                        ? std::clamp(*h_cpu_mqa_count_, 0, topk_cap)
                        : topk_cap;
                    sel_span = std::span<const int32_t>(h_cpu_mqa_topk_, static_cast<size_t>(cnt));
                } else {
                    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
                    if (static_cast<int>(h_cpu_mqa_dense_ids_.size()) < total_pos) {
                        const size_t old_sz = h_cpu_mqa_dense_ids_.size();
                        h_cpu_mqa_dense_ids_.resize(static_cast<size_t>(total_pos));
                        for (size_t i = old_sz; i < static_cast<size_t>(total_pos); ++i) {
                            h_cpu_mqa_dense_ids_[i] = static_cast<int32_t>(i);
                        }
                    }
                    sel_span = std::span<const int32_t>(
                        h_cpu_mqa_dense_ids_.data(), static_cast<size_t>(total_pos));
                }
                const float* cpu_alpha =
                    (has_per_head_alpha_ && total_pos > dsa_per_head_alpha_n0_ &&
                     h_dsa_per_head_alpha_.size() >= static_cast<size_t>(qo + 1) * static_cast<size_t>(n_heads))
                        ? (h_dsa_per_head_alpha_.data() + static_cast<size_t>(qo) * static_cast<size_t>(n_heads))
                        : nullptr;
                const size_t s_idx = static_cast<size_t>(qo) % cpu_mqa_state_->scratches.size();
                avx512_mqa::compute_sparse_mqa_eden_avx512_2pass(
                    h_cpu_mqa_q_, static_cast<size_t>(n_heads),
                    h_dsa_kv_cache_ + static_cast<size_t>(qo) * dsa_kv_layer_bytes_,
                    sel_span, total_pos, static_cast<uint32_t>(qo),
                    dsa_scale, cpu_alpha, h_cpu_mqa_out_, cpu_mqa_state_->scratches[s_idx]);
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_dsa_attn_out_, h_cpu_mqa_out_, q_bytes,
                    cudaMemcpyHostToDevice, stream_));
                mqa_dispatched = true;
            }
#endif
        }
        if (!mqa_dispatched) {
            if (kv_mode_ == NemoChonkKvMode::K4V2) {
                launch_dsa_sparse_mqa_k4v2(
                    d_dsa_q_, mqa_kv_ptr,
                    mqa_topk_ptr,
                    spec.use_sparse ? d_idx_counts_ : nullptr,
                    d_dsa_attn_out_, past_len, M, n_heads, D, cfg_.dsa_topk, dsa_scale, stream_, dsa_head_alpha,
                    kv_eden_unbiased_, static_cast<uint32_t>(qo));
            } else {
                launch_dsa_sparse_mqa_fp8(
                    d_dsa_q_, mqa_kv_ptr,
                    mqa_topk_ptr,
                    spec.use_sparse ? d_idx_counts_ : nullptr,
                    d_dsa_attn_out_, past_len, M, n_heads, D, cfg_.dsa_topk, dsa_scale, stream_, dsa_head_alpha);
            }
        }
        if (b3_st.mtp_trunk_seeded_enabled && !kv_prefetch_active_ && is_last_trunk_dsa &&
            spec.has_indexer && spec.use_sparse && total_pos > cfg_.dsa_topk &&
            b3_st.d_mtp_seed_idx && b3_st.d_mtp_seed_cnt && d_scratch_bf16_) {
            if (eu_unique_pos && eu_d_union_count) {
                launch_dsa_mtp_seed_build_from_union(
                    eu_unique_pos, eu_d_union_count, past_len, M,
                    b3_st.mtp_seed_cap, b3_st.d_mtp_seed_idx, b3_st.d_mtp_seed_cnt, stream_);
            } else if (d_idx_topk_ != nullptr && M >= 1 && M <= kExactUnionMaxM) {
                (void)launch_dsa_mtp_seed_build_from_topk(
                    d_idx_topk_, d_idx_counts_, past_len, max_seq_len_, M, cfg_.dsa_topk,
                    d_scratch_bf16_, staging_bytes_all,
                    b3_st.mtp_seed_cap, b3_st.d_mtp_seed_idx, b3_st.d_mtp_seed_cnt, stream_);
            } else if (d_idx_topk_ != nullptr && M > kExactUnionMaxM) {
                (void)launch_dsa_mtp_seed_build_from_topk(
                    d_idx_topk_ + static_cast<size_t>(M - 1) * static_cast<size_t>(cfg_.dsa_topk),
                    d_idx_counts_ ? (d_idx_counts_ + (M - 1)) : nullptr,
                    past_len + M - 1, max_seq_len_, 1, cfg_.dsa_topk,
                    d_scratch_bf16_, staging_bytes_all,
                    b3_st.mtp_seed_cap, b3_st.d_mtp_seed_idx, b3_st.d_mtp_seed_cnt, stream_);
            }
        }

        // Cross-layer async host-KV prefetch for the next DSA layer while preceding GDP+MoE layers run!
        if (sb_last_mb) {
            if (kv_cross_hit) {
                clear_kv_prefetch_state();
            }
            if (!kv_prefetch_active_ && dsa_kv_cross_prefetch_ && dsa_kv_is_host_ &&
                dsa_host_stage_opt_ == 0 && next_dsa_qo >= 0 && M > 8 &&
                d_scratch_bf16_ != nullptr && h_dsa_kv_cache_ != nullptr &&
                kv_stage_stream_ != nullptr && ev_kv_stage_start_ != nullptr && ev_kv_stage_done_ != nullptr) {
                const int next_m = (sb_total_m > 0) ? sb_total_m : M;
                const int base_past = (sb_total_m > 0) ? (past_len - (sb_total_m - M)) : past_len;
                if (base_past > 0 && next_m > 0) {
                    const size_t total_sc_bytes = scratch_bf16_elems_ * sizeof(__nv_bfloat16);
                    const size_t need_bytes = size_t(base_past + next_m) * dsa_kv_row_bytes_;
                    const size_t prefix_bytes = size_t(base_past) * dsa_kv_row_bytes_;
                    // rocBLAS/hipBLASLt GEMMs and the ROCB_G8 / K1 MoE paths use all of d_scratch_bf16_;
                    // the floor is SIZE_MAX for them.
                    const bool wide_pf_off = disable_sb_kv_prefetch_fix_ && next_m > max_chunk_;
                    const size_t safe_bottom =
                        (engine_exl3_cublas_mode() != 0 || wide_pf_off)
                            ? std::numeric_limits<size_t>::max()
                            : kv_prefetch_scratch_floor(spec.block_idx, next_m);
                    if (need_bytes > 0 && safe_bottom <= total_sc_bytes &&
                        need_bytes <= total_sc_bytes - safe_bottom) {
                        const size_t stage_off = (total_sc_bytes - need_bytes) & ~255ULL;
                        if (stage_off >= safe_bottom) {
                            uint8_t* d_next_stage = reinterpret_cast<uint8_t*>(d_scratch_bf16_) + stage_off;
                            const uint8_t* h_next_layer = h_dsa_kv_cache_ + size_t(next_dsa_qo) * dsa_kv_layer_bytes_;
                            HF_CUDA_CHECK(cudaEventRecord(ev_kv_stage_start_, stream_));
                            HF_CUDA_CHECK(cudaStreamWaitEvent(kv_stage_stream_, ev_kv_stage_start_, 0));
                            HF_CUDA_CHECK(cudaMemcpyAsync(
                                d_next_stage, h_next_layer, prefix_bytes,
                                cudaMemcpyHostToDevice, kv_stage_stream_));
                            HF_CUDA_CHECK(cudaEventRecord(ev_kv_stage_done_, kv_stage_stream_));
                            kv_prefetch_active_ = true;
                            kv_prefetch_qo_ = next_dsa_qo;
                            kv_prefetch_past_len_ = base_past;
                            kv_prefetch_m_ = next_m;
                            kv_prefetch_ptr_ = d_next_stage;
                            kv_prefetch_safe_bottom_ = stage_off;
                            set_exl3_linear_scratch_limit(d_scratch_bf16_, d_next_stage);
                        }
                    }
                }
            }
        }
    }
    if (prof_chunk_active_) prof_mark(kProfDsa);
    launch_linear(bw.dsa_wo, d_dsa_attn_out_, d_sublayer_y_, M, false, d_scratch_bf16_, cublas_, stream_);
    apply_runtime_lora_if_targeted(bw.lora_slot_dsa_wo, d_dsa_attn_out_, d_sublayer_y_, M, cfg_.q_dim(), H);
    if (prof_chunk_active_) prof_mark(kProfDense);
}

void NemoChonkEngine::run_block_multi(
    int b, int M, int past_len, bool save_spec_hist, bool read_already_done,
    const float* next_r1, const float* next_nw1, float* next_out1,
    const float* next_r2, const float* next_nw2, float* next_out2,
    bool dsa_use_dpos, bool dsa_sparse_mode, bool dsa_use_hist11, int dsa_mqa_splits,
    int next_dsa_qo,
    const BatchDecodePacket* d_batch_pkt,
    int batch_prefix_k,
    int batch_max_suf_append,
    int batch_max_row_len)
{
    const auto& bw = blocks_[b];
    const auto& spec = bw.spec;
    const int H = cfg_.dim;
    const int R_RES = cfg_.num_residuals;
    const int sh_ff = cfg_.moe_num_shared_experts * cfg_.moe_expert_hidden_dim;
    const DecensorBlockDeviceView dec = has_decensor_loaded()
        ? decensor_gpu_.block_device_view(b, decensor_cfg_)
        : DecensorBlockDeviceView{};

    auto emit_block_final_wr = [&](const float* upd1, const float* upd2, const WideConnectionWeights& conn) {
        if (dec.valid()) {
            launch_wide_res_write_decensor_and_dual_read_rmsnorm(
                d_streams_, upd1, upd2,
                conn.write_logit, conn.retention_logit, cfg_.wide_max_forget,
                dec.directions, dec.thresholds, dec.layer_weight, dec.mode_strength,
                dec.rank, dec.threshold_scale,
                next_r1, next_nw1, next_out1,
                next_r2, next_nw2, next_out2,
                M, H, R_RES, cfg_.norm_eps, stream_);
        } else {
            launch_wide_res_write_and_dual_read_rmsnorm(
                d_streams_, upd1, upd2,
                conn.write_logit, conn.retention_logit, cfg_.wide_max_forget,
                next_r1, next_nw1, next_out1,
                next_r2, next_nw2, next_out2,
                M, H, R_RES, cfg_.norm_eps, stream_);
        }
    };

    const size_t step1_sc_avail = kv_prefetch_active_
        ? kv_prefetch_safe_bottom_
        : (scratch_bf16_elems_ * sizeof(__nv_bfloat16));
    const size_t x_rot_bytes_m = ((size_t(M) * size_t(H) * sizeof(half)) + 255ULL) & ~255ULL;
    const bool rd_gate_fused_exl3 =
        (spec.ffn_type == FfnType::Moe) &&
        bw.routed_down.is_exl3 && bw.gate.is_exl3 &&
        ((M > 8) || (bw.routed_down.exl3.bits == bw.gate.exl3.bits)) &&
        bw.routed_down.cols == bw.gate.cols &&
        (bw.routed_down.rows % 128 == 0) && (bw.gate.rows % 128 == 0);
    bool rd_k3_done = false;
    if (!read_already_done) {
        if (spec.ffn_type == FfnType::Moe) {
            if (!rd_gate_fused_exl3 && bw.routed_down.is_exl3 &&
                opus_k3_weight_ok(bw.routed_down.exl3, M, H, R_RES) &&
                d_scratch_bf16_ != nullptr && x_rot_bytes_m + 4096ULL <= step1_sc_avail) {
                rd_k3_done = try_launch_opus_k3_dual_read(
                    d_streams_, bw.attn_conn.read_logit, bw.attn_conn.norm_w, d_mixed_,
                    bw.shortcut_read_logit, bw.shortcut_norm_w, bw.routed_down.exl3.suh,
                    reinterpret_cast<half*>(d_scratch_bf16_), d_sc_in_,
                    M, H, R_RES, cfg_.norm_eps, stream_);
                if (!rd_k3_done) {
                    launch_wide_res_read_rmsnorm(
                        d_streams_, bw.attn_conn.read_logit, bw.attn_conn.norm_w,
                        d_mixed_, M, H, R_RES, cfg_.norm_eps, stream_);
                    rd_k3_done = try_launch_opus_k3_wide_res_wht128(
                        d_streams_, bw.shortcut_read_logit, bw.shortcut_norm_w,
                        bw.routed_down.exl3.suh, reinterpret_cast<half*>(d_scratch_bf16_), d_sc_in_,
                        M, H, R_RES, cfg_.norm_eps, stream_);
                    if (!rd_k3_done) {
                        launch_wide_res_read_rmsnorm(
                            d_streams_, bw.shortcut_read_logit, bw.shortcut_norm_w,
                            d_sc_in_, M, H, R_RES, cfg_.norm_eps, stream_);
                    }
                }
            } else {
                launch_wide_res_dual_read_rmsnorm_local(
                    d_streams_,
                    bw.attn_conn.read_logit, bw.attn_conn.norm_w, d_mixed_,
                    bw.shortcut_read_logit, bw.shortcut_norm_w, d_sc_in_,
                    M, H, R_RES, cfg_.norm_eps, stream_);
            }
        } else {
            launch_wide_res_read_rmsnorm(
                d_streams_, bw.attn_conn.read_logit, bw.attn_conn.norm_w,
                d_mixed_, M, H, R_RES, cfg_.norm_eps, stream_);
        }
        if (prof_chunk_active_) prof_mark(kProfNorms);
    }

    // Shortcut-MoE Pre-Dispatch BEFORE Mixer
    if (spec.ffn_type == FfnType::Moe) {
        if (rd_gate_fused_exl3) {
            const hf::Exl3Linear* ws[2] = {&bw.routed_down.exl3, &bw.gate.exl3};
            float* ys[2] = {d_moe_in_, d_router_logits_};
            launch_exl3_matrix_linear_multi(ws, ys, 2, d_sc_in_, M, d_scratch_bf16_, stream_);
        } else if (rd_k3_done) {
            launch_exl3_from_prerotated_w(
                reinterpret_cast<const half*>(d_scratch_bf16_),
                reinterpret_cast<uint8_t*>(d_scratch_bf16_) + x_rot_bytes_m,
                step1_sc_avail - x_rot_bytes_m,
                bw.routed_down.exl3, d_moe_in_, M, stream_);
            launch_linear(bw.gate, d_sc_in_, d_router_logits_, M, false, d_scratch_bf16_, cublas_, stream_);
        } else {
            launch_linear(bw.routed_down, d_sc_in_, d_moe_in_, M, false, d_scratch_bf16_, cublas_, stream_);
            launch_linear(bw.gate, d_sc_in_, d_router_logits_, M, false, d_scratch_bf16_, cublas_, stream_);
        }
        apply_runtime_lora_if_targeted(bw.lora_slot_routed_down, d_sc_in_, d_moe_in_, M, H, cfg_.moe_latent_dim);
        if (prof_chunk_active_) prof_mark(kProfDense);
        launch_nemochonk_router_topk(
            d_router_logits_, bw.router_biases, cfg_.moe_bias_on_logits, cfg_.moe_routed_scale,
            d_topk_ids_, d_topk_weights_, M, bw.num_experts, cfg_.moe_top_k, stream_);
        if ((psr_cap_ > 0 || psr_strict_zero_) &&
            (moe_pool_.is_exl3_resident_only() || M == 1 || (save_spec_hist && M <= 8))) {
            launch_nemochonk_psr_rerank(
                d_router_logits_, bw.router_biases, cfg_.moe_bias_on_logits,
                moe_pool_.device_expert_to_slot(spec.moe_ordinal),
                cfg_.moe_routed_scale, d_topk_ids_, d_topk_weights_,
                M, bw.num_experts, cfg_.moe_top_k,
                psr_cap_, psr_protect_,
                moe_pool_.device_psr_reranks_counter(), stream_, psr_strict_zero_);
        }
        if (audit_dumper_.enabled() && M > 0 &&
            spec.moe_ordinal >= 0 && spec.moe_ordinal < static_cast<int>(kCoreV6NumMoeLayers)) {
            const size_t topk_elems = size_t(M) * size_t(cfg_.moe_top_k);
            std::vector<int32_t> h_topk(topk_elems);
            HF_CUDA_CHECK(cudaMemcpyAsync(h_topk.data(), d_topk_ids_, topk_elems * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
            audit_dumper_.record_moe_topk(spec.moe_ordinal, M, h_topk.data());
        }
        moe_pool_.begin_route_async(spec.moe_ordinal, d_topk_ids_, d_topk_weights_, M, stream_, d_moe_in_, save_spec_hist);
        ++shortcut_overlaps_;
        if (prof_chunk_active_) prof_mark(kProfMoe);
    }

    run_mixer(bw, M, past_len, save_spec_hist, dsa_use_dpos, dsa_sparse_mode, dsa_use_hist11, dsa_mqa_splits,
              next_dsa_qo, /*sb_first_mb=*/true, /*sb_last_mb=*/true, /*sb_total_m=*/0,
              d_batch_pkt, batch_prefix_k, batch_max_suf_append, batch_max_row_len);

    if (spec.ffn_type == FfnType::None) {
        emit_block_final_wr(d_sublayer_y_, nullptr, bw.attn_conn);
        if (prof_chunk_active_) prof_mark(kProfNorms);
        return;
    }

    const bool dense_try_k3 =
        (spec.ffn_type == FfnType::Dense) && bw.dense_w1.is_exl3 &&
        opus_k3_weight_ok(bw.dense_w1.exl3, M, H, R_RES);
    if (!dense_try_k3) {
        // Fused Mixer wide write + FFN wide read + RMSNorm
        launch_wide_res_write_and_dual_read_rmsnorm(
            d_streams_, d_sublayer_y_, nullptr,
            bw.attn_conn.write_logit, bw.attn_conn.retention_logit, cfg_.wide_max_forget,
            bw.ffn_conn.read_logit, bw.ffn_conn.norm_w, d_ffn_in_,
            nullptr, nullptr, nullptr,
            M, H, R_RES, cfg_.norm_eps, stream_);
        if (prof_chunk_active_) prof_mark(kProfNorms);
    }

    if (spec.ffn_type == FfnType::Dense) {
        const bool has_dense_w1_lora = runtime_lora_slot_active(bw.lora_slot_dense_w1);
        const bool has_dense_w2_lora = runtime_lora_slot_active(bw.lora_slot_dense_w2);
        const bool has_dense_lora = has_dense_w1_lora || has_dense_w2_lora;
        const size_t ffn_sc_avail = kv_prefetch_active_
            ? kv_prefetch_safe_bottom_
            : (scratch_bf16_elems_ * sizeof(__nv_bfloat16));
        if (dense_try_k3) {
            const bool k3_nofuse_ok =
                !has_dense_lora && bw.dense_w2.is_exl3 &&
                opus_k3_ffn_pair_ok(bw.dense_w1.exl3, bw.dense_w2.exl3);
            const bool k3_dual_ok =
                has_dense_lora && (d_scratch_bf16_ != nullptr) && (x_rot_bytes_m + 4096ULL <= ffn_sc_avail);
            const bool k3_read_done =
                (k3_nofuse_ok || k3_dual_ok) &&
                try_launch_opus_k3_write_read(
                    d_streams_, d_sublayer_y_,
                    bw.attn_conn.write_logit, bw.attn_conn.retention_logit, cfg_.wide_max_forget,
                    bw.ffn_conn.read_logit, bw.ffn_conn.norm_w, bw.dense_w1.exl3.suh,
                    k3_nofuse_ok ? reinterpret_cast<half*>(d_ffn_in_) : reinterpret_cast<half*>(d_scratch_bf16_),
                    has_dense_w1_lora ? d_ffn_in_ : nullptr,
                    M, H, R_RES, cfg_.norm_eps, stream_);
            if (!k3_read_done) {
                launch_wide_res_write_fast(
                    d_streams_, d_sublayer_y_, nullptr,
                    bw.attn_conn.write_logit, bw.attn_conn.retention_logit, cfg_.wide_max_forget,
                    M, H, R_RES, stream_);
            }
            const bool use_k3_dense_nofuse =
                k3_nofuse_ok &&
                (k3_read_done || try_launch_opus_k3_wide_res_wht128(
                    d_streams_, bw.ffn_conn.read_logit, bw.ffn_conn.norm_w,
                    bw.dense_w1.exl3.suh, reinterpret_cast<half*>(d_ffn_in_), /*x_norm_out=*/nullptr,
                    M, H, R_RES, cfg_.norm_eps, stream_));
            if (use_k3_dense_nofuse) {
                if (prof_chunk_active_) prof_mark(kProfNorms);
                launch_exl3_shexp_from_prerotated(
                    reinterpret_cast<const half*>(d_ffn_in_),
                    bw.dense_w1.exl3, bw.dense_w2.exl3, d_sublayer_y_, M,
                    cfg_.squared_relu_tanh_clamp_scale, d_scratch_bf16_, d_ffn_inter_, ffn_sc_avail, stream_);
                if (prof_chunk_active_) prof_mark(kProfDense);
                emit_block_final_wr(d_sublayer_y_, nullptr, bw.ffn_conn);
                if (prof_chunk_active_) prof_mark(kProfNorms);
                return;
            }
            half* k3_x_rot = reinterpret_cast<half*>(d_scratch_bf16_);
            const bool use_k3_dense_dual =
                k3_dual_ok &&
                (k3_read_done || try_launch_opus_k3_wide_res_wht128(
                    d_streams_, bw.ffn_conn.read_logit, bw.ffn_conn.norm_w,
                    bw.dense_w1.exl3.suh, k3_x_rot, has_dense_w1_lora ? d_ffn_in_ : nullptr,
                    M, H, R_RES, cfg_.norm_eps, stream_));
            if (!use_k3_dense_dual) {
                launch_wide_res_read_rmsnorm(
                    d_streams_, bw.ffn_conn.read_logit, bw.ffn_conn.norm_w,
                    d_ffn_in_, M, H, R_RES, cfg_.norm_eps, stream_);
            }
            if (prof_chunk_active_) prof_mark(kProfNorms);
            if (use_k3_dense_dual) {
                launch_exl3_from_prerotated_w(
                    k3_x_rot,
                    reinterpret_cast<uint8_t*>(d_scratch_bf16_) + x_rot_bytes_m,
                    ffn_sc_avail - x_rot_bytes_m,
                    bw.dense_w1.exl3, d_ffn_inter_, M, stream_);
                if (!try_lora_relu2_wht_w2(
                        bw.lora_slot_dense_w1, bw.lora_slot_dense_w2, bw.dense_w2,
                        d_ffn_in_, d_ffn_inter_, d_sublayer_y_, M, H, cfg_.hidden_dim,
                        ffn_sc_avail, /*lora_tmp_in_scratch=*/false)) {
                    apply_runtime_lora_clamped_relu2_if_targeted(
                        bw.lora_slot_dense_w1, d_ffn_in_, d_ffn_inter_, M, H, cfg_.hidden_dim,
                        cfg_.squared_relu_tanh_clamp_scale);
                    launch_linear(bw.dense_w2, d_ffn_inter_, d_sublayer_y_, M, false, d_scratch_bf16_, cublas_, stream_);
                }
                apply_runtime_lora_if_targeted(bw.lora_slot_dense_w2, d_ffn_inter_, d_sublayer_y_, M, cfg_.hidden_dim, H);
                if (prof_chunk_active_) prof_mark(kProfDense);
                emit_block_final_wr(d_sublayer_y_, nullptr, bw.ffn_conn);
                if (prof_chunk_active_) prof_mark(kProfNorms);
                return;
            }
        }
        if (bw.dense_w1.is_exl3 && bw.dense_w2.is_exl3 && !has_dense_lora) {
            launch_exl3_ffn_clamped_relu2(
                bw.dense_w1.exl3, bw.dense_w2.exl3, d_ffn_in_, d_sublayer_y_, M,
                cfg_.squared_relu_tanh_clamp_scale, d_scratch_bf16_, stream_, -1, d_ffn_inter_, ffn_sc_avail);
        } else {
            launch_linear(bw.dense_w1, d_ffn_in_, d_ffn_inter_, M, false, d_scratch_bf16_, cublas_, stream_);
            if (!try_lora_relu2_wht_w2(
                    bw.lora_slot_dense_w1, bw.lora_slot_dense_w2, bw.dense_w2,
                    d_ffn_in_, d_ffn_inter_, d_sublayer_y_, M, H, cfg_.hidden_dim,
                    ffn_sc_avail, /*lora_tmp_in_scratch=*/false)) {
                apply_runtime_lora_clamped_relu2_if_targeted(
                    bw.lora_slot_dense_w1, d_ffn_in_, d_ffn_inter_, M, H, cfg_.hidden_dim,
                    cfg_.squared_relu_tanh_clamp_scale);
                launch_linear(bw.dense_w2, d_ffn_inter_, d_sublayer_y_, M, false, d_scratch_bf16_, cublas_, stream_);
            }
            apply_runtime_lora_if_targeted(bw.lora_slot_dense_w2, d_ffn_inter_, d_sublayer_y_, M, cfg_.hidden_dim, H);
        }
        if (prof_chunk_active_) prof_mark(kProfDense);
        emit_block_final_wr(d_sublayer_y_, nullptr, bw.ffn_conn);
        if (prof_chunk_active_) prof_mark(kProfNorms);
        return;
    }

    // Shortcut-MoE Shared Expert + Routed MoE + Epilogue + Fused Next Read (with fused Decensor on hotspots)
    const bool has_shexp_lora =
        runtime_lora_slot_active(bw.lora_slot_shexp_w1) ||
        runtime_lora_slot_active(bw.lora_slot_shexp_w2);
    const int mo = spec.moe_ordinal;
    const bool has_shexp_events =
        (mo >= 0) &&
        (static_cast<size_t>(mo) < ev_shexp_fork_.size()) &&
        (static_cast<size_t>(mo) < ev_shexp_join_.size()) &&
        ev_shexp_fork_[size_t(mo)] != nullptr &&
        ev_shexp_join_[size_t(mo)] != nullptr;
    const bool use_shexp_dag =
        moe_shexp_parallel_dag_ && shexp_stream_ != nullptr &&
        has_shexp_events &&
        d_shexp_scratch_bf16_ != nullptr && d_shexp_routed_out_ != nullptr &&
        M <= verify_buf_rows_ && !prof_chunk_active_ && !kv_prefetch_active_ &&
        bw.shexp_w1.is_exl3 && bw.shexp_w2.is_exl3 &&
        moe_pool_.is_exl3_mode() &&
        (!has_shexp_lora || (d_shexp_lora_tmp_ != nullptr && shexp_lora_tmp_rank_ >= runtime_lora_max_rank_));
    if (use_shexp_dag) {
        cudaEvent_t ev_fork = ev_shexp_fork_[size_t(mo)];
        cudaEvent_t ev_join = ev_shexp_join_[size_t(mo)];
        HF_CUDA_CHECK(cudaEventRecord(ev_fork, stream_));
        HF_CUDA_CHECK(cudaStreamWaitEvent(shexp_stream_, ev_fork, 0));
        if (!has_shexp_lora) {
            launch_exl3_ffn_clamped_relu2(
                bw.shexp_w1.exl3, bw.shexp_w2.exl3, d_ffn_in_, d_shexp_out_, M,
                cfg_.squared_relu_tanh_clamp_scale, d_shexp_scratch_bf16_, shexp_stream_, -1,
                d_shexp_inter_, shexp_scratch_bf16_elems_ * sizeof(__nv_bfloat16));
        } else {
            launch_linear(bw.shexp_w1, d_ffn_in_, d_shexp_inter_, M, false, d_shexp_scratch_bf16_, nullptr, shexp_stream_);
            apply_runtime_lora_clamped_relu2_if_targeted(
                bw.lora_slot_shexp_w1, d_ffn_in_, d_shexp_inter_, M, H, sh_ff,
                cfg_.squared_relu_tanh_clamp_scale, shexp_stream_, d_shexp_lora_tmp_);
            launch_linear(bw.shexp_w2, d_shexp_inter_, d_shexp_out_, M, false, d_shexp_scratch_bf16_, nullptr, shexp_stream_);
            apply_runtime_lora_if_targeted_stream(
                bw.lora_slot_shexp_w2, d_shexp_inter_, d_shexp_out_, M, sh_ff, H, shexp_stream_, d_shexp_lora_tmp_);
        }
        HF_CUDA_CHECK(cudaEventRecord(ev_join, shexp_stream_));

        moe_pool_.finish_layer(spec.moe_ordinal, d_moe_in_, d_moe_out_, M, /*add_to_y=*/false,
                               d_scratch_bf16_, nullptr, cublas_, stream_, save_spec_hist);
        launch_rmsnorm_f32(d_moe_out_, bw.routed_norm, d_moe_out_, M, cfg_.moe_latent_dim, cfg_.norm_eps, stream_);
        // Write into d_shexp_routed_out_ (never d_routed_out_ == d_ffn_in_, which shexp_stream_ reads!).
        launch_linear(bw.routed_up, d_moe_out_, d_shexp_routed_out_, M, false, d_scratch_bf16_, cublas_, stream_);
        apply_runtime_lora_if_targeted(bw.lora_slot_routed_up, d_moe_out_, d_shexp_routed_out_, M, cfg_.moe_latent_dim, H);

        HF_CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_join, 0));
        emit_block_final_wr(d_shexp_out_, d_shexp_routed_out_, bw.ffn_conn);
        return;
    }

    if (bw.shexp_w1.is_exl3 && bw.shexp_w2.is_exl3 && !has_shexp_lora) {
        const size_t ffn_sc_avail = kv_prefetch_active_
            ? kv_prefetch_safe_bottom_
            : (scratch_bf16_elems_ * sizeof(__nv_bfloat16));
        launch_exl3_ffn_clamped_relu2(
            bw.shexp_w1.exl3, bw.shexp_w2.exl3, d_ffn_in_, d_shexp_out_, M,
            cfg_.squared_relu_tanh_clamp_scale, d_scratch_bf16_, stream_, -1, d_shexp_inter_, ffn_sc_avail);
    } else {
        launch_linear(bw.shexp_w1, d_ffn_in_, d_shexp_inter_, M, false, d_scratch_bf16_, cublas_, stream_);
        if (!try_lora_relu2_wht_w2(
                bw.lora_slot_shexp_w1, bw.lora_slot_shexp_w2, bw.shexp_w2,
                d_ffn_in_, d_shexp_inter_, d_shexp_out_, M, H, sh_ff,
                kv_prefetch_active_ ? kv_prefetch_safe_bottom_ : scratch_bf16_elems_ * sizeof(__nv_bfloat16),
                /*lora_tmp_in_scratch=*/false)) {
            apply_runtime_lora_clamped_relu2_if_targeted(
                bw.lora_slot_shexp_w1, d_ffn_in_, d_shexp_inter_, M, H, sh_ff,
                cfg_.squared_relu_tanh_clamp_scale);
            launch_linear(bw.shexp_w2, d_shexp_inter_, d_shexp_out_, M, false, d_scratch_bf16_, cublas_, stream_);
        }
        apply_runtime_lora_if_targeted(bw.lora_slot_shexp_w2, d_shexp_inter_, d_shexp_out_, M, sh_ff, H);
    }
    if (prof_chunk_active_) prof_mark(kProfDense);

    if (kv_prefetch_active_ && moe_prefill_scratch_high_water(bw, M) > kv_prefetch_safe_bottom_) {
        wait_clear_kv_prefetch();
    }
    moe_pool_.finish_layer(spec.moe_ordinal, d_moe_in_, d_moe_out_, M, /*add_to_y=*/false,
                           d_scratch_bf16_, nullptr, cublas_, stream_, save_spec_hist);
    if (prof_chunk_active_) prof_mark(kProfMoe);

    launch_rmsnorm_f32(d_moe_out_, bw.routed_norm, d_moe_out_, M, cfg_.moe_latent_dim, cfg_.norm_eps, stream_);
    if (prof_chunk_active_) prof_mark(kProfNorms);
    launch_linear(bw.routed_up, d_moe_out_, d_routed_out_, M, false, d_scratch_bf16_, cublas_, stream_);
    apply_runtime_lora_if_targeted(bw.lora_slot_routed_up, d_moe_out_, d_routed_out_, M, cfg_.moe_latent_dim, H);
    if (prof_chunk_active_) prof_mark(kProfDense);

    emit_block_final_wr(d_shexp_out_, d_routed_out_, bw.ffn_conn);
    if (prof_chunk_active_) prof_mark(kProfNorms);
}

void NemoChonkEngine::run_block_superbatch(
    int b, int M_wide, int S, int past_len, int next_dsa_qo)
{
    const auto& bw = blocks_[b];
    const auto& spec = bw.spec;
    const int H = cfg_.dim;
    const int R_RES = cfg_.num_residuals;
    const int sh_ff = cfg_.moe_num_shared_experts * cfg_.moe_expert_hidden_dim;
    const int L = cfg_.moe_latent_dim;
    const int K = cfg_.moe_top_k;
    const DecensorBlockDeviceView dec = has_decensor_loaded()
        ? decensor_gpu_.block_device_view(b, decensor_cfg_)
        : DecensorBlockDeviceView{};

    float* const orig_streams = d_streams_;
    const uint8_t* const orig_lora_flags = active_lora_row_think_flags_;
    const uint8_t* const orig_lora_host_flags = active_lora_row_phase_host_;
    const bool orig_lora_active = lora_batch_active_;
    struct StreamsRestore {
        float*& ref;
        float* saved;
        const uint8_t*& flags_ref;
        const uint8_t* flags_saved;
        const uint8_t*& host_flags_ref;
        const uint8_t* host_flags_saved;
        bool& active_ref;
        bool active_saved;
        ~StreamsRestore() {
            ref = saved;
            flags_ref = flags_saved;
            host_flags_ref = host_flags_saved;
            active_ref = active_saved;
        }
    } restore_guard{
        d_streams_, orig_streams,
        active_lora_row_think_flags_, orig_lora_flags,
        active_lora_row_phase_host_, orig_lora_host_flags,
        lora_batch_active_, orig_lora_active};
    auto update_microbatch_lora_active = [&](int off, int cm) {
        if (!has_runtime_lora_ || !orig_lora_active || active_runtime_lora_idx_ == 0 || !orig_lora_host_flags) {
            lora_batch_active_ = false;
            return;
        }
        const uint8_t gate_mask = lora_phase_gate_bitmask(active_runtime_lora_phase_gate_);
        if (gate_mask == 0x7u) {
            lora_batch_active_ = true;
            return;
        }
        for (int m = 0; m < cm; ++m) {
            const uint8_t p = orig_lora_host_flags[off + m];
            if (((1u << (p <= 2u ? p : 2u)) & gate_mask) != 0u) {
                lora_batch_active_ = true;
                return;
            }
        }
        lora_batch_active_ = false;
    };

    if (spec.ffn_type != FfnType::Moe) {
        // Non-MoE (GDP/DSA + Dense/None): process causal micro-batches of S while threading cross-layer KV prefetch.
        for (int off = 0; off < M_wide; off += S) {
            const int cm = std::min(S, M_wide - off);
            const bool is_first = (off == 0);
            const bool is_last  = (off + cm >= M_wide);
            d_streams_ = orig_streams + size_t(off) * size_t(R_RES * H);
            active_lora_row_think_flags_ = orig_lora_flags ? (orig_lora_flags + off) : nullptr;
            update_microbatch_lora_active(off, cm);

            launch_wide_res_read_rmsnorm(
                d_streams_, bw.attn_conn.read_logit, bw.attn_conn.norm_w,
                d_mixed_, cm, H, R_RES, cfg_.norm_eps, stream_);
            if (prof_chunk_active_) prof_mark(kProfNorms);

            run_mixer(bw, cm, past_len + off, /*save_spec_hist=*/false,
                      /*dsa_use_dpos=*/false, /*dsa_sparse_mode=*/false,
                      /*dsa_use_hist11=*/false, /*dsa_mqa_splits=*/1,
                      is_last ? next_dsa_qo : -1,
                      is_first, is_last, M_wide);

            if (spec.ffn_type == FfnType::None) {
                if (dec.valid()) {
                    launch_wide_res_write_decensor_and_dual_read_rmsnorm(
                        d_streams_, d_sublayer_y_, nullptr,
                        bw.attn_conn.write_logit, bw.attn_conn.retention_logit, cfg_.wide_max_forget,
                        dec.directions, dec.thresholds, dec.layer_weight, dec.mode_strength,
                        dec.rank, dec.threshold_scale,
                        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                        cm, H, R_RES, cfg_.norm_eps, stream_);
                } else {
                    launch_wide_res_write_fast(
                        d_streams_, d_sublayer_y_, nullptr,
                        bw.attn_conn.write_logit, bw.attn_conn.retention_logit, cfg_.wide_max_forget,
                        cm, H, R_RES, stream_);
                }
                if (prof_chunk_active_) prof_mark(kProfNorms);
                continue;
            }

            const bool has_dense_w1_lora = runtime_lora_slot_active(bw.lora_slot_dense_w1);
            const bool has_dense_w2_lora = runtime_lora_slot_active(bw.lora_slot_dense_w2);
            const bool has_dense_lora = has_dense_w1_lora || has_dense_w2_lora;
            const size_t ffn_sc_avail = kv_prefetch_active_
                ? kv_prefetch_safe_bottom_
                : (scratch_bf16_elems_ * sizeof(__nv_bfloat16));
            const size_t x_rot_bytes_cm = ((size_t(cm) * size_t(H) * sizeof(half)) + 255ULL) & ~255ULL;
            const bool dense_try_k3 =
                bw.dense_w1.is_exl3 && opus_k3_weight_ok(bw.dense_w1.exl3, cm, H, R_RES);
            bool dense_k3_done = false;
            if (dense_try_k3) {
                const bool k3_nofuse_ok =
                    !has_dense_lora && bw.dense_w2.is_exl3 &&
                    opus_k3_ffn_pair_ok(bw.dense_w1.exl3, bw.dense_w2.exl3);
                const bool k3_dual_ok =
                    has_dense_lora && (d_scratch_bf16_ != nullptr) && (x_rot_bytes_cm + 4096ULL <= ffn_sc_avail);
                const bool k3_read_done =
                    (k3_nofuse_ok || k3_dual_ok) &&
                    try_launch_opus_k3_write_read(
                        d_streams_, d_sublayer_y_,
                        bw.attn_conn.write_logit, bw.attn_conn.retention_logit, cfg_.wide_max_forget,
                        bw.ffn_conn.read_logit, bw.ffn_conn.norm_w, bw.dense_w1.exl3.suh,
                        k3_nofuse_ok ? reinterpret_cast<half*>(d_ffn_in_) : reinterpret_cast<half*>(d_scratch_bf16_),
                        has_dense_w1_lora ? d_ffn_in_ : nullptr,
                        cm, H, R_RES, cfg_.norm_eps, stream_);
                if (!k3_read_done) {
                    launch_wide_res_write_fast(
                        d_streams_, d_sublayer_y_, nullptr,
                        bw.attn_conn.write_logit, bw.attn_conn.retention_logit, cfg_.wide_max_forget,
                        cm, H, R_RES, stream_);
                }
                const bool use_k3_dense_nofuse =
                    k3_nofuse_ok &&
                    (k3_read_done || try_launch_opus_k3_wide_res_wht128(
                        d_streams_, bw.ffn_conn.read_logit, bw.ffn_conn.norm_w,
                        bw.dense_w1.exl3.suh, reinterpret_cast<half*>(d_ffn_in_), /*x_norm_out=*/nullptr,
                        cm, H, R_RES, cfg_.norm_eps, stream_));
                if (use_k3_dense_nofuse) {
                    if (prof_chunk_active_) prof_mark(kProfNorms);
                    launch_exl3_shexp_from_prerotated(
                        reinterpret_cast<const half*>(d_ffn_in_),
                        bw.dense_w1.exl3, bw.dense_w2.exl3, d_sublayer_y_, cm,
                        cfg_.squared_relu_tanh_clamp_scale, d_scratch_bf16_, d_ffn_inter_, ffn_sc_avail, stream_);
                    dense_k3_done = true;
                } else {
                    half* k3_x_rot = reinterpret_cast<half*>(d_scratch_bf16_);
                    const bool use_k3_dense_dual =
                        k3_dual_ok &&
                        (k3_read_done || try_launch_opus_k3_wide_res_wht128(
                            d_streams_, bw.ffn_conn.read_logit, bw.ffn_conn.norm_w,
                            bw.dense_w1.exl3.suh, k3_x_rot, has_dense_w1_lora ? d_ffn_in_ : nullptr,
                            cm, H, R_RES, cfg_.norm_eps, stream_));
                    if (!use_k3_dense_dual) {
                        launch_wide_res_read_rmsnorm(
                            d_streams_, bw.ffn_conn.read_logit, bw.ffn_conn.norm_w,
                            d_ffn_in_, cm, H, R_RES, cfg_.norm_eps, stream_);
                    }
                    if (prof_chunk_active_) prof_mark(kProfNorms);
                    if (use_k3_dense_dual) {
                        launch_exl3_from_prerotated_w(
                            k3_x_rot,
                            reinterpret_cast<uint8_t*>(d_scratch_bf16_) + x_rot_bytes_cm,
                            ffn_sc_avail - x_rot_bytes_cm,
                            bw.dense_w1.exl3, d_ffn_inter_, cm, stream_);
                        if (!try_lora_relu2_wht_w2(
                                bw.lora_slot_dense_w1, bw.lora_slot_dense_w2, bw.dense_w2,
                                d_ffn_in_, d_ffn_inter_, d_sublayer_y_, cm, H, cfg_.hidden_dim,
                                ffn_sc_avail, /*lora_tmp_in_scratch=*/false)) {
                            apply_runtime_lora_clamped_relu2_if_targeted(
                                bw.lora_slot_dense_w1, d_ffn_in_, d_ffn_inter_, cm, H, cfg_.hidden_dim,
                                cfg_.squared_relu_tanh_clamp_scale);
                            launch_linear(bw.dense_w2, d_ffn_inter_, d_sublayer_y_, cm, false, d_scratch_bf16_, cublas_, stream_);
                        }
                        apply_runtime_lora_if_targeted(bw.lora_slot_dense_w2, d_ffn_inter_, d_sublayer_y_, cm, cfg_.hidden_dim, H);
                        dense_k3_done = true;
                    }
                }
            } else {
                launch_wide_res_write_and_dual_read_rmsnorm(
                    d_streams_, d_sublayer_y_, nullptr,
                    bw.attn_conn.write_logit, bw.attn_conn.retention_logit, cfg_.wide_max_forget,
                    bw.ffn_conn.read_logit, bw.ffn_conn.norm_w, d_ffn_in_,
                    nullptr, nullptr, nullptr,
                    cm, H, R_RES, cfg_.norm_eps, stream_);
                if (prof_chunk_active_) prof_mark(kProfNorms);
            }
            if (!dense_k3_done) {
                if (bw.dense_w1.is_exl3 && bw.dense_w2.is_exl3 && !has_dense_lora) {
                    launch_exl3_ffn_clamped_relu2(
                        bw.dense_w1.exl3, bw.dense_w2.exl3, d_ffn_in_, d_sublayer_y_, cm,
                        cfg_.squared_relu_tanh_clamp_scale, d_scratch_bf16_, stream_, -1, d_ffn_inter_, ffn_sc_avail);
                } else {
                    launch_linear(bw.dense_w1, d_ffn_in_, d_ffn_inter_, cm, false, d_scratch_bf16_, cublas_, stream_);
                    if (!try_lora_relu2_wht_w2(
                            bw.lora_slot_dense_w1, bw.lora_slot_dense_w2, bw.dense_w2,
                            d_ffn_in_, d_ffn_inter_, d_sublayer_y_, cm, H, cfg_.hidden_dim,
                            ffn_sc_avail, /*lora_tmp_in_scratch=*/false)) {
                        apply_runtime_lora_clamped_relu2_if_targeted(
                            bw.lora_slot_dense_w1, d_ffn_in_, d_ffn_inter_, cm, H, cfg_.hidden_dim,
                            cfg_.squared_relu_tanh_clamp_scale);
                        launch_linear(bw.dense_w2, d_ffn_inter_, d_sublayer_y_, cm, false, d_scratch_bf16_, cublas_, stream_);
                    }
                    apply_runtime_lora_if_targeted(bw.lora_slot_dense_w2, d_ffn_inter_, d_sublayer_y_, cm, cfg_.hidden_dim, H);
                }
            }
            if (prof_chunk_active_) prof_mark(kProfDense);

            if (dec.valid()) {
                launch_wide_res_write_decensor_and_dual_read_rmsnorm(
                    d_streams_, d_sublayer_y_, nullptr,
                    bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit, cfg_.wide_max_forget,
                    dec.directions, dec.thresholds, dec.layer_weight, dec.mode_strength,
                    dec.rank, dec.threshold_scale,
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    cm, H, R_RES, cfg_.norm_eps, stream_);
            } else {
                launch_wide_res_write_fast(
                    d_streams_, d_sublayer_y_, nullptr,
                    bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit, cfg_.wide_max_forget,
                    cm, H, R_RES, stream_);
            }
            if (prof_chunk_active_) prof_mark(kProfNorms);
        }
        return;
    }

    // Step 1: Causal micro-batches S -> router/routed_down + mixer + attn_conn write (defer MoE & ShExp).
    for (int off = 0; off < M_wide; off += S) {
        const int cm = std::min(S, M_wide - off);
        const bool is_first = (off == 0);
        const bool is_last  = (off + cm >= M_wide);
        d_streams_ = orig_streams + size_t(off) * size_t(R_RES * H);
        active_lora_row_think_flags_ = orig_lora_flags ? (orig_lora_flags + off) : nullptr;
        update_microbatch_lora_active(off, cm);

        const size_t step1_sc_avail = kv_prefetch_active_
            ? kv_prefetch_safe_bottom_
            : (scratch_bf16_elems_ * sizeof(__nv_bfloat16));
        const size_t x_rot_bytes_cm = ((size_t(cm) * size_t(H) * sizeof(half)) + 255ULL) & ~255ULL;
        const bool rd_gate_fused_exl3 =
            bw.routed_down.is_exl3 && bw.gate.is_exl3 &&
            bw.routed_down.cols == bw.gate.cols &&
            (bw.routed_down.rows % 128 == 0) && (bw.gate.rows % 128 == 0);
        bool rd_k3_done = false;
        if (!rd_gate_fused_exl3 && bw.routed_down.is_exl3 &&
            opus_k3_weight_ok(bw.routed_down.exl3, cm, H, R_RES) &&
            d_scratch_bf16_ != nullptr && x_rot_bytes_cm + 4096ULL <= step1_sc_avail) {
            rd_k3_done = try_launch_opus_k3_dual_read(
                d_streams_, bw.attn_conn.read_logit, bw.attn_conn.norm_w, d_mixed_,
                bw.shortcut_read_logit, bw.shortcut_norm_w, bw.routed_down.exl3.suh,
                reinterpret_cast<half*>(d_scratch_bf16_), d_sc_in_,
                cm, H, R_RES, cfg_.norm_eps, stream_);
            if (!rd_k3_done) {
                launch_wide_res_read_rmsnorm(
                    d_streams_, bw.attn_conn.read_logit, bw.attn_conn.norm_w,
                    d_mixed_, cm, H, R_RES, cfg_.norm_eps, stream_);
                rd_k3_done = try_launch_opus_k3_wide_res_wht128(
                    d_streams_, bw.shortcut_read_logit, bw.shortcut_norm_w,
                    bw.routed_down.exl3.suh, reinterpret_cast<half*>(d_scratch_bf16_), d_sc_in_,
                    cm, H, R_RES, cfg_.norm_eps, stream_);
                if (!rd_k3_done) {
                    launch_wide_res_read_rmsnorm(
                        d_streams_, bw.shortcut_read_logit, bw.shortcut_norm_w,
                        d_sc_in_, cm, H, R_RES, cfg_.norm_eps, stream_);
                }
            }
        } else {
            launch_wide_res_dual_read_rmsnorm_local(
                d_streams_,
                bw.attn_conn.read_logit, bw.attn_conn.norm_w, d_mixed_,
                bw.shortcut_read_logit, bw.shortcut_norm_w, d_sc_in_,
                cm, H, R_RES, cfg_.norm_eps, stream_);
        }
        if (prof_chunk_active_) prof_mark(kProfNorms);

        float* moe_in_sl = d_moe_in_ + size_t(off) * size_t(L);
        int32_t* topk_ids_sl = d_topk_ids_ + size_t(off) * size_t(K);
        float* topk_w_sl = d_topk_weights_ + size_t(off) * size_t(K);
        // NOTE (R10-1 P2 audit): Keep `% 128 == 0` guard! Callees in gemm_trellis_prefill.cu:3088/3172/3629
        // and moe_trellis_verify.cu:1463 truncate `out_features >> 7`, so REAP-352 (352 % 128 == 96) would
        // silently drop rows 256..351 if relaxed before exl3_sm86 adds % 32 tail support.
        if (rd_gate_fused_exl3) {
            const hf::Exl3Linear* ws[2] = {&bw.routed_down.exl3, &bw.gate.exl3};
            float* ys[2] = {moe_in_sl, d_router_logits_};
            launch_exl3_matrix_linear_multi(ws, ys, 2, d_sc_in_, cm, d_scratch_bf16_, stream_);
        } else if (rd_k3_done) {
            launch_exl3_from_prerotated_w(
                reinterpret_cast<const half*>(d_scratch_bf16_),
                reinterpret_cast<uint8_t*>(d_scratch_bf16_) + x_rot_bytes_cm,
                step1_sc_avail - x_rot_bytes_cm,
                bw.routed_down.exl3, moe_in_sl, cm, stream_);
            launch_linear(bw.gate, d_sc_in_, d_router_logits_, cm, false, d_scratch_bf16_, cublas_, stream_);
        } else {
            launch_linear(bw.routed_down, d_sc_in_, moe_in_sl, cm, false, d_scratch_bf16_, cublas_, stream_);
            launch_linear(bw.gate, d_sc_in_, d_router_logits_, cm, false, d_scratch_bf16_, cublas_, stream_);
        }
        apply_runtime_lora_if_targeted(bw.lora_slot_routed_down, d_sc_in_, moe_in_sl, cm, H, L);
        if (prof_chunk_active_) prof_mark(kProfDense);

        launch_nemochonk_router_topk(
            d_router_logits_, bw.router_biases, cfg_.moe_bias_on_logits, cfg_.moe_routed_scale,
            topk_ids_sl, topk_w_sl, cm, bw.num_experts, K, stream_);
        ++shortcut_overlaps_;
        if (prof_chunk_active_) prof_mark(kProfMoe);

        run_mixer(bw, cm, past_len + off, /*save_spec_hist=*/false,
                  /*dsa_use_dpos=*/false, /*dsa_sparse_mode=*/false,
                  /*dsa_use_hist11=*/false, /*dsa_mqa_splits=*/1,
                  is_last ? next_dsa_qo : -1,
                  is_first, is_last, M_wide);

        launch_wide_res_write_fast(
            d_streams_, d_sublayer_y_, nullptr,
            bw.attn_conn.write_logit, bw.attn_conn.retention_logit, cfg_.wide_max_forget,
            cm, H, R_RES, stream_);
        if (prof_chunk_active_) prof_mark(kProfNorms);
    }

    // Step 2: Single wide MoE pass across ALL M_wide tokens (1x expert weight read per 1024 tokens!).
    // Keep the cross-layer KV prefetch only if this layer's MoE workspace ends below the staged KV.
    // NEFON_DISABLE_SUPERBATCH_KV_PREFETCH_FIX=1 always drops it here.
    if (kv_prefetch_active_ &&
        ((disable_sb_kv_prefetch_fix_ && M_wide > max_chunk_) ||
         moe_prefill_scratch_high_water(bw, M_wide) > kv_prefetch_safe_bottom_)) {
        wait_clear_kv_prefetch();
    }
    moe_pool_.begin_route_async(spec.moe_ordinal, d_topk_ids_, d_topk_weights_, M_wide, stream_, d_moe_in_, false);
    moe_pool_.finish_layer(spec.moe_ordinal, d_moe_in_, d_moe_out_, M_wide, /*add_to_y=*/false,
                           d_scratch_bf16_, nullptr, cublas_, stream_, false);
    if (prof_chunk_active_) prof_mark(kProfMoe);

    // Step 3: Single routed_norm across M_wide.
    launch_rmsnorm_f32(d_moe_out_, bw.routed_norm, d_moe_out_, M_wide, L, cfg_.norm_eps, stream_);
    if (prof_chunk_active_) prof_mark(kProfNorms);

    // Step 4: Hoist ffn_read + shexp_w1/w2 + routed_up + final wide_res write to 1x M_wide
    // (PF-1 GO #2): eliminates Split-K=3 on shexp_w1, Split-K=2 on shexp_w2 & routed_up,
    // saving 2,016 MiB partial HBM + 483 MiB weight reads + 140 launches per 1K tokens on Core v6
    // with +0.00 MiB extra VRAM by reusing d_shared_big_ (completely dead after Step 2!).
    // Opt-out: NEFON_SHEXP_HOIST=0 (falls back to legacy 2xS microbatch loop for A/B).
    // Conservative check over full M_wide across slot0, slot1, AND slot2
    // (do not rely on last microbatch's lora_batch_active_ or require slot2 to be active).
    lora_batch_active_ = (has_runtime_lora_ && orig_lora_active && active_runtime_lora_idx_ > 0);
    const bool has_shexp_lora_wide =
        runtime_lora_slot_active(bw.lora_slot_shexp_w1) ||
        runtime_lora_slot_active(bw.lora_slot_shexp_w2);
    const bool has_routed_up_lora_wide =
        runtime_lora_slot_active(bw.lora_slot_routed_up);
    const bool has_any_shexp_lora = has_shexp_lora_wide || has_routed_up_lora_wide;
    lora_batch_active_ = orig_lora_active;
    const size_t wide_h_bytes = ((size_t(M_wide) * size_t(H) * sizeof(float)) + 255ULL) & ~255ULL;
    const size_t wide_sh_bytes = ((size_t(M_wide) * size_t(sh_ff) * sizeof(float)) + 255ULL) & ~255ULL;
    const size_t shared_big_bytes = shared_big_elems_ * sizeof(float);
    const bool hoist_fits_unfused =
        (d_shared_big_ != nullptr) &&
        (wide_h_bytes + std::max(wide_h_bytes, wide_sh_bytes) <= shared_big_bytes);
    const size_t step4_sc_avail = kv_prefetch_active_
        ? kv_prefetch_safe_bottom_
        : (scratch_bf16_elems_ * sizeof(__nv_bfloat16));
    const size_t wide_lora_tmp_bytes =
        has_any_shexp_lora
            ? (3ULL * size_t(M_wide) * size_t(std::max(0, runtime_lora_max_rank_)) * sizeof(float))
            : 0ULL;
    const bool hoist_lora_ok =
        !has_any_shexp_lora ||
        ((d_scratch_bf16_ != nullptr) &&
         (runtime_lora_max_rank_ > 0) &&
         (wide_lora_tmp_bytes <= step4_sc_avail) &&
         (orig_lora_flags == nullptr || M_wide <= lora_row_think_cap_));
    const bool can_hoist_shexp =
        shexp_hoist_ && hoist_lora_ok && (M_wide > S) &&
        bw.shexp_w1.is_exl3 && bw.shexp_w2.is_exl3 &&
        bw.routed_up.is_exl3 &&
        hoist_fits_unfused &&
        (!kv_prefetch_active_ || step4_sc_avail >= (48ULL << 20));
    if (can_hoist_shexp) {
        // Lifetime-disjoint layout inside d_shared_big_ (24 MiB fused / 28 MiB unfused <= 33 MiB on Core v6):
        //   No shexp_w1/w2 LoRA:
        //     [0, wide_h_bytes)                             = ffn_in_wide (Step 4a), then routed_out_wide (Step 4c)
        //     [wide_h_bytes, wide_h_bytes + wide_sh_bytes)  = shexp_inter_wide (unfused fallback only)
        //     [wide_h_bytes, 2 * wide_h_bytes)              = shexp_out_wide (Step 4b output, kept alive for Step 4d)
        //   With shexp_w1/w2 LoRA (zero aliasing across FP32 shexp_inter_wide, shexp_out_wide, routed_out_wide):
        //     [0, wide_h_bytes)                             = ffn_in_wide (Step 4a), then shexp_out_wide (Step 4b)
        //     [wide_h_bytes, wide_h_bytes + wide_sh_bytes)  = shexp_inter_wide (Step 4a+4b), then routed_out_wide (Step 4c)
        float* ffn_in_wide      = d_shared_big_;
        float* shexp_inter_wide = d_shared_big_ + (wide_h_bytes / sizeof(float));
        float* shexp_out_wide   = has_shexp_lora_wide ? ffn_in_wide : shexp_inter_wide;
        float* routed_out_wide  = has_shexp_lora_wide ? shexp_inter_wide : ffn_in_wide;
        float* const wide_lora_tmp =
            has_any_shexp_lora ? reinterpret_cast<float*>(d_scratch_bf16_) : nullptr;

        d_streams_ = orig_streams;
        active_lora_row_think_flags_ = orig_lora_flags;
        update_microbatch_lora_active(0, M_wide);
        if (!has_shexp_lora_wide) {
            half* x_rot_wide = reinterpret_cast<half*>(d_shared_big_);
            // Decensor only applies to the final WRITE, never the FFN READ, so K3 runs with --decensor.
            const bool k3_hoist_ok =
                (bw.shexp_w1.exl3.in_features & 127) == 0 && (bw.shexp_w1.exl3.out_features & 127) == 0 &&
                (bw.shexp_w2.exl3.in_features == bw.shexp_w1.exl3.out_features) &&
                (bw.shexp_w2.exl3.out_features & 127) == 0 &&
                bw.shexp_w1.exl3.suh != nullptr && bw.shexp_w1.exl3.svh != nullptr &&
                bw.shexp_w2.exl3.suh != nullptr && bw.shexp_w2.exl3.svh != nullptr &&
                try_launch_opus_k3_wide_res_wht128(
                    orig_streams, bw.ffn_conn.read_logit, bw.ffn_conn.norm_w,
                    bw.shexp_w1.exl3.suh, x_rot_wide, /*x_norm_out=*/nullptr,
                    M_wide, H, R_RES, cfg_.norm_eps, stream_);
            if (k3_hoist_ok) {
                if (prof_chunk_active_) prof_mark(kProfNorms);
                launch_exl3_shexp_from_prerotated(
                    x_rot_wide, bw.shexp_w1.exl3, bw.shexp_w2.exl3, shexp_out_wide, M_wide,
                    cfg_.squared_relu_tanh_clamp_scale, d_scratch_bf16_,
                    shexp_inter_wide, step4_sc_avail, stream_);
            } else {
                launch_wide_res_read_rmsnorm(
                    orig_streams, bw.ffn_conn.read_logit, bw.ffn_conn.norm_w,
                    ffn_in_wide, M_wide, H, R_RES, cfg_.norm_eps, stream_);
                if (prof_chunk_active_) prof_mark(kProfNorms);

                launch_exl3_ffn_clamped_relu2(
                    bw.shexp_w1.exl3, bw.shexp_w2.exl3, ffn_in_wide, shexp_out_wide, M_wide,
                    cfg_.squared_relu_tanh_clamp_scale, d_scratch_bf16_, stream_, -1,
                    shexp_inter_wide, step4_sc_avail);
            }
        } else {
            // W18-4B: Hoisted 3-LoRA path over M_wide using dual-output K3 + d_scratch_bf16_ wide_lora_tmp.
            const bool w1_exl3_ok =
                (bw.shexp_w1.exl3.suh != nullptr) &&
                (bw.shexp_w1.exl3.in_features & 127) == 0 && (bw.shexp_w1.exl3.out_features & 127) == 0;
            const size_t x_rot_bytes_wide = ((size_t(M_wide) * size_t(H) * sizeof(half)) + 255ULL) & ~255ULL;
            half* k3_x_rot = reinterpret_cast<half*>(d_scratch_bf16_);
            const bool use_k3_dual =
                w1_exl3_ok && (d_scratch_bf16_ != nullptr) &&
                (x_rot_bytes_wide + 4096ULL <= step4_sc_avail) &&
                try_launch_opus_k3_wide_res_wht128(
                    orig_streams, bw.ffn_conn.read_logit, bw.ffn_conn.norm_w,
                    bw.shexp_w1.exl3.suh, k3_x_rot, ffn_in_wide,
                    M_wide, H, R_RES, cfg_.norm_eps, stream_);
            if (!use_k3_dual) {
                launch_wide_res_read_rmsnorm(
                    orig_streams, bw.ffn_conn.read_logit, bw.ffn_conn.norm_w,
                    ffn_in_wide, M_wide, H, R_RES, cfg_.norm_eps, stream_);
            }
            if (prof_chunk_active_) prof_mark(kProfNorms);

            if (use_k3_dual) {
                void* w1_rest = static_cast<void*>(reinterpret_cast<uint8_t*>(d_scratch_bf16_) + x_rot_bytes_wide);
                launch_exl3_from_prerotated_w(
                    k3_x_rot, w1_rest, step4_sc_avail - x_rot_bytes_wide,
                    bw.shexp_w1.exl3, shexp_inter_wide, M_wide, stream_);
            } else {
                launch_linear(bw.shexp_w1, ffn_in_wide, shexp_inter_wide, M_wide, false, d_scratch_bf16_, cublas_, stream_);
            }
            if (!try_lora_relu2_wht_w2(
                    bw.lora_slot_shexp_w1, bw.lora_slot_shexp_w2, bw.shexp_w2,
                    ffn_in_wide, shexp_inter_wide, shexp_out_wide, M_wide, H, sh_ff,
                    step4_sc_avail, /*lora_tmp_in_scratch=*/true)) {
                apply_runtime_lora_clamped_relu2_if_targeted(
                    bw.lora_slot_shexp_w1, ffn_in_wide, shexp_inter_wide, M_wide, H, sh_ff,
                    cfg_.squared_relu_tanh_clamp_scale, stream_, wide_lora_tmp);
                launch_linear(bw.shexp_w2, shexp_inter_wide, shexp_out_wide, M_wide, false, d_scratch_bf16_, cublas_, stream_);
            }
            apply_runtime_lora_if_targeted_stream(
                bw.lora_slot_shexp_w2, shexp_inter_wide, shexp_out_wide, M_wide, sh_ff, H, stream_, wide_lora_tmp);
        }
        launch_linear(bw.routed_up, d_moe_out_, routed_out_wide, M_wide, false, d_scratch_bf16_, cublas_, stream_);
        if (has_routed_up_lora_wide) {
            apply_runtime_lora_if_targeted_stream(
                bw.lora_slot_routed_up, d_moe_out_, routed_out_wide, M_wide, L, H, stream_, wide_lora_tmp);
        }
        if (prof_chunk_active_) prof_mark(kProfDense);

        if (dec.valid()) {
            launch_wide_res_write_decensor_and_dual_read_rmsnorm(
                orig_streams, shexp_out_wide, routed_out_wide,
                bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit, cfg_.wide_max_forget,
                dec.directions, dec.thresholds, dec.layer_weight, dec.mode_strength,
                dec.rank, dec.threshold_scale,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                M_wide, H, R_RES, cfg_.norm_eps, stream_);
        } else {
            launch_wide_res_write_fast(
                orig_streams, shexp_out_wide, routed_out_wide,
                bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit, cfg_.wide_max_forget,
                M_wide, H, R_RES, stream_);
        }
        active_lora_row_think_flags_ = orig_lora_flags;
        lora_batch_active_ = orig_lora_active;
        if (prof_chunk_active_) prof_mark(kProfNorms);
        return;
    }

    // Legacy / LoRA / fallback Step 4: Causal micro-batches S -> ffn_read + shexp + routed_up + final wide_res write.
    for (int off = 0; off < M_wide; off += S) {
        const int cm = std::min(S, M_wide - off);
        d_streams_ = orig_streams + size_t(off) * size_t(R_RES * H);
        active_lora_row_think_flags_ = orig_lora_flags ? (orig_lora_flags + off) : nullptr;
        update_microbatch_lora_active(off, cm);
        const bool has_shexp_lora =
            runtime_lora_slot_active(bw.lora_slot_shexp_w1) ||
            runtime_lora_slot_active(bw.lora_slot_shexp_w2);

        const size_t ffn_sc_avail = kv_prefetch_active_
            ? kv_prefetch_safe_bottom_
            : (scratch_bf16_elems_ * sizeof(__nv_bfloat16));
        // Decensor only applies to the final WRITE, never the FFN READ, so K3 runs with --decensor.
        const bool w1_exl3_ok =
            bw.shexp_w1.is_exl3 && bw.shexp_w1.exl3.suh != nullptr &&
            (bw.shexp_w1.exl3.in_features & 127) == 0 && (bw.shexp_w1.exl3.out_features & 127) == 0;
        const size_t x_rot_bytes_cm = ((size_t(cm) * size_t(H) * sizeof(half)) + 255ULL) & ~255ULL;
        const bool use_k3_shexp_nofuse =
            w1_exl3_ok && !has_shexp_lora && bw.shexp_w2.is_exl3 &&
            bw.shexp_w1.exl3.svh != nullptr && bw.shexp_w2.exl3.suh != nullptr &&
            bw.shexp_w2.exl3.svh != nullptr &&
            (bw.shexp_w2.exl3.in_features == bw.shexp_w1.exl3.out_features) &&
            (bw.shexp_w2.exl3.out_features & 127) == 0 &&
            try_launch_opus_k3_wide_res_wht128(
                d_streams_, bw.ffn_conn.read_logit, bw.ffn_conn.norm_w,
                bw.shexp_w1.exl3.suh, reinterpret_cast<half*>(d_ffn_in_), /*x_norm_out=*/nullptr,
                cm, H, R_RES, cfg_.norm_eps, stream_);
        if (use_k3_shexp_nofuse) {
            if (prof_chunk_active_) prof_mark(kProfNorms);
            launch_exl3_shexp_from_prerotated(
                reinterpret_cast<const half*>(d_ffn_in_),
                bw.shexp_w1.exl3, bw.shexp_w2.exl3, d_shexp_out_, cm,
                cfg_.squared_relu_tanh_clamp_scale, d_scratch_bf16_, d_shexp_inter_, ffn_sc_avail, stream_);
        } else {
            // Dual-output K3 (W16-3 hot path when 3-LoRA is active!): produces BOTH FP32 d_ffn_in_
            // (for LoRA Stage 1) AND FP16 x_rot (for shexp_w1.exl3) in ONE launch!
            half* k3_x_rot = reinterpret_cast<half*>(d_scratch_bf16_);
            const bool use_k3_dual =
                w1_exl3_ok && has_shexp_lora && (d_scratch_bf16_ != nullptr) &&
                (x_rot_bytes_cm + 4096ULL <= ffn_sc_avail) &&
                try_launch_opus_k3_wide_res_wht128(
                    d_streams_, bw.ffn_conn.read_logit, bw.ffn_conn.norm_w,
                    bw.shexp_w1.exl3.suh, k3_x_rot, d_ffn_in_,
                    cm, H, R_RES, cfg_.norm_eps, stream_);
            if (!use_k3_dual) {
                launch_wide_res_read_rmsnorm(
                    d_streams_, bw.ffn_conn.read_logit, bw.ffn_conn.norm_w,
                    d_ffn_in_, cm, H, R_RES, cfg_.norm_eps, stream_);
            }
            if (prof_chunk_active_) prof_mark(kProfNorms);

            if (bw.shexp_w1.is_exl3 && bw.shexp_w2.is_exl3 && !has_shexp_lora) {
                launch_exl3_ffn_clamped_relu2(
                    bw.shexp_w1.exl3, bw.shexp_w2.exl3, d_ffn_in_, d_shexp_out_, cm,
                    cfg_.squared_relu_tanh_clamp_scale, d_scratch_bf16_, stream_, -1, d_shexp_inter_, ffn_sc_avail);
            } else {
                if (use_k3_dual) {
                    void* w1_rest = static_cast<void*>(reinterpret_cast<uint8_t*>(d_scratch_bf16_) + x_rot_bytes_cm);
                    const size_t w1_rest_bytes = ffn_sc_avail - x_rot_bytes_cm;
                    const int cm_cublas = engine_exl3_cublas_mode();
                    if (!(cm_cublas > 0 && cm >= 128 &&
                          hf::launch_exl3_linear_prefill_cublas_budget(
                              k3_x_rot, w1_rest, w1_rest_bytes, bw.shexp_w1.exl3,
                              d_shexp_inter_, nullptr, cm, stream_, 0, 128))) {
                        hf::launch_exl3_linear_prerotated(
                            k3_x_rot, w1_rest, bw.shexp_w1.exl3, d_shexp_inter_, nullptr, cm, stream_, -1);
                    }
                } else {
                    launch_linear(bw.shexp_w1, d_ffn_in_, d_shexp_inter_, cm, false, d_scratch_bf16_, cublas_, stream_);
                }
                if (!try_lora_relu2_wht_w2(
                        bw.lora_slot_shexp_w1, bw.lora_slot_shexp_w2, bw.shexp_w2,
                        d_ffn_in_, d_shexp_inter_, d_shexp_out_, cm, H, sh_ff,
                        ffn_sc_avail, /*lora_tmp_in_scratch=*/false)) {
                    apply_runtime_lora_clamped_relu2_if_targeted(
                        bw.lora_slot_shexp_w1, d_ffn_in_, d_shexp_inter_, cm, H, sh_ff,
                        cfg_.squared_relu_tanh_clamp_scale);
                    launch_linear(bw.shexp_w2, d_shexp_inter_, d_shexp_out_, cm, false, d_scratch_bf16_, cublas_, stream_);
                }
                apply_runtime_lora_if_targeted(bw.lora_slot_shexp_w2, d_shexp_inter_, d_shexp_out_, cm, sh_ff, H);
            }
        }
        const float* moe_out_sl = d_moe_out_ + size_t(off) * size_t(L);
        launch_linear(bw.routed_up, moe_out_sl, d_routed_out_, cm, false, d_scratch_bf16_, cublas_, stream_);
        apply_runtime_lora_if_targeted(bw.lora_slot_routed_up, moe_out_sl, d_routed_out_, cm, L, H);
        if (prof_chunk_active_) prof_mark(kProfDense);

        if (dec.valid()) {
            launch_wide_res_write_decensor_and_dual_read_rmsnorm(
                d_streams_, d_shexp_out_, d_routed_out_,
                bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit, cfg_.wide_max_forget,
                dec.directions, dec.thresholds, dec.layer_weight, dec.mode_strength,
                dec.rank, dec.threshold_scale,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                cm, H, R_RES, cfg_.norm_eps, stream_);
        } else {
            launch_wide_res_write_fast(
                d_streams_, d_shexp_out_, d_routed_out_,
                bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit, cfg_.wide_max_forget,
                cm, H, R_RES, stream_);
        }
        if (prof_chunk_active_) prof_mark(kProfNorms);
    }
}

void NemoChonkEngine::forward_prefill_superbatch(
    const int64_t* tokens,
    int M_wide,
    bool compute_logits,
    bool return_logits,
    const std::function<bool()>& cancel_check,
    bool skip_host_sync_if_no_copy,
    int64_t peek_next_tok)
{
    if (M_wide <= 0) return;
    const int past_len = cur_pos_;
    if (past_len + M_wide > max_seq_len_) {
        throw std::runtime_error(
            "NemoChonkEngine: sequence length exceeds max_seq_len (" +
            std::to_string(past_len + M_wide) + " > " + std::to_string(max_seq_len_) + ")");
    }
    last_verify_ingraph_mtp_kv_ = false;
    last_verify_ingraph_greedy_commit_ = false;
    last_verify_ingraph_sampled_commit_ = false;
    dirty_kv_write(past_len, M_wide);

    for (int m = 0; m < M_wide; ++m) history_ids_.push_back(tokens[m]);
    if (has_any_runtime_lora()) {
        stage_runtime_lora_think_flags(tokens, M_wide, /*save_spec_hist=*/false, peek_next_tok);
    }
    if (has_decensor_loaded()) {
        bool next_think = decensor_in_think_;
        for (int m = 0; m < M_wide; ++m) {
            if (think_open_id_ >= 0 && tokens[m] == think_open_id_) next_think = true;
            else if (think_close_id_ >= 0 && tokens[m] == think_close_id_) next_think = false;
        }
        set_decensor_think_mode(next_think);
    }

    const int S = max_chunk_;
    const int H = cfg_.dim;
    const int R_RES = cfg_.num_residuals;
    const int n_blocks = cfg_.num_blocks;
    const bool prof_this_chunk = prefill_profile_enabled_;
    if (prof_this_chunk) prof_start_chunk();

    // Populate d_streams_[0..M_wide-1] in micro-batches of S (1x token-ID ring H2D when mapped!).
    float* const orig_streams = d_streams_;
    if (d_tok_emb_mapped_ != nullptr && !tok_emb_wide_ &&
        d_pf_tok_ids_ != nullptr && M_wide <= pf_tok_ids_cap_) {
        stage_prefill_token_ids(tokens, M_wide);
        for (int off = 0; off < M_wide; off += S) {
            const int cm = std::min(S, M_wide - off);
            launch_embed_lookup_rows(
                d_tok_emb_mapped_, d_pf_tok_ids_ + off, d_mixed_, cm, H, H,
                cfg_.vocab_size, tok_emb_dtype_code_, stream_);
            launch_wide_res_init(
                d_mixed_, orig_streams + size_t(off) * size_t(R_RES * H), cm, H, R_RES, stream_);
        }
    } else {
        for (int off = 0; off < M_wide; off += S) {
            const int cm = std::min(S, M_wide - off);
            d_streams_ = orig_streams + size_t(off) * size_t(R_RES * H);
            lookup_embeddings_to_device(tokens + off, cm, d_mixed_);
        }
        d_streams_ = orig_streams;
    }
    if (prof_this_chunk) prof_mark(kProfOther);

    // Precompute next DSA ordinal per block for cross-layer host-KV prefetch.
    // Opt-in NEFON_PREFILL_CHUNK_GRAPH=1 disables cross-layer KV prefetch on graph-eligible
    // super-batches so kv_prefetch_active_ stays false and contiguous GDP-H3 segments capture/replay
    // (DSA still overlaps H2D host-KV staging with the indexer via kv_stage_stream_).
    static const bool pf_sb_rocb_or_cublas =
        resolve_bool_env("NEFON_MOE_EXL3_ROCB_G8", false) ||
        (resolve_int_env("HF_EXL3_CUBLAS", 0) > 0);
    const bool pf_sb_graph_call =
        prefill_chunk_graph_enabled_ && !prefill_profile_enabled_ && !audit_dumper_.enabled() &&
        !pf_sb_rocb_or_cublas &&
        !(gdp_cder_mode_ == 1 && (past_len + M_wide) > 262144) &&
        (M_wide == moe_super_batch_) && (S == max_chunk_) &&
        (cfg_.num_moe_layers == 0 || moe_pool_.is_trunk_gpu_direct());
    const bool want_cross_pf =
        dsa_kv_cross_prefetch_ && dsa_kv_is_host_ && (dsa_host_stage_opt_ == 0) && !pf_sb_graph_call;
    for (int b = 0; b < n_blocks; ) {
        if ((b & 3) == 0) check_cancelled(cancel_check);
        if (pf_sb_graph_call && blocks_[b].spec.is_gdp) {
            int end_b = b;
            while (end_b < n_blocks && blocks_[end_b].spec.is_gdp) ++end_b;
            if (prefill_chunk_graph_segment_ok(b, end_b, M_wide, past_len)) {
                run_prefill_gdp_segment_graphed(b, end_b, M_wide, S, past_len, /*is_superbatch=*/true);
                b = end_b;
                continue;
            }
        }
        int next_dsa_qo = -1;
        if (want_cross_pf && !blocks_[b].spec.is_gdp) {
            for (int nb = b + 1; nb < n_blocks; ++nb) {
                if (!blocks_[nb].spec.is_gdp) {
                    next_dsa_qo = blocks_[nb].spec.dsa_ordinal;
                    break;
                }
            }
        }
        run_block_superbatch(b, M_wide, S, past_len, next_dsa_qo);
        ++b;
    }
    wait_clear_kv_prefetch();

    set_cur_pos(cur_pos_ + M_wide);
    if (cfg_.num_moe_layers > 0) {
        moe_pool_.record_tokens_processed(static_cast<uint64_t>(M_wide));
    }

    // Final readout + MTP KV populate + d_last_trunk_hidden_ update in micro-batches of S.
    // Skip reading all M_wide tokens when neither MTP KV populate nor last_trunk_hidden needs them.
    int last_cm = 0;
    const bool need_all_final_hidden =
        (has_mtp() && d_mtp_kv_cache_ && d_mtp_idx_k_cache_) ||
        (mtp_.loaded && d_last_trunk_hidden_);
    if (need_all_final_hidden) {
        for (int off = 0; off < M_wide; off += S) {
            const int cm = std::min(S, M_wide - off);
            last_cm = cm;
            launch_wide_res_read_rmsnorm(
                orig_streams + size_t(off) * size_t(R_RES * H),
                d_final_read_logit_, d_final_norm_w_,
                d_mixed_, cm, H, R_RES, cfg_.norm_eps, stream_);
            if (has_mtp() && d_mtp_kv_cache_ && d_mtp_idx_k_cache_) {
                if (((off == 0 && past_len > 0 && mtp_kv_pos_ == past_len - 1) || off > 0) &&
                    d_last_trunk_hidden_ != nullptr) {
                    populate_mtp_kv_batch(&tokens[off], d_last_trunk_hidden_, 1, mtp_kv_pos_);
                    mtp_kv_pos_ = std::min(max_seq_len_, mtp_kv_pos_ + 1);
                }
                if (cm > 1) {
                    populate_mtp_kv_batch(tokens + off + 1, d_mixed_, cm - 1, mtp_kv_pos_);
                    mtp_kv_pos_ = std::min(max_seq_len_, mtp_kv_pos_ + (cm - 1));
                }
            }
            if (mtp_.loaded && d_last_trunk_hidden_) {
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_last_trunk_hidden_, d_mixed_ + size_t(cm - 1) * size_t(H),
                    size_t(H) * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
            }
        }
    } else if (compute_logits) {
        last_cm = 1;
        launch_wide_res_read_rmsnorm(
            orig_streams + size_t(M_wide - 1) * size_t(R_RES * H),
            d_final_read_logit_, d_final_norm_w_,
            d_mixed_, 1, H, R_RES, cfg_.norm_eps, stream_);
    }
    if (prof_chunk_active_) prof_mark(kProfOther);

    if (!compute_logits) {
        return;
    }

    const float* x_head = d_mixed_ + size_t(std::max(0, last_cm - 1)) * size_t(H);
    const bool want_d_logits = return_logits || skip_host_sync_if_no_copy;
    if (!want_d_logits) {
        last_logits_rows_ = 0;
        last_logits_selected_row_ = 0;
        if (lm_head_654_active_) {
            dispatch_lm_head_m654(x_head, d_logits_, 1);
            if (mask_reserved_992_995_) {
                launch_mask_reserved_logits_992_995(d_logits_, 1, cfg_.vocab_size, stream_);
            }
            launch_argmax_batch(d_logits_, d_argmax_, 1, cfg_.vocab_size, stream_, greedy_banned_tok_,
                                nullptr, nullptr, mask_reserved_992_995_, greedy_banned_tok2_);
        } else if (w_output_.is_exl3) {
            launch_exl3_matrix_argmax(
                w_output_.exl3, x_head, d_argmax_scratch_, d_argmax_, d_scratch_bf16_,
                stream_, -1, greedy_banned_tok_, mask_reserved_992_995_, greedy_banned_tok2_);
        } else {
            launch_linear(w_output_, x_head, d_logits_, 1, false, d_scratch_bf16_, cublas_, stream_);
            if (mask_reserved_992_995_) {
                launch_mask_reserved_logits_992_995(d_logits_, 1, cfg_.vocab_size, stream_);
            }
            launch_argmax_batch(d_logits_, d_argmax_, 1, cfg_.vocab_size, stream_, greedy_banned_tok_,
                                nullptr, nullptr, mask_reserved_992_995_, greedy_banned_tok2_);
        }
    } else {
        if (lm_head_654_active_) {
            dispatch_lm_head_m654(x_head, d_logits_, 1);
        } else {
            launch_linear(w_output_, x_head, d_logits_, 1, false, d_scratch_bf16_, cublas_, stream_);
        }
        if (mask_reserved_992_995_) {
            launch_mask_reserved_logits_992_995(d_logits_, 1, cfg_.vocab_size, stream_);
        }
        launch_argmax_batch(d_logits_, d_argmax_, 1, cfg_.vocab_size, stream_, greedy_banned_tok_,
                            nullptr, nullptr, mask_reserved_992_995_, greedy_banned_tok2_);
        if (d_vocab_ema_ != nullptr && draft_sl_n_ > 0) {
            launch_vocab_softmax_ema_f32(
                d_logits_, d_vocab_ema_, 1, cfg_.vocab_size, draft_sl_decay_, stream_, d_argmax_scratch_);
            draft_sl_since_ += 1;
        }
        if (prof_chunk_active_) prof_mark(kProfLmHead);
        if (return_logits) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                h_logits_.data(), d_logits_,
                size_t(cfg_.vocab_size) * sizeof(float),
                cudaMemcpyDeviceToHost, stream_));
        }
        last_logits_rows_ = 1;
        last_logits_selected_row_ = 0;
    }
    if (return_logits || !skip_host_sync_if_no_copy) {
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
}

void NemoChonkEngine::forward_chunk(
    const int64_t* tokens,
    int M,
    bool compute_logits,
    bool return_logits,
    bool all_token_logits,
    bool save_spec_hist,
    int32_t* h_argmax_out,
    const std::function<bool()>& cancel_check,
    bool skip_host_sync_if_no_copy,
    int64_t peek_next_tok,
    const NemoChonkSampleParams* in_graph_sp)
{
    if (M <= 0) return;
    last_verify_ingraph_mtp_kv_ = false;
    last_verify_ingraph_greedy_commit_ = false;
    last_verify_ingraph_sampled_commit_ = false;
    const int past_len = cur_pos_;
    if (past_len + M > max_seq_len_) {
        throw std::runtime_error(
            "NemoChonkEngine: sequence length exceeds max_seq_len (" +
            std::to_string(past_len + M) + " > " + std::to_string(max_seq_len_) + ")");
    }
    dirty_kv_write(past_len, M, (save_spec_hist && has_mtp()) ? mtp_kv_pos_ : -1,
                   (save_spec_hist && has_mtp()) ? M : 0);

    for (int m = 0; m < M; ++m) history_ids_.push_back(tokens[m]);
    if (has_any_runtime_lora()) {
        stage_runtime_lora_think_flags(tokens, M, save_spec_hist, peek_next_tok);
    }
    if (has_decensor_loaded()) {
        // Track tokenizer [THINK] / [/THINK] boundaries automatically.
        // During speculative verify (save_spec_hist && M > 1), only advance think mode for
        // tokens[0] (the confirmed pending token) so rejected draft tokens cannot flip mode;
        // also record per-row states for O(1) commit restore in verify_draft_tokens().
        const bool has_chat_markers = (inst_open_id_ >= 0 && inst_close_id_ >= 0);
        bool row_think = decensor_in_think_;
        bool next_think = decensor_in_think_;
        if (save_spec_hist && M > 1) {
            const int rec_n = std::min(M, MAX_SPEC_K + 1);
            for (int m = 0; m < rec_n; ++m) {
                if (think_open_id_ >= 0 && tokens[m] == think_open_id_) row_think = true;
                else if (think_close_id_ >= 0 && tokens[m] == think_close_id_) row_think = false;
                else if (has_chat_markers && (tokens[m] == inst_open_id_ || tokens[m] == inst_close_id_ ||
                                              (phase_eos_id_ >= 0 && tokens[m] == phase_eos_id_))) {
                    row_think = false;
                }
                verify_row_decensor_think_[m] = row_think;
                if (m == 0) next_think = row_think;
            }
            verify_row_decensor_count_ = rec_n;
        } else {
            verify_row_decensor_count_ = 0;
            for (int m = 0; m < M; ++m) {
                if (think_open_id_ >= 0 && tokens[m] == think_open_id_) next_think = true;
                else if (think_close_id_ >= 0 && tokens[m] == think_close_id_) next_think = false;
            }
        }
        set_decensor_think_mode(next_think);
    }
    static const bool dbg_blocks = (hf::env::get("NEFON_NEMOCHONK_DEBUG_BLOCKS") && std::string(hf::env::get("NEFON_NEMOCHONK_DEBUG_BLOCKS")) == "1");
    static int dbg_calls = 0;
    const bool do_dbg = dbg_blocks && (dbg_calls++ < 2);

    const int H = cfg_.dim;
    const int R_RES = cfg_.num_residuals;
    const int sh_ff = cfg_.moe_num_shared_experts * cfg_.moe_expert_hidden_dim;
    const int n_blocks = cfg_.num_blocks;
    const bool use_graphs = (M == 1) && use_m1_graphs_ && !audit_dumper_.enabled();
    const bool fuse_graph_ac = use_graphs && fuse_graph_ac_;

    // Whole-Pass M=1 Full-VRAM Graph Capture (1 single graph launch for embed + all 40 blocks + LM-head!)
    // Eliminates ~70 separate graph launches + 56 host MoE hooks + host embed loop per M=1 step on full-VRAM EXL3.
    static const bool env_m1_whole_graph = resolve_bool_env("NEFON_NEMOCHONK_M1_WHOLE_GRAPH", true);
    const bool cder_dynamic_active = (gdp_cder_mode_ == 1 && (past_len + M) > 262144);
    const bool want_cpu_avx512_m1 =
        (M == 1) && dsa_idx_cpu_avx512_ && avx512_indexer_ != nullptr &&
        dsa_idx_is_host_ && idx_int4_ &&
        (past_len + 1 >= dsa_idx_cpu_min_pos_) && (cfg_.num_dsa_layers > 0);
    const bool want_sid_gpu_m1 =
        (M == 1) && sid_gpu_active_ && idx_int4_ &&
        (past_len + 1 >= 32768) && (cfg_.num_dsa_layers > 0);
    const bool can_m1_whole_graph =
        env_m1_whole_graph &&
        (M == 1) && use_graphs && !cder_dynamic_active &&
        !want_cpu_avx512_m1 && !want_sid_gpu_m1 &&
        !longctx_pageable_8m_active_ && !dsa_mqa_cpu_avx512_ &&
        (cfg_.num_moe_layers == 0 || moe_pool_.is_trunk_gpu_direct()) &&
        compute_logits && !all_token_logits &&
        (cancel_check == nullptr) && !do_dbg &&
        (d_dsa_pos_ != nullptr) && (h_dsa_pos_ != nullptr);

    // Whole-Pass M=2..7 Verify Graph Capture (full-VRAM EXL3 / non-MoE)
    const bool straddles_dsa_topk =
        (cfg_.num_dsa_layers > 0 && past_len < cfg_.dsa_topk && past_len + M > cfg_.dsa_topk);
    const bool can_verify_graph =
        (M >= 2 && M <= verify_buf_rows_) &&
        use_verify_graphs_ && !audit_dumper_.enabled() && !cder_dynamic_active &&
        !longctx_pageable_8m_active_ && !dsa_mqa_cpu_avx512_ &&
        (cfg_.num_moe_layers == 0 || moe_pool_.is_trunk_gpu_direct()) &&
        save_spec_hist && compute_logits && all_token_logits &&
        (cancel_check == nullptr) && !do_dbg && !straddles_dsa_topk &&
        (d_dsa_pos_ != nullptr) && (h_dsa_pos_ != nullptr);

    const bool use_dev_emb_in_graph =
        (can_m1_whole_graph || can_verify_graph) &&
        (d_tok_emb_mapped_ != nullptr) && !tok_emb_wide_ &&
        (d_dsa_ctrl_ != nullptr) && (h_dsa_ctrl_ != nullptr) && (d_dsa_toks_ != nullptr) &&
        (M <= verify_buf_rows_);

    const bool prof_this_chunk =
        prefill_profile_enabled_ && (M > 1) && !save_spec_hist && !all_token_logits && !can_verify_graph;
    if (prof_this_chunk) {
        prof_start_chunk();
    } else {
        prof_chunk_active_ = false;
    }

    if (!use_dev_emb_in_graph) {
        lookup_embeddings_to_device(tokens, M, d_mixed_);
    }
    if (prof_this_chunk) {
        prof_mark(kProfOther);
    }

    auto dbg_vec = [&](const char* tag, const float* d_ptr, int n) {
        if (!do_dbg || !d_ptr || n <= 0) return;
        std::vector<float> tmp(static_cast<size_t>(n), 0.0f);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        HF_CUDA_CHECK(cudaMemcpy(tmp.data(), d_ptr, size_t(n) * sizeof(float), cudaMemcpyDeviceToHost));
        double sq = 0.0;
        float mx = 0.0f;
        int nans = 0;
        for (float v : tmp) {
            if (!std::isfinite(v)) { ++nans; continue; }
            sq += double(v) * double(v);
            mx = std::max(mx, std::fabs(v));
        }
        std::fprintf(stderr, "[DBG M=%d] %-24s l2=%.4g max=%.4g nan=%d\n", M, tag, std::sqrt(sq), mx, nans);
        std::fflush(stderr);
    };
    if (do_dbg) dbg_vec("init_streams[0]", d_streams_, cfg_.dim * cfg_.num_residuals);

    if (can_m1_whole_graph) {
        // Populate MTP KV cache using the PREVIOUS step's d_last_trunk_hidden_ BEFORE
        // m1_whole_graph_ runs (since the graph overwrites d_last_trunk_hidden_ at its tail).
        if (has_mtp() && !save_spec_hist && d_mtp_kv_cache_ && d_mtp_idx_k_cache_) {
            if (past_len > 0 && mtp_kv_pos_ == past_len - 1 && d_last_trunk_hidden_) {
                if (skip_mtp_row0_ && mtp_row0_valid_pos_ == mtp_kv_pos_ && mtp_row0_valid_tok_ == tokens[0]) {
                    // Draft step 0 already wrote MTP KV row at mtp_kv_pos_ for this exact token.
                    mtp_row0_valid_pos_ = -1;
                    mtp_row0_valid_tok_ = -1;
                } else {
                    populate_mtp_kv_batch(&tokens[0], d_last_trunk_hidden_, 1, mtp_kv_pos_);
                    mtp_row0_valid_pos_ = -1;
                    mtp_row0_valid_tok_ = -1;
                }
                mtp_kv_pos_ = std::min(max_seq_len_, mtp_kv_pos_ + 1);
            }
        }

        const bool want_d_logits = return_logits || skip_host_sync_if_no_copy;
        const int slot = want_d_logits ? 1 : 0;
        const bool m1_sparse = (past_len + 1 > cfg_.dsa_topk);
        const bool m1_hist11 = m1_sparse && (past_len + 1 >= 2048);
        const int est_sel = m1_sparse ? cfg_.dsa_topk : (past_len + 1);
        const int m1_splits = compute_dsa_mqa_splits_bucketed(est_sel, 1, cfg_.head_dim, cfg_.n_heads);
        const EngineStreamIndexState m1_si = stream_idx_state_;
        const bool m1_pb64_fit =
            (d_idx_scores_ != nullptr) &&
            (static_cast<size_t>(std::max(1, max_seq_len_)) <= (m1_si.scores_buf_bytes / sizeof(float)));
        const int m1_regime =
            (m1_sparse ? (m1_hist11 ? 3 : 2) : ((m1_splits > 1) ? 1 : 0)) |
            (m1_splits << 4) |
            ((page_balsa64_active_ && pb64_prune_consumer_ready_ && m1_sparse && m1_pb64_fit && past_len >= 65536) ? (1 << 20) : 0) |
            // Audit A2: record whether per-head alpha is active for this step
            // (M=1 -> past_len + 1); bit 21 is free in this key (bits 0..1, 4..10, 20 used).
            dsa_alpha_regime_bit(has_per_head_alpha_, past_len, 1, dsa_per_head_alpha_n0_);

        warmup_dsa_fast_scratch(stream_);
        if (use_dev_emb_in_graph) {
            int64_t tid = tokens[0];
            if (tid < 0 || tid >= cfg_.vocab_size) tid = 0;
            h_dsa_ctrl_[0] = static_cast<int32_t>(past_len);
            h_dsa_ctrl_[1] = static_cast<int32_t>(tid);
            HF_CUDA_CHECK(cudaMemcpyAsync(d_dsa_ctrl_, h_dsa_ctrl_, 2 * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream_));
        } else {
            *h_dsa_pos_ = static_cast<int32_t>(past_len);
            HF_CUDA_CHECK(cudaMemcpyAsync(d_dsa_pos_, h_dsa_pos_, sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream_));
        }

        const int cur_lora_var = current_lora_graph_variant();
        const bool m1_skip_argmax = (slot == 1 && h_argmax_out == nullptr);
        const int32_t m1_key_banned = m1_skip_argmax ? -2 : greedy_banned_tok_;
        const int32_t m1_key_banned2 = m1_skip_argmax ? -2 : greedy_banned_tok2_;
        M1WholeGraphEntry* m1_entry = nullptr;
        const int m1_cap = use_graph_cache_ ? M1_WHOLE_GRAPH_CACHE_SLOTS : 1;
        for (int s = 0; s < m1_cap; ++s) {
            auto& e = m1_whole_graph_cache_[slot][s];
            if (e.exec && e.regime == m1_regime &&
                e.banned_tok == m1_key_banned && e.banned_tok2 == m1_key_banned2 && e.dev_emb == use_dev_emb_in_graph &&
                e.lora_variant == cur_lora_var && e.skip_argmax == m1_skip_argmax &&
                e.dynamic_pos_topk == dsa_dynamic_pos_topk_ && e.dynamic_k_min == dsa_dynamic_k_min_) {
                m1_entry = &e;
                break;
            }
        }
        if (!m1_entry) {
            int pick = 0;
            uint64_t oldest = UINT64_MAX;
            for (int s = 0; s < m1_cap; ++s) {
                auto& e = m1_whole_graph_cache_[slot][s];
                if (!e.exec) { pick = s; break; }
                if (e.last_use < oldest) { oldest = e.last_use; pick = s; }
            }
            m1_entry = &m1_whole_graph_cache_[slot][pick];
            if (m1_entry->exec) {
                (void)cudaGraphExecDestroy(m1_entry->exec);
                *m1_entry = {};
            }
            cudaGraph_t g = nullptr;
            HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
            if (use_dev_emb_in_graph) {
                launch_embed_lookup_rows(
                    d_tok_emb_mapped_, d_dsa_toks_, d_mixed_, 1, H, H,
                    cfg_.vocab_size, tok_emb_dtype_code_, stream_);
                launch_wide_res_init(d_mixed_, d_streams_, 1, H, R_RES, stream_);
            }
            if (n_blocks > 0) {
                const auto& b0 = blocks_[0];
                if (b0.spec.ffn_type == FfnType::Moe) {
                    launch_wide_res_dual_read_rmsnorm_local(
                        d_streams_,
                        b0.attn_conn.read_logit, b0.attn_conn.norm_w, d_mixed_,
                        b0.shortcut_read_logit, b0.shortcut_norm_w, d_sc_in_,
                        1, H, R_RES, cfg_.norm_eps, stream_);
                } else {
                    launch_wide_res_read_rmsnorm(
                        d_streams_, b0.attn_conn.read_logit, b0.attn_conn.norm_w,
                        d_mixed_, 1, H, R_RES, cfg_.norm_eps, stream_);
                }
            }
            for (int b = 0; b < n_blocks; ++b) {
                const float* next_r1 = d_final_read_logit_;
                const float* next_nw1 = d_final_norm_w_;
                float* next_out1 = d_mixed_;
                const float* next_r2 = nullptr;
                const float* next_nw2 = nullptr;
                float* next_out2 = nullptr;
                if (b + 1 < n_blocks) {
                    const auto& nb = blocks_[b + 1];
                    next_r1 = nb.attn_conn.read_logit;
                    next_nw1 = nb.attn_conn.norm_w;
                    next_out1 = d_mixed_;
                    if (nb.spec.ffn_type == FfnType::Moe) {
                        next_r2 = nb.shortcut_read_logit;
                        next_nw2 = nb.shortcut_norm_w;
                        next_out2 = d_sc_in_;
                    }
                }
                run_block_multi(
                    b, 1, past_len, /*save_spec_hist=*/false, /*read_already_done=*/true,
                    next_r1, next_nw1, next_out1,
                    next_r2, next_nw2, next_out2,
                    /*dsa_use_dpos=*/true, m1_sparse, m1_hist11, m1_splits);
            }
            if (n_blocks == 0) {
                launch_wide_res_read_rmsnorm(
                    d_streams_, d_final_read_logit_, d_final_norm_w_,
                    d_mixed_, 1, H, R_RES, cfg_.norm_eps, stream_);
            }
            if (mtp_.loaded && d_last_trunk_hidden_) {
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_last_trunk_hidden_, d_mixed_,
                    size_t(H) * sizeof(float),
                    cudaMemcpyDeviceToDevice, stream_));
            }
            if (slot == 0) {
                if (lm_head_654_active_) {
                    dispatch_lm_head_m654(d_mixed_, d_logits_, 1);
                    if (mask_reserved_992_995_) {
                        launch_mask_reserved_logits_992_995(d_logits_, 1, cfg_.vocab_size, stream_);
                    }
                    launch_argmax_batch(d_logits_, d_argmax_, 1, cfg_.vocab_size, stream_, greedy_banned_tok_,
                                        d_argmax_stage_vals_, d_argmax_stage_idx_, mask_reserved_992_995_, greedy_banned_tok2_);
                } else if (w_output_.is_exl3) {
                    launch_exl3_matrix_argmax(
                        w_output_.exl3, d_mixed_, d_argmax_scratch_, d_argmax_, d_scratch_bf16_,
                        stream_, -1, greedy_banned_tok_, mask_reserved_992_995_, greedy_banned_tok2_);
                } else if (has_greedy_ban()) {
                    launch_linear(w_output_, d_mixed_, d_logits_, 1, false, d_scratch_bf16_, cublas_, stream_);
                    if (mask_reserved_992_995_) {
                        launch_mask_reserved_logits_992_995(d_logits_, 1, cfg_.vocab_size, stream_);
                    }
                    launch_argmax_batch(d_logits_, d_argmax_, 1, cfg_.vocab_size, stream_, greedy_banned_tok_,
                                        nullptr, nullptr, mask_reserved_992_995_, greedy_banned_tok2_);
                } else if (w_output_.is_q4) {
                    Q4TrunkWeight q4_out{
                        const_cast<uint8_t*>(static_cast<const uint8_t*>(w_output_.ptr)),
                        const_cast<uint16_t*>(reinterpret_cast<const uint16_t*>(w_output_.ue8m0_scales)),
                        w_output_.rows, w_output_.cols};
                    launch_q4_trunk_gemv_argmax_f32(
                        q4_out, d_mixed_, d_argmax_, nullptr,
                        d_q4_argmax_vals_, d_q4_argmax_idx_, stream_, mask_reserved_992_995_);
                } else if (lm_head_screen_.valid()) {
                    if (mask_reserved_992_995_) {
                        launch_linear(w_output_, d_mixed_, d_logits_, 1, false, d_scratch_bf16_, cublas_, stream_);
                        launch_mask_reserved_logits_992_995(d_logits_, 1, cfg_.vocab_size, stream_);
                        launch_argmax_batch(d_logits_, d_argmax_, 1, cfg_.vocab_size, stream_, greedy_banned_tok_,
                                            d_argmax_stage_vals_, d_argmax_stage_idx_, true, greedy_banned_tok2_);
                    } else {
                        launch_nemochonk_lm_head_screen_argmax(
                            lm_head_screen_, w_output_, d_mixed_,
                            d_argmax_scratch_, d_argmax_, stream_);
                    }
                } else if (w_output_.is_fp8) {
                    launch_mxfp8_gemv_argmax_f32(
                        static_cast<const uint8_t*>(w_output_.ptr), w_output_.ue8m0_scales,
                        d_mixed_, d_argmax_scratch_, d_argmax_, cfg_.vocab_size, H, stream_, mask_reserved_992_995_);
                } else {
                    launch_bf16_gemv_argmax_f32(
                        static_cast<const uint16_t*>(w_output_.ptr),
                        d_mixed_, d_argmax_scratch_, d_argmax_, cfg_.vocab_size, H, stream_, mask_reserved_992_995_);
                }
            } else {
                if (lm_head_654_active_) {
                    dispatch_lm_head_m654(d_mixed_, d_logits_, 1);
                } else {
                    launch_linear(w_output_, d_mixed_, d_logits_, 1, false, d_scratch_bf16_, cublas_, stream_);
                }
                if (mask_reserved_992_995_) {
                    launch_mask_reserved_logits_992_995(d_logits_, 1, cfg_.vocab_size, stream_);
                }
                if (!m1_skip_argmax) {
                    launch_argmax_batch(d_logits_, d_argmax_, 1, cfg_.vocab_size, stream_, greedy_banned_tok_,
                                        d_argmax_stage_vals_, d_argmax_stage_idx_, mask_reserved_992_995_, greedy_banned_tok2_);
                }
            }
            HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
            HF_CUDA_CHECK(cudaGraphInstantiate(&m1_entry->exec, g, nullptr, nullptr, 0));
            HF_CUDA_CHECK(cudaGraphDestroy(g));
            m1_entry->regime = m1_regime;
            m1_entry->banned_tok = m1_key_banned;
            m1_entry->banned_tok2 = m1_key_banned2;
            m1_entry->dev_emb = use_dev_emb_in_graph;
            m1_entry->lora_variant = cur_lora_var;
            m1_entry->skip_argmax = m1_skip_argmax;
            m1_entry->dynamic_pos_topk = dsa_dynamic_pos_topk_;
            m1_entry->dynamic_k_min = dsa_dynamic_k_min_;
        }
        m1_entry->last_use = ++m1_whole_graph_clock_;
        HF_CUDA_CHECK(cudaGraphLaunch(m1_entry->exec, stream_));
        ++m1_graph_launches_;
        if (page_balsa64_active_) {
            refresh_page_balsa64_tail_pages(past_len, 1);
        }
        set_cur_pos(cur_pos_ + 1);
        last_logits_rows_ = (slot == 1) ? 1 : 0;
        last_logits_selected_row_ = 0;
        if (cfg_.num_moe_layers > 0) {
            moe_pool_.record_tokens_processed(1ULL);
        }
        if (slot == 1 && d_vocab_ema_ != nullptr && draft_sl_n_ > 0) {
            launch_vocab_softmax_ema_f32(
                d_logits_, d_vocab_ema_, 1, cfg_.vocab_size, draft_sl_decay_, stream_, d_argmax_scratch_);
            draft_sl_since_ += 1;
        }
        if (return_logits) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                h_logits_.data(), d_logits_,
                size_t(cfg_.vocab_size) * sizeof(float),
                cudaMemcpyDeviceToHost, stream_));
        }
        if (h_argmax_out) {
            if (h_verify_argmax_) {
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    h_verify_argmax_, d_argmax_, sizeof(int32_t),
                    cudaMemcpyDeviceToHost, stream_));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
                *h_argmax_out = h_verify_argmax_[0];
            } else {
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    h_argmax_out, d_argmax_, sizeof(int32_t),
                    cudaMemcpyDeviceToHost, stream_));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
            }
        } else if (return_logits || !skip_host_sync_if_no_copy) {
            HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
        return;
    }

    if (can_verify_graph) {
        const bool v_sparse = (past_len + M > cfg_.dsa_topk);
        const bool v_all_sparse = (past_len >= cfg_.dsa_topk);
        const bool v_hist11 = v_sparse && (past_len + M >= 2048);
        const int est_sel = v_sparse ? cfg_.dsa_topk : (past_len + M);
        const int v_mqa_splits = compute_dsa_mqa_splits_bucketed(est_sel, M, cfg_.head_dim, cfg_.n_heads);
        const bool v_mtp_spec =
            ingraph_mtp_kv_ && has_mtp() && use_dev_emb_in_graph &&
            (past_len > 0) && (mtp_kv_pos_ == past_len - 1) && (mtp_kv_pos_ + M <= max_seq_len_) &&
            (d_mtp_kv_cache_ != nullptr) && (d_mtp_idx_k_cache_ != nullptr) &&
            (d_last_trunk_hidden_ != nullptr) && (d_verify_hiddens_ != nullptr) &&
            (d_mtp_cat_ != nullptr) && (mtp_kv_batch_cap_ >= M) &&
            (d_mtp_pos_ != nullptr);
        const bool v_commit_wy_ready =
            gdp_wy_shadow_active_ && v_mtp_spec &&
            (d_gdp_state_ != nullptr) && (d_gdp_conv_state_ != nullptr) &&
            (d_gdp_wy_committed_idx_ != nullptr) && (d_gdp_wy_old_idx_ != nullptr) &&
            (d_gdp_wy_accept_count_ != nullptr) && (d_gdp_wy_commit_cache_ != nullptr) &&
            (d_gdp_wy_qkv_raw_hist_ != nullptr) && (M <= gdp_wy_max_m_);
        const bool v_greedy_commit_wy = v_commit_wy_ready && (h_argmax_out != nullptr);
        // Sampled T > 0: capture the sampler too and commit from its accepted flags. Penalties and logit
        // bias use per-request host lists, so those rounds keep the out-of-graph sampler and commit.
        const bool v_sampled_commit_wy =
            v_commit_wy_ready && sampled_ingraph_wy_ && (h_argmax_out == nullptr) &&
            (in_graph_sp != nullptr) && !sampler_has_penalty_or_bias(*in_graph_sp) &&
            (M - 1 <= MAX_SPEC_K) && (d_sample_out_ != nullptr) &&
            (d_sample_draft_ids_ != nullptr) && (h_sample_draft_ids_ != nullptr) &&
            (d_sample_row_seeds_ != nullptr) && (h_sample_row_seeds_ != nullptr);
        const bool v_greedy_commit =
            (!gdp_wy_shadow_active_ && v_mtp_spec && (h_argmax_out != nullptr) && (d_gdp_ring_slot_ != nullptr)) ||
            v_greedy_commit_wy;
        const int v_mtp_mode = v_sampled_commit_wy ? 4 : v_greedy_commit_wy ? 3 : (v_greedy_commit ? 2 : (v_mtp_spec ? 1 : 0));
        const EngineStreamIndexState v_si = stream_idx_state_;
        const bool v_pb64_fit =
            (d_idx_scores_ != nullptr) && (M > 0) && (M <= page_balsa64::kMaxVerifyM) &&
            (static_cast<size_t>(std::max(1, max_seq_len_)) <= (v_si.scores_buf_bytes / sizeof(float)) / static_cast<size_t>(M));
        const int v_regime_base =
            (v_sparse ? (v_hist11 ? 3 : 2) : ((v_mqa_splits > 1) ? 1 : 0)) |
            (v_mqa_splits << 4) |
            (v_mtp_mode << 12) |
            (v_all_sparse ? kVerifyRegimeAllSparseBit : 0) |
            ((page_balsa64_active_ && pb64_prune_consumer_ready_ && v_sparse && v_pb64_fit && past_len >= 65536) ? (1 << 20) : 0) |
            // Audit A2: record whether per-head alpha is active for this step
            // (past_len + M); bit 21 is free in this key (bits 0..1, 4..10, 12..14, 20 used).
            dsa_alpha_regime_bit(has_per_head_alpha_, past_len, M, dsa_per_head_alpha_n0_);
        // W11-3 Blocker 5: pack DpMtpTreePolicy topo_id into v_regime bits [15..17] when enabled.
        const int v_regime = dp_mtp_tree_enabled_
            ? static_cast<int>(dp_mtp_tree_policy_.v_regime_with_topo(static_cast<uint32_t>(v_regime_base)))
            : v_regime_base;

        warmup_dsa_fast_scratch(stream_);
        if (use_dev_emb_in_graph) {
            h_dsa_ctrl_[0] = static_cast<int32_t>(past_len);
            for (int m = 0; m < M; ++m) {
                int64_t tid = tokens[m];
                if (tid < 0 || tid >= cfg_.vocab_size) tid = 0;
                h_dsa_ctrl_[1 + m] = static_cast<int32_t>(tid);
            }
            HF_CUDA_CHECK(cudaMemcpyAsync(d_dsa_ctrl_, h_dsa_ctrl_, size_t(M + 1) * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream_));
        } else {
            *h_dsa_pos_ = static_cast<int32_t>(past_len);
            HF_CUDA_CHECK(cudaMemcpyAsync(d_dsa_pos_, h_dsa_pos_, sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream_));
        }

        const int cur_lora_var = current_lora_graph_variant();
        const bool v_skip_argmax = (h_argmax_out == nullptr);
        const NemoChonkSampleParams v_sp = v_sampled_commit_wy ? *in_graph_sp : NemoChonkSampleParams{};
        const float v_key_top_p = v_sampled_commit_wy ? v_sp.top_p : 0.0f;
        if (v_sampled_commit_wy) {
            for (int i = 0; i + 1 < M; ++i) h_sample_draft_ids_[i] = static_cast<int32_t>(tokens[i + 1]);
            for (int m = 0; m < M; ++m) h_sample_row_seeds_[m] = v_sp.rng_seed;
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_sample_draft_ids_, h_sample_draft_ids_, size_t(M - 1) * sizeof(int32_t),
                cudaMemcpyHostToDevice, stream_));
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_sample_row_seeds_, h_sample_row_seeds_, size_t(M) * sizeof(uint64_t),
                cudaMemcpyHostToDevice, stream_));
            if (!sampler_scratch_warm_) {
                // The first sampler call allocates and clears its scratch, which must not happen during capture.
                launch_nemochonk_gpu_sample_verify(
                    d_logits_, 1, cfg_.vocab_size, /*temperature=*/0.0f, 0, 1.0f, 0.0f, 0,
                    /*d_draft_ids=*/nullptr, 0, d_sample_out_, stream_);
                sampler_scratch_warm_ = true;
            }
        }
        const int32_t v_key_banned = v_skip_argmax ? -2 : greedy_banned_tok_;
        const int32_t v_key_banned2 = v_skip_argmax ? -2 : greedy_banned_tok2_;
        VerifyGraphEntry* v_entry = nullptr;
        const int v_cap = use_graph_cache_ ? VERIFY_GRAPH_CACHE_SLOTS : 1;
        for (int s = 0; s < v_cap; ++s) {
            auto& e = verify_graph_cache_[M][s];
            if (e.exec && e.regime == v_regime &&
                e.banned_tok == v_key_banned && e.banned_tok2 == v_key_banned2 && e.dev_emb == use_dev_emb_in_graph &&
                e.lora_variant == cur_lora_var && e.skip_argmax == v_skip_argmax &&
                e.sample_temp == v_sp.temperature && e.sample_top_k == v_sp.top_k &&
                e.sample_top_p == v_key_top_p && e.sample_min_p == v_sp.min_p &&
                e.dynamic_pos_topk == dsa_dynamic_pos_topk_ && e.dynamic_k_min == dsa_dynamic_k_min_) {
                v_entry = &e;
                break;
            }
        }
        if (!v_entry) {
            int pick = 0;
            uint64_t oldest = UINT64_MAX;
            for (int s = 0; s < v_cap; ++s) {
                auto& e = verify_graph_cache_[M][s];
                if (!e.exec) { pick = s; break; }
                if (e.last_use < oldest) { oldest = e.last_use; pick = s; }
            }
            v_entry = &verify_graph_cache_[M][pick];
            if (v_entry->exec) {
                (void)cudaGraphExecDestroy(v_entry->exec);
                *v_entry = {};
            }
            cudaGraph_t g = nullptr;
            HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
            if (use_dev_emb_in_graph) {
                launch_embed_lookup_rows(
                    d_tok_emb_mapped_, d_dsa_toks_, d_mixed_, M, H, H,
                    cfg_.vocab_size, tok_emb_dtype_code_, stream_);
                launch_wide_res_init(d_mixed_, d_streams_, M, H, R_RES, stream_);
            }
            if (n_blocks > 0) {
                const auto& b0 = blocks_[0];
                if (b0.spec.ffn_type == FfnType::Moe) {
                    launch_wide_res_dual_read_rmsnorm_local(
                        d_streams_,
                        b0.attn_conn.read_logit, b0.attn_conn.norm_w, d_mixed_,
                        b0.shortcut_read_logit, b0.shortcut_norm_w, d_sc_in_,
                        M, H, R_RES, cfg_.norm_eps, stream_);
                } else {
                    launch_wide_res_read_rmsnorm(
                        d_streams_, b0.attn_conn.read_logit, b0.attn_conn.norm_w,
                        d_mixed_, M, H, R_RES, cfg_.norm_eps, stream_);
                }
            }
            {
                ScopedBlock3AllSparse guard_all_sparse(block3_state_.dsa_all_sparse_ctx, v_all_sparse);
                for (int b = 0; b < n_blocks; ++b) {
                    const float* next_r1 = d_final_read_logit_;
                    const float* next_nw1 = d_final_norm_w_;
                    float* next_out1 = d_mixed_;
                    const float* next_r2 = nullptr;
                    const float* next_nw2 = nullptr;
                    float* next_out2 = nullptr;
                    if (b + 1 < n_blocks) {
                        const auto& nb = blocks_[b + 1];
                        next_r1 = nb.attn_conn.read_logit;
                        next_nw1 = nb.attn_conn.norm_w;
                        next_out1 = d_mixed_;
                        if (nb.spec.ffn_type == FfnType::Moe) {
                            next_r2 = nb.shortcut_read_logit;
                            next_nw2 = nb.shortcut_norm_w;
                            next_out2 = d_sc_in_;
                        }
                    }
                    run_block_multi(
                        b, M, past_len, /*save_spec_hist=*/true, /*read_already_done=*/true,
                        next_r1, next_nw1, next_out1,
                        next_r2, next_nw2, next_out2,
                        /*dsa_use_dpos=*/true, v_sparse, v_hist11, v_mqa_splits);
                }
            }
            if (n_blocks == 0) {
                launch_wide_res_read_rmsnorm(
                    d_streams_, d_final_read_logit_, d_final_norm_w_,
                    d_mixed_, M, H, R_RES, cfg_.norm_eps, stream_);
            }
            if (mtp_.loaded && d_verify_hiddens_) {
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_verify_hiddens_, d_mixed_,
                    size_t(M) * size_t(H) * sizeof(float),
                    cudaMemcpyDeviceToDevice, stream_));
            }
            if (lm_head_654_active_) {
                dispatch_lm_head_m654(d_mixed_, d_logits_, M);
            } else {
                launch_linear(w_output_, d_mixed_, d_logits_, M, false, d_scratch_bf16_, cublas_, stream_);
            }
            if (mask_reserved_992_995_) {
                launch_mask_reserved_logits_992_995(d_logits_, M, cfg_.vocab_size, stream_);
            }
            if (!v_skip_argmax) {
                launch_argmax_batch(d_logits_, d_argmax_, M, cfg_.vocab_size, stream_, greedy_banned_tok_,
                                    d_argmax_stage_vals_, d_argmax_stage_idx_, mask_reserved_992_995_, greedy_banned_tok2_);
            }
            if (v_sampled_commit_wy) {
                launch_nemochonk_gpu_sample_verify(
                    d_logits_, M, cfg_.vocab_size,
                    v_sp.temperature, v_sp.top_k, v_sp.top_p, v_sp.min_p, /*rng_seed=*/0,
                    d_sample_draft_ids_, M - 1, d_sample_out_, stream_, mask_reserved_992_995_,
                    d_sample_row_seeds_);
            }
            if (v_mtp_spec) {
                // Speculatively populate all M MTP KV rows inside the graph (rejected tail rows are
                // overwritten on the next verify round, identical invariant to gdp_state_ring!).
                nemochonk_set_dec_i32_kernel<<<1, 1, 0, stream_>>>(d_dsa_pos_, d_mtp_pos_);
                HF_CUDA_CHECK(cudaPeekAtLastError());
                launch_mtp_prep_cat_rmsnorm(
                    d_tok_emb_mapped_, d_dsa_toks_, d_last_trunk_hidden_, d_verify_hiddens_,
                    mtp_.norm_e, mtp_.norm_h, d_mtp_cat_, M, H, H,
                    cfg_.vocab_size, cfg_.norm_eps, tok_emb_dtype_code_, stream_);
                launch_linear(mtp_.mtp_linear, d_mtp_cat_, d_ffn_in_, M, false, d_scratch_bf16_, cublas_, stream_);
                launch_rmsnorm_f32(d_ffn_in_, mtp_.attn_norm, d_sublayer_y_, M, H, cfg_.norm_eps, stream_);
                if (mtp_.wk.is_exl3 && mtp_.wv.is_exl3 && mtp_.idx_wk.is_exl3 &&
                    mtp_.wk.exl3.bits == mtp_.wv.exl3.bits &&
                    mtp_.wk.exl3.bits == mtp_.idx_wk.exl3.bits) {
                    const hf::Exl3Linear* ws[3] = {&mtp_.wk.exl3, &mtp_.wv.exl3, &mtp_.idx_wk.exl3};
                    float* ys[3] = {d_dsa_k_, d_dsa_v_, d_idx_k_};
                    launch_exl3_matrix_linear_multi(ws, ys, 3, d_sublayer_y_, M, d_scratch_bf16_, stream_);
                } else {
                    launch_linear(mtp_.wk, d_sublayer_y_, d_dsa_k_, M, false, d_scratch_bf16_, cublas_, stream_);
                    launch_linear(mtp_.wv, d_sublayer_y_, d_dsa_v_, M, false, d_scratch_bf16_, cublas_, stream_);
                    launch_linear(mtp_.idx_wk, d_sublayer_y_, d_idx_k_, M, false, d_scratch_bf16_, cublas_, stream_);
                }
                const int D = cfg_.head_dim;
                const int idx_d = cfg_.mtp_dsa_head_dim;
                if (dig_mtp_active()) {
                    nemochonk_set_mtp_dig_pos_kernel<<<1, 32, 0, stream_>>>(
                        d_mtp_pos_, d_mtp_idx_pos_, nullptr, M, mtp_idx_cap_, nullptr);
                    HF_CUDA_CHECK(cudaPeekAtLastError());
                    for (int m = 0; m < M; ++m) {
                        if (mtp_kv_is_ring()) {
                            const float* k_m = d_dsa_k_ + size_t(m) * size_t(D);
                            const float* v_m = d_dsa_v_ + size_t(m) * size_t(D);
                            if (kv_mode_ == NemoChonkKvMode::K4V2) {
                                launch_dsa_kv_quant_store_k4v2_dpos(
                                    k_m, v_m, d_mtp_kv_cache_, d_mtp_idx_pos_ + m, mtp_kv_cap_, D, stream_, 1,
                                    nullptr, kv_eden_unbiased_, static_cast<uint32_t>(cfg_.num_dsa_layers));
                            } else {
                                launch_dsa_kv_quant_store_fp8_dpos(
                                    k_m, v_m, d_mtp_kv_cache_, d_mtp_idx_pos_ + m, mtp_kv_cap_, D, stream_, 1);
                            }
                        }
                        const float* ik_m = d_idx_k_ + size_t(m) * size_t(idx_d);
                        if (idx_int4_) {
                            launch_dsa_idx_k_quant_store_i4_dpos(
                                ik_m, mtp_.idx_k_norm_w, mtp_.idx_k_norm_b, cfg_.mtp_dsa_norm_eps,
                                d_mtp_idx_k_cache_, d_mtp_idx_pos_ + m, mtp_idx_cap_, idx_d, stream_, 1);
                        } else {
                            launch_dsa_idx_k_quant_store_fp8_dpos(
                                ik_m, mtp_.idx_k_norm_w, mtp_.idx_k_norm_b, cfg_.mtp_dsa_norm_eps,
                                d_mtp_idx_k_cache_, d_mtp_idx_pos_ + m, mtp_idx_cap_, idx_d, stream_, 1);
                        }
                    }
                    if (!mtp_kv_is_ring()) {
                        if (kv_mode_ == NemoChonkKvMode::K4V2) {
                            launch_dsa_kv_quant_store_k4v2_dpos(
                                d_dsa_k_, d_dsa_v_, d_mtp_kv_cache_, d_mtp_pos_, max_seq_len_, D, stream_, M,
                                nullptr, kv_eden_unbiased_, static_cast<uint32_t>(cfg_.num_dsa_layers));
                        } else {
                            launch_dsa_kv_quant_store_fp8_dpos(
                                d_dsa_k_, d_dsa_v_, d_mtp_kv_cache_, d_mtp_pos_, max_seq_len_, D, stream_, M);
                        }
                    }
                } else {
                    if (kv_mode_ == NemoChonkKvMode::K4V2) {
                        launch_dsa_kv_quant_store_k4v2_dpos(
                            d_dsa_k_, d_dsa_v_, d_mtp_kv_cache_, d_mtp_pos_, max_seq_len_, D, stream_, M,
                            nullptr, kv_eden_unbiased_, static_cast<uint32_t>(cfg_.num_dsa_layers));
                    } else {
                        launch_dsa_kv_quant_store_fp8_dpos(
                            d_dsa_k_, d_dsa_v_, d_mtp_kv_cache_, d_mtp_pos_, max_seq_len_, D, stream_, M);
                    }
                    if (idx_int4_) {
                        launch_dsa_idx_k_quant_store_i4_dpos(
                            d_idx_k_, mtp_.idx_k_norm_w, mtp_.idx_k_norm_b, cfg_.mtp_dsa_norm_eps,
                            d_mtp_idx_k_cache_, d_mtp_pos_, max_seq_len_, idx_d, stream_, M);
                    } else {
                        launch_dsa_idx_k_quant_store_fp8_dpos(
                            d_idx_k_, mtp_.idx_k_norm_w, mtp_.idx_k_norm_b, cfg_.mtp_dsa_norm_eps,
                            d_mtp_idx_k_cache_, d_mtp_pos_, max_seq_len_, idx_d, stream_, M);
                    }
                }
                if (v_greedy_commit_wy || v_sampled_commit_wy) {
                    const int QK_H_wy = cfg_.gdp_n_qk_heads;
                    const int V_H_wy  = cfg_.gdp_n_v_heads;
                    const int DK_wy   = cfg_.gdp_qk_head_dim;
                    const int DV_wy   = cfg_.gdp_v_head_dim;
                    const int R_wy    = cfg_.gdp_num_householder;
                    const int CK_wy   = cfg_.gdp_conv_kernel_size;
                    const int C_wy    = QK_H_wy * DK_wy + QK_H_wy * R_wy * DK_wy + V_H_wy * R_wy * DV_wy;
                    GdpWyShadowInGraphCommitArgs wy_cargs{};
                    wy_cargs.ssm_slot0 = d_gdp_state_;
                    wy_cargs.ssm_slot1 = d_gdp_state_ + gdp_state_elems_;
                    wy_cargs.conv_slot0 = d_gdp_conv_state_;
                    wy_cargs.conv_slot1 = d_gdp_conv_state_ + gdp_conv_elems_;
                    wy_cargs.num_layers = cfg_.num_gdp_layers;
                    wy_cargs.ssm_layer_elems = size_t(V_H_wy) * size_t(DV_wy) * size_t(DK_wy);
                    wy_cargs.conv_layer_elems = size_t(C_wy) * size_t(cfg_.gdp_conv_state_len());
                    wy_cargs.d_commit_cache_base = d_gdp_wy_commit_cache_;
                    wy_cargs.commit_layer_bytes = gdp_wy_commit_layout_.per_layer_bytes;
                    wy_cargs.off_kn_f32 = gdp_wy_commit_layout_.off_kn_f32;
                    wy_cargs.off_dv_f32 = gdp_wy_commit_layout_.off_dv_f32;
                    wy_cargs.off_g_cum_f64 = gdp_wy_commit_layout_.off_g_cum_f64;
                    wy_cargs.d_qkv_raw_hist_base = d_gdp_wy_qkv_raw_hist_;
                    wy_cargs.qkv_raw_stride_elems = gdp_wy_qkv_raw_stride_elems_;
                    wy_cargs.d_committed_idx = d_gdp_wy_committed_idx_;
                    wy_cargs.d_old_idx = d_gdp_wy_old_idx_;
                    wy_cargs.d_accept_count = d_gdp_wy_accept_count_;
                    wy_cargs.d_gdp_ring_slot = d_gdp_ring_slot_;
                    wy_cargs.d_argmax = d_argmax_;
                    wy_cargs.d_toks = d_dsa_toks_;
                    wy_cargs.d_verify_hiddens = d_verify_hiddens_;
                    wy_cargs.d_last_trunk_hidden = d_last_trunk_hidden_;
                    wy_cargs.K = M - 1;
                    wy_cargs.M = M;
                    wy_cargs.max_m = gdp_wy_max_m_;
                    wy_cargs.H = H;
                    wy_cargs.H_V = V_H_wy;
                    wy_cargs.DK = DK_wy;
                    wy_cargs.DV = DV_wy;
                    wy_cargs.R = R_wy;
                    wy_cargs.conv_k = CK_wy;
                    wy_cargs.C = C_wy;
                    if (v_sampled_commit_wy) {
                        // accepted is a little-endian int32 0/1, so its first byte is the flag.
                        wy_cargs.d_accepted_flags = reinterpret_cast<const uint8_t*>(&d_sample_out_[0].accepted);
                        wy_cargs.accepted_stride_bytes = static_cast<int>(sizeof(GpuSampleRowOut));
                    }
                    if (!launch_gdp_wy_shadow_commit_ingraph(wy_cargs, stream_)) {
                        throw std::runtime_error("NemoChonkEngine: launch_gdp_wy_shadow_commit_ingraph failed");
                    }
                    HF_CUDA_CHECK(cudaPeekAtLastError());
                } else if (v_greedy_commit) {
                    nemochonk_verify_commit_kernel<<<1, 256, 0, stream_>>>(
                        d_argmax_, d_dsa_toks_, d_verify_hiddens_,
                        d_gdp_ring_slot_, d_last_trunk_hidden_,
                        M - 1, H, gdp_ring_slots_);
                    HF_CUDA_CHECK(cudaPeekAtLastError());
                }
            }
            HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
            HF_CUDA_CHECK(cudaGraphInstantiate(&v_entry->exec, g, nullptr, nullptr, 0));
            HF_CUDA_CHECK(cudaGraphDestroy(g));
            v_entry->regime = v_regime;
            v_entry->banned_tok = v_key_banned;
            v_entry->banned_tok2 = v_key_banned2;
            v_entry->dev_emb = use_dev_emb_in_graph;
            v_entry->lora_variant = cur_lora_var;
            v_entry->skip_argmax = v_skip_argmax;
            v_entry->sample_temp = v_sp.temperature;
            v_entry->sample_top_k = v_sp.top_k;
            v_entry->sample_top_p = v_key_top_p;
            v_entry->sample_min_p = v_sp.min_p;
            v_entry->dynamic_pos_topk = dsa_dynamic_pos_topk_;
            v_entry->dynamic_k_min = dsa_dynamic_k_min_;
        }
        v_entry->last_use = ++verify_graph_clock_;
        HF_CUDA_CHECK(cudaGraphLaunch(v_entry->exec, stream_));
        ++verify_graph_launches_;
        if (page_balsa64_active_) {
            refresh_page_balsa64_tail_pages(past_len, M);
        }
        last_verify_ingraph_mtp_kv_ = v_mtp_spec;
        last_verify_ingraph_greedy_commit_ = v_greedy_commit;
        last_verify_ingraph_sampled_commit_ = v_sampled_commit_wy;
        set_cur_pos(cur_pos_ + M);
        last_logits_rows_ = M;
        last_logits_selected_row_ = 0;
        if (cfg_.num_moe_layers > 0) {
            moe_pool_.record_tokens_processed(static_cast<uint64_t>(M));
        }

        if (return_logits) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                h_verify_logits_.data(), d_logits_,
                size_t(M) * size_t(cfg_.vocab_size) * sizeof(float),
                cudaMemcpyDeviceToHost, stream_));
        }
        if (h_argmax_out) {
            if (h_verify_argmax_) {
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    h_verify_argmax_, d_argmax_, size_t(M) * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, stream_));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
                std::memcpy(h_argmax_out, h_verify_argmax_, size_t(M) * sizeof(int32_t));
            } else {
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    h_argmax_out, d_argmax_, size_t(M) * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, stream_));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
            }
        } else if (return_logits || !skip_host_sync_if_no_copy) {
            HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
        return;
    }

    // M=1 DSA Graph Regime Setup (includes all 8 DSA blocks in M=1 graph capture!)
    if (use_graphs && has_any_runtime_lora()) {
        const int cur_lora_var = current_lora_graph_variant();
        if (m1_lora_graph_variant_ != -1 && m1_lora_graph_variant_ != cur_lora_var) {
            for (auto& g : m1_graph_a_) { if (g) { (void)cudaGraphExecDestroy(g); g = nullptr; } }
            for (auto& g : m1_graph_b_) { if (g) { (void)cudaGraphExecDestroy(g); g = nullptr; } }
            for (auto& g : m1_graph_c_) { if (g) { (void)cudaGraphExecDestroy(g); g = nullptr; } }
        }
        m1_lora_graph_variant_ = cur_lora_var;
    }
    const bool m1_dsa_graph = use_graphs && (cfg_.num_dsa_layers > 0) &&
                              !want_cpu_avx512_m1 && !want_sid_gpu_m1 &&
                              !longctx_pageable_8m_active_ && !dsa_mqa_cpu_avx512_ &&
                              (d_dsa_pos_ != nullptr) && (h_dsa_pos_ != nullptr);
    bool m1_dsa_sparse = false;
    bool m1_dsa_hist11 = false;
    int  m1_dsa_splits = 1;
    if (m1_dsa_graph) {
        m1_dsa_sparse = (past_len + 1 > cfg_.dsa_topk);
        m1_dsa_hist11 = m1_dsa_sparse && (past_len + 1 >= 2048);
        const int est_sel = m1_dsa_sparse ? cfg_.dsa_topk : (past_len + 1);
        m1_dsa_splits = compute_dsa_mqa_splits_bucketed(est_sel, 1, cfg_.head_dim, cfg_.n_heads);
        const EngineStreamIndexState dsa_si = stream_idx_state_;
        const bool dsa_pb64_fit =
            (d_idx_scores_ != nullptr) &&
            (static_cast<size_t>(std::max(1, max_seq_len_)) <= (dsa_si.scores_buf_bytes / sizeof(float)));
        const int dsa_regime =
            (m1_dsa_sparse ? (m1_dsa_hist11 ? 3 : 2) : ((m1_dsa_splits > 1) ? 1 : 0)) |
            (m1_dsa_splits << 4) |
            ((page_balsa64_active_ && pb64_prune_consumer_ready_ && m1_dsa_sparse && dsa_pb64_fit && past_len >= 65536) ? (1 << 20) : 0) |
            // Audit A2: record whether per-head alpha is active for this step
            // (M=1 -> past_len + 1); bit 21 is free in this key (bits 0..1, 4..10, 20 used).
            dsa_alpha_regime_bit(has_per_head_alpha_, past_len, 1, dsa_per_head_alpha_n0_);
        if (dsa_regime != m1_dsa_graph_regime_ ||
            dsa_dynamic_pos_topk_ != m1_dsa_graph_dyn_pos_topk_ ||
            dsa_dynamic_k_min_ != m1_dsa_graph_dyn_k_min_) {
            destroy_m1_dsa_graphs();
            m1_dsa_graph_regime_ = dsa_regime;
            m1_dsa_graph_dyn_pos_topk_ = dsa_dynamic_pos_topk_;
            m1_dsa_graph_dyn_k_min_ = dsa_dynamic_k_min_;
        }
        warmup_dsa_fast_scratch(stream_);
        *h_dsa_pos_ = static_cast<int32_t>(past_len);
        HF_CUDA_CHECK(cudaMemcpyAsync(d_dsa_pos_, h_dsa_pos_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    }
    if (use_graphs && m1_gdp_graph_cder_dynamic_ != cder_dynamic_active) {
        for (size_t gb = 0; gb < blocks_.size(); ++gb) {
            if (blocks_[gb].spec.is_gdp && gb < m1_graph_b_.size() && m1_graph_b_[gb]) {
                (void)cudaGraphExecDestroy(m1_graph_b_[gb]);
                m1_graph_b_[gb] = nullptr;
            }
        }
        m1_gdp_graph_cder_dynamic_ = cder_dynamic_active;
    }

    auto emit_m1_moe_pre_dispatch = [&](int target_b) {
        const auto& tbw = blocks_[target_b];
        if (tbw.routed_down.is_exl3 && tbw.gate.is_exl3 &&
            tbw.routed_down.exl3.bits == tbw.gate.exl3.bits &&
            tbw.routed_down.cols == tbw.gate.cols &&
            (tbw.routed_down.rows % 128 == 0) && (tbw.gate.rows % 128 == 0)) {
            const hf::Exl3Linear* ws[2] = {&tbw.routed_down.exl3, &tbw.gate.exl3};
            float* ys[2] = {d_moe_in_, d_router_logits_};
            launch_exl3_matrix_linear_multi(ws, ys, 2, d_sc_in_, 1, d_scratch_bf16_, stream_);
        } else {
            launch_linear(tbw.routed_down, d_sc_in_, d_moe_in_, 1, false, d_scratch_bf16_, cublas_, stream_);
            launch_linear(tbw.gate, d_sc_in_, d_router_logits_, 1, false, d_scratch_bf16_, cublas_, stream_);
        }
        apply_runtime_lora_if_targeted(tbw.lora_slot_routed_down, d_sc_in_, d_moe_in_, 1, H, cfg_.moe_latent_dim);
        launch_nemochonk_router_topk(
            d_router_logits_, tbw.router_biases, cfg_.moe_bias_on_logits, cfg_.moe_routed_scale,
            d_topk_ids_, d_topk_weights_, 1, tbw.num_experts, cfg_.moe_top_k, stream_);
        if (psr_cap_ > 0 || psr_strict_zero_) {
            launch_nemochonk_psr_rerank(
                d_router_logits_, tbw.router_biases, cfg_.moe_bias_on_logits,
                moe_pool_.device_expert_to_slot(tbw.spec.moe_ordinal),
                cfg_.moe_routed_scale, d_topk_ids_, d_topk_weights_,
                1, tbw.num_experts, cfg_.moe_top_k,
                psr_cap_, psr_protect_,
                moe_pool_.device_psr_reranks_counter(), stream_, psr_strict_zero_);
        }
        moe_pool_.resolve_m1_slots_gpu(tbw.spec.moe_ordinal, d_topk_ids_, d_topk_weights_, stream_);
    };

    // Block 0 initial wide residual read(s)
    if (n_blocks > 0) {
        const auto& b0 = blocks_[0];
        if (b0.spec.ffn_type == FfnType::Moe) {
            launch_wide_res_dual_read_rmsnorm_local(
                d_streams_,
                b0.attn_conn.read_logit, b0.attn_conn.norm_w, d_mixed_,
                b0.shortcut_read_logit, b0.shortcut_norm_w, d_sc_in_,
                M, H, R_RES, cfg_.norm_eps, stream_);
        } else {
            launch_wide_res_read_rmsnorm(
                d_streams_, b0.attn_conn.read_logit, b0.attn_conn.norm_w,
                d_mixed_, M, H, R_RES, cfg_.norm_eps, stream_);
        }
    }

    static const bool pf_chunk_rocb_or_cublas =
        resolve_bool_env("NEFON_MOE_EXL3_ROCB_G8", false) ||
        (resolve_int_env("HF_EXL3_CUBLAS", 0) > 0);
    const bool pf_chunk_graph_call =
        prefill_chunk_graph_enabled_ && (M == max_chunk_) && (M > 8) &&
        !save_spec_hist && !all_token_logits && !do_dbg &&
        !prefill_profile_enabled_ && !audit_dumper_.enabled() &&
        !pf_chunk_rocb_or_cublas && !cder_dynamic_active &&
        (cfg_.num_moe_layers == 0 || moe_pool_.is_trunk_gpu_direct());
    bool moe_pre_dispatched = false;
    for (int b = 0; b < n_blocks; ++b) {
        if (M > 1 && (b & 3) == 0) check_cancelled(cancel_check);
        if (pf_chunk_graph_call && blocks_[b].spec.is_gdp) {
            int end_b = b;
            while (end_b < n_blocks && blocks_[end_b].spec.is_gdp) ++end_b;
            if (prefill_chunk_graph_segment_ok(b, end_b, M, past_len)) {
                run_prefill_gdp_segment_graphed(b, end_b, M, max_chunk_, past_len, /*is_superbatch=*/false);
                b = end_b - 1;
                continue;
            }
        }

        const float* next_r1 = d_final_read_logit_;
        const float* next_nw1 = d_final_norm_w_;
        float* next_out1 = d_mixed_;
        const float* next_r2 = nullptr;
        const float* next_nw2 = nullptr;
        float* next_out2 = nullptr;
        if (b + 1 < n_blocks) {
            const auto& nb = blocks_[b + 1];
            next_r1 = nb.attn_conn.read_logit;
            next_nw1 = nb.attn_conn.norm_w;
            next_out1 = d_mixed_;
            if (nb.spec.ffn_type == FfnType::Moe) {
                next_r2 = nb.shortcut_read_logit;
                next_nw2 = nb.shortcut_norm_w;
                next_out2 = d_sc_in_;
            }
        }

        const auto& bw = blocks_[b];
        const auto& spec = bw.spec;
        const bool fuse_next_moe =
            fuse_graph_ac && (b + 1 < n_blocks) && (blocks_[b + 1].spec.ffn_type == FfnType::Moe);
        const DecensorBlockDeviceView dec = has_decensor_loaded()
            ? decensor_gpu_.block_device_view(b, decensor_cfg_)
            : DecensorBlockDeviceView{};

        const bool capture_mixer_in_b =
            (spec.is_gdp && !cder_dynamic_active) || (!spec.is_gdp && m1_dsa_graph);
        if (M == 1 && use_graphs) {
            if (spec.ffn_type == FfnType::Moe) {
                if (!moe_pre_dispatched) {
                    // Graph A: Shortcut-MoE pre-dispatch (down_proj -> gate -> router_topk -> resolve_m1_slots_gpu)
                    if (!m1_graph_a_[b]) {
                        cudaGraph_t g = nullptr;
                        HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
                        emit_m1_moe_pre_dispatch(b);
                        HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
                        HF_CUDA_CHECK(cudaGraphInstantiate(&m1_graph_a_[b], g, nullptr, nullptr, 0));
                        HF_CUDA_CHECK(cudaGraphDestroy(g));
                    }
                    HF_CUDA_CHECK(cudaGraphLaunch(m1_graph_a_[b], stream_));
                    ++m1_graph_launches_;
                } else {
                    // Already pre-dispatched inside the previous block's Graph C/B tail.
                    moe_pre_dispatched = false;
                }

                moe_pool_.begin_route_m1_async(spec.moe_ordinal, d_moe_in_, stream_);
                ++shortcut_overlaps_;

                if (capture_mixer_in_b) {
                    // Graph B: GDP OR _dpos DSA Mixer + Fused Write/Read + SharedExperts + MoE VRAM-Hit Experts
                    if (!m1_graph_b_[b]) {
                        cudaGraph_t g = nullptr;
                        HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
                        run_mixer(bw, 1, past_len, /*save_spec_hist=*/false,
                                  /*dsa_use_dpos=*/!spec.is_gdp, m1_dsa_sparse, m1_dsa_hist11, m1_dsa_splits);
                        launch_wide_res_write_and_dual_read_rmsnorm(
                            d_streams_, d_sublayer_y_, nullptr,
                            bw.attn_conn.write_logit, bw.attn_conn.retention_logit, cfg_.wide_max_forget,
                            bw.ffn_conn.read_logit, bw.ffn_conn.norm_w, d_ffn_in_,
                            nullptr, nullptr, nullptr,
                            1, H, R_RES, cfg_.norm_eps, stream_);
                        const bool has_shexp_lora =
                            runtime_lora_slot_active(bw.lora_slot_shexp_w1) ||
                            runtime_lora_slot_active(bw.lora_slot_shexp_w2);
                        if (bw.shexp_w1.is_exl3 && bw.shexp_w2.is_exl3 && !has_shexp_lora) {
                            launch_exl3_ffn_clamped_relu2(
                                bw.shexp_w1.exl3, bw.shexp_w2.exl3, d_ffn_in_, d_shexp_out_, 1,
                                cfg_.squared_relu_tanh_clamp_scale, d_scratch_bf16_, stream_);
                        } else {
                            launch_linear(bw.shexp_w1, d_ffn_in_, d_shexp_inter_, 1, false, d_scratch_bf16_, cublas_, stream_);
                            apply_runtime_lora_clamped_relu2_if_targeted(
                                bw.lora_slot_shexp_w1, d_ffn_in_, d_shexp_inter_, 1, H, sh_ff,
                                cfg_.squared_relu_tanh_clamp_scale);
                            launch_linear(bw.shexp_w2, d_shexp_inter_, d_shexp_out_, 1, false, d_scratch_bf16_, cublas_, stream_);
                            apply_runtime_lora_if_targeted(bw.lora_slot_shexp_w2, d_shexp_inter_, d_shexp_out_, 1, sh_ff, H);
                        }
                        moe_pool_.launch_m1_hits_gpu(spec.moe_ordinal, d_moe_in_, d_moe_out_, stream_);
                        HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
                        HF_CUDA_CHECK(cudaGraphInstantiate(&m1_graph_b_[b], g, nullptr, nullptr, 0));
                        HF_CUDA_CHECK(cudaGraphDestroy(g));
                    }
                    HF_CUDA_CHECK(cudaGraphLaunch(m1_graph_b_[b], stream_));
                    ++m1_graph_launches_;
                } else {
                    run_mixer(bw, 1, past_len, /*save_spec_hist=*/false);
                    if (!m1_graph_b_[b]) {
                        cudaGraph_t g = nullptr;
                        HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
                        launch_wide_res_write_and_dual_read_rmsnorm(
                            d_streams_, d_sublayer_y_, nullptr,
                            bw.attn_conn.write_logit, bw.attn_conn.retention_logit, cfg_.wide_max_forget,
                            bw.ffn_conn.read_logit, bw.ffn_conn.norm_w, d_ffn_in_,
                            nullptr, nullptr, nullptr,
                            1, H, R_RES, cfg_.norm_eps, stream_);
                        const bool has_shexp_lora =
                            runtime_lora_slot_active(bw.lora_slot_shexp_w1) ||
                            runtime_lora_slot_active(bw.lora_slot_shexp_w2);
                        if (bw.shexp_w1.is_exl3 && bw.shexp_w2.is_exl3 && !has_shexp_lora) {
                            launch_exl3_ffn_clamped_relu2(
                                bw.shexp_w1.exl3, bw.shexp_w2.exl3, d_ffn_in_, d_shexp_out_, 1,
                                cfg_.squared_relu_tanh_clamp_scale, d_scratch_bf16_, stream_);
                        } else {
                            launch_linear(bw.shexp_w1, d_ffn_in_, d_shexp_inter_, 1, false, d_scratch_bf16_, cublas_, stream_);
                            apply_runtime_lora_clamped_relu2_if_targeted(
                                bw.lora_slot_shexp_w1, d_ffn_in_, d_shexp_inter_, 1, H, sh_ff,
                                cfg_.squared_relu_tanh_clamp_scale);
                            launch_linear(bw.shexp_w2, d_shexp_inter_, d_shexp_out_, 1, false, d_scratch_bf16_, cublas_, stream_);
                            apply_runtime_lora_if_targeted(bw.lora_slot_shexp_w2, d_shexp_inter_, d_shexp_out_, 1, sh_ff, H);
                        }
                        moe_pool_.launch_m1_hits_gpu(spec.moe_ordinal, d_moe_in_, d_moe_out_, stream_);
                        HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
                        HF_CUDA_CHECK(cudaGraphInstantiate(&m1_graph_b_[b], g, nullptr, nullptr, 0));
                        HF_CUDA_CHECK(cudaGraphDestroy(g));
                    }
                    HF_CUDA_CHECK(cudaGraphLaunch(m1_graph_b_[b], stream_));
                    ++m1_graph_launches_;
                }

                // 12-thread AVX-512 CPU misses run concurrently with Graph B above!
                moe_pool_.finish_m1_layer(spec.moe_ordinal, d_moe_in_, d_moe_out_, stream_);

                // Graph C: routed_expert_norm + routed_expert_up_proj + fused wide_res_write[_decensor]_and_dual_read
                //          (+ optional next-block Graph A pre-dispatch tail)
                if (!m1_graph_c_[b]) {
                    cudaGraph_t g = nullptr;
                    HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
                    launch_rmsnorm_f32(d_moe_out_, bw.routed_norm, d_moe_out_, 1, cfg_.moe_latent_dim, cfg_.norm_eps, stream_);
                    launch_linear(bw.routed_up, d_moe_out_, d_routed_out_, 1, false, d_scratch_bf16_, cublas_, stream_);
                    apply_runtime_lora_if_targeted(bw.lora_slot_routed_up, d_moe_out_, d_routed_out_, 1, cfg_.moe_latent_dim, H);
                    if (dec.valid()) {
                        launch_wide_res_write_decensor_and_dual_read_rmsnorm(
                            d_streams_, d_shexp_out_, d_routed_out_,
                            bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit, cfg_.wide_max_forget,
                            dec.directions, dec.thresholds, dec.layer_weight, dec.mode_strength,
                            dec.rank, dec.threshold_scale,
                            next_r1, next_nw1, next_out1,
                            next_r2, next_nw2, next_out2,
                            1, H, R_RES, cfg_.norm_eps, stream_);
                    } else {
                        launch_wide_res_write_and_dual_read_rmsnorm(
                            d_streams_, d_shexp_out_, d_routed_out_,
                            bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit, cfg_.wide_max_forget,
                            next_r1, next_nw1, next_out1,
                            next_r2, next_nw2, next_out2,
                            1, H, R_RES, cfg_.norm_eps, stream_);
                    }
                    if (fuse_next_moe) {
                        emit_m1_moe_pre_dispatch(b + 1);
                    }
                    HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
                    HF_CUDA_CHECK(cudaGraphInstantiate(&m1_graph_c_[b], g, nullptr, nullptr, 0));
                    HF_CUDA_CHECK(cudaGraphDestroy(g));
                }
                HF_CUDA_CHECK(cudaGraphLaunch(m1_graph_c_[b], stream_));
                ++m1_graph_launches_;
                if (fuse_next_moe) {
                    moe_pre_dispatched = true;
                }
                continue;
            }

            if (capture_mixer_in_b) {
                // Graph B for GDP/DSA + Dense or GDP/DSA + None (+ optional next-block Graph A pre-dispatch tail)
                if (!m1_graph_b_[b]) {
                    cudaGraph_t g = nullptr;
                    HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
                    run_block_multi(b, 1, past_len, false, true,
                                    next_r1, next_nw1, next_out1,
                                    next_r2, next_nw2, next_out2,
                                    /*dsa_use_dpos=*/!spec.is_gdp, m1_dsa_sparse, m1_dsa_hist11, m1_dsa_splits);
                    if (fuse_next_moe) {
                        emit_m1_moe_pre_dispatch(b + 1);
                    }
                    HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
                    HF_CUDA_CHECK(cudaGraphInstantiate(&m1_graph_b_[b], g, nullptr, nullptr, 0));
                    HF_CUDA_CHECK(cudaGraphDestroy(g));
                }
                HF_CUDA_CHECK(cudaGraphLaunch(m1_graph_b_[b], stream_));
                ++m1_graph_launches_;
                if (fuse_next_moe) {
                    moe_pre_dispatched = true;
                }
                continue;
            }
        }

        // Eager execution (M > 1, or M == 1 without graph capture)
        int next_dsa_qo = -1;
        if (M > 8 && dsa_kv_cross_prefetch_ && dsa_kv_is_host_ &&
            !h_dsa_kv_pageable_ && dsa_host_stage_opt_ == 0 && !spec.is_gdp && !pf_chunk_graph_call) {
            for (int nb = b + 1; nb < n_blocks; ++nb) {
                if (!blocks_[nb].spec.is_gdp) {
                    next_dsa_qo = blocks_[nb].spec.dsa_ordinal;
                    break;
                }
            }
        }
        run_block_multi(b, M, past_len, save_spec_hist, /*read_already_done=*/true,
                        next_r1, next_nw1, next_out1,
                        next_r2, next_nw2, next_out2,
                        false, false, false, 1, next_dsa_qo);
        if (do_dbg) {
            char buf[48];
            std::snprintf(buf, sizeof(buf), "blk%02d(%s,%s)", b, spec.is_gdp ? "GDP" : "DSA",
                          spec.ffn_type == FfnType::Moe ? "MoE" : (spec.ffn_type == FfnType::Dense ? "Dns" : "Non"));
            dbg_vec(buf, d_streams_ + size_t(M - 1) * size_t(R_RES * H), R_RES * H);
            if (b == 0 || b == 1 || b == 5 || b == 6) {
                dbg_vec("  sublayer_y", d_sublayer_y_ + size_t(M - 1) * size_t(H), H);
                if (spec.ffn_type == FfnType::Moe) {
                    dbg_vec("  moe_out_lat", d_moe_out_ + size_t(M - 1) * size_t(cfg_.moe_latent_dim), cfg_.moe_latent_dim);
                    dbg_vec("  routed_out", d_routed_out_ + size_t(M - 1) * size_t(H), H);
                    dbg_vec("  shexp_out", d_shexp_out_ + size_t(M - 1) * size_t(H), H);
                }
            }
        }
    }
    wait_clear_kv_prefetch();
    if (page_balsa64_active_ && m1_dsa_graph) {
        refresh_page_balsa64_tail_pages(past_len, 1);
    }

    set_cur_pos(cur_pos_ + M);
    if (cfg_.num_moe_layers > 0) {
        moe_pool_.record_tokens_processed(static_cast<uint64_t>(M));
    }

    if (n_blocks == 0) {
        launch_wide_res_read_rmsnorm(
            d_streams_, d_final_read_logit_, d_final_norm_w_,
            d_mixed_, M, H, R_RES, cfg_.norm_eps, stream_);
        if (prof_chunk_active_) prof_mark(kProfNorms);
    }

    // Populate MTP-3 KV & indexer K cache during eval_prefill / eval_step using exact trunk
    // hidden states BEFORE overwriting d_last_trunk_hidden_.
    // Note: for save_spec_hist (verify_draft_tokens), verify_draft_tokens commits only the
    // accepted prefix [0..n_acc] into MTP KV after checking acceptance.
    if (has_mtp() && !save_spec_hist && d_mtp_kv_cache_ && d_mtp_idx_k_cache_) {
        if (past_len > 0 && mtp_kv_pos_ == past_len - 1 && d_last_trunk_hidden_) {
            populate_mtp_kv_batch(&tokens[0], d_last_trunk_hidden_, 1, mtp_kv_pos_);
            mtp_kv_pos_ = std::min(max_seq_len_, mtp_kv_pos_ + 1);
        }
        if (M > 1) {
            populate_mtp_kv_batch(tokens + 1, d_mixed_, M - 1, mtp_kv_pos_);
            mtp_kv_pos_ = std::min(max_seq_len_, mtp_kv_pos_ + (M - 1));
        }
    }

    // Save trunk hidden state(s) for MTP-3 before LM head
    if (mtp_.loaded) {
        if (save_spec_hist && d_verify_hiddens_ && M <= verify_buf_rows_) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_verify_hiddens_, d_mixed_,
                size_t(M) * size_t(H) * sizeof(float),
                cudaMemcpyDeviceToDevice, stream_));
        } else if (d_last_trunk_hidden_) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_last_trunk_hidden_, d_mixed_ + size_t(M - 1) * size_t(H),
                size_t(H) * sizeof(float),
                cudaMemcpyDeviceToDevice, stream_));
        }
    }
    if (prof_chunk_active_) prof_mark(kProfOther);

    if (!compute_logits) {
        return;
    }

    const int n_out = (all_token_logits && M <= verify_buf_rows_) ? M : 1;
    if (n_out == 1) {
        const float* x_head = d_mixed_ + size_t(M - 1) * size_t(H);
        const bool want_d_logits = return_logits || skip_host_sync_if_no_copy;
        if (!want_d_logits) {
            last_logits_rows_ = 0;
            last_logits_selected_row_ = 0;
            // Greedy argmax fast-path: skips full vocab_size D2H copy
            if (use_graphs && M == 1) {
                if (m1_head_argmax_graph_ &&
                    (m1_head_argmax_graph_banned_tok_ != greedy_banned_tok_ ||
                     m1_head_argmax_graph_banned_tok2_ != greedy_banned_tok2_)) {
                    (void)cudaGraphExecDestroy(m1_head_argmax_graph_);
                    m1_head_argmax_graph_ = nullptr;
                }
                if (!m1_head_argmax_graph_) {
                    cudaGraph_t g = nullptr;
                    HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
                    if (lm_head_654_active_) {
                        dispatch_lm_head_m654(d_mixed_, d_logits_, 1);
                        if (mask_reserved_992_995_) {
                            launch_mask_reserved_logits_992_995(d_logits_, 1, cfg_.vocab_size, stream_);
                        }
                        launch_argmax_batch(d_logits_, d_argmax_, 1, cfg_.vocab_size, stream_, greedy_banned_tok_,
                                            d_argmax_stage_vals_, d_argmax_stage_idx_, mask_reserved_992_995_, greedy_banned_tok2_);
                    } else if (w_output_.is_exl3) {
                        launch_exl3_matrix_argmax(
                            w_output_.exl3, d_mixed_, d_argmax_scratch_, d_argmax_, d_scratch_bf16_,
                            stream_, -1, greedy_banned_tok_, mask_reserved_992_995_, greedy_banned_tok2_);
                    } else if (has_greedy_ban()) {
                        launch_linear(w_output_, d_mixed_, d_logits_, 1, false, d_scratch_bf16_, cublas_, stream_);
                        if (mask_reserved_992_995_) {
                            launch_mask_reserved_logits_992_995(d_logits_, 1, cfg_.vocab_size, stream_);
                        }
                        launch_argmax_batch(d_logits_, d_argmax_, 1, cfg_.vocab_size, stream_, greedy_banned_tok_,
                                            nullptr, nullptr, mask_reserved_992_995_, greedy_banned_tok2_);
                    } else if (w_output_.is_q4) {
                        Q4TrunkWeight q4_out{
                            const_cast<uint8_t*>(static_cast<const uint8_t*>(w_output_.ptr)),
                            const_cast<uint16_t*>(reinterpret_cast<const uint16_t*>(w_output_.ue8m0_scales)),
                            w_output_.rows, w_output_.cols};
                        launch_q4_trunk_gemv_argmax_f32(
                            q4_out, d_mixed_, d_argmax_, nullptr,
                            d_q4_argmax_vals_, d_q4_argmax_idx_, stream_, mask_reserved_992_995_);
                    } else if (lm_head_screen_.valid()) {
                        if (mask_reserved_992_995_) {
                            launch_linear(w_output_, d_mixed_, d_logits_, 1, false, d_scratch_bf16_, cublas_, stream_);
                            launch_mask_reserved_logits_992_995(d_logits_, 1, cfg_.vocab_size, stream_);
                            launch_argmax_batch(d_logits_, d_argmax_, 1, cfg_.vocab_size, stream_, greedy_banned_tok_,
                                                d_argmax_stage_vals_, d_argmax_stage_idx_, true, greedy_banned_tok2_);
                        } else {
                            launch_nemochonk_lm_head_screen_argmax(
                                lm_head_screen_, w_output_, d_mixed_,
                                d_argmax_scratch_, d_argmax_, stream_);
                        }
                    } else if (w_output_.is_fp8) {
                        launch_mxfp8_gemv_argmax_f32(
                            static_cast<const uint8_t*>(w_output_.ptr), w_output_.ue8m0_scales,
                            d_mixed_, d_argmax_scratch_, d_argmax_, cfg_.vocab_size, H, stream_, mask_reserved_992_995_);
                    } else {
                        launch_bf16_gemv_argmax_f32(
                            static_cast<const uint16_t*>(w_output_.ptr),
                            d_mixed_, d_argmax_scratch_, d_argmax_, cfg_.vocab_size, H, stream_, mask_reserved_992_995_);
                    }
                    HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
                    HF_CUDA_CHECK(cudaGraphInstantiate(&m1_head_argmax_graph_, g, nullptr, nullptr, 0));
                    HF_CUDA_CHECK(cudaGraphDestroy(g));
                    m1_head_argmax_graph_banned_tok_ = greedy_banned_tok_;
                    m1_head_argmax_graph_banned_tok2_ = greedy_banned_tok2_;
                }
                HF_CUDA_CHECK(cudaGraphLaunch(m1_head_argmax_graph_, stream_));
                ++m1_graph_launches_;
            } else {
                if (lm_head_654_active_) {
                    dispatch_lm_head_m654(x_head, d_logits_, 1);
                    if (mask_reserved_992_995_) {
                        launch_mask_reserved_logits_992_995(d_logits_, 1, cfg_.vocab_size, stream_);
                    }
                    launch_argmax_batch(d_logits_, d_argmax_, 1, cfg_.vocab_size, stream_, greedy_banned_tok_,
                                        d_argmax_stage_vals_, d_argmax_stage_idx_, mask_reserved_992_995_, greedy_banned_tok2_);
                } else if (w_output_.is_exl3) {
                    launch_exl3_matrix_argmax(
                        w_output_.exl3, x_head, d_argmax_scratch_, d_argmax_, d_scratch_bf16_,
                        stream_, -1, greedy_banned_tok_, mask_reserved_992_995_, greedy_banned_tok2_);
                } else if (has_greedy_ban()) {
                    launch_linear(w_output_, x_head, d_logits_, 1, false, d_scratch_bf16_, cublas_, stream_);
                    if (mask_reserved_992_995_) {
                        launch_mask_reserved_logits_992_995(d_logits_, 1, cfg_.vocab_size, stream_);
                    }
                    launch_argmax_batch(d_logits_, d_argmax_, 1, cfg_.vocab_size, stream_, greedy_banned_tok_,
                                        nullptr, nullptr, mask_reserved_992_995_, greedy_banned_tok2_);
                } else if (w_output_.is_q4) {
                    Q4TrunkWeight q4_out{
                        const_cast<uint8_t*>(static_cast<const uint8_t*>(w_output_.ptr)),
                        const_cast<uint16_t*>(reinterpret_cast<const uint16_t*>(w_output_.ue8m0_scales)),
                        w_output_.rows, w_output_.cols};
                    launch_q4_trunk_gemv_argmax_f32(
                        q4_out, x_head, d_argmax_, nullptr,
                        d_q4_argmax_vals_, d_q4_argmax_idx_, stream_, mask_reserved_992_995_);
                } else if (lm_head_screen_.valid()) {
                    if (mask_reserved_992_995_) {
                        launch_linear(w_output_, x_head, d_logits_, 1, false, d_scratch_bf16_, cublas_, stream_);
                        launch_mask_reserved_logits_992_995(d_logits_, 1, cfg_.vocab_size, stream_);
                        launch_argmax_batch(d_logits_, d_argmax_, 1, cfg_.vocab_size, stream_, greedy_banned_tok_,
                                            d_argmax_stage_vals_, d_argmax_stage_idx_, true, greedy_banned_tok2_);
                    } else {
                        launch_nemochonk_lm_head_screen_argmax(
                            lm_head_screen_, w_output_, x_head,
                            d_argmax_scratch_, d_argmax_, stream_);
                    }
                } else if (w_output_.is_fp8) {
                    launch_mxfp8_gemv_argmax_f32(
                        static_cast<const uint8_t*>(w_output_.ptr), w_output_.ue8m0_scales,
                        x_head, d_argmax_scratch_, d_argmax_, cfg_.vocab_size, H, stream_, mask_reserved_992_995_);
                } else {
                    launch_bf16_gemv_argmax_f32(
                        static_cast<const uint16_t*>(w_output_.ptr),
                        x_head, d_argmax_scratch_, d_argmax_, cfg_.vocab_size, H, stream_, mask_reserved_992_995_);
                }
            }
        } else {
            if (do_dbg) dbg_vec("final_x_head", x_head, H);
            if (use_graphs && M == 1) {
                if (m1_head_logits_graph_ &&
                    (m1_head_logits_graph_banned_tok_ != greedy_banned_tok_ ||
                     m1_head_logits_graph_banned_tok2_ != greedy_banned_tok2_)) {
                    (void)cudaGraphExecDestroy(m1_head_logits_graph_);
                    m1_head_logits_graph_ = nullptr;
                }
                if (!m1_head_logits_graph_) {
                    cudaGraph_t g = nullptr;
                    HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
                    if (lm_head_654_active_) {
                        dispatch_lm_head_m654(d_mixed_, d_logits_, 1);
                    } else {
                        launch_linear(w_output_, d_mixed_, d_logits_, 1, false, d_scratch_bf16_, cublas_, stream_);
                    }
                    if (mask_reserved_992_995_) {
                        launch_mask_reserved_logits_992_995(d_logits_, 1, cfg_.vocab_size, stream_);
                    }
                    launch_argmax_batch(d_logits_, d_argmax_, 1, cfg_.vocab_size, stream_, greedy_banned_tok_,
                                        nullptr, nullptr, mask_reserved_992_995_, greedy_banned_tok2_);
                    HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
                    HF_CUDA_CHECK(cudaGraphInstantiate(&m1_head_logits_graph_, g, nullptr, nullptr, 0));
                    HF_CUDA_CHECK(cudaGraphDestroy(g));
                    m1_head_logits_graph_banned_tok_ = greedy_banned_tok_;
                    m1_head_logits_graph_banned_tok2_ = greedy_banned_tok2_;
                }
                HF_CUDA_CHECK(cudaGraphLaunch(m1_head_logits_graph_, stream_));
                ++m1_graph_launches_;
            } else {
                if (lm_head_654_active_) {
                    dispatch_lm_head_m654(x_head, d_logits_, 1);
                } else {
                    launch_linear(w_output_, x_head, d_logits_, 1, false, d_scratch_bf16_, cublas_, stream_);
                }
                if (mask_reserved_992_995_) {
                    launch_mask_reserved_logits_992_995(d_logits_, 1, cfg_.vocab_size, stream_);
                }
                launch_argmax_batch(d_logits_, d_argmax_, 1, cfg_.vocab_size, stream_, greedy_banned_tok_,
                                    nullptr, nullptr, mask_reserved_992_995_, greedy_banned_tok2_);
            }
            if (do_dbg) dbg_vec("logits", d_logits_, cfg_.vocab_size);
            if (d_vocab_ema_ != nullptr && draft_sl_n_ > 0) {
                launch_vocab_softmax_ema_f32(
                    d_logits_, d_vocab_ema_, 1, cfg_.vocab_size, draft_sl_decay_, stream_, d_argmax_scratch_);
                draft_sl_since_ += 1;
            }
            if (prof_chunk_active_) prof_mark(kProfLmHead);
            if (return_logits) {
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    h_logits_.data(), d_logits_,
                    size_t(cfg_.vocab_size) * sizeof(float),
                    cudaMemcpyDeviceToHost, stream_));
            }
            last_logits_rows_ = 1;
            last_logits_selected_row_ = 0;
        }
        if (h_argmax_out) {
            if (h_verify_argmax_) {
                HF_CUDA_CHECK(cudaMemcpyAsync(h_verify_argmax_, d_argmax_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
                *h_argmax_out = h_verify_argmax_[0];
                return;
            }
            HF_CUDA_CHECK(cudaMemcpyAsync(h_argmax_out, d_argmax_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        }
    } else {
        if (lm_head_654_active_) {
            dispatch_lm_head_m654(d_mixed_, d_logits_, n_out);
        } else {
            launch_linear(w_output_, d_mixed_, d_logits_, n_out, false, d_scratch_bf16_, cublas_, stream_);
        }
        if (mask_reserved_992_995_) {
            launch_mask_reserved_logits_992_995(d_logits_, n_out, cfg_.vocab_size, stream_);
        }
        if (h_argmax_out != nullptr) {
            launch_argmax_batch(d_logits_, d_argmax_, n_out, cfg_.vocab_size, stream_, greedy_banned_tok_,
                                nullptr, nullptr, mask_reserved_992_995_, greedy_banned_tok2_);
        }
        last_logits_rows_ = n_out;
        last_logits_selected_row_ = 0;
        if (return_logits) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                h_verify_logits_.data(), d_logits_,
                size_t(n_out) * size_t(cfg_.vocab_size) * sizeof(float),
                cudaMemcpyDeviceToHost, stream_));
        }
        if (h_argmax_out) {
            if (h_verify_argmax_) {
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    h_verify_argmax_, d_argmax_, size_t(n_out) * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, stream_));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
                std::memcpy(h_argmax_out, h_verify_argmax_, size_t(n_out) * sizeof(int32_t));
                return;
            }
            HF_CUDA_CHECK(cudaMemcpyAsync(
                h_argmax_out, d_argmax_, size_t(n_out) * sizeof(int32_t),
                cudaMemcpyDeviceToHost, stream_));
        }
    }
    if (return_logits || h_argmax_out != nullptr || !skip_host_sync_if_no_copy) {
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
}

void NemoChonkEngine::eval_prefill(
    const int64_t* tokens,
    int n_tokens,
    int start_pos,
    const std::function<bool()>& cancel_check,
    bool cancel_at_chunk_boundary_only)
{
    if (!initialized_) {
        throw std::runtime_error("NemoChonkEngine::eval_prefill: engine not initialized");
    }
    if (n_tokens <= 0) return;
    if (!tokens) {
        throw std::invalid_argument("NemoChonkEngine::eval_prefill: null tokens");
    }
    last_verify_valid_ = false;
    last_prefill_reused_ = 0;
    last_prefill_ckpt_evicted_ = false;
    last_restore_had_evicted_ = false;
    mtp_row0_valid_pos_ = -1;
    mtp_row0_valid_tok_ = -1;

    if (mtp_nanospec_.valid()) {
        mtp_nanospec_.ingest_tokens(tokens, n_tokens, stream_);
    }

    int eval_offset = 0;
    if (start_pos == 0) {
        bool already_matches =
            (cur_pos_ > 0 && cur_pos_ < n_tokens &&
             active_prefix_adapter_hash_ == active_adapter_state_hash());
        if (already_matches) {
            for (int i = 0; i < cur_pos_; ++i) {
                if (history_ids_[i] != tokens[i]) {
                    already_matches = false;
                    break;
                }
            }
        }
        if (already_matches) {
            eval_offset = cur_pos_;
            // Design B + D: touch matched chain root-last on live hits and refresh session LRU on disk.
            if (!in_guest_mode_ && cur_pos_ >= PREFIX_BLOCK_TOKENS &&
                (prefix_kv_bytes_budget_ > 0 || prefix_state_bytes_budget_ > 0)) {
                const int n_live_blks = cur_pos_ / PREFIX_BLOCK_TOKENS;
                Hash128 live_leaf{};
                {
                    std::lock_guard<std::mutex> lk(prefix_mtx_);
                    std::vector<Hash128> live_hashes;
                    resolve_prefix_hashes_locked(tokens, n_live_blks, live_hashes);
                    touch_chain_root_last_locked(live_hashes, n_live_blks);
                    if (!live_hashes.empty()) live_leaf = live_hashes.back();
                }
                if (disk_spill_.enabled() && !live_leaf.is_zero()) {
                    (void)disk_spill_.touch_session(live_leaf);
                }
            }
        } else {
            if (cur_pos_ > 0) reset_sequence();
            const int restored = restore_longest_prefix(tokens, n_tokens - 1);
            eval_offset = restored;
        }
    } else {
        if (start_pos < cur_pos_) {
            truncate_to(start_pos);
        } else if (start_pos > cur_pos_) {
            throw std::invalid_argument("NemoChonkEngine::eval_prefill: start_pos > current_seq_len");
        }
        eval_offset = start_pos;
    }
    last_prefill_reused_ = std::max(0, eval_offset);
    last_prefill_ckpt_evicted_ = last_restore_had_evicted_;

    const int rem = n_tokens - eval_offset;
    const bool want_prefix_snap =
        !in_guest_mode_ && (prefix_kv_bytes_budget_ > 0 || prefix_state_bytes_budget_ > 0);
    const int prefill_start_pos = cur_pos_;
    const int final_target_pos = cur_pos_ + rem;
    const int final_aligned_pos = (final_target_pos / PREFIX_BLOCK_TOKENS) * PREFIX_BLOCK_TOKENS;

    // Collect any explicit cache_control breakpoint boundaries (aligned to 256-token blocks)
    // plus the final aligned boundary of this prefill.
    std::vector<int> snap_targets;
    if (want_prefix_snap) {
        for (int bp : pending_prefix_breakpoints_) {
            const int aligned = (bp / PREFIX_BLOCK_TOKENS) * PREFIX_BLOCK_TOKENS;
            if (aligned > prefill_start_pos && aligned <= final_aligned_pos) {
                snap_targets.push_back(aligned);
            }
        }
        if (final_aligned_pos > prefill_start_pos) {
            snap_targets.push_back(final_aligned_pos);
        }
        std::sort(snap_targets.begin(), snap_targets.end());
        snap_targets.erase(std::unique(snap_targets.begin(), snap_targets.end()), snap_targets.end());
    }
    pending_prefix_breakpoints_.clear();
    size_t next_snap_idx = 0;
    int last_snap_pos = prefill_start_pos;

    if (prefill_profile_enabled_) {
        prof_reset_totals();
    }

    int off = 0;
    const bool use_sb = (moe_super_batch_ >= 2 * max_chunk_) && moe_pool_.is_trunk_gpu_direct();
    while (off < rem) {
        check_cancelled(cancel_check);
        const int step_cap = use_sb ? moe_super_batch_ : max_chunk_;
        int m = std::min(step_cap, rem - off);
        while (next_snap_idx < snap_targets.size() && snap_targets[next_snap_idx] <= cur_pos_) {
            ++next_snap_idx;
        }
        // Align chunk when crossing an explicit cache_control boundary or the final 256-token boundary.
        if (next_snap_idx < snap_targets.size() && cur_pos_ + m > snap_targets[next_snap_idx]) {
            m = snap_targets[next_snap_idx] - cur_pos_;
        }
        if (use_sb && m > max_chunk_ && (m % max_chunk_) != 0) {
            m = (m / max_chunk_) * max_chunk_;
        }
        const bool is_last = (off + m == rem);
        const bool is_snap_boundary =
            (next_snap_idx < snap_targets.size() && cur_pos_ + m == snap_targets[next_snap_idx]);
        const int64_t peek_next = (off + m < rem) ? tokens[eval_offset + off + m] : -1;
        const int chunk_start_pos = cur_pos_;
        const std::function<bool()> mid_chunk_cancel =
            cancel_at_chunk_boundary_only ? std::function<bool()>{} : cancel_check;
        try {
            if (use_sb && m >= 512 && (m % max_chunk_) == 0) {
                forward_prefill_superbatch(
                    tokens + eval_offset + off, m,
                    /*compute_logits=*/is_last,
                    /*return_logits=*/is_last,
                    mid_chunk_cancel,
                    /*skip_host_sync_if_no_copy=*/!is_last,
                    peek_next);
            } else {
                forward_chunk(tokens + eval_offset + off, m,
                              /*compute_logits=*/is_last,
                              /*return_logits=*/is_last,
                              /*all_token_logits=*/false,
                              /*save_spec_hist=*/false,
                              nullptr,
                              (m == 1 ? std::function<bool()>{} : mid_chunk_cancel),
                              /*skip_host_sync_if_no_copy=*/!is_last,
                              peek_next);
            }
        } catch (const NemoChonkCancelled&) {
            // Clear touched resident blocks on mid-chunk cancel and reset cleanly to COLD.
            dirty_kv_write(chunk_start_pos, m, (has_mtp() && chunk_start_pos > 0) ? (chunk_start_pos - 1) : 0, m + 1);
            reset_sequence();
            throw;
        } catch (...) {
            clear_session_on_error();
            throw;
        }
        if (prof_chunk_active_) {
            prof_flush();
            prof_chunk_active_ = false;
            prof_tokens_ += m;
            ++prof_chunks_;
        }
        // Design B: 8K prefill checkpoint ladder at natural super-batch ends (no extra chunk splits).
        const bool ladder = want_prefix_snap &&
                            (cur_pos_ % PREFIX_BLOCK_TOKENS == 0) &&
                            (cur_pos_ - last_snap_pos >= 8192);
        if (is_snap_boundary || ladder) {
            save_prefix_boundaries(
                last_snap_pos, cur_pos_, -1,
                is_snap_boundary ? CkptKind::Prompt : CkptKind::Ladder);
            last_snap_pos = cur_pos_;
            if (is_snap_boundary) ++next_snap_idx;
        }
        off += m;
    }

    if (prefill_profile_enabled_) {
        prof_print_summary();
    }

    if (draft_sl_n_ > 0) {
        draft_sl_refreshes_ = 0;
        refresh_draft_shortlist();
    }
}

void NemoChonkEngine::queue_topk_logprobs(
    const float* d_logits, int M, int top_logprobs, const int32_t* d_target_ids)
{
    launch_extract_topk_logprobs(
        d_logits, M, cfg_.vocab_size, std::min(top_logprobs, 20), d_target_ids, d_verify_topk_lp_, stream_);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    HF_CUDA_CHECK(cudaMemcpyAsync(
        h_verify_topk_lp_, d_verify_topk_lp_, size_t(M) * sizeof(TopKLogprobRowOut),
        cudaMemcpyDeviceToHost, stream_));
}

void NemoChonkEngine::run_gpu_sampler(
    int M,
    const NemoChonkSampleParams& sp,
    const int64_t* draft_ids,
    int draft_k,
    GpuSampleRowOut* out_host,
    int top_logprobs,
    bool already_sampled)
{
    const int V = cfg_.vocab_size;
    const bool want_lp = want_gpu_topk_logprobs(top_logprobs, /*return_logits=*/false, M);
    const float* d_lp_logits = d_logits_;
    auto finish = [&]() {
        if (want_lp) {
            nemochonk_gather_sample_tokens_kernel<<<1, 32, 0, stream_>>>(d_sample_out_, d_verify_lp_tgt_ids_, M);
            HF_CUDA_CHECK(cudaPeekAtLastError());
            queue_topk_logprobs(d_lp_logits, M, top_logprobs, d_verify_lp_tgt_ids_);
        }
        GpuSampleRowOut* dst = h_sample_out_ ? h_sample_out_ : out_host;
        HF_CUDA_CHECK(cudaMemcpyAsync(
            dst, d_sample_out_, size_t(M) * sizeof(GpuSampleRowOut),
            cudaMemcpyDeviceToHost, stream_));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        if (dst != out_host) std::memcpy(out_host, dst, size_t(M) * sizeof(GpuSampleRowOut));
    };
    if (already_sampled) {
        finish();
        return;
    }
    const int n_drafts = (draft_ids != nullptr && draft_k > 0)
        ? std::min({draft_k, MAX_SPEC_K, std::max(0, verify_buf_rows_ - 1)})
        : 0;
    if (n_drafts > 0 && d_sample_draft_ids_ != nullptr && h_sample_draft_ids_ != nullptr) {
        for (int i = 0; i < n_drafts; ++i) h_sample_draft_ids_[i] = static_cast<int32_t>(draft_ids[i]);
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_sample_draft_ids_, h_sample_draft_ids_, size_t(n_drafts) * sizeof(int32_t),
            cudaMemcpyHostToDevice, stream_));
    }

    const bool has_pen_coeff =
        (std::fabs(sp.repetition_penalty - 1.0f) > 1e-5f) ||
        (std::fabs(sp.presence_penalty) > 1e-5f) ||
        (std::fabs(sp.frequency_penalty) > 1e-5f);
    const int n_pen = (has_pen_coeff && sp.penalty_token_ids && sp.penalty_token_counts && sp.num_penalty_tokens > 0)
        ? sp.num_penalty_tokens : 0;
    const int n_bias = (sp.logit_bias_ids && sp.logit_bias_vals && sp.num_logit_bias > 0)
        ? sp.num_logit_bias : 0;

    if (n_pen > pen_cap_) {
        if (d_pen_ids_) (void)cudaFree(d_pen_ids_);
        if (d_pen_counts_) (void)cudaFree(d_pen_counts_);
        pen_cap_ = std::max(n_pen, std::max(256, pen_cap_ * 2));
        HF_CUDA_CHECK(cudaMalloc(&d_pen_ids_, size_t(pen_cap_) * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&d_pen_counts_, size_t(pen_cap_) * sizeof(int32_t)));
    }
    if (n_bias > bias_cap_) {
        if (d_bias_ids_) (void)cudaFree(d_bias_ids_);
        if (d_bias_vals_) (void)cudaFree(d_bias_vals_);
        bias_cap_ = std::max(n_bias, std::max(64, bias_cap_ * 2));
        HF_CUDA_CHECK(cudaMalloc(&d_bias_ids_, size_t(bias_cap_) * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&d_bias_vals_, size_t(bias_cap_) * sizeof(float)));
    }

    if (n_pen > 0) {
        HF_CUDA_CHECK(cudaMemcpyAsync(d_pen_ids_, sp.penalty_token_ids, size_t(n_pen) * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_pen_counts_, sp.penalty_token_counts, size_t(n_pen) * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream_));
    }
    if (n_bias > 0) {
        HF_CUDA_CHECK(cudaMemcpyAsync(d_bias_ids_, sp.logit_bias_ids, size_t(n_bias) * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_bias_vals_, sp.logit_bias_vals, size_t(n_bias) * sizeof(float),
                                      cudaMemcpyHostToDevice, stream_));
    }

    if (n_bias > 0 || (has_pen_coeff && (n_pen > 0 || (M > 1 && n_drafts > 0)))) {
        if (want_lp) {
            // Penalties and bias overwrite d_logits_, but logprobs are reported from the raw logits.
            const size_t raw_elems = size_t(M) * size_t(V);
            if (raw_elems * sizeof(float) > scratch_bf16_elems_ * sizeof(__nv_bfloat16)) {
                throw std::runtime_error("NemoChonkEngine: scratch too small for the raw-logits snapshot");
            }
            float* d_raw = reinterpret_cast<float*>(d_scratch_bf16_);
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_raw, d_logits_, raw_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
            if (mask_reserved_992_995_) {
                launch_mask_reserved_logits_992_995(d_raw, M, V, stream_);
            }
            d_lp_logits = d_raw;
        }
        launch_sampler_apply_penalties_bias(
            d_logits_, M, V,
            d_pen_ids_, d_pen_counts_, n_pen,
            (n_drafts > 0) ? d_sample_draft_ids_ : nullptr, n_drafts,
            d_bias_ids_, d_bias_vals_, n_bias,
            sp.repetition_penalty, sp.presence_penalty, sp.frequency_penalty,
            stream_);
    }

    if (mask_reserved_992_995_) {
        launch_mask_reserved_logits_992_995(d_logits_, M, V, stream_);
    }

    launch_nemochonk_gpu_sample_verify(
        d_logits_, M, V,
        sp.temperature, sp.top_k, sp.top_p, sp.min_p, sp.rng_seed,
        (n_drafts > 0) ? d_sample_draft_ids_ : nullptr, n_drafts,
        d_sample_out_, stream_, mask_reserved_992_995_);

    finish();
}

int32_t NemoChonkEngine::sample_last_logits_gpu(const NemoChonkSampleParams& sp) {
    if (!initialized_) {
        throw std::runtime_error("NemoChonkEngine::sample_last_logits_gpu: engine not initialized");
    }
    GpuSampleRowOut out{};
    run_gpu_sampler(1, sp, nullptr, 0, &out);
    return out.token;
}

int32_t NemoChonkEngine::eval_step(int64_t token, int pos, bool return_logits) {
    if (!initialized_) {
        throw std::runtime_error("NemoChonkEngine::eval_step: engine not initialized");
    }
    if (pos < cur_pos_) {
        truncate_to(pos);
    } else if (pos > cur_pos_) {
        throw std::invalid_argument("NemoChonkEngine::eval_step: pos > current_seq_len");
    }
    last_verify_valid_ = false;
    const int old_pos = cur_pos_;
    if (mtp_nanospec_.valid()) {
        mtp_nanospec_.ingest_tokens(&token, 1, stream_);
    }
    int32_t argmax = 0;
    forward_chunk(&token, 1, /*compute_logits=*/true, return_logits, false, false, &argmax, nullptr);
    if (draft_sl_n_ > 0 && !return_logits) {
        draft_sl_since_ += 1;
    }
    save_prefix_boundaries(old_pos, cur_pos_, -1, CkptKind::Decode);
    return argmax;
}

int32_t NemoChonkEngine::eval_step_sampled(
    int64_t token, int pos, const NemoChonkSampleParams& sp, int top_logprobs)
{
    if (!initialized_) {
        throw std::runtime_error("NemoChonkEngine::eval_step_sampled: engine not initialized");
    }
    if (pos < cur_pos_) {
        truncate_to(pos);
    } else if (pos > cur_pos_) {
        throw std::invalid_argument("NemoChonkEngine::eval_step_sampled: pos > current_seq_len");
    }
    last_verify_valid_ = false;
    const int old_pos = cur_pos_;
    if (mtp_nanospec_.valid()) {
        mtp_nanospec_.ingest_tokens(&token, 1, stream_);
    }
    forward_chunk(&token, 1, /*compute_logits=*/true, /*return_logits=*/false,
                  /*all_token_logits=*/false, /*save_spec_hist=*/false,
                  nullptr, nullptr, /*skip_host_sync_if_no_copy=*/true);
    GpuSampleRowOut out{};
    run_gpu_sampler(1, sp, nullptr, 0, &out, top_logprobs);
    save_prefix_boundaries(old_pos, cur_pos_, -1, CkptKind::Decode);
    return out.token;
}

NemoChonkVerifyResult NemoChonkEngine::verify_draft_tokens(
    int64_t pending_token,
    const int64_t* draft_ids,
    int draft_k,
    bool return_logits,
    int top_logprobs)
{
    if (!initialized_) {
        throw std::runtime_error("NemoChonkEngine::verify_draft_tokens: engine not initialized");
    }
    NemoChonkVerifyResult res;
    if (!opt_.enable_spec_verify || gdp_ring_slots_ <= 1 || draft_k <= 0 || !draft_ids ||
        cur_pos_ + draft_k + 1 > max_seq_len_) {
        res.accepted = 0;
        const bool want_lp1 = want_gpu_topk_logprobs(top_logprobs, return_logits, 1);
        // The M=1 argmax-only graph never writes d_logits_, so logprobs need the logits variant.
        res.next_token = eval_step(pending_token, cur_pos_, return_logits || want_lp1);
        if (want_lp1) {
            nemochonk_gdp_wy_set_committed_kernel<<<1, 1, 0, stream_>>>(
                d_verify_lp_tgt_ids_, static_cast<int32_t>(res.next_token));
            HF_CUDA_CHECK(cudaPeekAtLastError());
            queue_topk_logprobs(d_logits_, 1, top_logprobs, d_verify_lp_tgt_ids_);
            HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
        return res;
    }

    const int K = std::min(draft_k, verify_capacity());
    const int M = K + 1;
    const int base_pos = cur_pos_;
    const int old_ring_slot = gdp_ring_slot_;
    const int old_mtp_kv_pos = mtp_kv_pos_;
    last_verify_valid_ = false;
    int64_t toks[MAX_SPEC_K + 1];
    toks[0] = pending_token;
    for (int i = 0; i < K; ++i) toks[i + 1] = draft_ids[i];

    int32_t argmax[MAX_SPEC_K + 1] = {};
    const auto vprof_t0 = mtp_profile_enabled_
        ? std::chrono::steady_clock::now()
        : std::chrono::steady_clock::time_point{};
    forward_chunk(toks, M, /*compute_logits=*/true, return_logits,
                  /*all_token_logits=*/true, /*save_spec_hist=*/true, argmax, nullptr);
    if (want_gpu_topk_logprobs(top_logprobs, return_logits, M)) {
        queue_topk_logprobs(d_logits_, M, top_logprobs, d_argmax_);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    int n_acc = 0;
    while (n_acc < K && int64_t(argmax[n_acc]) == draft_ids[n_acc]) {
        ++n_acc;
    }
    res.accepted = n_acc;
    res.next_token = argmax[n_acc];
    if (last_logits_rows_ > n_acc) {
        last_logits_selected_row_ = n_acc;
    }

    if (mtp_nanospec_.valid()) {
        mtp_nanospec_.ingest_tokens(toks, n_acc + 1, stream_);
    }
    if (d_vocab_ema_ != nullptr && draft_sl_n_ > 0) {
        ++vocab_ema_round_;
        const int refresh_interval = (draft_sl_refreshes_ <= 1) ? 12 : 32;
        const bool should_ema =
            (vocab_ema_stride_ <= 1) ||
            !draft_sl_ready_ ||
            (draft_sl_since_ + (n_acc + 1) >= refresh_interval) ||
            ((vocab_ema_round_ % uint64_t(vocab_ema_stride_)) == 0ULL);
        if (should_ema) {
            const int ema_rows = (draft_sl_ready_ && vocab_ema_stride_ > 1) ? 1 : (n_acc + 1);
            launch_vocab_softmax_ema_f32(
                d_logits_, d_vocab_ema_, ema_rows, cfg_.vocab_size, draft_sl_decay_, stream_, d_argmax_scratch_);
        }
        draft_sl_since_ += (n_acc + 1);
    }

    // Zero-Copy GDP State Ring rollback: slot (old_ring_slot + n_acc) % gdp_ring_slots_
    // ALREADY holds exact committed state S_{n_acc} -> 0 bytes D2D copied!
    if (gdp_wy_shadow_active_) {
        if (last_verify_ingraph_greedy_commit_) {
            // Device-side in-graph WY commit already ran and flipped d_gdp_wy_committed_idx_ = base ^ 1!
            gdp_wy_host_committed_idx_ = (old_ring_slot & 1) ^ 1;
            gdp_ring_slot_ = gdp_wy_host_committed_idx_;
        } else {
            commit_gdp_wy_shadow_verify(old_ring_slot, M, n_acc + 1);
        }
    } else {
        gdp_ring_slot_ = (old_ring_slot + n_acc) % gdp_ring_slots_;
        if (!last_verify_ingraph_greedy_commit_) {
            sync_gdp_ring_slot_to_device();
        }
    }

    // Commit exact trunk hidden states for ALL (n_acc + 1) accepted tokens into MTP KV cache
    // (already populated speculatively inside verify_graph_cache_[M] when last_verify_ingraph_mtp_kv_ == true!).
    if (has_mtp() && d_mtp_kv_cache_ && d_mtp_idx_k_cache_) {
        if (last_verify_ingraph_mtp_kv_) {
            mtp_kv_pos_ = std::min(max_seq_len_, mtp_kv_pos_ + 1 + n_acc);
            mtp_row0_valid_pos_ = -1;
            mtp_row0_valid_tok_ = -1;
        } else {
            const bool do_first_raw = (base_pos > 0 && d_last_trunk_hidden_ != nullptr);
            const bool skip_first = do_first_raw && skip_mtp_row0_ &&
                                    (mtp_row0_valid_pos_ == mtp_kv_pos_) &&
                                    (mtp_row0_valid_tok_ == toks[0]);
            if (skip_first) {
                mtp_row0_valid_pos_ = -1;
                mtp_row0_valid_tok_ = -1;
                mtp_kv_pos_ = std::min(max_seq_len_, mtp_kv_pos_ + 1);
            }
            const bool do_first = do_first_raw && !skip_first;
            const bool do_rest  = (n_acc > 0 && d_verify_hiddens_ != nullptr);
            if (do_first && do_rest && d_mixed_ != nullptr) {
                const size_t row_bytes = size_t(cfg_.dim) * sizeof(float);
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_mixed_, d_last_trunk_hidden_, row_bytes,
                    cudaMemcpyDeviceToDevice, stream_));
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_mixed_ + size_t(cfg_.dim), d_verify_hiddens_, size_t(n_acc) * row_bytes,
                    cudaMemcpyDeviceToDevice, stream_));
                populate_mtp_kv_batch(toks, d_mixed_, 1 + n_acc, mtp_kv_pos_);
                mtp_kv_pos_ = std::min(max_seq_len_, mtp_kv_pos_ + 1 + n_acc);
            } else {
                if (do_first) {
                    populate_mtp_kv_batch(&toks[0], d_last_trunk_hidden_, 1, mtp_kv_pos_);
                    mtp_kv_pos_ = std::min(max_seq_len_, mtp_kv_pos_ + 1);
                }
                if (do_rest) {
                    populate_mtp_kv_batch(toks + 1, d_verify_hiddens_, n_acc, mtp_kv_pos_);
                    mtp_kv_pos_ = std::min(max_seq_len_, mtp_kv_pos_ + n_acc);
                }
            }
            mtp_row0_valid_pos_ = -1;
            mtp_row0_valid_tok_ = -1;
        }
    }

    if (!last_verify_ingraph_greedy_commit_ && mtp_.loaded && d_last_trunk_hidden_ && d_verify_hiddens_) {
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_last_trunk_hidden_, d_verify_hiddens_ + size_t(n_acc) * size_t(cfg_.dim),
            size_t(cfg_.dim) * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
    }
    if (return_logits) {
        std::memcpy(h_logits_.data(),
                    h_verify_logits_.data() + size_t(n_acc) * size_t(cfg_.vocab_size),
                    size_t(cfg_.vocab_size) * sizeof(float));
    }

    // Save O(1) rollback metadata BEFORE restore_committed_verify_phase clears verify_row_*.
    last_verify_valid_ = (gdp_ring_slots_ > 1);
    last_verify_base_pos_ = base_pos;
    last_verify_old_ring_slot_ = old_ring_slot;
    last_verify_old_mtp_kv_pos_ = old_mtp_kv_pos;
    last_verify_old_hashed_blocks_ = prefix_hashed_blocks_;
    last_verify_old_rolling_hash_ = prefix_rolling_hash_;
    last_verify_n_acc_ = n_acc;
    last_verify_m_ = M;
    std::memcpy(last_verify_toks_, toks, size_t(M) * sizeof(int64_t));
    std::memcpy(last_verify_row_phases_, verify_row_phases_, size_t(MAX_SPEC_K + 1));
    last_verify_row_phases_count_ = verify_row_phases_count_;
    std::memcpy(last_verify_row_decensor_, verify_row_decensor_think_, size_t(MAX_SPEC_K + 1) * sizeof(bool));
    last_verify_row_decensor_count_ = verify_row_decensor_count_;

    set_cur_pos(base_pos + n_acc + 1);
    history_ids_.resize(size_t(cur_pos_));
    restore_committed_verify_phase(n_acc, toks);
    // No redundant second cudaStreamSynchronize here (h_mtp_emb_buf_ is pinned;
    // save_prefix_boundaries syncs only if a 256-token boundary was crossed!).
    save_prefix_boundaries(base_pos, cur_pos_, old_ring_slot, CkptKind::Decode);
    if (mtp_profile_enabled_) {
        const auto vprof_t1 = std::chrono::steady_clock::now();
        mtp_prof_.verify_calls += 1;
        mtp_prof_.verify_acc += static_cast<uint64_t>(n_acc);
        mtp_prof_.verify_ms += std::chrono::duration<double, std::milli>(vprof_t1 - vprof_t0).count();
    }
    return res;
}

NemoChonkVerifyResult NemoChonkEngine::verify_draft_tokens_sampled(
    int64_t pending_token,
    const int64_t* draft_ids,
    int draft_k,
    const NemoChonkSampleParams& sp,
    bool return_logits,
    int top_logprobs)
{
    if (!initialized_) {
        throw std::runtime_error("NemoChonkEngine::verify_draft_tokens_sampled: engine not initialized");
    }
    NemoChonkVerifyResult res;
    if (!opt_.enable_spec_verify || gdp_ring_slots_ <= 1 || draft_k <= 0 || !draft_ids ||
        cur_pos_ + draft_k + 1 > max_seq_len_) {
        res.accepted = 0;
        res.next_token = eval_step_sampled(
            pending_token, cur_pos_, sp, return_logits ? 0 : top_logprobs);
        if (return_logits && d_logits_ != nullptr &&
            h_verify_logits_.size() >= static_cast<size_t>(cfg_.vocab_size)) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                h_verify_logits_.data(), d_logits_,
                static_cast<size_t>(cfg_.vocab_size) * sizeof(float),
                cudaMemcpyDeviceToHost, stream_));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
            if (h_logits_.size() >= static_cast<size_t>(cfg_.vocab_size)) {
                std::memcpy(h_logits_.data(), h_verify_logits_.data(),
                            static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
            }
            last_logits_rows_ = 1;
            last_logits_selected_row_ = 0;
        }
        return res;
    }

    const int K = std::min(draft_k, verify_capacity());
    const int M = K + 1;
    const int base_pos = cur_pos_;
    const int old_ring_slot = gdp_ring_slot_;
    const int old_mtp_kv_pos = mtp_kv_pos_;
    last_verify_valid_ = false;
    int64_t toks[MAX_SPEC_K + 1];
    toks[0] = pending_token;
    for (int i = 0; i < K; ++i) toks[i + 1] = draft_ids[i];

    // Run whole-pass M-token verify (Verify Graph!). When return_logits==false,
    // leave d_logits_[M, V] on GPU with ZERO logits D2H (100% zero overhead).
    // When return_logits==true, copy all M raw FP32 logit rows into h_verify_logits_
    // BEFORE run_gpu_sampler runs so every accepted draft row [0..n_acc-1] and the
    // bonus/correction row [n_acc] remain valid exact FP32 logits for logprobs.
    const auto vsprof_t0 = mtp_profile_enabled_
        ? std::chrono::steady_clock::now()
        : std::chrono::steady_clock::time_point{};
    forward_chunk(toks, M, /*compute_logits=*/true, /*return_logits=*/return_logits,
                  /*all_token_logits=*/true, /*save_spec_hist=*/true,
                  nullptr, nullptr, /*skip_host_sync_if_no_copy=*/!return_logits,
                  /*peek_next_tok=*/-1, /*in_graph_sp=*/&sp);

    // Lossless speculative verification on GPU (100% exact target distribution p_m!)
    GpuSampleRowOut row_out[MAX_SPEC_K + 1] = {};
    run_gpu_sampler(M, sp, draft_ids, K, row_out, return_logits ? 0 : top_logprobs,
                    /*already_sampled=*/last_verify_ingraph_sampled_commit_);

    int n_acc = 0;
    while (n_acc < K && row_out[n_acc].accepted != 0) {
        ++n_acc;
    }
    res.accepted = n_acc;
    res.next_token = row_out[n_acc].token;
    if (last_logits_rows_ > n_acc) {
        last_logits_selected_row_ = n_acc;
    }
    if (return_logits &&
        static_cast<size_t>(n_acc + 1) * static_cast<size_t>(cfg_.vocab_size) <= h_verify_logits_.size() &&
        h_logits_.size() >= static_cast<size_t>(cfg_.vocab_size)) {
        std::memcpy(h_logits_.data(),
                    h_verify_logits_.data() + static_cast<size_t>(n_acc) * static_cast<size_t>(cfg_.vocab_size),
                    static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
    }

    if (mtp_nanospec_.valid()) {
        mtp_nanospec_.ingest_tokens(toks, n_acc + 1, stream_);
    }
    if (d_vocab_ema_ != nullptr && draft_sl_n_ > 0) {
        ++vocab_ema_round_;
        const int refresh_interval = (draft_sl_refreshes_ <= 1) ? 12 : 32;
        const bool should_ema =
            (vocab_ema_stride_ <= 1) ||
            !draft_sl_ready_ ||
            (draft_sl_since_ + (n_acc + 1) >= refresh_interval) ||
            ((vocab_ema_round_ % uint64_t(vocab_ema_stride_)) == 0ULL);
        if (should_ema) {
            const int ema_rows = (draft_sl_ready_ && vocab_ema_stride_ > 1) ? 1 : (n_acc + 1);
            launch_vocab_softmax_ema_f32(
                d_logits_, d_vocab_ema_, ema_rows, cfg_.vocab_size, draft_sl_decay_, stream_, d_argmax_scratch_);
        }
        draft_sl_since_ += (n_acc + 1);
    }

    if (last_verify_ingraph_sampled_commit_) {
        // The verify graph already committed all GDP layers and flipped d_gdp_wy_committed_idx_.
        gdp_wy_host_committed_idx_ = (old_ring_slot & 1) ^ 1;
        gdp_ring_slot_ = gdp_wy_host_committed_idx_;
    } else if (gdp_wy_shadow_active_) {
        commit_gdp_wy_shadow_verify(old_ring_slot, M, n_acc + 1);
    } else {
        gdp_ring_slot_ = (old_ring_slot + n_acc) % gdp_ring_slots_;
        sync_gdp_ring_slot_to_device();
    }

    if (has_mtp() && d_mtp_kv_cache_ && d_mtp_idx_k_cache_) {
        if (last_verify_ingraph_mtp_kv_) {
            mtp_kv_pos_ = std::min(max_seq_len_, mtp_kv_pos_ + 1 + n_acc);
            mtp_row0_valid_pos_ = -1;
            mtp_row0_valid_tok_ = -1;
        } else {
            const bool do_first_raw = (base_pos > 0 && d_last_trunk_hidden_ != nullptr);
            const bool skip_first = do_first_raw && skip_mtp_row0_ &&
                                    (mtp_row0_valid_pos_ == mtp_kv_pos_) &&
                                    (mtp_row0_valid_tok_ == toks[0]);
            if (skip_first) {
                mtp_row0_valid_pos_ = -1;
                mtp_row0_valid_tok_ = -1;
                mtp_kv_pos_ = std::min(max_seq_len_, mtp_kv_pos_ + 1);
            }
            const bool do_first = do_first_raw && !skip_first;
            const bool do_rest  = (n_acc > 0 && d_verify_hiddens_ != nullptr);
            if (do_first && do_rest && d_mixed_ != nullptr) {
                const size_t row_bytes = size_t(cfg_.dim) * sizeof(float);
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_mixed_, d_last_trunk_hidden_, row_bytes,
                    cudaMemcpyDeviceToDevice, stream_));
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_mixed_ + size_t(cfg_.dim), d_verify_hiddens_, size_t(n_acc) * row_bytes,
                    cudaMemcpyDeviceToDevice, stream_));
                populate_mtp_kv_batch(toks, d_mixed_, 1 + n_acc, mtp_kv_pos_);
                mtp_kv_pos_ = std::min(max_seq_len_, mtp_kv_pos_ + 1 + n_acc);
            } else {
                if (do_first) {
                    populate_mtp_kv_batch(&toks[0], d_last_trunk_hidden_, 1, mtp_kv_pos_);
                    mtp_kv_pos_ = std::min(max_seq_len_, mtp_kv_pos_ + 1);
                }
                if (do_rest) {
                    populate_mtp_kv_batch(toks + 1, d_verify_hiddens_, n_acc, mtp_kv_pos_);
                    mtp_kv_pos_ = std::min(max_seq_len_, mtp_kv_pos_ + n_acc);
                }
            }
            mtp_row0_valid_pos_ = -1;
            mtp_row0_valid_tok_ = -1;
        }
    }

    if (!last_verify_ingraph_sampled_commit_ && mtp_.loaded && d_last_trunk_hidden_ && d_verify_hiddens_) {
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_last_trunk_hidden_, d_verify_hiddens_ + size_t(n_acc) * size_t(cfg_.dim),
            size_t(cfg_.dim) * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
    }

    last_verify_valid_ = (gdp_ring_slots_ > 1);
    last_verify_base_pos_ = base_pos;
    last_verify_old_ring_slot_ = old_ring_slot;
    last_verify_old_mtp_kv_pos_ = old_mtp_kv_pos;
    last_verify_old_hashed_blocks_ = prefix_hashed_blocks_;
    last_verify_old_rolling_hash_ = prefix_rolling_hash_;
    last_verify_n_acc_ = n_acc;
    last_verify_m_ = M;
    std::memcpy(last_verify_toks_, toks, size_t(M) * sizeof(int64_t));
    std::memcpy(last_verify_row_phases_, verify_row_phases_, size_t(MAX_SPEC_K + 1));
    last_verify_row_phases_count_ = verify_row_phases_count_;
    std::memcpy(last_verify_row_decensor_, verify_row_decensor_think_, size_t(MAX_SPEC_K + 1) * sizeof(bool));
    last_verify_row_decensor_count_ = verify_row_decensor_count_;

    set_cur_pos(base_pos + n_acc + 1);
    history_ids_.resize(size_t(cur_pos_));
    restore_committed_verify_phase(n_acc, toks);
    save_prefix_boundaries(base_pos, cur_pos_, old_ring_slot, CkptKind::Decode);
    if (mtp_profile_enabled_) {
        const auto vsprof_t1 = std::chrono::steady_clock::now();
        mtp_prof_.verify_calls += 1;
        mtp_prof_.verify_acc += static_cast<uint64_t>(n_acc);
        mtp_prof_.verify_ms += std::chrono::duration<double, std::milli>(vsprof_t1 - vsprof_t0).count();
    }
    return res;
}

void NemoChonkEngine::populate_mtp_kv_batch(
    const int64_t* tokens,
    const float* d_h_prev,
    int count,
    int start_kv_pos)
{
    if (!has_mtp() || !tokens || !d_h_prev || count <= 0 ||
        start_kv_pos < 0 || start_kv_pos >= max_seq_len_ ||
        !d_mtp_kv_cache_ || !d_mtp_idx_k_cache_ || !h_mtp_emb_buf_) {
        return;
    }
    const int total = std::min(count, max_seq_len_ - start_kv_pos);
    if (total <= 0) return;
    const auto kvprof_t0 = mtp_profile_enabled_
        ? std::chrono::steady_clock::now()
        : std::chrono::steady_clock::time_point{};

    const int H = cfg_.dim;
    const int D = cfg_.head_dim;
    const int idx_d = cfg_.mtp_dsa_head_dim;
    const int row_elems = tok_emb_wide_ ? cfg_.residual_dim() : H;
    const int batch_cap = std::max(1, mtp_kv_batch_cap_);

    for (int off = 0; off < total; off += batch_cap) {
        const int B = std::min(batch_cap, total - off);
        const int kv_pos = start_kv_pos + off;
        resident_.dirty_mtp_write(kv_pos, B);
        if (in_guest_mode_) {
            guest_max_extent_ = std::max(guest_max_extent_, kv_pos + B + 1);
        }

        if (d_tok_emb_mapped_ != nullptr && !tok_emb_wide_ &&
            d_pf_tok_ids_ != nullptr && B <= pf_tok_ids_cap_) {
            stage_prefill_token_ids(tokens + off, B);
            launch_embed_lookup_rows(
                d_tok_emb_mapped_, d_pf_tok_ids_, d_sc_in_, B, H, row_elems,
                cfg_.vocab_size, tok_emb_dtype_code_, stream_);
        } else {
            for (int m = 0; m < B; ++m) {
                int64_t tid = tokens[off + m];
                if (tid < 0 || tid >= cfg_.vocab_size) tid = 0;
                float* dst = h_mtp_emb_buf_ + size_t(m) * size_t(H);
                if (tok_emb_dtype_ == "BF16") {
                    const uint16_t* src = static_cast<const uint16_t*>(tok_emb_ptr_) + size_t(tid) * size_t(row_elems);
                    for (int i = 0; i < H; ++i) dst[i] = nemochonk_bf16_bits_to_f32(src[i]);
                } else if (tok_emb_dtype_ == "F32") {
                    const float* src = static_cast<const float*>(tok_emb_ptr_) + size_t(tid) * size_t(row_elems);
                    std::memcpy(dst, src, size_t(H) * sizeof(float));
                } else {
                    const uint16_t* src = static_cast<const uint16_t*>(tok_emb_ptr_) + size_t(tid) * size_t(row_elems);
                    for (int i = 0; i < H; ++i) dst[i] = fp16_bits_to_f32(src[i]);
                }
            }
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_sc_in_, h_mtp_emb_buf_, size_t(B) * size_t(H) * sizeof(float),
                cudaMemcpyHostToDevice, stream_));
        }

        const float* h_slice = d_h_prev + size_t(off) * size_t(H);
        const float* e_normed = d_sc_in_;
        if (mtp_.norm_e) {
            launch_rmsnorm_f32(d_sc_in_, mtp_.norm_e, d_ffn_in_, B, H, cfg_.norm_eps, stream_);
            e_normed = d_ffn_in_;
        }
        const float* h_normed = h_slice;
        if (mtp_.norm_h) {
            launch_rmsnorm_f32(h_slice, mtp_.norm_h, d_sublayer_y_, B, H, cfg_.norm_eps, stream_);
            h_normed = d_sublayer_y_;
        }
        launch_concat_pair_rows_f32(e_normed, h_normed, d_mtp_cat_, B, H, stream_);
        launch_linear(mtp_.mtp_linear, d_mtp_cat_, d_ffn_in_, B, false, d_scratch_bf16_, cublas_, stream_);
        launch_rmsnorm_f32(d_ffn_in_, mtp_.attn_norm, d_sublayer_y_, B, H, cfg_.norm_eps, stream_);

        if (mtp_.wk.is_exl3 && mtp_.wv.is_exl3 && mtp_.idx_wk.is_exl3 &&
            ((B > 8) || (mtp_.wk.exl3.bits == mtp_.wv.exl3.bits && mtp_.wk.exl3.bits == mtp_.idx_wk.exl3.bits))) {
            const hf::Exl3Linear* ws[3] = {&mtp_.wk.exl3, &mtp_.wv.exl3, &mtp_.idx_wk.exl3};
            float* ys[3] = {d_dsa_k_, d_dsa_v_, d_idx_k_};
            launch_exl3_matrix_linear_multi(ws, ys, 3, d_sublayer_y_, B, d_scratch_bf16_, stream_);
        } else {
            launch_linear(mtp_.wk, d_sublayer_y_, d_dsa_k_, B, false, d_scratch_bf16_, cublas_, stream_);
            launch_linear(mtp_.wv, d_sublayer_y_, d_dsa_v_, B, false, d_scratch_bf16_, cublas_, stream_);
            launch_linear(mtp_.idx_wk, d_sublayer_y_, d_idx_k_, B, false, d_scratch_bf16_, cublas_, stream_);
        }
        if (mtp_kv_is_ring()) {
            const int skip = std::max(0, B - mtp_kv_cap_);
            const int write_n = B - skip;
            const int dst0 = (kv_pos + skip) % mtp_kv_cap_;
            const int first_n = std::min(write_n, mtp_kv_cap_ - dst0);
            const int second_n = write_n - first_n;
            const float* k_src0 = d_dsa_k_ + size_t(skip) * size_t(D);
            const float* v_src0 = d_dsa_v_ + size_t(skip) * size_t(D);
            if (kv_mode_ == NemoChonkKvMode::K4V2) {
                launch_dsa_kv_quant_store_k4v2(
                    k_src0, v_src0, d_mtp_kv_cache_, dst0, first_n, mtp_kv_cap_, D, stream_,
                    kv_eden_unbiased_, static_cast<uint32_t>(cfg_.num_dsa_layers));
                if (second_n > 0) {
                    launch_dsa_kv_quant_store_k4v2(
                        d_dsa_k_ + size_t(skip + first_n) * size_t(D),
                        d_dsa_v_ + size_t(skip + first_n) * size_t(D),
                        d_mtp_kv_cache_, 0, second_n, mtp_kv_cap_, D, stream_,
                        kv_eden_unbiased_, static_cast<uint32_t>(cfg_.num_dsa_layers));
                }
            } else {
                launch_dsa_kv_quant_store_fp8(
                    k_src0, v_src0, d_mtp_kv_cache_, dst0, first_n, mtp_kv_cap_, D, stream_);
                if (second_n > 0) {
                    launch_dsa_kv_quant_store_fp8(
                        d_dsa_k_ + size_t(skip + first_n) * size_t(D),
                        d_dsa_v_ + size_t(skip + first_n) * size_t(D),
                        d_mtp_kv_cache_, 0, second_n, mtp_kv_cap_, D, stream_);
                }
            }
        } else if (kv_mode_ == NemoChonkKvMode::K4V2) {
            launch_dsa_kv_quant_store_k4v2(
                d_dsa_k_, d_dsa_v_, d_mtp_kv_cache_, kv_pos, B, max_seq_len_, D, stream_,
                kv_eden_unbiased_, static_cast<uint32_t>(cfg_.num_dsa_layers));
        } else {
            launch_dsa_kv_quant_store_fp8(d_dsa_k_, d_dsa_v_, d_mtp_kv_cache_, kv_pos, B, max_seq_len_, D, stream_);
        }
        if (dig_mtp_active()) {
            const int skip = std::max(0, B - mtp_idx_cap_);
            const int write_n = B - skip;
            const int dst0 = (kv_pos + skip) % mtp_idx_cap_;
            const int first_n = std::min(write_n, mtp_idx_cap_ - dst0);
            const int second_n = write_n - first_n;
            if (idx_int4_) {
                launch_dsa_idx_k_quant_store_i4(
                    d_idx_k_ + size_t(skip) * size_t(idx_d), mtp_.idx_k_norm_w, mtp_.idx_k_norm_b,
                    cfg_.mtp_dsa_norm_eps, d_mtp_idx_k_cache_, dst0, first_n, mtp_idx_cap_, idx_d, stream_);
                if (second_n > 0) {
                    launch_dsa_idx_k_quant_store_i4(
                        d_idx_k_ + size_t(skip + first_n) * size_t(idx_d), mtp_.idx_k_norm_w, mtp_.idx_k_norm_b,
                        cfg_.mtp_dsa_norm_eps, d_mtp_idx_k_cache_, 0, second_n, mtp_idx_cap_, idx_d, stream_);
                }
            } else {
                launch_dsa_idx_k_quant_store_fp8(
                    d_idx_k_ + size_t(skip) * size_t(idx_d), mtp_.idx_k_norm_w, mtp_.idx_k_norm_b,
                    cfg_.mtp_dsa_norm_eps, d_mtp_idx_k_cache_, dst0, first_n, mtp_idx_cap_, idx_d, stream_);
                if (second_n > 0) {
                    launch_dsa_idx_k_quant_store_fp8(
                        d_idx_k_ + size_t(skip + first_n) * size_t(idx_d), mtp_.idx_k_norm_w, mtp_.idx_k_norm_b,
                        cfg_.mtp_dsa_norm_eps, d_mtp_idx_k_cache_, 0, second_n, mtp_idx_cap_, idx_d, stream_);
                }
            }
        } else if (idx_int4_) {
            launch_dsa_idx_k_quant_store_i4(
                d_idx_k_, mtp_.idx_k_norm_w, mtp_.idx_k_norm_b, cfg_.mtp_dsa_norm_eps,
                d_mtp_idx_k_cache_, kv_pos, B, max_seq_len_, idx_d, stream_);
        } else {
            launch_dsa_idx_k_quant_store_fp8(
                d_idx_k_, mtp_.idx_k_norm_w, mtp_.idx_k_norm_b, cfg_.mtp_dsa_norm_eps,
                d_mtp_idx_k_cache_, kv_pos, B, max_seq_len_, idx_d, stream_);
        }
    }
    if (mtp_profile_enabled_) {
        const auto kvprof_t1 = std::chrono::steady_clock::now();
        mtp_prof_.mtp_kv_eager_calls += 1;
        mtp_prof_.mtp_kv_eager_ms += std::chrono::duration<double, std::milli>(kvprof_t1 - kvprof_t0).count();
    }
}

void NemoChonkEngine::refresh_draft_shortlist() {
    if (draft_sl_n_ <= 0 || !d_vocab_ema_) return;
    const auto slprof_t0 = mtp_profile_enabled_
        ? std::chrono::steady_clock::now()
        : std::chrono::steady_clock::time_point{};
    const int V = cfg_.vocab_size;
    float* ema_host = h_sl_ema_pinned_;
    if (ema_host == nullptr) {
        h_sl_ema_.resize(size_t(V));
        ema_host = h_sl_ema_.data();
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(
        ema_host, d_vocab_ema_, size_t(V) * sizeof(float),
        cudaMemcpyDeviceToHost, stream_));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));

    // Seed gentle Tekken BPE frequency prior on the leading frequent tokens so cold starts
    // and zero-materialization greedy runs always have strong base vocabulary coverage.
    const int prior_n = std::min(V, std::max(draft_sl_n_, 32768));
    const float inv_prior = 0.5f / static_cast<float>(std::max(1, prior_n));
    for (int i = 0; i < prior_n; ++i) {
        ema_host[size_t(i)] += 1.0e-4f * (1.0f - static_cast<float>(i) * inv_prior);
    }

    // Recent prompt & generated tokens are always prioritized (identifiers, names, domain terms).
    const size_t h_sz = history_ids_.size();
    const size_t h_start = (h_sz > 8192) ? (h_sz - 8192) : 0;
    const size_t recent_start = (h_sz > 128) ? (h_sz - 128) : h_start;
    for (size_t i = h_start; i < h_sz; ++i) {
        const int64_t tid = history_ids_[i];
        if (tid >= 0 && tid < V) {
            ema_host[size_t(tid)] += (i >= recent_start) ? 4.0f : 2.0f;
        }
    }

    // Static structural anchors (special/EOS/think tokens, single-byte ASCII/JSON/code/whitespace,
    // UTF-8 DE-umlaut byte tokens 1000..1255 in Tekken) + in-flight draft tokens!
    const int special_anchor_end = std::min(V, 64);
    for (int i = 0; i < special_anchor_end; ++i) {
        ema_host[size_t(i)] += 4.0f;
    }
    if (think_open_id_ >= 0 && think_open_id_ < V) ema_host[size_t(think_open_id_)] += 8.0f;
    if (think_close_id_ >= 0 && think_close_id_ < V) ema_host[size_t(think_close_id_)] += 8.0f;
    if (V >= 1256) {
        // Tekken base byte tokens 1000..1255 cover all ASCII punctuation, JSON braces/quotes,
        // code operators, newlines, and UTF-8 bytes for German umlauts (ä/ö/ü/ß)
        for (int i = 1000; i < 1256; ++i) {
            ema_host[size_t(i)] += 3.0f;
        }
    }
    for (int64_t tid : last_draft_ids_) {
        if (tid >= 0 && tid < V) {
            ema_host[size_t(tid)] += 3.5f;
        }
    }

    if (w_output_.is_exl3 && d_sl_block_ids_ != nullptr) {
        const int total_blks = V >> 7;
        const int take_blks = std::min(total_blks, draft_sl_n_ >> 7);
        std::vector<float> blk_score(size_t(total_blks), 0.0f);
        for (int b = 0; b < total_blks; ++b) {
            float s = 0.0f;
            const int base = b << 7;
            for (int j = 0; j < 128; ++j) s += ema_host[size_t(base + j)];
            blk_score[size_t(b)] = s;
        }
        h_sl_ids_.resize(size_t(total_blks));
        std::iota(h_sl_ids_.begin(), h_sl_ids_.end(), 0);
        std::nth_element(h_sl_ids_.begin(), h_sl_ids_.begin() + take_blks, h_sl_ids_.end(),
                         [&](int32_t a, int32_t b) { return blk_score[size_t(a)] > blk_score[size_t(b)]; });
        h_sl_ids_.resize(size_t(take_blks));
        std::sort(h_sl_ids_.begin(), h_sl_ids_.end());
        const int32_t* ids_src = h_sl_ids_.data();
        if (h_sl_ids_pinned_ != nullptr) {
            std::memcpy(h_sl_ids_pinned_, h_sl_ids_.data(), size_t(take_blks) * sizeof(int32_t));
            ids_src = h_sl_ids_pinned_;
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_sl_block_ids_, ids_src, size_t(take_blks) * sizeof(int32_t),
            cudaMemcpyHostToDevice, stream_));
        draft_sl_ready_ = true;
        draft_sl_since_ = 0;
        ++draft_sl_refreshes_;
        return;
    }

    if (mask_reserved_992_995_ && V > kReservedMaskHi) {
        for (int t = kReservedMaskLo; t <= kReservedMaskHi; ++t) {
            ema_host[size_t(t)] = -1.0e30f;
        }
    }
    if (d_sl_ids_ != nullptr) {
        h_sl_ids_.resize(size_t(V));
        std::iota(h_sl_ids_.begin(), h_sl_ids_.end(), 0);
        std::nth_element(h_sl_ids_.begin(), h_sl_ids_.begin() + draft_sl_n_, h_sl_ids_.end(),
                         [&](int32_t a, int32_t b) { return ema_host[size_t(a)] > ema_host[size_t(b)]; });
        h_sl_ids_.resize(size_t(draft_sl_n_));
        std::sort(h_sl_ids_.begin(), h_sl_ids_.end());
        const int32_t* ids_src = h_sl_ids_.data();
        if (h_sl_ids_pinned_ != nullptr) {
            std::memcpy(h_sl_ids_pinned_, h_sl_ids_.data(), size_t(draft_sl_n_) * sizeof(int32_t));
            ids_src = h_sl_ids_pinned_;
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_sl_ids_, ids_src, size_t(draft_sl_n_) * sizeof(int32_t),
            cudaMemcpyHostToDevice, stream_));
        if (w_output_.is_q4 && d_sl_q4_ != nullptr && d_sl_scales_ != nullptr) {
            Q4TrunkWeight src_w{
                const_cast<uint8_t*>(static_cast<const uint8_t*>(w_output_.ptr)),
                const_cast<uint16_t*>(reinterpret_cast<const uint16_t*>(w_output_.ue8m0_scales)),
                w_output_.rows, w_output_.cols};
            Q4TrunkWeight dst_w{d_sl_q4_, d_sl_scales_, draft_sl_n_, w_output_.cols};
            launch_q4_trunk_gather_rows(src_w, d_sl_ids_, draft_sl_n_, dst_w, stream_);
        }
        draft_sl_ready_ = true;
        draft_sl_since_ = 0;
        ++draft_sl_refreshes_;
    }
    if (mtp_profile_enabled_) {
        const auto slprof_t1 = std::chrono::steady_clock::now();
        mtp_prof_.shortlist_refreshes += 1;
        mtp_prof_.shortlist_ms += std::chrono::duration<double, std::milli>(slprof_t1 - slprof_t0).count();
    }
}

int NemoChonkEngine::draft_mtp(
    int64_t last_token,
    int pos,
    int max_k,
    std::vector<int64_t>& out_draft_ids)
{
    (void)pos;
    out_draft_ids.clear();
    last_draft_d0_tok_ = -1;
    last_draft_d0_prob_ = 0.0f;
    if (!initialized_ || !has_mtp() || max_k <= 0 || cur_pos_ <= 0 || mtp_kv_pos_ >= max_seq_len_) {
        return 0;
    }

    const int k_cap = (mtp_draft_k_ > 0) ? mtp_draft_k_ : std::min(3, std::max(1, cfg_.mtp_depth));
    const int k_steps = std::min({max_k, k_cap, MAX_SPEC_K, std::max(0, verify_buf_rows_ - 1), max_seq_len_ - mtp_kv_pos_});
    if (k_steps <= 0) return 0;
    const auto dprof_t0 = mtp_profile_enabled_
        ? std::chrono::steady_clock::now()
        : std::chrono::steady_clock::time_point{};
    uint64_t prof_steps_this_call = 0;
    auto record_draft_prof = [&]() {
        if (mtp_profile_enabled_) {
            const auto dprof_t1 = std::chrono::steady_clock::now();
            mtp_prof_.draft_calls += 1;
            mtp_prof_.draft_steps_run += prof_steps_this_call;
            mtp_prof_.draft_emitted += static_cast<uint64_t>(out_draft_ids.size());
            mtp_prof_.draft_ms += std::chrono::duration<double, std::milli>(dprof_t1 - dprof_t0).count();
        }
    };
    // Mark MTP KV & indexer rows written by this draft step loop dirty before any launch.
    dirty_kv_write(0, 0, mtp_kv_pos_, k_steps);

    if (mtp_nanospec_.valid()) {
        mtp_nanospec_.ingest_tokens(&last_token, 1, stream_);
    } else if (draft_sl_n_ > 0) {
        const int refresh_interval = (draft_sl_refreshes_ <= 1) ? 12 : 32;
        if (!draft_sl_ready_ || draft_sl_since_ >= refresh_interval) {
            refresh_draft_shortlist();
        }
    }

    const int H = cfg_.dim;
    const int D = cfg_.head_dim;
    const int n_heads = cfg_.n_heads;
    const int idx_h = cfg_.mtp_dsa_n_heads;
    const int idx_d = cfg_.mtp_dsa_head_dim;
    const int topk = cfg_.mtp_dsa_topk;
    const float dsa_scale = 1.0f / std::sqrt(float(D));
    const int sh_ff = cfg_.moe_num_shared_experts * cfg_.moe_expert_hidden_dim;
    const bool mtp_has_moe_pool = mtp_.is_moe && (moe_pool_.num_layers() > cfg_.num_moe_layers);
    const bool use_sl = (draft_sl_n_ > 0 && draft_sl_ready_);
    const bool can_mtp_graph =
        use_m1_graphs_ && use_mtp_graphs_ && !audit_dumper_.enabled() && !mtp_nanospec_.valid() &&
        (!mtp_has_moe_pool || moe_pool_.is_strict_full_vram_exl3() ||
         (moe_pool_.is_full_vram_exl3() && mtp_resident_only_psr_)) &&
        (d_mtp_pos_ != nullptr) && (h_mtp_pos_ != nullptr);

    if (can_mtp_graph) {
        // Ensure DsaFastScratch is lazily allocated outside CUDA/HIP graph capture.
        warmup_dsa_fast_scratch(stream_);
    }

    auto emit_mtp_step_body = [&](int g_idx, int kv_pos_eager, bool graph_mode,
                                  bool sparse_mode, bool use_hist11, int mqa_splits,
                                  uint32_t* d_pair_out,
                                  const int32_t* d_pos_ptr,
                                  const int32_t* d_early_stop) {
        const float* h_prev = (g_idx == 0) ? d_last_trunk_hidden_ : d_mtp_hidden_;
        // Fusion 1: norm_e(d_mixed_) + norm_h(h_prev) -> d_mtp_cat_[0..2H) in 1 launch (nullable w_e/w_h safe).
        launch_rmsnorm_concat_pair_f32(
            d_mixed_, mtp_.norm_e, h_prev, mtp_.norm_h, d_mtp_cat_,
            H, cfg_.norm_eps, stream_, d_early_stop);

        launch_linear(mtp_.mtp_linear, d_mtp_cat_, d_mtp_res_, 1, false,
                      d_scratch_bf16_, cublas_, stream_, -1, d_early_stop);

        // Attention sublayer (Fusion 2: dual RMSNorm reads d_mtp_res_ once when shortcut MoE is active).
        if (mtp_.is_moe && mtp_.has_shortcut) {
            launch_dual_rmsnorm_f32(
                d_mtp_res_, mtp_.attn_norm, d_mtp_normed_,
                mtp_.shortcut_norm, d_mtp_sc_in_, H, cfg_.norm_eps, stream_, d_early_stop);
            if (mtp_.routed_down.is_exl3 && mtp_.gate.is_exl3 &&
                mtp_.routed_down.exl3.bits == mtp_.gate.exl3.bits &&
                mtp_.routed_down.cols == mtp_.gate.cols &&
                (mtp_.routed_down.rows % 128 == 0) && (mtp_.gate.rows % 128 == 0)) {
                const hf::Exl3Linear* ws[2] = {&mtp_.routed_down.exl3, &mtp_.gate.exl3};
                float* ys[2] = {d_moe_in_, d_router_logits_};
                launch_exl3_matrix_linear_multi(ws, ys, 2, d_mtp_sc_in_, 1, d_scratch_bf16_,
                                                stream_, -1, nullptr, d_early_stop);
            } else {
                launch_linear(mtp_.routed_down, d_mtp_sc_in_, d_moe_in_, 1, false,
                              d_scratch_bf16_, cublas_, stream_, -1, d_early_stop);
                launch_linear(mtp_.gate, d_mtp_sc_in_, d_router_logits_, 1, false,
                              d_scratch_bf16_, cublas_, stream_, -1, d_early_stop);
            }
            launch_nemochonk_router_topk(
                d_router_logits_, mtp_.router_biases, cfg_.moe_bias_on_logits, cfg_.moe_routed_scale,
                d_topk_ids_, d_topk_weights_, 1, mtp_.num_experts, cfg_.moe_top_k, stream_, d_early_stop);
            if (mtp_has_moe_pool) {
                if (mtp_resident_only_psr_) {
                    launch_nemochonk_psr_rerank(
                        d_router_logits_, mtp_.router_biases, cfg_.moe_bias_on_logits,
                        moe_pool_.device_expert_to_slot(cfg_.num_moe_layers),
                        cfg_.moe_routed_scale, d_topk_ids_, d_topk_weights_,
                        1, mtp_.num_experts, cfg_.moe_top_k,
                        0, 0,
                        moe_pool_.device_psr_reranks_counter(), stream_, /*allow_zero_cap=*/true, d_early_stop);
                } else if (psr_mtp_enabled_ && (psr_cap_ > 0 || psr_strict_zero_)) {
                    launch_nemochonk_psr_rerank(
                        d_router_logits_, mtp_.router_biases, cfg_.moe_bias_on_logits,
                        moe_pool_.device_expert_to_slot(cfg_.num_moe_layers),
                        cfg_.moe_routed_scale, d_topk_ids_, d_topk_weights_,
                        1, mtp_.num_experts, cfg_.moe_top_k,
                        psr_cap_, psr_protect_,
                        moe_pool_.device_psr_reranks_counter(), stream_, psr_strict_zero_, d_early_stop);
                }
                if (!graph_mode) {
                    moe_pool_.resolve_m1_slots_gpu(cfg_.num_moe_layers, d_topk_ids_, d_topk_weights_, stream_);
                    moe_pool_.begin_route_m1_async(cfg_.num_moe_layers, d_moe_in_, stream_);
                }
            }
        } else {
            launch_rmsnorm_f32(d_mtp_res_, mtp_.attn_norm, d_mtp_normed_, 1, H,
                               cfg_.norm_eps, stream_, d_early_stop);
        }

        bool mtp_idx_wk_fused = false;
        if (mtp_.wq.is_exl3 && mtp_.wk.is_exl3 && mtp_.wv.is_exl3 &&
            mtp_.wq.exl3.bits == mtp_.wk.exl3.bits &&
            mtp_.wq.exl3.bits == mtp_.wv.exl3.bits) {
            const bool fuse_idx_wk = mtp_.idx_wk.is_exl3 && (mtp_.idx_wk.exl3.bits == mtp_.wq.exl3.bits);
            const hf::Exl3Linear* ws[4] = {
                &mtp_.wq.exl3, &mtp_.wk.exl3, &mtp_.wv.exl3,
                fuse_idx_wk ? &mtp_.idx_wk.exl3 : nullptr};
            float* ys[4] = {d_dsa_q_, d_dsa_k_, d_dsa_v_, fuse_idx_wk ? d_idx_k_ : nullptr};
            launch_exl3_matrix_linear_multi(ws, ys, fuse_idx_wk ? 4 : 3, d_mtp_normed_, 1,
                                            d_scratch_bf16_, stream_, -1, nullptr, d_early_stop);
            mtp_idx_wk_fused = fuse_idx_wk;
        } else {
            launch_linear(mtp_.wq, d_mtp_normed_, d_dsa_q_, 1, false,
                          d_scratch_bf16_, cublas_, stream_, -1, d_early_stop);
            launch_linear(mtp_.wk, d_mtp_normed_, d_dsa_k_, 1, false,
                          d_scratch_bf16_, cublas_, stream_, -1, d_early_stop);
            launch_linear(mtp_.wv, d_mtp_normed_, d_dsa_v_, 1, false,
                          d_scratch_bf16_, cublas_, stream_, -1, d_early_stop);
        }
        const bool dig_active = dig_mtp_active();
        const bool kv_is_ring = mtp_kv_is_ring();
        const int mtp_idx_max_seq = dig_active ? mtp_idx_cap_ : max_seq_len_;
        const int mtp_kv_max_seq  = kv_is_ring ? mtp_kv_cap_  : max_seq_len_;
        const int32_t* d_idx_write_pos = d_pos_ptr;
        const int32_t* d_idx_score_pos = d_pos_ptr;
        if (graph_mode && dig_active) {
            int32_t* d_score_slot = d_mtp_idx_pos_ + (MAX_SPEC_K + 1);
            nemochonk_set_mtp_dig_pos_kernel<<<1, 32, 0, stream_>>>(
                d_pos_ptr, d_mtp_idx_pos_, d_score_slot, 1, mtp_idx_cap_, d_early_stop);
            HF_CUDA_CHECK(cudaPeekAtLastError());
            d_idx_write_pos = d_mtp_idx_pos_;
            d_idx_score_pos = d_score_slot;
        }
        if (graph_mode) {
            const int32_t* d_kv_write_pos = kv_is_ring ? d_idx_write_pos : d_pos_ptr;
            if (kv_mode_ == NemoChonkKvMode::K4V2) {
                launch_dsa_kv_quant_store_k4v2_dpos(d_dsa_k_, d_dsa_v_, d_mtp_kv_cache_, d_kv_write_pos,
                                                    mtp_kv_max_seq, D, stream_, 1, d_early_stop,
                                                    kv_eden_unbiased_, static_cast<uint32_t>(cfg_.num_dsa_layers));
            } else {
                launch_dsa_kv_quant_store_fp8_dpos(d_dsa_k_, d_dsa_v_, d_mtp_kv_cache_, d_kv_write_pos,
                                                   mtp_kv_max_seq, D, stream_, 1, d_early_stop);
            }
        } else {
            const int kv_write_pos = kv_is_ring ? (kv_pos_eager % mtp_kv_cap_) : kv_pos_eager;
            if (kv_mode_ == NemoChonkKvMode::K4V2) {
                launch_dsa_kv_quant_store_k4v2(d_dsa_k_, d_dsa_v_, d_mtp_kv_cache_, kv_write_pos, 1, mtp_kv_max_seq, D, stream_,
                                               kv_eden_unbiased_, static_cast<uint32_t>(cfg_.num_dsa_layers));
            } else {
                launch_dsa_kv_quant_store_fp8(d_dsa_k_, d_dsa_v_, d_mtp_kv_cache_, kv_write_pos, 1, mtp_kv_max_seq, D, stream_);
            }
        }

        launch_layernorm_f32(d_mtp_normed_, mtp_.idx_q_in_norm_w, mtp_.idx_q_in_norm_b,
                             d_idx_q_in_, 1, H, cfg_.mtp_dsa_norm_eps, stream_, d_early_stop);
        launch_linear(mtp_.idx_wq_b, d_idx_q_in_, d_idx_q_, 1, false,
                      d_scratch_bf16_, cublas_, stream_, -1, d_early_stop);
        if (!mtp_idx_wk_fused) {
            launch_linear(mtp_.idx_wk, d_mtp_normed_, d_idx_k_, 1, false,
                          d_scratch_bf16_, cublas_, stream_, -1, d_early_stop);
        }
        launch_linear(mtp_.idx_weights_proj, d_mtp_normed_, d_idx_w_, 1, false,
                      d_scratch_bf16_, cublas_, stream_, -1, d_early_stop);
        launch_dsa_idx_q_prepare(d_idx_q_, d_idx_w_, d_idx_q_, d_idx_w_scaled_,
                                 1, idx_h, idx_d, stream_, idx_int4_, d_early_stop);
        const EngineStreamIndexState mtp_si_state = stream_idx_state_;
        const EngineBlock3State mtp_b3_state = block3_state_;
        const int mqa_topk = dig_active ? std::min(topk, mtp_idx_cap_) : topk;
        const bool scorer_sparse = dig_active ? (mtp_idx_cap_ > topk && sparse_mode) : sparse_mode;
        const bool use_mtp_seeded =
            !dig_active &&
            mtp_b3_state.mtp_trunk_seeded_enabled && sparse_mode &&
            (mtp_b3_state.d_mtp_seed_idx != nullptr) && (mtp_b3_state.d_mtp_seed_cnt != nullptr);
        if (graph_mode) {
            if (idx_int4_) {
                launch_dsa_idx_k_quant_store_i4_dpos(
                    d_idx_k_, mtp_.idx_k_norm_w, mtp_.idx_k_norm_b, cfg_.mtp_dsa_norm_eps,
                    d_mtp_idx_k_cache_, d_idx_write_pos, mtp_idx_max_seq, idx_d, stream_, 1, d_early_stop);
            } else {
                launch_dsa_idx_k_quant_store_fp8_dpos(
                    d_idx_k_, mtp_.idx_k_norm_w, mtp_.idx_k_norm_b, cfg_.mtp_dsa_norm_eps,
                    d_mtp_idx_k_cache_, d_idx_write_pos, mtp_idx_max_seq, idx_d, stream_, 1, d_early_stop);
            }
            if (use_mtp_seeded) {
                launch_dsa_idx_score_topk_candidates_dpos(
                    d_idx_q_, d_idx_w_scaled_, d_mtp_idx_k_cache_,
                    mtp_b3_state.d_mtp_seed_idx, mtp_b3_state.d_mtp_seed_cnt, mtp_b3_state.mtp_seed_cap,
                    d_idx_scores_, mtp_si_state.scores_buf_bytes,
                    d_idx_topk_, d_idx_counts_, d_idx_score_pos,
                    idx_h, idx_d, topk, stream_, idx_int4_, d_early_stop);
            } else if (mtp_si_state.enabled) {
                launch_dsa_idx_score_topk_stream_dpos(
                    d_idx_q_, d_idx_w_scaled_, d_mtp_idx_k_cache_, d_idx_scores_, mtp_si_state.scores_buf_bytes,
                    d_idx_topk_, d_idx_counts_, d_idx_score_pos, scorer_sparse, use_hist11, mtp_idx_max_seq, idx_h, idx_d, topk,
                    stream_, 1, idx_int4_, d_early_stop);
            } else {
                launch_dsa_idx_score_topk_dpos(
                    d_idx_q_, d_idx_w_scaled_, d_mtp_idx_k_cache_, d_idx_scores_, d_idx_topk_, d_idx_counts_,
                    d_idx_score_pos, scorer_sparse, use_hist11, mtp_idx_max_seq, idx_h, idx_d, topk,
                    stream_, 1, idx_int4_, d_early_stop);
            }
            if (dig_active) {
                nemochonk_remap_mtp_dig_topk_kernel<<<1, 256, 0, stream_>>>(
                    d_pos_ptr, 0, d_idx_topk_, d_idx_counts_, mtp_idx_cap_, topk, d_early_stop, kv_is_ring);
                HF_CUDA_CHECK(cudaPeekAtLastError());
            }
            // W9-3 (PF-7 PR-W9-2): Ring KV uses clamped d_idx_score_pos (min(base, W-1)) and ring-slot topk indices.
            // Linear KV uses real d_pos_ptr and remapped linear topk rows.
            const int32_t* d_mqa_pos_ptr = kv_is_ring ? d_idx_score_pos : d_pos_ptr;
            if (kv_mode_ == NemoChonkKvMode::K4V2) {
                launch_dsa_sparse_mqa_k4v2_dpos(
                    d_dsa_q_, d_mtp_kv_cache_, d_idx_topk_, d_idx_counts_,
                    d_dsa_attn_out_, d_mqa_pos_ptr, mqa_splits, n_heads, D, mqa_topk, dsa_scale,
                    stream_, 1, d_early_stop, nullptr,
                    kv_eden_unbiased_, static_cast<uint32_t>(cfg_.num_dsa_layers));
            } else {
                launch_dsa_sparse_mqa_fp8_dpos(
                    d_dsa_q_, d_mtp_kv_cache_, d_idx_topk_, d_idx_counts_,
                    d_dsa_attn_out_, d_mqa_pos_ptr, mqa_splits, n_heads, D, mqa_topk, dsa_scale,
                    stream_, 1, d_early_stop);
            }
        } else {
            const int mtp_idx_write_pos = dig_active ? (kv_pos_eager % mtp_idx_cap_) : kv_pos_eager;
            const int mtp_idx_score_pos = dig_active ? std::min(kv_pos_eager, mtp_idx_cap_ - 1) : kv_pos_eager;
            if (idx_int4_) {
                launch_dsa_idx_k_quant_store_i4(
                    d_idx_k_, mtp_.idx_k_norm_w, mtp_.idx_k_norm_b, cfg_.mtp_dsa_norm_eps,
                    d_mtp_idx_k_cache_, mtp_idx_write_pos, 1, mtp_idx_max_seq, idx_d, stream_);
            } else {
                launch_dsa_idx_k_quant_store_fp8(
                    d_idx_k_, mtp_.idx_k_norm_w, mtp_.idx_k_norm_b, cfg_.mtp_dsa_norm_eps,
                    d_mtp_idx_k_cache_, mtp_idx_write_pos, 1, mtp_idx_max_seq, idx_d, stream_);
            }
            if (use_mtp_seeded) {
                launch_dsa_idx_score_topk_candidates(
                    d_idx_q_, d_idx_w_scaled_, d_mtp_idx_k_cache_,
                    mtp_b3_state.d_mtp_seed_idx, mtp_b3_state.d_mtp_seed_cnt, mtp_b3_state.mtp_seed_cap,
                    d_idx_scores_, mtp_si_state.scores_buf_bytes,
                    d_idx_topk_, d_idx_counts_, mtp_idx_score_pos,
                    idx_h, idx_d, topk, stream_, idx_int4_);
            } else if (mtp_si_state.enabled) {
                launch_dsa_idx_score_topk_stream(
                    d_idx_q_, d_idx_w_scaled_, d_mtp_idx_k_cache_, d_idx_scores_, mtp_si_state.scores_buf_bytes,
                    d_idx_topk_, d_idx_counts_, mtp_idx_score_pos, 1, idx_h, idx_d, topk, stream_, idx_int4_);
            } else {
                launch_dsa_idx_score_topk(
                    d_idx_q_, d_idx_w_scaled_, d_mtp_idx_k_cache_, d_idx_scores_, d_idx_topk_, d_idx_counts_,
                    mtp_idx_score_pos, 1, idx_h, idx_d, topk, stream_, idx_int4_);
            }
            if (dig_active) {
                nemochonk_remap_mtp_dig_topk_kernel<<<1, 256, 0, stream_>>>(
                    nullptr, kv_pos_eager, d_idx_topk_, d_idx_counts_, mtp_idx_cap_, topk, nullptr, kv_is_ring);
                HF_CUDA_CHECK(cudaPeekAtLastError());
            }
            // W9-3 (PF-7 PR-W9-2): Ring KV uses clamped mqa_past_pos (min(base, W-1)) and ring-slot topk indices.
            const int mqa_past_pos = kv_is_ring ? std::min(kv_pos_eager, mtp_kv_cap_ - 1) : kv_pos_eager;
            if (kv_mode_ == NemoChonkKvMode::K4V2) {
                launch_dsa_sparse_mqa_k4v2(
                    d_dsa_q_, d_mtp_kv_cache_, d_idx_topk_, d_idx_counts_,
                    d_dsa_attn_out_, mqa_past_pos, 1, n_heads, D, mqa_topk, dsa_scale, stream_, nullptr,
                    kv_eden_unbiased_, static_cast<uint32_t>(cfg_.num_dsa_layers));
            } else {
                launch_dsa_sparse_mqa_fp8(
                    d_dsa_q_, d_mtp_kv_cache_, d_idx_topk_, d_idx_counts_,
                    d_dsa_attn_out_, mqa_past_pos, 1, n_heads, D, mqa_topk, dsa_scale, stream_);
            }
        }
        launch_linear(mtp_.wo, d_dsa_attn_out_, d_sublayer_y_, 1, false,
                      d_scratch_bf16_, cublas_, stream_, -1, d_early_stop);
        // Fusion 3: d_mtp_res_ += d_sublayer_y_ + rmsnorm(ffn_norm) -> d_mtp_normed_ in 1 launch.
        launch_add_rmsnorm_f32(
            d_mtp_res_, d_sublayer_y_, mtp_.ffn_norm, d_mtp_normed_,
            H, cfg_.norm_eps, stream_, d_early_stop);

        // FFN / MoE sublayer
        if (mtp_.is_moe) {
            if (!mtp_.has_shortcut) {
                if (mtp_.routed_down.is_exl3 && mtp_.gate.is_exl3 &&
                    mtp_.routed_down.exl3.bits == mtp_.gate.exl3.bits &&
                    mtp_.routed_down.cols == mtp_.gate.cols &&
                    (mtp_.routed_down.rows % 128 == 0) && (mtp_.gate.rows % 128 == 0)) {
                    const hf::Exl3Linear* ws[2] = {&mtp_.routed_down.exl3, &mtp_.gate.exl3};
                    float* ys[2] = {d_moe_in_, d_router_logits_};
                    launch_exl3_matrix_linear_multi(ws, ys, 2, d_mtp_normed_, 1, d_scratch_bf16_,
                                                    stream_, -1, nullptr, d_early_stop);
                } else {
                    launch_linear(mtp_.routed_down, d_mtp_normed_, d_moe_in_, 1, false,
                                  d_scratch_bf16_, cublas_, stream_, -1, d_early_stop);
                    launch_linear(mtp_.gate, d_mtp_normed_, d_router_logits_, 1, false,
                                  d_scratch_bf16_, cublas_, stream_, -1, d_early_stop);
                }
                launch_nemochonk_router_topk(
                    d_router_logits_, mtp_.router_biases, cfg_.moe_bias_on_logits, cfg_.moe_routed_scale,
                    d_topk_ids_, d_topk_weights_, 1, mtp_.num_experts, cfg_.moe_top_k, stream_, d_early_stop);
                if (mtp_has_moe_pool) {
                    if (mtp_resident_only_psr_) {
                        launch_nemochonk_psr_rerank(
                            d_router_logits_, mtp_.router_biases, cfg_.moe_bias_on_logits,
                            moe_pool_.device_expert_to_slot(cfg_.num_moe_layers),
                            cfg_.moe_routed_scale, d_topk_ids_, d_topk_weights_,
                            1, mtp_.num_experts, cfg_.moe_top_k,
                            0, 0,
                            moe_pool_.device_psr_reranks_counter(), stream_, /*allow_zero_cap=*/true, d_early_stop);
                    } else if (psr_mtp_enabled_ && (psr_cap_ > 0 || psr_strict_zero_)) {
                        launch_nemochonk_psr_rerank(
                            d_router_logits_, mtp_.router_biases, cfg_.moe_bias_on_logits,
                            moe_pool_.device_expert_to_slot(cfg_.num_moe_layers),
                            cfg_.moe_routed_scale, d_topk_ids_, d_topk_weights_,
                            1, mtp_.num_experts, cfg_.moe_top_k,
                            psr_cap_, psr_protect_,
                            moe_pool_.device_psr_reranks_counter(), stream_, psr_strict_zero_, d_early_stop);
                    }
                    if (!graph_mode) {
                        moe_pool_.resolve_m1_slots_gpu(cfg_.num_moe_layers, d_topk_ids_, d_topk_weights_, stream_);
                        moe_pool_.begin_route_m1_async(cfg_.num_moe_layers, d_moe_in_, stream_);
                    }
                }
            }
            if (mtp_.shexp_w1.is_exl3 && mtp_.shexp_w2.is_exl3) {
                launch_exl3_ffn_clamped_relu2(
                    mtp_.shexp_w1.exl3, mtp_.shexp_w2.exl3, d_mtp_normed_, d_shexp_out_, 1,
                    cfg_.squared_relu_tanh_clamp_scale, d_scratch_bf16_, stream_,
                    -1, nullptr, (64ULL << 20), d_early_stop);
            } else {
                launch_linear(mtp_.shexp_w1, d_mtp_normed_, d_shexp_inter_, 1, false,
                              d_scratch_bf16_, cublas_, stream_, -1, d_early_stop);
                launch_clamped_relu2_inplace(d_shexp_inter_, size_t(sh_ff),
                                             cfg_.squared_relu_tanh_clamp_scale, stream_, d_early_stop);
                launch_linear(mtp_.shexp_w2, d_shexp_inter_, d_shexp_out_, 1, false,
                              d_scratch_bf16_, cublas_, stream_, -1, d_early_stop);
            }

            if (mtp_has_moe_pool) {
                if (graph_mode) {
                    moe_pool_.launch_m1_exl3_full_vram_direct(
                        cfg_.num_moe_layers, d_topk_ids_, d_topk_weights_,
                        d_moe_in_, d_moe_out_, stream_, d_early_stop);
                } else {
                    moe_pool_.launch_m1_hits_gpu(cfg_.num_moe_layers, d_moe_in_, d_moe_out_, stream_);
                    moe_pool_.finish_m1_layer(cfg_.num_moe_layers, d_moe_in_, d_moe_out_, stream_);
                }
                launch_rmsnorm_f32(d_moe_out_, mtp_.routed_norm, d_moe_out_, 1,
                                   cfg_.moe_latent_dim, cfg_.norm_eps, stream_, d_early_stop);
                launch_linear(mtp_.routed_up, d_moe_out_, d_routed_out_, 1, false,
                              d_scratch_bf16_, cublas_, stream_, -1, d_early_stop);
                // Fusion 4: d_mtp_res_ += d_shexp_out_ + d_routed_out_ + rmsnorm(mtp_.norm) -> d_mtp_hidden_.
                launch_add2_rmsnorm_f32(
                    d_mtp_res_, d_shexp_out_, d_routed_out_, mtp_.norm, d_mtp_hidden_,
                    H, cfg_.norm_eps, stream_, d_early_stop);
            } else {
                launch_add_rmsnorm_f32(
                    d_mtp_res_, d_shexp_out_, mtp_.norm, d_mtp_hidden_,
                    H, cfg_.norm_eps, stream_, d_early_stop);
            }
        } else {
            if (mtp_.dense_w1.is_exl3 && mtp_.dense_w2.is_exl3) {
                launch_exl3_ffn_clamped_relu2(
                    mtp_.dense_w1.exl3, mtp_.dense_w2.exl3, d_mtp_normed_, d_sublayer_y_, 1,
                    cfg_.squared_relu_tanh_clamp_scale, d_scratch_bf16_, stream_,
                    -1, nullptr, (64ULL << 20), d_early_stop);
            } else {
                launch_linear(mtp_.dense_w1, d_mtp_normed_, d_ffn_inter_, 1, false,
                              d_scratch_bf16_, cublas_, stream_, -1, d_early_stop);
                launch_clamped_relu2_inplace(d_ffn_inter_, size_t(cfg_.hidden_dim),
                                             cfg_.squared_relu_tanh_clamp_scale, stream_, d_early_stop);
                launch_linear(mtp_.dense_w2, d_ffn_inter_, d_sublayer_y_, 1, false,
                              d_scratch_bf16_, cublas_, stream_, -1, d_early_stop);
            }
            launch_add_rmsnorm_f32(
                d_mtp_res_, d_sublayer_y_, mtp_.norm, d_mtp_hidden_,
                H, cfg_.norm_eps, stream_, d_early_stop);
        }

        int32_t* d_tok_out  = reinterpret_cast<int32_t*>(d_pair_out);
        float*   d_prob_out = reinterpret_cast<float*>(d_pair_out + 1);

        if (mtp_nanospec_.valid()) {
            launch_nemochonk_mtp_nanospec_argmax(
                d_mtp_hidden_, mtp_nanospec_, d_argmax_scratch_, d_tok_out, stream_);
            const float one = 1.0f;
            HF_CUDA_CHECK(cudaMemcpyAsync(d_prob_out, &one, sizeof(float), cudaMemcpyHostToDevice, stream_));
        } else if (draft_head_16k_active_) {
#if defined(NEFON_HAS_V7_RDNA3_KERNELS) && (defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__HIP__))
            if (v7_rdna3::launch_draft_head_16k_argmax_prob(
                    d_dh16_weights_, dh16_format_code_,
                    d_dh16_row_scale_, d_dh16_local_to_global_,
                    d_mtp_hidden_, 1, H, dh16_draft_vocab_,
                    d_tok_out, d_prob_out, stream_) != 0) {
                throw std::runtime_error("NemoChonkEngine: launch_draft_head_16k_argmax_prob failed");
            }
#else
            throw std::runtime_error("NemoChonkEngine: draft_head_16k dispatch invoked without NEFON_HAS_V7_RDNA3_KERNELS");
#endif
        } else if (lm_head_654_active_) {
            const bool draft_top6 = (d_mtp_draft_logits_ != nullptr);
            if (draft_top6) {
                dispatch_lm_head_m654_draft_top6(d_mtp_hidden_);
            } else {
                dispatch_lm_head_m654(d_mtp_hidden_, d_logits_, 1);
            }
            launch_argmax_prob_f32(
                draft_top6 ? d_mtp_draft_logits_ : d_logits_, d_tok_out, d_prob_out, cfg_.vocab_size, stream_,
                d_early_stop, mask_reserved_992_995_);
        } else if (w_output_.is_q4) {
            if (use_sl && d_sl_q4_ != nullptr && d_sl_scales_ != nullptr && d_sl_ids_ != nullptr) {
                Q4TrunkWeight q4_sl{d_sl_q4_, d_sl_scales_, draft_sl_n_, w_output_.cols};
                launch_q4_trunk_gemv_argmax_prob_f32(
                    q4_sl, d_mtp_hidden_, d_tok_out, d_prob_out,
                    d_q4_argmax_vals_, d_q4_argmax_idx_, d_q4_argmax_sumexp_, stream_,
                    d_sl_ids_, draft_sl_n_, /*indirect_rows=*/false, mask_reserved_992_995_);
            } else {
                Q4TrunkWeight q4_out{
                    const_cast<uint8_t*>(static_cast<const uint8_t*>(w_output_.ptr)),
                    const_cast<uint16_t*>(reinterpret_cast<const uint16_t*>(w_output_.ue8m0_scales)),
                    w_output_.rows, w_output_.cols};
                launch_q4_trunk_gemv_argmax_prob_f32(
                    q4_out, d_mtp_hidden_, d_tok_out, d_prob_out,
                    d_q4_argmax_vals_, d_q4_argmax_idx_, d_q4_argmax_sumexp_, stream_,
                    nullptr, 0, false, mask_reserved_992_995_);
            }
        } else if (w_output_.is_fp8) {
            launch_mxfp8_gemv_argmax_prob_f32(
                static_cast<const uint8_t*>(w_output_.ptr), w_output_.ue8m0_scales,
                d_mtp_hidden_, d_argmax_scratch_, d_tok_out, d_prob_out,
                cfg_.vocab_size, H, stream_,
                use_sl ? d_sl_ids_ : nullptr, use_sl ? draft_sl_n_ : 0, d_early_stop, mask_reserved_992_995_);
        } else if (w_output_.is_exl3) {
            launch_exl3_matrix_argmax_prob(
                w_output_.exl3, d_mtp_hidden_, d_argmax_scratch_, d_tok_out, d_prob_out,
                d_scratch_bf16_, stream_,
                use_sl ? d_sl_block_ids_ : nullptr, use_sl ? (draft_sl_n_ >> 7) : 0,
                -1, d_early_stop, mask_reserved_992_995_);
        } else {
            launch_bf16_gemv_argmax_prob_f32(
                static_cast<const uint16_t*>(w_output_.ptr),
                d_mtp_hidden_, d_argmax_scratch_, d_tok_out, d_prob_out,
                cfg_.vocab_size, H, stream_,
                use_sl ? d_sl_ids_ : nullptr, use_sl ? draft_sl_n_ : 0, d_early_stop, mask_reserved_992_995_);
        }
    };

    struct DraftOutPair {
        int32_t tok;
        float   prob;
    };
    float cum_prob = 1.0f;
    // Returns: 1 = continue drafting, 0 = break (keep current drafts), -1 = abort with 0 drafts.
    auto process_draft_pair = [&](int d, const DraftOutPair& pair) -> int {
        last_draft_prob_ = pair.prob;
        if (d == 0) {
            last_draft_d0_tok_ = pair.tok;
            last_draft_d0_prob_ = pair.prob;
        }
        int32_t n_emit = static_cast<int32_t>(out_draft_ids.size());
        const int rc = turbo_v3_gate_step_decision(
            d, k_steps, pair.prob, cum_prob, n_emit,
            /*bellman_mode=*/false, spec_min_, spec_chain1_, spec_chain2_, 0.0f, 0.0f, spec_always_d0_);
        if (n_emit > static_cast<int32_t>(out_draft_ids.size())) {
            out_draft_ids.push_back(static_cast<int64_t>(pair.tok));
        }
        return rc;
    };

    const bool can_mtp_chain_graph =
        can_mtp_graph &&
        (d_tok_emb_mapped_ != nullptr) && !tok_emb_wide_ &&
        (d_mtp_ctrl_ != nullptr) && (h_mtp_ctrl_ != nullptr) &&
        (d_mtp_tok_in_ != nullptr) && (d_draft_pairs_ != nullptr) && (h_draft_pairs_ != nullptr);

    auto is_predicable_lin = [](const MatrixWeight& w) noexcept -> bool {
        return w.is_exl3 || (!w.is_fp8 && !w.is_q4);
    };
    bool mtp_all_predicable =
        !mtp_nanospec_.valid() &&
        (draft_head_16k_active_ || w_output_.is_exl3 || !w_output_.is_q4) &&
        (!mtp_.is_moe || !mtp_has_moe_pool || moe_pool_.is_strict_full_vram_exl3() ||
         (moe_pool_.is_full_vram_exl3() && mtp_resident_only_psr_)) &&
        is_predicable_lin(mtp_.mtp_linear) &&
        is_predicable_lin(mtp_.wq) &&
        is_predicable_lin(mtp_.wk) &&
        is_predicable_lin(mtp_.wv) &&
        is_predicable_lin(mtp_.wo) &&
        is_predicable_lin(mtp_.idx_wq_b) &&
        is_predicable_lin(mtp_.idx_wk) &&
        is_predicable_lin(mtp_.idx_weights_proj);
    if (mtp_all_predicable) {
        if (mtp_.is_moe) {
            mtp_all_predicable = is_predicable_lin(mtp_.shexp_w1) && is_predicable_lin(mtp_.shexp_w2);
            if (mtp_all_predicable && mtp_has_moe_pool) {
                mtp_all_predicable = is_predicable_lin(mtp_.routed_down) &&
                                     is_predicable_lin(mtp_.gate) &&
                                     is_predicable_lin(mtp_.routed_up);
            }
        } else {
            mtp_all_predicable = is_predicable_lin(mtp_.dense_w1) && is_predicable_lin(mtp_.dense_w2);
        }
    }

    auto regime_for_pos = [&](int kvp, bool& sp, bool& h11, int& spl) -> int {
        const bool dig_active = dig_mtp_active();
        const int eff_mqa_topk = dig_active ? std::min(topk, mtp_idx_cap_) : topk;
        const int eff_score_kvp = dig_active ? std::min(kvp, mtp_idx_cap_ - 1) : kvp;
        sp = (kvp + 1 > eff_mqa_topk);
        h11 = sp && (eff_score_kvp + 1 >= 2048);
        const int est_sel = sp ? eff_mqa_topk : (kvp + 1);
        spl = compute_dsa_mqa_splits_bucketed(est_sel, 1, D, n_heads);
        return (sp ? (h11 ? 3 : 2) : ((spl > 1) ? 1 : 0)) | (spl << 4);
    };

    // TurboChip v3: single predicated multi-step HIP graph with Scalar-L0 early-exit,
    // 1x 32B H2D + 1x 128B D2H + 1x cudaStreamSynchronize per regime span.
    if (turbochip_v3_enabled_ && can_mtp_chain_graph && mtp_all_predicable &&
        d_turbo_v3_ctrl_ != nullptr && h_turbo_v3_ctrl_ != nullptr) {
        const int row_elems = H;
        float carry_cum_prob = 1.0f;
        int32_t* d_v3_pos  = &d_turbo_v3_ctrl_->kv_pos;
        int32_t* d_v3_stop = &d_turbo_v3_ctrl_->stop_flag;

        for (int d0 = 0; d0 < k_steps; ) {
            bool sp0 = false, h11_0 = false;
            int spl0 = 1;
            const int kvp0 = mtp_kv_pos_ + d0;
            const int r0 = regime_for_pos(kvp0, sp0, h11_0, spl0);

            int max_len = k_steps - d0;
            int len = 1;
            while (len < max_len) {
                bool spn = false, h11_n = false;
                int spln = 1;
                if (regime_for_pos(kvp0 + len, spn, h11_n, spln) != r0) break;
                ++len;
            }

            const int64_t tok0 = (d0 == 0) ? last_token : out_draft_ids[size_t(d0 - 1)];
            int64_t tid0 = tok0;
            if (tid0 < 0 || tid0 >= cfg_.vocab_size) tid0 = 0;
            h_turbo_v3_ctrl_->tok_in    = static_cast<int32_t>(tid0);
            h_turbo_v3_ctrl_->kv_pos    = static_cast<int32_t>(kvp0);
            h_turbo_v3_ctrl_->stop_flag = 0;
            h_turbo_v3_ctrl_->n_emit    = static_cast<int32_t>(d0);
            h_turbo_v3_ctrl_->cum_prob  = carry_cum_prob;
            h_turbo_v3_ctrl_->steps_run = 0;
            h_turbo_v3_ctrl_->pad[0]    = 0;
            h_turbo_v3_ctrl_->pad[1]    = 0;
            HF_CUDA_CHECK(cudaMemcpyAsync(d_turbo_v3_ctrl_, h_turbo_v3_ctrl_, 32,
                                          cudaMemcpyHostToDevice, stream_));

            TurboV3GraphEntry* v3_entry = nullptr;
            const int v3_cap = use_graph_cache_ ? TURBO_V3_GRAPH_CACHE_SLOTS : 1;
            for (int i = 0; i < v3_cap; ++i) {
                auto& e = turbo_v3_graph_cache_[i];
                if (e.exec && e.base_d == d0 && e.len == len && e.k_steps == k_steps &&
                    e.regime == r0 && e.use_sl == use_sl &&
                    e.bellman == turbochip_v3_bellman_ &&
                    e.spec_min == spec_min_ && e.spec_chain1 == spec_chain1_ &&
                    e.spec_chain2 == spec_chain2_ &&
                    e.spec_always_d0 == spec_always_d0_ &&
                    e.gate_a == turbochip_v3_gate_a_ && e.gate_b0 == turbochip_v3_gate_b0_) {
                    v3_entry = &e;
                    break;
                }
            }
            if (!v3_entry) {
                int pick = 0;
                uint64_t oldest = UINT64_MAX;
                for (int i = 0; i < v3_cap; ++i) {
                    auto& e = turbo_v3_graph_cache_[i];
                    if (!e.exec) { pick = i; break; }
                    if (e.last_use < oldest) { oldest = e.last_use; pick = i; }
                }
                v3_entry = &turbo_v3_graph_cache_[pick];
                if (v3_entry->exec) {
                    (void)cudaGraphExecDestroy(v3_entry->exec);
                    *v3_entry = {};
                }
                cudaGraph_t g = nullptr;
                HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
                for (int s = 0; s < len; ++s) {
                    const int step_d = d0 + s;
                    const int32_t* step_stop = (s == 0) ? nullptr : d_v3_stop;
                    if (s > 0) {
                        launch_inc_i32_pred(d_v3_pos, step_stop, stream_);
                        HF_CUDA_CHECK(cudaPeekAtLastError());
                    }
                    const int32_t* d_tok_src = (s == 0)
                        ? &d_turbo_v3_ctrl_->tok_in
                        : reinterpret_cast<const int32_t*>(&d_turbo_v3_ctrl_->pairs[2 * (step_d - 1)]);
                    launch_embed_lookup_rows(
                        d_tok_emb_mapped_, d_tok_src, d_mixed_, 1, H, row_elems,
                        cfg_.vocab_size, tok_emb_dtype_code_, stream_, step_stop);
                    emit_mtp_step_body(
                        (d0 == 0 && s == 0) ? 0 : 1, 0,
                        /*graph_mode=*/true, sp0, h11_0, spl0,
                        &d_turbo_v3_ctrl_->pairs[2 * step_d],
                        d_v3_pos, step_stop);
                    launch_turbo_v3_gate(
                        d_turbo_v3_ctrl_, step_d, k_steps,
                        turbochip_v3_bellman_,
                        spec_min_, spec_chain1_, spec_chain2_,
                        turbochip_v3_gate_a_, turbochip_v3_gate_b0_, stream_,
                        spec_always_d0_);
                    HF_CUDA_CHECK(cudaPeekAtLastError());
                }
                HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
                HF_CUDA_CHECK(cudaGraphInstantiate(&v3_entry->exec, g, nullptr, nullptr, 0));
                HF_CUDA_CHECK(cudaGraphDestroy(g));
                v3_entry->base_d = d0;
                v3_entry->len = len;
                v3_entry->k_steps = k_steps;
                v3_entry->regime = r0;
                v3_entry->use_sl = use_sl;
                v3_entry->bellman = turbochip_v3_bellman_;
                v3_entry->spec_min = spec_min_;
                v3_entry->spec_chain1 = spec_chain1_;
                v3_entry->spec_chain2 = spec_chain2_;
                v3_entry->spec_always_d0 = spec_always_d0_;
                v3_entry->gate_a = turbochip_v3_gate_a_;
                v3_entry->gate_b0 = turbochip_v3_gate_b0_;
            }
            v3_entry->last_use = ++turbo_v3_graph_clock_;
            HF_CUDA_CHECK(cudaGraphLaunch(v3_entry->exec, stream_));
            if (d0 == 0 && len >= 1) {
                mtp_row0_valid_pos_ = mtp_kv_pos_;
                mtp_row0_valid_tok_ = last_token;
            }
            HF_CUDA_CHECK(cudaMemcpyAsync(
                h_turbo_v3_ctrl_, d_turbo_v3_ctrl_, sizeof(TurboV3DraftCtrl),
                cudaMemcpyDeviceToHost, stream_));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream_));

            const int steps_ran = std::clamp(int(h_turbo_v3_ctrl_->steps_run), 0, len);
            const int skipped = std::max(0, len - steps_ran);
            turbo_v3_steps_run_ += static_cast<uint64_t>(steps_ran);
            turbo_v3_steps_skipped_ += static_cast<uint64_t>(skipped);
            ++turbo_v3_launches_;
            prof_steps_this_call += static_cast<uint64_t>(steps_ran);
            mtp_graph_launches_ += static_cast<uint64_t>(steps_ran);
            ++mtp_chain_launches_;
            if (mtp_has_moe_pool) {
                for (int s = 0; s < steps_ran; ++s) {
                    moe_pool_.record_m1_exl3_full_vram_stats();
                }
            }

            if (d0 == 0 && steps_ran >= 1) {
                DraftOutPair p0 = {0, 1.0f};
                std::memcpy(&p0, &h_turbo_v3_ctrl_->pairs[0], sizeof(DraftOutPair));
                last_draft_d0_tok_ = p0.tok;
                last_draft_d0_prob_ = p0.prob;
            }
            if (steps_ran >= 1) {
                const int last_d = d0 + steps_ran - 1;
                DraftOutPair plast = {0, 1.0f};
                std::memcpy(&plast, &h_turbo_v3_ctrl_->pairs[2 * last_d], sizeof(DraftOutPair));
                last_draft_prob_ = plast.prob;
            }

            const int emit_total = std::clamp(int(h_turbo_v3_ctrl_->n_emit), int(out_draft_ids.size()), k_steps);
            for (int i = static_cast<int>(out_draft_ids.size()); i < emit_total; ++i) {
                int32_t tok_i = 0;
                std::memcpy(&tok_i, &h_turbo_v3_ctrl_->pairs[2 * i], sizeof(int32_t));
                out_draft_ids.push_back(static_cast<int64_t>(tok_i));
            }
            carry_cum_prob = h_turbo_v3_ctrl_->cum_prob;

            if (h_turbo_v3_ctrl_->stop_flag != 0 || d0 + len >= k_steps) {
                break;
            }
            d0 += len;
        }

        last_draft_ids_ = out_draft_ids;
        record_draft_prof();
        return static_cast<int>(out_draft_ids.size());
    }

    if (can_mtp_chain_graph) {
        const int row_elems = H;
        const int chunk_k = (mtp_chain_k_ > 0)
            ? std::clamp(mtp_chain_k_, 1, k_steps)
            : ((spec_min_ <= 0.0f) ? k_steps : std::min(k_steps, 3));

        for (int d0 = 0; d0 < k_steps; ) {
            bool sp0 = false, h11_0 = false;
            int spl0 = 1;
            const int kvp0 = mtp_kv_pos_ + d0;
            const int r0 = regime_for_pos(kvp0, sp0, h11_0, spl0);

            int max_len = std::min(chunk_k, k_steps - d0);
            int len = 1;
            while (len < max_len) {
                bool spn = false, h11_n = false;
                int spln = 1;
                if (regime_for_pos(kvp0 + len, spn, h11_n, spln) != r0) break;
                ++len;
            }

            const int64_t tok0 = (d0 == 0) ? last_token : out_draft_ids[size_t(d0 - 1)];
            int64_t tid0 = tok0;
            if (tid0 < 0 || tid0 >= cfg_.vocab_size) tid0 = 0;
            h_mtp_ctrl_[0] = static_cast<int32_t>(tid0);
            h_mtp_ctrl_[1] = static_cast<int32_t>(kvp0);
            HF_CUDA_CHECK(cudaMemcpyAsync(d_mtp_ctrl_, h_mtp_ctrl_, 2 * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream_));

            const int is_cont = (d0 == 0) ? 0 : 1;
            MtpChainGraphEntry* c_entry = nullptr;
            const int c_cap = use_graph_cache_ ? MTP_CHAIN_GRAPH_CACHE_SLOTS : 1;
            for (int i = 0; i < c_cap; ++i) {
                auto& e = mtp_chain_graph_cache_[i];
                if (e.exec && e.is_cont == is_cont && e.len == len &&
                    e.regime == r0 && e.use_sl == use_sl) {
                    c_entry = &e;
                    break;
                }
            }
            if (!c_entry) {
                int pick = 0;
                uint64_t oldest = UINT64_MAX;
                for (int i = 0; i < c_cap; ++i) {
                    auto& e = mtp_chain_graph_cache_[i];
                    if (!e.exec) { pick = i; break; }
                    if (e.last_use < oldest) { oldest = e.last_use; pick = i; }
                }
                c_entry = &mtp_chain_graph_cache_[pick];
                if (c_entry->exec) {
                    (void)cudaGraphExecDestroy(c_entry->exec);
                    *c_entry = {};
                }
                cudaGraph_t g = nullptr;
                HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
                for (int s = 0; s < len; ++s) {
                    if (s > 0) {
                        nemochonk_inc_i32_kernel<<<1, 1, 0, stream_>>>(d_mtp_pos_);
                        HF_CUDA_CHECK(cudaPeekAtLastError());
                    }
                    const int32_t* d_tok_src = (s == 0)
                        ? d_mtp_tok_in_
                        : reinterpret_cast<const int32_t*>(d_draft_pairs_ + size_t(2 * (s - 1)));
                    launch_embed_lookup_rows(
                        d_tok_emb_mapped_, d_tok_src, d_mixed_, 1, H, row_elems,
                        cfg_.vocab_size, tok_emb_dtype_code_, stream_);
                    emit_mtp_step_body(
                        (is_cont == 0 && s == 0) ? 0 : 1, 0,
                        /*graph_mode=*/true, sp0, h11_0, spl0,
                        d_draft_pairs_ + size_t(2 * s),
                        d_mtp_pos_, nullptr);
                }
                HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
                HF_CUDA_CHECK(cudaGraphInstantiate(&c_entry->exec, g, nullptr, nullptr, 0));
                HF_CUDA_CHECK(cudaGraphDestroy(g));
                c_entry->is_cont = is_cont;
                c_entry->len = len;
                c_entry->regime = r0;
                c_entry->use_sl = use_sl;
            }
            c_entry->last_use = ++mtp_chain_graph_clock_;
            HF_CUDA_CHECK(cudaGraphLaunch(c_entry->exec, stream_));
            if (d0 == 0 && len >= 1) {
                mtp_row0_valid_pos_ = mtp_kv_pos_;
                mtp_row0_valid_tok_ = last_token;
            }
            mtp_graph_launches_ += static_cast<uint64_t>(len);
            prof_steps_this_call += static_cast<uint64_t>(len);
            ++mtp_chain_launches_;
            if (mtp_has_moe_pool) {
                for (int s = 0; s < len; ++s) {
                    moe_pool_.record_m1_exl3_full_vram_stats();
                }
            }

            HF_CUDA_CHECK(cudaMemcpyAsync(
                h_draft_pairs_, d_draft_pairs_, size_t(len) * sizeof(DraftOutPair),
                cudaMemcpyDeviceToHost, stream_));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream_));

            bool stop = false;
            for (int s = 0; s < len; ++s) {
                DraftOutPair pair = {0, 1.0f};
                std::memcpy(&pair, h_draft_pairs_ + size_t(2 * s), sizeof(DraftOutPair));
                const int rc = process_draft_pair(d0 + s, pair);
                if (rc < 0) {
                    record_draft_prof();
                    return 0;
                }
                if (rc == 0) {
                    stop = true;
                    break;
                }
            }
            if (stop) break;
            d0 += len;
        }

        last_draft_ids_ = out_draft_ids;
        record_draft_prof();
        return static_cast<int>(out_draft_ids.size());
    }

    for (int d = 0; d < k_steps; ++d) {
        const int64_t tok = (d == 0) ? last_token : out_draft_ids[size_t(d - 1)];
        const int kv_pos = mtp_kv_pos_ + d;

        // Embed token into h_emb_buf_ -> d_mixed_ (single row)
        int64_t tid = tok;
        if (tid < 0 || tid >= cfg_.vocab_size) tid = 0;
        const int row_elems = tok_emb_wide_ ? cfg_.residual_dim() : H;
        if (tok_emb_dtype_ == "BF16") {
            const uint16_t* src = static_cast<const uint16_t*>(tok_emb_ptr_) + size_t(tid) * size_t(row_elems);
            for (int i = 0; i < H; ++i) h_emb_buf_[i] = nemochonk_bf16_bits_to_f32(src[i]);
        } else if (tok_emb_dtype_ == "F32") {
            const float* src = static_cast<const float*>(tok_emb_ptr_) + size_t(tid) * size_t(row_elems);
            std::memcpy(h_emb_buf_, src, size_t(H) * sizeof(float));
        } else {
            const uint16_t* src = static_cast<const uint16_t*>(tok_emb_ptr_) + size_t(tid) * size_t(row_elems);
            for (int i = 0; i < H; ++i) h_emb_buf_[i] = fp16_bits_to_f32(src[i]);
        }
        const int g_idx = (d == 0) ? 0 : 1;
        if (can_mtp_graph) {
            bool sparse_mode = false;
            bool use_hist11 = false;
            int mqa_splits = 1;
            const int regime = regime_for_pos(kv_pos, sparse_mode, use_hist11, mqa_splits);
            HF_CUDA_CHECK(cudaMemcpyAsync(d_mixed_, h_emb_buf_, size_t(H) * sizeof(float),
                                          cudaMemcpyHostToDevice, stream_));
            *h_mtp_pos_ = kv_pos;
            HF_CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos_, h_mtp_pos_, sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream_));
            MtpDraftGraphEntry* d_entry = nullptr;
            const int d_cap = use_graph_cache_ ? MTP_DRAFT_GRAPH_CACHE_SLOTS : 1;
            for (int i = 0; i < d_cap; ++i) {
                auto& e = mtp_draft_graph_cache_[i];
                if (e.exec && e.g_idx == g_idx && e.regime == regime && e.use_sl == use_sl) {
                    d_entry = &e;
                    break;
                }
            }
            if (!d_entry) {
                int pick = 0;
                uint64_t oldest = UINT64_MAX;
                for (int i = 0; i < d_cap; ++i) {
                    auto& e = mtp_draft_graph_cache_[i];
                    if (!e.exec) { pick = i; break; }
                    if (e.last_use < oldest) { oldest = e.last_use; pick = i; }
                }
                d_entry = &mtp_draft_graph_cache_[pick];
                if (d_entry->exec) {
                    (void)cudaGraphExecDestroy(d_entry->exec);
                    *d_entry = {};
                }
                cudaGraph_t g = nullptr;
                HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
                emit_mtp_step_body(g_idx, kv_pos, /*graph_mode=*/true, sparse_mode, use_hist11, mqa_splits,
                                   d_draft_pair_, d_mtp_pos_, nullptr);
                HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
                HF_CUDA_CHECK(cudaGraphInstantiate(&d_entry->exec, g, nullptr, nullptr, 0));
                HF_CUDA_CHECK(cudaGraphDestroy(g));
                d_entry->g_idx = g_idx;
                d_entry->regime = regime;
                d_entry->use_sl = use_sl;
            }
            d_entry->last_use = ++mtp_draft_graph_clock_;
            HF_CUDA_CHECK(cudaGraphLaunch(d_entry->exec, stream_));
            ++mtp_graph_launches_;
            if (mtp_has_moe_pool) {
                moe_pool_.record_m1_exl3_full_vram_stats();
            }
        } else {
            HF_CUDA_CHECK(cudaMemcpyAsync(d_mixed_, h_emb_buf_, size_t(H) * sizeof(float),
                                          cudaMemcpyHostToDevice, stream_));
            emit_mtp_step_body(g_idx, kv_pos, /*graph_mode=*/false, false, false, 1,
                               d_draft_pair_, d_mtp_pos_, nullptr);
        }
        ++prof_steps_this_call;

        DraftOutPair pair = {0, 1.0f};
        if (h_draft_pair_) {
            HF_CUDA_CHECK(cudaMemcpyAsync(h_draft_pair_, d_draft_pair_, sizeof(DraftOutPair),
                                          cudaMemcpyDeviceToHost, stream_));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
            std::memcpy(&pair, h_draft_pair_, sizeof(DraftOutPair));
        } else {
            HF_CUDA_CHECK(cudaMemcpyAsync(&pair, d_draft_pair_, sizeof(DraftOutPair),
                                          cudaMemcpyDeviceToHost, stream_));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
        const int rc = process_draft_pair(d, pair);
        if (rc < 0) {
            record_draft_prof();
            return 0;
        }
        if (rc == 0) break;
    }

    last_draft_ids_ = out_draft_ids;
    record_draft_prof();
    return static_cast<int>(out_draft_ids.size());
}

// ============================================================================
// Host-RAM Prefix Cache + PrefixDiskSpill + CacheScout
// ============================================================================

void NemoChonkEngine::evict_prefix_kv_if_needed(
    size_t incoming_bytes,
    std::vector<EvictedKvVictim>* out_victims)
{
    while (!prefix_kv_ring_.empty() &&
           prefix_kv_bytes_used_ + incoming_bytes > prefix_kv_bytes_budget_) {
        auto victim = prefix_kv_ring_.end();
        for (auto it = prefix_kv_ring_.begin(); it != prefix_kv_ring_.end(); ++it) {
            if (it->second.pinned) continue;
            if (victim == prefix_kv_ring_.end() || it->second.last_use < victim->second.last_use) {
                victim = it;
            }
        }
        if (victim == prefix_kv_ring_.end()) {
            victim = prefix_kv_ring_.begin();
            for (auto it = prefix_kv_ring_.begin(); it != prefix_kv_ring_.end(); ++it) {
                if (it->second.last_use < victim->second.last_use) victim = it;
            }
        }
        if (disk_spill_.enabled() && victim->second.dirty_spill && victim->second.data) {
            if (out_victims) {
                out_victims->push_back(EvictedKvVictim{
                    victim->first,
                    victim->second.data,
                    victim->second.parent_hash,
                    victim->second.block_idx,
                    victim->second.last_use
                });
            } else {
                PrefixDiskSpill::KvDiskMeta meta{};
                meta.parent_hash = victim->second.parent_hash;
                if (victim->second.block_idx >= 0) {
                    meta.prefix_tokens = (victim->second.block_idx + 1) * PREFIX_BLOCK_TOKENS;
                }
                meta.last_epoch = victim->second.last_use;
                (void)disk_spill_.enqueue_kv(victim->first, meta, victim->second.data->data(), victim->second.data->size());
            }
        }
        prefix_kv_bytes_used_ -= victim->second.data ? victim->second.data->size() : 0;
        prefix_kv_ring_.erase(victim);
        ++prefix_evictions_;
    }
}

void NemoChonkEngine::flush_evicted_kv_victims(const std::vector<EvictedKvVictim>& victims) {
    if (!disk_spill_.enabled() || victims.empty()) return;
    for (const auto& v : victims) {
        if (!v.data) continue;
        PrefixDiskSpill::KvDiskMeta meta{};
        meta.parent_hash = v.parent_hash;
        if (v.block_idx >= 0) {
            meta.prefix_tokens = (v.block_idx + 1) * PREFIX_BLOCK_TOKENS;
        }
        meta.last_epoch = v.last_use;
        (void)disk_spill_.enqueue_kv_shared(v.hash, meta, v.data);
    }
}

void NemoChonkEngine::evict_prefix_state_if_needed(
    size_t incoming_bytes,
    std::vector<EvictedStateVictim>* out_victims)
{
    while (!prefix_state_ring_.empty() &&
           prefix_state_bytes_used_ + incoming_bytes > prefix_state_bytes_budget_) {
        auto victim = prefix_state_ring_.end();
        for (auto it = prefix_state_ring_.begin(); it != prefix_state_ring_.end(); ++it) {
            if (it->second.pinned) continue;
            if (victim == prefix_state_ring_.end() || it->second.last_use < victim->second.last_use) {
                victim = it;
            }
        }
        if (victim == prefix_state_ring_.end()) {
            victim = prefix_state_ring_.begin();
            for (auto it = prefix_state_ring_.begin(); it != prefix_state_ring_.end(); ++it) {
                if (it->second.last_use < victim->second.last_use) victim = it;
            }
        }
        if (disk_spill_.enabled() && victim->second.dirty_spill && victim->second.state_bytes) {
            if (out_victims) {
                out_victims->push_back(EvictedStateVictim{
                    victim->first,
                    victim->second.state_bytes,
                    victim->second.prefix_len,
                    victim->second.last_use
                });
            } else {
                PrefixDiskSpill::StateDiskMeta meta{};
                meta.prefix_tokens = victim->second.prefix_len;
                meta.last_epoch = victim->second.last_use;
                (void)disk_spill_.enqueue_state(victim->first, meta,
                                                victim->second.state_bytes->data(),
                                                victim->second.state_bytes->size());
            }
        }
        prefix_state_bytes_used_ -= victim->second.state_bytes ? victim->second.state_bytes->size() : 0;
        prefix_state_ring_.erase(victim);
        ++prefix_evictions_;
    }
}

void NemoChonkEngine::flush_evicted_state_victims(const std::vector<EvictedStateVictim>& victims) {
    if (!disk_spill_.enabled() || victims.empty()) return;
    for (const auto& v : victims) {
        if (!v.state_bytes) continue;
        PrefixDiskSpill::StateDiskMeta meta{};
        meta.prefix_tokens = v.prefix_len;
        meta.last_epoch = v.last_use;
        (void)disk_spill_.enqueue_state_shared(v.hash, meta, v.state_bytes);
    }
}

void NemoChonkEngine::flush_dirty_prefix_to_disk() {
    if (!disk_spill_.enabled()) return;
    size_t kv_flushed = 0;
    size_t st_flushed = 0;
    {
        // Lock order matches evict_prefix_*_if_needed (prefix_mtx_ -> disk_spill_.mtx_)
        // and avoids duplicating multi-GB RAM payloads just to enqueue on shutdown.
        std::lock_guard<std::mutex> lk(prefix_mtx_);
        if (kv_block_payload_bytes_ > 0) {
            for (auto& kv : prefix_kv_ring_) {
                if (!kv.second.dirty_spill) continue;
                if (!kv.second.data || kv.second.data->size() != kv_block_payload_bytes_) continue;
                PrefixDiskSpill::KvDiskMeta meta{};
                meta.parent_hash = kv.second.parent_hash;
                if (kv.second.block_idx >= 0) {
                    meta.prefix_tokens = (kv.second.block_idx + 1) * PREFIX_BLOCK_TOKENS;
                }
                meta.last_epoch = kv.second.last_use;
                if (disk_spill_.enqueue_kv(kv.first, meta, kv.second.data->data(), kv.second.data->size())) {
                    kv.second.dirty_spill = !disk_spill_.last_write_ok();
                    ++kv_flushed;
                }
            }
        }
        if (state_payload_bytes_ > 0) {
            for (auto& st : prefix_state_ring_) {
                if (!st.second.dirty_spill) continue;
                if (!st.second.state_bytes || st.second.state_bytes->size() != state_payload_bytes_) continue;
                PrefixDiskSpill::StateDiskMeta meta{};
                meta.prefix_tokens = st.second.prefix_len;
                meta.last_epoch = st.second.last_use;
                if (disk_spill_.enqueue_state(st.first, meta,
                                              st.second.state_bytes->data(),
                                              st.second.state_bytes->size())) {
                    st.second.dirty_spill = !disk_spill_.last_write_ok();
                    ++st_flushed;
                }
            }
        }
    }
    const bool flushed = disk_spill_.flush();
    if (!flushed) {
        std::fprintf(stderr,
            "[nemochonk][prefix-spill] Warning: shutdown flush failed (%llu write error(s)): %s\n",
            static_cast<unsigned long long>(disk_spill_.write_errors()),
            disk_spill_.last_error().c_str());
        std::fflush(stderr);
    } else if (kv_flushed > 0 || st_flushed > 0) {
        std::fprintf(stderr,
            "[nemochonk][prefix-spill] shutdown flush persisted %zu KV + %zu state dirty entries\n",
            kv_flushed, st_flushed);
        std::fflush(stderr);
    }
}

void NemoChonkEngine::set_pending_prefix_breakpoints(std::vector<int> offsets) {
    pending_prefix_breakpoints_ = std::move(offsets);
}

// Touch sites (live prefill hit, parked-session resume, restore_longest_prefix):
// restamp the given chain in REVERSE position order (root last) across BOTH
// rings, so the chain root holds the newest last_use and is evicted last.
// NOTE (Audit2b B): the save_prefix_boundaries capture tail does NOT use this
// helper anymore — it restamps the KV ring whole-chain root-newest but the
// state ring only for the new blocks in ascending order (deepest checkpoint
// newest), preserving the pre-Audit1b state-ring LRU order. The state-ring
// root-last order at the touch sites below is unchanged from before Audit1b.
void NemoChonkEngine::touch_chain_root_last_locked(const std::vector<Hash128>& hashes, int n_blocks) {
    const int lim = std::min(n_blocks, static_cast<int>(hashes.size()));
    stamp_chain_root_last(lim, [&](int b) {
        const Hash128 h = hashes[size_t(b)];
        if (auto kit = prefix_kv_ring_.find(h); kit != prefix_kv_ring_.end()) {
            kit->second.last_use = ++prefix_clock_;
        }
        if (auto sit = prefix_state_ring_.find(h); sit != prefix_state_ring_.end()) {
            sit->second.last_use = ++prefix_clock_;
        }
    });
}

void NemoChonkEngine::set_current_leaf(Hash128 n) noexcept {
    transition_session_leaf(current_session_leaf_, n, [&](Hash128 leaf, bool in_use) {
        disk_spill_.set_session_in_use(leaf, in_use);
    });
}

void NemoChonkEngine::record_session_manifest(
    Hash128 leaf,
    const std::vector<Hash128>& blocks,
    const std::vector<Hash128>& states)
{
    if (!disk_spill_.enabled() || in_guest_mode_ || leaf.is_zero() || blocks.empty()) return;
    Hash128 supersede{};
    if (!current_session_leaf_.is_zero() && current_session_leaf_ != leaf &&
        std::find(blocks.begin(), blocks.end(), current_session_leaf_) != blocks.end()) {
        supersede = current_session_leaf_;
    }
    (void)disk_spill_.record_session(leaf, blocks, states, /*last_used_unix=*/0, supersede);
    set_current_leaf(leaf);
}

void NemoChonkEngine::dirty_kv_write(int pos, int m, int mtp_pos, int mtp_m) noexcept {
    if (m > 0) {
        resident_.dirty(pos, m);
        if (in_guest_mode_) {
            guest_max_extent_ = std::max(guest_max_extent_, pos + m);
        }
    }
    if (mtp_pos >= 0 && mtp_m > 0) {
        resident_.dirty_mtp_write(mtp_pos, mtp_m);
        if (in_guest_mode_) {
            guest_max_extent_ = std::max(guest_max_extent_, mtp_pos + mtp_m + 1);
        }
    }
}

void NemoChonkEngine::gather_indexer_blocks_to_pending(
    const std::vector<int>& block_ids,
    std::vector<std::vector<uint8_t>>& dst_bufs,
    size_t idx_base_off,
    size_t mtp_base_off,
    size_t mtp_idx_rb)
{
    const size_t n_blk = block_ids.size();
    if (n_blk == 0) return;
    const size_t idx_blk_sz = size_t(PREFIX_BLOCK_TOKENS) * dsa_idx_k_row_bytes_;
    const bool do_mtp = has_mtp() && d_mtp_idx_k_cache_ && mtp_idx_rb > 0 && !dig_mtp_active();
    const bool zero_mtp = has_mtp() && d_mtp_idx_k_cache_ && mtp_idx_rb > 0 && dig_mtp_active();
    const size_t mtp_blk_sz = size_t(PREFIX_BLOCK_TOKENS) * mtp_idx_rb;
    const size_t per_blk_total = size_t(num_indexer_layers_) * idx_blk_sz + (do_mtp ? mtp_blk_sz : 0ULL);
    if (per_blk_total == 0 && !zero_mtp) return;

    if (h_dsa_idx_k_pageable_ != nullptr) {
        for (size_t i = 0; i < n_blk; ++i) {
            const int b = block_ids[i];
            const int tok_start = b * PREFIX_BLOCK_TOKENS;
            uint8_t* dst_buf = dst_bufs[i].data();
            for (int io = 0; io < num_indexer_layers_; ++io) {
                const uint8_t* src = h_dsa_idx_k_pageable_ + size_t(io) * dsa_idx_k_layer_bytes_ +
                                     size_t(tok_start) * dsa_idx_k_row_bytes_;
                std::memcpy(dst_buf + idx_base_off + size_t(io) * idx_blk_sz, src, idx_blk_sz);
            }
            if (do_mtp) {
                const int mtp_start = (b == 0) ? 0 : (tok_start - 1);
                const int mtp_rows  = (b == 0) ? (PREFIX_BLOCK_TOKENS - 1) : PREFIX_BLOCK_TOKENS;
                const size_t copy_sz = size_t(mtp_rows) * mtp_idx_rb;
                if (mtp_start + mtp_rows <= mtp_kv_pos_) {
                    HF_CUDA_CHECK(cudaMemcpyAsync(
                        dst_buf + mtp_base_off,
                        d_mtp_idx_k_cache_ + size_t(mtp_start) * mtp_idx_rb,
                        copy_sz, cudaMemcpyDeviceToHost, stream_));
                    if (copy_sz < mtp_blk_sz) {
                        std::memset(dst_buf + mtp_base_off + copy_sz, 0, mtp_blk_sz - copy_sz);
                    }
                } else {
                    std::memset(dst_buf + mtp_base_off, 0, mtp_blk_sz);
                }
            } else if (zero_mtp) {
                std::memset(dst_buf + mtp_base_off, 0, mtp_blk_sz);
            }
        }
        if (do_mtp) HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        return;
    }

    // Fallback when pinned gather buffer is unavailable.
    if (!h_idx_stage_ || h_idx_stage_bytes_ < per_blk_total) {
        for (size_t i = 0; i < n_blk; ++i) {
            const int b = block_ids[i];
            const int tok_start = b * PREFIX_BLOCK_TOKENS;
            uint8_t* dst_buf = dst_bufs[i].data();
            for (int io = 0; io < num_indexer_layers_; ++io) {
                const uint8_t* src = d_dsa_idx_k_cache_ + size_t(io) * dsa_idx_k_layer_bytes_ +
                                     size_t(tok_start) * dsa_idx_k_row_bytes_;
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    dst_buf + idx_base_off + size_t(io) * idx_blk_sz, src, idx_blk_sz,
                    cudaMemcpyDeviceToHost, stream_));
            }
            if (do_mtp) {
                const int mtp_start = (b == 0) ? 0 : (tok_start - 1);
                const int mtp_rows  = (b == 0) ? (PREFIX_BLOCK_TOKENS - 1) : PREFIX_BLOCK_TOKENS;
                const size_t copy_sz = size_t(mtp_rows) * mtp_idx_rb;
                if (mtp_start + mtp_rows <= mtp_kv_pos_) {
                    HF_CUDA_CHECK(cudaMemcpyAsync(
                        dst_buf + mtp_base_off,
                        d_mtp_idx_k_cache_ + size_t(mtp_start) * mtp_idx_rb,
                        copy_sz, cudaMemcpyDeviceToHost, stream_));
                    if (copy_sz < mtp_blk_sz) {
                        std::memset(dst_buf + mtp_base_off + copy_sz, 0, mtp_blk_sz - copy_sz);
                    }
                } else {
                    std::memset(dst_buf + mtp_base_off, 0, mtp_blk_sz);
                }
            } else if (zero_mtp) {
                std::memset(dst_buf + mtp_base_off, 0, mtp_blk_sz);
            }
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        return;
    }

    // Group contiguous block IDs into spans and issue 1 pinned D2H copy per layer per span!
    const size_t max_run_blks = std::max<size_t>(1, h_idx_stage_bytes_ / per_blk_total);
    size_t i = 0;
    while (i < n_blk) {
        size_t j = i + 1;
        while (j < n_blk && (j - i) < max_run_blks && block_ids[j] == block_ids[j - 1] + 1) {
            ++j;
        }
        const int b0 = block_ids[i];
        const size_t run_len = j - i;
        size_t stage_off = 0;
        std::vector<size_t> layer_offs(size_t(num_indexer_layers_), 0);
        for (int io = 0; io < num_indexer_layers_; ++io) {
            layer_offs[size_t(io)] = stage_off;
            const size_t copy_sz = run_len * idx_blk_sz;
            const uint8_t* src = d_dsa_idx_k_cache_ + size_t(io) * dsa_idx_k_layer_bytes_ +
                                 size_t(b0) * idx_blk_sz;
            HF_CUDA_CHECK(cudaMemcpyAsync(
                h_idx_stage_ + stage_off, src, copy_sz, cudaMemcpyDeviceToHost, stream_));
            stage_off += copy_sz;
        }
        size_t mtp_stage_off = stage_off;
        const int mtp_r0 = (b0 == 0) ? 0 : (b0 * PREFIX_BLOCK_TOKENS - 1);
        const int mtp_r1 = (b0 + int(run_len)) * PREFIX_BLOCK_TOKENS - 1;
        const bool mtp_run_valid = do_mtp && (mtp_r1 <= mtp_kv_pos_) && (mtp_r1 > mtp_r0);
        if (mtp_run_valid) {
            const size_t mtp_copy_sz = size_t(mtp_r1 - mtp_r0) * mtp_idx_rb;
            HF_CUDA_CHECK(cudaMemcpyAsync(
                h_idx_stage_ + mtp_stage_off,
                d_mtp_idx_k_cache_ + size_t(mtp_r0) * mtp_idx_rb,
                mtp_copy_sz, cudaMemcpyDeviceToHost, stream_));
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));

        for (size_t k = 0; k < run_len; ++k) {
            const int b = block_ids[i + k];
            uint8_t* dst_buf = dst_bufs[i + k].data();
            for (int io = 0; io < num_indexer_layers_; ++io) {
                std::memcpy(dst_buf + idx_base_off + size_t(io) * idx_blk_sz,
                            h_idx_stage_ + layer_offs[size_t(io)] + k * idx_blk_sz,
                            idx_blk_sz);
            }
            if (do_mtp) {
                if (mtp_run_valid) {
                    const int b_mtp_start = (b == 0) ? 0 : (b * PREFIX_BLOCK_TOKENS - 1);
                    const int b_mtp_rows  = (b == 0) ? (PREFIX_BLOCK_TOKENS - 1) : PREFIX_BLOCK_TOKENS;
                    const size_t copy_sz = size_t(b_mtp_rows) * mtp_idx_rb;
                    const size_t rel_off = size_t(b_mtp_start - mtp_r0) * mtp_idx_rb;
                    std::memcpy(dst_buf + mtp_base_off, h_idx_stage_ + mtp_stage_off + rel_off, copy_sz);
                    if (copy_sz < mtp_blk_sz) {
                        std::memset(dst_buf + mtp_base_off + copy_sz, 0, mtp_blk_sz - copy_sz);
                    }
                } else {
                    std::memset(dst_buf + mtp_base_off, 0, mtp_blk_sz);
                }
            } else if (zero_mtp) {
                std::memset(dst_buf + mtp_base_off, 0, mtp_blk_sz);
            }
        }
        i = j;
    }
}

void NemoChonkEngine::scatter_indexer_blocks_from_restore(
    const std::vector<int>& copy_blocks,
    const std::vector<std::shared_ptr<std::vector<uint8_t>>>& restore_bufs,
    size_t idx_base_off,
    size_t mtp_base_off,
    size_t mtp_idx_rb)
{
    const size_t n_blk = copy_blocks.size();
    if (n_blk == 0) return;
    const size_t idx_blk_sz = size_t(PREFIX_BLOCK_TOKENS) * dsa_idx_k_row_bytes_;
    const bool do_mtp = has_mtp() && d_mtp_idx_k_cache_ && mtp_idx_rb > 0 && !dig_mtp_active();
    const size_t mtp_blk_sz = size_t(PREFIX_BLOCK_TOKENS) * mtp_idx_rb;
    const size_t per_blk_total = size_t(num_indexer_layers_) * idx_blk_sz + (do_mtp ? mtp_blk_sz : 0ULL);
    if (per_blk_total == 0) return;

    if (h_dsa_idx_k_pageable_ != nullptr) {
        if (cpu_mqa_state_) cpu_mqa_state_->reset_idx_bounce_valid();
        for (int b : copy_blocks) {
            const uint8_t* kv_ptr = restore_bufs[size_t(b)]->data();
            for (int io = 0; io < num_indexer_layers_; ++io) {
                uint8_t* dst = h_dsa_idx_k_pageable_ + size_t(io) * dsa_idx_k_layer_bytes_ +
                               size_t(b) * idx_blk_sz;
                std::memcpy(dst, kv_ptr + idx_base_off + size_t(io) * idx_blk_sz, idx_blk_sz);
            }
            if (do_mtp) {
                const int mtp_start = (b == 0) ? 0 : (b * PREFIX_BLOCK_TOKENS - 1);
                const int mtp_rows  = (b == 0) ? (PREFIX_BLOCK_TOKENS - 1) : PREFIX_BLOCK_TOKENS;
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_mtp_idx_k_cache_ + size_t(mtp_start) * mtp_idx_rb,
                    kv_ptr + mtp_base_off,
                    size_t(mtp_rows) * mtp_idx_rb,
                    cudaMemcpyHostToDevice, stream_));
            }
        }
        return;
    }

    if (!h_idx_stage_ || h_idx_stage_bytes_ < per_blk_total) {
        for (int b : copy_blocks) {
            const uint8_t* kv_ptr = restore_bufs[size_t(b)]->data();
            for (int io = 0; io < num_indexer_layers_; ++io) {
                uint8_t* dst = d_dsa_idx_k_cache_ + size_t(io) * dsa_idx_k_layer_bytes_ +
                               size_t(b) * idx_blk_sz;
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    dst, kv_ptr + idx_base_off + size_t(io) * idx_blk_sz, idx_blk_sz,
                    cudaMemcpyHostToDevice, stream_));
            }
            if (do_mtp) {
                const int mtp_start = (b == 0) ? 0 : (b * PREFIX_BLOCK_TOKENS - 1);
                const int mtp_rows  = (b == 0) ? (PREFIX_BLOCK_TOKENS - 1) : PREFIX_BLOCK_TOKENS;
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_mtp_idx_k_cache_ + size_t(mtp_start) * mtp_idx_rb,
                    kv_ptr + mtp_base_off,
                    size_t(mtp_rows) * mtp_idx_rb,
                    cudaMemcpyHostToDevice, stream_));
            }
        }
        return;
    }

    // Group contiguous blocks into spans; gather in pinned RAM and issue 1 H2D copy per layer per span!
    const size_t max_run_blks = std::max<size_t>(1, h_idx_stage_bytes_ / per_blk_total);
    size_t i = 0;
    while (i < n_blk) {
        size_t j = i + 1;
        while (j < n_blk && (j - i) < max_run_blks && copy_blocks[j] == copy_blocks[j - 1] + 1) {
            ++j;
        }
        if (i > 0) {
            // Ensure previous batch finished reading h_idx_stage_ before refilling it.
            HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
        const int b0 = copy_blocks[i];
        const size_t run_len = j - i;
        size_t stage_off = 0;
        for (int io = 0; io < num_indexer_layers_; ++io) {
            uint8_t* plane = h_idx_stage_ + stage_off;
            for (size_t k = 0; k < run_len; ++k) {
                const int b = copy_blocks[i + k];
                const uint8_t* kv_ptr = restore_bufs[size_t(b)]->data();
                std::memcpy(plane + k * idx_blk_sz,
                            kv_ptr + idx_base_off + size_t(io) * idx_blk_sz,
                            idx_blk_sz);
            }
            const size_t copy_sz = run_len * idx_blk_sz;
            uint8_t* dst = d_dsa_idx_k_cache_ + size_t(io) * dsa_idx_k_layer_bytes_ +
                           size_t(b0) * idx_blk_sz;
            HF_CUDA_CHECK(cudaMemcpyAsync(dst, plane, copy_sz, cudaMemcpyHostToDevice, stream_));
            stage_off += copy_sz;
        }
        if (do_mtp) {
            const int mtp_r0 = (b0 == 0) ? 0 : (b0 * PREFIX_BLOCK_TOKENS - 1);
            const int mtp_r1 = (b0 + int(run_len)) * PREFIX_BLOCK_TOKENS - 1;
            uint8_t* plane = h_idx_stage_ + stage_off;
            for (size_t k = 0; k < run_len; ++k) {
                const int b = copy_blocks[i + k];
                const uint8_t* kv_ptr = restore_bufs[size_t(b)]->data();
                const int b_mtp_start = (b == 0) ? 0 : (b * PREFIX_BLOCK_TOKENS - 1);
                const int b_mtp_rows  = (b == 0) ? (PREFIX_BLOCK_TOKENS - 1) : PREFIX_BLOCK_TOKENS;
                const size_t rel_off = size_t(b_mtp_start - mtp_r0) * mtp_idx_rb;
                std::memcpy(plane + rel_off, kv_ptr + mtp_base_off, size_t(b_mtp_rows) * mtp_idx_rb);
            }
            const size_t mtp_copy_sz = size_t(mtp_r1 - mtp_r0) * mtp_idx_rb;
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_mtp_idx_k_cache_ + size_t(mtp_r0) * mtp_idx_rb,
                plane, mtp_copy_sz, cudaMemcpyHostToDevice, stream_));
        }
        i = j;
    }
}

void NemoChonkEngine::free_parked_session_slots() noexcept {
    for (auto& ps : parked_sessions_) {
        if (ps.h_state_fp32) {
            (void)cudaFreeHost(ps.h_state_fp32);
            ps.h_state_fp32 = nullptr;
            ps.h_state_bytes = 0;
        }
        ps.chain.clear();
        ps.history.clear();
        ps.trunk_hidden.clear();
        ps.tail_rows.clear();
        ps.cur_pos = 0;
        ps.mtp_kv_pos = 0;
        ps.tail_tokens = 0;
        ps.last_use = 0;
        ps.valid = false;
    }
}

void NemoChonkEngine::clear_session_on_error() noexcept {
    resident_.clear();
    try {
        reset_sequence();
    } catch (...) {}
}

SessionDecision NemoChonkEngine::classify_session_request(
    const int64_t* tokens, size_t n_tokens, int max_tokens)
{
    SessionDecision dec;
    if (!initialized_ || !session_parking_enabled_ || !tokens || n_tokens == 0) {
        dec.action = SessionAction::StartNew;
        return dec;
    }
    SessionKey key;
    key.adapter = active_adapter_hash();
    key.decensor = active_decensor_hash_;
    if (n_tokens >= size_t(PREFIX_BLOCK_TOKENS)) {
        const Hash128 seed = Hash128{
            model_fp_hash_.hi ^ (key.adapter.hi ^ key.decensor.hi),
            model_fp_hash_.lo ^ (key.adapter.lo ^ key.decensor.lo)
        };
        key.first_block = hf::blake3_128_chain(seed, tokens, PREFIX_BLOCK_TOKENS);
    }
    const bool live_active = !in_guest_mode_ && cur_pos_ > 0;
    const bool has_pending_hot = (pending_hot_resume_slot_ >= 0 &&
                                  pending_hot_resume_slot_ < SessionParkingPolicy::kMaxParkedSlots &&
                                  parked_sessions_[size_t(pending_hot_resume_slot_)].valid);
    return parking_policy_.classify(
        key, max_tokens, tokens, n_tokens,
        live_active, history_ids_, active_adapter_hash(), active_decensor_hash_,
        parked_sessions_, has_pending_hot);
}

int NemoChonkEngine::park_current_session(int exclude_slot) {
    if (!initialized_ || !session_parking_enabled_ || cur_pos_ <= 0 || in_guest_mode_) return -1;
    const int slot = SessionParkingPolicy::choose_evict_slot(parked_sessions_, exclude_slot);
    auto& ps = parked_sessions_[size_t(slot)];
    // Invalidate slot before mutating any field so a mid-copy throw never leaves a half-overwritten valid slot.
    ps.valid = false;

    const size_t g_bytes = gdp_state_elems_ * sizeof(float);
    const size_t c_bytes = gdp_conv_elems_ * sizeof(float);
    const size_t need_fp32 = g_bytes + c_bytes;
    if (need_fp32 > 0 && (!ps.h_state_fp32 || ps.h_state_bytes < need_fp32)) {
        if (ps.h_state_fp32) (void)cudaFreeHost(ps.h_state_fp32);
        if (cudaHostAlloc(&ps.h_state_fp32, need_fp32, cudaHostAllocDefault) != cudaSuccess || !ps.h_state_fp32) {
            ps.h_state_fp32 = nullptr;
            ps.h_state_bytes = 0;
            return -1;
        }
        ps.h_state_bytes = need_fp32;
    }

    // Ensure all completed 256-token blocks of this session are safely saved in prefix ring before parking.
    if (cur_pos_ >= PREFIX_BLOCK_TOKENS) {
        capture_prefix_snapshot();
    }

    if (need_fp32 > 0) {
        if (g_bytes > 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(ps.h_state_fp32, current_gdp_state(), g_bytes,
                                          cudaMemcpyDeviceToHost, stream_));
        }
        if (c_bytes > 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(ps.h_state_fp32 + g_bytes, current_gdp_conv_state(), c_bytes,
                                          cudaMemcpyDeviceToHost, stream_));
        }
    }
    if (has_mtp() && d_last_trunk_hidden_) {
        ps.trunk_hidden.resize(size_t(cfg_.dim));
        HF_CUDA_CHECK(cudaMemcpyAsync(ps.trunk_hidden.data(), d_last_trunk_hidden_,
                                      size_t(cfg_.dim) * sizeof(float),
                                      cudaMemcpyDeviceToHost, stream_));
    } else {
        ps.trunk_hidden.clear();
    }

    const int n_full = cur_pos_ / PREFIX_BLOCK_TOKENS;
    const int tail_tokens = cur_pos_ % PREFIX_BLOCK_TOKENS;
    ps.tail_tokens = tail_tokens;
    if (tail_tokens > 0) {
        const size_t mtp_idx_rb = has_mtp() ? mtp_idx_k_row_bytes_ : 0ULL;
        const size_t kv_sz = size_t(tail_tokens) * dsa_kv_row_bytes_;
        const size_t idx_sz = size_t(tail_tokens) * dsa_idx_k_row_bytes_;
        const int tail_start = n_full * PREFIX_BLOCK_TOKENS;
        const int mtp_start = (n_full == 0) ? 0 : (tail_start - 1);
        const int mtp_rows = (n_full == 0) ? std::max(0, tail_tokens - 1) : tail_tokens;
        const size_t mtp_kv_sz = has_mtp() ? size_t(mtp_rows) * dsa_kv_row_bytes_ : 0ULL;
        const size_t mtp_idx_sz = has_mtp() ? size_t(mtp_rows) * mtp_idx_rb : 0ULL;
        const size_t total_tail = size_t(cfg_.num_dsa_layers) * kv_sz +
                                  size_t(num_indexer_layers_) * idx_sz +
                                  mtp_kv_sz + mtp_idx_sz;
        ps.tail_rows.resize(total_tail);
        if (dsa_kv_is_host_) HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        size_t off = 0;
        for (int qo = 0; qo < cfg_.num_dsa_layers; ++qo) {
            const size_t byte_off = size_t(qo) * dsa_kv_layer_bytes_ + size_t(tail_start) * dsa_kv_row_bytes_;
            if (dsa_kv_is_host_) {
                uint8_t* h_kv_base = h_dsa_kv_pageable_ ? h_dsa_kv_pageable_ : h_dsa_kv_cache_;
                std::memcpy(ps.tail_rows.data() + off, h_kv_base + byte_off, kv_sz);
            } else {
                HF_CUDA_CHECK(cudaMemcpyAsync(ps.tail_rows.data() + off, d_dsa_kv_cache_ + byte_off,
                                              kv_sz, cudaMemcpyDeviceToHost, stream_));
            }
            off += kv_sz;
        }
        for (int io = 0; io < num_indexer_layers_; ++io) {
            if (h_dsa_idx_k_pageable_ != nullptr) {
                const uint8_t* src = h_dsa_idx_k_pageable_ + size_t(io) * dsa_idx_k_layer_bytes_ +
                                     size_t(tail_start) * dsa_idx_k_row_bytes_;
                std::memcpy(ps.tail_rows.data() + off, src, idx_sz);
            } else {
                const uint8_t* src = d_dsa_idx_k_cache_ + size_t(io) * dsa_idx_k_layer_bytes_ +
                                     size_t(tail_start) * dsa_idx_k_row_bytes_;
                HF_CUDA_CHECK(cudaMemcpyAsync(ps.tail_rows.data() + off, src, idx_sz,
                                              cudaMemcpyDeviceToHost, stream_));
            }
            off += idx_sz;
        }
        if (has_mtp() && mtp_rows > 0 && mtp_start + mtp_rows <= mtp_kv_pos_) {
            if (!mtp_kv_is_ring()) {
                if (dsa_kv_is_host_) {
                    std::memcpy(ps.tail_rows.data() + off, h_mtp_kv_cache_ + size_t(mtp_start) * dsa_kv_row_bytes_, mtp_kv_sz);
                } else {
                    HF_CUDA_CHECK(cudaMemcpyAsync(ps.tail_rows.data() + off,
                                                  d_mtp_kv_cache_ + size_t(mtp_start) * dsa_kv_row_bytes_,
                                                  mtp_kv_sz, cudaMemcpyDeviceToHost, stream_));
                }
            } else {
                std::memset(ps.tail_rows.data() + off, 0, mtp_kv_sz);
            }
            off += mtp_kv_sz;
            if (!dig_mtp_active()) {
                HF_CUDA_CHECK(cudaMemcpyAsync(ps.tail_rows.data() + off,
                                              d_mtp_idx_k_cache_ + size_t(mtp_start) * mtp_idx_rb,
                                              mtp_idx_sz, cudaMemcpyDeviceToHost, stream_));
            } else {
                std::memset(ps.tail_rows.data() + off, 0, mtp_idx_sz);
            }
        }
    } else {
        ps.tail_rows.clear();
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));

    ps.adapter = active_adapter_hash();
    ps.decensor = active_decensor_hash_;
    ps.rolling = prefix_rolling_hash_;
    ps.history = history_ids_;
    ps.cur_pos = cur_pos_;
    ps.mtp_kv_pos = mtp_kv_pos_;
    ps.lora_phase = lora_phase_state_;
    ps.decensor_think = decensor_in_think_;
    ps.last_use = ++parked_clock_;
    ps.chain.clear();
    if (n_full > 0) {
        std::lock_guard<std::mutex> lk(prefix_mtx_);
        resolve_prefix_hashes_locked(history_ids_.data(), n_full, ps.chain);
        for (int b = 0; b < n_full; ++b) {
            resident_.mark_block(b, ps.chain[size_t(b)]);
        }
    }
    ps.valid = true;
    return slot;
}

bool NemoChonkEngine::resume_parked_session(int slot, const int64_t* tokens, size_t n_tokens) {
    if (!initialized_ || !session_parking_enabled_ || slot < 0 ||
        slot >= SessionParkingPolicy::kMaxParkedSlots) {
        return false;
    }
    auto& ps = parked_sessions_[size_t(slot)];
    if (!ps.valid || ps.cur_pos <= 0 || !ps.h_state_fp32) return false;
    if (!(ps.adapter == active_adapter_hash()) || !(ps.decensor == active_decensor_hash_)) {
        return false;
    }
    if (tokens && n_tokens < size_t(ps.cur_pos)) {
        // Prompt is shorter than the full parked session -> fall back to normal prefix restore.
        return false;
    }
    if (tokens && std::memcmp(ps.history.data(), tokens, size_t(ps.cur_pos) * sizeof(int64_t)) != 0) {
        return false;
    }

    const int n_full = static_cast<int>(ps.chain.size());
    std::vector<std::shared_ptr<std::vector<uint8_t>>> restore_bufs(static_cast<size_t>(n_full));
    std::vector<int> copy_blocks;
    std::vector<int> need_disk;
    int first_bad = 0x7fffffff;
    {
        std::lock_guard<std::mutex> lk(prefix_mtx_);
        for (int b = 0; b < n_full; ++b) {
            if (resident_.matches(b, ps.chain[size_t(b)])) continue;
            copy_blocks.push_back(b);
            auto kit = prefix_kv_ring_.find(ps.chain[size_t(b)]);
            if (kit != prefix_kv_ring_.end() && kit->second.data &&
                kit->second.data->size() == kv_block_payload_bytes_) {
                restore_bufs[size_t(b)] = kit->second.data;
            } else if (disk_spill_.enabled()) {
                need_disk.push_back(b);
            } else {
                first_bad = std::min(first_bad, b);
            }
        }
    }
    if (first_bad != 0x7fffffff) {
        // A clobbered block is unavailable in RAM and spill is off; invalidate parked FP32 slot and let caller restore COLD.
        ps.valid = false;
        return false;
    }
    if (!need_disk.empty()) {
        std::atomic<size_t> next{0};
        std::vector<uint8_t> ok_flags(need_disk.size(), 0);
        auto worker = [&]() {
            for (size_t i; (i = next.fetch_add(1)) < need_disk.size();) {
                try {
                    const int b = need_disk[i];
                    auto buf = std::make_shared<std::vector<uint8_t>>(kv_block_payload_bytes_);
                    PrefixDiskSpill::KvDiskMeta km{};
                    if (disk_spill_.read_kv(ps.chain[size_t(b)], buf->data(), kv_block_payload_bytes_, &km)) {
                        restore_bufs[size_t(b)] = std::move(buf);
                        ok_flags[i] = 1;
                    }
                } catch (const std::exception&) {
                    // Allocation or IO exception: leave ok_flags[i] = 0 so fallback handles it cleanly.
                }
            }
        };
        const size_t n_thr = std::min<size_t>(8, need_disk.size());
        std::vector<std::thread> pool;
        try {
            for (size_t t = 1; t < n_thr; ++t) pool.emplace_back(worker);
        } catch (const std::system_error&) {}
        worker();
        for (auto& th : pool) th.join();
        for (size_t i = 0; i < need_disk.size(); ++i) {
            if (!ok_flags[i]) {
                ps.valid = false;
                return false;
            }
        }
    }

    if (dsa_kv_is_host_ && cudaStreamQuery(stream_) != cudaSuccess) {
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    const size_t mtp_idx_rb = has_mtp() ? mtp_idx_k_row_bytes_ : 0ULL;
    const size_t idx_base_off = size_t(cfg_.num_dsa_layers) * size_t(PREFIX_BLOCK_TOKENS) * dsa_kv_row_bytes_;
    const size_t mtp_base_off = idx_base_off + size_t(num_indexer_layers_) * size_t(PREFIX_BLOCK_TOKENS) * dsa_idx_k_row_bytes_;

    for (int b : copy_blocks) {
        resident_.dirty(b * PREFIX_BLOCK_TOKENS, PREFIX_BLOCK_TOKENS);
    }
    for (int b : copy_blocks) {
        const uint8_t* kv_ptr = restore_bufs[size_t(b)]->data();
        const int tok_start = b * PREFIX_BLOCK_TOKENS;
        size_t off = 0;
        for (int qo = 0; qo < cfg_.num_dsa_layers; ++qo) {
            const size_t sz = size_t(PREFIX_BLOCK_TOKENS) * dsa_kv_row_bytes_;
            const size_t byte_off = size_t(qo) * dsa_kv_layer_bytes_ + size_t(tok_start) * dsa_kv_row_bytes_;
            if (dsa_kv_is_host_) {
                uint8_t* h_kv_base = h_dsa_kv_pageable_ ? h_dsa_kv_pageable_ : h_dsa_kv_cache_;
                std::memcpy(h_kv_base + byte_off, kv_ptr + off, sz);
            } else {
                HF_CUDA_CHECK(cudaMemcpyAsync(d_dsa_kv_cache_ + byte_off, kv_ptr + off, sz,
                                              cudaMemcpyHostToDevice, stream_));
            }
            off += sz;
        }
        if (has_mtp() && d_mtp_kv_cache_ && !mtp_kv_is_ring()) {
            const int mtp_start = (b == 0) ? 0 : (tok_start - 1);
            const int mtp_rows  = (b == 0) ? (PREFIX_BLOCK_TOKENS - 1) : PREFIX_BLOCK_TOKENS;
            const size_t kv_copy_sz = size_t(mtp_rows) * dsa_kv_row_bytes_;
            const size_t mtp_kv_off = size_t(mtp_start) * dsa_kv_row_bytes_;
            if (dsa_kv_is_host_) {
                std::memcpy(h_mtp_kv_cache_ + mtp_kv_off, kv_ptr + mtp_base_off, kv_copy_sz);
            } else {
                HF_CUDA_CHECK(cudaMemcpyAsync(d_mtp_kv_cache_ + mtp_kv_off, kv_ptr + mtp_base_off,
                                              kv_copy_sz, cudaMemcpyHostToDevice, stream_));
            }
        }
    }
    if (!copy_blocks.empty()) {
        scatter_indexer_blocks_from_restore(
            copy_blocks, restore_bufs, idx_base_off,
            mtp_base_off + size_t(PREFIX_BLOCK_TOKENS) * dsa_kv_row_bytes_, mtp_idx_rb);
    }

    // Restore partial tail block (<= 702 KiB)
    if (ps.tail_tokens > 0 && !ps.tail_rows.empty()) {
        const size_t kv_sz = size_t(ps.tail_tokens) * dsa_kv_row_bytes_;
        const size_t idx_sz = size_t(ps.tail_tokens) * dsa_idx_k_row_bytes_;
        const int tail_start = n_full * PREFIX_BLOCK_TOKENS;
        const int mtp_start = (n_full == 0) ? 0 : (tail_start - 1);
        const int mtp_rows = (n_full == 0) ? std::max(0, ps.tail_tokens - 1) : ps.tail_tokens;
        const size_t mtp_kv_sz = has_mtp() ? size_t(mtp_rows) * dsa_kv_row_bytes_ : 0ULL;
        const size_t mtp_idx_sz = has_mtp() ? size_t(mtp_rows) * mtp_idx_rb : 0ULL;
        size_t off = 0;
        for (int qo = 0; qo < cfg_.num_dsa_layers; ++qo) {
            const size_t byte_off = size_t(qo) * dsa_kv_layer_bytes_ + size_t(tail_start) * dsa_kv_row_bytes_;
            if (dsa_kv_is_host_) {
                uint8_t* h_kv_base = h_dsa_kv_pageable_ ? h_dsa_kv_pageable_ : h_dsa_kv_cache_;
                std::memcpy(h_kv_base + byte_off, ps.tail_rows.data() + off, kv_sz);
            } else {
                HF_CUDA_CHECK(cudaMemcpyAsync(d_dsa_kv_cache_ + byte_off, ps.tail_rows.data() + off,
                                              kv_sz, cudaMemcpyHostToDevice, stream_));
            }
            off += kv_sz;
        }
        for (int io = 0; io < num_indexer_layers_; ++io) {
            if (h_dsa_idx_k_pageable_ != nullptr) {
                if (cpu_mqa_state_) cpu_mqa_state_->reset_idx_bounce_valid();
                uint8_t* dst = h_dsa_idx_k_pageable_ + size_t(io) * dsa_idx_k_layer_bytes_ +
                               size_t(tail_start) * dsa_idx_k_row_bytes_;
                std::memcpy(dst, ps.tail_rows.data() + off, idx_sz);
            } else {
                uint8_t* dst = d_dsa_idx_k_cache_ + size_t(io) * dsa_idx_k_layer_bytes_ +
                               size_t(tail_start) * dsa_idx_k_row_bytes_;
                HF_CUDA_CHECK(cudaMemcpyAsync(dst, ps.tail_rows.data() + off, idx_sz,
                                              cudaMemcpyHostToDevice, stream_));
            }
            off += idx_sz;
        }
        if (has_mtp() && mtp_rows > 0) {
            if (!mtp_kv_is_ring()) {
                if (dsa_kv_is_host_) {
                    std::memcpy(h_mtp_kv_cache_ + size_t(mtp_start) * dsa_kv_row_bytes_,
                                ps.tail_rows.data() + off, mtp_kv_sz);
                } else {
                    HF_CUDA_CHECK(cudaMemcpyAsync(d_mtp_kv_cache_ + size_t(mtp_start) * dsa_kv_row_bytes_,
                                                  ps.tail_rows.data() + off, mtp_kv_sz,
                                                  cudaMemcpyHostToDevice, stream_));
                }
            }
            off += mtp_kv_sz;
            if (!dig_mtp_active()) {
                HF_CUDA_CHECK(cudaMemcpyAsync(d_mtp_idx_k_cache_ + size_t(mtp_start) * mtp_idx_rb,
                                              ps.tail_rows.data() + off, mtp_idx_sz,
                                              cudaMemcpyHostToDevice, stream_));
            }
        }
        if (mtp_kv_is_ring() && d_mtp_kv_cache_) {
            HF_CUDA_CHECK(cudaMemsetAsync(d_mtp_kv_cache_, 0, size_t(mtp_kv_cap_) * dsa_kv_row_bytes_, stream_));
        }
        resident_.dirty(tail_start, ps.tail_tokens);
    }

    // Restore exact FP32 GDP + conv state (zero INT8 round-trip!).
    gdp_ring_slot_ = 0;
    sync_gdp_ring_slot_to_device();
    const size_t g_bytes = gdp_state_elems_ * sizeof(float);
    const size_t c_bytes = gdp_conv_elems_ * sizeof(float);
    if (g_bytes > 0) {
        HF_CUDA_CHECK(cudaMemcpyAsync(d_gdp_state_, ps.h_state_fp32, g_bytes,
                                      cudaMemcpyHostToDevice, stream_));
    }
    if (c_bytes > 0) {
        HF_CUDA_CHECK(cudaMemcpyAsync(d_gdp_conv_state_, ps.h_state_fp32 + g_bytes, c_bytes,
                                      cudaMemcpyHostToDevice, stream_));
    }
    if (has_mtp() && d_last_trunk_hidden_ && ps.trunk_hidden.size() == size_t(cfg_.dim)) {
        HF_CUDA_CHECK(cudaMemcpyAsync(d_last_trunk_hidden_, ps.trunk_hidden.data(),
                                      size_t(cfg_.dim) * sizeof(float),
                                      cudaMemcpyHostToDevice, stream_));
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));

    history_ids_ = ps.history;
    set_cur_pos(ps.cur_pos);
    if (page_balsa64_active_ && ps.cur_pos > 0) {
        refresh_page_balsa64_tail_pages(0, ps.cur_pos);
    }
    mtp_kv_pos_ = ps.mtp_kv_pos;
    mtp_row0_valid_pos_ = -1;
    mtp_row0_valid_tok_ = -1;
    last_verify_valid_ = false;
    prefix_hashed_blocks_ = n_full;
    prefix_rolling_hash_ = ps.rolling;
    active_prefix_adapter_hash_ = active_adapter_state_hash();
    lora_phase_state_ = static_cast<uint8_t>(ps.lora_phase);
    decensor_in_think_ = ps.decensor_think;
    if (has_decensor_loaded()) {
        decensor_gpu_.set_think_mode(decensor_in_think_, decensor_cfg_, stream_);
    }
    ps.last_use = ++parked_clock_;
    ps.valid = false; // Session is now live; free the parked slot so no stale duplicate remains.
    if (pending_hot_resume_slot_ == slot) pending_hot_resume_slot_ = -1;
    {
        std::lock_guard<std::mutex> lk(prefix_mtx_);
        for (int b = 0; b < n_full; ++b) {
            resident_.mark_block(b, ps.chain[size_t(b)]);
        }
        touch_chain_root_last_locked(ps.chain, n_full);
        if (!ps.chain.empty()) set_current_leaf(ps.chain.back());
    }
    if (disk_spill_.enabled() && !ps.chain.empty()) {
        (void)disk_spill_.touch_session(ps.chain.back());
    }
    return true;
}

bool NemoChonkEngine::begin_guest() {
    if (!initialized_ || !session_parking_enabled_ || in_guest_mode_) return false;
    if (cur_pos_ > 0) {
        const int slot = park_current_session();
        if (slot < 0) return false;
        guest_parked_slot_ = slot;
        pending_hot_resume_slot_ = slot;
    } else {
        guest_parked_slot_ = pending_hot_resume_slot_;
    }
    in_guest_mode_ = true;
    guest_max_extent_ = 0;
    reset_sequence(); // leaves resident_ intact!
    return true;
}

void NemoChonkEngine::end_guest() {
    if (!in_guest_mode_) return;
    // MTP rows are stored 1 position early -> round clobber range up with (extent + 1 + 255) / 256.
    resident_.dirty_mtp_extent(guest_max_extent_);
    in_guest_mode_ = false;
    guest_max_extent_ = 0;
    guest_parked_slot_ = -1;
    reset_sequence(); // leaves resident_ intact and parked HOT session ready for immediate resume!
}

size_t NemoChonkEngine::pin_prefix_boundaries(
    const int64_t* tokens,
    size_t n_tokens,
    const std::vector<int>& offsets)
{
    if (!initialized_ || in_guest_mode_ || !tokens || n_tokens < size_t(PREFIX_BLOCK_TOKENS) || offsets.empty()) {
        return 0;
    }
    int max_blk = 0;
    std::vector<int> target_blks;
    target_blks.reserve(offsets.size());
    for (int off : offsets) {
        if (off <= 0) continue;
        const size_t clamped = std::min(static_cast<size_t>(off), n_tokens);
        const int blk = static_cast<int>(clamped / size_t(PREFIX_BLOCK_TOKENS));
        if (blk > 0) {
            target_blks.push_back(blk);
            if (blk > max_blk) max_blk = blk;
        }
    }
    if (target_blks.empty()) return 0;
    std::sort(target_blks.begin(), target_blks.end());
    target_blks.erase(std::unique(target_blks.begin(), target_blks.end()), target_blks.end());

    std::lock_guard<std::mutex> lk(prefix_mtx_);
    std::vector<Hash128> hashes(static_cast<size_t>(max_blk));
    Hash128 h = active_prefix_seed_hash();
    for (int b = 0; b < max_blk; ++b) {
        h = hf::blake3_128_chain(h, tokens + size_t(b) * size_t(PREFIX_BLOCK_TOKENS), PREFIX_BLOCK_TOKENS);
        hashes[size_t(b)] = h;
    }
    size_t pinned_count = 0;
    // Stamp in reverse order so block 0 (the root) is ALWAYS the newest!
    stamp_chain_root_last(max_blk, [&](int b) {
        auto kit = prefix_kv_ring_.find(hashes[size_t(b)]);
        if (kit != prefix_kv_ring_.end()) {
            kit->second.pinned = true;
            kit->second.last_use = ++prefix_clock_;
            ++pinned_count;
        }
    });
    for (int blk : target_blks) {
        if (blk >= 1 && blk <= max_blk) {
            auto sit = prefix_state_ring_.find(hashes[size_t(blk - 1)]);
            if (sit != prefix_state_ring_.end()) {
                sit->second.pinned = true;
                sit->second.last_use = ++prefix_clock_;
                ++pinned_count;
            }
        }
    }
    return pinned_count;
}

void NemoChonkEngine::resolve_prefix_hashes_locked(
    const int64_t* tokens, int max_blocks, std::vector<Hash128>& out_hashes) const
{
    out_hashes.resize(static_cast<size_t>(max_blocks));
    Hash128 h = active_prefix_seed_hash();
    bool fast_match = prefix_fast_lookup_ && !last_prefix_hashes_.empty() &&
                      (last_prefix_adapter_hash_ == active_adapter_state_hash());
    const size_t blk_bytes = size_t(PREFIX_BLOCK_TOKENS) * sizeof(int64_t);
    for (int b = 0; b < max_blocks; ++b) {
        const size_t tok_off = size_t(b) * size_t(PREFIX_BLOCK_TOKENS);
        if (fast_match &&
            size_t(b) < last_prefix_hashes_.size() &&
            last_prefix_tokens_.size() >= tok_off + size_t(PREFIX_BLOCK_TOKENS) &&
            std::memcmp(tokens + tok_off, last_prefix_tokens_.data() + tok_off, blk_bytes) == 0) {
            h = last_prefix_hashes_[size_t(b)];
        } else {
            fast_match = false;
            h = hf::blake3_128_chain(h, tokens + tok_off, PREFIX_BLOCK_TOKENS);
        }
        out_hashes[size_t(b)] = h;
    }
}

size_t NemoChonkEngine::prefix_match_len(const int64_t* tokens, size_t n_tokens) const {
    if (!initialized_ || !tokens || n_tokens < size_t(PREFIX_BLOCK_TOKENS)) return 0;

    std::lock_guard<std::mutex> lk(prefix_mtx_);
    const int n_blocks = int(n_tokens / size_t(PREFIX_BLOCK_TOKENS));
    std::vector<Hash128> hashes;
    resolve_prefix_hashes_locked(tokens, n_blocks, hashes);
    int matched_blocks = 0;
    std::vector<Hash128> scout_hashes;

    for (int b = 0; b < n_blocks; ++b) {
        const Hash128 h = hashes[size_t(b)];
        const bool in_ram = (prefix_kv_ring_.find(h) != prefix_kv_ring_.end());
        const bool on_disk = !in_ram && disk_spill_.enabled() && disk_spill_.has_kv(h);
        if (!in_ram && !on_disk) break;
        if (on_disk && cache_scout_) scout_hashes.push_back(h);
        if (prefix_state_ring_.find(h) != prefix_state_ring_.end() ||
            (disk_spill_.enabled() && disk_spill_.has_state(h))) {
            matched_blocks = b + 1;
        }
    }
    if (cache_scout_ && !scout_hashes.empty()) {
        cache_scout_->enqueue_blocks(scout_hashes);
    }
    return size_t(matched_blocks) * size_t(PREFIX_BLOCK_TOKENS);
}

void NemoChonkEngine::save_prefix_state_at_slot(
    const Hash128& h, int prefix_len, int ring_slot, CkptKind kind)
{
    if (in_guest_mode_ || state_payload_bytes_ == 0 || prefix_state_bytes_budget_ < state_payload_bytes_) return;
    {
        std::lock_guard<std::mutex> lk(prefix_mtx_);
        auto it = prefix_state_ring_.find(h);
        if (it != prefix_state_ring_.end()) {
            it->second.last_use = ++prefix_clock_;
            if (kind == CkptKind::Prompt && it->second.kind == CkptKind::Decode) {
                it->second.kind = CkptKind::Prompt;
            }
            return;
        }
    }

    const int slot = (ring_slot >= 0 && ring_slot < gdp_ring_slots_) ? ring_slot : gdp_ring_slot_;
    const float* d_gdp_src  = d_gdp_state_ ? (d_gdp_state_ + size_t(slot) * gdp_state_elems_) : nullptr;
    const float* d_conv_src = d_gdp_conv_state_ ? (d_gdp_conv_state_ + size_t(slot) * gdp_conv_elems_) : nullptr;

    auto st_shared = std::make_shared<std::vector<uint8_t>>(state_payload_bytes_);
    const bool use_pinned = (h_prefix_stage_ != nullptr && h_prefix_stage_bytes_ >= state_payload_bytes_);
    uint8_t* dst_raw = use_pinned ? h_prefix_stage_ : st_shared->data();
    const size_t c_bytes = gdp_conv_elems_ * sizeof(float);
    size_t st_off = 0;
    if (statetier_int8_ && gdp_state_elems_ > 0 && d_gdp_state_q_ && d_gdp_state_s_ && d_gdp_src) {
        launch_gdp_state_quant_vaxis_i8(
            d_gdp_src, d_gdp_state_q_, d_gdp_state_s_,
            gdp_heads_total_, cfg_.gdp_qk_head_dim, cfg_.gdp_v_head_dim, stream_);
        HF_CUDA_CHECK(cudaMemcpyAsync(dst_raw + st_off, d_gdp_state_q_, gdp_state_q_bytes_,
                                      cudaMemcpyDeviceToHost, stream_));
        st_off += gdp_state_q_bytes_;
        HF_CUDA_CHECK(cudaMemcpyAsync(dst_raw + st_off, d_gdp_state_s_, gdp_state_s_bytes_,
                                      cudaMemcpyDeviceToHost, stream_));
        st_off += gdp_state_s_bytes_;
    } else {
        const size_t g_bytes = gdp_state_elems_ * sizeof(float);
        if (g_bytes > 0 && d_gdp_src) {
            HF_CUDA_CHECK(cudaMemcpyAsync(dst_raw + st_off, d_gdp_src, g_bytes,
                                          cudaMemcpyDeviceToHost, stream_));
        }
        st_off += g_bytes;
    }
    if (c_bytes > 0 && d_conv_src) {
        HF_CUDA_CHECK(cudaMemcpyAsync(dst_raw + st_off, d_conv_src, c_bytes,
                                      cudaMemcpyDeviceToHost, stream_));
    }
    st_off += c_bytes;
    if (has_mtp() && d_last_trunk_hidden_) {
        const size_t h_bytes = size_t(cfg_.dim) * sizeof(float);
        HF_CUDA_CHECK(cudaMemcpyAsync(dst_raw + st_off, d_last_trunk_hidden_, h_bytes,
                                      cudaMemcpyDeviceToHost, stream_));
        st_off += h_bytes;
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
    if (use_pinned) {
        std::memcpy(st_shared->data(), h_prefix_stage_, state_payload_bytes_);
    }

    // Design B: Decode checkpoints stay in RAM only (one rolling entry) and flush ONCE at turn end.
    bool st_spilled = false;
    if (kind != CkptKind::Decode && disk_spill_.enabled() && prefix_disk_writethrough_ &&
        st_shared->size() == state_payload_bytes_) {
        PrefixDiskSpill::StateDiskMeta meta{};
        meta.prefix_tokens = prefix_len;
        st_spilled = disk_spill_.enqueue_state_shared(h, meta, st_shared);
    }
    const bool st_spill_ok = st_spilled && disk_spill_.last_write_ok();

    std::vector<EvictedStateVictim> st_victims;
    {
        std::lock_guard<std::mutex> lk(prefix_mtx_);
        // Replace previous rolling Decode checkpoint so at most ONE exists in RAM per generation.
        if (kind == CkptKind::Decode && has_rolling_decode_ckpt_ && rolling_decode_hash_ != h) {
            auto old_it = prefix_state_ring_.find(rolling_decode_hash_);
            if (old_it != prefix_state_ring_.end() && old_it->second.kind == CkptKind::Decode) {
                prefix_state_bytes_used_ -= old_it->second.state_bytes ? old_it->second.state_bytes->size() : 0;
                prefix_state_ring_.erase(old_it);
            }
            has_rolling_decode_ckpt_ = false;
        }
        auto it = prefix_state_ring_.find(h);
        if (it != prefix_state_ring_.end()) {
            it->second.last_use = ++prefix_clock_;
        } else {
            evict_prefix_state_if_needed(st_shared->size(), &st_victims);
            if (prefix_state_bytes_used_ + st_shared->size() <= prefix_state_bytes_budget_) {
                PrefixStateEntry entry;
                entry.state_bytes = std::move(st_shared);
                entry.prefix_len = prefix_len;
                entry.kind = kind;
                entry.last_use = ++prefix_clock_;
                entry.dirty_spill = !st_spill_ok;
                prefix_state_bytes_used_ += entry.state_bytes->size();
                prefix_state_ring_.emplace(h, std::move(entry));
                if (kind == CkptKind::Decode) {
                    has_rolling_decode_ckpt_ = true;
                    rolling_decode_hash_ = h;
                    rolling_decode_pos_ = prefix_len;
                }
            }
        }
    }
    flush_evicted_state_victims(st_victims);
}

void NemoChonkEngine::commit_decode_checkpoint() {
    if (!initialized_ || in_guest_mode_) return;
    Hash128 flush_h{};
    int flush_pos = 0;
    std::shared_ptr<std::vector<uint8_t>> flush_buf;
    Hash128 leaf{};
    std::vector<Hash128> sess_blocks;
    std::vector<Hash128> sess_states;
    {
        std::lock_guard<std::mutex> lk(prefix_mtx_);
        if (has_rolling_decode_ckpt_) {
            auto it = prefix_state_ring_.find(rolling_decode_hash_);
            if (it != prefix_state_ring_.end() && it->second.state_bytes &&
                it->second.state_bytes->size() == state_payload_bytes_) {
                if (it->second.dirty_spill) {
                    flush_h = rolling_decode_hash_;
                    flush_pos = it->second.prefix_len;
                    flush_buf = it->second.state_bytes;
                }
                it->second.kind = CkptKind::Prompt;
            }
            has_rolling_decode_ckpt_ = false;
            rolling_decode_hash_ = {};
            rolling_decode_pos_ = 0;
        }
        if (cur_pos_ >= PREFIX_BLOCK_TOKENS && int(history_ids_.size()) >= cur_pos_) {
            const int n_blks = cur_pos_ / PREFIX_BLOCK_TOKENS;
            resolve_prefix_hashes_locked(history_ids_.data(), n_blks, sess_blocks);
            if (!sess_blocks.empty()) {
                leaf = sess_blocks.back();
                for (const Hash128& bh : sess_blocks) {
                    if (prefix_state_ring_.find(bh) != prefix_state_ring_.end() ||
                        (disk_spill_.enabled() && disk_spill_.has_state(bh))) {
                        sess_states.push_back(bh);
                    }
                }
            }
        }
    }
    if (flush_buf && disk_spill_.enabled() && prefix_disk_writethrough_) {
        PrefixDiskSpill::StateDiskMeta meta{};
        meta.prefix_tokens = flush_pos;
        if (disk_spill_.enqueue_state_shared(flush_h, meta, flush_buf)) {
            std::lock_guard<std::mutex> lk(prefix_mtx_);
            if (auto it = prefix_state_ring_.find(flush_h); it != prefix_state_ring_.end()) {
                it->second.dirty_spill = !disk_spill_.last_write_ok();
            }
        }
    }
    if (!leaf.is_zero() && !sess_blocks.empty()) {
        record_session_manifest(leaf, sess_blocks, sess_states);
    }
}

void NemoChonkEngine::save_prefix_boundaries(int old_pos, int new_pos, int ring_base_slot, CkptKind kind) {
    if (in_guest_mode_) return;
    if (prefix_kv_bytes_budget_ == 0 && prefix_state_bytes_budget_ == 0) return;
    if (new_pos < PREFIX_BLOCK_TOKENS || int(history_ids_.size()) < new_pos) return;

    int first_blk = std::max(0, (old_pos / PREFIX_BLOCK_TOKENS));
    if (first_blk < prefix_hashed_blocks_) {
        first_blk = prefix_hashed_blocks_;
    }
    const int last_blk  = (new_pos / PREFIX_BLOCK_TOKENS);
    if (last_blk <= first_blk) return;

    Hash128 h = active_prefix_seed_hash();
    if (first_blk == prefix_hashed_blocks_) {
        h = prefix_rolling_hash_;
    } else if (first_blk > prefix_hashed_blocks_) {
        h = prefix_rolling_hash_;
        for (int b = prefix_hashed_blocks_; b < first_blk; ++b) {
            h = hf::blake3_128_chain(h, history_ids_.data() + size_t(b) * size_t(PREFIX_BLOCK_TOKENS), PREFIX_BLOCK_TOKENS);
        }
        prefix_hashed_blocks_ = first_blk;
        prefix_rolling_hash_ = h;
    } else {
        for (int b = 0; b < first_blk; ++b) {
            h = hf::blake3_128_chain(h, history_ids_.data() + size_t(b) * size_t(PREFIX_BLOCK_TOKENS), PREFIX_BLOCK_TOKENS);
        }
    }

    struct BlockHashEntry {
        int b = 0;
        Hash128 parent_h{};
        Hash128 h{};
    };
    std::vector<BlockHashEntry> blk_entries;
    blk_entries.reserve(size_t(last_blk - first_blk));
    for (int b = first_blk; b < last_blk; ++b) {
        const Hash128 parent_h = h;
        h = hf::blake3_128_chain(h, history_ids_.data() + size_t(b) * size_t(PREFIX_BLOCK_TOKENS), PREFIX_BLOCK_TOKENS);
        blk_entries.push_back({b, parent_h, h});
        resident_.mark_block(b, h);
    }
    if (last_blk >= prefix_hashed_blocks_) {
        prefix_hashed_blocks_ = last_blk;
        prefix_rolling_hash_ = h;
    }

    if (prefix_fast_lookup_) {
        std::lock_guard<std::mutex> lk(prefix_mtx_);
        const bool chain_ok =
            (first_blk == 0) ||
            (last_prefix_adapter_hash_ == active_adapter_state_hash() &&
             size_t(first_blk) <= last_prefix_hashes_.size() &&
             last_prefix_hashes_[size_t(first_blk - 1)] == blk_entries.front().parent_h);
        if (chain_ok) {
            last_prefix_adapter_hash_ = active_adapter_state_hash();
            last_prefix_hashes_.resize(size_t(last_blk));
            last_prefix_tokens_.resize(size_t(last_blk) * size_t(PREFIX_BLOCK_TOKENS));
            for (const auto& be : blk_entries) {
                last_prefix_hashes_[size_t(be.b)] = be.h;
                const size_t tok_off = size_t(be.b) * size_t(PREFIX_BLOCK_TOKENS);
                std::memcpy(
                    last_prefix_tokens_.data() + tok_off,
                    history_ids_.data() + tok_off,
                    size_t(PREFIX_BLOCK_TOKENS) * sizeof(int64_t));
            }
        } else {
            last_prefix_hashes_.clear();
            last_prefix_tokens_.clear();
            last_prefix_adapter_hash_ = {};
        }
    }

    const size_t mtp_idx_rb = has_mtp() ? mtp_idx_k_row_bytes_ : 0ULL;
    const size_t idx_base_off = size_t(cfg_.num_dsa_layers) * size_t(PREFIX_BLOCK_TOKENS) * dsa_kv_row_bytes_;
    const size_t mtp_kv_base_off = idx_base_off + size_t(num_indexer_layers_) * size_t(PREFIX_BLOCK_TOKENS) * dsa_idx_k_row_bytes_;
    const size_t mtp_idx_base_off = mtp_kv_base_off + size_t(PREFIX_BLOCK_TOKENS) * dsa_kv_row_bytes_;

    const PrefixCaptureGuardPlan capture_guard =
        plan_prefix_capture_guard(prefix_kv_bytes_budget_, kv_block_payload_bytes_, disk_spill_.enabled());
    if (kv_block_payload_bytes_ > 0 && capture_guard.max_ram_blocks > 0) {
        std::vector<BlockHashEntry> need_save;
        std::vector<int> need_save_ids;
        {
            std::lock_guard<std::mutex> lk(prefix_mtx_);
            // Touch existing blocks in reverse order so block 0 stays newest!
            for (int idx = static_cast<int>(blk_entries.size()) - 1; idx >= 0; --idx) {
                const auto& be = blk_entries[size_t(idx)];
                auto it = prefix_kv_ring_.find(be.h);
                if (it != prefix_kv_ring_.end()) {
                    it->second.last_use = ++prefix_clock_;
                    it->second.parent_hash = be.parent_h;
                    it->second.block_idx = be.b;
                }
            }
            for (const auto& be : blk_entries) {
                if (prefix_kv_ring_.find(be.h) == prefix_kv_ring_.end()) {
                    need_save.push_back(be);
                    need_save_ids.push_back(be.b);
                }
            }
            if (capture_guard.truncate_to_ram_cap) {
                // Audit A-2.1a + B2 (Opus Window #2 P2): pinned (non-evictable) foreign
                // blocks occupy ring slots the position-based cap cannot see. Subtract
                // them from the cap so a new chain never selects more blocks than fit
                // besides pinned foreign blocks (otherwise inserting the chain
                // LRU-evicts its own block 0 and strands the rest). Own-chain pinned
                // blocks are excluded via resident_ (their chain positions already
                // count against the cap). Identity when nothing is pinned. B2: this
                // whole-ring pinned scan runs ONLY on the truncate path — with disk
                // spill enabled truncate_to_ram_cap is false, the effective cap is
                // never used, and scanning the ring under prefix_mtx_ was pure waste.
                const size_t pinned_foreign = count_pinned_foreign_prefix_blocks(
                    prefix_kv_ring_,
                    [&](const Hash128& h, int block_idx) {
                        return block_idx >= 0 && resident_.matches(block_idx, h);
                    });
                const PrefixCaptureGuardPlan effective_guard =
                    prefix_capture_guard_with_pinned_foreign(capture_guard, pinned_foreign);
                // Audit A1: cut candidates by CHAIN POSITION (0 <= b < max_ram_blocks),
                // not by remaining ring room. The old room-based cut emptied need_save
                // whenever the ring was full (room==0), so the LRU eviction path was
                // never reached and new chats could not capture prefix blocks once the
                // budget filled with foreign sessions. Position-based selection keeps
                // the new chain's leading blocks; evict_prefix_kv_if_needed then
                // LRU-evicts foreign blocks at insert time so they get saved.
                size_t wr = 0;
                for (size_t rd = 0; rd < need_save.size(); ++rd) {
                    if (prefix_capture_block_within_cap(need_save[rd].b, effective_guard)) {
                        if (wr != rd) {
                            need_save[wr] = std::move(need_save[rd]);
                            need_save_ids[wr] = need_save_ids[rd];
                        }
                        ++wr;
                    }
                }
                need_save.resize(wr);
                need_save_ids.resize(wr);
            }
        }

        if (!need_save.empty()) {
            const size_t batch_blocks = std::max<size_t>(1, capture_guard.capture_batch_blocks);
            for (size_t batch_start = 0; batch_start < need_save.size(); batch_start += batch_blocks) {
                const size_t batch_len = std::min<size_t>(batch_blocks, need_save.size() - batch_start);
                std::vector<std::vector<uint8_t>> raw_bufs;
                raw_bufs.reserve(batch_len);
                for (size_t i = 0; i < batch_len; ++i) raw_bufs.emplace_back(kv_block_payload_bytes_);
                if (dsa_kv_is_host_) {
                    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
                }
                bool queued_kv_d2h = false;
                for (size_t i = 0; i < batch_len; ++i) {
                    const int b = need_save[batch_start + i].b;
                    const int tok_start = b * PREFIX_BLOCK_TOKENS;
                    uint8_t* dst_buf = raw_bufs[i].data();
                    size_t off = 0;
                    for (int qo = 0; qo < cfg_.num_dsa_layers; ++qo) {
                        const size_t sz = size_t(PREFIX_BLOCK_TOKENS) * dsa_kv_row_bytes_;
                        const size_t byte_off = size_t(qo) * dsa_kv_layer_bytes_ + size_t(tok_start) * dsa_kv_row_bytes_;
                        if (dsa_kv_is_host_) {
                            uint8_t* h_kv_base = h_dsa_kv_pageable_ ? h_dsa_kv_pageable_ : h_dsa_kv_cache_;
                            std::memcpy(dst_buf + off, h_kv_base + byte_off, sz);
                        } else {
                            HF_CUDA_CHECK(cudaMemcpyAsync(dst_buf + off, d_dsa_kv_cache_ + byte_off, sz,
                                                          cudaMemcpyDeviceToHost, stream_));
                            queued_kv_d2h = true;
                        }
                        off += sz;
                    }
                    if (has_mtp() && d_mtp_kv_cache_) {
                        const int mtp_start = (b == 0) ? 0 : (tok_start - 1);
                        const int mtp_rows  = (b == 0) ? (PREFIX_BLOCK_TOKENS - 1) : PREFIX_BLOCK_TOKENS;
                        const size_t kv_full_sz = size_t(PREFIX_BLOCK_TOKENS) * dsa_kv_row_bytes_;
                        const size_t kv_copy_sz = size_t(mtp_rows) * dsa_kv_row_bytes_;
                        if (!mtp_kv_is_ring() && mtp_start + mtp_rows <= mtp_kv_pos_) {
                            const size_t mtp_kv_off = size_t(mtp_start) * dsa_kv_row_bytes_;
                            if (dsa_kv_is_host_) {
                                std::memcpy(dst_buf + mtp_kv_base_off, h_mtp_kv_cache_ + mtp_kv_off, kv_copy_sz);
                            } else {
                                HF_CUDA_CHECK(cudaMemcpyAsync(
                                    dst_buf + mtp_kv_base_off, d_mtp_kv_cache_ + mtp_kv_off,
                                    kv_copy_sz, cudaMemcpyDeviceToHost, stream_));
                                queued_kv_d2h = true;
                            }
                            if (kv_copy_sz < kv_full_sz) {
                                std::memset(dst_buf + mtp_kv_base_off + kv_copy_sz, 0, kv_full_sz - kv_copy_sz);
                            }
                        } else {
                            std::memset(dst_buf + mtp_kv_base_off, 0, kv_full_sz);
                        }
                    }
                }
                if (queued_kv_d2h) {
                    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
                }
                // Pinned gather: 1 D2H copy per indexer layer (+ 1 MTP idx copy) per contiguous span!
                std::vector<int> batch_ids(need_save_ids.begin() + static_cast<std::ptrdiff_t>(batch_start),
                                           need_save_ids.begin() + static_cast<std::ptrdiff_t>(batch_start + batch_len));
                gather_indexer_blocks_to_pending(batch_ids, raw_bufs, idx_base_off, mtp_idx_base_off, mtp_idx_rb);

                std::vector<std::shared_ptr<std::vector<uint8_t>>> shared_bufs(batch_len);
                std::vector<uint8_t> spilled_flags(batch_len, 0);
                for (size_t i = 0; i < batch_len; ++i) {
                    shared_bufs[i] = std::make_shared<std::vector<uint8_t>>(std::move(raw_bufs[i]));
                }
                if (disk_spill_.enabled() && prefix_disk_writethrough_) {
                    for (size_t i = 0; i < batch_len; ++i) {
                        const auto& be = need_save[batch_start + i];
                        if (shared_bufs[i]->size() == kv_block_payload_bytes_) {
                            PrefixDiskSpill::KvDiskMeta meta{};
                            meta.parent_hash = be.parent_h;
                            meta.prefix_tokens = (be.b + 1) * PREFIX_BLOCK_TOKENS;
                            spilled_flags[i] = disk_spill_.enqueue_kv_shared(
                                be.h, meta, shared_bufs[i]) ? 1u : 0u;
                        }
                    }
                }
                const bool disk_clean = disk_spill_.last_write_ok();
                std::vector<EvictedKvVictim> kv_victims;
                {
                    std::lock_guard<std::mutex> lk(prefix_mtx_);
                    for (size_t i = 0; i < batch_len; ++i) {
                        const auto& be = need_save[batch_start + i];
                        if (prefix_kv_ring_.find(be.h) == prefix_kv_ring_.end()) {
                            evict_prefix_kv_if_needed(kv_block_payload_bytes_, &kv_victims);
                            if (prefix_kv_bytes_used_ + kv_block_payload_bytes_ <= prefix_kv_bytes_budget_) {
                                PrefixKvChunk chunk;
                                chunk.data = shared_bufs[i];
                                chunk.parent_hash = be.parent_h;
                                chunk.block_idx = be.b;
                                const size_t tok_off = size_t(be.b) * size_t(PREFIX_BLOCK_TOKENS);
                                if (history_ids_.size() >= tok_off + size_t(PREFIX_BLOCK_TOKENS)) {
                                    chunk.tokens.assign(
                                        history_ids_.data() + tok_off,
                                        history_ids_.data() + tok_off + size_t(PREFIX_BLOCK_TOKENS));
                                }
                                chunk.last_use = ++prefix_clock_;
                                chunk.dirty_spill = !(spilled_flags[i] && disk_clean);
                                prefix_kv_bytes_used_ += chunk.data->size();
                                prefix_kv_ring_.emplace(be.h, std::move(chunk));
                                ++prefix_saves_;
                            }
                        }
                    }
                }
                flush_evicted_kv_victims(kv_victims);
            }
        }
    }

    for (const auto& be : blk_entries) {
        const int boundary_pos = (be.b + 1) * PREFIX_BLOCK_TOKENS;
        if (boundary_pos == new_pos) {
            save_prefix_state_at_slot(be.h, boundary_pos, gdp_ring_slot_, kind);
        } else if (!gdp_wy_shadow_active_ && ring_base_slot >= 0 && boundary_pos > old_pos && boundary_pos < new_pos) {
            const int step_idx = boundary_pos - old_pos - 1;
            if (step_idx >= 0 && step_idx < gdp_ring_slots_) {
                const int exact_slot = (ring_base_slot + step_idx) % gdp_ring_slots_;
                if (has_mtp() && d_verify_hiddens_ && d_last_trunk_hidden_ && step_idx <= MAX_SPEC_K) {
                    auto st_shared = std::make_shared<std::vector<uint8_t>>(state_payload_bytes_);
                    const float* d_gdp_src = d_gdp_state_ + size_t(exact_slot) * gdp_state_elems_;
                    const float* d_conv_src = d_gdp_conv_state_ + size_t(exact_slot) * gdp_conv_elems_;
                    size_t st_off = 0;
                    if (statetier_int8_ && gdp_state_elems_ > 0 && d_gdp_state_q_ && d_gdp_state_s_) {
                        launch_gdp_state_quant_vaxis_i8(
                            d_gdp_src, d_gdp_state_q_, d_gdp_state_s_,
                            gdp_heads_total_, cfg_.gdp_qk_head_dim, cfg_.gdp_v_head_dim, stream_);
                        HF_CUDA_CHECK(cudaMemcpyAsync(st_shared->data() + st_off, d_gdp_state_q_, gdp_state_q_bytes_,
                                                      cudaMemcpyDeviceToHost, stream_));
                        st_off += gdp_state_q_bytes_;
                        HF_CUDA_CHECK(cudaMemcpyAsync(st_shared->data() + st_off, d_gdp_state_s_, gdp_state_s_bytes_,
                                                      cudaMemcpyDeviceToHost, stream_));
                        st_off += gdp_state_s_bytes_;
                    } else {
                        const size_t g_bytes = gdp_state_elems_ * sizeof(float);
                        if (g_bytes > 0) {
                            HF_CUDA_CHECK(cudaMemcpyAsync(st_shared->data() + st_off, d_gdp_src, g_bytes,
                                                          cudaMemcpyDeviceToHost, stream_));
                        }
                        st_off += g_bytes;
                    }
                    const size_t c_bytes = gdp_conv_elems_ * sizeof(float);
                    if (c_bytes > 0) {
                        HF_CUDA_CHECK(cudaMemcpyAsync(st_shared->data() + st_off, d_conv_src, c_bytes,
                                                      cudaMemcpyDeviceToHost, stream_));
                    }
                    st_off += c_bytes;
                    const size_t h_bytes = size_t(cfg_.dim) * sizeof(float);
                    HF_CUDA_CHECK(cudaMemcpyAsync(
                        st_shared->data() + st_off,
                        d_verify_hiddens_ + size_t(step_idx) * size_t(cfg_.dim),
                        h_bytes, cudaMemcpyDeviceToHost, stream_));
                    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
                    bool st_spilled = false;
                    if (kind != CkptKind::Decode && disk_spill_.enabled() && prefix_disk_writethrough_ &&
                        st_shared->size() == state_payload_bytes_) {
                        PrefixDiskSpill::StateDiskMeta meta{};
                        meta.parent_hash = be.parent_h;
                        meta.prefix_tokens = boundary_pos;
                        st_spilled = disk_spill_.enqueue_state_shared(be.h, meta, st_shared);
                    }
                    const bool st_spill_ok = st_spilled && disk_spill_.last_write_ok();
                    std::vector<EvictedStateVictim> st_victims;
                    {
                        std::lock_guard<std::mutex> lk(prefix_mtx_);
                        if (kind == CkptKind::Decode && has_rolling_decode_ckpt_ && rolling_decode_hash_ != be.h) {
                            auto old_it = prefix_state_ring_.find(rolling_decode_hash_);
                            if (old_it != prefix_state_ring_.end() && old_it->second.kind == CkptKind::Decode) {
                                prefix_state_bytes_used_ -= old_it->second.state_bytes ? old_it->second.state_bytes->size() : 0;
                                prefix_state_ring_.erase(old_it);
                            }
                            has_rolling_decode_ckpt_ = false;
                        }
                        if (prefix_state_ring_.find(be.h) == prefix_state_ring_.end()) {
                            evict_prefix_state_if_needed(st_shared->size(), &st_victims);
                            if (prefix_state_bytes_used_ + st_shared->size() <= prefix_state_bytes_budget_) {
                                PrefixStateEntry entry;
                                entry.state_bytes = std::move(st_shared);
                                entry.parent_hash = be.parent_h;
                                entry.block_idx = be.b;
                                entry.prefix_len = boundary_pos;
                                entry.kind = kind;
                                entry.last_use = ++prefix_clock_;
                                entry.dirty_spill = !st_spill_ok;
                                prefix_state_bytes_used_ += entry.state_bytes->size();
                                prefix_state_ring_.emplace(be.h, std::move(entry));
                                if (kind == CkptKind::Decode) {
                                    has_rolling_decode_ckpt_ = true;
                                    rolling_decode_hash_ = be.h;
                                    rolling_decode_pos_ = boundary_pos;
                                }
                            }
                        }
                    }
                    flush_evicted_state_victims(st_victims);
                } else {
                    save_prefix_state_at_slot(be.h, boundary_pos, exact_slot, kind);
                }
            }
        }
    }

    // Audit A-2.1b + B1 (Opus Window #2 P2) + Audit2b B (Opus 5.6 re-audit P2):
    // re-stamp after the final capture batch, but SPLIT by ring.
    // KV ring: keep the B1 whole-chain root-newest restamp — blocks
    // 0..last_blk-1 in REVERSE position order (root last), so the chain root
    // holds the newest last_use and is evicted LAST by other chats' inserts.
    // Without it the root is the OLDEST block of its chain and a full ring
    // evicts it first, stranding the rest (the chain is hash-chained: without
    // block 0 no later block is restorable). B1: restamping only the newly
    // captured blk_entries was insufficient — on later turns the new tail held
    // a newer last_use than block 0 (captured on an earlier turn), so another
    // chat's inserts evicted the root before the tail and stranded the tail.
    // State ring: do NOT restamp root-last. A checkpoint's usefulness grows
    // with depth (the deepest checkpoint is the resume point closest to
    // cur_pos_), so root-last stamping makes the deepest checkpoint the OLDEST
    // entry and a full state ring (e.g. 512 MiB vs a 1M prompt) evicts it
    // first — the prompt could then only resume at a shallow checkpoint
    // (~312K of 1M). Audit2b B: restamp states for the NEW blocks
    // (blk_entries) only, in normal ASCENDING block order (deepest newest) —
    // the pre-Audit1b insertion-order LRU, which the insert loop already
    // establishes; the explicit restamp keeps that order stable across the
    // batch loop. Older checkpoints keep their previous last_use (unchanged
    // from before Audit1b). resolve_prefix_hashes_locked rebuilds the whole
    // chain's hashes (fast path: cached last_prefix_hashes_ + per-block token
    // memcmp; otherwise blake3 from the seed). Only entries present in the
    // rings are restamped; no new blocks (blk_entries empty) keeps the
    // previous behavior (no restamp). touch_chain_root_last_locked (which
    // restamps BOTH rings root-last) is intentionally not used here; it
    // remains in use at the live-hit / parked-resume / restore touch sites,
    // whose state-ring order is unchanged from before Audit1b.
    if (!blk_entries.empty()) {
        std::lock_guard<std::mutex> lk(prefix_mtx_);
        std::vector<Hash128> chain_hashes;
        resolve_prefix_hashes_locked(history_ids_.data(), last_blk, chain_hashes);
        // KV ring: whole chain, root newest (reverse position order) — B1.
        const int kv_lim = std::min(last_blk, static_cast<int>(chain_hashes.size()));
        stamp_chain_root_last(kv_lim, [&](int b) {
            if (auto kit = prefix_kv_ring_.find(chain_hashes[size_t(b)]); kit != prefix_kv_ring_.end()) {
                kit->second.last_use = ++prefix_clock_;
            }
        });
        // State ring: new blocks only, ascending block order (deepest newest) —
        // Audit2b B; preserves the pre-Audit1b state-ring LRU order.
        for (const auto& be : blk_entries) {
            if (auto sit = prefix_state_ring_.find(be.h); sit != prefix_state_ring_.end()) {
                sit->second.last_use = ++prefix_clock_;
            }
        }
    }

    if (kind != CkptKind::Decode && disk_spill_.enabled() && !blk_entries.empty()) {
        Hash128 leaf{};
        std::vector<Hash128> sess_blocks;
        std::vector<Hash128> sess_states;
        {
            std::lock_guard<std::mutex> lk(prefix_mtx_);
            resolve_prefix_hashes_locked(history_ids_.data(), last_blk, sess_blocks);
            if (!sess_blocks.empty()) {
                leaf = sess_blocks.back();
                for (const Hash128& bh : sess_blocks) {
                    if (prefix_state_ring_.find(bh) != prefix_state_ring_.end() ||
                        disk_spill_.has_state(bh)) {
                        sess_states.push_back(bh);
                    }
                }
            }
        }
        if (!leaf.is_zero() && !sess_blocks.empty()) {
            record_session_manifest(leaf, sess_blocks, sess_states);
        }
    }
}

void NemoChonkEngine::capture_prefix_snapshot() {
    if (!initialized_ || in_guest_mode_ || cur_pos_ < PREFIX_BLOCK_TOKENS) return;
    if (prefix_kv_bytes_budget_ == 0 && prefix_state_bytes_budget_ == 0) return;
    const int start_pos = std::min(cur_pos_, prefix_hashed_blocks_ * PREFIX_BLOCK_TOKENS);
    save_prefix_boundaries(start_pos, cur_pos_, -1, CkptKind::Prompt);
    if ((cur_pos_ % PREFIX_BLOCK_TOKENS) == 0 && int(history_ids_.size()) >= cur_pos_) {
        const int n_blks = cur_pos_ / PREFIX_BLOCK_TOKENS;
        Hash128 h = active_prefix_seed_hash();
        if (prefix_hashed_blocks_ == n_blks) {
            h = prefix_rolling_hash_;
        } else {
            for (int b = 0; b < n_blks; ++b) {
                h = hf::blake3_128_chain(h, history_ids_.data() + size_t(b) * size_t(PREFIX_BLOCK_TOKENS), PREFIX_BLOCK_TOKENS);
            }
            prefix_hashed_blocks_ = n_blks;
            prefix_rolling_hash_ = h;
        }
        save_prefix_state_at_slot(h, cur_pos_, gdp_ring_slot_, CkptKind::Prompt);
    }
}

int NemoChonkEngine::restore_longest_prefix(const int64_t* tokens, int max_restore_tokens) {
    last_restore_had_evicted_ = false;
    if (!initialized_ || !tokens || max_restore_tokens < PREFIX_BLOCK_TOKENS) {
        if (prefix_kv_bytes_budget_ > 0 || prefix_state_bytes_budget_ > 0) {
            std::lock_guard<std::mutex> lk(prefix_mtx_);
            ++prefix_misses_;
        }
        return 0;
    }

    const int max_blocks = max_restore_tokens / PREFIX_BLOCK_TOKENS;
    std::vector<Hash128> hashes;
    std::vector<int> candidate_state_blocks;
    {
        std::lock_guard<std::mutex> lk(prefix_mtx_);
        resolve_prefix_hashes_locked(tokens, max_blocks, hashes);
        for (int b = 0; b < max_blocks; ++b) {
            const Hash128 h = hashes[size_t(b)];
            const bool res_ok = resident_.matches(b, h);
            const bool kv_ok = res_ok ||
                               (prefix_kv_ring_.find(h) != prefix_kv_ring_.end()) ||
                               (disk_spill_.enabled() && disk_spill_.has_kv(h));
            if (!kv_ok) break;
            const bool st_ok = (prefix_state_ring_.find(h) != prefix_state_ring_.end()) ||
                               (disk_spill_.enabled() && disk_spill_.has_state(h));
            if (st_ok) candidate_state_blocks.push_back(b);
        }
        if (candidate_state_blocks.empty()) {
            last_restore_had_evicted_ = (prefix_evictions_ > 0);
            ++prefix_misses_;
            return 0;
        }
    }

    const int max_cand_blocks = candidate_state_blocks.back() + 1;
    std::vector<std::shared_ptr<std::vector<uint8_t>>> restore_bufs(static_cast<size_t>(max_cand_blocks));
    std::vector<uint8_t> skip_copy(size_t(max_cand_blocks), 0);
    std::vector<uint8_t> kv_from_disk(size_t(max_cand_blocks), 0);
    std::vector<int> need_disk;
    int first_bad_kv = 0x7fffffff;
    {
        std::lock_guard<std::mutex> lk(prefix_mtx_);
        for (int b = 0; b < max_cand_blocks; ++b) {
            if (resident_.matches(b, hashes[size_t(b)])) {
                skip_copy[size_t(b)] = 1;
                continue;
            }
            auto kit = prefix_kv_ring_.find(hashes[size_t(b)]);
            if (kit != prefix_kv_ring_.end() && kit->second.data &&
                kit->second.data->size() == kv_block_payload_bytes_) {
                restore_bufs[size_t(b)] = kit->second.data;
            } else if (disk_spill_.enabled()) {
                need_disk.push_back(b);
            } else {
                first_bad_kv = std::min(first_bad_kv, b);
            }
        }
    }

    // Patch 0007: read missing KV blocks from disk with up to 8 threads.
    std::vector<PrefixDiskSpill::KvDiskMeta> disk_meta(need_disk.size());
    std::vector<uint8_t> disk_ok(need_disk.size(), 0);
    if (!need_disk.empty() && disk_spill_.enabled()) {
        std::atomic<size_t> next{0};
        auto worker = [&]() {
            for (size_t i; (i = next.fetch_add(1)) < need_disk.size();) {
                try {
                    const int b = need_disk[i];
                    auto buf = std::make_shared<std::vector<uint8_t>>(kv_block_payload_bytes_);
                    if (!disk_spill_.read_kv(hashes[size_t(b)], buf->data(), kv_block_payload_bytes_, &disk_meta[i])) continue;
                    restore_bufs[size_t(b)] = std::move(buf);
                    disk_ok[i] = 1;
                } catch (const std::exception&) {
                    // Out of memory: leave block marked missing so fallback picks a lower valid state.
                }
            }
        };
        std::vector<std::thread> pool;
        const size_t n_threads = std::min<size_t>(8, need_disk.size());
        try {
            for (size_t t = 1; t < n_threads; ++t) pool.emplace_back(worker);
        } catch (const std::system_error&) {}
        worker();
        for (auto& th : pool) th.join();
    }
    size_t disk_kv_hits_local = 0;
    for (size_t i = 0; i < need_disk.size(); ++i) {
        const int b = need_disk[i];
        const PrefixDiskSpill::KvDiskMeta& kmeta = disk_meta[i];
        const bool ok = disk_ok[i] &&
                        (kmeta.prefix_tokens == 0 || kmeta.prefix_tokens == (b + 1) * PREFIX_BLOCK_TOKENS);
        if (!ok) {
            if (disk_ok[i]) {
                std::fprintf(stderr,
                    "[nemochonk][prefix-spill] KV block %d prefix_tokens mismatch (got %d, expected %d); falling back\n",
                    b, kmeta.prefix_tokens, (b + 1) * PREFIX_BLOCK_TOKENS);
            }
            restore_bufs[size_t(b)].reset();
            first_bad_kv = std::min(first_bad_kv, b);
        } else {
            kv_from_disk[size_t(b)] = 1;
            ++disk_kv_hits_local;
        }
    }

    // Design B: if block i failed to load or state j is corrupt, fall back cleanly to highest valid j < i!
    int chosen_block = -1;
    std::shared_ptr<std::vector<uint8_t>> state_buf;
    bool state_from_disk = false;
    int max_allowed = 0x7fffffff;
    while (true) {
        const int j = select_fallback_state_block(candidate_state_blocks, first_bad_kv, max_allowed);
        if (j < 0) break;
        const Hash128 th = hashes[size_t(j)];
        {
            std::lock_guard<std::mutex> lk(prefix_mtx_);
            auto sit = prefix_state_ring_.find(th);
            if (sit != prefix_state_ring_.end() && sit->second.state_bytes &&
                sit->second.state_bytes->size() == state_payload_bytes_) {
                state_buf = sit->second.state_bytes;
                chosen_block = j;
                state_from_disk = false;
                break;
            }
        }
        if (disk_spill_.enabled()) {
            auto disk_st = std::make_shared<std::vector<uint8_t>>(state_payload_bytes_);
            PrefixDiskSpill::StateDiskMeta smeta{};
            if (disk_spill_.read_state(th, disk_st->data(), state_payload_bytes_, &smeta) &&
                smeta.prefix_tokens == (j + 1) * PREFIX_BLOCK_TOKENS) {
                state_buf = std::move(disk_st);
                chosen_block = j;
                state_from_disk = true;
                break;
            }
        }
        max_allowed = j - 1;
    }

    if (chosen_block < 0 || !state_buf || state_buf->size() != state_payload_bytes_) {
        std::lock_guard<std::mutex> lk(prefix_mtx_);
        last_restore_had_evicted_ = (prefix_evictions_ > 0) || (first_bad_kv < max_cand_blocks);
        ++prefix_misses_;
        return 0;
    }
    if (chosen_block + 1 < max_blocks && prefix_evictions_ > 0) {
        last_restore_had_evicted_ = true;
    }

    const int n_blocks_restore = chosen_block + 1;
    const Hash128 target_hash = hashes[size_t(chosen_block)];

    std::vector<int> copy_blocks;
    copy_blocks.reserve(size_t(n_blocks_restore));
    for (int b = 0; b < n_blocks_restore; ++b) {
        if (!skip_copy[size_t(b)]) copy_blocks.push_back(b);
    }

    const size_t mtp_idx_rb = has_mtp() ? mtp_idx_k_row_bytes_ : 0ULL;
    const size_t idx_base_off = size_t(cfg_.num_dsa_layers) * size_t(PREFIX_BLOCK_TOKENS) * dsa_kv_row_bytes_;
    const size_t mtp_kv_base_off = idx_base_off + size_t(num_indexer_layers_) * size_t(PREFIX_BLOCK_TOKENS) * dsa_idx_k_row_bytes_;
    const size_t mtp_idx_base_off = mtp_kv_base_off + size_t(PREFIX_BLOCK_TOKENS) * dsa_kv_row_bytes_;

    if (dsa_kv_is_host_ && cudaStreamQuery(stream_) != cudaSuccess) {
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    {
        const uint8_t* st_ptr = state_buf->data();
        for (int b : copy_blocks) {
            resident_.dirty(b * PREFIX_BLOCK_TOKENS, PREFIX_BLOCK_TOKENS);
        }
        for (int b : copy_blocks) {
            const uint8_t* kv_ptr = restore_bufs[size_t(b)]->data();
            const int tok_start = b * PREFIX_BLOCK_TOKENS;
            size_t off = 0;
            for (int qo = 0; qo < cfg_.num_dsa_layers; ++qo) {
                const size_t sz = size_t(PREFIX_BLOCK_TOKENS) * dsa_kv_row_bytes_;
                const size_t byte_off = size_t(qo) * dsa_kv_layer_bytes_ + size_t(tok_start) * dsa_kv_row_bytes_;
                if (dsa_kv_is_host_) {
                    uint8_t* h_kv_base = h_dsa_kv_pageable_ ? h_dsa_kv_pageable_ : h_dsa_kv_cache_;
                    std::memcpy(h_kv_base + byte_off, kv_ptr + off, sz);
                } else {
                    HF_CUDA_CHECK(cudaMemcpyAsync(d_dsa_kv_cache_ + byte_off, kv_ptr + off, sz,
                                                  cudaMemcpyHostToDevice, stream_));
                }
                off += sz;
            }
            if (has_mtp() && d_mtp_kv_cache_ && !mtp_kv_is_ring()) {
                const int mtp_start = (b == 0) ? 0 : (tok_start - 1);
                const int mtp_rows  = (b == 0) ? (PREFIX_BLOCK_TOKENS - 1) : PREFIX_BLOCK_TOKENS;
                const size_t kv_copy_sz = size_t(mtp_rows) * dsa_kv_row_bytes_;
                const size_t mtp_kv_off = size_t(mtp_start) * dsa_kv_row_bytes_;
                if (dsa_kv_is_host_) {
                    std::memcpy(h_mtp_kv_cache_ + mtp_kv_off, kv_ptr + mtp_kv_base_off, kv_copy_sz);
                } else {
                    HF_CUDA_CHECK(cudaMemcpyAsync(
                        d_mtp_kv_cache_ + mtp_kv_off, kv_ptr + mtp_kv_base_off,
                        kv_copy_sz, cudaMemcpyHostToDevice, stream_));
                }
            }
        }
        // Pinned scatter: 1 H2D copy per indexer layer per contiguous span!
        if (!copy_blocks.empty()) {
            scatter_indexer_blocks_from_restore(
                copy_blocks, restore_bufs, idx_base_off, mtp_idx_base_off, mtp_idx_rb);
        }

        gdp_ring_slot_ = 0;
        sync_gdp_ring_slot_to_device();
        const size_t c_bytes = gdp_conv_elems_ * sizeof(float);
        size_t st_off = 0;
        if (statetier_int8_ && gdp_state_elems_ > 0 && d_gdp_state_q_ && d_gdp_state_s_) {
            HF_CUDA_CHECK(cudaMemcpyAsync(d_gdp_state_q_, st_ptr + st_off, gdp_state_q_bytes_,
                                          cudaMemcpyHostToDevice, stream_));
            st_off += gdp_state_q_bytes_;
            HF_CUDA_CHECK(cudaMemcpyAsync(d_gdp_state_s_, st_ptr + st_off, gdp_state_s_bytes_,
                                          cudaMemcpyHostToDevice, stream_));
            st_off += gdp_state_s_bytes_;
            launch_gdp_state_dequant_vaxis_i8(
                d_gdp_state_q_, d_gdp_state_s_, d_gdp_state_,
                gdp_heads_total_, cfg_.gdp_qk_head_dim, cfg_.gdp_v_head_dim, stream_);
        } else {
            const size_t g_bytes = gdp_state_elems_ * sizeof(float);
            if (g_bytes > 0) {
                HF_CUDA_CHECK(cudaMemcpyAsync(d_gdp_state_, st_ptr + st_off, g_bytes,
                                              cudaMemcpyHostToDevice, stream_));
            }
            st_off += g_bytes;
        }
        if (c_bytes > 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(d_gdp_conv_state_, st_ptr + st_off, c_bytes,
                                          cudaMemcpyHostToDevice, stream_));
        }
        st_off += c_bytes;
        if (has_mtp() && d_last_trunk_hidden_) {
            const size_t h_bytes = size_t(cfg_.dim) * sizeof(float);
            HF_CUDA_CHECK(cudaMemcpyAsync(d_last_trunk_hidden_, st_ptr + st_off, h_bytes,
                                          cudaMemcpyHostToDevice, stream_));
            st_off += h_bytes;
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    const int restored_tokens = n_blocks_restore * PREFIX_BLOCK_TOKENS;
    invalidate_sid_block_summaries();
    if (mtp_kv_is_ring() && d_mtp_kv_cache_) {
        HF_CUDA_CHECK(cudaMemsetAsync(d_mtp_kv_cache_, 0, size_t(mtp_kv_cap_) * dsa_kv_row_bytes_, stream_));
    }
    if (page_balsa64_active_ && restored_tokens > 0) {
        refresh_page_balsa64_tail_pages(0, restored_tokens);
    }
    history_ids_.assign(tokens, tokens + restored_tokens);
    set_cur_pos(restored_tokens);
    mtp_kv_pos_ = has_mtp() ? std::max(0, restored_tokens - 1) : 0;
    mtp_row0_valid_pos_ = -1;
    mtp_row0_valid_tok_ = -1;
    last_verify_valid_ = false;
    prefix_hashed_blocks_ = n_blocks_restore;
    prefix_rolling_hash_ = target_hash;
    active_prefix_adapter_hash_ = active_adapter_state_hash();
    sync_decensor_think_mode_from_history();
    for (int b = 0; b < n_blocks_restore; ++b) {
        resident_.mark_block(b, hashes[size_t(b)]);
    }

    std::vector<EvictedKvVictim> kv_victims;
    std::vector<EvictedStateVictim> st_victims;
    {
        const Hash128 seed_h = active_prefix_seed_hash();
        std::lock_guard<std::mutex> lk(prefix_mtx_);
        if (disk_kv_hits_local > 0 || state_from_disk) {
            prefix_disk_hits_ += disk_kv_hits_local + (state_from_disk ? 1u : 0u);
        }
        for (int b = 0; b < n_blocks_restore; ++b) {
            if (!kv_from_disk[size_t(b)] || !restore_bufs[size_t(b)]) continue;
            if (prefix_kv_ring_.find(hashes[size_t(b)]) == prefix_kv_ring_.end() &&
                prefix_kv_bytes_budget_ >= kv_block_payload_bytes_) {
                evict_prefix_kv_if_needed(kv_block_payload_bytes_, &kv_victims);
                if (prefix_kv_bytes_used_ + kv_block_payload_bytes_ <= prefix_kv_bytes_budget_) {
                    PrefixKvChunk chunk;
                    chunk.data = restore_bufs[size_t(b)];
                    chunk.parent_hash = (b > 0) ? hashes[size_t(b - 1)] : seed_h;
                    chunk.block_idx = b;
                    chunk.last_use = ++prefix_clock_;
                    chunk.dirty_spill = false;
                    prefix_kv_bytes_used_ += chunk.data->size();
                    prefix_kv_ring_.emplace(hashes[size_t(b)], std::move(chunk));
                }
            }
        }
        if (state_from_disk &&
            prefix_state_ring_.find(target_hash) == prefix_state_ring_.end() &&
            prefix_state_bytes_budget_ >= state_buf->size()) {
            evict_prefix_state_if_needed(state_buf->size(), &st_victims);
            if (prefix_state_bytes_used_ + state_buf->size() <= prefix_state_bytes_budget_) {
                PrefixStateEntry entry;
                entry.state_bytes = std::move(state_buf);
                entry.parent_hash = (n_blocks_restore > 1) ? hashes[size_t(n_blocks_restore - 2)] : seed_h;
                entry.block_idx = n_blocks_restore - 1;
                entry.prefix_len = restored_tokens;
                entry.kind = CkptKind::Prompt;
                entry.last_use = ++prefix_clock_;
                entry.dirty_spill = false;
                prefix_state_bytes_used_ += entry.state_bytes->size();
                prefix_state_ring_.emplace(target_hash, std::move(entry));
            }
        }
        // Design B: touch restored chain in REVERSE order (n-1 down to 0) so root block 0 is newest!
        touch_chain_root_last_locked(hashes, n_blocks_restore);
        set_current_leaf(target_hash);
        ++prefix_hits_;
        prefix_saved_tokens_ += size_t(restored_tokens);
    }
    if (disk_spill_.enabled()) {
        (void)disk_spill_.touch_session(target_hash);
    }
    flush_evicted_kv_victims(kv_victims);
    flush_evicted_state_victims(st_victims);
    return restored_tokens;
}

// ============================================================================
// Session Persistence
// ============================================================================

void NemoChonkEngine::save_session(const std::string& path) const {
    if (!initialized_ || path.empty()) {
        throw std::runtime_error("NemoChonkEngine::save_session: invalid state or path");
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }
    const std::string tmp_path = path + ".tmp";
    // Declare tmp_guard before fp_guard so FILE* closes before any unlink (required on Windows).
    struct TmpFileGuard {
        const std::string& path;
        bool committed = false;
        ~TmpFileGuard() noexcept {
            if (!committed) {
                std::error_code rm_ec;
                std::filesystem::remove(path, rm_ec);
            }
        }
    } tmp_guard{tmp_path};
    auto file_closer = [](FILE* f) noexcept {
        if (f) (void)std::fclose(f);
    };
    std::unique_ptr<FILE, decltype(file_closer)> fp_guard(std::fopen(tmp_path.c_str(), "wb"), file_closer);
    if (!fp_guard) {
        throw std::runtime_error("NemoChonkEngine::save_session: failed to open " + tmp_path);
    }
    FILE* fp = fp_guard.get();

    const bool write_checksum = !disable_session_checksum_;
    SessionChecksum128 cksum;
    bool write_ok = true;
    auto write_raw = [&](const void* ptr, size_t nbytes, bool hash_it) {
        if (!write_ok || nbytes == 0) return;
        if (std::fwrite(ptr, 1, nbytes, fp) != nbytes) {
            write_ok = false;
            return;
        }
        if (hash_it && write_checksum) cksum.update(ptr, nbytes);
    };

    const bool save_i8_gdp = (statetier_int8_ && gdp_state_elems_ > 0 && d_gdp_state_q_ && d_gdp_state_s_);
    const bool save_k4v2   = (kv_mode_ == NemoChonkKvMode::K4V2);
    const bool save_eden_kv = (save_k4v2 && kv_eden_unbiased_);

    SessionHeader hdr{};
    hdr.magic          = write_checksum ? kSessionMagicV4 : kSessionMagic;
    hdr.version        = ((save_k4v2 ? 3u : 1u) + (save_i8_gdp ? 1u : 0u)) + (idx_int4_ ? 4u : 0u) + (save_eden_kv ? 8u : 0u);
    hdr.dim            = uint32_t(cfg_.dim);
    hdr.num_blocks     = uint32_t(cfg_.num_blocks);
    hdr.num_gdp_layers = uint32_t(cfg_.num_gdp_layers);
    hdr.num_dsa_layers = uint32_t(cfg_.num_dsa_layers);
    hdr.num_idx_layers = uint32_t(num_indexer_layers_);
    hdr.vocab_size     = uint32_t(cfg_.vocab_size);
    hdr.head_dim       = uint32_t(cfg_.head_dim);
    hdr.dsa_head_dim   = uint32_t(cfg_.dsa_head_dim);
    hdr.cur_pos        = int32_t(cur_pos_);
    hdr.mtp_kv_pos     = int32_t(mtp_kv_pos_);
    hdr.history_len    = uint64_t(history_ids_.size());
    hdr.has_mtp        = mtp_.loaded ? 1ULL : 0ULL;
    hdr.model_fp       = model_fp_;
    const Hash128 ah_save = active_adapter_state_hash();
    hdr.lora_hash_hi   = ah_save.hi;
    hdr.lora_hash_lo   = ah_save.lo;
    // V4 trailer checksum covers the serialized SessionHeader plus all payload bytes.
    write_raw(&hdr, sizeof(hdr), /*hash_it=*/true);
    if (hdr.history_len > 0) {
        write_raw(history_ids_.data(), hdr.history_len * sizeof(int64_t), /*hash_it=*/true);
    }

    std::vector<uint8_t> tmp;
    auto write_dev = [&](const void* d_ptr, size_t nbytes) {
        if (!write_ok || nbytes == 0) return;
        tmp.resize(nbytes);
        HF_CUDA_CHECK(cudaMemcpy(tmp.data(), d_ptr, nbytes, cudaMemcpyDefault));
        write_raw(tmp.data(), nbytes, /*hash_it=*/true);
    };

    if (save_i8_gdp) {
        launch_gdp_state_quant_vaxis_i8(
            current_gdp_state(), d_gdp_state_q_, d_gdp_state_s_,
            gdp_heads_total_, cfg_.gdp_qk_head_dim, cfg_.gdp_v_head_dim, stream_);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        write_dev(d_gdp_state_q_, gdp_state_q_bytes_);
        write_dev(d_gdp_state_s_, gdp_state_s_bytes_);
    } else {
        write_dev(current_gdp_state(), gdp_state_elems_ * sizeof(float));
    }
    write_dev(current_gdp_conv_state(), gdp_conv_elems_ * sizeof(float));

    if (cur_pos_ > 0) {
        const size_t kv_used = size_t(cur_pos_) * dsa_kv_row_bytes_;
        for (int qo = 0; qo < cfg_.num_dsa_layers; ++qo) {
            if (dsa_kv_is_host_) {
                uint8_t* h_kv_base = h_dsa_kv_pageable_ ? h_dsa_kv_pageable_ : h_dsa_kv_cache_;
                write_raw(h_kv_base + size_t(qo) * dsa_kv_layer_bytes_, kv_used, /*hash_it=*/true);
            } else {
                write_dev(d_dsa_kv_cache_ + size_t(qo) * dsa_kv_layer_bytes_, kv_used);
            }
        }
        const size_t idx_used = size_t(cur_pos_) * dsa_idx_k_row_bytes_;
        for (int io = 0; io < num_indexer_layers_; ++io) {
            if (h_dsa_idx_k_pageable_ != nullptr) {
                write_raw(h_dsa_idx_k_pageable_ + size_t(io) * dsa_idx_k_layer_bytes_, idx_used, /*hash_it=*/true);
            } else {
                write_dev(d_dsa_idx_k_cache_ + size_t(io) * dsa_idx_k_layer_bytes_, idx_used);
            }
        }
    }

    if (mtp_.loaded) {
        write_dev(d_last_trunk_hidden_, size_t(cfg_.dim) * sizeof(float));
        if (mtp_kv_pos_ > 0) {
            if (!mtp_kv_is_ring()) {
                if (dsa_kv_is_host_) {
                    write_raw(h_mtp_kv_cache_, size_t(mtp_kv_pos_) * dsa_kv_row_bytes_, /*hash_it=*/true);
                } else {
                    write_dev(d_mtp_kv_cache_, size_t(mtp_kv_pos_) * dsa_kv_row_bytes_);
                }
            }
            if (!dig_mtp_active()) {
                write_dev(d_mtp_idx_k_cache_, size_t(mtp_kv_pos_) * mtp_idx_k_row_bytes_);
            }
        }
    }
    write_raw(h_logits_.data(), h_logits_.size() * sizeof(float), /*hash_it=*/true);
    if (write_checksum && write_ok) {
        const Hash128 digest = cksum.finish();
        SessionTrailer tr{};
        tr.magic = kSessionTrailerMagic;
        tr.payload_bytes = cksum.bytes_seen();
        tr.hash_hi = digest.hi;
        tr.hash_lo = digest.lo;
        write_raw(&tr, sizeof(tr), /*hash_it=*/false);
    }
    if (!write_ok || !sync_and_close_file(fp_guard.release())) {
        throw std::runtime_error("NemoChonkEngine::save_session: write/fsync failed for " + tmp_path);
    }

    std::error_code ec;
    std::filesystem::rename(tmp_path, path, ec);
    if (ec) {
        throw std::runtime_error("NemoChonkEngine::save_session: rename failed: " + ec.message());
    }
    tmp_guard.committed = true;
}

bool NemoChonkEngine::load_session(const std::string& path) {
    if (!initialized_ || path.empty()) return false;
    std::ifstream is(path, std::ios::binary);
    if (!is) return false;

    SessionHeader hdr{};
    is.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    const bool has_trailer_v4 = (hdr.magic == kSessionMagicV4);
    const bool has_trailer_v3 = (hdr.magic == kSessionMagicV3);
    const bool has_trailer = has_trailer_v4 || has_trailer_v3;
    const bool magic_ok = (hdr.magic == kSessionMagic || has_trailer);
    const bool file_eden_kv  = (hdr.version >= 9u && hdr.version <= 16u);
    const uint32_t ver_no_eden = file_eden_kv ? (hdr.version - 8u) : hdr.version;
    const bool file_idx_int4 = (ver_no_eden >= 5u && ver_no_eden <= 8u);
    const uint32_t base_ver  = file_idx_int4 ? (ver_no_eden - 4u) : ver_no_eden;
    const bool file_k4v2     = (base_ver == 3u || base_ver == 4u);
    const bool file_i8_gdp   = (base_ver == 2u || base_ver == 4u);
    if (!is || !magic_ok || hdr.version < 1u || hdr.version > 16u ||
        file_idx_int4 != idx_int4_ ||
        file_k4v2 != (kv_mode_ == NemoChonkKvMode::K4V2) ||
        file_eden_kv != (kv_mode_ == NemoChonkKvMode::K4V2 && kv_eden_unbiased_) ||
        hdr.dim != uint32_t(cfg_.dim) ||
        hdr.num_blocks != uint32_t(cfg_.num_blocks) ||
        hdr.num_gdp_layers != uint32_t(cfg_.num_gdp_layers) ||
        hdr.num_dsa_layers != uint32_t(cfg_.num_dsa_layers) ||
        hdr.num_idx_layers != uint32_t(num_indexer_layers_) ||
        hdr.vocab_size != uint32_t(cfg_.vocab_size) ||
        hdr.head_dim != uint32_t(cfg_.head_dim) ||
        hdr.dsa_head_dim != uint32_t(cfg_.dsa_head_dim) ||
        hdr.cur_pos < 0 || hdr.cur_pos > max_seq_len_ ||
        hdr.mtp_kv_pos < 0 || hdr.mtp_kv_pos > max_seq_len_ ||
        hdr.history_len != uint64_t(hdr.cur_pos) ||
        hdr.has_mtp != (mtp_.loaded ? 1ULL : 0ULL) ||
        hdr.model_fp != model_fp_ ||
        hdr.lora_hash_hi != active_adapter_state_hash().hi ||
        hdr.lora_hash_lo != active_adapter_state_hash().lo) {
        return false;
    }

    // Verify checksum trailer (V4 covers SessionHeader + payload; V3 covers payload only)
    // before writing anything to GPU/host KV memory.
    std::streamoff file_size = 0;
    if (has_trailer) {
        is.seekg(0, std::ios::end);
        file_size = is.tellg();
        const std::streamoff min_size = static_cast<std::streamoff>(sizeof(SessionHeader) + sizeof(SessionTrailer));
        if (file_size < min_size) return false;
        const std::streamoff hash_start = has_trailer_v4 ? 0 : static_cast<std::streamoff>(sizeof(SessionHeader));
        const uint64_t expected_hashed =
            static_cast<uint64_t>(file_size - static_cast<std::streamoff>(sizeof(SessionTrailer)) - hash_start);
        is.seekg(file_size - static_cast<std::streamoff>(sizeof(SessionTrailer)), std::ios::beg);
        SessionTrailer tr{};
        is.read(reinterpret_cast<char*>(&tr), sizeof(tr));
        if (!is || tr.magic != kSessionTrailerMagic || tr.payload_bytes != expected_hashed) {
            return false;
        }
        is.seekg(hash_start, std::ios::beg);
        SessionChecksum128 cksum;
        std::vector<uint8_t> buf(1u << 20);
        uint64_t rem = expected_hashed;
        while (rem > 0) {
            const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, buf.size()));
            is.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(chunk));
            if (!is) return false;
            cksum.update(buf.data(), chunk);
            rem -= chunk;
        }
        const Hash128 got = cksum.finish();
        if (got.hi != tr.hash_hi || got.lo != tr.hash_lo) {
            return false;
        }
        is.clear();
        is.seekg(static_cast<std::streamoff>(sizeof(SessionHeader)), std::ios::beg);
    }

    std::vector<int64_t> hist(size_t(hdr.history_len));
    if (!hist.empty()) {
        is.read(reinterpret_cast<char*>(hist.data()), std::streamsize(hist.size() * sizeof(int64_t)));
        if (!is) return false;
    }

    if (dsa_kv_is_host_) {
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    // Guarantee clean engine state if any subsequent read fails after touching GPU/host KV memory.
    bool committed = false;
    struct LoadResetGuard {
        NemoChonkEngine& eng;
        bool& ok;
        ~LoadResetGuard() noexcept {
            if (!ok) {
                try {
                    eng.reset_sequence();
                } catch (...) {}
            }
        }
    } reset_guard{*this, committed};

    std::vector<uint8_t> tmp;
    auto read_to_dev = [&](void* d_ptr, size_t nbytes) -> bool {
        if (nbytes == 0) return true;
        tmp.resize(nbytes);
        is.read(reinterpret_cast<char*>(tmp.data()), std::streamsize(nbytes));
        if (!is) return false;
        HF_CUDA_CHECK(cudaMemcpy(d_ptr, tmp.data(), nbytes, cudaMemcpyDefault));
        return true;
    };

    if (file_i8_gdp) {
        if (gdp_state_elems_ > 0) {
            if (d_gdp_state_q_ && d_gdp_state_s_) {
                if (!read_to_dev(d_gdp_state_q_, gdp_state_q_bytes_) ||
                    !read_to_dev(d_gdp_state_s_, gdp_state_s_bytes_)) {
                    return false;
                }
                launch_gdp_state_dequant_vaxis_i8(
                    d_gdp_state_q_, d_gdp_state_s_, d_gdp_state_,
                    gdp_heads_total_, cfg_.gdp_qk_head_dim, cfg_.gdp_v_head_dim, stream_);
                HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
            } else {
                std::vector<int8_t> hq(gdp_state_elems_);
                std::vector<float> hs(gdp_state_s_bytes_ / sizeof(float));
                std::vector<float> hf(gdp_state_elems_);
                is.read(reinterpret_cast<char*>(hq.data()), std::streamsize(gdp_state_q_bytes_));
                is.read(reinterpret_cast<char*>(hs.data()), std::streamsize(gdp_state_s_bytes_));
                if (!is) return false;
                cpu_ref::gdp_state_dequant_vaxis_i8_cpu(
                    hq.data(), hs.data(), hf.data(),
                    gdp_heads_total_, cfg_.gdp_qk_head_dim, cfg_.gdp_v_head_dim);
                HF_CUDA_CHECK(cudaMemcpy(d_gdp_state_, hf.data(), gdp_state_elems_ * sizeof(float),
                                         cudaMemcpyHostToDevice));
            }
        }
    } else {
        if (!read_to_dev(d_gdp_state_, gdp_state_elems_ * sizeof(float))) {
            return false;
        }
    }
    if (!read_to_dev(d_gdp_conv_state_, gdp_conv_elems_ * sizeof(float))) {
        return false;
    }

    if (hdr.cur_pos > 0) {
        const size_t kv_used = size_t(hdr.cur_pos) * dsa_kv_row_bytes_;
        for (int qo = 0; qo < cfg_.num_dsa_layers; ++qo) {
            if (dsa_kv_is_host_) {
                uint8_t* h_kv_base = h_dsa_kv_pageable_ ? h_dsa_kv_pageable_ : h_dsa_kv_cache_;
                is.read(reinterpret_cast<char*>(h_kv_base + size_t(qo) * dsa_kv_layer_bytes_),
                        std::streamsize(kv_used));
                if (!is) return false;
            } else {
                if (!read_to_dev(d_dsa_kv_cache_ + size_t(qo) * dsa_kv_layer_bytes_, kv_used)) return false;
            }
        }
        const size_t idx_used = size_t(hdr.cur_pos) * dsa_idx_k_row_bytes_;
        for (int io = 0; io < num_indexer_layers_; ++io) {
            if (h_dsa_idx_k_pageable_ != nullptr) {
                is.read(reinterpret_cast<char*>(h_dsa_idx_k_pageable_ + size_t(io) * dsa_idx_k_layer_bytes_),
                        std::streamsize(idx_used));
                if (!is) return false;
            } else {
                if (!read_to_dev(d_dsa_idx_k_cache_ + size_t(io) * dsa_idx_k_layer_bytes_, idx_used)) return false;
            }
        }
        invalidate_sid_block_summaries();
    }

    if (mtp_.loaded) {
        if (!read_to_dev(d_last_trunk_hidden_, size_t(cfg_.dim) * sizeof(float))) return false;
        if (hdr.mtp_kv_pos > 0) {
            if (!mtp_kv_is_ring()) {
                if (dsa_kv_is_host_) {
                    is.read(reinterpret_cast<char*>(h_mtp_kv_cache_),
                            std::streamsize(size_t(hdr.mtp_kv_pos) * dsa_kv_row_bytes_));
                    if (!is) return false;
                } else {
                    if (!read_to_dev(d_mtp_kv_cache_, size_t(hdr.mtp_kv_pos) * dsa_kv_row_bytes_)) return false;
                }
            } else if (d_mtp_kv_cache_) {
                HF_CUDA_CHECK(cudaMemsetAsync(d_mtp_kv_cache_, 0, size_t(mtp_kv_cap_) * dsa_kv_row_bytes_, stream_));
            }
            if (!dig_mtp_active()) {
                if (!read_to_dev(d_mtp_idx_k_cache_,
                                 size_t(hdr.mtp_kv_pos) * mtp_idx_k_row_bytes_)) {
                    return false;
                }
            }
        }
    }

    std::vector<float> logits(size_t(cfg_.vocab_size));
    is.read(reinterpret_cast<char*>(logits.data()), std::streamsize(logits.size() * sizeof(float)));
    if (!is) return false;
    // Reject truncated payloads or trailing garbage bytes.
    if (has_trailer) {
        const std::streamoff cur_off = is.tellg();
        if (!is || cur_off != file_size - static_cast<std::streamoff>(sizeof(SessionTrailer))) {
            return false;
        }
    } else {
        if (is.peek() != std::char_traits<char>::eof()) {
            return false;
        }
    }

    history_ids_ = std::move(hist);
    set_cur_pos(hdr.cur_pos);
    mtp_kv_pos_ = hdr.mtp_kv_pos;
    mtp_row0_valid_pos_ = -1;
    mtp_row0_valid_tok_ = -1;
    last_verify_valid_ = false;
    gdp_ring_slot_ = 0;
    prefix_hashed_blocks_ = 0;
    prefix_rolling_hash_ = active_prefix_seed_hash();
    active_prefix_adapter_hash_ = active_adapter_state_hash();
    sync_gdp_ring_slot_to_device();
    sync_decensor_think_mode_from_history();
    if (page_balsa64_active_ && hdr.cur_pos > 0) {
        refresh_page_balsa64_tail_pages(0, hdr.cur_pos);
    }
    h_logits_ = std::move(logits);
    if (mtp_nanospec_.valid() && !history_ids_.empty()) {
        mtp_nanospec_.ingest_tokens(history_ids_.data(), static_cast<int>(history_ids_.size()), stream_);
    }
    resident_.clear();
    set_current_leaf({});
    if (hdr.cur_pos >= PREFIX_BLOCK_TOKENS) {
        std::lock_guard<std::mutex> lk(prefix_mtx_);
        const int n_blks = hdr.cur_pos / PREFIX_BLOCK_TOKENS;
        std::vector<Hash128> hvec;
        resolve_prefix_hashes_locked(history_ids_.data(), n_blks, hvec);
        for (int b = 0; b < n_blks; ++b) {
            resident_.mark_block(b, hvec[size_t(b)]);
        }
        // Leave prefix_hashed_blocks_ = 0 with the seed hash so capture_prefix_snapshot()
        // captures loaded blocks into the prefix ring.
        if (!hvec.empty()) {
            set_current_leaf(hvec.back());
        }
    }
    committed = true;
    return true;
}

} // namespace nemochonk
} // namespace hf
