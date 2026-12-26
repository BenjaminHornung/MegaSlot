#include "nemochonk_moe_pool.cuh"
#include "env_compat.hpp"
#include "arena_allocator.cuh"
#include "exl3_sm86/mcg_codebook.cuh"
#include "hipblaslt_compat.hpp"
#include "nemochonk_mxfp4_cpu.hpp"
#if defined(NEFON_HAS_OPUS_K1_K2_K3) && NEFON_HAS_OPUS_K1_K2_K3
#include "nemochonk_opus_k1_moe_wmma.cuh"
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#include "win_compat.hpp"
#else
#include <sys/mman.h>
#endif

namespace hf {
namespace nemochonk {

namespace {

inline size_t align256(size_t n) noexcept {
    return (n + 255ULL) & ~255ULL;
}

template <typename Fn>
void parallel_host_for(int n, int max_threads, Fn&& fn) {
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

inline bool parse_bool_env(const char* name, bool default_val) noexcept {
    const char* s = hf::env::get(name);
    if (!s || !s[0]) return default_val;
    if (std::strcmp(s, "0") == 0 || std::strcmp(s, "off") == 0 ||
        std::strcmp(s, "false") == 0 || std::strcmp(s, "FALSE") == 0) {
        return false;
    }
    if (std::strcmp(s, "1") == 0 || std::strcmp(s, "on") == 0 ||
        std::strcmp(s, "true") == 0 || std::strcmp(s, "TRUE") == 0) {
        return true;
    }
    return default_val;
}

inline bool parse_bool_env_dual(const char* primary, const char* alias, bool default_val) noexcept {
    if (const char* s = hf::env::get(primary); s && s[0]) {
        return parse_bool_env(primary, default_val);
    }
    if (alias != nullptr) {
        if (const char* s = hf::env::get(alias); s && s[0]) {
            return parse_bool_env(alias, default_val);
        }
    }
    return default_val;
}

inline bool portable_host_register_readonly(void* ptr, size_t len, const char** err_out = nullptr) noexcept {
#if defined(__HIP_PLATFORM_AMD__)
    const hipError_t rc = hipHostRegister(ptr, len, hipHostRegisterReadOnly);
    if (rc == hipSuccess) return true;
    if (err_out) *err_out = hipGetErrorString(rc);
    (void)hipGetLastError();
    return false;
#else
    const cudaError_t rc = cudaHostRegister(ptr, len, cudaHostRegisterReadOnly);
    if (rc == cudaSuccess) return true;
    if (err_out) *err_out = cudaGetErrorString(rc);
    (void)cudaGetLastError();
    return false;
#endif
}

inline void portable_host_unregister(void* ptr) noexcept {
#if defined(__HIP_PLATFORM_AMD__)
    (void)hipHostUnregister(ptr);
#else
    (void)cudaHostUnregister(ptr);
#endif
}

void apply_s2_redirect_and_tail_skip_batch(
    const int32_t* expert_to_slot,
    const uint32_t* super_mask,
    int M, int K, int E,
    float s2_redirect_thresh,
    float tail_skip_thresh,
    int32_t* topk_ids,
    float* topk_w,
    uint64_t& out_s2_redirects,
    uint64_t& out_tail_skips) noexcept
{
    if (s2_redirect_thresh <= 0.0f && tail_skip_thresh <= 0.0f) return;
    for (int m = 0; m < M; ++m) {
        int hits_m = 0, miss_m = 0;
        int best_hit_k = -1;
        float best_hit_w = -1.0f;
        float max_w = 0.0f;
        int top1_k = -1, top2_k = -1;
        float top1_w = -1.0f, top2_w = -1.0f;
        float hit_sum = 0.0f, total_sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            const int e = topk_ids[m * K + k];
            const float w = topk_w[m * K + k];
            if (e >= 0 && e < E) {
                total_sum += w;
                if (w > max_w) max_w = w;
                if (w > top1_w) {
                    top2_w = top1_w; top2_k = top1_k;
                    top1_w = w;      top1_k = k;
                } else if (w > top2_w) {
                    top2_w = w;      top2_k = k;
                }
                if (expert_to_slot[e] >= 0) {
                    ++hits_m;
                    hit_sum += w;
                    if (best_hit_k < 0 || w > best_hit_w) {
                        best_hit_w = w;
                        best_hit_k = k;
                    }
                } else {
                    ++miss_m;
                }
            }
        }
        if (hits_m >= 4 && miss_m > 0) {
            if (s2_redirect_thresh > 0.0f && best_hit_k >= 0) {
                const float s2_cut = s2_redirect_thresh * max_w;
                for (int k = 0; k < K; ++k) {
                    const int e = topk_ids[m * K + k];
                    const float w = topk_w[m * K + k];
                    if (e >= 0 && e < E && expert_to_slot[e] < 0) {
                        const bool is_top2 = (k == top1_k || k == top2_k);
                        const bool is_super = (e < 512) && (((super_mask[e >> 5] >> (e & 31)) & 1u) != 0u);
                        if (!is_top2 && !is_super && w < s2_cut) {
                            topk_w[m * K + best_hit_k] += w;
                            hit_sum += w;
                            topk_ids[m * K + k] = -1;
                            ++out_s2_redirects;
                        }
                    }
                }
            }
            if (tail_skip_thresh > 0.0f) {
                float kept_sum = hit_sum;
                bool skipped_any = false;
                for (int k = 0; k < K; ++k) {
                    const int e = topk_ids[m * K + k];
                    const float w = topk_w[m * K + k];
                    if (e >= 0 && e < E && expert_to_slot[e] < 0) {
                        const bool is_top2 = (k == top1_k || k == top2_k);
                        const bool is_super = (e < 512) && (((super_mask[e >> 5] >> (e & 31)) & 1u) != 0u);
                        if (!is_top2 && !is_super && w < tail_skip_thresh) {
                            topk_ids[m * K + k] = -1;
                            skipped_any = true;
                            ++out_tail_skips;
                        } else {
                            kept_sum += w;
                        }
                    }
                }
                if (skipped_any && kept_sum > 1e-6f) {
                    const float renorm = total_sum / kept_sum;
                    for (int k = 0; k < K; ++k) {
                        if (topk_ids[m * K + k] >= 0) topk_w[m * K + k] *= renorm;
                    }
                }
            }
        }
    }
}

// ============================================================================
// CG-ASS (Confidence-Gated Asymmetric Speculation) Dead-Lane Sentinel &
// Optional MoE-Spec Expert-Union Cap (Graph-Safe, Zero Allocation, Exact Root)
// ============================================================================
static constexpr int CG_ASS_MOE_SPEC_MAX_E = 1024;
static constexpr int CG_ASS_MOE_SPEC_MASK_WORDS = CG_ASS_MOE_SPEC_MAX_E / 32;

__device__ __forceinline__ void cg_ass_resolve_row_state(
    int m,
    const uint8_t* __restrict__ d_slot_spec_active,
    int rows_per_slot,
    const uint8_t* __restrict__ d_token_active,
    const int32_t* __restrict__ d_row_depth,
    bool& out_active,
    bool& out_is_root,
    bool& out_depth_known)
{
    bool is_root = false;
    bool depth_known = false;
    if (d_row_depth != nullptr) {
        is_root = (d_row_depth[m] == 0);
        depth_known = true;
    } else if (rows_per_slot > 0) {
        is_root = ((m % rows_per_slot) == 0);
        depth_known = true;
    }
    bool active = true;
    if (!is_root) {
        if (d_slot_spec_active != nullptr && rows_per_slot > 0) {
            if (d_slot_spec_active[m / rows_per_slot] == 0u) active = false;
        }
        if (d_token_active != nullptr) {
            if (d_token_active[m] == 0u) active = false;
        }
    }
    out_active = active;
    out_is_root = is_root;
    out_depth_known = depth_known;
}

__device__ __forceinline__ bool cg_ass_bit_test(const uint32_t* mask, int e) {
    return ((mask[e >> 5] >> (e & 31)) & 1u) != 0u;
}

__device__ __forceinline__ void cg_ass_bit_set(uint32_t* mask, int e) {
    mask[e >> 5] |= (1u << (e & 31));
}

__device__ __forceinline__ uint32_t cg_ass_ballot32(bool pred) {
#if defined(__HIP_PLATFORM_AMD__)
    return static_cast<uint32_t>(__ballot(pred) & 0xFFFFFFFFULL);
#else
    return __ballot_sync(0xFFFFFFFFu, pred);
#endif
}

// Mode A fastpath (lossless exact routing on all active rows; dead lanes -> -1 / 0.0f).
// Single Wave32/Warp32 CTA: zero LDS, zero barriers, zero atomics, zero global weight reads.
__global__ __launch_bounds__(32)
void nemochonk_cg_ass_dead_lane_mask_kernel(
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int M,
    int K,
    const uint8_t* __restrict__ d_slot_spec_active,
    int rows_per_slot,
    const uint8_t* __restrict__ d_token_active,
    const int32_t* __restrict__ d_row_depth,
    int32_t* __restrict__ d_out_active_rows)
{
    const int lane = threadIdx.x;
    int active_cnt = 0;
    for (int m0 = 0; m0 < M; m0 += 32) {
        const int m = m0 + lane;
        bool active = false;
        if (m < M) {
            bool is_root = false;
            bool depth_known = false;
            cg_ass_resolve_row_state(
                m, d_slot_spec_active, rows_per_slot, d_token_active, d_row_depth,
                active, is_root, depth_known);
            (void)is_root;
            (void)depth_known;
            if (!active) {
                const int row_base = m * K;
                for (int k = 0; k < K; ++k) {
                    topk_ids[row_base + k] = -1;
                    topk_weights[row_base + k] = 0.0f;
                }
            }
        }
        if (d_out_active_rows != nullptr) {
            active_cnt += __popc(cg_ass_ballot32(active));
        }
    }
    if (d_out_active_rows != nullptr && lane == 0) {
        *d_out_active_rows = active_cnt;
    }
}

// Mode B: CG-ASS dead-lane sentinel + deterministic per-layer MoE-Spec expert-union cap.
// Root / depth == 0 rows (and rows with unknown depth) are NEVER modified (0-ULP bit-exact).
// Live draft rows (depth >= 1) keep all U_root experts plus up to max(0, cap - |U_root|)
// highest-aggregate-weight draft experts, with Trap-T1 exact renormalization on survivors.
__global__ __launch_bounds__(128)
void nemochonk_cg_ass_moe_spec_union_cap_kernel(
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int M,
    int K,
    int E,
    const uint8_t* __restrict__ d_slot_spec_active,
    int rows_per_slot,
    const uint8_t* __restrict__ d_token_active,
    const int32_t* __restrict__ d_row_depth,
    int max_union_experts,
    int32_t* __restrict__ d_out_active_rows)
{
    __shared__ uint32_t s_root_mask[CG_ASS_MOE_SPEC_MASK_WORDS];
    __shared__ uint32_t s_allow_mask[CG_ASS_MOE_SPEC_MASK_WORDS];
    __shared__ float    s_draft_score[CG_ASS_MOE_SPEC_MAX_E];
    __shared__ int32_t  s_active_rows;
    __shared__ int32_t  s_root_uniq;
    __shared__ float    s_warp_val[4];
    __shared__ int32_t  s_warp_idx[4];
    __shared__ float    s_best_v;
    __shared__ int32_t  s_best_e;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid < CG_ASS_MOE_SPEC_MASK_WORDS) {
        s_root_mask[tid]  = 0u;
        s_allow_mask[tid] = 0u;
    }
    if (max_union_experts > 0) {
        for (int e = tid; e < E; e += 128) {
            s_draft_score[e] = 0.0f;
        }
    }
    if (tid == 0) {
        s_active_rows = 0;
        s_root_uniq = 0;
    }
    __syncthreads();

    // Canonical sequential pass by thread 0 guarantees 100% deterministic float accumulation
    // across all M * K <= 256 pairs (zero atomic nondeterminism).
    if (tid == 0) {
        int active_cnt = 0;
        for (int m = 0; m < M; ++m) {
            bool active = false;
            bool is_root = false;
            bool depth_known = false;
            cg_ass_resolve_row_state(
                m, d_slot_spec_active, rows_per_slot, d_token_active, d_row_depth,
                active, is_root, depth_known);
            const int row_base = m * K;
            if (!active) {
                for (int k = 0; k < K; ++k) {
                    topk_ids[row_base + k] = -1;
                    topk_weights[row_base + k] = 0.0f;
                }
                continue;
            }
            ++active_cnt;
            if (is_root || !depth_known) {
                for (int k = 0; k < K; ++k) {
                    const int e = topk_ids[row_base + k];
                    if (e >= 0 && e < E) {
                        cg_ass_bit_set(s_root_mask, e);
                    }
                }
            } else if (max_union_experts > 0) {
                for (int k = 0; k < K; ++k) {
                    const int e = topk_ids[row_base + k];
                    if (e >= 0 && e < E) {
                        const float w = topk_weights[row_base + k];
                        if (isfinite(w) && w > 0.0f) {
                            s_draft_score[e] += w;
                        }
                    }
                }
            }
        }
        s_active_rows = active_cnt;
    }
    __syncthreads();

    if (warp == 0) {
        uint32_t rm = s_root_mask[lane];
        s_allow_mask[lane] = rm;
        int cnt = __popc(rm);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            cnt += __shfl_xor_sync(0xFFFFFFFFu, cnt, off);
        }
        if (lane == 0) {
            s_root_uniq = cnt;
            if (d_out_active_rows != nullptr) {
                *d_out_active_rows = s_active_rows;
            }
        }
    }
    __syncthreads();

    const int extra_budget = max_union_experts - s_root_uniq;
    for (int pick = 0; pick < extra_budget; ++pick) {
        float best_v = 0.0f;
        int best_e = -1;
        for (int e = tid; e < E; e += 128) {
            if (cg_ass_bit_test(s_allow_mask, e)) continue;
            const float v = s_draft_score[e];
            if (v > best_v || (v == best_v && v > 0.0f && (best_e < 0 || e < best_e))) {
                best_v = v;
                best_e = e;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            const int   oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
            if (ov > best_v || (ov == best_v && ov > 0.0f && oe >= 0 && (best_e < 0 || oe < best_e))) {
                best_v = ov;
                best_e = oe;
            }
        }
        if (lane == 0) {
            s_warp_val[warp] = best_v;
            s_warp_idx[warp] = best_e;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = 0.0f;
            int ge = -1;
            for (int w = 0; w < 4; ++w) {
                const float wv = s_warp_val[w];
                const int   we = s_warp_idx[w];
                if (wv > gv || (wv == gv && wv > 0.0f && we >= 0 && (ge < 0 || we < ge))) {
                    gv = wv;
                    ge = we;
                }
            }
            s_best_v = gv;
            s_best_e = ge;
            if (gv > 0.0f && ge >= 0) {
                cg_ass_bit_set(s_allow_mask, ge);
            }
        }
        __syncthreads();
        if (s_best_v <= 0.0f || s_best_e < 0) break;
    }

    // Filter live draft rows against s_allow_mask and renormalize surviving weights (Trap T1).
    for (int m = tid; m < M; m += 128) {
        bool active = false;
        bool is_root = false;
        bool depth_known = false;
        cg_ass_resolve_row_state(
            m, d_slot_spec_active, rows_per_slot, d_token_active, d_row_depth,
            active, is_root, depth_known);
        if (!active || is_root || !depth_known) continue;

        const int row_base = m * K;
        float orig_sum = 0.0f;
        float kept_sum = 0.0f;
        bool dropped_any = false;
        for (int k = 0; k < K; ++k) {
            const int e = topk_ids[row_base + k];
            const float w = topk_weights[row_base + k];
            if (e >= 0 && e < E) {
                orig_sum += w;
                if (cg_ass_bit_test(s_allow_mask, e)) {
                    kept_sum += w;
                } else {
                    dropped_any = true;
                    topk_ids[row_base + k] = -1;
                    topk_weights[row_base + k] = 0.0f;
                }
            } else {
                topk_ids[row_base + k] = -1;
                topk_weights[row_base + k] = 0.0f;
            }
        }
        if (dropped_any) {
            if (kept_sum > 1e-6f && isfinite(orig_sum)) {
                const float renorm = orig_sum / kept_sum;
                for (int k = 0; k < K; ++k) {
                    if (topk_ids[row_base + k] >= 0) {
                        topk_weights[row_base + k] *= renorm;
                    }
                }
            } else {
                for (int k = 0; k < K; ++k) {
                    topk_ids[row_base + k] = -1;
                    topk_weights[row_base + k] = 0.0f;
                }
            }
        }
    }
}

int build_batch_miss_map(
    const int32_t* expert_to_slot,
    int M, int K, int E,
    const int32_t* topk_ids,
    const float* topk_w,
    std::vector<int>& counts,
    std::vector<int>& offsets,
    std::vector<int32_t>& all_tok_idx,
    std::vector<float>& all_tok_w,
    std::vector<int>& hits,
    std::vector<int>& misses)
{
    counts.assign(size_t(E), 0);
    offsets.assign(size_t(E), 0);
    std::vector<int> cursors(size_t(E), 0);

    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            const int e = topk_ids[m * K + k];
            if (e >= 0 && e < E) ++counts[e];
        }
    }
    int total_pairs = 0;
    for (int e = 0; e < E; ++e) {
        offsets[e] = total_pairs;
        cursors[e] = total_pairs;
        total_pairs += counts[e];
    }
    if (total_pairs == 0) {
        all_tok_idx.clear();
        all_tok_w.clear();
        hits.clear();
        misses.clear();
        return 0;
    }

    all_tok_idx.resize(static_cast<size_t>(total_pairs));
    all_tok_w.resize(static_cast<size_t>(total_pairs));
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            const int e = topk_ids[m * K + k];
            if (e >= 0 && e < E) {
                const int pos = cursors[e]++;
                all_tok_idx[pos] = m;
                all_tok_w[pos] = topk_w[m * K + k];
            }
        }
    }

    hits.clear();
    misses.clear();
    hits.reserve(size_t(std::min(E, total_pairs)));
    misses.reserve(size_t(std::min(E, total_pairs)));
    for (int e = 0; e < E; ++e) {
        if (counts[e] == 0) continue;
        if (expert_to_slot[e] >= 0) hits.push_back(e);
        else misses.push_back(e);
    }
    return total_pairs;
}

void partition_verify_misses_readonly(
    int num_vram_slots,
    const int32_t* slot_to_expert,
    const uint16_t* ram_miss_hits,
    int num_hits,
    const std::vector<int>& misses,
    std::vector<int>& promote_misses,
    std::vector<int>& cpu_misses)
{
    int empty_slots = 0;
    for (int s = 0; s < num_vram_slots; ++s) {
        if (slot_to_expert[s] < 0) ++empty_slots;
    }

    constexpr int MAX_VERIFY_PROMOTE = 4;
    const int max_safe_prom = std::max(0, std::min(MAX_VERIFY_PROMOTE, num_vram_slots - num_hits));
    const int empty_prom_cap = std::min(empty_slots, max_safe_prom);
    const int hot_prom_cap = (empty_slots == 0) ? max_safe_prom : empty_prom_cap;

    cpu_misses.clear();
    promote_misses.clear();
    cpu_misses.reserve(misses.size());
    promote_misses.reserve(size_t(hot_prom_cap));

    for (int e : misses) {
        const uint16_t mh = static_cast<uint16_t>(ram_miss_hits[e] + 1u);
        const bool can_prom_empty = (int(promote_misses.size()) < empty_prom_cap);
        const bool can_prom_hot = (empty_slots == 0 && mh >= 4 && int(promote_misses.size()) < hot_prom_cap);
        if (can_prom_empty || can_prom_hot) {
            promote_misses.push_back(e);
        } else {
            cpu_misses.push_back(e);
        }
    }
}

inline bool allow_thp_env() noexcept {
    const char* s = hf::env::get("NEFON_ALLOW_THP");
    return (s != nullptr && std::strcmp(s, "1") == 0);
}

inline void advise_region_nohugepage(const void* ptr, size_t len) noexcept {
#if defined(__linux__) && defined(MADV_NOHUGEPAGE)
    if (!ptr || len == 0 || allow_thp_env()) return;
    const uintptr_t a = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t al = a & ~uintptr_t(4095);
    (void)madvise(reinterpret_cast<void*>(al), len + size_t(a - al), MADV_NOHUGEPAGE);
#else
    (void)ptr;
    (void)len;
#endif
}

inline void cpu_relax_pause() noexcept {
#if defined(__x86_64__) && !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    __builtin_ia32_pause();
#endif
}

struct ActiveScope {
    std::atomic<int>& count;
    explicit ActiveScope(std::atomic<int>& c) noexcept : count(c) {
        count.fetch_add(1, std::memory_order_relaxed);
    }
    ~ActiveScope() {
        count.fetch_sub(1, std::memory_order_relaxed);
    }
};

inline void advise_region_willneed(const void* ptr, size_t len) noexcept {
    if (!ptr || len == 0) return;
    const uintptr_t a = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t al = a & ~uintptr_t(4095);
    (void)madvise(reinterpret_cast<void*>(al), len + size_t(a - al), MADV_WILLNEED);
}

inline void advise_expert_willneed(
    const uint8_t* w1_q, size_t w1_qb,
    const uint8_t* w1_s, size_t w1_sb,
    const uint8_t* w2_q, size_t w2_qb,
    const uint8_t* w2_s, size_t w2_sb) noexcept
{
    advise_region_willneed(w1_q, w1_qb);
    advise_region_willneed(w1_s, w1_sb);
    advise_region_willneed(w2_q, w2_qb);
    advise_region_willneed(w2_s, w2_sb);
}

size_t detect_available_ram_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (::GlobalMemoryStatusEx(&ms) && ms.ullAvailPhys > 0) {
        return static_cast<size_t>(ms.ullAvailPhys);
    }
    return 16ULL << 30;
#else
    std::ifstream f("/proc/meminfo");
    std::string key;
    size_t kb = 0;
    std::string unit;
    while (f >> key >> kb >> unit) {
        if (key == "MemAvailable:") return kb * 1024ULL;
    }
    return 16ULL << 30;
#endif
}

struct MoeM1RouteResDev {
    int32_t hit_k;
    int32_t miss_k;
    int32_t hit_slots[16];
    int32_t hit_ids[16];
    int32_t miss_ids[16];
    float   miss_w[16];
    int32_t s2_redirects;
    int32_t tail_skips;
};

struct SlotUpdateDev {
    int32_t old_e;
    int32_t new_e;
    int32_t slot;
};

__global__ void nemochonk_moe_m1_resolve_slots_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const int32_t* __restrict__ expert_to_slot,
    const uint32_t* __restrict__ super_expert_mask,
    const uint8_t* vram_base,
    size_t packed_bytes,
    size_t off_w1_q, size_t off_w1_s, size_t off_w2_q, size_t off_w2_s,
    int K, int E, float tail_skip_thresh, float s2_redirect_thresh,
    Mxfp4MoeM1Desc* __restrict__ hit_desc,
    MoeM1RouteResDev* __restrict__ res)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    const int eff_k = (K < 16) ? K : 16;
    float max_w = 0.0f;
    int top1_k = -1, top2_k = -1;
    float top1_w = -1.0f, top2_w = -1.0f;
    for (int k = 0; k < eff_k; ++k) {
        const int e = topk_ids[k];
        if (e < 0 || e >= E) continue;
        const float w = topk_w[k];
        if (w > max_w) max_w = w;
        if (w > top1_w) {
            top2_w = top1_w; top2_k = top1_k;
            top1_w = w;      top1_k = k;
        } else if (w > top2_w) {
            top2_w = w;      top2_k = k;
        }
    }

    int hit_k = 0, miss_k = 0;
    int32_t h_slots[16], h_ids[16], m_ids[16];
    float h_w[16], m_w[16];
    bool m_prot[16];
    float hit_w_sum = 0.0f, miss_w_sum = 0.0f;
    int best_hit_idx = 0;

    for (int k = 0; k < eff_k; ++k) {
        const int e = topk_ids[k];
        const float w = topk_w[k];
        const int s = (e >= 0 && e < E) ? expert_to_slot[e] : -1;
        if (s >= 0) {
            h_slots[hit_k] = s;
            h_ids[hit_k] = e;
            h_w[hit_k] = w;
            if (hit_k == 0 || w > h_w[best_hit_idx]) {
                best_hit_idx = hit_k;
            }
            hit_w_sum += w;
            ++hit_k;
        } else if (e >= 0 && e < E) {
            const bool is_top2 = (k == top1_k || k == top2_k);
            const bool is_super = (super_expert_mask != nullptr && e < 512)
                ? (((super_expert_mask[e >> 5] >> (e & 31)) & 1u) != 0u)
                : false;
            m_ids[miss_k] = e;
            m_w[miss_k] = w;
            m_prot[miss_k] = (is_top2 || is_super);
            miss_w_sum += w;
            ++miss_k;
        }
    }

    int32_t redirected_cnt = 0;
    if (s2_redirect_thresh > 0.0f && hit_k >= 4 && miss_k > 0) {
        const float s2_cut = s2_redirect_thresh * max_w;
        int kept_m = 0;
        for (int i = 0; i < miss_k; ++i) {
            if (!m_prot[i] && m_w[i] < s2_cut) {
                h_w[best_hit_idx] += m_w[i];
                hit_w_sum += m_w[i];
                miss_w_sum -= m_w[i];
                ++redirected_cnt;
            } else {
                m_ids[kept_m] = m_ids[i];
                m_w[kept_m] = m_w[i];
                m_prot[kept_m] = m_prot[i];
                ++kept_m;
            }
        }
        miss_k = kept_m;
    }

    int32_t skipped_cnt = 0;
    float renorm = 1.0f;
    if (tail_skip_thresh > 0.0f && miss_k > 0 && hit_k >= 4) {
        int kept_m = 0;
        float kept_w_sum = hit_w_sum;
        for (int i = 0; i < miss_k; ++i) {
            if (!m_prot[i] && m_w[i] < tail_skip_thresh) {
                ++skipped_cnt;
            } else {
                m_ids[kept_m] = m_ids[i];
                m_w[kept_m] = m_w[i];
                m_prot[kept_m] = m_prot[i];
                kept_w_sum += m_w[i];
                ++kept_m;
            }
        }
        if (skipped_cnt > 0 && kept_w_sum > 1e-6f) {
            renorm = (hit_w_sum + miss_w_sum) / kept_w_sum;
            miss_k = kept_m;
        }
    }

    res->hit_k = hit_k;
    res->miss_k = miss_k;
    res->s2_redirects = redirected_cnt;
    res->tail_skips = skipped_cnt;
    for (int i = 0; i < hit_k; ++i) {
        const uint8_t* base = vram_base + size_t(h_slots[i]) * packed_bytes;
        hit_desc->w1_q[i] = base + off_w1_q;
        hit_desc->w1_s[i] = base + off_w1_s;
        hit_desc->w2_q[i] = base + off_w2_q;
        hit_desc->w2_s[i] = base + off_w2_s;
        hit_desc->w[i] = h_w[i] * renorm;
        res->hit_slots[i] = h_slots[i];
        res->hit_ids[i] = h_ids[i];
    }
    for (int i = 0; i < miss_k; ++i) {
        res->miss_ids[i] = m_ids[i];
        res->miss_w[i] = m_w[i] * renorm;
    }
}

__global__ void nemochonk_moe_add_f32_m1_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int L)
{
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < L) dst[d] += src[d];
}

__global__ void nemochonk_moe_update_slot_map_kernel(
    int32_t* __restrict__ expert_to_slot,
    const SlotUpdateDev* __restrict__ updates,
    int count, int E)
{
    if (threadIdx.x != 0) return;
    for (int i = 0; i < count; ++i) {
        const int oe = updates[i].old_e;
        const int ne = updates[i].new_e;
        if (oe >= 0 && oe < E) expert_to_slot[oe] = -1;
        if (ne >= 0 && ne < E) expert_to_slot[ne] = updates[i].slot;
    }
}

__global__ void nemochonk_moe_update_slot_map_1_kernel(
    int32_t* __restrict__ expert_to_slot,
    int32_t old_e,
    int32_t new_e,
    int32_t slot,
    int E)
{
    if (threadIdx.x != 0) return;
    if (old_e >= 0 && old_e < E) expert_to_slot[old_e] = -1;
    if (new_e >= 0 && new_e < E) expert_to_slot[new_e] = slot;
}

__global__ __launch_bounds__(256)
void clamped_relu2_f32_to_f16_kernel(
    const float* __restrict__ src,
    half* __restrict__ dst,
    size_t n,
    float clamp_scale)
{
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = __float2half_rn(nemochonk_clamped_relu2(src[i], clamp_scale));
}

__global__ __launch_bounds__(256)
void weighted_add_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    float weight,
    int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = fmaf(weight, src[i], dst[i]);
    }
}

__global__ __launch_bounds__(256)
void nc_exl3_gather_u16_vecs_kernel(
    const uint16_t* const* __restrict__ src_ptrs, // [num_vecs]
    uint16_t* __restrict__ dst_packed,            // [num_vecs, vec_elems]
    int vec_elems)
{
    const int v = blockIdx.x;
    const uint16_t* __restrict__ src = src_ptrs[v];
    if (src == nullptr) return;
    uint16_t* __restrict__ dst = dst_packed + static_cast<size_t>(v) * static_cast<size_t>(vec_elems);
    if ((vec_elems & 7) == 0 &&
        ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u) {
        const int n_u4 = vec_elems >> 3;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (int i = threadIdx.x; i < n_u4; i += 256) {
            d4[i] = __ldg(s4 + i);
        }
    } else {
        for (int i = threadIdx.x; i < vec_elems; i += 256) {
            dst[i] = src[i];
        }
    }
}

__global__ __launch_bounds__(256)
void gather_f32_to_f16_rows_kernel(
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ tok_idx,
    half* __restrict__ dst_f16,
    int cnt,
    int L)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(cnt) * size_t(L);
    if (idx >= total) return;
    const int r = static_cast<int>(idx / size_t(L));
    const int d = static_cast<int>(idx - size_t(r) * size_t(L));
    const int m = tok_idx[r];
    dst_f16[idx] = __float2half_rn(x_f32[size_t(m) * size_t(L) + size_t(d)]);
}

__global__ __launch_bounds__(256)
void scatter_weighted_add_f32_rows_kernel(
    const float* __restrict__ y_e_f32,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ tok_w,
    float* __restrict__ y_out_f32,
    int cnt,
    int L)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(cnt) * size_t(L);
    if (idx >= total) return;
    const int r = static_cast<int>(idx / size_t(L));
    const int d = static_cast<int>(idx - size_t(r) * size_t(L));
    const int m = tok_idx[r];
    const float w = tok_w[r];
    atomicAdd(&y_out_f32[size_t(m) * size_t(L) + size_t(d)], w * y_e_f32[idx]);
}

// ============================================================================
// Portable CUDA+HIP GPU-Indexed Mixed-BPW EXL3-v5 MoE Kernels (Zero Host Syncs,
// Zero Atomics, 100% Graph-Capturable across M=1 decode & M=2..17 verify)
// ============================================================================

static constexpr int EXL3_GRP_MAX_PAIRS = 272; // covers M <= 17, K <= 16
static constexpr int EXL3_GRP_MAX_M     = 8;   // keep grouped tile size at 8 to preserve occupancy
static constexpr int EXL3_PF_TILE_M     = 64;  // WMMA/MMA grouped prefill tile size (up to 64 tokens/tile = 4x16 WMMA!)
static constexpr int EXL3_PF_TILE_M_128 = 128; // Shared-LDS DB WMMA grouped prefill tile size (up to 128 tokens/tile = 8x16 WMMA!)
static constexpr int EXL3_PF_FUSED_TILE_M = 32; // Fused W1->W2 grouped prefill tile size (up to 32 tokens/tile = 2x16 WMMA!)
static constexpr int EXL3_PF_MAX_GRP_PAIRS = 8448; // Expert-tile group pair cap: 5 balanced groups @ tp=40960, 77 MiB @ L=768,FF=4096 (inside 96 MiB MALL)
static constexpr int EXL3_PF_MALL_CAP_PAIRS = 4096; // W29-10 opt-in MALL-pinned micro-group cap: <= 32 MiB a1_rot @ FF=4096 (33.3% of 96 MiB MALL)
static constexpr size_t EXL3_PF_MALL_A1_ROT_CAP_BYTES = 32ULL << 20;
static_assert(EXL3_PF_MALL_CAP_PAIRS < EXL3_PF_MAX_GRP_PAIRS,
              "MALL-pinned group cap must never exceed legacy group cap");
static_assert(static_cast<size_t>(EXL3_PF_MALL_CAP_PAIRS) * 4096ULL * sizeof(half) == EXL3_PF_MALL_A1_ROT_CAP_BYTES,
              "4096 pairs x FF=4096 FP16 must equal 32 MiB a1_rot");
static constexpr int EXL3_PF_BUCKETS = 3;            // tile size buckets per group: BM = 64, 128, 256
static constexpr int EXL3_PF_HOT_MIN_PAIRS = 129;     // min pairs of a BM=256 tile (NEFON_EXL3_MOE_PF_BM256=1; override NEFON_EXL3_MOE_PF_HOT_MIN_PAIRS)
static constexpr int EXL3_PREFILL_LDS_MAX_E = 1024;
static constexpr size_t EXL3_GRP_PLAN_BYTES = 16384ULL; // 256-aligned prefix carved from d_exl3_ws_

struct Exl3GroupPlanDev {
    int32_t num_uniq;
    int32_t num_uniq1;
    int32_t num_uniq_m;
    int32_t pad0;
    int32_t uniq_e[EXL3_GRP_MAX_PAIRS];
    int32_t uniq_cnt[EXL3_GRP_MAX_PAIRS];
    int32_t uniq_pairs[EXL3_GRP_MAX_PAIRS][EXL3_GRP_MAX_M];
    // Two-bucket split arrays (fits inside 16384 B: 10896 + 1088 + 1088 + 544 = 13616 B)
    int32_t uniq1_e[EXL3_GRP_MAX_PAIRS];
    int32_t uniq1_pair[EXL3_GRP_MAX_PAIRS];
    int32_t uniq_m_idx[EXL3_GRP_MAX_PAIRS / 2];
};
static_assert(sizeof(Exl3GroupPlanDev) <= EXL3_GRP_PLAN_BYTES,
              "Exl3GroupPlanDev must fit inside EXL3_GRP_PLAN_BYTES");

// Lightweight view shared by M=2..17 (Exl3GroupPlanDev) and M>17 (tiled prefill plan).
struct Exl3GroupPlanView {
    const int32_t* num_uniq;
    const int32_t* uniq_e;
    const int32_t* uniq_cnt;
    const int32_t* uniq_pairs; // [max_tiles, TILE_M] row-major
    const int32_t* uniq_base;  // [max_tiles] exclusive prefix sum of uniq_cnt (for compact tile-blocked layout)
    const int32_t* uniq_idx = nullptr; // optional indirection table for bucketed launches (uniq_m / nm1 / nm2 / nm34)
    const int32_t* uniq_start = nullptr; // optional device-resident starting global tile index for contiguous tile groups
};

// Pointers read out of Exl3MoeExpertDev have no known address space, so LLVM emits flat_load for
// them. Flat loads also count in lgkmcnt, which makes LDS reads (staged activations, WMMA inputs)
// wait for the weight fetches. Expert data is always global memory; say so and get global_load.
template <typename T>
__device__ __forceinline__ const T* nc_exl3_as_global(const T* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    // Via an integer: LLVM folds a direct flat -> global -> flat cast pair away again.
    using GlobalPtr = const __attribute__((address_space(1))) T*;
    return (const T*)(GlobalPtr)reinterpret_cast<uintptr_t>(p);
#else
    return p;
#endif
}

// hf::ld_weight for 32-bit trellis words that performs the access itself through a global pointer,
// so the load cannot degrade to flat_load even if the caller's pointer lost its address space.
template <bool NT>
__device__ __forceinline__ uint32_t nc_exl3_ld_weight_global(const uint32_t* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    const auto* g = (const __attribute__((address_space(1))) uint32_t*)p;
    if constexpr (NT) {
        return __builtin_nontemporal_load(g);
    } else {
        return *g;
    }
#else
    return hf::ld_weight<NT>(p);
#endif
}

__device__ __forceinline__ float nc_exl3_dot2_f16_acc(uint32_t u, uint32_t v, float acc) {
#if defined(__HIP_PLATFORM_AMD__)
    return hf::dot2_f16_acc(u, v, acc);
#else
    const float2 fu = __half22float2(*reinterpret_cast<const half2*>(&u));
    const float2 fv = __half22float2(*reinterpret_cast<const half2*>(&v));
    return fmaf(fu.x, fv.x, fmaf(fu.y, fv.y, acc));
#endif
}

__device__ __forceinline__ uint32_t nc_warp_ballot32(bool pred) {
#if defined(__HIP_PLATFORM_AMD__)
    return static_cast<uint32_t>(__ballot(pred) & 0xFFFFFFFFULL);
#else
    return __ballot_sync(0xFFFFFFFFu, pred);
#endif
}

// ============================================================================
// Portable CUDA+HIP Deterministic Last-CTA Epilogue & A1 LDS Staging Helpers
// (Mirrors proven pattern in exl3_sm86/moe_trellis_verify.cu; zero atomics on y_out!)
// ============================================================================
static constexpr int EXL3_W2_DONE_STRIDE = 32; // 128 B/counter -> zero L2 false sharing

__device__ __forceinline__ void nc_exl3_epilogue_acquire_fence() {
#if defined(__HIP_PLATFORM_AMD__)
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
#else
    __threadfence();
#endif
}

__device__ __forceinline__ float4 nc_exl3_ld_coh_f32x4(const float* p) {
#if defined(__HIP_PLATFORM_AMD__)
    return *reinterpret_cast<const float4*>(p);
#elif defined(__CUDA_ARCH__)
    float4 r;
    r.x = __ldcg(p + 0);
    r.y = __ldcg(p + 1);
    r.z = __ldcg(p + 2);
    r.w = __ldcg(p + 3);
    return r;
#else
    return *reinterpret_cast<const float4*>(p);
#endif
}

__device__ __forceinline__ void nc_exl3_lds_sync() {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ int nc_exl3_splitk_arrive_last_n(
    uint32_t* done_slot, int total_arrivals, int n_arr)
{
    if (n_arr <= 0) return 0;
    if (total_arrivals <= n_arr) return 1;
#if defined(__HIP_PLATFORM_AMD__)
    const unsigned int old = __scoped_atomic_fetch_add(
        done_slot, static_cast<unsigned int>(n_arr), __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
    const int is_last = (old + static_cast<unsigned int>(n_arr) == static_cast<unsigned int>(total_arrivals)) ? 1 : 0;
    if (is_last) {
        __scoped_atomic_store_n(done_slot, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    return is_last;
#else
    __threadfence();
    const unsigned int old = atomicAdd(done_slot, static_cast<unsigned int>(n_arr));
    const int is_last = (old + static_cast<unsigned int>(n_arr) == static_cast<unsigned int>(total_arrivals)) ? 1 : 0;
    if (is_last) {
        *done_slot = 0u;
    }
    return is_last;
#endif
}

__device__ __forceinline__ int nc_exl3_splitk_arrive_last(
    uint32_t* done_slot, int total_arrivals)
{
    return nc_exl3_splitk_arrive_last_n(done_slot, total_arrivals, 1);
}

// Cooperatively stage cnt rows of a1_rot[pair_ids[m]][k_start*16 .. k_end*16-1] into LDS.
// Requires 128 threads/CTA, slice_u32 = (k_end-k_start)*8 (multiple of 8), row_u32 multiple of 4.
__device__ __forceinline__ void nc_exl3_stage_a1_lds(
    uint32_t* __restrict__ s_a1_u32,
    const uint32_t* __restrict__ a1_u32,
    const int32_t* pair_ids,
    int cnt,
    int row_u32,
    int k_start_u32,
    int slice_u32)
{
    const int slice_u4 = slice_u32 >> 2;
    const int tid = threadIdx.x;
    for (int m = 0; m < cnt; ++m) {
        const uint4* g_u4 = reinterpret_cast<const uint4*>(
            a1_u32 + static_cast<size_t>(pair_ids[m]) * static_cast<size_t>(row_u32) + k_start_u32);
        uint4* dst_u4 = reinterpret_cast<uint4*>(s_a1_u32 + m * slice_u32);
        for (int c = tid; c < slice_u4; c += 128) {
            dst_u4[c] = __ldg(g_u4 + c);
        }
    }
}

// Exact bit-compatible W2 split-K reduce body executed by the single winning last CTA (4 warps).
// Preserves the exact 8-slot reduction tree of nemochonk_exl3_moe_w2_reduce_kernel.
__device__ __forceinline__ void nc_exl3_w2_reduce_body(
    float s_acc[8][128],
    const float* __restrict__ partials,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const Exl3MoeExpertDev* __restrict__ experts,
    float* __restrict__ y_out_f32,
    int nb, int L, int M, int K, int E, int k_grid,
    bool add_to_y)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int loc  = lane << 2;
    const int col  = (nb << 7) + loc;
    const int total_pairs = M * K;
    const size_t stride_kp = static_cast<size_t>(total_pairs) * static_cast<size_t>(L);
    const int active = min(8, K);

    for (int m = 0; m < M; ++m) {
        for (int slot = warp; slot < active; slot += 4) {
            float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
            for (int ks = slot; ks < K; ks += 8) {
                const int pair = m * K + ks;
                const int e    = topk_ids[pair];
                if (e < 0 || e >= E) continue;
                const Exl3MoeExpertDev& ex = experts[e];
                if (!ex.w2_trellis || !ex.w2_svh) continue;
                const float wt = topk_w[pair];

                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                const float* pp = partials + static_cast<size_t>(pair) * static_cast<size_t>(L) + col;
                if (k_grid == 8) {
                    const float4 f0 = nc_exl3_ld_coh_f32x4(pp + 0 * stride_kp);
                    const float4 f1 = nc_exl3_ld_coh_f32x4(pp + 1 * stride_kp);
                    const float4 f2 = nc_exl3_ld_coh_f32x4(pp + 2 * stride_kp);
                    const float4 f3 = nc_exl3_ld_coh_f32x4(pp + 3 * stride_kp);
                    const float4 f4 = nc_exl3_ld_coh_f32x4(pp + 4 * stride_kp);
                    const float4 f5 = nc_exl3_ld_coh_f32x4(pp + 5 * stride_kp);
                    const float4 f6 = nc_exl3_ld_coh_f32x4(pp + 6 * stride_kp);
                    const float4 f7 = nc_exl3_ld_coh_f32x4(pp + 7 * stride_kp);
                    v0 = ((f0.x + f1.x) + (f2.x + f3.x)) + ((f4.x + f5.x) + (f6.x + f7.x));
                    v1 = ((f0.y + f1.y) + (f2.y + f3.y)) + ((f4.y + f5.y) + (f6.y + f7.y));
                    v2 = ((f0.z + f1.z) + (f2.z + f3.z)) + ((f4.z + f5.z) + (f6.z + f7.z));
                    v3 = ((f0.w + f1.w) + (f2.w + f3.w)) + ((f4.w + f5.w) + (f6.w + f7.w));
                } else if (k_grid == 4) {
                    const float4 f0 = nc_exl3_ld_coh_f32x4(pp + 0 * stride_kp);
                    const float4 f1 = nc_exl3_ld_coh_f32x4(pp + 1 * stride_kp);
                    const float4 f2 = nc_exl3_ld_coh_f32x4(pp + 2 * stride_kp);
                    const float4 f3 = nc_exl3_ld_coh_f32x4(pp + 3 * stride_kp);
                    v0 = (f0.x + f1.x) + (f2.x + f3.x);
                    v1 = (f0.y + f1.y) + (f2.y + f3.y);
                    v2 = (f0.z + f1.z) + (f2.z + f3.z);
                    v3 = (f0.w + f1.w) + (f2.w + f3.w);
                } else {
                    for (int kp = 0; kp < k_grid; ++kp) {
                        const float4 f = nc_exl3_ld_coh_f32x4(pp + static_cast<size_t>(kp) * stride_kp);
                        v0 += f.x; v1 += f.y; v2 += f.z; v3 += f.w;
                    }
                }
                hf::wht128_warp_f32(v0, v1, v2, v3, lane);

                const uint2 sv = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w2_svh + col));
                const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
                const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
                sum0 = fmaf(v0 * __low2float(s0),  wt, sum0);
                sum1 = fmaf(v1 * __high2float(s0), wt, sum1);
                sum2 = fmaf(v2 * __low2float(s1),  wt, sum2);
                sum3 = fmaf(v3 * __high2float(s1), wt, sum3);
            }
            *reinterpret_cast<float4*>(&s_acc[slot][loc]) = make_float4(sum0, sum1, sum2, sum3);
        }
        __syncthreads();

        if (warp == 0) {
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            for (int w = 0; w < active; ++w) {
                const float4 f = *reinterpret_cast<const float4*>(&s_acc[w][loc]);
                t0 += f.x; t1 += f.y; t2 += f.z; t3 += f.w;
            }
            float* dst = y_out_f32 + static_cast<size_t>(m) * static_cast<size_t>(L) + col;
            if (add_to_y) {
                const float4 prev = *reinterpret_cast<const float4*>(dst);
                *reinterpret_cast<float4*>(dst) = make_float4(prev.x + t0, prev.y + t1, prev.z + t2, prev.w + t3);
            } else {
                *reinterpret_cast<float4*>(dst) = make_float4(t0, t1, t2, t3);
            }
        }
        if (m + 1 < M) {
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void nc_exl3_w2_fused_epilogue_sacc_n(
    float s_acc[8][128],
    const float* __restrict__ partials,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const Exl3MoeExpertDev* __restrict__ experts,
    float* __restrict__ y_out_f32,
    uint32_t* __restrict__ done_counters,
    int nb, int total_arrivals, int n_arr, int L, int M, int K, int E, int k_grid,
    bool add_to_y)
{
    __syncthreads();
    __shared__ int s_is_last;
    if (threadIdx.x == 0) {
        s_is_last = nc_exl3_splitk_arrive_last_n(
            done_counters + static_cast<size_t>(nb) * static_cast<size_t>(EXL3_W2_DONE_STRIDE),
            total_arrivals, n_arr);
    }
    nc_exl3_lds_sync();
    if (!s_is_last) return;
    nc_exl3_epilogue_acquire_fence();
    nc_exl3_w2_reduce_body(
        s_acc, partials, topk_ids, topk_w, experts, y_out_f32,
        nb, L, M, K, E, k_grid, add_to_y);
}

__device__ __forceinline__ void nc_exl3_w2_fused_epilogue_sacc(
    float s_acc[8][128],
    const float* __restrict__ partials,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const Exl3MoeExpertDev* __restrict__ experts,
    float* __restrict__ y_out_f32,
    uint32_t* __restrict__ done_counters,
    int nb, int total_arrivals, int L, int M, int K, int E, int k_grid,
    bool add_to_y)
{
    nc_exl3_w2_fused_epilogue_sacc_n(
        s_acc, partials, topk_ids, topk_w, experts, y_out_f32,
        done_counters, nb, total_arrivals, 1, L, M, K, E, k_grid, add_to_y);
}

__device__ __forceinline__ void nc_exl3_w2_fused_epilogue_static_n(
    const float* __restrict__ partials,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const Exl3MoeExpertDev* __restrict__ experts,
    float* __restrict__ y_out_f32,
    uint32_t* __restrict__ done_counters,
    int nb, int total_arrivals, int n_arr, int L, int M, int K, int E, int k_grid,
    bool add_to_y)
{
    __shared__ float s_acc[8][128];
    nc_exl3_w2_fused_epilogue_sacc_n(
        s_acc, partials, topk_ids, topk_w, experts, y_out_f32,
        done_counters, nb, total_arrivals, n_arr, L, M, K, E, k_grid, add_to_y);
}

__device__ __forceinline__ void nc_exl3_w2_fused_epilogue_static(
    const float* __restrict__ partials,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const Exl3MoeExpertDev* __restrict__ experts,
    float* __restrict__ y_out_f32,
    uint32_t* __restrict__ done_counters,
    int nb, int total_arrivals, int L, int M, int K, int E, int k_grid,
    bool add_to_y)
{
    nc_exl3_w2_fused_epilogue_static_n(
        partials, topk_ids, topk_w, experts, y_out_f32,
        done_counters, nb, total_arrivals, 1, L, M, K, E, k_grid, add_to_y);
}

// Single-warp register-resident parallel on-GPU expert grouping body for M=2..17 verify:
// Uses warp ballot across 32 lanes (2 banks for <=64, 4 banks for <=128, 9 banks = 288 >= 272 slots)
// to collapse duplicate expert visits in O(total_pairs) warp ops.
// Zero host syncs, zero atomics, 100% Graph-safe and portable CUDA+HIP.
__device__ __forceinline__ void nc_exl3_moe_group_experts_body(
    const int32_t* __restrict__ topk_ids, // [total_pairs]
    Exl3GroupPlanDev* __restrict__ plan,
    int32_t* s_ids,                       // [EXL3_GRP_MAX_PAIRS]
    int total_pairs,
    int E,
    int max_group_m)
{
    const int lane = threadIdx.x;
    const int safe_pairs = min(total_pairs, EXL3_GRP_MAX_PAIRS);
    for (int i = lane; i < safe_pairs; i += 32) {
        s_ids[i] = topk_ids[i];
    }
    __syncthreads();

    // For safe_pairs <= 64 (covers M=2..6, K<=10, including M=4 verify!),
    // 2 register banks (64 slots) suffice and cut dead branch checks in half.
    if (safe_pairs <= 64) {
        int32_t my_e0 = -1, my_e1 = -1;
        int32_t my_c0 = 0,  my_c1 = 0;
        int32_t my_p0 = -1, my_p1 = -1;
        int num_u = 0;

        for (int p = 0; p < safe_pairs; ++p) {
            const int e = s_ids[p];
            if (e < 0 || e >= E) continue;

            int found_u = -1;
            uint32_t m0 = nc_warp_ballot32(my_e0 == e && my_c0 < max_group_m);
            if (m0 != 0u) {
                const int l = __ffs(static_cast<int>(m0)) - 1;
                found_u = l;
                if (lane == l) {
                    plan->uniq_pairs[found_u][my_c0] = p;
                    ++my_c0;
                }
            } else if (num_u > 32) {
                uint32_t m1 = nc_warp_ballot32(my_e1 == e && my_c1 < max_group_m);
                if (m1 != 0u) {
                    const int l = __ffs(static_cast<int>(m1)) - 1;
                    found_u = 32 + l;
                    if (lane == l) {
                        plan->uniq_pairs[found_u][my_c1] = p;
                        ++my_c1;
                    }
                }
            }

            if (found_u < 0 && num_u < EXL3_GRP_MAX_PAIRS) {
                const int l = num_u & 31;
                if (lane == l) {
                    if (num_u < 32) { my_e0 = e; my_c0 = 1; my_p0 = p; }
                    else            { my_e1 = e; my_c1 = 1; my_p1 = p; }
                    plan->uniq_pairs[num_u][0] = p;
                }
                ++num_u;
            }
        }

        if (lane < num_u) {
            plan->uniq_e[lane]   = my_e0;
            plan->uniq_cnt[lane] = my_c0;
        }
        if (32 + lane < num_u) {
            plan->uniq_e[32 + lane]   = my_e1;
            plan->uniq_cnt[32 + lane] = my_c1;
        }

        // Partition into two buckets: cnt==1 -> uniq1[], cnt>=2 -> uniq_m_idx[]
        const uint32_t lower = (1u << lane) - 1u;
        int n1 = 0, nm = 0;
        {
            const bool valid = (lane < num_u);
            const uint32_t m1 = nc_warp_ballot32(valid && my_c0 == 1);
            const uint32_t mm = nc_warp_ballot32(valid && my_c0 >= 2);
            if (valid && my_c0 == 1) {
                const int o1 = n1 + __popc(m1 & lower);
                plan->uniq1_e[o1]    = my_e0;
                plan->uniq1_pair[o1] = my_p0;
            }
            if (valid && my_c0 >= 2) {
                const int om = nm + __popc(mm & lower);
                if (om < (EXL3_GRP_MAX_PAIRS / 2)) plan->uniq_m_idx[om] = lane;
            }
            n1 += __popc(m1);
            nm += __popc(mm);
        }
        if (num_u > 32) {
            const int u = 32 + lane;
            const bool valid = (u < num_u);
            const uint32_t m1 = nc_warp_ballot32(valid && my_c1 == 1);
            const uint32_t mm = nc_warp_ballot32(valid && my_c1 >= 2);
            if (valid && my_c1 == 1) {
                const int o1 = n1 + __popc(m1 & lower);
                plan->uniq1_e[o1]    = my_e1;
                plan->uniq1_pair[o1] = my_p1;
            }
            if (valid && my_c1 >= 2) {
                const int om = nm + __popc(mm & lower);
                if (om < (EXL3_GRP_MAX_PAIRS / 2)) plan->uniq_m_idx[om] = u;
            }
            n1 += __popc(m1);
            nm += __popc(mm);
        }
        if (lane == 0) {
            plan->num_uniq   = num_u;
            plan->num_uniq1  = n1;
            plan->num_uniq_m = nm;
        }
        return;
    }

    // 4 banks x 32 lanes = 128 unique-expert slots held purely in VGPRs for M=7..8 / K<=16.
    if (safe_pairs <= 128) {
        int32_t my_e0 = -1, my_e1 = -1, my_e2 = -1, my_e3 = -1;
        int32_t my_c0 = 0,  my_c1 = 0,  my_c2 = 0,  my_c3 = 0;
        int32_t my_p0 = -1, my_p1 = -1, my_p2 = -1, my_p3 = -1;
        int num_u = 0;

        for (int p = 0; p < safe_pairs; ++p) {
            const int e = s_ids[p];
            if (e < 0 || e >= E) continue;

            int found_u = -1;
            uint32_t m0 = nc_warp_ballot32(my_e0 == e && my_c0 < max_group_m);
            if (m0 != 0u) {
                const int l = __ffs(static_cast<int>(m0)) - 1;
                found_u = l;
                if (lane == l) {
                    plan->uniq_pairs[found_u][my_c0] = p;
                    ++my_c0;
                }
            } else if (num_u > 32) {
                uint32_t m1 = nc_warp_ballot32(my_e1 == e && my_c1 < max_group_m);
                if (m1 != 0u) {
                    const int l = __ffs(static_cast<int>(m1)) - 1;
                    found_u = 32 + l;
                    if (lane == l) {
                        plan->uniq_pairs[found_u][my_c1] = p;
                        ++my_c1;
                    }
                } else if (num_u > 64) {
                    uint32_t m2 = nc_warp_ballot32(my_e2 == e && my_c2 < max_group_m);
                    if (m2 != 0u) {
                        const int l = __ffs(static_cast<int>(m2)) - 1;
                        found_u = 64 + l;
                        if (lane == l) {
                            plan->uniq_pairs[found_u][my_c2] = p;
                            ++my_c2;
                        }
                    } else if (num_u > 96) {
                        uint32_t m3 = nc_warp_ballot32(my_e3 == e && my_c3 < max_group_m);
                        if (m3 != 0u) {
                            const int l = __ffs(static_cast<int>(m3)) - 1;
                            found_u = 96 + l;
                            if (lane == l) {
                                plan->uniq_pairs[found_u][my_c3] = p;
                                ++my_c3;
                            }
                        }
                    }
                }
            }

            if (found_u < 0 && num_u < EXL3_GRP_MAX_PAIRS) {
                const int bank = num_u >> 5;
                const int l    = num_u & 31;
                if (lane == l) {
                    if (bank == 0)      { my_e0 = e; my_c0 = 1; my_p0 = p; }
                    else if (bank == 1) { my_e1 = e; my_c1 = 1; my_p1 = p; }
                    else if (bank == 2) { my_e2 = e; my_c2 = 1; my_p2 = p; }
                    else                { my_e3 = e; my_c3 = 1; my_p3 = p; }
                    plan->uniq_pairs[num_u][0] = p;
                }
                ++num_u;
            }
        }

        if (lane < num_u) {
            plan->uniq_e[lane]   = my_e0;
            plan->uniq_cnt[lane] = my_c0;
        }
        if (32 + lane < num_u) {
            plan->uniq_e[32 + lane]   = my_e1;
            plan->uniq_cnt[32 + lane] = my_c1;
        }
        if (64 + lane < num_u) {
            plan->uniq_e[64 + lane]   = my_e2;
            plan->uniq_cnt[64 + lane] = my_c2;
        }
        if (96 + lane < num_u) {
            plan->uniq_e[96 + lane]   = my_e3;
            plan->uniq_cnt[96 + lane] = my_c3;
        }

        const uint32_t lower = (1u << lane) - 1u;
        int n1 = 0, nm = 0;
        auto emit_bank = [&](int base_u, int32_t my_e, int32_t my_c, int32_t my_p) {
            const int u = base_u + lane;
            const bool valid = (u < num_u);
            const uint32_t m1 = nc_warp_ballot32(valid && my_c == 1);
            const uint32_t mm = nc_warp_ballot32(valid && my_c >= 2);
            if (valid && my_c == 1) {
                const int o1 = n1 + __popc(m1 & lower);
                plan->uniq1_e[o1]    = my_e;
                plan->uniq1_pair[o1] = my_p;
            }
            if (valid && my_c >= 2) {
                const int om = nm + __popc(mm & lower);
                if (om < (EXL3_GRP_MAX_PAIRS / 2)) plan->uniq_m_idx[om] = u;
            }
            n1 += __popc(m1);
            nm += __popc(mm);
        };
        emit_bank(0, my_e0, my_c0, my_p0);
        if (num_u > 32) emit_bank(32, my_e1, my_c1, my_p1);
        if (num_u > 64) emit_bank(64, my_e2, my_c2, my_p2);
        if (num_u > 96) emit_bank(96, my_e3, my_c3, my_p3);
        if (lane == 0) {
            plan->num_uniq   = num_u;
            plan->num_uniq1  = n1;
            plan->num_uniq_m = nm;
        }
        return;
    }

    // 9 banks x 32 lanes = 288 >= 272 unique-expert slots held purely in VGPRs (zero overflow)!
    int32_t my_e0 = -1, my_e1 = -1, my_e2 = -1, my_e3 = -1, my_e4 = -1;
    int32_t my_e5 = -1, my_e6 = -1, my_e7 = -1, my_e8 = -1;
    int32_t my_c0 = 0,  my_c1 = 0,  my_c2 = 0,  my_c3 = 0,  my_c4 = 0;
    int32_t my_c5 = 0,  my_c6 = 0,  my_c7 = 0,  my_c8 = 0;
    int32_t my_p0 = -1, my_p1 = -1, my_p2 = -1, my_p3 = -1, my_p4 = -1;
    int32_t my_p5 = -1, my_p6 = -1, my_p7 = -1, my_p8 = -1;
    int num_u = 0;

    auto try_match_bank = [&](int base_u, int32_t my_e, int32_t& my_c, int e, int p) -> int {
        const uint32_t m = nc_warp_ballot32(my_e == e && my_c < max_group_m);
        if (m == 0u) return -1;
        const int l = __ffs(static_cast<int>(m)) - 1;
        const int u = base_u + l;
        if (lane == l) {
            plan->uniq_pairs[u][my_c] = p;
            ++my_c;
        }
        return u;
    };

    for (int p = 0; p < safe_pairs; ++p) {
        const int e = s_ids[p];
        if (e < 0 || e >= E) continue;

        int found_u = try_match_bank(0, my_e0, my_c0, e, p);
        if (found_u < 0 && num_u > 32)  found_u = try_match_bank(32,  my_e1, my_c1, e, p);
        if (found_u < 0 && num_u > 64)  found_u = try_match_bank(64,  my_e2, my_c2, e, p);
        if (found_u < 0 && num_u > 96)  found_u = try_match_bank(96,  my_e3, my_c3, e, p);
        if (found_u < 0 && num_u > 128) found_u = try_match_bank(128, my_e4, my_c4, e, p);
        if (found_u < 0 && num_u > 160) found_u = try_match_bank(160, my_e5, my_c5, e, p);
        if (found_u < 0 && num_u > 192) found_u = try_match_bank(192, my_e6, my_c6, e, p);
        if (found_u < 0 && num_u > 224) found_u = try_match_bank(224, my_e7, my_c7, e, p);
        if (found_u < 0 && num_u > 256) found_u = try_match_bank(256, my_e8, my_c8, e, p);

        if (found_u < 0 && num_u < EXL3_GRP_MAX_PAIRS) {
            const int bank = num_u >> 5;
            const int l    = num_u & 31;
            if (lane == l) {
                if (bank == 0)      { my_e0 = e; my_c0 = 1; my_p0 = p; }
                else if (bank == 1) { my_e1 = e; my_c1 = 1; my_p1 = p; }
                else if (bank == 2) { my_e2 = e; my_c2 = 1; my_p2 = p; }
                else if (bank == 3) { my_e3 = e; my_c3 = 1; my_p3 = p; }
                else if (bank == 4) { my_e4 = e; my_c4 = 1; my_p4 = p; }
                else if (bank == 5) { my_e5 = e; my_c5 = 1; my_p5 = p; }
                else if (bank == 6) { my_e6 = e; my_c6 = 1; my_p6 = p; }
                else if (bank == 7) { my_e7 = e; my_c7 = 1; my_p7 = p; }
                else                { my_e8 = e; my_c8 = 1; my_p8 = p; }
                plan->uniq_pairs[num_u][0] = p;
            }
            ++num_u;
        }
    }

    auto flush_bank = [&](int base_u, int32_t my_e, int32_t my_c) {
        if (base_u + lane < num_u) {
            plan->uniq_e[base_u + lane]   = my_e;
            plan->uniq_cnt[base_u + lane] = my_c;
        }
    };
    flush_bank(0,   my_e0, my_c0);
    flush_bank(32,  my_e1, my_c1);
    flush_bank(64,  my_e2, my_c2);
    flush_bank(96,  my_e3, my_c3);
    flush_bank(128, my_e4, my_c4);
    flush_bank(160, my_e5, my_c5);
    flush_bank(192, my_e6, my_c6);
    flush_bank(224, my_e7, my_c7);
    flush_bank(256, my_e8, my_c8);

    const uint32_t lower = (1u << lane) - 1u;
    int n1 = 0, nm = 0;
    auto emit_bank = [&](int base_u, int32_t my_e, int32_t my_c, int32_t my_p) {
        const int u = base_u + lane;
        const bool valid = (u < num_u);
        const uint32_t m1 = nc_warp_ballot32(valid && my_c == 1);
        const uint32_t mm = nc_warp_ballot32(valid && my_c >= 2);
        if (valid && my_c == 1) {
            const int o1 = n1 + __popc(m1 & lower);
            plan->uniq1_e[o1]    = my_e;
            plan->uniq1_pair[o1] = my_p;
        }
        if (valid && my_c >= 2) {
            const int om = nm + __popc(mm & lower);
            if (om < (EXL3_GRP_MAX_PAIRS / 2)) plan->uniq_m_idx[om] = u;
        }
        n1 += __popc(m1);
        nm += __popc(mm);
    };
    emit_bank(0,   my_e0, my_c0, my_p0);
    if (num_u > 32)  emit_bank(32,  my_e1, my_c1, my_p1);
    if (num_u > 64)  emit_bank(64,  my_e2, my_c2, my_p2);
    if (num_u > 96)  emit_bank(96,  my_e3, my_c3, my_p3);
    if (num_u > 128) emit_bank(128, my_e4, my_c4, my_p4);
    if (num_u > 160) emit_bank(160, my_e5, my_c5, my_p5);
    if (num_u > 192) emit_bank(192, my_e6, my_c6, my_p6);
    if (num_u > 224) emit_bank(224, my_e7, my_c7, my_p7);
    if (num_u > 256) emit_bank(256, my_e8, my_c8, my_p8);
    if (lane == 0) {
        plan->num_uniq   = num_u;
        plan->num_uniq1  = n1;
        plan->num_uniq_m = nm;
    }
}

__global__ __launch_bounds__(32)
void nemochonk_exl3_moe_group_experts_kernel(
    const int32_t* __restrict__ topk_ids, // [total_pairs]
    Exl3GroupPlanDev* __restrict__ plan,
    int total_pairs,
    int E,
    int max_group_m)
{
    __shared__ int32_t s_ids[EXL3_GRP_MAX_PAIRS];
    nc_exl3_moe_group_experts_body(topk_ids, plan, s_ids, total_pairs, E, max_group_m);
}

// Combined grouping + per-pair input pre-rotation kernel for M=2..8 MTP verify:
//   - Block 0 builds the exact expert-group plan (identical to group_experts_kernel).
//   - Blocks 1.. independently pre-rotate each (pair, 128-col chunk) using w1_suh + WHT-128
//     into FP16 x_rot_pairs[pair, L] (aliasing W2 partials before W2 executes).
// Eliminates 32x redundant WHT-128 transforms per expert pair across W1 output tiles!
__global__ __launch_bounds__(32)
void nemochonk_exl3_moe_group_experts_and_prerot_kernel(
    const int32_t* __restrict__ topk_ids,            // [total_pairs]
    Exl3GroupPlanDev* __restrict__ plan,
    const float* __restrict__ x_f32,                 // [M, L]
    const Exl3MoeExpertDev* __restrict__ experts,    // [E]
    half* __restrict__ x_rot_pairs,                  // [total_pairs, L]
    int total_pairs,
    int L,
    int K,
    int E,
    int max_group_m)
{
    __shared__ int32_t s_ids[EXL3_GRP_MAX_PAIRS];
    if (blockIdx.x == 0) {
        nc_exl3_moe_group_experts_body(topk_ids, plan, s_ids, total_pairs, E, max_group_m);
        return;
    }

    const int k_blks = L >> 7;
    const int idx  = static_cast<int>(blockIdx.x) - 1;
    const int pair = idx / k_blks;
    if (pair >= total_pairs) return;
    const int kb = idx - pair * k_blks;

    const int e = topk_ids[pair];
    if (e < 0 || e >= E) return;
    const Exl3MoeExpertDev& ex = experts[e];
    if (!ex.w1_trellis || !ex.w1_suh) return;

    const int lane = threadIdx.x;
    const int tok  = pair / K;
    const int col  = (kb << 7) + (lane << 2);

    const float4 xf = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(tok) * static_cast<size_t>(L) + col);
    const uint2 sv  = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w1_suh + col));
    const half2 s0  = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1  = *reinterpret_cast<const half2*>(&sv.y);

    float v0 = xf.x * __low2float(s0);
    float v1 = xf.y * __high2float(s0);
    float v2 = xf.z * __low2float(s1);
    float v3 = xf.w * __high2float(s1);
    hf::wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 ov;
    const half2 o0 = __floats2half2_rn(v0, v1);
    const half2 o1 = __floats2half2_rn(v2, v3);
    ov.x = *reinterpret_cast<const uint32_t*>(&o0);
    ov.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(x_rot_pairs + static_cast<size_t>(pair) * static_cast<size_t>(L) + col) = ov;
}

// Partition a global prefill tile plan [0..num_tiles-1] into contiguous expert-tile groups
// bounded by max_group_pairs actual pairs. tile_base is already the exclusive prefix sum of
// tile_cnt, so each group end is a 32-ary search (2 rounds @ 672 tiles) instead of a serial
// one-load-per-tile scan. Group-local base offsets stay in [0, max_group_pairs) so prerot_x and
// W1 share compact scratch while W2 scatters into the global partials by global pair ID.
__global__ __launch_bounds__(32)
void nemochonk_exl3_moe_build_tile_groups_kernel(
    const int32_t* __restrict__ num_tiles_ptr, // [1]
    const int32_t* __restrict__ tile_cnt,      // [mt]
    const int32_t* __restrict__ tile_base,     // [mt] exclusive prefix sum of tile_cnt
    int32_t* __restrict__ out_grp_cnt,         // [max_groups]
    int32_t* __restrict__ out_grp_start,       // [max_groups]
    int32_t* __restrict__ out_grp_local_base,  // [mt]
    int max_groups,
    int max_group_pairs,
    // Optional per-group tile lists by size, one dedicated W1/W2 kernel each:
    //   bucket 0: cnt <= 64 (BM=64), 1: cnt > 64 (BM=128), 2: first tile of a hot pair (BM=256)
    const int32_t* __restrict__ tile_e = nullptr,    // [mt]
    const int32_t* __restrict__ tile_ord = nullptr,  // [mt]
    int32_t* __restrict__ out_bkt_cnt = nullptr,     // [max_groups * EXL3_PF_BUCKETS]
    int32_t* __restrict__ out_bkt_idx = nullptr,     // [max_groups * EXL3_PF_BUCKETS * mt]
    int mt = 0,
    bool pair_hot = false,
    int hot_min_pairs = EXL3_PF_HOT_MIN_PAIRS,
    bool combine_non_hot = false)
{
    const int lane = threadIdx.x;
    const int nt = *num_tiles_ptr;
    int t = 0;
    for (int g = 0; g < max_groups; ++g) {
        const int start_t = t;
        if (start_t < nt) {
            const int base0 = tile_base[start_t];
            // Largest end in [start_t + 1, nt] whose pairs fit (first tile is always accepted).
            int lo = start_t + 1;
            int hi = nt;
            while (lo < hi) {
                const int step = (hi - lo + 31) >> 5;
                const int cand = min(lo + (lane + 1) * step, hi);
                const bool fits = (tile_base[cand - 1] + tile_cnt[cand - 1] - base0) <= max_group_pairs;
                const int n_ok = __popc(nc_warp_ballot32(fits)); // monotonic in lane
                const int next_hi = (n_ok == 32) ? hi : (min(lo + (n_ok + 1) * step, hi) - 1);
                lo = min(lo + n_ok * step, hi);
                hi = max(lo, next_hi);
            }
            t = lo;
            for (int i = start_t + lane; i < t; i += 32) {
                out_grp_local_base[i] = tile_base[i] - base0;
            }
        }
        if (out_bkt_idx) {
            const int e0   = (start_t < t) ? tile_e[start_t] : -1;
            const int ord0 = (start_t < t) ? tile_ord[start_t] : 0;
            // Tiles (i, i + 1) of one expert run as a single BM=256 tile when both lie in this group
            // and hold >= hot_min_pairs pairs (tile i is full, since it has a successor). Pairs start
            // at even ordinals counted from the expert's first tile in the group.
            auto pair_first = [&](int i) -> bool {
                if (!pair_hot || i < start_t || i + 1 >= t) return false;
                const int e = tile_e[i];
                if (tile_e[i + 1] != e || tile_cnt[i + 1] < hot_min_pairs - EXL3_PF_TILE_M_128) return false;
                return ((tile_ord[i] - (e == e0 ? ord0 : 0)) & 1) == 0;
            };
            int n_bkt[EXL3_PF_BUCKETS] = {0, 0, 0};
            for (int i0 = start_t; i0 < t; i0 += 32) {
                const int i = i0 + lane;
                int b = -1;
                if (i < t) {
                    if (pair_first(i))           b = 2;
                    else if (!pair_first(i - 1)) b = combine_non_hot ? 0 : ((tile_cnt[i] > 64) ? 1 : 0);
                }
                for (int k = 0; k < EXL3_PF_BUCKETS; ++k) {
                    const uint32_t mask = nc_warp_ballot32(b == k);
                    if (b == k) {
                        out_bkt_idx[(g * EXL3_PF_BUCKETS + k) * mt + n_bkt[k] + __popc(mask & ((1u << lane) - 1u))] = i;
                    }
                    n_bkt[k] += __popc(mask);
                }
            }
            if (lane == 0) {
                for (int k = 0; k < EXL3_PF_BUCKETS; ++k) out_bkt_cnt[g * EXL3_PF_BUCKETS + k] = n_bkt[k];
            }
        }
        if (lane == 0) {
            out_grp_start[g] = (start_t < nt) ? start_t : 0;
            out_grp_cnt[g]   = t - start_t;
        }
    }
}

// Single-CTA LDS parallel tiled expert grouping for M > 8 EXL3 MoE prefill (E <= 1024):
// Groups all total_pairs = M * K assignments by expert_id and partitions each expert's
// tokens into tiles of up to TILE_M (8, 16, 32, or 64) tokens with ZERO host syncs and ZERO D2H/H2D!
// For E <= 512 and per-expert counts <= 65535, uses warp-privatized packed-uint16 histograms
// (8 KiB LDS: 8 warps x 256 uint32 = 8 x 512 uint16) to cut atomic contention 8x on Pass 1 & Pass 3.
// Only per-expert counts and slots are 16-bit; tile/pair offsets and pair ids are int32, so
// total_pairs itself may exceed 65535 (M=8192, K=10 -> 81920).
template <int TILE_M>
__global__ __launch_bounds__(256)
void nemochonk_exl3_moe_tile_prefill_kernel(
    const int32_t* __restrict__ topk_ids, // [total_pairs]
    int32_t* __restrict__ out_num_tiles,  // [1]
    int32_t* __restrict__ out_tile_e,     // [max_tiles]
    int32_t* __restrict__ out_tile_cnt,   // [max_tiles]
    int32_t* __restrict__ out_tile_pairs, // [max_tiles * TILE_M]
    int32_t* __restrict__ out_tile_base,  // [max_tiles] (optional: exclusive prefix sum of tile_cnt)
    int total_pairs,
    int E,
    int max_tiles,
    int32_t* __restrict__ out_nm_cnt = nullptr,      // [3] or [4]: counts for [1..16], [17..32], [33..64], ([65..128])
    int32_t* __restrict__ out_nm1_idx = nullptr,     // [max_tiles]
    int32_t* __restrict__ out_nm2_idx = nullptr,     // [max_tiles]
    int32_t* __restrict__ out_nm34_idx = nullptr,    // [max_tiles] (TILE_M >= 64)
    int32_t* __restrict__ out_pair_to_slot = nullptr,// [total_pairs] (optional bijective slot map for in-place x_rot/y_partial)
    int32_t* __restrict__ out_nm58_idx = nullptr,    // [max_tiles] (optional: cnt in [65..128] for TILE_M == 128)
    int32_t* __restrict__ out_tile_ord = nullptr,    // [max_tiles] (optional: ordinal of the tile within its expert)
    int max_expert_pairs = 0                         // upper bound of one expert's pairs (M: top-k ids are distinct
                                                     // within a token); 0 = unknown, assume total_pairs
)
{
    static_assert(TILE_M == 8 || TILE_M == 16 || TILE_M == 32 || TILE_M == 64 || TILE_M == 128,
                  "TILE_M must be 8, 16, 32, 64, or 128");
    constexpr int TILE_SHIFT = (TILE_M == 128) ? 7 : ((TILE_M == 64) ? 6 : ((TILE_M == 32) ? 5 : ((TILE_M == 16) ? 4 : 3)));
    constexpr int TILE_MASK  = TILE_M - 1;

    __shared__ uint32_t s_cnt_w_u32[8][256]; // 8 KiB = packed uint16_t s_cnt_w[8][512]
    __shared__ int32_t  s_cnt[EXL3_PREFILL_LDS_MAX_E];
    __shared__ int32_t  s_tile_off[EXL3_PREFILL_LDS_MAX_E];
    __shared__ int32_t  s_cur[EXL3_PREFILL_LDS_MAX_E];
    __shared__ int32_t  s_warp_tot[8];
    __shared__ int32_t  s_warp_pair_tot[8];
    __shared__ int32_t  s_nm_cnt[4];

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const bool use_warp_hist = (E <= 512 && (max_expert_pairs > 0 ? max_expert_pairs : total_pairs) <= 65535);

    // Visit pairs in 16-wide batches per thread (one 64 B load burst per 4096 pairs instead of 16
    // serial load->use round trips). Pass 1 and Pass 3 MUST share this mapping: the per-warp slot
    // offsets are only valid when each warp revisits exactly the pairs it counted.
    constexpr int PB = 16;
    auto for_each_batch = [&](auto&& fn) {
        for (int b = tid * PB; b < total_pairs; b += 256 * PB) {
            int32_t ids[PB];
            if (b + PB <= total_pairs) {
#pragma unroll
                for (int j = 0; j < PB; ++j) ids[j] = topk_ids[b + j];
            } else {
#pragma unroll
                for (int j = 0; j < PB; ++j) ids[j] = (b + j < total_pairs) ? topk_ids[b + j] : -1;
            }
            fn(b, ids);
        }
    };
    // Counts one pair for expert e and returns its previous count; invalid ids add 0 to slot 0.
    auto count_pair = [&](int32_t* cnt32, int e) -> int {
        const bool ok = (e >= 0 && e < E);
        const int  ei = ok ? e : 0;
        if (use_warp_hist) {
            const uint32_t prev = atomicAdd(&s_cnt_w_u32[warp][ei >> 1], ok ? ((ei & 1) ? 0x10000u : 1u) : 0u);
            return static_cast<int>((ei & 1) ? (prev >> 16) : (prev & 0xFFFFu));
        }
        return atomicAdd(&cnt32[ei], ok ? 1 : 0);
    };
    auto histogram = [&]() {
        for_each_batch([&](int, const int32_t (&ids)[PB]) {
#pragma unroll
            for (int j = 0; j < PB; ++j) (void)count_pair(s_cnt, ids[j]);
        });
    };

    if (use_warp_hist) {
        const int e_pairs = (E + 1) >> 1;
        for (int ep = lane; ep < e_pairs; ep += 32) {
            s_cnt_w_u32[warp][ep] = 0u;
        }
        __syncthreads();

        // Pass 1: Warp-privatized packed-uint16 histogram (no carry: each expert has <= 65535 pairs)
        histogram();
        __syncthreads();

        // Pass 1.5: Reduce across 8 warps -> s_cnt[e] and convert s_cnt_w_u32 into per-warp exclusive offsets for Pass 3
        for (int ep = tid; ep < e_pairs; ep += 256) {
            uint32_t acc0 = 0u, acc1 = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t pk = s_cnt_w_u32[w][ep];
                s_cnt_w_u32[w][ep] = acc0 | (acc1 << 16);
                acc0 += (pk & 0xFFFFu);
                acc1 += (pk >> 16);
            }
            const int e0 = ep << 1;
            s_cnt[e0] = static_cast<int32_t>(acc0);
            if (e0 + 1 < E) s_cnt[e0 + 1] = static_cast<int32_t>(acc1);
        }
    } else {
        for (int e = tid; e < E; e += 256) {
            s_cnt[e] = 0;
            s_cur[e] = 0;
        }
        __syncthreads();

        // Pass 1: Histogram pair counts per expert in LDS (fallback for E > 512)
        histogram();
    }
    if (tid < 4) s_nm_cnt[tid] = 0;
    __syncthreads();

    // Pass 2: Exclusive prefix sum of ceil(s_cnt[e] / TILE_M) AND s_cnt[e] across E <= 1024 experts
    const int e_base = tid * 4;
    int32_t nt[4] = {0, 0, 0, 0};
    int32_t local_sum = 0;
    int32_t local_pair_sum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = e_base + i;
        if (e < E) {
            const int c = s_cnt[e];
            nt[i] = (c > 0) ? ((c + TILE_M - 1) >> TILE_SHIFT) : 0;
            local_sum += nt[i];
            local_pair_sum += c;
        }
    }

    int32_t v = local_sum;
    int32_t vp = local_pair_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int32_t n  = __shfl_up_sync(0xFFFFFFFFu, v, off);
        const int32_t np = __shfl_up_sync(0xFFFFFFFFu, vp, off);
        if (lane >= off) { v += n; vp += np; }
    }
    if (lane == 31) {
        s_warp_tot[warp] = v;
        s_warp_pair_tot[warp] = vp;
    }
    __syncthreads();

    if (tid == 0) {
        int32_t acc = 0, pacc = 0;
        for (int w = 0; w < 8; ++w) {
            const int32_t tmp = s_warp_tot[w];
            s_warp_tot[w] = acc;
            acc += tmp;
            const int32_t ptmp = s_warp_pair_tot[w];
            s_warp_pair_tot[w] = pacc;
            pacc += ptmp;
        }
        *out_num_tiles = (acc < max_tiles) ? acc : max_tiles;
    }
    __syncthreads();

    int32_t off_acc  = s_warp_tot[warp] + (v - local_sum);
    int32_t pair_acc = s_warp_pair_tot[warp] + (vp - local_pair_sum);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = e_base + i;
        if (e < E) {
            s_tile_off[e] = off_acc;
            const int c = s_cnt[e];
            for (int t = 0; t < nt[i]; ++t) {
                const int tile = off_acc + t;
                if (tile < max_tiles) {
                    out_tile_e[tile] = e;
                    const int rem = c - (t << TILE_SHIFT);
                    const int t_cnt = (rem > TILE_M) ? TILE_M : rem;
                    out_tile_cnt[tile] = t_cnt;
                    if (out_tile_ord) out_tile_ord[tile] = t;
                    if (out_tile_base) out_tile_base[tile] = pair_acc + (t << TILE_SHIFT);
                    if (out_nm_cnt) {
                        if (t_cnt <= 16) {
                            const int pos = atomicAdd(&s_nm_cnt[0], 1);
                            if (out_nm1_idx) out_nm1_idx[pos] = tile;
                        } else if (t_cnt <= 32) {
                            const int pos = atomicAdd(&s_nm_cnt[1], 1);
                            if (out_nm2_idx) out_nm2_idx[pos] = tile;
                        } else if (out_nm58_idx && t_cnt > 64) {
                            const int pos = atomicAdd(&s_nm_cnt[3], 1);
                            out_nm58_idx[pos] = tile;
                        } else {
                            const int pos = atomicAdd(&s_nm_cnt[2], 1);
                            if (out_nm34_idx) out_nm34_idx[pos] = tile;
                        }
                    }
                }
            }
            off_acc  += nt[i];
            pair_acc += c;
        }
    }
    __syncthreads();

    if (out_nm_cnt && tid < (out_nm58_idx ? 4 : 3)) {
        out_nm_cnt[tid] = s_nm_cnt[tid];
    }

    // Pass 3: Scatter pairs into tiles [tile * TILE_M + (slot & TILE_MASK)] (warp-privatized when E <= 512)
    for_each_batch([&](int b, const int32_t (&ids)[PB]) {
        int slot[PB], tile[PB];
#pragma unroll
        for (int j = 0; j < PB; ++j) slot[j] = count_pair(s_cur, ids[j]);
#pragma unroll
        for (int j = 0; j < PB; ++j) {
            const bool ok = (ids[j] >= 0 && ids[j] < E);
            const int  t0 = s_tile_off[ok ? ids[j] : 0] + (slot[j] >> TILE_SHIFT);
            tile[j] = ok ? t0 : max_tiles;
        }
#pragma unroll
        for (int j = 0; j < PB; ++j) {
            if (tile[j] < max_tiles) {
                const int lane_m = slot[j] & TILE_MASK;
                out_tile_pairs[tile[j] * TILE_M + lane_m] = b + j;
                if (out_pair_to_slot && out_tile_base) {
                    out_pair_to_slot[b + j] = out_tile_base[tile[j]] + lane_m;
                }
            }
        }
    });
}

// Pre-rotate x_f32 * w1_suh + WHT-128 ONCE per (tile, slot) into compact tile-blocked layout:
//   INPLACE_F32_STRIDE=false: x_rot_blk[base * L + kb * (cnt * 128) + m * 128 + loc]
//   INPLACE_F32_STRIDE=true : x_rot_blk[base * L * 2 + kb * (cnt * 128) + m * 128 + loc]
//     (places u's FP16 x_rot strictly inside u's own FP32 y_partial[base..base+cnt, L] region
//      so fused W1->W2 requires ZERO extra x_rot workspace and has ZERO cross-CTA aliasing!)
template <int TILE_M, bool INPLACE_F32_STRIDE = false>
__global__ __launch_bounds__(256)
void nemochonk_exl3_moe_prefill_prerot_x_kernel(
    const float* __restrict__ x_f32,                 // [mc, L]
    Exl3GroupPlanView plan,
    const Exl3MoeExpertDev* __restrict__ experts,    // [E]
    half* __restrict__ x_rot_blk,                    // [tp * L] (or float* aliased [tp * L] when INPLACE_F32_STRIDE)
    int L, int K, int E)
{
    // Grid-stride over tiles (x) and 128-column blocks (y): a grid smaller than num_uniq or
    // k_blks still covers everything, so callers may size it for occupancy instead of worst case.
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int loc    = lane << 2;
    const int k_blks = L >> 7;
    const int n_uniq = *plan.num_uniq;
    for (int u_raw = blockIdx.x; u_raw < n_uniq; u_raw += gridDim.x) {
        const int u = plan.uniq_idx ? plan.uniq_idx[u_raw] : (plan.uniq_start ? (*plan.uniq_start + u_raw) : u_raw);
        const int e    = plan.uniq_e[u];
        const int cnt  = plan.uniq_cnt[u];
        const int base = plan.uniq_base[u];
        if (e < 0 || e >= E || cnt <= 0) continue;
        const Exl3MoeExpertDev& ex = experts[e];
        if (!ex.w1_trellis || !ex.w1_suh) continue;

        const size_t base_half_off = INPLACE_F32_STRIDE
            ? (static_cast<size_t>(base) * static_cast<size_t>(L) * 2ULL)
            : (static_cast<size_t>(base) * static_cast<size_t>(L));
        half* tile_dst = x_rot_blk + base_half_off;

        for (int kb = blockIdx.y; kb < k_blks; kb += gridDim.y) {
            const int col  = (kb << 7) + loc;
            const uint2 sv = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w1_suh + col));
            const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
            const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
            const float f0 = __low2float(s0), f1 = __high2float(s0);
            const float f2 = __low2float(s1), f3 = __high2float(s1);
            half* kb_dst = tile_dst + static_cast<size_t>(kb) * static_cast<size_t>(cnt) * 128ULL + loc;
            for (int m = warp; m < cnt; m += 8) {
                const int tok = plan.uniq_pairs[u * TILE_M + m] / K;
                const float4 xf = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(tok) * static_cast<size_t>(L) + col);
                float v0 = xf.x * f0;
                float v1 = xf.y * f1;
                float v2 = xf.z * f2;
                float v3 = xf.w * f3;
                hf::wht128_warp_f32(v0, v1, v2, v3, lane);

                uint2 ov;
                const half2 o0 = __floats2half2_rn(v0, v1);
                const half2 o1 = __floats2half2_rn(v2, v3);
                ov.x = *reinterpret_cast<const uint32_t*>(&o0);
                ov.y = *reinterpret_cast<const uint32_t*>(&o1);
                *reinterpret_cast<uint2*>(kb_dst + static_cast<size_t>(m) * 128ULL) = ov;
            }
        }
    }
}

// Direct-L1 zero-shuffle 2-bit VarA decode helper (eliminates 2x __shfl_sync / ds_bpermute per 8 weights!)
__device__ __forceinline__ void nc_dq8_2bit_from_words(
    uint32_t u_lo,
    uint32_t u_hi,
    uint32_t sh,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3)
{
    hf::dq8_mul1_2bit_decode(__funnelshift_r(u_lo, u_hi, sh), a0, a1, a2, a3);
}

template <bool NT>
__device__ __forceinline__ void nc_dq8_2bit_vara(
    const uint32_t* __restrict__ tile_ptr,
    uint32_t i_lo,
    uint32_t i_hi,
    uint32_t sh,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3)
{
    const uint32_t u_lo = nc_exl3_ld_weight_global<NT>(tile_ptr + i_lo);
    const uint32_t u_hi = nc_exl3_ld_weight_global<NT>(tile_ptr + i_hi);
    nc_dq8_2bit_from_words(u_lo, u_hi, sh, a0, a1, a2, a3);
}

// Decode half of a full-warp 2-tile 2-bit register bundle (which=0 -> lanes 0..15, which=1 -> lanes 16..31).
template <int WHICH>
__device__ __forceinline__ void nc_dq8_2bit_from_pair(
    uint32_t reg_pair,
    uint32_t i_lo,
    uint32_t i_hi,
    uint32_t sh,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3)
{
    constexpr uint32_t BASE = (WHICH == 0) ? 0u : 16u;
    const uint32_t u_lo = __shfl_sync(0xFFFFFFFFu, reg_pair, BASE + i_lo);
    const uint32_t u_hi = __shfl_sync(0xFFFFFFFFu, reg_pair, BASE + i_hi);
    hf::dq8_mul1_2bit_decode(__funnelshift_r(u_lo, u_hi, sh), a0, a1, a2, a3);
}

// Decode 3-bit EXL3 tile from already-prefetched (u0, u1, u2) registers (bit-exact with dq8_mul1_3bit_reg_mma_a).
__device__ __forceinline__ void nc_dq8_3bit_from_regs(
    uint32_t u0, uint32_t u1, uint32_t u2,
    uint32_t sh,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3)
{
    const uint32_t lo  = __funnelshift_r(u2, u1, sh);
    const uint32_t mid = __funnelshift_r(u1, u0, sh);
    uint32_t s, w0, w1, w2, w3, w4, w5, w6, w7;
    HF_FSHF_IMM(s, lo, mid, 18);
    w7 = lo & 0xFFFFu;
    HF_BFE16_IMM(w6, lo, 3);
    HF_BFE16_IMM(w5, lo, 6);
    HF_BFE16_IMM(w4, lo, 9);
    HF_BFE16_IMM(w3, lo, 12);
    HF_BFE16_IMM(w2, lo, 15);
    w1 = s & 0xFFFFu;
    HF_BFE16_IMM(w0, s, 3);
    const half2 f00 = hf::decode_mul1_2_u16(w0, w1);
    const half2 f01 = hf::decode_mul1_2_u16(w2, w3);
    const half2 f10 = hf::decode_mul1_2_u16(w4, w5);
    const half2 f11 = hf::decode_mul1_2_u16(w6, w7);
    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

// Decode half-integer EXL3 tile (KA=2 -> 2.5 bpw) from already-prefetched (u_a7, u_b7, u_a3, u_b3) registers.
// Bit-exact with hf::dq8_half_mul1_mma_a<KA, NT>.
template <int KA>
__device__ __forceinline__ void nc_dq8_half_from_regs(
    uint32_t u_a7, uint32_t u_b7, uint32_t u_a3, uint32_t u_b3,
    uint32_t s7, uint32_t s3,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3)
{
    const uint32_t t7 = __funnelshift_r(u_b7, u_a7, s7);
    const uint32_t w7 = t7 & 0xFFFFu;
    const uint32_t w6 = hf::exl3_bfe16_const<KA + 1>(t7);
    const uint32_t w5 = hf::exl3_bfe16_const<2 * KA + 1>(t7);
    const uint32_t w4 = hf::exl3_bfe16_const<3 * KA + 2>(t7);

    const uint32_t t3 = __funnelshift_r(u_b3, u_a3, s3);
    const uint32_t w3 = t3 & 0xFFFFu;
    const uint32_t w2 = hf::exl3_bfe16_const<KA + 1>(t3);
    const uint32_t w1 = hf::exl3_bfe16_const<2 * KA + 1>(t3);
    const uint32_t w0 = hf::exl3_bfe16_const<3 * KA + 2>(t3);

    const half2 f00 = hf::decode_mul1_2_u16(w0, w1);
    const half2 f01 = hf::decode_mul1_2_u16(w2, w3);
    const half2 f10 = hf::decode_mul1_2_u16(w4, w5);
    const half2 f11 = hf::decode_mul1_2_u16(w6, w7);

    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

// Bit-exact 2-DWORD K_BITS=15 (1.5 bpw) decode helper matching hf::dq8_half_mul1_mma_a<1, NT>
// and hf::BiasFreeLanePlan<15> (2 ld_weight calls + 1 funnel shift vs 4 loads + 2 shifts).
__device__ __forceinline__ uint32_t nc_pack_bf15_meta(int lane_id) {
    const hf::BiasFreeLanePlan<15> pl = hf::make_biasfree_lane_plan<15>(lane_id);
    return pl.off[0] | (pl.off[1] << 5) | (pl.sh[0] << 10); // fits in 15 bits (1 VGPR!)
}

__device__ __forceinline__ void nc_dq8_15bit_from_2u32(
    uint32_t r0, uint32_t r1, uint32_t sh,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3)
{
    const uint32_t u = __funnelshift_r(r1, r0, sh);
    const half2 f00 = hf::decode_mul1_2_u16_hi<false, false>(u >> 11, u >> 9);
    const half2 f01 = hf::decode_mul1_2_u16_hi<false, false>(u >> 8,  u >> 6);
    const half2 f10 = hf::decode_mul1_2_u16_hi<false, false>(u >> 5,  u >> 3);
    const half2 f11 = hf::decode_mul1_2_u16_hi<false, false>(u >> 2,  u);
    a0 = *reinterpret_cast<const uint32_t*>(&f00);
    a1 = *reinterpret_cast<const uint32_t*>(&f10);
    a2 = *reinterpret_cast<const uint32_t*>(&f01);
    a3 = *reinterpret_cast<const uint32_t*>(&f11);
}

// Branchless software-pipelined single-token split-K tile loop (2b 2-deep + optional VarA direct-L1, 1.5b/2.5b/3b 1-deep).
template <int K_BITS, bool NT, bool VARA2 = true>
__device__ __forceinline__ void nc_exl3_splitk_tile_loop(
    const uint32_t* __restrict__ trellis_u32,
    const uint32_t* __restrict__ x_u32_base,
    int n_tiles,
    int nt,
    int k_start,
    int k_end,
    int lane,
    float& acc0,
    float& acc1)
{
    constexpr int TILE_U32 = hf::exl3_tile_u32(K_BITS);
    const size_t kt_stride = static_cast<size_t>(n_tiles) * static_cast<size_t>(TILE_U32);
    const uint32_t* wp = trellis_u32 + (static_cast<size_t>(k_start) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt)) * static_cast<size_t>(TILE_U32);
    const uint32_t* x_u32 = x_u32_base + (k_start << 3) + (lane & 3);

    if constexpr (K_BITS == 2) {
        const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
        const uint32_t i_hi = (i_lo + 15u) & 15u;
        const uint32_t sh   = (lane & 1) ? 0u : 16u;
        if constexpr (VARA2) {
            const int n_kt = k_end - k_start;
            auto consume_vara = [&](uint32_t lo, uint32_t hi) {
                const uint32_t x0 = __ldg(x_u32);
                const uint32_t x1 = __ldg(x_u32 + 4);
                x_u32 += 8;
                uint32_t a0, a1, a2, a3;
                nc_dq8_2bit_from_words(lo, hi, sh, a0, a1, a2, a3);
                acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
                acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
            };
            if (n_kt >= 2) {
                uint32_t lo0 = nc_exl3_ld_weight_global<NT>(wp + i_lo);
                uint32_t hi0 = nc_exl3_ld_weight_global<NT>(wp + i_hi);
                wp += kt_stride;
                uint32_t lo1 = nc_exl3_ld_weight_global<NT>(wp + i_lo);
                uint32_t hi1 = nc_exl3_ld_weight_global<NT>(wp + i_hi);
                wp += kt_stride;
                for (int kt = 0; kt + 2 < n_kt; ++kt) {
                    const uint32_t lo2 = nc_exl3_ld_weight_global<NT>(wp + i_lo);
                    const uint32_t hi2 = nc_exl3_ld_weight_global<NT>(wp + i_hi);
                    wp += kt_stride;
                    consume_vara(lo0, hi0);
                    lo0 = lo1; hi0 = hi1;
                    lo1 = lo2; hi1 = hi2;
                }
                consume_vara(lo0, hi0);
                consume_vara(lo1, hi1);
            } else if (n_kt == 1) {
                consume_vara(nc_exl3_ld_weight_global<NT>(wp + i_lo), nc_exl3_ld_weight_global<NT>(wp + i_hi));
            }
            return;
        }
        const size_t lane_off = ((lane >= 16) ? kt_stride : 0ULL) + static_cast<size_t>(lane & 15);
        const size_t pair_stride = kt_stride << 1;
        const int n_pairs = (k_end - k_start) >> 1;

        auto consume_pair = [&](uint32_t reg_val) {
            const uint32_t x0 = __ldg(x_u32);
            const uint32_t x1 = __ldg(x_u32 + 4);
            const uint32_t x2 = __ldg(x_u32 + 8);
            const uint32_t x3 = __ldg(x_u32 + 12);
            uint32_t a0, a1, a2, a3;
            nc_dq8_2bit_from_pair<0>(reg_val, i_lo, i_hi, sh, a0, a1, a2, a3);
            acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
            acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
            nc_dq8_2bit_from_pair<1>(reg_val, i_lo, i_hi, sh, a0, a1, a2, a3);
            acc0 = nc_exl3_dot2_f16_acc(a0, x2, nc_exl3_dot2_f16_acc(a2, x3, acc0));
            acc1 = nc_exl3_dot2_f16_acc(a1, x2, nc_exl3_dot2_f16_acc(a3, x3, acc1));
            x_u32 += 16;
        };

        if (n_pairs >= 2) {
            uint32_t reg0 = nc_exl3_ld_weight_global<NT>(wp + lane_off);
            wp += pair_stride;
            uint32_t reg1 = nc_exl3_ld_weight_global<NT>(wp + lane_off);
            wp += pair_stride;
            for (int p = 0; p + 2 < n_pairs; ++p) {
                const uint32_t reg2 = nc_exl3_ld_weight_global<NT>(wp + lane_off);
                wp += pair_stride;
                consume_pair(reg0);
                reg0 = reg1;
                reg1 = reg2;
            }
            consume_pair(reg0);
            consume_pair(reg1);
        } else if (n_pairs == 1) {
            consume_pair(nc_exl3_ld_weight_global<NT>(wp + lane_off));
        }
        if ((k_end - k_start) & 1) {
            const uint32_t* wp_tail = trellis_u32 + (static_cast<size_t>(k_end - 1) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt)) * static_cast<size_t>(TILE_U32);
            const uint32_t reg_b = (lane < 16) ? nc_exl3_ld_weight_global<NT>(wp_tail + lane) : 0u;
            uint32_t a0, a1, a2, a3;
            hf::dq8_mul1_2bit_reg_mma_a(reg_b, lane, a0, a1, a2, a3);
            const uint32_t x0 = __ldg(x_u32);
            const uint32_t x1 = __ldg(x_u32 + 4);
            acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
            acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
        }
        return;
    }

    if constexpr (K_BITS == 3) {
        const hf::Dq3LaneMeta m3(lane);
        const int n_tiles_k = k_end - k_start;
        if (n_tiles_k > 0) {
            uint32_t u0 = nc_exl3_ld_weight_global<NT>(wp + m3.idx0);
            uint32_t u1 = nc_exl3_ld_weight_global<NT>(wp + m3.idx1);
            uint32_t u2 = nc_exl3_ld_weight_global<NT>(wp + m3.idx2);
            wp += kt_stride;
            for (int i = 0; i + 1 < n_tiles_k; ++i) {
                const uint32_t nu0 = nc_exl3_ld_weight_global<NT>(wp + m3.idx0);
                const uint32_t nu1 = nc_exl3_ld_weight_global<NT>(wp + m3.idx1);
                const uint32_t nu2 = nc_exl3_ld_weight_global<NT>(wp + m3.idx2);
                wp += kt_stride;
                const uint32_t x0 = __ldg(x_u32);
                const uint32_t x1 = __ldg(x_u32 + 4);
                uint32_t a0, a1, a2, a3;
                nc_dq8_3bit_from_regs(u0, u1, u2, m3.sh, a0, a1, a2, a3);
                acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
                acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
                x_u32 += 8;
                u0 = nu0; u1 = nu1; u2 = nu2;
            }
            const uint32_t x0 = __ldg(x_u32);
            const uint32_t x1 = __ldg(x_u32 + 4);
            uint32_t a0, a1, a2, a3;
            nc_dq8_3bit_from_regs(u0, u1, u2, m3.sh, a0, a1, a2, a3);
            acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
            acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
        }
        return;
    }

    if constexpr (K_BITS == 15) {
        const uint32_t p15 = nc_pack_bf15_meta(lane);
        const uint32_t off0 = p15 & 31u;
        const uint32_t off1 = (p15 >> 5) & 31u;
        const uint32_t sh   = (p15 >> 10) & 31u;
        const int n_tiles_k = k_end - k_start;
        auto consume_15 = [&](uint32_t r0, uint32_t r1) {
            const uint32_t x0 = __ldg(x_u32);
            const uint32_t x1 = __ldg(x_u32 + 4);
            uint32_t a0, a1, a2, a3;
            nc_dq8_15bit_from_2u32(r0, r1, sh, a0, a1, a2, a3);
            acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
            acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
            x_u32 += 8;
        };
        if (n_tiles_k >= 2) {
            uint32_t u0_0 = nc_exl3_ld_weight_global<NT>(wp + off0);
            uint32_t u1_0 = nc_exl3_ld_weight_global<NT>(wp + off1);
            wp += kt_stride;
            uint32_t u0_1 = nc_exl3_ld_weight_global<NT>(wp + off0);
            uint32_t u1_1 = nc_exl3_ld_weight_global<NT>(wp + off1);
            wp += kt_stride;
            for (int i = 0; i + 2 < n_tiles_k; ++i) {
                const uint32_t nu0 = nc_exl3_ld_weight_global<NT>(wp + off0);
                const uint32_t nu1 = nc_exl3_ld_weight_global<NT>(wp + off1);
                wp += kt_stride;
                consume_15(u0_0, u1_0);
                u0_0 = u0_1; u1_0 = u1_1;
                u0_1 = nu0;  u1_1 = nu1;
            }
            consume_15(u0_0, u1_0);
            consume_15(u0_1, u1_1);
        } else if (n_tiles_k == 1) {
            consume_15(nc_exl3_ld_weight_global<NT>(wp + off0),
                       nc_exl3_ld_weight_global<NT>(wp + off1));
        }
        return;
    }

    if constexpr (K_BITS == 25) {
        const uint32_t p0 = hf::DqHalfLaneMeta<2>(lane).p0;
        const uint32_t s7 = (p0 >> 10) & 31u;
        const uint32_t s3 = (p0 >> 25) & 31u;
        auto fetch_25 = [&](const uint32_t* p, uint32_t& a7, uint32_t& b7, uint32_t& a3w, uint32_t& b3w) {
            a7  = nc_exl3_ld_weight_global<NT>(p + (p0 & 31u));
            b7  = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 5) & 31u));
            a3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 15) & 31u));
            b3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 20) & 31u));
        };
        const int n_tiles_k = k_end - k_start;
        if (n_tiles_k > 0) {
            uint32_t u0, u1, u2, u3;
            fetch_25(wp, u0, u1, u2, u3);
            wp += kt_stride;
            for (int i = 0; i + 1 < n_tiles_k; ++i) {
                uint32_t nu0, nu1, nu2, nu3;
                fetch_25(wp, nu0, nu1, nu2, nu3);
                wp += kt_stride;
                const uint32_t x0 = __ldg(x_u32);
                const uint32_t x1 = __ldg(x_u32 + 4);
                uint32_t a0, a1, a2, a3;
                nc_dq8_half_from_regs<2>(u0, u1, u2, u3, s7, s3, a0, a1, a2, a3);
                acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
                acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
                x_u32 += 8;
                u0 = nu0; u1 = nu1; u2 = nu2; u3 = nu3;
            }
            const uint32_t x0 = __ldg(x_u32);
            const uint32_t x1 = __ldg(x_u32 + 4);
            uint32_t a0, a1, a2, a3;
            nc_dq8_half_from_regs<2>(u0, u1, u2, u3, s7, s3, a0, a1, a2, a3);
            acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
            acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
        }
        return;
    }

    const hf::Dq5LaneMeta m5(lane);
    const hf::Dq6LaneMeta m6(lane);
    for (int kt = k_start; kt < k_end; ++kt) {
        uint32_t a0, a1, a2, a3;
        hf::dq8_mul1_bits_mma_a<K_BITS, NT>(wp, lane, m5, m6, a0, a1, a2, a3);
        const uint32_t x0 = __ldg(x_u32);
        const uint32_t x1 = __ldg(x_u32 + 4);
        acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
        acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
        wp += kt_stride;
        x_u32 += 8;
    }
}

// Branchless LDS-backed single-token tile loop (2b 2-deep + optional VarA direct-L1 & prologue pre_reg, 1.5b/2.5b/3b 1-deep).
template <int K_BITS, bool NT, bool HAS_PRE = false, bool VARA2 = true>
__device__ __forceinline__ void nc_exl3_lds_tile_loop_m1(
    const uint32_t* __restrict__ trellis_u32,
    const uint32_t* __restrict__ s_x_u32,
    int n_tiles,
    int nt,
    int total_kt,
    int lane,
    float& acc0,
    float& acc1,
    uint32_t pre_reg0 = 0u,
    uint32_t pre_reg1 = 0u,
    uint32_t pre_reg2 = 0u,
    uint32_t pre_reg3 = 0u)
{
    constexpr int TILE_U32 = hf::exl3_tile_u32(K_BITS);
    const size_t kt_stride = static_cast<size_t>(n_tiles) * static_cast<size_t>(TILE_U32);
    const uint32_t* wp = trellis_u32 + static_cast<size_t>(nt) * static_cast<size_t>(TILE_U32);
    const uint32_t* xp = s_x_u32 + (lane & 3);

    if constexpr (K_BITS == 2) {
        const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
        const uint32_t i_hi = (i_lo + 15u) & 15u;
        const uint32_t sh   = (lane & 1) ? 0u : 16u;
        if constexpr (VARA2) {
            auto consume_vara = [&](uint32_t lo, uint32_t hi) {
                const uint32_t x0 = xp[0];
                const uint32_t x1 = xp[4];
                xp += 8;
                uint32_t a0, a1, a2, a3;
                nc_dq8_2bit_from_words(lo, hi, sh, a0, a1, a2, a3);
                acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
                acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
            };
            if (total_kt >= 2) {
                uint32_t lo0 = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp + i_lo);
                uint32_t hi0 = HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp + i_hi);
                wp += kt_stride;
                uint32_t lo1 = nc_exl3_ld_weight_global<NT>(wp + i_lo);
                uint32_t hi1 = nc_exl3_ld_weight_global<NT>(wp + i_hi);
                wp += kt_stride;
                for (int kt = 0; kt + 2 < total_kt; ++kt) {
                    const uint32_t lo2 = nc_exl3_ld_weight_global<NT>(wp + i_lo);
                    const uint32_t hi2 = nc_exl3_ld_weight_global<NT>(wp + i_hi);
                    wp += kt_stride;
                    consume_vara(lo0, hi0);
                    lo0 = lo1; hi0 = hi1;
                    lo1 = lo2; hi1 = hi2;
                }
                consume_vara(lo0, hi0);
                consume_vara(lo1, hi1);
            } else if (total_kt == 1) {
                consume_vara(HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp + i_lo),
                             HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp + i_hi));
            }
            return;
        }
        (void)pre_reg1;
        const size_t lane_off = ((lane >= 16) ? kt_stride : 0ULL) + static_cast<size_t>(lane & 15);
        const size_t pair_stride = kt_stride << 1;
        const int n_pairs = total_kt >> 1;

        auto consume_pair = [&](uint32_t reg_val) {
            const uint32_t x0 = xp[0];
            const uint32_t x1 = xp[4];
            const uint32_t x2 = xp[8];
            const uint32_t x3 = xp[12];
            uint32_t a0, a1, a2, a3;
            nc_dq8_2bit_from_pair<0>(reg_val, i_lo, i_hi, sh, a0, a1, a2, a3);
            acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
            acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
            nc_dq8_2bit_from_pair<1>(reg_val, i_lo, i_hi, sh, a0, a1, a2, a3);
            acc0 = nc_exl3_dot2_f16_acc(a0, x2, nc_exl3_dot2_f16_acc(a2, x3, acc0));
            acc1 = nc_exl3_dot2_f16_acc(a1, x2, nc_exl3_dot2_f16_acc(a3, x3, acc1));
            xp += 16;
        };

        if (n_pairs >= 2) {
            uint32_t reg0 = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp + lane_off);
            wp += pair_stride;
            uint32_t reg1 = nc_exl3_ld_weight_global<NT>(wp + lane_off);
            wp += pair_stride;
            for (int p = 0; p + 2 < n_pairs; ++p) {
                const uint32_t reg2 = nc_exl3_ld_weight_global<NT>(wp + lane_off);
                wp += pair_stride;
                consume_pair(reg0);
                reg0 = reg1;
                reg1 = reg2;
            }
            consume_pair(reg0);
            consume_pair(reg1);
        } else if (n_pairs == 1) {
            consume_pair(HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp + lane_off));
        }
        return;
    }

    if constexpr (K_BITS == 3) {
        const hf::Dq3LaneMeta m3(lane);
        if (total_kt > 0) {
            uint32_t u0 = nc_exl3_ld_weight_global<NT>(wp + m3.idx0);
            uint32_t u1 = nc_exl3_ld_weight_global<NT>(wp + m3.idx1);
            uint32_t u2 = nc_exl3_ld_weight_global<NT>(wp + m3.idx2);
            wp += kt_stride;
            for (int kt = 0; kt + 1 < total_kt; ++kt) {
                const uint32_t nu0 = nc_exl3_ld_weight_global<NT>(wp + m3.idx0);
                const uint32_t nu1 = nc_exl3_ld_weight_global<NT>(wp + m3.idx1);
                const uint32_t nu2 = nc_exl3_ld_weight_global<NT>(wp + m3.idx2);
                wp += kt_stride;
                uint32_t a0, a1, a2, a3;
                nc_dq8_3bit_from_regs(u0, u1, u2, m3.sh, a0, a1, a2, a3);
                const uint32_t x0 = xp[0];
                const uint32_t x1 = xp[4];
                acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
                acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
                xp += 8;
                u0 = nu0; u1 = nu1; u2 = nu2;
            }
            uint32_t a0, a1, a2, a3;
            nc_dq8_3bit_from_regs(u0, u1, u2, m3.sh, a0, a1, a2, a3);
            const uint32_t x0 = xp[0];
            const uint32_t x1 = xp[4];
            acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
            acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
        }
        return;
    }

    if constexpr (K_BITS == 15) {
        const uint32_t p15 = nc_pack_bf15_meta(lane);
        const uint32_t off0 = p15 & 31u;
        const uint32_t off1 = (p15 >> 5) & 31u;
        const uint32_t sh   = (p15 >> 10) & 31u;
        auto consume_15 = [&](uint32_t r0, uint32_t r1) {
            uint32_t a0, a1, a2, a3;
            nc_dq8_15bit_from_2u32(r0, r1, sh, a0, a1, a2, a3);
            const uint32_t x0 = xp[0];
            const uint32_t x1 = xp[4];
            acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
            acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
            xp += 8;
        };
        if (total_kt >= 3) {
            uint32_t u0_0 = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp + off0);
            uint32_t u1_0 = HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp + off1);
            wp += kt_stride;
            uint32_t u0_1 = nc_exl3_ld_weight_global<NT>(wp + off0);
            uint32_t u1_1 = nc_exl3_ld_weight_global<NT>(wp + off1);
            wp += kt_stride;
            uint32_t u0_2 = nc_exl3_ld_weight_global<NT>(wp + off0);
            uint32_t u1_2 = nc_exl3_ld_weight_global<NT>(wp + off1);
            wp += kt_stride;
            for (int kt = 0; kt + 3 < total_kt; ++kt) {
                const uint32_t nu0 = nc_exl3_ld_weight_global<NT>(wp + off0);
                const uint32_t nu1 = nc_exl3_ld_weight_global<NT>(wp + off1);
                wp += kt_stride;
                consume_15(u0_0, u1_0);
                u0_0 = u0_1; u1_0 = u1_1;
                u0_1 = u0_2; u1_1 = u1_2;
                u0_2 = nu0;  u1_2 = nu1;
            }
            consume_15(u0_0, u1_0);
            consume_15(u0_1, u1_1);
            consume_15(u0_2, u1_2);
        } else if (total_kt == 2) {
            uint32_t u0_0 = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp + off0);
            uint32_t u1_0 = HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp + off1);
            wp += kt_stride;
            uint32_t u0_1 = nc_exl3_ld_weight_global<NT>(wp + off0);
            uint32_t u1_1 = nc_exl3_ld_weight_global<NT>(wp + off1);
            consume_15(u0_0, u1_0);
            consume_15(u0_1, u1_1);
        } else if (total_kt == 1) {
            consume_15(HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp + off0),
                       HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp + off1));
        }
        return;
    }

    if constexpr (K_BITS == 25) {
        const uint32_t p0 = hf::DqHalfLaneMeta<2>(lane).p0;
        const uint32_t s7 = (p0 >> 10) & 31u;
        const uint32_t s3 = (p0 >> 25) & 31u;
        auto fetch_25 = [&](const uint32_t* p, uint32_t& a7, uint32_t& b7, uint32_t& a3w, uint32_t& b3w) {
            a7  = nc_exl3_ld_weight_global<NT>(p + (p0 & 31u));
            b7  = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 5) & 31u));
            a3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 15) & 31u));
            b3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 20) & 31u));
        };
        if (total_kt > 0) {
            uint32_t u0, u1, u2, u3;
            if constexpr (HAS_PRE) { u0 = pre_reg0; u1 = pre_reg1; u2 = pre_reg2; u3 = pre_reg3; }
            else                   { fetch_25(wp, u0, u1, u2, u3); }
            wp += kt_stride;
            for (int kt = 0; kt + 1 < total_kt; ++kt) {
                uint32_t nu0, nu1, nu2, nu3;
                fetch_25(wp, nu0, nu1, nu2, nu3);
                wp += kt_stride;
                uint32_t a0, a1, a2, a3;
                nc_dq8_half_from_regs<2>(u0, u1, u2, u3, s7, s3, a0, a1, a2, a3);
                const uint32_t x0 = xp[0];
                const uint32_t x1 = xp[4];
                acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
                acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
                xp += 8;
                u0 = nu0; u1 = nu1; u2 = nu2; u3 = nu3;
            }
            uint32_t a0, a1, a2, a3;
            nc_dq8_half_from_regs<2>(u0, u1, u2, u3, s7, s3, a0, a1, a2, a3);
            const uint32_t x0 = xp[0];
            const uint32_t x1 = xp[4];
            acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
            acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
        }
        return;
    }

    const hf::Dq5LaneMeta m5(lane);
    const hf::Dq6LaneMeta m6(lane);
    for (int kt = 0; kt < total_kt; ++kt) {
        uint32_t a0, a1, a2, a3;
        hf::dq8_mul1_bits_mma_a<K_BITS, NT>(wp, lane, m5, m6, a0, a1, a2, a3);
        const uint32_t x0 = xp[0];
        const uint32_t x1 = xp[4];
        acc0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0));
        acc1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1));
        wp += kt_stride;
        xp += 8;
    }
}

// Branchless exact-CNT LDS-backed tile loop (low VGPR, 1-deep prefetch for CNT>=2, optional VarA direct-L1 & prologue pre_reg).
template <int K_BITS, int CNT, bool NT = false, bool HAS_PRE = false, bool VARA2 = true>
__device__ __forceinline__ void nc_exl3_lds_tile_loop_exact(
    const uint32_t* __restrict__ trellis_u32,
    const uint32_t* __restrict__ s_x_u32,
    int x_stride_u32,
    int n_tiles,
    int nt,
    int total_kt,
    int lane,
    float* acc0,
    float* acc1,
    uint32_t pre_reg0 = 0u,
    uint32_t pre_reg1 = 0u,
    uint32_t pre_reg2 = 0u,
    uint32_t pre_reg3 = 0u)
{
    constexpr int TILE_U32 = hf::exl3_tile_u32(K_BITS);
    const size_t kt_stride = static_cast<size_t>(n_tiles) * static_cast<size_t>(TILE_U32);
    const uint32_t* wp = trellis_u32 + static_cast<size_t>(nt) * static_cast<size_t>(TILE_U32);
    int x_off = (lane & 3);

    float r0[CNT], r1[CNT];
#pragma unroll
    for (int m = 0; m < CNT; ++m) { r0[m] = acc0[m]; r1[m] = acc1[m]; }

    auto dot_tile = [&](uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int off) {
#pragma unroll
        for (int m = 0; m < CNT; ++m) {
            const uint32_t* xp = s_x_u32 + m * x_stride_u32 + off;
            const uint32_t b0 = xp[0];
            const uint32_t b1 = xp[4];
            r0[m] = nc_exl3_dot2_f16_acc(a0, b0, nc_exl3_dot2_f16_acc(a2, b1, r0[m]));
            r1[m] = nc_exl3_dot2_f16_acc(a1, b0, nc_exl3_dot2_f16_acc(a3, b1, r1[m]));
        }
    };

    if constexpr (K_BITS == 2) {
        const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
        const uint32_t i_hi = (i_lo + 15u) & 15u;
        const uint32_t sh   = (lane & 1) ? 0u : 16u;
        if constexpr (VARA2) {
            if (total_kt > 0) {
                uint32_t lo_cur = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp + i_lo);
                uint32_t hi_cur = HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp + i_hi);
                wp += kt_stride;
                for (int kt = 0; kt + 1 < total_kt; ++kt) {
                    const uint32_t lo_nxt = nc_exl3_ld_weight_global<NT>(wp + i_lo);
                    const uint32_t hi_nxt = nc_exl3_ld_weight_global<NT>(wp + i_hi);
                    wp += kt_stride;
                    uint32_t a0, a1, a2, a3;
                    nc_dq8_2bit_from_words(lo_cur, hi_cur, sh, a0, a1, a2, a3);
                    dot_tile(a0, a1, a2, a3, x_off);
                    x_off += 8;
                    lo_cur = lo_nxt; hi_cur = hi_nxt;
                }
                uint32_t a0, a1, a2, a3;
                nc_dq8_2bit_from_words(lo_cur, hi_cur, sh, a0, a1, a2, a3);
                dot_tile(a0, a1, a2, a3, x_off);
            }
        } else {
            (void)pre_reg1;
            const size_t lane_off = ((lane >= 16) ? kt_stride : 0ULL) + static_cast<size_t>(lane & 15);
            const size_t pair_stride = kt_stride << 1;
            const int n_pairs = total_kt >> 1;

            auto consume_pair = [&](uint32_t reg_val) {
                uint32_t a0, a1, a2, a3;
                nc_dq8_2bit_from_pair<0>(reg_val, i_lo, i_hi, sh, a0, a1, a2, a3);
                dot_tile(a0, a1, a2, a3, x_off);
                nc_dq8_2bit_from_pair<1>(reg_val, i_lo, i_hi, sh, a0, a1, a2, a3);
                dot_tile(a0, a1, a2, a3, x_off + 8);
                x_off += 16;
            };

            if (n_pairs > 0) {
                uint32_t reg_cur = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp + lane_off);
                wp += pair_stride;
                for (int p = 0; p + 1 < n_pairs; ++p) {
                    const uint32_t reg_nxt = nc_exl3_ld_weight_global<NT>(wp + lane_off);
                    wp += pair_stride;
                    consume_pair(reg_cur);
                    reg_cur = reg_nxt;
                }
                consume_pair(reg_cur);
            }
        }
    } else if constexpr (K_BITS == 3) {
        const hf::Dq3LaneMeta m3(lane);
        if (total_kt > 0) {
            uint32_t u0 = nc_exl3_ld_weight_global<NT>(wp + m3.idx0);
            uint32_t u1 = nc_exl3_ld_weight_global<NT>(wp + m3.idx1);
            uint32_t u2 = nc_exl3_ld_weight_global<NT>(wp + m3.idx2);
            wp += kt_stride;
            for (int kt = 0; kt + 1 < total_kt; ++kt) {
                const uint32_t nu0 = nc_exl3_ld_weight_global<NT>(wp + m3.idx0);
                const uint32_t nu1 = nc_exl3_ld_weight_global<NT>(wp + m3.idx1);
                const uint32_t nu2 = nc_exl3_ld_weight_global<NT>(wp + m3.idx2);
                wp += kt_stride;
                uint32_t a0, a1, a2, a3;
                nc_dq8_3bit_from_regs(u0, u1, u2, m3.sh, a0, a1, a2, a3);
                dot_tile(a0, a1, a2, a3, x_off);
                x_off += 8;
                u0 = nu0; u1 = nu1; u2 = nu2;
            }
            uint32_t a0, a1, a2, a3;
            nc_dq8_3bit_from_regs(u0, u1, u2, m3.sh, a0, a1, a2, a3);
            dot_tile(a0, a1, a2, a3, x_off);
        }
    } else if constexpr (K_BITS == 15) {
        const uint32_t p15 = nc_pack_bf15_meta(lane);
        const uint32_t off0 = p15 & 31u;
        const uint32_t off1 = (p15 >> 5) & 31u;
        const uint32_t sh   = (p15 >> 10) & 31u;
        auto consume_15 = [&](uint32_t r0, uint32_t r1) {
            uint32_t a0, a1, a2, a3;
            nc_dq8_15bit_from_2u32(r0, r1, sh, a0, a1, a2, a3);
            dot_tile(a0, a1, a2, a3, x_off);
            x_off += 8;
        };
        if (total_kt >= 2) {
            uint32_t u0_0 = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp + off0);
            uint32_t u1_0 = HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp + off1);
            wp += kt_stride;
            uint32_t u0_1 = nc_exl3_ld_weight_global<NT>(wp + off0);
            uint32_t u1_1 = nc_exl3_ld_weight_global<NT>(wp + off1);
            wp += kt_stride;
            for (int kt = 0; kt + 2 < total_kt; ++kt) {
                const uint32_t nu0 = nc_exl3_ld_weight_global<NT>(wp + off0);
                const uint32_t nu1 = nc_exl3_ld_weight_global<NT>(wp + off1);
                wp += kt_stride;
                consume_15(u0_0, u1_0);
                u0_0 = u0_1; u1_0 = u1_1;
                u0_1 = nu0;  u1_1 = nu1;
            }
            consume_15(u0_0, u1_0);
            consume_15(u0_1, u1_1);
        } else if (total_kt == 1) {
            consume_15(HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp + off0),
                       HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp + off1));
        }
    } else if constexpr (K_BITS == 25) {
        const uint32_t p0 = hf::DqHalfLaneMeta<2>(lane).p0;
        const uint32_t s7 = (p0 >> 10) & 31u;
        const uint32_t s3 = (p0 >> 25) & 31u;
        auto fetch_25 = [&](const uint32_t* p, uint32_t& a7, uint32_t& b7, uint32_t& a3w, uint32_t& b3w) {
            a7  = nc_exl3_ld_weight_global<NT>(p + (p0 & 31u));
            b7  = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 5) & 31u));
            a3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 15) & 31u));
            b3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 20) & 31u));
        };
        if (total_kt > 0) {
            uint32_t u0, u1, u2, u3;
            if constexpr (HAS_PRE) { u0 = pre_reg0; u1 = pre_reg1; u2 = pre_reg2; u3 = pre_reg3; }
            else                   { fetch_25(wp, u0, u1, u2, u3); }
            wp += kt_stride;
            for (int kt = 0; kt + 1 < total_kt; ++kt) {
                uint32_t nu0, nu1, nu2, nu3;
                fetch_25(wp, nu0, nu1, nu2, nu3);
                wp += kt_stride;
                uint32_t a0, a1, a2, a3;
                nc_dq8_half_from_regs<2>(u0, u1, u2, u3, s7, s3, a0, a1, a2, a3);
                dot_tile(a0, a1, a2, a3, x_off);
                x_off += 8;
                u0 = nu0; u1 = nu1; u2 = nu2; u3 = nu3;
            }
            uint32_t a0, a1, a2, a3;
            nc_dq8_half_from_regs<2>(u0, u1, u2, u3, s7, s3, a0, a1, a2, a3);
            dot_tile(a0, a1, a2, a3, x_off);
        }
    } else {
        const hf::Dq5LaneMeta m5(lane);
        const hf::Dq6LaneMeta m6(lane);
        for (int kt = 0; kt < total_kt; ++kt) {
            uint32_t a0, a1, a2, a3;
            hf::dq8_mul1_bits_mma_a<K_BITS, NT>(wp, lane, m5, m6, a0, a1, a2, a3);
            dot_tile(a0, a1, a2, a3, x_off);
            x_off += 8;
            wp += kt_stride;
        }
    }
#pragma unroll
    for (int m = 0; m < CNT; ++m) { acc0[m] = r0[m]; acc1[m] = r1[m]; }
}

// Multi-token LDS-backed tile loop: specializes cnt==2 (common 50% overlap) + branchless MAX_M clamped!
template <int K_BITS, int MAX_M, bool NT = false, bool HAS_PRE = false, bool VARA2 = true>
__device__ __forceinline__ void nc_exl3_lds_tile_loop_grouped(
    const uint32_t* __restrict__ trellis_u32,
    const uint32_t* __restrict__ s_x_u32,
    int x_stride_u32,
    int cnt,
    int n_tiles,
    int nt,
    int total_kt,
    int lane,
    float acc0[MAX_M],
    float acc1[MAX_M],
    uint32_t pre_reg0 = 0u,
    uint32_t pre_reg1 = 0u,
    uint32_t pre_reg2 = 0u,
    uint32_t pre_reg3 = 0u)
{
    if (cnt == 2) {
        nc_exl3_lds_tile_loop_exact<K_BITS, 2, NT, HAS_PRE, VARA2>(trellis_u32, s_x_u32, x_stride_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1, pre_reg2, pre_reg3);
        return;
    }
    if constexpr (MAX_M >= 3) {
        if (cnt == 3) {
            nc_exl3_lds_tile_loop_exact<K_BITS, 3, NT, HAS_PRE, VARA2>(trellis_u32, s_x_u32, x_stride_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1, pre_reg2, pre_reg3);
            return;
        }
    }
    if constexpr (MAX_M == 4) {
        if (cnt == 4) {
            nc_exl3_lds_tile_loop_exact<K_BITS, 4, NT, HAS_PRE, VARA2>(trellis_u32, s_x_u32, x_stride_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1, pre_reg2, pre_reg3);
            return;
        }
    }

    constexpr int TILE_U32 = hf::exl3_tile_u32(K_BITS);
    const size_t kt_stride = static_cast<size_t>(n_tiles) * static_cast<size_t>(TILE_U32);
    const uint32_t* wp = trellis_u32 + static_cast<size_t>(nt) * static_cast<size_t>(TILE_U32);
    int x_off = (lane & 3);

    int roff[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) roff[m] = ((m < cnt) ? m : 0) * x_stride_u32;

    auto dot_tile = [&](uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int off) {
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            const uint32_t* xp = s_x_u32 + roff[m] + off;
            const uint32_t b0 = xp[0];
            const uint32_t b1 = xp[4];
            acc0[m] = nc_exl3_dot2_f16_acc(a0, b0, nc_exl3_dot2_f16_acc(a2, b1, acc0[m]));
            acc1[m] = nc_exl3_dot2_f16_acc(a1, b0, nc_exl3_dot2_f16_acc(a3, b1, acc1[m]));
        }
    };

    if constexpr (K_BITS == 2) {
        const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
        const uint32_t i_hi = (i_lo + 15u) & 15u;
        const uint32_t sh   = (lane & 1) ? 0u : 16u;
        if constexpr (VARA2) {
            if (total_kt > 0) {
                uint32_t lo_cur = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp + i_lo);
                uint32_t hi_cur = HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp + i_hi);
                wp += kt_stride;
                for (int kt = 0; kt + 1 < total_kt; ++kt) {
                    const uint32_t lo_nxt = nc_exl3_ld_weight_global<NT>(wp + i_lo);
                    const uint32_t hi_nxt = nc_exl3_ld_weight_global<NT>(wp + i_hi);
                    wp += kt_stride;
                    uint32_t a0, a1, a2, a3;
                    nc_dq8_2bit_from_words(lo_cur, hi_cur, sh, a0, a1, a2, a3);
                    dot_tile(a0, a1, a2, a3, x_off);
                    x_off += 8;
                    lo_cur = lo_nxt; hi_cur = hi_nxt;
                }
                uint32_t a0, a1, a2, a3;
                nc_dq8_2bit_from_words(lo_cur, hi_cur, sh, a0, a1, a2, a3);
                dot_tile(a0, a1, a2, a3, x_off);
            }
            return;
        }
        (void)pre_reg1;
        const size_t lane_off = ((lane >= 16) ? kt_stride : 0ULL) + static_cast<size_t>(lane & 15);
        const size_t pair_stride = kt_stride << 1;
        const int n_pairs = total_kt >> 1;
        if (n_pairs > 0) {
            uint32_t reg_cur = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp + lane_off);
            wp += pair_stride;
            for (int p = 0; p + 1 < n_pairs; ++p) {
                const uint32_t reg_nxt = nc_exl3_ld_weight_global<NT>(wp + lane_off);
                wp += pair_stride;
                uint32_t a0, a1, a2, a3;
                nc_dq8_2bit_from_pair<0>(reg_cur, i_lo, i_hi, sh, a0, a1, a2, a3);
                dot_tile(a0, a1, a2, a3, x_off);
                nc_dq8_2bit_from_pair<1>(reg_cur, i_lo, i_hi, sh, a0, a1, a2, a3);
                dot_tile(a0, a1, a2, a3, x_off + 8);
                x_off += 16;
                reg_cur = reg_nxt;
            }
            uint32_t a0, a1, a2, a3;
            nc_dq8_2bit_from_pair<0>(reg_cur, i_lo, i_hi, sh, a0, a1, a2, a3);
            dot_tile(a0, a1, a2, a3, x_off);
            nc_dq8_2bit_from_pair<1>(reg_cur, i_lo, i_hi, sh, a0, a1, a2, a3);
            dot_tile(a0, a1, a2, a3, x_off + 8);
        }
        return;
    }

    if constexpr (K_BITS == 3) {
        const hf::Dq3LaneMeta m3(lane);
        if (total_kt > 0) {
            uint32_t u0 = nc_exl3_ld_weight_global<NT>(wp + m3.idx0);
            uint32_t u1 = nc_exl3_ld_weight_global<NT>(wp + m3.idx1);
            uint32_t u2 = nc_exl3_ld_weight_global<NT>(wp + m3.idx2);
            wp += kt_stride;
            for (int kt = 0; kt + 1 < total_kt; ++kt) {
                const uint32_t nu0 = nc_exl3_ld_weight_global<NT>(wp + m3.idx0);
                const uint32_t nu1 = nc_exl3_ld_weight_global<NT>(wp + m3.idx1);
                const uint32_t nu2 = nc_exl3_ld_weight_global<NT>(wp + m3.idx2);
                wp += kt_stride;
                uint32_t a0, a1, a2, a3;
                nc_dq8_3bit_from_regs(u0, u1, u2, m3.sh, a0, a1, a2, a3);
                dot_tile(a0, a1, a2, a3, x_off);
                x_off += 8;
                u0 = nu0; u1 = nu1; u2 = nu2;
            }
            uint32_t a0, a1, a2, a3;
            nc_dq8_3bit_from_regs(u0, u1, u2, m3.sh, a0, a1, a2, a3);
            dot_tile(a0, a1, a2, a3, x_off);
        }
        return;
    }

    if constexpr (K_BITS == 15) {
        const uint32_t p15 = nc_pack_bf15_meta(lane);
        const uint32_t off0 = p15 & 31u;
        const uint32_t off1 = (p15 >> 5) & 31u;
        const uint32_t sh   = (p15 >> 10) & 31u;
        auto consume_15 = [&](uint32_t r0, uint32_t r1) {
            uint32_t a0, a1, a2, a3;
            nc_dq8_15bit_from_2u32(r0, r1, sh, a0, a1, a2, a3);
            dot_tile(a0, a1, a2, a3, x_off);
            x_off += 8;
        };
        if (total_kt >= 2) {
            uint32_t u0_0 = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp + off0);
            uint32_t u1_0 = HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp + off1);
            wp += kt_stride;
            uint32_t u0_1 = nc_exl3_ld_weight_global<NT>(wp + off0);
            uint32_t u1_1 = nc_exl3_ld_weight_global<NT>(wp + off1);
            wp += kt_stride;
            for (int kt = 0; kt + 2 < total_kt; ++kt) {
                const uint32_t nu0 = nc_exl3_ld_weight_global<NT>(wp + off0);
                const uint32_t nu1 = nc_exl3_ld_weight_global<NT>(wp + off1);
                wp += kt_stride;
                consume_15(u0_0, u1_0);
                u0_0 = u0_1; u1_0 = u1_1;
                u0_1 = nu0;  u1_1 = nu1;
            }
            consume_15(u0_0, u1_0);
            consume_15(u0_1, u1_1);
        } else if (total_kt == 1) {
            consume_15(HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp + off0),
                       HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp + off1));
        }
        return;
    }

    if constexpr (K_BITS == 25) {
        const uint32_t p0 = hf::DqHalfLaneMeta<2>(lane).p0;
        const uint32_t s7 = (p0 >> 10) & 31u;
        const uint32_t s3 = (p0 >> 25) & 31u;
        auto fetch_25 = [&](const uint32_t* p, uint32_t& a7, uint32_t& b7, uint32_t& a3w, uint32_t& b3w) {
            a7  = nc_exl3_ld_weight_global<NT>(p + (p0 & 31u));
            b7  = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 5) & 31u));
            a3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 15) & 31u));
            b3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 20) & 31u));
        };
        if (total_kt > 0) {
            uint32_t u0, u1, u2, u3;
            if constexpr (HAS_PRE) { u0 = pre_reg0; u1 = pre_reg1; u2 = pre_reg2; u3 = pre_reg3; }
            else                   { fetch_25(wp, u0, u1, u2, u3); }
            wp += kt_stride;
            for (int kt = 0; kt + 1 < total_kt; ++kt) {
                uint32_t nu0, nu1, nu2, nu3;
                fetch_25(wp, nu0, nu1, nu2, nu3);
                wp += kt_stride;
                uint32_t a0, a1, a2, a3;
                nc_dq8_half_from_regs<2>(u0, u1, u2, u3, s7, s3, a0, a1, a2, a3);
                dot_tile(a0, a1, a2, a3, x_off);
                x_off += 8;
                u0 = nu0; u1 = nu1; u2 = nu2; u3 = nu3;
            }
            uint32_t a0, a1, a2, a3;
            nc_dq8_half_from_regs<2>(u0, u1, u2, u3, s7, s3, a0, a1, a2, a3);
            dot_tile(a0, a1, a2, a3, x_off);
        }
        return;
    }

    const hf::Dq5LaneMeta m5(lane);
    const hf::Dq6LaneMeta m6(lane);
    for (int kt = 0; kt < total_kt; ++kt) {
        uint32_t a0, a1, a2, a3;
        hf::dq8_mul1_bits_mma_a<K_BITS, NT>(wp, lane, m5, m6, a0, a1, a2, a3);
        dot_tile(a0, a1, a2, a3, x_off);
        x_off += 8;
        wp += kt_stride;
    }
}

// Low-VGPR branchless split-K tile loop for W2 (keeps <=48 VGPRs for max occupancy!):
// Specializes cnt==2 and uses single base pointer + SGPR pair offsets (0 x_ptrs[] VGPR bloat!).
// Supports X_PREFETCH 1-deep register ring and FROM_LDS (zero-bank-conflict broadcast from s_a1).
template <int K_BITS, int CNT, bool NT = false, bool X_PREFETCH = false, bool FROM_LDS = false, bool VARA2 = true>
__device__ __forceinline__ void nc_exl3_splitk_tile_loop_exact(
    const uint32_t* __restrict__ trellis_u32,
    const uint32_t* __restrict__ in_rot_u32,
    const int32_t* pair_ids,
    int cnt,
    int K_DIM,
    int n_tiles,
    int nt,
    int k_start,
    int k_end,
    int lane,
    float* acc0,
    float* acc1,
    int x_row_u32 = 0)
{
    constexpr int TILE_U32 = hf::exl3_tile_u32(K_BITS);
    const size_t kt_stride = static_cast<size_t>(n_tiles) * static_cast<size_t>(TILE_U32);
    const uint32_t* wp = trellis_u32 + (static_cast<size_t>(k_start) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt)) * static_cast<size_t>(TILE_U32);
    const size_t row_u32 = FROM_LDS ? static_cast<size_t>(x_row_u32) : static_cast<size_t>(K_DIM >> 1);
    const uint32_t* x_base = in_rot_u32 + (FROM_LDS ? 0 : (k_start << 3)) + (lane & 3);
    size_t p_off[CNT];
#pragma unroll
    for (int m = 0; m < CNT; ++m) {
        if constexpr (FROM_LDS) {
            const int rm = (m < cnt) ? m : 0;
            p_off[m] = static_cast<size_t>(rm) * row_u32;
        } else {
            const int pm = (m < cnt) ? pair_ids[m] : pair_ids[0];
            p_off[m] = static_cast<size_t>(pm) * row_u32;
        }
    }

    auto ld_x = [](const uint32_t* p) -> uint32_t {
        if constexpr (FROM_LDS) return *p;
        else                    return __ldg(p);
    };

    float r0[CNT], r1[CNT];
#pragma unroll
    for (int m = 0; m < CNT; ++m) { r0[m] = acc0[m]; r1[m] = acc1[m]; }

    const int n_kt = k_end - k_start;
    uint32_t xb0[CNT], xb1[CNT];
    if constexpr (X_PREFETCH) {
        if (n_kt > 0) {
#pragma unroll
            for (int m = 0; m < CNT; ++m) {
                const uint32_t* xp = x_base + p_off[m];
                xb0[m] = ld_x(xp);
                xb1[m] = ld_x(xp + 4);
            }
        }
    }

    auto dot_tile_off = [&](uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int off, bool prefetch_next) {
        if constexpr (X_PREFETCH) {
            uint32_t b0[CNT], b1[CNT];
#pragma unroll
            for (int m = 0; m < CNT; ++m) { b0[m] = xb0[m]; b1[m] = xb1[m]; }
            if (prefetch_next) {
#pragma unroll
                for (int m = 0; m < CNT; ++m) {
                    const uint32_t* xp = x_base + p_off[m] + off + 8;
                    xb0[m] = ld_x(xp);
                    xb1[m] = ld_x(xp + 4);
                }
            }
#pragma unroll
            for (int m = 0; m < CNT; ++m) {
                r0[m] = nc_exl3_dot2_f16_acc(a0, b0[m], nc_exl3_dot2_f16_acc(a2, b1[m], r0[m]));
                r1[m] = nc_exl3_dot2_f16_acc(a1, b0[m], nc_exl3_dot2_f16_acc(a3, b1[m], r1[m]));
            }
        } else {
            (void)prefetch_next;
#pragma unroll
            for (int m = 0; m < CNT; ++m) {
                const uint32_t* xp = x_base + p_off[m] + off;
                const uint32_t b0 = ld_x(xp);
                const uint32_t b1 = ld_x(xp + 4);
                r0[m] = nc_exl3_dot2_f16_acc(a0, b0, nc_exl3_dot2_f16_acc(a2, b1, r0[m]));
                r1[m] = nc_exl3_dot2_f16_acc(a1, b0, nc_exl3_dot2_f16_acc(a3, b1, r1[m]));
            }
        }
    };

    if constexpr (K_BITS == 2) {
        const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
        const uint32_t i_hi = (i_lo + 15u) & 15u;
        const uint32_t sh   = (lane & 1) ? 0u : 16u;
        if constexpr (VARA2) {
            if (n_kt > 0) {
                uint32_t lo_cur = nc_exl3_ld_weight_global<NT>(wp + i_lo);
                uint32_t hi_cur = nc_exl3_ld_weight_global<NT>(wp + i_hi);
                wp += kt_stride;
                for (int i = 0; i + 1 < n_kt; ++i) {
                    const uint32_t lo_nxt = nc_exl3_ld_weight_global<NT>(wp + i_lo);
                    const uint32_t hi_nxt = nc_exl3_ld_weight_global<NT>(wp + i_hi);
                    wp += kt_stride;
                    uint32_t a0, a1, a2, a3;
                    nc_dq8_2bit_from_words(lo_cur, hi_cur, sh, a0, a1, a2, a3);
                    dot_tile_off(a0, a1, a2, a3, 0, true);
                    x_base += 8;
                    lo_cur = lo_nxt; hi_cur = hi_nxt;
                }
                uint32_t a0, a1, a2, a3;
                nc_dq8_2bit_from_words(lo_cur, hi_cur, sh, a0, a1, a2, a3);
                dot_tile_off(a0, a1, a2, a3, 0, false);
            }
        } else {
            const size_t lane_off = ((lane >= 16) ? kt_stride : 0ULL) + static_cast<size_t>(lane & 15);
            const size_t pair_stride = kt_stride << 1;
            const int n_pairs = n_kt >> 1;
            const bool has_tail = (n_kt & 1) != 0;

            auto consume_pair = [&](uint32_t reg_val, bool has_next_after_pair) {
                uint32_t a0, a1, a2, a3;
                nc_dq8_2bit_from_pair<0>(reg_val, i_lo, i_hi, sh, a0, a1, a2, a3);
                dot_tile_off(a0, a1, a2, a3, 0, true);
                nc_dq8_2bit_from_pair<1>(reg_val, i_lo, i_hi, sh, a0, a1, a2, a3);
                dot_tile_off(a0, a1, a2, a3, 8, has_next_after_pair);
                x_base += 16;
            };

            if (n_pairs > 0) {
                uint32_t reg_cur = nc_exl3_ld_weight_global<NT>(wp + lane_off);
                wp += pair_stride;
                for (int p = 0; p + 1 < n_pairs; ++p) {
                    const uint32_t reg_nxt = nc_exl3_ld_weight_global<NT>(wp + lane_off);
                    wp += pair_stride;
                    consume_pair(reg_cur, true);
                    reg_cur = reg_nxt;
                }
                consume_pair(reg_cur, has_tail);
            }
            if (has_tail) {
                const uint32_t* wp_tail = trellis_u32 + (static_cast<size_t>(k_end - 1) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt)) * static_cast<size_t>(TILE_U32);
                const uint32_t reg_b = (lane < 16) ? nc_exl3_ld_weight_global<NT>(wp_tail + lane) : 0u;
                uint32_t a0, a1, a2, a3;
                hf::dq8_mul1_2bit_reg_mma_a(reg_b, lane, a0, a1, a2, a3);
                dot_tile_off(a0, a1, a2, a3, 0, false);
            }
        }
    } else if constexpr (K_BITS == 3) {
        const hf::Dq3LaneMeta m3(lane);
        if (n_kt > 0) {
            uint32_t u0 = nc_exl3_ld_weight_global<NT>(wp + m3.idx0);
            uint32_t u1 = nc_exl3_ld_weight_global<NT>(wp + m3.idx1);
            uint32_t u2 = nc_exl3_ld_weight_global<NT>(wp + m3.idx2);
            wp += kt_stride;
            for (int i = 0; i + 1 < n_kt; ++i) {
                const uint32_t nu0 = nc_exl3_ld_weight_global<NT>(wp + m3.idx0);
                const uint32_t nu1 = nc_exl3_ld_weight_global<NT>(wp + m3.idx1);
                const uint32_t nu2 = nc_exl3_ld_weight_global<NT>(wp + m3.idx2);
                wp += kt_stride;
                uint32_t a0, a1, a2, a3;
                nc_dq8_3bit_from_regs(u0, u1, u2, m3.sh, a0, a1, a2, a3);
                dot_tile_off(a0, a1, a2, a3, 0, true);
                x_base += 8;
                u0 = nu0; u1 = nu1; u2 = nu2;
            }
            uint32_t a0, a1, a2, a3;
            nc_dq8_3bit_from_regs(u0, u1, u2, m3.sh, a0, a1, a2, a3);
            dot_tile_off(a0, a1, a2, a3, 0, false);
        }
    } else if constexpr (K_BITS == 15) {
        const uint32_t p15 = nc_pack_bf15_meta(lane);
        const uint32_t off0 = p15 & 31u;
        const uint32_t off1 = (p15 >> 5) & 31u;
        const uint32_t sh   = (p15 >> 10) & 31u;
        auto consume_15 = [&](uint32_t r0, uint32_t r1, bool pref) {
            uint32_t a0, a1, a2, a3;
            nc_dq8_15bit_from_2u32(r0, r1, sh, a0, a1, a2, a3);
            dot_tile_off(a0, a1, a2, a3, 0, pref);
            x_base += 8;
        };
        if (n_kt >= 2) {
            uint32_t u0_0 = nc_exl3_ld_weight_global<NT>(wp + off0);
            uint32_t u1_0 = nc_exl3_ld_weight_global<NT>(wp + off1);
            wp += kt_stride;
            uint32_t u0_1 = nc_exl3_ld_weight_global<NT>(wp + off0);
            uint32_t u1_1 = nc_exl3_ld_weight_global<NT>(wp + off1);
            wp += kt_stride;
            for (int i = 0; i + 2 < n_kt; ++i) {
                const uint32_t nu0 = nc_exl3_ld_weight_global<NT>(wp + off0);
                const uint32_t nu1 = nc_exl3_ld_weight_global<NT>(wp + off1);
                wp += kt_stride;
                consume_15(u0_0, u1_0, true);
                u0_0 = u0_1; u1_0 = u1_1;
                u0_1 = nu0;  u1_1 = nu1;
            }
            consume_15(u0_0, u1_0, true);
            consume_15(u0_1, u1_1, false);
        } else if (n_kt == 1) {
            consume_15(nc_exl3_ld_weight_global<NT>(wp + off0),
                       nc_exl3_ld_weight_global<NT>(wp + off1), false);
        }
    } else if constexpr (K_BITS == 25) {
        const uint32_t p0 = hf::DqHalfLaneMeta<2>(lane).p0;
        const uint32_t s7 = (p0 >> 10) & 31u;
        const uint32_t s3 = (p0 >> 25) & 31u;
        auto fetch_25 = [&](const uint32_t* p, uint32_t& a7, uint32_t& b7, uint32_t& a3w, uint32_t& b3w) {
            a7  = nc_exl3_ld_weight_global<NT>(p + (p0 & 31u));
            b7  = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 5) & 31u));
            a3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 15) & 31u));
            b3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 20) & 31u));
        };
        if (n_kt > 0) {
            uint32_t u0, u1, u2, u3;
            fetch_25(wp, u0, u1, u2, u3);
            wp += kt_stride;
            for (int i = 0; i + 1 < n_kt; ++i) {
                uint32_t nu0, nu1, nu2, nu3;
                fetch_25(wp, nu0, nu1, nu2, nu3);
                wp += kt_stride;
                uint32_t a0, a1, a2, a3;
                nc_dq8_half_from_regs<2>(u0, u1, u2, u3, s7, s3, a0, a1, a2, a3);
                dot_tile_off(a0, a1, a2, a3, 0, true);
                x_base += 8;
                u0 = nu0; u1 = nu1; u2 = nu2; u3 = nu3;
            }
            uint32_t a0, a1, a2, a3;
            nc_dq8_half_from_regs<2>(u0, u1, u2, u3, s7, s3, a0, a1, a2, a3);
            dot_tile_off(a0, a1, a2, a3, 0, false);
        }
    } else {
        const hf::Dq5LaneMeta m5(lane);
        const hf::Dq6LaneMeta m6(lane);
        for (int i = 0; i < n_kt; ++i) {
            uint32_t a0, a1, a2, a3;
            hf::dq8_mul1_bits_mma_a<K_BITS, NT>(wp, lane, m5, m6, a0, a1, a2, a3);
            dot_tile_off(a0, a1, a2, a3, 0, i + 1 < n_kt);
            x_base += 8;
            wp += kt_stride;
        }
    }
#pragma unroll
    for (int m = 0; m < CNT; ++m) { acc0[m] = r0[m]; acc1[m] = r1[m]; }
}

template <int K_BITS, int MAX_M, bool NT = false, bool X_PREFETCH = false, bool FROM_LDS = false, bool VARA2 = true>
__device__ __forceinline__ void nc_exl3_splitk_tile_loop_grouped(
    const uint32_t* __restrict__ trellis_u32,
    const uint32_t* __restrict__ in_rot_u32,
    const int32_t pair_ids[MAX_M],
    int cnt,
    int K_DIM,
    int n_tiles,
    int nt,
    int k_start,
    int k_end,
    int lane,
    float acc0[MAX_M],
    float acc1[MAX_M],
    int x_row_u32 = 0)
{
    if (cnt == 2) {
        nc_exl3_splitk_tile_loop_exact<K_BITS, 2, NT, X_PREFETCH, FROM_LDS, VARA2>(
            trellis_u32, in_rot_u32, pair_ids, 2, K_DIM, n_tiles, nt, k_start, k_end, lane, acc0, acc1, x_row_u32);
        return;
    }
    if constexpr (MAX_M >= 3) {
        if (cnt == 3) {
            nc_exl3_splitk_tile_loop_exact<K_BITS, 3, NT, X_PREFETCH, FROM_LDS, VARA2>(
                trellis_u32, in_rot_u32, pair_ids, 3, K_DIM, n_tiles, nt, k_start, k_end, lane, acc0, acc1, x_row_u32);
            return;
        }
    }
    nc_exl3_splitk_tile_loop_exact<K_BITS, MAX_M, NT, X_PREFETCH, FROM_LDS, VARA2>(
        trellis_u32, in_rot_u32, pair_ids, cnt, K_DIM, n_tiles, nt, k_start, k_end, lane, acc0, acc1, x_row_u32);
}

// 2-N-Tile/Warp Grouped Split-K W2 Loop for M=2..4:
//   - Loads a1_rot ONCE per (k-tile, m) and reuses across BOTH nt0 and nt0+1!
//   - 2-bit: VarA direct-L1 (zero __shfl_sync / ds_bpermute) or 128B shuffle pair!
//   - 3-bit: 1-deep prefetch across both nt0 & nt0+1!
//   - X_PREFETCH: 1-deep activation register ring overlapping loads with weight dq8 & MACs!
//   - FROM_LDS: zero-bank-conflict broadcast from cooperatively staged s_a1 slice!
//   - HALF the CTAs (L>>7 vs L>>6) and HALF the global a1_rot traffic!
template <int K_BITS, int CNT, bool NT = false, bool X_PREFETCH = false, bool FROM_LDS = false, bool VARA2 = true>
__device__ __forceinline__ void nc_exl3_splitk_tile_loop_2n_exact(
    const uint32_t* __restrict__ trellis_u32,
    const uint32_t* __restrict__ in_rot_u32,
    const int32_t* pair_ids,
    int cnt,
    int K_DIM,
    int n_tiles,
    int nt0,
    int k_start,
    int k_end,
    int lane,
    float* acc0_0, float* acc1_0,
    float* acc0_1, float* acc1_1,
    int x_row_u32 = 0)
{
    constexpr int TILE_U32 = hf::exl3_tile_u32(K_BITS);
    const size_t kt_stride = static_cast<size_t>(n_tiles) * static_cast<size_t>(TILE_U32);
    const uint32_t* wp0 = trellis_u32 + (static_cast<size_t>(k_start) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt0)) * static_cast<size_t>(TILE_U32);
    const size_t row_u32 = FROM_LDS ? static_cast<size_t>(x_row_u32) : static_cast<size_t>(K_DIM >> 1);
    const uint32_t* x_base = in_rot_u32 + (FROM_LDS ? 0 : (k_start << 3)) + (lane & 3);
    const int n_kt = k_end - k_start;

    size_t p_off[CNT];
#pragma unroll
    for (int m = 0; m < CNT; ++m) {
        if constexpr (FROM_LDS) {
            const int rm = (m < cnt) ? m : 0;
            p_off[m] = static_cast<size_t>(rm) * row_u32;
        } else {
            const int pm = (m < cnt) ? pair_ids[m] : pair_ids[0];
            p_off[m] = static_cast<size_t>(pm) * row_u32;
        }
    }

    auto ld_x = [](const uint32_t* p) -> uint32_t {
        if constexpr (FROM_LDS) return *p;
        else                    return __ldg(p);
    };

    float r0_0[CNT], r1_0[CNT], r0_1[CNT], r1_1[CNT];
#pragma unroll
    for (int m = 0; m < CNT; ++m) {
        r0_0[m] = acc0_0[m]; r1_0[m] = acc1_0[m];
        r0_1[m] = acc0_1[m]; r1_1[m] = acc1_1[m];
    }

    uint32_t xb0[CNT], xb1[CNT];
    if constexpr (X_PREFETCH) {
        if (n_kt > 0) {
#pragma unroll
            for (int m = 0; m < CNT; ++m) {
                const uint32_t* xp = x_base + p_off[m];
                xb0[m] = ld_x(xp);
                xb1[m] = ld_x(xp + 4);
            }
        }
    }

    auto load_and_prefetch = [&](uint32_t b0[CNT], uint32_t b1[CNT], bool has_next) {
        if constexpr (X_PREFETCH) {
#pragma unroll
            for (int m = 0; m < CNT; ++m) { b0[m] = xb0[m]; b1[m] = xb1[m]; }
            if (has_next) {
#pragma unroll
                for (int m = 0; m < CNT; ++m) {
                    const uint32_t* xp = x_base + p_off[m] + 8;
                    xb0[m] = ld_x(xp);
                    xb1[m] = ld_x(xp + 4);
                }
            }
        } else {
            (void)has_next;
#pragma unroll
            for (int m = 0; m < CNT; ++m) {
                const uint32_t* xp = x_base + p_off[m];
                b0[m] = ld_x(xp);
                b1[m] = ld_x(xp + 4);
            }
        }
        x_base += 8;
    };

    auto dot_2n_regs = [&](uint32_t a0_0, uint32_t a1_0, uint32_t a2_0, uint32_t a3_0,
                           uint32_t a0_1, uint32_t a1_1, uint32_t a2_1, uint32_t a3_1,
                           const uint32_t b0[CNT], const uint32_t b1[CNT]) {
#pragma unroll
        for (int m = 0; m < CNT; ++m) {
            r0_0[m] = nc_exl3_dot2_f16_acc(a0_0, b0[m], nc_exl3_dot2_f16_acc(a2_0, b1[m], r0_0[m]));
            r1_0[m] = nc_exl3_dot2_f16_acc(a1_0, b0[m], nc_exl3_dot2_f16_acc(a3_0, b1[m], r1_0[m]));
            r0_1[m] = nc_exl3_dot2_f16_acc(a0_1, b0[m], nc_exl3_dot2_f16_acc(a2_1, b1[m], r0_1[m]));
            r1_1[m] = nc_exl3_dot2_f16_acc(a1_1, b0[m], nc_exl3_dot2_f16_acc(a3_1, b1[m], r1_1[m]));
        }
    };

    if constexpr (K_BITS == 2) {
        const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
        const uint32_t i_hi = (i_lo + 15u) & 15u;
        const uint32_t sh   = (lane & 1) ? 0u : 16u;
        if constexpr (VARA2) {
            if (n_kt > 0) {
                const uint32_t* wp1 = wp0 + TILE_U32;
                uint32_t lo0 = nc_exl3_ld_weight_global<NT>(wp0 + i_lo);
                uint32_t hi0 = nc_exl3_ld_weight_global<NT>(wp0 + i_hi);
                uint32_t lo1 = nc_exl3_ld_weight_global<NT>(wp1 + i_lo);
                uint32_t hi1 = nc_exl3_ld_weight_global<NT>(wp1 + i_hi);
                wp0 += kt_stride;
                for (int kt = 0; kt + 1 < n_kt; ++kt) {
                    uint32_t b0[CNT], b1[CNT];
                    load_and_prefetch(b0, b1, true);
                    const uint32_t* np1 = wp0 + TILE_U32;
                    const uint32_t nlo0 = nc_exl3_ld_weight_global<NT>(wp0 + i_lo);
                    const uint32_t nhi0 = nc_exl3_ld_weight_global<NT>(wp0 + i_hi);
                    const uint32_t nlo1 = nc_exl3_ld_weight_global<NT>(np1 + i_lo);
                    const uint32_t nhi1 = nc_exl3_ld_weight_global<NT>(np1 + i_hi);
                    wp0 += kt_stride;
                    uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
                    nc_dq8_2bit_from_words(lo0, hi0, sh, a0_0, a1_0, a2_0, a3_0);
                    nc_dq8_2bit_from_words(lo1, hi1, sh, a0_1, a1_1, a2_1, a3_1);
                    dot_2n_regs(a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1, b0, b1);
                    lo0 = nlo0; hi0 = nhi0;
                    lo1 = nlo1; hi1 = nhi1;
                }
                uint32_t b0[CNT], b1[CNT];
                load_and_prefetch(b0, b1, false);
                uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
                nc_dq8_2bit_from_words(lo0, hi0, sh, a0_0, a1_0, a2_0, a3_0);
                nc_dq8_2bit_from_words(lo1, hi1, sh, a0_1, a1_1, a2_1, a3_1);
                dot_2n_regs(a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1, b0, b1);
            }
        } else {
            auto consume_2n = [&](uint32_t reg_val, bool has_next) {
                uint32_t b0[CNT], b1[CNT];
                load_and_prefetch(b0, b1, has_next);
                uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
                nc_dq8_2bit_from_pair<0>(reg_val, i_lo, i_hi, sh, a0_0, a1_0, a2_0, a3_0);
                nc_dq8_2bit_from_pair<1>(reg_val, i_lo, i_hi, sh, a0_1, a1_1, a2_1, a3_1);
                dot_2n_regs(a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1, b0, b1);
            };

            if (n_kt >= 2) {
                uint32_t reg0 = nc_exl3_ld_weight_global<NT>(wp0 + lane); wp0 += kt_stride;
                uint32_t reg1 = nc_exl3_ld_weight_global<NT>(wp0 + lane); wp0 += kt_stride;
                for (int kt = 0; kt + 2 < n_kt; ++kt) {
                    const uint32_t reg2 = nc_exl3_ld_weight_global<NT>(wp0 + lane);
                    wp0 += kt_stride;
                    consume_2n(reg0, true);
                    reg0 = reg1;
                    reg1 = reg2;
                }
                consume_2n(reg0, true);
                consume_2n(reg1, false);
            } else if (n_kt == 1) {
                consume_2n(nc_exl3_ld_weight_global<NT>(wp0 + lane), false);
            }
        }
    } else if constexpr (K_BITS == 3) {
        const hf::Dq3LaneMeta m3(lane);
        if (n_kt > 0) {
            const uint32_t* wp1 = wp0 + TILE_U32;
            uint32_t u0_0 = nc_exl3_ld_weight_global<NT>(wp0 + m3.idx0);
            uint32_t u1_0 = nc_exl3_ld_weight_global<NT>(wp0 + m3.idx1);
            uint32_t u2_0 = nc_exl3_ld_weight_global<NT>(wp0 + m3.idx2);
            uint32_t u0_1 = nc_exl3_ld_weight_global<NT>(wp1 + m3.idx0);
            uint32_t u1_1 = nc_exl3_ld_weight_global<NT>(wp1 + m3.idx1);
            uint32_t u2_1 = nc_exl3_ld_weight_global<NT>(wp1 + m3.idx2);
            wp0 += kt_stride;
            for (int kt = 0; kt + 1 < n_kt; ++kt) {
                uint32_t b0[CNT], b1[CNT];
                load_and_prefetch(b0, b1, true);
                const uint32_t* np1 = wp0 + TILE_U32;
                const uint32_t nu0_0 = nc_exl3_ld_weight_global<NT>(wp0 + m3.idx0);
                const uint32_t nu1_0 = nc_exl3_ld_weight_global<NT>(wp0 + m3.idx1);
                const uint32_t nu2_0 = nc_exl3_ld_weight_global<NT>(wp0 + m3.idx2);
                const uint32_t nu0_1 = nc_exl3_ld_weight_global<NT>(np1 + m3.idx0);
                const uint32_t nu1_1 = nc_exl3_ld_weight_global<NT>(np1 + m3.idx1);
                const uint32_t nu2_1 = nc_exl3_ld_weight_global<NT>(np1 + m3.idx2);
                wp0 += kt_stride;
                uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
                nc_dq8_3bit_from_regs(u0_0, u1_0, u2_0, m3.sh, a0_0, a1_0, a2_0, a3_0);
                nc_dq8_3bit_from_regs(u0_1, u1_1, u2_1, m3.sh, a0_1, a1_1, a2_1, a3_1);
                dot_2n_regs(a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1, b0, b1);
                u0_0 = nu0_0; u1_0 = nu1_0; u2_0 = nu2_0;
                u0_1 = nu0_1; u1_1 = nu1_1; u2_1 = nu2_1;
            }
            uint32_t b0[CNT], b1[CNT];
            load_and_prefetch(b0, b1, false);
            uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
            nc_dq8_3bit_from_regs(u0_0, u1_0, u2_0, m3.sh, a0_0, a1_0, a2_0, a3_0);
            nc_dq8_3bit_from_regs(u0_1, u1_1, u2_1, m3.sh, a0_1, a1_1, a2_1, a3_1);
            dot_2n_regs(a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1, b0, b1);
        }
    } else if constexpr (K_BITS == 15) {
        const uint32_t p15 = nc_pack_bf15_meta(lane);
        const uint32_t off0 = p15 & 31u;
        const uint32_t off1 = (p15 >> 5) & 31u;
        const uint32_t sh   = (p15 >> 10) & 31u;
        if (n_kt > 0) {
            const uint32_t* wp1 = wp0 + TILE_U32;
            uint32_t u0_0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
            uint32_t u1_0 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
            uint32_t u0_1 = nc_exl3_ld_weight_global<NT>(wp1 + off0);
            uint32_t u1_1 = nc_exl3_ld_weight_global<NT>(wp1 + off1);
            wp0 += kt_stride;
            for (int kt = 0; kt + 1 < n_kt; ++kt) {
                uint32_t b0[CNT], b1[CNT];
                load_and_prefetch(b0, b1, true);
                const uint32_t* np1 = wp0 + TILE_U32;
                const uint32_t nu0_0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
                const uint32_t nu1_0 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
                const uint32_t nu0_1 = nc_exl3_ld_weight_global<NT>(np1 + off0);
                const uint32_t nu1_1 = nc_exl3_ld_weight_global<NT>(np1 + off1);
                wp0 += kt_stride;
                uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
                nc_dq8_15bit_from_2u32(u0_0, u1_0, sh, a0_0, a1_0, a2_0, a3_0);
                nc_dq8_15bit_from_2u32(u0_1, u1_1, sh, a0_1, a1_1, a2_1, a3_1);
                dot_2n_regs(a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1, b0, b1);
                u0_0 = nu0_0; u1_0 = nu1_0;
                u0_1 = nu0_1; u1_1 = nu1_1;
            }
            uint32_t b0[CNT], b1[CNT];
            load_and_prefetch(b0, b1, false);
            uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
            nc_dq8_15bit_from_2u32(u0_0, u1_0, sh, a0_0, a1_0, a2_0, a3_0);
            nc_dq8_15bit_from_2u32(u0_1, u1_1, sh, a0_1, a1_1, a2_1, a3_1);
            dot_2n_regs(a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1, b0, b1);
        }
    } else if constexpr (K_BITS == 25) {
        const uint32_t p0 = hf::DqHalfLaneMeta<2>(lane).p0;
        const uint32_t s7 = (p0 >> 10) & 31u;
        const uint32_t s3 = (p0 >> 25) & 31u;
        auto fetch_25 = [&](const uint32_t* p, uint32_t& a7, uint32_t& b7, uint32_t& a3w, uint32_t& b3w) {
            a7  = nc_exl3_ld_weight_global<NT>(p + (p0 & 31u));
            b7  = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 5) & 31u));
            a3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 15) & 31u));
            b3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 20) & 31u));
        };
        if (n_kt > 0) {
            const uint32_t* wp1 = wp0 + TILE_U32;
            uint32_t u0_0, u1_0, u2_0, u3_0, u0_1, u1_1, u2_1, u3_1;
            fetch_25(wp0, u0_0, u1_0, u2_0, u3_0);
            fetch_25(wp1, u0_1, u1_1, u2_1, u3_1);
            wp0 += kt_stride;
            for (int kt = 0; kt + 1 < n_kt; ++kt) {
                uint32_t b0[CNT], b1[CNT];
                load_and_prefetch(b0, b1, true);
                const uint32_t* np1 = wp0 + TILE_U32;
                uint32_t nu0_0, nu1_0, nu2_0, nu3_0, nu0_1, nu1_1, nu2_1, nu3_1;
                fetch_25(wp0, nu0_0, nu1_0, nu2_0, nu3_0);
                fetch_25(np1, nu0_1, nu1_1, nu2_1, nu3_1);
                wp0 += kt_stride;
                uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
                nc_dq8_half_from_regs<2>(u0_0, u1_0, u2_0, u3_0, s7, s3, a0_0, a1_0, a2_0, a3_0);
                nc_dq8_half_from_regs<2>(u0_1, u1_1, u2_1, u3_1, s7, s3, a0_1, a1_1, a2_1, a3_1);
                dot_2n_regs(a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1, b0, b1);
                u0_0 = nu0_0; u1_0 = nu1_0; u2_0 = nu2_0; u3_0 = nu3_0;
                u0_1 = nu0_1; u1_1 = nu1_1; u2_1 = nu2_1; u3_1 = nu3_1;
            }
            uint32_t b0[CNT], b1[CNT];
            load_and_prefetch(b0, b1, false);
            uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
            nc_dq8_half_from_regs<2>(u0_0, u1_0, u2_0, u3_0, s7, s3, a0_0, a1_0, a2_0, a3_0);
            nc_dq8_half_from_regs<2>(u0_1, u1_1, u2_1, u3_1, s7, s3, a0_1, a1_1, a2_1, a3_1);
            dot_2n_regs(a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1, b0, b1);
        }
    } else {
        const hf::Dq5LaneMeta m5(lane);
        const hf::Dq6LaneMeta m6(lane);
        for (int kt = 0; kt < n_kt; ++kt) {
            uint32_t b0[CNT], b1[CNT];
            load_and_prefetch(b0, b1, kt + 1 < n_kt);
            uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
            hf::dq8_mul1_bits_mma_a<K_BITS, NT>(wp0, lane, m5, m6, a0_0, a1_0, a2_0, a3_0);
            hf::dq8_mul1_bits_mma_a<K_BITS, NT>(wp0 + TILE_U32, lane, m5, m6, a0_1, a1_1, a2_1, a3_1);
            dot_2n_regs(a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1, b0, b1);
            wp0 += kt_stride;
        }
    }

#pragma unroll
    for (int m = 0; m < CNT; ++m) {
        acc0_0[m] = r0_0[m]; acc1_0[m] = r1_0[m];
        acc0_1[m] = r0_1[m]; acc1_1[m] = r1_1[m];
    }
}

template <int K_BITS, int MAX_M, bool NT = false, bool X_PREFETCH = false, bool FROM_LDS = false, bool VARA2 = true>
__device__ __forceinline__ void nc_exl3_splitk_tile_loop_2n_grouped(
    const uint32_t* __restrict__ trellis_u32,
    const uint32_t* __restrict__ in_rot_u32,
    const int32_t pair_ids[MAX_M],
    int cnt,
    int K_DIM,
    int n_tiles,
    int nt0,
    int k_start,
    int k_end,
    int lane,
    float acc0_0[MAX_M], float acc1_0[MAX_M],
    float acc0_1[MAX_M], float acc1_1[MAX_M],
    int x_row_u32 = 0)
{
    if (cnt == 2) {
        nc_exl3_splitk_tile_loop_2n_exact<K_BITS, 2, NT, X_PREFETCH, FROM_LDS, VARA2>(
            trellis_u32, in_rot_u32, pair_ids, 2, K_DIM, n_tiles, nt0, k_start, k_end, lane,
            acc0_0, acc1_0, acc0_1, acc1_1, x_row_u32);
        return;
    }
    if constexpr (MAX_M >= 3) {
        if (cnt == 3) {
            nc_exl3_splitk_tile_loop_2n_exact<K_BITS, 3, NT, X_PREFETCH, FROM_LDS, VARA2>(
                trellis_u32, in_rot_u32, pair_ids, 3, K_DIM, n_tiles, nt0, k_start, k_end, lane,
                acc0_0, acc1_0, acc0_1, acc1_1, x_row_u32);
            return;
        }
    }
    if constexpr (MAX_M == 4) {
        if (cnt == 4) {
            nc_exl3_splitk_tile_loop_2n_exact<K_BITS, 4, NT, X_PREFETCH, FROM_LDS, VARA2>(
                trellis_u32, in_rot_u32, pair_ids, 4, K_DIM, n_tiles, nt0, k_start, k_end, lane,
                acc0_0, acc1_0, acc0_1, acc1_1, x_row_u32);
            return;
        }
    }
    nc_exl3_splitk_tile_loop_2n_exact<K_BITS, MAX_M, NT, X_PREFETCH, FROM_LDS, VARA2>(
        trellis_u32, in_rot_u32, pair_ids, cnt, K_DIM, n_tiles, nt0, k_start, k_end, lane,
        acc0_0, acc1_0, acc0_1, acc1_1, x_row_u32);
}

// ============================================================================
// Portable CUDA (2x mma_m16n8k16) + HIP (RDNA3/4 wmma_f16_f32_16x16x16)
// TILE_M = 64 (Dynamic NM = 1..4 x 16-token WMMA!), 8 Warps x 1 N-Tile/Warp:
//   - Hot experts (up to 64 tokens) decoded ONCE instead of 4x (541 -> ~448 tiles!)
//   - 2-bit: ONE coalesced load per 2 k-tiles (lanes 0..15 -> kt, 16..31 -> kt+1), 2-deep prefetch!
//   - 100% branchless activation loads (mb < NM-1 guaranteed in-bounds, mb == NM-1 clamped!)
//   - W1 LDS = max(s_w[8][16][12]=6KB, s_out[16][128]=8KB) = 8 KB (full 16 waves/SIMD!)
// ============================================================================
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
// ============================================================================
// W17-1: Centered Zero-FP Bias-Free EXL3 Dequant + Local LDS Barrier +
//        Bank-Conflict-Free STRIDE_K=32 XOR-Swizzled DB WMMA Primitives
//   - Reuses hf::decode_mul1_biasfree_pair_u32 & hf::BiasFreeLanePlan from mcg_codebook.cuh
//   - Exact FP16 centering: (0x6400 + s) + 0xE600 = s - 512 in [-512, +508]
//     (0 v_pk_fma_f16 in K-loop, 886x smaller col-0 DC cancellation vs uncentered!)
//   - Exact IEEE affine residual: K_BIAS + 1536 * K_INV = 3/256 = 0.01171875f exact!
//     * Pre-WHT (W2 partials): fmaf(x_sum, 0.01171875f, val * K_INV)
//     * Post-WHT col-0 (W1):   fmaf(x_sum, 1.5f * WHT128_RSCALE * svh0, val * K_INV * svh0)
//   - 2-DWORD global loads for BOTH K_BITS=25 (4->2 loads, -50%) and K_BITS=3 (3->2 loads, -33%)!
// ============================================================================
static constexpr uint32_t NC_EXL3_CENTER_NEG_H2 = 0xE600E600u; // half2{-1536.0f, -1536.0f} exact
static constexpr float NC_EXL3_CENTERED_BIAS_PRE_WHT = 0.01171875f; // 3/256 = K_BIAS + 1536 * K_INV exact
static constexpr float NC_EXL3_CENTERED_BIAS_POST_WHT_COL0 = 1.5f * hf::WHT128_RSCALE; // 128*(3/256)/sqrt(128)

__device__ __forceinline__ void nc_cta_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(NEFON_HIP_WMMA_GFX11) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
    defined(NEFON_HIP_WMMA_GFX12) || defined(__gfx1200__) || defined(__gfx1201__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ hf::wmma_fv8_t nc_wmma_f16_f32_fast(
    hf::wmma_hv_t a, hf::wmma_hv_t b, hf::wmma_fv8_t c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(NEFON_HIP_WMMA_GFX11) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__))
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#elif defined(__HIP_DEVICE_COMPILE__) && (defined(NEFON_HIP_WMMA_GFX12) || defined(__gfx1200__) || defined(__gfx1201__))
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    return hf::wmma_f16_f32_16x16x16(a, b, c);
#endif
}

// ROCm/hrx-system#3582 bank-conflict-free v_wmma_f32_16x16x16_f16 for DB MoE prefill (2x4 tile):
// Staggers {C%4, (C+1)%4, A%4, B%4} across all 4 gfx11 VGPR banks {0, 1, 2, 3}:
//   C/D: wacc[0..1][0..3] in v[0:63]   (8-VGPR aligned -> bank 0; C+1 -> bank 1)
//   A  : fa[0..1]         in v[66:81]  (v[66:73], v[74:81] -> bank 2)
//   B  : fb[0..3]         in v[83:114] (v[83:90]..v[107:114] -> bank 3)
// Keeps v64, v65, v82 free as scalar gaps and preserves all 4 B-fragment ds_load_b128 slots.
#define NC_EXL3_DB_WMMA_BF_CASE(MVAL, NVAL, AVAL, BVAL, CR, AR, BR) \
    if constexpr (MI == (MVAL) && NI == (NVAL) && A_SLOT == (AVAL) && B_SLOT == (BVAL)) { \
        asm("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+{" CR "}"(c) : "{" AR "}"(a), "{" BR "}"(b)); \
    }

template <int MI, int NI, int A_SLOT = MI, int B_SLOT = NI>
__device__ __forceinline__ hf::wmma_fv8_t nc_wmma_f16_f32_db_bank_free(
    hf::wmma_hv_t a, hf::wmma_hv_t b, hf::wmma_fv8_t c) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(NEFON_DISABLE_WMMA_BANK_COLOR) && ( \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__))
    static_assert(MI >= 0 && MI < 2 && NI >= 0 && NI < 4 && A_SLOT >= 0 && A_SLOT < 2 && B_SLOT >= 0 && B_SLOT < 4,
                  "Invalid DB WMMA bank-colored register slot");
    NC_EXL3_DB_WMMA_BF_CASE(0, 0, 0, 0, "v[0:7]",   "v[66:73]", "v[83:90]")
    else NC_EXL3_DB_WMMA_BF_CASE(0, 1, 0, 1, "v[8:15]",  "v[66:73]", "v[91:98]")
    else NC_EXL3_DB_WMMA_BF_CASE(0, 2, 0, 2, "v[16:23]", "v[66:73]", "v[99:106]")
    else NC_EXL3_DB_WMMA_BF_CASE(0, 3, 0, 3, "v[24:31]", "v[66:73]", "v[107:114]")
    else NC_EXL3_DB_WMMA_BF_CASE(1, 0, 1, 0, "v[32:39]", "v[74:81]", "v[83:90]")
    else NC_EXL3_DB_WMMA_BF_CASE(1, 1, 1, 1, "v[40:47]", "v[74:81]", "v[91:98]")
    else NC_EXL3_DB_WMMA_BF_CASE(1, 2, 1, 2, "v[48:55]", "v[74:81]", "v[99:106]")
    else NC_EXL3_DB_WMMA_BF_CASE(1, 3, 1, 3, "v[56:63]", "v[74:81]", "v[107:114]")
    else NC_EXL3_DB_WMMA_BF_CASE(0, 1, 1, 0, "v[8:15]",  "v[74:81]", "v[83:90]")
    else NC_EXL3_DB_WMMA_BF_CASE(0, 2, 0, 0, "v[16:23]", "v[66:73]", "v[83:90]")
    else NC_EXL3_DB_WMMA_BF_CASE(1, 0, 0, 0, "v[32:39]", "v[66:73]", "v[83:90]")
    else NC_EXL3_DB_WMMA_BF_CASE(1, 1, 1, 0, "v[40:47]", "v[74:81]", "v[83:90]")
    else NC_EXL3_DB_WMMA_BF_CASE(1, 2, 0, 0, "v[48:55]", "v[66:73]", "v[83:90]")
    else { c = nc_wmma_f16_f32_fast(a, b, c); }
    return c;
#else
    return nc_wmma_f16_f32_fast(a, b, c);
#endif
}
#undef NC_EXL3_DB_WMMA_BF_CASE

__device__ __forceinline__ int nc_exl3_db_col_swz(int row, int c8) {
    return (c8 ^ ((row >> 1) & 3)) << 3;
}

__device__ __forceinline__ hf::wmma_hv_t nc_ld_wmma_hv_swz(const half* row_ptr, int row, int ks) {
#if defined(NEFON_HIP_WMMA_GFX12) || defined(__gfx1200__) || defined(__gfx1201__)
    const int hi = (static_cast<int>(threadIdx.x) & 31) >> 4;
    const uint4 a = *reinterpret_cast<const uint4*>(row_ptr + nc_exl3_db_col_swz(row, ks * 2 + hi));
    return __builtin_bit_cast(hf::wmma_hv_t, a);
#else
    const uint4 a = *reinterpret_cast<const uint4*>(row_ptr + nc_exl3_db_col_swz(row, ks * 2));
    const uint4 b = *reinterpret_cast<const uint4*>(row_ptr + nc_exl3_db_col_swz(row, ks * 2 + 1));
    const hf::wmma_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(hf::wmma_hv_t, v);
#endif
}

__device__ __forceinline__ float nc_exl3_sum_u4_f16(uint4 v, float acc) {
    constexpr uint32_t kOnesH2 = 0x3C003C00u;
    acc = hf::dot2_f16_acc(v.x, kOnesH2, acc);
    acc = hf::dot2_f16_acc(v.y, kOnesH2, acc);
    acc = hf::dot2_f16_acc(v.z, kOnesH2, acc);
    acc = hf::dot2_f16_acc(v.w, kOnesH2, acc);
    return acc;
}

__device__ __forceinline__ float nc_exl3_sum_wmma_hv_f16(const hf::wmma_hv_t& hv, float acc) {
    constexpr uint32_t kOnesH2 = 0x3C003C00u;
#if defined(NEFON_HIP_WMMA_GFX12) || defined(__gfx1200__) || defined(__gfx1201__)
    const uint4 u = __builtin_bit_cast(uint4, hv);
    acc = nc_exl3_sum_u4_f16(u, acc);
#else
    const hf::wmma_u32x8_t u = __builtin_bit_cast(hf::wmma_u32x8_t, hv);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc = hf::dot2_f16_acc(u[i], kOnesH2, acc);
    }
#endif
    return acc;
}

// Centered zero-FP-FMA bias-free pair decode: reuses mcg_codebook.cuh W15-4 integer hash/sad_hi,
// then emits single full-rate v_pk_add_f16(-1536.0) for exact [s0 - 512 | s1 - 512].
template <bool H0 = false, bool H1 = false>
__device__ __forceinline__ uint32_t nc_bf_pair_centered(uint32_t w0, uint32_t w1) {
    using nc_h2_vec = _Float16 __attribute__((ext_vector_type(2)));
    const uint32_t raw_h2 = hf::decode_mul1_biasfree_pair_u32<H0, H1>(w0, w1);
    const nc_h2_vec v = __builtin_bit_cast(nc_h2_vec, raw_h2);
    const nc_h2_vec c = __builtin_bit_cast(nc_h2_vec, NC_EXL3_CENTER_NEG_H2);
    return __builtin_bit_cast(uint32_t, v + c);
}

// Raw buffer resource load helpers for gfx11/gfx12 (lifted from gemm_trellis_prefill.cu):
// keeps trellis base in an SGPR 4-dword buffer descriptor via readfirstlane,
// uses 32-bit unsigned byte voffset + SGPR soffset (0 v_add_co / 0 64-bit VGPR address pairs),
// preserves s_clause, and keeps NT cache policy (SLC|DLC = 6 matching global_load slc dlc).
// 0x31004000u matches AMD CK CK_BUFFER_RESOURCE_3RD_DWORD for gfx11 & gfx12.
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_make_buffer_rsrc) && \
    __has_builtin(__builtin_amdgcn_raw_buffer_load_b32) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__) || \
     defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
#define NC_EXL3_HAS_RAW_BUF_LOAD 1
#else
#define NC_EXL3_HAS_RAW_BUF_LOAD 0
#endif

#if NC_EXL3_HAS_RAW_BUF_LOAD
using nc_exl3_buf_rsrc_t = __amdgpu_buffer_rsrc_t;

__device__ __forceinline__ nc_exl3_buf_rsrc_t nc_exl3_make_buf_rsrc(const uint32_t* p) {
    const uint64_t a = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a >> 32));
    using GlobalMutU32 = uint32_t __attribute__((address_space(1)))*;
    const GlobalMutU32 g = reinterpret_cast<GlobalMutU32>(
        static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
    return __builtin_amdgcn_make_buffer_rsrc(g, 0, 0xFFFFFFFFu, 0x31004000u);
}

template <bool NT>
__device__ __forceinline__ uint32_t nc_exl3_buf_load_u32_rsrc(
    nc_exl3_buf_rsrc_t rsrc, uint32_t dword_off, uint32_t soff_bytes = 0u)
{
    return __builtin_amdgcn_raw_buffer_load_b32(rsrc, dword_off << 2, soff_bytes, NT ? 6 : 0);
}
#endif

template <bool NT>
__device__ __forceinline__ uint32_t nc_exl3_buf_load_u32(const uint32_t* base, uint32_t dword_off) {
#if NC_EXL3_HAS_RAW_BUF_LOAD
    return nc_exl3_buf_load_u32_rsrc<NT>(nc_exl3_make_buf_rsrc(base), dword_off, 0u);
#else
    return nc_exl3_ld_weight_global<NT>(base + dword_off);
#endif
}

#if NC_EXL3_HAS_RAW_BUF_LOAD
template <int K_BITS, bool NT>
__device__ __forceinline__ void nc_exl3_bf_prefetch_1tile_rsrc(
    nc_exl3_buf_rsrc_t rsrc, uint32_t soff_bytes, int lane_id, const hf::BiasFreeLanePlan<K_BITS>& pl,
    uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3)
{
    if constexpr (K_BITS == 2) {
        d0 = (lane_id < 16) ? nc_exl3_buf_load_u32_rsrc<NT>(rsrc, static_cast<uint32_t>(lane_id), soff_bytes) : 0u;
    } else if constexpr (K_BITS == 15 || K_BITS == 25 || K_BITS == 3) {
        // pl.off[2] is always either pl.off[0] (sh[0] >= 14) or pl.off[1] (sh[0] < 14); K_BITS==15 uses only off[0..1]: 2 DWORD loads only!
        d0 = nc_exl3_buf_load_u32_rsrc<NT>(rsrc, pl.off[0], soff_bytes);
        d1 = nc_exl3_buf_load_u32_rsrc<NT>(rsrc, pl.off[1], soff_bytes);
    } else if constexpr (K_BITS == 4) {
        d0 = nc_exl3_buf_load_u32_rsrc<NT>(rsrc, static_cast<uint32_t>(lane_id), soff_bytes);
    } else {
        (void)rsrc; (void)soff_bytes; (void)lane_id; (void)pl; (void)d0; (void)d1; (void)d2; (void)d3;
    }
}

template <int K_BITS, bool NT>
__device__ __forceinline__ void nc_exl3_bf_prefetch_2tile_rsrc(
    nc_exl3_buf_rsrc_t rsrc, uint32_t soff0, uint32_t kt_stride_bytes, int lane_id, const hf::BiasFreeLanePlan<K_BITS>& pl,
    uint32_t& bw0, uint32_t& bw1, uint32_t& c00, uint32_t& c01)
{
    const uint32_t soff1 = soff0 + kt_stride_bytes;
    if constexpr (K_BITS == 2) {
        bw0 = (lane_id < 16) ? nc_exl3_buf_load_u32_rsrc<NT>(rsrc, static_cast<uint32_t>(lane_id), soff0) : 0u;
        bw1 = (lane_id < 16) ? nc_exl3_buf_load_u32_rsrc<NT>(rsrc, static_cast<uint32_t>(lane_id), soff1) : 0u;
    } else if constexpr (K_BITS == 15 || K_BITS == 25 || K_BITS == 3) {
        bw0 = nc_exl3_buf_load_u32_rsrc<NT>(rsrc, pl.off[0], soff0);
        bw1 = nc_exl3_buf_load_u32_rsrc<NT>(rsrc, pl.off[1], soff0);
        c00 = nc_exl3_buf_load_u32_rsrc<NT>(rsrc, pl.off[0], soff1);
        c01 = nc_exl3_buf_load_u32_rsrc<NT>(rsrc, pl.off[1], soff1);
    } else if constexpr (K_BITS == 4) {
        bw0 = nc_exl3_buf_load_u32_rsrc<NT>(rsrc, static_cast<uint32_t>(lane_id), soff0);
        bw1 = nc_exl3_buf_load_u32_rsrc<NT>(rsrc, static_cast<uint32_t>(lane_id), soff1);
    } else {
        (void)rsrc; (void)soff0; (void)soff1; (void)lane_id; (void)pl;
        (void)bw0; (void)bw1; (void)c00; (void)c01;
    }
}
#endif

template <int K_BITS, bool NT>
__device__ __forceinline__ void nc_exl3_bf_prefetch_1tile(
    const uint32_t* tp, int lane_id, const hf::BiasFreeLanePlan<K_BITS>& pl,
    uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3)
{
#if NC_EXL3_HAS_RAW_BUF_LOAD
    nc_exl3_bf_prefetch_1tile_rsrc<K_BITS, NT>(nc_exl3_make_buf_rsrc(tp), 0u, lane_id, pl, d0, d1, d2, d3);
#else
    if constexpr (K_BITS == 2) {
        d0 = (lane_id < 16) ? nc_exl3_ld_weight_global<NT>(tp + lane_id) : 0u;
    } else if constexpr (K_BITS == 15 || K_BITS == 25 || K_BITS == 3) {
        // pl.off[2] is always either pl.off[0] (sh[0] >= 14) or pl.off[1] (sh[0] < 14); K_BITS==15 uses only off[0..1]: 2 DWORD loads only!
        d0 = nc_exl3_ld_weight_global<NT>(tp + pl.off[0]);
        d1 = nc_exl3_ld_weight_global<NT>(tp + pl.off[1]);
    } else if constexpr (K_BITS == 4) {
        d0 = nc_exl3_ld_weight_global<NT>(tp + lane_id);
    } else {
        (void)tp; (void)lane_id; (void)pl; (void)d0; (void)d1; (void)d2; (void)d3;
    }
#endif
}

template <int K_BITS, bool NT>
__device__ __forceinline__ void nc_exl3_bf_prefetch_2tile(
    const uint32_t* tp, size_t kt_stride_u32, int lane_id, const hf::BiasFreeLanePlan<K_BITS>& pl,
    uint32_t& bw0, uint32_t& bw1, uint32_t& c00, uint32_t& c01)
{
#if NC_EXL3_HAS_RAW_BUF_LOAD
    nc_exl3_bf_prefetch_2tile_rsrc<K_BITS, NT>(
        nc_exl3_make_buf_rsrc(tp), 0u, static_cast<uint32_t>(kt_stride_u32 << 2), lane_id, pl, bw0, bw1, c00, c01);
#else
    const uint32_t* tp1 = tp + kt_stride_u32;
    if constexpr (K_BITS == 2) {
        bw0 = (lane_id < 16) ? nc_exl3_ld_weight_global<NT>(tp  + lane_id) : 0u;
        bw1 = (lane_id < 16) ? nc_exl3_ld_weight_global<NT>(tp1 + lane_id) : 0u;
    } else if constexpr (K_BITS == 15 || K_BITS == 25 || K_BITS == 3) {
        bw0 = nc_exl3_ld_weight_global<NT>(tp  + pl.off[0]); bw1 = nc_exl3_ld_weight_global<NT>(tp  + pl.off[1]);
        c00 = nc_exl3_ld_weight_global<NT>(tp1 + pl.off[0]); c01 = nc_exl3_ld_weight_global<NT>(tp1 + pl.off[1]);
    } else if constexpr (K_BITS == 4) {
        bw0 = nc_exl3_ld_weight_global<NT>(tp  + lane_id);
        bw1 = nc_exl3_ld_weight_global<NT>(tp1 + lane_id);
    } else {
        (void)tp; (void)kt_stride_u32; (void)lane_id; (void)pl;
        (void)bw0; (void)bw1; (void)c00; (void)c01;
    }
#endif
}

template <int K_BITS>
__device__ __forceinline__ void nc_exl3_bf_decode_1tile(
    uint32_t d0, uint32_t d1,
    int lane_id, const hf::BiasFreeLanePlan<K_BITS>& pl,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3)
{
    if constexpr (K_BITS == 2) {
        (void)d1; (void)pl;
        const uint32_t i_lo = static_cast<uint32_t>(lane_id >> 1);
        const uint32_t i_hi = (i_lo + 15u) & 15u;
        const uint32_t u_lo = __shfl_sync(0xFFFFFFFFu, d0, i_lo);
        const uint32_t u_hi = __shfl_sync(0xFFFFFFFFu, d0, i_hi);
        const uint32_t sh   = (lane_id & 1) ? 0u : 16u;
        const uint32_t val  = __funnelshift_r(u_lo, u_hi, sh);
        a0 = nc_bf_pair_centered<false, false>(val >> 14, val >> 12);
        a2 = nc_bf_pair_centered<false, false>(val >> 10, val >> 8);
        a1 = nc_bf_pair_centered<false, false>(val >> 6,  val >> 4);
        a3 = nc_bf_pair_centered<false, false>(val >> 2,  val);
    } else if constexpr (K_BITS == 15) {
        (void)lane_id;
        const uint32_t u = __funnelshift_r(d1, d0, pl.sh[0]);
        a0 = nc_bf_pair_centered<false, false>(u >> 11, u >> 9);
        a2 = nc_bf_pair_centered<false, false>(u >> 8,  u >> 6);
        a1 = nc_bf_pair_centered<false, false>(u >> 5,  u >> 3);
        a3 = nc_bf_pair_centered<false, false>(u >> 2,  u);
    } else if constexpr (K_BITS == 25) {
        (void)lane_id;
        const uint32_t r2 = (pl.sh[0] >= 14u) ? d0 : d1;
        const uint32_t u  = __funnelshift_r(d1, d0, pl.sh[0]);
        const uint32_t v  = __funnelshift_r(r2, d0, pl.sh[1]);
        a0 = nc_bf_pair_centered<false, false>(v, u >> 15);
        a2 = nc_bf_pair_centered<false, false>(u >> 13, u >> 10);
        a1 = nc_bf_pair_centered<false, false>(u >> 8,  u >> 5);
        a3 = nc_bf_pair_centered<false, false>(u >> 3,  u);
    } else if constexpr (K_BITS == 3) {
        (void)lane_id;
        const uint32_t r2 = (pl.sh[0] >= 14u) ? d0 : d1;
        const uint32_t u  = __funnelshift_r(d1, d0, pl.sh[0]);
        const uint32_t v  = __funnelshift_r(r2, d0, pl.sh[1]);
        a0 = nc_bf_pair_centered<false, false>(v >> 3,  v);
        a2 = nc_bf_pair_centered<false, false>(u >> 15, u >> 12);
        a1 = nc_bf_pair_centered<false, false>(u >> 9,  u >> 6);
        a3 = nc_bf_pair_centered<false, false>(u >> 3,  u);
    } else if constexpr (K_BITS == 4) {
        (void)d1; (void)pl;
        const uint32_t u0 = __shfl_sync(0xFFFFFFFFu, d0, (lane_id + 31) & 31);
        const uint32_t v  = __funnelshift_r(d0, u0, 20u);
        a0 = nc_bf_pair_centered<false, false>(v >> 8,  v >> 4);
        a2 = nc_bf_pair_centered<false, true>(v, d0);
        a1 = nc_bf_pair_centered<false, false>(d0 >> 12, d0 >> 8);
        a3 = nc_bf_pair_centered<false, false>(d0 >> 4,  d0);
    } else {
        (void)d0; (void)d1; (void)lane_id; (void)pl;
        a0 = a1 = a2 = a3 = 0u;
    }
}

template <int K_BITS, int NM, bool NT, bool VARA2 = true, int SW_SLOTS = 2, bool BIAS_FREE = false>
__device__ __forceinline__ void nc_exl3_hip_wmma16_tile_loop_1n(
    const uint32_t* __restrict__ trellis_u32,
    const half* __restrict__ tile_x_base, // tile_x + (kb_start * cnt + wcol) * 128 (valid for mb < NM-1)
    const half* __restrict__ tile_x_last, // tile_x + (kb_start * cnt + clamped_last_row) * 128 (ALWAYS valid)
    int cnt,
    int whi,
    int n_tiles,
    int nt,
    int k_start,
    int k_end,
    int lane,
#if defined(NEFON_HIP_WMMA_GFX11)
    uint32_t (&s_w_warp)[SW_SLOTS][16][12],
#endif
    hf::wmma_fv8_t wacc[NM],
    size_t kb_stride_override = 0ULL,
    float* out_xsum = nullptr)
{
    if (k_start >= k_end) return;
    constexpr int TILE_U32 = hf::exl3_tile_u32(K_BITS);
    constexpr bool USE_BF = BIAS_FREE && (K_BITS == 15 || K_BITS == 25 || K_BITS == 3);
    const size_t kt_stride = static_cast<size_t>(n_tiles) * static_cast<size_t>(TILE_U32);
    const uint32_t* wp = trellis_u32 + (static_cast<size_t>(k_start) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt)) * static_cast<size_t>(TILE_U32);
    const int wr  = lane >> 2;
    const int wc  = lane & 3;
    const int l16 = lane & 15;
    const size_t kb_stride_half = (kb_stride_override != 0ULL) ? kb_stride_override : (static_cast<size_t>(cnt) * 128ULL);
    float xsum_acc[NM];
    if constexpr (USE_BF) {
#pragma unroll
        for (int mb = 0; mb < NM; ++mb) xsum_acc[mb] = 0.0f;
    }

    auto store_sw = [&](int slot, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
#if defined(NEFON_HIP_WMMA_GFX11)
        const int s = (SW_SLOTS == 1) ? 0 : slot;
        s_w_warp[s][wr][wc]         = a0;
        s_w_warp[s][wr + 8][wc]     = a1;
        s_w_warp[s][wr][wc + 4]     = a2;
        s_w_warp[s][wr + 8][wc + 4] = a3;
#else
        (void)slot; (void)a0; (void)a1; (void)a2; (void)a3;
#endif
    };
    // Low-VGPR software-pipelined WMMA step: prefetches b_{mb+1} before wmma(b_mb)
    // to overlap global/LDS activation loads with v_wmma for NM >= 2!
    auto wmma_from_ahv = [&](const hf::wmma_hv_t& a_hv, const hf::wmma_hv_t& b0,
                             const half* x_b_sub, const half* x_l_sub) {
        if constexpr (USE_BF) {
            xsum_acc[0] = nc_exl3_sum_wmma_hv_f16(b0, xsum_acc[0]);
        }
        if constexpr (NM == 1) {
            wacc[0] = hf::wmma_f16_f32_16x16x16(a_hv, b0, wacc[0]);
        } else {
            const half* p1 = (NM == 2) ? x_l_sub : (x_b_sub + 2048ULL);
            hf::wmma_hv_t b_cur = hf::ld_wmma_hv(p1, whi);
            wacc[0] = hf::wmma_f16_f32_16x16x16(a_hv, b0, wacc[0]);
#pragma unroll
            for (int mb = 1; mb < NM; ++mb) {
                if constexpr (USE_BF) {
                    xsum_acc[mb] = nc_exl3_sum_wmma_hv_f16(b_cur, xsum_acc[mb]);
                }
                hf::wmma_hv_t b_nxt{};
                if (mb + 1 < NM) {
                    const half* pn = (mb + 1 == NM - 1) ? x_l_sub : (x_b_sub + static_cast<size_t>(mb + 1) * 2048ULL);
                    b_nxt = hf::ld_wmma_hv(pn, whi);
                }
                wacc[mb] = hf::wmma_f16_f32_16x16x16(a_hv, b_cur, wacc[mb]);
                b_cur = b_nxt;
            }
        }
    };
    auto flush_xsum = [&]() {
        if constexpr (USE_BF) {
            if (out_xsum) {
#pragma unroll
                for (int mb = 0; mb < NM; ++mb) out_xsum[mb] = xsum_acc[mb];
            }
        }
    };

    const int n_kt = k_end - k_start;
    const int n_kb = n_kt >> 3;
    if (n_kb <= 0) return;

    auto x_ptr_for = [&](int kb_i, int sub_i, bool is_last) -> const half* {
        return (is_last ? tile_x_last : tile_x_base) + static_cast<size_t>(kb_i) * kb_stride_half + (sub_i << 4);
    };

    // True cross-iteration s_w ping-pong (SW_SLOTS==2): overlaps store_sw(nxt) + b_nxt + weight prefetch
    // with wmma(cur), removing lgkmcnt(0) drain stalls between ks=0 and ks=1 in the same 12 KiB LDS!
    if constexpr (K_BITS == 2) {
        const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
        const uint32_t i_hi = (i_lo + 15u) & 15u;
        const uint32_t sh   = (lane & 1) ? 0u : 16u;

        if constexpr (VARA2) {
#if NC_EXL3_HAS_RAW_BUF_LOAD
            const nc_exl3_buf_rsrc_t wp_rsrc = nc_exl3_make_buf_rsrc(wp);
            const uint32_t kt_stride_b = static_cast<uint32_t>(kt_stride << 2);
            uint32_t wp_soff = 0u;
            uint32_t lo0 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, i_lo, wp_soff);
            uint32_t hi0 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, i_hi, wp_soff);
            wp_soff += kt_stride_b;
            uint32_t lo1 = (n_kt > 1) ? nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, i_lo, wp_soff) : 0u;
            uint32_t hi1 = (n_kt > 1) ? nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, i_hi, wp_soff) : 0u;
            if (n_kt > 1) wp_soff += kt_stride_b;
#else
            uint32_t lo0 = nc_exl3_ld_weight_global<NT>(wp + i_lo);
            uint32_t hi0 = nc_exl3_ld_weight_global<NT>(wp + i_hi);
            wp += kt_stride;
            uint32_t lo1 = (n_kt > 1) ? nc_exl3_ld_weight_global<NT>(wp + i_lo) : 0u;
            uint32_t hi1 = (n_kt > 1) ? nc_exl3_ld_weight_global<NT>(wp + i_hi) : 0u;
            if (n_kt > 1) wp += kt_stride;
#endif
            int rem_fetch = n_kt - 2;

            uint32_t a0, a1, a2, a3;
            nc_dq8_2bit_from_words(lo0, hi0, sh, a0, a1, a2, a3);
            lo0 = lo1; hi0 = hi1;
            const half* xb0 = x_ptr_for(0, 0, false);
            const half* xl0 = x_ptr_for(0, 0, true);
            hf::wmma_hv_t b_cur = hf::ld_wmma_hv((NM == 1) ? xl0 : xb0, whi);
            store_sw(0, a0, a1, a2, a3);
#if defined(NEFON_HIP_WMMA_GFX11)
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            hf::wmma_hv_t a_cur = hf::ld_wmma_hv(&s_w_warp[0][l16][0], whi);
            if constexpr (SW_SLOTS == 1) asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
            hf::wmma_hv_t a_cur = hf::mma_a_to_wmma_hv(a0, a1, a2, a3, lane);
#endif
            int cur = 0;
            for (int kb = 0; kb < n_kb; ++kb) {
                for (int sub = 0; sub < 8; ++sub) {
                    const half* xb = x_ptr_for(kb, sub, false);
                    const half* xl = x_ptr_for(kb, sub, true);
                    const bool has_nxt = (kb + 1 < n_kb) || (sub < 7);
                    if (has_nxt) {
                        const int n_kb_i  = (sub < 7) ? kb : (kb + 1);
                        const int n_sub_i = (sub < 7) ? (sub + 1) : 0;
                        const half* nxb = x_ptr_for(n_kb_i, n_sub_i, false);
                        const half* nxl = x_ptr_for(n_kb_i, n_sub_i, true);
                        const hf::wmma_hv_t b_nxt = hf::ld_wmma_hv((NM == 1) ? nxl : nxb, whi);
                        uint32_t nl = 0u, nh = 0u;
                        if (rem_fetch > 0) {
#if NC_EXL3_HAS_RAW_BUF_LOAD
                            nl = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, i_lo, wp_soff);
                            nh = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, i_hi, wp_soff);
                            wp_soff += kt_stride_b;
#else
                            nl = nc_exl3_ld_weight_global<NT>(wp + i_lo);
                            nh = nc_exl3_ld_weight_global<NT>(wp + i_hi);
                            wp += kt_stride;
#endif
                            --rem_fetch;
                        }
                        const int nxt = cur ^ 1;
                        uint32_t na0, na1, na2, na3;
                        nc_dq8_2bit_from_words(lo0, hi0, sh, na0, na1, na2, na3);
                        lo0 = nl; hi0 = nh;
#if defined(NEFON_HIP_WMMA_GFX11)
                        if constexpr (SW_SLOTS == 2) {
                            store_sw(nxt, na0, na1, na2, na3);
                            wmma_from_ahv(a_cur, b_cur, xb, xl);
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                            a_cur = hf::ld_wmma_hv(&s_w_warp[nxt][l16][0], whi);
                        } else {
                            wmma_from_ahv(a_cur, b_cur, xb, xl);
                            store_sw(0, na0, na1, na2, na3);
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                            a_cur = hf::ld_wmma_hv(&s_w_warp[0][l16][0], whi);
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        }
#else
                        wmma_from_ahv(a_cur, b_cur, xb, xl);
                        a_cur = hf::mma_a_to_wmma_hv(na0, na1, na2, na3, lane);
#endif
                        b_cur = b_nxt;
                        cur = nxt;
                    } else {
                        wmma_from_ahv(a_cur, b_cur, xb, xl);
                    }
                }
            }
            return;
        }

        // Shuffle-pair 2-bit path with cross-iteration s_w ping-pong (NEFON_EXL3_MOE_2B_VARA=0)
        const size_t lane_off    = ((lane >= 16) ? kt_stride : 0ULL) + static_cast<size_t>(lane & 15);
        const size_t pair_stride = kt_stride << 1;
        int rem_pairs = (n_kt >> 1) - 2;
#if NC_EXL3_HAS_RAW_BUF_LOAD
        const nc_exl3_buf_rsrc_t wp_rsrc = nc_exl3_make_buf_rsrc(wp);
        const uint32_t lane_off_u32 = static_cast<uint32_t>(lane_off);
        const uint32_t pair_stride_b = static_cast<uint32_t>(pair_stride << 2);
        uint32_t wp_soff = 0u;
        uint32_t reg0 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, lane_off_u32, wp_soff); wp_soff += pair_stride_b;
        uint32_t reg1 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, lane_off_u32, wp_soff); wp_soff += pair_stride_b;
#else
        uint32_t reg0 = nc_exl3_ld_weight_global<NT>(wp + lane_off); wp += pair_stride;
        uint32_t reg1 = nc_exl3_ld_weight_global<NT>(wp + lane_off); wp += pair_stride;
#endif

        uint32_t a0, a1, a2, a3;
        nc_dq8_2bit_from_pair<0>(reg0, i_lo, i_hi, sh, a0, a1, a2, a3);
        const half* xb0 = x_ptr_for(0, 0, false);
        const half* xl0 = x_ptr_for(0, 0, true);
        hf::wmma_hv_t b_cur = hf::ld_wmma_hv((NM == 1) ? xl0 : xb0, whi);
        store_sw(0, a0, a1, a2, a3);
#if defined(NEFON_HIP_WMMA_GFX11)
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        hf::wmma_hv_t a_cur = hf::ld_wmma_hv(&s_w_warp[0][l16][0], whi);
        if constexpr (SW_SLOTS == 1) asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
        hf::wmma_hv_t a_cur = hf::mma_a_to_wmma_hv(a0, a1, a2, a3, lane);
#endif
        int cur = 0;
        for (int kb = 0; kb < n_kb; ++kb) {
            for (int sub = 0; sub < 8; ++sub) {
                const half* xb = x_ptr_for(kb, sub, false);
                const half* xl = x_ptr_for(kb, sub, true);
                const bool has_nxt = (kb + 1 < n_kb) || (sub < 7);
                if (has_nxt) {
                    const int n_kb_i  = (sub < 7) ? kb : (kb + 1);
                    const int n_sub_i = (sub < 7) ? (sub + 1) : 0;
                    const half* nxb = x_ptr_for(n_kb_i, n_sub_i, false);
                    const half* nxl = x_ptr_for(n_kb_i, n_sub_i, true);
                    const hf::wmma_hv_t b_nxt = hf::ld_wmma_hv((NM == 1) ? nxl : nxb, whi);
                    const int nxt = cur ^ 1;
                    uint32_t na0, na1, na2, na3;
                    if ((n_sub_i & 1) != 0) {
                        nc_dq8_2bit_from_pair<1>(reg0, i_lo, i_hi, sh, na0, na1, na2, na3);
                        reg0 = reg1;
                        if (rem_pairs > 0) {
#if NC_EXL3_HAS_RAW_BUF_LOAD
                            reg1 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, lane_off_u32, wp_soff);
                            wp_soff += pair_stride_b;
#else
                            reg1 = nc_exl3_ld_weight_global<NT>(wp + lane_off);
                            wp += pair_stride;
#endif
                            --rem_pairs;
                        }
                    } else {
                        nc_dq8_2bit_from_pair<0>(reg0, i_lo, i_hi, sh, na0, na1, na2, na3);
                    }
#if defined(NEFON_HIP_WMMA_GFX11)
                    if constexpr (SW_SLOTS == 2) {
                        store_sw(nxt, na0, na1, na2, na3);
                        wmma_from_ahv(a_cur, b_cur, xb, xl);
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        a_cur = hf::ld_wmma_hv(&s_w_warp[nxt][l16][0], whi);
                    } else {
                        wmma_from_ahv(a_cur, b_cur, xb, xl);
                        store_sw(0, na0, na1, na2, na3);
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        a_cur = hf::ld_wmma_hv(&s_w_warp[0][l16][0], whi);
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    }
#else
                    wmma_from_ahv(a_cur, b_cur, xb, xl);
                    a_cur = hf::mma_a_to_wmma_hv(na0, na1, na2, na3, lane);
#endif
                    b_cur = b_nxt;
                    cur = nxt;
                } else {
                    wmma_from_ahv(a_cur, b_cur, xb, xl);
                }
            }
        }
        return;
    }

    if constexpr (K_BITS == 3) {
        if constexpr (USE_BF) {
            // W17-1: 2-DWORD global loads (3->2, -33%) + zero-FP-FMA centered bias-free decode
            const hf::BiasFreeLanePlan<3> bf_pl = hf::make_biasfree_lane_plan<3>(lane);
            uint32_t u0 = 0u, u1 = 0u, d2 = 0u, d3 = 0u;
#if NC_EXL3_HAS_RAW_BUF_LOAD
            const nc_exl3_buf_rsrc_t wp_rsrc = nc_exl3_make_buf_rsrc(wp);
            const uint32_t kt_stride_b = static_cast<uint32_t>(kt_stride << 2);
            uint32_t wp_soff = 0u;
            nc_exl3_bf_prefetch_1tile_rsrc<3, NT>(wp_rsrc, wp_soff, lane, bf_pl, u0, u1, d2, d3);
            wp_soff += kt_stride_b;
            uint32_t pu0 = 0u, pu1 = 0u;
            if (n_kt > 1) {
                nc_exl3_bf_prefetch_1tile_rsrc<3, NT>(wp_rsrc, wp_soff, lane, bf_pl, pu0, pu1, d2, d3);
                wp_soff += kt_stride_b;
            }
#else
            nc_exl3_bf_prefetch_1tile<3, NT>(wp, lane, bf_pl, u0, u1, d2, d3);
            wp += kt_stride;
            uint32_t pu0 = 0u, pu1 = 0u;
            if (n_kt > 1) {
                nc_exl3_bf_prefetch_1tile<3, NT>(wp, lane, bf_pl, pu0, pu1, d2, d3);
                wp += kt_stride;
            }
#endif
            int rem_fetch = n_kt - 2;
            uint32_t a0, a1, a2, a3;
            nc_exl3_bf_decode_1tile<3>(u0, u1, lane, bf_pl, a0, a1, a2, a3);
            u0 = pu0; u1 = pu1;
            const half* xb0 = x_ptr_for(0, 0, false);
            const half* xl0 = x_ptr_for(0, 0, true);
            hf::wmma_hv_t b_cur = hf::ld_wmma_hv((NM == 1) ? xl0 : xb0, whi);
            store_sw(0, a0, a1, a2, a3);
#if defined(NEFON_HIP_WMMA_GFX11)
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            hf::wmma_hv_t a_cur = hf::ld_wmma_hv(&s_w_warp[0][l16][0], whi);
            if constexpr (SW_SLOTS == 1) asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
            hf::wmma_hv_t a_cur = hf::mma_a_to_wmma_hv(a0, a1, a2, a3, lane);
#endif
            int cur = 0;
            for (int kb = 0; kb < n_kb; ++kb) {
                for (int sub = 0; sub < 8; ++sub) {
                    const half* xb = x_ptr_for(kb, sub, false);
                    const half* xl = x_ptr_for(kb, sub, true);
                    const bool has_nxt = (kb + 1 < n_kb) || (sub < 7);
                    if (has_nxt) {
                        const int n_kb_i  = (sub < 7) ? kb : (kb + 1);
                        const int n_sub_i = (sub < 7) ? (sub + 1) : 0;
                        const half* nxb = x_ptr_for(n_kb_i, n_sub_i, false);
                        const half* nxl = x_ptr_for(n_kb_i, n_sub_i, true);
                        const hf::wmma_hv_t b_nxt = hf::ld_wmma_hv((NM == 1) ? nxl : nxb, whi);
                        uint32_t nu0 = 0u, nu1 = 0u;
                        if (rem_fetch > 0) {
#if NC_EXL3_HAS_RAW_BUF_LOAD
                            nc_exl3_bf_prefetch_1tile_rsrc<3, NT>(wp_rsrc, wp_soff, lane, bf_pl, nu0, nu1, d2, d3);
                            wp_soff += kt_stride_b;
#else
                            nc_exl3_bf_prefetch_1tile<3, NT>(wp, lane, bf_pl, nu0, nu1, d2, d3);
                            wp += kt_stride;
#endif
                            --rem_fetch;
                        }
                        const int nxt = cur ^ 1;
                        uint32_t na0, na1, na2, na3;
                        nc_exl3_bf_decode_1tile<3>(u0, u1, lane, bf_pl, na0, na1, na2, na3);
                        u0 = nu0; u1 = nu1;
#if defined(NEFON_HIP_WMMA_GFX11)
                        if constexpr (SW_SLOTS == 2) {
                            store_sw(nxt, na0, na1, na2, na3);
                            wmma_from_ahv(a_cur, b_cur, xb, xl);
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                            a_cur = hf::ld_wmma_hv(&s_w_warp[nxt][l16][0], whi);
                        } else {
                            wmma_from_ahv(a_cur, b_cur, xb, xl);
                            store_sw(0, na0, na1, na2, na3);
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                            a_cur = hf::ld_wmma_hv(&s_w_warp[0][l16][0], whi);
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        }
#else
                        wmma_from_ahv(a_cur, b_cur, xb, xl);
                        a_cur = hf::mma_a_to_wmma_hv(na0, na1, na2, na3, lane);
#endif
                        b_cur = b_nxt;
                        cur = nxt;
                    } else {
                        wmma_from_ahv(a_cur, b_cur, xb, xl);
                    }
                }
            }
            flush_xsum();
            return;
        }
        const hf::Dq3LaneMeta m3(lane);
#if NC_EXL3_HAS_RAW_BUF_LOAD
        const nc_exl3_buf_rsrc_t wp_rsrc = nc_exl3_make_buf_rsrc(wp);
        const uint32_t kt_stride_b = static_cast<uint32_t>(kt_stride << 2);
        uint32_t wp_soff = 0u;
        uint32_t u0 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, m3.idx0, wp_soff);
        uint32_t u1 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, m3.idx1, wp_soff);
        uint32_t u2 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, m3.idx2, wp_soff);
        wp_soff += kt_stride_b;
        uint32_t pu0 = (n_kt > 1) ? nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, m3.idx0, wp_soff) : 0u;
        uint32_t pu1 = (n_kt > 1) ? nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, m3.idx1, wp_soff) : 0u;
        uint32_t pu2 = (n_kt > 1) ? nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, m3.idx2, wp_soff) : 0u;
        if (n_kt > 1) wp_soff += kt_stride_b;
#else
        uint32_t u0 = nc_exl3_ld_weight_global<NT>(wp + m3.idx0);
        uint32_t u1 = nc_exl3_ld_weight_global<NT>(wp + m3.idx1);
        uint32_t u2 = nc_exl3_ld_weight_global<NT>(wp + m3.idx2);
        wp += kt_stride;
        uint32_t pu0 = (n_kt > 1) ? nc_exl3_ld_weight_global<NT>(wp + m3.idx0) : 0u;
        uint32_t pu1 = (n_kt > 1) ? nc_exl3_ld_weight_global<NT>(wp + m3.idx1) : 0u;
        uint32_t pu2 = (n_kt > 1) ? nc_exl3_ld_weight_global<NT>(wp + m3.idx2) : 0u;
        if (n_kt > 1) wp += kt_stride;
#endif
        int rem_fetch = n_kt - 2;

        uint32_t a0, a1, a2, a3;
        nc_dq8_3bit_from_regs(u0, u1, u2, m3.sh, a0, a1, a2, a3);
        u0 = pu0; u1 = pu1; u2 = pu2;
        const half* xb0 = x_ptr_for(0, 0, false);
        const half* xl0 = x_ptr_for(0, 0, true);
        hf::wmma_hv_t b_cur = hf::ld_wmma_hv((NM == 1) ? xl0 : xb0, whi);
        store_sw(0, a0, a1, a2, a3);
#if defined(NEFON_HIP_WMMA_GFX11)
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        hf::wmma_hv_t a_cur = hf::ld_wmma_hv(&s_w_warp[0][l16][0], whi);
        if constexpr (SW_SLOTS == 1) asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
        hf::wmma_hv_t a_cur = hf::mma_a_to_wmma_hv(a0, a1, a2, a3, lane);
#endif
        int cur = 0;
        for (int kb = 0; kb < n_kb; ++kb) {
            for (int sub = 0; sub < 8; ++sub) {
                const half* xb = x_ptr_for(kb, sub, false);
                const half* xl = x_ptr_for(kb, sub, true);
                const bool has_nxt = (kb + 1 < n_kb) || (sub < 7);
                if (has_nxt) {
                    const int n_kb_i  = (sub < 7) ? kb : (kb + 1);
                    const int n_sub_i = (sub < 7) ? (sub + 1) : 0;
                    const half* nxb = x_ptr_for(n_kb_i, n_sub_i, false);
                    const half* nxl = x_ptr_for(n_kb_i, n_sub_i, true);
                    const hf::wmma_hv_t b_nxt = hf::ld_wmma_hv((NM == 1) ? nxl : nxb, whi);
                    uint32_t nu0 = 0u, nu1 = 0u, nu2 = 0u;
                    if (rem_fetch > 0) {
#if NC_EXL3_HAS_RAW_BUF_LOAD
                        nu0 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, m3.idx0, wp_soff);
                        nu1 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, m3.idx1, wp_soff);
                        nu2 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, m3.idx2, wp_soff);
                        wp_soff += kt_stride_b;
#else
                        nu0 = nc_exl3_ld_weight_global<NT>(wp + m3.idx0);
                        nu1 = nc_exl3_ld_weight_global<NT>(wp + m3.idx1);
                        nu2 = nc_exl3_ld_weight_global<NT>(wp + m3.idx2);
                        wp += kt_stride;
#endif
                        --rem_fetch;
                    }
                    const int nxt = cur ^ 1;
                    uint32_t na0, na1, na2, na3;
                    nc_dq8_3bit_from_regs(u0, u1, u2, m3.sh, na0, na1, na2, na3);
                    u0 = nu0; u1 = nu1; u2 = nu2;
#if defined(NEFON_HIP_WMMA_GFX11)
                    if constexpr (SW_SLOTS == 2) {
                        store_sw(nxt, na0, na1, na2, na3);
                        wmma_from_ahv(a_cur, b_cur, xb, xl);
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        a_cur = hf::ld_wmma_hv(&s_w_warp[nxt][l16][0], whi);
                    } else {
                        wmma_from_ahv(a_cur, b_cur, xb, xl);
                        store_sw(0, na0, na1, na2, na3);
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        a_cur = hf::ld_wmma_hv(&s_w_warp[0][l16][0], whi);
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    }
#else
                    wmma_from_ahv(a_cur, b_cur, xb, xl);
                    a_cur = hf::mma_a_to_wmma_hv(na0, na1, na2, na3, lane);
#endif
                    b_cur = b_nxt;
                    cur = nxt;
                } else {
                    wmma_from_ahv(a_cur, b_cur, xb, xl);
                }
            }
        }
        return;
    }

    if constexpr (K_BITS == 15 || K_BITS == 25) {
        if constexpr (USE_BF) {
            // W17-1/W19-1: 2-DWORD global loads (4->2, -50%) + zero-FP-FMA centered bias-free decode
            const hf::BiasFreeLanePlan<K_BITS> bf_pl = hf::make_biasfree_lane_plan<K_BITS>(lane);
            uint32_t u0 = 0u, u1 = 0u, d2 = 0u, d3 = 0u;
#if NC_EXL3_HAS_RAW_BUF_LOAD
            const nc_exl3_buf_rsrc_t wp_rsrc = nc_exl3_make_buf_rsrc(wp);
            const uint32_t kt_stride_b = static_cast<uint32_t>(kt_stride << 2);
            uint32_t wp_soff = 0u;
            nc_exl3_bf_prefetch_1tile_rsrc<K_BITS, NT>(wp_rsrc, wp_soff, lane, bf_pl, u0, u1, d2, d3);
            wp_soff += kt_stride_b;
            uint32_t pu0 = 0u, pu1 = 0u;
            if (n_kt > 1) {
                nc_exl3_bf_prefetch_1tile_rsrc<K_BITS, NT>(wp_rsrc, wp_soff, lane, bf_pl, pu0, pu1, d2, d3);
                wp_soff += kt_stride_b;
            }
#else
            nc_exl3_bf_prefetch_1tile<K_BITS, NT>(wp, lane, bf_pl, u0, u1, d2, d3);
            wp += kt_stride;
            uint32_t pu0 = 0u, pu1 = 0u;
            if (n_kt > 1) {
                nc_exl3_bf_prefetch_1tile<K_BITS, NT>(wp, lane, bf_pl, pu0, pu1, d2, d3);
                wp += kt_stride;
            }
#endif
            int rem_fetch = n_kt - 2;
            uint32_t a0, a1, a2, a3;
            nc_exl3_bf_decode_1tile<K_BITS>(u0, u1, lane, bf_pl, a0, a1, a2, a3);
            u0 = pu0; u1 = pu1;
            const half* xb0 = x_ptr_for(0, 0, false);
            const half* xl0 = x_ptr_for(0, 0, true);
            hf::wmma_hv_t b_cur = hf::ld_wmma_hv((NM == 1) ? xl0 : xb0, whi);
            store_sw(0, a0, a1, a2, a3);
#if defined(NEFON_HIP_WMMA_GFX11)
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            hf::wmma_hv_t a_cur = hf::ld_wmma_hv(&s_w_warp[0][l16][0], whi);
            if constexpr (SW_SLOTS == 1) asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
            hf::wmma_hv_t a_cur = hf::mma_a_to_wmma_hv(a0, a1, a2, a3, lane);
#endif
            int cur = 0;
            for (int kb = 0; kb < n_kb; ++kb) {
                for (int sub = 0; sub < 8; ++sub) {
                    const half* xb = x_ptr_for(kb, sub, false);
                    const half* xl = x_ptr_for(kb, sub, true);
                    const bool has_nxt = (kb + 1 < n_kb) || (sub < 7);
                    if (has_nxt) {
                        const int n_kb_i  = (sub < 7) ? kb : (kb + 1);
                        const int n_sub_i = (sub < 7) ? (sub + 1) : 0;
                        const half* nxb = x_ptr_for(n_kb_i, n_sub_i, false);
                        const half* nxl = x_ptr_for(n_kb_i, n_sub_i, true);
                        const hf::wmma_hv_t b_nxt = hf::ld_wmma_hv((NM == 1) ? nxl : nxb, whi);
                        uint32_t nu0 = 0u, nu1 = 0u;
                        if (rem_fetch > 0) {
#if NC_EXL3_HAS_RAW_BUF_LOAD
                            nc_exl3_bf_prefetch_1tile_rsrc<K_BITS, NT>(wp_rsrc, wp_soff, lane, bf_pl, nu0, nu1, d2, d3);
                            wp_soff += kt_stride_b;
#else
                            nc_exl3_bf_prefetch_1tile<K_BITS, NT>(wp, lane, bf_pl, nu0, nu1, d2, d3);
                            wp += kt_stride;
#endif
                            --rem_fetch;
                        }
                        const int nxt = cur ^ 1;
                        uint32_t na0, na1, na2, na3;
                        nc_exl3_bf_decode_1tile<K_BITS>(u0, u1, lane, bf_pl, na0, na1, na2, na3);
                        u0 = nu0; u1 = nu1;
#if defined(NEFON_HIP_WMMA_GFX11)
                        if constexpr (SW_SLOTS == 2) {
                            store_sw(nxt, na0, na1, na2, na3);
                            wmma_from_ahv(a_cur, b_cur, xb, xl);
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                            a_cur = hf::ld_wmma_hv(&s_w_warp[nxt][l16][0], whi);
                        } else {
                            wmma_from_ahv(a_cur, b_cur, xb, xl);
                            store_sw(0, na0, na1, na2, na3);
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                            a_cur = hf::ld_wmma_hv(&s_w_warp[0][l16][0], whi);
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        }
#else
                        wmma_from_ahv(a_cur, b_cur, xb, xl);
                        a_cur = hf::mma_a_to_wmma_hv(na0, na1, na2, na3, lane);
#endif
                        b_cur = b_nxt;
                        cur = nxt;
                    } else {
                        wmma_from_ahv(a_cur, b_cur, xb, xl);
                    }
                }
            }
            flush_xsum();
            return;
        }
        if constexpr (K_BITS == 15) {
            // Non-BF 2-DWORD pipelined 1.5 bpw fallback (e.g. fused W1W2 or BIAS_FREE=false)
            const uint32_t p15 = nc_pack_bf15_meta(lane);
            const uint32_t off0 = p15 & 31u;
            const uint32_t off1 = (p15 >> 5) & 31u;
            const uint32_t sh   = (p15 >> 10) & 31u;
#if NC_EXL3_HAS_RAW_BUF_LOAD
            const nc_exl3_buf_rsrc_t wp_rsrc = nc_exl3_make_buf_rsrc(wp);
            const uint32_t kt_stride_b = static_cast<uint32_t>(kt_stride << 2);
            uint32_t wp_soff = 0u;
            uint32_t u0 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, off0, wp_soff);
            uint32_t u1 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, off1, wp_soff);
            wp_soff += kt_stride_b;
            uint32_t pu0 = 0u, pu1 = 0u;
            if (n_kt > 1) {
                pu0 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, off0, wp_soff);
                pu1 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, off1, wp_soff);
                wp_soff += kt_stride_b;
            }
#else
            uint32_t u0 = nc_exl3_ld_weight_global<NT>(wp + off0);
            uint32_t u1 = nc_exl3_ld_weight_global<NT>(wp + off1);
            wp += kt_stride;
            uint32_t pu0 = 0u, pu1 = 0u;
            if (n_kt > 1) {
                pu0 = nc_exl3_ld_weight_global<NT>(wp + off0);
                pu1 = nc_exl3_ld_weight_global<NT>(wp + off1);
                wp += kt_stride;
            }
#endif
            int rem_fetch = n_kt - 2;
            uint32_t a0, a1, a2, a3;
            nc_dq8_15bit_from_2u32(u0, u1, sh, a0, a1, a2, a3);
            u0 = pu0; u1 = pu1;
            const half* xb0 = x_ptr_for(0, 0, false);
            const half* xl0 = x_ptr_for(0, 0, true);
            hf::wmma_hv_t b_cur = hf::ld_wmma_hv((NM == 1) ? xl0 : xb0, whi);
            store_sw(0, a0, a1, a2, a3);
#if defined(NEFON_HIP_WMMA_GFX11)
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            hf::wmma_hv_t a_cur = hf::ld_wmma_hv(&s_w_warp[0][l16][0], whi);
            if constexpr (SW_SLOTS == 1) asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
            hf::wmma_hv_t a_cur = hf::mma_a_to_wmma_hv(a0, a1, a2, a3, lane);
#endif
            int cur = 0;
            for (int kb = 0; kb < n_kb; ++kb) {
                for (int sub = 0; sub < 8; ++sub) {
                    const half* xb = x_ptr_for(kb, sub, false);
                    const half* xl = x_ptr_for(kb, sub, true);
                    const bool has_nxt = (kb + 1 < n_kb) || (sub < 7);
                    if (has_nxt) {
                        const int n_kb_i  = (sub < 7) ? kb : (kb + 1);
                        const int n_sub_i = (sub < 7) ? (sub + 1) : 0;
                        const half* nxb = x_ptr_for(n_kb_i, n_sub_i, false);
                        const half* nxl = x_ptr_for(n_kb_i, n_sub_i, true);
                        const hf::wmma_hv_t b_nxt = hf::ld_wmma_hv((NM == 1) ? nxl : nxb, whi);
                        uint32_t nu0 = 0u, nu1 = 0u;
                        if (rem_fetch > 0) {
#if NC_EXL3_HAS_RAW_BUF_LOAD
                            nu0 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, off0, wp_soff);
                            nu1 = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, off1, wp_soff);
                            wp_soff += kt_stride_b;
#else
                            nu0 = nc_exl3_ld_weight_global<NT>(wp + off0);
                            nu1 = nc_exl3_ld_weight_global<NT>(wp + off1);
                            wp += kt_stride;
#endif
                            --rem_fetch;
                        }
                        const int nxt = cur ^ 1;
                        uint32_t na0, na1, na2, na3;
                        nc_dq8_15bit_from_2u32(u0, u1, sh, na0, na1, na2, na3);
                        u0 = nu0; u1 = nu1;
#if defined(NEFON_HIP_WMMA_GFX11)
                        if constexpr (SW_SLOTS == 2) {
                            store_sw(nxt, na0, na1, na2, na3);
                            wmma_from_ahv(a_cur, b_cur, xb, xl);
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                            a_cur = hf::ld_wmma_hv(&s_w_warp[nxt][l16][0], whi);
                        } else {
                            wmma_from_ahv(a_cur, b_cur, xb, xl);
                            store_sw(0, na0, na1, na2, na3);
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                            a_cur = hf::ld_wmma_hv(&s_w_warp[0][l16][0], whi);
                            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        }
#else
                        wmma_from_ahv(a_cur, b_cur, xb, xl);
                        a_cur = hf::mma_a_to_wmma_hv(na0, na1, na2, na3, lane);
#endif
                        b_cur = b_nxt;
                        cur = nxt;
                    } else {
                        wmma_from_ahv(a_cur, b_cur, xb, xl);
                    }
                }
            }
            return;
        } else {
            // Software-pipelined 2.5 bpw (71.9% of Core-v6 experts):
        //   - Keeps DqHalfLaneMeta<2> packed in 1 VGPR (p0) to stay off gfx1100 VGPR cliffs.
        //   - 1-deep global prefetch overlaps 4x u32 trellis loads with dequant + WMMA.
        //   - Cross-iteration SW_SLOTS==2 LDS ping-pong eliminates 2x lgkmcnt(0) drains.
        const uint32_t p0 = hf::DqHalfLaneMeta<2>(lane).p0;
        const uint32_t s7 = (p0 >> 10) & 31u;
        const uint32_t s3 = (p0 >> 25) & 31u;
#if NC_EXL3_HAS_RAW_BUF_LOAD
        const nc_exl3_buf_rsrc_t wp_rsrc = nc_exl3_make_buf_rsrc(wp);
        const uint32_t kt_stride_b = static_cast<uint32_t>(kt_stride << 2);
        uint32_t wp_soff = 0u;
        auto fetch_25 = [&](uint32_t soff, uint32_t& a7, uint32_t& b7, uint32_t& a3w, uint32_t& b3w) {
            a7  = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, p0 & 31u, soff);
            b7  = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, (p0 >> 5) & 31u, soff);
            a3w = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, (p0 >> 15) & 31u, soff);
            b3w = nc_exl3_buf_load_u32_rsrc<NT>(wp_rsrc, (p0 >> 20) & 31u, soff);
        };
        uint32_t u0, u1, u2, u3;
        fetch_25(wp_soff, u0, u1, u2, u3);
        wp_soff += kt_stride_b;
        uint32_t pu0 = 0u, pu1 = 0u, pu2 = 0u, pu3 = 0u;
        if (n_kt > 1) {
            fetch_25(wp_soff, pu0, pu1, pu2, pu3);
            wp_soff += kt_stride_b;
        }
#else
        auto fetch_25 = [&](const uint32_t* p, uint32_t& a7, uint32_t& b7, uint32_t& a3w, uint32_t& b3w) {
            a7  = nc_exl3_ld_weight_global<NT>(p + (p0 & 31u));
            b7  = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 5) & 31u));
            a3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 15) & 31u));
            b3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 20) & 31u));
        };
        uint32_t u0, u1, u2, u3;
        fetch_25(wp, u0, u1, u2, u3);
        wp += kt_stride;
        uint32_t pu0 = 0u, pu1 = 0u, pu2 = 0u, pu3 = 0u;
        if (n_kt > 1) {
            fetch_25(wp, pu0, pu1, pu2, pu3);
            wp += kt_stride;
        }
#endif
        int rem_fetch = n_kt - 2;

        uint32_t a0, a1, a2, a3;
        nc_dq8_half_from_regs<2>(u0, u1, u2, u3, s7, s3, a0, a1, a2, a3);
        u0 = pu0; u1 = pu1; u2 = pu2; u3 = pu3;
        const half* xb0 = x_ptr_for(0, 0, false);
        const half* xl0 = x_ptr_for(0, 0, true);
        hf::wmma_hv_t b_cur = hf::ld_wmma_hv((NM == 1) ? xl0 : xb0, whi);
        store_sw(0, a0, a1, a2, a3);
#if defined(NEFON_HIP_WMMA_GFX11)
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        hf::wmma_hv_t a_cur = hf::ld_wmma_hv(&s_w_warp[0][l16][0], whi);
        if constexpr (SW_SLOTS == 1) asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
        hf::wmma_hv_t a_cur = hf::mma_a_to_wmma_hv(a0, a1, a2, a3, lane);
#endif
        int cur = 0;
        for (int kb = 0; kb < n_kb; ++kb) {
            for (int sub = 0; sub < 8; ++sub) {
                const half* xb = x_ptr_for(kb, sub, false);
                const half* xl = x_ptr_for(kb, sub, true);
                const bool has_nxt = (kb + 1 < n_kb) || (sub < 7);
                if (has_nxt) {
                    const int n_kb_i  = (sub < 7) ? kb : (kb + 1);
                    const int n_sub_i = (sub < 7) ? (sub + 1) : 0;
                    const half* nxb = x_ptr_for(n_kb_i, n_sub_i, false);
                    const half* nxl = x_ptr_for(n_kb_i, n_sub_i, true);
                    const hf::wmma_hv_t b_nxt = hf::ld_wmma_hv((NM == 1) ? nxl : nxb, whi);
                    uint32_t nu0 = 0u, nu1 = 0u, nu2 = 0u, nu3 = 0u;
                    if (rem_fetch > 0) {
#if NC_EXL3_HAS_RAW_BUF_LOAD
                        fetch_25(wp_soff, nu0, nu1, nu2, nu3);
                        wp_soff += kt_stride_b;
#else
                        fetch_25(wp, nu0, nu1, nu2, nu3);
                        wp += kt_stride;
#endif
                        --rem_fetch;
                    }
                    const int nxt = cur ^ 1;
                    uint32_t na0, na1, na2, na3;
                    nc_dq8_half_from_regs<2>(u0, u1, u2, u3, s7, s3, na0, na1, na2, na3);
                    u0 = nu0; u1 = nu1; u2 = nu2; u3 = nu3;
#if defined(NEFON_HIP_WMMA_GFX11)
                    if constexpr (SW_SLOTS == 2) {
                        store_sw(nxt, na0, na1, na2, na3);
                        wmma_from_ahv(a_cur, b_cur, xb, xl);
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        a_cur = hf::ld_wmma_hv(&s_w_warp[nxt][l16][0], whi);
                    } else {
                        wmma_from_ahv(a_cur, b_cur, xb, xl);
                        store_sw(0, na0, na1, na2, na3);
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        a_cur = hf::ld_wmma_hv(&s_w_warp[0][l16][0], whi);
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    }
#else
                    wmma_from_ahv(a_cur, b_cur, xb, xl);
                    a_cur = hf::mma_a_to_wmma_hv(na0, na1, na2, na3, lane);
#endif
                    b_cur = b_nxt;
                    cur = nxt;
                } else {
                    wmma_from_ahv(a_cur, b_cur, xb, xl);
                }
            }
        }
        }
        return;
    }

    const hf::Dq5LaneMeta m5(lane);
    const hf::Dq6LaneMeta m6(lane);
    uint32_t a0, a1, a2, a3;
    hf::dq8_mul1_bits_mma_a<K_BITS, NT>(wp, lane, m5, m6, a0, a1, a2, a3);
    wp += kt_stride;
    const half* xb0 = x_ptr_for(0, 0, false);
    const half* xl0 = x_ptr_for(0, 0, true);
    hf::wmma_hv_t b_cur = hf::ld_wmma_hv((NM == 1) ? xl0 : xb0, whi);
    store_sw(0, a0, a1, a2, a3);
#if defined(NEFON_HIP_WMMA_GFX11)
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    hf::wmma_hv_t a_cur = hf::ld_wmma_hv(&s_w_warp[0][l16][0], whi);
    if constexpr (SW_SLOTS == 1) asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
    hf::wmma_hv_t a_cur = hf::mma_a_to_wmma_hv(a0, a1, a2, a3, lane);
#endif
    int cur = 0;
    for (int kb = 0; kb < n_kb; ++kb) {
        for (int sub = 0; sub < 8; ++sub) {
            const half* xb = x_ptr_for(kb, sub, false);
            const half* xl = x_ptr_for(kb, sub, true);
            const bool has_nxt = (kb + 1 < n_kb) || (sub < 7);
            if (has_nxt) {
                const int n_kb_i  = (sub < 7) ? kb : (kb + 1);
                const int n_sub_i = (sub < 7) ? (sub + 1) : 0;
                const half* nxb = x_ptr_for(n_kb_i, n_sub_i, false);
                const half* nxl = x_ptr_for(n_kb_i, n_sub_i, true);
                const hf::wmma_hv_t b_nxt = hf::ld_wmma_hv((NM == 1) ? nxl : nxb, whi);
                const int nxt = cur ^ 1;
                uint32_t na0, na1, na2, na3;
                hf::dq8_mul1_bits_mma_a<K_BITS, NT>(wp, lane, m5, m6, na0, na1, na2, na3);
                wp += kt_stride;
#if defined(NEFON_HIP_WMMA_GFX11)
                if constexpr (SW_SLOTS == 2) {
                    store_sw(nxt, na0, na1, na2, na3);
                    wmma_from_ahv(a_cur, b_cur, xb, xl);
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    a_cur = hf::ld_wmma_hv(&s_w_warp[nxt][l16][0], whi);
                } else {
                    wmma_from_ahv(a_cur, b_cur, xb, xl);
                    store_sw(0, na0, na1, na2, na3);
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    a_cur = hf::ld_wmma_hv(&s_w_warp[0][l16][0], whi);
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                }
#else
                wmma_from_ahv(a_cur, b_cur, xb, xl);
                a_cur = hf::mma_a_to_wmma_hv(na0, na1, na2, na3, lane);
#endif
                b_cur = b_nxt;
                cur = nxt;
            } else {
                wmma_from_ahv(a_cur, b_cur, xb, xl);
            }
        }
    }
}
#else
// Portable CUDA Tensor-Core MMA (m16n8k16) loop for 8/16 warps x 1 N-tile, up to 64 tokens (NM8 = 1..8 x 8-token MMA!).
template <int K_BITS, int NM8, bool NT, bool VARA2 = true>
__device__ __forceinline__ void nc_exl3_cuda_mma16_tile_loop_1n(
    const uint32_t* __restrict__ trellis_u32,
    const half* __restrict__ tile_x,
    int cnt,
    int n_tiles,
    int nt,
    int k_start,
    int k_end,
    int lane,
    float d0[NM8], float d1[NM8], float d2[NM8], float d3[NM8],
    size_t row_stride_half = 128ULL,
    size_t kb_stride_override = 0ULL)
{
    if (k_start >= k_end) return;
    constexpr int TILE_U32 = hf::exl3_tile_u32(K_BITS);
    const size_t kt_stride = static_cast<size_t>(n_tiles) * static_cast<size_t>(TILE_U32);
    const uint32_t* wp = trellis_u32 + (static_cast<size_t>(k_start) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt)) * static_cast<size_t>(TILE_U32);
    const size_t kb_stride_u32 = (kb_stride_override != 0ULL) ? (kb_stride_override >> 1) : (static_cast<size_t>(cnt) * 64ULL);
    const int n_kb = (k_end - k_start) >> 3;
    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int k_off0   = tid_in_g * 2;

    const uint32_t* x_ptrs[NM8];
    bool valid_r[NM8];
#pragma unroll
    for (int mb = 0; mb < NM8; ++mb) {
        const int r = mb * 8 + group_id;
        valid_r[mb] = (r < cnt);
        x_ptrs[mb]  = valid_r[mb] ? reinterpret_cast<const uint32_t*>(tile_x + static_cast<size_t>(r) * row_stride_half + k_off0) : nullptr;
    }

    const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
    const uint32_t i_hi = (i_lo + 15u) & 15u;
    const uint32_t sh   = (lane & 1) ? 0u : 16u;
    const hf::Dq5LaneMeta m5(lane);
    const hf::Dq6LaneMeta m6(lane);
    for (int kb = 0; kb < n_kb; ++kb) {
        const size_t kb_u32 = static_cast<size_t>(kb) * kb_stride_u32;
        for (int sub = 0; sub < 8; ++sub) {
            uint32_t a0, a1, a2, a3;
            if constexpr (K_BITS == 2 && VARA2) {
                nc_dq8_2bit_vara<NT>(wp, i_lo, i_hi, sh, a0, a1, a2, a3);
            } else {
                hf::dq8_mul1_bits_mma_a<K_BITS, NT>(wp, lane, m5, m6, a0, a1, a2, a3);
            }
#pragma unroll
            for (int mb = 0; mb < NM8; ++mb) {
                const uint32_t b0 = valid_r[mb] ? __ldg(x_ptrs[mb] + kb_u32 + (sub << 3))     : 0u;
                const uint32_t b1 = valid_r[mb] ? __ldg(x_ptrs[mb] + kb_u32 + (sub << 3) + 4) : 0u;
                hf::mma_m16n8k16_f32_f16(d0[mb], d1[mb], d2[mb], d3[mb], a0, a1, a2, a3, b0, b1);
            }
            wp += kt_stride;
        }
    }
}
#endif

// WMMA / Tensor-Core Grouped W1 Prefill Kernel (TILE_M = 64/128, MAX_NM in {1,2,4,8}, 8 warps x 1 N-tile = 128 cols!)
template <int BITS_MODE, int MAX_NM = 4, bool NT = true, bool VARA2 = true, bool BIAS_FREE = false, int TILE_M_PARAM = EXL3_PF_TILE_M>
__global__ __launch_bounds__(256)
void nemochonk_exl3_moe_w1_wmma_prefill_kernel(
    const half* __restrict__ x_rot_blk,              // [tp * L] compact tile-blocked [u][kb][m][128]
    Exl3GroupPlanView plan,
    const Exl3MoeExpertDev* __restrict__ experts,    // [E]
    half* __restrict__ a1_rot_blk,                   // [tp * FF] compact tile-blocked [u][nb][m][128]
    int L, int FF, int E,
    float clamp_scale)
{
    static_assert(MAX_NM == 1 || MAX_NM == 2 || MAX_NM == 4 || MAX_NM == 8, "MAX_NM must be 1, 2, 4, or 8");
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
#if defined(NEFON_HIP_WMMA_GFX11)
    union W1WmmaSmem {
        uint32_t s_w[8][2][16][12]; // 12,288 B (SW_SLOTS=2: 8 CTAs/WGP on 128 KiB WGP LDS)
        struct {
            float s_out[16][128];   //  8,192 B (processed 16 tokens at a time!)
            float s_xsum[16];       //     64 B (exact col-0 bias-free row sum, 0 extra LDS!)
        } ep;
    };
    __shared__ W1WmmaSmem smem;
#else
    __shared__ float s_out_buf[16][128];
    __shared__ float s_xsum_buf[16];
#endif
#else
    __shared__ float s_out[16][128];
#endif

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const int nb   = blockIdx.x;  // 0 .. (FF >> 7) - 1
    const int n_tiles  = FF >> 4;
    const int total_kt = L >> 4;
    const int nt       = (nb << 3) + warp;
    const int n_uniq   = *plan.num_uniq;

    auto run_tile = [&](int u_raw) {
    const int u = plan.uniq_idx ? plan.uniq_idx[u_raw] : (plan.uniq_start ? (*plan.uniq_start + u_raw) : u_raw);

    const int e    = plan.uniq_e[u];
    const int cnt  = plan.uniq_cnt[u];
    const int base = plan.uniq_base[u];
    if (e < 0 || e >= E || cnt <= 0) return;
    const Exl3MoeExpertDev& ex = experts[e];
    if (!ex.w1_trellis || !ex.w1_svh || !ex.w2_suh) return;

    const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w1_trellis));
    const half* tile_x = x_rot_blk + static_cast<size_t>(base) * static_cast<size_t>(L);
    const int n_m16 = min(MAX_NM, (cnt + 15) >> 4); // 1..MAX_NM

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
    const int wcol = lane & 15;
    const int whi  = lane >> 4;
    hf::wmma_fv8_t wacc[MAX_NM];
    float xsum_acc[MAX_NM];
#pragma unroll
    for (int mb = 0; mb < MAX_NM; ++mb) {
        wacc[mb] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        xsum_acc[mb] = 0.f;
    }
    bool bf_used = false;

    const half* x_base = tile_x + static_cast<size_t>(wcol) * 128ULL;
    const int last_row = ((n_m16 - 1) << 4) + wcol;
    const half* x_last = tile_x + static_cast<size_t>((last_row < cnt) ? last_row : 0) * 128ULL;

    auto run_b_nm = [&]<int B, int NM>() {
        constexpr bool USE_BF = BIAS_FREE && (B == 15 || B == 25 || B == 3);
        hf::wmma_fv8_t acc_tmp[NM];
        float xs_tmp[NM];
#pragma unroll
        for (int mb = 0; mb < NM; ++mb) { acc_tmp[mb] = wacc[mb]; xs_tmp[mb] = 0.f; }
        nc_exl3_hip_wmma16_tile_loop_1n<B, NM, NT, VARA2, 2, USE_BF>(
            trellis_u32, x_base, x_last, cnt, whi, n_tiles, nt, 0, total_kt, lane,
#if defined(NEFON_HIP_WMMA_GFX11)
            smem.s_w[warp],
#endif
            acc_tmp, 0ULL, USE_BF ? xs_tmp : nullptr);
#pragma unroll
        for (int mb = 0; mb < NM; ++mb) {
            wacc[mb] = acc_tmp[mb];
            if constexpr (USE_BF) xsum_acc[mb] = xs_tmp[mb];
        }
        if constexpr (USE_BF) bf_used = true;
    };
    auto run_b = [&]<int B>() {
        if constexpr (MAX_NM == 1) {
            run_b_nm.template operator()<B, 1>();
        } else if constexpr (MAX_NM == 2) {
            if (n_m16 == 1) run_b_nm.template operator()<B, 1>();
            else            run_b_nm.template operator()<B, 2>();
        } else if constexpr (MAX_NM == 4) {
            if (n_m16 == 1)      run_b_nm.template operator()<B, 1>();
            else if (n_m16 == 2) run_b_nm.template operator()<B, 2>();
            else if (n_m16 == 3) run_b_nm.template operator()<B, 3>();
            else                 run_b_nm.template operator()<B, 4>();
        } else {
            switch (n_m16) {
                case 1: run_b_nm.template operator()<B, 1>(); break;
                case 2: run_b_nm.template operator()<B, 2>(); break;
                case 3: run_b_nm.template operator()<B, 3>(); break;
                case 4: run_b_nm.template operator()<B, 4>(); break;
                case 5: run_b_nm.template operator()<B, 5>(); break;
                case 6: run_b_nm.template operator()<B, 6>(); break;
                case 7: run_b_nm.template operator()<B, 7>(); break;
                default: run_b_nm.template operator()<B, 8>(); break;
            }
        }
    };

    if constexpr (BITS_MODE == 2)      run_b.template operator()<2>();
    else if constexpr (BITS_MODE == 3) run_b.template operator()<3>();
    else if constexpr (BITS_MODE == 15) run_b.template operator()<15>();
    else if constexpr (BITS_MODE == 23) {
        if (ex.w1_bits == 2)      run_b.template operator()<2>();
        else if (ex.w1_bits == 3) run_b.template operator()<3>();
    } else if constexpr (BITS_MODE == 215) {
        if (ex.w1_bits == 2)       run_b.template operator()<2>();
        else if (ex.w1_bits == 15) run_b.template operator()<15>();
    } else if constexpr (BITS_MODE == 253) {
        if (ex.w1_bits == 25)     run_b.template operator()<25>();
        else if (ex.w1_bits == 3) run_b.template operator()<3>();
    } else {
        switch (ex.w1_bits) {
            case 1: run_b.template operator()<1>(); break;
            case 2: run_b.template operator()<2>(); break;
            case 3: run_b.template operator()<3>(); break;
            case 4: run_b.template operator()<4>(); break;
            case 5: run_b.template operator()<5>(); break;
            case 6: run_b.template operator()<6>(); break;
            case 8: run_b.template operator()<8>(); break;
            case 15: run_b.template operator()<15>(); break;
            case 25: run_b.template operator()<25>(); break;
            case 35: run_b.template operator()<35>(); break;
            default: break;
        }
    }

#if defined(NEFON_HIP_WMMA_GFX11)
    nc_cta_lds_barrier();
    float (&s_out)[16][128] = smem.ep.s_out;
    float (&s_xsum)[16]     = smem.ep.s_xsum;
#else
    float (&s_out)[16][128] = s_out_buf;
    float (&s_xsum)[16]     = s_xsum_buf;
#endif
    // Load epilogue scales AFTER K-loop (saves 10 VGPRs during the hot K-loop!)
    const int loc = lane << 2;
    const int col = (nb << 7) + loc;
    const uint2 sv = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w1_svh + col));
    const uint2 du = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w2_suh + col));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
    const half2 u0 = *reinterpret_cast<const half2*>(&du.x), u1 = *reinterpret_cast<const half2*>(&du.y);
    const float sf0_raw = __low2float(s0);
    const float sf0 = bf_used ? (sf0_raw * hf::EXL3_MUL1_KINV_F32) : sf0_raw;
    const float sf1 = bf_used ? (__high2float(s0) * hf::EXL3_MUL1_KINV_F32) : __high2float(s0);
    const float sf2 = bf_used ? (__low2float(s1)  * hf::EXL3_MUL1_KINV_F32) : __low2float(s1);
    const float sf3 = bf_used ? (__high2float(s1) * hf::EXL3_MUL1_KINV_F32) : __high2float(s1);
    const float col0_bias_sv = (bf_used && lane == 0)
        ? (NC_EXL3_CENTERED_BIAS_POST_WHT_COL0 * sf0_raw) : 0.0f;
    const float uf0 = __low2float(u0), uf1 = __high2float(u0), uf2 = __low2float(u1), uf3 = __high2float(u1);
    half* nb_dst = a1_rot_blk + static_cast<size_t>(base) * static_cast<size_t>(FF)
                 + static_cast<size_t>(nb) * static_cast<size_t>(cnt) * 128ULL;
    const int n_base = warp << 4;
    for (int mb = 0; mb < n_m16; ++mb) {
        const int m_off = mb << 4;
        const int m_cnt = min(16, cnt - m_off);
        if (wcol < m_cnt) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_out[wcol][n_base + hf::wmma_acc_row(j, whi)] = wacc[mb][j];
            }
            if (bf_used && warp == 0 && whi == 0) {
                s_xsum[wcol] = xsum_acc[mb];
            }
        }
        nc_cta_lds_barrier();
        for (int ml = warp; ml < m_cnt; ml += 8) {
            const float4 f = *reinterpret_cast<const float4*>(&s_out[ml][loc]);
            float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
            hf::wht128_warp_f32(v0, v1, v2, v3, lane);
            if (bf_used) {
                v0 = fmaf(s_xsum[ml], col0_bias_sv, v0 * sf0);
                v1 *= sf1; v2 *= sf2; v3 *= sf3;
            } else {
                v0 *= sf0; v1 *= sf1; v2 *= sf2; v3 *= sf3;
            }

            float d0 = nemochonk_clamped_relu2(v0, clamp_scale) * uf0;
            float d1 = nemochonk_clamped_relu2(v1, clamp_scale) * uf1;
            float d2 = nemochonk_clamped_relu2(v2, clamp_scale) * uf2;
            float d3 = nemochonk_clamped_relu2(v3, clamp_scale) * uf3;
            hf::wht128_warp_f32(d0, d1, d2, d3, lane);

            uint2 ov;
            const half2 o0 = __floats2half2_rn(d0, d1);
            const half2 o1 = __floats2half2_rn(d2, d3);
            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
            *reinterpret_cast<uint2*>(nb_dst + static_cast<size_t>(m_off + ml) * 128ULL + loc) = ov;
        }
        if (mb + 1 < n_m16) nc_cta_lds_barrier();
    }
#else
    constexpr int MAX_NM8 = MAX_NM * 2;
    const int n_m8 = min(MAX_NM8, (cnt + 7) >> 3);
    float d0[MAX_NM8] = {}, d1[MAX_NM8] = {}, d2[MAX_NM8] = {}, d3[MAX_NM8] = {};
    auto run_b_nm = [&]<int B, int NM8>() {
        float t0[NM8] = {}, t1[NM8] = {}, t2[NM8] = {}, t3[NM8] = {};
        nc_exl3_cuda_mma16_tile_loop_1n<B, NM8, NT, VARA2>(
            trellis_u32, tile_x, cnt, n_tiles, nt, 0, total_kt, lane, t0, t1, t2, t3);
#pragma unroll
        for (int mb = 0; mb < NM8; ++mb) { d0[mb] = t0[mb]; d1[mb] = t1[mb]; d2[mb] = t2[mb]; d3[mb] = t3[mb]; }
    };
    auto run_b = [&]<int B>() {
        if constexpr (MAX_NM == 1) {
            if (n_m8 == 1) run_b_nm.template operator()<B, 1>();
            else           run_b_nm.template operator()<B, 2>();
        } else if constexpr (MAX_NM == 2) {
            switch (n_m8) {
                case 1: run_b_nm.template operator()<B, 1>(); break;
                case 2: run_b_nm.template operator()<B, 2>(); break;
                case 3: run_b_nm.template operator()<B, 3>(); break;
                default: run_b_nm.template operator()<B, 4>(); break;
            }
        } else {
            switch (n_m8) {
                case 1: run_b_nm.template operator()<B, 1>(); break;
                case 2: run_b_nm.template operator()<B, 2>(); break;
                case 3: run_b_nm.template operator()<B, 3>(); break;
                case 4: run_b_nm.template operator()<B, 4>(); break;
                case 5: run_b_nm.template operator()<B, 5>(); break;
                case 6: run_b_nm.template operator()<B, 6>(); break;
                case 7: run_b_nm.template operator()<B, 7>(); break;
                default: run_b_nm.template operator()<B, 8>(); break;
            }
        }
    };
    if constexpr (BITS_MODE == 2)      run_b.template operator()<2>();
    else if constexpr (BITS_MODE == 3) run_b.template operator()<3>();
    else if constexpr (BITS_MODE == 15) run_b.template operator()<15>();
    else if constexpr (BITS_MODE == 23) {
        if (ex.w1_bits == 2)      run_b.template operator()<2>();
        else if (ex.w1_bits == 3) run_b.template operator()<3>();
    } else if constexpr (BITS_MODE == 215) {
        if (ex.w1_bits == 2)       run_b.template operator()<2>();
        else if (ex.w1_bits == 15) run_b.template operator()<15>();
    } else if constexpr (BITS_MODE == 253) {
        if (ex.w1_bits == 25)     run_b.template operator()<25>();
        else if (ex.w1_bits == 3) run_b.template operator()<3>();
    } else {
        switch (ex.w1_bits) {
            case 1: run_b.template operator()<1>(); break;
            case 2: run_b.template operator()<2>(); break;
            case 3: run_b.template operator()<3>(); break;
            case 4: run_b.template operator()<4>(); break;
            case 5: run_b.template operator()<5>(); break;
            case 6: run_b.template operator()<6>(); break;
            case 8: run_b.template operator()<8>(); break;
            case 15: run_b.template operator()<15>(); break;
            case 25: run_b.template operator()<25>(); break;
            case 35: run_b.template operator()<35>(); break;
            default: break;
        }
    }
    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int n_lo = (warp << 4) + group_id;
    const int n_hi = n_lo + 8;
    const int m0 = tid_in_g * 2;
    const int m1 = m0 + 1;
    const int loc = lane << 2;
    const int col = (nb << 7) + loc;
    const uint2 sv = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w1_svh + col));
    const uint2 du = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w2_suh + col));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
    const half2 u0 = *reinterpret_cast<const half2*>(&du.x), u1 = *reinterpret_cast<const half2*>(&du.y);
    const float sf0 = __low2float(s0), sf1 = __high2float(s0), sf2 = __low2float(s1), sf3 = __high2float(s1);
    const float uf0 = __low2float(u0), uf1 = __high2float(u0), uf2 = __low2float(u1), uf3 = __high2float(u1);
    half* nb_dst = a1_rot_blk + static_cast<size_t>(base) * static_cast<size_t>(FF)
                 + static_cast<size_t>(nb) * static_cast<size_t>(cnt) * 128ULL;
    for (int mb16 = 0; mb16 < n_m16; ++mb16) {
        const int m_off = mb16 << 4;
        const int m_cnt = min(16, cnt - m_off);
        const int b0 = mb16 * 2;
        const int b1 = b0 + 1;
        if (m0 < m_cnt) { s_out[m0][n_lo] = d0[b0]; s_out[m0][n_hi] = d2[b0]; }
        if (m1 < m_cnt) { s_out[m1][n_lo] = d1[b0]; s_out[m1][n_hi] = d3[b0]; }
        if (8 + m0 < m_cnt) { s_out[8 + m0][n_lo] = d0[b1]; s_out[8 + m0][n_hi] = d2[b1]; }
        if (8 + m1 < m_cnt) { s_out[8 + m1][n_lo] = d1[b1]; s_out[8 + m1][n_hi] = d3[b1]; }
        __syncthreads();
        for (int ml = warp; ml < m_cnt; ml += 8) {
            const float4 f = *reinterpret_cast<const float4*>(&s_out[ml][loc]);
            float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
            hf::wht128_warp_f32(v0, v1, v2, v3, lane);

            float r0 = nemochonk_clamped_relu2(v0 * sf0, clamp_scale) * uf0;
            float r1 = nemochonk_clamped_relu2(v1 * sf1, clamp_scale) * uf1;
            float r2 = nemochonk_clamped_relu2(v2 * sf2, clamp_scale) * uf2;
            float r3 = nemochonk_clamped_relu2(v3 * sf3, clamp_scale) * uf3;
            hf::wht128_warp_f32(r0, r1, r2, r3, lane);

            uint2 ov;
            const half2 o0 = __floats2half2_rn(r0, r1);
            const half2 o1 = __floats2half2_rn(r2, r3);
            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
            *reinterpret_cast<uint2*>(nb_dst + static_cast<size_t>(m_off + ml) * 128ULL + loc) = ov;
        }
        if (mb16 + 1 < n_m16) __syncthreads();
    }
#endif
    };

    // Grid-stride over plan entries: tiled groups may hold more tiles than grp_tiles_grid
    // (skewed routing packs small tail tiles together, e.g., M=512 E=128 REAM under MALL_CAP=1).
    for (int u_raw = blockIdx.y; u_raw < n_uniq; u_raw += gridDim.y) {
        run_tile(u_raw);
        if (u_raw + static_cast<int>(gridDim.y) < n_uniq) {
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
            nc_cta_lds_barrier();
#else
            __syncthreads();
#endif
        }
    }
}

// WMMA / Tensor-Core Grouped Split-K W2 Prefill Kernel (TILE_M = 64/128, MAX_NM in {1,2,4,8}, 8 warps x 1 N-tile = 128 cols)
template <int BITS_MODE, int MAX_NM = 4, bool NT = true, bool VARA2 = true, bool BIAS_FREE = false, int TILE_M_PARAM = EXL3_PF_TILE_M>
__global__ __launch_bounds__(256)
void nemochonk_exl3_moe_w2_wmma_prefill_kernel(
    const half* __restrict__ a1_rot_blk,             // [tp * FF] compact tile-blocked [u][kb][m][128]
    Exl3GroupPlanView plan,
    const Exl3MoeExpertDev* __restrict__ experts,    // [E]
    float* __restrict__ partials,                    // [k_grid, tp, L]
    int FF, int L, int total_pairs, int E, int k_grid)
{
    static_assert(MAX_NM == 1 || MAX_NM == 2 || MAX_NM == 4 || MAX_NM == 8, "MAX_NM must be 1, 2, 4, or 8");
    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;
    const int nt   = (blockIdx.x << 3) + warp;
    const int kp   = blockIdx.y;
    const int n_tiles = L >> 4;
    if (nt >= n_tiles) return;

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    __shared__ uint32_t s_w[8][2][16][12]; // 12,288 B/CTA (SW_SLOTS=2: 8 CTAs/WGP on 128 KiB WGP LDS)
#endif
    const int total_kb = FF >> 7;
    const int kb_per   = (total_kb + k_grid - 1) / k_grid;
    const int kb_start = kp * kb_per;
    const int kb_end   = min(total_kb, kb_start + kb_per);
    const int k_start  = kb_start << 3;
    const int k_end    = kb_end << 3;
    const int n_uniq   = *plan.num_uniq;

    auto run_tile = [&](int u_raw) {
    const int u = plan.uniq_idx ? plan.uniq_idx[u_raw] : (plan.uniq_start ? (*plan.uniq_start + u_raw) : u_raw);

    const int e    = plan.uniq_e[u];
    const int cnt  = plan.uniq_cnt[u];
    const int base = plan.uniq_base[u];
    if (e < 0 || e >= E || cnt <= 0) return;
    const Exl3MoeExpertDev& ex = experts[e];
    if (!ex.w2_trellis) return;

    const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w2_trellis));
    const half* tile_a1 = a1_rot_blk + static_cast<size_t>(base) * static_cast<size_t>(FF)
                        + static_cast<size_t>(kb_start) * static_cast<size_t>(cnt) * 128ULL;

    const int n_m16 = min(MAX_NM, (cnt + 15) >> 4); // 1..MAX_NM

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
    const int wcol = lane & 15;
    const int whi  = lane >> 4;
    hf::wmma_fv8_t wacc[MAX_NM];
    float xsum_acc[MAX_NM];
#pragma unroll
    for (int mb = 0; mb < MAX_NM; ++mb) {
        wacc[mb] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        xsum_acc[mb] = 0.f;
    }
    bool bf_used = false;

    const half* x_base = tile_a1 + static_cast<size_t>(wcol) * 128ULL;
    const int last_row = ((n_m16 - 1) << 4) + wcol;
    const half* x_last = tile_a1 + static_cast<size_t>((last_row < cnt) ? last_row : 0) * 128ULL;

    auto run_b_nm = [&]<int B, int NM>() {
        constexpr bool USE_BF = BIAS_FREE && (B == 15 || B == 25 || B == 3);
        hf::wmma_fv8_t acc_tmp[NM];
        float xs_tmp[NM];
#pragma unroll
        for (int mb = 0; mb < NM; ++mb) { acc_tmp[mb] = wacc[mb]; xs_tmp[mb] = 0.f; }
        nc_exl3_hip_wmma16_tile_loop_1n<B, NM, NT, VARA2, 2, USE_BF>(
            trellis_u32, x_base, x_last, cnt, whi, n_tiles, nt, k_start, k_end, lane,
#if defined(NEFON_HIP_WMMA_GFX11)
            s_w[warp],
#endif
            acc_tmp, 0ULL, USE_BF ? xs_tmp : nullptr);
#pragma unroll
        for (int mb = 0; mb < NM; ++mb) {
            wacc[mb] = acc_tmp[mb];
            if constexpr (USE_BF) xsum_acc[mb] = xs_tmp[mb];
        }
        if constexpr (USE_BF) bf_used = true;
    };
    auto run_b = [&]<int B>() {
        if constexpr (MAX_NM == 1) {
            run_b_nm.template operator()<B, 1>();
        } else if constexpr (MAX_NM == 2) {
            if (n_m16 == 1) run_b_nm.template operator()<B, 1>();
            else            run_b_nm.template operator()<B, 2>();
        } else if constexpr (MAX_NM == 4) {
            if (n_m16 == 1)      run_b_nm.template operator()<B, 1>();
            else if (n_m16 == 2) run_b_nm.template operator()<B, 2>();
            else if (n_m16 == 3) run_b_nm.template operator()<B, 3>();
            else                 run_b_nm.template operator()<B, 4>();
        } else {
            switch (n_m16) {
                case 1: run_b_nm.template operator()<B, 1>(); break;
                case 2: run_b_nm.template operator()<B, 2>(); break;
                case 3: run_b_nm.template operator()<B, 3>(); break;
                case 4: run_b_nm.template operator()<B, 4>(); break;
                case 5: run_b_nm.template operator()<B, 5>(); break;
                case 6: run_b_nm.template operator()<B, 6>(); break;
                case 7: run_b_nm.template operator()<B, 7>(); break;
                default: run_b_nm.template operator()<B, 8>(); break;
            }
        }
    };

    if (k_start < k_end) {
        if constexpr (BITS_MODE == 2)      run_b.template operator()<2>();
        else if constexpr (BITS_MODE == 3) run_b.template operator()<3>();
        else if constexpr (BITS_MODE == 15) run_b.template operator()<15>();
        else if constexpr (BITS_MODE == 23) {
            if (ex.w2_bits == 2)      run_b.template operator()<2>();
            else if (ex.w2_bits == 3) run_b.template operator()<3>();
        } else if constexpr (BITS_MODE == 215) {
            if (ex.w2_bits == 2)       run_b.template operator()<2>();
            else if (ex.w2_bits == 15) run_b.template operator()<15>();
        } else if constexpr (BITS_MODE == 253) {
            if (ex.w2_bits == 25)     run_b.template operator()<25>();
            else if (ex.w2_bits == 3) run_b.template operator()<3>();
        } else {
            switch (ex.w2_bits) {
                case 1: run_b.template operator()<1>(); break;
                case 2: run_b.template operator()<2>(); break;
                case 3: run_b.template operator()<3>(); break;
                case 4: run_b.template operator()<4>(); break;
                case 5: run_b.template operator()<5>(); break;
                case 6: run_b.template operator()<6>(); break;
                case 8: run_b.template operator()<8>(); break;
                case 15: run_b.template operator()<15>(); break;
                case 25: run_b.template operator()<25>(); break;
                case 35: run_b.template operator()<35>(); break;
                default: break;
            }
        }
    }
    for (int mb = 0; mb < n_m16; ++mb) {
        const int m = (mb << 4) + wcol;
        if (m < cnt) {
            const int pair_w = plan.uniq_pairs[u * TILE_M_PARAM + m];
            float* dst = partials + (static_cast<size_t>(kp) * static_cast<size_t>(total_pairs) + static_cast<size_t>(pair_w)) * static_cast<size_t>(L) + (nt << 4);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float val = bf_used
                    ? fmaf(xsum_acc[mb], NC_EXL3_CENTERED_BIAS_PRE_WHT, wacc[mb][j] * hf::EXL3_MUL1_KINV_F32)
                    : wacc[mb][j];
                dst[hf::wmma_acc_row(j, whi)] = val;
            }
        }
    }
#else
    constexpr int MAX_NM8 = MAX_NM * 2;
    const int n_m8 = min(MAX_NM8, (cnt + 7) >> 3);
    float d0[MAX_NM8] = {}, d1[MAX_NM8] = {}, d2[MAX_NM8] = {}, d3[MAX_NM8] = {};
    auto run_b_nm = [&]<int B, int NM8>() {
        float t0[NM8] = {}, t1[NM8] = {}, t2[NM8] = {}, t3[NM8] = {};
        nc_exl3_cuda_mma16_tile_loop_1n<B, NM8, NT, VARA2>(
            trellis_u32, tile_a1, cnt, n_tiles, nt, k_start, k_end, lane, t0, t1, t2, t3);
#pragma unroll
        for (int mb = 0; mb < NM8; ++mb) { d0[mb] = t0[mb]; d1[mb] = t1[mb]; d2[mb] = t2[mb]; d3[mb] = t3[mb]; }
    };
    auto run_b = [&]<int B>() {
        if constexpr (MAX_NM == 1) {
            if (n_m8 == 1) run_b_nm.template operator()<B, 1>();
            else           run_b_nm.template operator()<B, 2>();
        } else if constexpr (MAX_NM == 2) {
            switch (n_m8) {
                case 1: run_b_nm.template operator()<B, 1>(); break;
                case 2: run_b_nm.template operator()<B, 2>(); break;
                case 3: run_b_nm.template operator()<B, 3>(); break;
                default: run_b_nm.template operator()<B, 4>(); break;
            }
        } else {
            switch (n_m8) {
                case 1: run_b_nm.template operator()<B, 1>(); break;
                case 2: run_b_nm.template operator()<B, 2>(); break;
                case 3: run_b_nm.template operator()<B, 3>(); break;
                case 4: run_b_nm.template operator()<B, 4>(); break;
                case 5: run_b_nm.template operator()<B, 5>(); break;
                case 6: run_b_nm.template operator()<B, 6>(); break;
                case 7: run_b_nm.template operator()<B, 7>(); break;
                default: run_b_nm.template operator()<B, 8>(); break;
            }
        }
    };
    if (k_start < k_end) {
        if constexpr (BITS_MODE == 2)      run_b.template operator()<2>();
        else if constexpr (BITS_MODE == 3) run_b.template operator()<3>();
        else if constexpr (BITS_MODE == 15) run_b.template operator()<15>();
        else if constexpr (BITS_MODE == 23) {
            if (ex.w2_bits == 2)      run_b.template operator()<2>();
            else if (ex.w2_bits == 3) run_b.template operator()<3>();
        } else if constexpr (BITS_MODE == 215) {
            if (ex.w2_bits == 2)       run_b.template operator()<2>();
            else if (ex.w2_bits == 15) run_b.template operator()<15>();
        } else if constexpr (BITS_MODE == 253) {
            if (ex.w2_bits == 25)     run_b.template operator()<25>();
            else if (ex.w2_bits == 3) run_b.template operator()<3>();
        } else {
            switch (ex.w2_bits) {
                case 1: run_b.template operator()<1>(); break;
                case 2: run_b.template operator()<2>(); break;
                case 3: run_b.template operator()<3>(); break;
                case 4: run_b.template operator()<4>(); break;
                case 5: run_b.template operator()<5>(); break;
                case 6: run_b.template operator()<6>(); break;
                case 8: run_b.template operator()<8>(); break;
                case 15: run_b.template operator()<15>(); break;
                case 25: run_b.template operator()<25>(); break;
                case 35: run_b.template operator()<35>(); break;
                default: break;
            }
        }
    }
    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int m0 = tid_in_g * 2;
    const int m1 = m0 + 1;
    for (int mb = 0; mb < n_m8; ++mb) {
        const int r0 = mb * 8 + m0;
        const int r1 = mb * 8 + m1;
        if (r0 < cnt) {
            const int pm = plan.uniq_pairs[u * TILE_M_PARAM + r0];
            float* dst = partials + (static_cast<size_t>(kp) * static_cast<size_t>(total_pairs) + static_cast<size_t>(pm)) * static_cast<size_t>(L) + (nt << 4);
            dst[group_id] = d0[mb]; dst[group_id + 8] = d2[mb];
        }
        if (r1 < cnt) {
            const int pm = plan.uniq_pairs[u * TILE_M_PARAM + r1];
            float* dst = partials + (static_cast<size_t>(kp) * static_cast<size_t>(total_pairs) + static_cast<size_t>(pm)) * static_cast<size_t>(L) + (nt << 4);
            dst[group_id] = d1[mb]; dst[group_id + 8] = d3[mb];
        }
    }
#endif
    };

    // Grid-stride over plan entries (matches prerot_x and w1/w2_wmma_db_kernel).
    for (int u_raw = blockIdx.z; u_raw < n_uniq; u_raw += gridDim.z) {
        run_tile(u_raw);
    }
}

// ============================================================================
// W17-1: Double-Buffered XOR-Swizzled Shared-LDS MoE Prefill Kernels (gfx11/gfx12)
//   - Ported from 108.5-TF gemm_trellis_prefill.cu (exl3_prefill_gemm_hip_db_kernel)!
//   - BM in {64, 128}, BN = 128, BK = 32, STRIDE_K = 32 (XOR-swizzled 1-way bank-conflict-free!)
//   - LDS = 32,768 B exact (BM=128: A[2][128][32]+B[2][128][32] = 32 KiB; ep[64][128] = 32 KiB)
//   - Shared s_X eliminates 8x redundant global activation loads across the 8 warps!
//   - Each warp computes BM_TILES x 4 = 4 (BM=64) or 8 (BM=128) WMMAs per k16 step (2x-8x AI!)
//   - 2-DWORD global loads for BOTH K_BITS=25 (4->2) & K_BITS=3 (3->2) + zero-FP-FMA centered decode!
//   - Single local-scope nc_cta_lds_barrier() per BK=32 (0 buffer_gl0_inv, 0 lgkmcnt(0) drains!)
//   - W1: coalesced uint2 writes; W2: coalesced float4 writes to partials (eliminates scalar scatter!)
// ============================================================================
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
// Row geometry per CTA. A row block is what one accumulator column set covers.
//   BM=64 : 1 x 64 rows,  8 warps, 24 KiB LDS (5 CTAs/WGP = 10 waves/SIMD at <= 144 VGPRs)
//   BM=128: 2 x 64 rows,  8 warps, 32 KiB LDS (4 CTAs/WGP =  8 waves/SIMD at <= 192 VGPRs)
//   BM=256: 2 x 128 rows, 16 warps, 48 KiB LDS (2 CTAs/WGP = 8 waves/SIMD at <= 192 VGPRs);
//           the blocks are two adjacent TILE_M=128 plan tiles of the same expert.
template <int BM>
struct Exl3MoeDbGeom {
    static_assert(BM == 64 || BM == 128 || BM == 256, "BM must be 64, 128 or 256");
    static constexpr int WARPS      = (BM == 256) ? 16 : 8;
    static constexpr int BLOCK_ROWS = WARPS * 8;
    static constexpr int BLOCKS     = BM / BLOCK_ROWS;
    // Rows staged at once for the WHT epilogue (512 B per FP32 row); more phases keep it from
    // growing LDS beyond the GEMM buffers.
    static constexpr int EP_ROWS    = (BM == 64) ? 32 : 64;
    static constexpr int EP_WARPS   = EP_ROWS / 8;
    static constexpr int EP_PHASES  = WARPS / EP_WARPS;
};

template <int BM>
struct Exl3MoeDbRows {
    const half* src[Exl3MoeDbGeom<BM>::BLOCKS];     // row 0 of the block at the first K-block
    int         n[Exl3MoeDbGeom<BM>::BLOCKS];       // valid rows (may be <= 0 or > BLOCK_ROWS)
    ptrdiff_t   kb_stride[Exl3MoeDbGeom<BM>::BLOCKS]; // halves between K-blocks
};

// Blocks of one plan entry whose layout is [kb][cnt][128]; tile1/cnt1 only matter for BM=256.
template <int BM>
__device__ __forceinline__ Exl3MoeDbRows<BM> nc_exl3_db_rows(
    const half* tile0, int cnt0, const half* tile1, int cnt1)
{
    Exl3MoeDbRows<BM> r;
#pragma unroll
    for (int mi = 0; mi < Exl3MoeDbGeom<BM>::BLOCKS; ++mi) {
        if constexpr (BM == 256) {
            r.src[mi] = mi ? tile1 : tile0;
            r.n[mi]   = mi ? cnt1 : cnt0;
        } else {
            r.src[mi] = (mi * 64 < cnt0) ? (tile0 + static_cast<size_t>(mi) * 64ULL * 128ULL) : tile0;
            r.n[mi]   = cnt0 - mi * 64;
        }
        r.kb_stride[mi] = static_cast<ptrdiff_t>((BM == 256 && mi) ? cnt1 : cnt0) * 128;
    }
    return r;
}

__device__ __forceinline__ void nc_exl3_db_sched_fence() {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
    __builtin_amdgcn_sched_barrier(0);
#endif
}

// A register with unspecified contents (no instruction, no undefined behaviour).
template <typename T>
__device__ __forceinline__ T nc_exl3_undef_reg() {
#if defined(__HIP_DEVICE_COMPILE__)
    T v;
    __asm__("" : "=v"(v));
    return v;
#else
    return T{};
#endif
}

// atomicAdd for plain (coarse-grained) VRAM: global_atomic_add_f32 instead of the CAS loop that
// atomicAdd has to emit for memory of unknown kind.
__device__ __forceinline__ void nc_exl3_atomic_add_vram(float* p, float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    (void)unsafeAtomicAdd(p, v);
#else
    (void)atomicAdd(p, v);
#endif
}

// Value of lane src (wave-uniform) as a scalar.
template <typename T>
__device__ __forceinline__ T nc_exl3_readlane(T v, int src) {
    static_assert(sizeof(T) == 4, "32-bit values only");
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(T, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), src));
#else
    return __shfl_sync(0xFFFFFFFFu, v, src);
#endif
}

// Strip balancing (STRIP_BAL kernels). By default a warp owns one 16-row strip and all 4 of its
// N-tiles, so a partially filled tail block leaves warps idle:
//   - BM=64/128 (64-row block, 4 warp_m): swap axes for 1..3 strips (1..48 rows); each warp owns
//     ni = warp_m and all valid strips (wacc[LB][0..2]).
//   - BM=256 (128-row tail block, 8 warp_m): swap axes for 1..6 strips (1..96 rows); each warp owns
//     ni = warp_m & 3 and half of the strips s = (warp_m >> 2) + 2*k (wacc[LB][0..2]).
// Each accumulator still sees the same A row x B column products in the same K order, so results are
// bit-identical; weights are still read and decoded once. Returns the strip count of a block to swap,
// or 0 to keep the default mapping.
__host__ __device__ __forceinline__ int nc_exl3_db_swap_strips(int n_rows, int block_rows = 64) {
    const int max_swap = (block_rows == 128) ? 96 : 48;
    return (n_rows > 0 && n_rows <= max_swap) ? ((n_rows + 15) >> 4) : 0;
}

template <int K_BITS, int BM, bool NT, bool BIAS_FREE, bool STRIP_BAL = false>
__device__ __forceinline__ void nc_exl3_moe_db_gemm_core(
    const Exl3MoeDbRows<BM>& rows,        // per row block: source, valid rows, K-block stride
    const uint32_t* __restrict__ trellis_u32,
    int n_tiles_total,
    int nt_base,
    int kb_start,
    int kb_end,
    int tid, int warp_id, int lane_id,
    half (&s_A)[2][BM][32],
    half (&s_B)[2][128][32],
    hf::wmma_fv8_t wacc[Exl3MoeDbGeom<BM>::BLOCKS][4],
    float a_sum[Exl3MoeDbGeom<BM>::BLOCKS])
{
    using Geom = Exl3MoeDbGeom<BM>;
    const int n_kb = kb_end - kb_start;
    if (n_kb <= 0) return;

    constexpr int BK = 32;
    constexpr int BM_TILES = Geom::BLOCKS;
    constexpr int STRIP    = Geom::BLOCK_ROWS;
    // BM=256: 16 warps cover the 8 x 2 (128 N x 32 K) weight tiles, so each warp decodes one tile
    // per K-step instead of two.
    constexpr bool ONE_KT  = (Geom::WARPS == 16);
    constexpr int TILE_U32 = hf::exl3_tile_u32(K_BITS);
    constexpr bool USE_BF = BIAS_FREE && (K_BITS == 2 || K_BITS == 15 || K_BITS == 25 || K_BITS == 3 || K_BITS == 4);
    static_assert(!ONE_KT || USE_BF, "BM=256 supports the bias-free bit widths only");

    const int warp_m   = warp_id >> 1; // 0..3 (0..7 for BM=256)
    const int warp_n   = warp_id & 1;  // 0..1
    const int dq_n     = warp_id & 7;  // decoded N-tile
    const int dq_k     = ONE_KT ? (warp_id >> 3) : 0; // decoded K-tile (BM=256)
    const int l16      = lane_id & 15;
    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;

    const hf::Dq3LaneMeta m3(lane_id);
    const hf::Dq5LaneMeta m5(lane_id);
    const hf::Dq6LaneMeta m6(lane_id);
    constexpr int HALF_KA = (K_BITS == 15) ? 1 : ((K_BITS == 35) ? 3 : 2);
    const hf::DqHalfLaneMeta<HALF_KA> mh(lane_id);
    constexpr int BF_BITS = (K_BITS == 2 || K_BITS == 15 || K_BITS == 25 || K_BITS == 3 || K_BITS == 4) ? K_BITS : 2;
    const hf::BiasFreeLanePlan<BF_BITS> bf_pl = hf::make_biasfree_lane_plan<BF_BITS>(lane_id);
    (void)m3; (void)m5; (void)m6; (void)mh; (void)bf_pl;

    const int bn0    = dq_n * 16 + group_id;
    const int bn1    = bn0 + 8;
    const int k_in8  = tid_in_g * 2;
    const int b_col0 = nc_exl3_db_col_swz(bn0, dq_k * 2 + 0) + k_in8;
    const int b_col1 = nc_exl3_db_col_swz(bn0, dq_k * 2 + 1) + k_in8;
    const int b_col2 = nc_exl3_db_col_swz(bn0, 2) + k_in8;
    const int b_col3 = nc_exl3_db_col_swz(bn0, 3) + k_in8;

    const size_t kt_stride_u32 = static_cast<size_t>(n_tiles_total) * static_cast<size_t>(TILE_U32);
    const size_t kt_stride_2   = kt_stride_u32 << 1;
    const uint32_t* tp_col = trellis_u32
        + (static_cast<size_t>(kb_start) * 8ULL + static_cast<size_t>(dq_k)) * kt_stride_u32
        + static_cast<size_t>(nt_base + dq_n) * static_cast<size_t>(TILE_U32);
#if NC_EXL3_HAS_RAW_BUF_LOAD
    const nc_exl3_buf_rsrc_t tp_rsrc = nc_exl3_make_buf_rsrc(tp_col);
    const uint32_t kt_stride_b   = static_cast<uint32_t>(kt_stride_u32 << 2);
    const uint32_t kt_stride_2_b = static_cast<uint32_t>(kt_stride_2 << 2);
#endif

    const int r0_a  = tid >> 2;  // 0..63 (0..127 for BM=256)
    const int c_a8  = tid & 3;   // 0..3
    const int c_a   = c_a8 << 3; // 0, 8, 16, 24
    const int a_swz = nc_exl3_db_col_swz(r0_a, c_a8);

    bool v_a[BM_TILES];
    const half* a_ptr[BM_TILES];
#pragma unroll
    for (int mi = 0; mi < BM_TILES; ++mi) {
        v_a[mi] = (r0_a < rows.n[mi]);
        a_ptr[mi] = rows.src[mi] + (v_a[mi] ? (static_cast<size_t>(r0_a) * 128ULL + c_a) : 0ULL);
    }

    auto prefetch_2tile = [&](const uint32_t* tp, uint32_t soff,
                              uint32_t& bw0, uint32_t& bw1,
                              uint32_t& c00, uint32_t& c01, uint32_t& c02,
                              uint32_t& c10, uint32_t& c11, uint32_t& c12) {
#if NC_EXL3_HAS_RAW_BUF_LOAD
        (void)tp;
        if constexpr (ONE_KT) {
            uint32_t d2 = 0u, d3 = 0u;
            (void)c00; (void)c01; (void)c02; (void)c10; (void)c11; (void)c12;
            nc_exl3_bf_prefetch_1tile_rsrc<BF_BITS, NT>(tp_rsrc, soff, lane_id, bf_pl, bw0, bw1, d2, d3);
        } else if constexpr (USE_BF) {
            (void)c02; (void)c10; (void)c11; (void)c12;
            nc_exl3_bf_prefetch_2tile_rsrc<BF_BITS, NT>(tp_rsrc, soff, kt_stride_b, lane_id, bf_pl, bw0, bw1, c00, c01);
        } else if constexpr (K_BITS == 2) {
            const uint32_t soff1 = soff + kt_stride_b;
            bw0 = (lane_id < 16) ? nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, static_cast<uint32_t>(lane_id), soff)  : 0u;
            bw1 = (lane_id < 16) ? nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, static_cast<uint32_t>(lane_id), soff1) : 0u;
        } else if constexpr (K_BITS == 3) {
            const uint32_t soff1 = soff + kt_stride_b;
            c00 = nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, m3.idx0, soff);  c01 = nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, m3.idx1, soff);  c02 = nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, m3.idx2, soff);
            c10 = nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, m3.idx0, soff1); c11 = nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, m3.idx1, soff1); c12 = nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, m3.idx2, soff1);
        } else if constexpr (K_BITS == 4) {
            const uint32_t soff1 = soff + kt_stride_b;
            bw0 = nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, static_cast<uint32_t>(lane_id), soff);
            bw1 = nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, static_cast<uint32_t>(lane_id), soff1);
        } else if constexpr (K_BITS == 25 || K_BITS == 15 || K_BITS == 35) {
            const uint32_t soff1 = soff + kt_stride_b;
            const uint32_t lo7 = mh.p0 & 31u;
            const uint32_t hi7 = (mh.p0 >> 5) & 31u;
            const uint32_t lo3 = (mh.p0 >> 15) & 31u;
            const uint32_t hi3 = (mh.p0 >> 20) & 31u;
            bw0 = nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, lo7, soff);  bw1 = nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, hi7, soff);
            c00 = nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, lo3, soff);  c01 = nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, hi3, soff);
            c02 = nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, lo7, soff1); c10 = nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, hi7, soff1);
            c11 = nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, lo3, soff1); c12 = nc_exl3_buf_load_u32_rsrc<NT>(tp_rsrc, hi3, soff1);
        } else {
            (void)soff; (void)bw0; (void)bw1; (void)c00; (void)c01; (void)c02; (void)c10; (void)c11; (void)c12;
        }
#else
        (void)soff;
        if constexpr (ONE_KT) {
            uint32_t d2 = 0u, d3 = 0u;
            (void)c00; (void)c01; (void)c02; (void)c10; (void)c11; (void)c12;
            nc_exl3_bf_prefetch_1tile<BF_BITS, NT>(tp, lane_id, bf_pl, bw0, bw1, d2, d3);
        } else if constexpr (USE_BF) {
            (void)c02; (void)c10; (void)c11; (void)c12;
            nc_exl3_bf_prefetch_2tile<BF_BITS, NT>(tp, kt_stride_u32, lane_id, bf_pl, bw0, bw1, c00, c01);
        } else if constexpr (K_BITS == 2) {
            bw0 = (lane_id < 16) ? nc_exl3_ld_weight_global<NT>(tp + 0 * kt_stride_u32 + lane_id) : 0u;
            bw1 = (lane_id < 16) ? nc_exl3_ld_weight_global<NT>(tp + 1 * kt_stride_u32 + lane_id) : 0u;
        } else if constexpr (K_BITS == 3) {
            const uint32_t* tp1 = tp + kt_stride_u32;
            c00 = nc_exl3_ld_weight_global<NT>(tp  + m3.idx0); c01 = nc_exl3_ld_weight_global<NT>(tp  + m3.idx1); c02 = nc_exl3_ld_weight_global<NT>(tp  + m3.idx2);
            c10 = nc_exl3_ld_weight_global<NT>(tp1 + m3.idx0); c11 = nc_exl3_ld_weight_global<NT>(tp1 + m3.idx1); c12 = nc_exl3_ld_weight_global<NT>(tp1 + m3.idx2);
        } else if constexpr (K_BITS == 4) {
            bw0 = nc_exl3_ld_weight_global<NT>(tp + 0 * kt_stride_u32 + lane_id);
            bw1 = nc_exl3_ld_weight_global<NT>(tp + 1 * kt_stride_u32 + lane_id);
        } else if constexpr (K_BITS == 25 || K_BITS == 15 || K_BITS == 35) {
            const uint32_t* tp1 = tp + kt_stride_u32;
            const uint32_t lo7 = mh.p0 & 31u;
            const uint32_t hi7 = (mh.p0 >> 5) & 31u;
            const uint32_t lo3 = (mh.p0 >> 15) & 31u;
            const uint32_t hi3 = (mh.p0 >> 20) & 31u;
            bw0 = nc_exl3_ld_weight_global<NT>(tp  + lo7); bw1 = nc_exl3_ld_weight_global<NT>(tp  + hi7);
            c00 = nc_exl3_ld_weight_global<NT>(tp  + lo3); c01 = nc_exl3_ld_weight_global<NT>(tp  + hi3);
            c02 = nc_exl3_ld_weight_global<NT>(tp1 + lo7); c10 = nc_exl3_ld_weight_global<NT>(tp1 + hi7);
            c11 = nc_exl3_ld_weight_global<NT>(tp1 + lo3); c12 = nc_exl3_ld_weight_global<NT>(tp1 + hi3);
        } else {
            (void)tp; (void)bw0; (void)bw1; (void)c00; (void)c01; (void)c02; (void)c10; (void)c11; (void)c12;
        }
#endif
    };

    auto dequant_store_b = [&](int buf, const uint32_t* tp_base,
                               uint32_t bw0, uint32_t bw1,
                               uint32_t c00, uint32_t c01, uint32_t c02,
                               uint32_t c10, uint32_t c11, uint32_t c12) {
        uint32_t a0, a1, a2, a3;
        if constexpr (USE_BF) {
            (void)tp_base; (void)c02; (void)c10; (void)c11; (void)c12;
            if constexpr (K_BITS == 15 || K_BITS == 25 || K_BITS == 3) {
                nc_exl3_bf_decode_1tile<BF_BITS>(bw0, bw1, lane_id, bf_pl, a0, a1, a2, a3);
            } else {
                nc_exl3_bf_decode_1tile<BF_BITS>(bw0, 0u, lane_id, bf_pl, a0, a1, a2, a3);
            }
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col1]) = a3;
            if constexpr (ONE_KT) { (void)c00; (void)c01; return; }
            if constexpr (K_BITS == 15 || K_BITS == 25 || K_BITS == 3) {
                nc_exl3_bf_decode_1tile<BF_BITS>(c00, c01, lane_id, bf_pl, a0, a1, a2, a3);
            } else {
                nc_exl3_bf_decode_1tile<BF_BITS>(bw1, 0u, lane_id, bf_pl, a0, a1, a2, a3);
            }
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col3]) = a3;
        } else if constexpr (K_BITS == 2) {
            (void)tp_base; (void)c00; (void)c01; (void)c02; (void)c10; (void)c11; (void)c12;
            hf::dq8_mul1_2bit_reg_mma_a(bw0, lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col1]) = a3;
            hf::dq8_mul1_2bit_reg_mma_a(bw1, lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col3]) = a3;
        } else if constexpr (K_BITS == 3) {
            (void)tp_base; (void)bw0; (void)bw1;
            nc_dq8_3bit_from_regs(c00, c01, c02, m3.sh, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col1]) = a3;
            nc_dq8_3bit_from_regs(c10, c11, c12, m3.sh, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col3]) = a3;
        } else if constexpr (K_BITS == 4) {
            (void)tp_base; (void)c00; (void)c01; (void)c02; (void)c10; (void)c11; (void)c12;
            hf::dq8_mul1_4bit_reg_mma_a(bw0, lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col1]) = a3;
            hf::dq8_mul1_4bit_reg_mma_a(bw1, lane_id, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col3]) = a3;
        } else if constexpr (K_BITS == 25 || K_BITS == 15 || K_BITS == 35) {
            (void)tp_base;
            const uint32_t s7 = (mh.p0 >> 10) & 31u;
            const uint32_t s3 = (mh.p0 >> 25) & 31u;
            nc_dq8_half_from_regs<HALF_KA>(bw0, bw1, c00, c01, s7, s3, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col1]) = a3;
            nc_dq8_half_from_regs<HALF_KA>(c02, c10, c11, c12, s7, s3, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col3]) = a3;
        } else {
            (void)bw0; (void)bw1; (void)c00; (void)c01; (void)c02; (void)c10; (void)c11; (void)c12;
            hf::dq8_mul1_bits_mma_a<K_BITS, NT>(tp_base, lane_id, m5, m6, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col0]) = a0;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col0]) = a1;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col1]) = a2;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col1]) = a3;
            hf::dq8_mul1_bits_mma_a<K_BITS, NT>(tp_base + kt_stride_u32, lane_id, m5, m6, a0, a1, a2, a3);
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col2]) = a0;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col2]) = a1;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn0][b_col3]) = a2;
            *reinterpret_cast<uint32_t*>(&s_B[buf][bn1][b_col3]) = a3;
        }
    };

    // W40-C4: Double-buffer a_reg + b_reg with compile-time ping-pong (step += 2) so Stage D
    // (global loads for step+2) has ZERO WAR hazard with Stage C (LDS stores of step+1) and
    // hoists cleanly ABOVE Stage B (ks=0 WMMA), eliminating the mid-step wwSSSSGGGG stall
    // without dynamic array indexing or back-edge register-copy waits.
    using ARow = uint32_t __attribute__((ext_vector_type(4)));
    struct NcDbBRegs {
        uint32_t bw0 = 0u, bw1 = 0u, c00 = 0u, c01 = 0u, c02 = 0u, c10 = 0u, c11 = 0u, c12 = 0u;
    };
    ARow a_reg0[BM_TILES], a_reg1[BM_TILES];
    NcDbBRegs b_reg0, b_reg1;
    const int n_steps = n_kb * 4;

    // Prologue: load & dequant (kb_rel = 0, step = 0) into buf = 0
    {
#pragma unroll
        for (int mi = 0; mi < BM_TILES; ++mi) {
            uint4 av = make_uint4(0u, 0u, 0u, 0u);
            if (v_a[mi]) av = *reinterpret_cast<const uint4*>(a_ptr[mi]);
            *reinterpret_cast<uint4*>(&s_A[0][mi * STRIP + r0_a][a_swz]) = av;
            if constexpr (USE_BF) a_sum[mi] = nc_exl3_sum_u4_f16(av, a_sum[mi]);
        }
        prefetch_2tile(tp_col, 0u,
                       b_reg0.bw0, b_reg0.bw1, b_reg0.c00, b_reg0.c01,
                       b_reg0.c02, b_reg0.c10, b_reg0.c11, b_reg0.c12);
        dequant_store_b(0, tp_col,
                        b_reg0.bw0, b_reg0.bw1, b_reg0.c00, b_reg0.c01,
                        b_reg0.c02, b_reg0.c10, b_reg0.c11, b_reg0.c12);
    }
    nc_cta_lds_barrier();

    const int ar0 = warp_m * 16 + l16;
    const int br0 = warp_n * 64 + l16;

    // W17-1/W17-2: Single-step runtime buf^=1 loop + FULL_M fast-path + sched_barrier(0)
    // (eliminates LLVM 4x-unroll live-range blowup, cuts code size 4x, keeps BM=128 at 0/0 spills
    // and <= 192 VGPRs for max WGP occupancy on gfx1100!).
    //
    // W18-2: NACT = number of 64-row tiles whose 16-row strip for THIS warp holds real tokens.
    // Partial tiles used to run WMMA on all BM rows; now padding strips only stage A/B, so WMMA
    // work follows ceil(cnt / 16) instead of ceil(cnt / 64). Padding rows are never read back.
    auto wmma_ks = [&]<int NACT>(int cur, int ks) {
        if constexpr (NACT > 0) {
            hf::wmma_hv_t fa[NACT];
#pragma unroll
            for (int mi = 0; mi < NACT; ++mi) {
                fa[mi] = nc_ld_wmma_hv_swz(&s_A[cur][mi * STRIP + ar0][0], l16, ks);
            }
            hf::wmma_hv_t fb[4];
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                fb[ni] = nc_ld_wmma_hv_swz(&s_B[cur][br0 + ni * 16][0], l16, ks);
            }
            wacc[0][0] = nc_wmma_f16_f32_db_bank_free<0, 0>(fa[0], fb[0], wacc[0][0]);
            if constexpr (NACT > 1) wacc[1][0] = nc_wmma_f16_f32_db_bank_free<1, 0>(fa[1], fb[0], wacc[1][0]);
            wacc[0][1] = nc_wmma_f16_f32_db_bank_free<0, 1>(fa[0], fb[1], wacc[0][1]);
            if constexpr (NACT > 1) wacc[1][1] = nc_wmma_f16_f32_db_bank_free<1, 1>(fa[1], fb[1], wacc[1][1]);
            wacc[0][2] = nc_wmma_f16_f32_db_bank_free<0, 2>(fa[0], fb[2], wacc[0][2]);
            if constexpr (NACT > 1) wacc[1][2] = nc_wmma_f16_f32_db_bank_free<1, 2>(fa[1], fb[2], wacc[1][2]);
            wacc[0][3] = nc_wmma_f16_f32_db_bank_free<0, 3>(fa[0], fb[3], wacc[0][3]);
            if constexpr (NACT > 1) wacc[1][3] = nc_wmma_f16_f32_db_bank_free<1, 3>(fa[1], fb[3], wacc[1][3]);
        }
    };
    int n_act = 0;
#pragma unroll
    for (int mi = 0; mi < BM_TILES; ++mi) {
        if (warp_m * 16 < rows.n[mi]) n_act = mi + 1;
    }
#if defined(__HIP_DEVICE_COMPILE__)
    n_act = __builtin_amdgcn_readfirstlane(n_act); // warp-uniform: keeps this a scalar branch
#endif
    auto wmma_dyn = [&](int cur, int ks) {
        if (n_act == BM_TILES) wmma_ks.template operator()<BM_TILES>(cur, ks);
        else                   wmma_ks.template operator()<BM_TILES - 1>(cur, ks);
    };
    // Strip-balanced K-step: full blocks as usual, then the xs_n (1..3) strips of the last block
    // against this warp's own N-tile. A single runtime-scalar loop (readfirstlane xs_n) avoids 3x
    // loop-copy I-cache bloat, and sched fences keep fa/fb, fbx/fx, and peeled ks=0/ks=1 operand
    // live ranges disjoint so VGPRs stay near the default <= 160 level (4 CTAs/WGP on gfx1100).
    auto wmma_ks_bal = [&](int xs_n, int cur, int ks) {
        constexpr int LB = BM_TILES - 1;
        if constexpr (LB > 0) {
            const hf::wmma_hv_t fa = nc_ld_wmma_hv_swz(&s_A[cur][ar0][0], l16, ks);
            hf::wmma_hv_t fb[4];
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                fb[ni] = nc_ld_wmma_hv_swz(&s_B[cur][br0 + ni * 16][0], l16, ks);
            }
            wacc[0][0] = nc_wmma_f16_f32_db_bank_free<0, 0>(fa, fb[0], wacc[0][0]);
            wacc[0][1] = nc_wmma_f16_f32_db_bank_free<0, 1>(fa, fb[1], wacc[0][1]);
            wacc[0][2] = nc_wmma_f16_f32_db_bank_free<0, 2>(fa, fb[2], wacc[0][2]);
            wacc[0][3] = nc_wmma_f16_f32_db_bank_free<0, 3>(fa, fb[3], wacc[0][3]);
            nc_exl3_db_sched_fence();
        }
        if constexpr (BM == 256) {
            // 16 warps have warp_m in 0..7: (warp_m & 3) selects the N-tile, (warp_m >> 2) splits
            // xs_n (1..6) extra 16-row strips across the two 4-warp halves (s = s0, s0+2, s0+4).
            int s0 = warp_m >> 2;
#if defined(__HIP_DEVICE_COMPILE__)
            s0 = __builtin_amdgcn_readfirstlane(s0);
#endif
            if (s0 < xs_n) {
                const hf::wmma_hv_t fbx = nc_ld_wmma_hv_swz(&s_B[cur][br0 + (warp_m & 3) * 16][0], l16, ks);
                hf::wmma_hv_t fx[2];
                fx[0] = nc_ld_wmma_hv_swz(&s_A[cur][LB * STRIP + s0 * 16 + l16][0], l16, ks);
                if (s0 + 2 < xs_n) fx[1] = nc_ld_wmma_hv_swz(&s_A[cur][LB * STRIP + (s0 + 2) * 16 + l16][0], l16, ks);
                wacc[LB][0] = nc_wmma_f16_f32_db_bank_free<LB, 0, 0, 0>(fx[0], fbx, wacc[LB][0]);
                if (s0 + 2 < xs_n) {
                    if (s0 + 4 < xs_n) fx[0] = nc_ld_wmma_hv_swz(&s_A[cur][LB * STRIP + (s0 + 4) * 16 + l16][0], l16, ks);
                    wacc[LB][1] = nc_wmma_f16_f32_db_bank_free<LB, 1, 1, 0>(fx[1], fbx, wacc[LB][1]);
                    if (s0 + 4 < xs_n) wacc[LB][2] = nc_wmma_f16_f32_db_bank_free<LB, 2, 0, 0>(fx[0], fbx, wacc[LB][2]);
                }
            }
        } else {
            const hf::wmma_hv_t fbx = nc_ld_wmma_hv_swz(&s_B[cur][br0 + warp_m * 16][0], l16, ks);
            hf::wmma_hv_t fx[2];
            fx[0] = nc_ld_wmma_hv_swz(&s_A[cur][LB * STRIP + l16][0], l16, ks);
            if (xs_n > 1) fx[1] = nc_ld_wmma_hv_swz(&s_A[cur][LB * STRIP + 16 + l16][0], l16, ks);
            wacc[LB][0] = nc_wmma_f16_f32_db_bank_free<LB, 0, 0, 0>(fx[0], fbx, wacc[LB][0]);
            if (xs_n > 1) {
                if (xs_n > 2) fx[0] = nc_ld_wmma_hv_swz(&s_A[cur][LB * STRIP + 32 + l16][0], l16, ks);
                wacc[LB][1] = nc_wmma_f16_f32_db_bank_free<LB, 1, 1, 0>(fx[1], fbx, wacc[LB][1]);
                if (xs_n > 2) wacc[LB][2] = nc_wmma_f16_f32_db_bank_free<LB, 2, 0, 0>(fx[0], fbx, wacc[LB][2]);
            }
        }
    };
    auto run_loop = [&]<bool FULL_M, int NACT, bool BAL = false>(int xs_n = 0) {
        auto wmma_step = [&](int cur, int ks) {
            if constexpr (BAL) wmma_ks_bal(xs_n, cur, ks);
            else               wmma_ks.template operator()<NACT>(cur, ks);
        };
        const half* ap[BM_TILES];
        const uint32_t* tp_n = tp_col + kt_stride_2;
#if NC_EXL3_HAS_RAW_BUF_LOAD
        uint32_t tp_soff = kt_stride_2_b;
#else
        uint32_t tp_soff = 0u;
#endif
        auto issue_loads = [&](ARow (&a_dst)[BM_TILES], NcDbBRegs& b_dst) {
#pragma unroll
            for (int mi = 0; mi < BM_TILES; ++mi) {
                if (FULL_M || v_a[mi]) a_dst[mi] = *reinterpret_cast<const ARow*>(ap[mi]);
                else a_dst[mi] = nc_exl3_undef_reg<ARow>();
            }
            prefetch_2tile(tp_n, tp_soff,
                           b_dst.bw0, b_dst.bw1, b_dst.c00, b_dst.c01,
                           b_dst.c02, b_dst.c10, b_dst.c11, b_dst.c12);
        };
        auto run_step = [&](int cur, int nxt,
                            const ARow (&a_use)[BM_TILES], const NcDbBRegs& b_use,
                            ARow (&a_ld)[BM_TILES], NcDbBRegs& b_ld,
                            bool do_ld, int s) {
            const uint32_t* tp_store = tp_n;
            if (do_ld) {
                // Stage D (hoisted above Stage B): load step + 2 into disjoint (a_ld, b_ld)
                // while (a_use, b_use) stays intact for Stage C below.
                const bool next_kb = (((s + 2) & 3) == 0);
#pragma unroll
                for (int mi = 0; mi < BM_TILES; ++mi) {
                    const ptrdiff_t adv = next_kb ? (rows.kb_stride[mi] - static_cast<ptrdiff_t>(3 * BK)) : static_cast<ptrdiff_t>(BK);
                    ap[mi] += adv;
                }
                tp_n += kt_stride_2;
#if NC_EXL3_HAS_RAW_BUF_LOAD
                tp_soff += kt_stride_2_b;
#endif
                issue_loads(a_ld, b_ld);
                nc_exl3_db_sched_fence();
            }

            // Stage B: ks = 0 WMMA on cur buffer (step + 2 loads already in flight!)
            wmma_step(cur, 0);
            nc_exl3_db_sched_fence();

            // Stage C: Store A[nxt] (+ row sum) + dequant B[nxt] from (a_use, b_use) (step + 1)
#pragma unroll
            for (int mi = 0; mi < BM_TILES; ++mi) {
                *reinterpret_cast<ARow*>(&s_A[nxt][mi * STRIP + r0_a][a_swz]) = a_use[mi];
                if constexpr (USE_BF) {
                    a_sum[mi] = nc_exl3_sum_u4_f16(__builtin_bit_cast(uint4, a_use[mi]), a_sum[mi]);
#if defined(__HIP_DEVICE_COMPILE__)
                    __asm__ volatile("" : "+v"(a_sum[mi])); // keep the sum ahead of the a_reg reload
#endif
                }
            }
            dequant_store_b(nxt, tp_store,
                            b_use.bw0, b_use.bw1, b_use.c00, b_use.c01,
                            b_use.c02, b_use.c10, b_use.c11, b_use.c12);
            nc_exl3_db_sched_fence();

            // Stage E: ks = 1 WMMA on cur buffer
            wmma_step(cur, 1);
            nc_cta_lds_barrier();
        };

#pragma unroll
        for (int mi = 0; mi < BM_TILES; ++mi) ap[mi] = a_ptr[mi] + BK;
        issue_loads(a_reg0, b_reg0); // step 1 (n_steps >= 4)

        // n_steps = n_kb * 4 is always even and >= 4: ping-pong compile-time (0,1)/(1,0).
        int step = 0;
        for (; step + 2 < n_steps; step += 2) {
            run_step(0, 1, a_reg0, b_reg0, a_reg1, b_reg1, true, step);
            run_step(1, 0, a_reg1, b_reg1, a_reg0, b_reg0, true, step + 1);
        }
        // Final even step (step == n_steps - 2): stores step n_steps - 1 into buf = 1, no further loads.
        run_step(0, 1, a_reg0, b_reg0, a_reg1, b_reg1, false, step);
        if constexpr (BAL) { // peeled final step, see below
            wmma_step(1, 0);
            nc_exl3_db_sched_fence();
            wmma_step(1, 1);
        }
    };
    if constexpr (STRIP_BAL) {
        static_assert(BM == 64 || BM == 128 || BM == 256, "strip balancing covers BM=64, BM=128 and BM=256");
        int xs = nc_exl3_db_swap_strips(rows.n[BM_TILES - 1], STRIP);
        if constexpr (BM == 256) {
            if (rows.n[0] < STRIP) xs = 0;
        }
#if defined(__HIP_DEVICE_COMPILE__)
        xs = __builtin_amdgcn_readfirstlane(xs);
#endif
        if (xs > 0) {
            run_loop.template operator()<false, BM_TILES, true>(xs);
            nc_cta_lds_barrier();
            return;
        }
    }
    // BM=64 tiles are rarely full, so they skip the FULL_M copy of the loop (code size).
    if (BM_TILES > 1 && rows.n[BM_TILES - 1] >= STRIP) {
        if constexpr (BM_TILES > 1) run_loop.template operator()<true, BM_TILES>();
    } else if (n_act == BM_TILES) run_loop.template operator()<false, BM_TILES>();
    else                          run_loop.template operator()<false, BM_TILES - 1>();
    // Peeled final step (n_steps - 1, odd => always lives in buf = 1)
    wmma_dyn(1, 0);
    wmma_dyn(1, 1);
    nc_cta_lds_barrier();
}

template <int BMX>
union alignas(16) Exl3MoeDbSmem {
    struct {
        half A[2][BMX][32];
        half B[2][128][32];
    } gemm;                 // 24 KiB (BMX=64) or 32 KiB (BMX=128)
    struct {
        half A[2][64][32];
        half B[2][128][32];
    } gemm64;               // 24 KiB: BM=0 kernels on tiles with cnt <= 64
    float ep[Exl3MoeDbGeom<BMX>::EP_ROWS][128]; // 16 KiB (BMX=64) or 32 KiB
};
static_assert(sizeof(Exl3MoeDbSmem<64>)  == 24576, "BM=64 must stay at 5 CTAs/WGP");
static_assert(sizeof(Exl3MoeDbSmem<128>) == 32768, "BM=128 must stay at 4 CTAs/WGP");
static_assert(sizeof(Exl3MoeDbSmem<256>) == 49152, "BM=256 must stay at 2 CTAs/WGP");

// Transposes the accumulators of each row block through LDS and calls fn(mi, row, rr, f) for every
// valid row owned by this warp, where f holds this lane's 4 of the 128 columns and rr = row & 7.
// The row loop is not unrolled: 8-16 inlined WHT-128 bodies per kernel overflowed the I-cache.
// STRIP_BAL must match the core that filled wacc (see nc_exl3_db_swap_strips).
template <int BM, bool STRIP_BAL = false, typename Fn>
__device__ __forceinline__ void nc_exl3_db_epilogue(
    float (&ep)[Exl3MoeDbGeom<BM>::EP_ROWS][128],
    const hf::wmma_fv8_t (&wacc)[Exl3MoeDbGeom<BM>::BLOCKS][4],
    const Exl3MoeDbRows<BM>& rows, int warp_id, int lane_id, Fn&& fn)
{
    using Geom = Exl3MoeDbGeom<BM>;
    const int warp_m   = warp_id >> 1;
    const int warp_n   = warp_id & 1;
    const int l16      = lane_id & 15;
    const int hi       = lane_id >> 4;
    const int my_phase = warp_id / Geom::EP_WARPS;
    const int ep_warp  = warp_id % Geom::EP_WARPS;
    bool first = true;
#pragma unroll
    for (int mi = 0; mi < Geom::BLOCKS; ++mi) {
#pragma unroll
        for (int ph = 0; ph < Geom::EP_PHASES; ++ph) {
            if (ph * Geom::EP_ROWS >= rows.n[mi]) break; // CTA-uniform
            if (!first) nc_cta_lds_barrier();            // previous phase was still reading ep
            first = false;
            bool swapped = false;
            if constexpr (STRIP_BAL) {
                int xs = 0;
                if constexpr (BM == 256) {
                    if (mi == 1 && rows.n[0] >= Geom::BLOCK_ROWS) {
                        xs = nc_exl3_db_swap_strips(rows.n[mi], Geom::BLOCK_ROWS);
                    }
                } else {
                    xs = nc_exl3_db_swap_strips(rows.n[mi], Geom::BLOCK_ROWS);
                }
#if defined(__HIP_DEVICE_COMPILE__)
                xs = __builtin_amdgcn_readfirstlane(xs);
#endif
                swapped = (xs > 0);
                if (swapped) {
                    if constexpr (BM == 256) {
                        const int s0 = warp_m >> 2;
                        const int c  = warp_n * 64 + (warp_m & 3) * 16 + l16;
#pragma unroll
                        for (int k = 0; k < 3; ++k) {
                            const int s = s0 + k * 2;
                            if (s * 16 / Geom::EP_ROWS != ph || s >= xs) continue;
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                ep[s * 16 + hf::wmma_acc_row(i, hi) - ph * Geom::EP_ROWS][c] = wacc[mi][k][i];
                            }
                        }
                    } else {
                        const int c = warp_n * 64 + warp_m * 16 + l16;
#pragma unroll
                        for (int s = 0; s < 3; ++s) {
                            if (s * 16 / Geom::EP_ROWS != ph || s >= xs) continue;
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                ep[s * 16 + hf::wmma_acc_row(i, hi) - ph * Geom::EP_ROWS][c] = wacc[mi][s][i];
                            }
                        }
                    }
                }
            }
            if (!swapped && my_phase == ph) {
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int c = warp_n * 64 + ni * 16 + l16;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int r = warp_m * 16 + hf::wmma_acc_row(i, hi) - ph * Geom::EP_ROWS;
                        ep[r][c] = wacc[mi][ni][i];
                    }
                }
            }
            nc_cta_lds_barrier();
            if (my_phase == ph) {
                int n_mine = min(8, rows.n[mi] - warp_id * 8);
#if defined(__HIP_DEVICE_COMPILE__)
                n_mine = __builtin_amdgcn_readfirstlane(n_mine);
#endif
#pragma unroll 1
                for (int rr = 0; rr < n_mine; ++rr) {
                    fn(mi, warp_id * 8 + rr, rr,
                       *reinterpret_cast<const float4*>(&ep[ep_warp * 8 + rr][lane_id << 2]));
                }
            }
        }
    }
}

// W17-1 Shared-LDS DB W1 Prefill Kernel (BM in {64, 128}, BN = 128, BK = 32, 32 KiB LDS exact!)
// BM = 0 picks BM=64 or BM=128 per tile from its token count, so one launch covers every tile size.
// Processes one plan entry; the kernel below grid-strides over all entries.
template <int BITS_MODE, int BM, bool NT, bool BIAS_FREE, int TILE_M_PARAM, int BMX, bool STRIP_BAL>
__device__ __forceinline__ void nc_exl3_moe_w1_wmma_db_tile(
    Exl3MoeDbSmem<BMX>& smem,
    int u_raw,
    const half* __restrict__ x_rot_blk,
    Exl3GroupPlanView plan,
    const Exl3MoeExpertDev* __restrict__ experts,
    half* __restrict__ a1_rot_blk,
    int L, int FF, int E,
    float clamp_scale)
{
    constexpr int BM_TILES = Exl3MoeDbGeom<BMX>::BLOCKS;
    const int u = plan.uniq_idx ? plan.uniq_idx[u_raw] : (plan.uniq_start ? (*plan.uniq_start + u_raw) : u_raw);

    const int e    = plan.uniq_e[u];
    const int cnt  = plan.uniq_cnt[u];
    const int base = plan.uniq_base[u];
    if (e < 0 || e >= E || cnt <= 0) return;
    // BM=256 entries are the first of two adjacent plan tiles of one expert.
    const int cnt1  = (BMX == 256) ? plan.uniq_cnt[u + 1] : 0;
    const int base1 = (BMX == 256) ? plan.uniq_base[u + 1] : base;
    const Exl3MoeExpertDev& ex = experts[e];
    if (!ex.w1_trellis || !ex.w1_svh || !ex.w2_suh) return;

    // Opaque per entry: otherwise LICM hoists the lane decode tables of every bit width out of the
    // caller's grid-stride loop and keeps them all live across the K-loops (+30..60 VGPRs).
    int tid_opaque = threadIdx.x;
#if defined(__HIP_DEVICE_COMPILE__)
    __asm__ volatile("" : "+v"(tid_opaque));
#endif
    const int tid     = tid_opaque & (Exl3MoeDbGeom<BMX>::WARPS * 32 - 1);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    int nb      = blockIdx.x;
    int n_tiles = FF >> 4;
#if defined(__HIP_DEVICE_COMPILE__)
    __asm__ volatile("" : "+s"(nb), "+s"(n_tiles)); // same reason as tid_opaque: per-width strides
#endif
    const int bn = nb << 7;
    const int total_kb = L >> 7;
    const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w1_trellis));
    const Exl3MoeDbRows<BMX> rows = nc_exl3_db_rows<BMX>(
        x_rot_blk + static_cast<size_t>(base) * static_cast<size_t>(L), cnt,
        x_rot_blk + static_cast<size_t>(base1) * static_cast<size_t>(L), cnt1);

    hf::wmma_fv8_t wacc[BM_TILES][4];
    float a_sum[BM_TILES];
#pragma unroll
    for (int mi = 0; mi < BM_TILES; ++mi) {
        a_sum[mi] = 0.0f;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            wacc[mi][ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }
    bool bf_used = false;
    auto run_b = [&]<int B>() {
        constexpr bool USE_BF = BIAS_FREE && (B == 2 || B == 15 || B == 25 || B == 3 || B == 4);
        if constexpr (BM == 0) {
            if (cnt <= 64) {
                const Exl3MoeDbRows<64> rows64{{rows.src[0]}, {rows.n[0]}, {rows.kb_stride[0]}};
                nc_exl3_moe_db_gemm_core<B, 64, NT, USE_BF, STRIP_BAL>(
                    rows64, trellis_u32, n_tiles, nb << 3, 0, total_kb,
                    tid, warp_id, lane_id, smem.gemm64.A, smem.gemm64.B, wacc, a_sum);
                if constexpr (USE_BF) bf_used = true;
                return;
            }
        }
        nc_exl3_moe_db_gemm_core<B, BMX, NT, USE_BF, STRIP_BAL>(
            rows, trellis_u32, n_tiles, nb << 3, 0, total_kb,
            tid, warp_id, lane_id, smem.gemm.A, smem.gemm.B, wacc, a_sum);
        if constexpr (USE_BF) bf_used = true;
    };

    if constexpr (BITS_MODE == 2)      run_b.template operator()<2>();
    else if constexpr (BITS_MODE == 3) run_b.template operator()<3>();
    else if constexpr (BITS_MODE == 15) run_b.template operator()<15>();
    else if constexpr (BITS_MODE == 23) {
        if (ex.w1_bits == 2)      run_b.template operator()<2>();
        else if (ex.w1_bits == 3) run_b.template operator()<3>();
    } else if constexpr (BITS_MODE == 215) {
        if (ex.w1_bits == 2)       run_b.template operator()<2>();
        else if (ex.w1_bits == 15) run_b.template operator()<15>();
    } else if constexpr (BITS_MODE == 253) {
        if (ex.w1_bits == 25)     run_b.template operator()<25>();
        else if (ex.w1_bits == 3) run_b.template operator()<3>();
    } else {
        switch (ex.w1_bits) {
            case 1: run_b.template operator()<1>(); break;
            case 2: run_b.template operator()<2>(); break;
            case 3: run_b.template operator()<3>(); break;
            case 4: run_b.template operator()<4>(); break;
            case 5: run_b.template operator()<5>(); break;
            case 6: run_b.template operator()<6>(); break;
            case 8: run_b.template operator()<8>(); break;
            case 15: run_b.template operator()<15>(); break;
            case 25: run_b.template operator()<25>(); break;
            case 35: run_b.template operator()<35>(); break;
            default: break;
        }
    }

    if (bf_used) {
#pragma unroll
        for (int mi = 0; mi < BM_TILES; ++mi) {
            a_sum[mi] += __shfl_xor_sync(0xFFFFFFFFu, a_sum[mi], 1);
            a_sum[mi] += __shfl_xor_sync(0xFFFFFFFFu, a_sum[mi], 2);
        }
    }

    const int col4 = lane_id << 2;
    const int col  = bn + col4;
    const uint2 sv = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w1_svh + col));
    const uint2 du = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w2_suh + col));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
    const half2 u0 = *reinterpret_cast<const half2*>(&du.x), u1 = *reinterpret_cast<const half2*>(&du.y);
    const float sf0_raw = __low2float(s0);
    const float sf0 = bf_used ? (sf0_raw * hf::EXL3_MUL1_KINV_F32) : sf0_raw;
    const float sf1 = bf_used ? (__high2float(s0) * hf::EXL3_MUL1_KINV_F32) : __high2float(s0);
    const float sf2 = bf_used ? (__low2float(s1)  * hf::EXL3_MUL1_KINV_F32) : __low2float(s1);
    const float sf3 = bf_used ? (__high2float(s1) * hf::EXL3_MUL1_KINV_F32) : __high2float(s1);
    const float col0_bias_sv = (bf_used && lane_id == 0)
        ? (NC_EXL3_CENTERED_BIAS_POST_WHT_COL0 * sf0_raw) : 0.0f;
    const float uf0 = __low2float(u0), uf1 = __high2float(u0), uf2 = __low2float(u1), uf3 = __high2float(u1);
    half* nb_dst[BM_TILES];
#pragma unroll
    for (int mi = 0; mi < BM_TILES; ++mi) {
        const bool t1 = (BMX == 256 && mi == 1);
        nb_dst[mi] = a1_rot_blk + static_cast<size_t>(t1 ? base1 : base) * static_cast<size_t>(FF)
                   + static_cast<size_t>(nb) * static_cast<size_t>(t1 ? cnt1 : cnt) * 128ULL
                   + (BMX == 256 ? 0ULL : static_cast<size_t>(mi) * 64ULL * 128ULL) + col4;
    }

    nc_exl3_db_epilogue<BMX, STRIP_BAL>(smem.ep, wacc, rows, warp_id, lane_id,
        [&](int mi, int row, int rr, const float4& f) {
            float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
            hf::wht128_warp_f32(v0, v1, v2, v3, lane_id);
            v0 *= sf0; v1 *= sf1; v2 *= sf2; v3 *= sf3;
            if (bf_used) v0 = fmaf(nc_exl3_readlane(a_sum[mi], rr << 2), col0_bias_sv, v0);
            float d0 = nemochonk_clamped_relu2(v0, clamp_scale) * uf0;
            float d1 = nemochonk_clamped_relu2(v1, clamp_scale) * uf1;
            float d2 = nemochonk_clamped_relu2(v2, clamp_scale) * uf2;
            float d3 = nemochonk_clamped_relu2(v3, clamp_scale) * uf3;
            hf::wht128_warp_f32(d0, d1, d2, d3, lane_id);

            uint2 ov;
            const half2 o0 = __floats2half2_rn(d0, d1);
            const half2 o1 = __floats2half2_rn(d2, d3);
            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
            *reinterpret_cast<uint2*>(nb_dst[mi] + static_cast<size_t>(row) * 128ULL) = ov;
        });
    (void)TILE_M_PARAM;
}

template <int BITS_MODE, int BM, bool NT = true, bool BIAS_FREE = true, int TILE_M_PARAM = EXL3_PF_TILE_M_128,
          bool STRIP_BAL = false>
__global__ __launch_bounds__((BM == 256) ? 512 : 256)
void nemochonk_exl3_moe_w1_wmma_db_kernel(
    const half* __restrict__ x_rot_blk,
    Exl3GroupPlanView plan,
    const Exl3MoeExpertDev* __restrict__ experts,
    half* __restrict__ a1_rot_blk,
    int L, int FF, int E,
    float clamp_scale)
{
    static_assert(BM == 0 || BM == 64 || BM == 128 || BM == 256, "BM must be 0 (per-tile 64/128), 64, 128 or 256");
    static_assert(!STRIP_BAL || BM == 0 || BM == 256, "strip balancing is wired for BM=0 and BM=256 kernels");
    constexpr int BMX = (BM == 0) ? 128 : BM;
    __shared__ Exl3MoeDbSmem<BMX> smem;
    const int n_uniq = *plan.num_uniq;
    for (int u_raw = blockIdx.y; u_raw < n_uniq; u_raw += gridDim.y) {
        nc_exl3_moe_w1_wmma_db_tile<BITS_MODE, BM, NT, BIAS_FREE, TILE_M_PARAM, BMX, STRIP_BAL>(
            smem, u_raw, x_rot_blk, plan, experts, a1_rot_blk, L, FF, E, clamp_scale);
        // The next entry reuses smem.gemm, which aliases the epilogue rows just read.
        if (u_raw + static_cast<int>(gridDim.y) < n_uniq) nc_cta_lds_barrier();
    }
}

// W17-1 Shared-LDS DB W2 Prefill Kernel (BM in {64, 128}, BN = 128, BK = 32, coalesced float4 writes!)
// Processes one plan entry; the kernel below grid-strides over all entries.
// Exl3W2Out selects what the epilogue does with each finished 128-column row.
enum Exl3W2Out : int {
    EXL3_W2_OUT_F32      = 0, // raw pre-WHT FP32 partials
    EXL3_W2_OUT_F16      = 1, // WHT-128 + w2_svh applied, FP16 partials
    EXL3_W2_OUT_F16_NT   = 2, // same, stored non-temporally: written once, read once by the reduce
                              // after all groups, so they must not evict a1_rot/x_rot from the MALL
    EXL3_W2_OUT_ATOMIC_Y = 3  // WHT-128 + w2_svh * topk_w added straight into y (order-dependent)
};

template <int BITS_MODE, int BM, bool NT, bool BIAS_FREE, int TILE_M_PARAM, int BMX, bool STRIP_BAL>
__device__ __forceinline__ void nc_exl3_moe_w2_wmma_db_tile(
    Exl3MoeDbSmem<BMX>& smem,
    int u_raw,
    const half* __restrict__ a1_rot_blk,
    Exl3GroupPlanView plan,
    const Exl3MoeExpertDev* __restrict__ experts,
    float* __restrict__ partials,
    int FF, int L, int total_pairs, int E, int k_grid,
    int out_mode, const float* __restrict__ topk_w, int K)
{
    constexpr int BM_TILES = Exl3MoeDbGeom<BMX>::BLOCKS;
    const bool post_svh = (out_mode != EXL3_W2_OUT_F32);
    const int u = plan.uniq_idx ? plan.uniq_idx[u_raw] : (plan.uniq_start ? (*plan.uniq_start + u_raw) : u_raw);

    const int e    = plan.uniq_e[u];
    const int cnt  = plan.uniq_cnt[u];
    const int base = plan.uniq_base[u];
    if (e < 0 || e >= E || cnt <= 0) return;
    // BM=256 entries are the first of two adjacent plan tiles of one expert.
    const int cnt1  = (BMX == 256) ? plan.uniq_cnt[u + 1] : 0;
    const int base1 = (BMX == 256) ? plan.uniq_base[u + 1] : base;
    const Exl3MoeExpertDev& ex = experts[e];
    if (!ex.w2_trellis || (post_svh && !ex.w2_svh)) return;

    int nb      = blockIdx.x;
    int n_tiles = L >> 4;
    const int kp = blockIdx.y;
#if defined(__HIP_DEVICE_COMPILE__)
    __asm__ volatile("" : "+s"(nb), "+s"(n_tiles)); // same reason as tid_opaque: per-width strides
#endif
    const int bn = nb << 7;
    if ((nb << 3) >= n_tiles) return;

    const int total_kb = FF >> 7;
    const int kb_per   = (total_kb + k_grid - 1) / k_grid;
    const int kb_start = kp * kb_per;
    const int kb_end   = min(total_kb, kb_start + kb_per);
    if (kb_start >= kb_end) return;

    // Opaque per entry: otherwise LICM hoists the lane decode tables of every bit width out of the
    // caller's grid-stride loop and keeps them all live across the K-loops (+30..60 VGPRs).
    int tid_opaque = threadIdx.x;
#if defined(__HIP_DEVICE_COMPILE__)
    __asm__ volatile("" : "+v"(tid_opaque));
#endif
    const int tid     = tid_opaque & (Exl3MoeDbGeom<BMX>::WARPS * 32 - 1);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w2_trellis));
    auto tile_a1 = [&](int b0, int c) -> const half* {
        return a1_rot_blk + static_cast<size_t>(b0) * static_cast<size_t>(FF)
             + static_cast<size_t>(kb_start) * static_cast<size_t>(c) * 128ULL;
    };
    const Exl3MoeDbRows<BMX> rows = nc_exl3_db_rows<BMX>(tile_a1(base, cnt), cnt, tile_a1(base1, cnt1), cnt1);

    hf::wmma_fv8_t wacc[BM_TILES][4];
    float a_sum[BM_TILES];
#pragma unroll
    for (int mi = 0; mi < BM_TILES; ++mi) {
        a_sum[mi] = 0.0f;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            wacc[mi][ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }
    bool bf_used = false;
    auto run_b = [&]<int B>() {
        constexpr bool USE_BF = BIAS_FREE && (B == 2 || B == 15 || B == 25 || B == 3 || B == 4);
        if constexpr (BM == 0) {
            if (cnt <= 64) {
                const Exl3MoeDbRows<64> rows64{{rows.src[0]}, {rows.n[0]}, {rows.kb_stride[0]}};
                nc_exl3_moe_db_gemm_core<B, 64, NT, USE_BF, STRIP_BAL>(
                    rows64, trellis_u32, n_tiles, nb << 3, kb_start, kb_end,
                    tid, warp_id, lane_id, smem.gemm64.A, smem.gemm64.B, wacc, a_sum);
                if constexpr (USE_BF) bf_used = true;
                return;
            }
        }
        nc_exl3_moe_db_gemm_core<B, BMX, NT, USE_BF, STRIP_BAL>(
            rows, trellis_u32, n_tiles, nb << 3, kb_start, kb_end,
            tid, warp_id, lane_id, smem.gemm.A, smem.gemm.B, wacc, a_sum);
        if constexpr (USE_BF) bf_used = true;
    };

    if constexpr (BITS_MODE == 2)      run_b.template operator()<2>();
    else if constexpr (BITS_MODE == 3) run_b.template operator()<3>();
    else if constexpr (BITS_MODE == 15) run_b.template operator()<15>();
    else if constexpr (BITS_MODE == 23) {
        if (ex.w2_bits == 2)      run_b.template operator()<2>();
        else if (ex.w2_bits == 3) run_b.template operator()<3>();
    } else if constexpr (BITS_MODE == 215) {
        if (ex.w2_bits == 2)       run_b.template operator()<2>();
        else if (ex.w2_bits == 15) run_b.template operator()<15>();
    } else if constexpr (BITS_MODE == 253) {
        if (ex.w2_bits == 25)     run_b.template operator()<25>();
        else if (ex.w2_bits == 3) run_b.template operator()<3>();
    } else {
        switch (ex.w2_bits) {
            case 1: run_b.template operator()<1>(); break;
            case 2: run_b.template operator()<2>(); break;
            case 3: run_b.template operator()<3>(); break;
            case 4: run_b.template operator()<4>(); break;
            case 5: run_b.template operator()<5>(); break;
            case 6: run_b.template operator()<6>(); break;
            case 8: run_b.template operator()<8>(); break;
            case 15: run_b.template operator()<15>(); break;
            case 25: run_b.template operator()<25>(); break;
            case 35: run_b.template operator()<35>(); break;
            default: break;
        }
    }

    if (bf_used) {
#pragma unroll
        for (int mi = 0; mi < BM_TILES; ++mi) {
            a_sum[mi] += __shfl_xor_sync(0xFFFFFFFFu, a_sum[mi], 1);
            a_sum[mi] += __shfl_xor_sync(0xFFFFFFFFu, a_sum[mi], 2);
        }
    }

    const int col4 = lane_id << 2;
    // post_svh: finish WHT-128 + w2_svh here so the output is the final per-pair value (as the
    // dense prefill kernel does). FP16 rounding before the WHT would quantize against the bias term.
    float sf0 = 0.0f, sf1 = 0.0f, sf2 = 0.0f, sf3 = 0.0f, col0_bias_sv = 0.0f;
    if (post_svh) {
        const uint2 sv = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w2_svh + bn + col4));
        const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
        const float kinv = bf_used ? hf::EXL3_MUL1_KINV_F32 : 1.0f;
        sf0 = __low2float(s0) * kinv; sf1 = __high2float(s0) * kinv;
        sf2 = __low2float(s1) * kinv; sf3 = __high2float(s1) * kinv;
        if (bf_used && lane_id == 0) col0_bias_sv = NC_EXL3_CENTERED_BIAS_POST_WHT_COL0 * __low2float(s0);
    }
    const size_t kp_base_off = static_cast<size_t>(kp) * static_cast<size_t>(total_pairs);
    // Lane rr holds the pair index (and its routing weight) of this warp's row warp_id * 8 + rr.
    int   pair_l[BM_TILES];
    float wt_l[BM_TILES];
#pragma unroll
    for (int mi = 0; mi < BM_TILES; ++mi) {
        const int row = warp_id * 8 + (lane_id & 7);
        const int slot = (BMX == 256) ? ((u + mi) * TILE_M_PARAM + row) : (u * TILE_M_PARAM + mi * 64 + row);
        const bool ok = (row < rows.n[mi]);
        pair_l[mi] = ok ? plan.uniq_pairs[slot] : 0;
        wt_l[mi]   = (ok && out_mode == EXL3_W2_OUT_ATOMIC_Y) ? topk_w[pair_l[mi]] : 0.0f;
    }

    nc_exl3_db_epilogue<BMX, STRIP_BAL>(smem.ep, wacc, rows, warp_id, lane_id,
        [&](int mi, int /*row*/, int rr, float4 f) {
            const int pair_w = nc_exl3_readlane(pair_l[mi], rr);
            const float row_xsum = bf_used ? nc_exl3_readlane(a_sum[mi], rr << 2) : 0.0f;
            const size_t dst_off = (kp_base_off + static_cast<size_t>(pair_w)) * static_cast<size_t>(L) + bn + col4;
            if (!post_svh) {
                if (bf_used) {
                    f.x = fmaf(row_xsum, NC_EXL3_CENTERED_BIAS_PRE_WHT, f.x * hf::EXL3_MUL1_KINV_F32);
                    f.y = fmaf(row_xsum, NC_EXL3_CENTERED_BIAS_PRE_WHT, f.y * hf::EXL3_MUL1_KINV_F32);
                    f.z = fmaf(row_xsum, NC_EXL3_CENTERED_BIAS_PRE_WHT, f.z * hf::EXL3_MUL1_KINV_F32);
                    f.w = fmaf(row_xsum, NC_EXL3_CENTERED_BIAS_PRE_WHT, f.w * hf::EXL3_MUL1_KINV_F32);
                }
                *reinterpret_cast<float4*>(partials + dst_off) = f;
                return;
            }
            hf::wht128_warp_f32(f.x, f.y, f.z, f.w, lane_id);
            f.x *= sf0; f.y *= sf1; f.z *= sf2; f.w *= sf3;
            if (bf_used) f.x = fmaf(row_xsum, col0_bias_sv, f.x);
            if (out_mode == EXL3_W2_OUT_ATOMIC_Y) {
                const float wt = nc_exl3_readlane(wt_l[mi], rr);
                float* y = partials + static_cast<size_t>(pair_w / K) * static_cast<size_t>(L) + bn + col4;
                nc_exl3_atomic_add_vram(y + 0, f.x * wt);
                nc_exl3_atomic_add_vram(y + 1, f.y * wt);
                nc_exl3_atomic_add_vram(y + 2, f.z * wt);
                nc_exl3_atomic_add_vram(y + 3, f.w * wt);
                return;
            }
            const half2 o[2] = {__floats2half2_rn(f.x, f.y), __floats2half2_rn(f.z, f.w)};
            const uint64_t ov = __builtin_bit_cast(uint64_t, o);
            uint64_t* dst = reinterpret_cast<uint64_t*>(reinterpret_cast<half*>(partials) + dst_off);
#if defined(__HIP_DEVICE_COMPILE__)
            if (out_mode == EXL3_W2_OUT_F16_NT) {
                // The empty asm keeps LLVM from merging this with the plain store below, which
                // silently drops the non-temporal hint.
                __asm__ volatile("" ::: "memory");
                __builtin_nontemporal_store(ov, dst);
                __asm__ volatile("" ::: "memory");
                return;
            }
#endif
            *dst = ov;
        });
}

template <int BITS_MODE, int BM, bool NT = true, bool BIAS_FREE = true, int TILE_M_PARAM = EXL3_PF_TILE_M_128,
          bool STRIP_BAL = false>
__global__ __launch_bounds__((BM == 256) ? 512 : 256)
void nemochonk_exl3_moe_w2_wmma_db_kernel(
    const half* __restrict__ a1_rot_blk,
    Exl3GroupPlanView plan,
    const Exl3MoeExpertDev* __restrict__ experts,
    float* __restrict__ partials, // y_out [M, L] when out_mode == EXL3_W2_OUT_ATOMIC_Y
    int FF, int L, int total_pairs, int E, int k_grid,
    int out_mode = EXL3_W2_OUT_F32,
    const float* __restrict__ topk_w = nullptr, int K = 1)
{
    static_assert(BM == 0 || BM == 64 || BM == 128 || BM == 256, "BM must be 0 (per-tile 64/128), 64, 128 or 256");
    static_assert(!STRIP_BAL || BM == 0 || BM == 256, "strip balancing is wired for BM=0 and BM=256 kernels");
    constexpr int BMX = (BM == 0) ? 128 : BM;
    __shared__ Exl3MoeDbSmem<BMX> smem;
    const int n_uniq = *plan.num_uniq;
    for (int u_raw = blockIdx.z; u_raw < n_uniq; u_raw += gridDim.z) {
        nc_exl3_moe_w2_wmma_db_tile<BITS_MODE, BM, NT, BIAS_FREE, TILE_M_PARAM, BMX, STRIP_BAL>(
            smem, u_raw, a1_rot_blk, plan, experts, partials, FF, L, total_pairs, E, k_grid,
            out_mode, topk_w, K);
        // The next entry reuses smem.gemm, which aliases the epilogue rows just read.
        if (u_raw + static_cast<int>(gridDim.z) < n_uniq) nc_cta_lds_barrier();
    }
}
#endif

// ============================================================================
// Fused W1 -> ClampedReLU^2 -> w2.suh -> WHT-128 -> W2 Grouped MoE Prefill Kernel
//   - TILE_M = 32, MAX_NM in {1, 2}, 512 threads = 16 warps, L == 768 (48 N-tiles = 16 x 3)
//   - d_a1_rot = 0 MiB! Intermediate [cnt, 128] lives strictly in LDS s_a1[MAX_NM*16][128]!
//   - LDS: s_a1 (4/8 KiB) + union{ s_w (12 KiB for MAX_NM=2 or 24 KiB ping-pong for MAX_NM=1), s_out (8 KiB) }
//          -> 20 KiB (MAX_NM=2) / 28 KiB (MAX_NM=1) -> 2 CTAs/CU = 32 waves/CU on gfx1100!
//   - Output modes:
//       ATOMIC_Y=false: deterministic y_partial[(base+m) * 768] (15 MiB @ M=512, 30 MiB @ M=1024);
//                       u_x_rot lives strictly inside u's own y_partial region (0 extra x_rot VRAM!).
//       ATOMIC_Y=true : in-CTA WHT-128 + w2_svh * topk_w + atomicAdd into y_out (0.16 MiB total ws
//                       when INPLACE_SX=true using 24 KiB s_x[16][768] LDS!).
// ============================================================================
template <int BITS_MODE, int MAX_NM, bool NT, bool ATOMIC_Y, bool INPLACE_SX, bool VARA2 = true, bool BIAS_FREE = false>
__global__ __launch_bounds__(512)
void nemochonk_exl3_moe_w1w2_fused_wmma_prefill_kernel(
    const float* __restrict__ x_f32,                 // [mc, 768] (used when INPLACE_SX=true)
    const half* __restrict__ x_rot_blk,              // compact [u][kb][m][128] (or aliased y_partial when !ATOMIC_Y)
    Exl3GroupPlanView plan,
    const Exl3MoeExpertDev* __restrict__ experts,    // [E]
    const float* __restrict__ topk_w,                // [tp] (used when ATOMIC_Y=true)
    float* __restrict__ y_partial,                   // [tp, 768] slot-indexed by base+m (when !ATOMIC_Y)
    float* __restrict__ y_out_f32,                   // [mc, 768] (when ATOMIC_Y=true)
    int FF, int K, int E,
    float clamp_scale)
{
    static_assert(MAX_NM == 1 || MAX_NM == 2, "Fused W1W2 supports MAX_NM in {1, 2}");
    static_assert(!INPLACE_SX || (ATOMIC_Y && MAX_NM == 1), "INPLACE_SX requires ATOMIC_Y && MAX_NM == 1");
    constexpr int L = 768;
    constexpr int K_BLKS_L = L >> 7;   // 6
    constexpr int N_TILES_W2 = L >> 4; // 48 = 16 warps x 3 N-tiles
    constexpr int SW_SLOTS = (MAX_NM == 1 && !INPLACE_SX) ? 2 : 1;

    const int u_raw = blockIdx.x;
    if (u_raw >= *plan.num_uniq) return;
    const int u = plan.uniq_idx ? plan.uniq_idx[u_raw] : u_raw;

    const int e    = plan.uniq_e[u];
    const int cnt  = plan.uniq_cnt[u];
    const int base = plan.uniq_base[u];
    if (e < 0 || e >= E || cnt <= 0) return;
    const Exl3MoeExpertDev& ex = experts[e];
    if (!ex.w1_trellis || !ex.w1_suh || !ex.w1_svh || !ex.w2_suh || !ex.w2_trellis) return;
    if constexpr (ATOMIC_Y) {
        if (!ex.w2_svh) return;
    }

    extern __shared__ half s_x_dyn[]; // 0 B when !INPLACE_SX; 16*768 halfs (24 KiB) when INPLACE_SX
    __shared__ __align__(16) half s_a1[MAX_NM * 16][128]; // 4 KiB (MAX_NM=1) or 8 KiB (MAX_NM=2)
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    union alignas(16) FusedW1W2Smem {
        uint32_t s_w[16][SW_SLOTS][16][12]; // 12 KiB (SW_SLOTS=1) or 24 KiB (SW_SLOTS=2)
        struct {
            float s_out[16][128];           //  8 KiB
            float s_xsum[16];               //   64 B (exact col-0 bias-free row sum, 0 extra LDS)
        } ep;
    };
    __shared__ FusedW1W2Smem f_smem;
#else
    __shared__ __align__(16) float s_out_buf[16][128];
#endif

    const int tid  = threadIdx.x; // 0..511
    const int warp = tid >> 5;    // 0..15
    const int lane = tid & 31;    // 0..31
    const int w_n  = warp & 7;    // 0..7 (W1 N-tile within 128-col block)
    const int w_k  = warp >> 3;   // 0..1 (W1 K-split half: kb 0..2 vs kb 3..5)
    const int n_tiles_w1 = FF >> 4;
    const int n_nb = FF >> 7;
    const uint32_t* w1_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w1_trellis));
    const uint32_t* w2_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w2_trellis));
    const int loc = lane << 2;

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
    const int wcol = lane & 15;
    const int whi  = lane >> 4;
#else
    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;
    const int m0 = tid_in_g * 2;
    const int m1 = m0 + 1;
#endif

    const int m_sub_step = INPLACE_SX ? 16 : EXL3_PF_FUSED_TILE_M;
    for (int m_sub = 0; m_sub < cnt; m_sub += m_sub_step) {
        const int sub_cnt = INPLACE_SX ? min(16, cnt - m_sub) : cnt;
        const int n_m16   = INPLACE_SX ? 1 : min(MAX_NM, (sub_cnt + 15) >> 4);

        // Optional in-CTA x_rot into s_x_dyn[16][768] (0.16 MiB total MoE workspace when ATOMIC_Y=1!)
        if constexpr (INPLACE_SX) {
            const int total_blks = sub_cnt * K_BLKS_L;
            for (int idx = warp; idx < total_blks; idx += 16) {
                const int m    = idx / K_BLKS_L;
                const int kb   = idx - m * K_BLKS_L;
                const int pair = plan.uniq_pairs[u * EXL3_PF_FUSED_TILE_M + m_sub + m];
                const int tok  = pair / K;
                const int col  = (kb << 7) + loc;
                const float4 xf = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(tok) * static_cast<size_t>(L) + col);
                const uint2 sv  = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w1_suh + col));
                const half2 s0  = *reinterpret_cast<const half2*>(&sv.x);
                const half2 s1  = *reinterpret_cast<const half2*>(&sv.y);
                float v0 = xf.x * __low2float(s0);
                float v1 = xf.y * __high2float(s0);
                float v2 = xf.z * __low2float(s1);
                float v3 = xf.w * __high2float(s1);
                hf::wht128_warp_f32(v0, v1, v2, v3, lane);
                uint2 ov;
                const half2 o0 = __floats2half2_rn(v0, v1);
                const half2 o1 = __floats2half2_rn(v2, v3);
                ov.x = *reinterpret_cast<const uint32_t*>(&o0);
                ov.y = *reinterpret_cast<const uint32_t*>(&o1);
                *reinterpret_cast<uint2*>(&s_x_dyn[static_cast<size_t>(m) * static_cast<size_t>(L) + col]) = ov;
            }
            __syncthreads();
        }

        const int kb_start_w1 = w_k * 3;
        const int kt_start_w1 = kb_start_w1 << 3;
        const int kt_end_w1   = kt_start_w1 + 24;
        const half* u_x_rot = (!ATOMIC_Y)
            ? (x_rot_blk + static_cast<size_t>(base) * static_cast<size_t>(L) * 2ULL)
            : (x_rot_blk + static_cast<size_t>(base) * static_cast<size_t>(L));
        const half* tile_x_wk = INPLACE_SX
            ? (s_x_dyn + static_cast<size_t>(kb_start_w1) * 128ULL)
            : (u_x_rot + static_cast<size_t>(kb_start_w1) * static_cast<size_t>(sub_cnt) * 128ULL);
        const size_t x_kb_stride = INPLACE_SX ? 128ULL : 0ULL;

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
        hf::wmma_fv8_t wacc_w2[3][MAX_NM];
        float xsum_w2[MAX_NM];
#pragma unroll
        for (int ni = 0; ni < 3; ++ni) {
#pragma unroll
            for (int mb = 0; mb < MAX_NM; ++mb) wacc_w2[ni][mb] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
#pragma unroll
        for (int mb = 0; mb < MAX_NM; ++mb) xsum_w2[mb] = 0.0f;
        bool bf_used_w2 = false;

        const int last_row_x = ((n_m16 - 1) << 4) + wcol;
        const int clamped_rx = (last_row_x < sub_cnt) ? last_row_x : 0;
        const half* x_base = INPLACE_SX
            ? (tile_x_wk + static_cast<size_t>(wcol) * static_cast<size_t>(L))
            : (tile_x_wk + static_cast<size_t>(wcol) * 128ULL);
        const half* x_last = INPLACE_SX
            ? (tile_x_wk + static_cast<size_t>(clamped_rx) * static_cast<size_t>(L))
            : (tile_x_wk + static_cast<size_t>(clamped_rx) * 128ULL);

        const half* a1_base = &s_a1[wcol][0];
        const half* a1_last = &s_a1[clamped_rx][0];

        auto run_w1 = [&](int nt_w1, hf::wmma_fv8_t wacc_w1[MAX_NM], float xsum_w1_out[MAX_NM], bool& bf_w1_out) {
            auto go = [&]<int B, int NM>() {
                constexpr bool USE_BF = BIAS_FREE && (B == 15);
                hf::wmma_fv8_t t[NM];
                float xs[NM];
#pragma unroll
                for (int mb = 0; mb < NM; ++mb) { t[mb] = wacc_w1[mb]; xs[mb] = 0.0f; }
                nc_exl3_hip_wmma16_tile_loop_1n<B, NM, NT, VARA2, SW_SLOTS, USE_BF>(
                    w1_u32, x_base, x_last, sub_cnt, whi, n_tiles_w1, nt_w1, kt_start_w1, kt_end_w1, lane,
#if defined(NEFON_HIP_WMMA_GFX11)
                    f_smem.s_w[warp],
#endif
                    t, x_kb_stride, USE_BF ? xs : nullptr);
#pragma unroll
                for (int mb = 0; mb < NM; ++mb) {
                    wacc_w1[mb] = t[mb];
                    if constexpr (USE_BF) xsum_w1_out[mb] = xs[mb];
                }
                if constexpr (USE_BF) bf_w1_out = true;
            };
            auto pick_nm = [&]<int B>() {
                if constexpr (MAX_NM == 1) go.template operator()<B, 1>();
                else {
                    if (n_m16 == 1) go.template operator()<B, 1>();
                    else            go.template operator()<B, 2>();
                }
            };
            if constexpr (BITS_MODE == 2)      pick_nm.template operator()<2>();
            else if constexpr (BITS_MODE == 3) pick_nm.template operator()<3>();
            else if constexpr (BITS_MODE == 15) pick_nm.template operator()<15>();
            else if constexpr (BITS_MODE == 23) {
                if (ex.w1_bits == 2)      pick_nm.template operator()<2>();
                else if (ex.w1_bits == 3) pick_nm.template operator()<3>();
            } else if constexpr (BITS_MODE == 215) {
                if (ex.w1_bits == 2)       pick_nm.template operator()<2>();
                else if (ex.w1_bits == 15) pick_nm.template operator()<15>();
            } else if constexpr (BITS_MODE == 253) {
                if (ex.w1_bits == 25)     pick_nm.template operator()<25>();
                else if (ex.w1_bits == 3) pick_nm.template operator()<3>();
            } else {
                switch (ex.w1_bits) {
                    case 1: pick_nm.template operator()<1>(); break;
                    case 2: pick_nm.template operator()<2>(); break;
                    case 3: pick_nm.template operator()<3>(); break;
                    case 4: pick_nm.template operator()<4>(); break;
                    case 5: pick_nm.template operator()<5>(); break;
                    case 6: pick_nm.template operator()<6>(); break;
                    case 8: pick_nm.template operator()<8>(); break;
                    case 15: pick_nm.template operator()<15>(); break;
                    case 25: pick_nm.template operator()<25>(); break;
                    case 35: pick_nm.template operator()<35>(); break;
                    default: break;
                }
            }
        };

        auto run_w2 = [&](int nt_w2, int ks_w2, int ke_w2, hf::wmma_fv8_t wacc_out[MAX_NM], float* xsum_w2_out, bool& bf_w2_out) {
            auto go = [&]<int B, int NM>() {
                constexpr bool USE_BF = BIAS_FREE && (B == 15);
                hf::wmma_fv8_t t[NM];
                float xs[NM];
#pragma unroll
                for (int mb = 0; mb < NM; ++mb) { t[mb] = wacc_out[mb]; xs[mb] = 0.0f; }
                nc_exl3_hip_wmma16_tile_loop_1n<B, NM, NT, VARA2, SW_SLOTS, USE_BF>(
                    w2_u32, a1_base, a1_last, sub_cnt, whi, N_TILES_W2, nt_w2, ks_w2, ke_w2, lane,
#if defined(NEFON_HIP_WMMA_GFX11)
                    f_smem.s_w[warp],
#endif
                    t, 128ULL, (USE_BF && xsum_w2_out != nullptr) ? xs : nullptr);
#pragma unroll
                for (int mb = 0; mb < NM; ++mb) {
                    wacc_out[mb] = t[mb];
                    if constexpr (USE_BF) {
                        if (xsum_w2_out != nullptr) xsum_w2_out[mb] += xs[mb];
                    }
                }
                if constexpr (USE_BF) bf_w2_out = true;
            };
            auto pick_nm = [&]<int B>() {
                if constexpr (MAX_NM == 1) go.template operator()<B, 1>();
                else {
                    if (n_m16 == 1) go.template operator()<B, 1>();
                    else            go.template operator()<B, 2>();
                }
            };
            if constexpr (BITS_MODE == 2)      pick_nm.template operator()<2>();
            else if constexpr (BITS_MODE == 3) pick_nm.template operator()<3>();
            else if constexpr (BITS_MODE == 15) pick_nm.template operator()<15>();
            else if constexpr (BITS_MODE == 23) {
                if (ex.w2_bits == 2)      pick_nm.template operator()<2>();
                else if (ex.w2_bits == 3) pick_nm.template operator()<3>();
            } else if constexpr (BITS_MODE == 215) {
                if (ex.w2_bits == 2)       pick_nm.template operator()<2>();
                else if (ex.w2_bits == 15) pick_nm.template operator()<15>();
            } else if constexpr (BITS_MODE == 253) {
                if (ex.w2_bits == 25)     pick_nm.template operator()<25>();
                else if (ex.w2_bits == 3) pick_nm.template operator()<3>();
            } else {
                switch (ex.w2_bits) {
                    case 1: pick_nm.template operator()<1>(); break;
                    case 2: pick_nm.template operator()<2>(); break;
                    case 3: pick_nm.template operator()<3>(); break;
                    case 4: pick_nm.template operator()<4>(); break;
                    case 5: pick_nm.template operator()<5>(); break;
                    case 6: pick_nm.template operator()<6>(); break;
                    case 8: pick_nm.template operator()<8>(); break;
                    case 15: pick_nm.template operator()<15>(); break;
                    case 25: pick_nm.template operator()<25>(); break;
                    case 35: pick_nm.template operator()<35>(); break;
                    default: break;
                }
            }
        };

#if defined(NEFON_HIP_WMMA_GFX11)
        float (&s_out)[16][128] = f_smem.ep.s_out;
        float (&s_xsum)[16]     = f_smem.ep.s_xsum;
#else
        float (&s_out)[16][128] = s_out_buf;
        float s_xsum_unused[16] = {};
        float (&s_xsum)[16]     = s_xsum_unused;
#endif

        for (int nb = 0; nb < n_nb; ++nb) {
            hf::wmma_fv8_t wacc_w1[MAX_NM];
            float xsum_w1[MAX_NM];
#pragma unroll
            for (int mb = 0; mb < MAX_NM; ++mb) {
                wacc_w1[mb] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                xsum_w1[mb] = 0.0f;
            }
            bool bf_used_w1 = false;

            // Stage 1: W1 block nb (8 N-tiles x 2 K-splits = 16 warps)
            run_w1((nb << 3) + w_n, wacc_w1, xsum_w1, bf_used_w1);
            __syncthreads();

            // Stage 2: Reduce w_k=0+1 via s_out[16][128] -> WHT-128 -> ClampedReLU^2 -> w2.suh -> WHT-128 -> s_a1
            const int col_nb = (nb << 7) + loc;
            const uint2 sv = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w1_svh + col_nb));
            const uint2 du = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w2_suh + col_nb));
            const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
            const half2 u0 = *reinterpret_cast<const half2*>(&du.x), u1 = *reinterpret_cast<const half2*>(&du.y);
            const float sf0_raw = __low2float(s0);
            const float sf0 = bf_used_w1 ? (sf0_raw * hf::EXL3_MUL1_KINV_F32) : sf0_raw;
            const float sf1 = bf_used_w1 ? (__high2float(s0) * hf::EXL3_MUL1_KINV_F32) : __high2float(s0);
            const float sf2 = bf_used_w1 ? (__low2float(s1)  * hf::EXL3_MUL1_KINV_F32) : __low2float(s1);
            const float sf3 = bf_used_w1 ? (__high2float(s1) * hf::EXL3_MUL1_KINV_F32) : __high2float(s1);
            const float col0_bias_sv = (bf_used_w1 && lane == 0)
                ? (NC_EXL3_CENTERED_BIAS_POST_WHT_COL0 * sf0_raw) : 0.0f;
            const float uf0 = __low2float(u0), uf1 = __high2float(u0), uf2 = __low2float(u1), uf3 = __high2float(u1);
            const int n_base = w_n << 4;

            for (int mb = 0; mb < n_m16; ++mb) {
                const int m_off = mb << 4;
                const int m_cnt = min(16, sub_cnt - m_off);
                if (w_k == 0 && wcol < m_cnt) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) s_out[wcol][n_base + hf::wmma_acc_row(j, whi)] = wacc_w1[mb][j];
                    if (bf_used_w1 && w_n == 0 && whi == 0) s_xsum[wcol] = xsum_w1[mb];
                }
                __syncthreads();
                if (w_k == 1 && wcol < m_cnt) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) s_out[wcol][n_base + hf::wmma_acc_row(j, whi)] += wacc_w1[mb][j];
                    if (bf_used_w1 && w_n == 0 && whi == 0) s_xsum[wcol] += xsum_w1[mb];
                }
                __syncthreads();
                if (warp < m_cnt) {
                    const float4 f = *reinterpret_cast<const float4*>(&s_out[warp][loc]);
                    float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
                    hf::wht128_warp_f32(v0, v1, v2, v3, lane);
                    if (bf_used_w1) {
                        v0 = fmaf(s_xsum[warp], col0_bias_sv, v0 * sf0);
                        v1 *= sf1; v2 *= sf2; v3 *= sf3;
                    } else {
                        v0 *= sf0; v1 *= sf1; v2 *= sf2; v3 *= sf3;
                    }
                    float d0 = nemochonk_clamped_relu2(v0, clamp_scale) * uf0;
                    float d1 = nemochonk_clamped_relu2(v1, clamp_scale) * uf1;
                    float d2 = nemochonk_clamped_relu2(v2, clamp_scale) * uf2;
                    float d3 = nemochonk_clamped_relu2(v3, clamp_scale) * uf3;
                    hf::wht128_warp_f32(d0, d1, d2, d3, lane);
                    uint2 ov;
                    const half2 o0 = __floats2half2_rn(d0, d1);
                    const half2 o1 = __floats2half2_rn(d2, d3);
                    ov.x = *reinterpret_cast<const uint32_t*>(&o0);
                    ov.y = *reinterpret_cast<const uint32_t*>(&o1);
                    *reinterpret_cast<uint2*>(&s_a1[m_off + warp][loc]) = ov;
                }
                __syncthreads();
            }

            // Stage 3: W2 K-slice nb (16 warps x 3 coalesced N-tiles = 48 N-tiles = L=768!)
            const int ks_w2 = nb << 3;
            const int ke_w2 = ks_w2 + 8;
#pragma unroll
            for (int ni = 0; ni < 3; ++ni) {
                run_w2(warp + ni * 16, ks_w2, ke_w2, wacc_w2[ni], (ni == 0) ? xsum_w2 : nullptr, bf_used_w2);
            }
            if (nb + 1 < n_nb) __syncthreads();
        }

        if constexpr (!ATOMIC_Y) {
            // Ensure ALL 16 warps finished reading u_x_rot before overwriting y_partial[base..base+cnt, 768]
            __syncthreads();
            for (int mb = 0; mb < n_m16; ++mb) {
                const int m = (mb << 4) + wcol;
                if (m < sub_cnt) {
                    float* dst_row = y_partial + static_cast<size_t>(base + m) * static_cast<size_t>(L);
#pragma unroll
                    for (int ni = 0; ni < 3; ++ni) {
                        const int nt_w2 = warp + ni * 16;
                        float* dst = dst_row + (nt_w2 << 4);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const float val = bf_used_w2
                                ? fmaf(xsum_w2[mb], NC_EXL3_CENTERED_BIAS_PRE_WHT, wacc_w2[ni][mb][j] * hf::EXL3_MUL1_KINV_F32)
                                : wacc_w2[ni][mb][j];
                            dst[hf::wmma_acc_row(j, whi)] = val;
                        }
                    }
                }
            }
        } else {
            // In-CTA WHT-128 + w2_svh * topk_w + atomicAdd into y_out_f32 (0 MiB partials, 0 w2_reduce!)
            __syncthreads();
#pragma unroll
            for (int ni = 0; ni < 3; ++ni) {
                for (int sub_k = 0; sub_k < 2; ++sub_k) {
                    const int kb_y = ni * 2 + sub_k;
                    const int col_y = (kb_y << 7) + loc;
                    const uint2 sv = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w2_svh + col_y));
                    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
                    const float sf0 = __low2float(s0), sf1 = __high2float(s0), sf2 = __low2float(s1), sf3 = __high2float(s1);
                    for (int mb = 0; mb < n_m16; ++mb) {
                        const int m_off = mb << 4;
                        const int m_cnt = min(16, sub_cnt - m_off);
                        if (w_k == sub_k && wcol < m_cnt) {
                            const int nb_col = w_n << 4;
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                const float val = bf_used_w2
                                    ? fmaf(xsum_w2[mb], NC_EXL3_CENTERED_BIAS_PRE_WHT, wacc_w2[ni][mb][j] * hf::EXL3_MUL1_KINV_F32)
                                    : wacc_w2[ni][mb][j];
                                s_out[wcol][nb_col + hf::wmma_acc_row(j, whi)] = val;
                            }
                        }
                        __syncthreads();
                        if (warp < m_cnt) {
                            const int pair_w = plan.uniq_pairs[u * EXL3_PF_FUSED_TILE_M + m_sub + m_off + warp];
                            const int tok = pair_w / K;
                            const float wt = topk_w[pair_w];
                            const float4 f = *reinterpret_cast<const float4*>(&s_out[warp][loc]);
                            float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
                            hf::wht128_warp_f32(v0, v1, v2, v3, lane);
                            float* dst = y_out_f32 + static_cast<size_t>(tok) * static_cast<size_t>(L) + col_y;
                            atomicAdd(dst + 0, v0 * sf0 * wt);
                            atomicAdd(dst + 1, v1 * sf1 * wt);
                            atomicAdd(dst + 2, v2 * sf2 * wt);
                            atomicAdd(dst + 3, v3 * sf3 * wt);
                        }
                        __syncthreads();
                    }
                }
            }
        }
#else
        // CUDA MMA (m16n8k16) implementation using exact same s_a1[MAX_NM*16][128] LDS bridge!
        constexpr int MAX_NM8 = MAX_NM * 2;
        const int n_m8 = INPLACE_SX ? 2 : min(MAX_NM8, (sub_cnt + 7) >> 3);
        const size_t x_row_stride = INPLACE_SX ? static_cast<size_t>(L) : 128ULL;
        float d2_0[3][MAX_NM8] = {}, d2_1[3][MAX_NM8] = {}, d2_2[3][MAX_NM8] = {}, d2_3[3][MAX_NM8] = {};
        float (&s_out)[16][128] = s_out_buf;

        auto run_w1_c = [&](int nt_w1, float o0[MAX_NM8], float o1[MAX_NM8], float o2[MAX_NM8], float o3[MAX_NM8]) {
            auto go = [&]<int B, int NM8>() {
                float t0[NM8] = {}, t1[NM8] = {}, t2[NM8] = {}, t3[NM8] = {};
                nc_exl3_cuda_mma16_tile_loop_1n<B, NM8, NT, VARA2>(
                    w1_u32, tile_x_wk, sub_cnt, n_tiles_w1, nt_w1, kt_start_w1, kt_end_w1, lane, t0, t1, t2, t3, x_row_stride, x_kb_stride);
#pragma unroll
                for (int mb = 0; mb < NM8; ++mb) { o0[mb] = t0[mb]; o1[mb] = t1[mb]; o2[mb] = t2[mb]; o3[mb] = t3[mb]; }
            };
            auto pick_nm = [&]<int B>() {
                if constexpr (MAX_NM == 1) {
                    if (n_m8 == 1) go.template operator()<B, 1>();
                    else           go.template operator()<B, 2>();
                } else {
                    switch (n_m8) {
                        case 1: go.template operator()<B, 1>(); break;
                        case 2: go.template operator()<B, 2>(); break;
                        case 3: go.template operator()<B, 3>(); break;
                        default: go.template operator()<B, 4>(); break;
                    }
                }
            };
            if constexpr (BITS_MODE == 2)      pick_nm.template operator()<2>();
            else if constexpr (BITS_MODE == 3) pick_nm.template operator()<3>();
            else if constexpr (BITS_MODE == 15) pick_nm.template operator()<15>();
            else if constexpr (BITS_MODE == 23) {
                if (ex.w1_bits == 2)      pick_nm.template operator()<2>();
                else if (ex.w1_bits == 3) pick_nm.template operator()<3>();
            } else if constexpr (BITS_MODE == 215) {
                if (ex.w1_bits == 2)       pick_nm.template operator()<2>();
                else if (ex.w1_bits == 15) pick_nm.template operator()<15>();
            } else if constexpr (BITS_MODE == 253) {
                if (ex.w1_bits == 25)     pick_nm.template operator()<25>();
                else if (ex.w1_bits == 3) pick_nm.template operator()<3>();
            } else {
                switch (ex.w1_bits) {
                    case 1: pick_nm.template operator()<1>(); break;
                    case 2: pick_nm.template operator()<2>(); break;
                    case 3: pick_nm.template operator()<3>(); break;
                    case 4: pick_nm.template operator()<4>(); break;
                    case 5: pick_nm.template operator()<5>(); break;
                    case 6: pick_nm.template operator()<6>(); break;
                    case 8: pick_nm.template operator()<8>(); break;
                    case 15: pick_nm.template operator()<15>(); break;
                    case 25: pick_nm.template operator()<25>(); break;
                    case 35: pick_nm.template operator()<35>(); break;
                    default: break;
                }
            }
        };

        auto run_w2_c = [&](int nt_w2, int ks_w2, int ke_w2, float o0[MAX_NM8], float o1[MAX_NM8], float o2[MAX_NM8], float o3[MAX_NM8]) {
            auto go = [&]<int B, int NM8>() {
                float t0[NM8], t1[NM8], t2[NM8], t3[NM8];
#pragma unroll
                for (int mb = 0; mb < NM8; ++mb) { t0[mb] = o0[mb]; t1[mb] = o1[mb]; t2[mb] = o2[mb]; t3[mb] = o3[mb]; }
                nc_exl3_cuda_mma16_tile_loop_1n<B, NM8, NT, VARA2>(
                    w2_u32, &s_a1[0][0], sub_cnt, N_TILES_W2, nt_w2, ks_w2, ke_w2, lane, t0, t1, t2, t3, 128ULL, 128ULL);
#pragma unroll
                for (int mb = 0; mb < NM8; ++mb) { o0[mb] = t0[mb]; o1[mb] = t1[mb]; o2[mb] = t2[mb]; o3[mb] = t3[mb]; }
            };
            auto pick_nm = [&]<int B>() {
                if constexpr (MAX_NM == 1) {
                    if (n_m8 == 1) go.template operator()<B, 1>();
                    else           go.template operator()<B, 2>();
                } else {
                    switch (n_m8) {
                        case 1: go.template operator()<B, 1>(); break;
                        case 2: go.template operator()<B, 2>(); break;
                        case 3: go.template operator()<B, 3>(); break;
                        default: go.template operator()<B, 4>(); break;
                    }
                }
            };
            if constexpr (BITS_MODE == 2)      pick_nm.template operator()<2>();
            else if constexpr (BITS_MODE == 3) pick_nm.template operator()<3>();
            else if constexpr (BITS_MODE == 15) pick_nm.template operator()<15>();
            else if constexpr (BITS_MODE == 23) {
                if (ex.w2_bits == 2)      pick_nm.template operator()<2>();
                else if (ex.w2_bits == 3) pick_nm.template operator()<3>();
            } else if constexpr (BITS_MODE == 215) {
                if (ex.w2_bits == 2)       pick_nm.template operator()<2>();
                else if (ex.w2_bits == 15) pick_nm.template operator()<15>();
            } else if constexpr (BITS_MODE == 253) {
                if (ex.w2_bits == 25)     pick_nm.template operator()<25>();
                else if (ex.w2_bits == 3) pick_nm.template operator()<3>();
            } else {
                switch (ex.w2_bits) {
                    case 1: pick_nm.template operator()<1>(); break;
                    case 2: pick_nm.template operator()<2>(); break;
                    case 3: pick_nm.template operator()<3>(); break;
                    case 4: pick_nm.template operator()<4>(); break;
                    case 5: pick_nm.template operator()<5>(); break;
                    case 6: pick_nm.template operator()<6>(); break;
                    case 8: pick_nm.template operator()<8>(); break;
                    case 15: pick_nm.template operator()<15>(); break;
                    case 25: pick_nm.template operator()<25>(); break;
                    case 35: pick_nm.template operator()<35>(); break;
                    default: break;
                }
            }
        };

        for (int nb = 0; nb < n_nb; ++nb) {
            float d1_0[MAX_NM8] = {}, d1_1[MAX_NM8] = {}, d1_2[MAX_NM8] = {}, d1_3[MAX_NM8] = {};
            run_w1_c((nb << 3) + w_n, d1_0, d1_1, d1_2, d1_3);
            __syncthreads();

            const int col_nb = (nb << 7) + loc;
            const uint2 sv = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w1_svh + col_nb));
            const uint2 du = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w2_suh + col_nb));
            const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
            const half2 u0 = *reinterpret_cast<const half2*>(&du.x), u1 = *reinterpret_cast<const half2*>(&du.y);
            const float sf0 = __low2float(s0), sf1 = __high2float(s0), sf2 = __low2float(s1), sf3 = __high2float(s1);
            const float uf0 = __low2float(u0), uf1 = __high2float(u0), uf2 = __low2float(u1), uf3 = __high2float(u1);
            const int n_lo = (w_n << 4) + group_id;
            const int n_hi = n_lo + 8;

            for (int mb16 = 0; mb16 < n_m16; ++mb16) {
                const int m_off = mb16 << 4;
                const int m_cnt = min(16, sub_cnt - m_off);
                const int b0 = mb16 * 2;
                const int b1 = b0 + 1;
                if (w_k == 0) {
                    if (m0 < m_cnt)     { s_out[m0][n_lo] = d1_0[b0]; s_out[m0][n_hi] = d1_2[b0]; }
                    if (m1 < m_cnt)     { s_out[m1][n_lo] = d1_1[b0]; s_out[m1][n_hi] = d1_3[b0]; }
                    if (8 + m0 < m_cnt) { s_out[8 + m0][n_lo] = d1_0[b1]; s_out[8 + m0][n_hi] = d1_2[b1]; }
                    if (8 + m1 < m_cnt) { s_out[8 + m1][n_lo] = d1_1[b1]; s_out[8 + m1][n_hi] = d1_3[b1]; }
                }
                __syncthreads();
                if (w_k == 1) {
                    if (m0 < m_cnt)     { s_out[m0][n_lo] += d1_0[b0]; s_out[m0][n_hi] += d1_2[b0]; }
                    if (m1 < m_cnt)     { s_out[m1][n_lo] += d1_1[b0]; s_out[m1][n_hi] += d1_3[b0]; }
                    if (8 + m0 < m_cnt) { s_out[8 + m0][n_lo] += d1_0[b1]; s_out[8 + m0][n_hi] += d1_2[b1]; }
                    if (8 + m1 < m_cnt) { s_out[8 + m1][n_lo] += d1_1[b1]; s_out[8 + m1][n_hi] += d1_3[b1]; }
                }
                __syncthreads();
                if (warp < m_cnt) {
                    const float4 f = *reinterpret_cast<const float4*>(&s_out[warp][loc]);
                    float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
                    hf::wht128_warp_f32(v0, v1, v2, v3, lane);
                    float r0 = nemochonk_clamped_relu2(v0 * sf0, clamp_scale) * uf0;
                    float r1 = nemochonk_clamped_relu2(v1 * sf1, clamp_scale) * uf1;
                    float r2 = nemochonk_clamped_relu2(v2 * sf2, clamp_scale) * uf2;
                    float r3 = nemochonk_clamped_relu2(v3 * sf3, clamp_scale) * uf3;
                    hf::wht128_warp_f32(r0, r1, r2, r3, lane);
                    uint2 ov;
                    const half2 o0 = __floats2half2_rn(r0, r1);
                    const half2 o1 = __floats2half2_rn(r2, r3);
                    ov.x = *reinterpret_cast<const uint32_t*>(&o0);
                    ov.y = *reinterpret_cast<const uint32_t*>(&o1);
                    *reinterpret_cast<uint2*>(&s_a1[m_off + warp][loc]) = ov;
                }
                __syncthreads();
            }

            const int ks_w2 = nb << 3;
            const int ke_w2 = ks_w2 + 8;
#pragma unroll
            for (int ni = 0; ni < 3; ++ni) {
                run_w2_c(warp + ni * 16, ks_w2, ke_w2, d2_0[ni], d2_1[ni], d2_2[ni], d2_3[ni]);
            }
            if (nb + 1 < n_nb) __syncthreads();
        }

        if constexpr (!ATOMIC_Y) {
            __syncthreads();
            for (int mb8 = 0; mb8 < n_m8; ++mb8) {
                const int r0 = mb8 * 8 + m0;
                const int r1 = mb8 * 8 + m1;
                if (r0 < sub_cnt) {
                    float* dst_row = y_partial + static_cast<size_t>(base + r0) * static_cast<size_t>(L);
#pragma unroll
                    for (int ni = 0; ni < 3; ++ni) {
                        float* dst = dst_row + ((warp + ni * 16) << 4);
                        dst[group_id] = d2_0[ni][mb8]; dst[group_id + 8] = d2_2[ni][mb8];
                    }
                }
                if (r1 < sub_cnt) {
                    float* dst_row = y_partial + static_cast<size_t>(base + r1) * static_cast<size_t>(L);
#pragma unroll
                    for (int ni = 0; ni < 3; ++ni) {
                        float* dst = dst_row + ((warp + ni * 16) << 4);
                        dst[group_id] = d2_1[ni][mb8]; dst[group_id + 8] = d2_3[ni][mb8];
                    }
                }
            }
        } else {
            __syncthreads();
#pragma unroll
            for (int ni = 0; ni < 3; ++ni) {
                for (int sub_k = 0; sub_k < 2; ++sub_k) {
                    const int kb_y = ni * 2 + sub_k;
                    const int col_y = (kb_y << 7) + loc;
                    const uint2 sv = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w2_svh + col_y));
                    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
                    const float sf0 = __low2float(s0), sf1 = __high2float(s0), sf2 = __low2float(s1), sf3 = __high2float(s1);
                    const int n_lo = (w_n << 4) + group_id;
                    const int n_hi = n_lo + 8;
                    for (int mb16 = 0; mb16 < n_m16; ++mb16) {
                        const int m_off = mb16 << 4;
                        const int m_cnt = min(16, sub_cnt - m_off);
                        const int b0 = mb16 * 2;
                        const int b1 = b0 + 1;
                        if (w_k == sub_k) {
                            if (m0 < m_cnt)     { s_out[m0][n_lo] = d2_0[ni][b0]; s_out[m0][n_hi] = d2_2[ni][b0]; }
                            if (m1 < m_cnt)     { s_out[m1][n_lo] = d2_1[ni][b0]; s_out[m1][n_hi] = d2_3[ni][b0]; }
                            if (8 + m0 < m_cnt) { s_out[8 + m0][n_lo] = d2_0[ni][b1]; s_out[8 + m0][n_hi] = d2_2[ni][b1]; }
                            if (8 + m1 < m_cnt) { s_out[8 + m1][n_lo] = d2_1[ni][b1]; s_out[8 + m1][n_hi] = d2_3[ni][b1]; }
                        }
                        __syncthreads();
                        if (warp < m_cnt) {
                            const int pair_w = plan.uniq_pairs[u * EXL3_PF_FUSED_TILE_M + m_sub + m_off + warp];
                            const int tok = pair_w / K;
                            const float wt = topk_w[pair_w];
                            const float4 f = *reinterpret_cast<const float4*>(&s_out[warp][loc]);
                            float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
                            hf::wht128_warp_f32(v0, v1, v2, v3, lane);
                            float* dst = y_out_f32 + static_cast<size_t>(tok) * static_cast<size_t>(L) + col_y;
                            atomicAdd(dst + 0, v0 * sf0 * wt);
                            atomicAdd(dst + 1, v1 * sf1 * wt);
                            atomicAdd(dst + 2, v2 * sf2 * wt);
                            atomicAdd(dst + 3, v3 * sf3 * wt);
                        }
                        __syncthreads();
                    }
                }
            }
        }
#endif
        if constexpr (INPLACE_SX) {
            if (m_sub + m_sub_step < cnt) __syncthreads();
        }
    }
}

// BITS_MODE: 2 = 2b only, 3 = 3b only, 23 = {2b,3b} mixed (Aligned-REAM-448),
//            253 = {2.5b,3b} mixed (Core-v6), 0 = all {1..8, 15, 25, 35}b.
template <int BITS_MODE, bool NT, bool VARA2 = true>
__global__ __launch_bounds__(256)
void nemochonk_exl3_moe_w1_fused_m1_kernel(
    const float* __restrict__ x_f32,                 // [1, L]
    const int32_t* __restrict__ topk_ids,            // [K]
    const Exl3MoeExpertDev* __restrict__ experts,    // [E]
    half* __restrict__ a1_rot,                       // [K, FF]
    int L, int FF, int K, int E,
    float clamp_scale,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    extern __shared__ half s_x[]; // [L]
    __shared__ float s_out[128];

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const int nb   = blockIdx.x;  // 0 .. (FF >> 7) - 1
    const int pair = blockIdx.y;  // 0 .. K - 1
    if (pair >= K) return;

    const int e = topk_ids[pair];
    if (e < 0 || e >= E) return;
    const Exl3MoeExpertDev& ex = experts[e];
    if (!ex.w1_trellis || !ex.w1_suh || !ex.w1_svh || !ex.w2_suh) return;

    const int n_tiles  = FF >> 4;
    const int total_kt = L >> 4;
    const int nt       = (nb << 3) + warp;
    const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w1_trellis));

    // Prologue 2-bit weight prefetch BEFORE Step-A WHT-128 & __syncthreads()!
    // Prologue weight prefetch BEFORE Step-A WHT-128 & __syncthreads() (2b, 1.5b, 2.5b)!
    uint32_t pre_reg0 = 0u, pre_reg1 = 0u, pre_reg2 = 0u, pre_reg3 = 0u;
    if constexpr (BITS_MODE == 2 || BITS_MODE == 23 || BITS_MODE == 215 || BITS_MODE == 0) {
        if (BITS_MODE == 2 || ex.w1_bits == 2) {
            if constexpr (VARA2) {
                const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
                const uint32_t i_hi = (i_lo + 15u) & 15u;
                pre_reg0 = nc_exl3_ld_weight_global<NT>(trellis_u32 + static_cast<size_t>(nt) * 16ULL + i_lo);
                pre_reg1 = nc_exl3_ld_weight_global<NT>(trellis_u32 + static_cast<size_t>(nt) * 16ULL + i_hi);
            } else {
                const size_t kt_stride_2b = static_cast<size_t>(n_tiles) * 16ULL;
                const size_t lane_off_2b = ((lane >= 16) ? kt_stride_2b : 0ULL) + static_cast<size_t>(lane & 15);
                pre_reg0 = nc_exl3_ld_weight_global<NT>(trellis_u32 + static_cast<size_t>(nt) * 16ULL + lane_off_2b);
            }
        }
    }
    if constexpr (BITS_MODE == 15 || BITS_MODE == 215 || BITS_MODE == 0) {
        if (BITS_MODE == 15 || ex.w1_bits == 15) {
            const uint32_t p15 = nc_pack_bf15_meta(lane);
            const uint32_t* p15_wp = trellis_u32 + static_cast<size_t>(nt) * 12ULL;
            pre_reg0 = nc_exl3_ld_weight_global<NT>(p15_wp + (p15 & 31u));
            pre_reg1 = nc_exl3_ld_weight_global<NT>(p15_wp + ((p15 >> 5) & 31u));
        }
    }
    if constexpr (BITS_MODE == 253) {
        if (ex.w1_bits == 25) {
            const uint32_t p0 = hf::DqHalfLaneMeta<2>(lane).p0;
            const uint32_t* p25_wp = trellis_u32 + static_cast<size_t>(nt) * 20ULL;
            pre_reg0 = nc_exl3_ld_weight_global<NT>(p25_wp + (p0 & 31u));
            pre_reg1 = nc_exl3_ld_weight_global<NT>(p25_wp + ((p0 >> 5) & 31u));
            pre_reg2 = nc_exl3_ld_weight_global<NT>(p25_wp + ((p0 >> 15) & 31u));
            pre_reg3 = nc_exl3_ld_weight_global<NT>(p25_wp + ((p0 >> 20) & 31u));
        }
    }

    // Step A: Pre-rotate x_f32 with expert w1_suh + WHT-128 directly into LDS s_x[L]
    const int k_blks = L >> 7;
    for (int kb = warp; kb < k_blks; kb += 8) {
        const int col = (kb << 7) + (lane << 2);
        const float4 xf = *reinterpret_cast<const float4*>(x_f32 + col);
        const uint2 sv  = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w1_suh + col));
        const half2 s0  = *reinterpret_cast<const half2*>(&sv.x);
        const half2 s1  = *reinterpret_cast<const half2*>(&sv.y);
        float v0 = xf.x * __low2float(s0);
        float v1 = xf.y * __high2float(s0);
        float v2 = xf.z * __low2float(s1);
        float v3 = xf.w * __high2float(s1);
        hf::wht128_warp_f32(v0, v1, v2, v3, lane);
        uint2 ov;
        const half2 o0 = __floats2half2_rn(v0, v1);
        const half2 o1 = __floats2half2_rn(v2, v3);
        ov.x = *reinterpret_cast<const uint32_t*>(&o0);
        ov.y = *reinterpret_cast<const uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(s_x + col) = ov;
    }
    __syncthreads();

    // Step B: Single-pass EXL3 W1 GEMV over all L/16 k-tiles from LDS (zero partials!)
    const uint32_t* s_x_u32 = reinterpret_cast<const uint32_t*>(s_x);

    float acc0 = 0.0f, acc1 = 0.0f;
    if constexpr (BITS_MODE == 2) {
        nc_exl3_lds_tile_loop_m1<2, NT, true, VARA2>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1);
    } else if constexpr (BITS_MODE == 3) {
        nc_exl3_lds_tile_loop_m1<3, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1);
    } else if constexpr (BITS_MODE == 15) {
        nc_exl3_lds_tile_loop_m1<15, NT, true>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1);
    } else if constexpr (BITS_MODE == 23) {
        if (ex.w1_bits == 2) {
            nc_exl3_lds_tile_loop_m1<2, NT, true, VARA2>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1);
        } else if (ex.w1_bits == 3) {
            nc_exl3_lds_tile_loop_m1<3, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1);
        }
    } else if constexpr (BITS_MODE == 215) {
        if (ex.w1_bits == 2) {
            nc_exl3_lds_tile_loop_m1<2, NT, true, VARA2>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1);
        } else if (ex.w1_bits == 15) {
            nc_exl3_lds_tile_loop_m1<15, NT, true>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1);
        }
    } else if constexpr (BITS_MODE == 253) {
        if (ex.w1_bits == 25) {
            nc_exl3_lds_tile_loop_m1<25, NT, true>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1, pre_reg2, pre_reg3);
        } else if (ex.w1_bits == 3) {
            nc_exl3_lds_tile_loop_m1<3, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1);
        }
    } else {
        switch (ex.w1_bits) {
            case 1: nc_exl3_lds_tile_loop_m1<1, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 2: nc_exl3_lds_tile_loop_m1<2, NT, true, VARA2>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1); break;
            case 3: nc_exl3_lds_tile_loop_m1<3, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 4: nc_exl3_lds_tile_loop_m1<4, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 5: nc_exl3_lds_tile_loop_m1<5, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 6: nc_exl3_lds_tile_loop_m1<6, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 8: nc_exl3_lds_tile_loop_m1<8, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 15: nc_exl3_lds_tile_loop_m1<15, NT, true>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1); break;
            case 25: nc_exl3_lds_tile_loop_m1<25, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 35: nc_exl3_lds_tile_loop_m1<35, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            default: break;
        }
    }

    // Step C: Reduce 4 lanes per output row into s_out[128]
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);
    if ((lane & 3) == 0) {
        const int r = (warp << 4) + (lane >> 2);
        s_out[r]     = acc0;
        s_out[r + 8] = acc1;
    }
    __syncthreads();

    // Step D: Warp 0 runs WHT-128 + w1_svh + ClampedReLU2 + w2_suh + WHT-128 -> a1_rot
    if (warp == 0) {
        const int loc = lane << 2;
        const int col = (nb << 7) + loc;
        const float4 f = *reinterpret_cast<const float4*>(&s_out[loc]);
        float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
        hf::wht128_warp_f32(v0, v1, v2, v3, lane);

        const uint2 sv = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w1_svh + col));
        const uint2 du = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w2_suh + col));
        const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
        const half2 u0 = *reinterpret_cast<const half2*>(&du.x), u1 = *reinterpret_cast<const half2*>(&du.y);

        float d0 = nemochonk_clamped_relu2(v0 * __low2float(s0),  clamp_scale) * __low2float(u0);
        float d1 = nemochonk_clamped_relu2(v1 * __high2float(s0), clamp_scale) * __high2float(u0);
        float d2 = nemochonk_clamped_relu2(v2 * __low2float(s1),  clamp_scale) * __low2float(u1);
        float d3 = nemochonk_clamped_relu2(v3 * __high2float(s1), clamp_scale) * __high2float(u1);
        hf::wht128_warp_f32(d0, d1, d2, d3, lane);

        uint2 ov;
        const half2 o0 = __floats2half2_rn(d0, d1);
        const half2 o1 = __floats2half2_rn(d2, d3);
        ov.x = *reinterpret_cast<const uint32_t*>(&o0);
        ov.y = *reinterpret_cast<const uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(a1_rot + static_cast<size_t>(pair) * static_cast<size_t>(FF) + col) = ov;
    }
}

// W40-A1: 2-tile-per-warp (2n) LDS-backed single-token loop for W1 decode.
// Each warp owns two adjacent 16-row tiles (nt0, nt0 + 1), covering 128 contiguous bytes (1 full
// gfx1100 cache line) per k-tile just like w2_splitk_2n_kernel.
template <int K_BITS, bool NT, bool HAS_PRE = false, bool VARA2 = true>
__device__ __forceinline__ void nc_exl3_lds_tile_loop_m1_2n(
    const uint32_t* __restrict__ trellis_u32,
    const uint32_t* __restrict__ s_x_u32,
    int n_tiles,
    int nt0,
    int total_kt,
    int lane,
    float& acc0_0, float& acc1_0,
    float& acc0_1, float& acc1_1,
    uint32_t pre_reg0 = 0u,
    uint32_t pre_reg1 = 0u,
    uint32_t pre_reg2 = 0u,
    uint32_t pre_reg3 = 0u)
{
    constexpr int TILE_U32 = hf::exl3_tile_u32(K_BITS);
    const size_t kt_stride = static_cast<size_t>(n_tiles) * static_cast<size_t>(TILE_U32);
    const uint32_t* wp0 = trellis_u32 + static_cast<size_t>(nt0) * static_cast<size_t>(TILE_U32);
    const uint32_t* xp = s_x_u32 + (lane & 3);

    if constexpr (K_BITS == 2) {
        const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
        const uint32_t i_hi = (i_lo + 15u) & 15u;
        const uint32_t sh   = (lane & 1) ? 0u : 16u;
        if constexpr (VARA2) {
            auto consume_2n = [&](uint32_t lo0, uint32_t hi0, uint32_t lo1, uint32_t hi1) {
                const uint32_t x0 = xp[0];
                const uint32_t x1 = xp[4];
                xp += 8;
                uint32_t a0, a1, a2, a3;
                nc_dq8_2bit_from_words(lo0, hi0, sh, a0, a1, a2, a3);
                acc0_0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_0));
                acc1_0 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_0));
                nc_dq8_2bit_from_words(lo1, hi1, sh, a0, a1, a2, a3);
                acc0_1 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_1));
                acc1_1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_1));
            };
            if (total_kt >= 2) {
                const uint32_t* wp1 = wp0 + TILE_U32;
                uint32_t lo0_0 = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp0 + i_lo);
                uint32_t hi0_0 = HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp0 + i_hi);
                uint32_t lo1_0 = HAS_PRE ? pre_reg2 : nc_exl3_ld_weight_global<NT>(wp1 + i_lo);
                uint32_t hi1_0 = HAS_PRE ? pre_reg3 : nc_exl3_ld_weight_global<NT>(wp1 + i_hi);
                wp0 += kt_stride; wp1 = wp0 + TILE_U32;
                uint32_t lo0_1 = nc_exl3_ld_weight_global<NT>(wp0 + i_lo);
                uint32_t hi0_1 = nc_exl3_ld_weight_global<NT>(wp0 + i_hi);
                uint32_t lo1_1 = nc_exl3_ld_weight_global<NT>(wp1 + i_lo);
                uint32_t hi1_1 = nc_exl3_ld_weight_global<NT>(wp1 + i_hi);
                wp0 += kt_stride;
                for (int kt = 0; kt + 2 < total_kt; ++kt) {
                    const uint32_t* np1 = wp0 + TILE_U32;
                    const uint32_t nlo0 = nc_exl3_ld_weight_global<NT>(wp0 + i_lo);
                    const uint32_t nhi0 = nc_exl3_ld_weight_global<NT>(wp0 + i_hi);
                    const uint32_t nlo1 = nc_exl3_ld_weight_global<NT>(np1 + i_lo);
                    const uint32_t nhi1 = nc_exl3_ld_weight_global<NT>(np1 + i_hi);
                    wp0 += kt_stride;
                    consume_2n(lo0_0, hi0_0, lo1_0, hi1_0);
                    lo0_0 = lo0_1; hi0_0 = hi0_1; lo1_0 = lo1_1; hi1_0 = hi1_1;
                    lo0_1 = nlo0;  hi0_1 = nhi0;  lo1_1 = nlo1;  hi1_1 = nhi1;
                }
                consume_2n(lo0_0, hi0_0, lo1_0, hi1_0);
                consume_2n(lo0_1, hi0_1, lo1_1, hi1_1);
            } else if (total_kt == 1) {
                const uint32_t* wp1 = wp0 + TILE_U32;
                consume_2n(HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp0 + i_lo),
                           HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp0 + i_hi),
                           HAS_PRE ? pre_reg2 : nc_exl3_ld_weight_global<NT>(wp1 + i_lo),
                           HAS_PRE ? pre_reg3 : nc_exl3_ld_weight_global<NT>(wp1 + i_hi));
            }
            return;
        }
        (void)pre_reg1; (void)pre_reg2; (void)pre_reg3;
        auto consume_pair_2n = [&](uint32_t reg_val) {
            const uint32_t x0 = xp[0];
            const uint32_t x1 = xp[4];
            xp += 8;
            uint32_t a0, a1, a2, a3;
            nc_dq8_2bit_from_pair<0>(reg_val, i_lo, i_hi, sh, a0, a1, a2, a3);
            acc0_0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_0));
            acc1_0 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_0));
            nc_dq8_2bit_from_pair<1>(reg_val, i_lo, i_hi, sh, a0, a1, a2, a3);
            acc0_1 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_1));
            acc1_1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_1));
        };
        if (total_kt >= 2) {
            uint32_t reg0 = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp0 + lane); wp0 += kt_stride;
            uint32_t reg1 = nc_exl3_ld_weight_global<NT>(wp0 + lane); wp0 += kt_stride;
            for (int kt = 0; kt + 2 < total_kt; ++kt) {
                const uint32_t reg2 = nc_exl3_ld_weight_global<NT>(wp0 + lane);
                wp0 += kt_stride;
                consume_pair_2n(reg0);
                reg0 = reg1; reg1 = reg2;
            }
            consume_pair_2n(reg0);
            consume_pair_2n(reg1);
        } else if (total_kt == 1) {
            consume_pair_2n(HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp0 + lane));
        }
        return;
    }

    if constexpr (K_BITS == 15) {
        const uint32_t p15 = nc_pack_bf15_meta(lane);
        const uint32_t off0 = p15 & 31u;
        const uint32_t off1 = (p15 >> 5) & 31u;
        const uint32_t sh   = (p15 >> 10) & 31u;
        auto consume_15_2n = [&](uint32_t r0_0, uint32_t r1_0, uint32_t r0_1, uint32_t r1_1) {
            const uint32_t x0 = xp[0];
            const uint32_t x1 = xp[4];
            xp += 8;
            uint32_t a0, a1, a2, a3;
            nc_dq8_15bit_from_2u32(r0_0, r1_0, sh, a0, a1, a2, a3);
            acc0_0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_0));
            acc1_0 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_0));
            nc_dq8_15bit_from_2u32(r0_1, r1_1, sh, a0, a1, a2, a3);
            acc0_1 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_1));
            acc1_1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_1));
        };
        if (total_kt >= 3) {
            const uint32_t* wp1 = wp0 + TILE_U32;
            uint32_t u0_0 = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp0 + off0);
            uint32_t u1_0 = HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp0 + off1);
            uint32_t u0_1 = HAS_PRE ? pre_reg2 : nc_exl3_ld_weight_global<NT>(wp1 + off0);
            uint32_t u1_1 = HAS_PRE ? pre_reg3 : nc_exl3_ld_weight_global<NT>(wp1 + off1);
            wp0 += kt_stride; wp1 = wp0 + TILE_U32;
            uint32_t v0_0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
            uint32_t v1_0 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
            uint32_t v0_1 = nc_exl3_ld_weight_global<NT>(wp1 + off0);
            uint32_t v1_1 = nc_exl3_ld_weight_global<NT>(wp1 + off1);
            wp0 += kt_stride; wp1 = wp0 + TILE_U32;
            uint32_t w0_0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
            uint32_t w1_0 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
            uint32_t w0_1 = nc_exl3_ld_weight_global<NT>(wp1 + off0);
            uint32_t w1_1 = nc_exl3_ld_weight_global<NT>(wp1 + off1);
            wp0 += kt_stride;
            for (int kt = 0; kt + 3 < total_kt; ++kt) {
                const uint32_t* np1 = wp0 + TILE_U32;
                const uint32_t nu0_0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
                const uint32_t nu1_0 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
                const uint32_t nu0_1 = nc_exl3_ld_weight_global<NT>(np1 + off0);
                const uint32_t nu1_1 = nc_exl3_ld_weight_global<NT>(np1 + off1);
                wp0 += kt_stride;
                consume_15_2n(u0_0, u1_0, u0_1, u1_1);
                u0_0 = v0_0; u1_0 = v1_0; u0_1 = v0_1; u1_1 = v1_1;
                v0_0 = w0_0; v1_0 = w1_0; v0_1 = w0_1; v1_1 = w1_1;
                w0_0 = nu0_0; w1_0 = nu1_0; w0_1 = nu0_1; w1_1 = nu1_1;
            }
            consume_15_2n(u0_0, u1_0, u0_1, u1_1);
            consume_15_2n(v0_0, v1_0, v0_1, v1_1);
            consume_15_2n(w0_0, w1_0, w0_1, w1_1);
        } else if (total_kt == 2) {
            const uint32_t* wp1 = wp0 + TILE_U32;
            uint32_t u0_0 = HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp0 + off0);
            uint32_t u1_0 = HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp0 + off1);
            uint32_t u0_1 = HAS_PRE ? pre_reg2 : nc_exl3_ld_weight_global<NT>(wp1 + off0);
            uint32_t u1_1 = HAS_PRE ? pre_reg3 : nc_exl3_ld_weight_global<NT>(wp1 + off1);
            wp0 += kt_stride; wp1 = wp0 + TILE_U32;
            uint32_t v0_0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
            uint32_t v1_0 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
            uint32_t v0_1 = nc_exl3_ld_weight_global<NT>(wp1 + off0);
            uint32_t v1_1 = nc_exl3_ld_weight_global<NT>(wp1 + off1);
            consume_15_2n(u0_0, u1_0, u0_1, u1_1);
            consume_15_2n(v0_0, v1_0, v0_1, v1_1);
        } else if (total_kt == 1) {
            const uint32_t* wp1 = wp0 + TILE_U32;
            consume_15_2n(HAS_PRE ? pre_reg0 : nc_exl3_ld_weight_global<NT>(wp0 + off0),
                          HAS_PRE ? pre_reg1 : nc_exl3_ld_weight_global<NT>(wp0 + off1),
                          HAS_PRE ? pre_reg2 : nc_exl3_ld_weight_global<NT>(wp1 + off0),
                          HAS_PRE ? pre_reg3 : nc_exl3_ld_weight_global<NT>(wp1 + off1));
        }
        return;
    }

    (void)pre_reg0; (void)pre_reg1; (void)pre_reg2; (void)pre_reg3;
    const hf::Dq5LaneMeta m5(lane);
    const hf::Dq6LaneMeta m6(lane);
    for (int kt = 0; kt < total_kt; ++kt) {
        const uint32_t x0 = xp[0];
        const uint32_t x1 = xp[4];
        xp += 8;
        uint32_t a0, a1, a2, a3;
        hf::dq8_mul1_bits_mma_a<K_BITS, NT>(wp0, lane, m5, m6, a0, a1, a2, a3);
        acc0_0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_0));
        acc1_0 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_0));
        hf::dq8_mul1_bits_mma_a<K_BITS, NT>(wp0 + TILE_U32, lane, m5, m6, a0, a1, a2, a3);
        acc0_1 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_1));
        acc1_1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_1));
        wp0 += kt_stride;
    }
}

template <int BITS_MODE, bool NT, bool VARA2 = true>
__global__ __launch_bounds__(128)
void nemochonk_exl3_moe_w1_fused_m1_2n_kernel(
    const float* __restrict__ x_f32,                 // [1, L]
    const int32_t* __restrict__ topk_ids,            // [K]
    const Exl3MoeExpertDev* __restrict__ experts,    // [E]
    half* __restrict__ a1_rot,                       // [K, FF]
    int L, int FF, int K, int E,
    float clamp_scale,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    extern __shared__ half s_x[]; // [L]
    __shared__ float s_out[128];

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31
    const int nb   = blockIdx.x;  // 0 .. (FF >> 7) - 1
    const int pair = blockIdx.y;  // 0 .. K - 1
    if (pair >= K) return;

    const int e = topk_ids[pair];
    if (e < 0 || e >= E) return;
    const Exl3MoeExpertDev& ex = experts[e];
    if (!ex.w1_trellis || !ex.w1_suh || !ex.w1_svh || !ex.w2_suh) return;

    const int n_tiles  = FF >> 4;
    const int total_kt = L >> 4;
    const int nt0      = (nb << 3) + (warp << 1);
    const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w1_trellis));

    uint32_t pre_reg0 = 0u, pre_reg1 = 0u, pre_reg2 = 0u, pre_reg3 = 0u;
    if constexpr (BITS_MODE == 2 || BITS_MODE == 23 || BITS_MODE == 215 || BITS_MODE == 0) {
        if (BITS_MODE == 2 || ex.w1_bits == 2) {
            const uint32_t* wp0 = trellis_u32 + static_cast<size_t>(nt0) * 16ULL;
            if constexpr (VARA2) {
                const uint32_t* wp1 = wp0 + 16ULL;
                const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
                const uint32_t i_hi = (i_lo + 15u) & 15u;
                pre_reg0 = nc_exl3_ld_weight_global<NT>(wp0 + i_lo);
                pre_reg1 = nc_exl3_ld_weight_global<NT>(wp0 + i_hi);
                pre_reg2 = nc_exl3_ld_weight_global<NT>(wp1 + i_lo);
                pre_reg3 = nc_exl3_ld_weight_global<NT>(wp1 + i_hi);
            } else {
                pre_reg0 = nc_exl3_ld_weight_global<NT>(wp0 + lane);
            }
        }
    }
    if constexpr (BITS_MODE == 15 || BITS_MODE == 215 || BITS_MODE == 0) {
        if (BITS_MODE == 15 || ex.w1_bits == 15) {
            const uint32_t p15 = nc_pack_bf15_meta(lane);
            const uint32_t off0 = p15 & 31u;
            const uint32_t off1 = (p15 >> 5) & 31u;
            const uint32_t* wp0 = trellis_u32 + static_cast<size_t>(nt0) * 12ULL;
            const uint32_t* wp1 = wp0 + 12ULL;
            pre_reg0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
            pre_reg1 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
            pre_reg2 = nc_exl3_ld_weight_global<NT>(wp1 + off0);
            pre_reg3 = nc_exl3_ld_weight_global<NT>(wp1 + off1);
        }
    }

    // Step A: Pre-rotate x_f32 with expert w1_suh + WHT-128 into LDS s_x[L] (4 warps)
    const int k_blks = L >> 7;
    for (int kb = warp; kb < k_blks; kb += 4) {
        const int col = (kb << 7) + (lane << 2);
        const float4 xf = *reinterpret_cast<const float4*>(x_f32 + col);
        const uint2 sv  = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w1_suh + col));
        const half2 s0  = *reinterpret_cast<const half2*>(&sv.x);
        const half2 s1  = *reinterpret_cast<const half2*>(&sv.y);
        float v0 = xf.x * __low2float(s0);
        float v1 = xf.y * __high2float(s0);
        float v2 = xf.z * __low2float(s1);
        float v3 = xf.w * __high2float(s1);
        hf::wht128_warp_f32(v0, v1, v2, v3, lane);
        uint2 ov;
        const half2 o0 = __floats2half2_rn(v0, v1);
        const half2 o1 = __floats2half2_rn(v2, v3);
        ov.x = *reinterpret_cast<const uint32_t*>(&o0);
        ov.y = *reinterpret_cast<const uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(s_x + col) = ov;
    }
    __syncthreads();

    const uint32_t* s_x_u32 = reinterpret_cast<const uint32_t*>(s_x);
    float acc0_0 = 0.0f, acc1_0 = 0.0f, acc0_1 = 0.0f, acc1_1 = 0.0f;
    auto run_b = [&]<int B>() {
        constexpr bool USE_PRE = (B == 2 || B == 15);
        nc_exl3_lds_tile_loop_m1_2n<B, NT, USE_PRE, VARA2>(
            trellis_u32, s_x_u32, n_tiles, nt0, total_kt, lane,
            acc0_0, acc1_0, acc0_1, acc1_1, pre_reg0, pre_reg1, pre_reg2, pre_reg3);
    };
    if constexpr (BITS_MODE == 2)      run_b.template operator()<2>();
    else if constexpr (BITS_MODE == 3) run_b.template operator()<3>();
    else if constexpr (BITS_MODE == 15) run_b.template operator()<15>();
    else if constexpr (BITS_MODE == 23) {
        if (ex.w1_bits == 2)      run_b.template operator()<2>();
        else if (ex.w1_bits == 3) run_b.template operator()<3>();
    } else if constexpr (BITS_MODE == 215) {
        if (ex.w1_bits == 2)       run_b.template operator()<2>();
        else if (ex.w1_bits == 15) run_b.template operator()<15>();
    } else if constexpr (BITS_MODE == 253) {
        if (ex.w1_bits == 25)     run_b.template operator()<25>();
        else if (ex.w1_bits == 3) run_b.template operator()<3>();
    } else {
        switch (ex.w1_bits) {
            case 1: run_b.template operator()<1>(); break;
            case 2: run_b.template operator()<2>(); break;
            case 3: run_b.template operator()<3>(); break;
            case 4: run_b.template operator()<4>(); break;
            case 5: run_b.template operator()<5>(); break;
            case 6: run_b.template operator()<6>(); break;
            case 8: run_b.template operator()<8>(); break;
            case 15: run_b.template operator()<15>(); break;
            case 25: run_b.template operator()<25>(); break;
            case 35: run_b.template operator()<35>(); break;
            default: break;
        }
    }

    acc0_0 += __shfl_xor_sync(0xFFFFFFFFu, acc0_0, 1); acc0_0 += __shfl_xor_sync(0xFFFFFFFFu, acc0_0, 2);
    acc1_0 += __shfl_xor_sync(0xFFFFFFFFu, acc1_0, 1); acc1_0 += __shfl_xor_sync(0xFFFFFFFFu, acc1_0, 2);
    acc0_1 += __shfl_xor_sync(0xFFFFFFFFu, acc0_1, 1); acc0_1 += __shfl_xor_sync(0xFFFFFFFFu, acc0_1, 2);
    acc1_1 += __shfl_xor_sync(0xFFFFFFFFu, acc1_1, 1); acc1_1 += __shfl_xor_sync(0xFFFFFFFFu, acc1_1, 2);
    if ((lane & 3) == 0) {
        const int r = (warp << 5) + (lane >> 2);
        s_out[r]      = acc0_0;
        s_out[r + 8]  = acc1_0;
        s_out[r + 16] = acc0_1;
        s_out[r + 24] = acc1_1;
    }
    __syncthreads();

    if (warp == 0) {
        const int loc = lane << 2;
        const int col = (nb << 7) + loc;
        const float4 f = *reinterpret_cast<const float4*>(&s_out[loc]);
        float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
        hf::wht128_warp_f32(v0, v1, v2, v3, lane);

        const uint2 sv = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w1_svh + col));
        const uint2 du = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w2_suh + col));
        const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
        const half2 u0 = *reinterpret_cast<const half2*>(&du.x), u1 = *reinterpret_cast<const half2*>(&du.y);

        float d0 = nemochonk_clamped_relu2(v0 * __low2float(s0),  clamp_scale) * __low2float(u0);
        float d1 = nemochonk_clamped_relu2(v1 * __high2float(s0), clamp_scale) * __high2float(u0);
        float d2 = nemochonk_clamped_relu2(v2 * __low2float(s1),  clamp_scale) * __low2float(u1);
        float d3 = nemochonk_clamped_relu2(v3 * __high2float(s1), clamp_scale) * __high2float(u1);
        hf::wht128_warp_f32(d0, d1, d2, d3, lane);

        uint2 ov;
        const half2 o0 = __floats2half2_rn(d0, d1);
        const half2 o1 = __floats2half2_rn(d2, d3);
        ov.x = *reinterpret_cast<const uint32_t*>(&o0);
        ov.y = *reinterpret_cast<const uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(a1_rot + static_cast<size_t>(pair) * static_cast<size_t>(FF) + col) = ov;
    }
}

template <int BITS_MODE, bool NT, bool VARA2 = true, bool USE_PREROT = false>
__global__ __launch_bounds__(128)
void nemochonk_exl3_moe_w1_fused_uniq1_2n_kernel(
    const float* __restrict__ x_f32,                 // [M, L]
    const int32_t* __restrict__ num_uniq1,           // [1]
    const int32_t* __restrict__ uniq1_e,             // [total_pairs]
    const int32_t* __restrict__ uniq1_pair,          // [total_pairs]
    const Exl3MoeExpertDev* __restrict__ experts,    // [E]
    half* __restrict__ a1_rot,                       // [M * K, FF]
    int L, int FF, int K, int E,
    float clamp_scale,
    const half* __restrict__ x_rot_pairs = nullptr,  // [total_pairs, L] when USE_PREROT=true
    bool persistent = false)
{
    extern __shared__ half s_x[]; // [L]
    __shared__ float s_out[128];

    const int n_u  = *num_uniq1;
    const int n_nb = FF >> 7;
    if (n_u <= 0 || n_nb <= 0) return;

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31
    const int n_tiles  = FF >> 4;
    const int total_kt = L >> 4;

    const int total_tiles = persistent ? (n_u * n_nb) : 1;
    const int start_tile  = persistent ? static_cast<int>(blockIdx.x) : 0;
    const int step_tile   = persistent ? static_cast<int>(gridDim.x) : 1;
    for (int tile = start_tile; tile < total_tiles; tile += step_tile) {
        const int u  = persistent ? (tile / n_nb) : static_cast<int>(blockIdx.y);
        const int nb = persistent ? (tile - u * n_nb) : static_cast<int>(blockIdx.x);
        if (!persistent && u >= n_u) return;

        const int e    = uniq1_e[u];
        const int pair = uniq1_pair[u];
        if (e < 0 || e >= E) continue;
        const Exl3MoeExpertDev& ex = experts[e];
        if (!ex.w1_trellis || !ex.w1_suh || !ex.w1_svh || !ex.w2_suh) continue;

        const int nt0 = (nb << 3) + (warp << 1);
        const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w1_trellis));

        uint32_t pre_reg0 = 0u, pre_reg1 = 0u, pre_reg2 = 0u, pre_reg3 = 0u;
        if constexpr (BITS_MODE == 2 || BITS_MODE == 23 || BITS_MODE == 215 || BITS_MODE == 0) {
            if (BITS_MODE == 2 || ex.w1_bits == 2) {
                const uint32_t* wp0 = trellis_u32 + static_cast<size_t>(nt0) * 16ULL;
                if constexpr (VARA2) {
                    const uint32_t* wp1 = wp0 + 16ULL;
                    const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
                    const uint32_t i_hi = (i_lo + 15u) & 15u;
                    pre_reg0 = nc_exl3_ld_weight_global<NT>(wp0 + i_lo);
                    pre_reg1 = nc_exl3_ld_weight_global<NT>(wp0 + i_hi);
                    pre_reg2 = nc_exl3_ld_weight_global<NT>(wp1 + i_lo);
                    pre_reg3 = nc_exl3_ld_weight_global<NT>(wp1 + i_hi);
                } else {
                    pre_reg0 = nc_exl3_ld_weight_global<NT>(wp0 + lane);
                }
            }
        }
        if constexpr (BITS_MODE == 15 || BITS_MODE == 215 || BITS_MODE == 0) {
            if (BITS_MODE == 15 || ex.w1_bits == 15) {
                const uint32_t p15 = nc_pack_bf15_meta(lane);
                const uint32_t off0 = p15 & 31u;
                const uint32_t off1 = (p15 >> 5) & 31u;
                const uint32_t* wp0 = trellis_u32 + static_cast<size_t>(nt0) * 12ULL;
                const uint32_t* wp1 = wp0 + 12ULL;
                pre_reg0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
                pre_reg1 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
                pre_reg2 = nc_exl3_ld_weight_global<NT>(wp1 + off0);
                pre_reg3 = nc_exl3_ld_weight_global<NT>(wp1 + off1);
            }
        }

        const int k_blks = L >> 7;
        if constexpr (USE_PREROT) {
            const uint2* src_u2 = reinterpret_cast<const uint2*>(x_rot_pairs + static_cast<size_t>(pair) * static_cast<size_t>(L));
            uint2* dst_u2 = reinterpret_cast<uint2*>(s_x);
            for (int kb = warp; kb < k_blks; kb += 4) {
                const int col_u2 = (kb << 5) + lane;
                dst_u2[col_u2] = __ldg(src_u2 + col_u2);
            }
        } else {
            const int tok = pair / K;
            const float* x_row = x_f32 + static_cast<size_t>(tok) * static_cast<size_t>(L);
            for (int kb = warp; kb < k_blks; kb += 4) {
                const int col = (kb << 7) + (lane << 2);
                const float4 xf = *reinterpret_cast<const float4*>(x_row + col);
                const uint2 sv  = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w1_suh + col));
                const half2 s0  = *reinterpret_cast<const half2*>(&sv.x);
                const half2 s1  = *reinterpret_cast<const half2*>(&sv.y);
                float v0 = xf.x * __low2float(s0);
                float v1 = xf.y * __high2float(s0);
                float v2 = xf.z * __low2float(s1);
                float v3 = xf.w * __high2float(s1);
                hf::wht128_warp_f32(v0, v1, v2, v3, lane);
                uint2 ov;
                const half2 o0 = __floats2half2_rn(v0, v1);
                const half2 o1 = __floats2half2_rn(v2, v3);
                ov.x = *reinterpret_cast<const uint32_t*>(&o0);
                ov.y = *reinterpret_cast<const uint32_t*>(&o1);
                *reinterpret_cast<uint2*>(s_x + col) = ov;
            }
        }
        __syncthreads();

        const uint32_t* s_x_u32 = reinterpret_cast<const uint32_t*>(s_x);
        float acc0_0 = 0.0f, acc1_0 = 0.0f, acc0_1 = 0.0f, acc1_1 = 0.0f;
        auto run_b = [&]<int B>() {
            constexpr bool USE_PRE = (B == 2 || B == 15);
            nc_exl3_lds_tile_loop_m1_2n<B, NT, USE_PRE, VARA2>(
                trellis_u32, s_x_u32, n_tiles, nt0, total_kt, lane,
                acc0_0, acc1_0, acc0_1, acc1_1, pre_reg0, pre_reg1, pre_reg2, pre_reg3);
        };
        if constexpr (BITS_MODE == 2)      run_b.template operator()<2>();
        else if constexpr (BITS_MODE == 3) run_b.template operator()<3>();
        else if constexpr (BITS_MODE == 15) run_b.template operator()<15>();
        else if constexpr (BITS_MODE == 23) {
            if (ex.w1_bits == 2)      run_b.template operator()<2>();
            else if (ex.w1_bits == 3) run_b.template operator()<3>();
        } else if constexpr (BITS_MODE == 215) {
            if (ex.w1_bits == 2)       run_b.template operator()<2>();
            else if (ex.w1_bits == 15) run_b.template operator()<15>();
        } else if constexpr (BITS_MODE == 253) {
            if (ex.w1_bits == 25)     run_b.template operator()<25>();
            else if (ex.w1_bits == 3) run_b.template operator()<3>();
        } else {
            switch (ex.w1_bits) {
                case 1: run_b.template operator()<1>(); break;
                case 2: run_b.template operator()<2>(); break;
                case 3: run_b.template operator()<3>(); break;
                case 4: run_b.template operator()<4>(); break;
                case 5: run_b.template operator()<5>(); break;
                case 6: run_b.template operator()<6>(); break;
                case 8: run_b.template operator()<8>(); break;
                case 15: run_b.template operator()<15>(); break;
                case 25: run_b.template operator()<25>(); break;
                case 35: run_b.template operator()<35>(); break;
                default: break;
            }
        }

        acc0_0 += __shfl_xor_sync(0xFFFFFFFFu, acc0_0, 1); acc0_0 += __shfl_xor_sync(0xFFFFFFFFu, acc0_0, 2);
        acc1_0 += __shfl_xor_sync(0xFFFFFFFFu, acc1_0, 1); acc1_0 += __shfl_xor_sync(0xFFFFFFFFu, acc1_0, 2);
        acc0_1 += __shfl_xor_sync(0xFFFFFFFFu, acc0_1, 1); acc0_1 += __shfl_xor_sync(0xFFFFFFFFu, acc0_1, 2);
        acc1_1 += __shfl_xor_sync(0xFFFFFFFFu, acc1_1, 1); acc1_1 += __shfl_xor_sync(0xFFFFFFFFu, acc1_1, 2);
        if ((lane & 3) == 0) {
            const int r = (warp << 5) + (lane >> 2);
            s_out[r]      = acc0_0;
            s_out[r + 8]  = acc1_0;
            s_out[r + 16] = acc0_1;
            s_out[r + 24] = acc1_1;
        }
        __syncthreads();

        if (warp == 0) {
            const int loc = lane << 2;
            const int col = (nb << 7) + loc;
            const float4 f = *reinterpret_cast<const float4*>(&s_out[loc]);
            float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
            hf::wht128_warp_f32(v0, v1, v2, v3, lane);

            const uint2 sv = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w1_svh + col));
            const uint2 du = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w2_suh + col));
            const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
            const half2 u0 = *reinterpret_cast<const half2*>(&du.x), u1 = *reinterpret_cast<const half2*>(&du.y);

            float d0 = nemochonk_clamped_relu2(v0 * __low2float(s0),  clamp_scale) * __low2float(u0);
            float d1 = nemochonk_clamped_relu2(v1 * __high2float(s0), clamp_scale) * __high2float(u0);
            float d2 = nemochonk_clamped_relu2(v2 * __low2float(s1),  clamp_scale) * __low2float(u1);
            float d3 = nemochonk_clamped_relu2(v3 * __high2float(s1), clamp_scale) * __high2float(u1);
            hf::wht128_warp_f32(d0, d1, d2, d3, lane);

            uint2 ov;
            const half2 o0 = __floats2half2_rn(d0, d1);
            const half2 o1 = __floats2half2_rn(d2, d3);
            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
            *reinterpret_cast<uint2*>(a1_rot + static_cast<size_t>(pair) * static_cast<size_t>(FF) + col) = ov;
        }
        if (persistent && tile + step_tile < total_tiles) {
            __syncthreads();
        }
    }
}

// Two-bucket cnt==1 W1 Kernel for M=2..8 verify: runs ONLY <MAX_M=1> (1.5 KiB s_x, s_out[128], 2-deep 2b prefetch, min VGPRs!).
template <int BITS_MODE, bool NT, bool VARA2 = true, bool USE_PREROT = false>
__global__ __launch_bounds__(256)
void nemochonk_exl3_moe_w1_fused_uniq1_kernel(
    const float* __restrict__ x_f32,                 // [M, L]
    const int32_t* __restrict__ num_uniq1,           // [1]
    const int32_t* __restrict__ uniq1_e,             // [total_pairs]
    const int32_t* __restrict__ uniq1_pair,          // [total_pairs]
    const Exl3MoeExpertDev* __restrict__ experts,    // [E]
    half* __restrict__ a1_rot,                       // [M * K, FF]
    int L, int FF, int K, int E,
    float clamp_scale,
    const half* __restrict__ x_rot_pairs = nullptr,  // [total_pairs, L] when USE_PREROT=true
    bool persistent = false)
{
    extern __shared__ half s_x[]; // [L]
    __shared__ float s_out[128];

    const int n_u  = *num_uniq1;
    const int n_nb = FF >> 7;
    if (n_u <= 0 || n_nb <= 0) return;

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const int n_tiles  = FF >> 4;
    const int total_kt = L >> 4;

    const int total_tiles = persistent ? (n_u * n_nb) : 1;
    const int start_tile  = persistent ? static_cast<int>(blockIdx.x) : 0;
    const int step_tile   = persistent ? static_cast<int>(gridDim.x) : 1;
    for (int tile = start_tile; tile < total_tiles; tile += step_tile) {
        const int u  = persistent ? (tile / n_nb) : static_cast<int>(blockIdx.y);
        const int nb = persistent ? (tile - u * n_nb) : static_cast<int>(blockIdx.x);
        if (!persistent && u >= n_u) return;

        const int e    = uniq1_e[u];
        const int pair = uniq1_pair[u];
        if (e < 0 || e >= E) continue;
        const Exl3MoeExpertDev& ex = experts[e];
        if (!ex.w1_trellis || !ex.w1_suh || !ex.w1_svh || !ex.w2_suh) continue;

        const int nt = (nb << 3) + warp;
        const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w1_trellis));

    // Prologue weight prefetch BEFORE Step-A WHT-128 & __syncthreads() (2b, 1.5b, 2.5b)!
    uint32_t pre_reg0 = 0u, pre_reg1 = 0u, pre_reg2 = 0u, pre_reg3 = 0u;
    if constexpr (BITS_MODE == 2 || BITS_MODE == 23 || BITS_MODE == 215 || BITS_MODE == 0) {
        if (BITS_MODE == 2 || ex.w1_bits == 2) {
            if constexpr (VARA2) {
                const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
                const uint32_t i_hi = (i_lo + 15u) & 15u;
                pre_reg0 = nc_exl3_ld_weight_global<NT>(trellis_u32 + static_cast<size_t>(nt) * 16ULL + i_lo);
                pre_reg1 = nc_exl3_ld_weight_global<NT>(trellis_u32 + static_cast<size_t>(nt) * 16ULL + i_hi);
            } else {
                const size_t kt_stride_2b = static_cast<size_t>(n_tiles) * 16ULL;
                const size_t lane_off_2b = ((lane >= 16) ? kt_stride_2b : 0ULL) + static_cast<size_t>(lane & 15);
                pre_reg0 = nc_exl3_ld_weight_global<NT>(trellis_u32 + static_cast<size_t>(nt) * 16ULL + lane_off_2b);
            }
        }
    }
    if constexpr (BITS_MODE == 15 || BITS_MODE == 215 || BITS_MODE == 0) {
        if (BITS_MODE == 15 || ex.w1_bits == 15) {
            const uint32_t p15 = nc_pack_bf15_meta(lane);
            const uint32_t* p15_wp = trellis_u32 + static_cast<size_t>(nt) * 12ULL;
            pre_reg0 = nc_exl3_ld_weight_global<NT>(p15_wp + (p15 & 31u));
            pre_reg1 = nc_exl3_ld_weight_global<NT>(p15_wp + ((p15 >> 5) & 31u));
        }
    }
    if constexpr (BITS_MODE == 253) {
        if (ex.w1_bits == 25) {
            const uint32_t p0 = hf::DqHalfLaneMeta<2>(lane).p0;
            const uint32_t* p25_wp = trellis_u32 + static_cast<size_t>(nt) * 20ULL;
            pre_reg0 = nc_exl3_ld_weight_global<NT>(p25_wp + (p0 & 31u));
            pre_reg1 = nc_exl3_ld_weight_global<NT>(p25_wp + ((p0 >> 5) & 31u));
            pre_reg2 = nc_exl3_ld_weight_global<NT>(p25_wp + ((p0 >> 15) & 31u));
            pre_reg3 = nc_exl3_ld_weight_global<NT>(p25_wp + ((p0 >> 20) & 31u));
        }
    }

    const int k_blks = L >> 7;
    if constexpr (USE_PREROT) {
        const uint2* src_u2 = reinterpret_cast<const uint2*>(x_rot_pairs + static_cast<size_t>(pair) * static_cast<size_t>(L));
        uint2* dst_u2 = reinterpret_cast<uint2*>(s_x);
        for (int kb = warp; kb < k_blks; kb += 8) {
            const int col_u2 = (kb << 5) + lane;
            dst_u2[col_u2] = __ldg(src_u2 + col_u2);
        }
    } else {
        const int tok = pair / K;
        const float* x_row = x_f32 + static_cast<size_t>(tok) * static_cast<size_t>(L);
        for (int kb = warp; kb < k_blks; kb += 8) {
            const int col = (kb << 7) + (lane << 2);
            const float4 xf = *reinterpret_cast<const float4*>(x_row + col);
            const uint2 sv  = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w1_suh + col));
            const half2 s0  = *reinterpret_cast<const half2*>(&sv.x);
            const half2 s1  = *reinterpret_cast<const half2*>(&sv.y);
            float v0 = xf.x * __low2float(s0);
            float v1 = xf.y * __high2float(s0);
            float v2 = xf.z * __low2float(s1);
            float v3 = xf.w * __high2float(s1);
            hf::wht128_warp_f32(v0, v1, v2, v3, lane);
            uint2 ov;
            const half2 o0 = __floats2half2_rn(v0, v1);
            const half2 o1 = __floats2half2_rn(v2, v3);
            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
            *reinterpret_cast<uint2*>(s_x + col) = ov;
        }
    }
    __syncthreads();

    const uint32_t* s_x_u32 = reinterpret_cast<const uint32_t*>(s_x);
    float acc0 = 0.0f, acc1 = 0.0f;
    if constexpr (BITS_MODE == 2) {
        nc_exl3_lds_tile_loop_m1<2, NT, true, VARA2>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1);
    } else if constexpr (BITS_MODE == 3) {
        nc_exl3_lds_tile_loop_m1<3, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1);
    } else if constexpr (BITS_MODE == 15) {
        nc_exl3_lds_tile_loop_m1<15, NT, true>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1);
    } else if constexpr (BITS_MODE == 23) {
        if (ex.w1_bits == 2)      nc_exl3_lds_tile_loop_m1<2, NT, true, VARA2>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1);
        else if (ex.w1_bits == 3) nc_exl3_lds_tile_loop_m1<3, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1);
    } else if constexpr (BITS_MODE == 215) {
        if (ex.w1_bits == 2)       nc_exl3_lds_tile_loop_m1<2, NT, true, VARA2>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1);
        else if (ex.w1_bits == 15) nc_exl3_lds_tile_loop_m1<15, NT, true>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1);
    } else if constexpr (BITS_MODE == 253) {
        if (ex.w1_bits == 25)     nc_exl3_lds_tile_loop_m1<25, NT, true>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1, pre_reg2, pre_reg3);
        else if (ex.w1_bits == 3) nc_exl3_lds_tile_loop_m1<3, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1);
    } else {
        switch (ex.w1_bits) {
            case 1: nc_exl3_lds_tile_loop_m1<1, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 2: nc_exl3_lds_tile_loop_m1<2, NT, true, VARA2>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1); break;
            case 3: nc_exl3_lds_tile_loop_m1<3, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 4: nc_exl3_lds_tile_loop_m1<4, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 5: nc_exl3_lds_tile_loop_m1<5, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 6: nc_exl3_lds_tile_loop_m1<6, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 8: nc_exl3_lds_tile_loop_m1<8, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 15: nc_exl3_lds_tile_loop_m1<15, NT, true>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1); break;
            case 25: nc_exl3_lds_tile_loop_m1<25, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 35: nc_exl3_lds_tile_loop_m1<35, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            default: break;
        }
    }

    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);
    if ((lane & 3) == 0) {
        const int r = (warp << 4) + (lane >> 2);
        s_out[r]     = acc0;
        s_out[r + 8] = acc1;
    }
    __syncthreads();

    if (warp == 0) {
        const int loc = lane << 2;
        const int col = (nb << 7) + loc;
        const float4 f = *reinterpret_cast<const float4*>(&s_out[loc]);
        float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
        hf::wht128_warp_f32(v0, v1, v2, v3, lane);

        const uint2 sv = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w1_svh + col));
        const uint2 du = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w2_suh + col));
        const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
        const half2 u0 = *reinterpret_cast<const half2*>(&du.x), u1 = *reinterpret_cast<const half2*>(&du.y);

        float d0 = nemochonk_clamped_relu2(v0 * __low2float(s0),  clamp_scale) * __low2float(u0);
        float d1 = nemochonk_clamped_relu2(v1 * __high2float(s0), clamp_scale) * __high2float(u0);
        float d2 = nemochonk_clamped_relu2(v2 * __low2float(s1),  clamp_scale) * __low2float(u1);
        float d3 = nemochonk_clamped_relu2(v3 * __high2float(s1), clamp_scale) * __high2float(u1);
        hf::wht128_warp_f32(d0, d1, d2, d3, lane);

        uint2 ov;
        const half2 o0 = __floats2half2_rn(d0, d1);
        const half2 o1 = __floats2half2_rn(d2, d3);
        ov.x = *reinterpret_cast<const uint32_t*>(&o0);
        ov.y = *reinterpret_cast<const uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(a1_rot + static_cast<size_t>(pair) * static_cast<size_t>(FF) + col) = ov;
    }
        if (persistent && tile + step_tile < total_tiles) {
            __syncthreads();
        }
    }
}

// Fused Batched Grouped W1 Kernel for M=2..8 MTP verify:
// Loads & dequantizes W1 trellis ONCE for all cnt <= MAX_M tokens routing to unique expert e!
template <int BITS_MODE, int MAX_M, bool NT = false, bool VARA2 = true, bool USE_PREROT = false>
__global__ __launch_bounds__(256)
void nemochonk_exl3_moe_w1_fused_grouped_kernel(
    const float* __restrict__ x_f32,                 // [M, L]
    Exl3GroupPlanView plan,
    const Exl3MoeExpertDev* __restrict__ experts,    // [E]
    half* __restrict__ a1_rot,                       // [M * K, FF]
    int L, int FF, int K, int E,
    float clamp_scale,
    const half* __restrict__ x_rot_pairs = nullptr,  // [total_pairs, L] when USE_PREROT=true
    bool persistent = false)
{
    extern __shared__ half s_x[]; // [MAX_M * L]
    __shared__ float s_out[MAX_M][128];

    const int n_u  = *plan.num_uniq;
    const int n_nb = FF >> 7;
    if (n_u <= 0 || n_nb <= 0) return;

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const int n_tiles  = FF >> 4;
    const int total_kt = L >> 4;

    const int total_tiles = persistent ? (n_u * n_nb) : 1;
    const int start_tile  = persistent ? static_cast<int>(blockIdx.x) : 0;
    const int step_tile   = persistent ? static_cast<int>(gridDim.x) : 1;
    for (int tile = start_tile; tile < total_tiles; tile += step_tile) {
        const int u_raw = persistent ? (tile / n_nb) : static_cast<int>(blockIdx.y);
        const int nb    = persistent ? (tile - u_raw * n_nb) : static_cast<int>(blockIdx.x);
        if (!persistent && u_raw >= n_u) return;
        const int u = plan.uniq_idx ? plan.uniq_idx[u_raw] : u_raw;

        const int e   = plan.uniq_e[u];
        const int cnt = plan.uniq_cnt[u];
        if (e < 0 || e >= E || cnt <= 0) continue;
        const Exl3MoeExpertDev& ex = experts[e];
        if (!ex.w1_trellis || !ex.w1_suh || !ex.w1_svh || !ex.w2_suh) continue;

        const int nt = (nb << 3) + warp;
        const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w1_trellis));

    // Prologue 2-bit weight prefetch BEFORE Step-A WHT-128 & __syncthreads()!
    // Prologue weight prefetch BEFORE Step-A WHT-128 & __syncthreads() (2b, 1.5b, 2.5b)!
    uint32_t pre_reg0 = 0u, pre_reg1 = 0u, pre_reg2 = 0u, pre_reg3 = 0u;
    if constexpr (BITS_MODE == 2 || BITS_MODE == 23 || BITS_MODE == 215 || BITS_MODE == 0) {
        if (BITS_MODE == 2 || ex.w1_bits == 2) {
            if constexpr (VARA2) {
                const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
                const uint32_t i_hi = (i_lo + 15u) & 15u;
                pre_reg0 = nc_exl3_ld_weight_global<NT>(trellis_u32 + static_cast<size_t>(nt) * 16ULL + i_lo);
                pre_reg1 = nc_exl3_ld_weight_global<NT>(trellis_u32 + static_cast<size_t>(nt) * 16ULL + i_hi);
            } else {
                const size_t kt_stride_2b = static_cast<size_t>(n_tiles) * 16ULL;
                const size_t lane_off_2b = ((lane >= 16) ? kt_stride_2b : 0ULL) + static_cast<size_t>(lane & 15);
                pre_reg0 = nc_exl3_ld_weight_global<NT>(trellis_u32 + static_cast<size_t>(nt) * 16ULL + lane_off_2b);
            }
        }
    }
    if constexpr (BITS_MODE == 15 || BITS_MODE == 215 || BITS_MODE == 0) {
        if (BITS_MODE == 15 || ex.w1_bits == 15) {
            const uint32_t p15 = nc_pack_bf15_meta(lane);
            const uint32_t* p15_wp = trellis_u32 + static_cast<size_t>(nt) * 12ULL;
            pre_reg0 = nc_exl3_ld_weight_global<NT>(p15_wp + (p15 & 31u));
            pre_reg1 = nc_exl3_ld_weight_global<NT>(p15_wp + ((p15 >> 5) & 31u));
        }
    }
    if constexpr (BITS_MODE == 253) {
        if (ex.w1_bits == 25) {
            const uint32_t p0 = hf::DqHalfLaneMeta<2>(lane).p0;
            const uint32_t* p25_wp = trellis_u32 + static_cast<size_t>(nt) * 20ULL;
            pre_reg0 = nc_exl3_ld_weight_global<NT>(p25_wp + (p0 & 31u));
            pre_reg1 = nc_exl3_ld_weight_global<NT>(p25_wp + ((p0 >> 5) & 31u));
            pre_reg2 = nc_exl3_ld_weight_global<NT>(p25_wp + ((p0 >> 15) & 31u));
            pre_reg3 = nc_exl3_ld_weight_global<NT>(p25_wp + ((p0 >> 20) & 31u));
        }
    }

    int32_t pair_ids[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        pair_ids[m] = (m < cnt) ? plan.uniq_pairs[u * EXL3_GRP_MAX_M + m] : 0;
    }

    // Step A: Load pre-rotated x_rot_pairs[pair_m] OR rotate x_f32[tok_m] collaboratively into LDS s_x[m * L]
    const int k_blks = L >> 7;
    const int total_blks = cnt * k_blks;
    if constexpr (USE_PREROT) {
        const uint2* src_u2 = reinterpret_cast<const uint2*>(x_rot_pairs);
        uint2* dst_u2 = reinterpret_cast<uint2*>(s_x);
        const int row_u2 = L >> 2;
        for (int idx = warp; idx < total_blks; idx += 8) {
            const int m   = idx / k_blks;
            const int kb  = idx - m * k_blks;
            const int col_u2 = (kb << 5) + lane;
            dst_u2[m * row_u2 + col_u2] = __ldg(
                src_u2 + static_cast<size_t>(pair_ids[m]) * static_cast<size_t>(row_u2) + col_u2);
        }
    } else {
        for (int idx = warp; idx < total_blks; idx += 8) {
            const int m   = idx / k_blks;
            const int kb  = idx - m * k_blks;
            const int tok = pair_ids[m] / K;
            const int col = (kb << 7) + (lane << 2);

            const float4 xf = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(tok) * static_cast<size_t>(L) + col);
            const uint2 sv  = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w1_suh + col));
            const half2 s0  = *reinterpret_cast<const half2*>(&sv.x);
            const half2 s1  = *reinterpret_cast<const half2*>(&sv.y);
            float v0 = xf.x * __low2float(s0);
            float v1 = xf.y * __high2float(s0);
            float v2 = xf.z * __low2float(s1);
            float v3 = xf.w * __high2float(s1);
            hf::wht128_warp_f32(v0, v1, v2, v3, lane);

            uint2 ov;
            const half2 o0 = __floats2half2_rn(v0, v1);
            const half2 o1 = __floats2half2_rn(v2, v3);
            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
            *reinterpret_cast<uint2*>(s_x + m * L + col) = ov;
        }
    }
    __syncthreads();

    // Step B: Single-pass EXL3 W1 GEMV reusing w1_trellis across all cnt tokens
    const uint32_t* s_x_u32 = reinterpret_cast<const uint32_t*>(s_x);
    const int x_stride_u32  = L >> 1;

    float acc0[MAX_M], acc1[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }
    if (cnt == 1) {
        if constexpr (BITS_MODE == 2) {
            nc_exl3_lds_tile_loop_m1<2, NT, true, VARA2>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0], pre_reg0, pre_reg1);
        } else if constexpr (BITS_MODE == 3) {
            nc_exl3_lds_tile_loop_m1<3, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0]);
        } else if constexpr (BITS_MODE == 15) {
            nc_exl3_lds_tile_loop_m1<15, NT, true>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0], pre_reg0, pre_reg1);
        } else if constexpr (BITS_MODE == 23) {
            if (ex.w1_bits == 2)      nc_exl3_lds_tile_loop_m1<2, NT, true, VARA2>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0], pre_reg0, pre_reg1);
            else if (ex.w1_bits == 3) nc_exl3_lds_tile_loop_m1<3, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0]);
        } else if constexpr (BITS_MODE == 215) {
            if (ex.w1_bits == 2)       nc_exl3_lds_tile_loop_m1<2, NT, true, VARA2>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0], pre_reg0, pre_reg1);
            else if (ex.w1_bits == 15) nc_exl3_lds_tile_loop_m1<15, NT, true>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0], pre_reg0, pre_reg1);
        } else if constexpr (BITS_MODE == 253) {
            if (ex.w1_bits == 25)     nc_exl3_lds_tile_loop_m1<25, NT, true>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0], pre_reg0, pre_reg1, pre_reg2, pre_reg3);
            else if (ex.w1_bits == 3) nc_exl3_lds_tile_loop_m1<3, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0]);
        } else {
            switch (ex.w1_bits) {
                case 1: nc_exl3_lds_tile_loop_m1<1, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0]); break;
                case 2: nc_exl3_lds_tile_loop_m1<2, NT, true, VARA2>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0], pre_reg0, pre_reg1); break;
                case 3: nc_exl3_lds_tile_loop_m1<3, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0]); break;
                case 4: nc_exl3_lds_tile_loop_m1<4, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0]); break;
                case 5: nc_exl3_lds_tile_loop_m1<5, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0]); break;
                case 6: nc_exl3_lds_tile_loop_m1<6, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0]); break;
                case 8: nc_exl3_lds_tile_loop_m1<8, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0]); break;
                case 15: nc_exl3_lds_tile_loop_m1<15, NT, true>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0], pre_reg0, pre_reg1); break;
                case 25: nc_exl3_lds_tile_loop_m1<25, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0]); break;
                case 35: nc_exl3_lds_tile_loop_m1<35, NT>(trellis_u32, s_x_u32, n_tiles, nt, total_kt, lane, acc0[0], acc1[0]); break;
                default: break;
            }
        }
    } else if constexpr (BITS_MODE == 2) {
        nc_exl3_lds_tile_loop_grouped<2, MAX_M, NT, true, VARA2>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1);
    } else if constexpr (BITS_MODE == 3) {
        nc_exl3_lds_tile_loop_grouped<3, MAX_M, NT>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1);
    } else if constexpr (BITS_MODE == 15) {
        nc_exl3_lds_tile_loop_grouped<15, MAX_M, NT, true>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1);
    } else if constexpr (BITS_MODE == 23) {
        if (ex.w1_bits == 2) {
            nc_exl3_lds_tile_loop_grouped<2, MAX_M, NT, true, VARA2>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1);
        } else if (ex.w1_bits == 3) {
            nc_exl3_lds_tile_loop_grouped<3, MAX_M, NT>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1);
        }
    } else if constexpr (BITS_MODE == 215) {
        if (ex.w1_bits == 2) {
            nc_exl3_lds_tile_loop_grouped<2, MAX_M, NT, true, VARA2>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1);
        } else if (ex.w1_bits == 15) {
            nc_exl3_lds_tile_loop_grouped<15, MAX_M, NT, true>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1);
        }
    } else if constexpr (BITS_MODE == 253) {
        if (ex.w1_bits == 25) {
            nc_exl3_lds_tile_loop_grouped<25, MAX_M, NT, true>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1, pre_reg2, pre_reg3);
        } else if (ex.w1_bits == 3) {
            nc_exl3_lds_tile_loop_grouped<3, MAX_M, NT>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1);
        }
    } else {
        switch (ex.w1_bits) {
            case 1: nc_exl3_lds_tile_loop_grouped<1, MAX_M, NT>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 2: nc_exl3_lds_tile_loop_grouped<2, MAX_M, NT, true, VARA2>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1); break;
            case 3: nc_exl3_lds_tile_loop_grouped<3, MAX_M, NT>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 4: nc_exl3_lds_tile_loop_grouped<4, MAX_M, NT>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 5: nc_exl3_lds_tile_loop_grouped<5, MAX_M, NT>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 6: nc_exl3_lds_tile_loop_grouped<6, MAX_M, NT>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 8: nc_exl3_lds_tile_loop_grouped<8, MAX_M, NT>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 15: nc_exl3_lds_tile_loop_grouped<15, MAX_M, NT, true>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1, pre_reg0, pre_reg1); break;
            case 25: nc_exl3_lds_tile_loop_grouped<25, MAX_M, NT>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            case 35: nc_exl3_lds_tile_loop_grouped<35, MAX_M, NT>(trellis_u32, s_x_u32, x_stride_u32, cnt, n_tiles, nt, total_kt, lane, acc0, acc1); break;
            default: break;
        }
    }

    // Step C: Reduce all cnt tokens into s_out[m][128]
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < cnt) {
            acc0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0[m], 1);
            acc0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0[m], 2);
            acc1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1[m], 1);
            acc1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1[m], 2);
            if ((lane & 3) == 0) {
                const int r = (warp << 4) + (lane >> 2);
                s_out[m][r]     = acc0[m];
                s_out[m][r + 8] = acc1[m];
            }
        }
    }
    __syncthreads();

    // Step D: Warps 0..cnt-1 in parallel run WHT-128 + w1_svh + ClampedReLU2 + w2_suh + WHT-128 -> a1_rot[pair_m]
    if (warp < cnt) {
        const int m   = warp;
        const int loc = lane << 2;
        const int col = (nb << 7) + loc;
        const float4 f = *reinterpret_cast<const float4*>(&s_out[m][loc]);
        float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
        hf::wht128_warp_f32(v0, v1, v2, v3, lane);

        const uint2 sv = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w1_svh + col));
        const uint2 du = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w2_suh + col));
        const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
        const half2 u0 = *reinterpret_cast<const half2*>(&du.x), u1 = *reinterpret_cast<const half2*>(&du.y);

        float d0 = nemochonk_clamped_relu2(v0 * __low2float(s0),  clamp_scale) * __low2float(u0);
        float d1 = nemochonk_clamped_relu2(v1 * __high2float(s0), clamp_scale) * __high2float(u0);
        float d2 = nemochonk_clamped_relu2(v2 * __low2float(s1),  clamp_scale) * __low2float(u1);
        float d3 = nemochonk_clamped_relu2(v3 * __high2float(s1), clamp_scale) * __high2float(u1);
        hf::wht128_warp_f32(d0, d1, d2, d3, lane);

        uint2 ov;
        const half2 o0 = __floats2half2_rn(d0, d1);
        const half2 o1 = __floats2half2_rn(d2, d3);
        ov.x = *reinterpret_cast<const uint32_t*>(&o0);
        ov.y = *reinterpret_cast<const uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(a1_rot + static_cast<size_t>(pair_ids[m]) * static_cast<size_t>(FF) + col) = ov;
    }
        if (persistent && tile + step_tile < total_tiles) {
            __syncthreads();
        }
    }
}

// Grouped Split-K W2 GEMV for M=2..8: loads & dequantizes W2 trellis ONCE across cnt <= MAX_M tokens!
// Supports optional LDS-staging of CTA's a1_rot slice, X_PREFETCH register ring, and FUSED_REDUCE epilogue.
template <int BITS_MODE, int MAX_M, bool NT = false, bool FUSED_REDUCE = false, bool VARA2 = true>
__global__ __launch_bounds__(128)
void nemochonk_exl3_moe_w2_splitk_grouped_kernel(
    const half* __restrict__ a1_rot,                 // [total_pairs, FF]
    Exl3GroupPlanView plan,
    const Exl3MoeExpertDev* __restrict__ experts,    // [E]
    float* __restrict__ partials,                    // [k_grid, total_pairs, L]
    int FF, int L, int total_pairs, int E, int k_grid,
    const int32_t* __restrict__ topk_ids_out = nullptr,
    const float* __restrict__ topk_w_out = nullptr,
    float* __restrict__ y_out_f32 = nullptr,
    uint32_t* __restrict__ done_counters = nullptr,
    int M_out = 1,
    int K_out = 1,
    bool add_to_y = false,
    bool use_a1_lds = false,
    bool x_prefetch = false,
    const int32_t* __restrict__ other_num_uniq = nullptr,
    int other_arr_mult = 0)
{
    extern __shared__ uint4 s_w2_smem_u4[];

    const int u_raw = blockIdx.z;
    const int num_u = *plan.num_uniq;
    if (num_u <= 0) {
        if constexpr (FUSED_REDUCE) {
            const int n_other = other_num_uniq ? *other_num_uniq : 0;
            // Preserve !add_to_y zero-output contract when every slot is sentinel -1 (e.g. CG-ASS all-dead step).
            if (!add_to_y && n_other <= 0 && u_raw == 0 && blockIdx.y == 0 && (blockIdx.x & 1) == 0) {
                const int col = ((blockIdx.x >> 1) << 7) + threadIdx.x;
                if (col < L) {
                    for (int m = 0; m < M_out; ++m) {
                        y_out_f32[static_cast<size_t>(m) * static_cast<size_t>(L) + col] = 0.0f;
                    }
                }
            }
        }
        return;
    }
    if (u_raw >= num_u) return;
    const int u = plan.uniq_idx ? plan.uniq_idx[u_raw] : u_raw;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt   = blockIdx.x * 4 + warp;
    const int kp   = blockIdx.y;
    const int n_tiles = L >> 4;

    const int e   = plan.uniq_e[u];
    const int cnt = plan.uniq_cnt[u];
    const bool valid_exp = (e >= 0 && e < E && cnt > 0 && experts[e].w2_trellis != nullptr);
    const int total_kt = FF >> 4;
    const int kt_per   = (total_kt + k_grid - 1) / k_grid;
    const int k_start  = kp * kt_per;
    const int k_end    = min(total_kt, k_start + kt_per);

    if (valid_exp && k_start < k_end) {
        const Exl3MoeExpertDev& ex = experts[e];
        int32_t pair_ids[MAX_M];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            pair_ids[m] = (m < cnt) ? plan.uniq_pairs[u * EXL3_GRP_MAX_M + m] : 0;
        }

        const uint32_t* a1_u32 = reinterpret_cast<const uint32_t*>(a1_rot);
        uint32_t* s_a1_u32 = reinterpret_cast<uint32_t*>(s_w2_smem_u4);
        const int slice_u32 = (k_end - k_start) << 3;
        const bool do_a1_lds = use_a1_lds && (cnt > 1);
        if (do_a1_lds) {
            nc_exl3_stage_a1_lds(s_a1_u32, a1_u32, pair_ids, cnt, FF >> 1, k_start << 3, slice_u32);
            __syncthreads();
        }

        if (nt < n_tiles) {
            const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w2_trellis));
            float acc0[MAX_M], acc1[MAX_M];
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                acc0[m] = 0.0f;
                acc1[m] = 0.0f;
            }

            auto run_loop = [&]<bool XP, bool LDS>() {
                const uint32_t* src_u32 = LDS ? s_a1_u32 : a1_u32;
                if (cnt == 1) {
                    const uint32_t* x0_u32 = a1_u32 + static_cast<size_t>(pair_ids[0]) * static_cast<size_t>(FF >> 1);
                    auto run_1 = [&]<int B>() {
                        nc_exl3_splitk_tile_loop<B, NT, VARA2>(trellis_u32, x0_u32, n_tiles, nt, k_start, k_end, lane, acc0[0], acc1[0]);
                    };
                    if constexpr (BITS_MODE == 2)      run_1.template operator()<2>();
                    else if constexpr (BITS_MODE == 3) run_1.template operator()<3>();
                    else if constexpr (BITS_MODE == 15) run_1.template operator()<15>();
                    else if constexpr (BITS_MODE == 23) {
                        if (ex.w2_bits == 2)      run_1.template operator()<2>();
                        else if (ex.w2_bits == 3) run_1.template operator()<3>();
                    } else if constexpr (BITS_MODE == 215) {
                        if (ex.w2_bits == 2)       run_1.template operator()<2>();
                        else if (ex.w2_bits == 15) run_1.template operator()<15>();
                    } else if constexpr (BITS_MODE == 253) {
                        if (ex.w2_bits == 25)     run_1.template operator()<25>();
                        else if (ex.w2_bits == 3) run_1.template operator()<3>();
                    } else {
                        switch (ex.w2_bits) {
                            case 1: run_1.template operator()<1>(); break;
                            case 2: run_1.template operator()<2>(); break;
                            case 3: run_1.template operator()<3>(); break;
                            case 4: run_1.template operator()<4>(); break;
                            case 5: run_1.template operator()<5>(); break;
                            case 6: run_1.template operator()<6>(); break;
                            case 8: run_1.template operator()<8>(); break;
                            case 15: run_1.template operator()<15>(); break;
                            case 25: run_1.template operator()<25>(); break;
                            case 35: run_1.template operator()<35>(); break;
                            default: break;
                        }
                    }
                } else {
                    auto run_g = [&]<int B>() {
                        nc_exl3_splitk_tile_loop_grouped<B, MAX_M, NT, XP, LDS, VARA2>(
                            trellis_u32, src_u32, pair_ids, cnt, FF, n_tiles, nt, k_start, k_end, lane, acc0, acc1, slice_u32);
                    };
                    if constexpr (BITS_MODE == 2)      run_g.template operator()<2>();
                    else if constexpr (BITS_MODE == 3) run_g.template operator()<3>();
                    else if constexpr (BITS_MODE == 15) run_g.template operator()<15>();
                    else if constexpr (BITS_MODE == 23) {
                        if (ex.w2_bits == 2)      run_g.template operator()<2>();
                        else if (ex.w2_bits == 3) run_g.template operator()<3>();
                    } else if constexpr (BITS_MODE == 215) {
                        if (ex.w2_bits == 2)       run_g.template operator()<2>();
                        else if (ex.w2_bits == 15) run_g.template operator()<15>();
                    } else if constexpr (BITS_MODE == 253) {
                        if (ex.w2_bits == 25)     run_g.template operator()<25>();
                        else if (ex.w2_bits == 3) run_g.template operator()<3>();
                    } else {
                        switch (ex.w2_bits) {
                            case 1: run_g.template operator()<1>(); break;
                            case 2: run_g.template operator()<2>(); break;
                            case 3: run_g.template operator()<3>(); break;
                            case 4: run_g.template operator()<4>(); break;
                            case 5: run_g.template operator()<5>(); break;
                            case 6: run_g.template operator()<6>(); break;
                            case 8: run_g.template operator()<8>(); break;
                            case 15: run_g.template operator()<15>(); break;
                            case 25: run_g.template operator()<25>(); break;
                            case 35: run_g.template operator()<35>(); break;
                            default: break;
                        }
                    }
                }
            };
            if (do_a1_lds) {
                if (x_prefetch) run_loop.template operator()<true, true>();
                else            run_loop.template operator()<false, true>();
            } else {
                if (x_prefetch) run_loop.template operator()<true, false>();
                else            run_loop.template operator()<false, false>();
            }

#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < cnt) {
                    acc0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0[m], 1);
                    acc0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0[m], 2);
                    acc1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1[m], 1);
                    acc1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1[m], 2);
                    if ((lane & 3) == 0) {
                        const int r = lane >> 2;
                        float* dst = partials + (static_cast<size_t>(kp) * static_cast<size_t>(total_pairs) + static_cast<size_t>(pair_ids[m])) * static_cast<size_t>(L) + (nt << 4);
                        dst[r]     = acc0[m];
                        dst[r + 8] = acc1[m];
                    }
                }
            }
        }
    }

    if constexpr (FUSED_REDUCE) {
        const int n_other = other_num_uniq ? *other_num_uniq : 0;
        const int total_arr = (num_u * 2 + n_other * other_arr_mult) * k_grid;
        auto* s_acc = reinterpret_cast<float (*)[128]>(s_w2_smem_u4);
        nc_exl3_w2_fused_epilogue_sacc(
            s_acc, partials, topk_ids_out, topk_w_out, experts, y_out_f32,
            done_counters, blockIdx.x >> 1, total_arr, L, M_out, K_out, E, k_grid, add_to_y);
    }
}

// ============================================================================
// Contiguous-128B 2-N-Tile/Warp (4 warps/CTA = 128 threads, 128 cols/CTA)
// EXL3-v5 MoE Split-K W2 Loop & Kernel for M=1 Decode:
//   - 2-bit: ONE contiguous 128-byte load (wp0 + lane) covers BOTH nt0 & nt0+1!
//   - 3-bit: 1-deep branchless prefetch across both nt0 & nt0+1!
//   - Activations a1_rot loaded ONCE per k-tile and reused across 2 N-tiles!
//   - HALF the CTAs (L>>7 vs L>>6) and HALF the global a1_rot traffic!
// ============================================================================
template <int K_BITS, bool NT, bool VARA2 = true, bool DEEP15 = true>
__device__ __forceinline__ void nc_exl3_splitk_tile_loop_2n(
    const uint32_t* __restrict__ trellis_u32,
    const uint32_t* __restrict__ x_u32_base,
    int n_tiles,
    int nt0,
    int k_start,
    int k_end,
    int lane,
    float& acc0_0, float& acc1_0,
    float& acc0_1, float& acc1_1)
{
    constexpr int TILE_U32 = hf::exl3_tile_u32(K_BITS);
    const size_t kt_stride = static_cast<size_t>(n_tiles) * static_cast<size_t>(TILE_U32);
    const uint32_t* wp0 = trellis_u32 + (static_cast<size_t>(k_start) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt0)) * static_cast<size_t>(TILE_U32);
    const uint32_t* x_u32 = x_u32_base + (k_start << 3) + (lane & 3);
    const int n_kt = k_end - k_start;

    if constexpr (K_BITS == 2) {
        const uint32_t i_lo = static_cast<uint32_t>(lane >> 1);
        const uint32_t i_hi = (i_lo + 15u) & 15u;
        const uint32_t sh   = (lane & 1) ? 0u : 16u;
        if constexpr (VARA2) {
            if (n_kt > 0) {
                const uint32_t* wp1 = wp0 + TILE_U32;
                uint32_t lo0 = nc_exl3_ld_weight_global<NT>(wp0 + i_lo);
                uint32_t hi0 = nc_exl3_ld_weight_global<NT>(wp0 + i_hi);
                uint32_t lo1 = nc_exl3_ld_weight_global<NT>(wp1 + i_lo);
                uint32_t hi1 = nc_exl3_ld_weight_global<NT>(wp1 + i_hi);
                wp0 += kt_stride;
                for (int kt = 0; kt + 1 < n_kt; ++kt) {
                    const uint32_t x0 = __ldg(x_u32);
                    const uint32_t x1 = __ldg(x_u32 + 4);
                    x_u32 += 8;
                    const uint32_t* np1 = wp0 + TILE_U32;
                    const uint32_t nlo0 = nc_exl3_ld_weight_global<NT>(wp0 + i_lo);
                    const uint32_t nhi0 = nc_exl3_ld_weight_global<NT>(wp0 + i_hi);
                    const uint32_t nlo1 = nc_exl3_ld_weight_global<NT>(np1 + i_lo);
                    const uint32_t nhi1 = nc_exl3_ld_weight_global<NT>(np1 + i_hi);
                    wp0 += kt_stride;
                    uint32_t a0, a1, a2, a3;
                    nc_dq8_2bit_from_words(lo0, hi0, sh, a0, a1, a2, a3);
                    acc0_0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_0));
                    acc1_0 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_0));
                    nc_dq8_2bit_from_words(lo1, hi1, sh, a0, a1, a2, a3);
                    acc0_1 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_1));
                    acc1_1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_1));
                    lo0 = nlo0; hi0 = nhi0;
                    lo1 = nlo1; hi1 = nhi1;
                }
                const uint32_t x0 = __ldg(x_u32);
                const uint32_t x1 = __ldg(x_u32 + 4);
                uint32_t a0, a1, a2, a3;
                nc_dq8_2bit_from_words(lo0, hi0, sh, a0, a1, a2, a3);
                acc0_0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_0));
                acc1_0 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_0));
                nc_dq8_2bit_from_words(lo1, hi1, sh, a0, a1, a2, a3);
                acc0_1 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_1));
                acc1_1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_1));
            }
            return;
        }

        auto consume_2n = [&](uint32_t reg_val) {
            const uint32_t x0 = __ldg(x_u32);
            const uint32_t x1 = __ldg(x_u32 + 4);
            x_u32 += 8;
            uint32_t a0, a1, a2, a3;
            nc_dq8_2bit_from_pair<0>(reg_val, i_lo, i_hi, sh, a0, a1, a2, a3);
            acc0_0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_0));
            acc1_0 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_0));
            nc_dq8_2bit_from_pair<1>(reg_val, i_lo, i_hi, sh, a0, a1, a2, a3);
            acc0_1 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_1));
            acc1_1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_1));
        };

        if (n_kt >= 2) {
            uint32_t reg0 = nc_exl3_ld_weight_global<NT>(wp0 + lane); wp0 += kt_stride;
            uint32_t reg1 = nc_exl3_ld_weight_global<NT>(wp0 + lane); wp0 += kt_stride;
            for (int kt = 0; kt + 2 < n_kt; ++kt) {
                const uint32_t reg2 = nc_exl3_ld_weight_global<NT>(wp0 + lane);
                wp0 += kt_stride;
                consume_2n(reg0);
                reg0 = reg1;
                reg1 = reg2;
            }
            consume_2n(reg0);
            consume_2n(reg1);
        } else if (n_kt == 1) {
            consume_2n(nc_exl3_ld_weight_global<NT>(wp0 + lane));
        }
        return;
    }

    if constexpr (K_BITS == 3) {
        const hf::Dq3LaneMeta m3(lane);
        if (n_kt > 0) {
            const uint32_t* wp1 = wp0 + TILE_U32;
            uint32_t u0_0 = nc_exl3_ld_weight_global<NT>(wp0 + m3.idx0);
            uint32_t u1_0 = nc_exl3_ld_weight_global<NT>(wp0 + m3.idx1);
            uint32_t u2_0 = nc_exl3_ld_weight_global<NT>(wp0 + m3.idx2);
            uint32_t u0_1 = nc_exl3_ld_weight_global<NT>(wp1 + m3.idx0);
            uint32_t u1_1 = nc_exl3_ld_weight_global<NT>(wp1 + m3.idx1);
            uint32_t u2_1 = nc_exl3_ld_weight_global<NT>(wp1 + m3.idx2);
            wp0 += kt_stride;
            for (int kt = 0; kt + 1 < n_kt; ++kt) {
                const uint32_t x0 = __ldg(x_u32);
                const uint32_t x1 = __ldg(x_u32 + 4);
                x_u32 += 8;
                const uint32_t* np1 = wp0 + TILE_U32;
                const uint32_t nu0_0 = nc_exl3_ld_weight_global<NT>(wp0 + m3.idx0);
                const uint32_t nu1_0 = nc_exl3_ld_weight_global<NT>(wp0 + m3.idx1);
                const uint32_t nu2_0 = nc_exl3_ld_weight_global<NT>(wp0 + m3.idx2);
                const uint32_t nu0_1 = nc_exl3_ld_weight_global<NT>(np1 + m3.idx0);
                const uint32_t nu1_1 = nc_exl3_ld_weight_global<NT>(np1 + m3.idx1);
                const uint32_t nu2_1 = nc_exl3_ld_weight_global<NT>(np1 + m3.idx2);
                wp0 += kt_stride;
                uint32_t a0, a1, a2, a3;
                nc_dq8_3bit_from_regs(u0_0, u1_0, u2_0, m3.sh, a0, a1, a2, a3);
                acc0_0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_0));
                acc1_0 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_0));
                nc_dq8_3bit_from_regs(u0_1, u1_1, u2_1, m3.sh, a0, a1, a2, a3);
                acc0_1 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_1));
                acc1_1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_1));
                u0_0 = nu0_0; u1_0 = nu1_0; u2_0 = nu2_0;
                u0_1 = nu0_1; u1_1 = nu1_1; u2_1 = nu2_1;
            }
            const uint32_t x0 = __ldg(x_u32);
            const uint32_t x1 = __ldg(x_u32 + 4);
            uint32_t a0, a1, a2, a3;
            nc_dq8_3bit_from_regs(u0_0, u1_0, u2_0, m3.sh, a0, a1, a2, a3);
            acc0_0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_0));
            acc1_0 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_0));
            nc_dq8_3bit_from_regs(u0_1, u1_1, u2_1, m3.sh, a0, a1, a2, a3);
            acc0_1 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_1));
            acc1_1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_1));
        }
        return;
    }

    if constexpr (K_BITS == 15) {
        const uint32_t p15 = nc_pack_bf15_meta(lane);
        const uint32_t off0 = p15 & 31u;
        const uint32_t off1 = (p15 >> 5) & 31u;
        const uint32_t sh   = (p15 >> 10) & 31u;
        auto consume_15_2n = [&](uint32_t r0_0, uint32_t r1_0, uint32_t r0_1, uint32_t r1_1) {
            const uint32_t x0 = __ldg(x_u32);
            const uint32_t x1 = __ldg(x_u32 + 4);
            x_u32 += 8;
            uint32_t a0, a1, a2, a3;
            nc_dq8_15bit_from_2u32(r0_0, r1_0, sh, a0, a1, a2, a3);
            acc0_0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_0));
            acc1_0 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_0));
            nc_dq8_15bit_from_2u32(r0_1, r1_1, sh, a0, a1, a2, a3);
            acc0_1 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_1));
            acc1_1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_1));
        };
        if constexpr (DEEP15) {
            if (n_kt >= 3) {
                const uint32_t* wp1 = wp0 + TILE_U32;
                uint32_t u0_0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
                uint32_t u1_0 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
                uint32_t u0_1 = nc_exl3_ld_weight_global<NT>(wp1 + off0);
                uint32_t u1_1 = nc_exl3_ld_weight_global<NT>(wp1 + off1);
                wp0 += kt_stride; wp1 = wp0 + TILE_U32;
                uint32_t v0_0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
                uint32_t v1_0 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
                uint32_t v0_1 = nc_exl3_ld_weight_global<NT>(wp1 + off0);
                uint32_t v1_1 = nc_exl3_ld_weight_global<NT>(wp1 + off1);
                wp0 += kt_stride; wp1 = wp0 + TILE_U32;
                uint32_t w0_0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
                uint32_t w1_0 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
                uint32_t w0_1 = nc_exl3_ld_weight_global<NT>(wp1 + off0);
                uint32_t w1_1 = nc_exl3_ld_weight_global<NT>(wp1 + off1);
                wp0 += kt_stride;
                for (int kt = 0; kt + 3 < n_kt; ++kt) {
                    const uint32_t* np1 = wp0 + TILE_U32;
                    const uint32_t nu0_0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
                    const uint32_t nu1_0 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
                    const uint32_t nu0_1 = nc_exl3_ld_weight_global<NT>(np1 + off0);
                    const uint32_t nu1_1 = nc_exl3_ld_weight_global<NT>(np1 + off1);
                    wp0 += kt_stride;
                    consume_15_2n(u0_0, u1_0, u0_1, u1_1);
                    u0_0 = v0_0; u1_0 = v1_0; u0_1 = v0_1; u1_1 = v1_1;
                    v0_0 = w0_0; v1_0 = w1_0; v0_1 = w0_1; v1_1 = w1_1;
                    w0_0 = nu0_0; w1_0 = nu1_0; w0_1 = nu0_1; w1_1 = nu1_1;
                }
                consume_15_2n(u0_0, u1_0, u0_1, u1_1);
                consume_15_2n(v0_0, v1_0, v0_1, v1_1);
                consume_15_2n(w0_0, w1_0, w0_1, w1_1);
            } else if (n_kt == 2) {
                const uint32_t* wp1 = wp0 + TILE_U32;
                uint32_t u0_0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
                uint32_t u1_0 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
                uint32_t u0_1 = nc_exl3_ld_weight_global<NT>(wp1 + off0);
                uint32_t u1_1 = nc_exl3_ld_weight_global<NT>(wp1 + off1);
                wp0 += kt_stride; wp1 = wp0 + TILE_U32;
                uint32_t v0_0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
                uint32_t v1_0 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
                uint32_t v0_1 = nc_exl3_ld_weight_global<NT>(wp1 + off0);
                uint32_t v1_1 = nc_exl3_ld_weight_global<NT>(wp1 + off1);
                consume_15_2n(u0_0, u1_0, u0_1, u1_1);
                consume_15_2n(v0_0, v1_0, v0_1, v1_1);
            } else if (n_kt == 1) {
                const uint32_t* wp1 = wp0 + TILE_U32;
                consume_15_2n(nc_exl3_ld_weight_global<NT>(wp0 + off0),
                              nc_exl3_ld_weight_global<NT>(wp0 + off1),
                              nc_exl3_ld_weight_global<NT>(wp1 + off0),
                              nc_exl3_ld_weight_global<NT>(wp1 + off1));
            }
        } else if (n_kt > 0) {
            const uint32_t* wp1 = wp0 + TILE_U32;
            uint32_t u0_0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
            uint32_t u1_0 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
            uint32_t u0_1 = nc_exl3_ld_weight_global<NT>(wp1 + off0);
            uint32_t u1_1 = nc_exl3_ld_weight_global<NT>(wp1 + off1);
            wp0 += kt_stride;
            for (int kt = 0; kt + 1 < n_kt; ++kt) {
                const uint32_t x0 = __ldg(x_u32);
                const uint32_t x1 = __ldg(x_u32 + 4);
                x_u32 += 8;
                const uint32_t* np1 = wp0 + TILE_U32;
                const uint32_t nu0_0 = nc_exl3_ld_weight_global<NT>(wp0 + off0);
                const uint32_t nu1_0 = nc_exl3_ld_weight_global<NT>(wp0 + off1);
                const uint32_t nu0_1 = nc_exl3_ld_weight_global<NT>(np1 + off0);
                const uint32_t nu1_1 = nc_exl3_ld_weight_global<NT>(np1 + off1);
                wp0 += kt_stride;
                uint32_t a0, a1, a2, a3;
                nc_dq8_15bit_from_2u32(u0_0, u1_0, sh, a0, a1, a2, a3);
                acc0_0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_0));
                acc1_0 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_0));
                nc_dq8_15bit_from_2u32(u0_1, u1_1, sh, a0, a1, a2, a3);
                acc0_1 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_1));
                acc1_1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_1));
                u0_0 = nu0_0; u1_0 = nu1_0;
                u0_1 = nu0_1; u1_1 = nu1_1;
            }
            consume_15_2n(u0_0, u1_0, u0_1, u1_1);
        }
        return;
    }

    if constexpr (K_BITS == 25) {
        const uint32_t p0 = hf::DqHalfLaneMeta<2>(lane).p0;
        const uint32_t s7 = (p0 >> 10) & 31u;
        const uint32_t s3 = (p0 >> 25) & 31u;
        auto fetch_25 = [&](const uint32_t* p, uint32_t& a7, uint32_t& b7, uint32_t& a3w, uint32_t& b3w) {
            a7  = nc_exl3_ld_weight_global<NT>(p + (p0 & 31u));
            b7  = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 5) & 31u));
            a3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 15) & 31u));
            b3w = nc_exl3_ld_weight_global<NT>(p + ((p0 >> 20) & 31u));
        };
        if (n_kt > 0) {
            const uint32_t* wp1 = wp0 + TILE_U32;
            uint32_t u0_0, u1_0, u2_0, u3_0, u0_1, u1_1, u2_1, u3_1;
            fetch_25(wp0, u0_0, u1_0, u2_0, u3_0);
            fetch_25(wp1, u0_1, u1_1, u2_1, u3_1);
            wp0 += kt_stride;
            for (int kt = 0; kt + 1 < n_kt; ++kt) {
                const uint32_t x0 = __ldg(x_u32);
                const uint32_t x1 = __ldg(x_u32 + 4);
                x_u32 += 8;
                const uint32_t* np1 = wp0 + TILE_U32;
                uint32_t nu0_0, nu1_0, nu2_0, nu3_0, nu0_1, nu1_1, nu2_1, nu3_1;
                fetch_25(wp0, nu0_0, nu1_0, nu2_0, nu3_0);
                fetch_25(np1, nu0_1, nu1_1, nu2_1, nu3_1);
                wp0 += kt_stride;
                uint32_t a0, a1, a2, a3;
                nc_dq8_half_from_regs<2>(u0_0, u1_0, u2_0, u3_0, s7, s3, a0, a1, a2, a3);
                acc0_0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_0));
                acc1_0 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_0));
                nc_dq8_half_from_regs<2>(u0_1, u1_1, u2_1, u3_1, s7, s3, a0, a1, a2, a3);
                acc0_1 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_1));
                acc1_1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_1));
                u0_0 = nu0_0; u1_0 = nu1_0; u2_0 = nu2_0; u3_0 = nu3_0;
                u0_1 = nu0_1; u1_1 = nu1_1; u2_1 = nu2_1; u3_1 = nu3_1;
            }
            const uint32_t x0 = __ldg(x_u32);
            const uint32_t x1 = __ldg(x_u32 + 4);
            uint32_t a0, a1, a2, a3;
            nc_dq8_half_from_regs<2>(u0_0, u1_0, u2_0, u3_0, s7, s3, a0, a1, a2, a3);
            acc0_0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_0));
            acc1_0 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_0));
            nc_dq8_half_from_regs<2>(u0_1, u1_1, u2_1, u3_1, s7, s3, a0, a1, a2, a3);
            acc0_1 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_1));
            acc1_1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_1));
        }
        return;
    }

    const hf::Dq5LaneMeta m5(lane);
    const hf::Dq6LaneMeta m6(lane);
    for (int kt = 0; kt < n_kt; ++kt) {
        const uint32_t x0 = __ldg(x_u32);
        const uint32_t x1 = __ldg(x_u32 + 4);
        x_u32 += 8;
        uint32_t a0, a1, a2, a3;
        hf::dq8_mul1_bits_mma_a<K_BITS, NT>(wp0, lane, m5, m6, a0, a1, a2, a3);
        acc0_0 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_0));
        acc1_0 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_0));
        hf::dq8_mul1_bits_mma_a<K_BITS, NT>(wp0 + TILE_U32, lane, m5, m6, a0, a1, a2, a3);
        acc0_1 = nc_exl3_dot2_f16_acc(a0, x0, nc_exl3_dot2_f16_acc(a2, x1, acc0_1));
        acc1_1 = nc_exl3_dot2_f16_acc(a1, x0, nc_exl3_dot2_f16_acc(a3, x1, acc1_1));
        wp0 += kt_stride;
    }
}

template <int BITS_MODE, int MAX_M, bool NT = false, bool FUSED_REDUCE = false, bool VARA2 = true>
__global__ __launch_bounds__(128)
void nemochonk_exl3_moe_w2_splitk_2n_grouped_kernel(
    const half* __restrict__ a1_rot,                 // [total_pairs, FF]
    Exl3GroupPlanView plan,
    const Exl3MoeExpertDev* __restrict__ experts,    // [E]
    float* __restrict__ partials,                    // [k_grid, total_pairs, L]
    int FF, int L, int total_pairs, int E, int k_grid,
    const int32_t* __restrict__ topk_ids_out = nullptr,
    const float* __restrict__ topk_w_out = nullptr,
    float* __restrict__ y_out_f32 = nullptr,
    uint32_t* __restrict__ done_counters = nullptr,
    int M_out = 1,
    int K_out = 1,
    bool add_to_y = false,
    bool use_a1_lds = false,
    bool x_prefetch = false,
    const int32_t* __restrict__ other_num_uniq = nullptr,
    int other_arr_mult = 0,
    bool persistent = false)
{
    extern __shared__ uint4 s_w2_smem_u4[];

    const int num_u = *plan.num_uniq;
    if (num_u <= 0) {
        if constexpr (FUSED_REDUCE) {
            const int n_other = other_num_uniq ? *other_num_uniq : 0;
            // Preserve !add_to_y zero-output contract when every slot is sentinel -1 (e.g. CG-ASS all-dead step).
            if (!add_to_y && n_other <= 0 && blockIdx.y == 0 && blockIdx.z == 0) {
                const int col = (blockIdx.x << 7) + threadIdx.x;
                if (col < L) {
                    for (int m = 0; m < M_out; ++m) {
                        y_out_f32[static_cast<size_t>(m) * static_cast<size_t>(L) + col] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb   = blockIdx.x;
    const int nt0  = (nb << 3) + (warp << 1);
    const int n_tiles = L >> 4;
    const int total_kt = FF >> 4;
    const int kt_per   = (total_kt + k_grid - 1) / k_grid;

    const int total_uk = persistent ? (num_u * k_grid) : 1;
    const int start_uk = persistent ? static_cast<int>(blockIdx.y) : 0;
    const int step_uk  = persistent ? static_cast<int>(gridDim.y) : 1;
    int my_arr = 0;
    for (int uk = start_uk; uk < total_uk; uk += step_uk) {
        const int kp    = persistent ? (uk % k_grid) : static_cast<int>(blockIdx.y);
        const int u_raw = persistent ? (uk / k_grid) : static_cast<int>(blockIdx.z);
        if (!persistent && u_raw >= num_u) return;
        ++my_arr;
        const int u = plan.uniq_idx ? plan.uniq_idx[u_raw] : u_raw;

        const int e   = plan.uniq_e[u];
        const int cnt = plan.uniq_cnt[u];
        const bool valid_exp = (e >= 0 && e < E && cnt > 0 && experts[e].w2_trellis != nullptr);
        const int k_start  = kp * kt_per;
        const int k_end    = min(total_kt, k_start + kt_per);
        bool did_a1_lds = false;

        if (valid_exp && k_start < k_end) {
            const Exl3MoeExpertDev& ex = experts[e];
            int32_t pair_ids[MAX_M];
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                pair_ids[m] = (m < cnt) ? plan.uniq_pairs[u * EXL3_GRP_MAX_M + m] : 0;
            }

            const uint32_t* a1_u32 = reinterpret_cast<const uint32_t*>(a1_rot);
            uint32_t* s_a1_u32 = reinterpret_cast<uint32_t*>(s_w2_smem_u4);
            const int slice_u32 = (k_end - k_start) << 3;
            const bool do_a1_lds = use_a1_lds && (cnt > 1);
            did_a1_lds = do_a1_lds;
            if (do_a1_lds) {
                nc_exl3_stage_a1_lds(s_a1_u32, a1_u32, pair_ids, cnt, FF >> 1, k_start << 3, slice_u32);
                __syncthreads();
            }

        if (nt0 + 1 < n_tiles) {
            const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w2_trellis));
            float acc0_0[MAX_M], acc1_0[MAX_M], acc0_1[MAX_M], acc1_1[MAX_M];
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                acc0_0[m] = 0.0f; acc1_0[m] = 0.0f;
                acc0_1[m] = 0.0f; acc1_1[m] = 0.0f;
            }

            auto run_loop = [&]<bool XP, bool LDS>() {
                const uint32_t* src_u32 = LDS ? s_a1_u32 : a1_u32;
                if (cnt == 1) {
                    const uint32_t* x0_u32 = a1_u32 + static_cast<size_t>(pair_ids[0]) * static_cast<size_t>(FF >> 1);
                    auto run_1 = [&]<int B>() {
                        // W41-1: keep grouped cnt==1 fallback 1-deep on 1.5b so M=2..4 stays <=96 VGPR (16 w/S).
                        nc_exl3_splitk_tile_loop_2n<B, NT, VARA2, false>(
                            trellis_u32, x0_u32, n_tiles, nt0, k_start, k_end, lane,
                            acc0_0[0], acc1_0[0], acc0_1[0], acc1_1[0]);
                    };
                    if constexpr (BITS_MODE == 2)      run_1.template operator()<2>();
                    else if constexpr (BITS_MODE == 3) run_1.template operator()<3>();
                    else if constexpr (BITS_MODE == 15) run_1.template operator()<15>();
                    else if constexpr (BITS_MODE == 23) {
                        if (ex.w2_bits == 2)      run_1.template operator()<2>();
                        else if (ex.w2_bits == 3) run_1.template operator()<3>();
                    } else if constexpr (BITS_MODE == 215) {
                        if (ex.w2_bits == 2)       run_1.template operator()<2>();
                        else if (ex.w2_bits == 15) run_1.template operator()<15>();
                    } else if constexpr (BITS_MODE == 253) {
                        if (ex.w2_bits == 25)     run_1.template operator()<25>();
                        else if (ex.w2_bits == 3) run_1.template operator()<3>();
                    } else {
                        switch (ex.w2_bits) {
                            case 1: run_1.template operator()<1>(); break;
                            case 2: run_1.template operator()<2>(); break;
                            case 3: run_1.template operator()<3>(); break;
                            case 4: run_1.template operator()<4>(); break;
                            case 5: run_1.template operator()<5>(); break;
                            case 6: run_1.template operator()<6>(); break;
                            case 8: run_1.template operator()<8>(); break;
                            case 15: run_1.template operator()<15>(); break;
                            case 25: run_1.template operator()<25>(); break;
                            case 35: run_1.template operator()<35>(); break;
                            default: break;
                        }
                    }
                } else {
                    auto run_g = [&]<int B>() {
                        nc_exl3_splitk_tile_loop_2n_grouped<B, MAX_M, NT, XP, LDS, VARA2>(
                            trellis_u32, src_u32, pair_ids, cnt, FF, n_tiles, nt0, k_start, k_end, lane,
                            acc0_0, acc1_0, acc0_1, acc1_1, slice_u32);
                    };
                    if constexpr (BITS_MODE == 2)      run_g.template operator()<2>();
                    else if constexpr (BITS_MODE == 3) run_g.template operator()<3>();
                    else if constexpr (BITS_MODE == 15) run_g.template operator()<15>();
                    else if constexpr (BITS_MODE == 23) {
                        if (ex.w2_bits == 2)      run_g.template operator()<2>();
                        else if (ex.w2_bits == 3) run_g.template operator()<3>();
                    } else if constexpr (BITS_MODE == 215) {
                        if (ex.w2_bits == 2)       run_g.template operator()<2>();
                        else if (ex.w2_bits == 15) run_g.template operator()<15>();
                    } else if constexpr (BITS_MODE == 253) {
                        if (ex.w2_bits == 25)     run_g.template operator()<25>();
                        else if (ex.w2_bits == 3) run_g.template operator()<3>();
                    } else {
                        switch (ex.w2_bits) {
                            case 1: run_g.template operator()<1>(); break;
                            case 2: run_g.template operator()<2>(); break;
                            case 3: run_g.template operator()<3>(); break;
                            case 4: run_g.template operator()<4>(); break;
                            case 5: run_g.template operator()<5>(); break;
                            case 6: run_g.template operator()<6>(); break;
                            case 8: run_g.template operator()<8>(); break;
                            case 15: run_g.template operator()<15>(); break;
                            case 25: run_g.template operator()<25>(); break;
                            case 35: run_g.template operator()<35>(); break;
                            default: break;
                        }
                    }
                }
            };
            if (do_a1_lds) {
                if (x_prefetch) run_loop.template operator()<true, true>();
                else            run_loop.template operator()<false, true>();
            } else {
                if (x_prefetch) run_loop.template operator()<true, false>();
                else            run_loop.template operator()<false, false>();
            }

#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < cnt) {
                    acc0_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_0[m], 1);
                    acc0_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_0[m], 2);
                    acc1_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_0[m], 1);
                    acc1_0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_0[m], 2);
                    acc0_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_1[m], 1);
                    acc0_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0_1[m], 2);
                    acc1_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_1[m], 1);
                    acc1_1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1_1[m], 2);
                    if ((lane & 3) == 0) {
                        const int r = lane >> 2;
                        float* dst = partials + (static_cast<size_t>(kp) * static_cast<size_t>(total_pairs) + static_cast<size_t>(pair_ids[m])) * static_cast<size_t>(L) + (nt0 << 4);
                        dst[r]      = acc0_0[m];
                        dst[r + 8]  = acc1_0[m];
                        dst[r + 16] = acc0_1[m];
                        dst[r + 24] = acc1_1[m];
                    }
                }
            }
        }
        }
        if (persistent && did_a1_lds && uk + step_uk < total_uk) {
            __syncthreads();
        }
    }

    if constexpr (FUSED_REDUCE) {
        if (my_arr > 0) {
            const int n_other = other_num_uniq ? *other_num_uniq : 0;
            const int total_arr = (num_u + n_other * other_arr_mult) * k_grid;
            auto* s_acc = reinterpret_cast<float (*)[128]>(s_w2_smem_u4);
            nc_exl3_w2_fused_epilogue_sacc_n(
                s_acc, partials, topk_ids_out, topk_w_out, experts, y_out_f32,
                done_counters, nb, total_arr, my_arr, L, M_out, K_out, E, k_grid, add_to_y);
        }
    }
}

template <int BITS_MODE = 0, bool NT = false, bool FUSED_REDUCE = false, bool VARA2 = true>
__global__ __launch_bounds__(128)
void nemochonk_exl3_moe_w2_splitk_2n_kernel(
    const half* __restrict__ in_rot,
    const int32_t* __restrict__ topk_ids,
    const Exl3MoeExpertDev* __restrict__ experts,
    float* __restrict__ partials,
    int K_DIM, int N_DIM, int total_pairs, int E, int k_grid,
    const int32_t* __restrict__ topk_ids_out = nullptr,
    const float* __restrict__ topk_w_out = nullptr,
    float* __restrict__ y_out_f32 = nullptr,
    uint32_t* __restrict__ done_counters = nullptr,
    int M_out = 1,
    int K_out = 1,
    bool add_to_y = false,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb   = blockIdx.x;
    const int nt0  = (nb << 3) + (warp << 1);
    const int kp   = blockIdx.y;
    const int pair = blockIdx.z;
    const int n_tiles = N_DIM >> 4;
    if constexpr (!FUSED_REDUCE) {
        if (nt0 + 1 >= n_tiles || pair >= total_pairs) return;
    }

    if (nt0 + 1 < n_tiles && pair < total_pairs) {
        const int e = topk_ids[pair];
        if (e >= 0 && e < E && experts[e].w2_trellis != nullptr) {
            const Exl3MoeExpertDev& ex = experts[e];
            const int total_kt = K_DIM >> 4;
            const int kt_per   = (total_kt + k_grid - 1) / k_grid;
            const int k_start  = kp * kt_per;
            const int k_end    = min(total_kt, k_start + kt_per);

            const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w2_trellis));
            const uint32_t* x_u32_base  = reinterpret_cast<const uint32_t*>(
                in_rot + static_cast<size_t>(pair) * static_cast<size_t>(K_DIM));

            float acc0_0 = 0.0f, acc1_0 = 0.0f, acc0_1 = 0.0f, acc1_1 = 0.0f;
            if (k_start < k_end) {
                auto run_b = [&]<int B>() {
                    nc_exl3_splitk_tile_loop_2n<B, NT, VARA2>(trellis_u32, x_u32_base, n_tiles, nt0, k_start, k_end, lane, acc0_0, acc1_0, acc0_1, acc1_1);
                };
                if constexpr (BITS_MODE == 2)      run_b.template operator()<2>();
                else if constexpr (BITS_MODE == 3) run_b.template operator()<3>();
                else if constexpr (BITS_MODE == 15) run_b.template operator()<15>();
                else if constexpr (BITS_MODE == 23) {
                    if (ex.w2_bits == 2)      run_b.template operator()<2>();
                    else if (ex.w2_bits == 3) run_b.template operator()<3>();
                } else if constexpr (BITS_MODE == 215) {
                    if (ex.w2_bits == 2)       run_b.template operator()<2>();
                    else if (ex.w2_bits == 15) run_b.template operator()<15>();
                } else if constexpr (BITS_MODE == 253) {
                    if (ex.w2_bits == 25)     run_b.template operator()<25>();
                    else if (ex.w2_bits == 3) run_b.template operator()<3>();
                } else {
                    switch (ex.w2_bits) {
                        case 1: run_b.template operator()<1>(); break;
                        case 2: run_b.template operator()<2>(); break;
                        case 3: run_b.template operator()<3>(); break;
                        case 4: run_b.template operator()<4>(); break;
                        case 5: run_b.template operator()<5>(); break;
                        case 6: run_b.template operator()<6>(); break;
                        case 8: run_b.template operator()<8>(); break;
                        case 15: run_b.template operator()<15>(); break;
                        case 25: run_b.template operator()<25>(); break;
                        case 35: run_b.template operator()<35>(); break;
                        default: break;
                    }
                }
            }

            acc0_0 += __shfl_xor_sync(0xFFFFFFFFu, acc0_0, 1); acc0_0 += __shfl_xor_sync(0xFFFFFFFFu, acc0_0, 2);
            acc1_0 += __shfl_xor_sync(0xFFFFFFFFu, acc1_0, 1); acc1_0 += __shfl_xor_sync(0xFFFFFFFFu, acc1_0, 2);
            acc0_1 += __shfl_xor_sync(0xFFFFFFFFu, acc0_1, 1); acc0_1 += __shfl_xor_sync(0xFFFFFFFFu, acc0_1, 2);
            acc1_1 += __shfl_xor_sync(0xFFFFFFFFu, acc1_1, 1); acc1_1 += __shfl_xor_sync(0xFFFFFFFFu, acc1_1, 2);
            if ((lane & 3) == 0) {
                const int r = lane >> 2;
                float* dst = partials + (static_cast<size_t>(kp) * static_cast<size_t>(total_pairs) + static_cast<size_t>(pair)) * static_cast<size_t>(N_DIM) + (nt0 << 4);
                dst[r]      = acc0_0;
                dst[r + 8]  = acc1_0;
                dst[r + 16] = acc0_1;
                dst[r + 24] = acc1_1;
            }
        }
    }

    if constexpr (FUSED_REDUCE) {
        nc_exl3_w2_fused_epilogue_static(
            partials, topk_ids_out, topk_w_out, experts, y_out_f32,
            done_counters, nb, k_grid * total_pairs, N_DIM, M_out, K_out, E, k_grid, add_to_y);
    }
}

// Two-bucket cnt==1 2N W2 Kernel (zero a1_lds, zero s_out, minimal VGPRs, VarA direct-L1 2b!)
// When FUSED_REDUCE=true, shares done_counters with uniq_m grouped W2 via other_num_uniq/other_arr_mult.
template <int BITS_MODE = 0, bool NT = false, bool VARA2 = true, bool FUSED_REDUCE = false>
__global__ __launch_bounds__(128)
void nemochonk_exl3_moe_w2_splitk_2n_uniq1_kernel(
    const half* __restrict__ in_rot,
    const int32_t* __restrict__ num_uniq1,
    const int32_t* __restrict__ uniq1_e,
    const int32_t* __restrict__ uniq1_pair,
    const Exl3MoeExpertDev* __restrict__ experts,
    float* __restrict__ partials,
    int K_DIM, int N_DIM, int total_pairs, int E, int k_grid,
    const int32_t* __restrict__ topk_ids_out = nullptr,
    const float* __restrict__ topk_w_out = nullptr,
    float* __restrict__ y_out_f32 = nullptr,
    uint32_t* __restrict__ done_counters = nullptr,
    int M_out = 1,
    int K_out = 1,
    bool add_to_y = false,
    const int32_t* __restrict__ other_num_uniq = nullptr,
    int other_arr_mult = 0,
    bool persistent = false)
{
    const int n1 = *num_uniq1;
    if (n1 <= 0) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb   = blockIdx.x;
    const int nt0  = (nb << 3) + (warp << 1);
    const int n_tiles = N_DIM >> 4;
    if constexpr (!FUSED_REDUCE) {
        if (nt0 + 1 >= n_tiles) return;
    }

    const int total_kt = K_DIM >> 4;
    const int kt_per   = (total_kt + k_grid - 1) / k_grid;
    const int total_uk = persistent ? (n1 * k_grid) : 1;
    const int start_uk = persistent ? static_cast<int>(blockIdx.y) : 0;
    const int step_uk  = persistent ? static_cast<int>(gridDim.y) : 1;
    int my_arr = 0;
    for (int uk = start_uk; uk < total_uk; uk += step_uk) {
        const int kp = persistent ? (uk % k_grid) : static_cast<int>(blockIdx.y);
        const int u  = persistent ? (uk / k_grid) : static_cast<int>(blockIdx.z);
        if (!persistent && u >= n1) return;
        ++my_arr;

        const int e    = uniq1_e[u];
        const int pair = uniq1_pair[u];
        const int k_start  = kp * kt_per;
        const int k_end    = min(total_kt, k_start + kt_per);

        if (nt0 + 1 < n_tiles && e >= 0 && e < E && experts[e].w2_trellis != nullptr && k_start < k_end) {
        const Exl3MoeExpertDev& ex = experts[e];
        const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w2_trellis));
        const uint32_t* x_u32_base  = reinterpret_cast<const uint32_t*>(
            in_rot + static_cast<size_t>(pair) * static_cast<size_t>(K_DIM));

        float acc0_0 = 0.0f, acc1_0 = 0.0f, acc0_1 = 0.0f, acc1_1 = 0.0f;
        auto run_b = [&]<int B>() {
            // W41-1: keep uniq1 1-deep on 1.5b so it stays <=96 VGPR (16 w/S); M=1 keeps 3-deep (VG=94, 16 w/S).
            nc_exl3_splitk_tile_loop_2n<B, NT, VARA2, false>(trellis_u32, x_u32_base, n_tiles, nt0, k_start, k_end, lane, acc0_0, acc1_0, acc0_1, acc1_1);
        };
        if constexpr (BITS_MODE == 2)      run_b.template operator()<2>();
        else if constexpr (BITS_MODE == 3) run_b.template operator()<3>();
        else if constexpr (BITS_MODE == 15) run_b.template operator()<15>();
        else if constexpr (BITS_MODE == 23) {
            if (ex.w2_bits == 2)      run_b.template operator()<2>();
            else if (ex.w2_bits == 3) run_b.template operator()<3>();
        } else if constexpr (BITS_MODE == 215) {
            if (ex.w2_bits == 2)       run_b.template operator()<2>();
            else if (ex.w2_bits == 15) run_b.template operator()<15>();
        } else if constexpr (BITS_MODE == 253) {
            if (ex.w2_bits == 25)     run_b.template operator()<25>();
            else if (ex.w2_bits == 3) run_b.template operator()<3>();
        } else {
            switch (ex.w2_bits) {
                case 1: run_b.template operator()<1>(); break;
                case 2: run_b.template operator()<2>(); break;
                case 3: run_b.template operator()<3>(); break;
                case 4: run_b.template operator()<4>(); break;
                case 5: run_b.template operator()<5>(); break;
                case 6: run_b.template operator()<6>(); break;
                case 8: run_b.template operator()<8>(); break;
                case 15: run_b.template operator()<15>(); break;
                case 25: run_b.template operator()<25>(); break;
                case 35: run_b.template operator()<35>(); break;
                default: break;
            }
        }

        acc0_0 += __shfl_xor_sync(0xFFFFFFFFu, acc0_0, 1); acc0_0 += __shfl_xor_sync(0xFFFFFFFFu, acc0_0, 2);
        acc1_0 += __shfl_xor_sync(0xFFFFFFFFu, acc1_0, 1); acc1_0 += __shfl_xor_sync(0xFFFFFFFFu, acc1_0, 2);
        acc0_1 += __shfl_xor_sync(0xFFFFFFFFu, acc0_1, 1); acc0_1 += __shfl_xor_sync(0xFFFFFFFFu, acc0_1, 2);
        acc1_1 += __shfl_xor_sync(0xFFFFFFFFu, acc1_1, 1); acc1_1 += __shfl_xor_sync(0xFFFFFFFFu, acc1_1, 2);
        if ((lane & 3) == 0) {
            const int r = lane >> 2;
            float* dst = partials + (static_cast<size_t>(kp) * static_cast<size_t>(total_pairs) + static_cast<size_t>(pair)) * static_cast<size_t>(N_DIM) + (nt0 << 4);
            dst[r]      = acc0_0;
            dst[r + 8]  = acc1_0;
            dst[r + 16] = acc0_1;
            dst[r + 24] = acc1_1;
        }
        }
    }

    if constexpr (FUSED_REDUCE) {
        if (my_arr > 0) {
            const int n_other = other_num_uniq ? *other_num_uniq : 0;
            const int total_arr = (n1 + n_other * other_arr_mult) * k_grid;
            nc_exl3_w2_fused_epilogue_static_n(
                partials, topk_ids_out, topk_w_out, experts, y_out_f32,
                done_counters, nb, total_arr, my_arr, N_DIM, M_out, K_out, E, k_grid, add_to_y);
        }
    }
}

// Two-bucket cnt==1 1N W2 fallback (used when (L & 127) != 0 or NEFON_EXL3_W2_2N_MB=0)
// When FUSED_REDUCE=true, shares done_counters with uniq_m grouped W2 via other_num_uniq/other_arr_mult.
template <int BITS_MODE = 0, bool NT = false, bool VARA2 = true, bool FUSED_REDUCE = false>
__global__ __launch_bounds__(128)
void nemochonk_exl3_moe_w2_splitk_uniq1_kernel(
    const half* __restrict__ in_rot,
    const int32_t* __restrict__ num_uniq1,
    const int32_t* __restrict__ uniq1_e,
    const int32_t* __restrict__ uniq1_pair,
    const Exl3MoeExpertDev* __restrict__ experts,
    float* __restrict__ partials,
    int K_DIM, int N_DIM, int total_pairs, int E, int k_grid,
    const int32_t* __restrict__ topk_ids_out = nullptr,
    const float* __restrict__ topk_w_out = nullptr,
    float* __restrict__ y_out_f32 = nullptr,
    uint32_t* __restrict__ done_counters = nullptr,
    int M_out = 1,
    int K_out = 1,
    bool add_to_y = false,
    const int32_t* __restrict__ other_num_uniq = nullptr,
    int other_arr_mult = 0)
{
    const int u  = blockIdx.z;
    const int n1 = *num_uniq1;
    if (n1 <= 0 || u >= n1) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt   = blockIdx.x * 4 + warp;
    const int kp   = blockIdx.y;
    const int n_tiles = N_DIM >> 4;
    if constexpr (!FUSED_REDUCE) {
        if (nt >= n_tiles) return;
    }

    const int e    = uniq1_e[u];
    const int pair = uniq1_pair[u];
    const int total_kt = K_DIM >> 4;
    const int kt_per   = (total_kt + k_grid - 1) / k_grid;
    const int k_start  = kp * kt_per;
    const int k_end    = min(total_kt, k_start + kt_per);

    if (nt < n_tiles && e >= 0 && e < E && experts[e].w2_trellis != nullptr && k_start < k_end) {
        const Exl3MoeExpertDev& ex = experts[e];
        const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(ex.w2_trellis));
        const uint32_t* x_u32_base  = reinterpret_cast<const uint32_t*>(
            in_rot + static_cast<size_t>(pair) * static_cast<size_t>(K_DIM));

        float acc0 = 0.0f, acc1 = 0.0f;
        auto run_b = [&]<int B>() {
            nc_exl3_splitk_tile_loop<B, NT, VARA2>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1);
        };
        if constexpr (BITS_MODE == 2)      run_b.template operator()<2>();
        else if constexpr (BITS_MODE == 3) run_b.template operator()<3>();
        else if constexpr (BITS_MODE == 15) run_b.template operator()<15>();
        else if constexpr (BITS_MODE == 23) {
            if (ex.w2_bits == 2)      run_b.template operator()<2>();
            else if (ex.w2_bits == 3) run_b.template operator()<3>();
        } else if constexpr (BITS_MODE == 215) {
            if (ex.w2_bits == 2)       run_b.template operator()<2>();
            else if (ex.w2_bits == 15) run_b.template operator()<15>();
        } else if constexpr (BITS_MODE == 253) {
            if (ex.w2_bits == 25)     run_b.template operator()<25>();
            else if (ex.w2_bits == 3) run_b.template operator()<3>();
        } else {
            switch (ex.w2_bits) {
                case 1: run_b.template operator()<1>(); break;
                case 2: run_b.template operator()<2>(); break;
                case 3: run_b.template operator()<3>(); break;
                case 4: run_b.template operator()<4>(); break;
                case 5: run_b.template operator()<5>(); break;
                case 6: run_b.template operator()<6>(); break;
                case 8: run_b.template operator()<8>(); break;
                case 15: run_b.template operator()<15>(); break;
                case 25: run_b.template operator()<25>(); break;
                case 35: run_b.template operator()<35>(); break;
                default: break;
            }
        }

        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1); acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
        acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1); acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);
        if ((lane & 3) == 0) {
            const int r = lane >> 2;
            float* dst = partials + (static_cast<size_t>(kp) * static_cast<size_t>(total_pairs) + static_cast<size_t>(pair)) * static_cast<size_t>(N_DIM) + (nt << 4);
            dst[r]     = acc0;
            dst[r + 8] = acc1;
        }
    }

    if constexpr (FUSED_REDUCE) {
        const int n_other = other_num_uniq ? *other_num_uniq : 0;
        const int total_arr = (n1 * 2 + n_other * other_arr_mult) * k_grid;
        nc_exl3_w2_fused_epilogue_static(
            partials, topk_ids_out, topk_w_out, experts, y_out_f32,
            done_counters, blockIdx.x >> 1, total_arr, N_DIM, M_out, K_out, E, k_grid, add_to_y);
    }
}

// Stage 1 (fallback): Per-pair input scaling by expert w1_suh + WHT-128 -> FP16 [total_pairs, L]
__global__ __launch_bounds__(128)
void nemochonk_exl3_moe_prerot_x_kernel(
    const float* __restrict__ x_f32,                 // [M, L]
    const int32_t* __restrict__ topk_ids,            // [M * K]
    const Exl3MoeExpertDev* __restrict__ experts,    // [E]
    half* __restrict__ x_rot,                        // [M * K, L]
    int L, int K, int E)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kb   = blockIdx.x * 4 + warp;
    if (kb >= (L >> 7)) return;

    const int pair = blockIdx.y;
    const int e    = topk_ids[pair];
    if (e < 0 || e >= E) return;
    const Exl3MoeExpertDev& ex = experts[e];
    if (!ex.w1_trellis || !ex.w1_suh) return;

    const int tok = pair / K;
    const int col = (kb << 7) + (lane << 2);

    const float4 xf = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(tok) * static_cast<size_t>(L) + col);
    const uint2 sv  = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w1_suh + col));
    const half2 s0  = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1  = *reinterpret_cast<const half2*>(&sv.y);

    float v0 = xf.x * __low2float(s0);
    float v1 = xf.y * __high2float(s0);
    float v2 = xf.z * __low2float(s1);
    float v3 = xf.w * __high2float(s1);
    hf::wht128_warp_f32(v0, v1, v2, v3, lane);

    uint2 ov;
    const half2 o0 = __floats2half2_rn(v0, v1);
    const half2 o1 = __floats2half2_rn(v2, v3);
    ov.x = *reinterpret_cast<const uint32_t*>(&o0);
    ov.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(x_rot + static_cast<size_t>(pair) * static_cast<size_t>(L) + col) = ov;
}

// Stage 2 & 4: Uniform-CTA mixed-BPW Split-K EXL3 GEMV for W1 (IS_W2=false) or W2 (IS_W2=true)
template <bool IS_W2, int BITS_MODE = 0, bool NT = false, bool FUSED_REDUCE = false>
__global__ __launch_bounds__(128)
void nemochonk_exl3_moe_splitk_kernel(
    const half* __restrict__ in_rot,                 // [total_pairs, K_DIM]
    const int32_t* __restrict__ topk_ids,            // [total_pairs]
    const Exl3MoeExpertDev* __restrict__ experts,    // [E]
    float* __restrict__ partials,                    // [k_grid, total_pairs, N_DIM]
    int K_DIM, int N_DIM, int total_pairs, int E, int k_grid,
    const int32_t* __restrict__ topk_ids_out = nullptr,
    const float* __restrict__ topk_w_out = nullptr,
    float* __restrict__ y_out_f32 = nullptr,
    uint32_t* __restrict__ done_counters = nullptr,
    int M_out = 1,
    int K_out = 1,
    bool add_to_y = false,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt   = blockIdx.x * 4 + warp;
    const int kp   = blockIdx.y;
    const int pair = blockIdx.z;
    const int n_tiles = N_DIM >> 4;
    if constexpr (!(IS_W2 && FUSED_REDUCE)) {
        if (nt >= n_tiles || pair >= total_pairs) return;
    }

    if (nt < n_tiles && pair < total_pairs) {
        const int e = topk_ids[pair];
        if (e >= 0 && e < E) {
            const Exl3MoeExpertDev& ex = experts[e];
            const uint16_t* trellis = IS_W2 ? ex.w2_trellis : ex.w1_trellis;
            if (trellis != nullptr) {
                const int bits = IS_W2 ? ex.w2_bits : ex.w1_bits;

                const int total_kt = K_DIM >> 4;
                const int kt_per   = (total_kt + k_grid - 1) / k_grid;
                const int k_start  = kp * kt_per;
                const int k_end    = min(total_kt, k_start + kt_per);

                const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(trellis));
                const uint32_t* x_u32_base = reinterpret_cast<const uint32_t*>(
                    in_rot + static_cast<size_t>(pair) * static_cast<size_t>(K_DIM));

                float acc0 = 0.0f, acc1 = 0.0f;
                if (k_start < k_end) {
                    if constexpr (BITS_MODE == 2) {
                        nc_exl3_splitk_tile_loop<2, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1);
                    } else if constexpr (BITS_MODE == 3) {
                        nc_exl3_splitk_tile_loop<3, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1);
                    } else if constexpr (BITS_MODE == 15) {
                        nc_exl3_splitk_tile_loop<15, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1);
                    } else if constexpr (BITS_MODE == 23) {
                        if (bits == 2) {
                            nc_exl3_splitk_tile_loop<2, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1);
                        } else if (bits == 3) {
                            nc_exl3_splitk_tile_loop<3, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1);
                        }
                    } else if constexpr (BITS_MODE == 215) {
                        if (bits == 2) {
                            nc_exl3_splitk_tile_loop<2, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1);
                        } else if (bits == 15) {
                            nc_exl3_splitk_tile_loop<15, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1);
                        }
                    } else if constexpr (BITS_MODE == 253) {
                        if (bits == 25) {
                            nc_exl3_splitk_tile_loop<25, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1);
                        } else if (bits == 3) {
                            nc_exl3_splitk_tile_loop<3, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1);
                        }
                    } else {
                        switch (bits) {
                            case 1: nc_exl3_splitk_tile_loop<1, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1); break;
                            case 2: nc_exl3_splitk_tile_loop<2, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1); break;
                            case 3: nc_exl3_splitk_tile_loop<3, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1); break;
                            case 4: nc_exl3_splitk_tile_loop<4, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1); break;
                            case 5: nc_exl3_splitk_tile_loop<5, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1); break;
                            case 6: nc_exl3_splitk_tile_loop<6, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1); break;
                            case 8: nc_exl3_splitk_tile_loop<8, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1); break;
                            case 15: nc_exl3_splitk_tile_loop<15, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1); break;
                            case 25: nc_exl3_splitk_tile_loop<25, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1); break;
                            case 35: nc_exl3_splitk_tile_loop<35, NT>(trellis_u32, x_u32_base, n_tiles, nt, k_start, k_end, lane, acc0, acc1); break;
                            default: break;
                        }
                    }
                }

                acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
                acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
                acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
                acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);
                if ((lane & 3) == 0) {
                    const int r = lane >> 2;
                    float* dst = partials + (static_cast<size_t>(kp) * static_cast<size_t>(total_pairs) + static_cast<size_t>(pair)) * static_cast<size_t>(N_DIM) + (nt << 4);
                    dst[r]     = acc0;
                    dst[r + 8] = acc1;
                }
            }
        }
    }

    if constexpr (IS_W2 && FUSED_REDUCE) {
        nc_exl3_w2_fused_epilogue_static(
            partials, topk_ids_out, topk_w_out, experts, y_out_f32,
            done_counters, blockIdx.x >> 1, k_grid * total_pairs * 2, N_DIM, M_out, K_out, E, k_grid, add_to_y);
    }
}

// Stage 3: Fused W1 split-K reduce + WHT-128 + w1_svh + clamped_relu2 + w2_suh + WHT-128 -> FP16 [total_pairs, FF]
__global__ __launch_bounds__(128)
void nemochonk_exl3_moe_w1_reduce_relu2_rot_kernel(
    const float* __restrict__ partials,              // [k_grid, total_pairs, FF]
    const int32_t* __restrict__ topk_ids,            // [total_pairs]
    const Exl3MoeExpertDev* __restrict__ experts,    // [E]
    half* __restrict__ a1_rot,                       // [total_pairs, FF]
    int FF, int total_pairs, int E, int k_grid,
    float clamp_scale)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb   = blockIdx.x * 4 + warp;
    if (nb >= (FF >> 7)) return;

    const int pair = blockIdx.y;
    const int e    = topk_ids[pair];
    if (e < 0 || e >= E) return;
    const Exl3MoeExpertDev& ex = experts[e];
    if (!ex.w1_trellis || !ex.w1_svh || !ex.w2_suh) return;

    const int col = (nb << 7) + (lane << 2);
    const size_t stride_kp = static_cast<size_t>(total_pairs) * static_cast<size_t>(FF);
    const float* pp = partials + static_cast<size_t>(pair) * static_cast<size_t>(FF) + col;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    for (int kp = 0; kp < k_grid; ++kp) {
        const float4 f = *reinterpret_cast<const float4*>(pp + static_cast<size_t>(kp) * stride_kp);
        v0 += f.x; v1 += f.y; v2 += f.z; v3 += f.w;
    }
    hf::wht128_warp_f32(v0, v1, v2, v3, lane);

    const uint2 sv = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w1_svh + col));
    const uint2 du = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w2_suh + col));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
    const half2 u0 = *reinterpret_cast<const half2*>(&du.x), u1 = *reinterpret_cast<const half2*>(&du.y);

    float d0 = nemochonk_clamped_relu2(v0 * __low2float(s0),  clamp_scale) * __low2float(u0);
    float d1 = nemochonk_clamped_relu2(v1 * __high2float(s0), clamp_scale) * __high2float(u0);
    float d2 = nemochonk_clamped_relu2(v2 * __low2float(s1),  clamp_scale) * __low2float(u1);
    float d3 = nemochonk_clamped_relu2(v3 * __high2float(s1), clamp_scale) * __high2float(u1);
    hf::wht128_warp_f32(d0, d1, d2, d3, lane);

    uint2 ov;
    const half2 o0 = __floats2half2_rn(d0, d1);
    const half2 o1 = __floats2half2_rn(d2, d3);
    ov.x = *reinterpret_cast<const uint32_t*>(&o0);
    ov.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(a1_rot + static_cast<size_t>(pair) * static_cast<size_t>(FF) + col) = ov;
}

// Stage 5: Deterministic W2 split-K reduce + WHT-128 + w2_svh * weight -> y_out_f32 [M, L] (zero atomics!)
__global__ __launch_bounds__(256)
void nemochonk_exl3_moe_w2_reduce_kernel(
    const float* __restrict__ partials,              // [k_grid, M * K, L]
    const int32_t* __restrict__ topk_ids,            // [M * K]
    const float* __restrict__ topk_w,                // [M * K]
    const Exl3MoeExpertDev* __restrict__ experts,    // [E]
    float* __restrict__ y_out_f32,                   // [M, L]
    int L, int M, int K, int E, int k_grid,
    bool add_to_y,
    const int32_t* __restrict__ pair_to_slot = nullptr,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    __shared__ float s_acc[8][128];
    const int nb   = blockIdx.x;
    const int m    = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int loc  = lane << 2;
    const int col  = (nb << 7) + loc;
    const int total_pairs = M * K;
    const size_t stride_kp = static_cast<size_t>(total_pairs) * static_cast<size_t>(L);

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    for (int ks = warp; ks < K; ks += 8) {
        const int pair = m * K + ks;
        const int e    = topk_ids[pair];
        if (e < 0 || e >= E) continue;
        const Exl3MoeExpertDev& ex = experts[e];
        if (!ex.w2_trellis || !ex.w2_svh) continue;
        const float wt = topk_w[pair];
        const int p_slot = pair_to_slot ? pair_to_slot[pair] : pair;

        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        const float* pp = partials + static_cast<size_t>(p_slot) * static_cast<size_t>(L) + col;
        if (k_grid == 8) {
            const float4 f0 = *reinterpret_cast<const float4*>(pp + 0 * stride_kp);
            const float4 f1 = *reinterpret_cast<const float4*>(pp + 1 * stride_kp);
            const float4 f2 = *reinterpret_cast<const float4*>(pp + 2 * stride_kp);
            const float4 f3 = *reinterpret_cast<const float4*>(pp + 3 * stride_kp);
            const float4 f4 = *reinterpret_cast<const float4*>(pp + 4 * stride_kp);
            const float4 f5 = *reinterpret_cast<const float4*>(pp + 5 * stride_kp);
            const float4 f6 = *reinterpret_cast<const float4*>(pp + 6 * stride_kp);
            const float4 f7 = *reinterpret_cast<const float4*>(pp + 7 * stride_kp);
            v0 = ((f0.x + f1.x) + (f2.x + f3.x)) + ((f4.x + f5.x) + (f6.x + f7.x));
            v1 = ((f0.y + f1.y) + (f2.y + f3.y)) + ((f4.y + f5.y) + (f6.y + f7.y));
            v2 = ((f0.z + f1.z) + (f2.z + f3.z)) + ((f4.z + f5.z) + (f6.z + f7.z));
            v3 = ((f0.w + f1.w) + (f2.w + f3.w)) + ((f4.w + f5.w) + (f6.w + f7.w));
        } else if (k_grid == 4) {
            const float4 f0 = *reinterpret_cast<const float4*>(pp + 0 * stride_kp);
            const float4 f1 = *reinterpret_cast<const float4*>(pp + 1 * stride_kp);
            const float4 f2 = *reinterpret_cast<const float4*>(pp + 2 * stride_kp);
            const float4 f3 = *reinterpret_cast<const float4*>(pp + 3 * stride_kp);
            v0 = (f0.x + f1.x) + (f2.x + f3.x);
            v1 = (f0.y + f1.y) + (f2.y + f3.y);
            v2 = (f0.z + f1.z) + (f2.z + f3.z);
            v3 = (f0.w + f1.w) + (f2.w + f3.w);
        } else if (k_grid == 1) {
            const float4 f0 = *reinterpret_cast<const float4*>(pp);
            v0 = f0.x; v1 = f0.y; v2 = f0.z; v3 = f0.w;
        } else {
            for (int kp = 0; kp < k_grid; ++kp) {
                const float4 f = *reinterpret_cast<const float4*>(pp + static_cast<size_t>(kp) * stride_kp);
                v0 += f.x; v1 += f.y; v2 += f.z; v3 += f.w;
            }
        }
        // NOTE: WHT-128 CANNOT be hoisted outside the expert sum because EXL3 computes
        //   y = sum_k w_k * diag(w2_svh_k) * H(p_k),
        // where diag(w2_svh_k) is per-expert and sits OUTSIDE the Hadamard transform H
        // (and diag(w2_svh_k) does not commute with H).
        hf::wht128_warp_f32(v0, v1, v2, v3, lane);

        const uint2 sv = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w2_svh + col));
        const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
        const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
        sum0 = fmaf(v0 * __low2float(s0),  wt, sum0);
        sum1 = fmaf(v1 * __high2float(s0), wt, sum1);
        sum2 = fmaf(v2 * __low2float(s1),  wt, sum2);
        sum3 = fmaf(v3 * __high2float(s1), wt, sum3);
    }
    *reinterpret_cast<float4*>(&s_acc[warp][loc]) = make_float4(sum0, sum1, sum2, sum3);
    __syncthreads();

    if (warp == 0) {
        const int active = min(8, K);
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        for (int w = 0; w < active; ++w) {
            const float4 f = *reinterpret_cast<const float4*>(&s_acc[w][loc]);
            t0 += f.x; t1 += f.y; t2 += f.z; t3 += f.w;
        }
        float* dst = y_out_f32 + static_cast<size_t>(m) * static_cast<size_t>(L) + col;
        if (add_to_y) {
            const float4 prev = *reinterpret_cast<const float4*>(dst);
            *reinterpret_cast<float4*>(dst) = make_float4(prev.x + t0, prev.y + t1, prev.z + t2, prev.w + t3);
        } else {
            *reinterpret_cast<float4*>(dst) = make_float4(t0, t1, t2, t3);
        }
    }
}

// 10-warp (320-thread) single-pass W2 reduce for K == 10:
// Eliminates the 2-pass warp tail (warps 0..1 doing 2 serial WHT-128s while 2..7 stall)!
// Bit-exact with the 8-warp reduction tree: ((s0+s8)+(s1+s9))+s2+s3+s4+s5+s6+s7.
__global__ __launch_bounds__(320)
void nemochonk_exl3_moe_w2_reduce_10w_kernel(
    const float* __restrict__ partials,              // [k_grid, M * 10, L]
    const int32_t* __restrict__ topk_ids,            // [M * 10]
    const float* __restrict__ topk_w,                // [M * 10]
    const Exl3MoeExpertDev* __restrict__ experts,    // [E]
    float* __restrict__ y_out_f32,                   // [M, L]
    int L, int M, int E, int k_grid,
    bool add_to_y,
    const int32_t* __restrict__ pair_to_slot = nullptr,
    const int32_t* __restrict__ d_early_stop = nullptr)
{
    MEGA_EARLY_EXIT_IF_STOPPED(d_early_stop);
    __shared__ float s_acc[10][128];
    const int nb   = blockIdx.x;
    const int m    = blockIdx.y;
    const int warp = threadIdx.x >> 5; // 0..9
    const int lane = threadIdx.x & 31;
    const int loc  = lane << 2;
    const int col  = (nb << 7) + loc;
    const int total_pairs = M * 10;
    const size_t stride_kp = static_cast<size_t>(total_pairs) * static_cast<size_t>(L);

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    const int pair = m * 10 + warp;
    const int e    = topk_ids[pair];
    if (e >= 0 && e < E) {
        const Exl3MoeExpertDev& ex = experts[e];
        if (ex.w2_trellis && ex.w2_svh) {
            const float wt = topk_w[pair];
            const int p_slot = pair_to_slot ? pair_to_slot[pair] : pair;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            const float* pp = partials + static_cast<size_t>(p_slot) * static_cast<size_t>(L) + col;
            if (k_grid == 8) {
                const float4 f0 = *reinterpret_cast<const float4*>(pp + 0 * stride_kp);
                const float4 f1 = *reinterpret_cast<const float4*>(pp + 1 * stride_kp);
                const float4 f2 = *reinterpret_cast<const float4*>(pp + 2 * stride_kp);
                const float4 f3 = *reinterpret_cast<const float4*>(pp + 3 * stride_kp);
                const float4 f4 = *reinterpret_cast<const float4*>(pp + 4 * stride_kp);
                const float4 f5 = *reinterpret_cast<const float4*>(pp + 5 * stride_kp);
                const float4 f6 = *reinterpret_cast<const float4*>(pp + 6 * stride_kp);
                const float4 f7 = *reinterpret_cast<const float4*>(pp + 7 * stride_kp);
                v0 = ((f0.x + f1.x) + (f2.x + f3.x)) + ((f4.x + f5.x) + (f6.x + f7.x));
                v1 = ((f0.y + f1.y) + (f2.y + f3.y)) + ((f4.y + f5.y) + (f6.y + f7.y));
                v2 = ((f0.z + f1.z) + (f2.z + f3.z)) + ((f4.z + f5.z) + (f6.z + f7.z));
                v3 = ((f0.w + f1.w) + (f2.w + f3.w)) + ((f4.w + f5.w) + (f6.w + f7.w));
            } else if (k_grid == 4) {
                const float4 f0 = *reinterpret_cast<const float4*>(pp + 0 * stride_kp);
                const float4 f1 = *reinterpret_cast<const float4*>(pp + 1 * stride_kp);
                const float4 f2 = *reinterpret_cast<const float4*>(pp + 2 * stride_kp);
                const float4 f3 = *reinterpret_cast<const float4*>(pp + 3 * stride_kp);
                v0 = (f0.x + f1.x) + (f2.x + f3.x);
                v1 = (f0.y + f1.y) + (f2.y + f3.y);
                v2 = (f0.z + f1.z) + (f2.z + f3.z);
                v3 = (f0.w + f1.w) + (f2.w + f3.w);
            } else if (k_grid == 1) {
                const float4 f0 = *reinterpret_cast<const float4*>(pp);
                v0 = f0.x; v1 = f0.y; v2 = f0.z; v3 = f0.w;
            } else {
                for (int kp = 0; kp < k_grid; ++kp) {
                    const float4 f = *reinterpret_cast<const float4*>(pp + static_cast<size_t>(kp) * stride_kp);
                    v0 += f.x; v1 += f.y; v2 += f.z; v3 += f.w;
                }
            }
            // WHT-128 MUST remain per-expert (diag(w2_svh_k) does not commute with H).
            hf::wht128_warp_f32(v0, v1, v2, v3, lane);

            const uint2 sv = *nc_exl3_as_global(reinterpret_cast<const uint2*>(ex.w2_svh + col));
            const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
            const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
            sum0 = (v0 * __low2float(s0))  * wt;
            sum1 = (v1 * __high2float(s0)) * wt;
            sum2 = (v2 * __low2float(s1))  * wt;
            sum3 = (v3 * __high2float(s1)) * wt;
        }
    }
    *reinterpret_cast<float4*>(&s_acc[warp][loc]) = make_float4(sum0, sum1, sum2, sum3);
    __syncthreads();

    if (warp == 0) {
        const float4 f0 = *reinterpret_cast<const float4*>(&s_acc[0][loc]);
        const float4 f1 = *reinterpret_cast<const float4*>(&s_acc[1][loc]);
        const float4 f2 = *reinterpret_cast<const float4*>(&s_acc[2][loc]);
        const float4 f3 = *reinterpret_cast<const float4*>(&s_acc[3][loc]);
        const float4 f4 = *reinterpret_cast<const float4*>(&s_acc[4][loc]);
        const float4 f5 = *reinterpret_cast<const float4*>(&s_acc[5][loc]);
        const float4 f6 = *reinterpret_cast<const float4*>(&s_acc[6][loc]);
        const float4 f7 = *reinterpret_cast<const float4*>(&s_acc[7][loc]);
        const float4 f8 = *reinterpret_cast<const float4*>(&s_acc[8][loc]);
        const float4 f9 = *reinterpret_cast<const float4*>(&s_acc[9][loc]);
        const float t0 = (((((((f0.x + f8.x) + (f1.x + f9.x)) + f2.x) + f3.x) + f4.x) + f5.x) + f6.x) + f7.x;
        const float t1 = (((((((f0.y + f8.y) + (f1.y + f9.y)) + f2.y) + f3.y) + f4.y) + f5.y) + f6.y) + f7.y;
        const float t2 = (((((((f0.z + f8.z) + (f1.z + f9.z)) + f2.z) + f3.z) + f4.z) + f5.z) + f6.z) + f7.z;
        const float t3 = (((((((f0.w + f8.w) + (f1.w + f9.w)) + f2.w) + f3.w) + f4.w) + f5.w) + f6.w) + f7.w;
        float* dst = y_out_f32 + static_cast<size_t>(m) * static_cast<size_t>(L) + col;
        if (add_to_y) {
            const float4 prev = *reinterpret_cast<const float4*>(dst);
            *reinterpret_cast<float4*>(dst) = make_float4(prev.x + t0, prev.y + t1, prev.z + t2, prev.w + t3);
        } else {
            *reinterpret_cast<float4*>(dst) = make_float4(t0, t1, t2, t3);
        }
    }
}

// Reduce for W2 partials_f16 output (WHT-128 and w2_svh already applied): a weighted sum over K.
// One warp per (token, 128-column block); no LDS, no barrier. K_T = 0 takes K at runtime.
template <int K_T>
__global__ __launch_bounds__(256)
void nemochonk_exl3_moe_w2_reduce_f16_kernel(
    const half* __restrict__ partials,               // [k_grid, M * K, L]
    const int32_t* __restrict__ topk_ids,            // [M * K]
    const float* __restrict__ topk_w,                // [M * K]
    const Exl3MoeExpertDev* __restrict__ experts,    // [E]
    float* __restrict__ y_out_f32,                   // [M, L]
    int L, int M, int K_in, int E, int k_grid,
    bool add_to_y)
{
    constexpr int KB = (K_T > 0) ? K_T : 1;
    const int K      = (K_T > 0) ? K_T : K_in;
    const int lane   = threadIdx.x & 31;
    const int k_blks = L >> 7;
    const int idx    = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    if (idx >= M * k_blks) return;
    const int m   = idx / k_blks;
    const int col = ((idx - m * k_blks) << 7) + (lane << 2);
    const size_t stride_kp = static_cast<size_t>(M) * static_cast<size_t>(K) * static_cast<size_t>(L);

    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    for (int k0 = 0; k0 < K; k0 += KB) {
        const int pair0 = m * K + k0;
        for (int kp = 0; kp < k_grid; ++kp) {
            const half* pp = partials + static_cast<size_t>(kp) * stride_kp
                           + static_cast<size_t>(pair0) * static_cast<size_t>(L) + col;
            int32_t e[KB];
            float wt[KB];
            uint2 pv[KB];
#pragma unroll
            for (int j = 0; j < KB; ++j) {
                e[j]  = topk_ids[pair0 + j];
                wt[j] = topk_w[pair0 + j];
                pv[j] = *reinterpret_cast<const uint2*>(pp + static_cast<size_t>(j) * static_cast<size_t>(L));
            }
#pragma unroll
            for (int j = 0; j < KB; ++j) {
                // Skipped pairs were never written by W2: replace their stale bytes with zero.
                const bool in_range = (e[j] >= 0 && e[j] < E);
                const Exl3MoeExpertDev& ex = experts[in_range ? e[j] : 0];
                const bool have_t = (ex.w2_trellis != nullptr);
                const bool have_s = (ex.w2_svh != nullptr);
                const bool ok = in_range & have_t & have_s;
                pv[j].x = ok ? pv[j].x : 0u;
                pv[j].y = ok ? pv[j].y : 0u;
                const half2 p0 = *reinterpret_cast<const half2*>(&pv[j].x);
                const half2 p1 = *reinterpret_cast<const half2*>(&pv[j].y);
                t0 = fmaf(__low2float(p0),  wt[j], t0);
                t1 = fmaf(__high2float(p0), wt[j], t1);
                t2 = fmaf(__low2float(p1),  wt[j], t2);
                t3 = fmaf(__high2float(p1), wt[j], t3);
            }
        }
    }
    float4* dst = reinterpret_cast<float4*>(y_out_f32 + static_cast<size_t>(m) * static_cast<size_t>(L) + col);
    if (add_to_y) {
        const float4 prev = *dst;
        t0 += prev.x; t1 += prev.y; t2 += prev.z; t3 += prev.w;
    }
    *dst = make_float4(t0, t1, t2, t3);
}

inline void nc_launch_exl3_w2_reduce(
    const float* d_partials,
    const int32_t* d_topk_ids,
    const float* d_topk_weights,
    const Exl3MoeExpertDev* d_experts,
    float* d_y_out_f32,
    int L, int M, int K, int E, int k_grid,
    bool add_to_y,
    bool use_10w,
    const int32_t* d_pair_to_slot,
    cudaStream_t stream,
    const int32_t* d_early_stop = nullptr)
{
    if (use_10w && K == 10) {
        nemochonk_exl3_moe_w2_reduce_10w_kernel<<<dim3(L >> 7, M), 320, 0, stream>>>(
            d_partials, d_topk_ids, d_topk_weights, d_experts, d_y_out_f32,
            L, M, E, k_grid, add_to_y, d_pair_to_slot, d_early_stop);
    } else {
        nemochonk_exl3_moe_w2_reduce_kernel<<<dim3(L >> 7, M), 256, 0, stream>>>(
            d_partials, d_topk_ids, d_topk_weights, d_experts, d_y_out_f32,
            L, M, K, E, k_grid, add_to_y, d_pair_to_slot, d_early_stop);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================
// R10-1 P1: Hybrid MoE G=8 Fused EXL3 Dequant + hipblasGemmStridedBatchedEx
//   - Opt-in via NEFON_MOE_EXL3_ROCB_G8=1 (default 0 -> 100% zero regression).
//   - Crossover threshold NEFON_MOE_EXL3_ROCB_MSTAR (default 128; c_e >= M* hot).
//   - Hot experts (c_e >= M*): sorted descending by c_e, grouped into batches
//     of up to G=8 (auto-shrunk 8->4->2->1 to fit d_exl3_ws_, +0 MiB VRAM!).
//   - Mode=1-H128 semantics (bit-exact Core-v6 mul1 + OP-Diag scales):
//       1) X_rot = H_128(x * w1_suh) -> FP16 [G, M_pad, L]
//       2) W1_eff = H_128_N(dequant(w1_trellis)) -> FP16 [G, FF, L] (2.5b & 3b)
//       3) H1 = StridedBatchedEx(W1_eff^T, X_rot) -> FP32 [G, M_pad, FF]
//       4) A1_rot = H_128(clamped_relu2(H1 * w1_svh) * w2_suh) -> FP16 [G, M_pad, FF]
//       5) W2_eff = H_128_N(dequant(w2_trellis)) -> FP16 [G, L, FF] (2.5b & 3b)
//       6) Y = StridedBatchedEx(W2_eff^T, A1_rot) -> FP32 [G, M_pad, L]
//       7) y_out[tok] += router_w * (Y * w2_svh) via FP32 atomicAdd
//   - Cold tail (0 < c_e < M*): stays 100% on existing W8-6 BITS_MODE=253 / SW_SLOTS=2
//     custom EXL3-WMMA path via filtered d_cold_ids (add_to_y=true).
// ============================================================================
__global__ __launch_bounds__(256)
void nc_exl3_hist_experts_kernel(
    const int32_t* __restrict__ topk_ids, // [total_pairs]
    int32_t* __restrict__ out_counts,     // [E]
    int total_pairs,
    int E,
    int max_expert_pairs = 0)             // upper bound of one expert's pairs (M); 0 = assume total_pairs
{
    __shared__ uint32_t s_cnt_w_u32[8][256]; // 8 KiB warp-privatized uint16 histogram
    __shared__ int32_t  s_cnt[EXL3_PREFILL_LDS_MAX_E];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool use_warp_hist = (E <= 512 && (max_expert_pairs > 0 ? max_expert_pairs : total_pairs) <= 65535);

    if (use_warp_hist) {
        const int e_pairs = (E + 1) >> 1;
        for (int ep = lane; ep < e_pairs; ep += 32) {
            s_cnt_w_u32[warp][ep] = 0u;
        }
        __syncthreads();
        for (int p = tid; p < total_pairs; p += 256) {
            const int e = topk_ids[p];
            if (e >= 0 && e < E) {
                atomicAdd(&s_cnt_w_u32[warp][e >> 1], (e & 1) ? 0x10000u : 1u);
            }
        }
        __syncthreads();
        for (int ep = tid; ep < e_pairs; ep += 256) {
            uint32_t acc0 = 0u, acc1 = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t pk = s_cnt_w_u32[w][ep];
                acc0 += (pk & 0xFFFFu);
                acc1 += (pk >> 16);
            }
            const int e0 = ep << 1;
            out_counts[e0] = static_cast<int32_t>(acc0);
            if (e0 + 1 < E) out_counts[e0 + 1] = static_cast<int32_t>(acc1);
        }
    } else {
        for (int e = tid; e < E; e += 256) s_cnt[e] = 0;
        __syncthreads();
        for (int p = tid; p < total_pairs; p += 256) {
            const int e = topk_ids[p];
            if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
        }
        __syncthreads();
        for (int e = tid; e < E; e += 256) out_counts[e] = s_cnt[e];
    }
}

__global__ __launch_bounds__(256)
void nc_exl3_scatter_hot_pairs_kernel(
    const int32_t* __restrict__ topk_ids,     // [total_pairs]
    const int32_t* __restrict__ exp_hot_slot, // [E]: -1 cold/skip, >=0 hot slot
    const int32_t* __restrict__ hot_off,      // [num_hot]
    int32_t* __restrict__ hot_cur,            // [num_hot] (zero-initialized)
    int32_t* __restrict__ out_hot_pairs,      // [total_hot_pairs]
    int32_t* __restrict__ out_cold_ids,       // [total_pairs]: -1 if hot/invalid, else e
    int total_pairs,
    int E)
{
    const int stride = gridDim.x * blockDim.x;
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < total_pairs; p += stride) {
        const int e = topk_ids[p];
        if (e >= 0 && e < E) {
            const int slot = exp_hot_slot[e];
            if (slot >= 0) {
                const int pos = atomicAdd(&hot_cur[slot], 1);
                out_hot_pairs[hot_off[slot] + pos] = p;
                out_cold_ids[p] = -1;
            } else {
                out_cold_ids[p] = e;
            }
        } else {
            out_cold_ids[p] = -1;
        }
    }
}

// Fused G-expert EXL3 -> row-major [G, N, K] FP16 dequant kernel.
// Handles BITS_MODE=253 ({2.5 bpw (K_BITS=25), 3.0 bpw (K_BITS=3)}), 25, or 3 with
// 1-deep software-pipelined loads, bit-exact Core-v6 mul1 decoding, optional H_128
// folding along N (APPLY_WHT_N=true), and optional svh folding (APPLY_SVH).
template <int BITS_MODE, bool APPLY_WHT_N, bool APPLY_SVH, bool IS_W2>
__global__ __launch_bounds__(256)
void nc_exl3_dequant_group_f16_kernel(
    const Exl3MoeExpertDev* __restrict__ experts, // [E]
    const int32_t* __restrict__ group_e,          // [G]
    half* __restrict__ w_eff_base,                // [G, N, K] row-major FP16
    int K,
    int N,
    int E)
{
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int STRIDE_K = BK + 8; // 72 halfs = 144 B (16-B aligned, low bank conflicts)

    const int g = blockIdx.z;
    const int e = group_e[g];
    if (e < 0 || e >= E) return;
    const Exl3MoeExpertDev& ex = experts[e];
    const uint16_t* trellis = IS_W2 ? ex.w2_trellis : ex.w1_trellis;
    const half*     svh     = IS_W2 ? ex.w2_svh     : ex.w1_svh;
    const int       bits    = IS_W2 ? ex.w2_bits    : ex.w1_bits;
    if (!trellis) return;

    const int bn = blockIdx.x * BN;
    const int bk = blockIdx.y * BK;
    if (bn >= N || bk >= K) return;

    const int tid      = threadIdx.x; // 0..255
    const int warp_id  = tid >> 5;    // 0..7
    const int lane_id  = tid & 31;    // 0..31
    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;
    const int n_loc0   = group_id;
    const int n_loc1   = group_id + 8;
    const int k_loc0   = tid_in_g * 2;
    const int k_loc1   = k_loc0 + 8;
    const int bn0      = warp_id * 16 + n_loc0;
    const int bn1      = warp_id * 16 + n_loc1;

    __shared__ half s_B[BN][STRIDE_K];

    const uint32_t* trellis_u32 = nc_exl3_as_global(reinterpret_cast<const uint32_t*>(trellis));
    const int n_tiles = N >> 4;
    const int nt_idx  = (bn >> 4) + warp_id;
    const int kt_base = bk >> 4;

    auto deq_25 = [&]() {
        constexpr int TILE_U32 = hf::exl3_tile_u32(25); // 20
        const size_t kt_stride = static_cast<size_t>(n_tiles) * TILE_U32;
        const uint32_t* tp = trellis_u32 + static_cast<size_t>(kt_base) * kt_stride
                                         + static_cast<size_t>(nt_idx) * TILE_U32;
        const hf::DqHalfLaneMeta<2> mh(lane_id);
        const uint32_t lo7 = mh.p0 & 31u;
        const uint32_t hi7 = (mh.p0 >> 5) & 31u;
        const uint32_t s7  = (mh.p0 >> 10) & 31u;
        const uint32_t lo3 = (mh.p0 >> 15) & 31u;
        const uint32_t hi3 = (mh.p0 >> 20) & 31u;
        const uint32_t s3  = (mh.p0 >> 25) & 31u;

        uint32_t c_a7 = nc_exl3_ld_weight_global<true>(tp + lo7);
        uint32_t c_b7 = nc_exl3_ld_weight_global<true>(tp + hi7);
        uint32_t c_a3 = nc_exl3_ld_weight_global<true>(tp + lo3);
        uint32_t c_b3 = nc_exl3_ld_weight_global<true>(tp + hi3);
#pragma unroll
        for (int kt_loc = 0; kt_loc < 4; ++kt_loc) {
            uint32_t n_a7 = 0u, n_b7 = 0u, n_a3 = 0u, n_b3 = 0u;
            if (kt_loc < 3) {
                const uint32_t* tpn = tp + static_cast<size_t>(kt_loc + 1) * kt_stride;
                n_a7 = nc_exl3_ld_weight_global<true>(tpn + lo7);
                n_b7 = nc_exl3_ld_weight_global<true>(tpn + hi7);
                n_a3 = nc_exl3_ld_weight_global<true>(tpn + lo3);
                n_b3 = nc_exl3_ld_weight_global<true>(tpn + hi3);
            }
            uint32_t a0, a1, a2, a3;
            nc_dq8_half_from_regs<2>(c_a7, c_b7, c_a3, c_b3, s7, s3, a0, a1, a2, a3);
            const int bk0 = kt_loc * 16 + k_loc0;
            const int bk1 = kt_loc * 16 + k_loc1;
            *reinterpret_cast<uint32_t*>(&s_B[bn0][bk0]) = a0;
            *reinterpret_cast<uint32_t*>(&s_B[bn1][bk0]) = a1;
            *reinterpret_cast<uint32_t*>(&s_B[bn0][bk1]) = a2;
            *reinterpret_cast<uint32_t*>(&s_B[bn1][bk1]) = a3;
            c_a7 = n_a7; c_b7 = n_b7; c_a3 = n_a3; c_b3 = n_b3;
        }
    };

    auto deq_3 = [&]() {
        constexpr int TILE_U32 = hf::exl3_tile_u32(3); // 24
        const size_t kt_stride = static_cast<size_t>(n_tiles) * TILE_U32;
        const uint32_t* tp = trellis_u32 + static_cast<size_t>(kt_base) * kt_stride
                                         + static_cast<size_t>(nt_idx) * TILE_U32;
        const hf::Dq3LaneMeta m3(lane_id);
        uint32_t c0 = nc_exl3_ld_weight_global<true>(tp + m3.idx0);
        uint32_t c1 = nc_exl3_ld_weight_global<true>(tp + m3.idx1);
        uint32_t c2 = nc_exl3_ld_weight_global<true>(tp + m3.idx2);
#pragma unroll
        for (int kt_loc = 0; kt_loc < 4; ++kt_loc) {
            uint32_t n0 = 0u, n1 = 0u, n2 = 0u;
            if (kt_loc < 3) {
                const uint32_t* tpn = tp + static_cast<size_t>(kt_loc + 1) * kt_stride;
                n0 = nc_exl3_ld_weight_global<true>(tpn + m3.idx0);
                n1 = nc_exl3_ld_weight_global<true>(tpn + m3.idx1);
                n2 = nc_exl3_ld_weight_global<true>(tpn + m3.idx2);
            }
            uint32_t a0, a1, a2, a3;
            nc_dq8_3bit_from_regs(c0, c1, c2, m3.sh, a0, a1, a2, a3);
            const int bk0 = kt_loc * 16 + k_loc0;
            const int bk1 = kt_loc * 16 + k_loc1;
            *reinterpret_cast<uint32_t*>(&s_B[bn0][bk0]) = a0;
            *reinterpret_cast<uint32_t*>(&s_B[bn1][bk0]) = a1;
            *reinterpret_cast<uint32_t*>(&s_B[bn0][bk1]) = a2;
            *reinterpret_cast<uint32_t*>(&s_B[bn1][bk1]) = a3;
            c0 = n0; c1 = n1; c2 = n2;
        }
    };

    if constexpr (BITS_MODE == 25) {
        deq_25();
    } else if constexpr (BITS_MODE == 3) {
        deq_3();
    } else {
        if (bits == 25)     deq_25();
        else if (bits == 3) deq_3();
        else                return;
    }

    if constexpr (APPLY_WHT_N) {
        __syncthreads();
        const int row4 = lane_id << 2;
        float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
        if constexpr (APPLY_SVH) {
            if (svh) {
                const uint2 sv = *nc_exl3_as_global(reinterpret_cast<const uint2*>(svh + bn + row4));
                const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
                const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
                sv0 = __low2float(s0);  sv1 = __high2float(s0);
                sv2 = __low2float(s1);  sv3 = __high2float(s1);
            }
        }
#pragma unroll
        for (int cc = 0; cc < 8; ++cc) {
            const int col = warp_id * 8 + cc;
            float v0 = __half2float(s_B[row4 + 0][col]);
            float v1 = __half2float(s_B[row4 + 1][col]);
            float v2 = __half2float(s_B[row4 + 2][col]);
            float v3 = __half2float(s_B[row4 + 3][col]);
            hf::wht128_warp_f32(v0, v1, v2, v3, lane_id);
            if constexpr (APPLY_SVH) {
                v0 *= sv0; v1 *= sv1; v2 *= sv2; v3 *= sv3;
            }
            s_B[row4 + 0][col] = __float2half_rn(v0);
            s_B[row4 + 1][col] = __float2half_rn(v1);
            s_B[row4 + 2][col] = __float2half_rn(v2);
            s_B[row4 + 3][col] = __float2half_rn(v3);
        }
    }
    __syncthreads();

    // Coalesced uint4 (16 B = 8 half) store into w_eff[g, bn..bn+127, bk..bk+63]
    half* w_dst = w_eff_base + static_cast<size_t>(g) * static_cast<size_t>(N) * static_cast<size_t>(K);
    const int c_w    = (tid & 7) << 3;
    const int r_base = tid >> 3;
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int r = r_base + rr * 32;
        *reinterpret_cast<uint4*>(w_dst + static_cast<size_t>(bn + r) * static_cast<size_t>(K) + bk + c_w) =
            *reinterpret_cast<const uint4*>(&s_B[r][c_w]);
    }
}

// Gather + pre-rotate X [M, L] FP32 -> X_rot [G, M_pad, L] FP16 (w1_suh + WHT-128).
// Padding rows (m >= cnt_g) are zero-filled to keep StridedBatchedEx strictly clean.
__global__ __launch_bounds__(256)
void nc_exl3_group_gather_prerot_x_f16_kernel(
    const float* __restrict__ x_f32,              // [M, L]
    const Exl3MoeExpertDev* __restrict__ experts, // [E]
    const int32_t* __restrict__ group_e,          // [G]
    const int32_t* __restrict__ group_cnt,        // [G]
    const int32_t* __restrict__ group_off,        // [G]
    const int32_t* __restrict__ hot_pairs,        // [total_hot_pairs]
    half* __restrict__ x_rot_out,                 // [G, M_pad, L]
    int M_pad,
    int m_off,
    int L,
    int K,
    int E)
{
    const int kb   = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m    = (blockIdx.y << 3) + warp;
    const int g    = blockIdx.z;
    if (m >= M_pad) return;

    const int e = group_e[g];
    if (e < 0 || e >= E) return;
    const Exl3MoeExpertDev& ex = experts[e];
    if (!ex.w1_suh) return;

    const int cnt_rem = group_cnt[g] - m_off;
    const int cnt_g   = (cnt_rem > M_pad) ? M_pad : ((cnt_rem > 0) ? cnt_rem : 0);
    const int loc     = lane << 2;
    const int col     = (kb << 7) + loc;
    half* dst = x_rot_out + (static_cast<size_t>(g) * static_cast<size_t>(M_pad) + static_cast<size_t>(m)) * static_cast<size_t>(L) + col;

    if (m >= cnt_g) {
        *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
        return;
    }

    const int pair = hot_pairs[group_off[g] + m_off + m];
    const int tok  = pair / K;
    const float4 xf = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(tok) * static_cast<size_t>(L) + col);
    const uint2 sv  = __ldg(reinterpret_cast<const uint2*>(ex.w1_suh + col));
    const half2 s0  = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1  = *reinterpret_cast<const half2*>(&sv.y);
    float v0 = xf.x * __low2float(s0);
    float v1 = xf.y * __high2float(s0);
    float v2 = xf.z * __low2float(s1);
    float v3 = xf.w * __high2float(s1);
    hf::wht128_warp_f32(v0, v1, v2, v3, lane);

    const half2 o0 = __floats2half2_rn(v0, v1);
    const half2 o1 = __floats2half2_rn(v2, v3);
    uint2 ov;
    ov.x = *reinterpret_cast<const uint32_t*>(&o0);
    ov.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(dst) = ov;
}

// Fused W1 epilogue: H1 (already H_128-rotated via W1_eff) -> w1_svh -> clamped_relu2
// -> w2_suh -> WHT-128 -> A1_rot [G, M_pad, FF] FP16.
__global__ __launch_bounds__(256)
void nc_exl3_group_h1_to_a1_rot_f16_kernel(
    const float* __restrict__ h1_f32,             // [G, M_pad, FF]
    const Exl3MoeExpertDev* __restrict__ experts, // [E]
    const int32_t* __restrict__ group_e,          // [G]
    const int32_t* __restrict__ group_cnt,        // [G]
    half* __restrict__ a1_rot_out,                // [G, M_pad, FF]
    int M_pad,
    int m_off,
    int FF,
    int E,
    float clamp_scale)
{
    const int nb   = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m    = (blockIdx.y << 3) + warp;
    const int g    = blockIdx.z;
    if (m >= M_pad) return;

    const int e = group_e[g];
    if (e < 0 || e >= E) return;
    const Exl3MoeExpertDev& ex = experts[e];
    if (!ex.w1_svh || !ex.w2_suh) return;

    const int cnt_rem = group_cnt[g] - m_off;
    const int cnt_g   = (cnt_rem > M_pad) ? M_pad : ((cnt_rem > 0) ? cnt_rem : 0);
    const int loc     = lane << 2;
    const int col     = (nb << 7) + loc;
    const size_t idx  = (static_cast<size_t>(g) * static_cast<size_t>(M_pad) + static_cast<size_t>(m)) * static_cast<size_t>(FF) + col;
    half* dst         = a1_rot_out + idx;

    if (m >= cnt_g) {
        *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
        return;
    }

    const float4 f = *reinterpret_cast<const float4*>(h1_f32 + idx);
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(ex.w1_svh + col));
    const uint2 du = __ldg(reinterpret_cast<const uint2*>(ex.w2_suh + col));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
    const half2 u0 = *reinterpret_cast<const half2*>(&du.x), u1 = *reinterpret_cast<const half2*>(&du.y);

    float d0 = nemochonk_clamped_relu2(f.x * __low2float(s0),  clamp_scale) * __low2float(u0);
    float d1 = nemochonk_clamped_relu2(f.y * __high2float(s0), clamp_scale) * __high2float(u0);
    float d2 = nemochonk_clamped_relu2(f.z * __low2float(s1),  clamp_scale) * __low2float(u1);
    float d3 = nemochonk_clamped_relu2(f.w * __high2float(s1), clamp_scale) * __high2float(u1);
    hf::wht128_warp_f32(d0, d1, d2, d3, lane);

    const half2 o0 = __floats2half2_rn(d0, d1);
    const half2 o1 = __floats2half2_rn(d2, d3);
    uint2 ov;
    ov.x = *reinterpret_cast<const uint32_t*>(&o0);
    ov.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(dst) = ov;
}

// Weighted scatter-add Y [G, M_pad, L] FP32 (already H_128-rotated via W2_eff)
// -> y_out_f32[tok] += router_w * (Y * w2_svh). Skips padding rows (m >= cnt_g).
__global__ __launch_bounds__(256)
void nc_exl3_group_scatter_add_f32_kernel(
    const float* __restrict__ y_f32,              // [G, M_pad, L]
    const Exl3MoeExpertDev* __restrict__ experts, // [E]
    const int32_t* __restrict__ group_e,          // [G]
    const int32_t* __restrict__ group_cnt,        // [G]
    const int32_t* __restrict__ group_off,        // [G]
    const int32_t* __restrict__ hot_pairs,        // [total_hot_pairs]
    const float* __restrict__ topk_w,             // [M * K]
    float* __restrict__ y_out_f32,                // [M, L]
    int M_pad,
    int m_off,
    int L,
    int K,
    int E)
{
    const int nb   = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m    = (blockIdx.y << 3) + warp;
    const int g    = blockIdx.z;
    if (m >= M_pad) return;

    const int e = group_e[g];
    if (e < 0 || e >= E) return;
    const Exl3MoeExpertDev& ex = experts[e];
    if (!ex.w2_svh) return;

    const int cnt_rem = group_cnt[g] - m_off;
    const int cnt_g   = (cnt_rem > M_pad) ? M_pad : ((cnt_rem > 0) ? cnt_rem : 0);
    if (m >= cnt_g) return;

    const int loc  = lane << 2;
    const int col  = (nb << 7) + loc;
    const int pair = hot_pairs[group_off[g] + m_off + m];
    const int tok  = pair / K;
    const float wt = topk_w[pair];

    const size_t idx = (static_cast<size_t>(g) * static_cast<size_t>(M_pad) + static_cast<size_t>(m)) * static_cast<size_t>(L) + col;
    const float4 yv  = *reinterpret_cast<const float4*>(y_f32 + idx);
    const uint2 sv   = __ldg(reinterpret_cast<const uint2*>(ex.w2_svh + col));
    const half2 s0   = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1   = *reinterpret_cast<const half2*>(&sv.y);

    float* dst = y_out_f32 + static_cast<size_t>(tok) * static_cast<size_t>(L) + col;
    atomicAdd(dst + 0, (yv.x * __low2float(s0))  * wt);
    atomicAdd(dst + 1, (yv.y * __high2float(s0)) * wt);
    atomicAdd(dst + 2, (yv.z * __low2float(s1))  * wt);
    atomicAdd(dst + 3, (yv.w * __high2float(s1)) * wt);
}

// Fused in-place W1 epilogue (FP16 -> FP16, d_h1_y == d_a1_rot):
// H1 FP16 (already H_128-rotated via W1_eff) -> w1_svh (FP32) -> clamped_relu2
// (clamped <= 256.0f, safe in FP16) -> w2_suh (FP32) -> WHT-128 -> A1_rot FP16 in-place.
// Each warp exclusively owns one contiguous 128-half chunk (g, m, nb) and performs
// the WHT-128 butterfly strictly in registers before writing back to the same address.
__global__ __launch_bounds__(256)
void nc_exl3_group_h1_f16_to_a1_rot_inplace_kernel(
    half* __restrict__ h1_a1_f16,                 // [G, M_pad, FF] read/written in-place
    const Exl3MoeExpertDev* __restrict__ experts, // [E]
    const int32_t* __restrict__ group_e,          // [G]
    const int32_t* __restrict__ group_cnt,        // [G]
    int M_pad,
    int m_off,
    int FF,
    int E,
    float clamp_scale)
{
    const int nb   = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m    = (blockIdx.y << 3) + warp;
    const int g    = blockIdx.z;
    if (m >= M_pad) return;

    const int e = group_e[g];
    if (e < 0 || e >= E) return;
    const Exl3MoeExpertDev& ex = experts[e];
    if (!ex.w1_svh || !ex.w2_suh) return;

    const int cnt_rem = group_cnt[g] - m_off;
    const int cnt_g   = (cnt_rem > M_pad) ? M_pad : ((cnt_rem > 0) ? cnt_rem : 0);
    const int loc     = lane << 2;
    const int col     = (nb << 7) + loc;
    const size_t idx  = (static_cast<size_t>(g) * static_cast<size_t>(M_pad) + static_cast<size_t>(m)) * static_cast<size_t>(FF) + col;
    half* ptr         = h1_a1_f16 + idx;

    if (m >= cnt_g) {
        *reinterpret_cast<uint2*>(ptr) = make_uint2(0u, 0u);
        return;
    }

    const uint2 hv = *reinterpret_cast<const uint2*>(ptr);
    const half2 h0 = *reinterpret_cast<const half2*>(&hv.x);
    const half2 h1 = *reinterpret_cast<const half2*>(&hv.y);
    const uint2 sv = __ldg(reinterpret_cast<const uint2*>(ex.w1_svh + col));
    const uint2 du = __ldg(reinterpret_cast<const uint2*>(ex.w2_suh + col));
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
    const half2 u0 = *reinterpret_cast<const half2*>(&du.x), u1 = *reinterpret_cast<const half2*>(&du.y);

    float d0 = nemochonk_clamped_relu2(__low2float(h0)  * __low2float(s0),  clamp_scale) * __low2float(u0);
    float d1 = nemochonk_clamped_relu2(__high2float(h0) * __high2float(s0), clamp_scale) * __high2float(u0);
    float d2 = nemochonk_clamped_relu2(__low2float(h1)  * __low2float(s1),  clamp_scale) * __low2float(u1);
    float d3 = nemochonk_clamped_relu2(__high2float(h1) * __high2float(s1), clamp_scale) * __high2float(u1);
    hf::wht128_warp_f32(d0, d1, d2, d3, lane);

    const half2 o0 = __floats2half2_rn(d0, d1);
    const half2 o1 = __floats2half2_rn(d2, d3);
    uint2 ov;
    ov.x = *reinterpret_cast<const uint32_t*>(&o0);
    ov.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(ptr) = ov;
}

// Weighted scatter-add Y [G, M_pad, L] FP16 (already H_128-rotated via W2_eff)
// -> y_out_f32[tok] += router_w * (Y * w2_svh). Skips padding rows (m >= cnt_g).
__global__ __launch_bounds__(256)
void nc_exl3_group_scatter_add_f16_to_f32_kernel(
    const half* __restrict__ y_f16,               // [G, M_pad, L]
    const Exl3MoeExpertDev* __restrict__ experts, // [E]
    const int32_t* __restrict__ group_e,          // [G]
    const int32_t* __restrict__ group_cnt,        // [G]
    const int32_t* __restrict__ group_off,        // [G]
    const int32_t* __restrict__ hot_pairs,        // [total_hot_pairs]
    const float* __restrict__ topk_w,             // [M * K]
    float* __restrict__ y_out_f32,                // [M, L]
    int M_pad,
    int m_off,
    int L,
    int K,
    int E)
{
    const int nb   = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m    = (blockIdx.y << 3) + warp;
    const int g    = blockIdx.z;
    if (m >= M_pad) return;

    const int e = group_e[g];
    if (e < 0 || e >= E) return;
    const Exl3MoeExpertDev& ex = experts[e];
    if (!ex.w2_svh) return;

    const int cnt_rem = group_cnt[g] - m_off;
    const int cnt_g   = (cnt_rem > M_pad) ? M_pad : ((cnt_rem > 0) ? cnt_rem : 0);
    if (m >= cnt_g) return;

    const int loc  = lane << 2;
    const int col  = (nb << 7) + loc;
    const int pair = hot_pairs[group_off[g] + m_off + m];
    const int tok  = pair / K;
    const float wt = topk_w[pair];

    const size_t idx = (static_cast<size_t>(g) * static_cast<size_t>(M_pad) + static_cast<size_t>(m)) * static_cast<size_t>(L) + col;
    const uint2 yv   = *reinterpret_cast<const uint2*>(y_f16 + idx);
    const half2 y0   = *reinterpret_cast<const half2*>(&yv.x);
    const half2 y1   = *reinterpret_cast<const half2*>(&yv.y);
    const uint2 sv   = __ldg(reinterpret_cast<const uint2*>(ex.w2_svh + col));
    const half2 s0   = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1   = *reinterpret_cast<const half2*>(&sv.y);

    float* dst = y_out_f32 + static_cast<size_t>(tok) * static_cast<size_t>(L) + col;
    atomicAdd(dst + 0, (__low2float(y0)  * __low2float(s0))  * wt);
    atomicAdd(dst + 1, (__high2float(y0) * __high2float(s0)) * wt);
    atomicAdd(dst + 2, (__low2float(y1)  * __low2float(s1))  * wt);
    atomicAdd(dst + 3, (__high2float(y1) * __high2float(s1)) * wt);
}

// Per-pool lazily allocated 2-stream ping-pong state (destroyed in NemoChonkMoePool::release()).
// Stored in an anonymous-namespace registry keyed by pool pointer so nemochonk_moe_pool.cuh
// requires zero ABI/header changes.
struct RocbPingPongState {
    cudaStream_t dq_stream       = nullptr;
    cudaEvent_t  ev_dq_done[2]   = {nullptr, nullptr};
    cudaEvent_t  ev_gemm_done[2] = {nullptr, nullptr};
    cudaEvent_t  ev_start        = nullptr;
    cudaEvent_t  ev_join         = nullptr;
};

static std::mutex& rocb_pp_registry_mtx() {
    static std::mutex mtx;
    return mtx;
}

static std::vector<std::pair<const void*, RocbPingPongState>>& rocb_pp_registry() {
    static std::vector<std::pair<const void*, RocbPingPongState>> reg;
    return reg;
}

static RocbPingPongState ensure_rocb_pingpong_state(const void* pool_key) {
    std::lock_guard<std::mutex> lk(rocb_pp_registry_mtx());
    auto& reg = rocb_pp_registry();
    for (auto& kv : reg) {
        if (kv.first == pool_key) return kv.second;
    }
    RocbPingPongState st{};
    HF_CUDA_CHECK(cudaStreamCreateWithFlags(&st.dq_stream, cudaStreamNonBlocking));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&st.ev_dq_done[0],   cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&st.ev_dq_done[1],   cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&st.ev_gemm_done[0], cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&st.ev_gemm_done[1], cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&st.ev_start,        cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&st.ev_join,         cudaEventDisableTiming));
    reg.emplace_back(pool_key, st);
    return st;
}

static void destroy_rocb_pingpong_state(const void* pool_key) noexcept {
    RocbPingPongState st{};
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(rocb_pp_registry_mtx());
        auto& reg = rocb_pp_registry();
        for (size_t i = 0; i < reg.size(); ++i) {
            if (reg[i].first == pool_key) {
                st = reg[i].second;
                reg.erase(reg.begin() + static_cast<std::ptrdiff_t>(i));
                found = true;
                break;
            }
        }
    }
    if (!found) return;
    if (st.dq_stream)       (void)cudaStreamSynchronize(st.dq_stream);
    if (st.ev_join)         (void)cudaEventDestroy(st.ev_join);
    if (st.ev_start)        (void)cudaEventDestroy(st.ev_start);
    if (st.ev_gemm_done[1]) (void)cudaEventDestroy(st.ev_gemm_done[1]);
    if (st.ev_gemm_done[0]) (void)cudaEventDestroy(st.ev_gemm_done[0]);
    if (st.ev_dq_done[1])   (void)cudaEventDestroy(st.ev_dq_done[1]);
    if (st.ev_dq_done[0])   (void)cudaEventDestroy(st.ev_dq_done[0]);
    if (st.dq_stream)       (void)cudaStreamDestroy(st.dq_stream);
}

// ---- Tiled-group prefill settings and workspace size (shared by the dispatcher and the boot check) ----
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
static constexpr bool EXL3_PF_GFX11_DEFAULT = true;
#else
static constexpr bool EXL3_PF_GFX11_DEFAULT = false;
#endif

static bool nc_exl3_env_pf_tm128() noexcept {
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
    static const bool v = parse_bool_env("NEFON_EXL3_MOE_PF_TM128", EXL3_PF_GFX11_DEFAULT);
    return v;
#else
    return false;
#endif
}

// Tri-state NEFON_MOE_PREFILL_TILED_GROUPS:
//   unset (-1): auto-enable when M >= 2048 && chunk_ws_bytes(M) > exl3_ws_bytes_ (keeps M=4096 in 1 pass!)
//   0/false   : force OFF
//   1/true    : force ON whenever chunk_ws_bytes(M) > exl3_ws_bytes_ and tp > gp
static int nc_exl3_env_pf_tiled_mode() noexcept {
    static const int v = []() noexcept -> int {
        const char* e = hf::env::get("NEFON_MOE_PREFILL_TILED_GROUPS");
        if (!e || !e[0]) return -1;
        return parse_bool_env("NEFON_MOE_PREFILL_TILED_GROUPS", false) ? 1 : 0;
    }();
    return v;
}

static bool nc_exl3_env_moe_mall_cap() noexcept {
    static const bool v = parse_bool_env("NEFON_EXL3_MOE_MALL_CAP", false);
    return v;
}

static bool nc_exl3_env_pf_nt_explicit() noexcept {
    static const bool v = []() noexcept -> bool {
        const char* e = hf::env::get("NEFON_EXL3_MOE_PF_NT");
        return (e != nullptr && e[0] != '\0');
    }();
    return v;
}

static bool nc_exl3_env_pf_max_grp_pairs_override_set() noexcept {
    static const bool v = []() noexcept -> bool {
        const char* e0 = hf::env::get("NEFON_EXL3_MOE_PF_GRP_PAIRS");
        const char* e1 = hf::env::get("NEFON_EXL3_MOE_PF_MAX_GRP_PAIRS");
        return (e0 != nullptr && e0[0] != '\0') || (e1 != nullptr && e1[0] != '\0');
    }();
    return v;
}

static int nc_exl3_env_pf_max_grp_pairs() noexcept {
    static const int v = []() noexcept -> int {
        // W39-1: opt-in wider tiled-group cap for M_wide=8192 (cuts 10..21 groups -> 4..5 when ws fits).
        if (const char* e = hf::env::get("NEFON_EXL3_MOE_PF_GRP_PAIRS"); e && e[0]) {
            return std::clamp(std::atoi(e), 1024, 32768);
        }
        if (const char* e = hf::env::get("NEFON_EXL3_MOE_PF_MAX_GRP_PAIRS"); e && e[0]) {
            // Strictly clamped to [1024, 8448] so tiled-group workspace never grows beyond legacy sizing.
            return std::clamp(std::atoi(e), 1024, EXL3_PF_MAX_GRP_PAIRS);
        }
        if (nc_exl3_env_moe_mall_cap()) {
            return EXL3_PF_MALL_CAP_PAIRS;
        }
        if (const char* e = hf::env::get("NEFON_EXL3_PF_MAX_GRP_PAIRS"); e && e[0]) {
            return std::clamp(std::atoi(e), 1024, 16384);
        }
        return EXL3_PF_MAX_GRP_PAIRS;
    }();
    return v;
}

// W39-1: Opt-in GPU-event sub-stage profiler for MoE prefill (default 0 = zero overhead).
struct NcMoePfSubprofState {
    bool enabled = false;
    bool ev_ready = false;
    cudaEvent_t ev_t0 = nullptr;
    cudaEvent_t ev_t1 = nullptr;
    int layers = 0;
    int64_t pairs = 0;
    int groups = 0;
    int last_gp_cap = 0;
    int last_n_groups = 0;
    int last_hot_min = 0;
    int last_bm256 = 0;
    int last_bm256_3bkt = 0;
    double total_ms = 0.0;
    double sort_pack_ms = 0.0;
    double w1_gemm_ms = 0.0;
    double w1_post_ms = 0.0;
    double w2_gemm_ms = 0.0;
    double w2_post_ms = 0.0;
    int64_t hot_bm256_tiles = 0;
    int64_t med_bm128_tiles = 0;
    int64_t non_hot_tiles = 0;

    void ensure_events() noexcept {
        if (ev_ready) return;
        if (cudaEventCreate(&ev_t0) == cudaSuccess && cudaEventCreate(&ev_t1) == cudaSuccess) {
            ev_ready = true;
        } else {
            destroy_events();
        }
    }
    void destroy_events() noexcept {
        if (ev_t0) { (void)cudaEventDestroy(ev_t0); ev_t0 = nullptr; }
        if (ev_t1) { (void)cudaEventDestroy(ev_t1); ev_t1 = nullptr; }
        ev_ready = false;
    }
    void print_and_reset(const char* tag) noexcept {
        if (layers <= 0) return;
        std::fprintf(stderr,
            "[nemochonk][moe-pf-subprof] tag=%s layers=%d pairs=%lld groups=%d gp_cap=%d n_grp=%d hot_min=%d bm256=%d(3bkt=%d) | "
            "total=%.1fms | sort_pack=%.1f w1=%.1f w1_post=%.1f w2=%.1f w2_post=%.1f | "
            "hot_bm256_tiles=%lld med_bm128_tiles=%lld non_hot_tiles=%lld\n",
            tag, layers, static_cast<long long>(pairs), groups,
            last_gp_cap, last_n_groups, last_hot_min, last_bm256, last_bm256_3bkt,
            total_ms, sort_pack_ms, w1_gemm_ms, w1_post_ms, w2_gemm_ms, w2_post_ms,
            static_cast<long long>(hot_bm256_tiles),
            static_cast<long long>(med_bm128_tiles),
            static_cast<long long>(non_hot_tiles));
        std::fflush(stderr);
        layers = 0; pairs = 0; groups = 0;
        total_ms = 0.0; sort_pack_ms = 0.0; w1_gemm_ms = 0.0; w1_post_ms = 0.0; w2_gemm_ms = 0.0; w2_post_ms = 0.0;
        hot_bm256_tiles = 0; med_bm128_tiles = 0; non_hot_tiles = 0;
    }
};
static NcMoePfSubprofState g_moe_pf_subprof;

static inline bool nc_moe_pf_subprof_active(cudaStream_t stream) noexcept {
    static const bool env_on = parse_bool_env("NEFON_MOE_PF_SUBPROF", false);
    if (!env_on) return false;
#if defined(__HIP_PLATFORM_AMD__)
    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &cap) != hipSuccess || cap != hipStreamCaptureStatusNone) {
        return false;
    }
#else
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        return false;
    }
#endif
    g_moe_pf_subprof.enabled = true;
    g_moe_pf_subprof.ensure_events();
    return g_moe_pf_subprof.ev_ready;
}

template <typename Fn>
static inline double nc_moe_pf_subprof_time(bool active, cudaStream_t stream, Fn&& fn) {
    if (!active) {
        fn();
        return 0.0;
    }
    (void)cudaEventRecord(g_moe_pf_subprof.ev_t0, stream);
    fn();
    (void)cudaEventRecord(g_moe_pf_subprof.ev_t1, stream);
    (void)cudaEventSynchronize(g_moe_pf_subprof.ev_t1);
    float ms = 0.0f;
    (void)cudaEventElapsedTime(&ms, g_moe_pf_subprof.ev_t0, g_moe_pf_subprof.ev_t1);
    return static_cast<double>(ms);
}

static int nc_exl3_env_pf_hot_min_pairs() noexcept {
    static const int v = []() noexcept -> int {
        if (const char* e = hf::env::get("NEFON_EXL3_MOE_PF_HOT_MIN_PAIRS"); e && e[0]) {
            return std::clamp(std::atoi(e), 128, 256);
        }
        return EXL3_PF_HOT_MIN_PAIRS;
    }();
    return v;
}

static int nc_exl3_env_pf_max_grp_pairs_for_ff(int ff_dim) noexcept {
    int cap = nc_exl3_env_pf_max_grp_pairs();
    if (nc_exl3_env_moe_mall_cap() && !nc_exl3_env_pf_max_grp_pairs_override_set() && ff_dim > 0) {
        const size_t row_bytes = size_t(ff_dim) * sizeof(half);
        const int a1_cap = std::max(1024, static_cast<int>(EXL3_PF_MALL_A1_ROT_CAP_BYTES / row_bytes));
        cap = std::min(cap, a1_cap);
    }
    return cap;
}

// FP16 W2 partials for tiled groups (TILE_M=128 implies M >= 1024; smaller M stays on FP32).
static bool nc_exl3_env_pf_partials_f16() noexcept {
    static const bool v = parse_bool_env("NEFON_EXL3_MOE_PF_PARTIALS_F16", EXL3_PF_GFX11_DEFAULT);
    return v;
}

// Groups close only on the pair cap, and tiles hold <= tile_m pairs, so every group but the last
// holds > cap - tile_m pairs. Shrink the cap to the smallest one with the same group count:
// equal-sized groups and a smaller x_rot/a1_rot footprint.
static void nc_exl3_tiled_grp_plan(size_t tp, size_t gp_cap, int tile_m, size_t& out_gp, int& out_groups) noexcept {
    const size_t slack = size_t(tile_m - 1);
    const size_t full  = std::max<size_t>(1ULL, std::max<size_t>(gp_cap, size_t(tile_m)) - slack);
    const size_t n     = 1ULL + (std::max<size_t>(tp, 1ULL) - 1ULL) / full;
    out_groups = static_cast<int>(n);
    out_gp     = std::min<size_t>(tp, static_cast<size_t>((tp + n - 1ULL) / n + slack));
}

static size_t nc_exl3_tiled_ws_bytes(
    size_t tp, int E, int L, int FF, int tile_m, int kg2, size_t gp_cap, size_t partial_bytes) noexcept
{
    auto align256 = [](size_t n) noexcept -> size_t { return (n + 255ULL) & ~255ULL; };
    const size_t mt = std::min(tp, size_t(E) + tp / size_t(tile_m));
    size_t gp = 0;
    int max_groups = 0;
    nc_exl3_tiled_grp_plan(tp, gp_cap, tile_m, gp, max_groups);
    const size_t n_bkt = size_t(max_groups) * size_t(EXL3_PF_BUCKETS);
    return align256(sizeof(int32_t))                               // d_num_tiles
         + 5ULL * align256(mt * sizeof(int32_t))                   // tile_e, tile_cnt, tile_base, grp_local_base, tile_ord
         + align256(mt * size_t(tile_m) * sizeof(int32_t))         // tile_pairs
         + 2ULL * align256(size_t(max_groups) * sizeof(int32_t))   // grp_cnt, grp_start
         + align256(n_bkt * sizeof(int32_t))                       // bkt_cnt
         + align256(n_bkt * mt * sizeof(int32_t))                  // bkt_idx (40 KiB @ 5 groups, 672 tiles)
         + align256(gp * size_t(L) * sizeof(half))                 // d_x_rot_grp (12 MiB @ 8319, L=768)
         + align256(gp * size_t(FF) * sizeof(half))                // d_a1_rot_grp (65 MiB @ 8319, FF=4096)
         + align256(size_t(kg2) * tp * size_t(L) * partial_bytes); // global d_partials (60 MiB FP16 / 120 MiB FP32 @ 40960)
}

// Workspace of the untiled (all pairs at once) prefill layout; the fused W1->W2 path has its own.
static size_t nc_exl3_untiled_ws_bytes(
    size_t tp, int E, int L, int FF, int tile_m, int kg2, bool use_wmma, bool use_tm128) noexcept
{
    auto align256 = [](size_t n) noexcept -> size_t { return (n + 255ULL) & ~255ULL; };
    const size_t mt = std::min(tp, size_t(E) + tp / size_t(tile_m));
    const size_t n_bkt = use_tm128 ? 4ULL : 3ULL;
    const size_t extra_nm = use_wmma ? (align256(n_bkt * sizeof(int32_t)) + n_bkt * align256(mt * sizeof(int32_t))) : 0ULL;
    return align256(sizeof(int32_t))
         + 3ULL * align256(mt * sizeof(int32_t))
         + align256(mt * size_t(tile_m) * sizeof(int32_t))
         + extra_nm
         + align256(tp * size_t(FF) * sizeof(half))
         + align256(size_t(kg2) * tp * size_t(L) * sizeof(float));
}

struct Exl3PrefillCtx {
    int E = 0;
    int L = 0;
    int FF = 0;
    int K = 0;
    uint64_t w1_bits_mask = 0;
    uint64_t w2_bits_mask = 0;
    float clamp_scale = 0.0f;
    const Exl3MoeExpertDev* d_experts = nullptr;
    int prefill_wmma_mode = 0;
    bool prefill_fused_w1w2 = false;
    bool prefill_atomic_y = false;
    bool prefill_nt = false;
    bool moe_2b_vara = false;
    bool moe_w2_red_10w = false;
};

static bool nc_exl3_rocb_g8_hybrid_dispatch(
    const void* pool_key,
    const Exl3PrefillCtx& ctx,
    const float* d_x_f32,
    float* d_y_out_f32,
    const int32_t* d_topk_ids,
    const float* d_topk_weights,
    int M,
    bool add_to_y,
    void* ws_ptr,
    size_t ws_bytes,
    cublasHandle_t cublas,
    cudaStream_t compute_stream,
    bool& out_has_cold,
    int32_t*& out_cold_ids,
    size_t& out_cold_prefix_bytes)
{
    out_has_cold = false;
    out_cold_ids = nullptr;
    out_cold_prefix_bytes = 0;

    static const bool env_rocb_g8 = parse_bool_env("NEFON_MOE_EXL3_ROCB_G8", false);
    if (!env_rocb_g8) return false;
    static const bool env_rocb_fp16_out = parse_bool_env("NEFON_MOE_EXL3_ROCB_FP16_OUT", true);
    static const bool env_rocb_pingpong = parse_bool_env("NEFON_MOE_EXL3_ROCB_PINGPONG", true);
    static const int env_rocb_mstar = []() {
        if (const char* s = hf::env::get("NEFON_MOE_EXL3_ROCB_MSTAR"); s && s[0]) {
            return std::clamp(std::atoi(s), 1, 4096);
        }
        return 128;
    }();

    if (cublas == nullptr || ws_ptr == nullptr || M < 128) return false;
    const int E  = ctx.E;
    const int L  = ctx.L;
    const int FF = ctx.FF;
    const int K  = ctx.K;
    if (E <= 0 || E > EXL3_PREFILL_LDS_MAX_E || K <= 0) return false;
    if (L < 128 || (L & 127) != 0 || FF < 128 || (FF & 127) != 0) return false;

    constexpr uint64_t kMask253 = (uint64_t{1} << 25) | (uint64_t{1} << 3);
    if (ctx.w1_bits_mask == 0 || (ctx.w1_bits_mask & ~kMask253) != 0) return false;
    if (ctx.w2_bits_mask == 0 || (ctx.w2_bits_mask & ~kMask253) != 0) return false;

    const size_t tp = static_cast<size_t>(M) * static_cast<size_t>(K);
    const size_t cold_prefix_bytes = align256(tp * sizeof(int32_t));
    const size_t counts_bytes      = align256(static_cast<size_t>(E) * sizeof(int32_t));
    const size_t plan_max_bytes    = align256(static_cast<size_t>(E) * 5ULL * sizeof(int32_t));
    const size_t hot_pairs_max_b   = align256(tp * sizeof(int32_t));
    const size_t one_w_bytes       = align256(static_cast<size_t>(FF) * static_cast<size_t>(L) * sizeof(half));
    // FP16-out (HH_HPA) path:
    //   d_x_rot  [G, M_pad, L]  FP16 (reused as W2 output d_y_f16 after W1 GEMM finishes; no C==B aliasing!)
    //   d_h1_a1  [G, M_pad, FF] FP16 (in-place H1 -> A1_rot via nc_exl3_group_h1_f16_to_a1_rot_inplace_kernel!)
    // Legacy FP32-out (HS_HPA) path:
    //   d_x_rot  [G, M_pad, L]  FP16
    //   d_h1_y   [G, M_pad, max(FF, L)] FP32
    //   d_a1_rot [G, M_pad, FF] FP16
    const size_t per_tok_bytes = env_rocb_fp16_out
        ? (static_cast<size_t>(L) * sizeof(half) +
           static_cast<size_t>(FF) * sizeof(half))
        : (static_cast<size_t>(L) * sizeof(half) +
           static_cast<size_t>(std::max(FF, L)) * sizeof(float) +
           static_cast<size_t>(FF) * sizeof(half));
    // Require room for cold_ids + plan + hot_pairs + >=1 expert (16 tokens) AND cold tail headroom.
    const size_t min_hot_arena = one_w_bytes + align256(16ULL * per_tok_bytes) + 1024ULL;
    const size_t hot_fixed_b   = cold_prefix_bytes + plan_max_bytes + hot_pairs_max_b;
    if (ws_bytes < hot_fixed_b + min_hot_arena) return false;
    if (ws_bytes < cold_prefix_bytes + counts_bytes) return false;
    if (ws_bytes < cold_prefix_bytes + (4ULL << 20)) return false;

    uint8_t* base = static_cast<uint8_t*>(ws_ptr);
    int32_t* d_cold_ids = reinterpret_cast<int32_t*>(base);
    int32_t* d_counts   = reinterpret_cast<int32_t*>(base + cold_prefix_bytes);

    // 1) Histogram expert counts across the full M prefill super-batch
    nc_exl3_hist_experts_kernel<<<1, 256, 0, compute_stream>>>(
        d_topk_ids, d_counts, static_cast<int>(tp), E, M);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    std::vector<int32_t> h_counts(static_cast<size_t>(E), 0);
    HF_CUDA_CHECK(cudaMemcpyAsync(
        h_counts.data(), d_counts,
        static_cast<size_t>(E) * sizeof(int32_t),
        cudaMemcpyDeviceToHost, compute_stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(compute_stream));

    // 2) Partition active experts into hot (c_e >= M*) and cold (0 < c_e < M*)
    struct HotEntry { int32_t e; int32_t cnt; };
    std::vector<HotEntry> hot;
    hot.reserve(static_cast<size_t>(E));
    size_t total_cold_pairs = 0;
    for (int e = 0; e < E; ++e) {
        const int32_t c = h_counts[static_cast<size_t>(e)];
        if (c >= env_rocb_mstar) {
            hot.push_back(HotEntry{e, c});
        } else if (c > 0) {
            total_cold_pairs += static_cast<size_t>(c);
        }
    }
    if (hot.empty()) return false; // 0 hot experts -> zero-overhead fallback to W8-6 EXL3-WMMA

    std::stable_sort(hot.begin(), hot.end(), [](const HotEntry& a, const HotEntry& b) {
        return a.cnt > b.cnt;
    });

    const int num_hot = static_cast<int>(hot.size());
    size_t total_hot_pairs = 0;
    for (int i = 0; i < num_hot; ++i) total_hot_pairs += static_cast<size_t>(hot[size_t(i)].cnt);

    // 3) Carve hot plan + hot pairs + reusable G-expert staging arena inside d_exl3_ws_
    size_t off = cold_prefix_bytes;
    auto carve_hot = [&](size_t bytes) noexcept -> uint8_t* {
        off = align256(off);
        uint8_t* p = base + off;
        off += align256(bytes);
        return p;
    };

    const size_t exp_slot_off = 0;
    const size_t hot_e_off    = static_cast<size_t>(E);
    const size_t hot_cnt_off  = hot_e_off + static_cast<size_t>(num_hot);
    const size_t hot_off_off  = hot_cnt_off + static_cast<size_t>(num_hot);
    const size_t hot_cur_off  = hot_off_off + static_cast<size_t>(num_hot);
    const size_t plan_ints    = hot_cur_off + static_cast<size_t>(num_hot);
    const size_t plan_bytes   = plan_ints * sizeof(int32_t);

    int32_t* d_plan      = reinterpret_cast<int32_t*>(carve_hot(plan_bytes));
    int32_t* d_hot_pairs = reinterpret_cast<int32_t*>(carve_hot(total_hot_pairs * sizeof(int32_t)));
    off = align256(off);
    if (off >= ws_bytes) return false;
    uint8_t* hot_arena = base + off;
    size_t avail_hot_bytes = ws_bytes - off;

    auto calc_w_bytes = [&](int g_try) noexcept -> size_t {
        return align256(static_cast<size_t>(g_try) * static_cast<size_t>(FF) * static_cast<size_t>(L) * sizeof(half));
    };

    auto calc_act_bytes = [&](int g_try, int m_pad_try,
                              size_t& xr_b, size_t& hy_b, size_t& a1_b) noexcept -> size_t {
        xr_b = align256(static_cast<size_t>(g_try) * static_cast<size_t>(m_pad_try) * static_cast<size_t>(L) * sizeof(half));
        if (env_rocb_fp16_out) {
            hy_b = align256(static_cast<size_t>(g_try) * static_cast<size_t>(m_pad_try) * static_cast<size_t>(FF) * sizeof(half));
            a1_b = 0ULL;
        } else {
            const size_t h1_b = align256(static_cast<size_t>(g_try) * static_cast<size_t>(m_pad_try) * static_cast<size_t>(FF) * sizeof(float));
            const size_t y_b  = align256(static_cast<size_t>(g_try) * static_cast<size_t>(m_pad_try) * static_cast<size_t>(L) * sizeof(float));
            hy_b = std::max(h1_b, y_b);
            a1_b = align256(static_cast<size_t>(g_try) * static_cast<size_t>(m_pad_try) * static_cast<size_t>(FF) * sizeof(half));
        }
        return xr_b + hy_b + a1_b;
    };

    auto calc_group_bytes = [&](int g_try, int m_pad_try,
                                size_t& w_b, size_t& xr_b, size_t& hy_b, size_t& a1_b) noexcept -> size_t {
        w_b = calc_w_bytes(g_try);
        return w_b + calc_act_bytes(g_try, m_pad_try, xr_b, hy_b, a1_b);
    };

    // Verify at least 1 expert (16-token slice) fits in avail_hot_bytes before mutating d_y_out_f32
    {
        size_t w0, xr0, hy0, a10;
        if (calc_group_bytes(1, 16, w0, xr0, hy0, a10) > avail_hot_bytes) return false;
    }

    // 4) Build & upload hot plan once (host stream is already idle after D2H sync)
    std::vector<int32_t> h_plan(plan_ints, 0);
    std::fill_n(h_plan.data() + exp_slot_off, static_cast<size_t>(E), int32_t(-1));
    int32_t pair_acc = 0;
    for (int i = 0; i < num_hot; ++i) {
        const int32_t e = hot[size_t(i)].e;
        const int32_t c = hot[size_t(i)].cnt;
        h_plan[exp_slot_off + static_cast<size_t>(e)] = i;
        h_plan[hot_e_off    + static_cast<size_t>(i)] = e;
        h_plan[hot_cnt_off  + static_cast<size_t>(i)] = c;
        h_plan[hot_off_off  + static_cast<size_t>(i)] = pair_acc;
        h_plan[hot_cur_off  + static_cast<size_t>(i)] = 0;
        pair_acc += c;
    }
    HF_CUDA_CHECK(cudaMemcpy(d_plan, h_plan.data(), plan_bytes, cudaMemcpyHostToDevice));

    const int32_t* d_exp_slot = d_plan + exp_slot_off;
    const int32_t* d_hot_e    = d_plan + hot_e_off;
    const int32_t* d_hot_cnt  = d_plan + hot_cnt_off;
    const int32_t* d_hot_off  = d_plan + hot_off_off;
    int32_t*       d_hot_cur  = d_plan + hot_cur_off;

    // 5) Zero output once if !add_to_y, then scatter hot pairs + build filtered d_cold_ids
    if (!add_to_y) {
        HF_CUDA_CHECK(cudaMemsetAsync(
            d_y_out_f32, 0,
            static_cast<size_t>(M) * static_cast<size_t>(L) * sizeof(float),
            compute_stream));
    }

    const int scatter_grid = std::min(128, static_cast<int>((tp + 255ULL) / 256ULL));
    nc_exl3_scatter_hot_pairs_kernel<<<scatter_grid, 256, 0, compute_stream>>>(
        d_topk_ids, d_exp_slot, d_hot_off, d_hot_cur,
        d_hot_pairs, d_cold_ids, static_cast<int>(tp), E);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    if (cublasSetStream(cublas, compute_stream) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("nc_exl3_rocb_g8_hybrid_dispatch: cublasSetStream failed");
    }
    const float alpha = 1.0f;
    const float beta  = 0.0f;

    auto launch_gather = [&](int h0, int g_cur, int m_pad, int m_off, half* d_x_rot, cudaStream_t st) {
        const int my_blocks = (m_pad + 7) >> 3;
        nc_exl3_group_gather_prerot_x_f16_kernel<<<dim3(L >> 7, my_blocks, g_cur), 256, 0, st>>>(
            d_x_f32, ctx.d_experts, d_hot_e + h0, d_hot_cnt + h0, d_hot_off + h0, d_hot_pairs,
            d_x_rot, m_pad, m_off, L, K, E);
        HF_CUDA_CHECK(cudaPeekAtLastError());
    };

    auto launch_dequant = [&](int h0, int g_cur, bool is_w2, half* d_w_slot, cudaStream_t st) {
        if (!is_w2) {
            nc_exl3_dequant_group_f16_kernel<253, true, false, false><<<dim3(FF >> 7, L >> 6, g_cur), 256, 0, st>>>(
                ctx.d_experts, d_hot_e + h0, d_w_slot, L, FF, E);
        } else {
            nc_exl3_dequant_group_f16_kernel<253, true, false, true><<<dim3(L >> 7, FF >> 6, g_cur), 256, 0, st>>>(
                ctx.d_experts, d_hot_e + h0, d_w_slot, FF, L, E);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
    };

    static const bool env_rocb_hipblaslt = parse_bool_env("NEFON_MOE_EXL3_HIPBLASLT", true);
    const bool use_hlt_moe = env_rocb_fp16_out && env_rocb_hipblaslt && hf::hipblaslt::available();

    // Reserve optional 4 MiB aligned hipBLASLt workspace at the tail of hot_arena if ample room exists
    void* hlt_ws = nullptr;
    size_t hlt_ws_bytes = 0;
    if (use_hlt_moe && avail_hot_bytes > (76ULL << 20)) {
        hlt_ws_bytes = 4ULL << 20;
        avail_hot_bytes = (avail_hot_bytes - hlt_ws_bytes) & ~255ULL;
        hlt_ws = static_cast<void*>(hot_arena + avail_hot_bytes);
    }

    auto launch_w1_gemm = [&](int g_cur, int m_pad, const half* d_w_slot, const half* d_x_rot, void* d_h1_out) {
        if (use_hlt_moe &&
            hf::hipblaslt::strided_batched_hh(
                hf::hipblaslt::OP_T, hf::hipblaslt::OP_N,
                FF, m_pad, L,
                d_w_slot, L, static_cast<int64_t>(FF) * static_cast<int64_t>(L),
                d_x_rot,  L, static_cast<int64_t>(m_pad) * static_cast<int64_t>(L),
                static_cast<half*>(d_h1_out), FF, static_cast<int64_t>(m_pad) * static_cast<int64_t>(FF),
                g_cur,
                /*svh_f32=*/nullptr,
                hlt_ws, hlt_ws_bytes,
                compute_stream)) {
            return;
        }
        const cublasStatus_t st1 = cublasGemmStridedBatchedEx(
            cublas,
            CUBLAS_OP_T, CUBLAS_OP_N,
            FF, m_pad, L,
            &alpha,
            d_w_slot, CUDA_R_16F, L, static_cast<long long>(FF) * static_cast<long long>(L),
            d_x_rot,  CUDA_R_16F, L, static_cast<long long>(m_pad) * static_cast<long long>(L),
            &beta,
            d_h1_out, env_rocb_fp16_out ? CUDA_R_16F : CUDA_R_32F, FF, static_cast<long long>(m_pad) * static_cast<long long>(FF),
            g_cur,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st1 != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("nc_exl3_rocb_g8_hybrid_dispatch: W1 cublasGemmStridedBatchedEx failed");
        }
    };

    auto launch_h1_to_a1 = [&](int h0, int g_cur, int m_pad, int m_off, void* d_h1_buf, half* d_a1_buf, cudaStream_t st) {
        const int my_blocks = (m_pad + 7) >> 3;
        if (env_rocb_fp16_out) {
            nc_exl3_group_h1_f16_to_a1_rot_inplace_kernel<<<dim3(FF >> 7, my_blocks, g_cur), 256, 0, st>>>(
                static_cast<half*>(d_h1_buf), ctx.d_experts, d_hot_e + h0, d_hot_cnt + h0,
                m_pad, m_off, FF, E, ctx.clamp_scale);
        } else {
            nc_exl3_group_h1_to_a1_rot_f16_kernel<<<dim3(FF >> 7, my_blocks, g_cur), 256, 0, st>>>(
                static_cast<const float*>(d_h1_buf), ctx.d_experts, d_hot_e + h0, d_hot_cnt + h0, d_a1_buf,
                m_pad, m_off, FF, E, ctx.clamp_scale);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
    };

    auto launch_w2_gemm = [&](int g_cur, int m_pad, const half* d_w_slot, const half* d_a1_in, void* d_y_out) {
        if (use_hlt_moe &&
            hf::hipblaslt::strided_batched_hh(
                hf::hipblaslt::OP_T, hf::hipblaslt::OP_N,
                L, m_pad, FF,
                d_w_slot, FF, static_cast<int64_t>(L) * static_cast<int64_t>(FF),
                d_a1_in,  FF, static_cast<int64_t>(m_pad) * static_cast<int64_t>(FF),
                static_cast<half*>(d_y_out), L, static_cast<int64_t>(m_pad) * static_cast<int64_t>(L),
                g_cur,
                /*svh_f32=*/nullptr,
                hlt_ws, hlt_ws_bytes,
                compute_stream)) {
            return;
        }
        const cublasStatus_t st2 = cublasGemmStridedBatchedEx(
            cublas,
            CUBLAS_OP_T, CUBLAS_OP_N,
            L, m_pad, FF,
            &alpha,
            d_w_slot, CUDA_R_16F, FF, static_cast<long long>(L) * static_cast<long long>(FF),
            d_a1_in,  CUDA_R_16F, FF, static_cast<long long>(m_pad) * static_cast<long long>(FF),
            &beta,
            d_y_out,  env_rocb_fp16_out ? CUDA_R_16F : CUDA_R_32F, L, static_cast<long long>(m_pad) * static_cast<long long>(L),
            g_cur,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st2 != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("nc_exl3_rocb_g8_hybrid_dispatch: W2 cublasGemmStridedBatchedEx failed");
        }
    };

    auto launch_scatter = [&](int h0, int g_cur, int m_pad, int m_off, const void* d_y_buf, cudaStream_t st) {
        const int my_blocks = (m_pad + 7) >> 3;
        if (env_rocb_fp16_out) {
            nc_exl3_group_scatter_add_f16_to_f32_kernel<<<dim3(L >> 7, my_blocks, g_cur), 256, 0, st>>>(
                static_cast<const half*>(d_y_buf), ctx.d_experts, d_hot_e + h0, d_hot_cnt + h0, d_hot_off + h0, d_hot_pairs,
                d_topk_weights, d_y_out_f32, m_pad, m_off, L, K, E);
        } else {
            nc_exl3_group_scatter_add_f32_kernel<<<dim3(L >> 7, my_blocks, g_cur), 256, 0, st>>>(
                static_cast<const float*>(d_y_buf), ctx.d_experts, d_hot_e + h0, d_hot_cnt + h0, d_hot_off + h0, d_hot_pairs,
                d_topk_weights, d_y_out_f32, m_pad, m_off, L, K, E);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
    };

    // 6) Try 2-stream overlapped ping-pong with fixed disjoint W_eff slots:
    //      buf[0]   = hot_arena
    //      buf[1]   = hot_arena + w_slot_bytes
    //      act_base = hot_arena + 2 * w_slot_bytes
    //    Automatically steps G_pp down 8 -> 6 -> 4 -> 2 -> 1 to fit avail_hot_bytes (+0 MiB VRAM).
    struct RocbGroupSlice {
        int h0;
        int g_cur;
        int m_pad;
        int m_off;
    };

    bool ran_pingpong = false;
    if (env_rocb_pingpong && pool_key != nullptr) {
        std::vector<RocbGroupSlice> slices;
        size_t w_slot_bytes = 0;
        bool plan_ok = false;

        // R12-4 MALL-resident cap: G_pp=4 uses 2*24 MiB + 9.5 MiB = 57.5 MiB <= 96 MiB MALL!
        for (int g_cap_raw : {4, 2, 1}) {
            const int g_cap = std::min(g_cap_raw, num_hot);
            if (g_cap <= 0) continue;
            // Avoid duplicate trials when num_hot < g_cap_raw
            const size_t cand_w_b = calc_w_bytes(g_cap);
            if (2ULL * cand_w_b >= avail_hot_bytes) continue;
            const size_t act_budget = avail_hot_bytes - 2ULL * cand_w_b;

            // Only pick g_cap if it fits the hottest slice without forcing unnecessary token slicing
            const int m_pad_0 = ((hot[0].cnt + 15) / 16) * 16;
            size_t xr0 = 0, hy0 = 0, a10 = 0;
            if (g_cap > 1 && calc_act_bytes(g_cap, m_pad_0, xr0, hy0, a10) > act_budget) {
                continue;
            }
            if (g_cap == 1 && calc_act_bytes(1, 16, xr0, hy0, a10) > act_budget) {
                continue;
            }

            slices.clear();
            int actual_max_g = 0;
            int h0 = 0;
            bool ok = true;
            while (h0 < num_hot) {
                const int rem   = num_hot - h0;
                const int c_max = hot[size_t(h0)].cnt;
                const int m_pad = ((c_max + 15) / 16) * 16;

                int g_chosen = 0;
                const int g_hi = std::min(g_cap, rem);
                size_t xr_b = 0, hy_b = 0, a1_b = 0;
                if (calc_act_bytes(g_hi, m_pad, xr_b, hy_b, a1_b) <= act_budget) {
                    g_chosen = g_hi;
                } else {
                    for (int g_try : {6, 4, 2, 1}) {
                        if (g_try >= g_hi) continue;
                        if (calc_act_bytes(g_try, m_pad, xr_b, hy_b, a1_b) <= act_budget) {
                            g_chosen = g_try;
                            break;
                        }
                    }
                }

                if (g_chosen > 0) {
                    slices.push_back(RocbGroupSlice{h0, g_chosen, m_pad, 0});
                    actual_max_g = std::max(actual_max_g, g_chosen);
                    h0 += g_chosen;
                } else {
                    // Single expert exceeds act_budget -> slice its tokens by max_m_slice
                    int max_m_slice = static_cast<int>(act_budget / std::max<size_t>(1ULL, per_tok_bytes + 64ULL));
                    max_m_slice = (max_m_slice / 16) * 16;
                    while (max_m_slice >= 16) {
                        if (calc_act_bytes(1, max_m_slice, xr_b, hy_b, a1_b) <= act_budget) break;
                        max_m_slice -= 16;
                    }
                    if (max_m_slice < 16) {
                        ok = false;
                        break;
                    }
                    for (int m_off = 0; m_off < c_max; m_off += max_m_slice) {
                        const int m_rem = c_max - m_off;
                        const int m_sl  = ((std::min(m_rem, max_m_slice) + 15) / 16) * 16;
                        slices.push_back(RocbGroupSlice{h0, 1, m_sl, m_off});
                    }
                    actual_max_g = std::max(actual_max_g, 1);
                    h0 += 1;
                }
            }

            if (ok && !slices.empty()) {
                w_slot_bytes = calc_w_bytes(actual_max_g);
                plan_ok = true;
                break;
            }
        }

        if (plan_ok) {
            const RocbPingPongState pp = ensure_rocb_pingpong_state(pool_key);
            half*    d_w_slot[2] = {
                reinterpret_cast<half*>(hot_arena),
                reinterpret_cast<half*>(hot_arena + w_slot_bytes)
            };
            uint8_t* act_base = hot_arena + 2ULL * w_slot_bytes;
            const int S = static_cast<int>(slices.size());

            // Strict fork fence: prior compute_stream work (scatter_hot_pairs/memset) happens-before first DQ
            HF_CUDA_CHECK(cudaEventRecord(pp.ev_start, compute_stream));
            HF_CUDA_CHECK(cudaStreamWaitEvent(pp.dq_stream, pp.ev_start, 0));

            // Prologue: dequant W1 of slice 0 into slot 0 on dq_stream
            launch_dequant(slices[0].h0, slices[0].g_cur, /*is_w2=*/false, d_w_slot[0], pp.dq_stream);
            HF_CUDA_CHECK(cudaEventRecord(pp.ev_dq_done[0], pp.dq_stream));

            for (int s = 0; s < S; ++s) {
                const RocbGroupSlice& sl = slices[size_t(s)];
                size_t xr_b = 0, hy_b = 0, a1_b = 0;
                (void)calc_act_bytes(sl.g_cur, sl.m_pad, xr_b, hy_b, a1_b);
                half* d_x_rot  = reinterpret_cast<half*>(act_base);
                void* d_h1_buf = static_cast<void*>(act_base + xr_b);
                half* d_a1_buf = env_rocb_fp16_out
                    ? reinterpret_cast<half*>(d_h1_buf)
                    : reinterpret_cast<half*>(act_base + xr_b + hy_b);
                // In FP16-out mode, W2 writes into dead d_x_rot (exact shape [G, M_pad, L] FP16)
                // to avoid C==B aliasing with d_a1_buf (== d_h1_buf).
                void* d_w2_out = env_rocb_fp16_out ? static_cast<void*>(d_x_rot) : d_h1_buf;

                // Dequant W2 of slice s into slot 1 on dq_stream (wait for previous W2 GEMM if s > 0)
                if (s > 0) {
                    HF_CUDA_CHECK(cudaStreamWaitEvent(pp.dq_stream, pp.ev_gemm_done[1], 0));
                }
                launch_dequant(sl.h0, sl.g_cur, /*is_w2=*/true, d_w_slot[1], pp.dq_stream);
                HF_CUDA_CHECK(cudaEventRecord(pp.ev_dq_done[1], pp.dq_stream));

                // 1) Gather + pre-rotate X -> d_x_rot (overlaps DQ(W1) for s==0, DQ(W2) for all s)
                launch_gather(sl.h0, sl.g_cur, sl.m_pad, sl.m_off, d_x_rot, compute_stream);

                // 2) Wait for W1 in slot 0 -> W1 GEMM -> release slot 0
                HF_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, pp.ev_dq_done[0], 0));
                launch_w1_gemm(sl.g_cur, sl.m_pad, d_w_slot[0], d_x_rot, d_h1_buf);
                HF_CUDA_CHECK(cudaEventRecord(pp.ev_gemm_done[0], compute_stream));

                // 3) Overlap next slice's W1 DQ into slot 0 with h1_to_a1 + W2 GEMM + scatter_add
                if (s + 1 < S) {
                    const RocbGroupSlice& sl_next = slices[size_t(s + 1)];
                    HF_CUDA_CHECK(cudaStreamWaitEvent(pp.dq_stream, pp.ev_gemm_done[0], 0));
                    launch_dequant(sl_next.h0, sl_next.g_cur, /*is_w2=*/false, d_w_slot[0], pp.dq_stream);
                    HF_CUDA_CHECK(cudaEventRecord(pp.ev_dq_done[0], pp.dq_stream));
                }

                // 4) Fused w1_svh -> clamped_relu2 -> w2_suh -> WHT-128 -> A1_rot
                launch_h1_to_a1(sl.h0, sl.g_cur, sl.m_pad, sl.m_off, d_h1_buf, d_a1_buf, compute_stream);

                // 5) Wait for W2 in slot 1 -> W2 GEMM -> release slot 1
                HF_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, pp.ev_dq_done[1], 0));
                launch_w2_gemm(sl.g_cur, sl.m_pad, d_w_slot[1], d_a1_buf, d_w2_out);
                HF_CUDA_CHECK(cudaEventRecord(pp.ev_gemm_done[1], compute_stream));

                // 6) Weighted scatter-add -> d_y_out_f32
                launch_scatter(sl.h0, sl.g_cur, sl.m_pad, sl.m_off, d_w2_out, compute_stream);
            }

            // Explicit final join fence on compute_stream before cold tail / return
            HF_CUDA_CHECK(cudaEventRecord(pp.ev_join, pp.dq_stream));
            HF_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, pp.ev_join, 0));
            ran_pingpong = true;
        }
    }

    // 7) Fallback 1-stream serial path (if NEFON_MOE_EXL3_ROCB_PINGPONG=0 or scratch < 2x W_eff + act)
    if (!ran_pingpong) {
        auto run_group_slice_serial = [&](int h0, int g_cur, int m_pad, int m_off) {
            size_t w_b = 0, xr_b = 0, hy_b = 0, a1_b = 0;
            (void)calc_group_bytes(g_cur, m_pad, w_b, xr_b, hy_b, a1_b);
            half* d_w_eff  = reinterpret_cast<half*>(hot_arena);
            half* d_x_rot  = reinterpret_cast<half*>(hot_arena + w_b);
            void* d_h1_buf = static_cast<void*>(hot_arena + w_b + xr_b);
            half* d_a1_buf = env_rocb_fp16_out
                ? reinterpret_cast<half*>(d_h1_buf)
                : reinterpret_cast<half*>(hot_arena + w_b + xr_b + hy_b);
            void* d_w2_out = env_rocb_fp16_out ? static_cast<void*>(d_x_rot) : d_h1_buf;

            launch_gather(h0, g_cur, m_pad, m_off, d_x_rot, compute_stream);
            launch_dequant(h0, g_cur, /*is_w2=*/false, d_w_eff, compute_stream);
            launch_w1_gemm(g_cur, m_pad, d_w_eff, d_x_rot, d_h1_buf);
            launch_h1_to_a1(h0, g_cur, m_pad, m_off, d_h1_buf, d_a1_buf, compute_stream);
            launch_dequant(h0, g_cur, /*is_w2=*/true, d_w_eff, compute_stream);
            launch_w2_gemm(g_cur, m_pad, d_w_eff, d_a1_buf, d_w2_out);
            launch_scatter(h0, g_cur, m_pad, m_off, d_w2_out, compute_stream);
        };

        int h0 = 0;
        while (h0 < num_hot) {
            const int rem   = num_hot - h0;
            const int c_max = hot[size_t(h0)].cnt;
            const int m_pad = ((c_max + 15) / 16) * 16;

            int g_chosen = 0;
            for (int g_try : {8, 6, 4, 2, 1}) {
                if (g_try > rem) continue;
                size_t wb, xrb, hyb, a1b;
                if (calc_group_bytes(g_try, m_pad, wb, xrb, hyb, a1b) <= avail_hot_bytes) {
                    g_chosen = g_try;
                    break;
                }
            }
            if (g_chosen > 0) {
                run_group_slice_serial(h0, g_chosen, m_pad, 0);
                h0 += g_chosen;
            } else {
                // Extreme skew fallback: single expert exceeds avail_hot_bytes -> slice its tokens by m_slice
                const size_t w1_b = calc_w_bytes(1);
                const size_t rem_b = (avail_hot_bytes > w1_b) ? (avail_hot_bytes - w1_b) : 0ULL;
                int max_m_slice = static_cast<int>(rem_b / std::max<size_t>(1ULL, per_tok_bytes + 64ULL));
                max_m_slice = (max_m_slice / 16) * 16;
                while (max_m_slice >= 16) {
                    size_t wb, xrb, hyb, a1b;
                    if (calc_group_bytes(1, max_m_slice, wb, xrb, hyb, a1b) <= avail_hot_bytes) break;
                    max_m_slice -= 16;
                }
                if (max_m_slice < 16) max_m_slice = 16; // guaranteed fit by pre-check above
                for (int m_off = 0; m_off < c_max; m_off += max_m_slice) {
                    const int m_rem = c_max - m_off;
                    const int m_sl  = ((std::min(m_rem, max_m_slice) + 15) / 16) * 16;
                    run_group_slice_serial(h0, 1, m_sl, m_off);
                }
                h0 += 1;
            }
        }
    }

    out_has_cold          = (total_cold_pairs > 0);
    out_cold_ids          = d_cold_ids;
    out_cold_prefix_bytes = cold_prefix_bytes;
    return true;
}

inline void copy_scale_to_f16_host(
    const void* raw, const std::string& dtype, size_t count, half* dst)
{
    if (dtype == "F16") {
        std::memcpy(dst, raw, count * sizeof(half));
    } else if (dtype == "BF16") {
        const auto* s = static_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < count; ++i) {
            dst[i] = __float2half_rn(nemochonk_bf16_bits_to_f32(s[i]));
        }
    } else if (dtype == "F32") {
        const auto* s = static_cast<const float*>(raw);
        for (size_t i = 0; i < count; ++i) {
            dst[i] = __float2half_rn(s[i]);
        }
    } else {
        throw std::runtime_error("NemoChonkMoePool: unsupported EXL3 scale dtype '" + dtype + "'");
    }
}

struct Exl3ExpertOffsets {
    size_t off_w1_t = 0;
    size_t off_w1_suh = 0;
    size_t off_w1_svh = 0;
    size_t off_w2_t = 0;
    size_t off_w2_suh = 0;
    size_t off_w2_svh = 0;
    size_t total = 0;
};

inline Exl3ExpertOffsets compute_exl3_expert_offsets(
    size_t w1_trellis_bytes, size_t w2_trellis_bytes, int L, int FF) noexcept
{
    Exl3ExpertOffsets o{};
    o.off_w1_t   = 0;
    o.off_w1_suh = align256(w1_trellis_bytes);
    o.off_w1_svh = o.off_w1_suh + align256(size_t(L) * sizeof(half));
    o.off_w2_t   = o.off_w1_svh + align256(size_t(FF) * sizeof(half));
    o.off_w2_suh = o.off_w2_t   + align256(w2_trellis_bytes);
    o.off_w2_svh = o.off_w2_suh + align256(size_t(FF) * sizeof(half));
    o.total      = o.off_w2_svh + align256(size_t(L) * sizeof(half));
    return o;
}

} // namespace

bool NemoChonkMoePool::exl3_moe_mall_cap_enabled() noexcept
{
    return nc_exl3_env_moe_mall_cap();
}

int NemoChonkMoePool::exl3_prefill_max_grp_pairs(int ff_dim) noexcept
{
    return nc_exl3_env_pf_max_grp_pairs_for_ff(ff_dim);
}

size_t NemoChonkMoePool::exl3_prefill_1pass_ws_bytes(int M, int K, int E, int L, int FF) noexcept
{
    if (M <= 0 || K <= 0 || E <= 0 || L <= 0 || FF <= 0) return 0;
    const size_t tp = size_t(M) * size_t(K);
    const bool tm128 = nc_exl3_env_pf_tm128() && M >= 1024 && (L & 127) == 0 && (FF & 127) == 0;
    const int  tile_m = tm128 ? EXL3_PF_TILE_M_128 : EXL3_PF_TILE_M;
    const size_t untiled = nc_exl3_untiled_ws_bytes(tp, E, L, FF, tile_m, 1, true, tm128);
    const int tiled_mode = nc_exl3_env_pf_tiled_mode();
    const bool mall_cap_on = nc_exl3_env_moe_mall_cap();
    const size_t gp_cap  = size_t(nc_exl3_env_pf_max_grp_pairs_for_ff(FF));
    const bool allow_tiled = (tiled_mode == 1) || (tiled_mode < 0 && M >= 2048) ||
                             (mall_cap_on && tiled_mode != 0);
    if (!allow_tiled || tp <= gp_cap) return untiled;
    const size_t partial_bytes = (tm128 && nc_exl3_env_pf_partials_f16()) ? sizeof(half) : sizeof(float);
    return std::min(untiled, nc_exl3_tiled_ws_bytes(tp, E, L, FF, tile_m, 1, gp_cap, partial_bytes));
}

NemoChonkMoePool::~NemoChonkMoePool() {
    if (g_moe_pf_subprof.enabled) {
        g_moe_pf_subprof.print_and_reset("final");
        g_moe_pf_subprof.destroy_events();
    }
    release();
}

bool NemoChonkMoePool::is_super_expert(const uint32_t* super_mask, int expert_id) noexcept {
    return (super_mask != nullptr && expert_id >= 0 && expert_id < 512) &&
           (((super_mask[expert_id >> 5] >> (expert_id & 31)) & 1u) != 0u);
}

int NemoChonkMoePool::count_safe_evictable_slots(
    int num_vram_slots,
    const int32_t* slot_to_expert,
    const uint64_t* slot_last_use,
    const uint32_t* super_mask,
    const uint8_t* active_mask,
    uint64_t in_flight_since_clock) noexcept
{
    if (num_vram_slots <= 0 || !slot_to_expert || !slot_last_use) return 0;
    int safe = 0;
    for (int s = 0; s < num_vram_slots; ++s) {
        const int cur_e = slot_to_expert[s];
        if (cur_e < 0) {
            ++safe;
            continue;
        }
        if (active_mask && active_mask[cur_e]) continue;
        if (is_super_expert(super_mask, cur_e)) continue;
        if (slot_last_use[s] >= in_flight_since_clock) continue;
        ++safe;
    }
    return safe;
}

int NemoChonkMoePool::select_lfu_lru_victim(
    int num_vram_slots,
    const int32_t* slot_to_expert,
    const uint64_t* slot_last_use,
    const uint32_t* slot_freq,
    const uint32_t* super_mask,
    const uint8_t* active_mask,
    uint32_t prot_thr,
    uint64_t in_flight_since_clock,
    bool strict_in_flight_safe,
    const uint32_t* next_use_dist,
    const float* expert_hot_fast) noexcept
{
    if (num_vram_slots <= 0 || !slot_to_expert || !slot_last_use || !slot_freq) {
        return strict_in_flight_safe ? -1 : 0;
    }
    int victim = -1;
    if (next_use_dist != nullptr) {
        // Belady / Farthest-Future Eviction (arXiv:2611.15842) + Half-Life-48 fast decay tie-break:
        // Priority: empty slot (-1) > non-super slot with LARGEST next_use_dist >
        //           lowest half-life-48 fast hotness (or LFU tier) > oldest LRU clock > super-expert.
        // Any slot with next_use_dist[s] == 0 is needed in the current wave and NEVER evicted.
        int best_sup_tier = 2;       // -1 = empty, 0 = normal, 1 = super
        uint32_t best_dist = 0;      // larger is better (evict farthest future)
        int best_lfu_tier = 2;       // 0 = unprotected, 1 = LFU-protected (used when expert_hot_fast == nullptr)
        float best_fast = 3.4e38f;   // lower half-life-48 hotness is better to evict
        uint64_t best_age = UINT64_MAX;
        for (int s = 0; s < num_vram_slots; ++s) {
            const int cur_e = slot_to_expert[s];
            int sup_tier = -1;
            uint32_t dist = UINT32_MAX;
            int lfu_tier = 0;
            float fast_v = -1.0f;
            if (cur_e >= 0) {
                if (active_mask && active_mask[cur_e]) continue;
                dist = next_use_dist[s];
                if (dist == 0u) continue;
                const bool is_sup = is_super_expert(super_mask, cur_e);
                if (strict_in_flight_safe && (is_sup || slot_last_use[s] >= in_flight_since_clock)) {
                    continue;
                }
                sup_tier = is_sup ? 1 : 0;
                lfu_tier = (slot_freq[s] >= prot_thr) ? 1 : 0;
                fast_v = expert_hot_fast ? expert_hot_fast[cur_e] : 0.0f;
            }
            const uint64_t age = slot_last_use[s];
            bool better = false;
            if (sup_tier != best_sup_tier) {
                better = (sup_tier < best_sup_tier);
            } else if (dist != best_dist) {
                better = (dist > best_dist);
            } else if (expert_hot_fast != nullptr) {
                if (fast_v != best_fast) better = (fast_v < best_fast);
                else better = (age < best_age);
            } else if (lfu_tier != best_lfu_tier) {
                better = (lfu_tier < best_lfu_tier);
            } else {
                better = (age < best_age);
            }
            if (better) {
                best_sup_tier = sup_tier;
                best_dist = dist;
                best_lfu_tier = lfu_tier;
                best_fast = fast_v;
                best_age = age;
                victim = s;
            }
        }
        if (victim < 0 && !strict_in_flight_safe) {
            victim = 0;
        }
        return victim;
    }

    int best_tier = 3;
    float best_fast = 3.4e38f;
    uint64_t best_age = UINT64_MAX;
    for (int s = 0; s < num_vram_slots; ++s) {
        const int cur_e = slot_to_expert[s];
        int tier = -1;
        float fast_v = -1.0f;
        if (cur_e >= 0) {
            if (active_mask && active_mask[cur_e]) continue;
            const bool is_sup = is_super_expert(super_mask, cur_e);
            if (strict_in_flight_safe && (is_sup || slot_last_use[s] >= in_flight_since_clock)) {
                continue;
            }
            if (expert_hot_fast != nullptr) {
                tier = is_sup ? 2 : 0;
                fast_v = expert_hot_fast[cur_e];
            } else {
                tier = is_sup ? 2 : ((slot_freq[s] >= prot_thr) ? 1 : 0);
            }
        }
        const uint64_t age = slot_last_use[s];
        bool better = false;
        if (tier != best_tier) {
            better = (tier < best_tier);
        } else if (expert_hot_fast != nullptr) {
            if (fast_v != best_fast) better = (fast_v < best_fast);
            else better = (age < best_age);
        } else {
            better = (age < best_age);
        }
        if (better) {
            best_tier = tier;
            best_fast = fast_v;
            best_age = age;
            victim = s;
        }
    }
    if (victim < 0 && !strict_in_flight_safe) {
        victim = 0;
    }
    return victim;
}

int NemoChonkMoePool::select_belady_victim(
    int num_vram_slots,
    const int32_t* slot_to_expert,
    const uint64_t* slot_last_use,
    const uint32_t* slot_freq,
    const uint32_t* super_mask,
    const uint8_t* active_mask,
    const uint32_t* next_use_dist,
    uint32_t prot_thr,
    uint64_t in_flight_since_clock,
    bool strict_in_flight_safe) noexcept
{
    return select_lfu_lru_victim(
        num_vram_slots, slot_to_expert, slot_last_use, slot_freq,
        super_mask, active_mask, prot_thr, in_flight_since_clock,
        strict_in_flight_safe, next_use_dist);
}

void NemoChonkMoePool::compute_belady_next_use_dist(
    int num_vram_slots,
    const int32_t* slot_to_expert,
    const int32_t* expert_to_slot,
    const uint8_t* active_mask,
    const int32_t* lookahead_ids,
    int num_steps,
    int ids_per_step,
    int num_experts,
    uint32_t* out_next_use_dist) noexcept
{
    if (num_vram_slots <= 0 || !slot_to_expert || !out_next_use_dist) return;
    for (int s = 0; s < num_vram_slots; ++s) {
        const int cur_e = slot_to_expert[s];
        if (cur_e >= 0 && active_mask && active_mask[cur_e]) {
            out_next_use_dist[s] = 0u;
        } else {
            out_next_use_dist[s] = UINT32_MAX;
        }
    }
    if (!lookahead_ids || num_steps <= 0 || ids_per_step <= 0 || num_experts <= 0) {
        return;
    }
    if (expert_to_slot != nullptr) {
        for (int t = 0; t < num_steps; ++t) {
            const uint32_t dist = static_cast<uint32_t>(t + 1);
            const int32_t* row = lookahead_ids + size_t(t) * size_t(ids_per_step);
            for (int k = 0; k < ids_per_step; ++k) {
                const int e = row[k];
                if (e >= 0 && e < num_experts) {
                    const int s = expert_to_slot[e];
                    if (s >= 0 && s < num_vram_slots && out_next_use_dist[s] > dist) {
                        out_next_use_dist[s] = dist;
                    }
                }
            }
        }
    } else {
        for (int s = 0; s < num_vram_slots; ++s) {
            const int cur_e = slot_to_expert[s];
            if (cur_e < 0 || out_next_use_dist[s] == 0u) continue;
            for (int t = 0; t < num_steps; ++t) {
                const int32_t* row = lookahead_ids + size_t(t) * size_t(ids_per_step);
                bool found = false;
                for (int k = 0; k < ids_per_step; ++k) {
                    if (row[k] == cur_e) {
                        found = true;
                        break;
                    }
                }
                if (found) {
                    out_next_use_dist[s] = static_cast<uint32_t>(t + 1);
                    break;
                }
            }
        }
    }
}

const int32_t* NemoChonkMoePool::device_expert_to_slot(int layer_idx) const noexcept {
    if (!d_expert_to_slot_ || layer_idx < 0 || layer_idx >= static_cast<int>(layers_.size())) {
        return nullptr;
    }
    const int stride = (max_num_experts_ > 0) ? max_num_experts_ : cfg_.moe_num_experts;
    return d_expert_to_slot_ + size_t(layer_idx) * size_t(stride);
}

bool NemoChonkMoePool::layer_populated_for_topk(int layer_idx, int top_k) const noexcept {
    if (layer_idx < 0 || layer_idx >= static_cast<int>(layers_.size()) || top_k <= 0) {
        return false;
    }
    const auto& ld = layers_[size_t(layer_idx)];
    if (exl3_mode_) {
        return ld.num_vram_slots >= top_k;
    }
    if (ld.num_vram_slots < top_k) {
        return false;
    }
    int filled = 0;
    for (int s = 0; s < ld.num_vram_slots; ++s) {
        if (ld.slot_to_expert[size_t(s)] >= 0) {
            if (++filled >= top_k) return true;
        }
    }
    return false;
}

MoeCacheStats NemoChonkMoePool::stats() const {
    MoeCacheStats s = stats_;
    if (d_psr_reranks_ != nullptr) {
        uint64_t dev_reranks = 0;
        if (cudaMemcpy(&dev_reranks, d_psr_reranks_, sizeof(uint64_t), cudaMemcpyDeviceToHost) == cudaSuccess) {
            s.total_psr_reranks = dev_reranks;
        } else {
            (void)cudaGetLastError();
        }
    }
    return s;
}

void NemoChonkMoePool::refresh_cached_stats() noexcept {
    const MoeCacheStats s = stats();
    std::lock_guard<std::mutex> lk(cached_stats_mtx_);
    cached_stats_ = s;
}

MoeCacheStats NemoChonkMoePool::cached_stats() const noexcept {
    std::lock_guard<std::mutex> lk(cached_stats_mtx_);
    return cached_stats_;
}

void NemoChonkMoePool::reset_counters() {
    stats_.hits_vram = 0;
    stats_.hits_ram = 0;
    stats_.hits_nvme = 0;
    stats_.dma_bytes = 0;
    stats_.s2_redirects = 0;
    stats_.tail_skips = 0;
    stats_.total_routed_slots = 0;
    stats_.total_vram_hits = 0;
    stats_.total_ram_misses = 0;
    stats_.total_psr_reranks = 0;
    stats_.total_tokens = 0;
    stats_.total_token_layers = 0;
    next_stats_print_tokens_ = 256;
    if (d_psr_reranks_ != nullptr) {
        (void)cudaMemset(d_psr_reranks_, 0, sizeof(uint64_t));
    }
    {
        std::lock_guard<std::mutex> lk(cached_stats_mtx_);
        cached_stats_ = stats_;
    }
}

std::string NemoChonkMoePool::format_stats_summary(const MoeCacheStats& s, const char* tag) {
    const double slot_hit_pct = (s.total_routed_slots > 0)
        ? (100.0 * double(s.total_vram_hits) / double(s.total_routed_slots))
        : 0.0;
    const double misses_per_layer = (s.total_token_layers > 0)
        ? (double(s.total_ram_misses) / double(s.total_token_layers))
        : 0.0;
    const double misses_per_tok = (s.total_tokens > 0)
        ? (double(s.total_ram_misses) / double(s.total_tokens))
        : 0.0;
    const double dma_mib = double(s.dma_bytes) / (1024.0 * 1024.0);
    const double dma_mib_per_tok = (s.total_tokens > 0)
        ? (dma_mib / double(s.total_tokens))
        : 0.0;
    char buf[512];
    std::snprintf(
        buf, sizeof(buf),
        "[NemoChonkMoE][stats:%s] tokens=%llu routed=%llu vram_hits=%llu ram_misses=%llu "
        "slot_hit_rate=%.2f%% misses/layer=%.2f misses/tok=%.2f psr_reranks=%llu "
        "dma_bytes=%llu dma_mib=%.2f dma_mib/tok=%.2f",
        (tag && tag[0]) ? tag : "periodic",
        static_cast<unsigned long long>(s.total_tokens),
        static_cast<unsigned long long>(s.total_routed_slots),
        static_cast<unsigned long long>(s.total_vram_hits),
        static_cast<unsigned long long>(s.total_ram_misses),
        slot_hit_pct,
        misses_per_layer,
        misses_per_tok,
        static_cast<unsigned long long>(s.total_psr_reranks),
        static_cast<unsigned long long>(s.dma_bytes),
        dma_mib,
        dma_mib_per_tok);
    return std::string(buf);
}

void NemoChonkMoePool::print_stats_summary(const char* tag) const {
    const MoeCacheStats s = stats();
    const std::string line = format_stats_summary(s, tag);
    std::fprintf(stderr, "%s\n", line.c_str());
    std::fflush(stderr);
}

void NemoChonkMoePool::record_expert_touch(LayerDesc& ld, int e, float weight) noexcept {
    if (e < 0 || e >= ld.num_experts) return;
    if (static_cast<size_t>(e) < ld.hot_long.size()) {
        ld.hot_long[static_cast<size_t>(e)] += weight;
        ld.hot_fast[static_cast<size_t>(e)] += weight * hot_fast_inc_;
    }
}

void NemoChonkMoePool::record_tokens_processed(uint64_t n_tokens) {
    if (n_tokens == 0) return;
    stats_.total_tokens += n_tokens;

    // Half-Life-48 fast decay (grows increment instead of touching every expert every token)
    if (hot_half_life_ > 0.0f && !layers_.empty()) {
        hot_fast_inc_ *= static_cast<float>(std::pow(2.0, static_cast<double>(n_tokens) / static_cast<double>(hot_half_life_)));
        if (hot_fast_inc_ > 1.0e18f) {
            const float inv = 1.0f / hot_fast_inc_;
            for (auto& ld : layers_) {
                for (float& c : ld.hot_fast) c *= inv;
            }
            hot_fast_inc_ = 1.0f;
        }
        const uint64_t before = hot_aged_tokens_;
        hot_aged_tokens_ += n_tokens;
        for (uint64_t h = (hot_aged_tokens_ >> 11) - (before >> 11); h > 0; --h) {
            for (auto& ld : layers_) {
                for (float& c : ld.hot_long) c *= 0.5f;
            }
        }
    }

    if (!hot_file_.empty() && stats_.total_tokens >= next_hot_save_toks_) {
        (void)save_hot_file();
        next_hot_save_toks_ = ((stats_.total_tokens / 500ULL) + 1ULL) * 500ULL;
    }

    if (moe_stats_enabled_ && stats_.total_tokens >= next_stats_print_tokens_) {
        print_stats_summary("periodic");
        next_stats_print_tokens_ = ((stats_.total_tokens / 256ULL) + 1ULL) * 256ULL;
    }
}

bool NemoChonkMoePool::is_layer_pinned(int layer_idx) const noexcept {
    if (!layer_pinned_ || layer_idx < 0 || layer_idx >= layer_pinned_count_) {
        return false;
    }
    return layer_pinned_[layer_idx].load(std::memory_order_acquire) != 0;
}

void NemoChonkMoePool::join_async_cpu_dispatch() {
    if (!async_cpu_dispatched_) return;
    {
        std::unique_lock<std::mutex> lk(dispatch_mtx_);
        dispatch_cv_.wait(lk, [this]() { return dispatch_done_; });
        dispatch_done_ = false;
    }
    async_cpu_dispatched_ = false;
    route_copy_recorded_ = false;
}

void NemoChonkMoePool::start_cpu_pool() {
    if (cpu_dispatch_thread_.joinable() || !cpu_workers_.empty()) return;
    cpu_stop_.store(false, std::memory_order_relaxed);
    cpu_gen_.store(0, std::memory_order_relaxed);
    const int hw = std::max(1, int(std::thread::hardware_concurrency()));
    const int default_threads = std::clamp(hw / 2, 4, 16);
    const int target = (cpu_threads_ > 0) ? cpu_threads_ : default_threads;
    const int nw = std::max(1, std::min(target, hw));
    cpu_workers_.reserve(size_t(nw - 1));

    for (int w = 1; w < nw; ++w) {
        cpu_workers_.emplace_back([this, w, nw]() {
            uint64_t seen = 0;
            while (!cpu_stop_.load(std::memory_order_relaxed)) {
                uint64_t g = cpu_gen_.load(std::memory_order_acquire);
                if (g == seen) {
                    int spins = 0;
                    while ((g = cpu_gen_.load(std::memory_order_acquire)) == seen &&
                           !cpu_stop_.load(std::memory_order_relaxed) && spins < 2000) {
                        cpu_relax_pause();
                        ++spins;
                    }
                    if (g == seen) {
                        std::unique_lock<std::mutex> lk(cpu_mtx_);
                        cpu_cv_.wait(lk, [&]() {
                            return cpu_gen_.load(std::memory_order_acquire) != seen ||
                                   cpu_stop_.load(std::memory_order_relaxed);
                        });
                        g = cpu_gen_.load(std::memory_order_acquire);
                    }
                }
                if (cpu_stop_.load(std::memory_order_relaxed)) break;
                seen = g;

                const auto& jb = cpu_job_;
                if (jb.phase == 1) {
                    const int tot = jb.num_experts * jb.FF;
                    const int r0 = (w * tot) / nw;
                    const int r1 = ((w + 1) * tot) / nw;
                    for (int idx = r0; idx < r1; ) {
                        const int e = idx / jb.FF;
                        const int j0 = idx - e * jb.FF;
                        const int j1 = std::min(jb.FF, j0 + (r1 - idx));
                        mxfp4_moe_w1_clamped_relu2_tile_cpu(
                            jb.w1_q_ptrs[e], jb.w1_s_ptrs[e],
                            h_x_m1_, jb.L, j0, j1, jb.clamp_scale,
                            h_inter_cpu_.data() + size_t(e) * size_t(jb.FF));
                        idx += (j1 - j0);
                    }
                } else if (jb.phase == 2) {
                    const int d0 = (w * jb.L) / nw;
                    const int d1 = ((w + 1) * jb.L) / nw;
                    mxfp4_moe_w2_accum_rows_cpu(
                        jb.w2_q_ptrs, jb.w2_s_ptrs, jb.weights,
                        h_inter_cpu_.data(), jb.num_experts,
                        h_y_cpu_m1_, d0, d1, jb.L, jb.FF);
                } else if (jb.phase == 3) {
                    execute_verify_worker(w);
                }
                cpu_done_.fetch_add(1, std::memory_order_release);
            }
        });
    }

    if (async_cpu_dispatch_) {
        {
            std::lock_guard<std::mutex> lk(dispatch_mtx_);
            dispatch_stop_ = false;
            dispatch_pending_ = false;
            dispatch_done_ = false;
            dispatch_mode_ = DispatchMode::NONE;
            dispatch_layer_idx_ = -1;
            dispatch_need_y_sync_ = false;
            dispatch_allow_cpu_ = false;
            dispatch_dma_promoted_ = false;
            dispatch_need_verify_y_sync_ = false;
            dispatch_verify_ready_ = false;
            dispatch_verify_M_ = 0;
            dispatch_verify_total_pairs_ = 0;
            dispatch_verify_s2_redirects_ = 0;
            dispatch_verify_tail_skips_ = 0;
            dispatch_err_ = cudaSuccess;
            dispatch_cpu_k_ = 0;
            dispatch_gpu_k_ = 0;
        }
        async_cpu_dispatched_ = false;

        cpu_dispatch_thread_ = std::thread([this]() {
            (void)cudaSetDevice(device_id_);
            for (;;) {
                DispatchMode mode = DispatchMode::NONE;
                int layer_idx = -1;
                bool need_y_sync = false;
                bool allow_cpu = false;
                int verify_m = 0;
                bool need_vy_sync = false;
                {
                    std::unique_lock<std::mutex> lk(dispatch_mtx_);
                    dispatch_cv_.wait(lk, [this]() {
                        return dispatch_stop_ || dispatch_pending_;
                    });
                    if (dispatch_stop_) break;
                    mode = dispatch_mode_;
                    layer_idx = dispatch_layer_idx_;
                    need_y_sync = dispatch_need_y_sync_;
                    allow_cpu = dispatch_allow_cpu_;
                    verify_m = dispatch_verify_M_;
                    need_vy_sync = dispatch_need_verify_y_sync_;
                }

                cudaError_t err = cudaSuccess;
                int cpu_k = 0;
                int gpu_k = 0;
                bool dma_promoted = false;
                bool verify_ready = false;
                int verify_total_pairs = 0;
                uint64_t verify_s2_red = 0;
                uint64_t verify_tail_skip = 0;
                {
                    ActiveScope active_guard(inference_active_);
                    std::shared_lock<std::shared_mutex> reg_rlock(reg_rw_mtx_);

                    err = cudaEventSynchronize(ev_route_copy_);
                    if (mode == DispatchMode::M1) {
                        if (err == cudaSuccess && need_y_sync && ev_y_cpu_h2d_) {
                            err = cudaEventSynchronize(ev_y_cpu_h2d_);
                        }
                        if (err == cudaSuccess && layer_idx >= 0 && layer_idx < static_cast<int>(layers_.size())) {
                            auto& ld = layers_[layer_idx];
                            const int E = ld.num_experts;
                            const int hit_k = std::clamp(int(h_route_res_->hit_k), 0, 16);
                            const int miss_k = std::clamp(int(h_route_res_->miss_k), 0, 16);
                            for (int i = 0; i < miss_k; ++i) {
                                const int e = h_route_res_->miss_ids[i];
                                const float w = h_route_res_->miss_w[i];
                                if (allow_cpu && cpu_k < cpu_miss_cap_ && e >= 0 && e < E && ld.ram_miss_hits[e] < 3) {
                                    dispatch_cpu_ids_[cpu_k] = e;
                                    dispatch_cpu_w_[cpu_k] = w;
                                    ++cpu_k;
                                } else {
                                    dispatch_gpu_ids_[gpu_k] = e;
                                    dispatch_gpu_w_[gpu_k] = w;
                                    ++gpu_k;
                                }
                            }
                            // Overlap NVMe readahead for cold GPU-DMA misses with DMA + CPU compute
                            for (int i = 0; i < gpu_k; ++i) {
                                const int e = dispatch_gpu_ids_[i];
                                if (e >= 0 && e < E && !ld.expert_in_ram[e]) {
                                    advise_expert_willneed(
                                        ld.mmap_w1_q[e], ld.w1_q_bytes,
                                        ld.mmap_w1_s[e], ld.w1_s_bytes,
                                        ld.mmap_w2_q[e], ld.w2_q_bytes,
                                        ld.mmap_w2_s[e], ld.w2_s_bytes);
                                }
                            }
                            // 3-way overlap: launch PCIe DMA on copy_stream_ during Graph B whenever
                            // strictly safe evictable slots exist (no compute_stream API calls needed!).
                            if (gpu_k > 0 && async_dma_promote_ && ld.pure_lru == nullptr && E <= 512) {
                                uint8_t active_mask[512] = {};
                                for (int i = 0; i < hit_k; ++i) {
                                    const int he = h_route_res_->hit_ids[i];
                                    if (he >= 0 && he < E) active_mask[he] = 1;
                                }
                                for (int i = 0; i < miss_k; ++i) {
                                    const int me = h_route_res_->miss_ids[i];
                                    if (me >= 0 && me < E) active_mask[me] = 1;
                                }
                                const int safe_slots = count_safe_evictable_slots(
                                    ld.num_vram_slots,
                                    ld.slot_to_expert.data(),
                                    ld.slot_last_use.data(),
                                    ld.super_mask,
                                    active_mask,
                                    in_flight_since_clock_);
                                if (safe_slots >= gpu_k) {
                                    try {
                                        promote_wave_async(
                                            ld, dispatch_gpu_ids_, nullptr, gpu_k,
                                            active_mask, 0, dispatch_gpu_slots_,
                                            &in_flight_since_clock_, /*compute_stream=*/nullptr, h_slot_upd_,
                                            /*strict_no_compute_sync=*/true);
                                        err = cudaEventRecord(ev_dma_done_, copy_stream_);
                                        if (err == cudaSuccess) {
                                            dma_promoted = true;
                                        }
                                    } catch (...) {
                                        err = cudaErrorUnknown;
                                        dma_promoted = false;
                                    }
                                }
                            }
                            // Concurrently while PCIe DMA flies on copy_stream_, run AVX-512 CPU misses
                            if (err == cudaSuccess && cpu_k > 0) {
                                run_cpu_m1_misses(ld, dispatch_cpu_ids_, dispatch_cpu_w_, cpu_k);
                            }
                        }
                    } else if (mode == DispatchMode::VERIFY_M) {
                        if (err == cudaSuccess && need_vy_sync && ev_verify_y_h2d_) {
                            err = cudaEventSynchronize(ev_verify_y_h2d_);
                        }
                        if (err == cudaSuccess && layer_idx >= 0 && layer_idx < static_cast<int>(layers_.size()) &&
                            verify_m >= 2 && verify_m <= MAX_VERIFY_M) {
                            const auto& ld = layers_[layer_idx];
                            const int K = cfg_.moe_top_k;
                            const int E = ld.num_experts;
                            apply_s2_redirect_and_tail_skip_batch(
                                ld.expert_to_slot.data(), ld.super_mask,
                                verify_m, K, E, s2_redirect_thresh_, tail_skip_thresh_,
                                h_topk_ids_, h_topk_w_, verify_s2_red, verify_tail_skip);
                            verify_total_pairs = build_batch_miss_map(
                                ld.expert_to_slot.data(), verify_m, K, E,
                                h_topk_ids_, h_topk_w_,
                                dispatch_verify_counts_, dispatch_verify_offsets_,
                                dispatch_verify_tok_idx_, dispatch_verify_tok_w_,
                                dispatch_verify_hits_, dispatch_verify_misses_);
                            if (verify_total_pairs > 0 && !dispatch_verify_misses_.empty()) {
                                for (int e : dispatch_verify_misses_) {
                                    if (!ld.expert_in_ram[e]) {
                                        advise_expert_willneed(
                                            ld.mmap_w1_q[e], ld.w1_q_bytes,
                                            ld.mmap_w1_s[e], ld.w1_s_bytes,
                                            ld.mmap_w2_q[e], ld.w2_q_bytes,
                                            ld.mmap_w2_s[e], ld.w2_s_bytes);
                                    }
                                }
                                partition_verify_misses_readonly(
                                    ld.num_vram_slots,
                                    ld.slot_to_expert.data(),
                                    ld.ram_miss_hits.data(),
                                    int(dispatch_verify_hits_.size()),
                                    dispatch_verify_misses_,
                                    dispatch_verify_promote_misses_,
                                    dispatch_verify_cpu_misses_);
                                if (!dispatch_verify_cpu_misses_.empty()) {
                                    run_cpu_verify_misses(
                                        ld, dispatch_verify_cpu_misses_,
                                        dispatch_verify_counts_, dispatch_verify_offsets_,
                                        dispatch_verify_tok_idx_, dispatch_verify_tok_w_,
                                        verify_m);
                                }
                            } else {
                                dispatch_verify_promote_misses_.clear();
                                dispatch_verify_cpu_misses_.clear();
                            }
                            verify_ready = true;
                        }
                    }
                }

                {
                    std::lock_guard<std::mutex> lk(dispatch_mtx_);
                    dispatch_err_ = err;
                    dispatch_cpu_k_ = cpu_k;
                    dispatch_gpu_k_ = gpu_k;
                    dispatch_dma_promoted_ = dma_promoted;
                    dispatch_verify_ready_ = verify_ready;
                    dispatch_verify_total_pairs_ = verify_total_pairs;
                    dispatch_verify_s2_redirects_ = verify_s2_red;
                    dispatch_verify_tail_skips_ = verify_tail_skip;
                    dispatch_pending_ = false;
                    dispatch_done_ = true;
                }
                dispatch_cv_.notify_one();
            }
        });
    }
}

void NemoChonkMoePool::stop_cpu_pool() {
    // Stop async dispatcher FIRST so it finishes any active worker job while cpu_workers_ are alive.
    if (cpu_dispatch_thread_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(dispatch_mtx_);
            dispatch_stop_ = true;
        }
        dispatch_cv_.notify_all();
        cpu_dispatch_thread_.join();
    }
    {
        std::lock_guard<std::mutex> lk(dispatch_mtx_);
        dispatch_stop_ = false;
        dispatch_pending_ = false;
        dispatch_done_ = false;
        dispatch_mode_ = DispatchMode::NONE;
        dispatch_layer_idx_ = -1;
        dispatch_need_y_sync_ = false;
        dispatch_allow_cpu_ = false;
        dispatch_dma_promoted_ = false;
        dispatch_need_verify_y_sync_ = false;
        dispatch_verify_ready_ = false;
        dispatch_verify_M_ = 0;
        dispatch_verify_total_pairs_ = 0;
        dispatch_verify_s2_redirects_ = 0;
        dispatch_verify_tail_skips_ = 0;
        dispatch_err_ = cudaSuccess;
        dispatch_cpu_k_ = 0;
        dispatch_gpu_k_ = 0;
    }
    async_cpu_dispatched_ = false;

    if (!cpu_workers_.empty()) {
        {
            std::lock_guard<std::mutex> lk(cpu_mtx_);
            cpu_stop_.store(true, std::memory_order_release);
        }
        cpu_cv_.notify_all();
        for (auto& t : cpu_workers_) {
            if (t.joinable()) t.join();
        }
        cpu_workers_.clear();
    }
}

void NemoChonkMoePool::run_cpu_m1_misses(
    const LayerDesc& ld, const int* miss_ids, const float* miss_w, int count)
{
    const int L = cfg_.moe_latent_dim;
    const int FF = (ld.ff_dim > 0) ? ld.ff_dim : cfg_.moe_expert_hidden_dim;
    const int nw = int(cpu_workers_.size()) + 1;

    cpu_job_.num_experts = count;
    cpu_job_.L = L;
    cpu_job_.FF = FF;
    cpu_job_.clamp_scale = cfg_.squared_relu_tanh_clamp_scale;
    const bool use_host_packed = !ld.host_packed.empty();

    for (int i = 0; i < count; ++i) {
        const int e = miss_ids[i];
        if (use_host_packed && ld.host_packed[e] != nullptr) {
            const uint8_t* p = ld.host_packed[e];
            cpu_job_.w1_q_ptrs[i] = p + ld.off_w1_q;
            cpu_job_.w1_s_ptrs[i] = p + ld.off_w1_s;
            cpu_job_.w2_q_ptrs[i] = p + ld.off_w2_q;
            cpu_job_.w2_s_ptrs[i] = p + ld.off_w2_s;
        } else {
            cpu_job_.w1_q_ptrs[i] = ld.mmap_w1_q[e];
            cpu_job_.w1_s_ptrs[i] = ld.mmap_w1_s[e];
            cpu_job_.w2_q_ptrs[i] = ld.mmap_w2_q[e];
            cpu_job_.w2_s_ptrs[i] = ld.mmap_w2_s[e];
        }
        cpu_job_.weights[i] = miss_w[i];
    }

    auto dispatch = [&](int phase) {
        cpu_job_.phase = phase;
        cpu_done_.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(cpu_mtx_);
            cpu_gen_.fetch_add(1, std::memory_order_release);
        }
        cpu_cv_.notify_all();

        if (phase == 1) {
            const int tot = count * FF;
            const int r1 = tot / nw;
            for (int idx = 0; idx < r1; ) {
                const int e = idx / FF;
                const int j0 = idx - e * FF;
                const int j1 = std::min(FF, j0 + (r1 - idx));
                mxfp4_moe_w1_clamped_relu2_tile_cpu(
                    cpu_job_.w1_q_ptrs[e], cpu_job_.w1_s_ptrs[e],
                    h_x_m1_, L, j0, j1, cpu_job_.clamp_scale,
                    h_inter_cpu_.data() + size_t(e) * size_t(FF));
                idx += (j1 - j0);
            }
        } else {
            const int d1 = L / nw;
            mxfp4_moe_w2_accum_rows_cpu(
                cpu_job_.w2_q_ptrs, cpu_job_.w2_s_ptrs, cpu_job_.weights,
                h_inter_cpu_.data(), count, h_y_cpu_m1_, 0, d1, L, FF);
        }
        while (cpu_done_.load(std::memory_order_acquire) < nw - 1) {
            cpu_relax_pause();
        }
    };

    dispatch(1);
    dispatch(2);
}

void NemoChonkMoePool::execute_verify_worker(int w) {
    const auto& jb = cpu_job_;
    const int M = jb.verify_M;
    const int L = jb.L;
    const int FF = jb.FF;
    const size_t ml = size_t(M) * size_t(L);
    float* wy   = verify_worker_y_.data()   + size_t(w) * verify_worker_stride_;
    float* wx   = verify_worker_x_.data()   + size_t(w) * verify_worker_stride_;
    float* wout = verify_worker_out_.data() + size_t(w) * verify_worker_stride_;
    bool touched = false;

    for (;;) {
        const int tidx = verify_next_task_.fetch_add(1, std::memory_order_relaxed);
        if (tidx >= jb.verify_num_tasks) break;
        if (!touched) {
            std::memset(wy, 0, ml * sizeof(float));
            touched = true;
        }
        const auto& t = verify_tasks_[size_t(tidx)];
        const int cnt = t.tok_count;
        for (int k = 0; k < cnt; ++k) {
            const int m = t.tok_idx[k];
            std::memcpy(wx + size_t(k) * size_t(L),
                        h_x_verify_ + size_t(m) * size_t(L),
                        size_t(L) * sizeof(float));
        }
        std::memset(wout, 0, size_t(cnt) * size_t(L) * sizeof(float));
        mxfp4_moe_expert_batch_cpu(
            t.w1_q, t.w1_s, t.w2_q, t.w2_s,
            wx, t.tok_w, cnt, L, FF, jb.clamp_scale, wout,
            -1.0f, t.j_begin, t.j_end);
        for (int k = 0; k < cnt; ++k) {
            const int m = t.tok_idx[k];
            float* dst = wy + size_t(m) * size_t(L);
            const float* src = wout + size_t(k) * size_t(L);
            for (int d = 0; d < L; ++d) {
                dst[d] += src[d];
            }
        }
    }
    verify_worker_touched_[size_t(w) * 64] = touched ? 1u : 0u;
}

void NemoChonkMoePool::run_cpu_verify_misses(
    const LayerDesc& ld,
    const std::vector<int>& cpu_misses,
    const std::vector<int>& counts,
    const std::vector<int>& offsets,
    const std::vector<int32_t>& all_tok_idx,
    const std::vector<float>& all_tok_w,
    int M)
{
    const int L = cfg_.moe_latent_dim;
    const int FF = (ld.ff_dim > 0) ? ld.ff_dim : cfg_.moe_expert_hidden_dim;
    const int nw = int(cpu_workers_.size()) + 1;
    const int n_exp = int(cpu_misses.size());
    if (n_exp <= 0 || M <= 0) return;

    const bool use_host_packed = !ld.host_packed.empty();
    int tiles_per_exp = 1;
    if (n_exp < nw && FF >= 512) {
        const int max_tiles = FF / 256;
        const int want_tiles = (nw + n_exp - 1) / n_exp;
        tiles_per_exp = std::max(1, std::min(max_tiles, want_tiles));
    }
    const int ng_ff = FF >> 5;

    verify_tasks_.clear();
    verify_tasks_.reserve(size_t(n_exp) * size_t(tiles_per_exp));
    for (int i = 0; i < n_exp; ++i) {
        const int e = cpu_misses[size_t(i)];
        const int cnt_total = counts[size_t(e)];
        if (cnt_total <= 0) continue;
        const int off = offsets[size_t(e)];
        const uint8_t *w1q, *w1s, *w2q, *w2s;
        if (use_host_packed && ld.host_packed[size_t(e)] != nullptr) {
            const uint8_t* p = ld.host_packed[size_t(e)];
            w1q = p + ld.off_w1_q;
            w1s = p + ld.off_w1_s;
            w2q = p + ld.off_w2_q;
            w2s = p + ld.off_w2_s;
        } else {
            w1q = ld.mmap_w1_q[size_t(e)];
            w1s = ld.mmap_w1_s[size_t(e)];
            w2q = ld.mmap_w2_q[size_t(e)];
            w2s = ld.mmap_w2_s[size_t(e)];
        }

        for (int p0 = 0; p0 < cnt_total; p0 += MAX_VERIFY_M) {
            const int c = std::min(MAX_VERIFY_M, cnt_total - p0);
            for (int ti = 0; ti < tiles_per_exp; ++ti) {
                const int g0 = (ti * ng_ff) / tiles_per_exp;
                const int g1 = ((ti + 1) * ng_ff) / tiles_per_exp;
                if (g0 >= g1) continue;
                CpuVerifyTask task{};
                task.w1_q = w1q;
                task.w1_s = w1s;
                task.w2_q = w2q;
                task.w2_s = w2s;
                task.tok_count = c;
                for (int k = 0; k < c; ++k) {
                    task.tok_idx[k] = all_tok_idx[size_t(off + p0 + k)];
                    task.tok_w[k] = all_tok_w[size_t(off + p0 + k)];
                }
                task.j_begin = g0 << 5;
                task.j_end = g1 << 5;
                verify_tasks_.push_back(task);
            }
        }
    }
    if (verify_tasks_.empty()) return;

    cpu_job_.phase = 3;
    cpu_job_.L = L;
    cpu_job_.FF = FF;
    cpu_job_.clamp_scale = cfg_.squared_relu_tanh_clamp_scale;
    cpu_job_.verify_M = M;
    cpu_job_.verify_num_tasks = int(verify_tasks_.size());
    verify_next_task_.store(0, std::memory_order_relaxed);
    cpu_done_.store(0, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(cpu_mtx_);
        cpu_gen_.fetch_add(1, std::memory_order_release);
    }
    cpu_cv_.notify_all();

    execute_verify_worker(0);

    while (cpu_done_.load(std::memory_order_acquire) < nw - 1) {
        cpu_relax_pause();
    }

    if (verify_y_h2d_recorded_ && ev_verify_y_h2d_) {
        HF_CUDA_CHECK(cudaEventSynchronize(ev_verify_y_h2d_));
        verify_y_h2d_recorded_ = false;
    }

    const size_t ml = size_t(M) * size_t(L);
    bool first = true;
    for (int w = 0; w < nw; ++w) {
        if (!verify_worker_touched_[size_t(w) * 64]) continue;
        const float* wy = verify_worker_y_.data() + size_t(w) * verify_worker_stride_;
        if (first) {
            std::memcpy(h_y_verify_, wy, ml * sizeof(float));
            first = false;
        } else {
            for (size_t i = 0; i < ml; ++i) {
                h_y_verify_[i] += wy[i];
            }
        }
    }
    if (first) {
        std::memset(h_y_verify_, 0, ml * sizeof(float));
    }
}

void NemoChonkMoePool::release() {
    if (!hot_file_.empty() && !layers_.empty() && !exl3_mode_ && stats_.total_tokens > 0) {
        (void)save_hot_file();
    }
    if (w2_sparsity_probe_ && d_w2_sparsity_cnt_) {
        uint64_t cnt[4] = {};
        if (cudaMemcpy(cnt, d_w2_sparsity_cnt_, 4 * sizeof(uint64_t), cudaMemcpyDeviceToHost) == cudaSuccess &&
            cnt[0] > 0 && cnt[2] > 0) {
            std::fprintf(stderr,
                "[NemoChonkMoE][W2SparsityProbe] elems=%llu zero=%.2f%% | blk32=%llu all_zero=%.2f%%\n",
                static_cast<unsigned long long>(cnt[0]),
                100.0 * double(cnt[1]) / double(cnt[0]),
                static_cast<unsigned long long>(cnt[2]),
                100.0 * double(cnt[3]) / double(cnt[2]));
            std::fflush(stderr);
        }
    }
    if (moe_stats_enabled_ && stats_.total_routed_slots > 0) {
        print_stats_summary("shutdown");
    }
    stop_prefetch_.store(true, std::memory_order_release);
    stop_cpu_pool();
    if (prefetch_thread_.joinable()) prefetch_thread_.join();
    inference_active_.store(0, std::memory_order_relaxed);
    ram_prefetched_bytes_.store(0, std::memory_order_relaxed);
    ram_budget_bytes_ = 0;
    desc_batch_idx_ = 0;
    step_clock_ = 0;
    in_flight_since_clock_ = 1;
    last_compute_stream_ = nullptr;
    route_copy_recorded_ = false;
    route_copied_x_ = false;
    route_copied_x_verify_ = false;
    route_copied_x_verify_m_ = 0;
    y_cpu_h2d_recorded_ = false;
    if (verify_y_h2d_recorded_ && ev_verify_y_h2d_) {
        (void)cudaEventSynchronize(ev_verify_y_h2d_);
    }
    verify_y_h2d_recorded_ = false;
    last_y_cpu_stream_ = nullptr;
    device_id_ = 0;
    cpu_miss_cap_ = DEFAULT_CPU_MISS_CAP;
    async_cpu_dispatch_ = true;
    async_dma_promote_ = true;
    async_verify_dispatch_ = true;
    dispatch_verify_counts_.clear();
    dispatch_verify_offsets_.clear();
    dispatch_verify_tok_idx_.clear();
    dispatch_verify_tok_w_.clear();
    dispatch_verify_hits_.clear();
    dispatch_verify_misses_.clear();
    dispatch_verify_promote_misses_.clear();
    dispatch_verify_cpu_misses_.clear();
    if (copy_stream_) {
        (void)cudaStreamSynchronize(copy_stream_);
    }
    destroy_rocb_pingpong_state(this);
    if (exl3_stage_busy_ && ev_exl3_stage_) {
        (void)cudaEventSynchronize(ev_exl3_stage_);
    }
    if (exl3_tok_h2d_recorded_ && ev_exl3_tok_h2d_) {
        (void)cudaEventSynchronize(ev_exl3_tok_h2d_);
    }
    if (opdiag_h2d_recorded_ && ev_opdiag_h2d_) {
        (void)cudaEventSynchronize(ev_opdiag_h2d_);
    }
    if (ev_opdiag_h2d_)   { (void)cudaEventDestroy(ev_opdiag_h2d_); ev_opdiag_h2d_ = nullptr; }
    if (h_opdiag_stage_)  { (void)cudaFreeHost(h_opdiag_stage_); h_opdiag_stage_ = nullptr; }
    h_opdiag_stage_elems_ = 0;
    opdiag_h2d_recorded_ = false;
    opdiag_shadow_.clear();
    opdiag_shadow_enabled_ = false;
    for (auto& d : opdiag_slot_deltas_) d.reset();
    opdiag_slot_scales_.fill(0.0f);
    for (auto& p : opdiag_slot_paths_) p.clear();
    opdiag_clamp_limit_ = kDefaultOpDiagDeltaClamp;
    opdiag_swap_count_ = 0;
    if (ev_exl3_stage_)   { (void)cudaEventDestroy(ev_exl3_stage_); ev_exl3_stage_ = nullptr; }
    if (ev_exl3_tok_h2d_) { (void)cudaEventDestroy(ev_exl3_tok_h2d_); ev_exl3_tok_h2d_ = nullptr; }
    if (h_exl3_stage_)    { (void)cudaFreeHost(h_exl3_stage_); h_exl3_stage_ = nullptr; }
    if (h_exl3_tok_idx_)  { (void)cudaFreeHost(h_exl3_tok_idx_); h_exl3_tok_idx_ = nullptr; }
    if (h_exl3_tok_w_)    { (void)cudaFreeHost(h_exl3_tok_w_); h_exl3_tok_w_ = nullptr; }
    exl3_mode_ = false;
    full_vram_exl3_ = false;
    trunk_full_vram_exl3_ = false;
    exl3_resident_only_ = false;
    exl3_reclaimed_scratch_bytes_ = 0;
    max_num_experts_ = 0;
    max_ff_dim_ = 0;
    exl3_max_m_slot_ = 0;
    exl3_max_expert_bytes_ = 0;
    exl3_max_pairs_ = 0;
    exl3_ws_bytes_ = 0;
    exl3_experts_rel_start_ = 0;
    exl3_experts_rel_end_ = 0;
    d_exl3_expert_table_ = nullptr;
    d_exl3_x_rot_ = nullptr;
    d_exl3_a1_rot_ = nullptr;
    d_exl3_x_f16_ = nullptr;
    d_exl3_h1_f32_ = nullptr;
    d_exl3_a1_f16_ = nullptr;
    d_exl3_y_f32_ = nullptr;
    d_exl3_ws_ = nullptr;
    d_exl3_tok_idx_ = nullptr;
    d_exl3_tok_w_ = nullptr;
    d_exl3_stage_ = nullptr;
    exl3_stage_busy_ = false;
    exl3_tok_h2d_recorded_ = false;
    exl3_m1_topk_ids_ptr_ = nullptr;
    exl3_m1_topk_w_ptr_ = nullptr;
    exl3_batch_topk_ids_ptr_ = nullptr;
    exl3_batch_topk_w_ptr_ = nullptr;
    exl3_batch_used_gpu_route_ = false;
    exl3_counts_.clear();
    exl3_offsets_.clear();
    exl3_cursors_.clear();
    for (auto& ld : layers_) {
        if (ld.pure_lru) {
            (void)nefon::pure_lru::destroy_lru(ld.pure_lru);
            ld.pure_lru = nullptr;
        }
    }
    layers_.clear();
    layer_pinned_.reset();
    layer_pinned_count_ = 0;
    tail_skip_thresh_ = 0.0f;
    s2_redirect_thresh_ = 0.0f;
    use_pure_lru_ = false;
    belady_evict_enabled_ = true;
    moe_stats_enabled_ = false;
    next_stats_print_tokens_ = 256;
    lru_scratch_cap_ = 0;
    {
        std::lock_guard<std::mutex> lk(cached_stats_mtx_);
        cached_stats_ = MoeCacheStats{};
    }

    if (h_lru_keys_)         { (void)cudaFreeHost(h_lru_keys_); h_lru_keys_ = nullptr; }
    if (h_lru_slots_)        { (void)cudaFreeHost(h_lru_slots_); h_lru_slots_ = nullptr; }
    if (d_lru_keys_)         { (void)cudaFree(d_lru_keys_); d_lru_keys_ = nullptr; }
    if (d_lru_cnt_)          { (void)cudaFree(d_lru_cnt_); d_lru_cnt_ = nullptr; }
    if (d_lru_slots_)        { (void)cudaFree(d_lru_slots_); d_lru_slots_ = nullptr; }
    if (d_lru_misses_)       { (void)cudaFree(d_lru_misses_); d_lru_misses_ = nullptr; }
    if (d_lru_evicted_)      { (void)cudaFree(d_lru_evicted_); d_lru_evicted_ = nullptr; }
    if (d_super_expert_mask_) { (void)cudaFree(d_super_expert_mask_); d_super_expert_mask_ = nullptr; }
    if (d_psr_reranks_)      { (void)cudaFree(d_psr_reranks_); d_psr_reranks_ = nullptr; }
    if (d_exl3_w2_done_)     { (void)cudaFree(d_exl3_w2_done_); d_exl3_w2_done_ = nullptr; }
    exl3_w2_done_cap_ = 0;

    for (uint8_t* slab : pinned_host_slabs_) {
        if (slab) (void)cudaFreeHost(slab);
    }
    pinned_host_slabs_.clear();

    if (h_x_m1_)      { (void)cudaFreeHost(h_x_m1_); h_x_m1_ = nullptr; }
    if (h_y_cpu_m1_)  { (void)cudaFreeHost(h_y_cpu_m1_); h_y_cpu_m1_ = nullptr; }
    if (d_y_cpu_m1_)  { (void)cudaFree(d_y_cpu_m1_); d_y_cpu_m1_ = nullptr; }
    if (h_x_verify_)  { (void)cudaFreeHost(h_x_verify_); h_x_verify_ = nullptr; }
    if (h_y_verify_)  { (void)cudaFreeHost(h_y_verify_); h_y_verify_ = nullptr; }
    if (d_y_verify_)  { (void)cudaFree(d_y_verify_); d_y_verify_ = nullptr; }
    h_inter_cpu_.clear();
    verify_worker_stride_ = 0;
    verify_worker_y_.clear();
    verify_worker_x_.clear();
    verify_worker_out_.clear();
    verify_worker_touched_.clear();
    verify_tasks_.clear();
    cpu_miss_enabled_ = false;
    cpu_verify_miss_enabled_ = false;

    if (ev_route_done_)     { (void)cudaEventDestroy(ev_route_done_); ev_route_done_ = nullptr; }
    if (ev_route_copy_)     { (void)cudaEventDestroy(ev_route_copy_); ev_route_copy_ = nullptr; }
    if (ev_y_cpu_h2d_)      { (void)cudaEventDestroy(ev_y_cpu_h2d_); ev_y_cpu_h2d_ = nullptr; }
    if (ev_verify_x_copy_)  { (void)cudaEventDestroy(ev_verify_x_copy_); ev_verify_x_copy_ = nullptr; }
    if (ev_verify_y_h2d_)   { (void)cudaEventDestroy(ev_verify_y_h2d_); ev_verify_y_h2d_ = nullptr; }
    if (ev_dma_done_)       { (void)cudaEventDestroy(ev_dma_done_); ev_dma_done_ = nullptr; }
    if (ev_compute_busy_)   { (void)cudaEventDestroy(ev_compute_busy_); ev_compute_busy_ = nullptr; }
    for (int i = 0; i < 2; ++i) {
        if (ev_bounce_done_[i]) { (void)cudaEventDestroy(ev_bounce_done_[i]); ev_bounce_done_[i] = nullptr; }
        if (ev_stage_free_[i])  { (void)cudaEventDestroy(ev_stage_free_[i]);  ev_stage_free_[i] = nullptr; }
    }
    d_stage_vram_ = nullptr;
    for (int i = 0; i < DESC_RING; ++i) {
        if (ev_desc_h2d_[i]) { (void)cudaEventDestroy(ev_desc_h2d_[i]); ev_desc_h2d_[i] = nullptr; }
        if (h_desc_slab_[i]) { (void)cudaFreeHost(h_desc_slab_[i]); h_desc_slab_[i] = nullptr; }
        if (d_desc_slab_[i]) { (void)cudaFree(d_desc_slab_[i]); d_desc_slab_[i] = nullptr; }
    }
    desc_slab_bytes_ = 0;

    if (copy_stream_)       { (void)cudaStreamDestroy(copy_stream_); copy_stream_ = nullptr; }
    if (h_bounce_)          { (void)cudaFreeHost(h_bounce_); h_bounce_ = nullptr; }
    if (h_topk_ids_)        { (void)cudaFreeHost(h_topk_ids_); h_topk_ids_ = nullptr; }
    if (h_topk_w_)          { (void)cudaFreeHost(h_topk_w_); h_topk_w_ = nullptr; }
    if (h_m1_desc_)         { (void)cudaFreeHost(h_m1_desc_); h_m1_desc_ = nullptr; }
    if (d_m1_desc_)         { (void)cudaFree(d_m1_desc_); d_m1_desc_ = nullptr; }
    if (d_x_q_m1_)          { (void)cudaFree(d_x_q_m1_); d_x_q_m1_ = nullptr; }
    if (d_x_s_m1_)          { (void)cudaFree(d_x_s_m1_); d_x_s_m1_ = nullptr; }
    if (d_inter_m1_)        { (void)cudaFree(d_inter_m1_); d_inter_m1_ = nullptr; }
    if (d_inter_q_m1_)      { (void)cudaFree(d_inter_q_m1_); d_inter_q_m1_ = nullptr; }
    if (d_inter_s_m1_)      { (void)cudaFree(d_inter_s_m1_); d_inter_s_m1_ = nullptr; }
    if (d_w2_tmp_q_)        { (void)cudaFree(d_w2_tmp_q_); d_w2_tmp_q_ = nullptr; }
    if (d_w2_tmp_s_)        { (void)cudaFree(d_w2_tmp_s_); d_w2_tmp_s_ = nullptr; }
    if (d_w2_part_m1_)      { (void)cudaFree(d_w2_part_m1_); d_w2_part_m1_ = nullptr; }
    if (d_w2_sparsity_cnt_) { (void)cudaFree(d_w2_sparsity_cnt_); d_w2_sparsity_cnt_ = nullptr; }
    w2_col_major_ = false;
    w2_sparsity_probe_ = false;
    hot_file_.clear();
    hot_fast_inc_ = 1.0f;
    hot_aged_tokens_ = 0;
    next_hot_save_toks_ = 500;
    if (d_x_q_batch_)       { (void)cudaFree(d_x_q_batch_); d_x_q_batch_ = nullptr; }
    if (d_x_s_batch_)       { (void)cudaFree(d_x_s_batch_); d_x_s_batch_ = nullptr; }
    if (d_inter_batch_)     { (void)cudaFree(d_inter_batch_); d_inter_batch_ = nullptr; }
    if (d_inter_q_batch_)   { (void)cudaFree(d_inter_q_batch_); d_inter_q_batch_ = nullptr; }
    if (d_inter_s_batch_)   { (void)cudaFree(d_inter_s_batch_); d_inter_s_batch_ = nullptr; }
    if (d_expert_to_slot_)  { (void)cudaFree(d_expert_to_slot_); d_expert_to_slot_ = nullptr; }
    if (h_slot_upd_)        { (void)cudaFreeHost(h_slot_upd_); h_slot_upd_ = nullptr; }
    if (d_slot_upd_)        { (void)cudaFree(d_slot_upd_); d_slot_upd_ = nullptr; }
    if (h_slot_sync_)       { (void)cudaFreeHost(h_slot_sync_); h_slot_sync_ = nullptr; }
    if (h_route_res_)       { (void)cudaFreeHost(h_route_res_); h_route_res_ = nullptr; }
    if (d_route_res_)       { (void)cudaFree(d_route_res_); d_route_res_ = nullptr; }
    if (h_gpu_miss_k_)      { (void)cudaFreeHost(h_gpu_miss_k_); h_gpu_miss_k_ = nullptr; }
    if (d_gpu_miss_k_)      { (void)cudaFree(d_gpu_miss_k_); d_gpu_miss_k_ = nullptr; }

    {
        std::lock_guard<std::mutex> lk(reg_mtx_);
        for (const auto& [ptr, len] : registered_mmap_) {
            (void)len;
            if (ptr) portable_host_unregister(ptr);
        }
        registered_mmap_.clear();
    }
    stats_ = {};
}

void NemoChonkMoePool::set_super_expert_mask(int layer_idx, const uint32_t* host_mask_16_u32) {
    if (layer_idx < 0 || layer_idx >= static_cast<int>(layers_.size())) {
        return;
    }
    auto& ld = layers_[layer_idx];
    if (host_mask_16_u32 != nullptr) {
        std::memcpy(ld.super_mask, host_mask_16_u32, 16 * sizeof(uint32_t));
    } else {
        std::memset(ld.super_mask, 0, 16 * sizeof(uint32_t));
    }
    if (d_super_expert_mask_ != nullptr) {
        HF_CUDA_CHECK(cudaMemcpy(
            d_super_expert_mask_ + size_t(layer_idx) * 16,
            ld.super_mask,
            16 * sizeof(uint32_t),
            cudaMemcpyHostToDevice));
    }
}

bool NemoChonkMoePool::enable_exl3_resident_only() noexcept {
    if (!exl3_mode_ || layers_.empty() || cfg_.moe_top_k <= 0) {
        return false;
    }
    for (const auto& ld : layers_) {
        if (ld.num_vram_slots < cfg_.moe_top_k) {
            return false;
        }
    }
    exl3_resident_only_ = true;
    return true;
}

void NemoChonkMoePool::init(
    const SafetensorsLoader& st,
    const NemoChonkConfig& cfg,
    void* vram_base,
    size_t vram_bytes,
    size_t ram_budget_bytes,
    int cpu_threads,
    bool include_mtp,
    int max_m_route,
    const std::string& hot_file,
    void* ext_exl3_ws,
    size_t ext_exl3_ws_bytes,
    const std::vector<std::vector<float>>* router_biases_host)
{
    const bool keep_opdiag = opdiag_shadow_enabled_;
    release();
    opdiag_shadow_enabled_ = keep_opdiag || parse_bool_env("NEFON_OPDIAG_SHADOW", false);
    hot_file_ = hot_file;
    if (hot_file_.empty()) {
        if (const char* hf_env = hf::env::get("NEFON_NEMOCHONK_HOT_FILE"); hf_env && hf_env[0] != '\0') {
            hot_file_ = hf_env;
        }
    }
    hot_half_life_ = 48.0f;
    if (const char* hl_env = hf::env::get("NEFON_NEMOCHONK_XC_HALF"); hl_env && hl_env[0] != '\0') {
        const float v = std::strtof(hl_env, nullptr);
        if (std::isfinite(v) && v >= 1.0f && v <= 10000.0f) hot_half_life_ = v;
    }
    hot_fast_inc_ = 1.0f;
    hot_aged_tokens_ = 0;
    next_hot_save_toks_ = 500;
    cfg_ = cfg;
    if (cudaGetDevice(&device_id_) != cudaSuccess) {
        (void)cudaGetLastError();
        device_id_ = 0;
    }
    const int hw_threads = std::max(1, int(std::thread::hardware_concurrency()));
    const int default_cpu_threads = std::clamp(hw_threads / 2, 4, 16);
    cpu_threads_ = (cpu_threads > 0) ? cpu_threads : default_cpu_threads;
    max_m_route_ = std::max(64, max_m_route);
    max_batch_pairs_ = std::max(2048, max_m_route_);

    async_cpu_dispatch_    = parse_bool_env("NEFON_NEMOCHONK_ASYNC_CPU_DISPATCH", true);
    async_dma_promote_     = parse_bool_env("NEFON_NEMOCHONK_ASYNC_DMA_PROMOTE", true);
    async_verify_dispatch_ = parse_bool_env("NEFON_NEMOCHONK_ASYNC_VERIFY_DISPATCH", true);
    cpu_miss_cap_ = DEFAULT_CPU_MISS_CAP;
    if (const char* cap_env = hf::env::get("NEFON_NEMOCHONK_CPU_MISS_CAP")) {
        if (cap_env[0] != '\0') {
            char* end = nullptr;
            const long v = std::strtol(cap_env, &end, 10);
            if (end != cap_env) {
                cpu_miss_cap_ = std::clamp(static_cast<int>(v), 0, 16);
            }
        }
    }

    auto parse_nonneg_env = [](const char* name) -> float {
        const char* s = hf::env::get(name);
        if (!s || !s[0]) return 0.0f;
        char* end = nullptr;
        const float v = std::strtof(s, &end);
        if (end == s || !(v > 0.0f) || v != v) return 0.0f;
        return std::min(v, 1.0f);
    };
    s2_redirect_thresh_ = parse_nonneg_env("NEFON_NEMOCHONK_S2_REDIRECT");
    tail_skip_thresh_   = parse_nonneg_env("NEFON_NEMOCHONK_TAIL_SKIP");
    const char* ev = hf::env::get("NEFON_NEMOCHONK_MOE_EVICT");
    if (!ev || !ev[0]) ev = hf::env::get("NEFON_NEMOCHONK_EVICT");
    if (ev && ev[0]) {
        use_pure_lru_ = (std::strcmp(ev, "pure_lru") == 0);
    }
    belady_evict_enabled_ = parse_bool_env("NEFON_NEMOCHONK_BELADY_EVICT", true);
    moe_stats_enabled_    = parse_bool_env("NEFON_NEMOCHONK_MOE_STATS", false);
    next_stats_print_tokens_ = 256;

    const int E_cfg_max = cfg.max_moe_num_experts();
    const int L = cfg.moe_latent_dim;
    const int FF_cfg_max = cfg.max_moe_expert_hidden_dim();
    const int K = cfg.moe_top_k;

    if (E_cfg_max <= 0 || L <= 0 || FF_cfg_max <= 0 || (L & 31) != 0 || (FF_cfg_max & 31) != 0) {
        throw std::invalid_argument("NemoChonkMoePool: invalid MoE dimensions (L and FF must be multiples of 32)");
    }

    // Auto-detect EXL3-v5 mixed-BPW routed experts before MXFP4 path:
    //   1) PyTorch export_exl3_model_safetensors layout:
    //      "model.layers.<block_idx>.ffn.experts.w1_experts.0.trellis"
    //   2) Sublayer EXL3 layout:
    //      "layers.<sub_idx>.feed_forward.experts.0.w1.trellis" (or "layers.<sub_idx>.experts.0.w1.trellis")
    std::vector<std::pair<std::string, bool>> exl3_layer_specs;
    exl3_layer_specs.reserve(size_t(cfg.num_moe_layers) + (include_mtp ? 1 : 0));
    bool detected_exl3 = false;
    for (const auto& blk : cfg.blocks) {
        if (blk.ffn_type != FfnType::Moe) continue;
        const std::string pt_pfx =
            "model.layers." + std::to_string(blk.block_idx) + ".ffn.experts.";
        if (st.has_tensor(pt_pfx + "w1_experts.0.trellis")) {
            detected_exl3 = true;
            exl3_layer_specs.emplace_back(pt_pfx, true);
            continue;
        }
        bool matched_sub = false;
        const int cand_subs[2] = {blk.mixer_sublayer_idx, blk.ffn_sublayer_idx};
        for (int sidx : cand_subs) {
            if (sidx < 0) continue;
            const std::string ff_pfx = "layers." + std::to_string(sidx) + ".feed_forward.experts.";
            if (st.has_tensor(ff_pfx + "0.w1.trellis")) {
                detected_exl3 = true;
                exl3_layer_specs.emplace_back(ff_pfx, false);
                matched_sub = true;
                break;
            }
            const std::string ex_pfx = "layers." + std::to_string(sidx) + ".experts.";
            if (st.has_tensor(ex_pfx + "0.w1.trellis")) {
                detected_exl3 = true;
                exl3_layer_specs.emplace_back(ex_pfx, false);
                matched_sub = true;
                break;
            }
        }
        if (detected_exl3 && !matched_sub) {
            throw std::runtime_error(
                "NemoChonkMoePool: mixed EXL3/non-EXL3 MoE layers not supported (missing EXL3 at block " +
                std::to_string(blk.block_idx) + ")");
        }
    }
    if (detected_exl3) {
        if (include_mtp && cfg.has_mtp && cfg.mtp_is_moe) {
            if (st.has_tensor("model.mtp_layers.0.ffn.experts.w1_experts.0.trellis")) {
                exl3_layer_specs.emplace_back("model.mtp_layers.0.ffn.experts.", true);
            } else if (st.has_tensor("mtp_layers.0.feed_forward.experts.0.w1.trellis")) {
                exl3_layer_specs.emplace_back("mtp_layers.0.feed_forward.experts.", false);
            } else if (st.has_tensor("mtp_layers.0.experts.0.w1.trellis")) {
                exl3_layer_specs.emplace_back("mtp_layers.0.experts.", false);
            }
        }
        init_exl3(st, cfg, vram_base, vram_bytes, exl3_layer_specs,
                  ext_exl3_ws, ext_exl3_ws_bytes, router_biases_host);
        return;
    }
    (void)ext_exl3_ws;
    (void)ext_exl3_ws_bytes;
    (void)router_biases_host;

    // Collect prefixes for all trunk MoE blocks (and optional MTP layer).
    std::vector<std::string> layer_prefixes;
    layer_prefixes.reserve(size_t(cfg.num_moe_layers) + (include_mtp ? 1 : 0));
    for (const auto& blk : cfg.blocks) {
        if (blk.ffn_type != FfnType::Moe) continue;
        std::string pfx = "layers." + std::to_string(blk.mixer_sublayer_idx) + ".";
        if (!st.has_tensor(pfx + "experts.0.w1.weight") && blk.ffn_sublayer_idx >= 0) {
            pfx = "layers." + std::to_string(blk.ffn_sublayer_idx) + ".";
        }
        layer_prefixes.push_back(std::move(pfx));
    }
    if (include_mtp && cfg.has_mtp && cfg.mtp_is_moe &&
        st.has_tensor("mtp_layers.0.experts.0.w1.weight")) {
        layer_prefixes.emplace_back("mtp_layers.0.");
    }

    const int num_layers = static_cast<int>(layer_prefixes.size());
    if (num_layers == 0) {
        return;
    }

    layers_.resize(size_t(num_layers));
    layer_pinned_ = std::make_unique<std::atomic<uint8_t>[]>(size_t(num_layers));
    layer_pinned_count_ = num_layers;
    for (int l = 0; l < num_layers; ++l) {
        layer_pinned_[l].store(0, std::memory_order_relaxed);
    }
    size_t total_moe_bytes = 0;
    int total_experts_all = 0;
    max_packed_bytes_ = 0;
    max_num_experts_ = 0;
    max_ff_dim_ = 0;

    auto detect_mxfp4_layer_experts = [&](const std::string& pfx, int hint_e) -> int {
        auto has_e = [&](int e) {
            return st.has_tensor(pfx + "experts." + std::to_string(e) + ".w1.weight");
        };
        if (hint_e > 0 && has_e(hint_e - 1) && !has_e(hint_e)) {
            return hint_e;
        }
        int e = 0;
        while (has_e(e)) ++e;
        return (e > 0) ? e : hint_e;
    };

    for (int l = 0; l < num_layers; ++l) {
        auto& ld = layers_[l];
        const std::string& pfx = layer_prefixes[l];
        const int hint_e = (l < cfg.num_moe_layers) ? cfg.moe_experts_for_layer(l) : cfg.moe_num_experts;
        const int E_l = detect_mxfp4_layer_experts(pfx, hint_e);
        if (E_l <= 0) {
            throw std::runtime_error("NemoChonkMoePool: zero experts detected at " + pfx);
        }
        const int hint_ff = (l < cfg.num_moe_layers)
            ? cfg.moe_expert_hidden_dim_for_layer(l)
            : cfg.moe_expert_hidden_dim;
        int FF_l = hint_ff;
        {
            const auto& t0 = st.get_info(pfx + "experts.0.w1.weight");
            if (t0.shape.size() == 2 && t0.shape[0] > 0) {
                FF_l = static_cast<int>(t0.shape[0]);
            }
        }
        if (FF_l <= 0 || (FF_l & 31) != 0) {
            throw std::runtime_error(
                "NemoChonkMoePool: invalid per-layer FF=" + std::to_string(FF_l) + " at " + pfx);
        }
        const size_t w1_q_bytes = size_t(FF_l) * size_t(L / 2);
        const size_t w1_s_bytes = size_t(FF_l) * size_t(L / 32);
        const size_t w2_q_bytes = size_t(L) * size_t(FF_l / 2);
        const size_t w2_s_bytes = size_t(L) * size_t(FF_l / 32);

        ld.layer_idx = l;
        ld.num_experts = E_l;
        ld.ff_dim = FF_l;
        max_num_experts_ = std::max(max_num_experts_, E_l);
        max_ff_dim_ = std::max(max_ff_dim_, FF_l);
        total_experts_all += E_l;
        ld.w1_q_bytes = w1_q_bytes;
        ld.w1_s_bytes = w1_s_bytes;
        ld.w2_q_bytes = w2_q_bytes;
        ld.w2_s_bytes = w2_s_bytes;
        ld.off_w1_q = 0;
        ld.off_w1_s = align256(w1_q_bytes);
        ld.off_w2_q = ld.off_w1_s + align256(w1_s_bytes);
        ld.off_w2_s = ld.off_w2_q + align256(w2_q_bytes);
        ld.packed_bytes = ld.off_w2_s + align256(w2_s_bytes);

        ld.mmap_w1_q.resize(size_t(E_l));
        ld.mmap_w1_s.resize(size_t(E_l));
        ld.mmap_w2_q.resize(size_t(E_l));
        ld.mmap_w2_s.resize(size_t(E_l));

        for (int e = 0; e < E_l; ++e) {
            const std::string ep = pfx + "experts." + std::to_string(e) + ".";
            const auto& tw1q = st.get_info(ep + "w1.weight");
            const auto& tw1s = st.get_info(ep + "w1.weight_scale");
            const auto& tw2q = st.get_info(ep + "w2.weight");
            const auto& tw2s = st.get_info(ep + "w2.weight_scale");
            if (tw1q.nbytes < w1_q_bytes || tw1s.nbytes < w1_s_bytes ||
                tw2q.nbytes < w2_q_bytes || tw2s.nbytes < w2_s_bytes) {
                throw std::runtime_error("NemoChonkMoePool: unexpected MXFP4 tensor size at " + ep);
            }
            ld.mmap_w1_q[e] = static_cast<const uint8_t*>(st.raw_ptr(ep + "w1.weight"));
            ld.mmap_w1_s[e] = static_cast<const uint8_t*>(st.raw_ptr(ep + "w1.weight_scale"));
            ld.mmap_w2_q[e] = static_cast<const uint8_t*>(st.raw_ptr(ep + "w2.weight"));
            ld.mmap_w2_s[e] = static_cast<const uint8_t*>(st.raw_ptr(ep + "w2.weight_scale"));
        }

        total_moe_bytes += ld.packed_bytes * size_t(E_l);
        max_packed_bytes_ = std::max(max_packed_bytes_, ld.packed_bytes);
    }

#if defined(__linux__) && defined(MADV_NOHUGEPAGE)
    // Strata/PolyStrata: disable Linux Transparent Huge Pages across all mmap'd expert shard ranges
    // BEFORE page faults, MADV_WILLNEED, or cudaHostRegister/hipHostRegister to prevent khugepaged compaction stalls.
    if (!allow_thp_env()) {
        std::vector<std::pair<uintptr_t, uintptr_t>> raw_mmap_iv;
        raw_mmap_iv.reserve(size_t(total_experts_all) * 4ULL);
        auto add_mmap_iv = [&](const uint8_t* p, size_t len) {
            if (!p || len == 0) return;
            const uintptr_t s = reinterpret_cast<uintptr_t>(p) & ~uintptr_t(4095);
            const uintptr_t e = (reinterpret_cast<uintptr_t>(p) + len + 4095ULL) & ~uintptr_t(4095);
            raw_mmap_iv.emplace_back(s, e);
        };
        for (int l = 0; l < num_layers; ++l) {
            const auto& ld = layers_[l];
            for (int e = 0; e < ld.num_experts; ++e) {
                add_mmap_iv(ld.mmap_w1_q[e], ld.w1_q_bytes);
                add_mmap_iv(ld.mmap_w1_s[e], ld.w1_s_bytes);
                add_mmap_iv(ld.mmap_w2_q[e], ld.w2_q_bytes);
                add_mmap_iv(ld.mmap_w2_s[e], ld.w2_s_bytes);
            }
        }
        std::sort(raw_mmap_iv.begin(), raw_mmap_iv.end());
        std::vector<std::pair<uintptr_t, uintptr_t>> merged_mmap_iv;
        for (const auto& iv : raw_mmap_iv) {
            if (!merged_mmap_iv.empty() && iv.first <= merged_mmap_iv.back().second) {
                merged_mmap_iv.back().second = std::max(merged_mmap_iv.back().second, iv.second);
            } else {
                merged_mmap_iv.push_back(iv);
            }
        }
        for (const auto& [s, e] : merged_mmap_iv) {
            advise_region_nohugepage(reinterpret_cast<const void*>(s), size_t(e - s));
        }
    }
#endif

    // 1. Determine Tier-1 host RAM budget and CUDA/HIP read-only shard intervals.
    if (ram_budget_bytes == 0) {
        const size_t avail = detect_available_ram_bytes();
        const size_t reserve = 8ULL << 30;
        ram_budget_bytes = (avail > reserve) ? (avail - reserve) : (4ULL << 30);
    }
    if (hf::env::get("NEFON_NEMOCHONK_NO_RAM_CACHE") != nullptr) {
        ram_budget_bytes = 0;
    }
    ram_budget_bytes_ = std::min(ram_budget_bytes, total_moe_bytes);
    ram_prefetched_bytes_.store(0, std::memory_order_relaxed);
    stop_prefetch_.store(false, std::memory_order_relaxed);

    int first_unpinned_layer = 0;
    std::vector<std::pair<uintptr_t, uintptr_t>> pin_iv;
    const bool enable_prefetch = (ram_budget_bytes_ > 0 && hf::env::get("NEFON_NEMOCHONK_NO_PREFETCH") == nullptr);
    int dev = 0;
    cudaDeviceProp prop{};
    const bool is_discrete = (cudaGetDevice(&dev) == cudaSuccess &&
                              cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                              prop.integrated == 0);
    const char* pin_env = hf::env::get("NEFON_NEMOCHONK_PIN_MMAP");
    const bool force_sync_pin = (pin_env != nullptr && std::strcmp(pin_env, "sync") == 0);
    const bool want_pin_mmap = enable_prefetch && is_discrete &&
        (hf::env::get("NEFON_NEMOCHONK_NO_PIN_MMAP") == nullptr) &&
        (pin_env == nullptr || (std::strcmp(pin_env, "0") != 0 && std::strcmp(pin_env, "off") != 0));
#if defined(__HIP_PLATFORM_AMD__)
    size_t gtt_cap = size_t(22ULL << 30);
    if (want_pin_mmap) {
        char gtt_path[128];
        std::snprintf(gtt_path, sizeof(gtt_path),
                      "/sys/bus/pci/devices/%04x:%02x:%02x.0/mem_info_gtt_total",
                      prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
        std::ifstream gf(gtt_path);
        size_t gtt_bytes = 0;
        if ((gf >> gtt_bytes) && gtt_bytes > (2ULL << 30)) {
            gtt_cap = size_t(double(gtt_bytes) * 0.80);
        }
    }
    const size_t pin_budget = want_pin_mmap ? std::min(ram_budget_bytes_, gtt_cap) : 0;
#else
    const size_t pin_budget = want_pin_mmap ? ram_budget_bytes_ : 0;
#endif
    if (pin_budget > 0) {
        size_t acc_bytes = 0;
        std::vector<std::pair<uintptr_t, uintptr_t>> raw_pin;
        raw_pin.reserve(size_t(total_experts_all) * 4ULL);
        for (int l = 0; l < num_layers; ++l) {
            const auto& ld = layers_[l];
            const size_t lbytes = (ld.w1_q_bytes + ld.w1_s_bytes + ld.w2_q_bytes + ld.w2_s_bytes) * size_t(ld.num_experts);
            if (acc_bytes + lbytes > pin_budget) break;
            auto add_p = [&](const uint8_t* p, size_t len) {
                uintptr_t s = reinterpret_cast<uintptr_t>(p) & ~uintptr_t(4095);
                uintptr_t e = (reinterpret_cast<uintptr_t>(p) + len + 4095ULL) & ~uintptr_t(4095);
                raw_pin.emplace_back(s, e);
            };
            for (int e = 0; e < ld.num_experts; ++e) {
                add_p(ld.mmap_w1_q[e], ld.w1_q_bytes);
                add_p(ld.mmap_w1_s[e], ld.w1_s_bytes);
                add_p(ld.mmap_w2_q[e], ld.w2_q_bytes);
                add_p(ld.mmap_w2_s[e], ld.w2_s_bytes);
            }
            acc_bytes += lbytes;
            first_unpinned_layer = l + 1;
        }
        std::sort(raw_pin.begin(), raw_pin.end());
        for (const auto& iv : raw_pin) {
            if (!pin_iv.empty() && iv.first <= pin_iv.back().second) {
                pin_iv.back().second = std::max(pin_iv.back().second, iv.second);
            } else {
                pin_iv.push_back(iv);
            }
        }
    }

    // 2. Partition Tier-0 VRAM (+ shared ping-pong staging ring for zero-stall M>1 waves).
    std::vector<int> layer_min_slots(size_t(num_layers), 0);
    size_t min_vram_needed = 0;
    for (int l = 0; l < num_layers; ++l) {
        layer_min_slots[l] = std::min(layers_[l].num_experts, std::max(K + 2, 12));
        min_vram_needed += size_t(layer_min_slots[l]) * layers_[l].packed_bytes;
    }
    const size_t stage_bytes = align256(size_t(BOUNCE_SLOTS) * max_packed_bytes_);
    uint8_t* vp = static_cast<uint8_t*>(vram_base);
    size_t tier0_budget = vram_bytes;
    if (vram_bytes > min_vram_needed + stage_bytes + (64ULL << 20)) {
        d_stage_vram_ = vp;
        vp += stage_bytes;
        tier0_budget -= stage_bytes;
    } else {
        d_stage_vram_ = nullptr;
    }
    if (tier0_budget < min_vram_needed) {
        throw std::runtime_error(
            "NemoChonkMoePool: insufficient VRAM for minimum MoE cache (" +
            std::to_string(tier0_budget >> 20) + " MiB < " +
            std::to_string(min_vram_needed >> 20) + " MiB)");
    }

    std::vector<int> layer_slots = layer_min_slots;
    const double frac = (total_moe_bytes > 0) ? std::min(1.0, double(tier0_budget) / double(total_moe_bytes)) : 1.0;
    const bool bias_unpinned = (first_unpinned_layer > 0 && first_unpinned_layer < num_layers &&
                                hf::env::get("NEFON_NEMOCHONK_UNIFORM_VRAM") == nullptr);
    if (bias_unpinned) {
        size_t used = 0;
        for (int l = 0; l < num_layers; ++l) {
            const int el = layers_[l].num_experts;
            const int pf = std::min(el, std::max(layer_min_slots[l], int(double(el) * frac * 0.80)));
            layer_slots[l] = (l < first_unpinned_layer) ? pf : layer_min_slots[l];
            used += size_t(layer_slots[l]) * layers_[l].packed_bytes;
        }
        if (used > tier0_budget) {
            used = 0;
            for (int l = 0; l < num_layers; ++l) {
                const int el = layers_[l].num_experts;
                layer_slots[l] = std::max(layer_min_slots[l], std::min(el, int(double(el) * frac)));
                used += size_t(layer_slots[l]) * layers_[l].packed_bytes;
            }
            for (int l = num_layers - 1; l >= 0 && used > tier0_budget; --l) {
                while (layer_slots[l] > layer_min_slots[l] && used > tier0_budget) {
                    --layer_slots[l];
                    used -= layers_[l].packed_bytes;
                }
            }
        } else {
            bool progress = true;
            while (progress) {
                progress = false;
                for (int l = first_unpinned_layer; l < num_layers; ++l) {
                    if (layer_slots[l] < layers_[l].num_experts && used + layers_[l].packed_bytes <= tier0_budget) {
                        ++layer_slots[l];
                        used += layers_[l].packed_bytes;
                        progress = true;
                    }
                }
            }
            progress = true;
            while (progress) {
                progress = false;
                for (int l = 0; l < first_unpinned_layer; ++l) {
                    if (layer_slots[l] < layers_[l].num_experts && used + layers_[l].packed_bytes <= tier0_budget) {
                        ++layer_slots[l];
                        used += layers_[l].packed_bytes;
                        progress = true;
                    }
                }
            }
        }
    } else {
        size_t used = 0;
        for (int l = 0; l < num_layers; ++l) {
            const int el = layers_[l].num_experts;
            int s = std::max(layer_min_slots[l], std::min(el, int(double(el) * frac)));
            while (s > layer_min_slots[l] && used + size_t(s) * layers_[l].packed_bytes > tier0_budget) --s;
            layer_slots[l] = s;
            used += size_t(s) * layers_[l].packed_bytes;
        }
        bool progress = true;
        while (progress) {
            progress = false;
            for (int l = 0; l < num_layers; ++l) {
                if (layer_slots[l] < layers_[l].num_experts && used + layers_[l].packed_bytes <= tier0_budget) {
                    ++layer_slots[l];
                    used += layers_[l].packed_bytes;
                    progress = true;
                }
            }
        }
    }

    size_t vram_used = 0;
    int total_vram_slots = 0;
    for (int l = 0; l < num_layers; ++l) {
        auto& ld = layers_[l];
        const int slots = layer_slots[l];
        ld.vram_base = vp + vram_used;
        ld.num_vram_slots = slots;
        ld.expert_to_slot.assign(size_t(ld.num_experts), -1);
        ld.slot_to_expert.assign(size_t(slots), -1);
        ld.slot_last_use.assign(size_t(slots), 0);
        ld.slot_freq.assign(size_t(slots), 0);
        ld.evict_count = 0;
        vram_used += size_t(slots) * ld.packed_bytes;
        total_vram_slots += slots;
    }

    // Pre-populate Tier-0 slots sequentially from slot 0..min(E_l, slots)-1 if entire model fits in VRAM!
    bool full_vram = true;
    for (int l = 0; l < num_layers; ++l) {
        if (layer_slots[l] < layers_[l].num_experts) { full_vram = false; break; }
    }

    // 3. Allocate GPU-side slot lookup table, super-expert mask, optional PureLRU, async DMA stream, events, and bounce buffers.
    HF_CUDA_CHECK(cudaMalloc(&d_expert_to_slot_, size_t(num_layers) * size_t(max_num_experts_) * sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMemset(d_expert_to_slot_, 0xFF, size_t(num_layers) * size_t(max_num_experts_) * sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_super_expert_mask_, size_t(num_layers) * 16 * sizeof(uint32_t)));
    HF_CUDA_CHECK(cudaMemset(d_super_expert_mask_, 0, size_t(num_layers) * 16 * sizeof(uint32_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_psr_reranks_, sizeof(uint64_t)));
    HF_CUDA_CHECK(cudaMemset(d_psr_reranks_, 0, sizeof(uint64_t)));

    if (use_pure_lru_) {
        bool lru_ok = true;
        for (int l = 0; l < num_layers; ++l) {
            cudaError_t rc = nefon::pure_lru::create_lru(
                &layers_[l].pure_lru, layers_[l].num_experts, layers_[l].num_vram_slots, /*force_single_cta=*/true);
            if (rc == cudaSuccess && layers_[l].pure_lru != nullptr) {
                rc = nefon::pure_lru::seed_lru(layers_[l].pure_lru, nullptr, 0);
            }
            if (rc != cudaSuccess || layers_[l].pure_lru == nullptr) {
                std::fprintf(stderr,
                             "[NemoChonkMoE] PureLRU init failed on layer %d (%s); falling back to lfu_lru\n",
                             l, cudaGetErrorString(rc));
                lru_ok = false;
                break;
            }
        }
        if (lru_ok) {
            lru_scratch_cap_ = std::max(max_num_experts_, WAVE_SLOTS);
            HF_CUDA_CHECK(cudaHostAlloc(&h_lru_keys_,  size_t(lru_scratch_cap_ + 1) * sizeof(int), cudaHostAllocDefault));
            HF_CUDA_CHECK(cudaHostAlloc(&h_lru_slots_, size_t(lru_scratch_cap_) * sizeof(int), cudaHostAllocDefault));
            HF_CUDA_CHECK(cudaMalloc(&d_lru_keys_,     size_t(lru_scratch_cap_) * sizeof(int)));
            HF_CUDA_CHECK(cudaMalloc(&d_lru_cnt_,      sizeof(int)));
            HF_CUDA_CHECK(cudaMalloc(&d_lru_slots_,    size_t(lru_scratch_cap_) * sizeof(int)));
            HF_CUDA_CHECK(cudaMalloc(&d_lru_misses_,   size_t(lru_scratch_cap_) * sizeof(bool)));
            HF_CUDA_CHECK(cudaMalloc(&d_lru_evicted_,  size_t(lru_scratch_cap_) * sizeof(int)));
        } else {
            for (int l = 0; l < num_layers; ++l) {
                if (layers_[l].pure_lru) {
                    (void)nefon::pure_lru::destroy_lru(layers_[l].pure_lru);
                    layers_[l].pure_lru = nullptr;
                }
            }
            use_pure_lru_ = false;
        }
    }
    HF_CUDA_CHECK(cudaHostAlloc(&h_slot_upd_,  size_t(WAVE_SLOTS) * sizeof(SlotUpdate), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaMalloc(&d_slot_upd_,     size_t(WAVE_SLOTS) * sizeof(SlotUpdate)));
    HF_CUDA_CHECK(cudaHostAlloc(&h_slot_sync_, size_t(num_layers) * size_t(max_num_experts_) * sizeof(int32_t), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_route_res_, sizeof(MoeM1RouteRes), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaMalloc(&d_route_res_,    sizeof(MoeM1RouteRes)));
    HF_CUDA_CHECK(cudaHostAlloc(&h_gpu_miss_k_, 2 * sizeof(int32_t), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaMalloc(&d_gpu_miss_k_,   2 * sizeof(int32_t)));

    HF_CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_route_done_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_route_copy_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_y_cpu_h2d_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_dma_done_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_compute_busy_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_bounce_done_[0], cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_bounce_done_[1], cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_stage_free_[0], cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_stage_free_[1], cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaHostAlloc(&h_bounce_, size_t(BOUNCE_SLOTS) * max_packed_bytes_, cudaHostAllocDefault));
    advise_region_nohugepage(h_bounce_, size_t(BOUNCE_SLOTS) * max_packed_bytes_);

    const size_t max_pairs = size_t(max_m_route_) * size_t(K);
    HF_CUDA_CHECK(cudaHostAlloc(&h_topk_ids_, max_pairs * sizeof(int32_t), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_topk_w_,   max_pairs * sizeof(float),   cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_m1_desc_,  2 * sizeof(Mxfp4MoeM1Desc), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaMalloc(&d_m1_desc_,     2 * sizeof(Mxfp4MoeM1Desc)));

    HF_CUDA_CHECK(cudaMalloc(&d_x_q_m1_,     size_t(L) * sizeof(int8_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_x_s_m1_,     size_t(L / 32) * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_inter_m1_,   size_t(K) * size_t(max_ff_dim_) * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_inter_q_m1_, size_t(K) * size_t(max_ff_dim_) * sizeof(int8_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_inter_s_m1_, size_t(K) * size_t(max_ff_dim_ / 32) * sizeof(float)));

    HF_CUDA_CHECK(cudaMalloc(&d_x_q_batch_,     size_t(max_m_route_) * size_t(L) * sizeof(int8_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_x_s_batch_,     size_t(max_m_route_) * size_t(L / 32) * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_inter_batch_,   size_t(max_batch_pairs_) * size_t(max_ff_dim_) * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_inter_q_batch_, size_t(max_batch_pairs_) * size_t(max_ff_dim_) * sizeof(int8_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_inter_s_batch_, size_t(max_batch_pairs_) * size_t(max_ff_dim_ / 32) * sizeof(float)));

    desc_slab_bytes_ = align_up(
        size_t(512) * sizeof(Mxfp4MoeExpertDesc) +
        size_t(max_batch_pairs_) * (sizeof(int32_t) + sizeof(float)) + 256,
        256);
    for (int i = 0; i < DESC_RING; ++i) {
        HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_desc_h2d_[i], cudaEventDisableTiming));
        HF_CUDA_CHECK(cudaHostAlloc(&h_desc_slab_[i], desc_slab_bytes_, cudaHostAllocDefault));
        HF_CUDA_CHECK(cudaMalloc(&d_desc_slab_[i], desc_slab_bytes_));
    }

    // 4. Tier-1 Host RAM tracking, optional pinned host pool, and 12-thread AVX-512 pool
    for (int l = 0; l < num_layers; ++l) {
        layers_[l].expert_in_ram.assign(size_t(layers_[l].num_experts), 0);
        layers_[l].ram_miss_hits.assign(size_t(layers_[l].num_experts), 0);
        layers_[l].hot_long.assign(size_t(layers_[l].num_experts), 0.0f);
        layers_[l].hot_fast.assign(size_t(layers_[l].num_experts), 0.0f);
        layers_[l].is_pinned = false;
    }

    // 86%-Sparse Column-Major MXFP4 W2 GPU kernel buffers (default ON when L & FF are multiples of 32)
    w2_col_major_ = ((L & 31) == 0 && (max_ff_dim_ & 31) == 0) && parse_bool_env("NEFON_NEMOCHONK_W2_SPARSE", true);
    w2_sparsity_probe_ = w2_col_major_ && parse_bool_env("NEFON_NEMOCHONK_W2_SPARSITY_PROBE", false);
    if (w2_col_major_) {
        size_t max_w2_q = 0, max_w2_s = 0;
        for (int l = 0; l < num_layers; ++l) {
            max_w2_q = std::max(max_w2_q, layers_[l].w2_q_bytes);
            max_w2_s = std::max(max_w2_s, layers_[l].w2_s_bytes);
        }
        HF_CUDA_CHECK(cudaMalloc(&d_w2_tmp_q_, std::max<size_t>(max_w2_q, 256)));
        HF_CUDA_CHECK(cudaMalloc(&d_w2_tmp_s_, std::max<size_t>(max_w2_s, 256)));
        const size_t part_elems = mxfp4_moe_w2_sparse_part_elems(std::max(K, 16), L, max_ff_dim_);
        HF_CUDA_CHECK(cudaMalloc(&d_w2_part_m1_, part_elems * sizeof(float)));
        if (w2_sparsity_probe_) {
            HF_CUDA_CHECK(cudaMalloc(&d_w2_sparsity_cnt_, 4 * sizeof(uint64_t)));
            HF_CUDA_CHECK(cudaMemset(d_w2_sparsity_cnt_, 0, 4 * sizeof(uint64_t)));
        }
    }

    // Optional explicit pinned host pool (if NEFON_NEMOCHONK_HOST_POOL=1 and fits ram_budget_bytes_)
    if (hf::env::get("NEFON_NEMOCHONK_HOST_POOL") != nullptr && ram_budget_bytes_ > 0) {
        size_t host_acc = 0;
        for (int l = 0; l < num_layers; ++l) {
            auto& ld = layers_[l];
            const int el = ld.num_experts;
            const size_t lbytes = size_t(el) * ld.packed_bytes;
            if (host_acc + lbytes > ram_budget_bytes_) break;
            uint8_t* slab = nullptr;
            if (cudaHostAlloc(&slab, lbytes, cudaHostAllocDefault) != cudaSuccess || !slab) {
                (void)cudaGetLastError();
                break;
            }
            advise_region_nohugepage(slab, lbytes);
            pinned_host_slabs_.push_back(slab);
            ld.host_packed.resize(size_t(el));
            for (int e = 0; e < el; ++e) {
                uint8_t* dst = slab + size_t(e) * ld.packed_bytes;
                ld.host_packed[e] = dst;
                std::memcpy(dst + ld.off_w1_q, ld.mmap_w1_q[e], ld.w1_q_bytes);
                std::memcpy(dst + ld.off_w1_s, ld.mmap_w1_s[e], ld.w1_s_bytes);
                std::memcpy(dst + ld.off_w2_q, ld.mmap_w2_q[e], ld.w2_q_bytes);
                std::memcpy(dst + ld.off_w2_s, ld.mmap_w2_s[e], ld.w2_s_bytes);
            }
            ld.expert_in_ram.assign(size_t(el), 1);
            ld.is_pinned = true;
            layer_pinned_[l].store(1, std::memory_order_release);
            host_acc += lbytes;
            stats_.ram_experts += el;
        }
        ram_prefetched_bytes_.store(host_acc, std::memory_order_relaxed);
    }

    int cpu_dev = 0;
    cudaDeviceProp cpu_prop{};
    const bool is_discrete_gpu = (cudaGetDevice(&cpu_dev) == cudaSuccess &&
                                  cudaGetDeviceProperties(&cpu_prop, cpu_dev) == cudaSuccess &&
                                  cpu_prop.integrated == 0);
    const char* cm_env = hf::env::get("NEFON_NEMOCHONK_CPU_MISS");
    if (cm_env != nullptr) {
        cpu_miss_enabled_ = (std::strcmp(cm_env, "0") != 0 && std::strcmp(cm_env, "off") != 0);
    } else {
        cpu_miss_enabled_ = is_discrete_gpu;
    }
    if (cpu_miss_enabled_ && !full_vram) {
        HF_CUDA_CHECK(cudaHostAlloc(&h_x_m1_,     size_t(L) * sizeof(float), cudaHostAllocDefault));
        HF_CUDA_CHECK(cudaHostAlloc(&h_y_cpu_m1_, size_t(L) * sizeof(float), cudaHostAllocDefault));
        HF_CUDA_CHECK(cudaMalloc(&d_y_cpu_m1_,    size_t(L) * sizeof(float)));
        h_inter_cpu_.resize(16 * size_t(max_ff_dim_));
        start_cpu_pool();

        const char* cvm_env = hf::env::get("NEFON_NEMOCHONK_CPU_VERIFY_MISS");
        bool want_cpu_verify = true;
        if (cvm_env != nullptr && cvm_env[0] != '\0') {
            want_cpu_verify = (std::strcmp(cvm_env, "0") != 0 &&
                               std::strcmp(cvm_env, "off") != 0 &&
                               std::strcmp(cvm_env, "false") != 0);
        }
        cpu_verify_miss_enabled_ = want_cpu_verify;
        if (cpu_verify_miss_enabled_) {
            const size_t v_elems = size_t(MAX_VERIFY_M) * size_t(L);
            HF_CUDA_CHECK(cudaHostAlloc(&h_x_verify_, v_elems * sizeof(float), cudaHostAllocDefault));
            HF_CUDA_CHECK(cudaHostAlloc(&h_y_verify_, v_elems * sizeof(float), cudaHostAllocDefault));
            HF_CUDA_CHECK(cudaMalloc(&d_y_verify_,    v_elems * sizeof(float)));
            HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_verify_x_copy_, cudaEventDisableTiming));
            HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_verify_y_h2d_,  cudaEventDisableTiming));
            const int nw = int(cpu_workers_.size()) + 1;
            verify_worker_stride_ = align_up(v_elems, 16);
            verify_worker_y_.resize(size_t(nw) * verify_worker_stride_);
            verify_worker_x_.resize(size_t(nw) * verify_worker_stride_);
            verify_worker_out_.resize(size_t(nw) * verify_worker_stride_);
            verify_worker_touched_.assign(size_t(nw) * 64, 0);
        }
    } else {
        cpu_miss_enabled_ = false;
        cpu_verify_miss_enabled_ = false;
    }

    stats_.vram_bytes = vram_used;
    stats_.ram_bytes = ram_prefetched_bytes_.load(std::memory_order_relaxed);
    stats_.nvme_bytes = total_moe_bytes;
    stats_.total_experts = total_experts_all;
    stats_.vram_slots = total_vram_slots;

    if (ram_budget_bytes_ > 0 && hf::env::get("NEFON_NEMOCHONK_NO_PREFETCH") == nullptr &&
        pinned_host_slabs_.empty()) {
        const size_t budget = ram_budget_bytes_;
        size_t pinned_total = 0;
        std::vector<std::pair<uintptr_t, uintptr_t>> async_pin_iv;
        auto check_warm_ratio = [](const std::vector<std::pair<uintptr_t, uintptr_t>>& ivs) -> double {
#if defined(_WIN32)
            (void)ivs;
            return 0.0;
#else
            constexpr size_t CHUNK = 64ULL << 20;
            std::vector<unsigned char> vec(CHUNK / 4096);
            size_t total_pages = 0, res_pages = 0;
            for (const auto& [s, e] : ivs) {
                for (uintptr_t p = s; p < e; p += CHUNK) {
                    const size_t n = std::min(CHUNK, size_t(e - p));
                    const size_t np = (n + 4095) / 4096;
                    if (mincore(reinterpret_cast<void*>(p), n, vec.data()) == 0) {
                        for (size_t i = 0; i < np; i += 16) {
                            ++total_pages;
                            if (vec[i] & 1) ++res_pages;
                        }
                    }
                }
            }
            return (total_pages > 0) ? (double(res_pages) / double(total_pages)) : 0.0;
#endif
        };
        auto mark_pinned_layers = [&]() -> int {
            int pinned_layers = 0;
            for (int l = 0; l < num_layers; ++l) {
                const auto& ld = layers_[l];
                auto is_reg = [&](const uint8_t* p, size_t len) {
                    const uintptr_t s = reinterpret_cast<uintptr_t>(p);
                    const uintptr_t e = s + len;
                    for (const auto& [rp, rl] : registered_mmap_) {
                        const uintptr_t rs = reinterpret_cast<uintptr_t>(rp);
                        if (s >= rs && e <= rs + rl) return true;
                    }
                    return false;
                };
                bool all_ok = true;
                for (int e = 0; e < ld.num_experts; ++e) {
                    if (!is_reg(ld.mmap_w1_q[e], ld.w1_q_bytes) ||
                        !is_reg(ld.mmap_w1_s[e], ld.w1_s_bytes) ||
                        !is_reg(ld.mmap_w2_q[e], ld.w2_q_bytes) ||
                        !is_reg(ld.mmap_w2_s[e], ld.w2_s_bytes)) {
                        all_ok = false;
                        break;
                    }
                }
                if (all_ok) {
                    layers_[l].expert_in_ram.assign(size_t(ld.num_experts), 1);
                    layers_[l].is_pinned = true;
                    layer_pinned_[l].store(1, std::memory_order_release);
                    stats_.ram_experts += ld.num_experts;
                    stats_.ram_bytes += ld.packed_bytes * size_t(ld.num_experts);
                    ++pinned_layers;
                }
            }
            return pinned_layers;
        };
        if (!pin_iv.empty()) {
            const double warm_ratio = check_warm_ratio(pin_iv);
            if (force_sync_pin && warm_ratio < 0.90) {
                // Pre-fault cold mmap pages in parallel BEFORE host-registering so ROCm/WSL2
                // dxgkrnl does not fail hipHostRegister on unfaulted multi-GiB file mappings.
                for (const auto& [s, e] : pin_iv) {
                    const size_t len = size_t(e - s);
                    const uint8_t* base = reinterpret_cast<const uint8_t*>(s);
                    advise_region_willneed(base, len);
                    constexpr size_t STRIPE = 64ULL << 20;
                    const int n_stripes = int((len + STRIPE - 1) / STRIPE);
                    parallel_host_for(n_stripes, std::min(n_stripes, 8), [&](int si) {
                        const size_t off = size_t(si) * STRIPE;
                        const size_t end = std::min(len, off + STRIPE);
                        volatile uint8_t sink = 0;
                        for (size_t o = off; o < end; o += 4096) sink ^= base[o];
                        (void)sink;
                    });
                }
            }
            if (force_sync_pin || warm_ratio >= 0.90) {
                bool unsupported_file_pin = false;
                for (const auto& [s, e] : pin_iv) {
                    const size_t len = size_t(e - s);
                    void* ptr = reinterpret_cast<void*>(s);
                    const char* reg_err = nullptr;
                    if (portable_host_register_readonly(ptr, len, &reg_err)) {
                        std::lock_guard<std::mutex> lk(reg_mtx_);
                        registered_mmap_.emplace_back(ptr, len);
                        pinned_total += len;
                    } else {
                        if (reg_err != nullptr && std::strstr(reg_err, "invalid argument") != nullptr) {
                            // WSL2 /dev/dxg rejects hipHostRegister on file-backed mmap; skip cleanly.
                            unsupported_file_pin = true;
                            first_unpinned_layer = 0;
                            break;
                        }
                        // Fallback: register in 2 GiB page-aligned sub-chunks
                        constexpr size_t SUB_CHUNK = 2ULL << 30;
                        for (size_t off = 0; off < len; off += SUB_CHUNK) {
                            const size_t sub = std::min(SUB_CHUNK, len - off);
                            void* sub_ptr = reinterpret_cast<void*>(s + off);
                            if (portable_host_register_readonly(sub_ptr, sub)) {
                                std::lock_guard<std::mutex> lk(reg_mtx_);
                                registered_mmap_.emplace_back(sub_ptr, sub);
                                pinned_total += sub;
                            } else {
                                first_unpinned_layer = 0;
                                break;
                            }
                        }
                    }
                }
                (void)unsupported_file_pin;
                ram_prefetched_bytes_.store(pinned_total, std::memory_order_relaxed);
                if (pinned_total > 0) {
                    const int pinned_layers = mark_pinned_layers();
                    std::fprintf(stderr, "[NemoChonkMoE] Pinned %.2f GiB read-only mmap MoE (%d/%d layers, warm_before=%.0f%%)\n",
                                 double(pinned_total) / (1024.0 * 1024.0 * 1024.0),
                                 pinned_layers, num_layers, warm_ratio * 100.0);
                    std::fflush(stderr);
                }
            } else {
                async_pin_iv = std::move(pin_iv);
                first_unpinned_layer = 0;
            }
        }
        if (!async_pin_iv.empty() || (first_unpinned_layer < num_layers && pinned_total < budget)) {
            prefetch_thread_ = std::thread([this, budget, num_layers, first_unpinned_layer, pinned_total,
                                            async_pin_iv = std::move(async_pin_iv)]() {
                (void)cudaSetDevice(device_id_);
                for (int w = 0; w < 20 && !stop_prefetch_.load(std::memory_order_relaxed); ++w) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                }
                size_t prefetched = pinned_total;
                auto advise_chunked = [&](const uint8_t* ptr, size_t len) -> bool {
                    const size_t step = 16ULL << 20;
                    for (size_t off = 0; off < len; off += step) {
                        while (inference_active_.load(std::memory_order_relaxed) > 0 &&
                               !stop_prefetch_.load(std::memory_order_relaxed)) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(20));
                        }
                        if (stop_prefetch_.load(std::memory_order_relaxed) || prefetched >= budget) return false;
                        const size_t n = std::min({step, len - off, budget - prefetched});
                        advise_region_willneed(ptr + off, n);
                        prefetched += n;
                        ram_prefetched_bytes_.store(prefetched, std::memory_order_relaxed);
                        std::this_thread::sleep_for(std::chrono::milliseconds(8));
                    }
                    return true;
                };
                const bool allow_async_pin_reg =
                    parse_bool_env("NEFON_NEMOCHONK_ASYNC_PIN_REG", false) ||
                    parse_bool_env("NEFON_NEMOCHONK_ASYNC_HIP_REG", false);
                for (const auto& [s, e] : async_pin_iv) {
                    const size_t len = size_t(e - s);
                    if (!advise_chunked(reinterpret_cast<const uint8_t*>(s), len)) break;
                    if (!allow_async_pin_reg) continue;
                    int idle_ticks = 0;
                    while (idle_ticks < 15 && !stop_prefetch_.load(std::memory_order_relaxed)) {
                        if (inference_active_.load(std::memory_order_relaxed) > 0) idle_ticks = 0;
                        else ++idle_ticks;
                        std::this_thread::sleep_for(std::chrono::milliseconds(20));
                    }
                    if (stop_prefetch_.load(std::memory_order_relaxed)) break;
                    std::unique_lock<std::shared_mutex> ulock(reg_rw_mtx_);
                    if (stop_prefetch_.load(std::memory_order_relaxed)) break;
                    if (copy_stream_ && cudaStreamQuery(copy_stream_) != cudaSuccess) continue;
                    void* ptr = reinterpret_cast<void*>(s);
                    if (portable_host_register_readonly(ptr, len)) {
                        {
                            std::lock_guard<std::mutex> lk(reg_mtx_);
                            registered_mmap_.emplace_back(ptr, len);
                        }
                        // Promote newly-covered layers to Warm-Pin zero-repack direct DMA
                        auto is_reg = [&](const uint8_t* p, size_t nbytes) {
                            const uintptr_t ps = reinterpret_cast<uintptr_t>(p);
                            const uintptr_t pe = ps + nbytes;
                            for (const auto& [rp, rl] : registered_mmap_) {
                                const uintptr_t rs = reinterpret_cast<uintptr_t>(rp);
                                if (ps >= rs && pe <= rs + rl) return true;
                            }
                            return false;
                        };
                        for (int l = 0; l < num_layers; ++l) {
                            auto& ld = layers_[l];
                            if (ld.is_pinned) continue;
                            bool all_ok = true;
                            for (int ex = 0; ex < ld.num_experts; ++ex) {
                                if (!is_reg(ld.mmap_w1_q[ex], ld.w1_q_bytes) ||
                                    !is_reg(ld.mmap_w1_s[ex], ld.w1_s_bytes) ||
                                    !is_reg(ld.mmap_w2_q[ex], ld.w2_q_bytes) ||
                                    !is_reg(ld.mmap_w2_s[ex], ld.w2_s_bytes)) {
                                    all_ok = false;
                                    break;
                                }
                            }
                            if (all_ok) {
                                int newly_in_ram = 0;
                                for (int ex = 0; ex < ld.num_experts; ++ex) {
                                    if (!ld.expert_in_ram[ex]) {
                                        ld.expert_in_ram[ex] = 1;
                                        ++newly_in_ram;
                                    }
                                }
                                ld.is_pinned = true;
                                layer_pinned_[l].store(1, std::memory_order_release);
                                stats_.ram_experts += newly_in_ram;
                                stats_.ram_bytes = std::max(
                                    stats_.ram_bytes,
                                    ram_prefetched_bytes_.load(std::memory_order_relaxed));
                            }
                        }
                    }
                }
                for (int l = first_unpinned_layer; l < num_layers &&
                     !stop_prefetch_.load(std::memory_order_relaxed) && prefetched < budget; ++l) {
                    const auto& ld = layers_[l];
                    for (int e = 0; e < ld.num_experts && !stop_prefetch_.load(std::memory_order_relaxed) && prefetched < budget; ++e) {
                        if (!advise_chunked(ld.mmap_w1_q[e], ld.w1_q_bytes)) break;
                        if (!advise_chunked(ld.mmap_w1_s[e], ld.w1_s_bytes)) break;
                        if (!advise_chunked(ld.mmap_w2_q[e], ld.w2_q_bytes)) break;
                        if (!advise_chunked(ld.mmap_w2_s[e], ld.w2_s_bytes)) break;
                    }
                }
            });
        }
    }

    if (!hot_file_.empty()) {
        (void)load_hot_file(hot_file_);
    }

    std::printf("[NemoChonkMoE] Ready (native MXFP4 3-tier, evict=%s, w2=%s, hl=%.0f): total=%.2f GiB | Tier0 VRAM=%.2f GiB (%d/%d slots, %.1f%%) | Tier1 RAM=%.2f GiB | CPU=%s(%d, async=%s, verify=%s, cap=%d)\n",
                use_pure_lru_ ? "pure_lru" : (belady_evict_enabled_ ? "belady_hl48" : "hl48_lru"),
                w2_col_major_ ? "sparse_col" : "row",
                hot_half_life_,
                double(total_moe_bytes) / (1024.0 * 1024.0 * 1024.0),
                double(vram_used) / (1024.0 * 1024.0 * 1024.0),
                total_vram_slots, total_experts_all,
                100.0 * double(total_vram_slots) / double(std::max(1, total_experts_all)),
                double(ram_budget_bytes_) / (1024.0 * 1024.0 * 1024.0),
                cpu_miss_enabled_ ? "on" : "off",
                cpu_miss_enabled_ ? int(cpu_workers_.size() + 1) : 0,
                (cpu_miss_enabled_ && async_cpu_dispatch_) ? "on" : "off",
                cpu_verify_miss_enabled_ ? "on" : "off",
                cpu_miss_cap_);
}

namespace {
struct HotFileHeader {
    char     magic[8]; // "NFHOT001"
    uint32_t num_layers;
    uint32_t max_experts;
    uint32_t num_records;
};
struct HotFileRecord {
    uint32_t layer_idx;
    uint32_t expert_id;
    float    long_count;
};
} // namespace

void NemoChonkMoePool::copy_expert_to_vram_async(
    const LayerDesc& ld, int e, uint8_t* dst_vram,
    const uint8_t* bounce_src, bool layer_pinned)
{
    const int L = cfg_.moe_latent_dim;
    const int FF = (ld.ff_dim > 0) ? ld.ff_dim : cfg_.moe_expert_hidden_dim;
    const uint8_t* src_packed = (bounce_src != nullptr)
        ? bounce_src
        : ((!ld.host_packed.empty() && ld.host_packed[e]) ? ld.host_packed[e] : nullptr);

    if (!w2_col_major_) {
        if (src_packed != nullptr) {
            HF_CUDA_CHECK(cudaMemcpyAsync(dst_vram, src_packed, ld.packed_bytes,
                                          cudaMemcpyHostToDevice, copy_stream_));
        } else {
            (void)layer_pinned;
            HF_CUDA_CHECK(cudaMemcpyAsync(dst_vram + ld.off_w1_q, ld.mmap_w1_q[e], ld.w1_q_bytes, cudaMemcpyHostToDevice, copy_stream_));
            HF_CUDA_CHECK(cudaMemcpyAsync(dst_vram + ld.off_w1_s, ld.mmap_w1_s[e], ld.w1_s_bytes, cudaMemcpyHostToDevice, copy_stream_));
            HF_CUDA_CHECK(cudaMemcpyAsync(dst_vram + ld.off_w2_q, ld.mmap_w2_q[e], ld.w2_q_bytes, cudaMemcpyHostToDevice, copy_stream_));
            HF_CUDA_CHECK(cudaMemcpyAsync(dst_vram + ld.off_w2_s, ld.mmap_w2_s[e], ld.w2_s_bytes, cudaMemcpyHostToDevice, copy_stream_));
        }
        return;
    }

    // Column-major sparse W2 layout in VRAM:
    //   1) Copy W1 (w1_q + w1_s) directly into dst_vram
    //   2) Copy W2 (w2_q + w2_s) into d_w2_tmp_q_/s_ and transpose on GPU (~4 us) directly into dst_vram
    if (src_packed != nullptr) {
        HF_CUDA_CHECK(cudaMemcpyAsync(dst_vram, src_packed, ld.off_w2_q,
                                      cudaMemcpyHostToDevice, copy_stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_w2_tmp_q_, src_packed + ld.off_w2_q, ld.w2_q_bytes,
                                      cudaMemcpyHostToDevice, copy_stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_w2_tmp_s_, src_packed + ld.off_w2_s, ld.w2_s_bytes,
                                      cudaMemcpyHostToDevice, copy_stream_));
    } else {
        HF_CUDA_CHECK(cudaMemcpyAsync(dst_vram + ld.off_w1_q, ld.mmap_w1_q[e], ld.w1_q_bytes, cudaMemcpyHostToDevice, copy_stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(dst_vram + ld.off_w1_s, ld.mmap_w1_s[e], ld.w1_s_bytes, cudaMemcpyHostToDevice, copy_stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_w2_tmp_q_, ld.mmap_w2_q[e], ld.w2_q_bytes, cudaMemcpyHostToDevice, copy_stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_w2_tmp_s_, ld.mmap_w2_s[e], ld.w2_s_bytes, cudaMemcpyHostToDevice, copy_stream_));
    }
    launch_mxfp4_w2_transpose_gpu(
        d_w2_tmp_q_, d_w2_tmp_s_,
        dst_vram + ld.off_w2_q, dst_vram + ld.off_w2_s,
        L, FF, copy_stream_);
}

int NemoChonkMoePool::load_hot_file(const std::string& path) {
    if (path.empty() || exl3_mode_ || layers_.empty()) return 0;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return 0;

    HotFileHeader hdr{};
    if (std::fread(&hdr, sizeof(hdr), 1, f) != 1 || std::memcmp(hdr.magic, "NFHOT001", 8) != 0) {
        std::fclose(f);
        return 0;
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<HotFileRecord> recs(hdr.num_records);
    const size_t got = (hdr.num_records > 0) ? std::fread(recs.data(), sizeof(HotFileRecord), hdr.num_records, f) : 0;
    std::fclose(f);
    recs.resize(got);

    float max_long = 0.0f;
    for (const auto& r : recs) {
        if (r.layer_idx >= layers_.size()) continue;
        auto& ld = layers_[r.layer_idx];
        if (static_cast<int>(r.expert_id) >= ld.num_experts) continue;
        if (!std::isfinite(r.long_count) || r.long_count <= 0.0f) continue;
        ld.hot_long[r.expert_id] = r.long_count;
        if (r.long_count > max_long) max_long = r.long_count;
    }
    if (max_long > 0.0f) {
        const float scale = 2.0f * hot_fast_inc_ / max_long;
        for (auto& ld : layers_) {
            for (int e = 0; e < ld.num_experts; ++e) {
                ld.hot_fast[e] = ld.hot_long[e] * scale;
            }
        }
    }

    int preloaded = 0;
    int total_slots = 0;
    const int num_layers = static_cast<int>(layers_.size());
    if (h_slot_sync_) {
        std::memset(h_slot_sync_, 0xFF, size_t(num_layers) * size_t(max_num_experts_) * sizeof(int32_t));
    }

    for (int l = 0; l < num_layers; ++l) {
        auto& ld = layers_[l];
        total_slots += ld.num_vram_slots;
        if (ld.num_vram_slots <= 0) continue;

        std::vector<int> ranked;
        ranked.reserve(size_t(ld.num_experts));
        for (int e = 0; e < ld.num_experts; ++e) {
            if (ld.hot_long[e] > 0.0f) ranked.push_back(e);
        }
        if (ranked.empty()) continue;
        std::sort(ranked.begin(), ranked.end(), [&](int a, int b) {
            return ld.hot_long[a] > ld.hot_long[b];
        });
        const int take = std::min<int>(ld.num_vram_slots, static_cast<int>(ranked.size()));
        const bool lp = is_layer_pinned(l) || ld.is_pinned;

        int slot_cur = 0;
        for (int i0 = 0; i0 < take; i0 += WAVE_SLOTS) {
            const int wave = std::min(WAVE_SLOTS, take - i0);
            const int bbase = ((i0 / WAVE_SLOTS) & 1) * WAVE_SLOTS;
            if (!lp && h_bounce_) {
                if (i0 >= 2 * WAVE_SLOTS) {
                    HF_CUDA_CHECK(cudaEventSynchronize(ev_bounce_done_[(i0 / WAVE_SLOTS) & 1]));
                }
                parallel_host_for(wave, std::min(wave, 12), [&](int j) {
                    const int e = ranked[size_t(i0 + j)];
                    uint8_t* hb = h_bounce_ + size_t((bbase + j) % BOUNCE_SLOTS) * max_packed_bytes_;
                    if (!ld.host_packed.empty() && ld.host_packed[e]) {
                        std::memcpy(hb, ld.host_packed[e], ld.packed_bytes);
                    } else {
                        std::memcpy(hb + ld.off_w1_q, ld.mmap_w1_q[e], ld.w1_q_bytes);
                        std::memcpy(hb + ld.off_w1_s, ld.mmap_w1_s[e], ld.w1_s_bytes);
                        std::memcpy(hb + ld.off_w2_q, ld.mmap_w2_q[e], ld.w2_q_bytes);
                        std::memcpy(hb + ld.off_w2_s, ld.mmap_w2_s[e], ld.w2_s_bytes);
                    }
                });
            }
            for (int j = 0; j < wave; ++j) {
                const int e = ranked[size_t(i0 + j)];
                const int sl = slot_cur++;
                uint8_t* dst = ld.vram_base + size_t(sl) * ld.packed_bytes;
                const uint8_t* bsrc = (!lp && h_bounce_)
                    ? (h_bounce_ + size_t((bbase + j) % BOUNCE_SLOTS) * max_packed_bytes_)
                    : nullptr;
                copy_expert_to_vram_async(ld, e, dst, bsrc, lp);
                ld.slot_to_expert[sl] = e;
                ld.expert_to_slot[e] = sl;
                ld.slot_last_use[sl] = ++step_clock_;
                ld.slot_freq[sl] = std::min<uint32_t>(32u, std::max<uint32_t>(4u, static_cast<uint32_t>(ld.hot_long[e])));
                if (!ld.expert_in_ram[e]) {
                    ld.expert_in_ram[e] = 1;
                    ++stats_.ram_experts;
                }
                if (h_slot_sync_) {
                    h_slot_sync_[size_t(l) * size_t(max_num_experts_) + size_t(e)] = sl;
                }
                stats_.dma_bytes += ld.packed_bytes;
                ++preloaded;
            }
            if (!lp && h_bounce_) {
                HF_CUDA_CHECK(cudaEventRecord(ev_bounce_done_[(i0 / WAVE_SLOTS) & 1], copy_stream_));
            }
        }
    }

    if (h_slot_sync_ && d_expert_to_slot_) {
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_expert_to_slot_, h_slot_sync_,
            size_t(num_layers) * size_t(max_num_experts_) * sizeof(int32_t),
            cudaMemcpyHostToDevice, copy_stream_));
    }
    if (copy_stream_) {
        HF_CUDA_CHECK(cudaStreamSynchronize(copy_stream_));
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[NemoChonkMoE] Preloaded %d/%d hot experts from %s in %.2fs\n",
                 preloaded, total_slots, path.c_str(), sec);
    std::fflush(stderr);
    return preloaded;
}

bool NemoChonkMoePool::save_hot_file(const std::string& path) const {
    const std::string& target = path.empty() ? hot_file_ : path;
    if (target.empty() || layers_.empty()) return false;

    std::vector<HotFileRecord> recs;
    for (uint32_t l = 0; l < static_cast<uint32_t>(layers_.size()); ++l) {
        const auto& ld = layers_[l];
        for (uint32_t e = 0; e < static_cast<uint32_t>(ld.hot_long.size()); ++e) {
            if (ld.hot_long[e] > 0.25f) {
                recs.push_back({l, e, ld.hot_long[e]});
            }
        }
    }
    std::sort(recs.begin(), recs.end(), [](const HotFileRecord& a, const HotFileRecord& b) {
        return a.long_count > b.long_count;
    });

    const std::string tmp = target + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;

    HotFileHeader hdr{};
    std::memcpy(hdr.magic, "NFHOT001", 8);
    hdr.num_layers = static_cast<uint32_t>(layers_.size());
    hdr.max_experts = static_cast<uint32_t>(max_num_experts_);
    hdr.num_records = static_cast<uint32_t>(recs.size());

    bool ok = (std::fwrite(&hdr, sizeof(hdr), 1, f) == 1);
    if (ok && !recs.empty()) {
        ok = (std::fwrite(recs.data(), sizeof(HotFileRecord), recs.size(), f) == recs.size());
    }
    ok = (std::fclose(f) == 0) && ok;
    if (!ok) {
        std::remove(tmp.c_str());
        return false;
    }
    if (std::rename(tmp.c_str(), target.c_str()) != 0) {
        std::remove(tmp.c_str());
        return false;
    }
    return true;
}

void NemoChonkMoePool::touch_pure_lru_hits(LayerDesc& ld, const int* hit_ids, int hit_k) {
    if (!ld.pure_lru || !hit_ids || hit_k <= 0 || !h_lru_keys_ || !d_lru_keys_) {
        return;
    }
    const int E = ld.num_experts;
    const int cap = std::min(ld.num_vram_slots, lru_scratch_cap_);
    HF_CUDA_CHECK(cudaStreamSynchronize(copy_stream_));
    int n = 0;
    for (int i = 0; i < hit_k && n < cap; ++i) {
        const int e = hit_ids[i];
        if (e < 0 || e >= E) continue;
        bool dup = false;
        for (int j = 0; j < n; ++j) {
            if (h_lru_keys_[j] == e) { dup = true; break; }
        }
        if (!dup) h_lru_keys_[n++] = e;
    }
    if (n <= 0) return;
    h_lru_keys_[lru_scratch_cap_] = n;
    HF_CUDA_CHECK(cudaMemcpyAsync(d_lru_keys_, h_lru_keys_, size_t(n) * sizeof(int),
                                  cudaMemcpyHostToDevice, copy_stream_));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_lru_cnt_, h_lru_keys_ + lru_scratch_cap_, sizeof(int),
                                  cudaMemcpyHostToDevice, copy_stream_));
    HF_CUDA_CHECK(nefon::pure_lru::access_lru(
        ld.pure_lru, d_lru_keys_, d_lru_cnt_, ld.num_vram_slots,
        d_lru_slots_, d_lru_misses_, d_lru_evicted_, copy_stream_));
    HF_CUDA_CHECK(cudaStreamSynchronize(copy_stream_));
}

void NemoChonkMoePool::promote_wave_async(
    LayerDesc& ld, const int* miss_ids, const int* miss_cnts, int count,
    const uint8_t* active_mask, int bounce_base, int* out_slots,
    uint64_t* in_flight_since_clock, cudaStream_t compute_stream,
    SlotUpdate* out_updates, bool strict_no_compute_sync,
    const uint32_t* next_use_dist)
{
    if (count <= 0) return;

    const uint64_t wave_start_clock = step_clock_ + 1;
    bool need_sync = false;
    int cold_ids[WAVE_SLOTS];
    int n_cold = 0;

    if (ld.pure_lru != nullptr && h_lru_keys_ && d_lru_keys_) {
        int c0 = 0;
        while (c0 < count) {
            const int chunk = std::min(count - c0, ld.num_vram_slots);
            int n_keep = 0;
            const int max_keep = std::min(ld.num_vram_slots - chunk, lru_scratch_cap_ - chunk);
            if (active_mask && max_keep > 0) {
                for (int s = 0; s < ld.num_vram_slots && n_keep < max_keep; ++s) {
                    const int cur_e = ld.slot_to_expert[s];
                    if (cur_e >= 0 && active_mask[cur_e]) {
                        h_lru_keys_[n_keep++] = cur_e;
                    }
                }
            }
            for (int j = 0; j < chunk; ++j) {
                h_lru_keys_[n_keep + j] = miss_ids[c0 + j];
            }
            const int total_keys = n_keep + chunk;
            h_lru_keys_[lru_scratch_cap_] = total_keys;
            HF_CUDA_CHECK(cudaMemcpyAsync(d_lru_keys_, h_lru_keys_, size_t(total_keys) * sizeof(int),
                                          cudaMemcpyHostToDevice, copy_stream_));
            HF_CUDA_CHECK(cudaMemcpyAsync(d_lru_cnt_, h_lru_keys_ + lru_scratch_cap_, sizeof(int),
                                          cudaMemcpyHostToDevice, copy_stream_));
            HF_CUDA_CHECK(nefon::pure_lru::access_lru(
                ld.pure_lru, d_lru_keys_, d_lru_cnt_, ld.num_vram_slots,
                d_lru_slots_, d_lru_misses_, d_lru_evicted_, copy_stream_));
            HF_CUDA_CHECK(cudaMemcpyAsync(h_lru_slots_, d_lru_slots_ + n_keep, size_t(chunk) * sizeof(int),
                                          cudaMemcpyDeviceToHost, copy_stream_));
            HF_CUDA_CHECK(cudaStreamSynchronize(copy_stream_));

            for (int j = 0; j < chunk; ++j) {
                const int idx = c0 + j;
                const int e = miss_ids[idx];
                const int victim = h_lru_slots_[j];
                if (victim < 0 || victim >= ld.num_vram_slots) {
                    throw std::runtime_error("NemoChonkMoePool: PureLRU returned invalid victim slot " + std::to_string(victim));
                }
                if (in_flight_since_clock && ld.slot_last_use[victim] >= *in_flight_since_clock) {
                    need_sync = true;
                }
                const int old_e = ld.slot_to_expert[victim];
                if (old_e >= 0) ld.expert_to_slot[old_e] = -1;
                if (out_updates) {
                    out_updates[idx].old_e = old_e;
                    out_updates[idx].new_e = e;
                    out_updates[idx].slot = victim;
                }
                ld.slot_to_expert[victim] = e;
                ld.expert_to_slot[e] = victim;
                ld.slot_last_use[victim] = ++step_clock_;
                out_slots[idx] = victim;

                if (ld.expert_in_ram[e]) {
                    ++stats_.hits_ram;
                } else {
                    ld.expert_in_ram[e] = 1;
                    cold_ids[n_cold++] = e;
                    ++stats_.hits_nvme;
                    ++stats_.ram_experts;
                }
            }
            c0 += chunk;
        }
    } else {
        const bool strict_safe = (strict_no_compute_sync && in_flight_since_clock != nullptr);
        const uint64_t inflight_clk = in_flight_since_clock ? *in_flight_since_clock : 0;
        std::vector<uint32_t> local_dist;
        if (next_use_dist != nullptr && ld.num_vram_slots > 0) {
            local_dist.assign(next_use_dist, next_use_dist + ld.num_vram_slots);
        }
        for (int j = 0; j < count; ++j) {
            const int e = miss_ids[j];
            const bool transient = (miss_cnts != nullptr && miss_cnts[j] <= 1);
            const uint32_t prot_thr = transient ? 4u : 12u;

            const int victim = select_lfu_lru_victim(
                ld.num_vram_slots,
                ld.slot_to_expert.data(),
                ld.slot_last_use.data(),
                ld.slot_freq.data(),
                ld.super_mask,
                active_mask,
                prot_thr,
                inflight_clk,
                strict_safe,
                local_dist.empty() ? nullptr : local_dist.data(),
                ld.hot_fast.empty() ? nullptr : ld.hot_fast.data());
            if (victim < 0) {
                throw std::runtime_error("NemoChonkMoePool: no strictly safe evictable slot for async DMA promotion");
            }

            if (in_flight_since_clock && ld.slot_last_use[victim] >= *in_flight_since_clock) {
                need_sync = true;
            }

            const int old_e = ld.slot_to_expert[victim];
            if (old_e >= 0) ld.expert_to_slot[old_e] = -1;
            if (out_updates) {
                out_updates[j].old_e = old_e;
                out_updates[j].new_e = e;
                out_updates[j].slot = victim;
            }

            ld.slot_to_expert[victim] = e;
            ld.expert_to_slot[e] = victim;
            ld.slot_last_use[victim] = ++step_clock_;
            ld.slot_freq[victim] = transient ? 1u : (miss_cnts ? std::min<uint32_t>(uint32_t(miss_cnts[j]), 16u) : 4u);
            if (!local_dist.empty()) {
                local_dist[victim] = 0u;
            }
            out_slots[j] = victim;

            if (++ld.evict_count % 256 == 0) {
                for (int s = 0; s < ld.num_vram_slots; ++s) ld.slot_freq[s] >>= 1;
            }
            if (ld.expert_in_ram[e]) {
                ++stats_.hits_ram;
            } else {
                ld.expert_in_ram[e] = 1;
                cold_ids[n_cold++] = e;
                ++stats_.hits_nvme;
                ++stats_.ram_experts;
            }
        }
    }
    stats_.ram_bytes = std::max(ram_prefetched_bytes_.load(std::memory_order_relaxed),
                                size_t(stats_.ram_experts) * max_packed_bytes_);

    if (n_cold > 1) {
        parallel_host_for(n_cold, std::min(n_cold, 12), [&](int idx) {
            const int e = cold_ids[idx];
            volatile uint8_t sink = 0;
            const uint8_t* p1q = ld.mmap_w1_q[e];
            const uint8_t* p1s = ld.mmap_w1_s[e];
            const uint8_t* p2q = ld.mmap_w2_q[e];
            const uint8_t* p2s = ld.mmap_w2_s[e];
            for (size_t o = 0; o < ld.w1_q_bytes; o += 4096) sink ^= p1q[o];
            for (size_t o = 0; o < ld.w1_s_bytes; o += 4096) sink ^= p1s[o];
            for (size_t o = 0; o < ld.w2_q_bytes; o += 4096) sink ^= p2q[o];
            for (size_t o = 0; o < ld.w2_s_bytes; o += 4096) sink ^= p2s[o];
            (void)sink;
        });
    }

    if (need_sync && in_flight_since_clock) {
        HF_CUDA_CHECK(cudaEventRecord(ev_compute_busy_, compute_stream));
        HF_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, ev_compute_busy_, 0));
        // Only slots used BEFORE this wave were synchronized by ev_compute_busy_;
        // slots assigned in this wave (>= wave_start_clock) will be read after this DMA.
        *in_flight_since_clock = wave_start_clock;
    }

    const bool use_host_packed = !ld.host_packed.empty();
    const bool layer_pinned = is_layer_pinned(ld.layer_idx) || ld.is_pinned;
    if (layer_pinned) {
        for (int j = 0; j < count; ++j) {
            const int e = miss_ids[j];
            uint8_t* dst = ld.vram_base + size_t(out_slots[j]) * ld.packed_bytes;
            copy_expert_to_vram_async(ld, e, dst, nullptr, true);
            stats_.dma_bytes += ld.packed_bytes;
        }
        return;
    }
    int bounce_indices[WAVE_SLOTS];
    int n_bounce = 0;
    if (use_host_packed) {
        for (int j = 0; j < count; ++j) {
            const int e = miss_ids[j];
            if (ld.host_packed[e]) {
                uint8_t* dst = ld.vram_base + size_t(out_slots[j]) * ld.packed_bytes;
                copy_expert_to_vram_async(ld, e, dst, nullptr, false);
                stats_.dma_bytes += ld.packed_bytes;
            } else {
                bounce_indices[n_bounce++] = j;
            }
        }
        if (n_bounce == 0) return;
    } else {
        for (int j = 0; j < count; ++j) bounce_indices[j] = j;
        n_bounce = count;
    }

    parallel_host_for(n_bounce, (n_bounce >= 2) ? std::min(n_bounce, 12) : 1, [&](int bi) {
        const int j = bounce_indices[bi];
        const int e = miss_ids[j];
        uint8_t* bounce = h_bounce_ + size_t((bounce_base + bi) % BOUNCE_SLOTS) * max_packed_bytes_;
        std::memcpy(bounce + ld.off_w1_q, ld.mmap_w1_q[e], ld.w1_q_bytes);
        std::memcpy(bounce + ld.off_w1_s, ld.mmap_w1_s[e], ld.w1_s_bytes);
        std::memcpy(bounce + ld.off_w2_q, ld.mmap_w2_q[e], ld.w2_q_bytes);
        std::memcpy(bounce + ld.off_w2_s, ld.mmap_w2_s[e], ld.w2_s_bytes);
    });
    for (int bi = 0; bi < n_bounce; ++bi) {
        const int j = bounce_indices[bi];
        const int e = miss_ids[j];
        const uint8_t* bounce = h_bounce_ + size_t((bounce_base + bi) % BOUNCE_SLOTS) * max_packed_bytes_;
        uint8_t* dst_vram = ld.vram_base + size_t(out_slots[j]) * ld.packed_bytes;
        copy_expert_to_vram_async(ld, e, dst_vram, bounce, false);
        stats_.dma_bytes += ld.packed_bytes;
    }
}

bool NemoChonkMoePool::stage_wave_async(
    LayerDesc& ld, const int* miss_ids, int count,
    int bounce_base, uint8_t* stage_vram_base, ExpPtrs* out_ptrs)
{
    if (count <= 0) return false;
    int cold_ids[WAVE_SLOTS];
    int n_cold = 0;
    for (int j = 0; j < count; ++j) {
        const int e = miss_ids[j];
        if (ld.expert_in_ram[e]) {
            ++stats_.hits_ram;
        } else {
            ld.expert_in_ram[e] = 1;
            cold_ids[n_cold++] = e;
            ++stats_.hits_nvme;
            ++stats_.ram_experts;
        }
    }
    stats_.ram_bytes = std::max(ram_prefetched_bytes_.load(std::memory_order_relaxed),
                                size_t(stats_.ram_experts) * max_packed_bytes_);

    const bool layer_pinned = is_layer_pinned(ld.layer_idx) || ld.is_pinned;
    if (n_cold > 1) {
        parallel_host_for(n_cold, std::min(n_cold, 12), [&](int idx) {
            const int e = cold_ids[idx];
            volatile uint8_t sink = 0;
            const uint8_t* p1q = ld.mmap_w1_q[e];
            const uint8_t* p1s = ld.mmap_w1_s[e];
            const uint8_t* p2q = ld.mmap_w2_q[e];
            const uint8_t* p2s = ld.mmap_w2_s[e];
            for (size_t o = 0; o < ld.w1_q_bytes; o += 4096) sink ^= p1q[o];
            for (size_t o = 0; o < ld.w1_s_bytes; o += 4096) sink ^= p1s[o];
            for (size_t o = 0; o < ld.w2_q_bytes; o += 4096) sink ^= p2q[o];
            for (size_t o = 0; o < ld.w2_s_bytes; o += 4096) sink ^= p2s[o];
            (void)sink;
        });
    }
    if (layer_pinned) {
        for (int j = 0; j < count; ++j) {
            const int e = miss_ids[j];
            uint8_t* b = stage_vram_base + size_t(j) * ld.packed_bytes;
            copy_expert_to_vram_async(ld, e, b, nullptr, true);
            out_ptrs[j] = {b + ld.off_w1_q, b + ld.off_w1_s, b + ld.off_w2_q, b + ld.off_w2_s};
            stats_.dma_bytes += ld.packed_bytes;
        }
        return false;
    }
    if (!ld.host_packed.empty()) {
        bool all_hp = true;
        for (int j = 0; j < count; ++j) {
            if (!ld.host_packed[miss_ids[j]]) { all_hp = false; break; }
        }
        if (all_hp) {
            for (int j = 0; j < count; ++j) {
                const int e = miss_ids[j];
                uint8_t* b = stage_vram_base + size_t(j) * ld.packed_bytes;
                copy_expert_to_vram_async(ld, e, b, nullptr, false);
                out_ptrs[j] = {b + ld.off_w1_q, b + ld.off_w1_s, b + ld.off_w2_q, b + ld.off_w2_s};
                stats_.dma_bytes += ld.packed_bytes;
            }
            return false;
        }
    }

    parallel_host_for(count, (count >= 2) ? std::min(count, 12) : 1, [&](int j) {
        const int e = miss_ids[j];
        uint8_t* hb = h_bounce_ + size_t((bounce_base + j) % BOUNCE_SLOTS) * max_packed_bytes_;
        if (!ld.host_packed.empty() && ld.host_packed[e]) {
            std::memcpy(hb, ld.host_packed[e], ld.packed_bytes);
        } else {
            std::memcpy(hb + ld.off_w1_q, ld.mmap_w1_q[e], ld.w1_q_bytes);
            std::memcpy(hb + ld.off_w1_s, ld.mmap_w1_s[e], ld.w1_s_bytes);
            std::memcpy(hb + ld.off_w2_q, ld.mmap_w2_q[e], ld.w2_q_bytes);
            std::memcpy(hb + ld.off_w2_s, ld.mmap_w2_s[e], ld.w2_s_bytes);
        }
    });
    if (!w2_col_major_) {
        const uint8_t* src = h_bounce_ + size_t(bounce_base) * max_packed_bytes_;
        HF_CUDA_CHECK(cudaMemcpyAsync(stage_vram_base, src, size_t(count) * max_packed_bytes_,
                                      cudaMemcpyHostToDevice, copy_stream_));
        stats_.dma_bytes += size_t(count) * ld.packed_bytes;
        for (int j = 0; j < count; ++j) {
            uint8_t* b = stage_vram_base + size_t(j) * max_packed_bytes_;
            out_ptrs[j] = {b + ld.off_w1_q, b + ld.off_w1_s, b + ld.off_w2_q, b + ld.off_w2_s};
        }
    } else {
        for (int j = 0; j < count; ++j) {
            const int e = miss_ids[j];
            const uint8_t* hb = h_bounce_ + size_t((bounce_base + j) % BOUNCE_SLOTS) * max_packed_bytes_;
            uint8_t* b = stage_vram_base + size_t(j) * max_packed_bytes_;
            copy_expert_to_vram_async(ld, e, b, hb, false);
            out_ptrs[j] = {b + ld.off_w1_q, b + ld.off_w1_s, b + ld.off_w2_q, b + ld.off_w2_s};
            stats_.dma_bytes += ld.packed_bytes;
        }
    }
    return true;
}

void NemoChonkMoePool::init_exl3(
    const SafetensorsLoader& st,
    const NemoChonkConfig& cfg,
    void* vram_base,
    size_t vram_bytes,
    const std::vector<std::pair<std::string, bool>>& layer_specs,
    void* ext_exl3_ws,
    size_t ext_exl3_ws_bytes,
    const std::vector<std::vector<float>>* router_biases_host)
{
    const int L = cfg.moe_latent_dim;
    const int base_FF = cfg.moe_expert_hidden_dim;
    const int K = cfg.moe_top_k;
    const int num_layers = static_cast<int>(layer_specs.size());

    if (num_layers == 0) {
        return;
    }
    if ((L & 127) != 0 || (base_FF & 127) != 0) {
        throw std::invalid_argument(
            "NemoChonkMoePool(EXL3): L and FF must be multiples of 128 (got L=" +
            std::to_string(L) + ", FF=" + std::to_string(base_FF) + ")");
    }
    if (vram_base == nullptr || vram_bytes == 0) {
        throw std::runtime_error("NemoChonkMoePool(EXL3): null or zero vram_base");
    }

    layers_.resize(size_t(num_layers));
    size_t total_exl3_bytes = 0;
    size_t uniform_base_exl3_bytes = 0;
    exl3_max_expert_bytes_ = 0;
    uint64_t total_bits_weighted_sum = 0;
    uint64_t total_ff_weight_sum = 0;
    int total_experts_all = 0;
    int narrowed_layers = 0;
    max_num_experts_ = 0;
    max_ff_dim_ = 0;

    auto validate_bits = [](int b, const std::string& key) {
        if (!hf::exl3_is_valid_k_code(b)) {
            throw std::runtime_error(
                "NemoChonkMoePool(EXL3): unsupported bit width code " + std::to_string(b) + " for " + key);
        }
    };

    auto detect_exl3_layer_experts = [&](const std::string& pfx, bool is_pt_split, int hint_e) -> int {
        auto has_e = [&](int e) {
            const std::string tk = is_pt_split
                ? (pfx + "w1_experts." + std::to_string(e) + ".trellis")
                : (pfx + std::to_string(e) + ".w1.trellis");
            return st.has_tensor(tk);
        };
        if (hint_e > 0 && has_e(hint_e - 1) && !has_e(hint_e)) {
            return hint_e;
        }
        int e = 0;
        while (has_e(e)) ++e;
        return (e > 0) ? e : hint_e;
    };

    for (int l = 0; l < num_layers; ++l) {
        auto& ld = layers_[size_t(l)];
        const std::string& pfx = layer_specs[size_t(l)].first;
        const bool is_pt_split = layer_specs[size_t(l)].second;
        const int hint_e = (l < cfg.num_moe_layers) ? cfg.moe_experts_for_layer(l) : cfg.moe_num_experts;
        const int E_l = detect_exl3_layer_experts(pfx, is_pt_split, hint_e);
        if (E_l <= 0) {
            throw std::runtime_error("NemoChonkMoePool(EXL3): zero experts detected at " + pfx);
        }

        // Auto-detect per-layer FF_l directly from expert 0's w1.trellis shape [L/16, FF_l/16, tile_u16].
        const std::string w1_tk0 = is_pt_split
            ? (pfx + "w1_experts.0.trellis")
            : (pfx + "0.w1.trellis");
        const auto& t1_0 = st.get_info(w1_tk0);
        if (t1_0.shape.size() != 3 || t1_0.shape[0] != L / 16 || t1_0.shape[1] <= 0 ||
            hf::exl3_code_from_tile_u16(static_cast<int>(t1_0.shape[2])) == 0) {
            throw std::runtime_error("NemoChonkMoePool(EXL3): unexpected trellis shape for " + w1_tk0);
        }
        const int FF_l = static_cast<int>(t1_0.shape[1] * 16);
        if (FF_l <= 0 || (FF_l & 127) != 0) {
            throw std::runtime_error(
                "NemoChonkMoePool(EXL3): detected per-layer FF=" + std::to_string(FF_l) +
                " must be a positive multiple of 128 for " + w1_tk0);
        }
        if (l < cfg.num_moe_layers && !cfg.moe_expert_hidden_dims.empty()) {
            const int cfg_ff = cfg.moe_expert_hidden_dim_for_layer(l);
            if (cfg_ff != FF_l) {
                throw std::runtime_error(
                    "NemoChonkMoePool(EXL3): params.json moe.expert_hidden_dims[" + std::to_string(l) +
                    "]=" + std::to_string(cfg_ff) + " does not match checkpoint trellis FF=" +
                    std::to_string(FF_l) + " for " + w1_tk0);
            }
        }
        if (FF_l < base_FF) {
            ++narrowed_layers;
        }

        ld.layer_idx = l;
        ld.checkpoint_layer_idx = l;
        if (pfx.rfind("layers.", 0) == 0) {
            size_t pos = 7;
            int parsed_sub = 0;
            bool got_digit = false;
            while (pos < pfx.size() && pfx[pos] >= '0' && pfx[pos] <= '9') {
                parsed_sub = parsed_sub * 10 + (pfx[pos] - '0');
                got_digit = true;
                ++pos;
            }
            if (got_digit && pos < pfx.size() && pfx[pos] == '.') {
                ld.checkpoint_layer_idx = parsed_sub;
            }
        }
        ld.num_experts = E_l;
        ld.ff_dim = FF_l;
        max_num_experts_ = std::max(max_num_experts_, E_l);
        max_ff_dim_ = std::max(max_ff_dim_, FF_l);
        total_experts_all += E_l;
        ld.exl3_experts.resize(size_t(E_l));
        ld.expert_to_slot.assign(size_t(E_l), -1);

        for (int e = 0; e < E_l; ++e) {
            auto& ex = ld.exl3_experts[size_t(e)];
            const std::string w1_pfx = is_pt_split
                ? (pfx + "w1_experts." + std::to_string(e))
                : (pfx + std::to_string(e) + ".w1");
            const std::string w2_pfx = is_pt_split
                ? (pfx + "w2_experts." + std::to_string(e))
                : (pfx + std::to_string(e) + ".w2");

            const std::string w1_tk = w1_pfx + ".trellis";
            const auto& t1 = st.get_info(w1_tk);
            if (t1.shape.size() != 3 || t1.shape[0] != L / 16 || t1.shape[1] != FF_l / 16) {
                throw std::runtime_error("NemoChonkMoePool(EXL3): unexpected trellis shape for " + w1_tk);
            }
            ex.w1_bits = hf::exl3_code_from_tile_u16(static_cast<int>(t1.shape[2]));
            validate_bits(ex.w1_bits, w1_tk);
            if (hf::exl3_is_half_bit_code(ex.w1_bits) &&
                (st.has_tensor(w1_pfx + ".mcg") || st.has_tensor(w1_pfx + ".codebook"))) {
                throw std::runtime_error(
                    "NemoChonkMoePool(EXL3): half-bit EXL3 requires mul1 codebook only for " + w1_tk);
            }
            ex.w1_trellis_bytes = size_t(L / 16) * size_t(FF_l / 16) * size_t(hf::exl3_tile_bytes(ex.w1_bits));
            if (t1.nbytes < ex.w1_trellis_bytes) {
                throw std::runtime_error("NemoChonkMoePool(EXL3): truncated trellis for " + w1_tk);
            }
            ex.w1_trellis_raw = st.raw_ptr(w1_tk);
            {
                const auto& si = st.get_info(w1_pfx + ".suh");
                const auto& vi = st.get_info(w1_pfx + ".svh");
                ex.w1_suh_raw = st.raw_ptr(w1_pfx + ".suh");
                ex.w1_svh_raw = st.raw_ptr(w1_pfx + ".svh");
                ex.w1_suh_dtype = si.dtype;
                ex.w1_svh_dtype = vi.dtype;
            }

            const std::string w2_tk = w2_pfx + ".trellis";
            const auto& t2 = st.get_info(w2_tk);
            if (t2.shape.size() != 3 || t2.shape[0] != FF_l / 16 || t2.shape[1] != L / 16) {
                throw std::runtime_error("NemoChonkMoePool(EXL3): unexpected trellis shape for " + w2_tk);
            }
            ex.w2_bits = hf::exl3_code_from_tile_u16(static_cast<int>(t2.shape[2]));
            validate_bits(ex.w2_bits, w2_tk);
            if (hf::exl3_is_half_bit_code(ex.w2_bits) &&
                (st.has_tensor(w2_pfx + ".mcg") || st.has_tensor(w2_pfx + ".codebook"))) {
                throw std::runtime_error(
                    "NemoChonkMoePool(EXL3): half-bit EXL3 requires mul1 codebook only for " + w2_tk);
            }
            ex.w2_trellis_bytes = size_t(FF_l / 16) * size_t(L / 16) * size_t(hf::exl3_tile_bytes(ex.w2_bits));
            if (t2.nbytes < ex.w2_trellis_bytes) {
                throw std::runtime_error("NemoChonkMoePool(EXL3): truncated trellis for " + w2_tk);
            }
            ex.w2_trellis_raw = st.raw_ptr(w2_tk);
            {
                const auto& si = st.get_info(w2_pfx + ".suh");
                const auto& vi = st.get_info(w2_pfx + ".svh");
                ex.w2_suh_raw = st.raw_ptr(w2_pfx + ".suh");
                ex.w2_svh_raw = st.raw_ptr(w2_pfx + ".svh");
                ex.w2_suh_dtype = si.dtype;
                ex.w2_svh_dtype = vi.dtype;
            }

            const Exl3ExpertOffsets offs = compute_exl3_expert_offsets(
                ex.w1_trellis_bytes, ex.w2_trellis_bytes, L, FF_l);
            ex.vram_bytes = offs.total;
            total_exl3_bytes += ex.vram_bytes;
            {
                const size_t base_w1_b = size_t(L / 16) * size_t(base_FF / 16) * size_t(hf::exl3_tile_bytes(ex.w1_bits));
                const size_t base_w2_b = size_t(base_FF / 16) * size_t(L / 16) * size_t(hf::exl3_tile_bytes(ex.w2_bits));
                uniform_base_exl3_bytes += compute_exl3_expert_offsets(base_w1_b, base_w2_b, L, base_FF).total;
            }
            exl3_max_expert_bytes_ = std::max(exl3_max_expert_bytes_, ex.vram_bytes);
            total_bits_weighted_sum += uint64_t(hf::exl3_k2_from_code(ex.w1_bits) + hf::exl3_k2_from_code(ex.w2_bits)) * uint64_t(FF_l);
            total_ff_weight_sum += 2ULL * uint64_t(FF_l);
        }
    }

    // Carve EXL3 MoE scratch buffers from vram_base (256-byte aligned), sized for max_ff_dim_.
    exl3_max_pairs_ = size_t(max_m_route_) * size_t(std::max(1, K));
    exl3_max_m_slot_ = std::min(max_m_route_, 128);
    const int max_dim = std::max(L, max_ff_dim_);
    const size_t gpu_route_pairs = size_t(EXL3_GPU_BATCH_MAX_M) * size_t(std::max(1, K));
    const size_t table_bytes = align256(size_t(num_layers) * size_t(max_num_experts_) * sizeof(Exl3MoeExpertDev));
    const size_t x_rot_bytes = align256(gpu_route_pairs * size_t(L) * sizeof(half));
    const size_t a1_rot_bytes = align256(gpu_route_pairs * size_t(max_ff_dim_) * sizeof(half));
    const size_t gpu_partials_min =
        align256(std::max(
            size_t(2) * gpu_route_pairs * size_t(max_ff_dim_),
            size_t(4) * gpu_route_pairs * size_t(L)) * sizeof(float));
    const size_t decode_ws =
        align256(16ULL * size_t(max_dim) * sizeof(half)) +
        align256(16ULL * 16ULL * size_t(max_dim) * sizeof(float)) + 4096ULL;

    auto compute_scratch_bytes = [&](int m_slot, bool include_cold_only, size_t& ws_out, size_t& cold_reclaimed_out) -> size_t {
        const size_t prefill_ws = align256(size_t(m_slot) * size_t(max_dim) * sizeof(half)) + 4096ULL;
        ws_out = align256(std::max({decode_ws, prefill_ws, gpu_partials_min}));
        // launch_exl3_linear_prefill (M >= 32) requests up to 64 MiB via ScratchBumpAllocator.
        // Reserve >= 64 MiB on production GPUs so prefill/cuBLAS modes never overrun d_exl3_ws_.
        if (vram_bytes >= (512ULL << 20)) {
            ws_out = std::max<size_t>(ws_out, 64ULL << 20);
        } else if (vram_bytes >= (64ULL << 20)) {
            ws_out = std::max<size_t>(ws_out, 8ULL << 20);
        }
        const bool use_ext_ws = (ext_exl3_ws != nullptr && ext_exl3_ws_bytes >= ws_out);
        const bool need_x_rot = !(gpu_route_pairs <= EXL3_GRP_MAX_PAIRS &&
                                  size_t(EXL3_GRP_MAX_M) * size_t(L) * sizeof(half) <= 32768ULL);
        const size_t cold_only_bytes =
            align256(size_t(m_slot) * size_t(L) * sizeof(half))
            + align256(size_t(m_slot) * size_t(max_ff_dim_) * sizeof(float))
            + align256(size_t(m_slot) * size_t(max_ff_dim_) * sizeof(half))
            + align256(size_t(m_slot) * size_t(L) * sizeof(float));
        cold_reclaimed_out = include_cold_only ? 0ULL : (cold_only_bytes + (need_x_rot ? 0ULL : x_rot_bytes));
        return table_bytes
             + ((include_cold_only || need_x_rot) ? x_rot_bytes : 0ULL)
             + a1_rot_bytes
             + (include_cold_only ? cold_only_bytes : 0ULL)
             + align256(exl3_max_pairs_ * sizeof(int32_t))
             + align256(exl3_max_pairs_ * sizeof(float))
             + (use_ext_ws ? 0ULL : ws_out);
    };

    const bool need_x_rot_fallback = !(gpu_route_pairs <= EXL3_GRP_MAX_PAIRS &&
                                       size_t(EXL3_GRP_MAX_M) * size_t(L) * sizeof(half) <= 32768ULL);
    size_t ws_bytes = 0;
    size_t reclaimed_bytes = 0;
    size_t scratch_no_cold = compute_scratch_bytes(exl3_max_m_slot_, false, ws_bytes, reclaimed_bytes);
    const bool fits_full_vram_reclaimed = (scratch_no_cold + total_exl3_bytes <= vram_bytes);

    size_t scratch_bytes = scratch_no_cold;
    if (!fits_full_vram_reclaimed) {
        size_t dummy_rec = 0;
        scratch_bytes = compute_scratch_bytes(exl3_max_m_slot_, true, ws_bytes, dummy_rec);
        while (exl3_max_m_slot_ > 16 && scratch_bytes + exl3_max_expert_bytes_ > vram_bytes) {
            exl3_max_m_slot_ /= 2;
            scratch_bytes = compute_scratch_bytes(exl3_max_m_slot_, true, ws_bytes, dummy_rec);
        }
    }
    const bool using_ext_ws = (ext_exl3_ws != nullptr && ext_exl3_ws_bytes >= ws_bytes);
    const size_t eff_ws_bytes = using_ext_ws ? ext_exl3_ws_bytes : ws_bytes;
    // Enforce invariant: never invoke launch_exl3_linear_prefill (M >= 32) without >= 64 MiB scratch.
    if (!fits_full_vram_reclaimed && eff_ws_bytes < (64ULL << 20) && exl3_max_m_slot_ >= 32) {
        size_t dummy_rec = 0;
        exl3_max_m_slot_ = 16;
        scratch_bytes = compute_scratch_bytes(exl3_max_m_slot_, true, ws_bytes, dummy_rec);
    }
    if (scratch_bytes >= vram_bytes) {
        throw std::runtime_error(
            "NemoChonkMoePool(EXL3): insufficient VRAM for EXL3 MoE scratch (" +
            std::to_string(vram_bytes >> 20) + " MiB < " +
            std::to_string(scratch_bytes >> 20) + " MiB)");
    }

    uint8_t* vp = static_cast<uint8_t*>(vram_base);
    size_t v_off = 0;
    auto carve = [&](size_t bytes) -> uint8_t* {
        v_off = align256(v_off);
        uint8_t* p = vp + v_off;
        v_off += align256(bytes);
        return p;
    };

    d_exl3_expert_table_ = reinterpret_cast<Exl3MoeExpertDev*>(carve(table_bytes));
    if (!fits_full_vram_reclaimed || need_x_rot_fallback) {
        d_exl3_x_rot_    = reinterpret_cast<half*>(carve(x_rot_bytes));
    } else {
        d_exl3_x_rot_    = nullptr;
    }
    d_exl3_a1_rot_       = reinterpret_cast<half*>(carve(a1_rot_bytes));
    if (!fits_full_vram_reclaimed) {
        d_exl3_x_f16_    = reinterpret_cast<half*>(carve(size_t(exl3_max_m_slot_) * size_t(L) * sizeof(half)));
        d_exl3_h1_f32_   = reinterpret_cast<float*>(carve(size_t(exl3_max_m_slot_) * size_t(max_ff_dim_) * sizeof(float)));
        d_exl3_a1_f16_   = reinterpret_cast<half*>(carve(size_t(exl3_max_m_slot_) * size_t(max_ff_dim_) * sizeof(half)));
        d_exl3_y_f32_    = reinterpret_cast<float*>(carve(size_t(exl3_max_m_slot_) * size_t(L) * sizeof(float)));
        exl3_reclaimed_scratch_bytes_ = 0;
    } else {
        d_exl3_x_f16_    = nullptr;
        d_exl3_h1_f32_   = nullptr;
        d_exl3_a1_f16_   = nullptr;
        d_exl3_y_f32_    = nullptr;
        exl3_reclaimed_scratch_bytes_ = reclaimed_bytes;
    }
    d_exl3_tok_idx_ = reinterpret_cast<int32_t*>(carve(exl3_max_pairs_ * sizeof(int32_t)));
    d_exl3_tok_w_   = reinterpret_cast<float*>(carve(exl3_max_pairs_ * sizeof(float)));
    if (ext_exl3_ws != nullptr && ext_exl3_ws_bytes >= ws_bytes) {
        d_exl3_ws_     = ext_exl3_ws;
        exl3_ws_bytes_ = ext_exl3_ws_bytes;
    } else {
        d_exl3_ws_     = static_cast<void*>(carve(ws_bytes));
        exl3_ws_bytes_ = ws_bytes;
    }

    const size_t rem_vram = (vram_bytes > v_off) ? (vram_bytes - v_off) : 0;
    full_vram_exl3_ = (total_exl3_bytes <= rem_vram);

    size_t resident_budget = rem_vram;
    if (!full_vram_exl3_) {
        const size_t stage_sz = align256(exl3_max_expert_bytes_);
        if (rem_vram < stage_sz) {
            throw std::runtime_error(
                "NemoChonkMoePool(EXL3): insufficient VRAM even for 1 cold-expert staging slot");
        }
        d_exl3_stage_ = carve(stage_sz);
        resident_budget = (vram_bytes > v_off) ? (vram_bytes - v_off) : 0;
        HF_CUDA_CHECK(cudaHostAlloc(&h_exl3_stage_, stage_sz, cudaHostAllocDefault));
        HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_exl3_stage_, cudaEventDisableTiming));
    }

    // Upload resident experts into vram_base (256-byte aligned).
    // Round-robin across layers when partial so every layer gets balanced VRAM coverage.
    exl3_experts_rel_start_ = v_off;
    if (opdiag_shadow_enabled_) {
        std::vector<uint32_t> opdiag_e_per_layer(size_t(num_layers), 0u);
        for (int l = 0; l < num_layers; ++l) {
            opdiag_e_per_layer[size_t(l)] = static_cast<uint32_t>(layers_[size_t(l)].num_experts);
        }
        opdiag_shadow_.configure(opdiag_e_per_layer, static_cast<uint32_t>(L));
    }
    const bool fast_boot_h2d = parse_bool_env("NEFON_MOE_FAST_BOOT_H2D", true);
    const size_t min_slab_bytes = align256(exl3_max_expert_bytes_);
    const size_t target_slab_bytes = std::max<size_t>(32ULL << 20, min_slab_bytes);
    struct FastBootSlabCtx {
        uint8_t* h_slab[2] = {nullptr, nullptr};
        cudaEvent_t ev[2]  = {nullptr, nullptr};
        cudaStream_t stream = nullptr;
        bool in_flight[2]  = {false, false};
        size_t cap         = 0;
        size_t used        = 0;
        uint8_t* gpu_base  = nullptr;
        int cur            = 0;
        size_t flushes     = 0;
        bool active        = false;
        ~FastBootSlabCtx() {
            if (stream) {
                (void)cudaStreamSynchronize(stream);
            }
            for (int i = 0; i < 2; ++i) {
                if (ev[i]) { (void)cudaEventDestroy(ev[i]); ev[i] = nullptr; }
                if (h_slab[i]) { (void)cudaFreeHost(h_slab[i]); h_slab[i] = nullptr; }
            }
            if (stream) { (void)cudaStreamDestroy(stream); stream = nullptr; }
        }
    } boot_h2d;

    if (fast_boot_h2d && target_slab_bytes > 0) {
        if (cudaStreamCreateWithFlags(&boot_h2d.stream, cudaStreamNonBlocking) == cudaSuccess &&
            cudaEventCreateWithFlags(&boot_h2d.ev[0], cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&boot_h2d.ev[1], cudaEventDisableTiming) == cudaSuccess &&
            cudaHostAlloc(&boot_h2d.h_slab[0], target_slab_bytes, cudaHostAllocDefault) == cudaSuccess &&
            cudaHostAlloc(&boot_h2d.h_slab[1], target_slab_bytes, cudaHostAllocDefault) == cudaSuccess) {
            boot_h2d.cap = target_slab_bytes;
            boot_h2d.active = true;
        } else {
            (void)cudaGetLastError();
            for (int i = 0; i < 2; ++i) {
                if (boot_h2d.ev[i]) { (void)cudaEventDestroy(boot_h2d.ev[i]); boot_h2d.ev[i] = nullptr; }
                if (boot_h2d.h_slab[i]) { (void)cudaFreeHost(boot_h2d.h_slab[i]); boot_h2d.h_slab[i] = nullptr; }
            }
            if (boot_h2d.stream) { (void)cudaStreamDestroy(boot_h2d.stream); boot_h2d.stream = nullptr; }
        }
    }

    auto flush_boot_slab = [&]() {
        if (!boot_h2d.active || boot_h2d.used == 0 || boot_h2d.gpu_base == nullptr) return;
        const int s = boot_h2d.cur;
        HF_CUDA_CHECK(cudaMemcpyAsync(
            boot_h2d.gpu_base, boot_h2d.h_slab[s], boot_h2d.used,
            cudaMemcpyHostToDevice, boot_h2d.stream));
        HF_CUDA_CHECK(cudaEventRecord(boot_h2d.ev[s], boot_h2d.stream));
        boot_h2d.in_flight[s] = true;
        ++boot_h2d.flushes;

        const int next = s ^ 1;
        if (boot_h2d.in_flight[next]) {
            HF_CUDA_CHECK(cudaEventSynchronize(boot_h2d.ev[next]));
            boot_h2d.in_flight[next] = false;
        }
        boot_h2d.cur = next;
        boot_h2d.used = 0;
        boot_h2d.gpu_base = nullptr;
    };

    std::vector<uint8_t> upload_buf;
    if (!boot_h2d.active) {
        upload_buf.resize(min_slab_bytes);
    }
    size_t resident_bytes = 0;
    int resident_experts = 0;
    size_t cold_bytes = 0;

    auto upload_one_expert = [&](int l, int e) -> bool {
        auto& ld = layers_[size_t(l)];
        auto& ex = ld.exl3_experts[size_t(e)];
        const int FF_l = ld.ff_dim;
        if (resident_bytes + ex.vram_bytes > resident_budget) {
            return false;
        }
        const Exl3ExpertOffsets offs = compute_exl3_expert_offsets(
            ex.w1_trellis_bytes, ex.w2_trellis_bytes, L, FF_l);
        uint8_t* dst_gpu = carve(ex.vram_bytes);
        const size_t aligned_bytes = align256(ex.vram_bytes);

        uint8_t* host_dst = nullptr;
        if (boot_h2d.active) {
            const bool contiguous =
                (boot_h2d.gpu_base != nullptr && dst_gpu == boot_h2d.gpu_base + boot_h2d.used);
            if (boot_h2d.used > 0 && (!contiguous || boot_h2d.used + aligned_bytes > boot_h2d.cap)) {
                flush_boot_slab();
            }
            if (boot_h2d.gpu_base == nullptr) {
                boot_h2d.gpu_base = dst_gpu;
            }
            host_dst = boot_h2d.h_slab[boot_h2d.cur] + boot_h2d.used;
            if (aligned_bytes > ex.vram_bytes) {
                std::memset(host_dst + ex.vram_bytes, 0, aligned_bytes - ex.vram_bytes);
            }
        } else {
            host_dst = upload_buf.data();
        }

        std::memcpy(host_dst + offs.off_w1_t, ex.w1_trellis_raw, ex.w1_trellis_bytes);
        copy_scale_to_f16_host(ex.w1_suh_raw, ex.w1_suh_dtype, size_t(L),
                               reinterpret_cast<half*>(host_dst + offs.off_w1_suh));
        copy_scale_to_f16_host(ex.w1_svh_raw, ex.w1_svh_dtype, size_t(FF_l),
                               reinterpret_cast<half*>(host_dst + offs.off_w1_svh));
        std::memcpy(host_dst + offs.off_w2_t, ex.w2_trellis_raw, ex.w2_trellis_bytes);
        copy_scale_to_f16_host(ex.w2_suh_raw, ex.w2_suh_dtype, size_t(FF_l),
                               reinterpret_cast<half*>(host_dst + offs.off_w2_suh));
        copy_scale_to_f16_host(ex.w2_svh_raw, ex.w2_svh_dtype, size_t(L),
                               reinterpret_cast<half*>(host_dst + offs.off_w2_svh));

        if (boot_h2d.active) {
            boot_h2d.used += aligned_bytes;
        } else {
            HF_CUDA_CHECK(cudaMemcpy(dst_gpu, host_dst, ex.vram_bytes, cudaMemcpyHostToDevice));
        }
        ex.in_vram = true;
        ex.w1_gpu = hf::Exl3Linear{
            reinterpret_cast<const uint16_t*>(dst_gpu + offs.off_w1_t),
            reinterpret_cast<const half*>(dst_gpu + offs.off_w1_suh),
            reinterpret_cast<const half*>(dst_gpu + offs.off_w1_svh),
            L, FF_l, ex.w1_bits
        };
        ex.w2_gpu = hf::Exl3Linear{
            reinterpret_cast<const uint16_t*>(dst_gpu + offs.off_w2_t),
            reinterpret_cast<const half*>(dst_gpu + offs.off_w2_suh),
            reinterpret_cast<const half*>(dst_gpu + offs.off_w2_svh),
            FF_l, L, ex.w2_bits
        };
        if (opdiag_shadow_enabled_) {
            (void)opdiag_shadow_.capture_expert(
                static_cast<uint32_t>(l),
                static_cast<uint32_t>(e),
                reinterpret_cast<const uint16_t*>(host_dst + offs.off_w1_suh),
                reinterpret_cast<const uint16_t*>(host_dst + offs.off_w2_svh),
                const_cast<uint16_t*>(reinterpret_cast<const uint16_t*>(ex.w1_gpu.suh)),
                const_cast<uint16_t*>(reinterpret_cast<const uint16_t*>(ex.w2_gpu.svh)));
        }
        ld.expert_to_slot[size_t(e)] = e;
        ++ld.num_vram_slots;
        resident_bytes += ex.vram_bytes;
        ++resident_experts;
        return true;
    };

    const int trunk_layers =
        (cfg_.num_moe_layers > 0 && num_layers == cfg_.num_moe_layers + 1)
            ? cfg_.num_moe_layers
            : num_layers;

    if (full_vram_exl3_) {
        for (int l = 0; l < num_layers; ++l) {
            for (int e = 0; e < layers_[size_t(l)].num_experts; ++e) {
                (void)upload_one_expert(l, e);
            }
        }
    } else {
        // Trunk-first, hot-sorted partial EXL3 upload:
        //   1) Sort each layer's experts by:
        //      (a) higher bit-width first (pins all 3b/3b super-experts in VRAM!),
        //      (b) ASCENDING router bias (in DeepSeek/Mistral-5 aux-loss-free load balancing,
        //          strongly NEGATIVE router_biases mark the hottest super-experts, while
        //          POSITIVE biases mark the coldest under-selected tail experts!),
        //      (c) expert id ascending.
        //   2) Upload ALL trunk layers (0..trunk_layers-1) round-robin FIRST so trunk stays
        //      100.0% VRAM-resident (100% bit-exact outputs!) whenever trunk fits.
        //   3) Upload the MTP drafter layer (trunk_layers, if present) into remaining VRAM in
        //      hotness order (lossless speculative verification guarantees 0 quality impact!).
        std::vector<std::vector<int>> layer_order(static_cast<size_t>(num_layers));
        for (int l = 0; l < num_layers; ++l) {
            const int E_l = layers_[size_t(l)].num_experts;
            const auto& exs = layers_[size_t(l)].exl3_experts;
            auto& order = layer_order[size_t(l)];
            order.resize(size_t(E_l));
            for (int e = 0; e < E_l; ++e) order[size_t(e)] = e;
            const bool has_bias =
                (router_biases_host != nullptr &&
                 size_t(l) < router_biases_host->size() &&
                 static_cast<int>((*router_biases_host)[size_t(l)].size()) >= E_l);
            const std::vector<float>* biases_ptr = has_bias ? &(*router_biases_host)[size_t(l)] : nullptr;
            std::sort(order.begin(), order.end(), [&exs, biases_ptr](int a, int b) {
                const int bits_a = hf::exl3_k2_from_code(exs[size_t(a)].w1_bits) + hf::exl3_k2_from_code(exs[size_t(a)].w2_bits);
                const int bits_b = hf::exl3_k2_from_code(exs[size_t(b)].w1_bits) + hf::exl3_k2_from_code(exs[size_t(b)].w2_bits);
                if (bits_a != bits_b) return bits_a > bits_b;
                if (biases_ptr != nullptr) {
                    const float ba = (*biases_ptr)[size_t(a)];
                    const float bb = (*biases_ptr)[size_t(b)];
                    if (ba != bb) return ba < bb; // most negative = hottest in aux-loss-free balancing
                }
                return a < b;
            });
        }

        // Phase A: Trunk layers first (round-robin by hotness rank)
        for (int rank = 0; rank < max_num_experts_; ++rank) {
            for (int l = 0; l < trunk_layers; ++l) {
                if (rank >= layers_[size_t(l)].num_experts) continue;
                const int e = layer_order[size_t(l)][size_t(rank)];
                if (!upload_one_expert(l, e)) {
                    cold_bytes += layers_[size_t(l)].exl3_experts[size_t(e)].vram_bytes;
                }
            }
        }
        // Phase B: MTP drafter layer(s) into remaining VRAM (hotness order)
        for (int l = trunk_layers; l < num_layers; ++l) {
            for (int e : layer_order[size_t(l)]) {
                if (!upload_one_expert(l, e)) {
                    cold_bytes += layers_[size_t(l)].exl3_experts[size_t(e)].vram_bytes;
                }
            }
        }
    }

    if (boot_h2d.active) {
        flush_boot_slab();
        HF_CUDA_CHECK(cudaStreamSynchronize(boot_h2d.stream));
        boot_h2d.in_flight[0] = false;
        boot_h2d.in_flight[1] = false;
        std::printf(
            "[NemoChonkMoE] Fast-boot async pinned H2D: %d experts in %zu chunks (2x %.1f MiB pinned slab, 0 extra VRAM)\n",
            resident_experts, boot_h2d.flushes,
            double(boot_h2d.cap) / (1024.0 * 1024.0));
    }

    exl3_experts_rel_end_ = v_off;
    if (opdiag_shadow_enabled_) {
        // Also capture RAM-cached (non-VRAM) expert base scales so cold staging stays 0-ULP consistent.
        std::vector<uint16_t> tmp_suh1(static_cast<size_t>(L));
        std::vector<uint16_t> tmp_svh2(static_cast<size_t>(L));
        for (int l = 0; l < num_layers; ++l) {
            const auto& ld = layers_[size_t(l)];
            for (int e = 0; e < ld.num_experts; ++e) {
                const auto& ex = ld.exl3_experts[size_t(e)];
                if (ex.in_vram || ex.w1_suh_raw == nullptr || ex.w2_svh_raw == nullptr) continue;
                copy_scale_to_f16_host(ex.w1_suh_raw, ex.w1_suh_dtype, size_t(L),
                                       reinterpret_cast<half*>(tmp_suh1.data()));
                copy_scale_to_f16_host(ex.w2_svh_raw, ex.w2_svh_dtype, size_t(L),
                                       reinterpret_cast<half*>(tmp_svh2.data()));
                (void)opdiag_shadow_.capture_expert(
                    static_cast<uint32_t>(l),
                    static_cast<uint32_t>(e),
                    tmp_suh1.data(),
                    tmp_svh2.data(),
                    nullptr,
                    nullptr);
            }
        }
        opdiag_shadow_.finalize_capture();
        std::printf(
            "[NemoChonkMoE][OPDiag] Captured immutable base shadow: %zu/%zu experts, L=%d, base=%.3f MiB (0.0 MiB extra VRAM)\n",
            opdiag_shadow_.captured_experts(),
            opdiag_shadow_.total_experts(),
            L,
            double(opdiag_shadow_.base_shadow_bytes()) / (1024.0 * 1024.0));
    }
    int trunk_resident = 0;
    int trunk_total = 0;
    trunk_full_vram_exl3_ = true;
    for (int l = 0; l < trunk_layers; ++l) {
        trunk_resident += layers_[size_t(l)].num_vram_slots;
        trunk_total += layers_[size_t(l)].num_experts;
        if (layers_[size_t(l)].num_vram_slots < layers_[size_t(l)].num_experts) {
            trunk_full_vram_exl3_ = false;
        }
    }
    int mtp_resident = 0;
    int mtp_total = 0;
    for (int l = trunk_layers; l < num_layers; ++l) {
        mtp_resident += layers_[size_t(l)].num_vram_slots;
        mtp_total += layers_[size_t(l)].num_experts;
    }

    // Upload GPU-indexed EXL3 expert table [num_layers, max_num_experts_] (nullptr entries denote cold/unused)
    {
        std::vector<Exl3MoeExpertDev> h_table(size_t(num_layers) * size_t(max_num_experts_));
        for (int l = 0; l < num_layers; ++l) {
            const int E_l = layers_[size_t(l)].num_experts;
            for (int e = 0; e < E_l; ++e) {
                const auto& ex = layers_[size_t(l)].exl3_experts[size_t(e)];
                auto& dev = h_table[size_t(l) * size_t(max_num_experts_) + size_t(e)];
                if (ex.in_vram) {
                    dev.w1_trellis = ex.w1_gpu.trellis;
                    dev.w1_suh     = ex.w1_gpu.suh;
                    dev.w1_svh     = ex.w1_gpu.svh;
                    dev.w2_trellis = ex.w2_gpu.trellis;
                    dev.w2_suh     = ex.w2_gpu.suh;
                    dev.w2_svh     = ex.w2_gpu.svh;
                    dev.w1_bits    = ex.w1_bits;
                    dev.w2_bits    = ex.w2_bits;
                    layers_[size_t(l)].exl3_w1_bits_mask |= hf::exl3_bits_mask_bit(ex.w1_bits);
                    layers_[size_t(l)].exl3_w2_bits_mask |= hf::exl3_bits_mask_bit(ex.w2_bits);
                }
            }
        }
        HF_CUDA_CHECK(cudaMemcpy(
            d_exl3_expert_table_, h_table.data(),
            h_table.size() * sizeof(Exl3MoeExpertDev), cudaMemcpyHostToDevice));
    }

    exl3_counts_.assign(size_t(max_num_experts_), 0);
    exl3_offsets_.assign(size_t(max_num_experts_), 0);
    exl3_cursors_.assign(size_t(max_num_experts_), 0);

    // Minimal async routing D2H + batched index H2D + device residency table for PSR
    HF_CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_route_done_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_route_copy_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_exl3_tok_h2d_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaHostAlloc(&h_topk_ids_, exl3_max_pairs_ * sizeof(int32_t), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_topk_w_,   exl3_max_pairs_ * sizeof(float),   cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_exl3_tok_idx_, exl3_max_pairs_ * sizeof(int32_t), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_exl3_tok_w_,   exl3_max_pairs_ * sizeof(float),   cudaHostAllocDefault));

    HF_CUDA_CHECK(cudaMalloc(&d_expert_to_slot_, size_t(num_layers) * size_t(max_num_experts_) * sizeof(int32_t)));
    std::vector<int32_t> h_e2s(size_t(num_layers) * size_t(max_num_experts_), -1);
    for (int l = 0; l < num_layers; ++l) {
        std::memcpy(h_e2s.data() + size_t(l) * size_t(max_num_experts_),
                    layers_[size_t(l)].expert_to_slot.data(),
                    size_t(layers_[size_t(l)].num_experts) * sizeof(int32_t));
    }
    HF_CUDA_CHECK(cudaMemcpy(d_expert_to_slot_, h_e2s.data(),
                             h_e2s.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMalloc(&d_psr_reranks_, sizeof(uint64_t)));
    HF_CUDA_CHECK(cudaMemset(d_psr_reranks_, 0, sizeof(uint64_t)));
    exl3_w2_done_cap_ = std::max(1, L >> 7);
    {
        const size_t done_bytes = size_t(exl3_w2_done_cap_) * size_t(EXL3_W2_DONE_STRIDE) * sizeof(uint32_t);
        HF_CUDA_CHECK(cudaMalloc(&d_exl3_w2_done_, done_bytes));
        HF_CUDA_CHECK(cudaMemset(d_exl3_w2_done_, 0, done_bytes));
    }

    exl3_mode_ = true;
    {
        bool grouped_pf = true;
        if (const char* env = hf::env::get("NEFON_EXL3_PREFILL_GROUPED"); env && env[0]) {
            grouped_pf = (env[0] != '0' && env[0] != 'n' && env[0] != 'N' && env[0] != 'f' && env[0] != 'F');
        }
        exl3_prefill_grouped_ = grouped_pf;
        int wmma_pf = 1;
        if (const char* env = hf::env::get("NEFON_EXL3_PREFILL_WMMA"); env && env[0]) {
            if (env[0] == '0' || env[0] == 'n' || env[0] == 'N' || env[0] == 'f' || env[0] == 'F') wmma_pf = 0;
            else if (env[0] == '2') wmma_pf = 2;
            else wmma_pf = 1;
        }
        exl3_prefill_wmma_mode_ = wmma_pf;
        exl3_prefill_fused_w1w2_ = parse_bool_env("NEFON_EXL3_MOE_FUSED_W1W2", false);
        exl3_prefill_atomic_y_   = parse_bool_env("NEFON_EXL3_MOE_ATOMIC_Y", false);
        exl3_prefill_nt_         = parse_bool_env("NEFON_EXL3_MOE_PF_NT", false);
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
        constexpr bool kGfx11MoEFastDefault = true;
#else
        constexpr bool kGfx11MoEFastDefault = false;
#endif
        exl3_moe_twobucket_      = parse_bool_env_dual("NEFON_EXL3_MOE_TWOBUCKET", "NEFON_MOE_TWOBUCKET", kGfx11MoEFastDefault);
        exl3_moe_2b_vara_        = parse_bool_env("NEFON_EXL3_MOE_2B_VARA", kGfx11MoEFastDefault);
        exl3_moe_w2_red_10w_     = parse_bool_env("NEFON_EXL3_MOE_W2_RED_10W", false);
        exl3_moe_w2_fused_sk_    = parse_bool_env_dual("NEFON_EXL3_MOE_W2_FUSED_SK", "NEFON_MOE_W2_FUSED_SK", kGfx11MoEFastDefault);
        exl3_moe_w2_a1_lds_      = parse_bool_env("NEFON_EXL3_MOE_W2_A1_LDS", true);
        exl3_moe_w2_xpref_       = parse_bool_env("NEFON_EXL3_MOE_W2_X_PREFETCH", kGfx11MoEFastDefault);
        exl3_moe_w2_2n_m1_       = parse_bool_env("NEFON_EXL3_W2_2N_M1", true);
        exl3_moe_w2_2n_mb_       = parse_bool_env("NEFON_EXL3_W2_2N_MB", true);
    }

    stats_.vram_bytes = v_off;
    stats_.ram_bytes = cold_bytes;
    stats_.nvme_bytes = total_exl3_bytes;
    stats_.total_experts = total_experts_all;
    stats_.vram_slots = resident_experts;
    stats_.ram_experts = total_experts_all - resident_experts;

    if (exl3_prefill_grouped_ && exl3_prefill_wmma_mode_ != 0 && max_m_route_ >= 512) {
        const size_t tp_max = size_t(max_m_route_) * size_t(std::max(1, K));
        const bool pf_fused_eligible =
            exl3_prefill_fused_w1w2_ && (L == 768) && ((max_ff_dim_ & 127) == 0) &&
            (max_num_experts_ <= EXL3_PREFILL_LDS_MAX_E);
        size_t need_pf_1pass = 0;
        if (pf_fused_eligible) {
            const size_t mt_max = std::min(tp_max, size_t(max_num_experts_) + (tp_max >> 5));
            const size_t plan_bytes =
                align256(sizeof(int32_t))
                + 3ULL * align256(mt_max * sizeof(int32_t))
                + align256(mt_max * size_t(EXL3_PF_FUSED_TILE_M) * sizeof(int32_t))
                + align256(3ULL * sizeof(int32_t))
                + 2ULL * align256(mt_max * sizeof(int32_t));
            if (exl3_prefill_atomic_y_) {
                need_pf_1pass = plan_bytes;
            } else {
                need_pf_1pass = plan_bytes
                    + align256(tp_max * sizeof(int32_t))
                    + align256(tp_max * size_t(L) * sizeof(float));
            }
        } else {
            const size_t mt_max = std::min(tp_max, size_t(max_num_experts_) + (tp_max >> 6));
            need_pf_1pass =
                align256(sizeof(int32_t))
                + 3ULL * align256(mt_max * sizeof(int32_t))
                + align256(mt_max * size_t(EXL3_PF_TILE_M) * sizeof(int32_t))
                + align256(3ULL * sizeof(int32_t))
                + 3ULL * align256(mt_max * sizeof(int32_t))
                + align256(tp_max * size_t(max_ff_dim_) * sizeof(half))
                + align256(tp_max * size_t(L) * sizeof(float));
            // The dispatcher falls back to bounded tile groups before it splits M, and those need far
            // less than the untiled layout. Mirror its choice (same group caps, same order).
            const int tiled_mode = nc_exl3_env_pf_tiled_mode();
            const bool mall_cap_on = nc_exl3_env_moe_mall_cap();
            const int cap = nc_exl3_env_pf_max_grp_pairs_for_ff(max_ff_dim_);
            const bool tiled_ok = (tiled_mode == 1) || (tiled_mode < 0 && max_m_route_ >= 2048) ||
                                  (mall_cap_on && tiled_mode != 0);
            if ((exl3_ws_bytes_ < need_pf_1pass || (mall_cap_on && tp_max > size_t(cap))) && tiled_ok) {
                const bool tm128 = nc_exl3_env_pf_tm128() && max_m_route_ >= 1024 &&
                                   (L & 127) == 0 && (max_ff_dim_ & 127) == 0;
                const int tile_m = tm128 ? EXL3_PF_TILE_M_128 : EXL3_PF_TILE_M;
                const size_t partial_bytes = (tm128 && nc_exl3_env_pf_partials_f16()) ? sizeof(half) : sizeof(float);
                for (const int gp_cap : {cap, std::min(cap, 4096), std::min(cap, 3072)}) {
                    if (tp_max <= size_t(gp_cap)) continue;
                    need_pf_1pass = nc_exl3_tiled_ws_bytes(
                        tp_max, max_num_experts_, L, max_ff_dim_, tile_m, 1, size_t(gp_cap), partial_bytes);
                    if (exl3_ws_bytes_ >= need_pf_1pass) {
                        std::printf(
                            "[NemoChonkMoE] Prefill workspace %.1f MiB >= %.1f MiB: 1-pass M=%d WMMA MoE in tiled groups (cap=%d%s, %s partials)\n",
                            double(exl3_ws_bytes_) / (1024.0 * 1024.0),
                            double(need_pf_1pass) / (1024.0 * 1024.0),
                            max_m_route_, gp_cap, mall_cap_on ? " MALL-pinned" : "",
                            (partial_bytes == sizeof(half)) ? "FP16" : "FP32");
                        break;
                    }
                }
            }
        }
        if (exl3_ws_bytes_ < need_pf_1pass) {
            std::printf(
                "[NemoChonkMoE] Prefill workspace %.1f MiB < %.1f MiB needed for 1-pass M=%d %s MoE (will use balanced multi-pass sub-batches; bump ext_exl3_ws for 1-pass)\n",
                double(exl3_ws_bytes_) / (1024.0 * 1024.0),
                double(need_pf_1pass) / (1024.0 * 1024.0),
                max_m_route_,
                pf_fused_eligible ? (exl3_prefill_atomic_y_ ? "fused-W1W2-atomic" : "fused-W1W2") : "WMMA");
        }
    }
    if (exl3_reclaimed_scratch_bytes_ > 0) {
        std::printf(
            "[NemoChonkMoE] Full-VRAM EXL3 reclaimed %.2f MiB dead cold-staging scratch\n",
            double(exl3_reclaimed_scratch_bytes_) / (1024.0 * 1024.0));
    }

    const double avg_bpw = (total_ff_weight_sum > 0)
        ? (0.5 * double(total_bits_weighted_sum) / double(total_ff_weight_sum))
        : 0.0;
    if (mtp_total > 0) {
        std::printf(
            "[NemoChonkMoE] Ready (EXL3-v5 mixed-BPW avg=%.2f bpw, %s): total=%.2f GiB | VRAM=%.2f GiB (%d/%d experts, %.1f%% | trunk=%d/%d %.1f%%, mtp=%d/%d %.1f%%)\n",
            avg_bpw,
            full_vram_exl3_ ? "100% VRAM resident" : (trunk_full_vram_exl3_ ? "100% trunk VRAM + partial MTP" : "VRAM + cold staging"),
            double(total_exl3_bytes) / (1024.0 * 1024.0 * 1024.0),
            double(v_off) / (1024.0 * 1024.0 * 1024.0),
            resident_experts, total_experts_all,
            100.0 * double(resident_experts) / double(std::max(1, total_experts_all)),
            trunk_resident, trunk_total,
            100.0 * double(trunk_resident) / double(std::max(1, trunk_total)),
            mtp_resident, mtp_total,
            100.0 * double(mtp_resident) / double(std::max(1, mtp_total)));
    } else {
        std::printf(
            "[NemoChonkMoE] Ready (EXL3-v5 mixed-BPW avg=%.2f bpw, %s): total=%.2f GiB | VRAM=%.2f GiB (%d/%d experts, %.1f%%)\n",
            avg_bpw,
            full_vram_exl3_ ? "100% VRAM resident" : "VRAM + cold staging",
            double(total_exl3_bytes) / (1024.0 * 1024.0 * 1024.0),
            double(v_off) / (1024.0 * 1024.0 * 1024.0),
            resident_experts, total_experts_all,
            100.0 * double(resident_experts) / double(std::max(1, total_experts_all)));
    }
    if (narrowed_layers > 0 && uniform_base_exl3_bytes > total_exl3_bytes) {
        std::printf(
            "[NemoChonkMoE] Per-layer dead-neuron narrowing active: %d/%d layers narrowed | saved %.1f MiB VRAM vs uniform FF=%d\n",
            narrowed_layers, num_layers,
            double(uniform_base_exl3_bytes - total_exl3_bytes) / (1024.0 * 1024.0),
            base_FF);
    }
}

bool NemoChonkMoePool::export_exl3_mslot_meta(
    const void* arena_base,
    uint64_t arena_capacity,
    const void* moe_vram_base,
    size_t moe_vram_bytes,
    const void* ext_exl3_ws,
    mslot::MslotMoeMeta& out) const
{
    out = {};
    if (!is_mslot_eligible_exl3() || arena_base == nullptr || moe_vram_base == nullptr ||
        stats_.total_experts <= 0 || stats_.vram_slots <= 0 || stats_.ram_experts < 0 ||
        stats_.vram_slots + stats_.ram_experts != stats_.total_experts ||
        (full_vram_exl3_ && stats_.ram_experts != 0)) {
        return false;
    }
    const uintptr_t ab = reinterpret_cast<uintptr_t>(arena_base);
    const uintptr_t mb = reinterpret_cast<uintptr_t>(moe_vram_base);
    if (mb < ab || uint64_t(mb - ab) > arena_capacity ||
        uint64_t(moe_vram_bytes) > arena_capacity - uint64_t(mb - ab)) {
        return false;
    }
    if (exl3_experts_rel_start_ > exl3_experts_rel_end_ ||
        exl3_experts_rel_end_ > moe_vram_bytes) {
        return false;
    }
    auto rel_moe = [&](const void* p, uint64_t& dst) -> bool {
        if (p == nullptr) { dst = 0; return true; }
        const uintptr_t pu = reinterpret_cast<uintptr_t>(p);
        if (pu < mb || uint64_t(pu - mb) >= uint64_t(moe_vram_bytes)) return false;
        dst = static_cast<uint64_t>(pu - mb);
        return true;
    };
    const uint64_t experts_abs_start = static_cast<uint64_t>(mb - ab) + exl3_experts_rel_start_;
    const uint64_t experts_abs_end   = static_cast<uint64_t>(mb - ab) + exl3_experts_rel_end_;
    auto rel_expert_arena = [&](const void* p, size_t min_bytes, uint64_t& dst) -> bool {
        if (p == nullptr) return false;
        const uintptr_t pu = reinterpret_cast<uintptr_t>(p);
        if (pu < ab) return false;
        const uint64_t off = static_cast<uint64_t>(pu - ab);
        if (off < experts_abs_start || off > experts_abs_end ||
            min_bytes > experts_abs_end - off) {
            return false;
        }
        dst = off;
        return true;
    };

    out.present = 1u;
    out.exl3_mode = 1u;
    out.full_vram_exl3 = full_vram_exl3_ ? 1u : 0u;
    out.trunk_full_vram_exl3 = trunk_full_vram_exl3_ ? 1u : 0u;
    out.has_ext_ws = (ext_exl3_ws != nullptr && d_exl3_ws_ == ext_exl3_ws) ? 1u : 0u;
    out.has_x_rot = (d_exl3_x_rot_ != nullptr) ? 1u : 0u;
    out.has_cold_scratch = (d_exl3_x_f16_ != nullptr) ? 1u : 0u;
    out.num_layers = static_cast<int32_t>(layers_.size());
    out.max_num_experts = max_num_experts_;
    out.max_ff_dim = max_ff_dim_;
    out.exl3_max_m_slot = exl3_max_m_slot_;
    out.exl3_max_expert_bytes = exl3_max_expert_bytes_;
    out.exl3_max_pairs = exl3_max_pairs_;
    out.exl3_ws_bytes = exl3_ws_bytes_;
    out.exl3_reclaimed_scratch_bytes = exl3_reclaimed_scratch_bytes_;
    out.experts_rel_start = exl3_experts_rel_start_;
    out.experts_rel_end = exl3_experts_rel_end_;
    if (!rel_moe(d_exl3_expert_table_, out.rel_expert_table) ||
        !rel_moe(d_exl3_x_rot_, out.rel_x_rot) ||
        !rel_moe(d_exl3_a1_rot_, out.rel_a1_rot) ||
        !rel_moe(d_exl3_x_f16_, out.rel_x_f16) ||
        !rel_moe(d_exl3_h1_f32_, out.rel_h1_f32) ||
        !rel_moe(d_exl3_a1_f16_, out.rel_a1_f16) ||
        !rel_moe(d_exl3_y_f32_, out.rel_y_f32) ||
        !rel_moe(d_exl3_tok_idx_, out.rel_tok_idx) ||
        !rel_moe(d_exl3_tok_w_, out.rel_tok_w) ||
        (!out.has_ext_ws && !rel_moe(d_exl3_ws_, out.rel_ws))) {
        out = {};
        return false;
    }
    out.stats_vram_bytes = stats_.vram_bytes;
    out.stats_ram_bytes = stats_.ram_bytes;
    out.stats_nvme_bytes = stats_.nvme_bytes;
    out.stats_total_experts = stats_.total_experts;
    out.stats_vram_slots = stats_.vram_slots;
    out.stats_ram_experts = stats_.ram_experts;
    out.pref_grouped = exl3_prefill_grouped_ ? 1u : 0u;
    out.pref_wmma_mode = exl3_prefill_wmma_mode_;
    out.pref_fused_w1w2 = exl3_prefill_fused_w1w2_ ? 1u : 0u;
    out.pref_atomic_y = exl3_prefill_atomic_y_ ? 1u : 0u;
    out.pref_nt = exl3_prefill_nt_ ? 1u : 0u;
    out.moe_twobucket = exl3_moe_twobucket_ ? 1u : 0u;
    out.moe_2b_vara = exl3_moe_2b_vara_ ? 1u : 0u;
    out.moe_w2_red_10w = exl3_moe_w2_red_10w_ ? 1u : 0u;
    out.moe_w2_fused_sk = exl3_moe_w2_fused_sk_ ? 1u : 0u;
    out.moe_w2_a1_lds = exl3_moe_w2_a1_lds_ ? 1u : 0u;
    out.moe_w2_xpref = exl3_moe_w2_xpref_ ? 1u : 0u;
    out.moe_w2_2n_m1 = exl3_moe_w2_2n_m1_ ? 1u : 0u;
    out.moe_w2_2n_mb = exl3_moe_w2_2n_mb_ ? 1u : 0u;

    const int L = cfg_.moe_latent_dim;
    out.layers.resize(layers_.size());
    for (size_t l = 0; l < layers_.size(); ++l) {
        const auto& ld = layers_[l];
        auto& lm = out.layers[l];
        lm.layer_idx = ld.layer_idx;
        lm.num_experts = ld.num_experts;
        lm.ff_dim = ld.ff_dim;
        lm.num_vram_slots = ld.num_vram_slots;
        lm.exl3_w1_bits_mask = ld.exl3_w1_bits_mask;
        lm.exl3_w2_bits_mask = ld.exl3_w2_bits_mask;
        lm.expert_to_slot = ld.expert_to_slot;
        lm.experts.resize(ld.exl3_experts.size());
        for (size_t e = 0; e < ld.exl3_experts.size(); ++e) {
            const auto& ex = ld.exl3_experts[e];
            auto& em = lm.experts[e];
            // Only MTP drafter experts may be cold; a cold trunk expert is never serialized.
            const bool cold_mtp_ok = trunk_full_vram_exl3_ && cfg_.num_moe_layers > 0 &&
                                     static_cast<int>(l) >= cfg_.num_moe_layers;
            if (!ex.in_vram && !cold_mtp_ok) { out = {}; return false; }
            em.w1_bits = ex.w1_bits;
            em.w2_bits = ex.w2_bits;
            em.w1_trellis_bytes = ex.w1_trellis_bytes;
            em.w2_trellis_bytes = ex.w2_trellis_bytes;
            em.vram_bytes = ex.vram_bytes;
            em.in_vram = ex.in_vram ? 1u : 0u;
            if (!ex.in_vram) continue; // cold MTP expert: metadata only, offsets stay 0
            if (!rel_expert_arena(ex.w1_gpu.trellis, ex.w1_trellis_bytes, em.off_w1_t) ||
                !rel_expert_arena(ex.w1_gpu.suh, size_t(L) * sizeof(half), em.off_w1_suh) ||
                !rel_expert_arena(ex.w1_gpu.svh, size_t(ld.ff_dim) * sizeof(half), em.off_w1_svh) ||
                !rel_expert_arena(ex.w2_gpu.trellis, ex.w2_trellis_bytes, em.off_w2_t) ||
                !rel_expert_arena(ex.w2_gpu.suh, size_t(ld.ff_dim) * sizeof(half), em.off_w2_suh) ||
                !rel_expert_arena(ex.w2_gpu.svh, size_t(L) * sizeof(half), em.off_w2_svh)) {
                out = {};
                return false;
            }
        }
    }
    return true;
}

bool NemoChonkMoePool::init_exl3_from_mslot(
    const NemoChonkConfig& cfg,
    void* arena_base,
    uint64_t arena_capacity,
    void* moe_vram_base,
    size_t moe_vram_bytes,
    int cpu_threads,
    int max_m_route,
    const std::string& hot_file,
    void* ext_exl3_ws,
    size_t ext_exl3_ws_bytes,
    const mslot::MslotMoeMeta& meta,
    std::string* err_out)
{
    auto fail = [&](const char* msg) -> bool {
        if (err_out) *err_out = msg;
        release();
        return false;
    };
    const bool keep_opdiag = opdiag_shadow_enabled_;
    release();
    opdiag_shadow_enabled_ = keep_opdiag || parse_bool_env("NEFON_OPDIAG_SHADOW", false);
    const bool strict_full = meta.full_vram_exl3 && meta.stats_ram_experts == 0 &&
                             meta.stats_vram_slots == meta.stats_total_experts;
    const bool cold_mtp = !meta.full_vram_exl3 && meta.trunk_full_vram_exl3 &&
                          meta.stats_ram_experts > 0 && meta.stats_vram_slots > 0 &&
                          meta.stats_vram_slots <= meta.stats_total_experts &&
                          meta.stats_ram_experts == meta.stats_total_experts - meta.stats_vram_slots;
    if (!meta.present || !meta.exl3_mode || meta.stats_total_experts <= 0 ||
        (!strict_full && !cold_mtp)) {
        return fail("mslot_moe_not_trunk_full_vram_exl3");
    }
    if (cold_mtp) {
        // A warm hit has no host copy of the cold MTP experts, so they can never be staged. That is
        // only safe when the engine goes on to call enable_exl3_resident_only(); it skips that call
        // when NEFON_NEMOCHONK_PSR_STRICT_ZERO is off. Fail closed (Safetensors boot) in that case.
        const char* sz = hf::env::get("NEFON_NEMOCHONK_PSR_STRICT_ZERO");
        if (sz != nullptr && (sz[0] == '0' || sz[0] == 'n' || sz[0] == 'N' || sz[0] == 'f' || sz[0] == 'F')) {
            return fail("mslot_moe_cold_mtp_needs_resident_only");
        }
        if (cfg.num_moe_layers <= 0 || cfg.moe_top_k <= 0) {
            return fail("mslot_moe_cold_mtp_invalid_cfg");
        }
    }
    if (arena_base == nullptr || moe_vram_base == nullptr || meta.num_layers <= 0 ||
        meta.max_num_experts <= 0 || meta.max_ff_dim <= 0 ||
        static_cast<size_t>(meta.num_layers) != meta.layers.size()) {
        return fail("mslot_moe_invalid_dims");
    }
    const uintptr_t ab = reinterpret_cast<uintptr_t>(arena_base);
    const uintptr_t mb = reinterpret_cast<uintptr_t>(moe_vram_base);
    if (mb < ab || uint64_t(mb - ab) > arena_capacity ||
        uint64_t(moe_vram_bytes) > arena_capacity - uint64_t(mb - ab)) {
        return fail("mslot_moe_vram_out_of_arena");
    }
    if (meta.experts_rel_start > meta.experts_rel_end ||
        meta.experts_rel_end > moe_vram_bytes ||
        meta.stats_vram_bytes > moe_vram_bytes) {
        return fail("mslot_moe_experts_span_out_of_bounds");
    }
    if (meta.has_ext_ws && (ext_exl3_ws == nullptr || ext_exl3_ws_bytes < meta.exl3_ws_bytes)) {
        return fail("mslot_moe_ext_ws_mismatch");
    }
    const int L = cfg.moe_latent_dim;
    if (L <= 0 || (L & 127) != 0) {
        return fail("mslot_moe_invalid_latent_dim");
    }
    auto check_moe_off = [&](uint64_t rel, size_t need_bytes) -> uint8_t* {
        if (rel > moe_vram_bytes || need_bytes > moe_vram_bytes - rel) return nullptr;
        return static_cast<uint8_t*>(moe_vram_base) + rel;
    };
    const uint64_t experts_abs_start = static_cast<uint64_t>(mb - ab) + meta.experts_rel_start;
    const uint64_t experts_abs_end   = static_cast<uint64_t>(mb - ab) + meta.experts_rel_end;
    auto check_expert_off = [&](uint64_t off, size_t need_bytes) -> uint8_t* {
        if (off < experts_abs_start || off > experts_abs_end ||
            need_bytes > experts_abs_end - off) {
            return nullptr;
        }
        return static_cast<uint8_t*>(arena_base) + off;
    };

    const size_t table_bytes = align256(size_t(meta.num_layers) * size_t(meta.max_num_experts) * sizeof(Exl3MoeExpertDev));
    uint8_t* p_table = check_moe_off(meta.rel_expert_table, table_bytes);
    uint8_t* p_a1_rot = check_moe_off(meta.rel_a1_rot, 256);
    uint8_t* p_tok_idx = check_moe_off(meta.rel_tok_idx, size_t(meta.exl3_max_pairs) * sizeof(int32_t));
    uint8_t* p_tok_w = check_moe_off(meta.rel_tok_w, size_t(meta.exl3_max_pairs) * sizeof(float));
    uint8_t* p_x_rot = meta.has_x_rot ? check_moe_off(meta.rel_x_rot, 256) : nullptr;
    uint8_t* p_ws = meta.has_ext_ws
        ? static_cast<uint8_t*>(ext_exl3_ws)
        : check_moe_off(meta.rel_ws, static_cast<size_t>(meta.exl3_ws_bytes));
    if (!p_table || !p_a1_rot || !p_tok_idx || !p_tok_w || (meta.has_x_rot && !p_x_rot) || !p_ws) {
        return fail("mslot_moe_scratch_ptr_out_of_bounds");
    }
    // Partial-VRAM pools also carve per-expert scratch (used by the non-GPU-routed paths).
    uint8_t* p_x_f16 = nullptr;
    uint8_t* p_h1_f32 = nullptr;
    uint8_t* p_a1_f16 = nullptr;
    uint8_t* p_y_f32 = nullptr;
    if (meta.has_cold_scratch) {
        if (meta.exl3_max_m_slot <= 0) return fail("mslot_moe_scratch_ptr_out_of_bounds");
        const size_t m_slot = static_cast<size_t>(meta.exl3_max_m_slot);
        p_x_f16  = check_moe_off(meta.rel_x_f16,  m_slot * size_t(L) * sizeof(half));
        p_h1_f32 = check_moe_off(meta.rel_h1_f32, m_slot * size_t(meta.max_ff_dim) * sizeof(float));
        p_a1_f16 = check_moe_off(meta.rel_a1_f16, m_slot * size_t(meta.max_ff_dim) * sizeof(half));
        p_y_f32  = check_moe_off(meta.rel_y_f32,  m_slot * size_t(L) * sizeof(float));
        if (!p_x_f16 || !p_h1_f32 || !p_a1_f16 || !p_y_f32) {
            return fail("mslot_moe_scratch_ptr_out_of_bounds");
        }
    }

    // Validate all layers and experts and rebuild GPU pointer table with NEW arena_base!
    cfg_ = cfg;
    if (cudaGetDevice(&device_id_) != cudaSuccess) {
        (void)cudaGetLastError();
        device_id_ = 0;
    }
    const int hw_threads = std::max(1, int(std::thread::hardware_concurrency()));
    cpu_threads_ = (cpu_threads > 0) ? cpu_threads : std::clamp(hw_threads / 2, 4, 16);
    hot_file_ = hot_file;
    hot_half_life_ = 48.0f;
    if (const char* hl_env = hf::env::get("NEFON_NEMOCHONK_XC_HALF"); hl_env && hl_env[0] != '\0') {
        const float v = std::strtof(hl_env, nullptr);
        if (std::isfinite(v) && v >= 1.0f && v <= 10000.0f) hot_half_life_ = v;
    }
    hot_fast_inc_ = 1.0f;
    hot_aged_tokens_ = 0;
    next_hot_save_toks_ = 500;
    max_m_route_ = std::max(64, max_m_route);
    max_batch_pairs_ = std::max(2048, max_m_route_);
    max_num_experts_ = meta.max_num_experts;
    max_ff_dim_ = meta.max_ff_dim;
    exl3_max_m_slot_ = meta.exl3_max_m_slot;
    exl3_max_expert_bytes_ = meta.exl3_max_expert_bytes;
    exl3_max_pairs_ = meta.exl3_max_pairs;
    exl3_ws_bytes_ = meta.exl3_ws_bytes;
    exl3_reclaimed_scratch_bytes_ = meta.exl3_reclaimed_scratch_bytes;
    exl3_experts_rel_start_ = static_cast<size_t>(meta.experts_rel_start);
    exl3_experts_rel_end_ = static_cast<size_t>(meta.experts_rel_end);

    layers_.resize(static_cast<size_t>(meta.num_layers));
    std::vector<Exl3MoeExpertDev> h_table(size_t(meta.num_layers) * size_t(max_num_experts_));
    std::vector<int32_t> h_e2s(size_t(meta.num_layers) * size_t(max_num_experts_), -1);
    int total_e_check = 0;
    int total_res_check = 0;
    int total_cold_check = 0;

    for (int l = 0; l < meta.num_layers; ++l) {
        const auto& lm = meta.layers[static_cast<size_t>(l)];
        if (lm.num_experts <= 0 || lm.num_experts > max_num_experts_ ||
            lm.ff_dim <= 0 || (lm.ff_dim & 127) != 0 ||
            lm.expert_to_slot.size() != static_cast<size_t>(lm.num_experts) ||
            lm.experts.size() != static_cast<size_t>(lm.num_experts)) {
            return fail("mslot_moe_layer_meta_invalid");
        }
        auto& ld = layers_[static_cast<size_t>(l)];
        ld.layer_idx = lm.layer_idx;
        ld.checkpoint_layer_idx = l;
        for (const auto& blk : cfg_.blocks) {
            if (blk.ffn_type == FfnType::Moe && blk.moe_ordinal == l && blk.mixer_sublayer_idx >= 0) {
                ld.checkpoint_layer_idx = blk.mixer_sublayer_idx;
                break;
            }
        }
        ld.num_experts = lm.num_experts;
        ld.ff_dim = lm.ff_dim;
        ld.num_vram_slots = lm.num_vram_slots;
        ld.expert_to_slot = lm.expert_to_slot;
        ld.exl3_w1_bits_mask = 0;
        ld.exl3_w2_bits_mask = 0;
        ld.exl3_experts.resize(static_cast<size_t>(lm.num_experts));
        int layer_cold = 0;

        for (int e = 0; e < lm.num_experts; ++e) {
            const auto& em = lm.experts[static_cast<size_t>(e)];
            if ((!em.in_vram && !(cold_mtp && l >= cfg.num_moe_layers)) ||
                !hf::exl3_is_valid_k_code(em.w1_bits) ||
                !hf::exl3_is_valid_k_code(em.w2_bits)) {
                return fail("mslot_moe_expert_meta_invalid");
            }
            if (!em.in_vram) {
                // Cold MTP expert: no device or host weights. Its table entry stays nullptr and its
                // residency slot -1, so PSR never routes to it.
                auto& cold = ld.exl3_experts[static_cast<size_t>(e)];
                cold.w1_bits = em.w1_bits;
                cold.w2_bits = em.w2_bits;
                cold.w1_trellis_bytes = em.w1_trellis_bytes;
                cold.w2_trellis_bytes = em.w2_trellis_bytes;
                cold.vram_bytes = em.vram_bytes;
                cold.in_vram = false;
                cold.w1_gpu = {};
                cold.w2_gpu = {};
                ld.expert_to_slot[static_cast<size_t>(e)] = -1;
                ++layer_cold;
                ++total_e_check;
                ++total_cold_check;
                continue;
            }
            uint8_t* w1_t   = check_expert_off(em.off_w1_t, em.w1_trellis_bytes);
            uint8_t* w1_suh = check_expert_off(em.off_w1_suh, size_t(L) * sizeof(half));
            uint8_t* w1_svh = check_expert_off(em.off_w1_svh, size_t(lm.ff_dim) * sizeof(half));
            uint8_t* w2_t   = check_expert_off(em.off_w2_t, em.w2_trellis_bytes);
            uint8_t* w2_suh = check_expert_off(em.off_w2_suh, size_t(lm.ff_dim) * sizeof(half));
            uint8_t* w2_svh = check_expert_off(em.off_w2_svh, size_t(L) * sizeof(half));
            if (!w1_t || !w1_suh || !w1_svh || !w2_t || !w2_suh || !w2_svh) {
                return fail("mslot_moe_expert_ptr_out_of_bounds");
            }
            auto& ex = ld.exl3_experts[static_cast<size_t>(e)];
            ex.w1_bits = em.w1_bits;
            ex.w2_bits = em.w2_bits;
            ex.w1_trellis_bytes = em.w1_trellis_bytes;
            ex.w2_trellis_bytes = em.w2_trellis_bytes;
            ex.vram_bytes = em.vram_bytes;
            ex.in_vram = true;
            ex.w1_gpu = hf::Exl3Linear{
                reinterpret_cast<const uint16_t*>(w1_t),
                reinterpret_cast<const half*>(w1_suh),
                reinterpret_cast<const half*>(w1_svh),
                L, lm.ff_dim, em.w1_bits
            };
            ex.w2_gpu = hf::Exl3Linear{
                reinterpret_cast<const uint16_t*>(w2_t),
                reinterpret_cast<const half*>(w2_suh),
                reinterpret_cast<const half*>(w2_svh),
                lm.ff_dim, L, em.w2_bits
            };
            auto& dev = h_table[size_t(l) * size_t(max_num_experts_) + size_t(e)];
            dev.w1_trellis = ex.w1_gpu.trellis;
            dev.w1_suh     = ex.w1_gpu.suh;
            dev.w1_svh     = ex.w1_gpu.svh;
            dev.w2_trellis = ex.w2_gpu.trellis;
            dev.w2_suh     = ex.w2_gpu.suh;
            dev.w2_svh     = ex.w2_gpu.svh;
            dev.w1_bits    = ex.w1_bits;
            dev.w2_bits    = ex.w2_bits;
            ld.exl3_w1_bits_mask |= hf::exl3_bits_mask_bit(ex.w1_bits);
            ld.exl3_w2_bits_mask |= hf::exl3_bits_mask_bit(ex.w2_bits);
            ++total_e_check;
            ++total_res_check;
        }
        // enable_exl3_resident_only() needs >= top_k resident experts per layer.
        if (cold_mtp && (lm.num_vram_slots != lm.num_experts - layer_cold ||
                         lm.num_vram_slots < cfg.moe_top_k)) {
            return fail("mslot_moe_cold_mtp_residency_invalid");
        }
        std::memcpy(h_e2s.data() + size_t(l) * size_t(max_num_experts_),
                    ld.expert_to_slot.data(),
                    size_t(lm.num_experts) * sizeof(int32_t));
    }
    if (total_e_check != meta.stats_total_experts || total_res_check != meta.stats_vram_slots ||
        total_cold_check != meta.stats_ram_experts) {
        return fail("mslot_moe_expert_count_mismatch");
    }

    d_exl3_expert_table_ = reinterpret_cast<Exl3MoeExpertDev*>(p_table);
    d_exl3_x_rot_ = reinterpret_cast<half*>(p_x_rot);
    d_exl3_a1_rot_ = reinterpret_cast<half*>(p_a1_rot);
    d_exl3_x_f16_ = reinterpret_cast<half*>(p_x_f16);
    d_exl3_h1_f32_ = reinterpret_cast<float*>(p_h1_f32);
    d_exl3_a1_f16_ = reinterpret_cast<half*>(p_a1_f16);
    d_exl3_y_f32_ = reinterpret_cast<float*>(p_y_f32);
    d_exl3_tok_idx_ = reinterpret_cast<int32_t*>(p_tok_idx);
    d_exl3_tok_w_ = reinterpret_cast<float*>(p_tok_w);
    d_exl3_ws_ = p_ws;
    d_exl3_stage_ = nullptr;

    // Upload relocated device pointer table (independent of old hipMalloc/cudaMalloc virtual base!).
    HF_CUDA_CHECK(cudaMemcpy(
        d_exl3_expert_table_, h_table.data(),
        h_table.size() * sizeof(Exl3MoeExpertDev), cudaMemcpyHostToDevice));

    exl3_counts_.assign(size_t(max_num_experts_), 0);
    exl3_offsets_.assign(size_t(max_num_experts_), 0);
    exl3_cursors_.assign(size_t(max_num_experts_), 0);

    HF_CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_route_done_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_route_copy_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_exl3_tok_h2d_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaHostAlloc(&h_topk_ids_, exl3_max_pairs_ * sizeof(int32_t), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_topk_w_,   exl3_max_pairs_ * sizeof(float),   cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_exl3_tok_idx_, exl3_max_pairs_ * sizeof(int32_t), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_exl3_tok_w_,   exl3_max_pairs_ * sizeof(float),   cudaHostAllocDefault));

    HF_CUDA_CHECK(cudaMalloc(&d_expert_to_slot_, size_t(meta.num_layers) * size_t(max_num_experts_) * sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMemcpy(d_expert_to_slot_, h_e2s.data(),
                             h_e2s.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMalloc(&d_psr_reranks_, sizeof(uint64_t)));
    HF_CUDA_CHECK(cudaMemset(d_psr_reranks_, 0, sizeof(uint64_t)));
    exl3_w2_done_cap_ = std::max(1, L >> 7);
    {
        const size_t done_bytes = size_t(exl3_w2_done_cap_) * size_t(EXL3_W2_DONE_STRIDE) * sizeof(uint32_t);
        HF_CUDA_CHECK(cudaMalloc(&d_exl3_w2_done_, done_bytes));
        HF_CUDA_CHECK(cudaMemset(d_exl3_w2_done_, 0, done_bytes));
    }

    full_vram_exl3_ = strict_full;
    trunk_full_vram_exl3_ = true;
    exl3_resident_only_ = false; // the engine turns this on via enable_exl3_resident_only()
    exl3_mode_ = true;

    // Re-read runtime kernel dispatch toggles so A/B kernel flips work on warm .mslot hits.
    {
        bool grouped_pf = true;
        if (const char* env = hf::env::get("NEFON_EXL3_PREFILL_GROUPED"); env && env[0]) {
            grouped_pf = (env[0] != '0' && env[0] != 'n' && env[0] != 'N' && env[0] != 'f' && env[0] != 'F');
        }
        exl3_prefill_grouped_ = grouped_pf;
        int wmma_pf = 1;
        if (const char* env = hf::env::get("NEFON_EXL3_PREFILL_WMMA"); env && env[0]) {
            if (env[0] == '0' || env[0] == 'n' || env[0] == 'N' || env[0] == 'f' || env[0] == 'F') wmma_pf = 0;
            else if (env[0] == '2') wmma_pf = 2;
            else wmma_pf = 1;
        }
        exl3_prefill_wmma_mode_ = wmma_pf;
        exl3_prefill_fused_w1w2_ = parse_bool_env("NEFON_EXL3_MOE_FUSED_W1W2", false);
        exl3_prefill_atomic_y_   = parse_bool_env("NEFON_EXL3_MOE_ATOMIC_Y", false);
        exl3_prefill_nt_         = parse_bool_env("NEFON_EXL3_MOE_PF_NT", false);
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
        constexpr bool kGfx11MoEFastDefault = true;
#else
        constexpr bool kGfx11MoEFastDefault = false;
#endif
        exl3_moe_twobucket_      = parse_bool_env_dual("NEFON_EXL3_MOE_TWOBUCKET", "NEFON_MOE_TWOBUCKET", kGfx11MoEFastDefault);
        exl3_moe_2b_vara_        = parse_bool_env("NEFON_EXL3_MOE_2B_VARA", kGfx11MoEFastDefault);
        exl3_moe_w2_red_10w_     = parse_bool_env("NEFON_EXL3_MOE_W2_RED_10W", false);
        exl3_moe_w2_fused_sk_    = parse_bool_env_dual("NEFON_EXL3_MOE_W2_FUSED_SK", "NEFON_MOE_W2_FUSED_SK", kGfx11MoEFastDefault);
        exl3_moe_w2_a1_lds_      = parse_bool_env("NEFON_EXL3_MOE_W2_A1_LDS", true);
        exl3_moe_w2_xpref_       = parse_bool_env("NEFON_EXL3_MOE_W2_X_PREFETCH", kGfx11MoEFastDefault);
        exl3_moe_w2_2n_m1_       = parse_bool_env("NEFON_EXL3_W2_2N_M1", true);
        exl3_moe_w2_2n_mb_       = parse_bool_env("NEFON_EXL3_W2_2N_MB", true);
    }

    stats_.vram_bytes = static_cast<size_t>(meta.stats_vram_bytes);
    stats_.ram_bytes = static_cast<size_t>(meta.stats_ram_bytes);
    stats_.nvme_bytes = static_cast<size_t>(meta.stats_nvme_bytes);
    stats_.total_experts = meta.stats_total_experts;
    stats_.vram_slots = meta.stats_vram_slots;
    stats_.ram_experts = total_cold_check;
    if (opdiag_shadow_enabled_) {
        capture_opdiag_shadow_from_device();
    }
    return true;
}

void NemoChonkMoePool::capture_opdiag_shadow_from_device(bool include_ff) {
    if (!exl3_mode_ || layers_.empty() || cfg_.moe_latent_dim <= 0) {
        return;
    }
    const int L = cfg_.moe_latent_dim;
    std::vector<uint32_t> e_per_layer(layers_.size(), 0u);
    size_t max_e = 0;
    for (size_t l = 0; l < layers_.size(); ++l) {
        e_per_layer[l] = static_cast<uint32_t>(layers_[l].num_experts);
        max_e = std::max(max_e, layers_[l].exl3_experts.size());
    }
    opdiag_shadow_.configure(e_per_layer, static_cast<uint32_t>(L));
    std::vector<uint16_t> tmp_suh1(static_cast<size_t>(L));
    std::vector<uint16_t> tmp_svh2(static_cast<size_t>(L));
    const size_t vec_bytes = static_cast<size_t>(L) * sizeof(uint16_t);
    const size_t max_vecs = max_e * 2ULL;
    const size_t max_packed_bytes = max_vecs * vec_bytes;

    // Batched per-layer GPU gather + 1 bulk async D2H copy (20,224 sync D2H -> ~num_layers bulk D2H).
    // Temporary pinned host + tiny device buffers are freed immediately on return (0 persistent VRAM).
    const bool fast_d2h = parse_bool_env("NEFON_OPDIAG_FAST_D2H", true);
    struct OpDiagBatchD2HCtx {
        cudaStream_t stream = nullptr;
        const uint16_t** h_ptrs = nullptr;
        const uint16_t** d_ptrs = nullptr;
        uint16_t* d_packed = nullptr;
        uint16_t* h_packed = nullptr;
        bool gather_ok = false;
        bool pinned_ok = false;
        ~OpDiagBatchD2HCtx() {
            if (stream) { (void)cudaStreamSynchronize(stream); }
            if (d_packed) { (void)cudaFree(d_packed); d_packed = nullptr; }
            if (d_ptrs) { (void)cudaFree(d_ptrs); d_ptrs = nullptr; }
            if (h_packed) { (void)cudaFreeHost(h_packed); h_packed = nullptr; }
            if (h_ptrs) { (void)cudaFreeHost(h_ptrs); h_ptrs = nullptr; }
            if (stream) { (void)cudaStreamDestroy(stream); stream = nullptr; }
        }
    } d2h;

    if (fast_d2h && max_vecs > 0 && max_packed_bytes > 0) {
        if (cudaStreamCreateWithFlags(&d2h.stream, cudaStreamNonBlocking) == cudaSuccess &&
            cudaHostAlloc(&d2h.h_packed, max_packed_bytes, cudaHostAllocDefault) == cudaSuccess) {
            d2h.pinned_ok = true;
            const size_t ptr_bytes = max_vecs * sizeof(const uint16_t*);
            if (cudaHostAlloc(&d2h.h_ptrs, ptr_bytes, cudaHostAllocDefault) == cudaSuccess &&
                cudaMalloc(&d2h.d_ptrs, ptr_bytes) == cudaSuccess &&
                cudaMalloc(&d2h.d_packed, max_packed_bytes) == cudaSuccess) {
                d2h.gather_ok = true;
            } else {
                (void)cudaGetLastError();
                if (d2h.d_packed) { (void)cudaFree(d2h.d_packed); d2h.d_packed = nullptr; }
                if (d2h.d_ptrs) { (void)cudaFree(d2h.d_ptrs); d2h.d_ptrs = nullptr; }
                if (d2h.h_ptrs) { (void)cudaFreeHost(d2h.h_ptrs); d2h.h_ptrs = nullptr; }
            }
        } else {
            (void)cudaGetLastError();
            if (d2h.h_packed) { (void)cudaFreeHost(d2h.h_packed); d2h.h_packed = nullptr; }
            if (d2h.stream) { (void)cudaStreamDestroy(d2h.stream); d2h.stream = nullptr; }
        }
    }

    std::vector<size_t> vram_e_idx;
    vram_e_idx.reserve(max_e);
    size_t d2h_chunks = 0;
    size_t vram_captured = 0;
    for (size_t l = 0; l < layers_.size(); ++l) {
        const auto& ld = layers_[l];
        vram_e_idx.clear();
        for (size_t e = 0; e < ld.exl3_experts.size(); ++e) {
            const auto& ex = ld.exl3_experts[e];
            if (ex.in_vram && ex.w1_gpu.suh != nullptr && ex.w2_gpu.svh != nullptr) {
                vram_e_idx.push_back(e);
            } else if (!ex.in_vram && ex.w1_suh_raw != nullptr && ex.w2_svh_raw != nullptr) {
                copy_scale_to_f16_host(ex.w1_suh_raw, ex.w1_suh_dtype, size_t(L),
                                       reinterpret_cast<half*>(tmp_suh1.data()));
                copy_scale_to_f16_host(ex.w2_svh_raw, ex.w2_svh_dtype, size_t(L),
                                       reinterpret_cast<half*>(tmp_svh2.data()));
                (void)opdiag_shadow_.capture_expert(
                    static_cast<uint32_t>(l),
                    static_cast<uint32_t>(e),
                    tmp_suh1.data(),
                    tmp_svh2.data(),
                    nullptr,
                    nullptr);
            }
        }
        const size_t n_vram = vram_e_idx.size();
        if (n_vram == 0) continue;
        vram_captured += n_vram;
        if (d2h.gather_ok) {
            for (size_t k = 0; k < n_vram; ++k) {
                const auto& ex = ld.exl3_experts[vram_e_idx[k]];
                d2h.h_ptrs[k * 2 + 0] = reinterpret_cast<const uint16_t*>(ex.w1_gpu.suh);
                d2h.h_ptrs[k * 2 + 1] = reinterpret_cast<const uint16_t*>(ex.w2_gpu.svh);
            }
            const size_t n_vecs = n_vram * 2ULL;
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d2h.d_ptrs, d2h.h_ptrs, n_vecs * sizeof(const uint16_t*),
                cudaMemcpyHostToDevice, d2h.stream));
            nc_exl3_gather_u16_vecs_kernel<<<static_cast<unsigned int>(n_vecs), 256, 0, d2h.stream>>>(
                d2h.d_ptrs, d2h.d_packed, L);
            HF_CUDA_CHECK(cudaPeekAtLastError());
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d2h.h_packed, d2h.d_packed, n_vecs * vec_bytes,
                cudaMemcpyDeviceToHost, d2h.stream));
            HF_CUDA_CHECK(cudaStreamSynchronize(d2h.stream));
            ++d2h_chunks;
            for (size_t k = 0; k < n_vram; ++k) {
                const size_t e = vram_e_idx[k];
                const auto& ex = ld.exl3_experts[e];
                const uint16_t* p_suh1 = d2h.h_packed + (k * 2 + 0) * static_cast<size_t>(L);
                const uint16_t* p_svh2 = d2h.h_packed + (k * 2 + 1) * static_cast<size_t>(L);
                (void)opdiag_shadow_.capture_expert(
                    static_cast<uint32_t>(l),
                    static_cast<uint32_t>(e),
                    p_suh1,
                    p_svh2,
                    const_cast<uint16_t*>(reinterpret_cast<const uint16_t*>(ex.w1_gpu.suh)),
                    const_cast<uint16_t*>(reinterpret_cast<const uint16_t*>(ex.w2_gpu.svh)));
            }
        } else if (d2h.pinned_ok) {
            for (size_t k = 0; k < n_vram; ++k) {
                const auto& ex = ld.exl3_experts[vram_e_idx[k]];
                uint16_t* p_suh1 = d2h.h_packed + (k * 2 + 0) * static_cast<size_t>(L);
                uint16_t* p_svh2 = d2h.h_packed + (k * 2 + 1) * static_cast<size_t>(L);
                HF_CUDA_CHECK(cudaMemcpyAsync(p_suh1, ex.w1_gpu.suh, vec_bytes, cudaMemcpyDeviceToHost, d2h.stream));
                HF_CUDA_CHECK(cudaMemcpyAsync(p_svh2, ex.w2_gpu.svh, vec_bytes, cudaMemcpyDeviceToHost, d2h.stream));
            }
            HF_CUDA_CHECK(cudaStreamSynchronize(d2h.stream));
            ++d2h_chunks;
            for (size_t k = 0; k < n_vram; ++k) {
                const size_t e = vram_e_idx[k];
                const auto& ex = ld.exl3_experts[e];
                const uint16_t* p_suh1 = d2h.h_packed + (k * 2 + 0) * static_cast<size_t>(L);
                const uint16_t* p_svh2 = d2h.h_packed + (k * 2 + 1) * static_cast<size_t>(L);
                (void)opdiag_shadow_.capture_expert(
                    static_cast<uint32_t>(l),
                    static_cast<uint32_t>(e),
                    p_suh1,
                    p_svh2,
                    const_cast<uint16_t*>(reinterpret_cast<const uint16_t*>(ex.w1_gpu.suh)),
                    const_cast<uint16_t*>(reinterpret_cast<const uint16_t*>(ex.w2_gpu.svh)));
            }
        } else {
            for (size_t e : vram_e_idx) {
                const auto& ex = ld.exl3_experts[e];
                HF_CUDA_CHECK(cudaMemcpy(tmp_suh1.data(), ex.w1_gpu.suh, vec_bytes, cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(tmp_svh2.data(), ex.w2_gpu.svh, vec_bytes, cudaMemcpyDeviceToHost));
                (void)opdiag_shadow_.capture_expert(
                    static_cast<uint32_t>(l),
                    static_cast<uint32_t>(e),
                    tmp_suh1.data(),
                    tmp_svh2.data(),
                    const_cast<uint16_t*>(reinterpret_cast<const uint16_t*>(ex.w1_gpu.suh)),
                    const_cast<uint16_t*>(reinterpret_cast<const uint16_t*>(ex.w2_gpu.svh)));
            }
        }
    }
    if (d2h.gather_ok && vram_captured > 0) {
        std::printf(
            "[NemoChonkMoE][OPDiag] Fast batched D2H shadow capture: %zu experts in %zu bulk layer syncs (vs %zu sync D2H, 0 persistent VRAM)\n",
            vram_captured, d2h_chunks, vram_captured * size_t(2));
    } else if (d2h.pinned_ok && vram_captured > 0) {
        std::printf(
            "[NemoChonkMoE][OPDiag] Async pinned D2H shadow capture: %zu experts in %zu layer syncs (vs %zu sync D2H, 0 persistent VRAM)\n",
            vram_captured, d2h_chunks, vram_captured * size_t(2));
    }
    opdiag_shadow_.finalize_capture();
    if (include_ff) {
        capture_opdiag_ff_shadow_from_device();
    }
}

void NemoChonkMoePool::capture_opdiag_ff_shadow_from_device() {
    if (!exl3_mode_ || layers_.empty() || !opdiag_shadow_.ready()) {
        return;
    }
    std::vector<uint32_t> ff_per_layer(layers_.size(), 0u);
    size_t max_ff = 0;
    size_t max_e = 0;
    for (size_t l = 0; l < layers_.size(); ++l) {
        const int ff_l = (layers_[l].ff_dim > 0) ? layers_[l].ff_dim : cfg_.moe_expert_hidden_dim;
        if (ff_l <= 0) return;
        ff_per_layer[l] = static_cast<uint32_t>(ff_l);
        max_ff = std::max(max_ff, static_cast<size_t>(ff_l));
        max_e = std::max(max_e, layers_[l].exl3_experts.size());
    }
    if (!opdiag_shadow_.configure_ff_shadow(ff_per_layer)) {
        return;
    }
    std::vector<uint16_t> tmp_svh1(max_ff);
    std::vector<uint16_t> tmp_suh2(max_ff);
    const size_t max_vecs = max_e * 2ULL;
    const size_t max_packed_bytes = max_vecs * max_ff * sizeof(uint16_t);

    // Batched per-layer GPU gather + 1 bulk async D2H copy (20,224 sync D2H -> ~num_layers bulk D2H).
    const bool fast_d2h = parse_bool_env("NEFON_OPDIAG_FAST_D2H", true);
    struct OpDiagBatchD2HCtx {
        cudaStream_t stream = nullptr;
        const uint16_t** h_ptrs = nullptr;
        const uint16_t** d_ptrs = nullptr;
        uint16_t* d_packed = nullptr;
        uint16_t* h_packed = nullptr;
        bool gather_ok = false;
        bool pinned_ok = false;
        ~OpDiagBatchD2HCtx() {
            if (stream) { (void)cudaStreamSynchronize(stream); }
            if (d_packed) { (void)cudaFree(d_packed); d_packed = nullptr; }
            if (d_ptrs) { (void)cudaFree(d_ptrs); d_ptrs = nullptr; }
            if (h_packed) { (void)cudaFreeHost(h_packed); h_packed = nullptr; }
            if (h_ptrs) { (void)cudaFreeHost(h_ptrs); h_ptrs = nullptr; }
            if (stream) { (void)cudaStreamDestroy(stream); stream = nullptr; }
        }
    } d2h;

    if (fast_d2h && max_vecs > 0 && max_packed_bytes > 0) {
        if (cudaStreamCreateWithFlags(&d2h.stream, cudaStreamNonBlocking) == cudaSuccess &&
            cudaHostAlloc(&d2h.h_packed, max_packed_bytes, cudaHostAllocDefault) == cudaSuccess) {
            d2h.pinned_ok = true;
            const size_t ptr_bytes = max_vecs * sizeof(const uint16_t*);
            if (cudaHostAlloc(&d2h.h_ptrs, ptr_bytes, cudaHostAllocDefault) == cudaSuccess &&
                cudaMalloc(&d2h.d_ptrs, ptr_bytes) == cudaSuccess &&
                cudaMalloc(&d2h.d_packed, max_packed_bytes) == cudaSuccess) {
                d2h.gather_ok = true;
            } else {
                (void)cudaGetLastError();
                if (d2h.d_packed) { (void)cudaFree(d2h.d_packed); d2h.d_packed = nullptr; }
                if (d2h.d_ptrs) { (void)cudaFree(d2h.d_ptrs); d2h.d_ptrs = nullptr; }
                if (d2h.h_ptrs) { (void)cudaFreeHost(d2h.h_ptrs); d2h.h_ptrs = nullptr; }
            }
        } else {
            (void)cudaGetLastError();
            if (d2h.h_packed) { (void)cudaFreeHost(d2h.h_packed); d2h.h_packed = nullptr; }
            if (d2h.stream) { (void)cudaStreamDestroy(d2h.stream); d2h.stream = nullptr; }
        }
    }

    std::vector<size_t> vram_e_idx;
    vram_e_idx.reserve(max_e);
    size_t d2h_chunks = 0;
    size_t vram_captured = 0;
    for (size_t l = 0; l < layers_.size(); ++l) {
        const auto& ld = layers_[l];
        const size_t ff_l = static_cast<size_t>(ff_per_layer[l]);
        const size_t vec_bytes = ff_l * sizeof(uint16_t);
        vram_e_idx.clear();
        for (size_t e = 0; e < ld.exl3_experts.size(); ++e) {
            const auto& ex = ld.exl3_experts[e];
            if (ex.in_vram && ex.w1_gpu.svh != nullptr && ex.w2_gpu.suh != nullptr) {
                vram_e_idx.push_back(e);
            } else if (!ex.in_vram && ex.w1_svh_raw != nullptr && ex.w2_suh_raw != nullptr) {
                copy_scale_to_f16_host(ex.w1_svh_raw, ex.w1_svh_dtype, ff_l,
                                       reinterpret_cast<half*>(tmp_svh1.data()));
                copy_scale_to_f16_host(ex.w2_suh_raw, ex.w2_suh_dtype, ff_l,
                                       reinterpret_cast<half*>(tmp_suh2.data()));
                (void)opdiag_shadow_.capture_expert_ff(
                    static_cast<uint32_t>(l),
                    static_cast<uint32_t>(e),
                    tmp_svh1.data(),
                    tmp_suh2.data(),
                    nullptr,
                    nullptr);
            }
        }
        const size_t n_vram = vram_e_idx.size();
        if (n_vram == 0) continue;
        vram_captured += n_vram;
        if (d2h.gather_ok) {
            for (size_t k = 0; k < n_vram; ++k) {
                const auto& ex = ld.exl3_experts[vram_e_idx[k]];
                d2h.h_ptrs[k * 2 + 0] = reinterpret_cast<const uint16_t*>(ex.w1_gpu.svh);
                d2h.h_ptrs[k * 2 + 1] = reinterpret_cast<const uint16_t*>(ex.w2_gpu.suh);
            }
            const size_t n_vecs = n_vram * 2ULL;
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d2h.d_ptrs, d2h.h_ptrs, n_vecs * sizeof(const uint16_t*),
                cudaMemcpyHostToDevice, d2h.stream));
            nc_exl3_gather_u16_vecs_kernel<<<static_cast<unsigned int>(n_vecs), 256, 0, d2h.stream>>>(
                d2h.d_ptrs, d2h.d_packed, static_cast<int>(ff_l));
            HF_CUDA_CHECK(cudaPeekAtLastError());
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d2h.h_packed, d2h.d_packed, n_vecs * vec_bytes,
                cudaMemcpyDeviceToHost, d2h.stream));
            HF_CUDA_CHECK(cudaStreamSynchronize(d2h.stream));
            ++d2h_chunks;
            for (size_t k = 0; k < n_vram; ++k) {
                const size_t e = vram_e_idx[k];
                const auto& ex = ld.exl3_experts[e];
                const uint16_t* p_svh1 = d2h.h_packed + (k * 2 + 0) * ff_l;
                const uint16_t* p_suh2 = d2h.h_packed + (k * 2 + 1) * ff_l;
                (void)opdiag_shadow_.capture_expert_ff(
                    static_cast<uint32_t>(l),
                    static_cast<uint32_t>(e),
                    p_svh1,
                    p_suh2,
                    const_cast<uint16_t*>(reinterpret_cast<const uint16_t*>(ex.w1_gpu.svh)),
                    const_cast<uint16_t*>(reinterpret_cast<const uint16_t*>(ex.w2_gpu.suh)));
            }
        } else if (d2h.pinned_ok) {
            for (size_t k = 0; k < n_vram; ++k) {
                const auto& ex = ld.exl3_experts[vram_e_idx[k]];
                uint16_t* p_svh1 = d2h.h_packed + (k * 2 + 0) * ff_l;
                uint16_t* p_suh2 = d2h.h_packed + (k * 2 + 1) * ff_l;
                HF_CUDA_CHECK(cudaMemcpyAsync(p_svh1, ex.w1_gpu.svh, vec_bytes, cudaMemcpyDeviceToHost, d2h.stream));
                HF_CUDA_CHECK(cudaMemcpyAsync(p_suh2, ex.w2_gpu.suh, vec_bytes, cudaMemcpyDeviceToHost, d2h.stream));
            }
            HF_CUDA_CHECK(cudaStreamSynchronize(d2h.stream));
            ++d2h_chunks;
            for (size_t k = 0; k < n_vram; ++k) {
                const size_t e = vram_e_idx[k];
                const auto& ex = ld.exl3_experts[e];
                const uint16_t* p_svh1 = d2h.h_packed + (k * 2 + 0) * ff_l;
                const uint16_t* p_suh2 = d2h.h_packed + (k * 2 + 1) * ff_l;
                (void)opdiag_shadow_.capture_expert_ff(
                    static_cast<uint32_t>(l),
                    static_cast<uint32_t>(e),
                    p_svh1,
                    p_suh2,
                    const_cast<uint16_t*>(reinterpret_cast<const uint16_t*>(ex.w1_gpu.svh)),
                    const_cast<uint16_t*>(reinterpret_cast<const uint16_t*>(ex.w2_gpu.suh)));
            }
        } else {
            for (size_t e : vram_e_idx) {
                const auto& ex = ld.exl3_experts[e];
                HF_CUDA_CHECK(cudaMemcpy(tmp_svh1.data(), ex.w1_gpu.svh, vec_bytes, cudaMemcpyDeviceToHost));
                HF_CUDA_CHECK(cudaMemcpy(tmp_suh2.data(), ex.w2_gpu.suh, vec_bytes, cudaMemcpyDeviceToHost));
                (void)opdiag_shadow_.capture_expert_ff(
                    static_cast<uint32_t>(l),
                    static_cast<uint32_t>(e),
                    tmp_svh1.data(),
                    tmp_suh2.data(),
                    const_cast<uint16_t*>(reinterpret_cast<const uint16_t*>(ex.w1_gpu.svh)),
                    const_cast<uint16_t*>(reinterpret_cast<const uint16_t*>(ex.w2_gpu.suh)));
            }
        }
    }
    if (d2h.gather_ok && vram_captured > 0) {
        std::printf(
            "[NemoChonkMoE][OPDiag] Fast batched FF D2H shadow capture: %zu experts in %zu bulk layer syncs (vs %zu sync D2H, 0 persistent VRAM)\n",
            vram_captured, d2h_chunks, vram_captured * size_t(2));
    } else if (d2h.pinned_ok && vram_captured > 0) {
        std::printf(
            "[NemoChonkMoE][OPDiag] Async pinned FF D2H shadow capture: %zu experts in %zu layer syncs (vs %zu sync D2H, 0 persistent VRAM)\n",
            vram_captured, d2h_chunks, vram_captured * size_t(2));
    }
    opdiag_shadow_.finalize_ff_capture();
}

std::unordered_map<uint32_t, uint32_t> NemoChonkMoePool::build_opdiag_sublayer_map() const {
    std::unordered_map<uint32_t, uint32_t> map;
    map.reserve(layers_.size() * 2 + 4);
    for (size_t l = 0; l < layers_.size(); ++l) {
        const int ckpt_l = (layers_[l].checkpoint_layer_idx >= 0)
            ? layers_[l].checkpoint_layer_idx
            : static_cast<int>(l);
        map[static_cast<uint32_t>(ckpt_l)] = static_cast<uint32_t>(l);
    }
    return map;
}

bool NemoChonkMoePool::flush_opdiag_uploads(
    const std::vector<OpDiagShadowState::UploadItem>& uploads,
    const OpDiagShadowState::PendingDirtyUpdate& pending,
    cudaStream_t stream,
    std::string* err)
{
    std::vector<size_t> issued_indices;
    issued_indices.reserve(uploads.size());
    for (size_t i = 0; i < uploads.size(); ++i) {
        const auto& item = uploads[i];
        if (item.dev_dst == nullptr) {
            continue; // RAM-cached expert: updated in ram_scale_overrides_ on commit
        }
        if (cudaMemcpyAsync(item.dev_dst, item.host_src, item.bytes,
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            (void)cudaGetLastError();
            if (err) *err = "opdiag: cudaMemcpyAsync failed during scale upload";
            if (!issued_indices.empty()) {
                // Fence already-issued H2D copies so a later retry cannot overwrite
                // in-flight pinned staging; fall back to stream sync if event record fails.
                if (cudaEventRecord(ev_opdiag_h2d_, stream) == cudaSuccess) {
                    opdiag_h2d_recorded_ = true;
                } else {
                    (void)cudaGetLastError();
                    (void)cudaStreamSynchronize(stream);
                }
            }
            // Marks dirty for retry; boot fails closed on error.
            for (size_t idx : issued_indices) {
                opdiag_shadow_.mark_item_dirty(
                    uploads[idx].layer_idx, uploads[idx].expert_idx, uploads[idx].kind);
            }
            return false;
        }
        issued_indices.push_back(i);
    }
    if (!issued_indices.empty()) {
        if (cudaEventRecord(ev_opdiag_h2d_, stream) != cudaSuccess) {
            (void)cudaGetLastError();
            (void)cudaStreamSynchronize(stream);
            if (err) *err = "opdiag: cudaEventRecord failed after scale upload";
            // Marks dirty for retry; boot fails closed on error.
            for (size_t idx : issued_indices) {
                opdiag_shadow_.mark_item_dirty(
                    uploads[idx].layer_idx, uploads[idx].expert_idx, uploads[idx].kind);
            }
            return false;
        }
        opdiag_h2d_recorded_ = true;
    }
    opdiag_shadow_.commit_dirty_update(pending);
    return true;
}

bool NemoChonkMoePool::recompute_and_apply_opdiag_slots(
    const std::array<OpDiagDeltaActiveSlot, kMaxOpDiagSlots>& slots,
    float clamp_limit,
    cudaStream_t stream,
    std::string* err)
{
    if (!opdiag_shadow_enabled_ || !exl3_mode_ || !opdiag_shadow_.ready()) {
        if (err) *err = "opdiag: shadow state is not ready";
        return false;
    }
    if (opdiag_h2d_recorded_ && ev_opdiag_h2d_ != nullptr) {
        if (cudaEventSynchronize(ev_opdiag_h2d_) != cudaSuccess) {
            (void)cudaGetLastError();
            if (err) *err = "opdiag: cudaEventSynchronize failed";
            return false;
        }
        opdiag_h2d_recorded_ = false;
    }
    const auto sub_map = build_opdiag_sublayer_map();
    size_t need_elems = 0;
    if (!opdiag_shadow_.estimate_delta_upload_elems(slots, &sub_map, need_elems, false, err)) {
        return false;
    }
    if (!ensure_opdiag_pinned_stage(need_elems)) {
        if (err) *err = "opdiag: failed to allocate pinned staging buffer";
        return false;
    }
    if (need_elems > 0 && ev_opdiag_h2d_ == nullptr) {
        if (cudaEventCreateWithFlags(&ev_opdiag_h2d_, cudaEventDisableTiming) != cudaSuccess) {
            (void)cudaGetLastError();
            if (err) *err = "opdiag: failed to create H2D sync event";
            return false;
        }
    }
    std::vector<OpDiagShadowState::UploadItem> uploads;
    OpDiagShadowState::PendingDirtyUpdate pending;
    if (!opdiag_shadow_.recompose_delta_slots(
            slots, clamp_limit, &sub_map, uploads,
            h_opdiag_stage_, h_opdiag_stage_elems_, false, err, &pending)) {
        return false;
    }
    return flush_opdiag_uploads(uploads, pending, stream, err);
}

bool NemoChonkMoePool::ensure_opdiag_pinned_stage(size_t need_elems) noexcept {
    if (need_elems == 0) {
        return true;
    }
    if (h_opdiag_stage_ != nullptr && h_opdiag_stage_elems_ >= need_elems) {
        return true;
    }
    if (opdiag_h2d_recorded_ && ev_opdiag_h2d_ != nullptr) {
        if (cudaEventSynchronize(ev_opdiag_h2d_) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        opdiag_h2d_recorded_ = false;
    }
    if (h_opdiag_stage_ != nullptr) {
        (void)cudaFreeHost(h_opdiag_stage_);
        h_opdiag_stage_ = nullptr;
        h_opdiag_stage_elems_ = 0;
    }
    uint16_t* new_ptr = nullptr;
    if (cudaHostAlloc(&new_ptr, need_elems * sizeof(uint16_t), cudaHostAllocDefault) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    h_opdiag_stage_ = new_ptr;
    h_opdiag_stage_elems_ = need_elems;
    return true;
}

void NemoChonkMoePool::set_opdiag_shadow_enabled(bool on) {
    if (!on) {
        // Restore any modified GPU scales back to immutable base BEFORE clearing the shadow.
        if (opdiag_shadow_enabled_ && exl3_mode_ && opdiag_shadow_.ready() &&
            opdiag_shadow_.dirty_vector_count() > 0) {
            bool restored = reset_opdiag_to_base(nullptr);
            if (!restored) {
                std::vector<OpDiagShadowState::UploadItem> uploads;
                OpDiagShadowState::PendingDirtyUpdate pending;
                if (opdiag_shadow_.build_reset_to_base(uploads, nullptr, 0, false, &pending)) {
                    bool all_ok = true;
                    for (const auto& item : uploads) {
                        if (item.dev_dst == nullptr) continue;
                        if (cudaMemcpy(item.dev_dst, item.host_src, item.bytes,
                                       cudaMemcpyHostToDevice) != cudaSuccess) {
                            (void)cudaGetLastError();
                            all_ok = false;
                        }
                    }
                    if (all_ok) {
                        opdiag_shadow_.commit_dirty_update(pending);
                    }
                }
            }
        }
        opdiag_shadow_enabled_ = false;
        if (opdiag_h2d_recorded_ && ev_opdiag_h2d_ != nullptr) {
            (void)cudaEventSynchronize(ev_opdiag_h2d_);
            opdiag_h2d_recorded_ = false;
        }
        if (ev_opdiag_h2d_ != nullptr) {
            (void)cudaEventDestroy(ev_opdiag_h2d_);
            ev_opdiag_h2d_ = nullptr;
        }
        if (h_opdiag_stage_ != nullptr) {
            (void)cudaFreeHost(h_opdiag_stage_);
            h_opdiag_stage_ = nullptr;
            h_opdiag_stage_elems_ = 0;
        }
        opdiag_shadow_.clear();
        for (auto& d : opdiag_slot_deltas_) d.reset();
        opdiag_slot_scales_.fill(0.0f);
        for (auto& p : opdiag_slot_paths_) p.clear();
        opdiag_clamp_limit_ = kDefaultOpDiagDeltaClamp;
        opdiag_swap_count_ = 0;
        return;
    }
    opdiag_shadow_enabled_ = true;
    if (exl3_mode_ && !opdiag_shadow_.ready() && !layers_.empty()) {
        capture_opdiag_shadow_from_device();
    }
}

bool NemoChonkMoePool::opdiag_shadow_ready() const noexcept {
    return opdiag_shadow_.ready();
}

size_t NemoChonkMoePool::opdiag_shadow_host_bytes() const noexcept {
    if (!opdiag_shadow_enabled_) {
        return 0;
    }
    return opdiag_shadow_.total_host_bytes() + h_opdiag_stage_elems_ * sizeof(uint16_t);
}

bool NemoChonkMoePool::apply_opdiag_deltas(const OpDiagActiveSet& active, cudaStream_t stream) {
    if (!opdiag_shadow_enabled_ || !exl3_mode_ || !opdiag_shadow_.ready()) {
        return false;
    }
    if (opdiag_h2d_recorded_ && ev_opdiag_h2d_ != nullptr) {
        if (cudaEventSynchronize(ev_opdiag_h2d_) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        opdiag_h2d_recorded_ = false;
    }
    const size_t full_elems = opdiag_shadow_.base_shadow_bytes() / sizeof(uint16_t);
    if (!ensure_opdiag_pinned_stage(full_elems)) {
        return false;
    }
    if (ev_opdiag_h2d_ == nullptr) {
        if (cudaEventCreateWithFlags(&ev_opdiag_h2d_, cudaEventDisableTiming) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
    }
    std::vector<OpDiagShadowState::UploadItem> uploads;
    OpDiagShadowState::PendingDirtyUpdate pending;
    std::string err;
    if (!opdiag_shadow_.recompose_active(
            active, uploads, h_opdiag_stage_, h_opdiag_stage_elems_, &err, &pending)) {
        return false;
    }
    std::vector<size_t> issued_indices;
    issued_indices.reserve(uploads.size());
    for (size_t i = 0; i < uploads.size(); ++i) {
        const auto& item = uploads[i];
        if (item.dev_dst == nullptr) {
            continue;
        }
        if (cudaMemcpyAsync(item.dev_dst, item.host_src, item.bytes,
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            (void)cudaGetLastError();
            if (!issued_indices.empty()) {
                // Fence already-issued H2D copies so a later retry cannot overwrite
                // in-flight pinned staging; fall back to stream sync if event record fails.
                if (cudaEventRecord(ev_opdiag_h2d_, stream) == cudaSuccess) {
                    opdiag_h2d_recorded_ = true;
                } else {
                    (void)cudaGetLastError();
                    (void)cudaStreamSynchronize(stream);
                }
            }
            // Marks dirty for retry; boot fails closed on error.
            for (size_t idx : issued_indices) {
                opdiag_shadow_.mark_item_dirty(
                    uploads[idx].layer_idx, uploads[idx].expert_idx, uploads[idx].kind);
            }
            return false;
        }
        issued_indices.push_back(i);
    }
    if (!issued_indices.empty()) {
        if (cudaEventRecord(ev_opdiag_h2d_, stream) != cudaSuccess) {
            (void)cudaGetLastError();
            (void)cudaStreamSynchronize(stream);
            // Marks dirty for retry; boot fails closed on error.
            for (size_t idx : issued_indices) {
                opdiag_shadow_.mark_item_dirty(
                    uploads[idx].layer_idx, uploads[idx].expert_idx, uploads[idx].kind);
            }
            return false;
        }
        opdiag_h2d_recorded_ = true;
    }
    opdiag_shadow_.commit_dirty_update(pending);
    return true;
}

bool NemoChonkMoePool::reset_opdiag_to_base(cudaStream_t stream) {
    if (!opdiag_shadow_enabled_ || !exl3_mode_ || !opdiag_shadow_.ready()) {
        return false;
    }
    if (opdiag_h2d_recorded_ && ev_opdiag_h2d_ != nullptr) {
        if (cudaEventSynchronize(ev_opdiag_h2d_) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        opdiag_h2d_recorded_ = false;
    }
    if (opdiag_shadow_.dirty_vector_count() == 0) {
        return true;
    }
    const size_t need_elems = opdiag_shadow_.dirty_staging_elems();
    if (!ensure_opdiag_pinned_stage(need_elems)) {
        return false;
    }
    if (ev_opdiag_h2d_ == nullptr) {
        if (cudaEventCreateWithFlags(&ev_opdiag_h2d_, cudaEventDisableTiming) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
    }
    std::vector<OpDiagShadowState::UploadItem> uploads;
    OpDiagShadowState::PendingDirtyUpdate pending;
    if (!opdiag_shadow_.build_reset_to_base(
            uploads, h_opdiag_stage_, h_opdiag_stage_elems_, false, &pending)) {
        return false;
    }
    return flush_opdiag_uploads(uploads, pending, stream, nullptr);
}

bool NemoChonkMoePool::apply_opdiag_slot_from_file(
    int slot_idx,
    const std::string& path,
    float scale,
    cudaStream_t stream,
    std::string* err)
{
    auto fail = [&](const std::string& msg) -> bool {
        if (err) *err = msg;
        return false;
    };
    if (slot_idx < 0 || static_cast<size_t>(slot_idx) >= kMaxOpDiagSlots) {
        return fail("opdiag: slot_idx out of range");
    }
    if (!std::isfinite(scale)) {
        return fail("opdiag: non-finite slot scale");
    }
    if (!exl3_mode_ || layers_.empty() || cfg_.moe_latent_dim <= 0) {
        return fail("opdiag: MoE pool is not initialized in EXL3 mode");
    }

    auto next_delta = std::make_unique<OpDiagDelta>();
    if (!load_opdiag_delta_safetensors(path, *next_delta, opdiag_clamp_limit_, err)) {
        return false;
    }

    // Validate full compatibility against pool geometry BEFORE mutating shadow or slots.
    const auto sub_map = build_opdiag_sublayer_map();
    if (next_delta->latent_dim != 0 &&
        next_delta->latent_dim != static_cast<uint32_t>(cfg_.moe_latent_dim)) {
        return fail("opdiag: delta latent_dim (" + std::to_string(next_delta->latent_dim) +
                    ") != pool latent_dim (" + std::to_string(cfg_.moe_latent_dim) + ")");
    }
    for (const auto& t : next_delta->tensors) {
        const auto it = sub_map.find(t.layer_idx);
        if (it == sub_map.end()) {
            return fail("opdiag: delta layer_idx " + std::to_string(t.layer_idx) +
                        " does not match any MoE layer in pool");
        }
        const auto& ld = layers_[static_cast<size_t>(it->second)];
        if (t.num_experts > static_cast<uint32_t>(ld.num_experts)) {
            return fail("opdiag: delta num_experts (" + std::to_string(t.num_experts) +
                        ") exceeds pool layer " + std::to_string(it->second) +
                        " experts (" + std::to_string(ld.num_experts) + ")");
        }
        if (opdiag_is_ff_kind(t.kind)) {
            const uint32_t target_ff = static_cast<uint32_t>(
                (ld.ff_dim > 0) ? ld.ff_dim : cfg_.moe_expert_hidden_dim);
            if (t.dim != target_ff) {
                return fail("opdiag: delta FF dim (" + std::to_string(t.dim) +
                            ") != pool narrowed FF_l (" + std::to_string(target_ff) +
                            ") at checkpoint layer " + std::to_string(t.layer_idx));
            }
        } else if (t.dim != static_cast<uint32_t>(cfg_.moe_latent_dim)) {
            return fail("opdiag: delta dim (" + std::to_string(t.dim) +
                        ") != pool latent_dim (" + std::to_string(cfg_.moe_latent_dim) + ")");
        }
    }

    // Lazily activate 2-scale (and 4-scale only when required) immutable base shadows.
    if (!opdiag_shadow_enabled_) {
        opdiag_shadow_enabled_ = true;
    }
    if (!opdiag_shadow_.ready()) {
        capture_opdiag_shadow_from_device(next_delta->has_4_scales);
    } else if (next_delta->has_4_scales && !opdiag_shadow_.ff_ready()) {
        capture_opdiag_ff_shadow_from_device();
    }
    if (!opdiag_shadow_.ready()) {
        return fail("opdiag: failed to capture base shadow");
    }
    if (next_delta->has_4_scales && !opdiag_shadow_.ff_ready()) {
        return fail("opdiag: failed to capture 4-scale FF base shadow");
    }

    std::array<OpDiagDeltaActiveSlot, kMaxOpDiagSlots> next_slots{};
    for (size_t s = 0; s < kMaxOpDiagSlots; ++s) {
        if (s == static_cast<size_t>(slot_idx)) {
            next_slots[s] = OpDiagDeltaActiveSlot{next_delta.get(), scale};
        } else {
            next_slots[s] = OpDiagDeltaActiveSlot{opdiag_slot_deltas_[s].get(), opdiag_slot_scales_[s]};
        }
    }
    if (!recompute_and_apply_opdiag_slots(next_slots, opdiag_clamp_limit_, stream, err)) {
        return false;
    }
    opdiag_slot_deltas_[static_cast<size_t>(slot_idx)] = std::move(next_delta);
    opdiag_slot_scales_[static_cast<size_t>(slot_idx)] = scale;
    opdiag_slot_paths_[static_cast<size_t>(slot_idx)] = path;
    ++opdiag_swap_count_;
    return true;
}

bool NemoChonkMoePool::clear_opdiag_slot(int slot_idx, cudaStream_t stream) {
    if (slot_idx < 0 || static_cast<size_t>(slot_idx) >= kMaxOpDiagSlots) {
        return false;
    }
    const size_t idx = static_cast<size_t>(slot_idx);
    if (!opdiag_slot_deltas_[idx]) {
        return true;
    }
    bool any_other = false;
    std::array<OpDiagDeltaActiveSlot, kMaxOpDiagSlots> next_slots{};
    for (size_t s = 0; s < kMaxOpDiagSlots; ++s) {
        if (s == idx) continue;
        if (opdiag_slot_deltas_[s]) {
            next_slots[s] = OpDiagDeltaActiveSlot{opdiag_slot_deltas_[s].get(), opdiag_slot_scales_[s]};
            if (opdiag_slot_scales_[s] != 0.0f) any_other = true;
        }
    }
    const bool ok = any_other
        ? recompute_and_apply_opdiag_slots(next_slots, opdiag_clamp_limit_, stream, nullptr)
        : reset_opdiag_to_base(stream);
    if (!ok) {
        return false;
    }
    opdiag_slot_deltas_[idx].reset();
    opdiag_slot_scales_[idx] = 0.0f;
    opdiag_slot_paths_[idx].clear();
    ++opdiag_swap_count_;
    return true;
}

OpDiagPoolStatus NemoChonkMoePool::opdiag_status() const {
    OpDiagPoolStatus st{};
    st.enabled = opdiag_shadow_enabled_;
    st.ready = opdiag_shadow_.ready();
    st.ff_shadow_ready = opdiag_shadow_.ff_ready();
    st.captured_experts = opdiag_shadow_.captured_experts();
    st.total_experts = opdiag_shadow_.total_experts();
    st.dirty_vectors = opdiag_shadow_.dirty_vector_count();
    st.base_shadow_bytes = opdiag_shadow_.base_shadow_bytes();
    st.ff_shadow_bytes = opdiag_shadow_.ff_base_shadow_bytes();
    st.staging_bytes = h_opdiag_stage_elems_ * sizeof(uint16_t) + opdiag_shadow_.staging_bytes();
    st.ram_override_bytes = opdiag_shadow_.ram_override_bytes();
    st.extra_vram_bytes = 0;
    st.swap_count = opdiag_swap_count_;
    size_t delta_bytes = 0;
    for (size_t s = 0; s < kMaxOpDiagSlots; ++s) {
        if (!opdiag_slot_deltas_[s]) continue;
        const auto& d = *opdiag_slot_deltas_[s];
        st.slots[s].active = true;
        st.slots[s].path = opdiag_slot_paths_[s];
        st.slots[s].scale = opdiag_slot_scales_[s];
        st.slots[s].clamp_limit = d.clamp_limit;
        st.slots[s].num_tensors = d.num_tensors;
        st.slots[s].num_layers = d.num_moe_layers;
        st.slots[s].has_4_scales = d.has_4_scales;
        st.slots[s].payload_bytes = d.payload_bytes;
        st.slots[s].content_hash = d.content_hash;
        delta_bytes += d.payload_bytes;
    }
    st.delta_bytes = delta_bytes;
    st.total_host_bytes = opdiag_shadow_.total_host_bytes() +
                          h_opdiag_stage_elems_ * sizeof(uint16_t) +
                          delta_bytes;
    return st;
}

void NemoChonkMoePool::init_exl3_synthetic(
    const NemoChonkConfig& cfg,
    void* vram_base,
    size_t vram_bytes,
    const std::vector<int>& w1_bits_per_expert,
    const std::vector<int>& w2_bits_per_expert,
    int num_layers,
    int max_resident_per_layer)
{
    if (num_layers <= 0) {
        throw std::invalid_argument("NemoChonkMoePool::init_exl3_synthetic: num_layers <= 0");
    }
    if (static_cast<int>(w1_bits_per_expert.size()) != cfg.moe_num_experts ||
        static_cast<int>(w2_bits_per_expert.size()) != cfg.moe_num_experts) {
        throw std::invalid_argument("NemoChonkMoePool::init_exl3_synthetic: bits vector size != E");
    }
    std::vector<std::vector<int>> w1_all(size_t(num_layers), w1_bits_per_expert);
    std::vector<std::vector<int>> w2_all(size_t(num_layers), w2_bits_per_expert);
    init_exl3_synthetic_heterogeneous(cfg, vram_base, vram_bytes, w1_all, w2_all, max_resident_per_layer);
}

void NemoChonkMoePool::init_exl3_synthetic_heterogeneous(
    const NemoChonkConfig& cfg,
    void* vram_base,
    size_t vram_bytes,
    const std::vector<std::vector<int>>& w1_bits_per_layer,
    const std::vector<std::vector<int>>& w2_bits_per_layer,
    int max_resident_per_layer,
    const std::vector<int>& ff_dim_per_layer)
{
    const bool keep_opdiag = opdiag_shadow_enabled_;
    release();
    opdiag_shadow_enabled_ = keep_opdiag || parse_bool_env("NEFON_OPDIAG_SHADOW", false);
    cfg_ = cfg;
    HF_CUDA_CHECK(cudaGetDevice(&device_id_));

    const int num_layers = static_cast<int>(w1_bits_per_layer.size());
    const int L  = cfg_.moe_latent_dim;
    const int K  = cfg_.moe_top_k;
    if (num_layers <= 0 || static_cast<int>(w2_bits_per_layer.size()) != num_layers ||
        (L & 127) != 0 || !vram_base) {
        throw std::invalid_argument("NemoChonkMoePool::init_exl3_synthetic: invalid dimensions or null vram");
    }
    if (!ff_dim_per_layer.empty() && static_cast<int>(ff_dim_per_layer.size()) != num_layers) {
        throw std::invalid_argument("NemoChonkMoePool::init_exl3_synthetic: ff_dim_per_layer size != num_layers");
    }

    auto align256 = [](size_t n) noexcept -> size_t {
        return (n + 255ULL) & ~255ULL;
    };

    layers_.clear();
    layers_.resize(size_t(num_layers));
    exl3_max_expert_bytes_ = 0;
    size_t total_exl3_bytes = 0;
    int total_experts_all = 0;
    max_num_experts_ = 0;
    max_ff_dim_ = 0;

    for (int l = 0; l < num_layers; ++l) {
        const int E_l = static_cast<int>(w1_bits_per_layer[size_t(l)].size());
        if (E_l <= 0 || static_cast<int>(w2_bits_per_layer[size_t(l)].size()) != E_l) {
            throw std::invalid_argument("NemoChonkMoePool::init_exl3_synthetic: invalid per-layer bits vector");
        }
        const int FF_l = !ff_dim_per_layer.empty()
            ? ff_dim_per_layer[size_t(l)]
            : cfg_.moe_expert_hidden_dim_for_layer(l);
        if (FF_l <= 0 || (FF_l & 127) != 0) {
            throw std::invalid_argument("NemoChonkMoePool::init_exl3_synthetic: invalid per-layer FF_l (must be 128-aligned)");
        }
        auto& ld = layers_[size_t(l)];
        ld.layer_idx = l;
        ld.checkpoint_layer_idx = l;
        ld.num_experts = E_l;
        ld.ff_dim = FF_l;
        max_num_experts_ = std::max(max_num_experts_, E_l);
        max_ff_dim_ = std::max(max_ff_dim_, FF_l);
        total_experts_all += E_l;
        ld.expert_to_slot.assign(size_t(E_l), -1);
        ld.exl3_experts.resize(size_t(E_l));
        for (int e = 0; e < E_l; ++e) {
            auto& ex = ld.exl3_experts[size_t(e)];
            ex.w1_bits = w1_bits_per_layer[size_t(l)][size_t(e)];
            ex.w2_bits = w2_bits_per_layer[size_t(l)][size_t(e)];
            if (!hf::exl3_is_valid_k_code(ex.w1_bits) || !hf::exl3_is_valid_k_code(ex.w2_bits)) {
                throw std::runtime_error("NemoChonkMoePool::init_exl3_synthetic: unsupported EXL3 bit-width code");
            }
            ex.w1_trellis_bytes = (size_t(L) / 16ULL) * (size_t(FF_l) / 16ULL) * size_t(hf::exl3_tile_bytes(ex.w1_bits));
            ex.w2_trellis_bytes = (size_t(FF_l) / 16ULL) * (size_t(L) / 16ULL) * size_t(hf::exl3_tile_bytes(ex.w2_bits));
            const Exl3ExpertOffsets offs = compute_exl3_expert_offsets(
                ex.w1_trellis_bytes, ex.w2_trellis_bytes, L, FF_l);
            ex.vram_bytes = align256(offs.total);
            exl3_max_expert_bytes_ = std::max(exl3_max_expert_bytes_, ex.vram_bytes);
            total_exl3_bytes += ex.vram_bytes;
        }
    }

    exl3_max_m_slot_ = 64;
    exl3_max_pairs_  = size_t(512) * size_t(std::max(1, K));
    const size_t table_bytes  = size_t(num_layers) * size_t(max_num_experts_) * sizeof(Exl3MoeExpertDev);
    const size_t x_rot_bytes  = size_t(EXL3_GPU_BATCH_MAX_M) * size_t(K) * size_t(L) * sizeof(half);
    const size_t a1_rot_bytes = size_t(EXL3_GPU_BATCH_MAX_M) * size_t(K) * size_t(max_ff_dim_) * sizeof(half);
    const size_t ws_min_bytes = std::max<size_t>(
        8ULL * size_t(EXL3_GPU_BATCH_MAX_M) * size_t(K) * size_t(max_ff_dim_) * sizeof(float),
        16ULL << 20);
    size_t ws_bytes = (vram_bytes >= (256ULL << 20)) ? std::max<size_t>(ws_min_bytes, 64ULL << 20) : ws_min_bytes;
    while (exl3_max_m_slot_ > 16) {
        const size_t est = align256(table_bytes) + align256(x_rot_bytes) + align256(a1_rot_bytes)
            + align256(size_t(exl3_max_m_slot_) * size_t(L) * sizeof(half))
            + align256(size_t(exl3_max_m_slot_) * size_t(max_ff_dim_) * sizeof(float))
            + align256(size_t(exl3_max_m_slot_) * size_t(max_ff_dim_) * sizeof(half))
            + align256(size_t(exl3_max_m_slot_) * size_t(L) * sizeof(float))
            + align256(exl3_max_pairs_ * sizeof(int32_t))
            + align256(exl3_max_pairs_ * sizeof(float))
            + align256(ws_bytes) + total_exl3_bytes + 4096ULL;
        if (est <= vram_bytes) break;
        exl3_max_m_slot_ /= 2;
    }
    if (ws_bytes > ws_min_bytes) {
        const size_t est = align256(table_bytes) + align256(x_rot_bytes) + align256(a1_rot_bytes)
            + align256(size_t(exl3_max_m_slot_) * size_t(L) * sizeof(half))
            + align256(size_t(exl3_max_m_slot_) * size_t(max_ff_dim_) * sizeof(float))
            + align256(size_t(exl3_max_m_slot_) * size_t(max_ff_dim_) * sizeof(half))
            + align256(size_t(exl3_max_m_slot_) * size_t(L) * sizeof(float))
            + align256(exl3_max_pairs_ * sizeof(int32_t))
            + align256(exl3_max_pairs_ * sizeof(float))
            + align256(ws_bytes) + total_exl3_bytes + 4096ULL;
        if (est > vram_bytes) {
            ws_bytes = ws_min_bytes;
        }
    }
    if (ws_bytes < (64ULL << 20) && exl3_max_m_slot_ >= 32) {
        exl3_max_m_slot_ = 16;
    }

    uint8_t* vp = static_cast<uint8_t*>(vram_base);
    size_t v_off = 0;
    auto carve = [&](size_t bytes) -> uint8_t* {
        v_off = align256(v_off);
        uint8_t* p = vp + v_off;
        v_off += align256(bytes);
        return p;
    };

    bool synth_all_resident = true;
    for (int l = 0; l < num_layers; ++l) {
        if (max_resident_per_layer >= 0 && max_resident_per_layer < layers_[size_t(l)].num_experts) {
            synth_all_resident = false;
            break;
        }
    }
    const bool synth_need_x_rot = !(size_t(EXL3_GPU_BATCH_MAX_M) * size_t(std::max(1, K)) <= EXL3_GRP_MAX_PAIRS &&
                                    size_t(EXL3_GRP_MAX_M) * size_t(L) * sizeof(half) <= 32768ULL);
    const size_t synth_cold_only =
        align256(size_t(exl3_max_m_slot_) * size_t(L) * sizeof(half))
        + align256(size_t(exl3_max_m_slot_) * size_t(max_ff_dim_) * sizeof(float))
        + align256(size_t(exl3_max_m_slot_) * size_t(max_ff_dim_) * sizeof(half))
        + align256(size_t(exl3_max_m_slot_) * size_t(L) * sizeof(float));

    d_exl3_expert_table_ = reinterpret_cast<Exl3MoeExpertDev*>(carve(table_bytes));
    if (!synth_all_resident || synth_need_x_rot) {
        d_exl3_x_rot_    = reinterpret_cast<half*>(carve(x_rot_bytes));
    } else {
        d_exl3_x_rot_    = nullptr;
    }
    d_exl3_a1_rot_       = reinterpret_cast<half*>(carve(a1_rot_bytes));
    if (!synth_all_resident) {
        d_exl3_x_f16_    = reinterpret_cast<half*>(carve(size_t(exl3_max_m_slot_) * size_t(L) * sizeof(half)));
        d_exl3_h1_f32_   = reinterpret_cast<float*>(carve(size_t(exl3_max_m_slot_) * size_t(max_ff_dim_) * sizeof(float)));
        d_exl3_a1_f16_   = reinterpret_cast<half*>(carve(size_t(exl3_max_m_slot_) * size_t(max_ff_dim_) * sizeof(half)));
        d_exl3_y_f32_    = reinterpret_cast<float*>(carve(size_t(exl3_max_m_slot_) * size_t(L) * sizeof(float)));
        exl3_reclaimed_scratch_bytes_ = 0;
    } else {
        d_exl3_x_f16_    = nullptr;
        d_exl3_h1_f32_   = nullptr;
        d_exl3_a1_f16_   = nullptr;
        d_exl3_y_f32_    = nullptr;
        exl3_reclaimed_scratch_bytes_ = synth_cold_only + (synth_need_x_rot ? 0ULL : align256(x_rot_bytes));
    }
    d_exl3_tok_idx_      = reinterpret_cast<int32_t*>(carve(exl3_max_pairs_ * sizeof(int32_t)));
    d_exl3_tok_w_        = reinterpret_cast<float*>(carve(exl3_max_pairs_ * sizeof(float)));
    d_exl3_ws_           = static_cast<void*>(carve(ws_bytes));
    exl3_ws_bytes_       = ws_bytes;

    if (align256(v_off) + total_exl3_bytes > vram_bytes) {
        throw std::runtime_error("NemoChonkMoePool::init_exl3_synthetic: insufficient VRAM");
    }

    const size_t experts_start_off = align256(v_off);
    std::vector<uint16_t> h_seed(16384, 0x3C00u);
    for (size_t i = 0; i < h_seed.size(); ++i) {
        if ((i & 3) == 1) h_seed[i] = 0xBC00u;
    }
    uint8_t* exp_cursor = vp + experts_start_off;
    size_t fill_rem = total_exl3_bytes;
    const size_t seed_bytes = h_seed.size() * sizeof(uint16_t);
    while (fill_rem > 0) {
        const size_t chunk = std::min(fill_rem, seed_bytes);
        HF_CUDA_CHECK(cudaMemcpy(exp_cursor, h_seed.data(), chunk, cudaMemcpyHostToDevice));
        exp_cursor += chunk;
        fill_rem -= chunk;
    }

    std::vector<Exl3MoeExpertDev> h_table(size_t(num_layers) * size_t(max_num_experts_));
    int resident_experts = 0;
    size_t cold_bytes = 0;
    for (int l = 0; l < num_layers; ++l) {
        auto& ld = layers_[size_t(l)];
        const int FF_l = ld.ff_dim;
        const int res_limit = (max_resident_per_layer >= 0)
            ? std::min(ld.num_experts, max_resident_per_layer)
            : ld.num_experts;
        for (int e = 0; e < ld.num_experts; ++e) {
            auto& ex = ld.exl3_experts[size_t(e)];
            const Exl3ExpertOffsets offs = compute_exl3_expert_offsets(
                ex.w1_trellis_bytes, ex.w2_trellis_bytes, L, FF_l);
            uint8_t* dst_gpu = carve(ex.vram_bytes);
            if (e >= res_limit) {
                cold_bytes += ex.vram_bytes;
                continue;
            }
            ex.in_vram = true;
            ex.w1_gpu = hf::Exl3Linear{
                reinterpret_cast<const uint16_t*>(dst_gpu + offs.off_w1_t),
                reinterpret_cast<const half*>(dst_gpu + offs.off_w1_suh),
                reinterpret_cast<const half*>(dst_gpu + offs.off_w1_svh),
                L, FF_l, ex.w1_bits
            };
            ex.w2_gpu = hf::Exl3Linear{
                reinterpret_cast<const uint16_t*>(dst_gpu + offs.off_w2_t),
                reinterpret_cast<const half*>(dst_gpu + offs.off_w2_suh),
                reinterpret_cast<const half*>(dst_gpu + offs.off_w2_svh),
                FF_l, L, ex.w2_bits
            };
            ld.expert_to_slot[size_t(e)] = e;
            ++ld.num_vram_slots;
            ++resident_experts;
            auto& dev = h_table[size_t(l) * size_t(max_num_experts_) + size_t(e)];
            dev.w1_trellis = ex.w1_gpu.trellis;
            dev.w1_suh     = ex.w1_gpu.suh;
            dev.w1_svh     = ex.w1_gpu.svh;
            dev.w2_trellis = ex.w2_gpu.trellis;
            dev.w2_suh     = ex.w2_gpu.suh;
            dev.w2_svh     = ex.w2_gpu.svh;
            dev.w1_bits    = ex.w1_bits;
            dev.w2_bits    = ex.w2_bits;
            ld.exl3_w1_bits_mask |= hf::exl3_bits_mask_bit(ex.w1_bits);
            ld.exl3_w2_bits_mask |= hf::exl3_bits_mask_bit(ex.w2_bits);
        }
    }
    HF_CUDA_CHECK(cudaMemcpy(
        d_exl3_expert_table_, h_table.data(),
        h_table.size() * sizeof(Exl3MoeExpertDev), cudaMemcpyHostToDevice));

    HF_CUDA_CHECK(cudaMalloc(&d_expert_to_slot_, size_t(num_layers) * size_t(max_num_experts_) * sizeof(int32_t)));
    std::vector<int32_t> h_e2s(size_t(num_layers) * size_t(max_num_experts_), -1);
    for (int l = 0; l < num_layers; ++l) {
        std::memcpy(h_e2s.data() + size_t(l) * size_t(max_num_experts_),
                    layers_[size_t(l)].expert_to_slot.data(),
                    size_t(layers_[size_t(l)].num_experts) * sizeof(int32_t));
    }
    HF_CUDA_CHECK(cudaMemcpy(d_expert_to_slot_, h_e2s.data(),
                             h_e2s.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMalloc(&d_psr_reranks_, sizeof(uint64_t)));
    HF_CUDA_CHECK(cudaMemset(d_psr_reranks_, 0, sizeof(uint64_t)));
    exl3_w2_done_cap_ = std::max(1, L >> 7);
    {
        const size_t done_bytes = size_t(exl3_w2_done_cap_) * size_t(EXL3_W2_DONE_STRIDE) * sizeof(uint32_t);
        HF_CUDA_CHECK(cudaMalloc(&d_exl3_w2_done_, done_bytes));
        HF_CUDA_CHECK(cudaMemset(d_exl3_w2_done_, 0, done_bytes));
    }

    exl3_counts_.assign(size_t(max_num_experts_), 0);
    exl3_offsets_.assign(size_t(max_num_experts_), 0);
    exl3_cursors_.assign(size_t(max_num_experts_), 0);
    HF_CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_route_done_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_route_copy_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_exl3_tok_h2d_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaHostAlloc(&h_topk_ids_, exl3_max_pairs_ * sizeof(int32_t), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_topk_w_,   exl3_max_pairs_ * sizeof(float),   cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_exl3_tok_idx_, exl3_max_pairs_ * sizeof(int32_t), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_exl3_tok_w_,   exl3_max_pairs_ * sizeof(float),   cudaHostAllocDefault));

    full_vram_exl3_ = (resident_experts == total_experts_all);
    trunk_full_vram_exl3_ = full_vram_exl3_;
    exl3_mode_ = true;
    if (opdiag_shadow_enabled_) {
        capture_opdiag_shadow_from_device();
    }
    {
        bool grouped_pf = true;
        if (const char* env = hf::env::get("NEFON_EXL3_PREFILL_GROUPED"); env && env[0]) {
            grouped_pf = (env[0] != '0' && env[0] != 'n' && env[0] != 'N' && env[0] != 'f' && env[0] != 'F');
        }
        exl3_prefill_grouped_ = grouped_pf;
        int wmma_pf = 1;
        if (const char* env = hf::env::get("NEFON_EXL3_PREFILL_WMMA"); env && env[0]) {
            if (env[0] == '0' || env[0] == 'n' || env[0] == 'N' || env[0] == 'f' || env[0] == 'F') wmma_pf = 0;
            else if (env[0] == '2') wmma_pf = 2;
            else wmma_pf = 1;
        }
        exl3_prefill_wmma_mode_ = wmma_pf;
        exl3_prefill_fused_w1w2_ = parse_bool_env("NEFON_EXL3_MOE_FUSED_W1W2", false);
        exl3_prefill_atomic_y_   = parse_bool_env("NEFON_EXL3_MOE_ATOMIC_Y", false);
        exl3_prefill_nt_         = parse_bool_env("NEFON_EXL3_MOE_PF_NT", false);
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
        constexpr bool kGfx11MoEFastDefault = true;
#else
        constexpr bool kGfx11MoEFastDefault = false;
#endif
        exl3_moe_twobucket_      = parse_bool_env_dual("NEFON_EXL3_MOE_TWOBUCKET", "NEFON_MOE_TWOBUCKET", kGfx11MoEFastDefault);
        exl3_moe_2b_vara_        = parse_bool_env("NEFON_EXL3_MOE_2B_VARA", kGfx11MoEFastDefault);
        exl3_moe_w2_red_10w_     = parse_bool_env("NEFON_EXL3_MOE_W2_RED_10W", false);
        exl3_moe_w2_fused_sk_    = parse_bool_env_dual("NEFON_EXL3_MOE_W2_FUSED_SK", "NEFON_MOE_W2_FUSED_SK", kGfx11MoEFastDefault);
        exl3_moe_w2_a1_lds_      = parse_bool_env("NEFON_EXL3_MOE_W2_A1_LDS", true);
        exl3_moe_w2_xpref_       = parse_bool_env("NEFON_EXL3_MOE_W2_X_PREFETCH", kGfx11MoEFastDefault);
        exl3_moe_w2_2n_m1_       = parse_bool_env("NEFON_EXL3_W2_2N_M1", true);
        exl3_moe_w2_2n_mb_       = parse_bool_env("NEFON_EXL3_W2_2N_MB", true);
    }
    stats_.vram_bytes = v_off;
    stats_.ram_bytes = cold_bytes;
    stats_.total_experts = total_experts_all;
    stats_.vram_slots = resident_experts;
    stats_.ram_experts = total_experts_all - resident_experts;
}

void NemoChonkMoePool::stage_cold_exl3_expert_async(
    const Exl3ExpertDesc& ex,
    int ff_dim,
    hf::Exl3Linear& out_w1,
    hf::Exl3Linear& out_w2,
    cudaStream_t compute_stream,
    int layer_idx,
    int expert_idx)
{
    const int L = cfg_.moe_latent_dim;
    const int FF = (ff_dim > 0) ? ff_dim : cfg_.moe_expert_hidden_dim;
    if (exl3_stage_busy_ && ev_exl3_stage_) {
        HF_CUDA_CHECK(cudaEventSynchronize(ev_exl3_stage_));
        exl3_stage_busy_ = false;
    }

    const Exl3ExpertOffsets offs = compute_exl3_expert_offsets(
        ex.w1_trellis_bytes, ex.w2_trellis_bytes, L, FF);
    std::memcpy(h_exl3_stage_ + offs.off_w1_t, ex.w1_trellis_raw, ex.w1_trellis_bytes);
    const bool check_ram_opdiag =
        (opdiag_shadow_enabled_ && layer_idx >= 0 && expert_idx >= 0 &&
         opdiag_shadow_.dirty_vector_count() > 0);
    auto fill_scale = [&](const void* raw, const std::string& dtype, size_t cnt,
                          OpDiagScaleKind kind, half* dst) {
        if (check_ram_opdiag) {
            if (const uint16_t* ov = opdiag_shadow_.ram_override_ptr(
                    static_cast<uint32_t>(layer_idx),
                    static_cast<uint32_t>(expert_idx), kind)) {
                std::memcpy(dst, ov, cnt * sizeof(uint16_t));
                return;
            }
        }
        copy_scale_to_f16_host(raw, dtype, cnt, dst);
    };
    fill_scale(ex.w1_suh_raw, ex.w1_suh_dtype, size_t(L), OpDiagScaleKind::Suh1,
               reinterpret_cast<half*>(h_exl3_stage_ + offs.off_w1_suh));
    fill_scale(ex.w1_svh_raw, ex.w1_svh_dtype, size_t(FF), OpDiagScaleKind::Svh1,
               reinterpret_cast<half*>(h_exl3_stage_ + offs.off_w1_svh));
    std::memcpy(h_exl3_stage_ + offs.off_w2_t, ex.w2_trellis_raw, ex.w2_trellis_bytes);
    fill_scale(ex.w2_suh_raw, ex.w2_suh_dtype, size_t(FF), OpDiagScaleKind::Suh2,
               reinterpret_cast<half*>(h_exl3_stage_ + offs.off_w2_suh));
    fill_scale(ex.w2_svh_raw, ex.w2_svh_dtype, size_t(L), OpDiagScaleKind::Svh2,
               reinterpret_cast<half*>(h_exl3_stage_ + offs.off_w2_svh));

    HF_CUDA_CHECK(cudaMemcpyAsync(
        d_exl3_stage_, h_exl3_stage_, ex.vram_bytes,
        cudaMemcpyHostToDevice, compute_stream));
    stats_.dma_bytes += ex.vram_bytes;

    out_w1 = hf::Exl3Linear{
        reinterpret_cast<const uint16_t*>(d_exl3_stage_ + offs.off_w1_t),
        reinterpret_cast<const half*>(d_exl3_stage_ + offs.off_w1_suh),
        reinterpret_cast<const half*>(d_exl3_stage_ + offs.off_w1_svh),
        L, FF, ex.w1_bits
    };
    out_w2 = hf::Exl3Linear{
        reinterpret_cast<const uint16_t*>(d_exl3_stage_ + offs.off_w2_t),
        reinterpret_cast<const half*>(d_exl3_stage_ + offs.off_w2_suh),
        reinterpret_cast<const half*>(d_exl3_stage_ + offs.off_w2_svh),
        FF, L, ex.w2_bits
    };
}

void NemoChonkMoePool::apply_cg_ass_dead_lane_mask(
    int32_t* d_topk_ids,
    float* d_topk_weights,
    int M,
    int K,
    int E,
    cudaStream_t stream,
    const uint8_t* d_slot_spec_active,
    int rows_per_slot,
    const uint8_t* d_token_active,
    const int32_t* d_row_depth,
    int max_union_experts,
    int32_t* d_out_active_rows)
{
    if (!d_topk_ids || !d_topk_weights || M <= 0 || K <= 0) {
        return;
    }
    const bool use_moe_spec_cap =
        (max_union_experts >= 0) && (E > 0) && (E <= CG_ASS_MOE_SPEC_MAX_E);
    if (use_moe_spec_cap) {
        nemochonk_cg_ass_moe_spec_union_cap_kernel<<<1, 128, 0, stream>>>(
            d_topk_ids, d_topk_weights, M, K, E,
            d_slot_spec_active, rows_per_slot, d_token_active, d_row_depth,
            max_union_experts, d_out_active_rows);
    } else {
        nemochonk_cg_ass_dead_lane_mask_kernel<<<1, 32, 0, stream>>>(
            d_topk_ids, d_topk_weights, M, K,
            d_slot_spec_active, rows_per_slot, d_token_active, d_row_depth,
            d_out_active_rows);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void NemoChonkMoePool::launch_exl3_gpu_routed(
    int layer_idx,
    const float* d_x_f32,
    float* d_y_out_f32,
    const int32_t* d_topk_ids,
    const float* d_topk_weights,
    int M,
    bool add_to_y,
    cudaStream_t compute_stream,
    const int32_t* d_early_stop)
{
    if (layer_idx < 0 || layer_idx >= static_cast<int>(layers_.size()) || M <= 0 || M > EXL3_GPU_BATCH_MAX_M) {
        return;
    }
    const auto& ld = layers_[size_t(layer_idx)];
    const int E = ld.num_experts;
    const int L = cfg_.moe_latent_dim;
    const int FF = (ld.ff_dim > 0) ? ld.ff_dim : cfg_.moe_expert_hidden_dim;
    const int K = cfg_.moe_top_k;
    const int total_pairs = M * K;
    const Exl3MoeExpertDev* d_experts = d_exl3_expert_table_ + size_t(layer_idx) * size_t(max_num_experts_);

    auto pick_bits_mode = [](uint64_t mask) noexcept -> int {
        if (mask == (uint64_t{1} << 2)) return 2;
        if (mask == (uint64_t{1} << 3)) return 3;
        if (mask == (uint64_t{1} << 15)) return 15;
        if (mask != 0 && (mask & ~((uint64_t{1} << 2) | (uint64_t{1} << 3))) == 0) return 23;
        if (mask != 0 && (mask & ~((uint64_t{1} << 2) | (uint64_t{1} << 15))) == 0) return 215;
        if (mask != 0 && (mask & ~((uint64_t{1} << 25) | (uint64_t{1} << 3))) == 0) return 253;
        return 0;
    };
    const int w1_mode = pick_bits_mode(ld.exl3_w1_bits_mask);
    const int w2_mode = pick_bits_mode(ld.exl3_w2_bits_mask);

    // Optional runtime k_grid2 override for tuning sweeps (defaults: 8 for M=1, 4 for M>1)
    static const int env_kg2_m1 = []() {
        if (const char* s = hf::env::get("NEFON_EXL3_KG2_M1"); s && s[0]) return std::clamp(std::atoi(s), 1, 16);
        return 8;
    }();
    static const int env_kg2_mb = []() {
        if (const char* s = hf::env::get("NEFON_EXL3_KG2_MB"); s && s[0]) return std::clamp(std::atoi(s), 1, 16);
        return 4;
    }();

    uint8_t* ws_base = static_cast<uint8_t*>(d_exl3_ws_);
    Exl3GroupPlanDev* d_plan = reinterpret_cast<Exl3GroupPlanDev*>(ws_base);
    const bool have_plan_prefix = (exl3_ws_bytes_ > EXL3_GRP_PLAN_BYTES + 4096ULL);
    float* d_partials = reinterpret_cast<float*>(ws_base + (have_plan_prefix ? EXL3_GRP_PLAN_BYTES : 0ULL));
    const size_t partials_cap_floats = (exl3_ws_bytes_ - (have_plan_prefix ? EXL3_GRP_PLAN_BYTES : 0ULL)) / sizeof(float);

    const int max_kg2 = std::max(1, static_cast<int>(partials_cap_floats / (size_t(total_pairs) * size_t(L))));
    const int k_grid2 = std::min({(M == 1) ? env_kg2_m1 : env_kg2_mb, std::max(1, FF >> 4), max_kg2});

    const bool use_nt = hf::nefon_nontemporal_weight_loads(M);

    const bool use_2n_w2_m1 = exl3_moe_w2_2n_m1_ && ((L & 127) == 0);
    static const bool env_w1_2n = parse_bool_env("NEFON_EXL3_MOE_W1_2N", false);
    const bool use_2n_w1 = env_w1_2n && ((FF & 127) == 0);
    const bool use_w2_fused_sk = exl3_moe_w2_fused_sk_ && d_exl3_w2_done_ != nullptr &&
                                 ((L & 127) == 0) && ((L >> 7) <= exl3_w2_done_cap_);
    const bool use_2b_vara = exl3_moe_2b_vara_;
    // W36-2: Opt-in NEFON_EXL3_MOE_TWOBUCKET_FUSED=1 lets TWOBUCKET=1 compose with W2_FUSED_SK=1
    // (shared done_counters across uniq1 + uniq_m W2 kernels: 5 nodes/layer, -28 w2_reduce nodes vs
    // TWOBUCKET=1 + W2_FUSED_SK=0). Default 0 keeps the 3-node/layer single-bucket W2_FUSED_SK=1 path.
    static const bool env_twobucket_fused = parse_bool_env("NEFON_EXL3_MOE_TWOBUCKET_FUSED", false);
    const bool use_twobucket = exl3_moe_twobucket_ && (!use_w2_fused_sk || env_twobucket_fused);
    const bool use_w2_red_10w = exl3_moe_w2_red_10w_;

    // Fast 3-kernel (2-kernel with FUSED_SK=1) fused path for M=1 (zero W1 partials, zero prerot_x, 2N contiguous W2)
    if (M == 1 && size_t(L) * sizeof(half) <= 32768ULL) {
        const size_t smem_bytes = size_t(L) * sizeof(half);
        const dim3 g_w1(FF >> 7, K);
        auto launch_m1 = [&]<bool NT, bool FUSED, bool VARA2>() {
            if (use_2n_w1) {
                switch (w1_mode) {
                    case 2:
                        nemochonk_exl3_moe_w1_fused_m1_2n_kernel<2, NT, VARA2><<<g_w1, 128, smem_bytes, compute_stream>>>(
                            d_x_f32, d_topk_ids, d_experts, d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_early_stop);
                        break;
                    case 3:
                        nemochonk_exl3_moe_w1_fused_m1_2n_kernel<3, NT, true><<<g_w1, 128, smem_bytes, compute_stream>>>(
                            d_x_f32, d_topk_ids, d_experts, d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_early_stop);
                        break;
                    case 15:
                        nemochonk_exl3_moe_w1_fused_m1_2n_kernel<15, NT, true><<<g_w1, 128, smem_bytes, compute_stream>>>(
                            d_x_f32, d_topk_ids, d_experts, d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_early_stop);
                        break;
                    case 23:
                        nemochonk_exl3_moe_w1_fused_m1_2n_kernel<23, NT, VARA2><<<g_w1, 128, smem_bytes, compute_stream>>>(
                            d_x_f32, d_topk_ids, d_experts, d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_early_stop);
                        break;
                    case 215:
                        nemochonk_exl3_moe_w1_fused_m1_2n_kernel<215, NT, VARA2><<<g_w1, 128, smem_bytes, compute_stream>>>(
                            d_x_f32, d_topk_ids, d_experts, d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_early_stop);
                        break;
                    case 253:
                        nemochonk_exl3_moe_w1_fused_m1_2n_kernel<253, NT, true><<<g_w1, 128, smem_bytes, compute_stream>>>(
                            d_x_f32, d_topk_ids, d_experts, d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_early_stop);
                        break;
                    default:
                        nemochonk_exl3_moe_w1_fused_m1_2n_kernel<0, NT, true><<<g_w1, 128, smem_bytes, compute_stream>>>(
                            d_x_f32, d_topk_ids, d_experts, d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_early_stop);
                        break;
                }
            } else {
                switch (w1_mode) {
                    case 2:
                        nemochonk_exl3_moe_w1_fused_m1_kernel<2, NT, VARA2><<<g_w1, 256, smem_bytes, compute_stream>>>(
                            d_x_f32, d_topk_ids, d_experts, d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_early_stop);
                        break;
                    case 3:
                        nemochonk_exl3_moe_w1_fused_m1_kernel<3, NT, true><<<g_w1, 256, smem_bytes, compute_stream>>>(
                            d_x_f32, d_topk_ids, d_experts, d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_early_stop);
                        break;
                    case 15:
                        nemochonk_exl3_moe_w1_fused_m1_kernel<15, NT, true><<<g_w1, 256, smem_bytes, compute_stream>>>(
                            d_x_f32, d_topk_ids, d_experts, d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_early_stop);
                        break;
                    case 23:
                        nemochonk_exl3_moe_w1_fused_m1_kernel<23, NT, VARA2><<<g_w1, 256, smem_bytes, compute_stream>>>(
                            d_x_f32, d_topk_ids, d_experts, d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_early_stop);
                        break;
                    case 215:
                        nemochonk_exl3_moe_w1_fused_m1_kernel<215, NT, VARA2><<<g_w1, 256, smem_bytes, compute_stream>>>(
                            d_x_f32, d_topk_ids, d_experts, d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_early_stop);
                        break;
                    case 253:
                        nemochonk_exl3_moe_w1_fused_m1_kernel<253, NT, true><<<g_w1, 256, smem_bytes, compute_stream>>>(
                            d_x_f32, d_topk_ids, d_experts, d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_early_stop);
                        break;
                    default:
                        nemochonk_exl3_moe_w1_fused_m1_kernel<0, NT, true><<<g_w1, 256, smem_bytes, compute_stream>>>(
                            d_x_f32, d_topk_ids, d_experts, d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_early_stop);
                        break;
                }
            }
            HF_CUDA_CHECK(cudaPeekAtLastError());

            if (use_2n_w2_m1) {
                const dim3 g_w2_2n(L >> 7, k_grid2, K);
                switch (w2_mode) {
                    case 2:
                        nemochonk_exl3_moe_w2_splitk_2n_kernel<2, NT, FUSED, VARA2><<<g_w2_2n, 128, 0, compute_stream>>>(
                            d_exl3_a1_rot_, d_topk_ids, d_experts, d_partials, FF, L, K, E, k_grid2,
                            d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, 1, K, add_to_y, d_early_stop);
                        break;
                    case 3:
                        nemochonk_exl3_moe_w2_splitk_2n_kernel<3, NT, FUSED, true><<<g_w2_2n, 128, 0, compute_stream>>>(
                            d_exl3_a1_rot_, d_topk_ids, d_experts, d_partials, FF, L, K, E, k_grid2,
                            d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, 1, K, add_to_y, d_early_stop);
                        break;
                    case 15:
                        nemochonk_exl3_moe_w2_splitk_2n_kernel<15, NT, FUSED, true><<<g_w2_2n, 128, 0, compute_stream>>>(
                            d_exl3_a1_rot_, d_topk_ids, d_experts, d_partials, FF, L, K, E, k_grid2,
                            d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, 1, K, add_to_y, d_early_stop);
                        break;
                    case 23:
                        nemochonk_exl3_moe_w2_splitk_2n_kernel<23, NT, FUSED, VARA2><<<g_w2_2n, 128, 0, compute_stream>>>(
                            d_exl3_a1_rot_, d_topk_ids, d_experts, d_partials, FF, L, K, E, k_grid2,
                            d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, 1, K, add_to_y, d_early_stop);
                        break;
                    case 215:
                        nemochonk_exl3_moe_w2_splitk_2n_kernel<215, NT, FUSED, VARA2><<<g_w2_2n, 128, 0, compute_stream>>>(
                            d_exl3_a1_rot_, d_topk_ids, d_experts, d_partials, FF, L, K, E, k_grid2,
                            d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, 1, K, add_to_y, d_early_stop);
                        break;
                    case 253:
                        nemochonk_exl3_moe_w2_splitk_2n_kernel<253, NT, FUSED, true><<<g_w2_2n, 128, 0, compute_stream>>>(
                            d_exl3_a1_rot_, d_topk_ids, d_experts, d_partials, FF, L, K, E, k_grid2,
                            d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, 1, K, add_to_y, d_early_stop);
                        break;
                    default:
                        nemochonk_exl3_moe_w2_splitk_2n_kernel<0, NT, FUSED, true><<<g_w2_2n, 128, 0, compute_stream>>>(
                            d_exl3_a1_rot_, d_topk_ids, d_experts, d_partials, FF, L, K, E, k_grid2,
                            d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, 1, K, add_to_y, d_early_stop);
                        break;
                }
            } else {
                const dim3 g_w2(L >> 6, k_grid2, K);
                switch (w2_mode) {
                    case 2:
                        nemochonk_exl3_moe_splitk_kernel<true, 2, NT, FUSED><<<g_w2, 128, 0, compute_stream>>>(
                            d_exl3_a1_rot_, d_topk_ids, d_experts, d_partials, FF, L, K, E, k_grid2,
                            d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, 1, K, add_to_y, d_early_stop);
                        break;
                    case 3:
                        nemochonk_exl3_moe_splitk_kernel<true, 3, NT, FUSED><<<g_w2, 128, 0, compute_stream>>>(
                            d_exl3_a1_rot_, d_topk_ids, d_experts, d_partials, FF, L, K, E, k_grid2,
                            d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, 1, K, add_to_y, d_early_stop);
                        break;
                    case 15:
                        nemochonk_exl3_moe_splitk_kernel<true, 15, NT, FUSED><<<g_w2, 128, 0, compute_stream>>>(
                            d_exl3_a1_rot_, d_topk_ids, d_experts, d_partials, FF, L, K, E, k_grid2,
                            d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, 1, K, add_to_y, d_early_stop);
                        break;
                    case 23:
                        nemochonk_exl3_moe_splitk_kernel<true, 23, NT, FUSED><<<g_w2, 128, 0, compute_stream>>>(
                            d_exl3_a1_rot_, d_topk_ids, d_experts, d_partials, FF, L, K, E, k_grid2,
                            d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, 1, K, add_to_y, d_early_stop);
                        break;
                    case 215:
                        nemochonk_exl3_moe_splitk_kernel<true, 215, NT, FUSED><<<g_w2, 128, 0, compute_stream>>>(
                            d_exl3_a1_rot_, d_topk_ids, d_experts, d_partials, FF, L, K, E, k_grid2,
                            d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, 1, K, add_to_y, d_early_stop);
                        break;
                    case 253:
                        nemochonk_exl3_moe_splitk_kernel<true, 253, NT, FUSED><<<g_w2, 128, 0, compute_stream>>>(
                            d_exl3_a1_rot_, d_topk_ids, d_experts, d_partials, FF, L, K, E, k_grid2,
                            d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, 1, K, add_to_y, d_early_stop);
                        break;
                    default:
                        nemochonk_exl3_moe_splitk_kernel<true, 0, NT, FUSED><<<g_w2, 128, 0, compute_stream>>>(
                            d_exl3_a1_rot_, d_topk_ids, d_experts, d_partials, FF, L, K, E, k_grid2,
                            d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, 1, K, add_to_y, d_early_stop);
                        break;
                }
            }
            HF_CUDA_CHECK(cudaPeekAtLastError());
        };
        if (use_w2_fused_sk) {
            if (use_nt) launch_m1.template operator()<true, true, true>();
            else        launch_m1.template operator()<false, true, true>();
        } else {
            if (use_2b_vara) {
                if (use_nt) launch_m1.template operator()<true, false, true>();
                else        launch_m1.template operator()<false, false, true>();
            } else {
                if (use_nt) launch_m1.template operator()<true, false, false>();
                else        launch_m1.template operator()<false, false, false>();
            }
            nc_launch_exl3_w2_reduce(
                d_partials, d_topk_ids, d_topk_weights, d_experts, d_y_out_f32,
                L, 1, K, E, k_grid2, add_to_y, use_w2_red_10w, nullptr, compute_stream, d_early_stop);
        }
        return;
    }

    // Fast GPU-grouped multi-token path for M=2..8 MTP verify:
    // Groups duplicate expert visits on-GPU (1 warp, zero host syncs) and optionally
    // splits into two buckets (NEFON_EXL3_MOE_TWOBUCKET=1):
    //   - cnt==1 -> uniq1 (<MAX_M=1>, 1.5 KiB s_x, NO a1_lds, 2-deep 2b prefetch!)
    //   - cnt>=2 -> uniq_m (grid.z <= total_pairs / 2, cuts dead multi-token CTAs by 50%!)
    // Retains 4-pair group capacity at M=5..7 (opt-out: NEFON_MOE_VERIFY_FORCE_M8=1) so W1 stays
    // at 6 KiB LDS and W2 keeps the fast 2-output kernel.
    // Pre-rotates (pair, 128-col chunk) ONCE in parallel with block 0 grouping into W2 partial
    // scratch (opt-out: NEFON_MOE_VERIFY_PREROT=0).
    static const bool env_force_m8 = parse_bool_env("NEFON_MOE_VERIFY_FORCE_M8", false);
    static const bool env_verify_prerot = parse_bool_env("NEFON_MOE_VERIFY_PREROT", true);
    const int grp_max_m = (M <= 4) ? M : ((!env_force_m8 && M <= 7) ? 4 : EXL3_GRP_MAX_M);
    const size_t grp_smem_bytes = size_t(grp_max_m) * size_t(L) * sizeof(half);
    const size_t u1_smem_bytes  = size_t(L) * sizeof(half);
    if (M >= 2 && have_plan_prefix && total_pairs <= EXL3_GRP_MAX_PAIRS && grp_smem_bytes <= 32768ULL) {
        const size_t x_rot_verify_bytes = size_t(total_pairs) * size_t(L) * sizeof(half);
        const bool use_verify_prerot =
            env_verify_prerot && ((L & 127) == 0) &&
            (partials_cap_floats * sizeof(float) >= x_rot_verify_bytes);
        half* d_x_rot_verify = use_verify_prerot ? reinterpret_cast<half*>(d_partials) : nullptr;
        if (use_verify_prerot) {
            const int g_grp = 1 + total_pairs * (L >> 7);
            nemochonk_exl3_moe_group_experts_and_prerot_kernel<<<g_grp, 32, 0, compute_stream>>>(
                d_topk_ids, d_plan, d_x_f32, d_experts, d_x_rot_verify, total_pairs, L, K, E, grp_max_m);
        } else {
            nemochonk_exl3_moe_group_experts_kernel<<<1, 32, 0, compute_stream>>>(
                d_topk_ids, d_plan, total_pairs, E, grp_max_m);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());

        const Exl3GroupPlanView plan_view{
            &d_plan->num_uniq, d_plan->uniq_e, d_plan->uniq_cnt, &d_plan->uniq_pairs[0][0], nullptr, nullptr};
        const Exl3GroupPlanView plan_view_m{
            &d_plan->num_uniq_m, d_plan->uniq_e, d_plan->uniq_cnt, &d_plan->uniq_pairs[0][0], nullptr, d_plan->uniq_m_idx};
        const int max_nm_grid = std::max(1, total_pairs / 2);
        const bool use_2n_w2_mb = exl3_moe_w2_2n_mb_ && (grp_max_m <= 4) && ((L & 127) == 0);
        const bool use_2n_w2_u1 = exl3_moe_w2_2n_mb_ && ((L & 127) == 0);
        // W38-2 (2b-1): Opt-in persistent fat MoE decode CTAs (0 = legacy grid, 1 = 4*WGP=192 CTAs, 0 dead CTAs, 0 extra VRAM).
        static const bool env_persistent_decode = parse_bool_env("NEFON_EXL3_MOE_PERSISTENT_DECODE", false);
        static const int persist_wgp_count = []() {
            int dev = 0;
            cudaDeviceProp prop{};
            if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                prop.multiProcessorCount > 0) {
                return prop.multiProcessorCount;
            }
            return 48;
        }();
        const int persist_target_ctas = std::max(96, persist_wgp_count * 4);
        const int n_nb_w1 = FF >> 7;
        const int n_nb_w2 = L >> 7;
        const int grp_u_cap = use_twobucket ? max_nm_grid : total_pairs;
        const bool use_persist_w1 = env_persistent_decode && (n_nb_w1 > 0);
        const bool use_persist_w2 = env_persistent_decode && (n_nb_w2 > 0) && use_2n_w2_mb && (!use_twobucket || use_2n_w2_u1);
        const dim3 g_w1(use_persist_w1 ? std::min(grp_u_cap * n_nb_w1, persist_target_ctas) : n_nb_w1,
                        use_persist_w1 ? 1 : grp_u_cap);
        const dim3 g_w1_1(use_persist_w1 ? std::min(total_pairs * n_nb_w1, persist_target_ctas) : n_nb_w1,
                          use_persist_w1 ? 1 : total_pairs);
        const dim3 g_w2(L >> 6, k_grid2, grp_u_cap);
        const dim3 g_w2_1_1n(L >> 6, k_grid2, total_pairs);
        const int kt_per_w2 = ((FF >> 4) + k_grid2 - 1) / k_grid2;
        const size_t a1_lds_bytes = size_t(grp_max_m) * size_t(kt_per_w2) * 16ULL * sizeof(half);
        const bool use_a1_lds = exl3_moe_w2_a1_lds_ && (a1_lds_bytes <= 16384ULL);
        const int32_t* w2_u1_other_n  = use_w2_fused_sk ? &d_plan->num_uniq_m : nullptr;
        const int      w2_u1_other_m  = use_w2_fused_sk ? (use_2n_w2_mb ? 1 : 2) : 0;
        const int32_t* w2_grp_other_n = (use_twobucket && use_w2_fused_sk) ? &d_plan->num_uniq1 : nullptr;
        const int      w2_grp_other_m = (use_twobucket && use_w2_fused_sk) ? (use_2n_w2_u1 ? 1 : 2) : 0;
        const size_t w2_grp_smem = std::max<size_t>(
            use_a1_lds ? a1_lds_bytes : 0ULL,
            use_w2_fused_sk ? (8ULL * 128ULL * sizeof(float)) : 0ULL);

        auto launch_grp = [&]<bool NT, bool FUSED, bool VARA2>() {
            auto launch_w1_u1 = [&]<bool PREROT>() {
                if (use_2n_w1) {
                    switch (w1_mode) {
                        case 2:
                            nemochonk_exl3_moe_w1_fused_uniq1_2n_kernel<2, NT, VARA2, PREROT><<<g_w1_1, 128, u1_smem_bytes, compute_stream>>>(
                                d_x_f32, &d_plan->num_uniq1, d_plan->uniq1_e, d_plan->uniq1_pair, d_experts,
                                d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_x_rot_verify, use_persist_w1);
                            break;
                        case 3:
                            nemochonk_exl3_moe_w1_fused_uniq1_2n_kernel<3, NT, true, PREROT><<<g_w1_1, 128, u1_smem_bytes, compute_stream>>>(
                                d_x_f32, &d_plan->num_uniq1, d_plan->uniq1_e, d_plan->uniq1_pair, d_experts,
                                d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_x_rot_verify, use_persist_w1);
                            break;
                        case 15:
                            nemochonk_exl3_moe_w1_fused_uniq1_2n_kernel<15, NT, true, PREROT><<<g_w1_1, 128, u1_smem_bytes, compute_stream>>>(
                                d_x_f32, &d_plan->num_uniq1, d_plan->uniq1_e, d_plan->uniq1_pair, d_experts,
                                d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_x_rot_verify, use_persist_w1);
                            break;
                        case 23:
                            nemochonk_exl3_moe_w1_fused_uniq1_2n_kernel<23, NT, VARA2, PREROT><<<g_w1_1, 128, u1_smem_bytes, compute_stream>>>(
                                d_x_f32, &d_plan->num_uniq1, d_plan->uniq1_e, d_plan->uniq1_pair, d_experts,
                                d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_x_rot_verify, use_persist_w1);
                            break;
                        case 215:
                            nemochonk_exl3_moe_w1_fused_uniq1_2n_kernel<215, NT, VARA2, PREROT><<<g_w1_1, 128, u1_smem_bytes, compute_stream>>>(
                                d_x_f32, &d_plan->num_uniq1, d_plan->uniq1_e, d_plan->uniq1_pair, d_experts,
                                d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_x_rot_verify, use_persist_w1);
                            break;
                        case 253:
                            nemochonk_exl3_moe_w1_fused_uniq1_2n_kernel<253, NT, true, PREROT><<<g_w1_1, 128, u1_smem_bytes, compute_stream>>>(
                                d_x_f32, &d_plan->num_uniq1, d_plan->uniq1_e, d_plan->uniq1_pair, d_experts,
                                d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_x_rot_verify, use_persist_w1);
                            break;
                        default:
                            nemochonk_exl3_moe_w1_fused_uniq1_2n_kernel<0, NT, true, PREROT><<<g_w1_1, 128, u1_smem_bytes, compute_stream>>>(
                                d_x_f32, &d_plan->num_uniq1, d_plan->uniq1_e, d_plan->uniq1_pair, d_experts,
                                d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_x_rot_verify, use_persist_w1);
                            break;
                    }
                    return;
                }
                switch (w1_mode) {
                    case 2:
                        nemochonk_exl3_moe_w1_fused_uniq1_kernel<2, NT, VARA2, PREROT><<<g_w1_1, 256, u1_smem_bytes, compute_stream>>>(
                            d_x_f32, &d_plan->num_uniq1, d_plan->uniq1_e, d_plan->uniq1_pair, d_experts,
                            d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_x_rot_verify, use_persist_w1);
                        break;
                    case 3:
                        nemochonk_exl3_moe_w1_fused_uniq1_kernel<3, NT, true, PREROT><<<g_w1_1, 256, u1_smem_bytes, compute_stream>>>(
                            d_x_f32, &d_plan->num_uniq1, d_plan->uniq1_e, d_plan->uniq1_pair, d_experts,
                            d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_x_rot_verify, use_persist_w1);
                        break;
                    case 15:
                        nemochonk_exl3_moe_w1_fused_uniq1_kernel<15, NT, true, PREROT><<<g_w1_1, 256, u1_smem_bytes, compute_stream>>>(
                            d_x_f32, &d_plan->num_uniq1, d_plan->uniq1_e, d_plan->uniq1_pair, d_experts,
                            d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_x_rot_verify, use_persist_w1);
                        break;
                    case 23:
                        nemochonk_exl3_moe_w1_fused_uniq1_kernel<23, NT, VARA2, PREROT><<<g_w1_1, 256, u1_smem_bytes, compute_stream>>>(
                            d_x_f32, &d_plan->num_uniq1, d_plan->uniq1_e, d_plan->uniq1_pair, d_experts,
                            d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_x_rot_verify, use_persist_w1);
                        break;
                    case 215:
                        nemochonk_exl3_moe_w1_fused_uniq1_kernel<215, NT, VARA2, PREROT><<<g_w1_1, 256, u1_smem_bytes, compute_stream>>>(
                            d_x_f32, &d_plan->num_uniq1, d_plan->uniq1_e, d_plan->uniq1_pair, d_experts,
                            d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_x_rot_verify, use_persist_w1);
                        break;
                    case 253:
                        nemochonk_exl3_moe_w1_fused_uniq1_kernel<253, NT, true, PREROT><<<g_w1_1, 256, u1_smem_bytes, compute_stream>>>(
                            d_x_f32, &d_plan->num_uniq1, d_plan->uniq1_e, d_plan->uniq1_pair, d_experts,
                            d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_x_rot_verify, use_persist_w1);
                        break;
                    default:
                        nemochonk_exl3_moe_w1_fused_uniq1_kernel<0, NT, true, PREROT><<<g_w1_1, 256, u1_smem_bytes, compute_stream>>>(
                            d_x_f32, &d_plan->num_uniq1, d_plan->uniq1_e, d_plan->uniq1_pair, d_experts,
                            d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_x_rot_verify, use_persist_w1);
                        break;
                }
            };
            if (use_twobucket) {
                if (use_verify_prerot) launch_w1_u1.template operator()<true>();
                else                   launch_w1_u1.template operator()<false>();
                HF_CUDA_CHECK(cudaPeekAtLastError());
            }
            const Exl3GroupPlanView& pv = use_twobucket ? plan_view_m : plan_view;
            auto launch_w1_grp = [&](auto max_m_tag) {
                constexpr int MM = decltype(max_m_tag)::value;
                auto run_p = [&]<bool PREROT>() {
                    switch (w1_mode) {
                        case 2:
                            nemochonk_exl3_moe_w1_fused_grouped_kernel<2, MM, NT, VARA2, PREROT><<<g_w1, 256, grp_smem_bytes, compute_stream>>>(
                                d_x_f32, pv, d_experts, d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_x_rot_verify, use_persist_w1);
                            break;
                        case 3:
                            nemochonk_exl3_moe_w1_fused_grouped_kernel<3, MM, NT, true, PREROT><<<g_w1, 256, grp_smem_bytes, compute_stream>>>(
                                d_x_f32, pv, d_experts, d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_x_rot_verify, use_persist_w1);
                            break;
                        case 15:
                            nemochonk_exl3_moe_w1_fused_grouped_kernel<15, MM, NT, true, PREROT><<<g_w1, 256, grp_smem_bytes, compute_stream>>>(
                                d_x_f32, pv, d_experts, d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_x_rot_verify, use_persist_w1);
                            break;
                        case 23:
                            nemochonk_exl3_moe_w1_fused_grouped_kernel<23, MM, NT, VARA2, PREROT><<<g_w1, 256, grp_smem_bytes, compute_stream>>>(
                                d_x_f32, pv, d_experts, d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_x_rot_verify, use_persist_w1);
                            break;
                        case 215:
                            nemochonk_exl3_moe_w1_fused_grouped_kernel<215, MM, NT, VARA2, PREROT><<<g_w1, 256, grp_smem_bytes, compute_stream>>>(
                                d_x_f32, pv, d_experts, d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_x_rot_verify, use_persist_w1);
                            break;
                        case 253:
                            nemochonk_exl3_moe_w1_fused_grouped_kernel<253, MM, NT, true, PREROT><<<g_w1, 256, grp_smem_bytes, compute_stream>>>(
                                d_x_f32, pv, d_experts, d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_x_rot_verify, use_persist_w1);
                            break;
                        default:
                            nemochonk_exl3_moe_w1_fused_grouped_kernel<0, MM, NT, true, PREROT><<<g_w1, 256, grp_smem_bytes, compute_stream>>>(
                                d_x_f32, pv, d_experts, d_exl3_a1_rot_, L, FF, K, E, cfg_.squared_relu_tanh_clamp_scale, d_x_rot_verify, use_persist_w1);
                            break;
                    }
                };
                if (use_verify_prerot) run_p.template operator()<true>();
                else                   run_p.template operator()<false>();
            };
            auto launch_w2_grp = [&](auto max_m_tag) {
                constexpr int MM = decltype(max_m_tag)::value;
                if constexpr (MM <= 4) {
                    if (use_2n_w2_mb) {
                        const int p_uk_grp = std::min(k_grid2 * grp_u_cap, std::max(1, persist_target_ctas / n_nb_w2));
                        const dim3 g_w2_2n(n_nb_w2,
                                           use_persist_w2 ? p_uk_grp : k_grid2,
                                           use_persist_w2 ? 1 : grp_u_cap);
                        switch (w2_mode) {
                            case 2:
                                nemochonk_exl3_moe_w2_splitk_2n_grouped_kernel<2, MM, NT, FUSED, VARA2><<<g_w2_2n, 128, w2_grp_smem, compute_stream>>>(
                                    d_exl3_a1_rot_, pv, d_experts, d_partials, FF, L, total_pairs, E, k_grid2,
                                    d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, M, K, add_to_y, use_a1_lds, exl3_moe_w2_xpref_,
                                    w2_grp_other_n, w2_grp_other_m, use_persist_w2);
                                break;
                            case 3:
                                nemochonk_exl3_moe_w2_splitk_2n_grouped_kernel<3, MM, NT, FUSED, true><<<g_w2_2n, 128, w2_grp_smem, compute_stream>>>(
                                    d_exl3_a1_rot_, pv, d_experts, d_partials, FF, L, total_pairs, E, k_grid2,
                                    d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, M, K, add_to_y, use_a1_lds, exl3_moe_w2_xpref_,
                                    w2_grp_other_n, w2_grp_other_m, use_persist_w2);
                                break;
                            case 15:
                                nemochonk_exl3_moe_w2_splitk_2n_grouped_kernel<15, MM, NT, FUSED, true><<<g_w2_2n, 128, w2_grp_smem, compute_stream>>>(
                                    d_exl3_a1_rot_, pv, d_experts, d_partials, FF, L, total_pairs, E, k_grid2,
                                    d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, M, K, add_to_y, use_a1_lds, exl3_moe_w2_xpref_,
                                    w2_grp_other_n, w2_grp_other_m, use_persist_w2);
                                break;
                            case 23:
                                nemochonk_exl3_moe_w2_splitk_2n_grouped_kernel<23, MM, NT, FUSED, VARA2><<<g_w2_2n, 128, w2_grp_smem, compute_stream>>>(
                                    d_exl3_a1_rot_, pv, d_experts, d_partials, FF, L, total_pairs, E, k_grid2,
                                    d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, M, K, add_to_y, use_a1_lds, exl3_moe_w2_xpref_,
                                    w2_grp_other_n, w2_grp_other_m, use_persist_w2);
                                break;
                            case 215:
                                nemochonk_exl3_moe_w2_splitk_2n_grouped_kernel<215, MM, NT, FUSED, VARA2><<<g_w2_2n, 128, w2_grp_smem, compute_stream>>>(
                                    d_exl3_a1_rot_, pv, d_experts, d_partials, FF, L, total_pairs, E, k_grid2,
                                    d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, M, K, add_to_y, use_a1_lds, exl3_moe_w2_xpref_,
                                    w2_grp_other_n, w2_grp_other_m, use_persist_w2);
                                break;
                            case 253:
                                nemochonk_exl3_moe_w2_splitk_2n_grouped_kernel<253, MM, NT, FUSED, true><<<g_w2_2n, 128, w2_grp_smem, compute_stream>>>(
                                    d_exl3_a1_rot_, pv, d_experts, d_partials, FF, L, total_pairs, E, k_grid2,
                                    d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, M, K, add_to_y, use_a1_lds, exl3_moe_w2_xpref_,
                                    w2_grp_other_n, w2_grp_other_m, use_persist_w2);
                                break;
                            default:
                                nemochonk_exl3_moe_w2_splitk_2n_grouped_kernel<0, MM, NT, FUSED, true><<<g_w2_2n, 128, w2_grp_smem, compute_stream>>>(
                                    d_exl3_a1_rot_, pv, d_experts, d_partials, FF, L, total_pairs, E, k_grid2,
                                    d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, M, K, add_to_y, use_a1_lds, exl3_moe_w2_xpref_,
                                    w2_grp_other_n, w2_grp_other_m, use_persist_w2);
                                break;
                        }
                        return;
                    }
                }
                switch (w2_mode) {
                    case 2:
                        nemochonk_exl3_moe_w2_splitk_grouped_kernel<2, MM, NT, FUSED, VARA2><<<g_w2, 128, w2_grp_smem, compute_stream>>>(
                            d_exl3_a1_rot_, pv, d_experts, d_partials, FF, L, total_pairs, E, k_grid2,
                            d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, M, K, add_to_y, use_a1_lds, exl3_moe_w2_xpref_,
                            w2_grp_other_n, w2_grp_other_m);
                        break;
                    case 3:
                        nemochonk_exl3_moe_w2_splitk_grouped_kernel<3, MM, NT, FUSED, true><<<g_w2, 128, w2_grp_smem, compute_stream>>>(
                            d_exl3_a1_rot_, pv, d_experts, d_partials, FF, L, total_pairs, E, k_grid2,
                            d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, M, K, add_to_y, use_a1_lds, exl3_moe_w2_xpref_,
                            w2_grp_other_n, w2_grp_other_m);
                        break;
                    case 15:
                        nemochonk_exl3_moe_w2_splitk_grouped_kernel<15, MM, NT, FUSED, true><<<g_w2, 128, w2_grp_smem, compute_stream>>>(
                            d_exl3_a1_rot_, pv, d_experts, d_partials, FF, L, total_pairs, E, k_grid2,
                            d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, M, K, add_to_y, use_a1_lds, exl3_moe_w2_xpref_,
                            w2_grp_other_n, w2_grp_other_m);
                        break;
                    case 23:
                        nemochonk_exl3_moe_w2_splitk_grouped_kernel<23, MM, NT, FUSED, VARA2><<<g_w2, 128, w2_grp_smem, compute_stream>>>(
                            d_exl3_a1_rot_, pv, d_experts, d_partials, FF, L, total_pairs, E, k_grid2,
                            d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, M, K, add_to_y, use_a1_lds, exl3_moe_w2_xpref_,
                            w2_grp_other_n, w2_grp_other_m);
                        break;
                    case 215:
                        nemochonk_exl3_moe_w2_splitk_grouped_kernel<215, MM, NT, FUSED, VARA2><<<g_w2, 128, w2_grp_smem, compute_stream>>>(
                            d_exl3_a1_rot_, pv, d_experts, d_partials, FF, L, total_pairs, E, k_grid2,
                            d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, M, K, add_to_y, use_a1_lds, exl3_moe_w2_xpref_,
                            w2_grp_other_n, w2_grp_other_m);
                        break;
                    case 253:
                        nemochonk_exl3_moe_w2_splitk_grouped_kernel<253, MM, NT, FUSED, true><<<g_w2, 128, w2_grp_smem, compute_stream>>>(
                            d_exl3_a1_rot_, pv, d_experts, d_partials, FF, L, total_pairs, E, k_grid2,
                            d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, M, K, add_to_y, use_a1_lds, exl3_moe_w2_xpref_,
                            w2_grp_other_n, w2_grp_other_m);
                        break;
                    default:
                        nemochonk_exl3_moe_w2_splitk_grouped_kernel<0, MM, NT, FUSED, true><<<g_w2, 128, w2_grp_smem, compute_stream>>>(
                            d_exl3_a1_rot_, pv, d_experts, d_partials, FF, L, total_pairs, E, k_grid2,
                            d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, M, K, add_to_y, use_a1_lds, exl3_moe_w2_xpref_,
                            w2_grp_other_n, w2_grp_other_m);
                        break;
                }
            };
            auto dispatch_mm = [&](auto&& fn) {
                if (grp_max_m == 2)      fn(std::integral_constant<int, 2>{});
                else if (grp_max_m == 3) fn(std::integral_constant<int, 3>{});
                else if (grp_max_m == 4) fn(std::integral_constant<int, 4>{});
                else                     fn(std::integral_constant<int, EXL3_GRP_MAX_M>{});
            };
            dispatch_mm(launch_w1_grp);
            HF_CUDA_CHECK(cudaPeekAtLastError());

            if (use_twobucket) {
                if (use_2n_w2_u1) {
                    const int p_uk_u1 = std::min(k_grid2 * total_pairs, std::max(1, persist_target_ctas / n_nb_w2));
                    const dim3 g_w2_1_2n(n_nb_w2,
                                         use_persist_w2 ? p_uk_u1 : k_grid2,
                                         use_persist_w2 ? 1 : total_pairs);
                    switch (w2_mode) {
                        case 2:
                            nemochonk_exl3_moe_w2_splitk_2n_uniq1_kernel<2, NT, VARA2, FUSED><<<g_w2_1_2n, 128, 0, compute_stream>>>(
                                d_exl3_a1_rot_, &d_plan->num_uniq1, d_plan->uniq1_e, d_plan->uniq1_pair, d_experts,
                                d_partials, FF, L, total_pairs, E, k_grid2,
                                d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, M, K, add_to_y,
                                w2_u1_other_n, w2_u1_other_m, use_persist_w2);
                            break;
                        case 3:
                            nemochonk_exl3_moe_w2_splitk_2n_uniq1_kernel<3, NT, true, FUSED><<<g_w2_1_2n, 128, 0, compute_stream>>>(
                                d_exl3_a1_rot_, &d_plan->num_uniq1, d_plan->uniq1_e, d_plan->uniq1_pair, d_experts,
                                d_partials, FF, L, total_pairs, E, k_grid2,
                                d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, M, K, add_to_y,
                                w2_u1_other_n, w2_u1_other_m, use_persist_w2);
                            break;
                        case 15:
                            nemochonk_exl3_moe_w2_splitk_2n_uniq1_kernel<15, NT, true, FUSED><<<g_w2_1_2n, 128, 0, compute_stream>>>(
                                d_exl3_a1_rot_, &d_plan->num_uniq1, d_plan->uniq1_e, d_plan->uniq1_pair, d_experts,
                                d_partials, FF, L, total_pairs, E, k_grid2,
                                d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, M, K, add_to_y,
                                w2_u1_other_n, w2_u1_other_m, use_persist_w2);
                            break;
                        case 23:
                            nemochonk_exl3_moe_w2_splitk_2n_uniq1_kernel<23, NT, VARA2, FUSED><<<g_w2_1_2n, 128, 0, compute_stream>>>(
                                d_exl3_a1_rot_, &d_plan->num_uniq1, d_plan->uniq1_e, d_plan->uniq1_pair, d_experts,
                                d_partials, FF, L, total_pairs, E, k_grid2,
                                d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, M, K, add_to_y,
                                w2_u1_other_n, w2_u1_other_m, use_persist_w2);
                            break;
                        case 215:
                            nemochonk_exl3_moe_w2_splitk_2n_uniq1_kernel<215, NT, VARA2, FUSED><<<g_w2_1_2n, 128, 0, compute_stream>>>(
                                d_exl3_a1_rot_, &d_plan->num_uniq1, d_plan->uniq1_e, d_plan->uniq1_pair, d_experts,
                                d_partials, FF, L, total_pairs, E, k_grid2,
                                d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, M, K, add_to_y,
                                w2_u1_other_n, w2_u1_other_m, use_persist_w2);
                            break;
                        case 253:
                            nemochonk_exl3_moe_w2_splitk_2n_uniq1_kernel<253, NT, true, FUSED><<<g_w2_1_2n, 128, 0, compute_stream>>>(
                                d_exl3_a1_rot_, &d_plan->num_uniq1, d_plan->uniq1_e, d_plan->uniq1_pair, d_experts,
                                d_partials, FF, L, total_pairs, E, k_grid2,
                                d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, M, K, add_to_y,
                                w2_u1_other_n, w2_u1_other_m, use_persist_w2);
                            break;
                        default:
                            nemochonk_exl3_moe_w2_splitk_2n_uniq1_kernel<0, NT, true, FUSED><<<g_w2_1_2n, 128, 0, compute_stream>>>(
                                d_exl3_a1_rot_, &d_plan->num_uniq1, d_plan->uniq1_e, d_plan->uniq1_pair, d_experts,
                                d_partials, FF, L, total_pairs, E, k_grid2,
                                d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, M, K, add_to_y,
                                w2_u1_other_n, w2_u1_other_m, use_persist_w2);
                            break;
                    }
                } else {
                    switch (w2_mode) {
                        case 2:
                            nemochonk_exl3_moe_w2_splitk_uniq1_kernel<2, NT, VARA2, FUSED><<<g_w2_1_1n, 128, 0, compute_stream>>>(
                                d_exl3_a1_rot_, &d_plan->num_uniq1, d_plan->uniq1_e, d_plan->uniq1_pair, d_experts,
                                d_partials, FF, L, total_pairs, E, k_grid2,
                                d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, M, K, add_to_y,
                                w2_u1_other_n, w2_u1_other_m);
                            break;
                        case 3:
                            nemochonk_exl3_moe_w2_splitk_uniq1_kernel<3, NT, true, FUSED><<<g_w2_1_1n, 128, 0, compute_stream>>>(
                                d_exl3_a1_rot_, &d_plan->num_uniq1, d_plan->uniq1_e, d_plan->uniq1_pair, d_experts,
                                d_partials, FF, L, total_pairs, E, k_grid2,
                                d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, M, K, add_to_y,
                                w2_u1_other_n, w2_u1_other_m);
                            break;
                        case 15:
                            nemochonk_exl3_moe_w2_splitk_uniq1_kernel<15, NT, true, FUSED><<<g_w2_1_1n, 128, 0, compute_stream>>>(
                                d_exl3_a1_rot_, &d_plan->num_uniq1, d_plan->uniq1_e, d_plan->uniq1_pair, d_experts,
                                d_partials, FF, L, total_pairs, E, k_grid2,
                                d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, M, K, add_to_y,
                                w2_u1_other_n, w2_u1_other_m);
                            break;
                        case 23:
                            nemochonk_exl3_moe_w2_splitk_uniq1_kernel<23, NT, VARA2, FUSED><<<g_w2_1_1n, 128, 0, compute_stream>>>(
                                d_exl3_a1_rot_, &d_plan->num_uniq1, d_plan->uniq1_e, d_plan->uniq1_pair, d_experts,
                                d_partials, FF, L, total_pairs, E, k_grid2,
                                d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, M, K, add_to_y,
                                w2_u1_other_n, w2_u1_other_m);
                            break;
                        case 215:
                            nemochonk_exl3_moe_w2_splitk_uniq1_kernel<215, NT, VARA2, FUSED><<<g_w2_1_1n, 128, 0, compute_stream>>>(
                                d_exl3_a1_rot_, &d_plan->num_uniq1, d_plan->uniq1_e, d_plan->uniq1_pair, d_experts,
                                d_partials, FF, L, total_pairs, E, k_grid2,
                                d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, M, K, add_to_y,
                                w2_u1_other_n, w2_u1_other_m);
                            break;
                        case 253:
                            nemochonk_exl3_moe_w2_splitk_uniq1_kernel<253, NT, true, FUSED><<<g_w2_1_1n, 128, 0, compute_stream>>>(
                                d_exl3_a1_rot_, &d_plan->num_uniq1, d_plan->uniq1_e, d_plan->uniq1_pair, d_experts,
                                d_partials, FF, L, total_pairs, E, k_grid2,
                                d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, M, K, add_to_y,
                                w2_u1_other_n, w2_u1_other_m);
                            break;
                        default:
                            nemochonk_exl3_moe_w2_splitk_uniq1_kernel<0, NT, true, FUSED><<<g_w2_1_1n, 128, 0, compute_stream>>>(
                                d_exl3_a1_rot_, &d_plan->num_uniq1, d_plan->uniq1_e, d_plan->uniq1_pair, d_experts,
                                d_partials, FF, L, total_pairs, E, k_grid2,
                                d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, M, K, add_to_y,
                                w2_u1_other_n, w2_u1_other_m);
                            break;
                    }
                }
                HF_CUDA_CHECK(cudaPeekAtLastError());
            }
            dispatch_mm(launch_w2_grp);
            HF_CUDA_CHECK(cudaPeekAtLastError());
        };
        if (use_w2_fused_sk) {
            if (use_nt) launch_grp.template operator()<true, true, true>();
            else        launch_grp.template operator()<false, true, true>();
        } else {
            if (use_2b_vara) {
                if (use_nt) launch_grp.template operator()<true, false, true>();
                else        launch_grp.template operator()<false, false, true>();
            } else {
                if (use_nt) launch_grp.template operator()<true, false, false>();
                else        launch_grp.template operator()<false, false, false>();
            }
            nc_launch_exl3_w2_reduce(
                d_partials, d_topk_ids, d_topk_weights, d_experts, d_y_out_f32,
                L, M, K, E, k_grid2, add_to_y, use_w2_red_10w, nullptr, compute_stream);
        }
        return;
    }

    // Fallback 5-kernel (4-kernel with FUSED_SK=1) split-K path (for extraordinarily large L > 16384 or total_pairs > 272)
    if (d_exl3_x_rot_ == nullptr) {
        throw std::runtime_error("NemoChonkMoePool: fallback 5-kernel EXL3 MoE path reached with reclaimed d_exl3_x_rot_");
    }
    const int max_kg1 = std::max(1, static_cast<int>(partials_cap_floats / (size_t(total_pairs) * size_t(FF))));
    const int k_grid1 = std::min({(M == 1) ? 2 : 1, std::max(1, L >> 4), max_kg1});

    nemochonk_exl3_moe_prerot_x_kernel<<<dim3(((L >> 7) + 3) / 4, total_pairs), 128, 0, compute_stream>>>(
        d_x_f32, d_topk_ids, d_experts, d_exl3_x_rot_, L, K, E);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    nemochonk_exl3_moe_splitk_kernel<false, 0, false><<<dim3(FF >> 6, k_grid1, total_pairs), 128, 0, compute_stream>>>(
        d_exl3_x_rot_, d_topk_ids, d_experts, d_partials, L, FF, total_pairs, E, k_grid1);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    nemochonk_exl3_moe_w1_reduce_relu2_rot_kernel<<<dim3(((FF >> 7) + 3) / 4, total_pairs), 128, 0, compute_stream>>>(
        d_partials, d_topk_ids, d_experts, d_exl3_a1_rot_, FF, total_pairs, E, k_grid1,
        cfg_.squared_relu_tanh_clamp_scale);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    if (use_w2_fused_sk) {
        nemochonk_exl3_moe_splitk_kernel<true, 0, false, true><<<dim3(L >> 6, k_grid2, total_pairs), 128, 0, compute_stream>>>(
            d_exl3_a1_rot_, d_topk_ids, d_experts, d_partials, FF, L, total_pairs, E, k_grid2,
            d_topk_ids, d_topk_weights, d_y_out_f32, d_exl3_w2_done_, M, K, add_to_y);
        HF_CUDA_CHECK(cudaPeekAtLastError());
    } else {
        nemochonk_exl3_moe_splitk_kernel<true, 0, false, false><<<dim3(L >> 6, k_grid2, total_pairs), 128, 0, compute_stream>>>(
            d_exl3_a1_rot_, d_topk_ids, d_experts, d_partials, FF, L, total_pairs, E, k_grid2);
        HF_CUDA_CHECK(cudaPeekAtLastError());

        nc_launch_exl3_w2_reduce(
            d_partials, d_topk_ids, d_topk_weights, d_experts, d_y_out_f32,
            L, M, K, E, k_grid2, add_to_y, use_w2_red_10w, nullptr, compute_stream);
    }
}

bool NemoChonkMoePool::can_use_exl3_prefill_grouped(int layer_idx, int M) const noexcept {
    if (!is_layer_gpu_direct_exl3(layer_idx) || !exl3_prefill_grouped_) return false;
    if (M <= EXL3_GPU_BATCH_MAX_M) return false;
    if (layer_idx < 0 || layer_idx >= static_cast<int>(layers_.size())) return false;
    const int E = layers_[size_t(layer_idx)].num_experts;
    const int L = cfg_.moe_latent_dim;
    const int FF = (layers_[size_t(layer_idx)].ff_dim > 0)
        ? layers_[size_t(layer_idx)].ff_dim
        : cfg_.moe_expert_hidden_dim;
    const int K = cfg_.moe_top_k;
    if (E <= 0 || E > EXL3_PREFILL_LDS_MAX_E || K <= 0) return false;
    if (size_t(EXL3_GRP_MAX_M) * size_t(L) * sizeof(half) > 32768ULL) return false;
    // Must be able to fit at least 16 tokens in d_exl3_ws_
    const size_t min_tp = size_t(std::min(M, 16)) * size_t(K);
    const bool fused_ok = exl3_prefill_fused_w1w2_ && exl3_prefill_wmma_mode_ != 0 &&
                          (L == 768) && ((FF & 127) == 0);
    if (fused_ok) {
        const size_t min_mt = std::min(min_tp, size_t(E) + (min_tp >> 5));
        const size_t min_plan =
            256ULL + 3ULL * ((min_mt * sizeof(int32_t) + 255ULL) & ~255ULL)
            + ((min_mt * size_t(EXL3_PF_FUSED_TILE_M) * sizeof(int32_t) + 255ULL) & ~255ULL)
            + 256ULL + 2ULL * ((min_mt * sizeof(int32_t) + 255ULL) & ~255ULL);
        const size_t min_need = exl3_prefill_atomic_y_
            ? min_plan
            : (min_plan + ((min_tp * sizeof(int32_t) + 255ULL) & ~255ULL)
                        + ((min_tp * size_t(L) * sizeof(float) + 255ULL) & ~255ULL));
        return d_exl3_ws_ != nullptr && exl3_ws_bytes_ >= min_need;
    }
    const size_t min_mt = std::min(min_tp, size_t(E) + (min_tp >> 3));
    const size_t min_need =
        256ULL + ((min_mt * (2ULL + size_t(EXL3_GRP_MAX_M)) * sizeof(int32_t) + 1023ULL) & ~255ULL) +
        ((min_tp * size_t(FF) * sizeof(half) + 255ULL) & ~255ULL) +
        ((min_tp * size_t(L) * sizeof(float) + 255ULL) & ~255ULL);
    return d_exl3_ws_ != nullptr && exl3_ws_bytes_ >= min_need;
}

static inline void nc_exl3_wmma_prefill_body(
    const Exl3PrefillCtx& ctx,
    const float* d_x_f32,
    float* d_y_out_f32,
    const int32_t* d_topk_ids,
    const float* d_topk_weights,
    int M,
    bool add_to_y,
    void* d_exl3_ws_,
    size_t exl3_ws_bytes_,
    cudaStream_t compute_stream)
{
    if (M <= 0 || d_exl3_ws_ == nullptr) return;
    const int E = ctx.E;
    const int L = ctx.L;
    const int FF = ctx.FF;
    const int K = ctx.K;
    const Exl3MoeExpertDev* d_experts = ctx.d_experts;

    static const bool env_pf_legacy_mode = parse_bool_env("NEFON_MOE_PF_LEGACY_MODE", false);
    auto pick_bits_mode = [](uint64_t mask) noexcept -> int {
        if (mask == (uint64_t{1} << 2)) return 2;
        if (mask == (uint64_t{1} << 3)) return 3;
        if (mask == (uint64_t{1} << 15)) return 15;
        if (mask != 0 && (mask & ~((uint64_t{1} << 2) | (uint64_t{1} << 3))) == 0) return 23;
        if (mask != 0 && (mask & ~((uint64_t{1} << 2) | (uint64_t{1} << 15))) == 0) return 215;
        if (!env_pf_legacy_mode && mask != 0 &&
            (mask & ~((uint64_t{1} << 25) | (uint64_t{1} << 3))) == 0) return 253;
        return 0;
    };
    const int w1_mode = pick_bits_mode(ctx.w1_bits_mask);
    const int w2_mode = pick_bits_mode(ctx.w2_bits_mask);
    const int w12_mode = pick_bits_mode(ctx.w1_bits_mask | ctx.w2_bits_mask);

    static const int env_kg2_pf = []() {
        if (const char* s = hf::env::get("NEFON_EXL3_KG2_PREFILL"); s && s[0]) {
            return std::clamp(std::atoi(s), 1, 8);
        }
        return 0;
    }();
    const bool use_wmma = (ctx.prefill_wmma_mode == 2) ||
                          (ctx.prefill_wmma_mode == 1 && static_cast<int64_t>(M) * static_cast<int64_t>(K) * 2LL >= 5LL * static_cast<int64_t>(E));
    const bool use_fused = use_wmma && ctx.prefill_fused_w1w2 &&
                           (L == 768) && ((FF & 127) == 0) && (E <= EXL3_PREFILL_LDS_MAX_E) &&
                           (env_kg2_pf <= 1);
    const bool use_atomic_y = use_fused && ctx.prefill_atomic_y;
    const bool use_pf_nt = ctx.prefill_nt;
    const bool use_2b_vara = ctx.moe_2b_vara;
    const bool use_w2_red_10w = ctx.moe_w2_red_10w;
    const float clamp_scale_pf = ctx.clamp_scale;

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
    static const bool env_moe_bias_free = parse_bool_env("NEFON_EXL3_MOE_BIAS_FREE",
#if defined(NEFON_HIP_WMMA_GFX11)
        true
#else
        false
#endif
    );
#else
    constexpr bool env_moe_bias_free = false;
#endif
    const bool use_bf = env_moe_bias_free && use_wmma && !use_fused;
    const bool use_tm128 = nc_exl3_env_pf_tm128() && use_wmma && !use_fused &&
                           ((L & 127) == 0) && ((FF & 127) == 0) && (M >= 1024);

    int k_grid2 = use_fused ? 1 : ((env_kg2_pf > 0) ? env_kg2_pf : ((M <= 128) ? 2 : 1));
    k_grid2 = std::min(k_grid2, std::max(1, use_wmma ? (FF >> 7) : (FF >> 4)));
    const int tile_m = use_fused ? EXL3_PF_FUSED_TILE_M : (use_tm128 ? EXL3_PF_TILE_M_128 : (use_wmma ? EXL3_PF_TILE_M : EXL3_GRP_MAX_M));
    const int tile_shift = use_fused ? 5 : (use_tm128 ? 7 : (use_wmma ? 6 : 3));

    const int env_prefill_tiled_groups_mode = nc_exl3_env_pf_tiled_mode();
    const bool mall_cap_on = nc_exl3_env_moe_mall_cap();
    const int env_max_grp_pairs = nc_exl3_env_pf_max_grp_pairs_for_ff(FF);
    const bool use_pf16 = nc_exl3_env_pf_partials_f16() && use_tm128;
    const size_t tiled_partial_bytes = use_pf16 ? sizeof(half) : sizeof(float);
    auto align256 = [](size_t n) noexcept -> size_t { return (n + 255ULL) & ~255ULL; };
    auto chunk_ws_bytes = [&](int mc, int kg2) noexcept -> size_t {
        const size_t tp = size_t(mc) * size_t(K);
        const size_t mt = std::min(tp, size_t(E) + (tp >> tile_shift));
        if (use_fused) {
            const size_t plan_b =
                align256(sizeof(int32_t))
                + 3ULL * align256(mt * sizeof(int32_t))
                + align256(mt * size_t(tile_m) * sizeof(int32_t))
                + align256(3ULL * sizeof(int32_t))
                + 2ULL * align256(mt * sizeof(int32_t));
            if (use_atomic_y) return plan_b;
            return plan_b
                 + align256(tp * sizeof(int32_t))
                 + align256(tp * size_t(L) * sizeof(float));
        }
        return nc_exl3_untiled_ws_bytes(tp, E, L, FF, tile_m, kg2, use_wmma, use_tm128);
    };
    auto chunk_ws_bytes_tiled = [&](int mc, int kg2, size_t gp_cap) noexcept -> size_t {
        return nc_exl3_tiled_ws_bytes(size_t(mc) * size_t(K), E, L, FF, tile_m, kg2, gp_cap, tiled_partial_bytes);
    };

    // If k_grid2 > 1 prevents fitting M in a single chunk, drop k_grid2 to 1 first.
    if (k_grid2 > 1 && chunk_ws_bytes(M, k_grid2) > exl3_ws_bytes_ &&
        chunk_ws_bytes(M, 1) <= exl3_ws_bytes_) {
        k_grid2 = 1;
    }

    auto pick_balanced_mc_cap_fn = [&](int m_tot, int kg2, auto&& ws_fn) noexcept -> int {
        if (ws_fn(m_tot, kg2) <= exl3_ws_bytes_) return m_tot;
        for (int n_passes = 2; n_passes <= 64; ++n_passes) {
            const int raw = (m_tot + n_passes - 1) / n_passes;
            const int aligned = std::max(16, ((raw + 15) / 16) * 16);
            if (aligned >= m_tot) continue;
            if (ws_fn(aligned, kg2) <= exl3_ws_bytes_) return aligned;
        }
        int cap = m_tot;
        while (cap > 16 && ws_fn(cap, kg2) > exl3_ws_bytes_) {
            cap = (cap + 1) / 2;
        }
        return cap;
    };

    int mc_cap_norm = pick_balanced_mc_cap_fn(M, k_grid2, chunk_ws_bytes);
    if (chunk_ws_bytes(mc_cap_norm, k_grid2) > exl3_ws_bytes_ && k_grid2 > 1) {
        k_grid2 = 1;
        mc_cap_norm = pick_balanced_mc_cap_fn(M, k_grid2, chunk_ws_bytes);
    }

    // Auto-enable bounded expert-tile groups when M >= 2048 and non-tiled would split M
    // (unless NEFON_MOE_PREFILL_TILED_GROUPS=0). With NEFON_EXL3_MOE_MALL_CAP=1, also enable
    // tiled micro-groups whenever tp exceeds the <=32 MiB a1_rot cap so a1_rot stays MALL-pinned.
    bool use_tiled_groups = false;
    int mc_cap = mc_cap_norm;
    size_t active_grp_pairs_cap = size_t(env_max_grp_pairs);
    const bool allow_tiled = (env_prefill_tiled_groups_mode == 1) ||
                             (env_prefill_tiled_groups_mode < 0 && M >= 2048) ||
                             (mall_cap_on && env_prefill_tiled_groups_mode != 0);
    const bool force_mall_tiled = mall_cap_on && (env_prefill_tiled_groups_mode != 0) &&
                                  (size_t(M) * size_t(K) > size_t(env_max_grp_pairs));
    if (allow_tiled && use_wmma && !use_fused &&
        (chunk_ws_bytes(M, k_grid2) > exl3_ws_bytes_ || force_mall_tiled)) {
        const size_t gp_cands[3] = {
            size_t(env_max_grp_pairs),
            size_t(std::min(env_max_grp_pairs, 4096)),
            size_t(std::min(env_max_grp_pairs, 3072))
        };
        for (int ci = 0; ci < 3; ++ci) {
            const size_t gp_c = std::max<size_t>(gp_cands[ci], size_t(tile_m));
            if (size_t(M) * size_t(K) <= gp_c) continue;
            auto ws_c = [&](int mc, int kg2) noexcept -> size_t {
                return chunk_ws_bytes_tiled(mc, kg2, gp_c);
            };
            const int tiled_kg2 = (ws_c(M, k_grid2) <= exl3_ws_bytes_) ? k_grid2 : 1;
            const int mc_cap_tiled = pick_balanced_mc_cap_fn(M, tiled_kg2, ws_c);
            const bool better_mc = force_mall_tiled ? (mc_cap_tiled >= mc_cap_norm) : (mc_cap_tiled > mc_cap_norm);
            if (better_mc &&
                size_t(mc_cap_tiled) * size_t(K) > gp_c &&
                ws_c(mc_cap_tiled, tiled_kg2) <= exl3_ws_bytes_) {
                use_tiled_groups = true;
                k_grid2 = tiled_kg2;
                mc_cap = mc_cap_tiled;
                active_grp_pairs_cap = gp_c;
                break;
            }
        }
    }

    uint8_t* ws_base = static_cast<uint8_t*>(d_exl3_ws_);
    const size_t grp_smem_bytes = size_t(EXL3_GRP_MAX_M) * size_t(L) * sizeof(half);
    const bool subprof_on = nc_moe_pf_subprof_active(compute_stream);
    double sp_sort = 0.0, sp_w1 = 0.0, sp_w1p = 0.0, sp_w2 = 0.0, sp_w2p = 0.0;
    int sp_groups = 0, sp_gp_cap = 0, sp_hot_min = 0, sp_bm256 = 0, sp_bm256_3bkt = 0;
    int64_t sp_hot_tiles = 0, sp_med_tiles = 0, sp_non_hot_tiles = 0;

    for (int m0 = 0; m0 < M; m0 += mc_cap) {
        const int mc = std::min(mc_cap, M - m0);
        const int tp = mc * K;
        const int mt = std::min(tp, E + (tp >> tile_shift));

        size_t off = 0;
        auto carve_ws = [&](size_t bytes) noexcept -> uint8_t* {
            off = align256(off);
            uint8_t* p = ws_base + off;
            off += align256(bytes);
            return p;
        };

        int32_t* d_num_tiles  = reinterpret_cast<int32_t*>(carve_ws(sizeof(int32_t)));
        int32_t* d_tile_e     = reinterpret_cast<int32_t*>(carve_ws(size_t(mt) * sizeof(int32_t)));
        int32_t* d_tile_cnt   = reinterpret_cast<int32_t*>(carve_ws(size_t(mt) * sizeof(int32_t)));
        int32_t* d_tile_base  = reinterpret_cast<int32_t*>(carve_ws(size_t(mt) * sizeof(int32_t)));
        int32_t* d_tile_pairs = reinterpret_cast<int32_t*>(carve_ws(size_t(mt) * size_t(tile_m) * sizeof(int32_t)));

        const float*   x_slice   = d_x_f32 + size_t(m0) * size_t(L);
        float*         y_slice   = d_y_out_f32 + size_t(m0) * size_t(L);
        const int32_t* ids_slice = d_topk_ids + size_t(m0) * size_t(K);
        const float*   w_slice   = d_topk_weights + size_t(m0) * size_t(K);

        if (use_fused) {
            int32_t* d_nm_cnt   = reinterpret_cast<int32_t*>(carve_ws(3ULL * sizeof(int32_t)));
            int32_t* d_nm1_idx  = reinterpret_cast<int32_t*>(carve_ws(size_t(mt) * sizeof(int32_t)));
            int32_t* d_nm2_idx  = reinterpret_cast<int32_t*>(carve_ws(size_t(mt) * sizeof(int32_t)));
            int32_t* d_pair_to_slot = use_atomic_y ? nullptr : reinterpret_cast<int32_t*>(carve_ws(size_t(tp) * sizeof(int32_t)));
            float*   d_partials     = use_atomic_y ? nullptr : reinterpret_cast<float*>(carve_ws(size_t(tp) * size_t(L) * sizeof(float)));
            const size_t x_rot_bytes = align256(size_t(tp) * size_t(L) * sizeof(half));
            const bool use_inplace_sx = use_atomic_y && (off + x_rot_bytes > exl3_ws_bytes_);
            half* d_x_rot_pf = use_atomic_y
                ? (use_inplace_sx ? nullptr : reinterpret_cast<half*>(carve_ws(x_rot_bytes)))
                : reinterpret_cast<half*>(d_partials);

            nemochonk_exl3_moe_tile_prefill_kernel<EXL3_PF_FUSED_TILE_M><<<1, 256, 0, compute_stream>>>(
                ids_slice, d_num_tiles, d_tile_e, d_tile_cnt, d_tile_pairs, d_tile_base,
                tp, E, mt, d_nm_cnt, d_nm1_idx, d_nm2_idx, nullptr, d_pair_to_slot, nullptr, nullptr, mc);
            HF_CUDA_CHECK(cudaPeekAtLastError());

            const Exl3GroupPlanView plan_base{d_num_tiles, d_tile_e, d_tile_cnt, d_tile_pairs, d_tile_base, nullptr};
            const Exl3GroupPlanView plan_nm1{d_nm_cnt + 0, d_tile_e, d_tile_cnt, d_tile_pairs, d_tile_base, d_nm1_idx};
            const Exl3GroupPlanView plan_nm2{d_nm_cnt + 1, d_tile_e, d_tile_cnt, d_tile_pairs, d_tile_base, d_nm2_idx};

            if (!use_inplace_sx) {
                if (use_atomic_y) {
                    nemochonk_exl3_moe_prefill_prerot_x_kernel<EXL3_PF_FUSED_TILE_M, false><<<mt, 256, 0, compute_stream>>>(
                        x_slice, plan_base, d_experts, d_x_rot_pf, L, K, E);
                } else {
                    nemochonk_exl3_moe_prefill_prerot_x_kernel<EXL3_PF_FUSED_TILE_M, true><<<mt, 256, 0, compute_stream>>>(
                        x_slice, plan_base, d_experts, d_x_rot_pf, L, K, E);
                }
                HF_CUDA_CHECK(cudaPeekAtLastError());
            }

            if (use_atomic_y && !add_to_y) {
                HF_CUDA_CHECK(cudaMemsetAsync(
                    y_slice, 0, size_t(mc) * size_t(L) * sizeof(float), compute_stream));
            }

            auto launch_fused = [&]<bool NT, bool ATOMIC, bool INP_SX, bool VARA2>() {
                const size_t sx_smem = INP_SX ? (16ULL * 768ULL * sizeof(half)) : 0ULL;
                auto run_b = [&](const Exl3GroupPlanView& pv, int grid_u, auto max_nm_tag) {
                    constexpr int MNM = decltype(max_nm_tag)::value;
                    switch (w12_mode) {
                        case 2:
                            nemochonk_exl3_moe_w1w2_fused_wmma_prefill_kernel<2, MNM, NT, ATOMIC, INP_SX, VARA2>
                                <<<grid_u, 512, sx_smem, compute_stream>>>(
                                    x_slice, d_x_rot_pf, pv, d_experts, w_slice, d_partials, y_slice,
                                    FF, K, E, clamp_scale_pf);
                            break;
                        case 3:
                            nemochonk_exl3_moe_w1w2_fused_wmma_prefill_kernel<3, MNM, NT, ATOMIC, INP_SX, true>
                                <<<grid_u, 512, sx_smem, compute_stream>>>(
                                    x_slice, d_x_rot_pf, pv, d_experts, w_slice, d_partials, y_slice,
                                    FF, K, E, clamp_scale_pf);
                            break;
                        case 15:
                            if (env_moe_bias_free) {
                                nemochonk_exl3_moe_w1w2_fused_wmma_prefill_kernel<15, MNM, NT, ATOMIC, INP_SX, true, true>
                                    <<<grid_u, 512, sx_smem, compute_stream>>>(
                                        x_slice, d_x_rot_pf, pv, d_experts, w_slice, d_partials, y_slice,
                                        FF, K, E, clamp_scale_pf);
                            } else {
                                nemochonk_exl3_moe_w1w2_fused_wmma_prefill_kernel<15, MNM, NT, ATOMIC, INP_SX, true, false>
                                    <<<grid_u, 512, sx_smem, compute_stream>>>(
                                        x_slice, d_x_rot_pf, pv, d_experts, w_slice, d_partials, y_slice,
                                        FF, K, E, clamp_scale_pf);
                            }
                            break;
                        case 23:
                            nemochonk_exl3_moe_w1w2_fused_wmma_prefill_kernel<23, MNM, NT, ATOMIC, INP_SX, VARA2>
                                <<<grid_u, 512, sx_smem, compute_stream>>>(
                                    x_slice, d_x_rot_pf, pv, d_experts, w_slice, d_partials, y_slice,
                                    FF, K, E, clamp_scale_pf);
                            break;
                        case 215:
                            if (env_moe_bias_free) {
                                nemochonk_exl3_moe_w1w2_fused_wmma_prefill_kernel<215, MNM, NT, ATOMIC, INP_SX, VARA2, true>
                                    <<<grid_u, 512, sx_smem, compute_stream>>>(
                                        x_slice, d_x_rot_pf, pv, d_experts, w_slice, d_partials, y_slice,
                                        FF, K, E, clamp_scale_pf);
                            } else {
                                nemochonk_exl3_moe_w1w2_fused_wmma_prefill_kernel<215, MNM, NT, ATOMIC, INP_SX, VARA2, false>
                                    <<<grid_u, 512, sx_smem, compute_stream>>>(
                                        x_slice, d_x_rot_pf, pv, d_experts, w_slice, d_partials, y_slice,
                                        FF, K, E, clamp_scale_pf);
                            }
                            break;
                        case 253:
                            nemochonk_exl3_moe_w1w2_fused_wmma_prefill_kernel<253, MNM, NT, ATOMIC, INP_SX, true>
                                <<<grid_u, 512, sx_smem, compute_stream>>>(
                                    x_slice, d_x_rot_pf, pv, d_experts, w_slice, d_partials, y_slice,
                                    FF, K, E, clamp_scale_pf);
                            break;
                        default:
                            if (env_moe_bias_free) {
                                nemochonk_exl3_moe_w1w2_fused_wmma_prefill_kernel<0, MNM, NT, ATOMIC, INP_SX, true, true>
                                    <<<grid_u, 512, sx_smem, compute_stream>>>(
                                        x_slice, d_x_rot_pf, pv, d_experts, w_slice, d_partials, y_slice,
                                        FF, K, E, clamp_scale_pf);
                            } else {
                                nemochonk_exl3_moe_w1w2_fused_wmma_prefill_kernel<0, MNM, NT, ATOMIC, INP_SX, true, false>
                                    <<<grid_u, 512, sx_smem, compute_stream>>>(
                                        x_slice, d_x_rot_pf, pv, d_experts, w_slice, d_partials, y_slice,
                                        FF, K, E, clamp_scale_pf);
                            }
                            break;
                    }
                    HF_CUDA_CHECK(cudaPeekAtLastError());
                };
                run_b(plan_nm1, mt, std::integral_constant<int, 1>{});
                if (tp >= 17) {
                    const int g2 = std::min(mt, tp / 17);
                    if constexpr (INP_SX) {
                        run_b(plan_nm2, g2, std::integral_constant<int, 1>{});
                    } else {
                        run_b(plan_nm2, g2, std::integral_constant<int, 2>{});
                    }
                }
            };

            if (use_atomic_y) {
                if (use_inplace_sx) {
                    if (use_pf_nt) {
                        if (use_2b_vara) launch_fused.template operator()<true, true, true, true>();
                        else             launch_fused.template operator()<true, true, true, false>();
                    } else {
                        if (use_2b_vara) launch_fused.template operator()<false, true, true, true>();
                        else             launch_fused.template operator()<false, true, true, false>();
                    }
                } else {
                    if (use_pf_nt) {
                        if (use_2b_vara) launch_fused.template operator()<true, true, false, true>();
                        else             launch_fused.template operator()<true, true, false, false>();
                    } else {
                        if (use_2b_vara) launch_fused.template operator()<false, true, false, true>();
                        else             launch_fused.template operator()<false, true, false, false>();
                    }
                }
            } else {
                if (use_pf_nt) {
                    if (use_2b_vara) launch_fused.template operator()<true, false, false, true>();
                    else             launch_fused.template operator()<true, false, false, false>();
                } else {
                    if (use_2b_vara) launch_fused.template operator()<false, false, false, true>();
                    else             launch_fused.template operator()<false, false, false, false>();
                }
                nc_launch_exl3_w2_reduce(
                    d_partials, ids_slice, w_slice, d_experts, y_slice,
                    L, mc, K, E, 1, add_to_y, use_w2_red_10w, d_pair_to_slot, compute_stream);
            }
            continue;
        }

        if (use_tiled_groups) {
            // Bounded expert-tile group super-batching:
            //   1) ONE global GPU tile plan (TILE_M=128 when use_tm128 else 64) across all tp = mc * K pairs.
            //   2) Partition tiles into max_groups equal contiguous groups (<= gp pairs each).
            //   3) Reuse compact d_x_rot_grp + d_a1_rot_grp (77 MiB @ 8319 inside 96 MiB MALL) per group
            //      while W2 writes global d_partials (FP16 post-svh when use_pf16, else FP32 pre-WHT).
            //   4) Deterministic reduce at the end (zero atomics!).
            // The kernels grid-stride over tiles, so grp_tiles_grid is only an occupancy estimate
            // (average tiles per group): too small loops, too large leaves idle CTAs. Never wrong.
            size_t gp = 0;
            int max_groups = 0;
            nc_exl3_tiled_grp_plan(size_t(tp), active_grp_pairs_cap, tile_m, gp, max_groups);
            const int grp_tiles_grid = std::max(1, (mt + max_groups - 1) / max_groups);
            // W2 has only L / 128 CTAs per tile (6 @ L=768): grids that are a multiple of 32 tiles fill
            // whole rounds of 4 CTAs/WGP (6 * 32 = 192). Do not pin it to 32: that turns the hardware's
            // dynamic CTA scheduling into a static split of uneven tiles.
            auto grid32 = [](int n) noexcept -> int { return std::max(32, ((n + 16) / 32) * 32); };
            const int w2_tiles_grid = grid32(grp_tiles_grid);
            // About half of a group's tiles land in each of the BM=64 / BM=128 buckets.
            const int bkt_tiles_grid = grid32(grp_tiles_grid / 2);

            // Dedicated BM=64 / BM=128 kernels per tile size instead of one kernel holding both:
            //   NEFON_EXL3_MOE_PF_SPLIT_BM: bit 0 = W1, bit 1 = W2 (default 0 = combined kernels,
            //   67 ms faster @ 64K than 3 on RX 7900 XTX).
            static const int env_split_bm = []() noexcept -> int {
                const char* e = hf::env::get("NEFON_EXL3_MOE_PF_SPLIT_BM");
                return (e && e[0]) ? std::clamp(std::atoi(e), 0, 3) : 0;
            }();
            static const bool env_bm256       = parse_bool_env("NEFON_EXL3_MOE_PF_BM256", false);
            static const bool env_pf_atomic_y = parse_bool_env("NEFON_EXL3_MOE_PF_ATOMIC_Y", false);
            static const bool env_nt_partials = parse_bool_env("NEFON_EXL3_MOE_PF_NT_PARTIALS", true);
            // W29-10: when NEFON_EXL3_MOE_MALL_CAP=1 and NEFON_EXL3_MOE_PF_NT is unset, stream
            // EXL3 W1/W2 weights with NT slc|dlc (policy=6) while keeping a1_rot/x_rot in MALL LRU (policy=0).
            const int  hot_min_pairs = nc_exl3_env_pf_hot_min_pairs();
            const bool tiled_pf_nt = (mall_cap_on && !nc_exl3_env_pf_nt_explicit()) ? true : use_pf_nt;
            // BM=256 kernels exist for the bias-free bit widths (both temporal and NT weight loads).
            const bool use_bm256 = env_bm256 && use_tm128 && use_bf && w1_mode != 0 && w2_mode != 0;
            // With BM=256, default/0/2 run 2 buckets (bucket 2 = BM=256, bucket 0 = combined BM=128/64);
            // explicit NEFON_EXL3_MOE_PF_SPLIT_BM=3 keeps the 3-bucket BM=256/128/64 split.
            const bool bm256_3bkt      = use_bm256 && (env_split_bm == 3);
            const int  split_bm        = !use_tm128 ? 0 : (use_bm256 ? (bm256_3bkt ? 3 : 2) : env_split_bm);
            const bool combine_non_hot = use_bm256 && !bm256_3bkt;
            const int  max_pair_tiles  = std::max(1, mt / 2);
            const int  bm256_max_per_grp = std::max(
                1, std::min(max_pair_tiles, static_cast<int>(gp / static_cast<size_t>(std::max(129, hot_min_pairs)))));
            const int  bm256_tiles_grid = std::max(1, std::min(max_pair_tiles, grid32(bm256_max_per_grp)));
            const bool use_pf_atomic_y = env_pf_atomic_y && use_tm128;
            // Balance partly filled tail blocks over all warps (bit-identical output, see
            // nc_exl3_db_swap_strips). Supported for BM=0 and BM=256 with both NT=0 and NT=1.
            static const bool env_strip_bal = parse_bool_env("NEFON_EXL3_MOE_PF_STRIP_BAL", false);
            const bool use_strip_bal = env_strip_bal && use_tm128 && use_bf;

            int32_t* d_grp_local_base = reinterpret_cast<int32_t*>(carve_ws(size_t(mt) * sizeof(int32_t)));
            int32_t* d_grp_cnt        = reinterpret_cast<int32_t*>(carve_ws(size_t(max_groups) * sizeof(int32_t)));
            int32_t* d_grp_start      = reinterpret_cast<int32_t*>(carve_ws(size_t(max_groups) * sizeof(int32_t)));
            int32_t* d_tile_ord       = reinterpret_cast<int32_t*>(carve_ws(size_t(mt) * sizeof(int32_t)));
            int32_t* d_bkt_cnt        = reinterpret_cast<int32_t*>(carve_ws(size_t(max_groups) * size_t(EXL3_PF_BUCKETS) * sizeof(int32_t)));
            int32_t* d_bkt_idx        = reinterpret_cast<int32_t*>(carve_ws(size_t(max_groups) * size_t(EXL3_PF_BUCKETS) * size_t(mt) * sizeof(int32_t)));
            half*    d_x_rot_grp      = reinterpret_cast<half*>(carve_ws(gp * size_t(L) * sizeof(half)));
            half*    d_a1_rot_grp     = reinterpret_cast<half*>(carve_ws(gp * size_t(FF) * sizeof(half)));
            float*   d_partials       = reinterpret_cast<float*>(carve_ws(size_t(k_grid2) * size_t(tp) * size_t(L) * tiled_partial_bytes));

            sp_groups += max_groups;
            sp_gp_cap = static_cast<int>(gp);
            sp_hot_min = hot_min_pairs;
            sp_bm256 = use_bm256 ? 1 : 0;
            sp_bm256_3bkt = bm256_3bkt ? 1 : 0;
            sp_sort += nc_moe_pf_subprof_time(subprof_on, compute_stream, [&]() {
                if (use_tm128) {
                    nemochonk_exl3_moe_tile_prefill_kernel<EXL3_PF_TILE_M_128><<<1, 256, 0, compute_stream>>>(
                        ids_slice, d_num_tiles, d_tile_e, d_tile_cnt, d_tile_pairs, d_tile_base,
                        tp, E, mt, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, d_tile_ord, mc);
                } else {
                    nemochonk_exl3_moe_tile_prefill_kernel<EXL3_PF_TILE_M><<<1, 256, 0, compute_stream>>>(
                        ids_slice, d_num_tiles, d_tile_e, d_tile_cnt, d_tile_pairs, d_tile_base,
                        tp, E, mt, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, mc);
                }
                HF_CUDA_CHECK(cudaPeekAtLastError());

                nemochonk_exl3_moe_build_tile_groups_kernel<<<1, 32, 0, compute_stream>>>(
                    d_num_tiles, d_tile_cnt, d_tile_base, d_grp_cnt, d_grp_start, d_grp_local_base,
                    max_groups, static_cast<int>(gp),
                    split_bm ? d_tile_e : nullptr, split_bm ? d_tile_ord : nullptr,
                    split_bm ? d_bkt_cnt : nullptr, split_bm ? d_bkt_idx : nullptr, mt,
                    use_bm256, hot_min_pairs, combine_non_hot);
                HF_CUDA_CHECK(cudaPeekAtLastError());
            });
            if (subprof_on && split_bm) {
                std::vector<int32_t> h_bkt(size_t(max_groups) * size_t(EXL3_PF_BUCKETS), 0);
                if (cudaMemcpyAsync(h_bkt.data(), d_bkt_cnt, h_bkt.size() * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, compute_stream) == cudaSuccess &&
                    cudaStreamSynchronize(compute_stream) == cudaSuccess) {
                    for (int gg = 0; gg < max_groups; ++gg) {
                        const int b0 = h_bkt[size_t(gg) * EXL3_PF_BUCKETS + 0];
                        const int b1 = h_bkt[size_t(gg) * EXL3_PF_BUCKETS + 1];
                        const int b2 = h_bkt[size_t(gg) * EXL3_PF_BUCKETS + 2];
                        sp_hot_tiles += b2;
                        if (combine_non_hot) sp_non_hot_tiles += b0;
                        else { sp_non_hot_tiles += b0; sp_med_tiles += b1; }
                    }
                }
            }

            if (use_pf_atomic_y && !add_to_y) {
                HF_CUDA_CHECK(cudaMemsetAsync(
                    y_slice, 0, size_t(mc) * size_t(L) * sizeof(float), compute_stream));
            }

            auto launch_tiled_group = [&]<bool NT, bool VARA2, bool BF>(int g) {
                const Exl3GroupPlanView pv_g{
                    d_grp_cnt + g, d_tile_e, d_tile_cnt, d_tile_pairs, d_grp_local_base, nullptr, d_grp_start + g};

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
                if (use_tm128) {
                    sp_sort += nc_moe_pf_subprof_time(subprof_on, compute_stream, [&]() {
                        nemochonk_exl3_moe_prefill_prerot_x_kernel<EXL3_PF_TILE_M_128, false><<<dim3(grp_tiles_grid, L >> 7), 256, 0, compute_stream>>>(
                            x_slice, pv_g, d_experts, d_x_rot_grp, L, K, E);
                        HF_CUDA_CHECK(cudaPeekAtLastError());
                    });

                    // BM=256 has no combined-bits (mode 0) or non-bias-free kernels; use_bm256 excludes both.
                    auto with_bits = [&](int mode, auto bm_tag, auto&& launch) {
                        constexpr int BM = decltype(bm_tag)::value;
                        switch (mode) {
                            case 2:   launch(std::integral_constant<int, 2>{}, bm_tag);   break;
                            case 3:   launch(std::integral_constant<int, 3>{}, bm_tag);   break;
                            case 15:  launch(std::integral_constant<int, 15>{}, bm_tag);  break;
                            case 23:  launch(std::integral_constant<int, 23>{}, bm_tag);  break;
                            case 215: launch(std::integral_constant<int, 215>{}, bm_tag); break;
                            case 253: launch(std::integral_constant<int, 253>{}, bm_tag); break;
                            default:
                                if constexpr (BM != 256) launch(std::integral_constant<int, 0>{}, bm_tag);
                                break;
                        }
                        HF_CUDA_CHECK(cudaPeekAtLastError());
                    };
                    auto w1_db = [&](const Exl3GroupPlanView& pv, int grid_u, auto bm_tag) {
                        with_bits(w1_mode, bm_tag, [&](auto bits_tag, auto bm) {
                            constexpr int BITS = decltype(bits_tag)::value;
                            constexpr int BM   = decltype(bm)::value;
                            if constexpr ((BM == 0 || BM == 256) && BF) {
                                if (use_strip_bal) {
                                    nemochonk_exl3_moe_w1_wmma_db_kernel<BITS, BM, NT, BF, EXL3_PF_TILE_M_128, true><<<dim3(FF >> 7, grid_u), (BM == 256) ? 512 : 256, 0, compute_stream>>>(
                                        d_x_rot_grp, pv, d_experts, d_a1_rot_grp, L, FF, E, clamp_scale_pf);
                                    return;
                                }
                            }
                            nemochonk_exl3_moe_w1_wmma_db_kernel<BITS, BM, NT, BF, EXL3_PF_TILE_M_128><<<dim3(FF >> 7, grid_u), (BM == 256) ? 512 : 256, 0, compute_stream>>>(
                                d_x_rot_grp, pv, d_experts, d_a1_rot_grp, L, FF, E, clamp_scale_pf);
                        });
                    };
                    const int w2_out = use_pf_atomic_y ? EXL3_W2_OUT_ATOMIC_Y
                                     : (!use_pf16 ? EXL3_W2_OUT_F32
                                     : (env_nt_partials ? EXL3_W2_OUT_F16_NT : EXL3_W2_OUT_F16));
                    float* d_w2_dst = use_pf_atomic_y ? y_slice : d_partials;
                    auto w2_db = [&](const Exl3GroupPlanView& pv, int grid_u, auto bm_tag) {
                        with_bits(w2_mode, bm_tag, [&](auto bits_tag, auto bm) {
                            constexpr int BITS = decltype(bits_tag)::value;
                            constexpr int BM   = decltype(bm)::value;
                            if constexpr ((BM == 0 || BM == 256) && BF) {
                                if (use_strip_bal) {
                                    nemochonk_exl3_moe_w2_wmma_db_kernel<BITS, BM, NT, BF, EXL3_PF_TILE_M_128, true><<<dim3(L >> 7, k_grid2, grid_u), (BM == 256) ? 512 : 256, 0, compute_stream>>>(
                                        d_a1_rot_grp, pv, d_experts, d_w2_dst, FF, L, tp, E, k_grid2, w2_out, w_slice, K);
                                    return;
                                }
                            }
                            nemochonk_exl3_moe_w2_wmma_db_kernel<BITS, BM, NT, BF, EXL3_PF_TILE_M_128><<<dim3(L >> 7, k_grid2, grid_u), (BM == 256) ? 512 : 256, 0, compute_stream>>>(
                                d_a1_rot_grp, pv, d_experts, d_w2_dst, FF, L, tp, E, k_grid2, w2_out, w_slice, K);
                        });
                    };
                    auto bucket = [&](int k) {
                        const int gk = g * EXL3_PF_BUCKETS + k;
                        return Exl3GroupPlanView{
                            d_bkt_cnt + gk, d_tile_e, d_tile_cnt, d_tile_pairs, d_grp_local_base,
                            d_bkt_idx + size_t(gk) * size_t(mt)};
                    };
                    // Largest tiles first so the short ones fill the tail.
                    auto run_stage = [&](auto&& stage, bool split, int grid_all) {
                        if constexpr (BF) {
                            if (use_bm256) {
                                stage(bucket(2), bm256_tiles_grid, std::integral_constant<int, 256>{});
                                if (bm256_3bkt) {
                                    stage(bucket(1), bkt_tiles_grid, std::integral_constant<int, 128>{});
                                    stage(bucket(0), bkt_tiles_grid, std::integral_constant<int, 64>{});
                                } else {
                                    stage(bucket(0), grid_all, std::integral_constant<int, 0>{});
                                }
                                return;
                            }
                        }
                        if (!split) {
                            stage(pv_g, grid_all, std::integral_constant<int, 0>{});
                            return;
                        }
                        stage(bucket(1), bkt_tiles_grid, std::integral_constant<int, 128>{});
                        stage(bucket(0), bkt_tiles_grid, std::integral_constant<int, 64>{});
                    };
                    sp_w1 += nc_moe_pf_subprof_time(subprof_on, compute_stream, [&]() {
                        run_stage(w1_db, (split_bm & 1) != 0, grp_tiles_grid);
                    });
                    sp_w2 += nc_moe_pf_subprof_time(subprof_on, compute_stream, [&]() {
                        run_stage(w2_db, (split_bm & 2) != 0, w2_tiles_grid);
                    });
                    return;
                }
#endif
                nemochonk_exl3_moe_prefill_prerot_x_kernel<EXL3_PF_TILE_M, false><<<dim3(grp_tiles_grid, L >> 7), 256, 0, compute_stream>>>(
                    x_slice, pv_g, d_experts, d_x_rot_grp, L, K, E);
                HF_CUDA_CHECK(cudaPeekAtLastError());

                const dim3 g1(FF >> 7, grp_tiles_grid);
                switch (w1_mode) {
                    case 2:
                        nemochonk_exl3_moe_w1_wmma_prefill_kernel<2, 4, NT, VARA2, BF, EXL3_PF_TILE_M><<<g1, 256, 0, compute_stream>>>(
                            d_x_rot_grp, pv_g, d_experts, d_a1_rot_grp, L, FF, E, clamp_scale_pf);
                        break;
                    case 3:
                        nemochonk_exl3_moe_w1_wmma_prefill_kernel<3, 4, NT, true, BF, EXL3_PF_TILE_M><<<g1, 256, 0, compute_stream>>>(
                            d_x_rot_grp, pv_g, d_experts, d_a1_rot_grp, L, FF, E, clamp_scale_pf);
                        break;
                    case 15:
                        nemochonk_exl3_moe_w1_wmma_prefill_kernel<15, 4, NT, true, BF, EXL3_PF_TILE_M><<<g1, 256, 0, compute_stream>>>(
                            d_x_rot_grp, pv_g, d_experts, d_a1_rot_grp, L, FF, E, clamp_scale_pf);
                        break;
                    case 23:
                        nemochonk_exl3_moe_w1_wmma_prefill_kernel<23, 4, NT, VARA2, BF, EXL3_PF_TILE_M><<<g1, 256, 0, compute_stream>>>(
                            d_x_rot_grp, pv_g, d_experts, d_a1_rot_grp, L, FF, E, clamp_scale_pf);
                        break;
                    case 215:
                        nemochonk_exl3_moe_w1_wmma_prefill_kernel<215, 4, NT, VARA2, BF, EXL3_PF_TILE_M><<<g1, 256, 0, compute_stream>>>(
                            d_x_rot_grp, pv_g, d_experts, d_a1_rot_grp, L, FF, E, clamp_scale_pf);
                        break;
                    case 253:
                        nemochonk_exl3_moe_w1_wmma_prefill_kernel<253, 4, NT, true, BF, EXL3_PF_TILE_M><<<g1, 256, 0, compute_stream>>>(
                            d_x_rot_grp, pv_g, d_experts, d_a1_rot_grp, L, FF, E, clamp_scale_pf);
                        break;
                    default:
                        nemochonk_exl3_moe_w1_wmma_prefill_kernel<0, 4, NT, true, BF, EXL3_PF_TILE_M><<<g1, 256, 0, compute_stream>>>(
                            d_x_rot_grp, pv_g, d_experts, d_a1_rot_grp, L, FF, E, clamp_scale_pf);
                        break;
                }
                HF_CUDA_CHECK(cudaPeekAtLastError());

                const dim3 g2(L >> 7, k_grid2, grp_tiles_grid);
                switch (w2_mode) {
                    case 2:
                        nemochonk_exl3_moe_w2_wmma_prefill_kernel<2, 4, NT, VARA2, BF, EXL3_PF_TILE_M><<<g2, 256, 0, compute_stream>>>(
                            d_a1_rot_grp, pv_g, d_experts, d_partials, FF, L, tp, E, k_grid2);
                        break;
                    case 3:
                        nemochonk_exl3_moe_w2_wmma_prefill_kernel<3, 4, NT, true, BF, EXL3_PF_TILE_M><<<g2, 256, 0, compute_stream>>>(
                            d_a1_rot_grp, pv_g, d_experts, d_partials, FF, L, tp, E, k_grid2);
                        break;
                    case 15:
                        nemochonk_exl3_moe_w2_wmma_prefill_kernel<15, 4, NT, true, BF, EXL3_PF_TILE_M><<<g2, 256, 0, compute_stream>>>(
                            d_a1_rot_grp, pv_g, d_experts, d_partials, FF, L, tp, E, k_grid2);
                        break;
                    case 23:
                        nemochonk_exl3_moe_w2_wmma_prefill_kernel<23, 4, NT, VARA2, BF, EXL3_PF_TILE_M><<<g2, 256, 0, compute_stream>>>(
                            d_a1_rot_grp, pv_g, d_experts, d_partials, FF, L, tp, E, k_grid2);
                        break;
                    case 215:
                        nemochonk_exl3_moe_w2_wmma_prefill_kernel<215, 4, NT, VARA2, BF, EXL3_PF_TILE_M><<<g2, 256, 0, compute_stream>>>(
                            d_a1_rot_grp, pv_g, d_experts, d_partials, FF, L, tp, E, k_grid2);
                        break;
                    case 253:
                        nemochonk_exl3_moe_w2_wmma_prefill_kernel<253, 4, NT, true, BF, EXL3_PF_TILE_M><<<g2, 256, 0, compute_stream>>>(
                            d_a1_rot_grp, pv_g, d_experts, d_partials, FF, L, tp, E, k_grid2);
                        break;
                    default:
                        nemochonk_exl3_moe_w2_wmma_prefill_kernel<0, 4, NT, true, BF, EXL3_PF_TILE_M><<<g2, 256, 0, compute_stream>>>(
                            d_a1_rot_grp, pv_g, d_experts, d_partials, FF, L, tp, E, k_grid2);
                        break;
                }
                HF_CUDA_CHECK(cudaPeekAtLastError());
            };

            for (int g = 0; g < max_groups; ++g) {
                if (use_bf) {
                    if (tiled_pf_nt) {
                        if (use_2b_vara) launch_tiled_group.template operator()<true, true, true>(g);
                        else             launch_tiled_group.template operator()<true, false, true>(g);
                    } else {
                        if (use_2b_vara) launch_tiled_group.template operator()<false, true, true>(g);
                        else             launch_tiled_group.template operator()<false, false, true>(g);
                    }
                } else {
                    if (tiled_pf_nt) {
                        if (use_2b_vara) launch_tiled_group.template operator()<true, true, false>(g);
                        else             launch_tiled_group.template operator()<true, false, false>(g);
                    } else {
                        if (use_2b_vara) launch_tiled_group.template operator()<false, true, false>(g);
                        else             launch_tiled_group.template operator()<false, false, false>(g);
                    }
                }
            }

            if (use_pf_atomic_y) {
                // W2 already accumulated into y_slice.
            } else if (use_pf16) {
                sp_w2p += nc_moe_pf_subprof_time(subprof_on, compute_stream, [&]() {
                    const half* d_partials_f16 = reinterpret_cast<const half*>(d_partials);
                    const int grid_red = (mc * (L >> 7) + 7) >> 3;
                    if (K == 10) {
                        nemochonk_exl3_moe_w2_reduce_f16_kernel<10><<<grid_red, 256, 0, compute_stream>>>(
                            d_partials_f16, ids_slice, w_slice, d_experts, y_slice, L, mc, K, E, k_grid2, add_to_y);
                    } else {
                        nemochonk_exl3_moe_w2_reduce_f16_kernel<0><<<grid_red, 256, 0, compute_stream>>>(
                            d_partials_f16, ids_slice, w_slice, d_experts, y_slice, L, mc, K, E, k_grid2, add_to_y);
                    }
                    HF_CUDA_CHECK(cudaPeekAtLastError());
                });
            } else {
                sp_w2p += nc_moe_pf_subprof_time(subprof_on, compute_stream, [&]() {
                    nc_launch_exl3_w2_reduce(
                        d_partials, ids_slice, w_slice, d_experts, y_slice,
                        L, mc, K, E, k_grid2, add_to_y, use_w2_red_10w, nullptr, compute_stream);
                });
            }
            if (subprof_on) {
                g_moe_pf_subprof.pairs += tp;
            }
            continue;
        }

        const size_t n_bkt = use_tm128 ? 4ULL : 3ULL;
        int32_t* d_nm_cnt   = use_wmma ? reinterpret_cast<int32_t*>(carve_ws(n_bkt * sizeof(int32_t))) : nullptr;
        int32_t* d_nm1_idx  = use_wmma ? reinterpret_cast<int32_t*>(carve_ws(size_t(mt) * sizeof(int32_t))) : nullptr;
        int32_t* d_nm2_idx  = use_wmma ? reinterpret_cast<int32_t*>(carve_ws(size_t(mt) * sizeof(int32_t))) : nullptr;
        int32_t* d_nm34_idx = use_wmma ? reinterpret_cast<int32_t*>(carve_ws(size_t(mt) * sizeof(int32_t))) : nullptr;
        int32_t* d_nm58_idx = (use_wmma && use_tm128) ? reinterpret_cast<int32_t*>(carve_ws(size_t(mt) * sizeof(int32_t))) : nullptr;
        half*    d_a1_rot   = reinterpret_cast<half*>(carve_ws(size_t(tp) * size_t(FF) * sizeof(half)));
        float*   d_partials = reinterpret_cast<float*>(carve_ws(size_t(k_grid2) * size_t(tp) * size_t(L) * sizeof(float)));

        const Exl3GroupPlanView plan_view{d_num_tiles, d_tile_e, d_tile_cnt, d_tile_pairs, d_tile_base, nullptr};
        const dim3 g_w1(FF >> 7, mt);
        const dim3 g_w2(L >> 6, k_grid2, mt);

        if (use_wmma) {
            half* d_x_rot_pf = reinterpret_cast<half*>(d_partials);
            if (use_tm128) {
                nemochonk_exl3_moe_tile_prefill_kernel<EXL3_PF_TILE_M_128><<<1, 256, 0, compute_stream>>>(
                    ids_slice, d_num_tiles, d_tile_e, d_tile_cnt, d_tile_pairs, d_tile_base,
                    tp, E, mt, d_nm_cnt, d_nm1_idx, d_nm2_idx, d_nm34_idx, nullptr, d_nm58_idx, nullptr, mc);
                HF_CUDA_CHECK(cudaPeekAtLastError());
                nemochonk_exl3_moe_prefill_prerot_x_kernel<EXL3_PF_TILE_M_128, false><<<dim3(mt, L >> 7), 256, 0, compute_stream>>>(
                    x_slice, plan_view, d_experts, d_x_rot_pf, L, K, E);
                HF_CUDA_CHECK(cudaPeekAtLastError());
            } else {
                // 1) GPU tiled grouping with TILE_M = 64 + compact tile_base + MAX_NM bucket lists (1, 2, 3..4)
                nemochonk_exl3_moe_tile_prefill_kernel<EXL3_PF_TILE_M><<<1, 256, 0, compute_stream>>>(
                    ids_slice, d_num_tiles, d_tile_e, d_tile_cnt, d_tile_pairs, d_tile_base,
                    tp, E, mt, d_nm_cnt, d_nm1_idx, d_nm2_idx, d_nm34_idx, nullptr, nullptr, nullptr, mc);
                HF_CUDA_CHECK(cudaPeekAtLastError());

                // 2) Pre-rotate x ONCE per (tile, slot) into compact [u][kb][m][128] (aliases d_partials!)
                nemochonk_exl3_moe_prefill_prerot_x_kernel<EXL3_PF_TILE_M, false><<<mt, 256, 0, compute_stream>>>(
                    x_slice, plan_view, d_experts, d_x_rot_pf, L, K, E);
                HF_CUDA_CHECK(cudaPeekAtLastError());
            }

            const Exl3GroupPlanView plan_nm1{d_nm_cnt + 0, d_tile_e, d_tile_cnt, d_tile_pairs, d_tile_base, d_nm1_idx};
            const Exl3GroupPlanView plan_nm2{d_nm_cnt + 1, d_tile_e, d_tile_cnt, d_tile_pairs, d_tile_base, d_nm2_idx};
            const Exl3GroupPlanView plan_nm34{d_nm_cnt + 2, d_tile_e, d_tile_cnt, d_tile_pairs, d_tile_base, d_nm34_idx};
            const Exl3GroupPlanView plan_nm58{d_nm_cnt + 3, d_tile_e, d_tile_cnt, d_tile_pairs, d_tile_base, d_nm58_idx};

            auto launch_wmma_buckets = [&]<bool NT, bool VARA2, bool BF>() {
                auto launch_w1_nm = [&](const Exl3GroupPlanView& pv, int grid_u, auto max_nm_tag, auto tm_tag) {
                    constexpr int MNM = decltype(max_nm_tag)::value;
                    constexpr int TM  = decltype(tm_tag)::value;
                    const dim3 g1(FF >> 7, grid_u);
                    switch (w1_mode) {
                        case 2:
                            nemochonk_exl3_moe_w1_wmma_prefill_kernel<2, MNM, NT, VARA2, BF, TM><<<g1, 256, 0, compute_stream>>>(
                                d_x_rot_pf, pv, d_experts, d_a1_rot, L, FF, E, clamp_scale_pf);
                            break;
                        case 3:
                            nemochonk_exl3_moe_w1_wmma_prefill_kernel<3, MNM, NT, true, BF, TM><<<g1, 256, 0, compute_stream>>>(
                                d_x_rot_pf, pv, d_experts, d_a1_rot, L, FF, E, clamp_scale_pf);
                            break;
                        case 15:
                            nemochonk_exl3_moe_w1_wmma_prefill_kernel<15, MNM, NT, true, BF, TM><<<g1, 256, 0, compute_stream>>>(
                                d_x_rot_pf, pv, d_experts, d_a1_rot, L, FF, E, clamp_scale_pf);
                            break;
                        case 23:
                            nemochonk_exl3_moe_w1_wmma_prefill_kernel<23, MNM, NT, VARA2, BF, TM><<<g1, 256, 0, compute_stream>>>(
                                d_x_rot_pf, pv, d_experts, d_a1_rot, L, FF, E, clamp_scale_pf);
                            break;
                        case 215:
                            nemochonk_exl3_moe_w1_wmma_prefill_kernel<215, MNM, NT, VARA2, BF, TM><<<g1, 256, 0, compute_stream>>>(
                                d_x_rot_pf, pv, d_experts, d_a1_rot, L, FF, E, clamp_scale_pf);
                            break;
                        case 253:
                            nemochonk_exl3_moe_w1_wmma_prefill_kernel<253, MNM, NT, true, BF, TM><<<g1, 256, 0, compute_stream>>>(
                                d_x_rot_pf, pv, d_experts, d_a1_rot, L, FF, E, clamp_scale_pf);
                            break;
                        default:
                            nemochonk_exl3_moe_w1_wmma_prefill_kernel<0, MNM, NT, true, BF, TM><<<g1, 256, 0, compute_stream>>>(
                                d_x_rot_pf, pv, d_experts, d_a1_rot, L, FF, E, clamp_scale_pf);
                            break;
                    }
                    HF_CUDA_CHECK(cudaPeekAtLastError());
                };
                auto launch_w2_nm = [&](const Exl3GroupPlanView& pv, int grid_u, auto max_nm_tag, auto tm_tag) {
                    constexpr int MNM = decltype(max_nm_tag)::value;
                    constexpr int TM  = decltype(tm_tag)::value;
                    const dim3 g2(L >> 7, k_grid2, grid_u);
                    switch (w2_mode) {
                        case 2:
                            nemochonk_exl3_moe_w2_wmma_prefill_kernel<2, MNM, NT, VARA2, BF, TM><<<g2, 256, 0, compute_stream>>>(
                                d_a1_rot, pv, d_experts, d_partials, FF, L, tp, E, k_grid2);
                            break;
                        case 3:
                            nemochonk_exl3_moe_w2_wmma_prefill_kernel<3, MNM, NT, true, BF, TM><<<g2, 256, 0, compute_stream>>>(
                                d_a1_rot, pv, d_experts, d_partials, FF, L, tp, E, k_grid2);
                            break;
                        case 15:
                            nemochonk_exl3_moe_w2_wmma_prefill_kernel<15, MNM, NT, true, BF, TM><<<g2, 256, 0, compute_stream>>>(
                                d_a1_rot, pv, d_experts, d_partials, FF, L, tp, E, k_grid2);
                            break;
                        case 23:
                            nemochonk_exl3_moe_w2_wmma_prefill_kernel<23, MNM, NT, VARA2, BF, TM><<<g2, 256, 0, compute_stream>>>(
                                d_a1_rot, pv, d_experts, d_partials, FF, L, tp, E, k_grid2);
                            break;
                        case 215:
                            nemochonk_exl3_moe_w2_wmma_prefill_kernel<215, MNM, NT, VARA2, BF, TM><<<g2, 256, 0, compute_stream>>>(
                                d_a1_rot, pv, d_experts, d_partials, FF, L, tp, E, k_grid2);
                            break;
                        case 253:
                            nemochonk_exl3_moe_w2_wmma_prefill_kernel<253, MNM, NT, true, BF, TM><<<g2, 256, 0, compute_stream>>>(
                                d_a1_rot, pv, d_experts, d_partials, FF, L, tp, E, k_grid2);
                            break;
                        default:
                            nemochonk_exl3_moe_w2_wmma_prefill_kernel<0, MNM, NT, true, BF, TM><<<g2, 256, 0, compute_stream>>>(
                                d_a1_rot, pv, d_experts, d_partials, FF, L, tp, E, k_grid2);
                            break;
                    }
                    HF_CUDA_CHECK(cudaPeekAtLastError());
                };

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
                if (use_tm128) {
                    auto launch_w1_db = [&](const Exl3GroupPlanView& pv, int grid_u, auto bm_tag) {
                        constexpr int BM = decltype(bm_tag)::value;
                        const dim3 g1(FF >> 7, grid_u);
                        switch (w1_mode) {
                            case 2:
                                nemochonk_exl3_moe_w1_wmma_db_kernel<2, BM, NT, BF, EXL3_PF_TILE_M_128><<<g1, 256, 0, compute_stream>>>(
                                    d_x_rot_pf, pv, d_experts, d_a1_rot, L, FF, E, clamp_scale_pf);
                                break;
                            case 3:
                                nemochonk_exl3_moe_w1_wmma_db_kernel<3, BM, NT, BF, EXL3_PF_TILE_M_128><<<g1, 256, 0, compute_stream>>>(
                                    d_x_rot_pf, pv, d_experts, d_a1_rot, L, FF, E, clamp_scale_pf);
                                break;
                            case 15:
                                nemochonk_exl3_moe_w1_wmma_db_kernel<15, BM, NT, BF, EXL3_PF_TILE_M_128><<<g1, 256, 0, compute_stream>>>(
                                    d_x_rot_pf, pv, d_experts, d_a1_rot, L, FF, E, clamp_scale_pf);
                                break;
                            case 23:
                                nemochonk_exl3_moe_w1_wmma_db_kernel<23, BM, NT, BF, EXL3_PF_TILE_M_128><<<g1, 256, 0, compute_stream>>>(
                                    d_x_rot_pf, pv, d_experts, d_a1_rot, L, FF, E, clamp_scale_pf);
                                break;
                            case 215:
                                nemochonk_exl3_moe_w1_wmma_db_kernel<215, BM, NT, BF, EXL3_PF_TILE_M_128><<<g1, 256, 0, compute_stream>>>(
                                    d_x_rot_pf, pv, d_experts, d_a1_rot, L, FF, E, clamp_scale_pf);
                                break;
                            case 253:
                                nemochonk_exl3_moe_w1_wmma_db_kernel<253, BM, NT, BF, EXL3_PF_TILE_M_128><<<g1, 256, 0, compute_stream>>>(
                                    d_x_rot_pf, pv, d_experts, d_a1_rot, L, FF, E, clamp_scale_pf);
                                break;
                            default:
                                nemochonk_exl3_moe_w1_wmma_db_kernel<0, BM, NT, BF, EXL3_PF_TILE_M_128><<<g1, 256, 0, compute_stream>>>(
                                    d_x_rot_pf, pv, d_experts, d_a1_rot, L, FF, E, clamp_scale_pf);
                                break;
                        }
                        HF_CUDA_CHECK(cudaPeekAtLastError());
                    };
                    auto launch_w2_db = [&](const Exl3GroupPlanView& pv, int grid_u, auto bm_tag) {
                        constexpr int BM = decltype(bm_tag)::value;
                        const dim3 g2(L >> 7, k_grid2, grid_u);
                        switch (w2_mode) {
                            case 2:
                                nemochonk_exl3_moe_w2_wmma_db_kernel<2, BM, NT, BF, EXL3_PF_TILE_M_128><<<g2, 256, 0, compute_stream>>>(
                                    d_a1_rot, pv, d_experts, d_partials, FF, L, tp, E, k_grid2);
                                break;
                            case 3:
                                nemochonk_exl3_moe_w2_wmma_db_kernel<3, BM, NT, BF, EXL3_PF_TILE_M_128><<<g2, 256, 0, compute_stream>>>(
                                    d_a1_rot, pv, d_experts, d_partials, FF, L, tp, E, k_grid2);
                                break;
                            case 15:
                                nemochonk_exl3_moe_w2_wmma_db_kernel<15, BM, NT, BF, EXL3_PF_TILE_M_128><<<g2, 256, 0, compute_stream>>>(
                                    d_a1_rot, pv, d_experts, d_partials, FF, L, tp, E, k_grid2);
                                break;
                            case 23:
                                nemochonk_exl3_moe_w2_wmma_db_kernel<23, BM, NT, BF, EXL3_PF_TILE_M_128><<<g2, 256, 0, compute_stream>>>(
                                    d_a1_rot, pv, d_experts, d_partials, FF, L, tp, E, k_grid2);
                                break;
                            case 215:
                                nemochonk_exl3_moe_w2_wmma_db_kernel<215, BM, NT, BF, EXL3_PF_TILE_M_128><<<g2, 256, 0, compute_stream>>>(
                                    d_a1_rot, pv, d_experts, d_partials, FF, L, tp, E, k_grid2);
                                break;
                            case 253:
                                nemochonk_exl3_moe_w2_wmma_db_kernel<253, BM, NT, BF, EXL3_PF_TILE_M_128><<<g2, 256, 0, compute_stream>>>(
                                    d_a1_rot, pv, d_experts, d_partials, FF, L, tp, E, k_grid2);
                                break;
                            default:
                                nemochonk_exl3_moe_w2_wmma_db_kernel<0, BM, NT, BF, EXL3_PF_TILE_M_128><<<g2, 256, 0, compute_stream>>>(
                                    d_a1_rot, pv, d_experts, d_partials, FF, L, tp, E, k_grid2);
                                break;
                        }
                        HF_CUDA_CHECK(cudaPeekAtLastError());
                    };
                    launch_w1_nm(plan_nm1, mt, std::integral_constant<int, 1>{}, std::integral_constant<int, EXL3_PF_TILE_M_128>{});
                    if (tp >= 17) launch_w1_nm(plan_nm2, std::min(mt, tp / 17), std::integral_constant<int, 2>{}, std::integral_constant<int, EXL3_PF_TILE_M_128>{});
                    if (tp >= 33) launch_w1_db(plan_nm34, std::min(mt, tp / 33), std::integral_constant<int, 64>{});
                    if (tp >= 65) launch_w1_db(plan_nm58, std::min(mt, tp / 65), std::integral_constant<int, 128>{});

                    launch_w2_nm(plan_nm1, mt, std::integral_constant<int, 1>{}, std::integral_constant<int, EXL3_PF_TILE_M_128>{});
                    if (tp >= 17) launch_w2_nm(plan_nm2, std::min(mt, tp / 17), std::integral_constant<int, 2>{}, std::integral_constant<int, EXL3_PF_TILE_M_128>{});
                    if (tp >= 33) launch_w2_db(plan_nm34, std::min(mt, tp / 33), std::integral_constant<int, 64>{});
                    if (tp >= 65) launch_w2_db(plan_nm58, std::min(mt, tp / 65), std::integral_constant<int, 128>{});
                    return;
                }
#endif
                if (env_pf_legacy_mode) {
                    // Legacy escape hatch (NEFON_MOE_PF_LEGACY_MODE=1): single-pass MAX_NM=4
                    launch_w1_nm(plan_view, mt, std::integral_constant<int, 4>{}, std::integral_constant<int, EXL3_PF_TILE_M>{});
                    launch_w2_nm(plan_view, mt, std::integral_constant<int, 4>{}, std::integral_constant<int, EXL3_PF_TILE_M>{});
                } else {
                    // Bucketed NM=1 / NM=2 / NM=4 dispatch (exact grid upper bounds:
                    //   nm1: t_cnt >= 1 -> <= mt; nm2: t_cnt >= 17 -> <= tp/17; nm34: t_cnt >= 33 -> <= tp/33)
                    launch_w1_nm(plan_nm1, mt, std::integral_constant<int, 1>{}, std::integral_constant<int, EXL3_PF_TILE_M>{});
                    if (tp >= 17) {
                        launch_w1_nm(plan_nm2, std::min(mt, tp / 17), std::integral_constant<int, 2>{}, std::integral_constant<int, EXL3_PF_TILE_M>{});
                    }
                    if (tp >= 33) {
                        launch_w1_nm(plan_nm34, std::min(mt, tp / 33), std::integral_constant<int, 4>{}, std::integral_constant<int, EXL3_PF_TILE_M>{});
                    }

                    launch_w2_nm(plan_nm1, mt, std::integral_constant<int, 1>{}, std::integral_constant<int, EXL3_PF_TILE_M>{});
                    if (tp >= 17) {
                        launch_w2_nm(plan_nm2, std::min(mt, tp / 17), std::integral_constant<int, 2>{}, std::integral_constant<int, EXL3_PF_TILE_M>{});
                    }
                    if (tp >= 33) {
                        launch_w2_nm(plan_nm34, std::min(mt, tp / 33), std::integral_constant<int, 4>{}, std::integral_constant<int, EXL3_PF_TILE_M>{});
                    }
                }
            };
            if (use_bf) {
                if (use_pf_nt) {
                    if (use_2b_vara) launch_wmma_buckets.template operator()<true, true, true>();
                    else             launch_wmma_buckets.template operator()<true, false, true>();
                } else {
                    if (use_2b_vara) launch_wmma_buckets.template operator()<false, true, true>();
                    else             launch_wmma_buckets.template operator()<false, false, true>();
                }
            } else {
                if (use_pf_nt) {
                    if (use_2b_vara) launch_wmma_buckets.template operator()<true, true, false>();
                    else             launch_wmma_buckets.template operator()<true, false, false>();
                } else {
                    if (use_2b_vara) launch_wmma_buckets.template operator()<false, true, false>();
                    else             launch_wmma_buckets.template operator()<false, false, false>();
                }
            }

            // 5) Deterministic W2 reduce + WHT-128 + weighted sum -> y_out_f32 [mc, L] (zero atomics!)
            nc_launch_exl3_w2_reduce(
                d_partials, ids_slice, w_slice, d_experts, y_slice,
                L, mc, K, E, k_grid2, add_to_y, use_w2_red_10w, nullptr, compute_stream);
            continue;
        } else {
            // 1) Legacy TILE_M=8 GPU tiled grouping (NEFON_EXL3_PREFILL_WMMA=0 A/B fallback)
            nemochonk_exl3_moe_tile_prefill_kernel<EXL3_GRP_MAX_M><<<1, 256, 0, compute_stream>>>(
                ids_slice, d_num_tiles, d_tile_e, d_tile_cnt, d_tile_pairs, nullptr, tp, E, mt,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, mc);
            HF_CUDA_CHECK(cudaPeekAtLastError());

            // 2) Grouped W1 + ClampedReLU2 + WHT-128 (scalar fdot2, TILE_M=8)
            switch (w1_mode) {
                case 2:
                    nemochonk_exl3_moe_w1_fused_grouped_kernel<2, EXL3_GRP_MAX_M, false><<<g_w1, 256, grp_smem_bytes, compute_stream>>>(
                        x_slice, plan_view, d_experts, d_a1_rot, L, FF, K, E, clamp_scale_pf);
                    break;
                case 3:
                    nemochonk_exl3_moe_w1_fused_grouped_kernel<3, EXL3_GRP_MAX_M, false><<<g_w1, 256, grp_smem_bytes, compute_stream>>>(
                        x_slice, plan_view, d_experts, d_a1_rot, L, FF, K, E, clamp_scale_pf);
                    break;
                case 15:
                    nemochonk_exl3_moe_w1_fused_grouped_kernel<15, EXL3_GRP_MAX_M, false><<<g_w1, 256, grp_smem_bytes, compute_stream>>>(
                        x_slice, plan_view, d_experts, d_a1_rot, L, FF, K, E, clamp_scale_pf);
                    break;
                case 23:
                    nemochonk_exl3_moe_w1_fused_grouped_kernel<23, EXL3_GRP_MAX_M, false><<<g_w1, 256, grp_smem_bytes, compute_stream>>>(
                        x_slice, plan_view, d_experts, d_a1_rot, L, FF, K, E, clamp_scale_pf);
                    break;
                case 215:
                    nemochonk_exl3_moe_w1_fused_grouped_kernel<215, EXL3_GRP_MAX_M, false><<<g_w1, 256, grp_smem_bytes, compute_stream>>>(
                        x_slice, plan_view, d_experts, d_a1_rot, L, FF, K, E, clamp_scale_pf);
                    break;
                default:
                    nemochonk_exl3_moe_w1_fused_grouped_kernel<0, EXL3_GRP_MAX_M, false><<<g_w1, 256, grp_smem_bytes, compute_stream>>>(
                        x_slice, plan_view, d_experts, d_a1_rot, L, FF, K, E, clamp_scale_pf);
                    break;
            }
            HF_CUDA_CHECK(cudaPeekAtLastError());

            // 3) Grouped Split-K W2 (scalar fdot2, TILE_M=8)
            switch (w2_mode) {
                case 2:
                    nemochonk_exl3_moe_w2_splitk_grouped_kernel<2, EXL3_GRP_MAX_M, false><<<g_w2, 128, 0, compute_stream>>>(
                        d_a1_rot, plan_view, d_experts, d_partials, FF, L, tp, E, k_grid2);
                    break;
                case 3:
                    nemochonk_exl3_moe_w2_splitk_grouped_kernel<3, EXL3_GRP_MAX_M, false><<<g_w2, 128, 0, compute_stream>>>(
                        d_a1_rot, plan_view, d_experts, d_partials, FF, L, tp, E, k_grid2);
                    break;
                case 15:
                    nemochonk_exl3_moe_w2_splitk_grouped_kernel<15, EXL3_GRP_MAX_M, false><<<g_w2, 128, 0, compute_stream>>>(
                        d_a1_rot, plan_view, d_experts, d_partials, FF, L, tp, E, k_grid2);
                    break;
                case 23:
                    nemochonk_exl3_moe_w2_splitk_grouped_kernel<23, EXL3_GRP_MAX_M, false><<<g_w2, 128, 0, compute_stream>>>(
                        d_a1_rot, plan_view, d_experts, d_partials, FF, L, tp, E, k_grid2);
                    break;
                case 215:
                    nemochonk_exl3_moe_w2_splitk_grouped_kernel<215, EXL3_GRP_MAX_M, false><<<g_w2, 128, 0, compute_stream>>>(
                        d_a1_rot, plan_view, d_experts, d_partials, FF, L, tp, E, k_grid2);
                    break;
                default:
                    nemochonk_exl3_moe_w2_splitk_grouped_kernel<0, EXL3_GRP_MAX_M, false><<<g_w2, 128, 0, compute_stream>>>(
                        d_a1_rot, plan_view, d_experts, d_partials, FF, L, tp, E, k_grid2);
                    break;
            }
            HF_CUDA_CHECK(cudaPeekAtLastError());
        }

        // 5) Deterministic W2 reduce + WHT-128 + weighted sum -> y_out_f32 [mc, L] (zero atomics!)
        nc_launch_exl3_w2_reduce(
            d_partials, ids_slice, w_slice, d_experts, y_slice,
            L, mc, K, E, k_grid2, add_to_y, use_w2_red_10w, nullptr, compute_stream);
    }

    if (subprof_on) {
        g_moe_pf_subprof.layers += 1;
        g_moe_pf_subprof.groups += sp_groups;
        g_moe_pf_subprof.last_gp_cap = sp_gp_cap;
        g_moe_pf_subprof.last_n_groups = sp_groups;
        g_moe_pf_subprof.last_hot_min = sp_hot_min;
        g_moe_pf_subprof.last_bm256 = sp_bm256;
        g_moe_pf_subprof.last_bm256_3bkt = sp_bm256_3bkt;
        g_moe_pf_subprof.sort_pack_ms += sp_sort;
        g_moe_pf_subprof.w1_gemm_ms += sp_w1;
        g_moe_pf_subprof.w1_post_ms += sp_w1p;
        g_moe_pf_subprof.w2_gemm_ms += sp_w2;
        g_moe_pf_subprof.w2_post_ms += sp_w2p;
        g_moe_pf_subprof.total_ms += (sp_sort + sp_w1 + sp_w1p + sp_w2 + sp_w2p);
        g_moe_pf_subprof.hot_bm256_tiles += sp_hot_tiles;
        g_moe_pf_subprof.med_bm128_tiles += sp_med_tiles;
        g_moe_pf_subprof.non_hot_tiles += sp_non_hot_tiles;
        if ((g_moe_pf_subprof.layers % 28) == 0) {
            g_moe_pf_subprof.print_and_reset("28L");
        }
    }
}

void NemoChonkMoePool::launch_exl3_gpu_routed_prefill(
    int layer_idx,
    const float* d_x_f32,
    float* d_y_out_f32,
    const int32_t* d_topk_ids,
    const float* d_topk_weights,
    int M,
    bool add_to_y,
    cudaStream_t compute_stream)
{
    if (layer_idx < 0 || layer_idx >= static_cast<int>(layers_.size()) || M <= 0) return;
    const auto& ld = layers_[size_t(layer_idx)];
    const Exl3PrefillCtx ctx{
        ld.num_experts,
        cfg_.moe_latent_dim,
        (ld.ff_dim > 0) ? ld.ff_dim : cfg_.moe_expert_hidden_dim,
        cfg_.moe_top_k,
        ld.exl3_w1_bits_mask,
        ld.exl3_w2_bits_mask,
        cfg_.squared_relu_tanh_clamp_scale,
        d_exl3_expert_table_ + size_t(layer_idx) * size_t(max_num_experts_),
        exl3_prefill_wmma_mode_,
        exl3_prefill_fused_w1w2_,
        exl3_prefill_atomic_y_,
        exl3_prefill_nt_,
        exl3_moe_2b_vara_,
        exl3_moe_w2_red_10w_
    };
    nc_exl3_wmma_prefill_body(
        ctx, d_x_f32, d_y_out_f32, d_topk_ids, d_topk_weights,
        M, add_to_y, d_exl3_ws_, exl3_ws_bytes_, compute_stream);
}

void NemoChonkMoePool::launch_m1_exl3_full_vram_direct(
    int layer_idx,
    const int32_t* d_topk_ids,
    const float* d_topk_weights,
    const float* d_x_f32,
    float* d_y_out_f32,
    cudaStream_t compute_stream,
    const int32_t* d_early_stop)
{
    if (!is_layer_gpu_direct_exl3(layer_idx)) return;
    launch_exl3_gpu_routed(
        layer_idx, d_x_f32, d_y_out_f32,
        d_topk_ids, d_topk_weights,
        1, /*add_to_y=*/false, compute_stream, d_early_stop);
}

void NemoChonkMoePool::record_m1_exl3_full_vram_stats() noexcept {
    const int K = cfg_.moe_top_k;
    stats_.total_token_layers += 1ULL;
    stats_.total_routed_slots += uint64_t(K);
    stats_.hits_vram += uint64_t(K);
    stats_.total_vram_hits += uint64_t(K);
}

void NemoChonkMoePool::finish_exl3_m1(
    int layer_idx,
    const float* d_x_f32,
    float* d_y_out_f32,
    bool add_to_y,
    cudaStream_t compute_stream)
{
    if (layer_idx < 0 || layer_idx >= static_cast<int>(layers_.size())) return;
    const auto& ld = layers_[size_t(layer_idx)];
    const int E = ld.num_experts;
    const int L = cfg_.moe_latent_dim;
    const int FF = (ld.ff_dim > 0) ? ld.ff_dim : cfg_.moe_expert_hidden_dim;
    const int K = cfg_.moe_top_k;

    // Fast path: when 100% VRAM resident (or EXL3 resident-only fast-path), launch_m1_hits_gpu
    // already executed ALL K experts inside the GPU graph with zero host syncs and zero D2H traffic.
    if (is_layer_gpu_direct_exl3(layer_idx)) {
        if (!add_to_y && exl3_m1_topk_ids_ptr_ == nullptr) {
            // Standalone finish_layer(M=1) call when resolve_m1_slots_gpu was not used
            // (e.g. non-graph M=1 path where begin_route_async saved exl3_batch_topk_ids_ptr_).
            if (exl3_batch_topk_ids_ptr_ && exl3_batch_topk_w_ptr_) {
                launch_exl3_gpu_routed(
                    layer_idx, d_x_f32, d_y_out_f32,
                    exl3_batch_topk_ids_ptr_, exl3_batch_topk_w_ptr_,
                    1, add_to_y, compute_stream);
            }
        }
        stats_.total_token_layers += 1ULL;
        stats_.total_routed_slots += uint64_t(K);
        stats_.hits_vram += uint64_t(K);
        stats_.total_vram_hits += uint64_t(K);
        return;
    }

    // Partial-VRAM path: launch_m1_hits_gpu already computed all resident VRAM experts into d_y_out_f32.
    // Only stage and add any cold (non-resident) experts here.
    if (route_copy_recorded_) {
        HF_CUDA_CHECK(cudaEventSynchronize(ev_route_copy_));
        route_copy_recorded_ = false;
    } else {
        HF_CUDA_CHECK(cudaStreamSynchronize(copy_stream_));
    }

    stats_.total_token_layers += 1ULL;

    int cold_count = 0;
    for (int k = 0; k < K; ++k) {
        const int e = h_topk_ids_[k];
        if (e < 0 || e >= E) continue;
        ++stats_.total_routed_slots;
        if (ld.exl3_experts[size_t(e)].in_vram) {
            ++stats_.hits_vram;
            ++stats_.total_vram_hits;
        } else {
            ++cold_count;
            ++stats_.hits_ram;
            ++stats_.total_ram_misses;
        }
    }
    if (cold_count == 0) {
        return;
    }

    launch_f32_to_f16(d_x_f32, d_exl3_x_f16_, size_t(L), compute_stream);
    for (int k = 0; k < K; ++k) {
        const int e = h_topk_ids_[k];
        const float wt = h_topk_w_[k];
        if (e < 0 || e >= E) continue;
        const auto& ex = ld.exl3_experts[size_t(e)];
        if (ex.in_vram) continue;

        hf::Exl3Linear w1{};
        hf::Exl3Linear w2{};
        stage_cold_exl3_expert_async(ex, FF, w1, w2, compute_stream, layer_idx, e);

        hf::launch_exl3_linear(d_exl3_x_f16_, d_exl3_ws_, w1, d_exl3_h1_f32_, nullptr, 1, compute_stream);
        clamped_relu2_f32_to_f16_kernel<<<(FF + 255) / 256, 256, 0, compute_stream>>>(
            d_exl3_h1_f32_, d_exl3_a1_f16_, size_t(FF), cfg_.squared_relu_tanh_clamp_scale);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        hf::launch_exl3_linear(d_exl3_a1_f16_, d_exl3_ws_, w2, d_exl3_y_f32_, nullptr, 1, compute_stream);
        weighted_add_f32_kernel<<<(L + 255) / 256, 256, 0, compute_stream>>>(
            d_y_out_f32, d_exl3_y_f32_, wt, L);
        HF_CUDA_CHECK(cudaPeekAtLastError());

        HF_CUDA_CHECK(cudaEventRecord(ev_exl3_stage_, compute_stream));
        exl3_stage_busy_ = true;
    }
}

void NemoChonkMoePool::finish_exl3_batch(
    int layer_idx,
    const float* d_x_f32,
    float* d_y_out_f32,
    int M,
    bool add_to_y,
    cudaStream_t compute_stream)
{
    if (layer_idx < 0 || layer_idx >= static_cast<int>(layers_.size()) || M <= 0) return;

    const auto& ld_hdr = layers_[size_t(layer_idx)];
    const int E = ld_hdr.num_experts;
    const int L = cfg_.moe_latent_dim;
    const int FF = (ld_hdr.ff_dim > 0) ? ld_hdr.ff_dim : cfg_.moe_expert_hidden_dim;
    const int K = cfg_.moe_top_k;

    // Zero-sync GPU-indexed path for full-VRAM (or resident-only) MTP-3 / spec-verify (M = 2..8)
    // AND grouped tiled GPU prefill (M > 8): zero host syncs, zero D2H/H2D, zero atomics!
    if (exl3_batch_used_gpu_route_ && is_layer_gpu_direct_exl3(layer_idx) &&
        exl3_batch_topk_ids_ptr_ && exl3_batch_topk_w_ptr_) {
        if (M <= EXL3_GPU_BATCH_MAX_M) {
            launch_exl3_gpu_routed(
                layer_idx, d_x_f32, d_y_out_f32,
                exl3_batch_topk_ids_ptr_, exl3_batch_topk_w_ptr_,
                M, add_to_y, compute_stream);
        } else {
            launch_exl3_gpu_routed_prefill(
                layer_idx, d_x_f32, d_y_out_f32,
                exl3_batch_topk_ids_ptr_, exl3_batch_topk_w_ptr_,
                M, add_to_y, compute_stream);
        }
        stats_.total_token_layers += uint64_t(M);
        stats_.total_routed_slots += uint64_t(M) * uint64_t(K);
        stats_.hits_vram += uint64_t(M) * uint64_t(K);
        stats_.total_vram_hits += uint64_t(M) * uint64_t(K);
        exl3_batch_used_gpu_route_ = false;
        return;
    }

    if (route_copy_recorded_) {
        HF_CUDA_CHECK(cudaEventSynchronize(ev_route_copy_));
        route_copy_recorded_ = false;
    } else {
        HF_CUDA_CHECK(cudaStreamSynchronize(copy_stream_));
    }

    const auto& ld = layers_[size_t(layer_idx)];
    if (!add_to_y) {
        HF_CUDA_CHECK(cudaMemsetAsync(
            d_y_out_f32, 0, size_t(M) * size_t(L) * sizeof(float), compute_stream));
    }
    stats_.total_token_layers += uint64_t(M);

    const int max_m_chunk = std::max(1, static_cast<int>(exl3_max_pairs_ / size_t(std::max(1, K))));
    for (int m0 = 0; m0 < M; m0 += max_m_chunk) {
        const int mc = std::min(max_m_chunk, M - m0);
        if (m0 > 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                h_topk_ids_, exl3_batch_topk_ids_ptr_ + size_t(m0) * size_t(K),
                size_t(mc) * size_t(K) * sizeof(int32_t), cudaMemcpyDeviceToHost, copy_stream_));
            HF_CUDA_CHECK(cudaMemcpyAsync(
                h_topk_w_, exl3_batch_topk_w_ptr_ + size_t(m0) * size_t(K),
                size_t(mc) * size_t(K) * sizeof(float), cudaMemcpyDeviceToHost, copy_stream_));
            HF_CUDA_CHECK(cudaStreamSynchronize(copy_stream_));
        }

        std::fill(exl3_counts_.begin(), exl3_counts_.end(), 0);
        for (int m = 0; m < mc; ++m) {
            for (int k = 0; k < K; ++k) {
                const int e = h_topk_ids_[m * K + k];
                if (e >= 0 && e < E) ++exl3_counts_[size_t(e)];
            }
        }
        int total_pairs = 0;
        for (int e = 0; e < E; ++e) {
            exl3_offsets_[size_t(e)] = total_pairs;
            exl3_cursors_[size_t(e)] = total_pairs;
            total_pairs += exl3_counts_[size_t(e)];
        }
        if (total_pairs == 0) continue;

        if (exl3_tok_h2d_recorded_ && ev_exl3_tok_h2d_) {
            HF_CUDA_CHECK(cudaEventSynchronize(ev_exl3_tok_h2d_));
            exl3_tok_h2d_recorded_ = false;
        }

        for (int m = 0; m < mc; ++m) {
            for (int k = 0; k < K; ++k) {
                const int e = h_topk_ids_[m * K + k];
                if (e >= 0 && e < E) {
                    const int pos = exl3_cursors_[size_t(e)]++;
                    h_exl3_tok_idx_[pos] = m0 + m;
                    h_exl3_tok_w_[pos] = h_topk_w_[m * K + k];
                }
            }
        }

        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_exl3_tok_idx_, h_exl3_tok_idx_, size_t(total_pairs) * sizeof(int32_t),
            cudaMemcpyHostToDevice, compute_stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_exl3_tok_w_, h_exl3_tok_w_, size_t(total_pairs) * sizeof(float),
            cudaMemcpyHostToDevice, compute_stream));
        HF_CUDA_CHECK(cudaEventRecord(ev_exl3_tok_h2d_, compute_stream));
        exl3_tok_h2d_recorded_ = true;

        for (int e = 0; e < E; ++e) {
            const int cnt = exl3_counts_[size_t(e)];
            if (cnt <= 0) continue;
            const int off = exl3_offsets_[size_t(e)];
            const auto& ex = ld.exl3_experts[size_t(e)];
            stats_.total_routed_slots += uint64_t(cnt);

            hf::Exl3Linear w1{};
            hf::Exl3Linear w2{};
            if (ex.in_vram) {
                w1 = ex.w1_gpu;
                w2 = ex.w2_gpu;
                stats_.hits_vram += uint64_t(cnt);
                stats_.total_vram_hits += uint64_t(cnt);
            } else {
                stage_cold_exl3_expert_async(ex, FF, w1, w2, compute_stream, layer_idx, e);
                stats_.hits_ram += uint64_t(cnt);
                stats_.total_ram_misses += uint64_t(cnt);
            }

            auto align256_b = [](size_t n) noexcept -> size_t { return (n + 255ULL) & ~255ULL; };
            half*  x_f16_buf  = d_exl3_x_f16_;
            float* h1_f32_buf = d_exl3_h1_f32_;
            half*  a1_f16_buf = d_exl3_a1_f16_;
            float* y_f32_buf  = d_exl3_y_f32_;
            int slot_cap = exl3_max_m_slot_;
            if (!x_f16_buf || !h1_f32_buf || !a1_f16_buf || !y_f32_buf) {
                // Full-VRAM EXL3 reclaimed dead cold-staging scratch: borrow tail of d_exl3_ws_
                // safely above launch_exl3_linear's working region (0 extra VRAM!).
                const size_t per_tok_b = align256_b(size_t(L) * sizeof(half))
                                       + align256_b(size_t(FF) * sizeof(float))
                                       + align256_b(size_t(FF) * sizeof(half))
                                       + align256_b(size_t(L) * sizeof(float));
                const size_t max_tail_b = exl3_ws_bytes_ / 2ULL;
                const int fit_c = (per_tok_b > 0) ? static_cast<int>(max_tail_b / per_tok_b) : 0;
                if (fit_c <= 0) {
                    throw std::runtime_error(
                        "NemoChonkMoePool::finish_exl3_batch: insufficient d_exl3_ws_ for fallback scratch");
                }
                slot_cap = std::max(1, std::min({exl3_max_m_slot_, fit_c, 16}));
                const size_t bx = align256_b(size_t(slot_cap) * size_t(L) * sizeof(half));
                const size_t bh = align256_b(size_t(slot_cap) * size_t(FF) * sizeof(float));
                const size_t ba = align256_b(size_t(slot_cap) * size_t(FF) * sizeof(half));
                const size_t by = align256_b(size_t(slot_cap) * size_t(L) * sizeof(float));
                const size_t tot = bx + bh + ba + by;
                uint8_t* tail = static_cast<uint8_t*>(d_exl3_ws_) + ((exl3_ws_bytes_ - tot) & ~255ULL);
                x_f16_buf  = reinterpret_cast<half*>(tail);
                h1_f32_buf = reinterpret_cast<float*>(tail + bx);
                a1_f16_buf = reinterpret_cast<half*>(tail + bx + bh);
                y_f32_buf  = reinterpret_cast<float*>(tail + bx + bh + ba);
            }

            for (int p0 = 0; p0 < cnt; p0 += slot_cap) {
                const int c = std::min(slot_cap, cnt - p0);
                const int32_t* d_idx_slice = d_exl3_tok_idx_ + off + p0;
                const float* d_w_slice = d_exl3_tok_w_ + off + p0;

                const size_t x_elems = size_t(c) * size_t(L);
                gather_f32_to_f16_rows_kernel<<<int((x_elems + 255) / 256), 256, 0, compute_stream>>>(
                    d_x_f32, d_idx_slice, x_f16_buf, c, L);
                HF_CUDA_CHECK(cudaPeekAtLastError());

                hf::launch_exl3_linear(
                    x_f16_buf, d_exl3_ws_, w1, h1_f32_buf, nullptr, c, compute_stream);

                const size_t h_elems = size_t(c) * size_t(FF);
                clamped_relu2_f32_to_f16_kernel<<<int((h_elems + 255) / 256), 256, 0, compute_stream>>>(
                    h1_f32_buf, a1_f16_buf, h_elems, cfg_.squared_relu_tanh_clamp_scale);
                HF_CUDA_CHECK(cudaPeekAtLastError());

                hf::launch_exl3_linear(
                    a1_f16_buf, d_exl3_ws_, w2, y_f32_buf, nullptr, c, compute_stream);

                scatter_weighted_add_f32_rows_kernel<<<int((x_elems + 255) / 256), 256, 0, compute_stream>>>(
                    y_f32_buf, d_idx_slice, d_w_slice, d_y_out_f32, c, L);
                HF_CUDA_CHECK(cudaPeekAtLastError());
            }

            if (!ex.in_vram) {
                HF_CUDA_CHECK(cudaEventRecord(ev_exl3_stage_, compute_stream));
                exl3_stage_busy_ = true;
            }
        }
    }
}

void NemoChonkMoePool::resolve_m1_slots_gpu(
    int layer_idx,
    const int32_t* d_topk_ids,
    const float* d_topk_weights,
    cudaStream_t compute_stream)
{
    if (exl3_mode_) {
        (void)layer_idx;
        (void)compute_stream;
        exl3_m1_topk_ids_ptr_ = d_topk_ids;
        exl3_m1_topk_w_ptr_ = d_topk_weights;
        return;
    }
    const auto& ld = layers_[layer_idx];
    const int E = ld.num_experts;
    const int K = cfg_.moe_top_k;
    const uint32_t* d_sup = d_super_expert_mask_ ? (d_super_expert_mask_ + size_t(layer_idx) * 16) : nullptr;
    nemochonk_moe_m1_resolve_slots_kernel<<<1, 1, 0, compute_stream>>>(
        d_topk_ids, d_topk_weights,
        d_expert_to_slot_ + size_t(layer_idx) * size_t(max_num_experts_),
        d_sup,
        ld.vram_base, ld.packed_bytes,
        ld.off_w1_q, ld.off_w1_s, ld.off_w2_q, ld.off_w2_s,
        K, E, tail_skip_thresh_, s2_redirect_thresh_,
        &d_m1_desc_[0],
        reinterpret_cast<MoeM1RouteResDev*>(d_route_res_));
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void NemoChonkMoePool::begin_route_m1_async(
    int layer_idx,
    const float* d_x_f32,
    cudaStream_t compute_stream)
{
    if (layer_idx < 0 || layer_idx >= static_cast<int>(layers_.size())) {
        return;
    }
    if (exl3_mode_) {
        (void)d_x_f32;
        if (is_layer_gpu_direct_exl3(layer_idx)) {
            // 100% VRAM resident (full or trunk-full) or resident-only: zero D2H copy, zero host sync — Graph B executes all K experts on GPU.
            return;
        }
        const int K = cfg_.moe_top_k;
        HF_CUDA_CHECK(cudaEventRecord(ev_route_done_, compute_stream));
        HF_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, ev_route_done_, 0));
        HF_CUDA_CHECK(cudaMemcpyAsync(
            h_topk_ids_, exl3_m1_topk_ids_ptr_, size_t(K) * sizeof(int32_t),
            cudaMemcpyDeviceToHost, copy_stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(
            h_topk_w_, exl3_m1_topk_w_ptr_, size_t(K) * sizeof(float),
            cudaMemcpyDeviceToHost, copy_stream_));
        HF_CUDA_CHECK(cudaEventRecord(ev_route_copy_, copy_stream_));
        route_copy_recorded_ = true;
        return;
    }
    join_async_cpu_dispatch();

    HF_CUDA_CHECK(cudaEventRecord(ev_route_done_, compute_stream));
    HF_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, ev_route_done_, 0));
    if (last_compute_stream_ == nullptr || last_compute_stream_ == compute_stream) {
        in_flight_since_clock_ = step_clock_ + 1;
        last_compute_stream_ = compute_stream;
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(h_route_res_, d_route_res_, sizeof(MoeM1RouteRes),
                                  cudaMemcpyDeviceToHost, copy_stream_));
    const bool copy_x_for_cpu =
        cpu_miss_enabled_ && !is_layer_pinned(layer_idx) &&
        h_x_m1_ && h_y_cpu_m1_ && d_y_cpu_m1_ && d_x_f32 && (cpu_miss_cap_ > 0);
    if (copy_x_for_cpu) {
        HF_CUDA_CHECK(cudaMemcpyAsync(h_x_m1_, d_x_f32, size_t(cfg_.moe_latent_dim) * sizeof(float),
                                      cudaMemcpyDeviceToHost, copy_stream_));
    }
    HF_CUDA_CHECK(cudaEventRecord(ev_route_copy_, copy_stream_));
    route_copy_recorded_ = true;
    route_copied_x_ = copy_x_for_cpu;

    if (async_cpu_dispatch_ && cpu_dispatch_thread_.joinable() && (copy_x_for_cpu || async_dma_promote_)) {
        const bool need_y_sync = copy_x_for_cpu && (y_cpu_h2d_recorded_ && last_y_cpu_stream_ != compute_stream);
        {
            std::lock_guard<std::mutex> lk(dispatch_mtx_);
            dispatch_mode_ = DispatchMode::M1;
            dispatch_layer_idx_ = layer_idx;
            dispatch_need_y_sync_ = need_y_sync;
            dispatch_allow_cpu_ = copy_x_for_cpu;
            dispatch_dma_promoted_ = false;
            dispatch_verify_ready_ = false;
            dispatch_done_ = false;
            dispatch_pending_ = true;
        }
        async_cpu_dispatched_ = true;
        dispatch_cv_.notify_one();
    } else {
        async_cpu_dispatched_ = false;
    }
}

void NemoChonkMoePool::launch_m1_hits_gpu(
    int layer_idx,
    const float* d_x_f32,
    float* d_y_out_f32,
    cudaStream_t compute_stream)
{
    if (exl3_mode_) {
        if (exl3_m1_topk_ids_ptr_ && exl3_m1_topk_w_ptr_) {
            // Capturable inside Graph B: executes all VRAM-resident experts in 5 GPU-indexed launches!
            launch_exl3_gpu_routed(
                layer_idx, d_x_f32, d_y_out_f32,
                exl3_m1_topk_ids_ptr_, exl3_m1_topk_w_ptr_,
                1, /*add_to_y=*/false, compute_stream);
        }
        return;
    }
    if (layer_idx < 0 || layer_idx >= static_cast<int>(layers_.size())) {
        return;
    }
    const int K = cfg_.moe_top_k;
    const int L = cfg_.moe_latent_dim;
    const int FF = (layers_[size_t(layer_idx)].ff_dim > 0)
        ? layers_[size_t(layer_idx)].ff_dim
        : cfg_.moe_expert_hidden_dim;
    const int32_t* d_hit_k = &d_route_res_->hit_k;

    launch_mxfp4_quant_act_int8(d_x_f32, d_x_q_m1_, d_x_s_m1_, 1, L, compute_stream);
    launch_mxfp4_moe_w1_clamped_relu2_m1(
        &d_m1_desc_[0], d_hit_k, d_x_q_m1_, d_x_s_m1_, d_inter_m1_,
        K, L, FF, cfg_.squared_relu_tanh_clamp_scale, compute_stream);
    if (w2_col_major_) {
        launch_mxfp4_moe_w2_sparse_m1(
            &d_m1_desc_[0], d_hit_k, d_inter_m1_, d_w2_part_m1_, d_y_out_f32,
            K, L, FF, compute_stream, /*add_to_y=*/false,
            w2_sparsity_probe_ ? d_w2_sparsity_cnt_ : nullptr);
    } else {
        launch_mxfp4_quant_act_int8_active(
            d_inter_m1_, d_inter_q_m1_, d_inter_s_m1_, d_hit_k, K, FF, compute_stream);
        launch_mxfp4_moe_w2_accum_m1(
            &d_m1_desc_[0], d_hit_k, d_inter_q_m1_, d_inter_s_m1_, d_y_out_f32,
            K, L, FF, compute_stream, /*add_to_y=*/false);
    }
}

void NemoChonkMoePool::finish_m1_layer(
    int layer_idx,
    const float* d_x_f32,
    float* d_y_out_f32,
    cudaStream_t compute_stream)
{
    if (exl3_mode_) {
        finish_exl3_m1(layer_idx, d_x_f32, d_y_out_f32, /*add_to_y=*/false, compute_stream);
        return;
    }
    (void)d_x_f32;
    if (layer_idx < 0 || layer_idx >= static_cast<int>(layers_.size())) {
        return;
    }
    auto& ld = layers_[layer_idx];
    const int L = cfg_.moe_latent_dim;
    const int FF = (ld.ff_dim > 0) ? ld.ff_dim : cfg_.moe_expert_hidden_dim;
    const int E = ld.num_experts;

    // Join background CPU miss dispatcher BEFORE acquiring reg_rw_mtx_ to avoid
    // any 3-thread writer-preferring shared_mutex deadlock with prefetch_thread_.
    bool used_async = false;
    bool dma_promoted = false;
    int cpu_ids[16], cpu_k = 0;
    float cpu_w[16];
    int gpu_ids[16], gpu_k = 0;
    float gpu_w[16];
    int miss_slots[16];
    if (async_cpu_dispatched_) {
        const bool same_layer = (dispatch_layer_idx_ == layer_idx);
        join_async_cpu_dispatch();
        HF_CUDA_CHECK(dispatch_err_);
        if (same_layer && dispatch_mode_ == DispatchMode::M1) {
            used_async = true;
            dma_promoted = dispatch_dma_promoted_;
            cpu_k = dispatch_cpu_k_;
            gpu_k = dispatch_gpu_k_;
            for (int i = 0; i < cpu_k; ++i) {
                cpu_ids[i] = dispatch_cpu_ids_[i];
                cpu_w[i] = dispatch_cpu_w_[i];
            }
            for (int i = 0; i < gpu_k; ++i) {
                gpu_ids[i] = dispatch_gpu_ids_[i];
                gpu_w[i] = dispatch_gpu_w_[i];
                if (dma_promoted) {
                    miss_slots[i] = dispatch_gpu_slots_[i];
                }
            }
        }
    }

    if (!used_async) {
        if (route_copy_recorded_) {
            HF_CUDA_CHECK(cudaEventSynchronize(ev_route_copy_));
            route_copy_recorded_ = false;
        } else {
            HF_CUDA_CHECK(cudaStreamSynchronize(copy_stream_));
        }
    }

    const int hit_k = std::clamp(int(h_route_res_->hit_k), 0, 16);
    const int miss_k = std::clamp(int(h_route_res_->miss_k), 0, 16);
    stats_.s2_redirects += uint64_t(h_route_res_->s2_redirects);
    stats_.tail_skips   += uint64_t(h_route_res_->tail_skips);
    stats_.total_vram_hits    += uint64_t(hit_k);
    stats_.total_ram_misses   += uint64_t(miss_k);
    stats_.total_routed_slots += uint64_t(hit_k + miss_k);
    stats_.total_token_layers += 1ULL;

    for (int i = 0; i < hit_k; ++i) {
        const int s = h_route_res_->hit_slots[i];
        if (s >= 0 && s < ld.num_vram_slots) {
            ld.slot_last_use[s] = ++step_clock_;
            ld.slot_freq[s] = std::min<uint32_t>(ld.slot_freq[s] + 4u, 64u);
        }
        record_expert_touch(ld, h_route_res_->hit_ids[i], 1.0f);
        ++stats_.hits_vram;
    }

    if (miss_k <= 0) {
        if (ld.pure_lru && hit_k > 0) {
            touch_pure_lru_hits(ld, h_route_res_->hit_ids, hit_k);
        }
        return;
    }
    for (int i = 0; i < miss_k; ++i) {
        record_expert_touch(ld, h_route_res_->miss_ids[i], 1.0f);
    }

    std::shared_lock<std::shared_mutex> reg_rlock(reg_rw_mtx_);
    ActiveScope active_guard(inference_active_);

    uint8_t stack_mask[512] = {};
    std::vector<uint8_t> heap_mask;
    uint8_t* active_mask = stack_mask;
    if (E > 512) {
        heap_mask.assign(size_t(E), 0);
        active_mask = heap_mask.data();
    }
    for (int i = 0; i < hit_k; ++i) {
        const int e = h_route_res_->hit_ids[i];
        if (e >= 0 && e < E) active_mask[e] = 1;
    }

    if (used_async) {
        for (int i = 0; i < cpu_k; ++i) {
            const int e = cpu_ids[i];
            if (e >= 0 && e < E) {
                active_mask[e] = 1;
                ++ld.ram_miss_hits[e];
                if (ld.expert_in_ram[e]) {
                    ++stats_.hits_ram;
                } else {
                    ++stats_.hits_nvme;
                    ld.expert_in_ram[e] = 1;
                    ++stats_.ram_experts;
                }
            }
        }
        for (int i = 0; i < gpu_k; ++i) {
            const int e = gpu_ids[i];
            if (e >= 0 && e < E) {
                active_mask[e] = 1;
                ld.ram_miss_hits[e] = 0;
            }
        }
    } else {
        // Partial hybrid split: run up to cpu_miss_cap_ misses on CPU AVX-512 pool,
        // and send only overflow misses (and hot ram_miss_hits >= 3) via GPU-DMA.
        const bool allow_cpu = route_copied_x_ && cpu_miss_enabled_ &&
            h_x_m1_ && h_y_cpu_m1_ && d_y_cpu_m1_ && (cpu_miss_cap_ > 0);
        for (int i = 0; i < miss_k; ++i) {
            const int e = h_route_res_->miss_ids[i];
            const float w = h_route_res_->miss_w[i];
            if (e >= 0 && e < E) active_mask[e] = 1;
            if (allow_cpu && cpu_k < cpu_miss_cap_ && e >= 0 && e < E && ld.ram_miss_hits[e] < 3) {
                cpu_ids[cpu_k] = e;
                cpu_w[cpu_k] = w;
                ++cpu_k;
                ++ld.ram_miss_hits[e];
                if (ld.expert_in_ram[e]) {
                    ++stats_.hits_ram;
                } else {
                    ++stats_.hits_nvme;
                    ld.expert_in_ram[e] = 1;
                    ++stats_.ram_experts;
                }
            } else {
                gpu_ids[gpu_k] = e;
                gpu_w[gpu_k] = w;
                ++gpu_k;
                if (e >= 0 && e < E) {
                    ld.ram_miss_hits[e] = 0;
                    if (!ld.expert_in_ram[e]) {
                        advise_expert_willneed(
                            ld.mmap_w1_q[e], ld.w1_q_bytes,
                            ld.mmap_w1_s[e], ld.w1_s_bytes,
                            ld.mmap_w2_q[e], ld.w2_q_bytes,
                            ld.mmap_w2_s[e], ld.w2_s_bytes);
                    }
                }
            }
        }
    }

    // If async dispatch didn't already kick off GPU-DMA, start it BEFORE CPU AVX-512 misses
    // whenever strictly safe evictable slots exist so PCIe H2D overlaps with CPU misses + y_cpu H2D!
    bool early_dma_promoted = false;
    if (gpu_k > 0 && !(used_async && dma_promoted) && cpu_k > 0 &&
        ld.pure_lru == nullptr && E <= 512) {
        const int safe_slots = count_safe_evictable_slots(
            ld.num_vram_slots, ld.slot_to_expert.data(), ld.slot_last_use.data(),
            ld.super_mask, active_mask, in_flight_since_clock_);
        if (safe_slots >= gpu_k) {
            promote_wave_async(ld, gpu_ids, nullptr, gpu_k, active_mask, 0,
                               miss_slots, &in_flight_since_clock_, /*compute_stream=*/nullptr,
                               h_slot_upd_, /*strict_no_compute_sync=*/true);
            early_dma_promoted = true;
        }
    }

    if (cpu_k > 0) {
        stats_.ram_bytes = std::max(ram_prefetched_bytes_.load(std::memory_order_relaxed),
                                    size_t(stats_.ram_experts) * max_packed_bytes_);
        if (!used_async) {
            if (y_cpu_h2d_recorded_ && last_y_cpu_stream_ != compute_stream && ev_y_cpu_h2d_) {
                HF_CUDA_CHECK(cudaEventSynchronize(ev_y_cpu_h2d_));
            }
            run_cpu_m1_misses(ld, cpu_ids, cpu_w, cpu_k);
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(d_y_cpu_m1_, h_y_cpu_m1_, size_t(L) * sizeof(float),
                                      cudaMemcpyHostToDevice, compute_stream));
        HF_CUDA_CHECK(cudaEventRecord(ev_y_cpu_h2d_, compute_stream));
        y_cpu_h2d_recorded_ = true;
        last_y_cpu_stream_ = compute_stream;
        nemochonk_moe_add_f32_m1_kernel<<<(L + 255) / 256, 256, 0, compute_stream>>>(
            d_y_out_f32, d_y_cpu_m1_, L);
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }

    if (gpu_k <= 0) {
        if (ld.pure_lru && hit_k > 0) {
            touch_pure_lru_hits(ld, h_route_res_->hit_ids, hit_k);
        }
        return;
    }

    if (!(used_async && dma_promoted) && !early_dma_promoted) {
        promote_wave_async(ld, gpu_ids, nullptr, gpu_k, active_mask, 0,
                           miss_slots, &in_flight_since_clock_, compute_stream, h_slot_upd_);
    }

    // Queue all miss metadata H2D copies on copy_stream_ right behind the expert DMA so they
    // overlap with Graph B and avoid per-copy SDMA blit stalls on compute_stream!
    Mxfp4MoeM1Desc& hm = h_m1_desc_[1];
    for (int i = 0; i < gpu_k; ++i) {
        const uint8_t* base = ld.vram_base + size_t(miss_slots[i]) * ld.packed_bytes;
        hm.w1_q[i] = base + ld.off_w1_q;
        hm.w1_s[i] = base + ld.off_w1_s;
        hm.w2_q[i] = base + ld.off_w2_q;
        hm.w2_s[i] = base + ld.off_w2_s;
        hm.w[i] = gpu_w[i];
    }
    h_gpu_miss_k_[1] = gpu_k;
    if (gpu_k > 1) {
        HF_CUDA_CHECK(cudaMemcpyAsync(d_slot_upd_, h_slot_upd_, size_t(gpu_k) * sizeof(SlotUpdate),
                                      cudaMemcpyHostToDevice, copy_stream_));
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(&d_m1_desc_[1], &hm, sizeof(Mxfp4MoeM1Desc),
                                  cudaMemcpyHostToDevice, copy_stream_));
    HF_CUDA_CHECK(cudaMemcpyAsync(&d_gpu_miss_k_[1], &h_gpu_miss_k_[1], sizeof(int32_t),
                                  cudaMemcpyHostToDevice, copy_stream_));
    HF_CUDA_CHECK(cudaEventRecord(ev_dma_done_, copy_stream_));
    HF_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ev_dma_done_, 0));

    if (gpu_k == 1) {
        nemochonk_moe_update_slot_map_1_kernel<<<1, 32, 0, compute_stream>>>(
            d_expert_to_slot_ + size_t(layer_idx) * size_t(max_num_experts_),
            h_slot_upd_[0].old_e, h_slot_upd_[0].new_e, h_slot_upd_[0].slot, E);
    } else {
        nemochonk_moe_update_slot_map_kernel<<<1, 32, 0, compute_stream>>>(
            d_expert_to_slot_ + size_t(layer_idx) * size_t(max_num_experts_),
            reinterpret_cast<const SlotUpdateDev*>(d_slot_upd_), gpu_k, E);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());

    launch_mxfp4_moe_w1_clamped_relu2_m1(
        &d_m1_desc_[1], &d_gpu_miss_k_[1], d_x_q_m1_, d_x_s_m1_, d_inter_m1_,
        gpu_k, L, FF, cfg_.squared_relu_tanh_clamp_scale, compute_stream);
    if (w2_col_major_) {
        launch_mxfp4_moe_w2_sparse_m1(
            &d_m1_desc_[1], &d_gpu_miss_k_[1], d_inter_m1_, d_w2_part_m1_, d_y_out_f32,
            gpu_k, L, FF, compute_stream, /*add_to_y=*/true,
            w2_sparsity_probe_ ? d_w2_sparsity_cnt_ : nullptr);
    } else {
        launch_mxfp4_quant_act_int8_active(
            d_inter_m1_, d_inter_q_m1_, d_inter_s_m1_, &d_gpu_miss_k_[1], gpu_k, FF, compute_stream);
        launch_mxfp4_moe_w2_accum_m1(
            &d_m1_desc_[1], &d_gpu_miss_k_[1], d_inter_q_m1_, d_inter_s_m1_, d_y_out_f32,
            gpu_k, L, FF, compute_stream, /*add_to_y=*/true);
    }
}

void NemoChonkMoePool::begin_route_async(
    int layer_idx,
    const int32_t* d_topk_ids,
    const float* d_topk_weights,
    int M,
    cudaStream_t compute_stream,
    const float* d_x_f32,
    bool is_spec_verify)
{
    if (exl3_mode_) {
        (void)layer_idx;
        (void)d_x_f32;
        (void)is_spec_verify;
        exl3_batch_topk_ids_ptr_ = d_topk_ids;
        exl3_batch_topk_w_ptr_ = d_topk_weights;
        if (is_layer_gpu_direct_exl3(layer_idx) && (M <= EXL3_GPU_BATCH_MAX_M || can_use_exl3_prefill_grouped(layer_idx, M))) {
            // Zero-sync GPU-indexed path for M=1..17 (verify / M=1) and grouped tiled prefill (M > 17).
            exl3_batch_used_gpu_route_ = true;
            return;
        }
        exl3_batch_used_gpu_route_ = false;
        const int K = cfg_.moe_top_k;
        const int max_m_chunk = std::max(1, static_cast<int>(exl3_max_pairs_ / size_t(std::max(1, K))));
        const int copy_m = std::min(M, max_m_chunk);
        HF_CUDA_CHECK(cudaEventRecord(ev_route_done_, compute_stream));
        HF_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, ev_route_done_, 0));
        HF_CUDA_CHECK(cudaMemcpyAsync(
            h_topk_ids_, d_topk_ids, size_t(copy_m) * size_t(K) * sizeof(int32_t),
            cudaMemcpyDeviceToHost, copy_stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(
            h_topk_w_, d_topk_weights, size_t(copy_m) * size_t(K) * sizeof(float),
            cudaMemcpyDeviceToHost, copy_stream_));
        HF_CUDA_CHECK(cudaEventRecord(ev_route_copy_, copy_stream_));
        route_copy_recorded_ = true;
        return;
    }
    join_async_cpu_dispatch();
    dispatch_verify_ready_ = false;
    dispatch_dma_promoted_ = false;

    const int K = cfg_.moe_top_k;
    HF_CUDA_CHECK(cudaEventRecord(ev_route_done_, compute_stream));
    HF_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, ev_route_done_, 0));
    if (last_compute_stream_ == nullptr || last_compute_stream_ == compute_stream) {
        in_flight_since_clock_ = step_clock_ + 1;
        last_compute_stream_ = compute_stream;
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(h_topk_ids_, d_topk_ids, size_t(M) * size_t(K) * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, copy_stream_));
    HF_CUDA_CHECK(cudaMemcpyAsync(h_topk_w_,   d_topk_weights, size_t(M) * size_t(K) * sizeof(float),
                                  cudaMemcpyDeviceToHost, copy_stream_));
    const bool copy_x_verify =
        cpu_verify_miss_enabled_ && is_spec_verify &&
        M >= 2 && M <= MAX_VERIFY_M && d_x_f32 != nullptr && h_x_verify_ != nullptr;
    if (copy_x_verify) {
        HF_CUDA_CHECK(cudaMemcpyAsync(
            h_x_verify_, d_x_f32, size_t(M) * size_t(cfg_.moe_latent_dim) * sizeof(float),
            cudaMemcpyDeviceToHost, copy_stream_));
    }
    HF_CUDA_CHECK(cudaEventRecord(ev_route_copy_, copy_stream_));
    route_copy_recorded_ = true;
    route_copied_x_ = false;
    route_copied_x_verify_ = copy_x_verify;
    route_copied_x_verify_m_ = copy_x_verify ? M : 0;

    if (is_spec_verify && copy_x_verify && async_verify_dispatch_ &&
        cpu_dispatch_thread_.joinable() &&
        layer_idx >= 0 && layer_idx < static_cast<int>(layers_.size())) {
        const bool need_vy_sync = (verify_y_h2d_recorded_ && ev_verify_y_h2d_ != nullptr);
        verify_y_h2d_recorded_ = false;
        {
            std::lock_guard<std::mutex> lk(dispatch_mtx_);
            dispatch_mode_ = DispatchMode::VERIFY_M;
            dispatch_layer_idx_ = layer_idx;
            dispatch_verify_M_ = M;
            dispatch_need_verify_y_sync_ = need_vy_sync;
            dispatch_verify_ready_ = false;
            dispatch_done_ = false;
            dispatch_pending_ = true;
        }
        async_cpu_dispatched_ = true;
        dispatch_cv_.notify_one();
    } else {
        async_cpu_dispatched_ = false;
    }
}

void NemoChonkMoePool::finish_layer(
    int layer_idx,
    const float* d_x_f32,
    float* d_y_out_f32,
    int M,
    bool add_to_y,
    __nv_bfloat16* d_scratch_bf16,
    float* d_scratch_f32,
    cublasHandle_t cublas,
    cudaStream_t compute_stream,
    bool is_spec_verify)
{
    if (exl3_mode_) {
        (void)d_scratch_bf16;
        (void)d_scratch_f32;
        (void)cublas;
        (void)is_spec_verify;
        if (M == 1 && exl3_batch_used_gpu_route_ && is_layer_gpu_direct_exl3(layer_idx) &&
            exl3_batch_topk_ids_ptr_ && exl3_batch_topk_w_ptr_) {
            launch_exl3_gpu_routed(
                layer_idx, d_x_f32, d_y_out_f32,
                exl3_batch_topk_ids_ptr_, exl3_batch_topk_w_ptr_,
                1, add_to_y, compute_stream);
            stats_.total_token_layers += 1ULL;
            stats_.total_routed_slots += uint64_t(cfg_.moe_top_k);
            stats_.hits_vram += uint64_t(cfg_.moe_top_k);
            stats_.total_vram_hits += uint64_t(cfg_.moe_top_k);
            exl3_batch_used_gpu_route_ = false;
        } else if (M == 1 && !is_layer_gpu_direct_exl3(layer_idx)) {
            // Standalone non-graph M=1 on partial-VRAM EXL3: run VRAM hits via GPU-indexed kernel,
            // then stage/add cold experts via finish_exl3_m1.
            if (exl3_batch_topk_ids_ptr_ && exl3_batch_topk_w_ptr_) {
                launch_exl3_gpu_routed(
                    layer_idx, d_x_f32, d_y_out_f32,
                    exl3_batch_topk_ids_ptr_, exl3_batch_topk_w_ptr_,
                    1, add_to_y, compute_stream);
            }
            finish_exl3_m1(layer_idx, d_x_f32, d_y_out_f32, /*add_to_y=*/true, compute_stream);
        } else if (M == 1) {
            finish_exl3_m1(layer_idx, d_x_f32, d_y_out_f32, add_to_y, compute_stream);
        } else if (M > 1) {
#if defined(NEFON_HAS_OPUS_K1_K2_K3) && NEFON_HAS_OPUS_K1_K2_K3
            if (opus_k1::opus_k1_wmma_env_enabled() &&
                M >= 64 && exl3_batch_used_gpu_route_ && is_layer_gpu_direct_exl3(layer_idx) &&
                exl3_batch_topk_ids_ptr_ && exl3_batch_topk_w_ptr_ &&
                d_exl3_ws_ != nullptr && exl3_ws_bytes_ > 0 &&
                layer_idx >= 0 && layer_idx < static_cast<int>(layers_.size())) {
                const auto& ld_k1 = layers_[size_t(layer_idx)];
                const int k1_L = cfg_.moe_latent_dim;
                const int k1_FF = (ld_k1.ff_dim > 0) ? ld_k1.ff_dim : cfg_.moe_expert_hidden_dim;
                const int k1_K = cfg_.moe_top_k;
                const int k1_E = ld_k1.num_experts;
                constexpr uint64_t kK1SupportedMask =
                    (1ULL << 2) | (1ULL << 25) | (1ULL << 3) | (1ULL << 4);
                const bool k1_bits_ok =
                    ((ld_k1.exl3_w1_bits_mask & ~kK1SupportedMask) == 0ULL) &&
                    ((ld_k1.exl3_w2_bits_mask & ~kK1SupportedMask) == 0ULL);
                if (k1_bits_ok && k1_L > 0 && (k1_L % 128) == 0 &&
                    k1_FF > 0 && (k1_FF % 128) == 0 && k1_K > 0 && k1_E > 0) {
                    static_assert(sizeof(Exl3MoeExpertDev) == sizeof(opus_k1::OpusK1ExpertDev),
                                  "Exl3MoeExpertDev must match OpusK1ExpertDev ABI");
                    constexpr int kK1Rb = 4;
                    bool k1_use_yp = opus_k1::opus_k1_nonatomic_env_enabled();
                    int m_sub = std::min(M, int(opus_k1::kMaxPrefillM));
                    while (m_sub > 64 &&
                           opus_k1::opus_k1_workspace_bytes(m_sub, k1_L, k1_FF, k1_K, k1_E, kK1Rb, k1_use_yp) > exl3_ws_bytes_) {
                        m_sub = std::max(64, m_sub / 2);
                    }
                    if (k1_use_yp &&
                        opus_k1::opus_k1_workspace_bytes(m_sub, k1_L, k1_FF, k1_K, k1_E, kK1Rb, true) > exl3_ws_bytes_) {
                        k1_use_yp = false;
                        m_sub = std::min(M, int(opus_k1::kMaxPrefillM));
                        while (m_sub > 64 &&
                               opus_k1::opus_k1_workspace_bytes(m_sub, k1_L, k1_FF, k1_K, k1_E, kK1Rb, false) > exl3_ws_bytes_) {
                            m_sub = std::max(64, m_sub / 2);
                        }
                    }
                    if (opus_k1::opus_k1_workspace_bytes(m_sub, k1_L, k1_FF, k1_K, k1_E, kK1Rb, k1_use_yp) <= exl3_ws_bytes_) {
                        bool k1_ok = true;
                        const auto* k1_experts = reinterpret_cast<const opus_k1::OpusK1ExpertDev*>(
                            d_exl3_expert_table_ + size_t(layer_idx) * size_t(max_num_experts_));
                        for (int off = 0; off < M; off += m_sub) {
                            const int cur_m = std::min(m_sub, M - off);
                            opus_k1::OpusK1MoeParams kp{};
                            kp.x_f32 = d_x_f32 + size_t(off) * size_t(k1_L);
                            kp.topk_ids = exl3_batch_topk_ids_ptr_ + size_t(off) * size_t(k1_K);
                            kp.topk_weights = exl3_batch_topk_w_ptr_ + size_t(off) * size_t(k1_K);
                            kp.experts = k1_experts;
                            kp.y_out_f32 = d_y_out_f32 + size_t(off) * size_t(k1_L);
                            kp.workspace = d_exl3_ws_;
                            kp.workspace_bytes = exl3_ws_bytes_;
                            kp.M = cur_m;
                            kp.L = k1_L;
                            kp.FF = k1_FF;
                            kp.top_k = k1_K;
                            kp.num_experts = k1_E;
                            kp.w1_bits_mask = ld_k1.exl3_w1_bits_mask;
                            kp.w2_bits_mask = ld_k1.exl3_w2_bits_mask;
                            if (cfg_.squared_relu_tanh_clamp_scale > 0.0f) {
                                kp.act_mode = opus_k1::OpusK1ActMode::TanhClampedRelu2;
                                kp.clamp_param = cfg_.squared_relu_tanh_clamp_scale;
                            } else {
                                kp.act_mode = opus_k1::OpusK1ActMode::HardClampedRelu2;
                                kp.clamp_param = opus_k1::kDefaultHardClampMax;
                            }
                            kp.use_top12_w2_shift = true;
                            kp.add_to_y = add_to_y;
                            kp.rb = kK1Rb;
                            kp.use_y_partials = k1_use_yp;
                            if (opus_k1::launch_opus_k1_fused_moe_wmma(kp, compute_stream) != 0) {
                                k1_ok = false;
                                break;
                            }
                        }
                        if (k1_ok) {
                            stats_.total_token_layers += uint64_t(M);
                            stats_.total_routed_slots += uint64_t(M) * uint64_t(cfg_.moe_top_k);
                            stats_.hits_vram += uint64_t(M) * uint64_t(cfg_.moe_top_k);
                            stats_.total_vram_hits += uint64_t(M) * uint64_t(cfg_.moe_top_k);
                            exl3_batch_used_gpu_route_ = false;
                            return;
                        }
                    }
                }
            }
#endif
            if (M >= 128 && cublas != nullptr && exl3_batch_used_gpu_route_ &&
                is_layer_gpu_direct_exl3(layer_idx) && exl3_batch_topk_ids_ptr_ && exl3_batch_topk_w_ptr_ &&
                layer_idx >= 0 && layer_idx < static_cast<int>(layers_.size())) {
                const auto& ld_pf = layers_[size_t(layer_idx)];
                const Exl3PrefillCtx pf_ctx{
                    ld_pf.num_experts,
                    cfg_.moe_latent_dim,
                    (ld_pf.ff_dim > 0) ? ld_pf.ff_dim : cfg_.moe_expert_hidden_dim,
                    cfg_.moe_top_k,
                    ld_pf.exl3_w1_bits_mask,
                    ld_pf.exl3_w2_bits_mask,
                    cfg_.squared_relu_tanh_clamp_scale,
                    d_exl3_expert_table_ + size_t(layer_idx) * size_t(max_num_experts_),
                    exl3_prefill_wmma_mode_,
                    exl3_prefill_fused_w1w2_,
                    exl3_prefill_atomic_y_,
                    exl3_prefill_nt_,
                    exl3_moe_2b_vara_,
                    exl3_moe_w2_red_10w_
                };
                bool has_cold = false;
                int32_t* d_cold_ids = nullptr;
                size_t cold_prefix_bytes = 0;
                if (nc_exl3_rocb_g8_hybrid_dispatch(
                        this, pf_ctx, d_x_f32, d_y_out_f32,
                        exl3_batch_topk_ids_ptr_, exl3_batch_topk_w_ptr_,
                        M, add_to_y, d_exl3_ws_, exl3_ws_bytes_, cublas, compute_stream,
                        has_cold, d_cold_ids, cold_prefix_bytes)) {
                    if (has_cold) {
                        uint8_t* cold_ws = static_cast<uint8_t*>(d_exl3_ws_) + cold_prefix_bytes;
                        const size_t cold_ws_bytes = exl3_ws_bytes_ - cold_prefix_bytes;
                        nc_exl3_wmma_prefill_body(
                            pf_ctx, d_x_f32, d_y_out_f32,
                            d_cold_ids, exl3_batch_topk_w_ptr_,
                            M, /*add_to_y=*/true, cold_ws, cold_ws_bytes, compute_stream);
                    }
                    stats_.total_token_layers += uint64_t(M);
                    stats_.total_routed_slots += uint64_t(M) * uint64_t(cfg_.moe_top_k);
                    stats_.hits_vram += uint64_t(M) * uint64_t(cfg_.moe_top_k);
                    stats_.total_vram_hits += uint64_t(M) * uint64_t(cfg_.moe_top_k);
                    exl3_batch_used_gpu_route_ = false;
                    return;
                }
            }
            finish_exl3_batch(layer_idx, d_x_f32, d_y_out_f32, M, add_to_y, compute_stream);
        }
        return;
    }
    (void)d_scratch_f32;
    if (layer_idx < 0 || layer_idx >= static_cast<int>(layers_.size())) return;
    auto& ld = layers_[layer_idx];
    const int K = cfg_.moe_top_k;
    const int L = cfg_.moe_latent_dim;
    const int FF = (ld.ff_dim > 0) ? ld.ff_dim : cfg_.moe_expert_hidden_dim;
    const int E = ld.num_experts;

    if (M <= 0) return;

    const bool was_dispatched = async_cpu_dispatched_;
    join_async_cpu_dispatch();
    if (was_dispatched) {
        HF_CUDA_CHECK(dispatch_err_);
    }
    const bool used_async_verify =
        was_dispatched && (dispatch_mode_ == DispatchMode::VERIFY_M) &&
        dispatch_verify_ready_ && is_spec_verify &&
        (dispatch_layer_idx_ == layer_idx) && (dispatch_verify_M_ == M);
    std::shared_lock<std::shared_mutex> reg_rlock(reg_rw_mtx_);
    ActiveScope active_guard(inference_active_);

    if (!used_async_verify) {
        if (route_copy_recorded_) {
            HF_CUDA_CHECK(cudaEventSynchronize(ev_route_copy_));
            route_copy_recorded_ = false;
        } else {
            HF_CUDA_CHECK(cudaStreamSynchronize(copy_stream_));
        }
    }

    if (M == 1) {
        std::vector<uint8_t> active_mask(size_t(E), 0);
        const int eff_k = std::min(K, 16);
        float max_w = 0.0f;
        int top1_k = -1, top2_k = -1;
        float top1_w = -1.0f, top2_w = -1.0f;
        for (int k = 0; k < eff_k; ++k) {
            const int e = h_topk_ids_[k];
            if (e < 0 || e >= E) continue;
            const float w = h_topk_w_[k];
            if (w > max_w) max_w = w;
            if (w > top1_w) {
                top2_w = top1_w; top2_k = top1_k;
                top1_w = w;      top1_k = k;
            } else if (w > top2_w) {
                top2_w = w;      top2_k = k;
            }
        }

        int hit_slots[16], hit_ids[16], hit_k = 0;
        float hit_w[16];
        int miss_ids[16], miss_k = 0;
        float miss_w[16];
        bool miss_prot[16];
        float hit_w_sum = 0.0f, miss_w_sum = 0.0f;
        int best_hit_idx = 0;

        for (int k = 0; k < eff_k; ++k) {
            const int e = h_topk_ids_[k];
            const float w = h_topk_w_[k];
            const int s = (e >= 0 && e < E) ? ld.expert_to_slot[e] : -1;
            if (s >= 0) {
                active_mask[e] = 1;
                ld.slot_last_use[s] = ++step_clock_;
                ld.slot_freq[s] = std::min<uint32_t>(ld.slot_freq[s] + 4u, 64u);
                hit_slots[hit_k] = s;
                hit_ids[hit_k] = e;
                hit_w[hit_k] = w;
                if (hit_k == 0 || w > hit_w[best_hit_idx]) best_hit_idx = hit_k;
                hit_w_sum += w;
                ++hit_k;
                ++stats_.hits_vram;
            } else if (e >= 0 && e < E) {
                const bool is_top2 = (k == top1_k || k == top2_k);
                const bool is_super = (e < 512) && (((ld.super_mask[e >> 5] >> (e & 31)) & 1u) != 0u);
                miss_ids[miss_k] = e;
                miss_w[miss_k] = w;
                miss_prot[miss_k] = (is_top2 || is_super);
                miss_w_sum += w;
                ++miss_k;
            }
        }

        if (s2_redirect_thresh_ > 0.0f && hit_k >= 4 && miss_k > 0) {
            const float s2_cut = s2_redirect_thresh_ * max_w;
            int kept_m = 0;
            for (int i = 0; i < miss_k; ++i) {
                if (!miss_prot[i] && miss_w[i] < s2_cut) {
                    hit_w[best_hit_idx] += miss_w[i];
                    hit_w_sum += miss_w[i];
                    miss_w_sum -= miss_w[i];
                    ++stats_.s2_redirects;
                } else {
                    miss_ids[kept_m] = miss_ids[i];
                    miss_w[kept_m] = miss_w[i];
                    miss_prot[kept_m] = miss_prot[i];
                    ++kept_m;
                }
            }
            miss_k = kept_m;
        }

        float renorm = 1.0f;
        if (tail_skip_thresh_ > 0.0f && miss_k > 0 && hit_k >= 4) {
            int kept_m = 0;
            float kept_w_sum = hit_w_sum;
            for (int i = 0; i < miss_k; ++i) {
                if (!miss_prot[i] && miss_w[i] < tail_skip_thresh_) {
                    ++stats_.tail_skips;
                } else {
                    miss_ids[kept_m] = miss_ids[i];
                    miss_w[kept_m] = miss_w[i];
                    miss_prot[kept_m] = miss_prot[i];
                    kept_w_sum += miss_w[i];
                    ++kept_m;
                }
            }
            if (kept_m < miss_k && kept_w_sum > 1e-6f) {
                renorm = (hit_w_sum + miss_w_sum) / kept_w_sum;
                miss_k = kept_m;
            }
        }

        for (int i = 0; i < hit_k; ++i) {
            hit_w[i] *= renorm;
            record_expert_touch(ld, hit_ids[i], 1.0f);
        }
        for (int i = 0; i < miss_k; ++i) {
            miss_w[i] *= renorm;
            active_mask[miss_ids[i]] = 1;
            record_expert_touch(ld, miss_ids[i], 1.0f);
        }
        stats_.total_vram_hits    += uint64_t(hit_k);
        stats_.total_ram_misses   += uint64_t(miss_k);
        stats_.total_routed_slots += uint64_t(hit_k + miss_k);
        stats_.total_token_layers += 1ULL;

        if (ld.pure_lru && miss_k == 0 && hit_k > 0) {
            touch_pure_lru_hits(ld, hit_ids, hit_k);
        }

        // Overlap miss H2D DMA on copy_stream_ with hit compute on compute_stream
        // whenever strictly safe evictable slots exist (uses disjoint d_m1_desc_[1] & d_gpu_miss_k_[1]!).
        int miss_slots[16] = {};
        bool miss_dma_started = false;
        if (miss_k > 0) {
            for (int i = 0; i < miss_k; ++i) {
                const int e = miss_ids[i];
                if (!ld.expert_in_ram[e]) {
                    advise_expert_willneed(
                        ld.mmap_w1_q[e], ld.w1_q_bytes,
                        ld.mmap_w1_s[e], ld.w1_s_bytes,
                        ld.mmap_w2_q[e], ld.w2_q_bytes,
                        ld.mmap_w2_s[e], ld.w2_s_bytes);
                }
            }
            if (hit_k > 0 && ld.pure_lru == nullptr && E <= 512) {
                const int safe_slots = count_safe_evictable_slots(
                    ld.num_vram_slots, ld.slot_to_expert.data(), ld.slot_last_use.data(),
                    ld.super_mask, active_mask.data(), in_flight_since_clock_);
                if (safe_slots >= miss_k) {
                    promote_wave_async(ld, miss_ids, nullptr, miss_k, active_mask.data(), 0,
                                       miss_slots, &in_flight_since_clock_, /*compute_stream=*/nullptr,
                                       h_slot_upd_, /*strict_no_compute_sync=*/true);
                    Mxfp4MoeM1Desc& hm = h_m1_desc_[1];
                    for (int i = 0; i < miss_k; ++i) {
                        const uint8_t* base = ld.vram_base + size_t(miss_slots[i]) * ld.packed_bytes;
                        hm.w1_q[i] = base + ld.off_w1_q;
                        hm.w1_s[i] = base + ld.off_w1_s;
                        hm.w2_q[i] = base + ld.off_w2_q;
                        hm.w2_s[i] = base + ld.off_w2_s;
                        hm.w[i] = miss_w[i];
                    }
                    h_gpu_miss_k_[1] = miss_k;
                    HF_CUDA_CHECK(cudaMemcpyAsync(d_slot_upd_, h_slot_upd_, size_t(miss_k) * sizeof(SlotUpdate),
                                                  cudaMemcpyHostToDevice, copy_stream_));
                    HF_CUDA_CHECK(cudaMemcpyAsync(&d_m1_desc_[1], &hm, sizeof(Mxfp4MoeM1Desc),
                                                  cudaMemcpyHostToDevice, copy_stream_));
                    HF_CUDA_CHECK(cudaMemcpyAsync(&d_gpu_miss_k_[1], &h_gpu_miss_k_[1], sizeof(int32_t),
                                                  cudaMemcpyHostToDevice, copy_stream_));
                    HF_CUDA_CHECK(cudaEventRecord(ev_dma_done_, copy_stream_));
                    miss_dma_started = true;
                }
            }
        }

        launch_mxfp4_quant_act_int8(d_x_f32, d_x_q_m1_, d_x_s_m1_, 1, L, compute_stream);
        bool y_initialized = add_to_y;
        if (hit_k > 0) {
            Mxfp4MoeM1Desc& hd = h_m1_desc_[0];
            for (int i = 0; i < hit_k; ++i) {
                const uint8_t* base = ld.vram_base + size_t(hit_slots[i]) * ld.packed_bytes;
                hd.w1_q[i] = base + ld.off_w1_q;
                hd.w1_s[i] = base + ld.off_w1_s;
                hd.w2_q[i] = base + ld.off_w2_q;
                hd.w2_s[i] = base + ld.off_w2_s;
                hd.w[i] = hit_w[i];
            }
            h_gpu_miss_k_[0] = hit_k;
            HF_CUDA_CHECK(cudaMemcpyAsync(&d_m1_desc_[0], &hd, sizeof(Mxfp4MoeM1Desc),
                                          cudaMemcpyHostToDevice, compute_stream));
            HF_CUDA_CHECK(cudaMemcpyAsync(&d_gpu_miss_k_[0], &h_gpu_miss_k_[0], sizeof(int32_t),
                                          cudaMemcpyHostToDevice, compute_stream));
            launch_mxfp4_moe_w1_clamped_relu2_m1(
                &d_m1_desc_[0], &d_gpu_miss_k_[0], d_x_q_m1_, d_x_s_m1_, d_inter_m1_,
                hit_k, L, FF, cfg_.squared_relu_tanh_clamp_scale, compute_stream);
            if (w2_col_major_) {
                launch_mxfp4_moe_w2_sparse_m1(
                    &d_m1_desc_[0], &d_gpu_miss_k_[0], d_inter_m1_, d_w2_part_m1_, d_y_out_f32,
                    hit_k, L, FF, compute_stream, y_initialized,
                    w2_sparsity_probe_ ? d_w2_sparsity_cnt_ : nullptr);
            } else {
                launch_mxfp4_quant_act_int8_active(
                    d_inter_m1_, d_inter_q_m1_, d_inter_s_m1_, &d_gpu_miss_k_[0], hit_k, FF, compute_stream);
                launch_mxfp4_moe_w2_accum_m1(
                    &d_m1_desc_[0], &d_gpu_miss_k_[0], d_inter_q_m1_, d_inter_s_m1_, d_y_out_f32,
                    hit_k, L, FF, compute_stream, y_initialized);
            }
            y_initialized = true;
        } else if (!y_initialized) {
            HF_CUDA_CHECK(cudaMemsetAsync(d_y_out_f32, 0, size_t(L) * sizeof(float), compute_stream));
            y_initialized = true;
        }

        if (miss_k > 0) {
            if (!miss_dma_started) {
                promote_wave_async(ld, miss_ids, nullptr, miss_k, active_mask.data(), 0,
                                   miss_slots, &in_flight_since_clock_, compute_stream, h_slot_upd_);
                Mxfp4MoeM1Desc& hm = h_m1_desc_[1];
                for (int i = 0; i < miss_k; ++i) {
                    const uint8_t* base = ld.vram_base + size_t(miss_slots[i]) * ld.packed_bytes;
                    hm.w1_q[i] = base + ld.off_w1_q;
                    hm.w1_s[i] = base + ld.off_w1_s;
                    hm.w2_q[i] = base + ld.off_w2_q;
                    hm.w2_s[i] = base + ld.off_w2_s;
                    hm.w[i] = miss_w[i];
                }
                h_gpu_miss_k_[1] = miss_k;
                HF_CUDA_CHECK(cudaMemcpyAsync(d_slot_upd_, h_slot_upd_, size_t(miss_k) * sizeof(SlotUpdate),
                                              cudaMemcpyHostToDevice, copy_stream_));
                HF_CUDA_CHECK(cudaMemcpyAsync(&d_m1_desc_[1], &hm, sizeof(Mxfp4MoeM1Desc),
                                              cudaMemcpyHostToDevice, copy_stream_));
                HF_CUDA_CHECK(cudaMemcpyAsync(&d_gpu_miss_k_[1], &h_gpu_miss_k_[1], sizeof(int32_t),
                                              cudaMemcpyHostToDevice, copy_stream_));
                HF_CUDA_CHECK(cudaEventRecord(ev_dma_done_, copy_stream_));
            }
            HF_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ev_dma_done_, 0));

            nemochonk_moe_update_slot_map_kernel<<<1, 32, 0, compute_stream>>>(
                d_expert_to_slot_ + size_t(layer_idx) * size_t(max_num_experts_),
                reinterpret_cast<const SlotUpdateDev*>(d_slot_upd_), miss_k, E);
            HF_CUDA_CHECK(cudaPeekAtLastError());

            launch_mxfp4_moe_w1_clamped_relu2_m1(
                &d_m1_desc_[1], &d_gpu_miss_k_[1], d_x_q_m1_, d_x_s_m1_, d_inter_m1_,
                miss_k, L, FF, cfg_.squared_relu_tanh_clamp_scale, compute_stream);
            if (w2_col_major_) {
                launch_mxfp4_moe_w2_sparse_m1(
                    &d_m1_desc_[1], &d_gpu_miss_k_[1], d_inter_m1_, d_w2_part_m1_, d_y_out_f32,
                    miss_k, L, FF, compute_stream, y_initialized,
                    w2_sparsity_probe_ ? d_w2_sparsity_cnt_ : nullptr);
            } else {
                launch_mxfp4_quant_act_int8_active(
                    d_inter_m1_, d_inter_q_m1_, d_inter_s_m1_, &d_gpu_miss_k_[1], miss_k, FF, compute_stream);
                launch_mxfp4_moe_w2_accum_m1(
                    &d_m1_desc_[1], &d_gpu_miss_k_[1], d_inter_q_m1_, d_inter_s_m1_, d_y_out_f32,
                    miss_k, L, FF, compute_stream, y_initialized);
            }
        }
        return;
    }

    // ========================================================================
    // M > 1 Prefill & Speculative Verify Path (Grouped MXFP4 W4A8 + cuBLAS BF16)
    // ========================================================================
    if (!add_to_y) {
        HF_CUDA_CHECK(cudaMemsetAsync(d_y_out_f32, 0, size_t(M) * size_t(L) * sizeof(float), compute_stream));
    }

    std::vector<int> sync_counts, sync_offsets, sync_hits, sync_misses;
    std::vector<int32_t> sync_tok_idx;
    std::vector<float> sync_tok_w;
    int total_pairs = 0;

    if (used_async_verify) {
        stats_.s2_redirects += dispatch_verify_s2_redirects_;
        stats_.tail_skips   += dispatch_verify_tail_skips_;
        total_pairs = dispatch_verify_total_pairs_;
    } else {
        uint64_t s2_red = 0, tail_sk = 0;
        apply_s2_redirect_and_tail_skip_batch(
            ld.expert_to_slot.data(), ld.super_mask,
            M, K, E, s2_redirect_thresh_, tail_skip_thresh_,
            h_topk_ids_, h_topk_w_, s2_red, tail_sk);
        stats_.s2_redirects += s2_red;
        stats_.tail_skips   += tail_sk;
        total_pairs = build_batch_miss_map(
            ld.expert_to_slot.data(), M, K, E,
            h_topk_ids_, h_topk_w_,
            sync_counts, sync_offsets, sync_tok_idx, sync_tok_w,
            sync_hits, sync_misses);
    }
    if (total_pairs == 0) {
        route_copied_x_verify_ = false;
        route_copied_x_verify_m_ = 0;
        return;
    }

    const std::vector<int>& counts      = used_async_verify ? dispatch_verify_counts_  : sync_counts;
    const std::vector<int>& offsets     = used_async_verify ? dispatch_verify_offsets_ : sync_offsets;
    const std::vector<int32_t>& all_tok_idx = used_async_verify ? dispatch_verify_tok_idx_ : sync_tok_idx;
    const std::vector<float>&   all_tok_w   = used_async_verify ? dispatch_verify_tok_w_   : sync_tok_w;
    const std::vector<int>& hits        = used_async_verify ? dispatch_verify_hits_    : sync_hits;
    const std::vector<int>& misses      = used_async_verify ? dispatch_verify_misses_  : sync_misses;

    {
        uint64_t vram_hit_slots = 0;
        const float touch_w = (M > 256) ? (256.0f / float(M)) : 1.0f;
        for (int e : hits) {
            vram_hit_slots += uint64_t(counts[e]);
            record_expert_touch(ld, e, touch_w * float(counts[e]));
        }
        uint64_t ram_miss_slots = 0;
        for (int e : misses) {
            ram_miss_slots += uint64_t(counts[e]);
            record_expert_touch(ld, e, touch_w * float(counts[e]));
        }
        stats_.total_vram_hits    += vram_hit_slots;
        stats_.total_ram_misses   += ram_miss_slots;
        stats_.total_routed_slots += (vram_hit_slots + ram_miss_slots);
        stats_.total_token_layers += uint64_t(M);
    }

    // Quantize input activations [M, L] once for W4A8 small-count experts.
    // If AVX-512 CPU verify-miss is active and d_x_f32 wasn't already copied in begin_route_async,
    // kick off the tiny <=24 KiB D2H copy right BEFORE hits so GPU hits and D2H+CPU overlap!
    const bool cpu_verify_active =
        is_spec_verify && M >= 2 && M <= MAX_VERIFY_M &&
        cpu_verify_miss_enabled_ && !misses.empty() &&
        h_x_verify_ != nullptr && h_y_verify_ != nullptr && d_y_verify_ != nullptr;

    bool need_verify_x_sync = false;
    if (!used_async_verify && cpu_verify_active) {
        const bool x_already_copied = route_copied_x_verify_ && (route_copied_x_verify_m_ == M);
        if (!x_already_copied) {
            HF_CUDA_CHECK(cudaEventRecord(ev_route_done_, compute_stream));
            HF_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, ev_route_done_, 0));
            HF_CUDA_CHECK(cudaMemcpyAsync(
                h_x_verify_, d_x_f32, size_t(M) * size_t(L) * sizeof(float),
                cudaMemcpyDeviceToHost, copy_stream_));
            HF_CUDA_CHECK(cudaEventRecord(ev_verify_x_copy_, copy_stream_));
            need_verify_x_sync = true;
        }
    }
    route_copied_x_verify_ = false;
    route_copied_x_verify_m_ = 0;

    launch_mxfp4_quant_act_int8(d_x_f32, d_x_q_batch_, d_x_s_batch_, M, L, compute_stream);

    auto run_expert_batch = [&](const int* exp_ids, const ExpPtrs* exp_ptrs, int n_exps) {
        int ei = 0;
        while (ei < n_exps) {
            int B = 0, total_p = 0;
            bool has_small = (cublas == nullptr || d_scratch_bf16 == nullptr);
            int ej = ei;
            while (ej < n_exps && B < 512) {
                const int cnt = counts[exp_ids[ej]];
                if (cnt <= 0) { ++ej; continue; }
                if (B > 0 && total_p + cnt > max_batch_pairs_) break;
                if (cnt < 16) has_small = true;
                ++B;
                total_p += cnt;
                ++ej;
            }
            if (B == 0) { ei = ej; continue; }

            const int dh = int(desc_batch_idx_ & (DESC_RING - 1));
            if (desc_batch_idx_ >= uint64_t(DESC_RING)) {
                HF_CUDA_CHECK(cudaEventSynchronize(ev_desc_h2d_[dh]));
            }

            const size_t off_desc = 0;
            const size_t off_tok  = align_up(off_desc + size_t(B) * sizeof(Mxfp4MoeExpertDesc), 16);
            const size_t off_w    = align_up(off_tok  + size_t(total_p) * sizeof(int32_t), 16);
            const size_t tot_b    = align_up(off_w    + size_t(total_p) * sizeof(float), 16);

            uint8_t* hb = h_desc_slab_[dh];
            auto*    h_descs = reinterpret_cast<Mxfp4MoeExpertDesc*>(hb + off_desc);
            auto*    h_tok   = reinterpret_cast<int32_t*>(hb + off_tok);
            auto*    h_w     = reinterpret_cast<float*>(hb + off_w);

            int b = 0, pi = 0;
            for (int k = ei; k < ej; ++k) {
                const int e = exp_ids[k];
                const int cnt = counts[e];
                if (cnt <= 0) continue;
                const int off = offsets[e];
                const ExpPtrs& ep = exp_ptrs[k];
                h_descs[b].w1_q = ep.w1_q;
                h_descs[b].w1_s = ep.w1_s;
                h_descs[b].w2_q = ep.w2_q;
                h_descs[b].w2_s = ep.w2_s;
                h_descs[b].tok_start = pi;
                h_descs[b].tok_count = cnt;
                std::memcpy(h_tok + pi, all_tok_idx.data() + off, size_t(cnt) * sizeof(int32_t));
                std::memcpy(h_w + pi,   all_tok_w.data() + off,   size_t(cnt) * sizeof(float));
                ++b;
                pi += cnt;
            }

            uint8_t* db = d_desc_slab_[dh];
            HF_CUDA_CHECK(cudaMemcpyAsync(db, hb, tot_b, cudaMemcpyHostToDevice, compute_stream));
            ++desc_batch_idx_;

            const auto* d_descs = reinterpret_cast<const Mxfp4MoeExpertDesc*>(db + off_desc);
            const auto* d_tok   = reinterpret_cast<const int32_t*>(db + off_tok);
            const auto* d_w     = reinterpret_cast<const float*>(db + off_w);

            launch_mxfp4_moe_grouped_w1_clamped_relu2(
                d_descs, B, d_tok, d_x_f32, d_inter_batch_,
                L, FF, cfg_.squared_relu_tanh_clamp_scale, compute_stream,
                d_x_q_batch_, d_x_s_batch_,
                h_descs, d_scratch_bf16, cublas);

            if (w2_col_major_) {
                launch_mxfp4_moe_w2_sparse_grouped(
                    d_descs, B, d_tok, d_w, d_inter_batch_, d_y_out_f32,
                    L, FF, compute_stream,
                    h_descs, d_scratch_bf16, cublas);
            } else {
                if (has_small) {
                    launch_mxfp4_quant_act_int8(
                        d_inter_batch_, d_inter_q_batch_, d_inter_s_batch_,
                        total_p, FF, compute_stream);
                }

                launch_mxfp4_moe_grouped_w2_accum(
                    d_descs, B, d_tok, d_w, d_inter_batch_, d_y_out_f32,
                    L, FF, compute_stream,
                    has_small ? d_inter_q_batch_ : nullptr,
                    has_small ? d_inter_s_batch_ : nullptr,
                    h_descs, d_scratch_bf16, cublas);
            }

            // Record descriptor-slab completion AFTER w1 & w2 finish reading d_desc_slab_[dh]
            // (not just after H2D), preventing ROCm small-H2D blit races on DESC_RING wrap!
            HF_CUDA_CHECK(cudaEventRecord(ev_desc_h2d_[dh], compute_stream));

            ei = ej;
        }
    };

    // Issue parallel NVMe readahead for cold misses while VRAM hits run (already done on async verify)
    if (!used_async_verify) {
        for (int e : misses) {
            if (!ld.expert_in_ram[e]) {
                advise_expert_willneed(
                    ld.mmap_w1_q[e], ld.w1_q_bytes,
                    ld.mmap_w1_s[e], ld.w1_s_bytes,
                    ld.mmap_w2_q[e], ld.w2_q_bytes,
                    ld.mmap_w2_s[e], ld.w2_s_bytes);
            }
        }
    }

    // 1. Prepare VRAM hit pointers & masks (and overlap VERIFY_M hot DMA promotion BEFORE GPU hits!)
    std::vector<uint8_t> hits_mask(size_t(E), 0);
    std::vector<ExpPtrs> hit_ptrs(hits.size());
    if (!hits.empty()) {
        for (size_t i = 0; i < hits.size(); ++i) {
            const int e = hits[i];
            hits_mask[e] = 1;
            const int s = ld.expert_to_slot[e];
            ld.slot_last_use[s] = ++step_clock_;
            ld.slot_freq[s] = std::min<uint32_t>(ld.slot_freq[s] + uint32_t(counts[e]), 64u);
            stats_.hits_vram += uint64_t(counts[e]);
            const uint8_t* b = ld.vram_base + size_t(s) * ld.packed_bytes;
            hit_ptrs[i] = {b + ld.off_w1_q, b + ld.off_w1_s, b + ld.off_w2_q, b + ld.off_w2_s};
        }
    }

    // 2. M=2..8 Speculative Verify AVX-512 CPU-Miss & Anti-Thrash Path
    //    Overlaps: <=4 async hot/empty-slot DMA promotions (copy_stream_) || GPU Tier-0 hits (compute_stream) || AVX-512 CPU misses!
    if (cpu_verify_active) {
        constexpr int MAX_VERIFY_PROMOTE = 4;
        std::vector<int> sync_cpu_misses, sync_promote_misses;
        if (!used_async_verify) {
            if (need_verify_x_sync) {
                HF_CUDA_CHECK(cudaEventSynchronize(ev_verify_x_copy_));
            }
            partition_verify_misses_readonly(
                ld.num_vram_slots, ld.slot_to_expert.data(), ld.ram_miss_hits.data(),
                int(hits.size()), misses, sync_promote_misses, sync_cpu_misses);
        }
        const std::vector<int>& promote_misses =
            used_async_verify ? dispatch_verify_promote_misses_ : sync_promote_misses;
        const std::vector<int>& cpu_misses =
            used_async_verify ? dispatch_verify_cpu_misses_ : sync_cpu_misses;

        for (int e : promote_misses) {
            ld.ram_miss_hits[e] = 0;
        }
        for (int e : cpu_misses) {
            ++ld.ram_miss_hits[e];
            if (ld.expert_in_ram[e]) {
                stats_.hits_ram += uint64_t(counts[e]);
            } else {
                stats_.hits_nvme += uint64_t(counts[e]);
                ld.expert_in_ram[e] = 1;
                ++stats_.ram_experts;
            }
        }
        if (!cpu_misses.empty()) {
            stats_.ram_bytes = std::max(
                ram_prefetched_bytes_.load(std::memory_order_relaxed),
                size_t(stats_.ram_experts) * max_packed_bytes_);
        }

        int prom_slots[MAX_VERIFY_PROMOTE];
        const int n_prom = int(promote_misses.size());
        if (n_prom > 0) {
            std::vector<uint8_t> wave_mask = hits_mask;
            int wave_cnts[MAX_VERIFY_PROMOTE];
            for (int j = 0; j < n_prom; ++j) {
                wave_mask[promote_misses[j]] = 1;
                wave_cnts[j] = counts[promote_misses[j]];
            }
            std::vector<uint32_t> belady_dist;
            if (belady_evict_enabled_ && M > 1 && ld.pure_lru == nullptr && ld.num_vram_slots > 0) {
                belady_dist.resize(size_t(ld.num_vram_slots));
                compute_belady_next_use_dist(
                    ld.num_vram_slots,
                    ld.slot_to_expert.data(),
                    ld.expert_to_slot.data(),
                    wave_mask.data(),
                    h_topk_ids_,
                    M, K, E,
                    belady_dist.data());
            }
            // Kick off PCIe DMA promotion BEFORE run_expert_batch(hits) so copy_stream_
            // overlaps directly with GPU execution of all Tier-0 VRAM hit experts!
            promote_wave_async(
                ld, promote_misses.data(), wave_cnts, n_prom,
                wave_mask.data(), 0, prom_slots,
                &in_flight_since_clock_, compute_stream,
                nullptr, false,
                belady_dist.empty() ? nullptr : belady_dist.data());
            HF_CUDA_CHECK(cudaEventRecord(ev_dma_done_, copy_stream_));
        } else if (ld.pure_lru && !hits.empty()) {
            touch_pure_lru_hits(ld, hits.data(), int(hits.size()));
        }

        // Execute all Tier-0 VRAM hits on compute_stream concurrently with copy_stream_ DMA
        if (!hits.empty()) {
            run_expert_batch(hits.data(), hit_ptrs.data(), int(hits.size()));
        }

        if (!cpu_misses.empty()) {
            if (!used_async_verify) {
                run_cpu_verify_misses(ld, cpu_misses, counts, offsets, all_tok_idx, all_tok_w, M);
            }
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_y_verify_, h_y_verify_, size_t(M) * size_t(L) * sizeof(float),
                cudaMemcpyHostToDevice, compute_stream));
            const int total_elems = M * L;
            nemochonk_moe_add_f32_m1_kernel<<<(total_elems + 255) / 256, 256, 0, compute_stream>>>(
                d_y_out_f32, d_y_verify_, total_elems);
            HF_CUDA_CHECK(cudaPeekAtLastError());
            HF_CUDA_CHECK(cudaEventRecord(ev_verify_y_h2d_, compute_stream));
            verify_y_h2d_recorded_ = true;
        }

        if (n_prom > 0) {
            HF_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ev_dma_done_, 0));
            ExpPtrs prom_ptrs[MAX_VERIFY_PROMOTE];
            for (int j = 0; j < n_prom; ++j) {
                const uint8_t* b = ld.vram_base + size_t(prom_slots[j]) * ld.packed_bytes;
                prom_ptrs[j] = {b + ld.off_w1_q, b + ld.off_w1_s, b + ld.off_w2_q, b + ld.off_w2_s};
            }
            run_expert_batch(promote_misses.data(), prom_ptrs, n_prom);

            int32_t* h_lay = h_slot_sync_ + size_t(layer_idx) * size_t(max_num_experts_);
            std::memcpy(h_lay, ld.expert_to_slot.data(), size_t(E) * sizeof(int32_t));
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_expert_to_slot_ + size_t(layer_idx) * size_t(max_num_experts_),
                h_lay, size_t(E) * sizeof(int32_t),
                cudaMemcpyHostToDevice, compute_stream));
        }
        return;
    }

    // 2. Partition misses into Tier-0 promotion (empty slots + hot misses) vs ping-pong staged waves
    int empty_slots = 0;
    for (int s = 0; s < ld.num_vram_slots; ++s) {
        if (ld.slot_to_expert[s] < 0) ++empty_slots;
    }

    std::vector<int> promote_misses, stage_misses;
    if (d_stage_vram_ != nullptr && !is_spec_verify) {
        const int hot_cut = std::max(4, M / 64);
        const int max_evict_prom = (empty_slots == 0) ? std::min(32, std::max(8, ld.num_vram_slots / 6)) : 0;
        const int total_prom_cap = empty_slots + max_evict_prom;
        promote_misses.reserve(size_t(std::min<int>(int(misses.size()), total_prom_cap)));
        stage_misses.reserve(misses.size());
        for (int e : misses) {
            if (int(promote_misses.size()) < empty_slots ||
                (counts[e] >= hot_cut && int(promote_misses.size()) < total_prom_cap)) {
                promote_misses.push_back(e);
            } else {
                stage_misses.push_back(e);
            }
        }
    } else {
        promote_misses = misses;
    }

    const size_t max_prom_wave = std::min(size_t(WAVE_SLOTS), size_t(std::max(1, ld.num_vram_slots)));
    bool bounce_busy[2] = {false, false};
    ExpPtrs pre_stage_ptrs[WAVE_SLOTS];
    bool pre_staged_wave0 = false;
    if (!hits.empty() && !stage_misses.empty()) {
        // Overlap wave-0 staging DMA into disjoint d_stage_vram_ directly with Tier-0 hit compute!
        const size_t wave0 = std::min(size_t(WAVE_SLOTS), stage_misses.size());
        uint8_t* stage_base = d_stage_vram_;
        const bool used_b = stage_wave_async(
            ld, stage_misses.data(), int(wave0), 0, stage_base, pre_stage_ptrs);
        HF_CUDA_CHECK(cudaEventRecord(ev_bounce_done_[0], copy_stream_));
        bounce_busy[0] = used_b;
        pre_staged_wave0 = true;
    }

    if (!hits.empty()) {
        run_expert_batch(hits.data(), hit_ptrs.data(), int(hits.size()));
    }

    if (ld.pure_lru && !hits.empty()) {
        const size_t first_wave = std::min(max_prom_wave, promote_misses.size());
        if (promote_misses.empty() || int(hits.size()) + int(first_wave) > ld.num_vram_slots) {
            touch_pure_lru_hits(ld, hits.data(), int(hits.size()));
        }
    }

    bool promoted_any = false;
    int wave_idx = 0;

    // 2a. Stream cold/bulk misses through ping-pong VRAM staging ring
    int staged_waves = 0;
    for (size_t i = 0; i < stage_misses.size(); i += size_t(WAVE_SLOTS), ++wave_idx, ++staged_waves) {
        const size_t wave = std::min(size_t(WAVE_SLOTS), stage_misses.size() - i);
        const int half = staged_waves & 1;
        ExpPtrs wave_ptrs[WAVE_SLOTS];
        if (staged_waves == 0 && pre_staged_wave0) {
            std::memcpy(wave_ptrs, pre_stage_ptrs, wave * sizeof(ExpPtrs));
        } else {
            if (bounce_busy[half]) {
                HF_CUDA_CHECK(cudaEventSynchronize(ev_bounce_done_[half]));
                bounce_busy[half] = false;
            }
            uint8_t* stage_base = d_stage_vram_ + size_t(half * WAVE_SLOTS) * max_packed_bytes_;
            if (staged_waves >= 2) {
                HF_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, ev_stage_free_[half], 0));
            }
            const bool used_b = stage_wave_async(
                ld, stage_misses.data() + i, int(wave), half * WAVE_SLOTS, stage_base, wave_ptrs);
            HF_CUDA_CHECK(cudaEventRecord(ev_bounce_done_[half], copy_stream_));
            bounce_busy[half] = used_b;
        }
        HF_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ev_bounce_done_[half], 0));

        run_expert_batch(stage_misses.data() + i, wave_ptrs, int(wave));
        HF_CUDA_CHECK(cudaEventRecord(ev_stage_free_[half], compute_stream));
    }

    if (staged_waves > 0) {
        HF_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, ev_stage_free_[0], 0));
        if (staged_waves >= 2) {
            HF_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, ev_stage_free_[1], 0));
        }
    }

    // 2b. Promote empty-slot or hot misses into Tier-0 LRU+LFU cache
    for (size_t i = 0; i < promote_misses.size(); i += max_prom_wave, ++wave_idx) {
        const size_t wave = std::min(max_prom_wave, promote_misses.size() - i);
        const int half = wave_idx & 1;
        if (bounce_busy[half]) {
            HF_CUDA_CHECK(cudaEventSynchronize(ev_bounce_done_[half]));
            bounce_busy[half] = false;
        }
        std::vector<uint8_t> wave_mask(size_t(E), 0);
        if (wave_idx == 0 && int(hits.size()) + int(wave) <= ld.num_vram_slots) {
            wave_mask = hits_mask;
        }
        int wave_cnts[WAVE_SLOTS];
        for (size_t j = 0; j < wave; ++j) {
            wave_mask[promote_misses[i + j]] = 1;
            wave_cnts[j] = counts[promote_misses[i + j]];
        }
        std::vector<uint32_t> belady_dist;
        if (belady_evict_enabled_ && M > 1 && ld.pure_lru == nullptr && ld.num_vram_slots > 0) {
            belady_dist.resize(size_t(ld.num_vram_slots));
            compute_belady_next_use_dist(
                ld.num_vram_slots,
                ld.slot_to_expert.data(),
                ld.expert_to_slot.data(),
                wave_mask.data(),
                nullptr, 0, 0, E,
                belady_dist.data());
            // Mark any resident slots needed in remaining future promotion waves (1..rem_waves)
            uint32_t rem_waves = 0;
            for (size_t fi = i + wave; fi < promote_misses.size(); fi += max_prom_wave) {
                ++rem_waves;
                const size_t fwave = std::min(max_prom_wave, promote_misses.size() - fi);
                for (size_t fj = 0; fj < fwave; ++fj) {
                    const int fe = promote_misses[fi + fj];
                    if (fe >= 0 && fe < E) {
                        const int fs = ld.expert_to_slot[fe];
                        if (fs >= 0 && fs < ld.num_vram_slots && belady_dist[fs] > rem_waves) {
                            belady_dist[fs] = rem_waves;
                        }
                    }
                }
            }
            // Mark resident slots referenced by tokens in this batch (avoids evicting hot/in-flight hits before unused UINT32_MAX slots)
            for (int m = 0; m < M; ++m) {
                const uint32_t tdist = rem_waves + 1u + uint32_t(m);
                const int32_t* row = h_topk_ids_ + size_t(m) * size_t(K);
                for (int k = 0; k < K; ++k) {
                    const int be = row[k];
                    if (be >= 0 && be < E) {
                        const int bs = ld.expert_to_slot[be];
                        if (bs >= 0 && bs < ld.num_vram_slots && belady_dist[bs] > tdist) {
                            belady_dist[bs] = tdist;
                        }
                    }
                }
            }
        }
        int slots[WAVE_SLOTS];
        promote_wave_async(ld, promote_misses.data() + i, wave_cnts, int(wave),
                           wave_mask.data(), half * WAVE_SLOTS, slots,
                           &in_flight_since_clock_, compute_stream,
                           nullptr, false,
                           belady_dist.empty() ? nullptr : belady_dist.data());
        promoted_any = true;
        HF_CUDA_CHECK(cudaEventRecord(ev_bounce_done_[half], copy_stream_));
        HF_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ev_bounce_done_[half], 0));
        bounce_busy[half] = !(is_layer_pinned(ld.layer_idx) || ld.is_pinned);

        ExpPtrs prom_ptrs[WAVE_SLOTS];
        for (size_t j = 0; j < wave; ++j) {
            const uint8_t* b = ld.vram_base + size_t(slots[j]) * ld.packed_bytes;
            prom_ptrs[j] = {b + ld.off_w1_q, b + ld.off_w1_s, b + ld.off_w2_q, b + ld.off_w2_s};
        }
        run_expert_batch(promote_misses.data() + i, prom_ptrs, int(wave));
    }

    for (int half = 0; half < 2; ++half) {
        if (bounce_busy[half]) {
            HF_CUDA_CHECK(cudaEventSynchronize(ev_bounce_done_[half]));
            bounce_busy[half] = false;
        }
    }

    if (promoted_any) {
        int32_t* h_lay = h_slot_sync_ + size_t(layer_idx) * size_t(max_num_experts_);
        std::memcpy(h_lay, ld.expert_to_slot.data(), size_t(E) * sizeof(int32_t));
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_expert_to_slot_ + size_t(layer_idx) * size_t(max_num_experts_),
            h_lay, size_t(E) * sizeof(int32_t),
            cudaMemcpyHostToDevice, compute_stream));
    }
}

void NemoChonkMoePool::forward_layer(
    int layer_idx,
    const float* d_x_f32,
    const int32_t* d_topk_ids,
    const float* d_topk_weights,
    float* d_y_out_f32,
    int M,
    bool add_to_y,
    __nv_bfloat16* d_scratch_bf16,
    float* d_scratch_f32,
    cublasHandle_t cublas,
    cudaStream_t compute_stream,
    bool is_spec_verify)
{
    begin_route_async(layer_idx, d_topk_ids, d_topk_weights, M, compute_stream, d_x_f32, is_spec_verify);
    finish_layer(layer_idx, d_x_f32, d_y_out_f32, M, add_to_y,
                 d_scratch_bf16, d_scratch_f32, cublas, compute_stream, is_spec_verify);
}

} // namespace nemochonk
} // namespace hf
