// ============================================================================
// GPU unit tests for S2-MoE Safe Verify Expert Redirect (2 <= M <= 8).
//
// Drives hf::test_launch_s2_moe_redirect_worklist (declared in
// kernel_contract.cuh) against an independent CPU top-8 router reference, and
// exercises the production hf::launch_moe_forward M=4 path with synthetic MoE
// weights. Checks:
//   - s2=0 matches the exact unredirected dense Top-8 baseline
//   - rank < 2 and known super-expert slots are never redirected (even freq==1)
//   - weak singleton tail slots redirect to batch-shared experts (freq >= 2),
//     reduce the unique batch expert union, maximize candidate router logit,
//     emit zero duplicate experts per token and preserve each token weight sum
//   - threshold clamping ([0, 0.25]) is enforced
//   - CoPrune+ composition keeps pruned slots untouched and is bit-identical
//     when no active weak singleton tail exists
//   - launch_moe_forward M=4 produces finite, nonzero output and is bit-identical
//     between s2=0 and s2=1 when the batch has no weak singleton tails
//
// Needs a CUDA/HIP GPU; does not load model weights.
// Exit code: 0 = all checks passed, 1 = at least one check failed.
// ============================================================================

#include <cuda_runtime.h>

#include "kernel_contract.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using hf::ModelConfig;

constexpr int kExperts    = 256;
constexpr int kTopK       = 8;
constexpr int kMaxM       = 8;
constexpr int kMaxSlots   = kMaxM * kTopK;
constexpr int kRouterCols = kExperts + 1;

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& what) {
    if (cond) {
        ++g_pass;
        std::printf("  [ok]   %s\n", what.c_str());
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", what.c_str());
    }
}

void cuda_check(cudaError_t err, const char* call, int line) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err) +
                                 " at line " + std::to_string(line) + " (" + call + ")");
    }
}
#define TEST_CUDA_CHECK(call) ::cuda_check((call), #call, __LINE__)

// ---------------------------------------------------------------------------
// Deterministic inputs and CPU baseline router
// ---------------------------------------------------------------------------

uint32_t lcg_next(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

float lcg_unit(uint32_t& s) {
    return static_cast<float>(lcg_next(s) >> 8) * (1.0f / 16777216.0f);
}

int64_t partial_index(int M, int split, int token, int col) {
    return (static_cast<int64_t>(split) * M + token) * kRouterCols + col;
}

std::vector<float> make_dispersed_partials(int M, uint32_t seed) {
    std::vector<float> p(static_cast<size_t>(2) * M * kRouterCols, 0.0f);
    uint32_t s = seed;
    const int hot_pool[4] = {3, 77, 128, 201};
    for (int m = 0; m < M; ++m) {
        for (int e = 0; e < kExperts; ++e) {
            p[partial_index(M, 0, m, e)] = -6.0f + 6.0f * lcg_unit(s);
        }
        p[partial_index(M, 0, m, hot_pool[m % 4])]       = 6.0f + 0.5f * lcg_unit(s);
        p[partial_index(M, 0, m, hot_pool[(m + 1) % 4])] = 5.0f + 0.5f * lcg_unit(s);
        p[partial_index(M, 0, m, kExperts)]              = -1.0f + 2.0f * lcg_unit(s);
    }
    for (int m = 0; m < M; ++m) {
        for (int c = 0; c < kRouterCols; ++c) {
            const float v = p[partial_index(M, 0, m, c)];
            p[partial_index(M, 0, m, c)] = 0.7f * v;
            p[partial_index(M, 1, m, c)] = 0.3f * v;
        }
    }
    return p;
}

std::vector<float> make_partials_from_logits(const std::vector<std::vector<float>>& logits, int M) {
    std::vector<float> p(static_cast<size_t>(2) * M * kRouterCols, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int e = 0; e < kExperts; ++e) {
            const float v = logits[m][e];
            p[partial_index(M, 0, m, e)] = 0.7f * v;
            p[partial_index(M, 1, m, e)] = 0.3f * v;
        }
    }
    return p;
}

struct Route {
    int ids[kTopK];
    float logits[kTopK];
    float weights[kTopK];
    float shared_scale;
};

Route route_token(const std::vector<float>& partials, int M, int m) {
    Route r{};
    const float* p0 = partials.data() + partial_index(M, 0, m, 0);
    const float* p1 = partials.data() + partial_index(M, 1, m, 0);

    float logits[kExperts];
    for (int e = 0; e < kExperts; ++e) logits[e] = p0[e] + p1[e];
    r.shared_scale = 1.0f / (1.0f + expf(-(p0[kExperts] + p1[kExperts])));

    bool used[kExperts] = {};
    for (int k = 0; k < kTopK; ++k) {
        float best_v = -INFINITY;
        int best_i = kExperts;
        for (int e = 0; e < kExperts; ++e) {
            if (used[e]) continue;
            if (logits[e] > best_v || (logits[e] == best_v && e < best_i)) {
                best_v = logits[e];
                best_i = e;
            }
        }
        used[best_i] = true;
        r.ids[k] = best_i;
        r.logits[k] = best_v;
    }

    const float mx = r.logits[0];
    float ex[kTopK];
    float sum = 0.0f;
    for (int k = 0; k < kTopK; ++k) {
        ex[k] = expf(r.logits[k] - mx);
        sum += ex[k];
    }
    for (int k = 0; k < kTopK; ++k) r.weights[k] = ex[k] / sum;
    return r;
}

int raw_union(const std::vector<float>& partials, int M) {
    bool seen[kExperts] = {};
    int n = 0;
    for (int m = 0; m < M; ++m) {
        const Route r = route_token(partials, M, m);
        for (int k = 0; k < kTopK; ++k) {
            if (!seen[r.ids[k]]) {
                seen[r.ids[k]] = true;
                ++n;
            }
        }
    }
    return n;
}

// Shared crafted batch used by the hard-protection / redirect / composition tests:
//   tokens 0,1: shared experts 10..17 (batch freq == 2)
//   token 2:    rank0=20, rank1=21 (weak singleton Top-2 -> protected),
//               rank2..7=22..27 weak singletons (redirect to 10..15)
//   token 3:    rank0=30, rank1=32, rank2=31 (super-expert candidate slot),
//               rank3..7=33..37 weak singletons
// Candidate router logits for tokens 2,3 are -28 (expert 10), -29 (expert 11),
// -30 tie for 12..17 so redirects select 10, 11, 12, 13, 14, 15 in order.
std::vector<float> make_crafted_batch(int M = 4) {
    std::vector<std::vector<float>> logits(M, std::vector<float>(kExperts, -30.0f));
    for (int m : {0, 1}) {
        for (int i = 0; i < 8; ++i) logits[m][10 + i] = 8.0f - static_cast<float>(i);
    }
    const int t2_ids[8] = {20, 21, 22, 23, 24, 25, 26, 27};
    const float t2_val[8] = {0.0f, -5.0f, -20.0f, -21.0f, -22.0f, -23.0f, -24.0f, -25.0f};
    for (int k = 0; k < 8; ++k) logits[2][t2_ids[k]] = t2_val[k];
    logits[2][10] = -28.0f;
    logits[2][11] = -29.0f;

    const int t3_ids[8] = {30, 32, 31, 33, 34, 35, 36, 37};
    const float t3_val[8] = {0.0f, -1.0f, -5.0f, -20.0f, -21.0f, -22.0f, -23.0f, -24.0f};
    for (int k = 0; k < 8; ++k) logits[3][t3_ids[k]] = t3_val[k];
    logits[3][10] = -28.0f;
    logits[3][11] = -29.0f;
    return make_partials_from_logits(logits, M);
}

// ---------------------------------------------------------------------------
// GPU driver
// ---------------------------------------------------------------------------

template <typename T>
struct DeviceArray {
    T* ptr = nullptr;
    explicit DeviceArray(size_t n) { TEST_CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T))); }
    ~DeviceArray() {
        if (ptr != nullptr) (void)cudaFree(ptr);
    }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    T* get() const { return ptr; }
};

struct HookParams {
    int M = 4;
    int coprune_layer = -1;
    int force_enable = 0;
    int k_min = 3;
    float w_min = 0.18f;
    float lambda = 0.75f;
    int protect_head = 2;
    int protect_tail = 2;
    int s2_override = 0;
    float s2_thresh = 0.08f;
};

struct GpuResult {
    int32_t topk_ids[kMaxSlots] = {};
    float topk_weights[kMaxSlots] = {};
    float shared_scale[kMaxM] = {};
    int32_t item_expert_ids[kMaxSlots] = {};
    int32_t item_counts[kMaxSlots] = {};
    int32_t num_items = 0;
};

GpuResult run_gpu(const std::vector<float>& partials,
                  const HookParams& p,
                  const std::vector<uint8_t>* super_mask = nullptr) {
    const size_t n_part = static_cast<size_t>(2) * p.M * kRouterCols;
    DeviceArray<float> d_partials(n_part);
    DeviceArray<int32_t> d_topk_ids(kMaxSlots);
    DeviceArray<float> d_topk_weights(kMaxSlots);
    DeviceArray<float> d_shared_scale(kMaxM);
    DeviceArray<int32_t> d_item_expert_ids(kMaxSlots);
    DeviceArray<int32_t> d_item_counts(kMaxSlots);
    DeviceArray<int32_t> d_num_items(1);
    DeviceArray<uint8_t> d_mask(super_mask != nullptr ? 256 : 1);

    TEST_CUDA_CHECK(cudaMemset(d_topk_ids.get(), 0xFF, kMaxSlots * sizeof(int32_t)));
    TEST_CUDA_CHECK(cudaMemset(d_topk_weights.get(), 0, kMaxSlots * sizeof(float)));
    TEST_CUDA_CHECK(cudaMemset(d_shared_scale.get(), 0, kMaxM * sizeof(float)));
    TEST_CUDA_CHECK(cudaMemset(d_item_expert_ids.get(), 0xFF, kMaxSlots * sizeof(int32_t)));
    TEST_CUDA_CHECK(cudaMemset(d_item_counts.get(), 0, kMaxSlots * sizeof(int32_t)));
    TEST_CUDA_CHECK(cudaMemset(d_num_items.get(), 0, sizeof(int32_t)));
    TEST_CUDA_CHECK(cudaMemcpy(d_partials.get(), partials.data(), n_part * sizeof(float),
                              cudaMemcpyHostToDevice));
    if (super_mask != nullptr) {
        TEST_CUDA_CHECK(cudaMemcpy(d_mask.get(), super_mask->data(), 256 * sizeof(uint8_t),
                                  cudaMemcpyHostToDevice));
    }

    hf::test_launch_s2_moe_redirect_worklist(
        d_partials.get(), d_topk_ids.get(), d_topk_weights.get(), d_shared_scale.get(),
        d_item_expert_ids.get(), d_item_counts.get(), d_num_items.get(),
        p.M, p.coprune_layer, p.force_enable, p.k_min, p.w_min, p.lambda,
        p.protect_head, p.protect_tail, p.s2_override, p.s2_thresh,
        super_mask != nullptr ? d_mask.get() : nullptr, /*stream=*/nullptr);
    TEST_CUDA_CHECK(cudaDeviceSynchronize());

    GpuResult g{};
    TEST_CUDA_CHECK(cudaMemcpy(g.topk_ids, d_topk_ids.get(), p.M * kTopK * sizeof(int32_t),
                              cudaMemcpyDeviceToHost));
    TEST_CUDA_CHECK(cudaMemcpy(g.topk_weights, d_topk_weights.get(), p.M * kTopK * sizeof(float),
                              cudaMemcpyDeviceToHost));
    TEST_CUDA_CHECK(cudaMemcpy(g.shared_scale, d_shared_scale.get(), p.M * sizeof(float),
                              cudaMemcpyDeviceToHost));
    TEST_CUDA_CHECK(cudaMemcpy(g.item_expert_ids, d_item_expert_ids.get(),
                              kMaxSlots * sizeof(int32_t), cudaMemcpyDeviceToHost));
    TEST_CUDA_CHECK(cudaMemcpy(g.item_counts, d_item_counts.get(), kMaxSlots * sizeof(int32_t),
                              cudaMemcpyDeviceToHost));
    TEST_CUDA_CHECK(cudaMemcpy(&g.num_items, d_num_items.get(), sizeof(int32_t),
                              cudaMemcpyDeviceToHost));
    return g;
}

// ---------------------------------------------------------------------------
// Checks
// ---------------------------------------------------------------------------

bool bitwise_equal(const GpuResult& a, const GpuResult& b, int M) {
    if (std::memcmp(a.topk_ids, b.topk_ids, sizeof(int32_t) * M * kTopK) != 0) return false;
    if (std::memcmp(a.topk_weights, b.topk_weights, sizeof(float) * M * kTopK) != 0) return false;
    if (std::memcmp(a.shared_scale, b.shared_scale, sizeof(float) * M) != 0) return false;
    if (a.num_items != b.num_items) return false;
    for (int i = 0; i < a.num_items; ++i) {
        if (a.item_expert_ids[i] != b.item_expert_ids[i] ||
            a.item_counts[i] != b.item_counts[i]) {
            return false;
        }
    }
    return true;
}

int count_pruned(const GpuResult& g, int M) {
    int n = 0;
    for (int s = 0; s < M * kTopK; ++s) {
        if (g.topk_ids[s] < 0) ++n;
    }
    return n;
}

int unique_union_count(const GpuResult& g, int M) {
    bool seen[kExperts] = {};
    int n = 0;
    for (int s = 0; s < M * kTopK; ++s) {
        const int e = g.topk_ids[s];
        if (e >= 0 && !seen[e]) {
            seen[e] = true;
            ++n;
        }
    }
    return n;
}

void check_worklist_invariants(const std::string& label, const GpuResult& g, int M) {
    const int n = std::max(0, std::min(g.num_items, M * kTopK));
    bool ids_ok = true;
    int count_sum = 0;
    int active_slots = 0;
    for (int s = 0; s < M * kTopK; ++s) {
        if (g.topk_ids[s] >= 0) ++active_slots;
    }
    for (int i = 0; i < n; ++i) {
        const int e = g.item_expert_ids[i];
        if (e < 0 || e >= kExperts) ids_ok = false;
        for (int j = 0; j < i; ++j) {
            if (g.item_expert_ids[j] == e) ids_ok = false;
        }
        if (g.item_counts[i] <= 0) ids_ok = false;
        count_sum += g.item_counts[i];
        int occurrences = 0;
        for (int s = 0; s < M * kTopK; ++s) {
            if (g.topk_ids[s] == e) ++occurrences;
        }
        if (occurrences != g.item_counts[i]) ids_ok = false;
    }
    check(ids_ok, label + ": worklist ids unique in 0..255 with exact counts");
    check(count_sum == active_slots, label + ": sum(item_counts) == active slots");
    check(g.num_items == unique_union_count(g, M),
          label + ": num_items equals unique active batch expert union");
}

void check_no_duplicate_experts(const std::string& label, const GpuResult& g, int M) {
    bool ok = true;
    for (int m = 0; m < M; ++m) {
        for (int a = 0; a < kTopK; ++a) {
            const int ea = g.topk_ids[m * kTopK + a];
            if (ea < 0 || ea >= kExperts) {
                if (ea != -1) ok = false;
            }
            for (int b = 0; b < a; ++b) {
                const int eb = g.topk_ids[m * kTopK + b];
                if (ea >= 0 && ea == eb) ok = false;
            }
        }
    }
    check(ok, label + ": no duplicate active expert ids within any token");
}

void check_weight_preservation(const std::string& label,
                               const GpuResult& g,
                               const GpuResult* baseline,
                               int M) {
    bool sums_ok = true;
    bool slots_ok = true;
    for (int m = 0; m < M; ++m) {
        float sum = 0.0f;
        for (int r = 0; r < kTopK; ++r) {
            const int i = m * kTopK + r;
            sum += g.topk_weights[i];
            if (g.topk_ids[i] < 0) {
                if (g.topk_weights[i] != 0.0f) slots_ok = false;
            } else if (!(g.topk_weights[i] > 0.0f)) {
                slots_ok = false;
            }
        }
        float target = 1.0f;
        if (baseline != nullptr) {
            target = 0.0f;
            for (int r = 0; r < kTopK; ++r) target += baseline->topk_weights[m * kTopK + r];
        }
        if (std::fabs(sum - target) >= 1e-5f) sums_ok = false;
    }
    check(sums_ok, label + ": per-token active weight sum matches pre-redirect sum (abs_err < 1e-5)");
    check(slots_ok, label + ": active slots positive, pruned slots exact zero");
}

void check_matches_cpu_route(const std::string& label,
                             const std::vector<float>& partials,
                             const GpuResult& g,
                             int M) {
    bool ids_ok = true;
    float max_w_err = 0.0f;
    float max_s_err = 0.0f;
    for (int m = 0; m < M; ++m) {
        const Route r = route_token(partials, M, m);
        max_s_err = std::max(max_s_err, std::fabs(g.shared_scale[m] - r.shared_scale));
        for (int k = 0; k < kTopK; ++k) {
            const int i = m * kTopK + k;
            if (g.topk_ids[i] != r.ids[k]) ids_ok = false;
            max_w_err = std::max(max_w_err, std::fabs(g.topk_weights[i] - r.weights[k]));
        }
    }
    check(ids_ok, label + ": topk_ids match CPU dense Top-8 reference");
    check(max_w_err < 1e-5f, label + ": topk_weights match CPU reference (max_abs < 1e-5)");
    check(max_s_err < 1e-5f, label + ": shared_scale matches CPU reference (max_abs < 1e-5)");
}

// ---------------------------------------------------------------------------
// 1. Disabled path matches exact unredirected baseline
// ---------------------------------------------------------------------------

void test_disabled_baseline() {
    std::printf("-- 1. s2=0 baseline --\n");
    const int M = 4;
    const std::vector<float> partials = make_dispersed_partials(M, 0xC0FFEEu);

    HookParams off;
    off.M = M;
    off.s2_override = 0;
    off.s2_thresh = 0.08f;
    const GpuResult g_off = run_gpu(partials, off);
    check_matches_cpu_route("s2=0", partials, g_off, M);
    check(g_off.num_items == raw_union(partials, M),
          "s2=0: worklist equals raw dense top-8 union");
    check_worklist_invariants("s2=0", g_off, M);
    check_weight_preservation("s2=0", g_off, nullptr, M);

    HookParams zero = off;
    zero.s2_override = 1;
    zero.s2_thresh = 0.0f;
    const GpuResult g_zero = run_gpu(partials, zero);
    check(bitwise_equal(g_off, g_zero, M),
          "s2=1 with thresh=0: no slot satisfies w < 0, bit-identical to s2=0");
}

// ---------------------------------------------------------------------------
// 2. Hard protections: rank < 2 and known super-experts
// ---------------------------------------------------------------------------

void test_hard_protections() {
    std::printf("-- 2. hard protections (rank < 2, super-expert mask) --\n");
    const int M = 4;
    const std::vector<float> partials = make_crafted_batch(M);

    HookParams off;
    off.M = M;
    off.s2_override = 0;
    off.s2_thresh = 0.08f;
    const GpuResult g_off = run_gpu(partials, off);
    check(g_off.topk_ids[2 * kTopK + 0] == 20 && g_off.topk_ids[2 * kTopK + 1] == 21,
          "baseline: token 2 Top-2 are experts 20, 21 (weak freq==1 Top-2)");
    check(g_off.topk_ids[3 * kTopK + 2] == 31,
          "baseline: token 3 rank 2 is weak singleton super-expert candidate 31");

    HookParams on = off;
    on.s2_override = 1;
    const GpuResult g_on = run_gpu(partials, on);

    check(g_on.topk_ids[2 * kTopK + 0] == 20,
          "rank 0 singleton slot is never redirected (token 2 Top-1)");
    check(g_on.topk_ids[2 * kTopK + 1] == 21,
          "rank 1 weak singleton slot is never redirected (token 2 Top-2)");
    check(g_on.topk_ids[2 * kTopK + 2] == 10,
          "weak singleton tail redirects to highest-logit batch-shared expert (10)");
    check(g_on.topk_ids[2 * kTopK + 3] == 11,
          "second weak tail redirects to next highest-logit shared expert (11)");
    check(g_on.topk_ids[3 * kTopK + 2] == 10,
          "without super-expert mask, token 3 rank 2 singleton would redirect to 10");

    std::vector<uint8_t> super_mask(256, 0);
    super_mask[31] = 1;
    const GpuResult g_masked = run_gpu(partials, on, &super_mask);
    check(g_masked.topk_ids[3 * kTopK + 2] == 31,
          "known super-expert (freq==1, weak tail) is never redirected");
    check(g_masked.topk_ids[3 * kTopK + 3] == 10,
          "non-super weak tail in the same token still redirects while super slot stays");
    check(g_masked.topk_ids[2 * kTopK + 1] == 21,
          "rank < 2 protection still holds with super-expert mask active");
}

// ---------------------------------------------------------------------------
// 3. Union reduction, uniqueness, weight sum, worklist parity
// ---------------------------------------------------------------------------

void test_redirect_invariants() {
    std::printf("-- 3. redirect union / uniqueness / weights --\n");
    const int M = 4;
    const std::vector<float> partials = make_crafted_batch(M);

    HookParams off;
    off.M = M;
    off.s2_override = 0;
    off.s2_thresh = 0.08f;
    const GpuResult g_off = run_gpu(partials, off);
    HookParams on = off;
    on.s2_override = 1;
    const GpuResult g_on = run_gpu(partials, on);

    const int union_off = unique_union_count(g_off, M);
    const int union_on = unique_union_count(g_on, M);
    check(union_off == 24, "baseline crafted batch union count is 24");
    check(union_on < union_off,
          "weak singleton redirects reduce unique batch expert union (" +
              std::to_string(union_on) + " < " + std::to_string(union_off) + ")");
    check(union_on == 12, "unmasked redirects leave only shared + protected Top-2 experts (12)");
    check_no_duplicate_experts("s2=1 crafted", g_on, M);
    check_weight_preservation("s2=1 crafted", g_on, &g_off, M);
    check_worklist_invariants("s2=1 crafted", g_on, M);
    check(g_on.topk_ids[2 * kTopK + 0] == g_off.topk_ids[2 * kTopK + 0] &&
              g_on.topk_ids[2 * kTopK + 1] == g_off.topk_ids[2 * kTopK + 1],
          "redirect leaves token 2 rank < 2 slots byte-for-byte identical");
}

// ---------------------------------------------------------------------------
// 4. Threshold clamping to [0, 0.25]
// ---------------------------------------------------------------------------

void test_threshold_clamp() {
    std::printf("-- 4. threshold clamp [0, 0.25] --\n");
    const int M = 4;
    std::vector<std::vector<float>> logits(M, std::vector<float>(kExperts, -30.0f));
    for (int m : {0, 1}) {
        for (int i = 0; i < 8; ++i) logits[m][10 + i] = 8.0f - static_cast<float>(i);
    }
    // Token 2: rank2 expert 22 has w2 / w0 = exp(-0.7) / 1 = ~0.497 (> 0.25, < 1.0).
    // It must NOT redirect when NEFON_S2_MOE_THRESH is requested as 1.0 (clamped to 0.25),
    // but would redirect if the unclamped 1.0 threshold leaked into the kernel.
    const int t2_ids[8] = {20, 21, 22, 23, 24, 25, 26, 27};
    const float t2_val[8] = {0.0f, -0.1f, -0.7f, -20.0f, -21.0f, -22.0f, -23.0f, -24.0f};
    for (int k = 0; k < 8; ++k) logits[2][t2_ids[k]] = t2_val[k];
    logits[2][10] = -28.0f;
    logits[2][11] = -29.0f;
    for (int i = 0; i < 8; ++i) logits[3][30 + i] = -0.01f * static_cast<float>(i);
    const std::vector<float> partials = make_partials_from_logits(logits, M);

    const Route r2 = route_token(partials, M, 2);
    const float ratio = r2.weights[2] / r2.weights[0];
    check(ratio > 0.25f && ratio < 1.0f,
          "probe slot rank-2 weight/top-0 ratio lies in (0.25, 1.0)");

    HookParams p;
    p.M = M;
    p.s2_override = 1;
    p.s2_thresh = 1.0f;
    const GpuResult g_clamped = run_gpu(partials, p);
    check(g_clamped.topk_ids[2 * kTopK + 2] == 22,
          "thresh=1.0 clamps to 0.25: ratio ~0.497 probe slot is not redirected");
    check(g_clamped.topk_ids[2 * kTopK + 3] == 10,
          "thresh=1.0 still redirects genuinely weak singleton tail (rank 3 -> 10)");

    HookParams p25 = p;
    p25.s2_thresh = 0.25f;
    const GpuResult g_025 = run_gpu(partials, p25);
    check(bitwise_equal(g_clamped, g_025, M),
          "thresh=1.0 clamped result is bit-identical to explicit thresh=0.25");
    check_weight_preservation("threshold clamp", g_clamped, nullptr, M);
    check_no_duplicate_experts("threshold clamp", g_clamped, M);
}

// ---------------------------------------------------------------------------
// 5. Composition with CoPrune+ Safe
// ---------------------------------------------------------------------------

void test_coprune_composition() {
    std::printf("-- 5. CoPrune+ composition --\n");
    const int M = 4;
    const std::vector<float> partials = make_crafted_batch(M);

    HookParams p;
    p.M = M;
    p.coprune_layer = 10;
    p.force_enable = 1;
    p.s2_override = 0;
    p.s2_thresh = 0.08f;
    const GpuResult g_cp = run_gpu(partials, p);
    check(count_pruned(g_cp, M) > 0, "CoPrune+ force-enabled prunes draft tail slots");
    check_weight_preservation("CoPrune+ off", g_cp, nullptr, M);

    HookParams p_on = p;
    p_on.s2_override = 1;
    const GpuResult g_cp_on = run_gpu(partials, p_on);
    bool pruned_kept = true;
    for (int s = 0; s < M * kTopK; ++s) {
        if (g_cp.topk_ids[s] < 0) {
            if (g_cp_on.topk_ids[s] != -1 || g_cp_on.topk_weights[s] != 0.0f) {
                pruned_kept = false;
            }
        }
    }
    check(pruned_kept, "S2-MoE never resurrects CoPrune+ pruned slots (-1, weight 0)");
    check(bitwise_equal(g_cp, g_cp_on, M),
          "CoPrune+ composition is bit-identical when no active weak singleton tail remains");
    check_worklist_invariants("CoPrune+ S2", g_cp_on, M);
}

// ---------------------------------------------------------------------------
// 6. End-to-end launch_moe_forward M=4 (synthetic weights)
// ---------------------------------------------------------------------------

void test_end_to_end_launch_moe_forward() {
    std::printf("-- 6. end-to-end launch_moe_forward M=4 --\n");
    constexpr int M = 4;
    constexpr int kHidden = ModelConfig::HIDDEN_SIZE;             // 2048
    constexpr int kInter = ModelConfig::MOE_INTERMEDIATE;         // 512
    constexpr int kSharedInter = ModelConfig::SHARED_INTERMEDIATE; // 512
    constexpr int kRoutedExperts = 16; // router selects experts 0..7 only; margin to 15
    constexpr size_t kSharedTrellisU32 =
        static_cast<size_t>(kHidden / 16) * static_cast<size_t>(kSharedInter / 16) * 48ULL;

    const half one_h = __float2half(1.0f);
    const half zero_h = __float2half(0.0f);
    const half x_h = __float2half(0.001f);
    const half router_h = __float2half(0.05f);

    std::vector<half> h_x(static_cast<size_t>(M) * kHidden, x_h);
    // Rows 0..15 are identical positive rows -> every token selects experts 0..7
    // with equal Top-8 weights (1/8) and batch frequency 4, so there are NO weak
    // singleton tails for S2 to redirect. Remaining rows are zero.
    std::vector<half> h_router(static_cast<size_t>(kExperts) * kHidden, zero_h);
    for (int e = 0; e < kRoutedExperts; ++e) {
        for (int c = 0; c < kHidden; ++c) {
            h_router[static_cast<size_t>(e) * kHidden + c] = router_h;
        }
    }
    std::vector<half> h_zero_hidden(kHidden, zero_h);
    std::vector<half> h_ones_hidden(kHidden, one_h);
    std::vector<half> h_ones_inter(kInter, one_h);
    std::vector<half> h_full_hidden(static_cast<size_t>(kExperts) * kHidden, one_h);
    std::vector<half> h_full_inter(static_cast<size_t>(kExperts) * kInter, one_h);

    DeviceArray<half> d_x(static_cast<size_t>(M) * kHidden);
    DeviceArray<half> d_router_gate(static_cast<size_t>(kExperts) * kHidden);
    DeviceArray<half> d_shared_expert_gate(kHidden);
    DeviceArray<half> d_gate_suh(static_cast<size_t>(kExperts) * kHidden);
    DeviceArray<half> d_up_suh(static_cast<size_t>(kExperts) * kHidden);
    DeviceArray<half> d_gate_svh(static_cast<size_t>(kExperts) * kInter);
    DeviceArray<half> d_up_svh(static_cast<size_t>(kExperts) * kInter);
    DeviceArray<half> d_down_suh(static_cast<size_t>(kExperts) * kInter);
    DeviceArray<half> d_down_svh(static_cast<size_t>(kExperts) * kHidden);
    DeviceArray<half> d_sh_gate_suh(kHidden);
    DeviceArray<half> d_sh_up_suh(kHidden);
    DeviceArray<half> d_sh_down_suh(kInter);
    DeviceArray<half> d_sh_gate_svh(kInter);
    DeviceArray<half> d_sh_up_svh(kInter);
    DeviceArray<half> d_sh_down_svh(kHidden);

    // Four-bit routed trellis stride is 262,144 uint16 per expert; allocate 16 experts.
    // Zero trellis words decode to a finite constant weight and exercise all kernels.
    DeviceArray<uint16_t> d_gate_trellis(
        static_cast<size_t>(kRoutedExperts) * hf::MoEWeights::EXPERT_TRELLIS_U16_STRIDE);
    DeviceArray<uint16_t> d_up_trellis(
        static_cast<size_t>(kRoutedExperts) * hf::MoEWeights::EXPERT_TRELLIS_U16_STRIDE);
    DeviceArray<uint16_t> d_down_trellis(
        static_cast<size_t>(kRoutedExperts) * hf::MoEWeights::EXPERT_TRELLIS_U16_STRIDE);
    DeviceArray<uint32_t> d_sh_gate_trellis(kSharedTrellisU32);
    DeviceArray<uint32_t> d_sh_up_trellis(kSharedTrellisU32);
    DeviceArray<uint32_t> d_sh_down_trellis(kSharedTrellisU32);

    DeviceArray<uint8_t> d_scratch(16ULL << 20);
    DeviceArray<float> d_out(static_cast<size_t>(M) * kHidden);
    auto copy_to = [](void* dst, const void* src, size_t bytes) {
        TEST_CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
    };
    copy_to(d_x.get(), h_x.data(), h_x.size() * sizeof(half));
    copy_to(d_router_gate.get(), h_router.data(), h_router.size() * sizeof(half));
    copy_to(d_shared_expert_gate.get(), h_zero_hidden.data(), h_zero_hidden.size() * sizeof(half));
    copy_to(d_gate_suh.get(), h_full_hidden.data(), h_full_hidden.size() * sizeof(half));
    copy_to(d_up_suh.get(), h_full_hidden.data(), h_full_hidden.size() * sizeof(half));
    copy_to(d_gate_svh.get(), h_full_inter.data(), h_full_inter.size() * sizeof(half));
    copy_to(d_up_svh.get(), h_full_inter.data(), h_full_inter.size() * sizeof(half));
    copy_to(d_down_suh.get(), h_full_inter.data(), h_full_inter.size() * sizeof(half));
    copy_to(d_down_svh.get(), h_full_hidden.data(), h_full_hidden.size() * sizeof(half));
    copy_to(d_sh_gate_suh.get(), h_ones_hidden.data(), h_ones_hidden.size() * sizeof(half));
    copy_to(d_sh_up_suh.get(), h_ones_hidden.data(), h_ones_hidden.size() * sizeof(half));
    copy_to(d_sh_down_suh.get(), h_ones_inter.data(), h_ones_inter.size() * sizeof(half));
    copy_to(d_sh_gate_svh.get(), h_ones_inter.data(), h_ones_inter.size() * sizeof(half));
    copy_to(d_sh_up_svh.get(), h_ones_inter.data(), h_ones_inter.size() * sizeof(half));
    copy_to(d_sh_down_svh.get(), h_ones_hidden.data(), h_ones_hidden.size() * sizeof(half));

    TEST_CUDA_CHECK(cudaMemset(d_gate_trellis.get(), 0,
                              static_cast<size_t>(kRoutedExperts) *
                                  hf::MoEWeights::EXPERT_TRELLIS_U16_STRIDE * sizeof(uint16_t)));
    TEST_CUDA_CHECK(cudaMemset(d_up_trellis.get(), 0,
                              static_cast<size_t>(kRoutedExperts) *
                                  hf::MoEWeights::EXPERT_TRELLIS_U16_STRIDE * sizeof(uint16_t)));
    TEST_CUDA_CHECK(cudaMemset(d_down_trellis.get(), 0,
                              static_cast<size_t>(kRoutedExperts) *
                                  hf::MoEWeights::EXPERT_TRELLIS_U16_STRIDE * sizeof(uint16_t)));
    TEST_CUDA_CHECK(cudaMemset(d_sh_gate_trellis.get(), 0, kSharedTrellisU32 * sizeof(uint32_t)));
    TEST_CUDA_CHECK(cudaMemset(d_sh_up_trellis.get(), 0, kSharedTrellisU32 * sizeof(uint32_t)));
    TEST_CUDA_CHECK(cudaMemset(d_sh_down_trellis.get(), 0, kSharedTrellisU32 * sizeof(uint32_t)));

    hf::MoEWeights moe{};
    moe.router_gate = d_router_gate.get();
    moe.shared_expert_gate = d_shared_expert_gate.get();
    moe.gate_trellis = d_gate_trellis.get();
    moe.gate_suh = d_gate_suh.get();
    moe.gate_svh = d_gate_svh.get();
    moe.up_trellis = d_up_trellis.get();
    moe.up_suh = d_up_suh.get();
    moe.up_svh = d_up_svh.get();
    moe.down_trellis = d_down_trellis.get();
    moe.down_suh = d_down_suh.get();
    moe.down_svh = d_down_svh.get();
    moe.shared_gate.trellis = reinterpret_cast<const uint16_t*>(d_sh_gate_trellis.get());
    moe.shared_gate.suh = d_sh_gate_suh.get();
    moe.shared_gate.svh = d_sh_gate_svh.get();
    moe.shared_gate.in_features = kHidden;
    moe.shared_gate.out_features = kSharedInter;
    moe.shared_gate.bits = 6;
    moe.shared_up.trellis = reinterpret_cast<const uint16_t*>(d_sh_up_trellis.get());
    moe.shared_up.suh = d_sh_up_suh.get();
    moe.shared_up.svh = d_sh_up_svh.get();
    moe.shared_up.in_features = kHidden;
    moe.shared_up.out_features = kSharedInter;
    moe.shared_up.bits = 6;
    moe.shared_down.trellis = reinterpret_cast<const uint16_t*>(d_sh_down_trellis.get());
    moe.shared_down.suh = d_sh_down_suh.get();
    moe.shared_down.svh = d_sh_down_svh.get();
    moe.shared_down.in_features = kSharedInter;
    moe.shared_down.out_features = kHidden;
    moe.shared_down.bits = 6;

    const size_t out_elems = static_cast<size_t>(M) * kHidden;
    const size_t out_bytes = out_elems * sizeof(float);
    std::vector<float> out_off(out_elems, 0.0f);
    std::vector<float> out_on(out_elems, 0.0f);

    // Run s2=0 first, then s2=1 on identical synthetic weights/input.
    TEST_CUDA_CHECK(cudaMemset(d_out.get(), 0, out_bytes));
    hf::launch_moe_forward(d_x.get(), moe, d_out.get(), d_scratch.get(), M, /*stream=*/nullptr,
                           /*stream_aux=*/nullptr, /*ev_fork=*/nullptr, /*ev_join=*/nullptr,
                           /*coprune_layer_idx=*/-1, /*nt_override=*/-1, /*fuse_override=*/-1,
                           /*s2_override=*/0, /*super_expert_mask=*/nullptr);
    TEST_CUDA_CHECK(cudaGetLastError());
    TEST_CUDA_CHECK(cudaDeviceSynchronize());
    TEST_CUDA_CHECK(cudaMemcpy(out_off.data(), d_out.get(), out_bytes, cudaMemcpyDeviceToHost));

    TEST_CUDA_CHECK(cudaMemset(d_out.get(), 0, out_bytes));
    hf::launch_moe_forward(d_x.get(), moe, d_out.get(), d_scratch.get(), M, /*stream=*/nullptr,
                           /*stream_aux=*/nullptr, /*ev_fork=*/nullptr, /*ev_join=*/nullptr,
                           /*coprune_layer_idx=*/-1, /*nt_override=*/-1, /*fuse_override=*/-1,
                           /*s2_override=*/1, /*super_expert_mask=*/nullptr);
    TEST_CUDA_CHECK(cudaGetLastError());
    TEST_CUDA_CHECK(cudaDeviceSynchronize());
    TEST_CUDA_CHECK(cudaMemcpy(out_on.data(), d_out.get(), out_bytes, cudaMemcpyDeviceToHost));

    bool finite = true;
    float max_abs = 0.0f;
    float max_abs_diff = 0.0f;
    int bit_diffs = 0;
    for (size_t i = 0; i < out_elems; ++i) {
        if (!std::isfinite(out_off[i]) || !std::isfinite(out_on[i])) finite = false;
        max_abs = std::max(max_abs, std::fabs(out_off[i]));
        max_abs_diff = std::max(max_abs_diff, std::fabs(out_off[i] - out_on[i]));
        if (std::memcmp(&out_off[i], &out_on[i], sizeof(float)) != 0) ++bit_diffs;
    }
    check(finite, "M=4 launch_moe_forward output is finite for s2=0 and s2=1");
    check(max_abs > 0.0f && std::isfinite(max_abs),
          "M=4 launch_moe_forward output is nonzero and finite");
    check(bit_diffs == 0 && max_abs_diff == 0.0f,
          "M=4 no weak singleton tails: s2=1 output bit-identical to s2=0 (bit_diffs=0, max_abs_diff=0)");
}

} // namespace

int main() {
    std::printf("== S2-MoE safe verify expert redirect ==\n");
    try {
        TEST_CUDA_CHECK(cudaSetDevice(0));
        test_disabled_baseline();
        test_hard_protections();
        test_redirect_invariants();
        test_threshold_clamp();
        test_coprune_composition();
        test_end_to_end_launch_moe_forward();
    } catch (const std::exception& e) {
        std::printf("[FAIL] uncaught exception: %s\n", e.what());
        ++g_fail;
    }
    std::printf("== s2-moe redirect: %s (%d passed, %d failed) ==\n",
                g_fail == 0 ? "ALL PASS" : "FAIL", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
