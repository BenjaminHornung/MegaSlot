// ============================================================================
// Block 4B: W-BALSA-38 / Page-BALSA / GVR GPU Parity Test (Silicon Gate Ready)
// ----------------------------------------------------------------------------
// Compiles cleanly with:
//   hipcc --offload-arch=gfx1100 -std=c++20 -O3 -c test_block4b_wbalsa_gpu_parity.cu
//
// DO NOT execute during 0%-GPU Block-4B stage! Run on RX 7900 XTX only during
// the scheduled GPU Silicon Gate.
// ============================================================================

#include "nemochonk_wbalsa_kernels.cuh"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

using namespace hf::nemochonk::wbalsa;
using namespace hf::nemochonk::wbalsa_gpu;

namespace {

int g_failures = 0;

#define CHECK_GPU_TEST(cond, fmt, ...)                                            \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "[FAIL] %s:%d: " fmt "\n",                       \
                         __FILE__, __LINE__, ##__VA_ARGS__);                      \
            ++g_failures;                                                         \
        }                                                                         \
    } while (0)

#define HIP_OK(expr)                                                              \
    do {                                                                          \
        const hipError_t _e = (expr);                                             \
        if (_e != hipSuccess) {                                                   \
            std::fprintf(stderr, "[HIP ERR] %s:%d: %s -> %s\n",                   \
                         __FILE__, __LINE__, #expr, hipGetErrorString(_e));       \
            std::exit(2);                                                         \
        }                                                                         \
    } while (0)

struct ScoredIdx {
    uint32_t key = 0u;
    int32_t  idx = 0;
};

static bool scored_better(const ScoredIdx& a, const ScoredIdx& b) noexcept {
    if (a.key != b.key) return a.key > b.key;
    return a.idx < b.idx;
}

#if !defined(__HIP_DEVICE_COMPILE__)
static void build_host_buckets(
    const std::vector<WBalsa38Row>& rows,
    const std::vector<uint16_t>&    bucket_ids,
    int                             buckets_per_chunk,
    int                             bucket_chunk_size,
    float                           tensor_norm_scale,
    std::vector<PageBalsaBucket68>& out_buckets)
{
    const int n = static_cast<int>(rows.size());
    const int n_chunks = (n + bucket_chunk_size - 1) / bucket_chunk_size;
    out_buckets.assign(static_cast<size_t>(n_chunks) * static_cast<size_t>(buckets_per_chunk),
                       PageBalsaBucket68{});

    std::vector<float> kp_all(static_cast<size_t>(n) * 64ULL);
    std::vector<float> kt_norm_all(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        decode_wbalsa38_prefix(rows[static_cast<size_t>(i)], kp_all.data() + static_cast<size_t>(i) * 64ULL);
        kt_norm_all[static_cast<size_t>(i)] = decode_wbalsa38_tail_norm_ceil(rows[static_cast<size_t>(i)], tensor_norm_scale);
    }

    for (int c = 0; c < n_chunks; ++c) {
        const int c_begin = c * bucket_chunk_size;
        const int c_end   = std::min(n, c_begin + bucket_chunk_size);
        std::vector<std::vector<int32_t>> members(static_cast<size_t>(buckets_per_chunk));
        for (int i = c_begin; i < c_end; ++i) {
            members[bucket_ids[static_cast<size_t>(i)]].push_back(i);
        }
        for (int b = 0; b < buckets_per_chunk; ++b) {
            const auto& m = members[static_cast<size_t>(b)];
            PageBalsaBucket68& dst = out_buckets[static_cast<size_t>(c) * static_cast<size_t>(buckets_per_chunk) + b];
            if (!m.empty()) {
                build_page_balsa_bucket68(
                    kp_all.data(), kt_norm_all.data(),
                    m.data(), static_cast<int>(m.size()), &dst);
            }
        }
    }
}
#endif

static void run_pack_and_pipeline_parity(
    int n_tokens,
    int topk,
    bool use_tk_basis,
    bool force_overflow,
    bool test_graph_capture,
    uint64_t rng_seed)
{
    std::mt19937_64 rng(rng_seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    WbalsaFilterParams params{};
    params.tensor_norm_scale = 1.0f;
    params.rwht_seed_p       = 0x9E3779B97F4A7C15ULL;
    params.rwht_seed_t       = 0xBF58476D1CE4E5B9ULL;
    params.buckets_per_chunk = kAngularBuckets;
    params.bucket_chunk_size = 65536;
    params.max_survivors     = force_overflow ? 32 : n_tokens;

    // Generate raw keys (anisotropic BALSA-like spectrum + needles + zero-tail + overflow row)
    std::vector<float> h_k_raw(static_cast<size_t>(n_tokens) * 128ULL, 0.0f);
    for (int t = 0; t < n_tokens; ++t) {
        float* row = h_k_raw.data() + static_cast<size_t>(t) * 128ULL;
        for (int d = 0; d < 64; ++d)  row[d] = nd(rng) * 1.4f;
        for (int d = 64; d < 128; ++d) row[d] = nd(rng) * 0.15f;
    }
    // Zero-tail row
    if (n_tokens > 3) {
        std::memset(h_k_raw.data() + 3ULL * 128ULL + 64ULL, 0, 64 * sizeof(float));
    }
    // Overflow tail row (> 448.0f in tail norm!)
    if (n_tokens > 7) {
        h_k_raw[7ULL * 128ULL + 64ULL] = 600.0f;
    }

    // Optional identity/orthogonal T_k matrix test (128x128)
    std::vector<float> h_tk(128ULL * 128ULL, 0.0f);
    if (use_tk_basis) {
        for (int i = 0; i < 128; ++i) h_tk[static_cast<size_t>(i) * 128ULL + i] = 1.0f;
        // Mix two pairs deterministically to verify non-identity matvec
        h_tk[0 * 128 + 0] = 0.8f;  h_tk[0 * 128 + 1] = -0.6f;
        h_tk[1 * 128 + 0] = 0.6f;  h_tk[1 * 128 + 1] = 0.8f;
    }

    // 4-head query (include negative head weight to exercise tight negative-head bound!)
    std::vector<float> h_q(4ULL * 128ULL);
    for (float& v : h_q) v = nd(rng);
    const float h_w[4] = {1.35f, -0.92f, 0.64f, -0.41f};
    float h_qp[4], h_qt[4];
    for (int h = 0; h < 4; ++h) {
        h_qp[h] = wb_l2_norm_upper_64_f32(h_q.data() + h * 128, 64);
        h_qt[h] = wb_l2_norm_upper_64_f32(h_q.data() + h * 128 + 64, 64);
    }

    // Device buffers
    float*           d_k_raw     = nullptr;
    float*           d_tk        = nullptr;
    WBalsa38Row*     d_rows      = nullptr;
    WBalsaTail36Row* d_tails     = nullptr;
    uint16_t*        d_bids      = nullptr;
    float*           d_q         = nullptr;
    float*           d_qp        = nullptr;
    float*           d_qt        = nullptr;
    float*           d_w         = nullptr;
    int32_t*         d_pos       = nullptr;
    int32_t*         d_past      = nullptr;
    int32_t*         d_seeds     = nullptr;
    WbalsaGvrThreshold* d_thresh = nullptr;
    PageBalsaBucket68* d_buckets = nullptr;
    uint32_t*        d_bmask     = nullptr;
    int32_t*         d_bact      = nullptr;
    int32_t*         d_surv_idx  = nullptr;
    float*           d_surv_u    = nullptr;
    WbalsaFilterState* d_state   = nullptr;
    uint32_t*        d_out_keys  = nullptr;
    int32_t*         d_out_idx   = nullptr;
    float*           d_out_sc    = nullptr;
    int32_t*         d_out_cnt   = nullptr;
    int32_t*         d_out_trunc = nullptr;

    hipStream_t stream = nullptr;
    HIP_OK(hipStreamCreate(&stream));

    const int n_chunks = (n_tokens + params.bucket_chunk_size - 1) / params.bucket_chunk_size;
    const int total_buckets = n_chunks * params.buckets_per_chunk;
    const int mask_words = (total_buckets + 31) / 32;

    HIP_OK(hipMalloc(&d_k_raw, h_k_raw.size() * sizeof(float)));
    if (use_tk_basis) HIP_OK(hipMalloc(&d_tk, h_tk.size() * sizeof(float)));
    HIP_OK(hipMalloc(&d_rows, static_cast<size_t>(n_tokens) * sizeof(WBalsa38Row)));
    HIP_OK(hipMalloc(&d_tails, static_cast<size_t>(n_tokens) * sizeof(WBalsaTail36Row)));
    HIP_OK(hipMalloc(&d_bids, static_cast<size_t>(n_tokens) * sizeof(uint16_t)));
    HIP_OK(hipMalloc(&d_q, h_q.size() * sizeof(float)));
    HIP_OK(hipMalloc(&d_qp, 4 * sizeof(float)));
    HIP_OK(hipMalloc(&d_qt, 4 * sizeof(float)));
    HIP_OK(hipMalloc(&d_w, 4 * sizeof(float)));
    HIP_OK(hipMalloc(&d_pos, sizeof(int32_t)));
    HIP_OK(hipMalloc(&d_past, sizeof(int32_t)));
    HIP_OK(hipMalloc(&d_thresh, sizeof(WbalsaGvrThreshold)));
    HIP_OK(hipMalloc(&d_buckets, static_cast<size_t>(total_buckets) * sizeof(PageBalsaBucket68)));
    HIP_OK(hipMalloc(&d_bmask, static_cast<size_t>(mask_words) * sizeof(uint32_t)));
    HIP_OK(hipMalloc(&d_bact, sizeof(int32_t)));
    HIP_OK(hipMalloc(&d_surv_idx, static_cast<size_t>(std::max(1, params.max_survivors)) * sizeof(int32_t)));
    HIP_OK(hipMalloc(&d_surv_u, static_cast<size_t>(std::max(1, params.max_survivors)) * sizeof(float)));
    HIP_OK(hipMalloc(&d_state, sizeof(WbalsaFilterState)));
    HIP_OK(hipMalloc(&d_out_keys, static_cast<size_t>(n_tokens) * sizeof(uint32_t)));
    HIP_OK(hipMalloc(&d_out_idx, static_cast<size_t>(n_tokens) * sizeof(int32_t)));
    HIP_OK(hipMalloc(&d_out_sc, static_cast<size_t>(n_tokens) * sizeof(float)));
    HIP_OK(hipMalloc(&d_out_cnt, sizeof(int32_t)));
    HIP_OK(hipMalloc(&d_out_trunc, sizeof(int32_t)));

    HIP_OK(hipMemcpyAsync(d_k_raw, h_k_raw.data(), h_k_raw.size() * sizeof(float), hipMemcpyHostToDevice, stream));
    if (use_tk_basis) {
        HIP_OK(hipMemcpyAsync(d_tk, h_tk.data(), h_tk.size() * sizeof(float), hipMemcpyHostToDevice, stream));
    }
    HIP_OK(hipMemcpyAsync(d_q, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyAsync(d_qp, h_qp, 4 * sizeof(float), hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyAsync(d_qt, h_qt, 4 * sizeof(float), hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyAsync(d_w, h_w, 4 * sizeof(float), hipMemcpyHostToDevice, stream));

    // 1. Pack & Store parity (including _dpos!)
    const int32_t zero_pos = 0;
    const int32_t past_val = n_tokens - 1;
    HIP_OK(hipMemcpyAsync(d_pos, &zero_pos, sizeof(int32_t), hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyAsync(d_past, &past_val, sizeof(int32_t), hipMemcpyHostToDevice, stream));

    launch_wbalsa38_pack_store_dpos(
        d_k_raw, use_tk_basis ? d_tk : nullptr,
        d_rows, d_tails, d_bids, nullptr,
        d_pos, n_tokens, params, stream);

    HIP_OK(hipStreamSynchronize(stream));

    std::vector<WBalsa38Row> h_rows(static_cast<size_t>(n_tokens));
    std::vector<WBalsaTail36Row> h_tails(static_cast<size_t>(n_tokens));
    std::vector<uint16_t> h_bids(static_cast<size_t>(n_tokens));
    HIP_OK(hipMemcpy(h_rows.data(), d_rows, h_rows.size() * sizeof(WBalsa38Row), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(h_tails.data(), d_tails, h_tails.size() * sizeof(WBalsaTail36Row), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(h_bids.data(), d_bids, h_bids.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));

    // Verify overflow row & zero-tail flags
    if (n_tokens > 3) {
        CHECK_GPU_TEST((h_rows[3].flags & kWBalsaFlagTailZero) != 0u, "zero-tail row missing TailZero flag");
    }
    if (n_tokens > 7) {
        CHECK_GPU_TEST((h_rows[7].flags & kWBalsaFlagTailOverflow) != 0u, "overflow row missing TailOverflow flag");
    }

    // Build exact reference dequantized scores and PageBalsaBucket68 table on host
    std::vector<ScoredIdx> exact_all(static_cast<size_t>(n_tokens));
    for (int t = 0; t < n_tokens; ++t) {
        const float sc = wb_wbalsa38_exact_score_f32(h_q.data(), h_w, h_rows[t], &h_tails[t]);
        exact_all[static_cast<size_t>(t)] = ScoredIdx{wb_f32_to_sortable_u32(sc), t};
        const float u_cpu = wb_wbalsa38_upper_f32(h_q.data(), h_qt, h_w, h_rows[t], params.tensor_norm_scale);
        CHECK_GPU_TEST(wb_f32_to_sortable_u32(u_cpu) >= exact_all[t].key,
                       "CPU upper bound violation at tok %d", t);
    }
    std::vector<ScoredIdx> ref_topk = exact_all;
    std::partial_sort(ref_topk.begin(), ref_topk.begin() + std::min(topk, n_tokens), ref_topk.end(), scored_better);
    ref_topk.resize(std::min(topk, n_tokens));

    std::vector<PageBalsaBucket68> h_buckets;
#if !defined(__HIP_DEVICE_COMPILE__)
    build_host_buckets(h_rows, h_bids, params.buckets_per_chunk, params.bucket_chunk_size,
                       params.tensor_norm_scale, h_buckets);
#else
    h_buckets.assign(static_cast<size_t>(total_buckets), PageBalsaBucket68{});
#endif
    HIP_OK(hipMemcpyAsync(d_buckets, h_buckets.data(),
                          h_buckets.size() * sizeof(PageBalsaBucket68),
                          hipMemcpyHostToDevice, stream));

    // Unique GVR seed list: sink_32 U recent_256 U strided
    std::vector<int32_t> h_seeds;
    std::vector<uint8_t> seen(static_cast<size_t>(n_tokens), 0u);
    auto add_seed = [&](int idx) {
        if (idx >= 0 && idx < n_tokens && seen[static_cast<size_t>(idx)] == 0u) {
            seen[static_cast<size_t>(idx)] = 1u;
            h_seeds.push_back(idx);
        }
    };
    for (int i = 0; i < std::min(32, n_tokens); ++i) add_seed(i);
    for (int i = std::max(0, n_tokens - 256); i < n_tokens; ++i) add_seed(i);
    const int stride = std::max(1, n_tokens / std::max(1, std::max(topk, 256)));
    for (int i = 0; i < n_tokens; i += stride) add_seed(i);

    HIP_OK(hipMalloc(&d_seeds, h_seeds.size() * sizeof(int32_t)));
    HIP_OK(hipMemcpyAsync(d_seeds, h_seeds.data(), h_seeds.size() * sizeof(int32_t), hipMemcpyHostToDevice, stream));

    // 2-5. Run full GPU pipeline: GVR -> BucketFilter -> CertifiedFilter -> ExactTailRefine
    auto launch_pipeline = [&]() {
        HIP_OK(hipMemsetAsync(d_bact, 0, sizeof(int32_t), stream));
        HIP_OK(hipMemsetAsync(d_state, 0, sizeof(WbalsaFilterState), stream));
        launch_wbalsa38_gvr_seed_threshold(
            d_q, d_w, d_rows, d_tails, d_seeds, static_cast<int>(h_seeds.size()),
            past_val, topk, d_thresh, stream, d_past);
        launch_page_balsa_bucket_filter(
            d_q, d_qp, d_qt, d_w, d_buckets, total_buckets,
            past_val, d_thresh, d_bmask, d_bact, params, stream, d_past);
        launch_wbalsa38_certified_filter(
            d_q, d_qt, d_w, d_rows, d_bmask, d_bids, d_thresh,
            past_val, d_surv_idx, d_surv_u, d_state, params, stream, d_past);
        launch_wbalsa38_exact_tail_refine(
            d_q, d_w, d_rows, d_tails, d_surv_idx, d_state,
            past_val, params.max_survivors, d_out_keys, d_out_idx, d_out_sc,
            d_out_cnt, d_out_trunc, n_tokens, stream, d_past);
    };

    if (test_graph_capture) {
        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        HIP_OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        launch_pipeline();
        HIP_OK(hipStreamEndCapture(stream, &graph));
        HIP_OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        HIP_OK(hipGraphLaunch(exec, stream));
        HIP_OK(hipStreamSynchronize(stream));
        HIP_OK(hipGraphExecDestroy(exec));
        HIP_OK(hipGraphDestroy(graph));
    } else {
        launch_pipeline();
        HIP_OK(hipStreamSynchronize(stream));
    }

    WbalsaFilterState h_state{};
    int32_t h_out_cnt = 0, h_out_trunc = 0;
    HIP_OK(hipMemcpy(&h_state, d_state, sizeof(WbalsaFilterState), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(&h_out_cnt, d_out_cnt, sizeof(int32_t), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(&h_out_trunc, d_out_trunc, sizeof(int32_t), hipMemcpyDeviceToHost));
    CHECK_GPU_TEST(h_out_trunc == 0, "unexpected refine truncation");
    if (force_overflow) {
        CHECK_GPU_TEST(h_state.overflow_flag == 1, "expected overflow_flag==1 when max_survivors=32");
        CHECK_GPU_TEST(h_out_cnt == n_tokens, "overflow fallback must scan all %d tokens (got %d)",
                       n_tokens, h_out_cnt);
    }

    std::vector<uint32_t> h_out_keys(static_cast<size_t>(h_out_cnt));
    std::vector<int32_t>  h_out_idx(static_cast<size_t>(h_out_cnt));
    HIP_OK(hipMemcpy(h_out_keys.data(), d_out_keys, h_out_keys.size() * sizeof(uint32_t), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(h_out_idx.data(), d_out_idx, h_out_idx.size() * sizeof(int32_t), hipMemcpyDeviceToHost));

    std::vector<ScoredIdx> gpu_pairs(static_cast<size_t>(h_out_cnt));
    for (int i = 0; i < h_out_cnt; ++i) {
        gpu_pairs[static_cast<size_t>(i)] = ScoredIdx{h_out_keys[i], h_out_idx[i]};
    }
    const int k_cmp = std::min(topk, h_out_cnt);
    std::partial_sort(gpu_pairs.begin(), gpu_pairs.begin() + k_cmp, gpu_pairs.end(), scored_better);
    CHECK_GPU_TEST(k_cmp == static_cast<int>(ref_topk.size()), "Top-K count mismatch");
    for (int i = 0; i < k_cmp; ++i) {
        CHECK_GPU_TEST(gpu_pairs[i].idx == ref_topk[i].idx,
                       "Top-K mismatch at rank %d: gpu=%d ref=%d",
                       i, gpu_pairs[i].idx, ref_topk[i].idx);
    }

    HIP_OK(hipFree(d_k_raw));
    if (d_tk) HIP_OK(hipFree(d_tk));
    HIP_OK(hipFree(d_rows));
    HIP_OK(hipFree(d_tails));
    HIP_OK(hipFree(d_bids));
    HIP_OK(hipFree(d_q));
    HIP_OK(hipFree(d_qp));
    HIP_OK(hipFree(d_qt));
    HIP_OK(hipFree(d_w));
    HIP_OK(hipFree(d_pos));
    HIP_OK(hipFree(d_past));
    HIP_OK(hipFree(d_seeds));
    HIP_OK(hipFree(d_thresh));
    HIP_OK(hipFree(d_buckets));
    HIP_OK(hipFree(d_bmask));
    HIP_OK(hipFree(d_bact));
    HIP_OK(hipFree(d_surv_idx));
    HIP_OK(hipFree(d_surv_u));
    HIP_OK(hipFree(d_state));
    HIP_OK(hipFree(d_out_keys));
    HIP_OK(hipFree(d_out_idx));
    HIP_OK(hipFree(d_out_sc));
    HIP_OK(hipFree(d_out_cnt));
    HIP_OK(hipFree(d_out_trunc));
    HIP_OK(hipStreamDestroy(stream));
}

} // namespace

int main() {
    std::printf("=== Block 4B W-BALSA-38 / Page-BALSA / GVR GPU Parity Gate ===\n");
    run_pack_and_pipeline_parity(4096, 128, false, false, false, 101ULL);
    run_pack_and_pipeline_parity(4096, 128, true,  false, false, 202ULL);
    run_pack_and_pipeline_parity(4096, 128, false, true,  false, 303ULL); // forced overflow fallback!
    run_pack_and_pipeline_parity(4096, 128, false, false, true,  404ULL); // HIP graph capture!
    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED with %d errors\n", g_failures);
        return 1;
    }
    std::printf("ALL Block 4B GPU PARITY CHECKS PASSED (0 FN, 0 violations)\n");
    return 0;
}
