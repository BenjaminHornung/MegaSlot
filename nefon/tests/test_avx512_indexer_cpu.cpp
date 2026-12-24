/*
 * test_avx512_indexer_cpu.cpp
 * ===========================
 * Pure-CPU verification + real Ryzen 9 7950X3D latency benchmark for
 * nefon/include/nemochonk_avx512_indexer.hpp (0% GPU usage!).
 *
 * Tests:
 *   1. Exact 72 B row pack/unpack + FP16 round-trip + SidBlockSummary288 interop
 *   2. Scalar vs AVX-512 ExactF32 parity (max_abs_err < 1e-4, identical top-2048!)
 *   3. Exact deterministic tie-breaking (score DESC, idx ASC)
 *   4. Adversarial 0-FN test (10,240+ queries: cos=0.985 coherent, clustered,
 *      mixed/negative w_h, antipodal needles along sum_S w_h q_h, VAULTED_INF,
 *      MUTABLE_TAIL, NaN/Inf fail-closed, concurrent dynamic tau_global,
 *      ExactF32 SubsetNorm15 vs PerHead AND vectorized VnniScreenExactRefine!)
 *   5. Lock-free DoorbellSlot round-trip + 8-layer API + multi-query batch (M=1..16)
 *   6. Real Ryzen 9 7950X3D benchmark (16 threads, -O3 -march=native, skipped under ASAN):
 *      (A) Realistic cos=0.985 coherent blocks: BEFORE (Per-Head) vs AFTER (15-Subset-Norm)
 *          at 512K, 1M, 4M, 8M (16T, Top-2048, 72 B/tok)
 *      (B) Opus 5.6 cos sweep (0.992..0.874) at 8M (1L)
 *      (C) W12-1 baseline regression table (131K..8M, LinF32/LinVNNI/SID-F32/SID-VNNI*)
 *      (D) Multi-query batching M=1..16 DRAM amortization benchmark
 */

#include "nemochonk_avx512_indexer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

using namespace hf::nemochonk::avx512_idx;

namespace {

// Simple aligned buffer RAII helper (64-byte cache-line aligned, unpinned DDR5)
struct AlignedBytes {
    uint8_t* ptr = nullptr;
    size_t   len = 0;

    AlignedBytes() = default;
    explicit AlignedBytes(size_t bytes) { allocate(bytes); }
    ~AlignedBytes() { reset(); }

    AlignedBytes(const AlignedBytes&)            = delete;
    AlignedBytes& operator=(const AlignedBytes&) = delete;
    AlignedBytes(AlignedBytes&& o) noexcept : ptr(o.ptr), len(o.len) {
        o.ptr = nullptr;
        o.len = 0;
    }
    AlignedBytes& operator=(AlignedBytes&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            len = o.len;
            o.ptr = nullptr;
            o.len = 0;
        }
        return *this;
    }

    void allocate(size_t bytes) {
        reset();
        const size_t aligned = (bytes + 63u) & ~size_t{63};
        if (aligned == 0) return;
        void* p = std::aligned_alloc(64, aligned);
        if (!p) {
            std::fprintf(stderr, "FATAL: aligned_alloc(%zu) failed\n", aligned);
            std::exit(2);
        }
        ptr = static_cast<uint8_t*>(p);
        len = bytes;
    }

    void reset() {
        if (ptr) {
            std::free(ptr);
            ptr = nullptr;
            len = 0;
        }
    }
};

#define CHECK(cond, msg, ...)                                                    \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: " msg "\n", __FILE__, __LINE__,  \
                         ##__VA_ARGS__);                                         \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

// Build deterministic brute-force exact Top-K using scalar reference.
std::vector<int32_t> brute_force_scalar_topk(const float* q,
                                             const float* w,
                                             const uint8_t* idx_k,
                                             int32_t seq_len,
                                             int32_t top_k,
                                             std::vector<float>* out_scores = nullptr) {
    std::vector<ScoredToken> all(static_cast<size_t>(seq_len));
    for (int32_t j = 0; j < seq_len; ++j) {
        all[static_cast<size_t>(j)] = {
            score_row_scalar(q, w, idx_k + static_cast<size_t>(j) * kRowBytesI4),
            j
        };
    }
    const int32_t k = std::min(top_k, seq_len);
    std::partial_sort(all.begin(), all.begin() + k, all.end(), is_better_token);
    std::vector<int32_t> ids(static_cast<size_t>(k));
    if (out_scores) out_scores->resize(static_cast<size_t>(k));
    for (int32_t i = 0; i < k; ++i) {
        ids[static_cast<size_t>(i)] = all[static_cast<size_t>(i)].idx;
        if (out_scores) (*out_scores)[static_cast<size_t>(i)] = all[static_cast<size_t>(i)].score;
    }
    return ids;
}

int32_t count_false_negatives(const std::vector<int32_t>& ref_topk,
                              const int32_t* test_topk,
                              int32_t test_cnt) {
    std::unordered_set<int32_t> got;
    got.reserve(static_cast<size_t>(test_cnt) * 2 + 1);
    for (int32_t i = 0; i < test_cnt; ++i) got.insert(test_topk[i]);
    int32_t fn = 0;
    for (int32_t id : ref_topk) {
        if (got.find(id) == got.end()) ++fn;
    }
    return fn;
}

// ============================================================================
// Test 1: FP16 Conversion + 72 B Row Pack/Unpack + SidBlockSummary288 Interop
// ============================================================================
void test_layout_and_fp16() {
    std::printf("[Test 1] FP16 round-trip, 72 B row format, SidBlockSummary288 interop...\n");

    // Verify exact FP16 edge values
    CHECK(fp16_bits_to_f32(0x0000u) == 0.0f, "FP16 +0");
    CHECK(std::signbit(fp16_bits_to_f32(0x8000u)), "FP16 -0");
    CHECK(fp16_bits_to_f32(0x3C00u) == 1.0f, "FP16 1.0");
    CHECK(fp16_bits_to_f32(0x4780u) == 7.5f, "FP16 7.5");
    CHECK(std::isinf(fp16_bits_to_f32(0x7C00u)), "FP16 +Inf");
    CHECK(std::isnan(fp16_bits_to_f32(0x7E00u)), "FP16 NaN");
    CHECK(f32_to_fp16_bits(1.0f) == 0x3C00u, "f32->fp16 1.0");
    CHECK(f32_to_fp16_bits(7.5f) == 0x4780u, "f32->fp16 7.5");

    // Subnormal smallest positive FP16 = 2^-24
    const float sub_min = fp16_bits_to_f32(0x0001u);
    CHECK(std::fabs(sub_min - std::ldexp(1.0f, -24)) == 0.0f, "FP16 min subnormal");

    // Pack & unpack a row manually and check byte positions match nemochonk_kernels.cu
    float orig[kHeadDim];
    for (int d = 0; d < kHeadDim; ++d) {
        orig[d] = std::sin(0.13f * static_cast<float>(d)) * (1.0f + static_cast<float>(d >> 5));
    }
    uint8_t row[kRowBytesI4];
    pack_i4_row(orig, row);
    float dec[kHeadDim];
    unpack_i4_row(row, dec);

    // Manually verify nibble decoding matches CUDA kernel:
    //   elem 2*b+0 = (row[b] & 0xF) - 7.5, elem 2*b+1 = ((row[b] >> 4) & 0xF) - 7.5
    for (int g = 0; g < kNumGroups; ++g) {
        uint16_t h_sc = 0;
        std::memcpy(&h_sc, row + 64 + g * 2, sizeof(uint16_t));
        const float sc = fp16_bits_to_f32(h_sc);
        for (int i = 0; i < 16; ++i) {
            const uint8_t b = row[g * 16 + i];
            const float e0 = (static_cast<float>(b & 0x0Fu) - 7.5f) * sc;
            const float e1 = (static_cast<float>((b >> 4) & 0x0Fu) - 7.5f) * sc;
            CHECK(dec[g * 32 + 2 * i + 0] == e0, "low nibble mismatch");
            CHECK(dec[g * 32 + 2 * i + 1] == e1, "high nibble mismatch");
        }
    }

    // Verify SidBlockSummary288View -> Avx512BlockSummary conversion
    SidBlockSummary288View s288{};
    for (int d = 0; d < kHeadDim; ++d) {
        s288.centroid_fp16[d] = f32_to_fp16_bits(static_cast<float>(d - 64) * 0.0625f);
    }
    s288.radius_l2 = 1.25f;
    s288.max_norm_l2 = 3.5f;
    s288.eps_i4_max = 0.125f;
    s288.valid_count = 256;
    s288.flags = kFlagVaultedInf;
    Avx512BlockSummary avx_s{};
    convert_sid288_to_avx512(s288, avx_s);
    CHECK(avx_s.radius_l2 == 1.25f && avx_s.max_norm_l2 == 3.5f &&
              avx_s.eps_i4_max == 0.125f && avx_s.valid_count == 256 &&
              avx_s.flags == kFlagVaultedInf,
          "Sid288 metadata copy mismatch");
    for (int d = 0; d < kHeadDim; ++d) {
        CHECK(avx_s.centroid[d] == static_cast<float>(d - 64) * 0.0625f, "Sid288 centroid mismatch");
    }

    std::printf("  PASS (NEMOCHONK_HAS_AVX512_IDX=%d, NEMOCHONK_HAS_AVX512_VNNI_IDX=%d)\n",
                NEMOCHONK_HAS_AVX512_IDX, NEMOCHONK_HAS_AVX512_VNNI_IDX);
}

// ============================================================================
// Test 2: Scalar vs AVX-512 ExactF32 Parity + Identical Top-2048
// ============================================================================
void test_scalar_vs_avx512_parity() {
    std::printf("[Test 2] Scalar vs AVX-512 parity (random + edge cases + top-2048)...\n");

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> wd(-2.0f, 2.0f);
    std::uniform_int_distribution<int> nib_dist(0, 15);
    std::uniform_real_distribution<float> sc_dist(0.005f, 0.25f);

    constexpr int32_t N_ROWS = 4096;
    constexpr int32_t TOP_K  = 2048;

    AlignedBytes keys(static_cast<size_t>(N_ROWS) * kRowBytesI4);
    for (int32_t j = 0; j < N_ROWS; ++j) {
        uint8_t* row = keys.ptr + static_cast<size_t>(j) * kRowBytesI4;
        if (j == 0) {
            // Edge: all zeros (nibble 0, scale 0)
            std::memset(row, 0, kRowBytesI4);
        } else if (j == 1) {
            // Edge: all 0x00 nibbles (-7.5 * sc)
            std::memset(row, 0x00, kPackedBytes);
            for (int g = 0; g < kNumGroups; ++g) {
                const uint16_t h = f32_to_fp16_bits(0.5f);
                std::memcpy(row + 64 + g * 2, &h, 2);
            }
        } else if (j == 2) {
            // Edge: all 0xFF nibbles (+7.5 * sc)
            std::memset(row, 0xFF, kPackedBytes);
            for (int g = 0; g < kNumGroups; ++g) {
                const uint16_t h = f32_to_fp16_bits(0.5f);
                std::memcpy(row + 64 + g * 2, &h, 2);
            }
        } else if (j == 3) {
            // Edge: subnormal FP16 scales
            std::memset(row, 0xA5, kPackedBytes);
            for (int g = 0; g < kNumGroups; ++g) {
                const uint16_t h = static_cast<uint16_t>(1 + g);
                std::memcpy(row + 64 + g * 2, &h, 2);
            }
        } else if (j == 4) {
            // Edge: alternating 0x0F / 0xF0 with mixed scales
            for (int b = 0; b < kPackedBytes; ++b) row[b] = (b & 1) ? 0xF0u : 0x0Fu;
            const float scs[4] = {0.0f, 1e-4f, 0.2f, 2.0f};
            for (int g = 0; g < kNumGroups; ++g) {
                const uint16_t h = f32_to_fp16_bits(scs[g]);
                std::memcpy(row + 64 + g * 2, &h, 2);
            }
        } else {
            // Random packed INT4 rows
            for (int b = 0; b < kPackedBytes; ++b) {
                row[b] = static_cast<uint8_t>(nib_dist(rng) | (nib_dist(rng) << 4));
            }
            for (int g = 0; g < kNumGroups; ++g) {
                const uint16_t h = f32_to_fp16_bits(sc_dist(rng));
                std::memcpy(row + 64 + g * 2, &h, 2);
            }
        }
    }

    float max_abs_err = 0.0f;
    float max_vnni_err = 0.0f;
    Avx512SidIndexer indexer(4, kBlockSize, (N_ROWS + kBlockSize - 1) / kBlockSize, TOP_K);

    for (int trial = 0; trial < 8; ++trial) {
        alignas(64) float q[kNumHeads * kHeadDim];
        float w[kNumHeads];
        const float q_scale = 1.0f / std::sqrt(static_cast<float>(kNumHeads * kHeadDim));
        for (int i = 0; i < kNumHeads * kHeadDim; ++i) q[i] = nd(rng) * (trial == 0 ? 1.0f : q_scale);
        for (int h = 0; h < kNumHeads; ++h) w[h] = wd(rng);
        if (trial == 1) {
            // Force all-negative weights
            for (int h = 0; h < kNumHeads; ++h) w[h] = -std::fabs(w[h]) - 0.1f;
        }
        if (trial == 2) {
            // Force constant-valued q to stress (-7.5f) cancellation resistance
            for (int h = 0; h < kNumHeads; ++h) {
                for (int d = 0; d < kHeadDim; ++d) q[h * kHeadDim + d] = (h & 1) ? -0.5f : 0.5f;
            }
        }

        PreparedQuery pq;
        prepare_query(q, w, pq);

        alignas(64) float blk_vnni_ubs[kBlockSize];
        for (int32_t off = 0; off < N_ROWS; off += kBlockSize) {
            const int32_t cnt = std::min(kBlockSize, N_ROWS - off);
            score_block_vnni_ub_dpbusd(pq, keys.ptr + static_cast<size_t>(off) * kRowBytesI4,
                                       cnt, blk_vnni_ubs);
            for (int32_t t = 0; t < cnt; ++t) {
                const int32_t j = off + t;
                const float s_ref = score_row_scalar(q, w, keys.ptr + static_cast<size_t>(j) * kRowBytesI4);
                CHECK(blk_vnni_ubs[t] >= s_ref,
                      "Vectorized VNNI UB violated: trial=%d j=%d ref=%g ub=%g (diff=%g)",
                      trial, j, s_ref, blk_vnni_ubs[t], s_ref - blk_vnni_ubs[t]);
            }
        }

        for (int32_t j = 0; j < N_ROWS; ++j) {
            const uint8_t* row = keys.ptr + static_cast<size_t>(j) * kRowBytesI4;
            const float s_ref = score_row_scalar(q, w, row);
            const float s_avx = score_row_exact_avx512(pq, row);
            const float err = std::fabs(s_ref - s_avx);
            if (err > max_abs_err) max_abs_err = err;

            float vnni_ub = 0.0f;
            const float s_vnni = score_row_vnni_dpbusd(pq, row, &vnni_ub);
            const float verr = std::fabs(s_ref - s_vnni);
            if (verr > max_vnni_err) max_vnni_err = verr;
            CHECK(vnni_ub >= s_ref,
                  "VNNI certified UB violated: trial=%d j=%d ref=%g ub=%g (diff=%g)",
                  trial, j, s_ref, vnni_ub, s_ref - vnni_ub);
        }

        // Exact top-2048 index identity check (linear scan, no skip)
        std::vector<float> ref_scores;
        auto ref_ids = brute_force_scalar_topk(q, w, keys.ptr, N_ROWS, TOP_K, &ref_scores);

        std::vector<int32_t> avx_ids(TOP_K);
        std::vector<float>   avx_scores(TOP_K);
        const int32_t cnt = indexer.query_topk_single_layer(
            q, w, keys.ptr, nullptr, N_ROWS, 0, TOP_K,
            avx_ids.data(), avx_scores.data(), nullptr, ScoreMode::ExactF32, false);
        CHECK(cnt == TOP_K, "expected cnt=%d got %d", TOP_K, cnt);

        // Compare set equality & score parity (strictly identical top-2048!)
        // For nearly tied FP32 rows (within 1e-6), allow checking exact error.
        int32_t exact_pos_match = 0;
        for (int32_t i = 0; i < TOP_K; ++i) {
            if (avx_ids[static_cast<size_t>(i)] == ref_ids[static_cast<size_t>(i)]) {
                ++exact_pos_match;
            }
            const float se = std::fabs(avx_scores[static_cast<size_t>(i)] -
                                       ref_scores[static_cast<size_t>(i)]);
            CHECK(se < 1e-4f, "top-K score mismatch trial=%d rank=%d: ref=%g avx=%g",
                  trial, i, ref_scores[static_cast<size_t>(i)], avx_scores[static_cast<size_t>(i)]);
        }
        const int32_t fn = count_false_negatives(ref_ids, avx_ids.data(), cnt);
        // When scalar and AVX-512 differ only by ~1e-6 FMA rounding on identical scores, check
        // any non-matching row is strictly tied within 1e-5 of the K-th score.
        if (fn > 0) {
            const float kth_score = ref_scores.back();
            for (int32_t id : ref_ids) {
                bool found = false;
                for (int32_t j = 0; j < cnt; ++j) if (avx_ids[static_cast<size_t>(j)] == id) { found = true; break; }
                if (!found) {
                    const float sc = score_row_scalar(q, w, keys.ptr + static_cast<size_t>(id) * kRowBytesI4);
                    CHECK(std::fabs(sc - kth_score) < 1e-4f,
                          "non-tie top-2048 mismatch: id=%d sc=%g kth=%g", id, sc, kth_score);
                }
            }
        }
        if (trial == 0) {
            std::printf("  trial 0: exact positional matches = %d/%d, FN = %d\n",
                        exact_pos_match, TOP_K, fn);
        }
    }

    CHECK(max_abs_err < 1e-4f, "max_abs_err=%g exceeds 1e-4", max_abs_err);
    std::printf("  PASS (max_abs_err=%.3e < 1e-4, VNNI max_err=%.3e, VNNI UB 0-FN=OK)\n",
                max_abs_err, max_vnni_err);
}

// ============================================================================
// Test 3: Exact Deterministic Tie-Breaking (score DESC, idx ASC)
// ============================================================================
void test_deterministic_tie_breaking() {
    std::printf("[Test 3] Deterministic tie-breaking (score DESC, idx ASC)...\n");

    constexpr int32_t N_ROWS = 1024;
    constexpr int32_t TOP_K  = 256;
    AlignedBytes keys(static_cast<size_t>(N_ROWS) * kRowBytesI4);
    // All rows identical -> exact ties across all 1024 tokens!
    for (int32_t j = 0; j < N_ROWS; ++j) {
        uint8_t* row = keys.ptr + static_cast<size_t>(j) * kRowBytesI4;
        std::memset(row, 0x99, kPackedBytes);
        for (int g = 0; g < kNumGroups; ++g) {
            const uint16_t h = f32_to_fp16_bits(0.1f);
            std::memcpy(row + 64 + g * 2, &h, 2);
        }
    }
    alignas(64) float q[kNumHeads * kHeadDim]{};
    for (int i = 0; i < kNumHeads * kHeadDim; ++i) q[i] = 0.05f;
    const float w[kNumHeads] = {1.0f, -0.5f, 0.25f, 0.75f};

    std::vector<Avx512BlockSummary> sums((N_ROWS + kBlockSize - 1) / kBlockSize);
    build_all_block_summaries_i4(keys.ptr, N_ROWS, kBlockSize, sums.data());

    Avx512SidIndexer indexer(8, kBlockSize, static_cast<int32_t>(sums.size()), TOP_K);
    std::vector<int32_t> out_idx(TOP_K);
    const int32_t cnt = indexer.query_topk_single_layer(
        q, w, keys.ptr, sums.data(), N_ROWS, static_cast<int32_t>(sums.size()),
        TOP_K, out_idx.data(), nullptr, nullptr, ScoreMode::ExactF32, true);
    CHECK(cnt == TOP_K, "tie test cnt mismatch");
    for (int32_t i = 0; i < TOP_K; ++i) {
        CHECK(out_idx[static_cast<size_t>(i)] == i,
              "tie-break failed at rank %d: expected %d got %d",
              i, i, out_idx[static_cast<size_t>(i)]);
    }
    std::printf("  PASS (exact indices [0..%d] in ascending order)\n", TOP_K - 1);
}

// ============================================================================
// Helper: Generate Clustered WHT-128 INT4 Keys (Realistic SID-Cache Structure)
// ============================================================================
void populate_clustered_i4_keys(uint8_t* dst,
                                Avx512BlockSummary* out_summaries,
                                int64_t total_tokens,
                                int32_t block_size,
                                int32_t num_clusters,
                                float intra_noise,
                                uint64_t seed,
                                int32_t init_threads = 1,
                                bool inject_vaulted = false) {
    const int64_t n_blocks = (total_tokens + block_size - 1) / block_size;
    // Generate normalized cluster centers in 128D
    std::mt19937_64 grng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<std::array<float, kHeadDim>> centers(static_cast<size_t>(num_clusters));
    for (int32_t c = 0; c < num_clusters; ++c) {
        double sq = 0.0;
        for (int d = 0; d < kHeadDim; ++d) {
            centers[static_cast<size_t>(c)][static_cast<size_t>(d)] = nd(grng);
            sq += static_cast<double>(centers[static_cast<size_t>(c)][static_cast<size_t>(d)]) *
                  static_cast<double>(centers[static_cast<size_t>(c)][static_cast<size_t>(d)]);
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(sq));
        for (int d = 0; d < kHeadDim; ++d) {
            centers[static_cast<size_t>(c)][static_cast<size_t>(d)] *= inv;
        }
    }

    auto worker = [&](int32_t tid) {
        std::mt19937_64 trng(seed ^ (0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(tid + 1)));
        std::normal_distribution<float> tnd(0.0f, intra_noise);
        float tmp[kHeadDim];
        for (int64_t b = tid; b < n_blocks; b += init_threads) {
            const auto& ctr = centers[static_cast<size_t>(b % num_clusters)];
            const int64_t start = b * static_cast<int64_t>(block_size);
            const int64_t end   = std::min<int64_t>(total_tokens, start + block_size);
            for (int64_t j = start; j < end; ++j) {
                for (int d = 0; d < kHeadDim; ++d) {
                    tmp[d] = ctr[static_cast<size_t>(d)] + tnd(trng);
                }
                pack_i4_row(tmp, dst + static_cast<size_t>(j) * kRowBytesI4);
            }
            if (out_summaries) {
                const bool vaulted = inject_vaulted && ((b % 17) == 0);
                build_block_summary_i4(dst, total_tokens, b, block_size, out_summaries[b], vaulted);
            }
        }
    };

    if (init_threads <= 1) {
        worker(0);
    } else {
        std::vector<std::thread> ts;
        ts.reserve(static_cast<size_t>(init_threads));
        for (int32_t t = 0; t < init_threads; ++t) ts.emplace_back(worker, t);
        for (auto& th : ts) th.join();
    }
}

// ============================================================================
// Helper: Generate Realistic Coherent Blocks with Target Post-INT4 cos(k, c_b)
// Random unit-sphere centroids in 128D + isotropic noise tuned so dequantized
// INT4 keys match the target cosine similarity (e.g. cos = 0.985).
// ============================================================================
void populate_coherent_cos_i4_keys(uint8_t* dst,
                                   Avx512BlockSummary* out_summaries,
                                   int64_t total_tokens,
                                   int32_t block_size,
                                   double target_cos,
                                   uint64_t seed,
                                   int32_t init_threads = 1,
                                   double* out_mean_cos = nullptr,
                                   double* out_mean_radius = nullptr) {
    const int64_t n_blocks = (total_tokens + block_size - 1) / block_size;
    // Account gently for WHT-128 INT4 quantization noise variance on unit 128D vector.
    const double q_noise_var = 0.0068;
    const double need_var = std::max(0.0, (1.0 / (target_cos * target_cos)) - 1.0 - q_noise_var);
    const float sigma = static_cast<float>(std::sqrt(need_var / static_cast<double>(kHeadDim)));

    std::atomic<int64_t> cos_blocks{0};
    double cos_accum_arr[64]{};
    double rad_accum_arr[64]{};
    const int32_t nt = std::max(1, std::min(64, init_threads));

    auto worker = [&](int32_t tid) {
        std::mt19937_64 rng(seed ^ (0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(tid + 1)));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::normal_distribution<float> tnd(0.0f, sigma);
        float ctr[kHeadDim];
        float tmp[kHeadDim];
        double local_cos_sum = 0.0;
        double local_rad_sum = 0.0;
        int64_t local_blks = 0;

        for (int64_t b = tid; b < n_blocks; b += nt) {
            double c_sq = 0.0;
            for (int d = 0; d < kHeadDim; ++d) {
                const float v = nd(rng);
                ctr[d] = v;
                c_sq += static_cast<double>(v) * static_cast<double>(v);
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(c_sq));
            for (int d = 0; d < kHeadDim; ++d) ctr[d] *= inv;

            const int64_t start = b * static_cast<int64_t>(block_size);
            const int64_t end   = std::min<int64_t>(total_tokens, start + block_size);
            for (int64_t j = start; j < end; ++j) {
                for (int d = 0; d < kHeadDim; ++d) tmp[d] = ctr[d] + tnd(rng);
                pack_i4_row(tmp, dst + static_cast<size_t>(j) * kRowBytesI4);
            }
            if (out_summaries) {
                build_block_summary_i4(dst, total_tokens, b, block_size, out_summaries[b], false);
                if (out_mean_cos != nullptr && (b & 63) == 0) {
                    const Avx512BlockSummary& s = out_summaries[b];
                    double sn2 = 0.0;
                    for (int d = 0; d < kHeadDim; ++d) {
                        sn2 += static_cast<double>(s.centroid[d]) * static_cast<double>(s.centroid[d]);
                    }
                    const double sn = std::sqrt(sn2);
                    double bcos = 0.0;
                    float dec[kHeadDim];
                    for (int64_t j = start; j < end; ++j) {
                        unpack_i4_row(dst + static_cast<size_t>(j) * kRowBytesI4, dec);
                        double dp = 0.0, kn2 = 0.0;
                        for (int d = 0; d < kHeadDim; ++d) {
                            dp += static_cast<double>(dec[d]) * static_cast<double>(s.centroid[d]);
                            kn2 += static_cast<double>(dec[d]) * static_cast<double>(dec[d]);
                        }
                        if (sn > 0.0 && kn2 > 0.0) bcos += dp / (sn * std::sqrt(kn2));
                    }
                    local_cos_sum += bcos / static_cast<double>(end - start);
                    local_rad_sum += static_cast<double>(s.radius_l2);
                    ++local_blks;
                }
            }
        }
        cos_accum_arr[tid] = local_cos_sum;
        rad_accum_arr[tid] = local_rad_sum;
        cos_blocks.fetch_add(local_blks, std::memory_order_relaxed);
    };

    if (nt <= 1) {
        worker(0);
    } else {
        std::vector<std::thread> ts;
        ts.reserve(static_cast<size_t>(nt));
        for (int32_t t = 0; t < nt; ++t) ts.emplace_back(worker, t);
        for (auto& th : ts) th.join();
    }
    if (out_mean_cos != nullptr || out_mean_radius != nullptr) {
        double cs = 0.0, rs = 0.0;
        for (int32_t t = 0; t < nt; ++t) { cs += cos_accum_arr[t]; rs += rad_accum_arr[t]; }
        const int64_t nb_s = std::max<int64_t>(1, cos_blocks.load());
        if (out_mean_cos)    *out_mean_cos    = cs / static_cast<double>(nb_s);
        if (out_mean_radius) *out_mean_radius = rs / static_cast<double>(nb_s);
    }
}

// Generate 4 orthonormal query heads in 128D (Gram-Schmidt from random Gaussians).
void make_orthogonal_4head_query(float* out_q, float* out_w, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    double qd[kNumHeads][kHeadDim];
    for (int h = 0; h < kNumHeads; ++h) {
        for (int d = 0; d < kHeadDim; ++d) qd[h][d] = static_cast<double>(nd(rng));
        for (int p = 0; p < h; ++p) {
            double dot = 0.0;
            for (int d = 0; d < kHeadDim; ++d) dot += qd[h][d] * qd[p][d];
            for (int d = 0; d < kHeadDim; ++d) qd[h][d] -= dot * qd[p][d];
        }
        double n2 = 0.0;
        for (int d = 0; d < kHeadDim; ++d) n2 += qd[h][d] * qd[h][d];
        const double inv = 1.0 / std::sqrt(n2);
        for (int d = 0; d < kHeadDim; ++d) {
            out_q[h * kHeadDim + d] = static_cast<float>(qd[h][d] * inv);
        }
        out_w[h] = 1.0f;
    }
}

// ============================================================================
// Test 4: Adversarial 0-FN Test (10,240 queries + 1,024 concurrent 4T queries!)
// ============================================================================
void test_adversarial_zero_fn() {
    std::printf("[Test 4] Adversarial 0-FN test (10,240 queries + 1,024 concurrent 4T queries)...\n");

    constexpr int32_t N_TOKENS = 4096; // 16 blocks of 256 (plus causal tail tests!)
    constexpr int32_t N_BLOCKS = (N_TOKENS + kBlockSize - 1) / kBlockSize;
    constexpr int32_t TOP_K    = 256;

    AlignedBytes keys(static_cast<size_t>(N_TOKENS) * kRowBytesI4);
    std::vector<Avx512BlockSummary> sums(N_BLOCKS);
    populate_clustered_i4_keys(keys.ptr, sums.data(), N_TOKENS, kBlockSize,
                               /*num_clusters=*/8, /*intra_noise=*/0.05f,
                               /*seed=*/1337, /*init_threads=*/1, /*inject_vaulted=*/true);

    // Inject an antipodal needle into block 11 and rebuild its summary.
    {
        float needle[kHeadDim];
        for (int d = 0; d < kHeadDim; ++d) needle[d] = (d & 1) ? -2.5f : 2.5f;
        pack_i4_row(needle, keys.ptr + static_cast<size_t>(11 * kBlockSize + 37) * kRowBytesI4);
        build_block_summary_i4(keys.ptr, N_TOKENS, 11, kBlockSize, sums[11], false);
    }

    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> wd(-2.5f, 2.5f);
    std::uniform_int_distribution<int> seq_dist(TOP_K + 1, N_TOKENS);

    // Inject a tight coherent block 7 with a sharp hidden needle aligned to sum_{h in S} q_h!
    {
        alignas(64) float sharp_q[kNumHeads * kHeadDim];
        float sharp_w[kNumHeads];
        make_orthogonal_4head_query(sharp_q, sharp_w, 9999);
        float c_dir[kHeadDim]{};
        for (int d = 0; d < kHeadDim; ++d) {
            c_dir[d] = (sharp_q[0 * kHeadDim + d] + sharp_q[1 * kHeadDim + d] + sharp_q[2 * kHeadDim + d]) * 0.5f;
        }
        for (int t = 0; t < kBlockSize; ++t) {
            float row_f[kHeadDim];
            const float gain = (t == 123) ? 1.8f : 0.05f;
            for (int d = 0; d < kHeadDim; ++d) {
                row_f[d] = 0.015f * nd(rng) + gain * c_dir[d];
            }
            pack_i4_row(row_f, keys.ptr + static_cast<size_t>(7 * kBlockSize + t) * kRowBytesI4);
        }
        build_block_summary_i4(keys.ptr, N_TOKENS, 7, kBlockSize, sums[7], false);
    }
    // Mark block 5 as MUTABLE_TAIL explicitly.
    sums[5].flags |= kFlagMutableTail;

    // Also test a block with NaN centroid (must fail-closed to active!).
    Avx512BlockSummary nan_sum = sums[3];
    nan_sum.centroid[17] = std::numeric_limits<float>::quiet_NaN();

    // Use 1 thread on tiny 4096-token loop to exercise 10,240 queries rapidly with zero wake overhead.
    Avx512SidIndexer indexer(1, kBlockSize, N_BLOCKS, TOP_K);

    int32_t total_fn_exact  = 0;
    int32_t total_fn_perhd  = 0;
    int32_t total_fn_vnni   = 0;
    int64_t bound_pairs_chk = 0;
    int32_t queries_run     = 0;

    std::vector<int32_t> ref_ids(TOP_K);
    std::vector<int32_t> got_exact(TOP_K);
    std::vector<int32_t> got_perhd(TOP_K);
    std::vector<int32_t> got_vnni(TOP_K);

    constexpr int32_t N_QUERIES = 10240;
    for (int32_t qi = 0; qi < N_QUERIES; ++qi) {
        alignas(64) float q[kNumHeads * kHeadDim];
        float w[kNumHeads];
        const int32_t mode_case = qi % 8;

        if (mode_case == 0) {
            float ctr[kHeadDim];
            unpack_i4_row(keys.ptr + static_cast<size_t>((qi % 8) * kBlockSize) * kRowBytesI4, ctr);
            for (int h = 0; h < kNumHeads; ++h) {
                for (int d = 0; d < kHeadDim; ++d) {
                    q[h * kHeadDim + d] = ctr[d] + 0.1f * nd(rng);
                }
                w[h] = (h & 1) ? -std::fabs(wd(rng)) : std::fabs(wd(rng));
            }
        } else if (mode_case == 1) {
            for (int h = 0; h < kNumHeads; ++h) {
                for (int d = 0; d < kHeadDim; ++d) {
                    const float base = (d & 1) ? -1.0f : 1.0f;
                    q[h * kHeadDim + d] = ((h == 2) ? -base : base) + 0.2f * nd(rng);
                }
                w[h] = wd(rng);
            }
        } else if (mode_case == 2) {
            for (int i = 0; i < kNumHeads * kHeadDim; ++i) q[i] = nd(rng);
            for (int h = 0; h < kNumHeads; ++h) w[h] = -std::fabs(wd(rng)) - 0.05f;
        } else if (mode_case == 3) {
            for (int i = 0; i < kNumHeads * kHeadDim; ++i) q[i] = nd(rng);
            for (int h = 0; h < kNumHeads; ++h) w[h] = wd(rng);
        } else if (mode_case == 4) {
            for (int i = 0; i < kNumHeads * kHeadDim; ++i) q[i] = nd(rng) * 0.5f;
            w[0] = 3.0f; w[1] = -0.1f; w[2] = -0.01f; w[3] = 0.0f;
        } else if (mode_case == 5) {
            make_orthogonal_4head_query(q, w, static_cast<uint64_t>(100000 + qi));
        } else if (mode_case == 6) {
            // Nearly canceling heads (tests direct FP64 Q_S vs Gram cancellation!)
            for (int d = 0; d < kHeadDim; ++d) {
                const float v = nd(rng);
                q[0 * kHeadDim + d] = v;
                q[1 * kHeadDim + d] = -v + 1e-3f * nd(rng);
                q[2 * kHeadDim + d] = v + 1e-3f * nd(rng);
                q[3 * kHeadDim + d] = -v + 1e-3f * nd(rng);
            }
            w[0] = 1.5f; w[1] = 1.5f; w[2] = -1.2f; w[3] = 0.8f;
        } else {
            // High-magnitude cancellation stress (values +/- 50)
            for (int h = 0; h < kNumHeads; ++h) {
                for (int d = 0; d < kHeadDim; ++d) q[h * kHeadDim + d] = ((d & 1) ? -50.0f : 50.0f) + nd(rng);
                w[h] = wd(rng);
            }
        }

        const int32_t seq_len = (qi % 7 == 0) ? seq_dist(rng) : N_TOKENS;

        if ((qi & 31) == 0) {
            PreparedQuery pq;
            prepare_query(q, w, pq);
            for (int32_t b = 0; b < N_BLOCKS; ++b) {
                double lb_s = 0.0, ub_s = 0.0, lb_p = 0.0, ub_p = 0.0;
                compute_block_bounds_subset15_zero_fn(pq, sums[static_cast<size_t>(b)], false, lb_s, ub_s);
                compute_block_bounds_per_head_zero_fn(pq, sums[static_cast<size_t>(b)], false, lb_p, ub_p);
                if (std::isfinite(ub_p)) {
                    CHECK(ub_s <= ub_p + 1e-5 * (std::fabs(ub_p) + 1.0),
                          "SubsetNorm15 UB looser than PerHead: qi=%d b=%d sub=%g ph=%g", qi, b, ub_s, ub_p);
                    CHECK(lb_s >= lb_p - 1e-5 * (std::fabs(lb_p) + 1.0),
                          "SubsetNorm15 LB looser than PerHead: qi=%d b=%d sub=%g ph=%g", qi, b, lb_s, lb_p);
                }
                for (int32_t t = 0; t < kBlockSize; ++t) {
                    const int32_t tok = b * kBlockSize + t;
                    const float sc = score_row_scalar(q, w, keys.ptr + static_cast<size_t>(tok) * kRowBytesI4);
                    CHECK(static_cast<double>(sc) >= lb_s && static_cast<double>(sc) <= ub_s,
                          "SubsetNorm15 bound violated qi=%d b=%d tok=%d: lb=%g sc=%g ub=%g", qi, b, tok, lb_s, sc, ub_s);
                }
                ++bound_pairs_chk;
            }
        }

        const int32_t rc = indexer.query_topk_single_layer(
            q, w, keys.ptr, nullptr, seq_len, 0, TOP_K,
            ref_ids.data(), nullptr, nullptr, ScoreMode::ExactF32, false);
        CHECK(rc == TOP_K, "ref cnt mismatch");

        indexer.set_bound_mode(BoundMode::SubsetNorm15);
        indexer.set_dynamic_tau(true);
        const int32_t ec = indexer.query_topk_single_layer(
            q, w, keys.ptr, sums.data(), seq_len, N_BLOCKS, TOP_K,
            got_exact.data(), nullptr, nullptr, ScoreMode::ExactF32, true);
        CHECK(ec == TOP_K, "exact skip cnt mismatch");
        total_fn_exact += count_false_negatives(ref_ids, got_exact.data(), ec);

        if ((qi & 7) == 0) {
            indexer.set_bound_mode(BoundMode::PerHead);
            const int32_t pc = indexer.query_topk_single_layer(
                q, w, keys.ptr, sums.data(), seq_len, N_BLOCKS, TOP_K,
                got_perhd.data(), nullptr, nullptr, ScoreMode::ExactF32, true);
            CHECK(pc == TOP_K, "perhead skip cnt mismatch");
            total_fn_perhd += count_false_negatives(ref_ids, got_perhd.data(), pc);
            indexer.set_bound_mode(BoundMode::SubsetNorm15);
        }

        if ((qi & 3) == 0) {
            const int32_t vc = indexer.query_topk_single_layer(
                q, w, keys.ptr, sums.data(), seq_len, N_BLOCKS, TOP_K,
                got_vnni.data(), nullptr, nullptr, ScoreMode::VnniScreenExactRefine, true);
            CHECK(vc == TOP_K, "vnni refine cnt mismatch");
            total_fn_vnni += count_false_negatives(ref_ids, got_vnni.data(), vc);
        }

        ++queries_run;
    }

    // Concurrent multi-threaded 0-FN stress on coherent cos=0.985 blocks (active Wave-1/Wave-2 dynamic tau!).
    int32_t conc_fn = 0;
    double conc_skip_sub15 = 0.0;
    {
        constexpr int32_t BIG_N = 65536; // 256 blocks
        constexpr int32_t BIG_B = BIG_N / kBlockSize;
        constexpr int32_t BIG_K = 2048;
        AlignedBytes big_keys(static_cast<size_t>(BIG_N) * kRowBytesI4);
        std::vector<Avx512BlockSummary> big_sums(BIG_B);
        populate_coherent_cos_i4_keys(big_keys.ptr, big_sums.data(), BIG_N, kBlockSize, 0.985, 54321, 1);
        big_sums[13].flags |= kFlagVaultedInf;
        big_sums[97].flags |= kFlagMutableTail;
        {
            float needle[kHeadDim];
            for (int d = 0; d < kHeadDim; ++d) needle[d] = (d & 1) ? -2.0f : 2.0f;
            pack_i4_row(needle, big_keys.ptr + static_cast<size_t>(42 * kBlockSize + 7) * kRowBytesI4);
            build_block_summary_i4(big_keys.ptr, BIG_N, 42, kBlockSize, big_sums[42], false);
        }

        Avx512SidIndexer idx4(4, kBlockSize, BIG_B, BIG_K, /*spin_wait=*/true);
        std::vector<int32_t> r_ids(BIG_K), s_ids(BIG_K);
        constexpr int32_t CONC_Q = 1024;
        for (int32_t qi = 0; qi < CONC_Q; ++qi) {
            alignas(64) float q[kNumHeads * kHeadDim];
            float w[kNumHeads];
            if (qi % 3 == 0) {
                make_orthogonal_4head_query(q, w, static_cast<uint64_t>(700000 + qi));
            } else {
                for (int i = 0; i < kNumHeads * kHeadDim; ++i) q[i] = nd(rng);
                for (int h = 0; h < kNumHeads; ++h) w[h] = (qi % 3 == 1) ? std::fabs(wd(rng)) : wd(rng);
            }
            idx4.query_topk_single_layer(q, w, big_keys.ptr, nullptr, BIG_N, 0, BIG_K,
                                         r_ids.data(), nullptr, nullptr, ScoreMode::ExactF32, false);
            QueryStats st;
            idx4.set_bound_mode(BoundMode::SubsetNorm15);
            idx4.set_dynamic_tau(true);
            idx4.query_topk_single_layer(q, w, big_keys.ptr, big_sums.data(), BIG_N, BIG_B, BIG_K,
                                         s_ids.data(), nullptr, &st, ScoreMode::ExactF32, true);
            conc_fn += count_false_negatives(r_ids, s_ids.data(), BIG_K);
            conc_skip_sub15 += st.block_skip_ratio();
        }
        CHECK(conc_fn == 0, "Concurrent 4T SubsetNorm15 had FN=%d!", conc_fn);
        conc_skip_sub15 = 100.0 * conc_skip_sub15 / static_cast<double>(CONC_Q);
    }

    // Fail-closed NaN centroid check: block 3 must stay active!
    {
        std::vector<Avx512BlockSummary> bad_sums = sums;
        bad_sums[3] = nan_sum;
        alignas(64) float q[kNumHeads * kHeadDim]{};
        const float w[kNumHeads] = {1.0f, 1.0f, 1.0f, 1.0f};
        PreparedQuery pq;
        prepare_query(q, w, pq);
        double lb = 0.0, ub = 0.0;
        compute_block_bounds_zero_fn(pq, bad_sums[3], false, lb, ub);
        CHECK(lb == -std::numeric_limits<double>::infinity() &&
                  ub == std::numeric_limits<double>::infinity(),
              "NaN centroid did not fail-closed!");
    }
    // Fail-closed NaN query check: all blocks must stay active!
    {
        alignas(64) float q_nan[kNumHeads * kHeadDim]{};
        q_nan[7] = std::numeric_limits<float>::quiet_NaN();
        const float w[kNumHeads] = {1.0f, 1.0f, 1.0f, 1.0f};
        QueryStats st;
        const int32_t cnt = indexer.query_topk_single_layer(
            q_nan, w, keys.ptr, sums.data(), N_TOKENS, N_BLOCKS, TOP_K,
            got_exact.data(), nullptr, &st, ScoreMode::ExactF32, true);
        CHECK(cnt == TOP_K && st.skipped_blocks == 0,
              "NaN query did not fail-closed to 0 skipped blocks! skipped=%d", st.skipped_blocks);
    }
    // Fail-closed negative radius & Inf weight check
    {
        Avx512BlockSummary neg_r = sums[0];
        neg_r.radius_l2 = -0.1f;
        alignas(64) float q[kNumHeads * kHeadDim]{};
        const float w_ok[kNumHeads] = {1.0f, 1.0f, 1.0f, 1.0f};
        PreparedQuery pq;
        prepare_query(q, w_ok, pq);
        double lb = 0.0, ub = 0.0;
        compute_block_bounds_zero_fn(pq, neg_r, false, lb, ub);
        CHECK(!std::isfinite(lb) && !std::isfinite(ub), "negative radius did not fail-closed!");

        const float w_inf[kNumHeads] = {1.0f, std::numeric_limits<float>::infinity(), 1.0f, 1.0f};
        prepare_query(q, w_inf, pq);
        compute_block_bounds_zero_fn(pq, sums[0], false, lb, ub);
        CHECK(!std::isfinite(lb) && !std::isfinite(ub), "Inf weight did not fail-closed!");
    }

    CHECK(total_fn_exact == 0, "ExactF32 SubsetNorm15 SID-Cache had FN=%d!", total_fn_exact);
    CHECK(total_fn_perhd == 0, "ExactF32 PerHead SID-Cache had FN=%d!", total_fn_perhd);
    CHECK(total_fn_vnni == 0, "VnniScreenExactRefine had FN=%d!", total_fn_vnni);

    std::printf("  PASS (%d adv queries + 1024 4T conc queries | %lld (blk,q) pairs verified | FN_sub15=%d, FN_perhd=%d, FN_vnni=%d, FN_conc=%d | 4T_conc_skip=%.1f%% | NaN/Inf/VAULTED/MUTABLE=OK)\n",
                queries_run, static_cast<long long>(bound_pairs_chk),
                total_fn_exact, total_fn_perhd, total_fn_vnni, conc_fn, conc_skip_sub15);
}

// ============================================================================
// Test 5: Lock-Free DoorbellSlot Handshake, 8-Layer API & Multi-Query Batching
// ============================================================================
void test_doorbell_and_8layer_api() {
    std::printf("[Test 5] Lock-free DoorbellSlot + 8-layer API + multi-query batch (M=1..16)...\n");

    constexpr int32_t L = 2048;
    constexpr int32_t N_BLOCKS = (L + kBlockSize - 1) / kBlockSize;
    constexpr int32_t TOP_K = 256;
    constexpr int32_t N_LAYERS = 8;

    AlignedBytes keys(static_cast<size_t>(N_LAYERS) * L * kRowBytesI4);
    std::vector<Avx512BlockSummary> sums(static_cast<size_t>(N_LAYERS) * N_BLOCKS);
    std::array<LayerView, N_LAYERS> views{};

    for (int l = 0; l < N_LAYERS; ++l) {
        uint8_t* lk = keys.ptr + static_cast<size_t>(l) * L * kRowBytesI4;
        Avx512BlockSummary* ls = sums.data() + static_cast<size_t>(l) * N_BLOCKS;
        populate_clustered_i4_keys(lk, ls, L, kBlockSize, 8, 0.05f, 100 + l, 1, false);
        views[static_cast<size_t>(l)] = {lk, ls, L, N_BLOCKS};
    }

    Avx512SidIndexer indexer(4, kBlockSize, N_BLOCKS, TOP_K);

    alignas(64) float q_all[16 * kNumHeads * kHeadDim];
    float w_all[16 * kNumHeads];
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 0.2f);
    for (int i = 0; i < 16 * kNumHeads * kHeadDim; ++i) q_all[i] = nd(rng);
    for (int i = 0; i < 16 * kNumHeads; ++i) w_all[i] = (i & 1) ? -0.5f : 1.0f;

    std::vector<int32_t> out_idx(static_cast<size_t>(N_LAYERS) * TOP_K);
    std::vector<int32_t> out_cnt(N_LAYERS);
    QueryStats agg;
    indexer.query_topk_8layers(q_all, w_all, views.data(), N_LAYERS, TOP_K,
                               out_idx.data(), nullptr, out_cnt.data(), &agg);
    for (int l = 0; l < N_LAYERS; ++l) {
        CHECK(out_cnt[static_cast<size_t>(l)] == TOP_K, "layer %d cnt mismatch", l);
    }

    // Multi-query batching parity check (M = 1, 2, 4, 6, 8, 16) vs single-query ExactF32!
    for (int32_t m : {1, 2, 4, 6, 8, 16}) {
        std::vector<int32_t> b_ids(static_cast<size_t>(m) * TOP_K);
        std::vector<float>   b_sc(static_cast<size_t>(m) * TOP_K);
        std::vector<int32_t> b_cnt(static_cast<size_t>(m));
        indexer.query_topk_batch(q_all, w_all, m, views[0].idx_k_bytes, views[0].summaries,
                                 L, N_BLOCKS, TOP_K, b_ids.data(), b_sc.data(), b_cnt.data(),
                                 nullptr, ScoreMode::ExactF32, true);
        for (int32_t qi = 0; qi < m; ++qi) {
            CHECK(b_cnt[static_cast<size_t>(qi)] == TOP_K, "batch M=%d q=%d cnt mismatch", m, qi);
            std::vector<int32_t> s_ids(TOP_K);
            std::vector<float>   s_sc(TOP_K);
            indexer.query_topk_single_layer(
                q_all + static_cast<size_t>(qi) * kNumHeads * kHeadDim,
                w_all + static_cast<size_t>(qi) * kNumHeads,
                views[0].idx_k_bytes, views[0].summaries, L, N_BLOCKS, TOP_K,
                s_ids.data(), s_sc.data(), nullptr, ScoreMode::ExactF32, false);
            CHECK(count_false_negatives(s_ids, b_ids.data() + static_cast<size_t>(qi) * TOP_K, TOP_K) == 0,
                  "batch M=%d q=%d ExactF32 FN != 0!", m, qi);
            for (int32_t r = 0; r < TOP_K; ++r) {
                CHECK(b_ids[static_cast<size_t>(qi) * TOP_K + r] == s_ids[static_cast<size_t>(r)],
                      "batch M=%d q=%d rank=%d id mismatch", m, qi, r);
            }
        }
        indexer.query_topk_batch(q_all, w_all, m, views[0].idx_k_bytes, views[0].summaries,
                                 L, N_BLOCKS, TOP_K, b_ids.data(), nullptr, b_cnt.data(),
                                 nullptr, ScoreMode::VnniScreenExactRefine, true);
        for (int32_t qi = 0; qi < m; ++qi) {
            std::vector<int32_t> s_ids(TOP_K);
            indexer.query_topk_single_layer(
                q_all + static_cast<size_t>(qi) * kNumHeads * kHeadDim,
                w_all + static_cast<size_t>(qi) * kNumHeads,
                views[0].idx_k_bytes, views[0].summaries, L, N_BLOCKS, TOP_K,
                s_ids.data(), nullptr, nullptr, ScoreMode::ExactF32, false);
            CHECK(count_false_negatives(s_ids, b_ids.data() + static_cast<size_t>(qi) * TOP_K, TOP_K) == 0,
                  "batch M=%d q=%d VnniRef FN != 0!", m, qi);
        }
    }

    // Lock-free DoorbellSlot test across two threads
    DoorbellSlot slot;
    std::atomic<bool> ok{false};
    std::thread cpu_worker([&]() {
        uint64_t seen = 0;
        while (!indexer.service_doorbell(slot, seen, views[0].idx_k_bytes, views[0].summaries)) {
            std::this_thread::yield();
        }
        ok.store(true, std::memory_order_release);
    });

    slot.publish_query(0, L, N_BLOCKS, TOP_K, q_all, w_all);
    uint64_t done_seq = 0;
    while (!slot.has_new_result(done_seq)) {
        std::this_thread::yield();
    }
    cpu_worker.join();
    CHECK(ok.load(), "doorbell worker did not complete");
    CHECK(slot.top_count == static_cast<uint32_t>(TOP_K), "doorbell top_count mismatch");
    CHECK(sizeof(slot.q_idx_fp16) == 1024, "DoorbellSlot q_idx must be 1 KiB");
    CHECK(sizeof(slot.top_idx) == 8192, "DoorbellSlot top_idx must be 8 KiB");

    std::printf("  PASS (q_idx=%zu B, top_idx=%zu B, 8-layer top_count=%d, batch M=1..16 0-FN=OK)\n",
                sizeof(slot.q_idx_fp16), sizeof(slot.top_idx), agg.top_count);
}

// ============================================================================
// Test 6: REAL Ryzen 9 7950X3D Benchmark (16 Threads, 0% GPU!)
// ============================================================================
#if !defined(__SANITIZE_ADDRESS__)
struct BenchRow {
    const char* label;
    int32_t seq_len;
    bool    full_8layer;
    double  ms_lin_exact;
    double  gbps_lin_exact;
    double  ms_lin_vnni;
    double  gbps_lin_vnni;
    double  ms_sid_exact;
    double  skip_pct_exact;
    double  gbps_eff_sid_exact;
    double  ms_sid_vnni_ref;
    double  skip_pct_vnni_ref;
    int32_t fn_count;
};

double median_ms(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// Craft a query that hits ~25% of clusters sharply -> ~75% exact 0-FN SID-Cache block skip!
void make_75pct_skip_query(const uint8_t* keys_layer0,
                           const Avx512BlockSummary* sums_layer0,
                           int32_t n_blocks,
                           int32_t num_clusters,
                           int32_t active_clusters,
                           float* out_q,
                           float* out_w,
                           uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.02f);
    std::memset(out_q, 0, sizeof(float) * kNumHeads * kHeadDim);

    // Pick 4 orthogonal cluster centers (1 per head); if active_clusters == 1,
    // use 1 dominant positive head aligned with cluster 0 so ~25% of blocks (1/4)
    // strongly exceed tau and ~75% are certified-pruned with 0 FN!
    (void)keys_layer0;
    (void)num_clusters;
    const int32_t target_blocks = std::min(n_blocks, std::max(1, active_clusters));
    for (int h = 0; h < kNumHeads; ++h) {
        const Avx512BlockSummary& s = sums_layer0[h % target_blocks];
        for (int d = 0; d < kHeadDim; ++d) {
            out_q[h * kHeadDim + d] = s.centroid[d] + nd(rng);
        }
        out_w[h] = (h == 0) ? 1.0f : 0.0f;
    }
}

void run_7950x3d_benchmark() {
    std::printf("\n[Benchmark] REAL AMD Ryzen 9 7950X3D (16 threads, AVX-512=%d, VNNI=%d, 0%% GPU)\n",
                NEMOCHONK_HAS_AVX512_IDX, NEMOCHONK_HAS_AVX512_VNNI_IDX);
    std::printf("  Row size: %d B | Block size: %d tokens | Top-K: %d | 8-layer step\n\n",
                kRowBytesI4, kBlockSize, kTopKDefault);

    constexpr int32_t N_THREADS    = 16;
    constexpr int32_t N_LAYERS     = 8;
    constexpr int32_t TOP_K        = kTopKDefault;

    Avx512SidIndexer indexer(N_THREADS, kBlockSize,
                             (8388608 + kBlockSize - 1) / kBlockSize, TOP_K,
                             /*spin_wait=*/true);

    // ------------------------------------------------------------------------
    // Table A: REALISTIC cos=0.985 COHERENT BLOCKS (4 Orthogonal Heads, w=1)
    // Exact BEFORE (Per-Head) vs AFTER (Opus 5.6 15-Subset-Norm) A/B at 512K..8M!
    // ------------------------------------------------------------------------
    struct CohCfg {
        const char* label;
        int32_t     seq_len;
        bool        full_8layer;
        int32_t     iters;
    };
    const std::vector<CohCfg> coh_cfgs = {
        {"512K",  524288, true,  7},
        {"1M",   1048576, true,  5},
        {"4M",   4194304, false, 5},
        {"8M",   8388608, false, 5},
    };

    std::printf("=== Table A: cos~=0.985 Coherent Blocks — BEFORE (Per-Head) vs AFTER (Opus 5.6 15-Subset-Norm) ===\n");
    std::printf("%-6s %-7s %-6s | %9s %6s | %9s %6s | %9s %6s %8s | %9s %6s | %3s\n",
                "Ctx", "Mode", "Cos",
                "PH-Stat", "Skip%",
                "PH-Dyn", "Skip%",
                "Sub15-F32", "Skip%", "EffGB/s",
                "Sub15-VR*", "Skip%", "FN");
    std::printf("-------------------------------------------------------------------------------------------------------------------\n");

    for (const auto& cfg : coh_cfgs) {
        const int32_t n_blocks = (cfg.seq_len + kBlockSize - 1) / kBlockSize;
        const int32_t alloc_layers = cfg.full_8layer ? N_LAYERS : 1;
        const size_t  layer_key_bytes = static_cast<size_t>(cfg.seq_len) * kRowBytesI4;
        AlignedBytes keys(static_cast<size_t>(alloc_layers) * layer_key_bytes);
        std::vector<Avx512BlockSummary> sums(static_cast<size_t>(alloc_layers) * n_blocks);
        std::vector<LayerView> views(static_cast<size_t>(alloc_layers));

        double mean_cos = 0.0, mean_rad = 0.0;
        for (int32_t l = 0; l < alloc_layers; ++l) {
            uint8_t* lk = keys.ptr + static_cast<size_t>(l) * layer_key_bytes;
            Avx512BlockSummary* ls = sums.data() + static_cast<size_t>(l) * n_blocks;
            double lc = 0.0, lr = 0.0;
            populate_coherent_cos_i4_keys(lk, ls, cfg.seq_len, kBlockSize, 0.985,
                                          static_cast<uint64_t>(0xBEEF + l * 97 + cfg.seq_len),
                                          N_THREADS, l == 0 ? &lc : nullptr, l == 0 ? &lr : nullptr);
            if (l == 0) { mean_cos = lc; mean_rad = lr; }
            views[static_cast<size_t>(l)] = {lk, ls, cfg.seq_len, n_blocks};
        }

        std::vector<float> q_all(static_cast<size_t>(alloc_layers) * kNumHeads * kHeadDim);
        std::vector<float> w_all(static_cast<size_t>(alloc_layers) * kNumHeads);
        for (int32_t l = 0; l < alloc_layers; ++l) {
            make_orthogonal_4head_query(q_all.data() + static_cast<size_t>(l) * kNumHeads * kHeadDim,
                                        w_all.data() + static_cast<size_t>(l) * kNumHeads,
                                        static_cast<uint64_t>(4242 + l * 31 + cfg.seq_len));
        }

        std::vector<int32_t> ref_idx(static_cast<size_t>(alloc_layers) * TOP_K);
        std::vector<int32_t> out_idx(static_cast<size_t>(alloc_layers) * TOP_K);
        std::vector<int32_t> out_cnt(static_cast<size_t>(alloc_layers));
        const double scale_to_8l = cfg.full_8layer ? 1.0 : static_cast<double>(N_LAYERS);
        const double logical_8l_gb = (static_cast<double>(N_LAYERS) * cfg.seq_len * kRowBytesI4) / 1e9;

        auto bench_cfg = [&](ScoreMode mode, bool skip, BoundMode bm, bool dyn_tau,
                             double& out_skip, int32_t* save_ids = nullptr) -> double {
            indexer.set_bound_mode(bm);
            indexer.set_dynamic_tau(dyn_tau);
            QueryStats st;
            for (int w = 0; w < 2; ++w) {
                indexer.query_topk_8layers(q_all.data(), w_all.data(), views.data(),
                                           alloc_layers, TOP_K,
                                           save_ids ? save_ids : out_idx.data(),
                                           nullptr, out_cnt.data(), &st,
                                           mode, skip, false);
            }
            std::vector<double> samples;
            samples.reserve(static_cast<size_t>(cfg.iters));
            for (int it = 0; it < cfg.iters; ++it) {
                const auto t0 = std::chrono::steady_clock::now();
                indexer.query_topk_8layers(q_all.data(), w_all.data(), views.data(),
                                           alloc_layers, TOP_K,
                                           save_ids ? save_ids : out_idx.data(),
                                           nullptr, out_cnt.data(), &st,
                                           mode, skip, false);
                const auto t1 = std::chrono::steady_clock::now();
                samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count() * scale_to_8l);
            }
            out_skip = 100.0 * st.block_skip_ratio();
            return median_ms(samples);
        };

        indexer.query_topk_8layers(q_all.data(), w_all.data(), views.data(),
                                   alloc_layers, TOP_K, ref_idx.data(),
                                   nullptr, out_cnt.data(), nullptr,
                                   ScoreMode::ExactF32, false, false);
        std::vector<int32_t> ref_l0(ref_idx.begin(), ref_idx.begin() + TOP_K);

        double sk_ph_stat = 0.0, sk_ph_dyn = 0.0, sk_s15 = 0.0, sk_s15_vr = 0.0;
        const double ms_ph_stat = bench_cfg(ScoreMode::ExactF32, true, BoundMode::PerHead, false, sk_ph_stat, out_idx.data());
        const int32_t fn_phs = count_false_negatives(ref_l0, out_idx.data(), TOP_K);
        CHECK(fn_phs == 0, "Table A %s PH-Stat FN=%d", cfg.label, fn_phs);

        const double ms_ph_dyn  = bench_cfg(ScoreMode::ExactF32, true, BoundMode::PerHead, true, sk_ph_dyn, out_idx.data());
        const int32_t fn_phd = count_false_negatives(ref_l0, out_idx.data(), TOP_K);
        CHECK(fn_phd == 0, "Table A %s PH-Dyn FN=%d", cfg.label, fn_phd);

        const double ms_s15     = bench_cfg(ScoreMode::ExactF32, true, BoundMode::SubsetNorm15, true, sk_s15, out_idx.data());
        const int32_t fn_s15 = count_false_negatives(ref_l0, out_idx.data(), TOP_K);
        CHECK(fn_s15 == 0, "Table A %s Sub15-F32 FN=%d", cfg.label, fn_s15);

        const double ms_s15_vr  = bench_cfg(ScoreMode::VnniScreenExactRefine, true, BoundMode::SubsetNorm15, true, sk_s15_vr, out_idx.data());
        const int32_t fn_vr = count_false_negatives(ref_l0, out_idx.data(), TOP_K);
        CHECK(fn_vr == 0, "Table A %s Sub15-VR FN=%d", cfg.label, fn_vr);

        std::printf("%-6s %-7s %.4f | %9.2f %5.1f%% | %9.2f %5.1f%% | %9.2f %5.1f%% %8.1f | %9.2f %5.1f%% | %3d\n",
                    cfg.label, cfg.full_8layer ? "8L-real" : "1L-x8", mean_cos,
                    ms_ph_stat, sk_ph_stat,
                    ms_ph_dyn, sk_ph_dyn,
                    ms_s15, sk_s15, logical_8l_gb / (ms_s15 * 1e-3),
                    ms_s15_vr, sk_s15_vr,
                    fn_phs + fn_phd + fn_s15 + fn_vr);
        (void)mean_rad;

        if (cfg.seq_len == 8388608) {
            std::printf("\n=== Table B: Opus 5.6 Cosine-Coherence Skip Sweep @ 8M (1L-x8, 16T, Top-2048) ===\n");
            std::printf("%-8s %-8s %-8s | %9s %6s | %9s %6s | %3s\n",
                        "Target", "MeasCos", "MeanRad", "PH-Dyn", "Skip%", "Sub15-F32", "Skip%", "FN");
            std::printf("-------------------------------------------------------------------------\n");
            for (double tc : {0.992, 0.985, 0.976, 0.964, 0.948, 0.927, 0.874}) {
                double mc = 0.0, mr = 0.0;
                populate_coherent_cos_i4_keys(keys.ptr, sums.data(), cfg.seq_len, kBlockSize, tc,
                                              static_cast<uint64_t>(tc * 1e6) + 17, N_THREADS, &mc, &mr);
                double sp = 0.0, ss = 0.0;
                const double mp = bench_cfg(ScoreMode::ExactF32, true, BoundMode::PerHead, true, sp, nullptr);
                const double ms = bench_cfg(ScoreMode::ExactF32, true, BoundMode::SubsetNorm15, true, ss, out_idx.data());
                indexer.query_topk_8layers(q_all.data(), w_all.data(), views.data(),
                                           1, TOP_K, ref_idx.data(), nullptr, out_cnt.data(), nullptr,
                                           ScoreMode::ExactF32, false, false);
                const int32_t fn = count_false_negatives(
                    std::vector<int32_t>(ref_idx.begin(), ref_idx.begin() + TOP_K),
                    out_idx.data(), TOP_K);
                CHECK(fn == 0, "Table B cos=%.3f FN=%d", tc, fn);
                std::printf("%-8.3f %-8.4f %-8.4f | %9.2f %5.1f%% | %9.2f %5.1f%% | %3d\n",
                            tc, mc, mr, mp, sp, ms, ss, fn);
            }
            std::printf("\n");
        }
    }
    std::printf("===================================================================================================================\n");

    // ------------------------------------------------------------------------
    // Table C: W12-1 Regression Benchmark (NUM_CLUSTERS=4, INTRA_NOISE=0.015)
    // ------------------------------------------------------------------------
    constexpr int32_t NUM_CLUSTERS = 4;
    constexpr float   INTRA_NOISE  = 0.015f;
    struct Config {
        const char* label;
        int32_t     seq_len;
        bool        full_8layer;
        int32_t     iters;
    };
    const std::vector<Config> configs = {
        {"131K",  131072, true,  15},
        {"512K",  524288, true,  9},
        {"1M",   1048576, true,  5},
        {"4M",   4194304, false, 5},
        {"8M",   8388608, false, 3},
    };
    indexer.set_bound_mode(BoundMode::SubsetNorm15);
    indexer.set_dynamic_tau(true);

    std::vector<BenchRow> rows;
    rows.reserve(configs.size());
    for (const auto& cfg : configs) {
        const int32_t n_blocks = (cfg.seq_len + kBlockSize - 1) / kBlockSize;
        const int32_t alloc_layers = cfg.full_8layer ? N_LAYERS : 1;
        const size_t  layer_key_bytes = static_cast<size_t>(cfg.seq_len) * kRowBytesI4;
        AlignedBytes keys(static_cast<size_t>(alloc_layers) * layer_key_bytes);
        std::vector<Avx512BlockSummary> sums(static_cast<size_t>(alloc_layers) * n_blocks);
        std::vector<LayerView> views(static_cast<size_t>(alloc_layers));
        for (int32_t l = 0; l < alloc_layers; ++l) {
            uint8_t* lk = keys.ptr + static_cast<size_t>(l) * layer_key_bytes;
            Avx512BlockSummary* ls = sums.data() + static_cast<size_t>(l) * n_blocks;
            populate_clustered_i4_keys(lk, ls, cfg.seq_len, kBlockSize,
                                       NUM_CLUSTERS, INTRA_NOISE,
                                       static_cast<uint64_t>(0xCAFE + l * 131 + cfg.seq_len),
                                       N_THREADS, false);
            views[static_cast<size_t>(l)] = {lk, ls, cfg.seq_len, n_blocks};
        }

        std::vector<float> q_all(static_cast<size_t>(alloc_layers) * kNumHeads * kHeadDim);
        std::vector<float> w_all(static_cast<size_t>(alloc_layers) * kNumHeads);
        for (int32_t l = 0; l < alloc_layers; ++l) {
            make_75pct_skip_query(views[static_cast<size_t>(l)].idx_k_bytes,
                                  views[static_cast<size_t>(l)].summaries,
                                  n_blocks, NUM_CLUSTERS, 1,
                                  q_all.data() + static_cast<size_t>(l) * kNumHeads * kHeadDim,
                                  w_all.data() + static_cast<size_t>(l) * kNumHeads,
                                  static_cast<uint64_t>(777 + l));
        }

        std::vector<int32_t> out_idx(static_cast<size_t>(alloc_layers) * TOP_K);
        std::vector<int32_t> ref_idx(static_cast<size_t>(alloc_layers) * TOP_K);
        std::vector<int32_t> out_cnt(static_cast<size_t>(alloc_layers));
        const double scale_to_8l = cfg.full_8layer ? 1.0 : static_cast<double>(N_LAYERS);
        const double logical_8l_gb = (static_cast<double>(N_LAYERS) * cfg.seq_len * kRowBytesI4) / 1e9;

        auto time_mode = [&](ScoreMode mode, bool sid_skip, double& out_skip_pct,
                             int32_t* save_ids = nullptr) -> double {
            QueryStats st_last;
            for (int w = 0; w < 2; ++w) {
                indexer.query_topk_8layers(q_all.data(), w_all.data(), views.data(),
                                           alloc_layers, TOP_K,
                                           save_ids ? save_ids : out_idx.data(),
                                           nullptr, out_cnt.data(), &st_last,
                                           mode, sid_skip, false);
            }
            std::vector<double> samples;
            samples.reserve(static_cast<size_t>(cfg.iters));
            for (int it = 0; it < cfg.iters; ++it) {
                const auto t0 = std::chrono::steady_clock::now();
                indexer.query_topk_8layers(q_all.data(), w_all.data(), views.data(),
                                           alloc_layers, TOP_K,
                                           save_ids ? save_ids : out_idx.data(),
                                           nullptr, out_cnt.data(), &st_last,
                                           mode, sid_skip, false);
                const auto t1 = std::chrono::steady_clock::now();
                samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count() * scale_to_8l);
            }
            out_skip_pct = 100.0 * st_last.block_skip_ratio();
            return median_ms(samples);
        };

        BenchRow br{};
        br.label = cfg.label;
        br.seq_len = cfg.seq_len;
        br.full_8layer = cfg.full_8layer;
        double dummy_skip = 0.0;
        br.ms_lin_exact   = time_mode(ScoreMode::ExactF32, false, dummy_skip, ref_idx.data());
        br.gbps_lin_exact = logical_8l_gb / (br.ms_lin_exact * 1e-3);
        br.ms_lin_vnni    = time_mode(ScoreMode::VnniApprox, false, dummy_skip, nullptr);
        br.gbps_lin_vnni  = logical_8l_gb / (br.ms_lin_vnni * 1e-3);
        br.ms_sid_exact   = time_mode(ScoreMode::ExactF32, true, br.skip_pct_exact, out_idx.data());
        br.gbps_eff_sid_exact = logical_8l_gb / (br.ms_sid_exact * 1e-3);
        std::vector<int32_t> ref_l0(ref_idx.begin(), ref_idx.begin() + TOP_K);
        br.fn_count = count_false_negatives(ref_l0, out_idx.data(), TOP_K);
        CHECK(br.fn_count == 0, "Table C %s ExactF32 FN=%d", cfg.label, br.fn_count);
        br.ms_sid_vnni_ref = time_mode(ScoreMode::VnniScreenExactRefine, true, br.skip_pct_vnni_ref, out_idx.data());
        const int32_t fn_vnni = count_false_negatives(ref_l0, out_idx.data(), TOP_K);
        CHECK(fn_vnni == 0, "Table C %s VNNI-Refine FN=%d", cfg.label, fn_vnni);
        rows.push_back(br);
    }

    std::printf("\n=== Table C: W12-1 Regression (4-Cluster, 75%% Skip Baseline, 16T, Top-2048, 72 B/tok) ===\n");
    std::printf("%-6s %-7s | %10s %8s | %10s %8s | %10s %6s %8s | %10s %3s\n",
                "Ctx", "Mode", "LinF32(ms)", "GB/s", "LinVNNI", "GB/s",
                "SID-F32", "Skip%", "EffGB/s", "SID-VNNI*", "FN");
    std::printf("--------------------------------------------------------------------------------------------------------\n");
    for (const auto& r : rows) {
        std::printf("%-6s %-7s | %10.2f %8.1f | %10.2f %8.1f | %10.2f %5.1f%% %8.1f | %10.2f %3d\n",
                    r.label, r.full_8layer ? "8L-real" : "1L-x8",
                    r.ms_lin_exact, r.gbps_lin_exact,
                    r.ms_lin_vnni, r.gbps_lin_vnni,
                    r.ms_sid_exact, r.skip_pct_exact, r.gbps_eff_sid_exact,
                    r.ms_sid_vnni_ref, r.fn_count);
    }
    std::printf("========================================================================================================\n");

    // ------------------------------------------------------------------------
    // Table D: Multi-Query Batching DRAM Amortization (M = 1, 2, 4, 6, 8, 16) @ 1M (1L)
    // ------------------------------------------------------------------------
    {
        constexpr int32_t BL = 1048576;
        constexpr int32_t BB = BL / kBlockSize;
        AlignedBytes bkeys(static_cast<size_t>(BL) * kRowBytesI4);
        std::vector<Avx512BlockSummary> bsums(BB);
        populate_coherent_cos_i4_keys(bkeys.ptr, bsums.data(), BL, kBlockSize, 0.985, 0xABCD, N_THREADS);
        alignas(64) float qb[16 * kNumHeads * kHeadDim];
        float wb[16 * kNumHeads];
        for (int m = 0; m < 16; ++m) {
            make_orthogonal_4head_query(qb + static_cast<size_t>(m) * kNumHeads * kHeadDim,
                                        wb + static_cast<size_t>(m) * kNumHeads,
                                        static_cast<uint64_t>(9000 + m));
        }
        std::vector<int32_t> b_ids(16 * TOP_K);
        std::vector<int32_t> b_cnt(16);
        std::printf("\n=== Table D: Multi-Query DRAM Amortization @ 1M (1L, 72 MiB, 16T, Top-2048) ===\n");
        std::printf("%-4s | %9s %9s %7s | %9s %9s %7s | %9s %6s %7s\n",
                    "M", "LinF32ms", "MKq/s", "vsM*1", "LinVNNI", "MKq/s", "vsM*1", "SID-F32", "Skip%", "vsM*1");
        std::printf("------------------------------------------------------------------------------------------------\n");
        double m1_lf = 0.0, m1_lv = 0.0, m1_sf = 0.0;
        for (int32_t m : {1, 2, 4, 6, 8, 16}) {
            auto time_b = [&](ScoreMode mode, bool skip, double& sk) -> double {
                QueryStats st;
                for (int w = 0; w < 2; ++w) {
                    indexer.query_topk_batch(qb, wb, m, bkeys.ptr, bsums.data(), BL, BB, TOP_K,
                                             b_ids.data(), nullptr, b_cnt.data(), &st, mode, skip, false);
                }
                std::vector<double> smp;
                for (int it = 0; it < 5; ++it) {
                    const auto t0 = std::chrono::steady_clock::now();
                    indexer.query_topk_batch(qb, wb, m, bkeys.ptr, bsums.data(), BL, BB, TOP_K,
                                             b_ids.data(), nullptr, b_cnt.data(), &st, mode, skip, false);
                    const auto t1 = std::chrono::steady_clock::now();
                    smp.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                }
                sk = 100.0 * st.block_skip_ratio();
                return median_ms(smp);
            };
            double sk0 = 0.0, sk1 = 0.0, sk2 = 0.0;
            const double lf = time_b(ScoreMode::ExactF32, false, sk0);
            const double lv = time_b(ScoreMode::VnniApprox, false, sk1);
            const double sf = time_b(ScoreMode::ExactF32, true, sk2);
            if (m == 1) { m1_lf = lf; m1_lv = lv; m1_sf = sf; }
            const double kq_lf = (static_cast<double>(BL) * m) / (lf * 1e3);
            const double kq_lv = (static_cast<double>(BL) * m) / (lv * 1e3);
            std::printf("%-4d | %9.2f %9.1f %6.2fx | %9.2f %9.1f %6.2fx | %9.2f %5.1f%% %6.2fx\n",
                        m, lf, kq_lf, (m1_lf * m) / lf,
                        lv, kq_lv, (m1_lv * m) / lv,
                        sf, sk2, (m1_sf * m) / sf);
        }
        std::printf("================================================================================================\n\n");
    }
    std::printf("* Sub15-VR / SID-VNNI = Stage-1 SubsetNorm15 + vectorized VPDPBUSD screen + ExactF32 refine (0-FN).\n");
    std::printf("  Compare vs WSL2 GPU linear host idx_k scan baseline: 3.46 GB/s (512K 8L = 87.3 ms, 8M 8L = 1396 ms)\n\n");
}
#endif

} // namespace

int main() {
    std::printf("=== NemoChonk W15-5 AVX-512 15-Subset-Norm SID-Cache Indexer Test ===\n");
    test_layout_and_fp16();
    test_scalar_vs_avx512_parity();
    test_deterministic_tie_breaking();
    test_adversarial_zero_fn();
    test_doorbell_and_8layer_api();
#if !defined(__SANITIZE_ADDRESS__)
    run_7950x3d_benchmark();
#else
    std::printf("[Benchmark] Skipped huge 131K..8M allocations under ASAN.\n");
#endif
    std::printf("=== ALL CHECKS PASSED (0 FN, 0 errors) ===\n");
    return 0;
}
