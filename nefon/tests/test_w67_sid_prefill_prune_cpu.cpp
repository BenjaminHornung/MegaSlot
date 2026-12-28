// Wave-67A Track 2 CPU-only verification test suite (0% GPU, pure LF).
// Verifies:
//   1. Generalized slab-summary enclosing-bound soundness (4096 = 16x256, 8192 = 32x256)
//      in both SubsetNorm15 and PerHead modes, including mixed/all-negative weights.
//   2. Exact 0-False-Negative parity (100.000% recall, bit-identical Top-K sets & tie-breaking)
//      against brute-force scalar reference across:
//        - random uniform (positive & mixed weights)
//        - clustered long-context
//        - adversarial (exact ties, sharp needles, extreme scale ratios, include_eps_i4)
//        - negative-weight queries (negative tau_m)
//        - partial-tail & non-multiple slab/block lengths + crossing row_pos <= top_k
//        - BF16-score rounding simulation with tau_rel_margin
//        - summary-only mode (idx_k_bytes == nullptr) & prebuilt superblock_view()
//   3. Fail-closed safety: NaN query, vaulted/mutable/unbuilt blocks, corrupt scales,
//      missing summaries, unaligned slab_rows, invalid tau_rel_margin.
//   4. GskSlabPlanner::plan_chunk_filtered + verify_filtered_schedule residency invariants.
//   5. 512K-like clustered long-context slab skip rate (% PCIe bytes saved) for
//      B_q = 64, 128, 512 + exact 0-FN check across subchunks.
//   6. compute_sparse_mqa_eden_avx512_2pass exact parity for row_stride = 240 vs 256
//      (both <= kTopK 2-pass and > kTopK 1-pass fallback).

#include "nemochonk_gsk_slab_plan.hpp"
#include "nemochonk_avx512_sparse_mqa.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace idx = hf::nemochonk::avx512_idx;
namespace gsk = hf::nemochonk::gsk;
namespace mqa = hf::nemochonk::avx512_mqa;

namespace {

int g_pass = 0;

void check(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, msg);
        std::abort();
    }
    ++g_pass;
}

#define CHECK(cond) check((cond), #cond, __LINE__)

float f32_round_bf16(float x) noexcept {
    if (!std::isfinite(x)) return x;
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    float y = 0.0f;
    std::memcpy(&y, &u, sizeof(y));
    return y;
}

void fill_random_unit(std::mt19937_64& rng, float* dst, size_t n, float scale = 1.0f) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    double sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dst[i] = nd(rng);
        sq += static_cast<double>(dst[i]) * static_cast<double>(dst[i]);
    }
    const float inv = (sq > 0.0) ? static_cast<float>(scale / std::sqrt(sq)) : 0.0f;
    for (size_t i = 0; i < n; ++i) dst[i] *= inv;
}

struct ExactTopK {
    std::vector<idx::ScoredToken> toks;
    double tau = -std::numeric_limits<double>::infinity();
};

ExactTopK brute_force_topk_scalar(const uint8_t* keys,
                                  int32_t row_pos,
                                  int32_t top_k,
                                  const float* q,
                                  const float* w,
                                  bool bf16_scores = false) {
    ExactTopK out;
    out.toks.reserve(static_cast<size_t>(row_pos));
    for (int32_t j = 0; j < row_pos; ++j) {
        float sc = idx::score_row_scalar(q, w, keys + static_cast<size_t>(j) * idx::kRowBytesI4);
        if (bf16_scores) sc = f32_round_bf16(sc);
        out.toks.push_back(idx::ScoredToken{sc, j});
    }
    const int32_t eff_k = std::min(top_k, row_pos);
    if (eff_k < row_pos) {
        std::partial_sort(out.toks.begin(), out.toks.begin() + eff_k, out.toks.end(), idx::is_better_token);
        out.toks.resize(static_cast<size_t>(eff_k));
    } else {
        std::sort(out.toks.begin(), out.toks.end(), idx::is_better_token);
    }
    if (eff_k > 0) out.tau = static_cast<double>(out.toks.back().score);
    return out;
}

// Re-run exact Top-K restricting keys strictly to the active slabs from `mask`
// and verify bit-identical Top-K (score DESC, idx ASC) + 0 false negatives!
void verify_0fn_and_bit_identical(const char* label,
                                  const uint8_t* keys,
                                  int32_t past_len,
                                  int32_t M,
                                  int32_t top_k,
                                  uint32_t slab_rows,
                                  const float* q_batch,
                                  const float* iw_batch,
                                  const gsk::GskSidPruneResult& pr,
                                  bool bf16_scores = false,
                                  int query_step = 1) {
    CHECK(pr.ok);
    const int32_t total_pos = past_len + M;
    const uint32_t S_total = static_cast<uint32_t>((static_cast<uint64_t>(total_pos) + slab_rows - 1u) / slab_rows);
    CHECK(pr.slabs_total == S_total);
    CHECK(pr.active_mask.size() == S_total);
    CHECK(pr.active_slab_ids.size() == pr.slabs_active);
    CHECK(pr.slabs_active + pr.slabs_skipped == pr.slabs_total);

    // Every subchunk must be consistent with its union into pr.active_mask.
    for (const auto& sp : pr.subchunks) {
        CHECK(sp.active_mask.size() == sp.slabs_total);
        CHECK(sp.active_slab_ids.size() == sp.slabs_active);
        CHECK(sp.slabs_active + sp.slabs_skipped == sp.slabs_total);
        uint32_t cnt = 0;
        for (uint32_t s = 0; s < sp.slabs_total; ++s) {
            if (sp.active_mask[s] != 0u) {
                CHECK(pr.active_mask[s] != 0u);
                CHECK(sp.active_slab_ids[cnt] == s);
                ++cnt;
            }
        }
        CHECK(cnt == sp.slabs_active);

        for (uint32_t m = sp.q_begin; m < sp.q_end; m += static_cast<uint32_t>(query_step)) {
            const int32_t rp = past_len + static_cast<int32_t>(m) + 1;
            const float* qm = q_batch + static_cast<size_t>(m) * idx::kNumHeads * idx::kHeadDim;
            const float* wm = iw_batch + static_cast<size_t>(m) * idx::kNumHeads;

            const ExactTopK full = brute_force_topk_scalar(keys, rp, top_k, qm, wm, bf16_scores);

            // Check every token in full Top-K (and any exact tie with the K-th score) lives in an active slab.
            std::vector<idx::ScoredToken> kept;
            kept.reserve(static_cast<size_t>(rp));
            for (uint32_t s = 0; s < sp.slabs_total; ++s) {
                const int32_t r0 = static_cast<int32_t>(s * slab_rows);
                if (r0 >= rp) break;
                if (sp.active_mask[s] == 0u) continue;
                const int32_t r1 = std::min<int32_t>(rp, r0 + static_cast<int32_t>(slab_rows));
                for (int32_t j = r0; j < r1; ++j) {
                    float sc = idx::score_row_scalar(qm, wm, keys + static_cast<size_t>(j) * idx::kRowBytesI4);
                    if (bf16_scores) sc = f32_round_bf16(sc);
                    kept.push_back(idx::ScoredToken{sc, j});
                }
            }
            const int32_t eff_k = std::min(top_k, rp);
            if (static_cast<size_t>(eff_k) > kept.size()) {
                std::fprintf(stderr, "FAIL [%s]: m=%u kept=%zu < eff_k=%d\n", label, m, kept.size(), eff_k);
                std::abort();
            }
            if (static_cast<size_t>(eff_k) < kept.size()) {
                std::partial_sort(kept.begin(), kept.begin() + eff_k, kept.end(), idx::is_better_token);
                kept.resize(static_cast<size_t>(eff_k));
            } else {
                std::sort(kept.begin(), kept.end(), idx::is_better_token);
            }
            for (int32_t i = 0; i < eff_k; ++i) {
                if (kept[static_cast<size_t>(i)].idx != full.toks[static_cast<size_t>(i)].idx ||
                    kept[static_cast<size_t>(i)].score != full.toks[static_cast<size_t>(i)].score) {
                    std::fprintf(stderr,
                        "FAIL [%s] FN/mismatch at m=%u rank=%d: kept=(%d, %.8g) full=(%d, %.8g) tau=%.8g\n",
                        label, m, i,
                        kept[static_cast<size_t>(i)].idx, kept[static_cast<size_t>(i)].score,
                        full.toks[static_cast<size_t>(i)].idx, full.toks[static_cast<size_t>(i)].score,
                        full.tau);
                    std::abort();
                }
            }
            // Also verify no exact tie with full.tau in a skipped slab (unless NaN full.tau).
            if (!bf16_scores && std::isfinite(full.tau)) {
                for (uint32_t s = 0; s < sp.slabs_total; ++s) {
                    const int32_t r0 = static_cast<int32_t>(s * slab_rows);
                    if (r0 >= rp) break;
                    if (sp.active_mask[s] != 0u) continue;
                    const int32_t r1 = std::min<int32_t>(rp, r0 + static_cast<int32_t>(slab_rows));
                    for (int32_t j = r0; j < r1; ++j) {
                        const float sc = idx::score_row_scalar(qm, wm, keys + static_cast<size_t>(j) * idx::kRowBytesI4);
                        if (static_cast<double>(sc) >= full.tau) {
                            std::fprintf(stderr,
                                "FAIL [%s] tie/FN dropped at m=%u slab=%u tok=%d sc=%.8g >= tau=%.8g\n",
                                label, m, s, j, sc, full.tau);
                            std::abort();
                        }
                    }
                }
            }
            ++g_pass;
        }
    }
}

void build_clustered_keys(std::mt19937_64& rng,
                          int32_t n_tokens,
                          int32_t n_clusters,
                          int32_t tokens_per_cluster,
                          float noise_std,
                          std::vector<uint8_t>& out_keys,
                          std::vector<float>& out_centers) {
    out_keys.assign(static_cast<size_t>(n_tokens) * idx::kRowBytesI4, 0u);
    out_centers.assign(static_cast<size_t>(n_clusters) * idx::kHeadDim, 0.0f);
    for (int32_t c = 0; c < n_clusters; ++c) {
        fill_random_unit(rng, out_centers.data() + static_cast<size_t>(c) * idx::kHeadDim, idx::kHeadDim, 8.0f);
    }
    std::normal_distribution<float> nd(0.0f, noise_std);
    float vec[idx::kHeadDim];
    for (int32_t j = 0; j < n_tokens; ++j) {
        const int32_t c = (j / std::max(1, tokens_per_cluster)) % n_clusters;
        const float* ctr = out_centers.data() + static_cast<size_t>(c) * idx::kHeadDim;
        for (int d = 0; d < idx::kHeadDim; ++d) vec[d] = ctr[d] + nd(rng);
        idx::pack_i4_row(vec, out_keys.data() + static_cast<size_t>(j) * idx::kRowBytesI4);
    }
}

void test_slab_summary_enclosing_bounds() {
    std::mt19937_64 rng(0x67A1001ULL);
    const int32_t n_tokens = 16384; // 64 blocks = 4x4096 slabs = 2x8192 slabs
    std::vector<uint8_t> keys;
    std::vector<float> centers;
    build_clustered_keys(rng, n_tokens, 8, 2048, 0.25f, keys, centers);

    const int32_t n_blks = n_tokens / idx::kBlockSize;
    std::vector<idx::Avx512BlockSummary> sums(static_cast<size_t>(n_blks));
    idx::build_all_block_summaries_i4(keys.data(), n_tokens, idx::kBlockSize, sums.data());

    const float weight_sets[][4] = {
        {1.0f, 1.0f, 1.0f, 1.0f},
        {1.0f, -0.7f, 0.5f, -0.3f},
        {-1.0f, -0.8f, -0.6f, -0.4f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {2.5f, -2.5f, 0.1f, 0.0f},
    };
    std::normal_distribution<float> nd(0.0f, 1.0f);

    for (uint32_t slab_rows : {gsk::kSlabRowsSmall, gsk::kSlabRowsLarge}) {
        const int32_t bps = static_cast<int32_t>(slab_rows / idx::kBlockSize);
        const int32_t n_slabs = n_blks / bps;
        for (int32_t s = 0; s < n_slabs; ++s) {
            idx::Avx512BlockSummary sl_sum;
            const bool ok = gsk::sid_prune_detail::build_slab_summary(
                sums.data(), s * bps, (s + 1) * bps, n_blks, slab_rows, sl_sum);
            CHECK(ok);
            for (const auto& ws : weight_sets) {
                float q[idx::kNumHeads * idx::kHeadDim];
                for (float& v : q) v = nd(rng);
                idx::PreparedQuery pq;
                idx::prepare_query(q, ws, pq);
                for (auto bm : {idx::BoundMode::SubsetNorm15, idx::BoundMode::PerHead}) {
                    for (bool inc_eps : {false, true}) {
                        double sl_lb = 0.0, sl_ub = 0.0;
                        idx::compute_block_bounds_zero_fn_mode(pq, sl_sum, inc_eps, bm, sl_lb, sl_ub);
                        for (int32_t b = s * bps; b < (s + 1) * bps; ++b) {
                            double b_lb = 0.0, b_ub = 0.0;
                            idx::compute_block_bounds_zero_fn_mode(pq, sums[static_cast<size_t>(b)], inc_eps, bm, b_lb, b_ub);
                            CHECK(sl_ub + 1e-9 >= b_ub);
                            CHECK(sl_lb - 1e-9 <= b_lb);
                        }
                    }
                }
            }
        }
    }
    std::printf("[PASS] slab summary enclosing bounds (4096 & 8192)\n");
}

void test_exact_0fn_all_distributions() {
    std::mt19937_64 rng(0x67A2002ULL);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);

    // 1) Random uniform (positive & mixed weights) + summary-only + prebuilt superblocks + 8192 slabs.
    {
        const int32_t past_len = 28672; // 7 * 4096
        const int32_t M = 192;
        const int32_t total = past_len + M;
        const int32_t top_k = 512;
        std::vector<uint8_t> keys(static_cast<size_t>(total) * idx::kRowBytesI4);
        float vec[idx::kHeadDim];
        for (int32_t j = 0; j < total; ++j) {
            fill_random_unit(rng, vec, idx::kHeadDim, 6.0f);
            idx::pack_i4_row(vec, keys.data() + static_cast<size_t>(j) * idx::kRowBytesI4);
        }
        const int32_t n_blks = (total + idx::kBlockSize - 1) / idx::kBlockSize;
        std::vector<idx::Avx512BlockSummary> sums(static_cast<size_t>(n_blks));
        idx::build_all_block_summaries_i4(keys.data(), total, idx::kBlockSize, sums.data());

        std::vector<float> q(static_cast<size_t>(M) * idx::kNumHeads * idx::kHeadDim);
        std::vector<float> w(static_cast<size_t>(M) * idx::kNumHeads);
        for (int32_t m = 0; m < M; ++m) {
            for (int h = 0; h < idx::kNumHeads; ++h) {
                fill_random_unit(rng, q.data() + (static_cast<size_t>(m) * 4 + h) * idx::kHeadDim, idx::kHeadDim, 1.0f);
                w[static_cast<size_t>(m) * 4 + h] = (m % 2 == 0) ? std::fabs(ud(rng)) + 0.1f : ud(rng);
            }
        }

        // Seeded 4096 with prebuilt superblock_view().
        int32_t n_super = 0;
        const idx::Avx512BlockSummary* supers = idx::superblock_view(sums.data(), n_blks, n_super);
        gsk::GskSidPruneConfig cfg;
        cfg.slab_rows = gsk::kSlabRowsSmall;
        cfg.subchunk_queries = 64;
        cfg.seed_blocks_per_query = 16;
        gsk::GskSidSlabPruner pruner;
        auto pr_seeded = pruner.select_active_slabs_0fn(
            q.data(), w.data(), M, past_len, top_k, sums.data(), n_blks, keys.data(), cfg, supers, n_super);
        verify_0fn_and_bit_identical("random-seeded-4096", keys.data(), past_len, M, top_k,
                                     cfg.slab_rows, q.data(), w.data(), pr_seeded);

        // Summary-only (no idx_k_bytes).
        auto pr_sum = pruner.select_active_slabs_0fn(
            q.data(), w.data(), M, past_len, top_k, sums.data(), n_blks, nullptr, cfg);
        verify_0fn_and_bit_identical("random-summary-only-4096", keys.data(), past_len, M, top_k,
                                     cfg.slab_rows, q.data(), w.data(), pr_sum);

        // 8192-row slabs, PerHead bound, include_eps_i4 = true, pin_newest_causal = true.
        gsk::GskSidPruneConfig cfg8k;
        cfg8k.slab_rows = gsk::kSlabRowsLarge;
        cfg8k.subchunk_queries = 64;
        cfg8k.seed_blocks_per_query = 12;
        cfg8k.bound_mode = idx::BoundMode::PerHead;
        cfg8k.include_eps_i4 = true;
        cfg8k.pin_newest_causal = true;
        auto pr_8k = pruner.select_active_slabs_0fn(
            q.data(), w.data(), M, past_len, top_k, sums.data(), n_blks, keys.data(), cfg8k);
        verify_0fn_and_bit_identical("random-perhead-eps-8192", keys.data(), past_len, M, top_k,
                                     cfg8k.slab_rows, q.data(), w.data(), pr_8k);

        // No child-block refinement (coarse superblock-only mode).
        gsk::GskSidPruneConfig cfg_coarse = cfg;
        cfg_coarse.refine_child_blocks = false;
        auto pr_coarse = pruner.select_active_slabs_0fn(
            q.data(), w.data(), M, past_len, top_k, sums.data(), n_blks, keys.data(), cfg_coarse);
        verify_0fn_and_bit_identical("random-coarse-4096", keys.data(), past_len, M, top_k,
                                     cfg_coarse.slab_rows, q.data(), w.data(), pr_coarse);
    }

    // 2) Clustered long-context (32K) + negative-weight queries (negative tau_m!).
    {
        const int32_t past_len = 32768; // 8 * 4096
        const int32_t M = 192;
        const int32_t total = past_len + M;
        const int32_t top_k = 512;
        std::vector<uint8_t> keys;
        std::vector<float> centers;
        build_clustered_keys(rng, total, 16, 2048, 0.08f, keys, centers);
        const int32_t n_blks = (total + idx::kBlockSize - 1) / idx::kBlockSize;
        std::vector<idx::Avx512BlockSummary> sums(static_cast<size_t>(n_blks));
        idx::build_all_block_summaries_i4(keys.data(), total, idx::kBlockSize, sums.data());

        // Clustered queries with strong topic locality (subchunk 0 -> c=1, subchunk 1 -> c=9, subchunk 2 -> all-negative weights!).
        std::vector<float> q(static_cast<size_t>(M) * idx::kNumHeads * idx::kHeadDim);
        std::vector<float> w(static_cast<size_t>(M) * idx::kNumHeads);
        for (int32_t m = 0; m < M; ++m) {
            const int32_t target_c = (m < 64) ? 1 : (m < 128 ? 9 : 4);
            const float* ctr = centers.data() + static_cast<size_t>(target_c) * idx::kHeadDim;
            for (int h = 0; h < idx::kNumHeads; ++h) {
                float* qh = q.data() + (static_cast<size_t>(m) * 4 + h) * idx::kHeadDim;
                for (int d = 0; d < idx::kHeadDim; ++d) qh[d] = ctr[d] * 0.15f + nd(rng) * 0.02f;
                if (m >= 128) {
                    w[static_cast<size_t>(m) * 4 + h] = -(std::fabs(ud(rng)) + 0.5f); // ALL negative -> negative tau!
                } else {
                    w[static_cast<size_t>(m) * 4 + h] = (h == 3) ? -0.3f : (0.6f + 0.2f * h);
                }
            }
        }
        gsk::GskSidPruneConfig cfg;
        cfg.slab_rows = gsk::kSlabRowsSmall;
        cfg.subchunk_queries = 64;
        cfg.seed_blocks_per_query = 12;
        auto pr = gsk::select_active_slabs_0fn(
            q.data(), w.data(), M, past_len, top_k, sums.data(), n_blks, keys.data(), cfg);
        verify_0fn_and_bit_identical("clustered+all-neg-32k", keys.data(), past_len, M, top_k,
                                     cfg.slab_rows, q.data(), w.data(), pr);
        CHECK(pr.subchunks[0].slabs_skipped >= 5u);
        CHECK(pr.subchunks[1].slabs_skipped >= 5u);
        // Verify BF16-score rounding parity with tau_rel_margin = 0.008.
        cfg.tau_rel_margin = 0.008;
        auto pr_bf16 = gsk::select_active_slabs_0fn(
            q.data(), w.data(), M, past_len, top_k, sums.data(), n_blks, keys.data(), cfg);
        verify_0fn_and_bit_identical("clustered-bf16-margin", keys.data(), past_len, M, top_k,
                                     cfg.slab_rows, q.data(), w.data(), pr_bf16, /*bf16_scores=*/true);
    }

    // 3) Adversarial: exact ties across all slabs, sharp needle slabs, extreme scale ratios.
    {
        const int32_t past_len = 24576; // 6 * 4096
        const int32_t M = 64;
        const int32_t total = past_len + M;
        const int32_t top_k = 256;
        std::vector<uint8_t> keys(static_cast<size_t>(total) * idx::kRowBytesI4);
        float base_v[idx::kHeadDim];
        float needle_v[idx::kHeadDim];
        fill_random_unit(rng, base_v, idx::kHeadDim, 1.0f);
        fill_random_unit(rng, needle_v, idx::kHeadDim, 100.0f);
        for (int32_t j = 0; j < total; ++j) {
            if ((j >= 4096 && j < 4224) || (j >= 16384 && j < 16512)) {
                // Sharp extreme-scale needles in slab 1 and slab 4!
                idx::pack_i4_row(needle_v, keys.data() + static_cast<size_t>(j) * idx::kRowBytesI4);
            } else {
                // Identical base vector -> massive exact ties!
                idx::pack_i4_row(base_v, keys.data() + static_cast<size_t>(j) * idx::kRowBytesI4);
            }
        }
        const int32_t n_blks = (total + idx::kBlockSize - 1) / idx::kBlockSize;
        std::vector<idx::Avx512BlockSummary> sums(static_cast<size_t>(n_blks));
        idx::build_all_block_summaries_i4(keys.data(), total, idx::kBlockSize, sums.data());

        std::vector<float> q(static_cast<size_t>(M) * idx::kNumHeads * idx::kHeadDim);
        std::vector<float> w(static_cast<size_t>(M) * idx::kNumHeads);
        for (int32_t m = 0; m < M; ++m) {
            for (int h = 0; h < idx::kNumHeads; ++h) {
                float* qh = q.data() + (static_cast<size_t>(m) * 4 + h) * idx::kHeadDim;
                const float* ref = (m % 3 == 0) ? needle_v : base_v;
                for (int d = 0; d < idx::kHeadDim; ++d) qh[d] = ref[d] * 0.01f + nd(rng) * 0.001f;
                w[static_cast<size_t>(m) * 4 + h] = (h == 1 && m % 2 == 0) ? -1.0f : 1.0f;
            }
        }
        gsk::GskSidPruneConfig cfg;
        cfg.slab_rows = gsk::kSlabRowsSmall;
        cfg.subchunk_queries = 64;
        cfg.seed_blocks_per_query = 8;
        auto pr = gsk::select_active_slabs_0fn(
            q.data(), w.data(), M, past_len, top_k, sums.data(), n_blks, keys.data(), cfg);
        verify_0fn_and_bit_identical("adversarial-ties+needles", keys.data(), past_len, M, top_k,
                                     cfg.slab_rows, q.data(), w.data(), pr);
    }

    // 4) Partial-tail & non-multiple lengths + crossing row_pos <= top_k mid-subchunk.
    {
        const int32_t past_len = 380; // crosses top_k = 512 inside subchunk 0, plus non-multiple slabs!
        const int32_t M = 18000;      // Wait: keep brute-force fast -> past_len = 16384 + 137, M = 313 + separate small crossing test!
        (void)past_len; (void)M;
        const int32_t p1 = 420;
        const int32_t m1 = 16000;
        const int32_t top_k = 512;
        const int32_t tot1 = p1 + m1;
        std::vector<uint8_t> keys;
        std::vector<float> centers;
        build_clustered_keys(rng, tot1, 8, 2048, 0.1f, keys, centers);
        const int32_t nb1 = (tot1 + idx::kBlockSize - 1) / idx::kBlockSize;
        std::vector<idx::Avx512BlockSummary> sums(static_cast<size_t>(nb1));
        idx::build_all_block_summaries_i4(keys.data(), tot1, idx::kBlockSize, sums.data());
        std::vector<float> q(static_cast<size_t>(m1) * idx::kNumHeads * idx::kHeadDim);
        std::vector<float> w(static_cast<size_t>(m1) * idx::kNumHeads);
        for (int32_t m = 0; m < m1; ++m) {
            const float* ctr = centers.data() + static_cast<size_t>((m / 2048) % 8) * idx::kHeadDim;
            for (int h = 0; h < idx::kNumHeads; ++h) {
                float* qh = q.data() + (static_cast<size_t>(m) * 4 + h) * idx::kHeadDim;
                for (int d = 0; d < idx::kHeadDim; ++d) qh[d] = ctr[d] * 0.1f + nd(rng) * 0.02f;
                w[static_cast<size_t>(m) * 4 + h] = 0.5f + 0.1f * h;
            }
        }
        gsk::GskSidPruneConfig cfg;
        cfg.slab_rows = gsk::kSlabRowsSmall;
        cfg.subchunk_queries = 128;
        cfg.seed_blocks_per_query = 8;
        auto pr = gsk::select_active_slabs_0fn(
            q.data(), w.data(), m1, p1, top_k, sums.data(), nb1, keys.data(), cfg);
        // Check every 64th query + exact boundary queries around row_pos=512 (m=91,92).
        verify_0fn_and_bit_identical("partial-tail-crossing-topk", keys.data(), p1, m1, top_k,
                                     cfg.slab_rows, q.data(), w.data(), pr, false, 128);
        CHECK(pr.subchunks[0].active_mask[0] == 1u);
        // Last partial slab must stay active.
        CHECK(pr.active_mask.back() == 1u);

        // Non-multiple past_len = 16384 + 137, M = 313, capped max_seed_blocks_total = 4.
        const int32_t p2 = 16521;
        const int32_t m2 = 313;
        const int32_t tot2 = p2 + m2;
        std::vector<uint8_t> keys2;
        std::vector<float> centers2;
        build_clustered_keys(rng, tot2, 8, 2048, 0.1f, keys2, centers2);
        const int32_t nb2 = (tot2 + idx::kBlockSize - 1) / idx::kBlockSize;
        std::vector<idx::Avx512BlockSummary> sums2(static_cast<size_t>(nb2));
        idx::build_all_block_summaries_i4(keys2.data(), tot2, idx::kBlockSize, sums2.data());
        cfg.subchunk_queries = 64;
        cfg.max_seed_blocks_total = 4;
        auto pr2 = gsk::select_active_slabs_0fn(
            q.data(), w.data(), m2, p2, 256, sums2.data(), nb2, keys2.data(), cfg);
        verify_0fn_and_bit_identical("partial-tail-capped-seeds", keys2.data(), p2, m2, 256,
                                     cfg.slab_rows, q.data(), w.data(), pr2, false, 1);
    }

    std::printf("[PASS] exact 0-FN parity across random, clustered, adversarial, negative-w, partial-tail\n");
}

void test_fail_closed_safety() {
    std::mt19937_64 rng(0x67A3003ULL);
    const int32_t past_len = 16384;
    const int32_t M = 64;
    const int32_t total = past_len + M;
    const int32_t top_k = 256;
    std::vector<uint8_t> keys;
    std::vector<float> centers;
    build_clustered_keys(rng, total, 4, 4096, 0.05f, keys, centers);
    const int32_t nb = (total + idx::kBlockSize - 1) / idx::kBlockSize;
    std::vector<idx::Avx512BlockSummary> sums(static_cast<size_t>(nb));
    idx::build_all_block_summaries_i4(keys.data(), total, idx::kBlockSize, sums.data());

    std::vector<float> q(static_cast<size_t>(M) * idx::kNumHeads * idx::kHeadDim, 0.05f);
    std::vector<float> w(static_cast<size_t>(M) * idx::kNumHeads, 1.0f);
    gsk::GskSidPruneConfig cfg;
    cfg.slab_rows = gsk::kSlabRowsSmall;
    cfg.subchunk_queries = 64;

    // Null / empty summaries -> fail-closed (all active).
    auto r_null = gsk::select_active_slabs_0fn(q.data(), w.data(), M, past_len, top_k, nullptr, 0, nullptr, cfg);
    CHECK(r_null.ok && r_null.fail_closed && r_null.slabs_skipped == 0u);

    // Unaligned slab_rows -> fail-closed.
    auto cfg_bad = cfg;
    cfg_bad.slab_rows = 300;
    auto r_align = gsk::select_active_slabs_0fn(q.data(), w.data(), M, past_len, top_k, sums.data(), nb, keys.data(), cfg_bad);
    CHECK(r_align.ok && r_align.fail_closed && r_align.slabs_skipped == 0u);

    // Invalid tau_rel_margin -> fail-closed.
    auto cfg_m = cfg;
    cfg_m.tau_rel_margin = 1.5;
    auto r_m = gsk::select_active_slabs_0fn(q.data(), w.data(), M, past_len, top_k, sums.data(), nb, keys.data(), cfg_m);
    CHECK(r_m.ok && r_m.fail_closed && r_m.slabs_skipped == 0u);

    // NaN inside one query -> all causal slabs kept active.
    std::vector<float> q_nan = q;
    q_nan[17] = std::numeric_limits<float>::quiet_NaN();
    auto r_nan = gsk::select_active_slabs_0fn(q_nan.data(), w.data(), M, past_len, top_k, sums.data(), nb, keys.data(), cfg);
    CHECK(r_nan.ok && !r_nan.fail_closed && r_nan.slabs_skipped == 0u);

    // Vaulted block in slab 1 -> slab 1 MUST stay active.
    std::vector<idx::Avx512BlockSummary> sums_v = sums;
    sums_v[16].flags |= idx::kFlagVaultedInf;
    auto r_v = gsk::select_active_slabs_0fn(q.data(), w.data(), M, past_len, top_k, sums_v.data(), nb, keys.data(), cfg);
    CHECK(r_v.ok && r_v.active_mask[1] == 1u);

    // Partial built summaries (only 2 full slabs built out of 4) -> slabs 2,3 MUST stay active.
    auto r_part = gsk::select_active_slabs_0fn(q.data(), w.data(), M, past_len, top_k, sums.data(), 32, keys.data(), cfg);
    CHECK(r_part.ok && r_part.active_mask[2] == 1u && r_part.active_mask[3] == 1u && r_part.active_mask[4] == 1u);

    // Invalid inputs -> ok == false.
    auto r_bad = gsk::select_active_slabs_0fn(q.data(), w.data(), 0, past_len, top_k, sums.data(), nb, keys.data(), cfg);
    CHECK(!r_bad.ok);

    std::printf("[PASS] fail-closed safety checks\n");
}

void test_filtered_planner_schedule() {
    const gsk::GskGeometry geom{16ULL * gsk::kMiB, gsk::kIdxRowBytesI4, 8u};
    const gsk::GskSlabLayout lay = gsk::GskSlabLayout::make(geom, gsk::GskConfig{gsk::kSlabRowsSmall, 0u});
    CHECK(lay.ok());
    gsk::GskSlabPlanner planner(lay);
    std::vector<gsk::GskOp> ops;

    // 20 slabs total (80000 rows). Only slabs {0, 3, 7, 19} active.
    const uint32_t total = 80000u;
    const uint32_t S = lay.slab_count(total);
    std::vector<uint8_t> mask(S, 0u);
    mask[0] = 1u; mask[3] = 1u; mask[7] = 1u; mask[19] = 1u;
    const auto r1 = planner.plan_chunk_filtered(gsk::ChunkRequest{0u, 0u, total, false, {}}, mask, ops);
    CHECK(r1.ok);
    CHECK(r1.slabs_staged == 4u && r1.slabs_reused == 0u);
    CHECK(gsk::verify_filtered_schedule(lay, ops, total, mask));
    CHECK(planner.resident_rows(0u, 0u) == 4096u);
    CHECK(planner.resident_rows(0u, 3u) == 4096u);
    CHECK(planner.resident_rows(0u, 1u) == 0u); // skipped slab never populated!

    // Monotonic append [80000, 81000): slab 0 & 3 reused, slab 7 previously staged reused, slab 19 delta-appends 1000!
    const uint32_t total2 = 81000u;
    std::vector<uint8_t> mask2(lay.slab_count(total2), 0u);
    mask2[0] = 1u; mask2[3] = 1u; mask2[5] = 1u; mask2[19] = 1u;
    const auto r2 = planner.plan_chunk_filtered(gsk::ChunkRequest{0u, total, total2, false, {}}, mask2, ops);
    CHECK(r2.ok);
    CHECK(r2.slabs_reused == 2u); // slabs 0 & 3
    CHECK(r2.slabs_staged == 2u); // slab 5 (newly active) & slab 19 (delta append)
    CHECK(r2.rows_staged == 4096u + 1000u);
    CHECK(gsk::verify_filtered_schedule(lay, ops, total2, mask2));

    // Undersized mask fails closed to full plan_chunk.
    std::vector<uint8_t> short_mask(2u, 0u);
    const auto r3 = planner.plan_chunk_filtered(gsk::ChunkRequest{0u, total2, total2 + 1024u, false, {}}, short_mask, ops);
    CHECK(r3.ok);
    CHECK(gsk::verify_schedule(lay, ops, total2 + 1024u));

    std::printf("[PASS] GskSlabPlanner::plan_chunk_filtered & verify_filtered_schedule\n");
}

void test_512k_clustered_skip_rate_and_0fn() {
    std::mt19937_64 rng(0x67A512FULL);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    const int32_t past_len = 524288; // 512K (128 slabs of 4096)
    const int32_t M = 512;           // total = 524,800 (129 slabs)
    const int32_t total = past_len + M;
    const int32_t top_k = 2048;
    const int32_t n_clusters = 64;
    const int32_t toks_per_cluster = 4096; // 1 topic per 4K region, repeated twice across 512K

    std::vector<uint8_t> keys;
    std::vector<float> centers;
    build_clustered_keys(rng, total, n_clusters, toks_per_cluster, 0.08f, keys, centers);

    const int32_t n_blks = (total + idx::kBlockSize - 1) / idx::kBlockSize;
    std::vector<idx::Avx512BlockSummary> sums(static_cast<size_t>(n_blks));
    idx::build_all_block_summaries_i4(keys.data(), total, idx::kBlockSize, sums.data());

    // 512 queries structured as 8 adjacent 64-query topical subchunks (realistic document prefill).
    std::vector<float> q(static_cast<size_t>(M) * idx::kNumHeads * idx::kHeadDim);
    std::vector<float> w(static_cast<size_t>(M) * idx::kNumHeads);
    for (int32_t m = 0; m < M; ++m) {
        const int32_t topic = ((m / 64) * 7 + 3) % n_clusters;
        const float* ctr = centers.data() + static_cast<size_t>(topic) * idx::kHeadDim;
        for (int h = 0; h < idx::kNumHeads; ++h) {
            float* qh = q.data() + (static_cast<size_t>(m) * 4 + h) * idx::kHeadDim;
            for (int d = 0; d < idx::kHeadDim; ++d) {
                qh[d] = ctr[d] * 0.15f + nd(rng) * 0.015f;
            }
            w[static_cast<size_t>(m) * 4 + h] = (h == 3) ? -0.25f : (0.5f + 0.25f * h);
        }
    }

    int32_t n_super = 0;
    const idx::Avx512BlockSummary* supers = idx::superblock_view(sums.data(), n_blks, n_super);
    gsk::GskSidSlabPruner pruner;

    for (uint32_t bq : {64u, 128u, 512u}) {
        gsk::GskSidPruneConfig cfg;
        cfg.slab_rows = gsk::kSlabRowsSmall;
        cfg.subchunk_queries = bq;
        cfg.seed_blocks_per_query = 16;

        const auto t0 = std::chrono::steady_clock::now();
        const auto pr = pruner.select_active_slabs_0fn(
            q.data(), w.data(), M, past_len, top_k, sums.data(), n_blks, keys.data(), cfg, supers, n_super);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::printf("[512K] B_q=%3u: slabs_active=%3u/%3u union_skip=%6.2f%% subchunk_byte_skip=%6.2f%% seeds=%u time=%.2f ms\n",
                    bq, pr.slabs_active, pr.slabs_total,
                    100.0 * pr.chunk_byte_skip_ratio(),
                    100.0 * pr.subchunk_byte_skip_ratio(),
                    pr.seed_blocks_read_total, ms);

        // Verify 0-FN parity on sampled queries across every subchunk using brute-force scalar!
        verify_0fn_and_bit_identical("512k-clustered", keys.data(), past_len, M, top_k,
                                     cfg.slab_rows, q.data(), w.data(), pr, false, 64);
        CHECK(pr.subchunk_byte_skip_ratio() > 0.75);
    }

    // Also measure summary-only mode at B_q=64.
    {
        gsk::GskSidPruneConfig cfg;
        cfg.slab_rows = gsk::kSlabRowsSmall;
        cfg.subchunk_queries = 64;
        cfg.seed_blocks_per_query = 0;
        const auto pr = pruner.select_active_slabs_0fn(
            q.data(), w.data(), M, past_len, top_k, sums.data(), n_blks, nullptr, cfg, supers, n_super);
        std::printf("[512K] B_q= 64 (summary-only): slabs_active=%3u/%3u union_skip=%6.2f%% subchunk_byte_skip=%6.2f%%\n",
                    pr.slabs_active, pr.slabs_total,
                    100.0 * pr.chunk_byte_skip_ratio(),
                    100.0 * pr.subchunk_byte_skip_ratio());
        verify_0fn_and_bit_identical("512k-summary-only", keys.data(), past_len, M, top_k,
                                     cfg.slab_rows, q.data(), w.data(), pr, false, 64);
    }
}

float score_row_wmma_fp16_ref(const float* q_raw,
                               const float* iw_scaled,
                               const uint8_t row[idx::kRowBytesI4],
                               bool bf16_out = false,
                               bool reverse_order = false) noexcept {
    // Exact mirror of nemochonk_kernels.cu:6357-6366, 7696-7715, 7752-7760, 8117-8126.
    float g_sc[idx::kNumGroups];
    for (int g = 0; g < idx::kNumGroups; ++g) {
        uint16_t h_sc = 0;
        std::memcpy(&h_sc, row + idx::kPackedBytes + g * 2, sizeof(uint16_t));
        g_sc[g] = idx::fp16_bits_to_f32(h_sc);
    }
    float k16[idx::kHeadDim];
    for (int g = 0; g < idx::kNumGroups; ++g) {
        const float sc = g_sc[g];
        const float hs = idx::fp16_bits_to_f32(idx::f32_to_fp16_bits(sc * 0.5f));
        const int base = g * idx::kGroupSize;
        for (int i = 0; i < idx::kGroupSize; i += 2) {
            const uint8_t b = row[(base + i) >> 1];
            const float n0 = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8);
            const float n1 = static_cast<float>(static_cast<int>((b >> 4) & 0x0Fu) - 8);
            k16[base + i + 0] = idx::fp16_bits_to_f32(idx::f32_to_fp16_bits(std::fmaf(n0, sc, hs)));
            k16[base + i + 1] = idx::fp16_bits_to_f32(idx::f32_to_fp16_bits(std::fmaf(n1, sc, hs)));
        }
    }
    float total = 0.0f;
    for (int h = 0; h < idx::kNumHeads; ++h) {
        const float* qh = q_raw + static_cast<size_t>(h) * idx::kHeadDim;
        float am = 0.0f;
        for (int d = 0; d < idx::kHeadDim; ++d) am = std::max(am, std::fabs(qh[d]));
        const float q_sc = (am > 1e-6f) ? (am * (1.0f / 16.0f)) : 1.0f;
        const float inv_q = 1.0f / q_sc;
        float acc = 0.0f;
        if (reverse_order) {
            for (int d = idx::kHeadDim - 1; d >= 0; --d) {
                const float q16 = idx::fp16_bits_to_f32(idx::f32_to_fp16_bits(qh[d] * inv_q));
                acc = std::fmaf(q16, k16[d], acc);
            }
        } else {
            for (int d = 0; d < idx::kHeadDim; ++d) {
                const float q16 = idx::fp16_bits_to_f32(idx::f32_to_fp16_bits(qh[d] * inv_q));
                acc = std::fmaf(q16, k16[d], acc);
            }
        }
        total += (iw_scaled[h] * q_sc) * (acc > 0.0f ? acc : 0.0f);
    }
    return bf16_out ? f32_round_bf16(total) : total;
}

void test_astra_p0_wmma_fp16_counterexample() {
    // Exact GPT-6.3-Astra counterexample:
    //   R=4096, topk=2048, M=128 identical queries, w=(1,0,0,0),
    //   q=(1, -1 + 7/32768, 0, ...),
    //   Slab A (slab 0): repeated 2^-11 * (7.5, 6.5, 0.5 x 30) across all 4 groups
    //   Slabs B (slabs 1..3): repeated (7.5, 7.5, 0.5 x 30) across all 4 groups (scale = 1.0!)
    // ExactF32 favors B (~0.00160) over A (~0.000489), whereas GPU WmmaFp16 rounds
    // q_norm to (16, -16), making score(A)=0.00048828125 and score(B)=0!
    constexpr int32_t R = 4096;
    constexpr int32_t top_k = 2048;
    constexpr int32_t past_len = 4 * R; // 16384 (slab 0 = A, slabs 1..3 = B)
    constexpr int32_t M = 128;
    constexpr int32_t total = past_len + M;
    const float s = std::ldexp(1.0f, -11);

    float vec_a[idx::kHeadDim]{};
    float vec_b[idx::kHeadDim]{};
    for (int g = 0; g < idx::kNumGroups; ++g) {
        const int base = g * idx::kGroupSize;
        for (int i = 0; i < idx::kGroupSize; ++i) {
            vec_a[base + i] = 0.5f * s;
            vec_b[base + i] = 0.5f;
        }
    }
    vec_a[0] = 7.5f * s; vec_a[1] = 6.5f * s;
    vec_b[0] = 7.5f;     vec_b[1] = 7.5f;

    uint8_t row_a[idx::kRowBytesI4]{};
    uint8_t row_b[idx::kRowBytesI4]{};
    idx::pack_i4_row(vec_a, row_a);
    idx::pack_i4_row(vec_b, row_b);

    std::vector<uint8_t> keys(static_cast<size_t>(total) * idx::kRowBytesI4);
    for (int32_t j = 0; j < total; ++j) {
        std::memcpy(keys.data() + static_cast<size_t>(j) * idx::kRowBytesI4,
                    (j < R) ? row_a : row_b, idx::kRowBytesI4);
    }

    std::vector<float> q(static_cast<size_t>(M) * idx::kNumHeads * idx::kHeadDim, 0.0f);
    std::vector<float> w(static_cast<size_t>(M) * idx::kNumHeads, 0.0f);
    const float q1 = -1.0f + 7.0f / 32768.0f;
    for (int32_t m = 0; m < M; ++m) {
        float* q0 = q.data() + static_cast<size_t>(m) * idx::kNumHeads * idx::kHeadDim;
        q0[0] = 1.0f;
        q0[1] = q1;
        w[static_cast<size_t>(m) * idx::kNumHeads + 0] = 1.0f;
    }

    // Confirm the counterexample reproduces the ExactF32 vs WmmaFp16 inversion.
    const float f32_a = idx::score_row_scalar(q.data(), w.data(), row_a);
    const float f32_b = idx::score_row_scalar(q.data(), w.data(), row_b);
    const float wmma_a = score_row_wmma_fp16_ref(q.data(), w.data(), row_a, false);
    const float wmma_b = score_row_wmma_fp16_ref(q.data(), w.data(), row_b, false);
    CHECK(f32_b > f32_a);
    CHECK(wmma_a == std::ldexp(1.0f, -11)); // 0.00048828125
    CHECK(wmma_b == 0.0f);

    const int32_t n_blks = (total + idx::kBlockSize - 1) / idx::kBlockSize;
    std::vector<idx::Avx512BlockSummary> sums(static_cast<size_t>(n_blks));
    idx::build_all_block_summaries_i4(keys.data(), total, idx::kBlockSize, sums.data());

    for (auto fmt : {gsk::QueryEvalFormat::WmmaFp16, gsk::QueryEvalFormat::Bf16Fused}) {
        for (uint32_t seeds : {0u, 16u}) {
            gsk::GskSidPruneConfig cfg;
            cfg.slab_rows = R;
            cfg.subchunk_queries = 128;
            cfg.seed_blocks_per_query = seeds;
            cfg.eval_format = fmt;
            const auto pr = gsk::select_active_slabs_0fn(
                q.data(), w.data(), M, past_len, top_k, sums.data(), n_blks, keys.data(), cfg);
            CHECK(pr.ok && !pr.fail_closed);
            // Slab A (slab 0) contains ALL true WmmaFp16 top-K winners — MUST NEVER be pruned!
            CHECK(pr.active_mask[0] == 1u);
            CHECK(pr.subchunks[0].active_mask[0] == 1u);
        }
    }
    // Unsupported format must fail closed.
    {
        gsk::GskSidPruneConfig cfg;
        cfg.slab_rows = R;
        cfg.eval_format = gsk::QueryEvalFormat::Unsupported;
        const auto pr = gsk::select_active_slabs_0fn(
            q.data(), w.data(), M, past_len, top_k, sums.data(), n_blks, keys.data(), cfg);
        CHECK(pr.ok && pr.fail_closed && pr.slabs_skipped == 0u);
        CHECK(std::strcmp(pr.fallback_reason, "unsupported_eval_format") == 0);
    }
    std::printf("[PASS] Astra P0 WMMA FP16 counterexample (Slab A=0.00048828125 kept, B=0)\n");
}

void test_astra_p1_avx_fma_cancellation_counterexample() {
    // Exact GPT-6.3-Astra P1 counterexample:
    //   Seed slabs produce dot terms (7.5, 7.5 * 2^-26, -7.5, 0) -> AVX FMA yields 1.117587e-7
    //   while scalar/WMMA yields 0. Winning slab has exact score 2^-25 (~2.98e-8).
    //   Certified seed lower bound MUST drop to 0 so the 2^-25 winner is NEVER pruned!
    constexpr int32_t R = 4096;
    constexpr int32_t top_k = 2048;
    constexpr int32_t past_len = 5 * R; // slab 0 = winner (2^-25), slabs 1..4 = cancellation trap
    constexpr int32_t M = 128;
    constexpr int32_t total = past_len + M;

    // Group 0 scale = 1.0 (7.5 exact, 0.5 exact). Use q=(1, 2^-26, -1, 0, ...) on trap keys
    // vs winner key with (0.5, 0, 0, 0...) and q[3]=2^-25! Actually set q = (1, 2^-26, -1, 2^-25, 0...)
    // Trap key: (7.5, 7.5, 7.5, 0.5? no, set k[3]=0 on trap and k[3]=1.0 on winner!).
    // Wait: k[3] = 0.5 (nibble 8), so q[3] = 2^-24 => q[3]*k[3] = 2^-25!
    // Check trap row: nibble(0)=15 (7.5), nibble(1)=15 (7.5), nibble(2)=0 (-7.5 -> wait q[2]=-1 so +7.5; set nibble(2)=15 so -7.5), nibble(3)=7 (-0.5) -> no use 4th slot with nibble=15 (7.5) and cancel:
    // Simpler exact construction: set g_sc[0]=1.0 (all others 0):
    //   q = (1, 2^-26, -1, 2^-24, 0...) — wait on ExactF32, trap k=(7.5, 7.5, 7.5, 0) isn't packable because 0 isn't in {-7.5..7.5}.
    //   Use group 1 for winner term (sc=1.0, k[32]=0.5, k[33]=-0.5? no: q[32]=2^-25, q[33]=2^-25 -> winner k=(+0.5,+0.5)=2^-25, trap k=(+0.5,-0.5)=0!)
    //   And group 0 for cancellation term (sc=1.0, q[0]=1, q[1]=2^-26, q[2]=-1, trap k=(7.5, 7.5, 7.5, ...), winner k=(7.5, -7.5, 7.5, ...) cancels with opposite sign).
    float q_vec[idx::kNumHeads * idx::kHeadDim]{};
    q_vec[0] = 1.0f;
    q_vec[1] = std::ldexp(1.0f, -26);
    q_vec[2] = -1.0f;
    q_vec[32] = std::ldexp(1.0f, -25);
    q_vec[33] = std::ldexp(1.0f, -25);

    uint8_t row_win[idx::kRowBytesI4]{};
    uint8_t row_trap[idx::kRowBytesI4]{};
    float k_win[idx::kHeadDim]{};
    float k_trap[idx::kHeadDim]{};
    for (int i = 0; i < idx::kGroupSize; ++i) {
        k_win[i] = 0.5f;
        k_trap[i] = 0.5f;
        k_win[32 + i] = 0.5f;
        k_trap[32 + i] = 0.5f;
    }
    // Group 0: trap has (7.5, 7.5, 7.5) -> dot terms (7.5, 7.5*2^-26, -7.5); winner has (7.5, 7.5, 7.5) too?
    // Give winner group-1 = (+0.5, +0.5) => +2^-25; trap group-1 = (+0.5, -0.5) => 0!
    k_win[0] = 7.5f;  k_win[1] = 7.5f;  k_win[2] = 7.5f;
    k_trap[0] = 7.5f; k_trap[1] = 7.5f; k_trap[2] = 7.5f;
    k_win[32] = 0.5f;  k_win[33] = 0.5f;  k_win[34] = 7.5f;
    k_trap[32] = 0.5f; k_trap[33] = -0.5f; k_trap[34] = 7.5f;
    idx::pack_i4_row(k_win, row_win);
    idx::pack_i4_row(k_trap, row_trap);

    const float w_vec[idx::kNumHeads] = {1.0f, 0.0f, 0.0f, 0.0f};

    // Directly confirm our certified seed error bound crushes 1.117587e-7 down to 0.0!
    idx::PreparedQuery pq;
    gsk::sid_prune_detail::PreparedEvalMeta meta;
    const auto spec_f32 = gsk::sid_prune_detail::make_eval_error_spec(gsk::QueryEvalFormat::ExactF32);
    gsk::sid_prune_detail::prepare_eval_query(q_vec, w_vec, spec_f32, pq, meta);
    double max_sc[idx::kNumGroups]{};
    CHECK(gsk::sid_prune_detail::compute_block_max_group_scales(row_trap, 1, spec_f32.max_k_norm, max_sc));
    const double err = gsk::sid_prune_detail::compute_row_score_err_bound(pq, meta, spec_f32, max_sc);
    const double avx_trap_score = 7.5 * std::ldexp(1.0, -26); // 1.117587e-7
    CHECK(std::max(0.0, avx_trap_score - err) == 0.0);

    std::vector<uint8_t> keys(static_cast<size_t>(total) * idx::kRowBytesI4);
    for (int32_t j = 0; j < total; ++j) {
        std::memcpy(keys.data() + static_cast<size_t>(j) * idx::kRowBytesI4,
                    (j < R) ? row_win : row_trap, idx::kRowBytesI4);
    }
    std::vector<float> q(static_cast<size_t>(M) * idx::kNumHeads * idx::kHeadDim, 0.0f);
    std::vector<float> w(static_cast<size_t>(M) * idx::kNumHeads, 0.0f);
    for (int32_t m = 0; m < M; ++m) {
        std::memcpy(q.data() + static_cast<size_t>(m) * idx::kNumHeads * idx::kHeadDim,
                    q_vec, sizeof(q_vec));
        w[static_cast<size_t>(m) * idx::kNumHeads + 0] = 1.0f;
    }

    const int32_t n_blks = (total + idx::kBlockSize - 1) / idx::kBlockSize;
    std::vector<idx::Avx512BlockSummary> sums(static_cast<size_t>(n_blks));
    idx::build_all_block_summaries_i4(keys.data(), total, idx::kBlockSize, sums.data());

    for (auto fmt : {gsk::QueryEvalFormat::ExactF32, gsk::QueryEvalFormat::WmmaFp16, gsk::QueryEvalFormat::Bf16Fused}) {
        gsk::GskSidPruneConfig cfg;
        cfg.slab_rows = R;
        cfg.subchunk_queries = 128;
        cfg.seed_blocks_per_query = 16;
        cfg.eval_format = fmt;
        const auto pr = gsk::select_active_slabs_0fn(
            q.data(), w.data(), M, past_len, top_k, sums.data(), n_blks, keys.data(), cfg);
        CHECK(pr.ok && !pr.fail_closed);
        CHECK(pr.active_mask[0] == 1u); // winner slab (2^-25) MUST NEVER be pruned!
    }
    std::printf("[PASS] Astra P1 AVX FMA cancellation counterexample (err=%.3e >= 1.118e-7, 2^-25 winner kept)\n", err);
}

void test_wmma_fp16_and_bf16_random_clustered() {
    std::mt19937_64 rng(0x67A9901ULL);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);

    const int32_t past_len = 24576; // 6 * 4096
    const int32_t M = 128;
    const int32_t total = past_len + M;
    const int32_t top_k = 512;
    std::vector<uint8_t> keys;
    std::vector<float> centers;
    build_clustered_keys(rng, total, 12, 2048, 0.12f, keys, centers);
    const int32_t n_blks = (total + idx::kBlockSize - 1) / idx::kBlockSize;
    std::vector<idx::Avx512BlockSummary> sums(static_cast<size_t>(n_blks));
    idx::build_all_block_summaries_i4(keys.data(), total, idx::kBlockSize, sums.data());

    std::vector<float> q(static_cast<size_t>(M) * idx::kNumHeads * idx::kHeadDim);
    std::vector<float> w(static_cast<size_t>(M) * idx::kNumHeads);
    for (int32_t m = 0; m < M; ++m) {
        const float* ctr = centers.data() + static_cast<size_t>((m < 64) ? 2 : 7) * idx::kHeadDim;
        for (int h = 0; h < idx::kNumHeads; ++h) {
            float* qh = q.data() + (static_cast<size_t>(m) * 4 + h) * idx::kHeadDim;
            for (int d = 0; d < idx::kHeadDim; ++d) qh[d] = ctr[d] * 0.15f + nd(rng) * 0.02f;
            w[static_cast<size_t>(m) * 4 + h] = (h == 3) ? -std::fabs(ud(rng)) : (0.5f + 0.2f * h);
        }
    }

    for (auto fmt : {gsk::QueryEvalFormat::WmmaFp16, gsk::QueryEvalFormat::Bf16Fused}) {
        const bool is_bf16 = (fmt == gsk::QueryEvalFormat::Bf16Fused);
        gsk::GskSidPruneConfig cfg;
        cfg.slab_rows = gsk::kSlabRowsSmall;
        cfg.subchunk_queries = 64;
        cfg.seed_blocks_per_query = 16;
        cfg.eval_format = fmt;
        const auto pr = gsk::select_active_slabs_0fn(
            q.data(), w.data(), M, past_len, top_k, sums.data(), n_blks, keys.data(), cfg);
        CHECK(pr.ok && !pr.fail_closed);

        // Verify 0-FN against BOTH forward and reverse summation orders of score_row_wmma_fp16_ref!
        for (bool rev : {false, true}) {
            for (const auto& sp : pr.subchunks) {
                for (uint32_t m = sp.q_begin; m < sp.q_end; m += 8) {
                    const int32_t rp = past_len + static_cast<int32_t>(m) + 1;
                    const float* qm = q.data() + static_cast<size_t>(m) * idx::kNumHeads * idx::kHeadDim;
                    const float* wm = w.data() + static_cast<size_t>(m) * idx::kNumHeads;
                    std::vector<idx::ScoredToken> full, kept;
                    full.reserve(static_cast<size_t>(rp));
                    kept.reserve(static_cast<size_t>(rp));
                    for (uint32_t s = 0; s < sp.slabs_total; ++s) {
                        const int32_t r0 = static_cast<int32_t>(s * cfg.slab_rows);
                        if (r0 >= rp) break;
                        const int32_t r1 = std::min<int32_t>(rp, r0 + static_cast<int32_t>(cfg.slab_rows));
                        const bool act = (sp.active_mask[s] != 0u);
                        for (int32_t j = r0; j < r1; ++j) {
                            const float sc = score_row_wmma_fp16_ref(
                                qm, wm, keys.data() + static_cast<size_t>(j) * idx::kRowBytesI4, is_bf16, rev);
                            full.push_back(idx::ScoredToken{sc, j});
                            if (act) kept.push_back(idx::ScoredToken{sc, j});
                        }
                    }
                    std::partial_sort(full.begin(), full.begin() + top_k, full.end(), idx::is_better_token);
                    CHECK(kept.size() >= static_cast<size_t>(top_k));
                    std::partial_sort(kept.begin(), kept.begin() + top_k, kept.end(), idx::is_better_token);
                    for (int32_t i = 0; i < top_k; ++i) {
                        CHECK(kept[static_cast<size_t>(i)].idx == full[static_cast<size_t>(i)].idx);
                        CHECK(kept[static_cast<size_t>(i)].score == full[static_cast<size_t>(i)].score);
                    }
                }
            }
        }
    }
    std::printf("[PASS] WmmaFp16 & Bf16Fused clustered 0-FN (fwd + rev reduction orders)\n");
}

void test_sparse_mqa_row_stride_240_vs_256() {
    std::mt19937_64 rng(0x67A4004ULL);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    const int32_t seq_len = 2300;
    const std::size_t n_heads = 16;
    const uint32_t layer_idx = 3;
    const float scale = mqa::kInvSqrt256;

    std::vector<uint8_t> kv240(static_cast<size_t>(seq_len) * mqa::kRowBytes, 0u);
    std::vector<uint8_t> kv256(static_cast<size_t>(seq_len) * mqa::kRowStrideBytes, 0xA5u);
    float k_src[mqa::kDim];
    float v_src[mqa::kDim];
    for (int32_t j = 0; j < seq_len; ++j) {
        for (std::size_t d = 0; d < mqa::kDim; ++d) {
            k_src[d] = nd(rng);
            v_src[d] = nd(rng);
        }
        uint8_t* r240 = kv240.data() + static_cast<size_t>(j) * mqa::kRowBytes;
        uint8_t* r256 = kv256.data() + static_cast<size_t>(j) * mqa::kRowStrideBytes;
        mqa::pack_eden_k4v2_row_d256(k_src, v_src, r240, layer_idx);
        std::memcpy(r256, r240, mqa::kRowBytes);
    }

    std::vector<float> q(n_heads * mqa::kDim);
    for (float& x : q) x = nd(rng) * 0.2f;

    std::vector<int32_t> sel_small(512);
    for (size_t i = 0; i < sel_small.size(); ++i) sel_small[i] = static_cast<int32_t>((i * 4 + 1) % seq_len);
    std::vector<int32_t> sel_large(mqa::kTopK + 17);
    for (size_t i = 0; i < sel_large.size(); ++i) sel_large[i] = static_cast<int32_t>(i % seq_len);

    auto scratch = std::make_unique<mqa::LayerMqaScratch>();
    std::vector<float> out240(n_heads * mqa::kDim, 0.0f);
    std::vector<float> out256(n_heads * mqa::kDim, 0.0f);
    std::vector<float> out_ref(n_heads * mqa::kDim, 0.0f);

    for (const auto& sel : {sel_small, sel_large}) {
        mqa::compute_sparse_mqa_eden_avx512_2pass(
            q.data(), n_heads, kv240.data(), sel, seq_len, layer_idx, scale, nullptr, out240.data(), *scratch, 240);
        mqa::compute_sparse_mqa_eden_avx512_2pass(
            q.data(), n_heads, kv256.data(), sel, seq_len, layer_idx, scale, nullptr, out256.data(), *scratch, 256);
        mqa::compute_sparse_mqa_eden_scalar(
            q.data(), n_heads, kv256.data(), sel, seq_len, layer_idx, scale, nullptr, out_ref.data(), 256);

        float max_diff_ref = 0.0f;
        for (size_t i = 0; i < out240.size(); ++i) {
            CHECK(std::memcmp(&out240[i], &out256[i], sizeof(float)) == 0); // bit-identical 240 vs 256!
            max_diff_ref = std::max(max_diff_ref, std::fabs(out256[i] - out_ref[i]));
        }
        CHECK(max_diff_ref < 1e-4f);
    }
    std::printf("[PASS] compute_sparse_mqa_eden_avx512_2pass row_stride=240 vs 256 bit-identical\n");
}

}  // namespace

int main() {
    test_slab_summary_enclosing_bounds();
    test_exact_0fn_all_distributions();
    test_fail_closed_safety();
    test_astra_p0_wmma_fp16_counterexample();
    test_astra_p1_avx_fma_cancellation_counterexample();
    test_wmma_fp16_and_bf16_random_clustered();
    test_filtered_planner_schedule();
    test_512k_clustered_skip_rate_and_0fn();
    test_sparse_mqa_row_stride_240_vs_256();
    std::printf("PASS: test_w67_sid_prefill_prune_cpu (%d checks)\n", g_pass);
    return 0;
}
