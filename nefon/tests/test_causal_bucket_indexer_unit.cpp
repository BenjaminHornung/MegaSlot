// ============================================================================
// test_causal_bucket_indexer_unit.cpp  (W32C-4 / WP#11 + WP#12 Track 4)
// Exhaustive CPU proof + pruning benchmark:
//   - 138K keys = 2 completed 64K epochs + 10,240 active-tail keys
//   - clustered + low-rank + random-noise keys, signed w_h
//   - 200 queries, strict FN=0 Top-2048 recall and 0 causal leaks
//   - Stage-1 Ball-CS + Stage-2 U_split pruning rate and CPU latency
// Build/run:
//   g++ -std=c++20 -O3 -march=native -Wall -Wextra -Werror -Inefon/include nefon/tests/test_causal_bucket_indexer_unit.cpp -o /tmp/w32c_4_test && /tmp/w32c_4_test
// ============================================================================

#include "nemochonk_causal_bucket_indexer.cuh"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace cb = hf::nemochonk::causal_bucket;

static void fail(const char* expr, const char* file, int line) {
    std::fprintf(stderr, "FAIL %s at %s:%d\n", expr, file, line);
    std::exit(1);
}
#define REQUIRE(cond) do { if (!(cond)) fail(#cond, __FILE__, __LINE__); } while (0)

static constexpr int kTopK     = 2048;
static constexpr int kEpoch    = static_cast<int>(cb::kEpochTokens);
static constexpr int kN        = 138 * 1024; // 141,312 = 2*65,536 + 10,240
static constexpr int kTail     = kN - 2 * kEpoch;

struct Rng {
    std::mt19937_64 g;
    explicit Rng(uint64_t seed) : g(seed) {}
    float normal(float sigma = 1.0f) {
        std::normal_distribution<float> nd(0.0f, sigma);
        return nd(g);
    }
    uint32_t uniform(uint32_t n) {
        std::uniform_int_distribution<uint32_t> ud(0u, n - 1u);
        return ud(g);
    }
};

static std::array<float, cb::kDim> gen_unique_bucket_vec(
    const cb::Epoch64kSemanticPacker& packer,
    std::array<bool, cb::kSimHashBuckets>& used,
    Rng& rng, float sigma, int support_dims)
{
    for (int tries = 0; tries < 100000; ++tries) {
        std::array<float, cb::kDim> v{};
        for (int d = 0; d < support_dims; ++d) v[d] = rng.normal(sigma);
        const uint32_t code = packer.bucket_for_key(v.data());
        if (!used[code]) {
            used[code] = true;
            return v;
        }
    }
    fail("could not find unique SimHash bucket vector", __FILE__, __LINE__);
    return {};
}

static void generate_keys(
    const cb::Epoch64kSemanticPacker& packer,
    Rng& rng,
    std::vector<float>& keys_flat)
{
    keys_flat.assign(static_cast<std::size_t>(kN) * cb::kDim, 0.0f);

    std::array<std::array<float, cb::kDim>, 64> dense_centers{};
    std::array<bool, cb::kSimHashBuckets> used_dense{};
    for (int c = 0; c < 64; ++c) {
        dense_centers[c] = gen_unique_bucket_vec(packer, used_dense, rng, 1.0f, cb::kDim);
    }
    std::array<std::array<float, cb::kDim>, 16> lowrank_protos{};
    std::array<bool, cb::kSimHashBuckets> used_low{};
    for (int p = 0; p < 16; ++p) {
        lowrank_protos[p] = gen_unique_bucket_vec(packer, used_low, rng, 1.0f, 16);
    }

    for (int pos = 0; pos < kN; ++pos) {
        const int e = pos / kEpoch;
        const int local = pos - e * kEpoch;
        const int epoch_len = (e < 2) ? kEpoch : kTail;
        const int low_n = epoch_len / 10;
        const int noise_start = epoch_len - epoch_len / 10;
        float* kp = keys_flat.data() + static_cast<std::size_t>(pos) * cb::kDim;

        if (local < low_n) {
            // Low-rank sparse (support 16 dims), prototype chosen by position.
            const int p = local % 16;
            for (int d = 0; d < 16; ++d) kp[d] = lowrank_protos[p][d] + rng.normal(0.035f);
        } else if (local >= noise_start) {
            // Random-noise full-rank keys.
            for (int d = 0; d < cb::kDim; ++d) kp[d] = rng.normal(0.65f);
        } else {
            // Clustered keys with small residual noise around semantic centers.
            const int c = local % 64;
            for (int d = 0; d < cb::kDim; ++d) {
                kp[d] = dense_centers[c][d] + rng.normal(0.045f);
            }
        }
    }
}

struct Query {
    std::array<float, cb::kHeads * cb::kDim> q{};
    std::array<float, cb::kHeads> w{};
};

static Query generate_query(Rng& rng, int qi) {
    static constexpr float kWeights[4][4] = {
        { +1.00f, -0.60f, +0.80f, -0.40f },
        { -0.70f, +1.10f, +0.50f, -0.90f },
        { +0.90f, +0.70f, -1.00f, -0.50f },
        { -1.00f, +0.80f, -0.60f, +0.90f },
    };
    Query qu;
    for (int h = 0; h < 4; ++h) {
        qu.w[h] = kWeights[qi & 3][h];
        for (int d = 0; d < cb::kDim; ++d) {
            qu.q[static_cast<std::size_t>(h) * cb::kDim + d] = rng.normal(0.30f);
        }
    }
    return qu;
}

struct TopCmp {
    bool operator()(const std::pair<double, int32_t>& a,
                    const std::pair<double, int32_t>& b) const noexcept {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    }
};

int main() {
    static_assert(cb::kEpochTokens == 65536u, "64K epoch");
    static_assert(cb::kEpochBucketMetaBytes == 144u, "metadata bytes");
    std::printf("W32C-4 causal bucket indexer unit test: N=%d (2*64K=%d + tail=%d), topk=%d, 200 queries\n",
                kN, 2 * kEpoch, kTail, kTopK);
    REQUIRE(kTail == 10240);

    cb::Epoch64kSemanticPacker packer(0xC0FFEE123456789ULL);
    Rng rng(0xDEADBEEFCAFEBABEULL);
    std::vector<float> keys;
    generate_keys(packer, rng, keys);
    std::vector<int32_t> positions(static_cast<std::size_t>(kN));
    for (int i = 0; i < kN; ++i) positions[static_cast<std::size_t>(i)] = i;

    const auto tp0 = std::chrono::steady_clock::now();
    const cb::PackedCorpus corpus = packer.pack(positions, keys);
    const auto tp1 = std::chrono::steady_clock::now();
    const double pack_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

    REQUIRE(corpus.n_keys() == static_cast<std::size_t>(kN));
    REQUIRE(corpus.n_blocks() > 0);
    REQUIRE(corpus.n_epochs_present == 3u);
    REQUIRE(corpus.n_completed_epochs == 2u);
    for (std::size_t bi = 0; bi < corpus.n_blocks(); ++bi) {
        const auto& bm = corpus.metas[bi];
        REQUIRE(bm.radius >= 0.0f);
        REQUIRE(std::isfinite(bm.radius));
        REQUIRE(bm.c_scale > 0.0f);
        REQUIRE(bm.min_pos <= bm.max_pos);
    }
    std::size_t blocks_ep[3] = {0, 0, 0};
    for (std::size_t bi = 0; bi < corpus.n_blocks(); ++bi) {
        const uint32_t e = corpus.block_epochs[bi];
        REQUIRE(e < 3u);
        ++blocks_ep[e];
        REQUIRE(corpus.block_epoch_completed[bi] == (e < 2u ? 1u : 0u));
    }
    REQUIRE(blocks_ep[0] > 0 && blocks_ep[1] > 0 && blocks_ep[2] > 0);
    std::printf("  pack: %zu keys -> %zu blocks (ep0=%zu ep1=%zu ep2=%zu), completed_epochs=%u, pack_ms=%.1f\n",
                corpus.n_keys(), corpus.n_blocks(), blocks_ep[0], blocks_ep[1], blocks_ep[2],
                corpus.n_completed_epochs, pack_ms);

    // ---- Direct certified-bound stress (arbitrary signed w_h) ----
    Rng srng(0xABCDEF0123456789ULL);
    uint64_t direct_bound_checks = 0;
    for (int t = 0; t < 3000; ++t) {
        std::array<float, cb::kHeads * cb::kDim> q{};
        std::array<float, cb::kHeads> w{};
        std::array<float, cb::kDim> k{};
        std::array<float, cb::kDim> c{};
        for (auto& x : q) x = srng.normal(0.35f);
        for (auto& x : w) x = srng.normal(0.8f);
        for (auto& x : k) x = srng.normal(0.8f);
        for (auto& x : c) x = srng.normal(0.8f);
        const double exact = cb::exact_relu_score_signed(q.data(), w.data(), k.data());
        const double ub_ball = cb::ball_cs_upper_bound_signed(
            q.data(), w.data(), k.data(), 0.0);
        REQUIRE(ub_ball >= exact);
        const double ub_split = cb::u_split_upper_bound_signed(
            q.data(), w.data(), k.data());
        REQUIRE(ub_split >= exact);
        ++direct_bound_checks;
        ++direct_bound_checks;
    }
    // Quantized block Ball-CS proof on random blocks from the packed corpus.
    Rng brng(0x1122334455667788ULL);
    for (int t = 0; t < 600; ++t) {
        const std::size_t bi = static_cast<std::size_t>(brng.uniform(
            static_cast<uint32_t>(corpus.n_blocks())));
        const auto& bm = corpus.metas[bi];
        const uint32_t off = corpus.key_offsets[bi];
        const uint32_t cnt = corpus.key_counts[bi];
        std::array<float, cb::kHeads * cb::kDim> q{};
        std::array<float, cb::kHeads> w{};
        for (auto& x : q) x = brng.normal(0.35f);
        for (auto& x : w) x = brng.normal(0.8f);
        const double ub = cb::ball_cs_upper_bound_signed(q.data(), w.data(), bm);
        for (uint32_t j = 0; j < cnt; ++j) {
            const float* kp = corpus.keys.data() + static_cast<std::size_t>(off + j) * cb::kDim;
            const double exact = cb::exact_relu_score_signed(q.data(), w.data(), kp);
            REQUIRE(ub >= exact);
        }
        ++direct_bound_checks;
    }
    std::printf("  direct certified bound checks: %llu (0 violations)\n",
                static_cast<unsigned long long>(direct_bound_checks));

    // ---- 200-query end-to-end proof + pruning benchmark ----
    const std::size_t n_blocks = corpus.n_blocks();
    std::vector<std::pair<double, int32_t>> ref_pairs;
    std::vector<std::pair<double, int32_t>> survivor_pairs;
    ref_pairs.reserve(static_cast<std::size_t>(kN));
    survivor_pairs.reserve(static_cast<std::size_t>(kN));
    std::vector<uint32_t> full_blocks, boundary_blocks, selected;
    full_blocks.reserve(n_blocks);
    boundary_blocks.reserve(n_blocks);
    selected.reserve(n_blocks);
    std::vector<int32_t> ref_top, got_top;
    ref_top.reserve(kTopK);
    got_top.reserve(kTopK);

    const TopCmp cmp{};
    uint64_t blocks_total = 0, blocks_completed_epoch = 0, blocks_active = 0;
    uint64_t blocks_future = 0, blocks_bound_pruned = 0;
    uint64_t blocks_selected = 0, blocks_boundary_selected = 0;
    uint64_t keys_considered = 0, keys_usplit_pruned = 0, keys_exact_scored = 0;
    uint64_t boundary_blocks_seen = 0;
    uint64_t causal_leaks = 0;
    uint64_t queries_ok = 0;
    double t_ref_us = 0.0, t_s1_us = 0.0, t_s2_us = 0.0;

    constexpr int kQueries = 200;
    for (int qi = 0; qi < kQueries; ++qi) {
        const Query qu = generate_query(rng, qi);
        const uint32_t q_pos = static_cast<uint32_t>(
            2 * kEpoch + (qi * (kTail - 1)) / (kQueries - 1));
        const uint32_t q_epoch = q_pos / cb::kEpochTokens;
        REQUIRE(q_epoch == 2u);

        // Brute-force exact reference Top-2048 over causal keys 0..q_pos.
        const auto tr0 = std::chrono::steady_clock::now();
        ref_pairs.clear();
        for (int32_t pos = 0; pos <= static_cast<int32_t>(q_pos); ++pos) {
            const float* kp = keys.data() + static_cast<std::size_t>(pos) * cb::kDim;
            const double sc = cb::exact_relu_score_signed(
                qu.q.data(), qu.w.data(), kp);
            ref_pairs.emplace_back(sc, pos);
        }
        REQUIRE(ref_pairs.size() >= static_cast<std::size_t>(kTopK));
        std::nth_element(ref_pairs.begin(), ref_pairs.begin() + (kTopK - 1),
                         ref_pairs.end(), cmp);
        const double tau = ref_pairs[static_cast<std::size_t>(kTopK - 1)].first;
        ref_top.clear();
        for (int j = 0; j < kTopK; ++j) {
            ref_top.push_back(ref_pairs[static_cast<std::size_t>(j)].second);
        }
        const auto tr1 = std::chrono::steady_clock::now();
        t_ref_us += std::chrono::duration<double, std::micro>(tr1 - tr0).count();

        // Stage-1 Ball-CS block screen.
        full_blocks.clear();
        boundary_blocks.clear();
        selected.clear();
        const auto ts1 = std::chrono::steady_clock::now();
        for (std::size_t bi = 0; bi < n_blocks; ++bi) {
            ++blocks_total;
            const auto& bm = corpus.metas[bi];
            const uint32_t be = corpus.block_epochs[bi];
            if (be < q_epoch) {
                ++blocks_completed_epoch;
                REQUIRE(bm.max_pos <= static_cast<int32_t>(q_pos));
                const double ub = cb::ball_cs_upper_bound_signed(
                    qu.q.data(), qu.w.data(), bm);
                if (ub < tau) ++blocks_bound_pruned;
                else full_blocks.push_back(static_cast<uint32_t>(bi));
            } else {
                ++blocks_active;
                const int st = cb::block_causal_state(corpus, bi, q_pos);
                if (st < 0) {
                    ++blocks_future;
                    continue;
                }
                if (st == 0) ++boundary_blocks_seen;
                const double ub = cb::ball_cs_upper_bound_signed(
                    qu.q.data(), qu.w.data(), bm);
                if (ub < tau) {
                    ++blocks_bound_pruned;
                    continue;
                }
                if (st == 1) full_blocks.push_back(static_cast<uint32_t>(bi));
                else boundary_blocks.push_back(static_cast<uint32_t>(bi));
            }
        }
        selected.insert(selected.end(), full_blocks.begin(), full_blocks.end());
        selected.insert(selected.end(), boundary_blocks.begin(), boundary_blocks.end());
        blocks_selected += selected.size();
        blocks_boundary_selected += boundary_blocks.size();
        const auto ts1e = std::chrono::steady_clock::now();
        t_s1_us += std::chrono::duration<double, std::micro>(ts1e - ts1).count();

        // Stage-2 U_split screen + exact 4-head ReLU rescore.
        survivor_pairs.clear();
        const auto ts2 = std::chrono::steady_clock::now();
        const cb::SplitSignQueries split = cb::build_split_sign_queries(
            qu.q.data(), qu.w.data());
        auto eval_key = [&](uint32_t off, uint32_t local) {
            const float* kp = corpus.keys.data() +
                              static_cast<std::size_t>(off + local) * cb::kDim;
            ++keys_considered;
            const double ub2 = cb::u_split_upper_bound_signed(split, kp);
            if (ub2 < tau) {
                ++keys_usplit_pruned;
                return;
            }
            ++keys_exact_scored;
            const int32_t kpos = corpus.key_positions[off + local];
            const double sc = cb::exact_relu_score_signed(
                qu.q.data(), qu.w.data(), kp);
            REQUIRE(ub2 >= sc);
            if (sc >= tau) survivor_pairs.emplace_back(sc, kpos);
        };
        for (const uint32_t bi : selected) {
            const bool full_epoch = (corpus.block_epochs[bi] < q_epoch);
            const bool full_block = full_epoch ||
                (static_cast<uint32_t>(corpus.metas[bi].max_pos) <= q_pos);
            const uint32_t off = corpus.key_offsets[bi];
            const uint32_t cnt = corpus.key_counts[bi];
            if (full_epoch || full_block) {
                // Completed epochs: zero per-key causal branches.
                for (uint32_t local = 0; local < cnt; ++local) eval_key(off, local);
            } else {
                for (uint32_t local = 0; local < cnt; ++local) {
                    if (static_cast<uint32_t>(corpus.key_positions[off + local]) > q_pos) {
                        continue;
                    }
                    eval_key(off, local);
                }
            }
        }
        const auto ts2e = std::chrono::steady_clock::now();
        t_s2_us += std::chrono::duration<double, std::micro>(ts2e - ts2).count();

        REQUIRE(survivor_pairs.size() >= static_cast<std::size_t>(kTopK));
        std::nth_element(survivor_pairs.begin(), survivor_pairs.begin() + (kTopK - 1),
                         survivor_pairs.end(), cmp);
        got_top.clear();
        for (int j = 0; j < kTopK; ++j) {
            const int32_t pos = survivor_pairs[static_cast<std::size_t>(j)].second;
            if (static_cast<uint32_t>(pos) > q_pos) ++causal_leaks;
            got_top.push_back(pos);
        }
        // Exact Top-2048 recall set equality (FN=0) + zero causal leaks.
        std::vector<int32_t> ref_sorted = ref_top;
        std::vector<int32_t> got_sorted = got_top;
        std::sort(ref_sorted.begin(), ref_sorted.end());
        std::sort(got_sorted.begin(), got_sorted.end());
        REQUIRE(got_sorted == ref_sorted);
        for (const int32_t p : got_top) REQUIRE(static_cast<uint32_t>(p) <= q_pos);
        ++queries_ok;
    }

    REQUIRE(queries_ok == static_cast<uint64_t>(kQueries));
    REQUIRE(causal_leaks == 0u);
    REQUIRE(boundary_blocks_seen > 0u);
    REQUIRE(blocks_bound_pruned > 0u);
    REQUIRE(keys_usplit_pruned > 0u);
    REQUIRE(blocks_boundary_selected > 0u);

    const uint64_t blocks_skipped = blocks_future + blocks_bound_pruned;
    const uint64_t blocks_causal_considered = blocks_total - blocks_future;
    std::printf("  queries: %llu/%d exact Top-%d recall (FN violations=0), causal_leaks=%llu\n",
                static_cast<unsigned long long>(queries_ok), kQueries, kTopK,
                static_cast<unsigned long long>(causal_leaks));
    std::printf("  Stage-1 Ball-CS: blocks=%llu skipped_total=%llu (%.2f%%) "
                "[future=%llu bound_pruned=%llu = %.2f%% of causal-considered] "
                "completed_epoch_blocks=%llu (zero per-key causal branches) "
                "boundary_blocks_seen=%llu boundary_surviving=%llu\n",
                static_cast<unsigned long long>(blocks_total),
                static_cast<unsigned long long>(blocks_skipped),
                100.0 * static_cast<double>(blocks_skipped) / static_cast<double>(blocks_total),
                static_cast<unsigned long long>(blocks_future),
                static_cast<unsigned long long>(blocks_bound_pruned),
                100.0 * static_cast<double>(blocks_bound_pruned) /
                    static_cast<double>(blocks_causal_considered),
                static_cast<unsigned long long>(blocks_completed_epoch),
                static_cast<unsigned long long>(boundary_blocks_seen),
                static_cast<unsigned long long>(blocks_boundary_selected));
    std::printf("  Stage-2 U_split: selected_blocks=%llu keys_considered=%llu "
                "usplit_pruned=%llu (%.2f%%) exact_scored=%llu (%.2f%%)\n",
                static_cast<unsigned long long>(blocks_selected),
                static_cast<unsigned long long>(keys_considered),
                static_cast<unsigned long long>(keys_usplit_pruned),
                100.0 * static_cast<double>(keys_usplit_pruned) /
                    static_cast<double>(keys_considered),
                static_cast<unsigned long long>(keys_exact_scored),
                100.0 * static_cast<double>(keys_exact_scored) /
                    static_cast<double>(keys_considered));
    std::printf("  CPU latency (avg/query): reference_bruteforce=%.1f us | "
                "Stage1_BallCS=%.1f us | Stage2_U_split+rescore=%.1f us | "
                "pruning_total=%.1f us\n",
                t_ref_us / kQueries, t_s1_us / kQueries, t_s2_us / kQueries,
                (t_s1_us + t_s2_us) / kQueries);
    std::printf("ALL W32C-4 CAUSAL BUCKET INDEXER TESTS PASSED (FN=0, leaks=0)\n");
    return 0;
}

