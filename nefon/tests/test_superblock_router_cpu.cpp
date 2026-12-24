// ============================================================================
// W7-20 — CPU Unit Tests (ASan + UBSan, 0% GPU)
// Tests:
//   1. SuperblockMoEDispatchPlan on Core v6 (E=352, K_e=6, H_latent=768,
//      d_ff=2048) and Core v7 (E=512, K_e=6, H_latent=768, d_ff=2048), plus
//      stock E=512 K_e=10, with Zipfian routing (s=1.0, M=4096):
//      - WMMA-16 occupancy vs chunk=512 baseline & padded-FLOP overhead
//      - Zero empty-expert descriptors (count > 0)
//      - Multi-superblock splitting (M = 0, 1, 512, 2048, 4096, 5000, 8192)
//      - Zero heap allocations in hot loops (storage pointer invariance)
//      - Exact scatter_weighted_accumulate & grouped MoE equivalence
//        (max_abs < 1e-6) vs naive per-token MoE order for E=352 and E=512
//   2. SpecForkGdp7SlotAdapter:
//      - 0 B extra VRAM, exact parent_state_idx[7], dsa_causal_mask_bits[7],
//        and position_offset[7] = {0, 1, 2, 3, 1, 2, 3}
//      - Exact CommitPlan across ALL 7 outcomes (Branch A accepts 0/1/2/3,
//        Branch B salvages 1/2/3 on a_1 rejection) via both greedy &
//        SpecForkVerifier::verify() paths
//      - Multi-round simulated GDP-H3 linear-recurrence state machine
//        (S_t = alpha * S_{t-1} + k_t v_t^T) + DSA tree-KV cache proving
//        bit-exact (0 ULP, memcmp==0) equivalence to sequential golden decode
//        with 0 state corruption and 0 leaked Branch A KV tokens!
// ============================================================================

#include "nemochonk_superblock_router.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace {

using namespace hf::nemochonk::v7_dispatch;
using namespace hf::nemochonk::specfork;

int g_pass = 0;
int g_fail = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

struct ReportMetrics {
    double v6_occ_4096          = 0.0;
    double v6_occ_512           = 0.0;
    double v6_gain_pp           = 0.0;
    double v6_flop_overhead_pct = 0.0;
    double v6_flop_red_pct      = 0.0;
    double v6_max_abs_drift     = 0.0;

    double v7_occ_4096          = 0.0;
    double v7_occ_512           = 0.0;
    double v7_gain_pp           = 0.0;
    double v7_flop_overhead_pct = 0.0;
    double v7_flop_red_pct      = 0.0;
    double v7_max_abs_drift     = 0.0;

    double v7_k10_occ_4096      = 0.0;
    double v7_k10_occ_512       = 0.0;
    double v7_k10_gain_pp       = 0.0;

    uint32_t specfork_rounds    = 0u;
    uint32_t specfork_tokens    = 0u;
    double   gdp_max_state_err  = 0.0;
    double   dsa_max_attn_err   = 0.0;
    uint32_t leaked_branch_a_kv = 0u;
};

// Generate exact Zipf(s) top-K routing assignments without duplicate experts per token.
// Weights are positive and normalized per token; expert order per token is unsorted
// (sampled rank order) so grouped vs naive summation exercises genuine non-trivial reordering.
void generate_zipf_routes(uint32_t              num_tokens,
                          uint32_t              top_k,
                          uint32_t              num_experts,
                          double                zipf_s,
                          uint64_t              seed,
                          std::vector<uint32_t>& expert_ids,
                          std::vector<float>&    weights,
                          uint32_t              active_cap = 0u) {
    SplitMix64 rng(seed);
    const uint32_t pool = (active_cap > 0u && active_cap <= num_experts) ? active_cap : num_experts;

    std::vector<double> cdf(pool, 0.0);
    double sum_p = 0.0;
    for (uint32_t r = 0u; r < pool; ++r) {
        sum_p += 1.0 / std::pow(static_cast<double>(r + 1u), zipf_s);
        cdf[r] = sum_p;
    }
    for (double& v : cdf) {
        v /= sum_p;
    }
    cdf.back() = 1.0;

    expert_ids.resize(static_cast<size_t>(num_tokens) * static_cast<size_t>(top_k));
    weights.resize(static_cast<size_t>(num_tokens) * static_cast<size_t>(top_k));
    std::vector<uint8_t> used(num_experts, 0u);

    for (uint32_t t = 0u; t < num_tokens; ++t) {
        const size_t base = static_cast<size_t>(t) * static_cast<size_t>(top_k);
        double w_sum = 0.0;
        for (uint32_t k = 0u; k < top_k; ++k) {
            uint32_t e = 0u;
            do {
                const double u = rng.next_unit();
                const auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
                e = static_cast<uint32_t>(std::distance(cdf.begin(), it));
                if (e >= pool) {
                    e = pool - 1u;
                }
            } while (used[e] != 0u);
            used[e] = 1u;
            expert_ids[base + k] = e;
            const float raw_w = 0.1f + static_cast<float>(rng.next_unit());
            weights[base + k] = raw_w;
            w_sum += static_cast<double>(raw_w);
        }
        const float inv = static_cast<float>(1.0 / w_sum);
        for (uint32_t k = 0u; k < top_k; ++k) {
            weights[base + k] *= inv;
            used[expert_ids[base + k]] = 0u;
        }
    }
}

// Deterministic nonlinear per-expert MoE FFN (squared-ReLU style projection)
// operating on latent vectors of dimension `dim`, zero heap allocations.
struct SyntheticExpertBank {
    static void eval(uint32_t expert_id,
                     const float* x_row,
                     float* y_row,
                     uint32_t dim) noexcept {
        // Compute 4 deterministic nonlinear hidden activations per expert, then project back.
        const float e_phase = 0.0137f * static_cast<float>(expert_id + 1u);
        const float scale_a = 0.45f + 0.0011f * static_cast<float>(expert_id % 97u);
        const float scale_b = -0.35f + 0.0017f * static_cast<float>((expert_id * 7u) % 89u);

        float dot0 = 0.0f;
        float dot1 = 0.0f;
        for (uint32_t c = 0u; c < dim; ++c) {
            const float w0 = std::sin(e_phase + 0.031f * static_cast<float>(c + 1u));
            const float w1 = std::cos(e_phase * 1.3f + 0.019f * static_cast<float>(c + 1u));
            dot0 += x_row[c] * w0;
            dot1 += x_row[c] * w1;
        }
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(dim));
        const float h0 = std::max(0.0f, dot0 * inv_sqrt_d);
        const float h1 = std::max(0.0f, dot1 * inv_sqrt_d);
        // Squared-ReLU with tanh clamp (matching NemoChonk's MoE activation family)
        const float a0 = std::tanh(h0 * h0) * scale_a;
        const float a1 = std::tanh(h1 * h1) * scale_b;

        for (uint32_t c = 0u; c < dim; ++c) {
            const float u0 = std::cos(e_phase * 0.7f + 0.023f * static_cast<float>(c + 1u));
            const float u1 = std::sin(e_phase * 1.1f + 0.029f * static_cast<float>(c + 1u));
            y_row[c] = a0 * u0 + a1 * u1 + 0.25f * scale_a * x_row[c];
        }
    }
};

// ============================================================================
// Test 1: SuperblockMoEDispatchPlan (Core v6 E=352 & Core v7 E=512, Zipf s=1.0)
// ============================================================================
void test_part_a_zipf_occupancy_and_descriptors(ReportMetrics& rm) {
    SuperblockMoEDispatchPlan planner(
        /*max_total_tokens=*/8192u,
        /*max_experts=*/kCoreV7NumExperts,
        /*max_top_k=*/10u,
        /*max_superblock_tokens=*/kSuperblockTileTokens);

    const auto* ptr_tiles  = planner.tiles_storage_ptr();
    const auto* ptr_descs  = planner.descriptors_storage_ptr();
    const auto* ptr_toks   = planner.sorted_token_ids_storage_ptr();
    const auto* ptr_w      = planner.sorted_weights_storage_ptr();

    // ---- 1A: Core v6 (E=352, K_e=6, H_latent=768, d_ff=2048), Zipf s=1.0, M=4096 ----
    {
        const MoEArchConfig cfg = MoEArchConfig::core_v6();
        CHECK(cfg.valid());
        CHECK(cfg.num_experts == 352u);
        CHECK(cfg.top_k == 6u);
        CHECK(cfg.latent_dim == 768u);
        CHECK(cfg.expert_ff_dim == 2048u);
        CHECK(cfg.flops_per_row() == 4ULL * 768ULL * 2048ULL);

        std::vector<uint32_t> eids;
        std::vector<float> ws;
        generate_zipf_routes(4096u, cfg.top_k, cfg.num_experts, 1.0, 0x1001ULL, eids, ws);

        const SuperblockDispatchStats st = planner.build(eids.data(), ws.data(), 4096u, cfg);
        CHECK(st.valid);
        CHECK(st.num_tokens == 4096u);
        CHECK(st.num_superblocks == 1u);
        CHECK(st.total_assignments == 4096ULL * 6ULL);
        CHECK(st.wmma_occupancy >= 0.90);
        CHECK(st.baseline_wmma_occupancy < 0.60);
        CHECK(st.occupancy_gain_pp > 40.0);
        CHECK(st.padded_flop_reduction_pct > 45.0);
        CHECK(st.padded_flop_speedup > 1.85);
        CHECK(st.active_flops == st.total_assignments * cfg.flops_per_row());
        CHECK(st.padded_flops == st.total_padded_rows * cfg.flops_per_row());
        CHECK(st.wasted_flops == st.padded_flops - st.active_flops);

        // Verify zero empty-expert descriptors and exact WMMA-16 padding invariants
        uint64_t sum_count  = 0ULL;
        uint64_t sum_padded = 0ULL;
        uint32_t prev_eid   = 0u;
        bool     first      = true;
        for (const ExpertTileDesc& d : planner.descriptors()) {
            CHECK(d.count > 0u);
            CHECK(d.expert_id < cfg.num_experts);
            CHECK(d.padded_m16 >= d.count);
            CHECK((d.padded_m16 % kWmmaTileM) == 0u);
            CHECK(d.padded_m16 - d.count < kWmmaTileM);
            CHECK(d.offset + d.count <= planner.sorted_token_ids().size());
            if (!first) {
                CHECK(d.expert_id > prev_eid);
            }
            prev_eid = d.expert_id;
            first = false;
            sum_count  += d.count;
            sum_padded += d.padded_m16;
        }
        CHECK(sum_count == st.total_assignments);
        CHECK(sum_padded == st.total_padded_rows);

        rm.v6_occ_4096          = st.wmma_occupancy;
        rm.v6_occ_512           = st.baseline_wmma_occupancy;
        rm.v6_gain_pp           = st.occupancy_gain_pp;
        rm.v6_flop_overhead_pct = st.padded_flop_overhead_pct;
        rm.v6_flop_red_pct      = st.padded_flop_reduction_pct;
    }

    // ---- 1B: Core v7 (E=512, K_e=6, H_latent=768, d_ff=2048), Zipf s=1.0, M=4096 ----
    {
        const MoEArchConfig cfg = MoEArchConfig::core_v7();
        CHECK(cfg.valid());
        CHECK(cfg.num_experts == 512u);
        CHECK(cfg.top_k == 6u);
        CHECK(cfg.latent_dim == 768u);
        CHECK(cfg.expert_ff_dim == 2048u);

        std::vector<uint32_t> eids;
        std::vector<float> ws;
        generate_zipf_routes(4096u, cfg.top_k, cfg.num_experts, 1.0, 0x2002ULL, eids, ws);

        const SuperblockDispatchStats st = planner.build(eids.data(), ws.data(), 4096u, cfg);
        CHECK(st.valid);
        CHECK(st.num_tokens == 4096u);
        CHECK(st.num_superblocks == 1u);
        CHECK(st.total_assignments == 4096ULL * 6ULL);
        // Note: For E=512, K_e=6, M=4096 (24,576 assignments across ~512 active experts),
        // the theoretical Zipf(1.0) WMMA-16 ceiling is ~87-88% vs ~36.5% at chunk=512 (+50pp!).
        CHECK(st.wmma_occupancy >= 0.86);
        CHECK(st.baseline_wmma_occupancy < 0.45);
        CHECK(st.occupancy_gain_pp > 45.0);
        CHECK(st.padded_flop_reduction_pct > 55.0);
        CHECK(st.padded_flop_speedup > 2.25);

        uint64_t sum_count = 0ULL;
        for (const ExpertTileDesc& d : planner.descriptors()) {
            CHECK(d.count > 0u);
            CHECK(d.expert_id < cfg.num_experts);
            CHECK((d.padded_m16 % kWmmaTileM) == 0u);
            CHECK(d.padded_m16 >= d.count && d.padded_m16 - d.count < kWmmaTileM);
            sum_count += d.count;
        }
        CHECK(sum_count == st.total_assignments);

        rm.v7_occ_4096          = st.wmma_occupancy;
        rm.v7_occ_512           = st.baseline_wmma_occupancy;
        rm.v7_gain_pp           = st.occupancy_gain_pp;
        rm.v7_flop_overhead_pct = st.padded_flop_overhead_pct;
        rm.v7_flop_red_pct      = st.padded_flop_reduction_pct;
    }

    // ---- 1C: Core v7 stock top_k=10 (E=512, K_e=10), Zipf s=1.0, M=4096 -> >= 90% ----
    {
        MoEArchConfig cfg = MoEArchConfig::core_v7();
        cfg.top_k = 10u;
        std::vector<uint32_t> eids;
        std::vector<float> ws;
        generate_zipf_routes(4096u, cfg.top_k, cfg.num_experts, 1.0, 0x3003ULL, eids, ws);

        const SuperblockDispatchStats st = planner.build(eids.data(), ws.data(), 4096u, cfg);
        CHECK(st.valid);
        CHECK(st.wmma_occupancy >= 0.90);
        CHECK(st.baseline_wmma_occupancy < 0.55);
        CHECK(st.occupancy_gain_pp > 40.0);

        rm.v7_k10_occ_4096 = st.wmma_occupancy;
        rm.v7_k10_occ_512  = st.baseline_wmma_occupancy;
        rm.v7_k10_gain_pp  = st.occupancy_gain_pp;
    }

    // ---- 1D: Sparse active-expert subset (64 of 512 active) skips 448 empty experts cleanly ----
    {
        const MoEArchConfig cfg = MoEArchConfig::core_v7();
        std::vector<uint32_t> eids;
        std::vector<float> ws;
        generate_zipf_routes(4096u, cfg.top_k, cfg.num_experts, 1.0, 0x4004ULL, eids, ws, /*active_cap=*/64u);

        const SuperblockDispatchStats st = planner.build(eids.data(), ws.data(), 4096u, cfg);
        CHECK(st.valid);
        CHECK(st.total_descriptors <= 64u);
        CHECK(st.total_descriptors > 0u);
        CHECK(st.wmma_occupancy >= 0.97);
        for (const ExpertTileDesc& d : planner.descriptors()) {
            CHECK(d.count > 0u);
            CHECK(d.expert_id < 64u);
        }
    }

    // Zero dynamic allocation invariance across all build() calls
    CHECK(planner.tiles_storage_ptr() == ptr_tiles);
    CHECK(planner.descriptors_storage_ptr() == ptr_descs);
    CHECK(planner.sorted_token_ids_storage_ptr() == ptr_toks);
    CHECK(planner.sorted_weights_storage_ptr() == ptr_w);
}

// ============================================================================
// Test 2: Arbitrary Chunk Splitting (0, 1, 512, 2048, 4096, 5000, 8192) & Bounds
// ============================================================================
void test_part_a_chunk_splitting_and_bounds() {
    SuperblockMoEDispatchPlan planner(8192u, kCoreV7NumExperts, 6u, kSuperblockTileTokens);
    const auto* ptr_tiles = planner.tiles_storage_ptr();
    const auto* ptr_descs = planner.descriptors_storage_ptr();
    const auto* ptr_toks  = planner.sorted_token_ids_storage_ptr();
    const auto* ptr_w     = planner.sorted_weights_storage_ptr();

    const std::array<uint32_t, 7> test_sizes = {0u, 1u, 512u, 2048u, 4096u, 5000u, 8192u};
    const MoEArchConfig cfg = MoEArchConfig::core_v7();

    for (uint32_t m_tot : test_sizes) {
        std::vector<uint32_t> eids;
        std::vector<float> ws;
        if (m_tot > 0u) {
            generate_zipf_routes(m_tot, cfg.top_k, cfg.num_experts, 1.0, 0x5500ULL + m_tot, eids, ws);
        }

        const SuperblockDispatchStats st = planner.build(
            m_tot ? eids.data() : nullptr,
            m_tot ? ws.data() : nullptr,
            m_tot, cfg);

        CHECK(st.valid);
        const uint32_t expected_tiles = (m_tot == 0u) ? 0u : ((m_tot + 4095u) / 4096u);
        CHECK(st.num_superblocks == expected_tiles);
        CHECK(planner.tiles().size() == expected_tiles);
        CHECK(st.total_assignments == static_cast<uint64_t>(m_tot) * cfg.top_k);

        // Verify tile boundaries and exact permutation of (t, k) pairs
        std::vector<uint8_t> seen(static_cast<size_t>(m_tot) * cfg.top_k, 0u);
        uint32_t covered_tokens = 0u;
        const auto toks = planner.sorted_token_ids();
        const auto wts  = planner.sorted_weights();
        const auto ks   = planner.sorted_slot_k();

        for (uint32_t ti = 0u; ti < expected_tiles; ++ti) {
            const auto& tile = planner.tiles()[ti];
            CHECK(tile.tile_index == ti);
            CHECK(tile.token_begin == covered_tokens);
            CHECK(tile.token_count > 0u && tile.token_count <= 4096u);
            covered_tokens += tile.token_count;

            for (const ExpertTileDesc& d : planner.tile_descriptors(ti)) {
                CHECK(d.count > 0u);
                for (uint32_t i = 0u; i < d.count; ++i) {
                    const uint32_t idx = d.offset + i;
                    const uint32_t tok = toks[idx];
                    const uint16_t k   = ks[idx];
                    CHECK(tok >= tile.token_begin && tok < tile.token_begin + tile.token_count);
                    CHECK(k < cfg.top_k);
                    const size_t orig = static_cast<size_t>(tok) * cfg.top_k + k;
                    CHECK(eids[orig] == d.expert_id);
                    CHECK(wts[idx] == ws[orig]); // bit-exact weight
                    CHECK(seen[orig] == 0u);
                    seen[orig] = 1u;
                }
            }
        }
        CHECK(covered_tokens == m_tot);
        for (uint8_t s : seen) {
            CHECK(s == 1u);
        }
    }

    // Bounds & error handling
    {
        std::vector<uint32_t> bad_eids(6u, 512u); // out of range for E=512
        std::vector<float> bad_ws(6u, 1.0f / 6.0f);
        const auto st_oob = planner.build(bad_eids.data(), bad_ws.data(), 1u, cfg);
        CHECK(!st_oob.valid);
        CHECK(planner.descriptors().empty());

        const auto st_null = planner.build(nullptr, bad_ws.data(), 1u, cfg);
        CHECK(!st_null.valid);

        const auto st_big = planner.build(bad_eids.data(), bad_ws.data(), 8193u, cfg);
        CHECK(!st_big.valid);
    }

    // Zero reallocation check
    CHECK(planner.tiles_storage_ptr() == ptr_tiles);
    CHECK(planner.descriptors_storage_ptr() == ptr_descs);
    CHECK(planner.sorted_token_ids_storage_ptr() == ptr_toks);
    CHECK(planner.sorted_weights_storage_ptr() == ptr_w);
}

// ============================================================================
// Test 3: Exact scatter_weighted_accumulate & Grouped vs Naive MoE Equivalence
// ============================================================================
void test_part_a_scatter_accumulate_equivalence(ReportMetrics& rm) {
    SuperblockMoEDispatchPlan planner(5000u, kCoreV7NumExperts, kCoreV6V7TopK, kSuperblockTileTokens);

    auto run_equiv_case = [&](const MoEArchConfig& cfg,
                              uint32_t num_tokens,
                              uint32_t dim,
                              uint64_t seed) -> double {
        std::vector<uint32_t> eids;
        std::vector<float> ws;
        generate_zipf_routes(num_tokens, cfg.top_k, cfg.num_experts, 1.0, seed, eids, ws);

        // Deterministic input activations in [-1.5, 1.5]
        SplitMix64 rng(seed ^ 0xA5A5A5A5ULL);
        std::vector<float> x_in(static_cast<size_t>(num_tokens) * dim);
        for (float& v : x_in) {
            v = static_cast<float>(rng.next_unit() * 3.0 - 1.5);
        }

        const auto st = planner.build(eids.data(), ws.data(), num_tokens, cfg);
        CHECK(st.valid);

        std::vector<float> y_grouped(static_cast<size_t>(num_tokens) * dim, 0.0f);
        std::vector<float> y_naive(static_cast<size_t>(num_tokens) * dim, 0.0f);
        std::vector<float> tmp_row(dim, 0.0f);

        const bool ok_g = planner.execute_grouped_moe_cpu(
            x_in.data(), y_grouped.data(), tmp_row.data(), num_tokens, dim,
            SyntheticExpertBank::eval);
        const bool ok_n = SuperblockMoEDispatchPlan::execute_naive_per_token_moe_cpu(
            x_in.data(), eids.data(), ws.data(), y_naive.data(), tmp_row.data(),
            num_tokens, cfg.top_k, dim, SyntheticExpertBank::eval);
        CHECK(ok_g);
        CHECK(ok_n);

        const double drift_exec = SuperblockMoEDispatchPlan::max_abs_diff(
            y_grouped.data(), y_naive.data(), y_grouped.size());
        CHECK(drift_exec < 1e-6);

        // Also explicitly verify scatter_weighted_accumulate() from a padded micro-batch
        // buffer where unused WMMA tail rows are poisoned with quiet_NaN.
        std::vector<float> sorted_out(static_cast<size_t>(st.total_assignments) * dim,
                                      std::numeric_limits<float>::quiet_NaN());
        const auto toks = planner.sorted_token_ids();
        for (const ExpertTileDesc& d : planner.descriptors()) {
            for (uint32_t i = 0u; i < d.count; ++i) {
                const uint32_t idx = d.offset + i;
                const uint32_t tok = toks[idx];
                SyntheticExpertBank::eval(
                    d.expert_id,
                    x_in.data() + static_cast<size_t>(tok) * dim,
                    sorted_out.data() + static_cast<size_t>(idx) * dim,
                    dim);
            }
        }
        std::vector<float> y_scatter(static_cast<size_t>(num_tokens) * dim, 0.0f);
        CHECK(planner.scatter_weighted_accumulate(sorted_out.data(), y_scatter.data(), num_tokens, dim));

        // Grouped execute and explicit scatter_weighted_accumulate must be 0.0 bit-identical!
        const double drift_g_vs_s = SuperblockMoEDispatchPlan::max_abs_diff(
            y_grouped.data(), y_scatter.data(), y_grouped.size());
        CHECK(drift_g_vs_s == 0.0);

        const double drift_s_vs_n = SuperblockMoEDispatchPlan::max_abs_diff(
            y_scatter.data(), y_naive.data(), y_scatter.size());
        CHECK(drift_s_vs_n < 1e-6);

        return std::max(drift_exec, drift_s_vs_n);
    };

    // Core v6 (E=352, K_e=6): full H_latent=768 on M=512 + M=4096 (dim=64 for fast ASan speed)
    const double d_v6_full768 = run_equiv_case(MoEArchConfig::core_v6(), 512u, kCoreV6V7LatentDim, 0x6001ULL);
    const double d_v6_4096    = run_equiv_case(MoEArchConfig::core_v6(), 4096u, 64u, 0x6002ULL);
    rm.v6_max_abs_drift       = std::max(d_v6_full768, d_v6_4096);

    // Core v7 (E=512, K_e=6): full H_latent=768 on M=512 + multi-superblock M=5000 (dim=64)
    const double d_v7_full768 = run_equiv_case(MoEArchConfig::core_v7(), 512u, kCoreV6V7LatentDim, 0x7001ULL);
    const double d_v7_5000    = run_equiv_case(MoEArchConfig::core_v7(), 5000u, 64u, 0x7002ULL);
    rm.v7_max_abs_drift       = std::max(d_v7_full768, d_v7_5000);
}

// ============================================================================
// Test 4: SpecForkGdp7SlotAdapter — Topology Mapping & ALL 7 Commit Outcomes
// ============================================================================
void test_part_b_topology_and_all_7_outcomes() {
    constexpr SpecForkGdp7SlotAdapter adapter{};
    CHECK(SpecForkGdp7SlotAdapter::extra_vram_bytes() == 0u);
    CHECK(SpecForkGdp7SlotAdapter::required_ring_slots() == 7u);

    const std::array<uint32_t, 7> toks = SpecForkGdp7SlotAdapter::pack_slot_tokens(
        /*root=*/100u, /*branch_a=*/{201u, 202u, 203u}, /*branch_b=*/{301u, 302u, 303u});

    // Check every circular base_ring_slot in [0..6]
    for (uint8_t base_ring = 0u; base_ring < 7u; ++base_ring) {
        const uint32_t base_kv = 1024u + base_ring;
        const VerifySlotPlan vp = adapter.build_verify_plan(base_kv, base_ring, toks);
        CHECK(vp.valid);
        CHECK(vp.extra_vram_bytes == 0u);

        const std::array<int8_t,  7> exp_parent = {-1, 0, 1, 2, 0, 4, 5};
        const std::array<uint8_t, 7> exp_mask   = {0x01u, 0x03u, 0x07u, 0x0Fu, 0x11u, 0x31u, 0x71u};
        const std::array<uint8_t, 7> exp_pos    = {0u, 1u, 2u, 3u, 1u, 2u, 3u};

        CHECK(vp.gdp_parent_state_idx == exp_parent);
        CHECK(vp.dsa_causal_mask_bits == exp_mask);
        CHECK(vp.position_offset == exp_pos);

        // Explicitly verify Branch B starts at base_kv + 1, NOT base_kv + 4!
        CHECK(vp.absolute_positions[0] == base_kv + 0u);
        CHECK(vp.absolute_positions[1] == base_kv + 1u);
        CHECK(vp.absolute_positions[4] == base_kv + 1u);
        CHECK(vp.absolute_positions[5] == base_kv + 2u);
        CHECK(vp.absolute_positions[6] == base_kv + 3u);

        // Verify strict mutual isolation between Branch A {1,2,3} and Branch B {4,5,6}
        for (size_t a : kBranchASlots) {
            for (size_t b : kBranchBSlots) {
                CHECK(!vp.attends_verify_slot(a, b));
                CHECK(!vp.attends_verify_slot(b, a));
            }
        }

        // Verify circular 7-slot ring indices
        CHECK(vp.gdp_parent_ring_slot[0] == base_ring);
        CHECK(vp.gdp_write_ring_slot[0]  == base_ring);
        for (size_t s = 1u; s < 7u; ++s) {
            CHECK(vp.gdp_write_ring_slot[s] == static_cast<uint8_t>((base_ring + s) % 7u));
            CHECK(vp.gdp_parent_ring_slot[s] ==
                  static_cast<uint8_t>((base_ring + static_cast<size_t>(exp_parent[s])) % 7u));
        }
    }

    // Exhaustively test ALL 7 verification outcomes via build_commit_plan_greedy
    const uint32_t base_kv = 500u;
    const uint8_t  base_ring = 5u;
    const VerifySlotPlan vp = adapter.build_verify_plan(base_kv, base_ring, toks);
    CHECK(vp.valid);

    struct OutcomeExpect {
        std::array<uint32_t, 7> argmax;
        uint8_t                 commit_slot;
        uint8_t                 num_committed;
        std::array<uint32_t, 4> committed;
        uint32_t                next_pending;
        uint32_t                new_kv_len;
        bool                    rollback_needed;
        bool                    kv_compaction_needed;
        uint8_t                 kv_copy_count;
        WinningBranch           branch;
    };

    const std::array<OutcomeExpect, 7> cases = {{
        // 0: Branch A accepts 0, residual 999 != b_1 (301) -> commit slot 0
        {{999u, 202u, 203u, 888u, 302u, 303u, 777u},
         0u, 1u, {100u, 0u, 0u, 0u}, 999u, base_kv + 1u, true, false, 0u, WinningBranch::ResidualFallback},
        // 1: Branch A accepts 1 (a_1=201), a_2 rejected (881 != 202) -> commit slot 1
        {{201u, 881u, 203u, 888u, 302u, 303u, 777u},
         1u, 2u, {100u, 201u, 0u, 0u}, 881u, base_kv + 2u, true, false, 0u, WinningBranch::BranchA},
        // 2: Branch A accepts 2 (a_1=201, a_2=202), a_3 rejected (882 != 203) -> commit slot 2
        {{201u, 202u, 882u, 888u, 302u, 303u, 777u},
         2u, 3u, {100u, 201u, 202u, 0u}, 882u, base_kv + 3u, true, false, 0u, WinningBranch::BranchA},
        // 3: Branch A accepts 3 (a_1, a_2, a_3) -> commit slot 3, bonus 888, rollback_needed=false!
        {{201u, 202u, 203u, 888u, 302u, 303u, 777u},
         3u, 4u, {100u, 201u, 202u, 203u}, 888u, base_kv + 4u, false, false, 0u, WinningBranch::BranchA},
        // 4: a_1 rejected -> x_1 == b_1 (301), b_2 rejected (771 != 302) -> commit slot 4
        {{301u, 202u, 203u, 888u, 771u, 303u, 777u},
         4u, 2u, {100u, 301u, 0u, 0u}, 771u, base_kv + 2u, true, true, 1u, WinningBranch::BranchB},
        // 5: a_1 rejected -> b_1, b_2 accepted, b_3 rejected (772 != 303) -> commit slot 5
        {{301u, 202u, 203u, 888u, 302u, 772u, 777u},
         5u, 3u, {100u, 301u, 302u, 0u}, 772u, base_kv + 3u, true, true, 2u, WinningBranch::BranchB},
        // 6: a_1 rejected -> b_1, b_2, b_3 all salvaged -> commit slot 6, bonus 777
        {{301u, 202u, 203u, 888u, 302u, 303u, 777u},
         6u, 4u, {100u, 301u, 302u, 303u}, 777u, base_kv + 4u, true, true, 3u, WinningBranch::BranchB},
    }};

    for (const auto& tc : cases) {
        const CommitPlan cp = adapter.build_commit_plan_greedy(vp, tc.argmax, /*enable_branch_b=*/true);
        CHECK(cp.valid);
        CHECK(cp.commit_slot == tc.commit_slot);
        CHECK(cp.num_committed_tokens == tc.num_committed);
        CHECK(cp.committed_token_ids == tc.committed);
        CHECK(cp.next_pending_token == tc.next_pending);
        CHECK(cp.new_kv_len == tc.new_kv_len);
        CHECK(cp.rollback_needed == tc.rollback_needed);
        CHECK(cp.kv_compaction_needed == tc.kv_compaction_needed);
        CHECK(cp.kv_copy_count == tc.kv_copy_count);
        CHECK(cp.winning_branch == tc.branch);
        CHECK(cp.new_gdp_ring_slot == static_cast<uint8_t>((base_ring + tc.commit_slot) % 7u));

        for (uint8_t i = 0u; i < cp.kv_copy_count; ++i) {
            CHECK(cp.kv_copy_src_slot[i] == static_cast<uint8_t>(4u + i));
            CHECK(cp.kv_copy_dst_offset[i] == static_cast<uint8_t>(1u + i));
        }
    }

    // Also test bridge directly from SpecForkVerifier::verify() across a Branch B salvage
    {
        SpecForkVerifier verifier(adapter.topology());
        // Vocab size = 8; root=0, a={1,2,3}, b={4,5,6}
        const std::array<uint32_t, 7> v_toks = {0u, 1u, 2u, 3u, 4u, 5u, 6u};
        const VerifySlotPlan vp_s = adapter.build_verify_plan(128u, 2u, v_toks);
        CHECK(vp_s.valid);

        SpecForkRequest req{};
        req.root_token = 0u;
        // Target puts 100% mass on b_1=4; Branch A draft puts 100% mass on a_1=1 -> deterministic Branch B salvage!
        req.root_target_probs          = {0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0};
        req.branch_a_first_draft_probs = {0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        req.branch_a_first_token       = 1u;
        req.branch_a_tail[0] = {{0,0,1,0,0,0,0,0}, {0,0,1,0,0,0,0,0}, 2u};
        req.branch_a_tail[1] = {{0,0,0,1,0,0,0,0}, {0,0,0,1,0,0,0,0}, 3u};
        req.branch_a_bonus_probs = {0,0,0,0,0,0,0,1};

        req.branch_b_first_token = 4u;
        // Salvage b_2=5, reject b_3=6 with correction token 7 -> commit_slot = 5
        req.branch_b_tail[0] = {{0,0,0,0,0,1,0,0}, {0,0,0,0,0,1,0,0}, 5u};
        req.branch_b_tail[1] = {{0,0,0,0,0,0,0,1}, {0,0,0,0,0,0,1,0}, 6u};
        req.branch_b_bonus_probs = {1,0,0,0,0,0,0,0};
        req.enable_branch_b = true;

        SplitMix64 rng(0xBEEF1234ULL);
        const SpecForkResult sr = verifier.verify(req, rng);
        CHECK(sr.valid);
        CHECK(sr.branch_b_salvaged);
        CHECK(sr.commit_slot == 5u);

        const CommitPlan cp = adapter.build_commit_plan(vp_s, sr);
        CHECK(cp.valid);
        CHECK(cp.commit_slot == 5u);
        CHECK(cp.num_committed_tokens == 3u);
        CHECK(cp.committed_token_ids[0] == 0u);
        CHECK(cp.committed_token_ids[1] == 4u);
        CHECK(cp.committed_token_ids[2] == 5u);
        CHECK(cp.next_pending_token == 7u);
        CHECK(cp.new_kv_len == 131u);
        CHECK(cp.rollback_needed);
        CHECK(cp.kv_compaction_needed);
        CHECK(cp.kv_copy_count == 2u);
        CHECK(cp.new_gdp_ring_slot == 0u); // (2 + 5) % 7 == 0
    }

    // Edge cases: duplicate b_1 == a_1 must NOT salvage Branch B; enable_branch_b=false disables salvage
    {
        const std::array<uint32_t, 7> dup_toks = {10u, 20u, 21u, 22u, 20u, 31u, 32u};
        const VerifySlotPlan vp_dup = adapter.build_verify_plan(10u, 0u, dup_toks);
        const std::array<uint32_t, 7> argmax_rej = {99u, 21u, 22u, 23u, 31u, 32u, 33u};
        const CommitPlan cp_dup = adapter.build_commit_plan_greedy(vp_dup, argmax_rej, true);
        CHECK(cp_dup.valid && cp_dup.commit_slot == 0u && cp_dup.winning_branch == WinningBranch::ResidualFallback);

        const std::array<uint32_t, 7> argmax_b = {301u, 202u, 203u, 888u, 302u, 303u, 777u};
        const CommitPlan cp_nob = adapter.build_commit_plan_greedy(vp, argmax_b, /*enable_branch_b=*/false);
        CHECK(cp_nob.valid && cp_nob.commit_slot == 0u && cp_nob.num_committed_tokens == 1u &&
              cp_nob.next_pending_token == 301u && !cp_nob.kv_compaction_needed);
    }

    // SpecForkGate integration: hard-fork distribution enables 7-slot Branch B; peaked easy distribution disables fork
    {
        SpecForkGate gate{};
        const std::vector<double> hard_fork_probs = {0.42, 0.36, 0.12, 0.06, 0.04};
        const GateDecision d_hard = gate.evaluate(hard_fork_probs);
        CHECK(d_hard.enable_fork);
        CHECK(d_hard.primary_token == 0u && d_hard.secondary_token == 1u);

        const auto gated_toks = SpecForkGdp7SlotAdapter::pack_slot_tokens(
            77u, {d_hard.primary_token, 2u, 3u}, {d_hard.secondary_token, 4u, 5u});
        const VerifySlotPlan vp_g = adapter.build_verify_plan(64u, 3u, gated_toks);
        CHECK(vp_g.valid);
        const std::array<uint32_t, 7> argmax_salvage = {1u, 2u, 3u, 9u, 4u, 5u, 8u};
        const CommitPlan cp_g = adapter.build_commit_plan_greedy(vp_g, argmax_salvage, d_hard.enable_fork);
        CHECK(cp_g.valid && cp_g.commit_slot == 6u && cp_g.winning_branch == WinningBranch::BranchB);
        CHECK(!gate.record_fork_win(true));

        const std::vector<double> easy_probs = {0.95, 0.02, 0.01, 0.01, 0.01};
        const GateDecision d_easy = gate.evaluate(easy_probs);
        CHECK(!d_easy.enable_fork);
    }
}

// ============================================================================
// Test 5: Multi-Round Simulated GDP-H3 Linear-Recurrence State Machine +
//         DSA Tree-KV Cache Bit-Exact Equivalence vs Sequential Golden Decode
// ============================================================================
struct GdpH3SimState {
    static constexpr size_t kDim = 8u; // 8x8 linear recurrence state matrix S_t
    std::array<float, kDim * kDim> S{};
};

struct DsaKvSimRow {
    static constexpr size_t kDim = 8u;
    uint32_t token_id = 0xDEADBEEFu;
    uint32_t position = 0xFFFFFFFFu;
    std::array<float, kDim> k{};
    std::array<float, kDim> v{};
};

struct DeterministicTokenProjector {
    static constexpr size_t kDim = 8u;

    static float alpha_for(uint32_t tok) noexcept {
        // Stable decay in (0.75, 0.98)
        return 0.75f + 0.23f * static_cast<float>((tok * 37u + 11u) % 100u) / 100.0f;
    }

    static void qkv_for(uint32_t tok, uint32_t pos,
                        std::array<float, kDim>& q,
                        std::array<float, kDim>& k,
                        std::array<float, kDim>& v) noexcept {
        const float ft = static_cast<float>(tok + 1u);
        const float fp = static_cast<float>(pos + 1u);
        for (size_t i = 0u; i < kDim; ++i) {
            const float fi = static_cast<float>(i + 1u);
            // Position-sensitive query/key (NoPE-compatible + position tag check!)
            q[i] = std::sin(0.17f * ft + 0.07f * fp + 0.41f * fi) * 0.5f;
            k[i] = std::cos(0.13f * ft + 0.05f * fp + 0.37f * fi) * 0.5f;
            v[i] = std::sin(0.23f * ft + 0.03f * fp + 0.29f * fi) * 0.5f;
        }
    }

    // Exact GDP-H3 linear recurrence step: S_t = alpha * S_{t-1} + k_t * v_t^T
    static GdpH3SimState step_gdp(const GdpH3SimState& prev, uint32_t tok, uint32_t pos) noexcept {
        std::array<float, kDim> q{}, k{}, v{};
        qkv_for(tok, pos, q, k, v);
        const float alpha = alpha_for(tok);
        GdpH3SimState next{};
        for (size_t r = 0u; r < kDim; ++r) {
            for (size_t c = 0u; c < kDim; ++c) {
                next.S[r * kDim + c] = alpha * prev.S[r * kDim + c] + k[r] * v[c];
            }
        }
        return next;
    }

    // Exact causal DSA attention output over `past_rows[0..past_len)` plus optional
    // masked verify rows `verify_rows[0..7)` selected by `mask_bits`.
    static std::array<float, kDim> eval_dsa_attn(
        const std::array<float, kDim>& q,
        const DsaKvSimRow*             kv_buf,
        uint32_t                       past_len,
        bool                           has_verify_tree,
        uint8_t                        mask_bits) noexcept {
        constexpr float inv_sqrt_d = 1.0f / 2.8284271247461903f; // 1/sqrt(8)

        float max_logit = -std::numeric_limits<float>::infinity();
        auto score_row = [&](const DsaKvSimRow& row) noexcept -> float {
            float dot = 0.0f;
            for (size_t i = 0u; i < kDim; ++i) {
                dot += q[i] * row.k[i];
            }
            return dot * inv_sqrt_d;
        };

        for (uint32_t p = 0u; p < past_len; ++p) {
            max_logit = std::max(max_logit, score_row(kv_buf[p]));
        }
        if (has_verify_tree) {
            for (size_t s = 0u; s < kSpecForkSlots; ++s) {
                if (((mask_bits >> s) & 1u) != 0u) {
                    max_logit = std::max(max_logit, score_row(kv_buf[past_len + s]));
                }
            }
        }

        float denom = 0.0f;
        std::array<float, kDim> out{};
        for (uint32_t p = 0u; p < past_len; ++p) {
            const float w = std::exp(score_row(kv_buf[p]) - max_logit);
            denom += w;
            for (size_t i = 0u; i < kDim; ++i) {
                out[i] += w * kv_buf[p].v[i];
            }
        }
        if (has_verify_tree) {
            for (size_t s = 0u; s < kSpecForkSlots; ++s) {
                if (((mask_bits >> s) & 1u) != 0u) {
                    const float w = std::exp(score_row(kv_buf[past_len + s]) - max_logit);
                    denom += w;
                    for (size_t i = 0u; i < kDim; ++i) {
                        out[i] += w * kv_buf[past_len + s].v[i];
                    }
                }
            }
        }

        const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        for (size_t i = 0u; i < kDim; ++i) {
            out[i] *= inv_denom;
        }
        return out;
    }
};

void test_part_b_multiround_gdp_dsa_bit_exact(ReportMetrics& rm) {
    constexpr SpecForkGdp7SlotAdapter adapter{};
    constexpr size_t kKvCap = 512u;

    // 7-slot SpecFork engine state (ZERO extra VRAM beyond existing 7 ring slots!)
    std::array<GdpH3SimState, kSpecForkSlots> gdp_ring{};
    uint8_t  cur_ring_slot = 0u;
    uint32_t kv_len        = 0u;
    std::vector<DsaKvSimRow> tree_kv(kKvCap);

    // Sequential golden single-path decoder state
    GdpH3SimState            golden_gdp{};
    uint32_t                 golden_kv_len = 0u;
    std::vector<DsaKvSimRow> golden_kv(kKvCap);

    const DsaKvSimRow scrub_sentinel{}; // token_id = 0xDEADBEEF

    // 35 rounds exercising ALL 7 outcomes 5 times in varied orders (including
    // back-to-back Branch B salvages, ring wraparound across all 7 slots, etc.).
    const std::array<uint8_t, 35> target_outcomes = {
        0u, 1u, 2u, 3u, 4u, 5u, 6u,
        6u, 5u, 4u, 3u, 2u, 1u, 0u,
        4u, 6u, 5u, 0u, 2u, 3u, 1u,
        1u, 5u, 2u, 4u, 3u, 6u, 0u,
        5u, 4u, 6u, 2u, 1u, 3u, 0u
    };

    std::array<uint32_t, 7> outcome_hits{};
    uint32_t pending_tok = 42u;
    double   max_gdp_err = 0.0;
    double   max_dsa_err = 0.0;
    uint32_t leaked_a    = 0u;

    for (size_t r = 0u; r < target_outcomes.size(); ++r) {
        const uint8_t desired = target_outcomes[r];
        const uint32_t base_id = static_cast<uint32_t>(1000u + r * 20u);

        // Distinct Branch A and Branch B draft token IDs so any leakage is immediately detectable!
        const std::array<uint32_t, 3> br_a = {base_id + 1u, base_id + 2u, base_id + 3u};
        const std::array<uint32_t, 3> br_b = {base_id + 11u, base_id + 12u, base_id + 13u};
        const uint32_t corr_tok = base_id + 19u;

        const auto slot_tokens = SpecForkGdp7SlotAdapter::pack_slot_tokens(pending_tok, br_a, br_b);
        const VerifySlotPlan vp = adapter.build_verify_plan(kv_len, cur_ring_slot, slot_tokens);
        CHECK(vp.valid);

        // 1) Execute 7-slot GDP-H3 tree recurrence into the circular 7-slot ring
        //    in strict topological order (slot 0 first, overwriting base_ring_slot in-place).
        std::array<std::array<float, DsaKvSimRow::kDim>, kSpecForkSlots> tree_attn_out{};
        for (size_t s = 0u; s < kSpecForkSlots; ++s) {
            const uint8_t parent_ring = vp.gdp_parent_ring_slot[s];
            const uint8_t write_ring  = vp.gdp_write_ring_slot[s];
            // Read pre-step committed state for s==0, or parent slot state for s>=1
            const GdpH3SimState prev_state = gdp_ring[parent_ring];
            gdp_ring[write_ring] = DeterministicTokenProjector::step_gdp(
                prev_state, vp.slot_token_ids[s], vp.absolute_positions[s]);

            // Write temporary verify KV row at kv_len + s with semantic position absolute_positions[s]
            std::array<float, DsaKvSimRow::kDim> q{}, k{}, v{};
            DeterministicTokenProjector::qkv_for(
                vp.slot_token_ids[s], vp.absolute_positions[s], q, k, v);
            tree_kv[kv_len + s] = DsaKvSimRow{
                vp.slot_token_ids[s], vp.absolute_positions[s], k, v};

            // Evaluate exact causal tree DSA attention using dsa_causal_mask_bits[s]
            tree_attn_out[s] = DeterministicTokenProjector::eval_dsa_attn(
                q, tree_kv.data(), kv_len, /*has_verify_tree=*/true, vp.dsa_causal_mask_bits[s]);
        }

        // 2) Construct target argmax array realizing the desired outcome in {0..6}
        std::array<uint32_t, 7> argmax = {
            corr_tok, corr_tok, corr_tok, corr_tok, corr_tok, corr_tok, corr_tok
        };
        if (desired == 0u) {
            argmax[0] = corr_tok;
        } else if (desired <= 3u) {
            for (uint8_t d = 0u; d < desired; ++d) {
                argmax[d] = br_a[d];
            }
            argmax[desired] = corr_tok;
        } else {
            const uint8_t b_acc = static_cast<uint8_t>(desired - 3u); // 1, 2, or 3
            argmax[0] = br_b[0]; // a_1 rejected, residual == b_1!
            for (uint8_t d = 1u; d < b_acc; ++d) {
                argmax[3u + d] = br_b[d]; // slot 4 checks b_2, slot 5 checks b_3
            }
            argmax[3u + b_acc] = corr_tok;
        }

        const CommitPlan cp = adapter.build_commit_plan_greedy(vp, argmax, /*enable_branch_b=*/true);
        CHECK(cp.valid);
        CHECK(cp.commit_slot == desired);
        ++outcome_hits[desired];

        // 3) Apply zero-copy GDP ring commit + Branch B KV compaction
        const bool ok_compact = SpecForkGdp7SlotAdapter::apply_kv_compaction(
            vp, cp, tree_kv.data(), tree_kv.size(), &scrub_sentinel);
        CHECK(ok_compact);

        // Save winning path slots before advancing state so we can check attention outputs too
        size_t path_len = 0u;
        const auto win_path = adapter.topology().ancestor_path(cp.commit_slot, path_len);
        CHECK(path_len == cp.num_committed_tokens);

        // 4) Run Sequential Golden Single-Path Decoder on the EXACT committed tokens!
        for (uint8_t i = 0u; i < cp.num_committed_tokens; ++i) {
            const uint32_t tok = cp.committed_token_ids[i];
            const uint32_t pos = golden_kv_len;
            golden_gdp = DeterministicTokenProjector::step_gdp(golden_gdp, tok, pos);

            std::array<float, DsaKvSimRow::kDim> q{}, k{}, v{};
            DeterministicTokenProjector::qkv_for(tok, pos, q, k, v);
            golden_kv[pos] = DsaKvSimRow{tok, pos, k, v};
            ++golden_kv_len;

            const auto golden_attn = DeterministicTokenProjector::eval_dsa_attn(
                q, golden_kv.data(), golden_kv_len, /*has_verify_tree=*/false, 0u);

            const size_t tree_slot = static_cast<size_t>(win_path[i]);
            // Verify BIT-EXACT DSA attention equivalence along the winning path!
            CHECK(std::memcmp(tree_attn_out[tree_slot].data(), golden_attn.data(),
                              sizeof(golden_attn)) == 0);
            for (size_t c = 0u; c < DsaKvSimRow::kDim; ++c) {
                const double e = std::abs(static_cast<double>(tree_attn_out[tree_slot][c]) -
                                          static_cast<double>(golden_attn[c]));
                if (e > max_dsa_err) {
                    max_dsa_err = e;
                }
            }
        }

        // Advance 7-slot engine cursors
        cur_ring_slot = cp.new_gdp_ring_slot;
        kv_len        = cp.new_kv_len;
        pending_tok   = cp.next_pending_token;

        // 5) Assert BIT-EXACT GDP-H3 state equality (0 ULP, memcmp == 0)!
        CHECK(kv_len == golden_kv_len);
        const GdpH3SimState& committed_gdp = gdp_ring[cur_ring_slot];
        CHECK(std::memcmp(committed_gdp.S.data(), golden_gdp.S.data(), sizeof(golden_gdp.S)) == 0);
        for (size_t i = 0u; i < committed_gdp.S.size(); ++i) {
            const double e = std::abs(static_cast<double>(committed_gdp.S[i]) -
                                      static_cast<double>(golden_gdp.S[i]));
            if (e > max_gdp_err) {
                max_gdp_err = e;
            }
        }

        // 6) Assert ZERO leaked Branch A tokens & bit-exact KV cache across [0..kv_len)
        for (uint32_t p = 0u; p < kv_len; ++p) {
            CHECK(tree_kv[p].token_id == golden_kv[p].token_id);
            CHECK(tree_kv[p].position == p);
            CHECK(tree_kv[p].position == golden_kv[p].position);
            CHECK(std::memcmp(tree_kv[p].k.data(), golden_kv[p].k.data(), sizeof(golden_kv[p].k)) == 0);
            CHECK(std::memcmp(tree_kv[p].v.data(), golden_kv[p].v.data(), sizeof(golden_kv[p].v)) == 0);

            // Specifically check that if Branch B won this round, none of br_a[0..2] leaked!
            if (cp.winning_branch == WinningBranch::BranchB && p >= vp.base_kv_len) {
                if (tree_kv[p].token_id == br_a[0] ||
                    tree_kv[p].token_id == br_a[1] ||
                    tree_kv[p].token_id == br_a[2]) {
                    ++leaked_a;
                }
            }
        }

        // Verify discarded tail slots were scrubbed cleanly
        for (uint32_t p = kv_len; p < vp.base_kv_len + static_cast<uint32_t>(kSpecForkSlots); ++p) {
            CHECK(tree_kv[p].token_id == scrub_sentinel.token_id);
        }
    }

    // Confirm all 7 outcomes were exercised 5 times each
    for (uint32_t h : outcome_hits) {
        CHECK(h == 5u);
    }
    CHECK(leaked_a == 0u);
    CHECK(max_gdp_err == 0.0);
    CHECK(max_dsa_err == 0.0);

    rm.specfork_rounds    = static_cast<uint32_t>(target_outcomes.size());
    rm.specfork_tokens    = kv_len;
    rm.gdp_max_state_err  = max_gdp_err;
    rm.dsa_max_attn_err   = max_dsa_err;
    rm.leaked_branch_a_kv = leaked_a;
}

} // namespace

int main() {
    ReportMetrics rm{};

    test_part_a_zipf_occupancy_and_descriptors(rm);
    test_part_a_chunk_splitting_and_bounds();
    test_part_a_scatter_accumulate_equivalence(rm);
    test_part_b_topology_and_all_7_outcomes();
    test_part_b_multiround_gdp_dsa_bit_exact(rm);

    std::printf("================================================================\n");
    std::printf("W7-20 Superblock-4096 Router & SpecFork-GDP 7-Slot Bridge (CPU)\n");
    std::printf("================================================================\n");
    std::printf("[Core v6 E=352, K=6, M=4096, Zipf s=1.0]\n");
    std::printf("  WMMA-16 Occupancy : %.2f%% vs chunk=512 %.2f%% (gain +%.2f pp)\n",
                rm.v6_occ_4096 * 100.0, rm.v6_occ_512 * 100.0, rm.v6_gain_pp);
    std::printf("  Padded-FLOP Ovhd  : %.2f%% (reduction vs chunk=512: -%.2f%%)\n",
                rm.v6_flop_overhead_pct, rm.v6_flop_red_pct);
    std::printf("  Scatter Max Drift : %.3e (< 1e-6)\n", rm.v6_max_abs_drift);
    std::printf("[Core v7 E=512, K=6, M=4096, Zipf s=1.0]\n");
    std::printf("  WMMA-16 Occupancy : %.2f%% vs chunk=512 %.2f%% (gain +%.2f pp)\n",
                rm.v7_occ_4096 * 100.0, rm.v7_occ_512 * 100.0, rm.v7_gain_pp);
    std::printf("  Padded-FLOP Ovhd  : %.2f%% (reduction vs chunk=512: -%.2f%%)\n",
                rm.v7_flop_overhead_pct, rm.v7_flop_red_pct);
    std::printf("  Scatter Max Drift : %.3e (< 1e-6)\n", rm.v7_max_abs_drift);
    std::printf("[Core v7 E=512, K=10, M=4096, Zipf s=1.0]\n");
    std::printf("  WMMA-16 Occupancy : %.2f%% vs chunk=512 %.2f%% (gain +%.2f pp)\n",
                rm.v7_k10_occ_4096 * 100.0, rm.v7_k10_occ_512 * 100.0, rm.v7_k10_gain_pp);
    std::printf("[SpecFork-GDP 7-Slot Multi-Round State Machine]\n");
    std::printf("  Rounds / Tokens   : %u rounds (all 7 outcomes x5), %u committed tokens\n",
                rm.specfork_rounds, rm.specfork_tokens);
    std::printf("  GDP-H3 State Err  : %.1e (bit-exact memcmp==0)\n", rm.gdp_max_state_err);
    std::printf("  DSA Attn Out Err  : %.1e (bit-exact memcmp==0)\n", rm.dsa_max_attn_err);
    std::printf("  Leaked BranchA KV : %u\n", rm.leaked_branch_a_kv);
    std::printf("----------------------------------------------------------------\n");
    std::printf("ASSERTIONS: %d passed, %d failed\n", g_pass, g_fail);
    std::printf("================================================================\n");

    return (g_fail == 0) ? 0 : 1;
}
