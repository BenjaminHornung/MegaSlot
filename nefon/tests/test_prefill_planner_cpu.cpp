// ============================================================================
// Wave-7D #4 — CPU Unit Tests (ASan + UBSan + -Werror, 0% GPU)
// Tests:
//   1. Superblock4096MoESorter:
//      - Exact permutation & weight-sum preservation (every (token, k) appears
//        exactly once in its routed expert bucket with bit-exact weight)
//      - Zero dynamic allocation per call (storage pointer & capacity stability)
//      - M=4096 WMMA occupancy strictly beats M=512 (> 90% vs < 80%) on both
//        Core-v6 REAP-352 and Stock-512 expert counts (uniform + Zipf skew)
//      - Sorting latency < 2.0 ms for M=4096, top_k=10, E=352
//      - Bounds / error handling (out-of-range expert_id, M=0, nullptr)
//   2. LayerStreamKvH2DSchedule:
//      - Exact 72.0 MiB DIG-MTP VRAM savings at 1M (648.0 -> 576.0 MiB)
//      - Exact H2D transfer durations & zero-stall hiding check across
//        131K (10.5 ms), 262K (21.0 ms), 512K (41.9 ms), and 1M (83.9 ms)
//        vs 167.8 ms baseline, plus ping-pong double-buffer alternation
//      - Positive stall detection when t_h2d(L) > t_gdp_window
//      - 1M prefill ~4.9 min estimate sanity
//   3. WorkstationPreflightDoctor:
//      - Catches iGPU trap (HIP_VISIBLE_DEVICES="" -> FAIL; "0" -> WARN)
//      - Catches low WSL2 RAM (32 GiB -> FAIL vs 47 GiB -> PASS at 8M)
//      - Catches > 8 threads crossing 7950X3D CCD boundary (-> WARN)
//      - Catches VRAM arena overshoot (25000 MiB > 24576 MiB -> FAIL; tight -> WARN)
//      - Catches 8M pinned cap overflow when Door 2 is disabled (-> FAIL)
//      - Clean PASS on RX 7900 XTX + 47 GiB WSL2 1M & 8M profiles
// ============================================================================

#define NEFON_SERVE_CLI_PREFLIGHT_ONLY 1
#include "serve_cli.hpp"
#include "nemochonk_prefill_planner.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace hf::nemochonk::prefill_plan;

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

// Deterministic xorshift64* PRNG (fast, portable, zero-alloc)
struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double next_unit() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

// Generate realistic top-K routing assignments without duplicate experts per token.
void generate_routes(uint32_t              num_tokens,
                     uint32_t              top_k,
                     uint32_t              num_experts,
                     uint64_t              seed,
                     bool                  mild_skew,
                     std::vector<uint32_t>& token_ids,
                     std::vector<uint32_t>& expert_ids,
                     std::vector<float>&    weights) {
    SplitMix64 rng(seed);
    token_ids.resize(num_tokens);
    expert_ids.resize(static_cast<size_t>(num_tokens) * static_cast<size_t>(top_k));
    weights.resize(static_cast<size_t>(num_tokens) * static_cast<size_t>(top_k));

    std::vector<uint8_t> used(num_experts, 0u);
    for (uint32_t t = 0u; t < num_tokens; ++t) {
        token_ids[t] = 100000u + t; // non-trivial token IDs to verify exact preservation
        double w_sum = 0.0;
        const size_t base = static_cast<size_t>(t) * static_cast<size_t>(top_k);
        for (uint32_t k = 0u; k < top_k; ++k) {
            uint32_t e = 0u;
            do {
                if (mild_skew) {
                    // Mild power-law skew (still exercises all experts)
                    const double u = rng.next_unit();
                    e = static_cast<uint32_t>(std::pow(u, 1.15) * static_cast<double>(num_experts));
                    if (e >= num_experts) e = num_experts - 1u;
                } else {
                    e = static_cast<uint32_t>(rng.next_u64() % num_experts);
                }
            } while (used[e] != 0u);
            used[e] = 1u;
            expert_ids[base + k] = e;
            const float raw_w = 0.05f + static_cast<float>(rng.next_unit());
            weights[base + k] = raw_w;
            w_sum += static_cast<double>(raw_w);
        }
        // Renormalize weights per token and clear `used` flags
        const float inv = static_cast<float>(1.0 / w_sum);
        for (uint32_t k = 0u; k < top_k; ++k) {
            weights[base + k] *= inv;
            used[expert_ids[base + k]] = 0u;
        }
    }
}

struct BenchMetrics {
    double occ_512_reap352  = 0.0;
    double occ_4096_reap352 = 0.0;
    double occ_512_512e     = 0.0;
    double occ_4096_512e    = 0.0;
    double sort_ms_4096     = 0.0;
};

void test_part_a_superblock_sorter(BenchMetrics& bm) {
    // 1) Core-v6 REAP-352 (M=4096, K=10, E=352)
    std::vector<uint32_t> token_ids, expert_ids;
    std::vector<float> weights;
    generate_routes(4096u, 10u, kDefaultNumExperts, 0xCAFEBABE12345678ULL, false,
                    token_ids, expert_ids, weights);

    Superblock4096MoESorter sorter(kStockNumExperts, kMaxSuperblockTokens, kDefaultTopK);
    const uint32_t* ptr_offsets_before = sorter.expert_offsets_storage_ptr();
    const uint32_t* ptr_tokens_before  = sorter.sorted_token_ids_storage_ptr();
    const float*    ptr_weights_before = sorter.sorted_weights_storage_ptr();

    const SuperblockSortStats st4096 = sorter.sort(
        token_ids.data(), expert_ids.data(), weights.data(),
        4096u, 10u, kDefaultNumExperts, 512u);

    CHECK(st4096.valid);
    CHECK(st4096.num_tokens == 4096u);
    CHECK(st4096.top_k == 10u);
    CHECK(st4096.num_experts == kDefaultNumExperts);
    CHECK(st4096.total_assignments == 40960u);
    CHECK(sorter.expert_offsets().size() == kDefaultNumExperts + 1u);
    CHECK(sorter.sorted_token_ids().size() == 40960u);
    CHECK(sorter.sorted_weights().size() == 40960u);
    CHECK(sorter.expert_offsets().front() == 0u);
    CHECK(sorter.expert_offsets().back() == 40960u);

    // Zero dynamic allocation invariance check
    CHECK(sorter.expert_offsets_storage_ptr() == ptr_offsets_before);
    CHECK(sorter.sorted_token_ids_storage_ptr() == ptr_tokens_before);
    CHECK(sorter.sorted_weights_storage_ptr() == ptr_weights_before);

    // Exact permutation & bit-exact weight preservation:
    // Every (token_idx, k) must appear ONCE in the exact expert bucket expert_ids[token_idx * 10 + k]
    // with the exact bit-identical weight!
    std::vector<uint8_t> seen(40960u, 0u);
    double sum_orig = 0.0;
    for (float w : weights) sum_orig += static_cast<double>(w);

    double sum_sorted = 0.0;
    uint32_t total_bucket_elems = 0u;
    const auto offsets = sorter.expert_offsets();
    const auto out_toks = sorter.sorted_token_ids();
    const auto out_w    = sorter.sorted_weights();
    const auto out_k    = sorter.sorted_slot_k();

    for (uint32_t e = 0u; e < kDefaultNumExperts; ++e) {
        const uint32_t b = offsets[e];
        const uint32_t end = offsets[e + 1u];
        CHECK(b <= end);
        total_bucket_elems += (end - b);
        uint32_t prev_tok = 0u;
        for (uint32_t p = b; p < end; ++p) {
            const uint32_t tok = out_toks[p];
            const uint16_t k   = out_k[p];
            CHECK(tok >= 100000u && tok < 104096u);
            CHECK(k < 10u);
            if (p > b) {
                // Stability check: ascending token order within each expert bucket
                CHECK(tok >= prev_tok);
            }
            prev_tok = tok;
            const uint32_t t_idx = tok - 100000u;
            const size_t orig_idx = static_cast<size_t>(t_idx) * 10u + static_cast<size_t>(k);
            CHECK(expert_ids[orig_idx] == e);
            CHECK(out_w[p] == weights[orig_idx]); // bit-exact weight preservation
            CHECK(seen[orig_idx] == 0u);
            seen[orig_idx] = 1u;
            sum_sorted += static_cast<double>(out_w[p]);
        }
    }
    CHECK(total_bucket_elems == 40960u);
    uint32_t seen_count = 0u;
    for (uint8_t s : seen) seen_count += s;
    CHECK(seen_count == 40960u);
    CHECK(std::abs(sum_sorted - sum_orig) < 1e-9);

    // WMMA occupancy check: M=4096 (> 90%) strictly beats M=512 (< 80%)
    const SuperblockSortStats st512 = sorter.sort(
        token_ids.data(), expert_ids.data(), weights.data(),
        512u, 10u, kDefaultNumExperts, 0u);
    CHECK(st512.valid);
    CHECK(st4096.wmma_occupancy > 0.90);
    CHECK(st4096.ungrouped_chunk_occupancy < 0.80);
    CHECK(st512.wmma_occupancy < 0.80);
    CHECK(st4096.wmma_occupancy > st512.wmma_occupancy + 0.15);
    CHECK(st4096.occupancy_gain_pp > 15.0);

    bm.occ_512_reap352  = st4096.ungrouped_chunk_occupancy;
    bm.occ_4096_reap352 = st4096.wmma_occupancy;

    // 2) Stock-512 experts with mild Zipf skew (reusing exact same sorter workspace!)
    std::vector<uint32_t> tok512, exp512;
    std::vector<float> w512;
    generate_routes(4096u, 10u, kStockNumExperts, 0xDEADBEEF87654321ULL, true,
                    tok512, exp512, w512);
    const SuperblockSortStats st4096_512e = sorter.sort(
        nullptr, exp512.data(), w512.data(),
        4096u, 10u, kStockNumExperts, 512u);
    CHECK(st4096_512e.valid);
    CHECK(st4096_512e.wmma_occupancy > 0.90);
    CHECK(st4096_512e.ungrouped_chunk_occupancy < 0.80);
    CHECK(sorter.expert_offsets_storage_ptr() == ptr_offsets_before);
    CHECK(sorter.sorted_token_ids_storage_ptr() == ptr_tokens_before);
    CHECK(sorter.sorted_weights_storage_ptr() == ptr_weights_before);
    // Implicit token_ids (nullptr -> 0..4095) check
    uint64_t tok_sum = 0u;
    for (uint32_t t : sorter.sorted_token_ids()) tok_sum += t;
    const uint64_t expected_tok_sum = 10ULL * (4096ULL * 4095ULL / 2ULL);
    CHECK(tok_sum == expected_tok_sum);

    bm.occ_512_512e  = st4096_512e.ungrouped_chunk_occupancy;
    bm.occ_4096_512e = st4096_512e.wmma_occupancy;

    // 3) Latency benchmark: M=4096, K=10, E=352, repeated 20x (no allocation!) -> must be < 2.0 ms
    // Warmup
    (void)sorter.sort(token_ids.data(), expert_ids.data(), weights.data(),
                      4096u, 10u, kDefaultNumExperts, 0u);
    constexpr int kIters = 20;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        const auto s = sorter.sort(token_ids.data(), expert_ids.data(), weights.data(),
                                   4096u, 10u, kDefaultNumExperts, 0u);
        CHECK(s.valid && s.total_assignments == 40960u);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double avg_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(kIters);
    bm.sort_ms_4096 = avg_ms;
    CHECK(avg_ms < 2.0);
    CHECK(sorter.expert_offsets_storage_ptr() == ptr_offsets_before);
    CHECK(sorter.sorted_token_ids_storage_ptr() == ptr_tokens_before);
    CHECK(sorter.sorted_weights_storage_ptr() == ptr_weights_before);

    // 4) Edge cases & error guards
    {
        // Empty superblock (M=0)
        const auto s0 = sorter.sort(nullptr, nullptr, nullptr, 0u, 10u, kDefaultNumExperts, 0u);
        CHECK(s0.valid);
        CHECK(s0.total_assignments == 0u);
        CHECK(s0.wmma_occupancy == 0.0);

        // Out-of-range expert_id -> fail cleanly, no UB/OOB
        std::vector<uint32_t> bad_exp = {0u, 1u, 352u, 2u};
        std::vector<float>    bad_w   = {0.25f, 0.25f, 0.25f, 0.25f};
        const auto s_bad = sorter.sort(nullptr, bad_exp.data(), bad_w.data(), 2u, 2u, kDefaultNumExperts, 0u);
        CHECK(!s_bad.valid);

        // Exceeding max_tokens -> fail cleanly
        const auto s_oob = sorter.sort(nullptr, expert_ids.data(), weights.data(), 4097u, 10u, kDefaultNumExperts, 0u);
        CHECK(!s_oob.valid);

        // Null pointers with non-zero assignments -> fail cleanly
        const auto s_null = sorter.sort(nullptr, nullptr, weights.data(), 16u, 10u, kDefaultNumExperts, 0u);
        CHECK(!s_null.valid);

        // Bucket slice helper verification
        const auto s_re = sorter.sort(token_ids.data(), expert_ids.data(), weights.data(),
                                      64u, 10u, kDefaultNumExperts, 0u);
        CHECK(s_re.valid);
        uint32_t slice_sum = 0u;
        for (uint32_t e = 0u; e < kDefaultNumExperts; ++e) {
            const auto tb = sorter.expert_token_bucket(e);
            const auto wb = sorter.expert_weight_bucket(e);
            CHECK(tb.size() == wb.size());
            slice_sum += static_cast<uint32_t>(tb.size());
        }
        CHECK(slice_sum == 640u);
        CHECK(sorter.expert_token_bucket(kDefaultNumExperts).empty());
    }
}

void test_part_b_layer_stream_h2d() {
    // 1) Exact DIG-MTP VRAM delta at 1M: -72.0 MiB (648.0 -> 576.0 MiB)
    {
        const DigMtpVramDelta d = LayerStreamKvH2DSchedule::compute_dig_mtp_vram_delta(
            kNative1MContext, kDsaLayersTrunk, true, true, 2048u, 2048u, 72u);
        CHECK(d.mtp_idx_layer_dropped);
        CHECK(d.idx_vram_before_bytes == 9ULL * 1048576ULL * 72ULL);
        CHECK(d.idx_vram_after_bytes == 8ULL * 1048576ULL * 72ULL);
        CHECK(d.idx_vram_delta_bytes == -static_cast<int64_t>(1048576ULL * 72ULL));
        CHECK(std::abs(d.idx_vram_before_mib - 648.0) < 1e-12);
        CHECK(std::abs(d.idx_vram_after_mib - 576.0) < 1e-12);
        CHECK(std::abs(d.idx_vram_delta_mib - (-72.0)) < 1e-12);
        CHECK(std::abs(d.idx_vram_saved_mib - 72.0) < 1e-12);

        // When DIG-MTP is disabled -> 0 MiB delta
        const DigMtpVramDelta d_off = LayerStreamKvH2DSchedule::compute_dig_mtp_vram_delta(
            kNative1MContext, kDsaLayersTrunk, true, false, 2048u, 2048u, 72u);
        CHECK(!d_off.mtp_idx_layer_dropped);
        CHECK(d_off.idx_vram_delta_bytes == 0);
        CHECK(std::abs(d_off.idx_vram_saved_mib) < 1e-12);
    }

    // 2) Exact H2D hiding & duration verification at 131K, 262K, 512K, 1M
    const struct Case {
        uint32_t seq_len;
        double   expected_streamed_ms; // 8 * seq_len * 240 / 24e6
        double   expected_speedup;     // 167.772 / streamed
    } cases[] = {
        { 131072u,  10.48576, 16.0 },
        { 262144u,  20.97152,  8.0 },
        { 524288u,  41.94304,  4.0 },
        {1048576u,  83.88608,  2.0 },
    };

    for (const auto& c : cases) {
        LayerStreamConfig cfg{};
        cfg.seq_len              = c.seq_len;
        cfg.max_ctx_len          = kNative1MContext;
        cfg.gdp_block_compute_ms = 12.0; // 4 GDP-H3 blocks = 48.0 ms window >> 10.49 ms max layer H2D

        const LayerStreamScheduleResult res = LayerStreamKvH2DSchedule::plan(cfg);
        CHECK(res.valid);
        CHECK(res.slots.size() == kDsaLayersTrunk);
        CHECK(res.zero_stall);
        CHECK(res.total_stall_ms == 0.0);
        CHECK(std::abs(res.baseline_total_h2d_ms - 167.77216) < 1e-4);
        CHECK(std::abs(res.streamed_total_h2d_ms - c.expected_streamed_ms) < 1e-4);
        CHECK(std::abs(res.h2d_speedup - c.expected_speedup) < 1e-9);
        CHECK(std::abs(res.dig_mtp.idx_vram_saved_mib - 72.0) < 1e-12);

        // Verify strict ping-pong double buffering (0, 1, 0, 1, ...) and per-layer hiding
        for (uint32_t l = 0u; l < kDsaLayersTrunk; ++l) {
            const auto& slot = res.slots[l];
            CHECK(slot.dsa_layer == l);
            CHECK(slot.ping_pong_buf == static_cast<uint8_t>(l & 1u));
            CHECK(slot.gdp_window_blocks == 4u);
            CHECK(slot.gdp_window_start_block == l * 4u);
            CHECK(slot.hidden);
            CHECK(slot.stall_ms == 0.0);
            CHECK(slot.t_h2d_ms <= slot.t_gdp_window_ms);
            if (l > 0u) {
                CHECK(slot.ping_pong_buf != res.slots[l - 1u].ping_pong_buf);
            }
        }
    }

    // 3) Stall detection when t_h2d(L) > t_gdp_window:
    //    4 GDP blocks * 2.0 ms = 8.0 ms window:
    //      - 512K per-layer H2D = 5.24288 ms <= 8.0 ms -> zero stall!
    //      - 1M   per-layer H2D = 10.48576 ms > 8.0 ms -> 2.48576 ms stall/layer = 19.88608 ms total!
    {
        LayerStreamConfig cfg_512k{};
        cfg_512k.seq_len              = 524288u;
        cfg_512k.gdp_block_compute_ms = 2.0;
        const auto r512 = LayerStreamKvH2DSchedule::plan(cfg_512k);
        CHECK(r512.valid && r512.zero_stall && r512.total_stall_ms == 0.0);

        LayerStreamConfig cfg_1m{};
        cfg_1m.seq_len              = 1048576u;
        cfg_1m.gdp_block_compute_ms = 2.0;
        const auto r1m = LayerStreamKvH2DSchedule::plan(cfg_1m);
        CHECK(r1m.valid);
        CHECK(!r1m.zero_stall);
        CHECK(std::abs(r1m.total_stall_ms - 8.0 * (10.48576 - 8.0)) < 1e-4);
        for (const auto& s : r1m.slots) {
            CHECK(!s.hidden);
            CHECK(std::abs(s.stall_ms - (10.48576 - 8.0)) < 1e-4);
        }
    }

    // 4) 1M prefill wall-clock estimate (~4.9 min at ~1148 ms / 4096-tok superblock, 0 stall)
    {
        const double mins = LayerStreamKvH2DSchedule::estimate_prefill_minutes(1148.4375, 0.0);
        CHECK(std::abs(mins - 4.9) < 0.01);
    }

    // 5) Invalid config rejection & optional edge modes
    {
        LayerStreamConfig bad{};
        bad.seq_len = 2000000u; // > max_ctx_len
        CHECK(!LayerStreamKvH2DSchedule::plan(bad).valid);

        LayerStreamConfig bad_bw{};
        bad_bw.pcie_bw_gb_s = 0.0;
        CHECK(!LayerStreamKvH2DSchedule::plan(bad_bw).valid);

        // Layer-0 non-overlapped prefetch mode exposes only layer-0 H2D
        LayerStreamConfig no_l0{};
        no_l0.seq_len                    = kNative1MContext;
        no_l0.gdp_block_compute_ms       = 12.0;
        no_l0.prefetch_layer0_overlapped = false;
        const auto r_nol0 = LayerStreamKvH2DSchedule::plan(no_l0);
        CHECK(r_nol0.valid);
        CHECK(!r_nol0.zero_stall);
        CHECK(!r_nol0.slots[0].hidden);
        CHECK(std::abs(r_nol0.total_stall_ms - 10.48576) < 1e-4);
        for (uint32_t l = 1u; l < kDsaLayersTrunk; ++l) {
            CHECK(r_nol0.slots[l].hidden);
        }

        // DIG-MTP window > mtp_dsa_topk retains reduced window idx_int4
        const auto d_wide = LayerStreamKvH2DSchedule::compute_dig_mtp_vram_delta(
            kNative1MContext, kDsaLayersTrunk, true, true, 4096u, 2048u, 72u);
        CHECK(!d_wide.mtp_idx_layer_dropped);
        CHECK(d_wide.idx_vram_after_bytes == (8ULL * 1048576ULL + 4096ULL) * 72ULL);
    }
}

void test_part_c_preflight_doctor() {
    // 1) Clean RX 7900 XTX + 47 GiB WSL2 1M profile -> PASS (0 warn, 0 fail)
    const auto p1m = WorkstationPreflightDoctor::rx7900xtx_wsl2_1m_profile();
    const PreflightReport r1m = WorkstationPreflightDoctor::evaluate(p1m);
    CHECK(r1m.clean_pass());
    CHECK(r1m.overall_status == CheckStatus::Pass);
    CHECK(r1m.fail_count == 0u);
    CHECK(r1m.warn_count == 0u);
    CHECK(r1m.pass_count == 6u);

    // 2) Clean RX 7900 XTX + 47 GiB WSL2 8M profile (Door 2 enabled) -> PASS (0 warn, 0 fail)
    const auto p8m = WorkstationPreflightDoctor::rx7900xtx_wsl2_8m_profile();
    const PreflightReport r8m = WorkstationPreflightDoctor::evaluate(p8m);
    CHECK(r8m.clean_pass());
    CHECK(r8m.overall_status == CheckStatus::Pass);
    CHECK(r8m.fail_count == 0u);
    CHECK(r8m.warn_count == 0u);
    CHECK(r8m.pass_count == 6u);
    CHECK(std::abs(r8m.estimated_host_pageable_gib - 15.0) < 1e-6); // 8 * 8M * 240 B = 15.0 GiB

    // 3) Catches iGPU trap: HIP_VISIBLE_DEVICES="" -> FAIL
    {
        auto m = p1m;
        m.hip_visible_devices = "";
        const auto r = WorkstationPreflightDoctor::evaluate(m);
        CHECK(!r.ok());
        CHECK(r.overall_status == CheckStatus::Fail);
        const auto* c = r.find("hip_visible_devices");
        CHECK(c != nullptr && c->status == CheckStatus::Fail);

        // Whitespace-only is also empty -> FAIL
        m.hip_visible_devices = "   ";
        const auto r_ws = WorkstationPreflightDoctor::evaluate(m);
        CHECK(r_ws.find("hip_visible_devices")->status == CheckStatus::Fail);

        // Ordinal "0" with iGPU present -> WARN
        m.hip_visible_devices = "0";
        const auto r0 = WorkstationPreflightDoctor::evaluate(m);
        CHECK(r0.overall_status == CheckStatus::Warn);
        CHECK(r0.find("hip_visible_devices")->status == CheckStatus::Warn);
    }

    // 4) Catches low WSL2 RAM (32 GiB vs 47 GiB) for 8M -> FAIL
    {
        auto m = p8m;
        m.wsl_ram_gib = 32.0;
        const auto r = WorkstationPreflightDoctor::evaluate(m);
        CHECK(!r.ok());
        CHECK(r.overall_status == CheckStatus::Fail);
        const auto* c = r.find("wsl2_ram_cap");
        CHECK(c != nullptr && c->status == CheckStatus::Fail);
    }

    // 5) Catches > 8 threads crossing 7950X3D CCD boundary -> WARN
    {
        auto m = p1m;
        m.cpu_threads = 16u;
        const auto r = WorkstationPreflightDoctor::evaluate(m);
        CHECK(r.ok()); // WARN, not fatal
        CHECK(r.overall_status == CheckStatus::Warn);
        const auto* c = r.find("cpu_ccd_affinity");
        CHECK(c != nullptr && c->status == CheckStatus::Warn);
    }

    // 6) Catches VRAM arena overshoot -> FAIL (and tight headroom -> WARN)
    {
        auto m_over = p1m;
        m_over.vram_arena_mib = 25000.0; // > 24576 MiB physical RX 7900 XTX
        const auto r_over = WorkstationPreflightDoctor::evaluate(m_over);
        CHECK(!r_over.ok());
        CHECK(r_over.overall_status == CheckStatus::Fail);
        CHECK(r_over.find("vram_arena_budget")->status == CheckStatus::Fail);

        auto m_tight = p1m;
        m_tight.vram_arena_mib = 24300.0; // leaves 276 MiB < 512 MiB headroom
        const auto r_tight = WorkstationPreflightDoctor::evaluate(m_tight);
        CHECK(r_tight.overall_status == CheckStatus::Warn);
        CHECK(r_tight.find("vram_arena_budget")->status == CheckStatus::Warn);
    }

    // 7) Catches 8M pinned cap overflow when Door 2 is disabled -> FAIL
    {
        auto m = p8m;
        m.enable_door2 = false;
        const auto r = WorkstationPreflightDoctor::evaluate(m);
        CHECK(!r.ok());
        CHECK(r.overall_status == CheckStatus::Fail);
        CHECK(r.find("pinned_budget")->status == CheckStatus::Fail);
    }

    // 8) Additional diagnostic edge cases (non-K4V2 KV warning, NaN guard, single-dGPU ordinal 0)
    {
        auto m_kv = p1m;
        m_kv.kv_bytes_per_tok = 480u;
        const auto r_kv = WorkstationPreflightDoctor::evaluate(m_kv);
        CHECK(r_kv.find("kv_format_efficiency")->status == CheckStatus::Warn);

        auto m_nan = p1m;
        m_nan.wsl_ram_gib = std::numeric_limits<double>::quiet_NaN();
        m_nan.cpu_threads = 0u;
        const auto r_nan = WorkstationPreflightDoctor::evaluate(m_nan);
        CHECK(!r_nan.ok());
        CHECK(r_nan.find("wsl2_ram_cap")->status == CheckStatus::Fail);
        CHECK(r_nan.find("cpu_ccd_affinity")->status == CheckStatus::Fail);

        auto m_dxg = p1m;
        m_dxg.igpu_present = false;
        m_dxg.hip_visible_devices = "0";
        const auto r_dxg = WorkstationPreflightDoctor::evaluate(m_dxg);
        CHECK(r_dxg.clean_pass());
    }

    // 9) Format summary smoke check
    const std::string text = r8m.format_summary();
    CHECK(text.find("[PASS]") != std::string::npos);
    CHECK(text.find("hip_visible_devices") != std::string::npos);
}

void test_part_d_preflight_doctor_cli_json() {
    // 1) --preflight-doctor CLI flag detection (positive & negative, no unknown-flag match)
    {
        const char* argv_with[] = {"megaslot-serve", "--preflight-doctor"};
        CHECK(hf::has_preflight_doctor_flag(2, argv_with));

        const char* argv_mixed[] = {"megaslot-serve", "--max-context", "8388608", "--preflight-doctor", "--dsa-kv-host"};
        CHECK(hf::has_preflight_doctor_flag(5, argv_mixed));

        const char* argv_without[] = {"megaslot-serve", "--model", "/tmp/m", "--dump-settings"};
        CHECK(!hf::has_preflight_doctor_flag(4, argv_without));

        const char* argv_typo[] = {"megaslot-serve", "--preflight-doctr"};
        CHECK(!hf::has_preflight_doctor_flag(2, argv_typo));
    }

    // 2) Synthetic PASS snapshot (RX 7900 XTX + 47.04 GiB WSL2, 1M) -> exit 0 + 1M/4M/8M budgets
    {
        hf::PreflightDoctorHostSnapshot snap{};
        snap.meminfo_ok          = true;
        snap.mem_total_gib       = 47.04;
        snap.mem_available_gib   = 42.50;
        snap.hip_visible_devices = "1";
        snap.hip_env_set         = true;
        snap.hw_threads          = 32u;
        snap.cpu_threads_checked = 8u;
        snap.eden_unbiased       = false;
        snap.enable_dig_mtp      = true;
        snap.dig_mtp_window      = 2048u;
        snap.target_ctx          = kNative1MContext;
        snap.enable_door2        = false;
        snap.pinned_budget_gib   = kWsl2PinnedCapGiB;
        snap.vram_total_mib      = kRx7900XtxVramMiB;
        snap.vram_arena_mib      = 23300.0;
        snap.igpu_present        = true;

        int exit_code = -1;
        const std::string json = hf::build_preflight_doctor_json(snap, &exit_code);
        CHECK(exit_code == 0);
        CHECK(json.find("\"overall_status\": \"PASS\"") != std::string::npos);
        CHECK(json.find("\"exit_code\": 0") != std::string::npos);
        CHECK(json.find("\"pass_count\": 6") != std::string::npos);
        CHECK(json.find("\"warn_count\": 0") != std::string::npos);
        CHECK(json.find("\"fail_count\": 0") != std::string::npos);
        CHECK(json.find("\"checks\": [") != std::string::npos);
        CHECK(json.find("\"id\": \"hip_visible_devices\"") != std::string::npos);
        CHECK(json.find("\"id\": \"wsl2_ram_cap\"") != std::string::npos);
        CHECK(json.find("\"id\": \"pinned_budget\"") != std::string::npos);
        CHECK(json.find("\"id\": \"cpu_ccd_affinity\"") != std::string::npos);
        CHECK(json.find("\"id\": \"vram_arena_budget\"") != std::string::npos);
        CHECK(json.find("\"id\": \"kv_format_efficiency\"") != std::string::npos);
        CHECK(json.find("\"context_budgets\": {") != std::string::npos);
        CHECK(json.find("\"1M\": {") != std::string::npos);
        CHECK(json.find("\"max_ctx_tokens\": 1048576") != std::string::npos);
        CHECK(json.find("\"4M\": {") != std::string::npos);
        CHECK(json.find("\"max_ctx_tokens\": 4194304") != std::string::npos);
        CHECK(json.find("\"8M\": {") != std::string::npos);
        CHECK(json.find("\"max_ctx_tokens\": 8388608") != std::string::npos);
        CHECK(json.find("\"pageable_ddr5_gib\": 12.250") != std::string::npos);
        CHECK(json.find("\"pinned_staging_mib\": 32.000") != std::string::npos);
        CHECK(json.find("\"dig_mtp_vram_saved_mib\": 72.00") != std::string::npos);

        // Deterministic output check
        int exit_code_2 = -1;
        const std::string json_2 = hf::build_preflight_doctor_json(snap, &exit_code_2);
        CHECK(exit_code_2 == exit_code);
        CHECK(json_2 == json);
    }

    // 3) Synthetic WARN snapshot (16 threads crossing 7950X3D CCD boundary) -> exit 0
    {
        hf::PreflightDoctorHostSnapshot snap{};
        snap.meminfo_ok          = true;
        snap.mem_total_gib       = 47.04;
        snap.mem_available_gib   = 40.00;
        snap.hip_visible_devices = "1";
        snap.hip_env_set         = true;
        snap.hw_threads          = 32u;
        snap.cpu_threads_checked = 16u;
        snap.eden_unbiased       = true;
        snap.target_ctx          = kNative1MContext;

        int exit_code = -1;
        const std::string json = hf::build_preflight_doctor_json(snap, &exit_code);
        CHECK(exit_code == 0);
        CHECK(json.find("\"overall_status\": \"WARN\"") != std::string::npos);
        CHECK(json.find("\"exit_code\": 0") != std::string::npos);
        CHECK(json.find("\"warn_count\": 1") != std::string::npos);
        CHECK(json.find("\"fail_count\": 0") != std::string::npos);
        CHECK(json.find("\"eden_unbiased\": true") != std::string::npos);
        CHECK(json.find("\"kv_bytes_per_tok\": 240") != std::string::npos);
    }

    // 4) Synthetic FAIL snapshot (empty HIP_VISIBLE_DEVICES + low RAM @ 8M + JSON escaping) -> exit 2
    {
        hf::PreflightDoctorHostSnapshot snap{};
        snap.meminfo_ok          = true;
        snap.mem_total_gib       = 32.00;
        snap.mem_available_gib   = 28.00;
        snap.hip_visible_devices = "";
        snap.hip_env_set         = false;
        snap.hw_threads          = 16u;
        snap.cpu_threads_checked = 8u;
        snap.target_ctx          = kExtrap8MContext;
        snap.enable_door2        = false;

        int exit_code = -1;
        const std::string json = hf::build_preflight_doctor_json(snap, &exit_code);
        CHECK(exit_code == 2);
        CHECK(json.find("\"overall_status\": \"FAIL\"") != std::string::npos);
        CHECK(json.find("\"exit_code\": 2") != std::string::npos);
        CHECK(json.find("\"fail_count\": 3") != std::string::npos);

        // Ensure special characters in HIP_VISIBLE_DEVICES are properly escaped in JSON output
        snap.hip_visible_devices = "bad\"val\\x";
        const std::string escaped = hf::build_preflight_doctor_json(snap, nullptr);
        CHECK(escaped.find("\"hip_visible_devices\": \"bad\\\"val\\\\x\"") != std::string::npos);
    }

    // 5) Live host probe smoke check (0% GPU, never throws)
    {
        const hf::PreflightDoctorHostSnapshot live = hf::probe_preflight_host_snapshot();
        int live_exit = -1;
        const std::string live_json = hf::build_preflight_doctor_json(live, &live_exit);
        CHECK(live_exit == 0 || live_exit == 2);
        CHECK(live_json.find("\"context_budgets\": {") != std::string::npos);
        CHECK(live_json.find("\"overall_status\": ") != std::string::npos);
    }
}

} // namespace

int main() {
    BenchMetrics bm{};
    test_part_a_superblock_sorter(bm);
    test_part_b_layer_stream_h2d();
    test_part_c_preflight_doctor();
    test_part_d_preflight_doctor_cli_json();

    const auto r1m = WorkstationPreflightDoctor::evaluate(
        WorkstationPreflightDoctor::rx7900xtx_wsl2_1m_profile());
    const auto r8m = WorkstationPreflightDoctor::evaluate(
        WorkstationPreflightDoctor::rx7900xtx_wsl2_8m_profile());

    auto m_igpu = WorkstationPreflightDoctor::rx7900xtx_wsl2_1m_profile();
    m_igpu.hip_visible_devices = "";
    const auto r_igpu = WorkstationPreflightDoctor::evaluate(m_igpu);

    auto m_lowram = WorkstationPreflightDoctor::rx7900xtx_wsl2_8m_profile();
    m_lowram.wsl_ram_gib = 32.0;
    const auto r_lowram = WorkstationPreflightDoctor::evaluate(m_lowram);

    auto m_ccd = WorkstationPreflightDoctor::rx7900xtx_wsl2_1m_profile();
    m_ccd.cpu_threads = 16u;
    const auto r_ccd = WorkstationPreflightDoctor::evaluate(m_ccd);

    auto m_vram = WorkstationPreflightDoctor::rx7900xtx_wsl2_1m_profile();
    m_vram.vram_arena_mib = 25000.0;
    const auto r_vram = WorkstationPreflightDoctor::evaluate(m_vram);

    std::printf("================================================================\n");
    std::printf("test_prefill_planner_cpu: %d passed, %d failed\n", g_pass, g_fail);
    std::printf("  [Part A] REAP-352 WMMA occupancy: M=512 %.2f%% -> M=4096 %.2f%% (+%.2f pp)\n",
                bm.occ_512_reap352 * 100.0, bm.occ_4096_reap352 * 100.0,
                (bm.occ_4096_reap352 - bm.occ_512_reap352) * 100.0);
    std::printf("  [Part A] Stock-512 WMMA occupancy: M=512 %.2f%% -> M=4096 %.2f%% (+%.2f pp)\n",
                bm.occ_512_512e * 100.0, bm.occ_4096_512e * 100.0,
                (bm.occ_4096_512e - bm.occ_512_512e) * 100.0);
    std::printf("  [Part A] Superblock-4096 sort latency (ASan+UBSan): %.3f ms (< 2.0 ms)\n",
                bm.sort_ms_4096);
    std::printf("  [Part C] Preflight verdicts:\n");
    std::printf("    RX 7900 XTX + 47 GiB WSL2 1M:      %s (%u/%u pass)\n",
                to_string(r1m.overall_status), r1m.pass_count, static_cast<unsigned>(r1m.checks.size()));
    std::printf("    RX 7900 XTX + 47 GiB WSL2 8M:      %s (%u/%u pass)\n",
                to_string(r8m.overall_status), r8m.pass_count, static_cast<unsigned>(r8m.checks.size()));
    std::printf("    iGPU trap (HIP_VISIBLE_DEVICES=\"\"): %s\n", to_string(r_igpu.overall_status));
    std::printf("    Low WSL2 RAM (32 GiB @ 8M):        %s\n", to_string(r_lowram.overall_status));
    std::printf("    7950X3D CCD crossing (16 threads): %s\n", to_string(r_ccd.overall_status));
    std::printf("    VRAM arena overshoot (25000 MiB):  %s\n", to_string(r_vram.overall_status));
    std::printf("================================================================\n");

    return (g_fail == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
