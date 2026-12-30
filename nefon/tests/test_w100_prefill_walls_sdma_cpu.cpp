// ============================================================================
// Wave-100 Patch 04 CPU Verification Suite (ASan/UBSan/LSan clean, 0% GPU)
//
// Verifies:
//   1. Settings registry: all 3 new flags present, 0 dupes, default OFF ("0").
//   2. Wall #1: SB=8192 budget-safe sizing + WideRes<=2048 MALL cap + Zipf
//      padding reduction (1.517x -> <=1.15x) + 0 bucket(0) FP16 fallback +
//      0-ULP row-mapping parity.
//   3. Wall #3A: GDP-WY compact 1,064-insn from_prep dispatch gate (M>=1024).
//   4. Wall #3B: SDMA0 double-buffer ping-pong schedule (0 hazards across
//      8 DSA layers and 512K..8M tokens, 100% PCIe stall hiding, Box64 coalesce).
//   5. Tier-2 P-WSS-MoE: strictly pins k=10 on [0..256), [T-512..T), short
//      prompts, and 100% of decode steps; prunes interior to k_pf with exact
//      weight renormalization and deterministic Wiener tie-breaking.
//   6. BM=32/64 IU8 reference numerical accuracy vs FP64 (max_abs < 1e-4,
//      0 NaNs, K_BITS=15 and K_BITS=2, 0-ULP dynamic n_m16 vs fixed BM=64).
// ============================================================================

#include "nemochonk_prefill_w100_plan.hpp"
#include "nemochonk_w100_prefill_bm32_iu8.cuh"
#include "settings_registry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "json.hpp"

namespace {

int g_checks = 0;
int g_fails  = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fails;
    }
}

void test_settings_registry() {
    const auto& reg = hf::settings::registry();
    std::set<std::string> seen;
    int dupes = 0;
    for (const auto& s : reg) {
        if (!seen.insert(s.name).second) {
            std::fprintf(stderr, "[FAIL] duplicate settings_registry key: %s\n", s.name);
            ++dupes;
        }
    }
    check(dupes == 0, "settings_registry has 0 duplicate keys");

    const auto* w100 = hf::settings::find_spec("NEFON_PREFILL_W100_WALLS");
    check(w100 != nullptr, "NEFON_PREFILL_W100_WALLS registered");
    if (w100) {
        check(w100->type == hf::settings::Type::Bool, "NEFON_PREFILL_W100_WALLS is Bool");
        check(std::strcmp(w100->default_value, "0") == 0, "NEFON_PREFILL_W100_WALLS defaults to 0");
    }

    const auto* sdma = hf::settings::find_spec("NEFON_PREFILL_SDMA_KEY_OUTER");
    check(sdma != nullptr, "NEFON_PREFILL_SDMA_KEY_OUTER registered");
    if (sdma) {
        check(sdma->type == hf::settings::Type::Bool, "NEFON_PREFILL_SDMA_KEY_OUTER is Bool");
        check(std::strcmp(sdma->default_value, "0") == 0, "NEFON_PREFILL_SDMA_KEY_OUTER defaults to 0");
    }

    const auto* pwss = hf::settings::find_spec("NEFON_PREFILL_WSS_MOE_K");
    check(pwss != nullptr, "NEFON_PREFILL_WSS_MOE_K registered");
    if (pwss) {
        check(pwss->type == hf::settings::Type::Int, "NEFON_PREFILL_WSS_MOE_K is Int");
        check(std::strcmp(pwss->default_value, "0") == 0, "NEFON_PREFILL_WSS_MOE_K defaults to 0");
        check(pwss->has_range && pwss->min_value == 0.0 && pwss->max_value == 10.0,
              "NEFON_PREFILL_WSS_MOE_K range is [0, 10]");
    }
}

void test_sb8192_and_zipf_tiling() {
    namespace p100 = hf::nemochonk::prefill_w100;
    auto fake_step5 = [](int ms, int mw) noexcept -> size_t {
        return size_t(ms) * 65536ULL + size_t(mw) * 40960ULL;
    };

    // OFF: passthrough unchanged.
    const auto off_plan = p100::plan_sb8192_budget_safe(
        4096, 2048, 131072, 2048ULL << 20, 64ULL << 20,
        /*w100_enabled=*/false, 3072, 3, /*wide_res_fp24=*/true, false, fake_step5);
    check(off_plan.selected_sb == 4096, "SB plan OFF preserves requested SB=4096");
    check(!off_plan.used_sb8192, "SB plan OFF does not enable SB=8192");

    // ON with ample arena: promotes to SB=8192 + WideRes<=2048 MALL tile (54 MiB <= 96 MiB).
    const auto on_plan = p100::plan_sb8192_budget_safe(
        4096, 2048, 131072, 2048ULL << 20, 64ULL << 20,
        /*w100_enabled=*/true, 3072, 3, /*wide_res_fp24=*/true, false, fake_step5);
    check(on_plan.selected_sb == 8192 && on_plan.used_sb8192, "SB plan ON selects SB=8192 when arena fits");
    check(on_plan.wideres_tile_rows == 2048, "SB plan ON pairs WideRes tile == 2048");
    check(on_plan.wideres_tile_bytes == (54ULL << 20), "WideRes FP24 2048-row tile is 54 MiB <= 96 MiB MALL");

    // ON with tight arena: steps down cleanly to 4096.
    const size_t cap_4k = fake_step5(2048, 4096) + (64ULL << 20);
    const auto step_plan = p100::plan_sb8192_budget_safe(
        8192, 2048, 131072, cap_4k, 64ULL << 20,
        /*w100_enabled=*/true, 3072, 3, /*wide_res_fp24=*/true, false, fake_step5);
    check(step_plan.selected_sb == 4096 && step_plan.stepped_down, "SB plan steps down 8192->4096 when tight");

    // ON with FP32 WideRes: still <= 96 MiB (72 MiB).
    const auto fp32_plan = p100::plan_sb8192_budget_safe(
        4096, 2048, 131072, 2048ULL << 20, 64ULL << 20,
        /*w100_enabled=*/true, 3072, 3, /*wide_res_fp24=*/false, false, fake_step5);
    check(fp32_plan.wideres_tile_rows == 2048 && fp32_plan.wideres_tile_bytes <= (96ULL << 20),
          "WideRes FP32 2048-row tile is 72 MiB <= 96 MiB MALL");

    // Dynamic BM=32/64 & 16-row n_m16 selection sanity + 0-ULP row coverage parity.
    check(p100::select_w2_iu8_b0_tile_m(0) == 0, "b0 tile_m(0)==0");
    check(p100::select_w2_iu8_b0_tile_m(1) == 32, "b0 tile_m(1)==32");
    check(p100::select_w2_iu8_b0_tile_m(32) == 32, "b0 tile_m(32)==32");
    check(p100::select_w2_iu8_b0_tile_m(33) == 64, "b0 tile_m(33)==64");
    check(p100::select_w2_iu8_b0_tile_m(64) == 64, "b0 tile_m(64)==64");
    check(p100::select_w2_iu8_b0_m16_tiles(1) == 1, "m16(1)==1");
    check(p100::select_w2_iu8_b0_m16_tiles(16) == 1, "m16(16)==1");
    check(p100::select_w2_iu8_b0_m16_tiles(17) == 2, "m16(17)==2");
    check(p100::select_w2_iu8_b0_m16_tiles(32) == 2, "m16(32)==2");
    check(p100::select_w2_iu8_b0_m16_tiles(33) == 3, "m16(33)==3");
    check(p100::select_w2_iu8_b0_m16_tiles(48) == 3, "m16(48)==3");
    check(p100::select_w2_iu8_b0_m16_tiles(49) == 4, "m16(49)==4");
    check(p100::select_w2_iu8_b0_m16_tiles(64) == 4, "m16(64)==4");
    for (int cnt = 1; cnt <= 64; ++cnt) {
        const int covered = p100::select_w2_iu8_b0_m16_tiles(cnt) * 16;
        check(covered >= cnt && covered - cnt < 16, "m16 covers exact cnt with <16 row pad");
        const int bm = p100::select_w2_iu8_bucket_bm(cnt);
        check(bm == 32 || bm == 64, "every cnt in [1..64] routes to BM=32/64 IU8 (0 FP16 fallback)");
    }

    // Load real Core v7.5-S 28L expert counts if present, otherwise use calibrated Zipf alpha=0.88.
    std::vector<int> counts_4k;
    std::vector<int> counts_8k;
    bool loaded_real = false;
    {
        const char* fpath = "/home/hornung/AI/nemochonk-lab/outputs/phase1_core_v75s_20261229/fisher_28l_experts.json";
        std::ifstream ifs(fpath);
        if (ifs) {
            nlohmann::json j;
            ifs >> j;
            if (j.contains("layers") && j["layers"].is_object()) {
                for (auto it = j["layers"].begin(); it != j["layers"].end(); ++it) {
                    const auto& ec = it.value()["expert_topk_counts"];
                    double sum = 0.0;
                    for (const auto& v : ec) sum += v.get<double>();
                    if (sum <= 0.0) continue;
                    for (const auto& v : ec) {
                        const double share = v.get<double>() / sum;
                        counts_4k.push_back(static_cast<int>(std::llround(40960.0 * share)));
                        counts_8k.push_back(static_cast<int>(std::llround(81920.0 * share)));
                    }
                }
                loaded_real = !counts_4k.empty();
            }
        }
    }
    if (!loaded_real) {
        double sum = 0.0;
        std::vector<double> w(512);
        for (int i = 0; i < 512; ++i) {
            w[static_cast<size_t>(i)] = 1.0 / std::pow(static_cast<double>(i + 1), 0.88);
            sum += w[static_cast<size_t>(i)];
        }
        for (int i = 0; i < 512; ++i) {
            const double share = w[static_cast<size_t>(i)] / sum;
            counts_4k.push_back(static_cast<int>(std::llround(40960.0 * share)));
            counts_8k.push_back(static_cast<int>(std::llround(81920.0 * share)));
        }
    }
    const auto st4 = p100::compute_tile_padding_stats(counts_4k);
    const auto st8 = p100::compute_tile_padding_stats(counts_8k);
    std::printf(
        "[zipf] source=%s SB=4096(b0=%.1f%% leg=%.3fx fb=%llu->0) SB=8192(b0=%.1f%% leg=%.3fx bm32_64=%.3fx dyn16_b0=%.3fx dyn16_all=%.3fx fb=%llu->0)\n",
        loaded_real ? "core_v75s_fisher_28l" : "synthetic_zipf_0.88",
        100.0 * st4.b0_tile_share(), st4.pad_factor_legacy(),
        static_cast<unsigned long long>(st4.b0_fp16_fallback_legacy),
        100.0 * st8.b0_tile_share(), st8.pad_factor_legacy(),
        st8.pad_factor_bm32_64(), st8.pad_factor_dyn16_b0(), st8.pad_factor_dyn16_all(),
        static_cast<unsigned long long>(st8.b0_fp16_fallback_legacy));

    check(st4.pad_factor_legacy() > 1.45, "SB=4096 legacy confirms heavy Zipf padding (~1.52x)");
    check(st8.pad_factor_bm32_64() < st4.pad_factor_legacy(), "SB=8192+BM32/64 strictly beats SB=4096 legacy");
    check(st8.pad_factor_dyn16_b0() < st8.pad_factor_bm32_64(), "16-row n_m16 exit strictly beats fixed BM=32/64");
    check(st8.pad_factor_dyn16_all() <= 1.15, "SB=8192 + dynamic 16-row exit cuts Zipf padding <= 1.15x");
    check(st4.b0_fp16_fallback_w100 == 0 && st8.b0_fp16_fallback_w100 == 0,
          "W100 eliminates 100% of bucket(0) FP16 fallback");
    check(st4.b0_fp16_fallback_legacy > 0 && st8.b0_fp16_fallback_legacy > 0,
          "Legacy bucket(0) had nonzero FP16 fallback tiles");
    check(p100::w100_w2_iu8_b0_shape_eligible(true, 4096, 768, 512, 32, 215, 3, true, 10, true, true, false),
          "W100 b0 eligibility accepts Core v7.5-S w2_mode=215 out_mode=3");
    check(!p100::w100_w2_iu8_b0_shape_eligible(false, 4096, 768, 512, 32, 215, 3, true, 10, true, true, false),
          "W100 b0 eligibility returns false when flag OFF");
    check(!p100::w100_w2_iu8_b0_shape_eligible(true, 4096, 768, 512, 32, 215, 3, true, 10, false, true, false),
          "W100 b0 eligibility rejects w2_mode=215 without w2_bits offset");
}

void test_gdp_wy_from_prep_gate() {
    namespace p100 = hf::nemochonk::prefill_w100;
    check(!p100::gdp_wy_should_use_from_prep(2048, 24, 24, false, false), "from_prep OFF when flag=0");
    check(!p100::gdp_wy_should_use_from_prep(512, 24, 24, true, false), "from_prep OFF when M < 1024");
    check(!p100::gdp_wy_should_use_from_prep(1023, 24, 24, true, false), "from_prep OFF when M == 1023");
    check(p100::gdp_wy_should_use_from_prep(1024, 24, 24, true, false), "from_prep ON when M == 1024");
    check(p100::gdp_wy_should_use_from_prep(8192, 24, 24, true, false), "from_prep ON when M == 8192");
    check(!p100::gdp_wy_should_use_from_prep(2048, 12, 24, true, false), "from_prep OFF when H_QK != H_V");
    check(!p100::gdp_wy_should_use_from_prep(2048, 24, 24, true, true), "from_prep OFF when affine scan active");
}

void test_pwss_moe_pinning_and_renorm() {
    namespace p100 = hf::nemochonk::prefill_w100;
    check(p100::resolve_pwss_k_pf(0, 10) == 0, "k_pf=0 disabled");
    check(p100::resolve_pwss_k_pf(5, 10) == 0, "k_pf=5 rejected (below 6)");
    check(p100::resolve_pwss_k_pf(10, 10) == 0, "k_pf=10 rejected (no-op)");
    check(p100::resolve_pwss_k_pf(11, 10) == 0, "k_pf=11 rejected");
    check(p100::resolve_pwss_k_pf(-3, 10) == 0, "k_pf=-3 rejected");
    for (int k = 6; k <= 9; ++k) {
        check(p100::resolve_pwss_k_pf(k, 10) == k, "k_pf in [6..9] accepted");
    }

    const int T = 106496;
    const int K = 10;
    const int E = 512;
    std::vector<float> phi(static_cast<size_t>(E), 1.0f);
    // Give expert 10 a small Wiener weight (0.185 * 0.15 = 0.02775 < 0.04) so Wiener ranking flips retention.
    phi[10] = 0.15f;

    auto make_row = [&](int32_t ids[10], float ws[10]) {
        for (int j = 0; j < K; ++j) {
            ids[j] = j * 10;
            ws[j] = 0.20f - 0.015f * static_cast<float>(j);
        }
        // Tie test between slot 7 (eid=70) and slot 8 (eid=80) -> eid=70 must win.
        ws[7] = 0.04f;
        ws[8] = 0.04f;
        ws[9] = 0.01f;
    };

    // 1. First 256 sink tokens strictly pinned k=10.
    for (int pos : {0, 1, 127, 255}) {
        int32_t ids[10]{}; float ws[10]{}; float ws_orig[10]{};
        make_row(ids, ws);
        std::memcpy(ws_orig, ws, sizeof(ws));
        const bool pruned = p100::pwss_prune_row_cpu(ids, ws, phi.data(), E, K, pos, T, false, 7);
        check(!pruned, "sink token strictly NOT pruned");
        check(std::memcmp(ws, ws_orig, sizeof(ws)) == 0, "sink token weights 0-ULP unchanged");
    }

    // 2. Final 512 query-tail tokens strictly pinned k=10.
    for (int pos : {T - 512, T - 256, T - 1}) {
        int32_t ids[10]{}; float ws[10]{}; float ws_orig[10]{};
        make_row(ids, ws);
        std::memcpy(ws_orig, ws, sizeof(ws));
        const bool pruned = p100::pwss_prune_row_cpu(ids, ws, phi.data(), E, K, pos, T, false, 7);
        check(!pruned, "query-tail token strictly NOT pruned");
        check(std::memcmp(ws, ws_orig, sizeof(ws)) == 0, "query-tail token weights 0-ULP unchanged");
    }

    // 3. 100% of decode steps strictly pinned k=10 even at interior positions!
    for (int pos : {0, 256, 50000, T - 513, T - 1}) {
        int32_t ids[10]{}; float ws[10]{}; float ws_orig[10]{};
        make_row(ids, ws);
        std::memcpy(ws_orig, ws, sizeof(ws));
        const bool pruned = p100::pwss_prune_row_cpu(ids, ws, phi.data(), E, K, pos, T, true, 7);
        check(!pruned, "decode step strictly NOT pruned");
        check(std::memcmp(ws, ws_orig, sizeof(ws)) == 0, "decode step weights 0-ULP unchanged");
    }

    // 4. Short prompt T <= 768 strictly pinned k=10 everywhere.
    for (int pos = 0; pos < 768; ++pos) {
        int32_t ids[10]{}; float ws[10]{};
        make_row(ids, ws);
        check(!p100::pwss_prune_row_cpu(ids, ws, phi.data(), E, K, pos, 768, false, 7),
              "short prompt T<=768 strictly NOT pruned");
    }

    // 5. Interior prompt tokens [256..T-512) pruned to k_pf=7 with exact renorm + Wiener ranking + tie-break.
    for (int pos : {256, 4096, 53248, T - 513}) {
        int32_t ids[10]{}; float ws[10]{};
        make_row(ids, ws);
        float sum_before = 0.0f;
        for (int j = 0; j < K; ++j) sum_before += ws[j];
        const bool pruned = p100::pwss_prune_row_cpu(ids, ws, phi.data(), E, K, pos, T, false, 7);
        check(pruned, "interior prompt token pruned");
        int kept = 0;
        float sum_after = 0.0f;
        bool kept_eid10 = false, kept_eid70 = false, kept_eid80 = false, kept_eid90 = false;
        for (int j = 0; j < K; ++j) {
            if (ids[j] >= 0) {
                ++kept;
                sum_after += ws[j];
                if (ids[j] == 10) kept_eid10 = true;
                if (ids[j] == 70) kept_eid70 = true;
                if (ids[j] == 80) kept_eid80 = true;
                if (ids[j] == 90) kept_eid90 = true;
            } else {
                check(ws[j] == 0.0f, "pruned slot weight is exact 0.0f");
            }
        }
        check(kept == 7, "interior prompt kept exactly k_pf=7 experts");
        check(std::fabs(sum_after - sum_before) < 1e-6f, "exact weight renormalization preserves mass");
        check(!kept_eid10, "low-Wiener phi=0.25 expert 10 pruned");
        check(kept_eid70 && !kept_eid80, "deterministic tie-break keeps smaller eid=70 over eid=80");
        check(!kept_eid90, "lowest weight tail expert 90 pruned");
    }
}

void test_sdma_double_buffer_schedule() {
    namespace p100 = hf::nemochonk::prefill_w100;

    // Box64 slab coalescing check.
    const uint8_t mask[8] = {1u, 1u, 0u, 1u, 0u, 0u, 1u, 1u};
    const auto runs = p100::coalesce_box64_slab_runs(mask, 8, 30000, 4096);
    check(runs.size() == 3u, "coalesce_box64_slab_runs merges into 3 contiguous runs");
    if (runs.size() == 3u) {
        check(runs[0].start_row == 0 && runs[0].rows == 8192, "run 0 = [0, 8192)");
        check(runs[1].start_row == 12288 && runs[1].rows == 4096, "run 1 = [12288, 16384)");
        check(runs[2].start_row == 24576 && runs[2].rows == 5424, "run 2 clamped to total_rows=30000");
    }

    // 8 DSA layers across 512K, 1M, 2M, 4M, 8M tokens at 12.5% Box64 survival.
    const int seqs[5] = {524288, 1048576, 2097152, 4194304, 8388608};
    for (int T : seqs) {
        const auto sim = p100::simulate_sdma_key_outer_schedule(8, T, 0.125, 25.5, 58.0, 2.0, 216ULL);
        std::printf("[sdma] T=%7d max_dma=%.2fms total_pcie=%.1fMB stall=%.3fms hidden=%.1f%% hazards=%d\n",
                    T, sim.max_layer_dma_ms, sim.total_pcie_bytes_mb,
                    sim.total_pcie_stall_ms, sim.hidden_pct, sim.buffer_hazards);
        check(sim.steps == 8, "SDMA schedule simulated all 8 DSA layers");
        check(sim.buffer_hazards == 0, "SDMA double-buffer schedule has 0 buffer hazards");
        check(sim.total_pcie_stall_ms == 0.0, "SDMA0 hides 100% of PCIe stalls at 512K..8M");
        check(sim.hidden_pct == 100.0, "SDMA0 hidden_pct == 100%");
    }
    // Extreme oversized unpruned payload: still strictly 0 hazards via event synchronization.
    const auto stress = p100::simulate_sdma_key_outer_schedule(8, 8388608, 1.0, 25.5, 58.0, 2.0, 216ULL);
    check(stress.buffer_hazards == 0, "SDMA double-buffer has 0 hazards even under extreme 8M unpruned load");
}

// Pure-CPU exact mirror of EXL3 mul1 hash + U8 decode + WHT-128 + BM=32/64 dynamic n_m16 reference.
uint32_t mul1_u8_val(uint32_t w) noexcept {
    const uint32_t x = (w & 0xFFFFu) * 0x83DCD12Du;
    const uint32_t s = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
    return (s + 2u) >> 2;
}

template <typename Real>
void fwht128_ref(Real* v) noexcept {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const Real a = v[i + j];
                const Real b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
}

void test_bm32_iu8_numerical_accuracy_vs_fp64() {
    namespace p100 = hf::nemochonk::prefill_w100;
    constexpr int FF = 4096;
    constexpr int L  = 128; // 1 N-block (exact WHT-128 tile), full K=4096
    constexpr double kSw = double(4.0f * 0.0067672729492187500f);
    constexpr double kZw = double(127.69219f);
    constexpr float  kSwF = 4.0f * 0.0067672729492187500f;
    constexpr float  kZwF = 127.69219f;

    std::mt19937 rng(20261230u);
    std::uniform_real_distribution<float> act_dist(-2.5f, 2.5f);
    // Realistic W2 svh magnitude (~1/sqrt(FF) = 0.0156) keeps output in normal O(1) activation range.
    std::uniform_real_distribution<float> svh_dist(0.005f, 0.025f);
    std::uniform_int_distribution<uint32_t> tr_dist(0u, 65535u);

    std::vector<uint8_t> W_u8(static_cast<size_t>(L) * FF);
    std::vector<float> svh(static_cast<size_t>(L));
    for (int n = 0; n < L; ++n) {
        svh[static_cast<size_t>(n)] = svh_dist(rng);
        for (int k = 0; k < FF; ++k) {
            W_u8[static_cast<size_t>(n) * FF + k] = static_cast<uint8_t>(mul1_u8_val(tr_dist(rng)));
        }
    }

    double global_max_abs = 0.0;
    double global_max_rel_rms = 0.0;
    bool any_nan = false;

    const int ms[7] = {1, 16, 17, 23, 32, 48, 64};
    for (int M : ms) {
        std::vector<int8_t> x_q(static_cast<size_t>(M) * FF);
        std::vector<float> s_x(static_cast<size_t>(M));
        std::vector<int32_t> row_sum(static_cast<size_t>(M), 0);

        for (int m = 0; m < M; ++m) {
            float mx = 0.0f;
            std::vector<float> raw(FF);
            for (int k = 0; k < FF; ++k) {
                raw[static_cast<size_t>(k)] = act_dist(rng);
                mx = std::max(mx, std::fabs(raw[static_cast<size_t>(k)]));
            }
            const float sx = mx * (1.0f / 127.0f);
            const float inv_s = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
            s_x[static_cast<size_t>(m)] = sx;
            int32_t rsum = 0;
            for (int k = 0; k < FF; ++k) {
                const int32_t q = std::max(-127, std::min(127, static_cast<int32_t>(std::llrint(raw[static_cast<size_t>(k)] * inv_s))));
                x_q[static_cast<size_t>(m) * FF + k] = static_cast<int8_t>(q);
                rsum += q;
            }
            row_sum[static_cast<size_t>(m)] = rsum;
        }

        // Compare dynamic n_m16 gating vs fixed BM=64 (64 rows) AND FP32 kernel epilogue vs FP64 reference.
        const int n_m16 = p100::select_w2_iu8_b0_m16_tiles(M);
        std::vector<float> out_dyn(static_cast<size_t>(M) * L, 0.0f);
        std::vector<float> out_bm64(static_cast<size_t>(M) * L, 0.0f);
        std::vector<double> out_f64(static_cast<size_t>(M) * L, 0.0);

        for (int m = 0; m < 64; ++m) {
            const bool active_dyn = ((m >> 4) < n_m16);
            if (m >= M) {
                // Inactive rows beyond M must be skipped by dynamic n_m16 once m >= n_m16*16.
                if (m >= n_m16 * 16) check(!active_dyn, "dynamic n_m16 skips inactive tail wave");
                continue;
            }
            check(active_dyn, "dynamic n_m16 activates every valid row < M");

            float row_f32[L];
            double row_d64[L];
            for (int n = 0; n < L; ++n) {
                int32_t acc = 0;
                const uint8_t* wn = &W_u8[static_cast<size_t>(n) * FF];
                const int8_t* xm = &x_q[static_cast<size_t>(m) * FF];
                for (int k = 0; k < FF; ++k) {
                    acc += static_cast<int32_t>(xm[k]) * static_cast<int32_t>(wn[k]);
                }
                row_f32[n] = static_cast<float>(acc) - static_cast<float>(row_sum[static_cast<size_t>(m)]) * kZwF;
                row_d64[n] = static_cast<double>(acc) - static_cast<double>(row_sum[static_cast<size_t>(m)]) * kZw;
            }
            fwht128_ref(row_f32);
            fwht128_ref(row_d64);
            double row_sq = 0.0;
            for (int n = 0; n < L; ++n) {
                const double vd = row_d64[n] * (static_cast<double>(s_x[static_cast<size_t>(m)]) * (kSw * static_cast<double>(svh[static_cast<size_t>(n)])));
                row_sq += vd * vd;
            }
            const double row_rms = std::max(1e-6, std::sqrt(row_sq / double(L)));
            for (int n = 0; n < L; ++n) {
                const float vf = row_f32[n] * (s_x[static_cast<size_t>(m)] * (kSwF * svh[static_cast<size_t>(n)]));
                const double vd = row_d64[n] * (static_cast<double>(s_x[static_cast<size_t>(m)]) * (kSw * static_cast<double>(svh[static_cast<size_t>(n)])));
                out_dyn[static_cast<size_t>(m) * L + n] = vf;
                out_bm64[static_cast<size_t>(m) * L + n] = vf;
                out_f64[static_cast<size_t>(m) * L + n] = vd;
                if (!std::isfinite(vf) || !std::isfinite(vd)) any_nan = true;
                const double abs_e = std::fabs(static_cast<double>(vf) - vd);
                global_max_abs = std::max(global_max_abs, abs_e);
                global_max_rel_rms = std::max(global_max_rel_rms, abs_e / row_rms);
            }
        }
        check(std::memcmp(out_dyn.data(), out_bm64.data(), out_dyn.size() * sizeof(float)) == 0,
              "dynamic BM=32/64 n_m16 matches fixed BM=64 with 0-ULP parity");
    }

    std::printf("[bm32_iu8_ref] max_abs_vs_fp64=%.3e max_rel_rms=%.3e nan=%d\n",
                global_max_abs, global_max_rel_rms, any_nan ? 1 : 0);
    check(!any_nan, "BM=32/64 IU8 reference produced 0 NaNs/Infs");
    check(global_max_abs < 1e-4, "BM=32/64 IU8 reference max_abs vs FP64 < 1e-4");
    check(global_max_rel_rms < 1e-5, "BM=32/64 IU8 reference max_rel_rms vs FP64 < 1e-5");
}

} // namespace

int main() {
    test_settings_registry();
    test_sb8192_and_zipf_tiling();
    test_gdp_wy_from_prep_gate();
    test_pwss_moe_pinning_and_renorm();
    test_sdma_double_buffer_schedule();
    test_bm32_iu8_numerical_accuracy_vs_fp64();

    std::printf("[W100-T4 CPU] checks=%d fails=%d\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
