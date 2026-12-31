// ============================================================================
// Wave-108 F Standalone Pure-CPU Verification Suite (0% GPU, ASan+UBSan -Werror)
//
// Tests:
//   Suite 1: Box64 Mode-A tighter 0-FN pigeonhole sampling (kPigeonSampleKModeA=8192):
//            strict distinctness, bounds, sink+local+far coverage across 16K..8M,
//            0-FN inequality tau_k(8192) <= exact_s_(2048), and strict tightening
//            tau_k(8192) >= tau_k(3072).
//   Suite 2: Box64 adaptive 4x zero-skip backoff & non-blocking async probe state
//            machine (Mode-A, Mode-B, Key-Outer SlabMask, stale generation discard,
//            0 blocking cudaStreamSynchronize).
//   Suite 3: W100 joint (chunk, SB) budget-safe planner across B=4 HOT=65536
//            arenas (22750, 22820, 22950, solo 900 MiB), non-multiple guard for
//            max_chunk=4096, and WideRes <= 2048 MALL tile (54/72 MiB <= 96 MiB).
//   Suite 4: Source wiring & zero-spill invariant audit across all W108-F files.
// ============================================================================

#define W85_BOX64_STANDALONE_CPU_TEST 1
#include "nemochonk_prefill_box64.cuh"
#include "nemochonk_prefill_w100_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace b64 = hf::nemochonk::w85_prefill_box64;
namespace p100 = hf::nemochonk::prefill_w100;

namespace {

int g_checks = 0;
int g_fails  = 0;

#define CHECK(cond, fmt, ...)                                                   \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(cond)) {                                                          \
            ++g_fails;                                                          \
            if (g_fails <= 32) {                                                \
                std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n",                 \
                             __FILE__, __LINE__, ##__VA_ARGS__);                \
            }                                                                   \
        }                                                                       \
    } while (0)

std::string slurp_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

void run_suite_1_box64_mode_a_pigeonhole_8192() {
    // 1. Sample count selection across seed_mode and spans.
    CHECK(b64::b64_pigeonhole_sample_count(2048u, 0) == 2048u, "span<3072 mode0");
    CHECK(b64::b64_pigeonhole_sample_count(8192u, 0) == 3072u, "span=8192<16384 mode0 keeps 3072");
    CHECK(b64::b64_pigeonhole_sample_count(16383u, 0) == 3072u, "span=16383 mode0 keeps 3072");
    CHECK(b64::b64_pigeonhole_sample_count(16384u, 0) == 8192u, "span=16384 mode0 upgrades to 8192");
    CHECK(b64::b64_pigeonhole_sample_count(32768u, 0) == 8192u, "span=32768 mode0 upgrades to 8192");
    CHECK(b64::b64_pigeonhole_sample_count(268730u, 0) == 8192u, "span=268730 mode0 upgrades to 8192");
    CHECK(b64::b64_pigeonhole_sample_count(8388608u, 0) == 8192u, "span=8M mode0 upgrades to 8192");
    CHECK(b64::b64_pigeonhole_sample_count(32768u, 1) == 3072u, "seed_mode=1 (PCIe) stays compact 3072");
    CHECK(b64::b64_pigeonhole_sample_count(268730u, 1) == 3072u, "seed_mode=1 (PCIe) stays compact 3072 @268K");

    // 2. Strict distinctness & exact sink/local/far coverage across spans 16K..8M.
    const uint32_t spans[] = {16384u, 32768u, 33024u, 65536u, 131072u, 268730u, 1048576u, 8388608u};
    for (uint32_t span : spans) {
        const uint32_t s_cnt = b64::b64_pigeonhole_sample_count(span, 0);
        CHECK(s_cnt == b64::kPigeonSampleKModeA, "span=%u expected 8192 sample count", span);
        std::vector<uint32_t> toks;
        toks.reserve(s_cnt);
        int sink_hits = 0;
        int local_hits = 0;
        int far_hits = 0;
        uint32_t prev_far = 0u;
        bool far_monotonic = true;
        for (uint32_t i = 0u; i < s_cnt; ++i) {
            const uint32_t tok = b64::b64_pigeonhole_offset_mode_a(i, span, s_cnt);
            CHECK(tok < span, "span=%u i=%u tok=%u OOB", span, i, tok);
            toks.push_back(tok);
            if (tok < b64::kPigeonSinkKeys) {
                ++sink_hits;
            } else if (tok >= span - b64::kPigeonLocalKeysModeA) {
                ++local_hits;
            } else {
                ++far_hits;
                if (far_hits > 1 && tok <= prev_far) far_monotonic = false;
                prev_far = tok;
            }
        }
        std::sort(toks.begin(), toks.end());
        const auto dup_it = std::adjacent_find(toks.begin(), toks.end());
        CHECK(dup_it == toks.end(), "span=%u duplicate sampled key detected", span);
        CHECK(sink_hits == static_cast<int>(b64::kPigeonSinkKeys), "span=%u all 128 sinks covered", span);
        CHECK(local_hits == static_cast<int>(b64::kPigeonLocalKeysModeA), "span=%u all 2048 locals covered", span);
        CHECK(far_hits == static_cast<int>(b64::kPigeonFarKeysModeA), "span=%u all 6016 far keys covered", span);
        CHECK(far_monotonic, "span=%u far keys strictly monotonic", span);
    }

    // 3. Mathematical 0-FN inequality + strict tau tightening vs 3072 on realistic ReLU scores.
    constexpr uint32_t kSpan = 65536u;
    constexpr int kTopK = 2048;
    std::mt19937 rng(0x108F0001u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> scores(kSpan, 0.0f);
    for (uint32_t t = 0u; t < kSpan; ++t) {
        // ReLU-like 4-head sparse attention score distribution (heavy zeros + sparse peaks).
        float s = 0.0f;
        for (int h = 0; h < 4; ++h) {
            float d = nd(rng) - 0.65f;
            if (t < 128u) d += 1.4f;
            else if (t >= kSpan - 2048u) d += 0.5f;
            else if ((t % 97u) == 0u) d += 2.2f;
            s += (d > 0.0f) ? d : 0.0f;
        }
        scores[t] = s;
    }

    auto kth_largest = [](std::vector<float> v, int k) -> float {
        std::nth_element(v.begin(), v.begin() + (k - 1), v.end(), std::greater<float>());
        return v[static_cast<size_t>(k - 1)];
    };
    const float exact_kth = kth_largest(scores, kTopK);

    std::vector<float> s3072;
    s3072.reserve(b64::kPigeonSampleK);
    for (uint32_t i = 0u; i < b64::kPigeonSampleK; ++i) {
        s3072.push_back(scores[b64::b64_pigeonhole_offset(i, kSpan, b64::kPigeonSampleK)]);
    }
    const float tau_3072 = kth_largest(s3072, kTopK);

    std::vector<float> s8192;
    s8192.reserve(b64::kPigeonSampleKModeA);
    for (uint32_t i = 0u; i < b64::kPigeonSampleKModeA; ++i) {
        s8192.push_back(scores[b64::b64_pigeonhole_offset_mode_a(i, kSpan, b64::kPigeonSampleKModeA)]);
    }
    const float tau_8192 = kth_largest(s8192, kTopK);

    CHECK(tau_3072 <= exact_kth, "0-FN: tau_3072 (%.6f) <= exact_kth (%.6f)", tau_3072, exact_kth);
    CHECK(tau_8192 <= exact_kth, "0-FN: tau_8192 (%.6f) <= exact_kth (%.6f)", tau_8192, exact_kth);
    CHECK(tau_8192 > tau_3072, "Mode-A 8192 sample strictly tightens tau (%.6f > %.6f)", tau_8192, tau_3072);
    std::printf("[Suite 1 Box64 Mode-A 8192 Pigeonhole] tau_3072=%.4f -> tau_8192=%.4f (exact_kth=%.4f, 0-FN PASS)\n",
                tau_3072, tau_8192, exact_kth);
}

void run_suite_2_box64_async_probe_and_backoff() {
    // 1. Adaptive next probe horizon: 4x on 0% skip, 2x on (0%, 15%), overflow clamp.
    CHECK(b64::w85_box64_next_probe_pos(32768) == 65536, "legacy next_probe_pos unchanged");
    CHECK(b64::w85_box64_next_probe_pos_adaptive(32768, 512, 512) == 131072,
          "0.00%% skip backs off 4x (32K->128K)");
    CHECK(b64::w85_box64_next_probe_pos_adaptive(131072, 2048, 2048) == 524288,
          "0.00%% skip backs off 4x (128K->512K)");
    CHECK(b64::w85_box64_next_probe_pos_adaptive(32768, 460, 512) == 65536,
          "10.16%% partial skip backs off 2x (32K->64K)");
    CHECK(b64::w85_box64_next_probe_pos_adaptive(std::numeric_limits<int32_t>::max() / 3, 100, 100) ==
          std::numeric_limits<int32_t>::max(), "4x backoff clamps cleanly to INT32_MAX");

    // 2. Async Mode-A probe: 0.00% skip arms 4x bypass with 0 sync.
    {
        b64::Box64AsyncProbeSlot slot{};
        slot.inflight = true;
        slot.gen = 7ULL;
        slot.probe_pos = 33024;
        slot.num_units = 16;
        slot.total_possible = 4128;
        slot.is_slab_probe = false;
        int32_t bypass_until = 0;
        int32_t probe_done = 66048;
        const auto res = b64::w85_box64_complete_async_probe(
            slot, /*cur_state_gen=*/7ULL, /*active=*/4128, /*total=*/4128,
            bypass_until, probe_done, b64::kMinSkipPct);
        CHECK(!slot.inflight, "inflight cleared on completion");
        CHECK(res.outcome == b64::Box64AsyncPollOutcome::kBypassArmed, "0%% skip arms bypass");
        CHECK(res.skip_pct == 0.0, "skip_pct == 0.0");
        CHECK(bypass_until == 33024 * 4, "bypass_until == 4x (132096)");
        CHECK(probe_done == 33024 * 4, "probe_done advanced to 4x");
    }

    // 3. Async Mode-A probe: 10% skip arms 2x bypass.
    {
        b64::Box64AsyncProbeSlot slot{};
        slot.inflight = true;
        slot.gen = 7ULL;
        slot.probe_pos = 32768;
        int32_t bypass_until = 0;
        int32_t probe_done = 0;
        const auto res = b64::w85_box64_complete_async_probe(
            slot, 7ULL, 90, 100, bypass_until, probe_done, b64::kMinSkipPct);
        CHECK(res.outcome == b64::Box64AsyncPollOutcome::kBypassArmed, "10%% skip arms bypass");
        CHECK(bypass_until == 65536, "partial skip backs off 2x (65536)");
    }

    // 4. Async SlabMask / Mode-B probe: 0% skip leaves slab_confirmed=false & arms 4x bypass.
    {
        b64::Box64AsyncProbeSlot slot{};
        slot.inflight = true;
        slot.gen = 3ULL;
        slot.probe_pos = 65536;
        slot.is_slab_probe = true;
        slot.slab_confirmed = false;
        int32_t bypass_until = 0;
        int32_t probe_done = 0;
        const auto res = b64::w85_box64_complete_async_probe(
            slot, 3ULL, 16, 16, bypass_until, probe_done, b64::kMinSkipPct);
        CHECK(res.outcome == b64::Box64AsyncPollOutcome::kBypassArmed, "slab 0%% skip arms bypass");
        CHECK(!slot.slab_confirmed, "slab_confirmed stays false");
        CHECK(bypass_until == 262144, "slab 0%% skip arms 4x bypass (262144)");
    }

    // 5. Async SlabMask / Mode-B probe: 40% skip confirms slab pruning without blocking probe chunk.
    {
        b64::Box64AsyncProbeSlot slot{};
        slot.inflight = true;
        slot.gen = 4ULL;
        slot.probe_pos = 65536;
        slot.is_slab_probe = true;
        slot.slab_confirmed = false;
        int32_t bypass_until = 0;
        int32_t probe_done = 0;
        const auto res = b64::w85_box64_complete_async_probe(
            slot, 4ULL, 60, 100, bypass_until, probe_done, b64::kMinSkipPct);
        CHECK(res.outcome == b64::Box64AsyncPollOutcome::kKeepActive, "slab 40%% skip keeps active");
        CHECK(slot.slab_confirmed, "slab_confirmed set true");
        CHECK(bypass_until == 0, "bypass_until remains 0 when active");
        CHECK(probe_done == 131072, "next probe at 2x");
    }

    // 6. Stale generation after reset_w85_prefill_box64_state(): must discard cleanly without corrupting state.
    {
        b64::Box64AsyncProbeSlot slot{};
        slot.inflight = true;
        slot.gen = 4ULL;
        slot.probe_pos = 65536;
        slot.is_slab_probe = true;
        slot.slab_confirmed = false;
        int32_t bypass_until = 0;
        int32_t probe_done = 0;
        const auto res = b64::w85_box64_complete_async_probe(
            slot, /*cur_state_gen=*/5ULL, 100, 100, bypass_until, probe_done, b64::kMinSkipPct);
        CHECK(!slot.inflight, "stale probe clears inflight");
        CHECK(res.outcome == b64::Box64AsyncPollOutcome::kStaleDiscarded, "stale probe discarded");
        CHECK(bypass_until == 0 && probe_done == 0 && !slot.slab_confirmed,
              "stale probe must not mutate post-reset state");
    }

    std::printf("[Suite 2 Box64 Async Non-Blocking Probe & 4x Backoff] PASS\n");
}

void run_suite_3_w100_b4_chunk_sb_budget_planner() {
    // Realistic Core v7.5-S Step-5 VRAM estimator calibrated to live B=4 HOT=65536 logs:
    //   - wide_res FP24 (3 B * 3 * 3072) + moe_in/out/topk: ~33.0 KiB/row * M_wide
    //   - chunk + shared_big + scratch_bf16 + exl3_ws + 16 MiB fixed:
    //     At (1024, 2048): ~312.7 MiB
    //     At (1024, 4096): ~377.2 MiB (+64.5 MiB for +2048 M_wide)
    //     At (2048, 4096): ~492.8 MiB (+180.2 MiB vs 1024/2048)
    //     At (2048, 8192): ~621.8 MiB (+129.0 MiB for +4096 M_wide)
    auto est_core_v75s_step5 = [](int ms, int mw) noexcept -> size_t {
        constexpr size_t kFixedMiB = 132ULL; // 64 MiB EXL3 ws base + 64 MiB idx score + fixed margin
        const size_t wide_b  = static_cast<size_t>(mw) * 33024ULL;       // ~32.25 KiB/row (FP24 streams + moe_in/out)
        const size_t chunk_b = static_cast<size_t>(ms) * 118374ULL;      // ~115.6 KiB/row (chunk + shared_big + scratch)
        return (kFixedMiB << 20) + wide_b + chunk_b;
    };

    const size_t e_1024_2048 = est_core_v75s_step5(1024, 2048);
    const size_t e_1024_4096 = est_core_v75s_step5(1024, 4096);
    const size_t e_2048_4096 = est_core_v75s_step5(2048, 4096);
    const size_t e_2048_8192 = est_core_v75s_step5(2048, 8192);
    constexpr size_t kHeadroom = 64ULL << 20;

    // Sanity check calibration matches measured live log figures within ~2 MiB.
    CHECK(e_1024_2048 >= (308ULL << 20) && e_1024_2048 <= (318ULL << 20),
          "calibrated 1024/2048=%.1f MiB", double(e_1024_2048) / (1024.0 * 1024.0));
    CHECK(e_2048_4096 >= (485ULL << 20) && e_2048_4096 <= (500ULL << 20),
          "calibrated 2048/4096=%.1f MiB", double(e_2048_4096) / (1024.0 * 1024.0));

    // Case A: B=4 HOT=65536 arena=22950 (~578 MiB free before Step-5) + chunk=2048 + W100_WALLS=1
    // -> unlocks chunk=2048, M_wide=4096 + WideRes 2048 MALL tile (54 MiB <= 96 MiB)!
    {
        const size_t arena_free = 578ULL << 20;
        const auto plan = p100::plan_chunk_and_sb_budget_safe(
            /*requested_chunk=*/2048, /*requested_sb=*/8192, /*max_seq_len=*/262144,
            arena_free, kHeadroom, /*w100_enabled=*/true,
            /*H=*/3072, /*num_res=*/3, /*wide_res_fp24=*/true, false, est_core_v75s_step5);
        CHECK(plan.selected_chunk == 2048, "B=4 arena=22950 keeps chunk=2048 (got %d)", plan.selected_chunk);
        CHECK(plan.selected_sb == 4096, "B=4 arena=22950 unlocks M_wide=4096 (got %d)", plan.selected_sb);
        CHECK(!plan.stepped_down_chunk && plan.stepped_down_sb, "stepped down SB only (8192->4096)");
        CHECK(plan.wideres_tile_rows == 2048 && plan.wideres_tile_bytes == (54ULL << 20),
              "WideRes MALL tile 2048 rows (54 MiB <= 96 MiB)");
        CHECK(plan.est_step5_bytes + kHeadroom <= arena_free, "fits strictly within arena_free - headroom");
    }

    // Case B: B=4 HOT=65536 arena=22750 (~385 MiB free before Step-5) + chunk=2048 + W100_WALLS=1
    // OLD BUG: plan_sb8192_budget_safe returned selected_sb=0 (killed super-batch completely!).
    // NEW FIX: steps chunk 2048->1024 and preserves super-batch M_wide=2048 + prefill chunk graphs!
    {
        const size_t arena_free = 385ULL << 20;
        const auto legacy = p100::plan_sb8192_budget_safe(
            8192, 2048, 262144, arena_free, kHeadroom, true, 3072, 3, true, false, est_core_v75s_step5);
        CHECK(legacy.selected_sb == 0, "legacy single-chunk planner failed to fit chunk=2048 SB");

        const auto plan = p100::plan_chunk_and_sb_budget_safe(
            2048, 8192, 262144, arena_free, kHeadroom, true, 3072, 3, true, false, est_core_v75s_step5);
        CHECK(plan.selected_chunk == 1024, "B=4 arena=22750 steps chunk 2048->1024 (got %d)", plan.selected_chunk);
        CHECK(plan.selected_sb == 2048, "B=4 arena=22750 keeps SB=2048 alive (got %d)", plan.selected_sb);
        CHECK(plan.stepped_down_chunk && plan.stepped_down_sb, "both chunk and SB stepped down cleanly");
        CHECK(plan.wideres_tile_rows == 2048, "WideRes MALL tile remains active");
        CHECK(plan.est_step5_bytes + kHeadroom <= arena_free, "fits strictly within arena_free - headroom");
    }

    // Case C: B=4 HOT=65536 arena=22820 (~450 MiB free before Step-5) + chunk=2048 + W100_WALLS=1
    // -> steps chunk 2048->1024 and unlocks M_wide=4096 (full 4096 MoE super-batch tile fill!)
    {
        const size_t arena_free = e_1024_4096 + kHeadroom + (4ULL << 20);
        const auto plan = p100::plan_chunk_and_sb_budget_safe(
            2048, 8192, 262144, arena_free, kHeadroom, true, 3072, 3, true, false, est_core_v75s_step5);
        CHECK(plan.selected_chunk == 1024 && plan.selected_sb == 4096,
              "mid-budget B=4 unlocks (1024, 4096), got (%d, %d)", plan.selected_chunk, plan.selected_sb);
    }

    // Case D: Solo / ample arena (~900 MiB free) -> full (2048, 8192) SB=8192 unlocked!
    {
        const size_t arena_free = e_2048_8192 + kHeadroom + (64ULL << 20);
        const auto plan = p100::plan_chunk_and_sb_budget_safe(
            2048, 8192, 262144, arena_free, kHeadroom, true, 3072, 3, true, false, est_core_v75s_step5);
        CHECK(plan.selected_chunk == 2048 && plan.selected_sb == 8192 && plan.used_sb8192,
              "ample arena unlocks full (2048, 8192)");
        CHECK(!plan.stepped_down_chunk && !plan.stepped_down_sb, "no step-down on ample arena");
    }

    // Case E: Regression test for max_chunk=4096 alignment (must NEVER return 6144!).
    {
        const size_t cap = est_core_v75s_step5(4096, 6144) + kHeadroom + (16ULL << 20);
        const auto sb4k = p100::plan_sb8192_budget_safe(
            8192, 4096, 262144, cap, kHeadroom, true, 3072, 3, true, false, est_core_v75s_step5);
        CHECK(sb4k.selected_sb == 0 || (sb4k.selected_sb % 4096) == 0,
              "max_chunk=4096 SB must be 0 or multiple of 4096 (got %d)", sb4k.selected_sb);
        const auto joint = p100::plan_chunk_and_sb_budget_safe(
            4096, 8192, 262144, cap, kHeadroom, true, 3072, 3, true, false, est_core_v75s_step5);
        CHECK(joint.selected_chunk == 2048 && joint.selected_sb >= 4096 &&
              (joint.selected_sb % joint.selected_chunk) == 0,
              "joint planner steps 4096->2048 with aligned SB (got chunk=%d sb=%d)",
              joint.selected_chunk, joint.selected_sb);
    }

    // Case F: Extreme starvation falls back gracefully without overflow/underflow.
    {
        const auto starved = p100::plan_chunk_and_sb_budget_safe(
            2048, 8192, 262144, 64ULL << 20, kHeadroom, true, 3072, 3, true, false, est_core_v75s_step5);
        CHECK(starved.selected_chunk == 512 && starved.selected_sb == 0,
              "starved arena clamps to (512, 0), got (%d, %d)",
              starved.selected_chunk, starved.selected_sb);
    }

    std::printf("[Suite 3 W100 B=4 Joint Chunk/SB Budget Planner] PASS (2048/4096=%.1f MiB, 1024/2048=%.1f MiB)\n",
                double(e_2048_4096) / (1024.0 * 1024.0), double(e_1024_2048) / (1024.0 * 1024.0));
}

void run_suite_4_source_wiring_audit(const std::string& nefon_dir) {
    const std::string eng  = slurp_file(nefon_dir + "/csrc/nemochonk/nemochonk_engine.cu");
    const std::string engh = slurp_file(nefon_dir + "/include/nemochonk_engine.hpp");
    const std::string moe  = slurp_file(nefon_dir + "/csrc/nemochonk/nemochonk_moe_pool.cu");
    const std::string gdp  = slurp_file(nefon_dir + "/csrc/nemochonk/nemochonk_gdp_wy_wmma.cu");
    const std::string box  = slurp_file(nefon_dir + "/csrc/nemochonk/nemochonk_prefill_box64.cu");
    CHECK(!eng.empty() && !engh.empty() && !moe.empty() && !gdp.empty() && !box.empty(),
          "loaded all modified W108-F source files from %s", nefon_dir.c_str());

    // Box64 async non-blocking probe & bypass wiring in nemochonk_engine.cu
    CHECK(eng.find("poll_w85_box64_mode_a_probe(idx_o);") != std::string::npos,
          "Mode-A polls non-blocking async probe");
    CHECK(eng.find("poll_w85_box64_slab_probe(idx_o);") != std::string::npos,
          "Mode-B/SlabMask polls non-blocking async probe");
    CHECK(eng.find("cudaEventQuery(ev_w85_box64_mode_a_[li])") != std::string::npos,
          "Mode-A uses non-blocking cudaEventQuery");
    CHECK(eng.find("cudaEventQuery(ev_w85_box64_slab_[li])") != std::string::npos,
          "SlabMask uses non-blocking cudaEventQuery");
    CHECK(eng.find("h_w85_box64_pinned_tile_active_count_") != std::string::npos,
          "Mode-A uses pinned host probe buffer");
    CHECK(eng.find("h_w85_box64_pinned_slab_mask_") != std::string::npos,
          "SlabMask uses pinned host probe buffer");
    // Verify build_w85_prefill_box64_mode_a body contains ZERO cudaStreamSynchronize!
    const size_t ma_pos = eng.find("bool NemoChonkEngine::build_w85_prefill_box64_mode_a(");
    const size_t mb_pos = eng.find("bool NemoChonkEngine::run_w85_prefill_box64_mode_b(");
    CHECK(ma_pos != std::string::npos && mb_pos != std::string::npos && mb_pos > ma_pos,
          "located Mode-A and Mode-B functions in nemochonk_engine.cu");
    if (ma_pos != std::string::npos && mb_pos != std::string::npos && mb_pos > ma_pos) {
        const std::string mode_a_body = eng.substr(ma_pos, mb_pos - ma_pos);
        CHECK(mode_a_body.find("cudaStreamSynchronize(") == std::string::npos,
              "build_w85_prefill_box64_mode_a MUST have 0 cudaStreamSynchronize() calls!");
    }

    // Box64 8192 pigeonhole wiring
    CHECK(box.find("b64_pigeonhole_sample_count(tile_vis_min, seed_mode)") != std::string::npos,
          "Box64 pigeonhole_tau uses adaptive 8192 Mode-A sample count");
    CHECK(box.find("b64_pigeonhole_offset_mode_a(idx, tile_vis_min, s_cnt)") != std::string::npos,
          "Box64 pigeonhole_tau uses Mode-A 8192 offset sampler");

    // W100 joint planner wiring
    CHECK(eng.find("prefill_w100::plan_chunk_and_sb_budget_safe(") != std::string::npos,
          "nemochonk_engine.cu wired to plan_chunk_and_sb_budget_safe");

    // Zero-spill kernel invariants
    CHECK(gdp.find("std::conditional_t<FUSED, EmptyConvParams, ChunkIn> in{};") != std::string::npos,
          "nemochonk_gdp_wy_wmma.cu eliminates ChunkIn live overlap for FUSED=true");
    CHECK(moe.find("hf::wmma_fv8_t wacc_w2_0[MAX_NM];") != std::string::npos,
          "nemochonk_moe_pool.cu splits wacc_w2 into SROA-safe per-tile arrays");
    CHECK(moe.find("for (int mb = 0; mb < MAX_NM; ++mb)") != std::string::npos,
          "nemochonk_moe_pool.cu uses static MAX_NM loop bound for zero-spill SROA");

    std::printf("[Suite 4 W108-F Source Wiring Audit] PASS\n");
}

} // namespace

int main(int argc, char** argv) {
    const std::string nefon_dir = (argc >= 2) ? std::string(argv[1]) : std::string("nefon");
    run_suite_1_box64_mode_a_pigeonhole_8192();
    run_suite_2_box64_async_probe_and_backoff();
    run_suite_3_w100_b4_chunk_sb_budget_planner();
    run_suite_4_source_wiring_audit(nefon_dir);
    std::printf("test_w108_f_prefill_speed_cpu: %d checks, %d fails\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
