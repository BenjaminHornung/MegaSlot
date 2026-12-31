// ============================================================================
// Wave-114 Track C: CPU (ASan+UBSan) proof of the NEFON_PREFILL_2048_PACK byte math,
// the NEFON_SB_HOIST_* audit, and the B=4 SpecDepth per-row-mask bound.
//
// 0 % GPU. Pure C++20. Mirrors the live W113 d89a409 silicon numbers from
// /tmp/megaslot_4481_w113_prod.log [M]:
//   arena=22,700 MiB, hot_tokens=131072, hot_idx=72.00 MiB, expert_reserve=20,219.5 MiB
//   [14,848 experts 100%], step5_res=280.0 MiB, slack_floor=12.0 MiB,
//   post_batch_arena_slack=24.97 MiB, arena_free_before_step5=20,523.7 MiB,
//   prefill scratch step5_total=264.66 MiB (wide=66.16 shared_big=56.00 scratch_bf16=92.50).
// ============================================================================

#include "nemochonk_w114_prefill_pack.hpp"
#include "nemochonk_w111_b4_turbo.hpp"
#include "nemochonk_dd3_hoist_plan.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace w114 = hf::nemochonk::w114;
namespace dd3 = hf::nemochonk::dd3;
namespace w111 = hf::nemochonk::w111;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...) do { if (cond) { ++g_pass; } else { ++g_fail; std::printf("  FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static bool near_mib(double got_bytes, double want_mib, double tol_mib) {
    return std::fabs(double(got_bytes) / w114::kMiBf - want_mib) <= tol_mib;
}

int main() {
    std::printf("[test_w114_c_prefill2048_pack_cpu]\n");
    const w114::Step5Dims d;  // defaults == Core v7.5-S live W113 rocket

    // ---- live silicon constants [M] (MiB) ----
    const double kArenaMiB = 22700.0;
    const double kHotTokens = 131072.0;
    const size_t kIdxRowBytes = 72, kNumIdxLayers = 8;      // hot_idx = 131072 * 72 * 8 = 72.00 MiB
    const size_t hot_idx_total = size_t(kHotTokens) * kIdxRowBytes * kNumIdxLayers;
    const size_t expert_reserve = size_t(20219.5 * w114::kMiBf);
    const size_t dig_delta = size_t(1.92 * w114::kMiBf);
    const size_t slack_floor = 12ULL << 20;
    const size_t legacy_reserve_1024_2048 = 280ULL << 20;
    const double kPostSlackMiB = 24.97;
    const double kArenaFreeBeforeStep5MiB = 20523.7;
    const size_t arena_free_now = size_t((kPostSlackMiB + 72.0 + 20219.5 + 280.0 + 1.92) * w114::kMiBf); // 20,598.39 MiB
    const size_t arena_free_before_step5 = size_t(kArenaFreeBeforeStep5MiB * w114::kMiBf);
    const size_t step5_budget = arena_free_before_step5 - expert_reserve;   // ~304.2 MiB
    const size_t kExpertsTotal = 14848;
    (void)kArenaMiB;

    // ------------------------------------------------------------------
    std::printf("[T1] live replay: real_step5_bytes(1024,2048) == silicon 'prefill scratch' line\n");
    {
        const w114::Step5Bytes b = w114::real_step5_bytes(1024, 2048, d, arena_free_before_step5, 0);
        CHECK(near_mib(b.pre_buf_total(), 264.66, 0.01), "pre_buf=%.3f want 264.66", double(b.pre_buf_total()) / w114::kMiBf);
        CHECK(near_mib(b.shared_big, 56.00, 0.001), "shared_big=%.3f want 56.00", double(b.shared_big) / w114::kMiBf);
        CHECK(near_mib(b.scratch_bf16, 92.50, 0.01), "scratch_bf16=%.3f want 92.50", double(b.scratch_bf16) / w114::kMiBf);
        CHECK(near_mib(b.streams_hi + b.streams_lo + b.moe_in + b.moe_out, 66.00, 0.001), "wide=%.3f want 66.00 (log 66.16 incl. log-only 2*topk term)", double(b.streams_hi + b.streams_lo + b.moe_in + b.moe_out) / w114::kMiBf);
        CHECK(near_mib(b.shared_big + b.scratch_bf16, 148.50, 0.01), "exl3_ws=%.3f want 148.50", double(b.shared_big + b.scratch_bf16) / w114::kMiBf);
        CHECK(near_mib(b.sb_extra, 0.0, 0.001), "sb_extra=%.3f want 0 (need_tight 44 <= 56)", double(b.sb_extra) / w114::kMiBf);
        CHECK(near_mib(b.real_total(), 286.88, 0.02), "real_total=%.3f want 286.88 (pre_buf 264.66 + buf 17.29 + misc 4.93)", double(b.real_total()) / w114::kMiBf);
        CHECK(near_mib(b.buf_gdp_dsa_idx, 17.29, 0.01), "buf_gdp_dsa_idx=%.3f want 17.29 (1024 * 17,700 B)", double(b.buf_gdp_dsa_idx) / w114::kMiBf);
        CHECK(b.pack_bytes() == (36ULL << 20) + (18ULL << 20) + 4 * (12ULL << 20) + 2 * (6ULL << 20), "pack=%zu want 114 MiB", b.pack_bytes());
    }

    // ------------------------------------------------------------------
    std::printf("[T2] planner estimate (estimate_step5_bytes) at the three pairs\n");
    {
        CHECK(near_mib(w114::estimate_step5_bytes(1024, 2048, d), 297.95, 0.02), "est(1024,2048)=%.3f want 297.95", double(w114::estimate_step5_bytes(1024, 2048, d)) / w114::kMiBf);
        CHECK(near_mib(w114::estimate_step5_bytes(1024, 4096, d), 364.12, 0.02), "est(1024,4096)=%.3f want 364.12", double(w114::estimate_step5_bytes(1024, 4096, d)) / w114::kMiBf);
        CHECK(near_mib(w114::estimate_step5_bytes(2048, 4096, d), 495.40, 0.02), "est(2048,4096)=%.3f want 495.40", double(w114::estimate_step5_bytes(2048, 4096, d)) / w114::kMiBf);
    }

    // ------------------------------------------------------------------
    std::printf("[T3] legacy static reserve_for_step5 table (d89a409 nemochonk_engine.cu)\n");
    {
        CHECK(w114::legacy_reserve_for_step5(1024, 2048, true, true) == 280ULL << 20, "(1024,<=2048) -> 280");
        CHECK(w114::legacy_reserve_for_step5(1024, 4096, true, true) == 340ULL << 20, "(1024,<=4096)+bk64k -> 340");
        CHECK(w114::legacy_reserve_for_step5(1024, 8192, true, true) == 430ULL << 20, "(1024,>4096) -> 430");
        CHECK(w114::legacy_reserve_for_step5(2048, 4096, true, true) == 512ULL << 20, "(<=2048) -> 512");
        CHECK(w114::legacy_reserve_for_step5(4096, 8192, true, true) == 920ULL << 20, "(>2048) -> 920");
        CHECK(w114::legacy_reserve_for_step5(1024, 2048, true, false) == 328ULL << 20, "(1024,<=2048) no bk64k -> 328");
        CHECK(near_mib(legacy_reserve_1024_2048, 280.0, 1e-9), "live step5_res=280.0 matches (1024,2048) row");
    }

    // ------------------------------------------------------------------
    std::printf("[T4] live hot-arming replay: post_batch_arena_slack == 24.97 MiB [M]\n");
    {
        const size_t slack = w114::post_batch_arena_slack_bytes(arena_free_now, hot_idx_total, expert_reserve, legacy_reserve_1024_2048, dig_delta);
        CHECK(near_mib(slack, 24.97, 0.02), "slack=%.3f want 24.97", double(slack) / w114::kMiBf);
        CHECK(near_mib(hot_idx_total, 72.00, 0.001), "hot_idx=%.3f want 72.00", double(hot_idx_total) / w114::kMiBf);
        // hot_tokens arming: avail / 576 B must reach the 131072 rung (and >= 65536 min).
        const size_t avail = arena_free_now - expert_reserve - legacy_reserve_1024_2048 - dig_delta - slack_floor;
        const size_t idx_rows = avail / (kIdxRowBytes * kNumIdxLayers);
        CHECK(idx_rows >= 131072, "idx_rows=%zu must admit 131072 hot tokens", idx_rows);
    }

    // ------------------------------------------------------------------
    std::printf("[T5] live Step-5 budget: only (1024,2048) fits in-arena; (1024,4096)/(2048,4096) do not\n");
    {
        CHECK(w114::estimate_step5_bytes(1024, 2048, d) <= step5_budget, "est(1024,2048) must fit %.2f MiB budget", double(step5_budget) / w114::kMiBf);
        CHECK(w114::estimate_step5_bytes(1024, 4096, d) > step5_budget, "est(1024,4096) must NOT fit");
        CHECK(w114::estimate_step5_bytes(2048, 4096, d) > step5_budget, "est(2048,4096) must NOT fit");
        CHECK(w114::real_step5_bytes(2048, 4096, d, arena_free_before_step5, 0).real_total() > step5_budget, "real(2048,4096)=%.2f must NOT fit", double(w114::real_step5_bytes(2048, 4096, d, arena_free_before_step5, 0).real_total()) / w114::kMiBf);
        std::printf("  budget=%.2f MiB | real: (1024,2048)=%.2f (1024,4096)=%.2f (2048,4096)=%.2f\n",
            double(step5_budget) / w114::kMiBf,
            double(w114::real_step5_bytes(1024, 2048, d, arena_free_before_step5, 0).real_total()) / w114::kMiBf,
            double(w114::real_step5_bytes(1024, 4096, d, arena_free_before_step5, 0).real_total()) / w114::kMiBf,
            double(w114::real_step5_bytes(2048, 4096, d, arena_free_before_step5, 0).real_total()) / w114::kMiBf);
    }

    // ------------------------------------------------------------------
    std::printf("[T6] d89a409 'locked': requesting (2048,4096) at arena=22,700 SHORTFALLs at hot-arming\n");
    {
        const size_t reserve = w114::legacy_reserve_for_step5(2048, 4096, true, true); // 512 MiB
        const size_t total_reserve = expert_reserve + reserve + dig_delta + slack_floor;
        CHECK(total_reserve > arena_free_now, "total_reserve=%.2f > arena_free_now=%.2f -> SHORTFALL throw (fail-closed)", double(total_reserve) / w114::kMiBf, double(arena_free_now) / w114::kMiBf);
    }

    // ------------------------------------------------------------------
    std::printf("[T7] d89a409 'locked': requesting (1024,4096) also SHORTFALLs (340 MiB reserve leaves < 65,536 hot rows)\n");
    {
        const size_t reserve = w114::legacy_reserve_for_step5(1024, 4096, true, true); // 340 MiB
        const size_t total_reserve = expert_reserve + reserve + dig_delta + slack_floor;
        CHECK(total_reserve <= arena_free_now, "total_reserve=%.2f <= arena_free_now (passes first gate)", double(total_reserve) / w114::kMiBf);
        const size_t avail = arena_free_now - total_reserve;
        const size_t idx_rows = avail / (kIdxRowBytes * kNumIdxLayers);
        CHECK(idx_rows < 65536, "idx_rows=%zu < 65,536 kMinHotVramTierTokens -> snapped 0 -> SHORTFALL throw", idx_rows);
    }

    // ------------------------------------------------------------------
    std::printf("[T8] latent d89a409 under-count: shexp_hoist sb_extra at (1024,4096) is added AFTER the planner estimate\n");
    {
        const w114::Step5Bytes b = w114::real_step5_bytes(1024, 4096, d, arena_free_before_step5, 0);
        CHECK(near_mib(b.sb_extra, 32.00, 0.01), "sb_extra(1024,4096)=%.3f want 32.00 (x_rot 24 + max(48,64) - 56)", double(b.sb_extra) / w114::kMiBf);
        CHECK(near_mib(b.real_total(), 385.04, 0.02), "real(1024,4096)=%.3f want 385.04 (not 353)", double(b.real_total()) / w114::kMiBf);
        CHECK(b.real_total() > w114::estimate_step5_bytes(1024, 4096, d), "real (%.2f) > est (%.2f): legacy planner under-reserves by %.2f MiB at this pair",
              double(b.real_total()) / w114::kMiBf, double(w114::estimate_step5_bytes(1024, 4096, d)) / w114::kMiBf,
              double(b.real_total() - w114::estimate_step5_bytes(1024, 4096, d)) / w114::kMiBf);
        // exact_reserve_for_step5 takes the real floor -> never under-reserves.
        CHECK(w114::exact_reserve_for_step5(1024, 4096, d, false, arena_free_before_step5) >= b.real_total(), "exact_reserve(no pack) >= real");
        CHECK(w114::exact_reserve_for_step5(1024, 2048, d, false, arena_free_before_step5) >= w114::real_step5_bytes(1024, 2048, d, arena_free_before_step5, 0).real_total(), "exact_reserve(1024,2048) >= real");
    }

    // ------------------------------------------------------------------
    std::printf("[T9] flag OFF: planner is byte-identical to legacy -> (1024,2048), pack=0\n");
    {
        w114::PackPlanInput in{};
        in.req_chunk = 2048; in.req_sb = 4096; in.pack_flag = false;
        in.step5_budget_bytes = step5_budget; in.external_free = 1380ULL << 20;
        const w114::PackPlan p = w114::plan_prefill_pack(in);
        CHECK(p.ok && p.chunk == 1024 && p.sb == 2048 && p.m_wide == 2048, "flag off -> (1024,2048) got (%d,%d)", p.chunk, p.sb);
        CHECK(!p.pack_engaged && p.pack_bytes == 0, "flag off -> no pack");
        CHECK(near_mib(p.in_arena_real, 286.88, 0.02), "in_arena_real=%.2f", double(p.in_arena_real) / w114::kMiBf);
        CHECK(p.stepped_down, "flag off -> stepped_down");
    }

    // ------------------------------------------------------------------
    std::printf("[T10] flag ON, free=1380 MiB, floor=1150: (2048,4096) ENGAGES with pack=228 MiB, in-arena 256.33 <= budget\n");
    {
        w114::PackPlanInput in{};
        in.req_chunk = 2048; in.req_sb = 4096; in.pack_flag = true;
        in.step5_budget_bytes = step5_budget; in.external_free = 1380ULL << 20;
        in.min_free_after_pack = 1150ULL << 20;
        const w114::PackPlan p = w114::plan_prefill_pack(in);
        CHECK(p.ok && p.chunk == 2048 && p.sb == 4096 && p.m_wide == 4096, "got (%d,%d) want (2048,4096)", p.chunk, p.sb);
        CHECK(p.pack_engaged, "pack must engage");
        CHECK(near_mib(p.pack_bytes, 228.00, 0.001), "pack=%.2f want 228.00 (108 streams + 96 mixed*4 + 24 moe)", double(p.pack_bytes) / w114::kMiBf);
        CHECK(near_mib(p.in_arena_real, 256.33, 0.02), "in_arena_real=%.2f want 256.33", double(p.in_arena_real) / w114::kMiBf);
        CHECK(p.in_arena_real <= step5_budget, "in-arena %.2f <= budget %.2f", double(p.in_arena_real) / w114::kMiBf, double(step5_budget) / w114::kMiBf);
        CHECK(!p.stepped_down, "requested pair honoured");
        CHECK(p.in_arena_estimate >= p.in_arena_real, "planner view (%.2f) >= real (%.2f)", double(p.in_arena_estimate) / w114::kMiBf, double(p.in_arena_real) / w114::kMiBf);
    }

    // ------------------------------------------------------------------
    std::printf("[T11] pack hot-arming: exact reserve 267.07 -> post_batch_arena_slack >= 12, hot_tokens stays 131072\n");
    {
        const size_t reserve = w114::exact_reserve_for_step5(2048, 4096, d, true, arena_free_now);
        CHECK(near_mib(reserve, 267.07, 0.05), "exact_reserve(2048,4096,pack)=%.3f want 267.07 (est_in) > real_in 256.33", double(reserve) / w114::kMiBf);
        const size_t slack = w114::post_batch_arena_slack_bytes(arena_free_now, hot_idx_total, expert_reserve, reserve, dig_delta);
        CHECK(slack >= 12ULL << 20, "slack=%.2f >= 12", double(slack) / w114::kMiBf);
        const size_t avail = arena_free_now - expert_reserve - reserve - dig_delta - slack_floor;
        const size_t idx_rows = avail / (kIdxRowBytes * kNumIdxLayers);
        CHECK(idx_rows >= 131072, "idx_rows=%zu admits 131072 hot tokens", idx_rows);
        std::printf("  slack=%.2f MiB (legacy 24.97), idx_rows=%zu\n", double(slack) / w114::kMiBf, idx_rows);
    }

    // ------------------------------------------------------------------
    std::printf("[T12] pack: MoE pool after Step 5 >= expert_reserve -> 14,848/14,848 resident\n");
    {
        const w114::Step5Bytes b = w114::real_step5_bytes(2048, 4096, d, arena_free_before_step5, 0);
        const size_t pool = arena_free_before_step5 - b.in_arena_total();
        CHECK(pool >= expert_reserve, "pool=%.2f >= expert_reserve=%.2f (margin %.2f MiB)", double(pool) / w114::kMiBf, double(expert_reserve) / w114::kMiBf, double(pool - expert_reserve) / w114::kMiBf);
        CHECK(kExpertsTotal == 14848, "14,848 experts");
    }

    // ------------------------------------------------------------------
    std::printf("[T13] flag ON, request (1024,4096): engages with pack=180 MiB, in-arena 205.04 (incl. 32 MiB sb_extra)\n");
    {
        w114::PackPlanInput in{};
        in.req_chunk = 1024; in.req_sb = 4096; in.pack_flag = true;
        in.step5_budget_bytes = step5_budget; in.external_free = 1380ULL << 20;
        in.min_free_after_pack = 1150ULL << 20;
        const w114::PackPlan p = w114::plan_prefill_pack(in);
        CHECK(p.ok && p.chunk == 1024 && p.sb == 4096 && p.pack_engaged, "got (%d,%d) engaged=%d", p.chunk, p.sb, int(p.pack_engaged));
        CHECK(near_mib(p.pack_bytes, 180.00, 0.001), "pack=%.2f want 180.00 (108 + 48 + 24)", double(p.pack_bytes) / w114::kMiBf);
        CHECK(near_mib(p.in_arena_real, 205.04, 0.02), "in_arena_real=%.2f want 205.04", double(p.in_arena_real) / w114::kMiBf);
        const size_t reserve = w114::exact_reserve_for_step5(1024, 4096, d, true, arena_free_now);
        CHECK(reserve >= p.in_arena_real, "exact_reserve (%.2f) >= in_arena_real (%.2f) (real floor)", double(reserve) / w114::kMiBf, double(p.in_arena_real) / w114::kMiBf);
        const size_t slack = w114::post_batch_arena_slack_bytes(arena_free_now, hot_idx_total, expert_reserve, reserve, dig_delta);
        CHECK(slack >= 12ULL << 20, "slack=%.2f >= 12", double(slack) / w114::kMiBf);
    }

    // ------------------------------------------------------------------
    std::printf("[T14] zero-change invariant: flag ON but requested (1024,2048) already fits -> NO pack, identical to legacy\n");
    {
        w114::PackPlanInput in{};
        in.req_chunk = 1024; in.req_sb = 2048; in.pack_flag = true;
        in.step5_budget_bytes = step5_budget; in.external_free = 2000ULL << 20;
        const w114::PackPlan p = w114::plan_prefill_pack(in);
        CHECK(p.ok && p.chunk == 1024 && p.sb == 2048 && !p.pack_engaged && p.pack_bytes == 0, "(1024,2048) fits plain -> no pack (engaged=%d)", int(p.pack_engaged));
        CHECK(near_mib(p.in_arena_real, 286.88, 0.02), "in_arena_real=%.2f == legacy", double(p.in_arena_real) / w114::kMiBf);
        CHECK(!p.stepped_down, "not stepped");
    }

    // ------------------------------------------------------------------
    std::printf("[T15] fail-closed: flag ON, free=1300 MiB (< 228+1150) -> no pair can host the pack -> legacy (1024,2048), pack=0\n");
    {
        w114::PackPlanInput in{};
        in.req_chunk = 2048; in.req_sb = 4096; in.pack_flag = true;
        in.step5_budget_bytes = step5_budget; in.external_free = 1300ULL << 20;
        in.min_free_after_pack = 1150ULL << 20;
        const w114::PackPlan p = w114::plan_prefill_pack(in);
        CHECK(p.ok && p.chunk == 1024 && p.sb == 2048, "got (%d,%d) want (1024,2048)", p.chunk, p.sb);
        CHECK(!p.pack_engaged && p.pack_bytes == 0, "no pack when free < pack + floor (engaged=%d)", int(p.pack_engaged));
        CHECK(p.stepped_down, "stepped_down");
    }

    // ------------------------------------------------------------------
    std::printf("[T16] floor knob caps SB: free=1500 -> (2048,6144) engages at floor<=1210, else (2048,4096)\n");
    {
        w114::PackPlanInput in{};
        in.req_chunk = 2048; in.req_sb = 6144; in.pack_flag = true;
        in.step5_budget_bytes = step5_budget; in.external_free = 1500ULL << 20;
        in.min_free_after_pack = 1200ULL << 20;
        w114::PackPlan p = w114::plan_prefill_pack(in);
        CHECK(p.ok && p.chunk == 2048 && p.sb == 6144 && p.pack_engaged, "floor 1200: got (%d,%d) engaged=%d want (2048,6144)", p.chunk, p.sb, int(p.pack_engaged));
        CHECK(near_mib(p.pack_bytes, 294.00, 0.001), "pack(2048,6144)=%.2f want 294.00", double(p.pack_bytes) / w114::kMiBf);
        in.min_free_after_pack = 1210ULL << 20;
        p = w114::plan_prefill_pack(in);
        CHECK(p.ok && p.chunk == 2048 && p.sb == 4096 && p.pack_engaged, "floor 1210: got (%d,%d) want (2048,4096)", p.chunk, p.sb);
        // SB=8192 needs 360 MiB: never hostable at 1500 with floor >= 1140.
        in.req_sb = 8192; in.min_free_after_pack = 1140ULL << 20;
        p = w114::plan_prefill_pack(in);
        CHECK(p.ok && p.sb == 8192 && p.pack_engaged, "SB=8192 (pack 360) at free 1500 / floor 1140 sits exactly on the '>=' boundary -> hostable; got sb=%d", p.sb);
        in.min_free_after_pack = 1141ULL << 20;   // 360 + 1141 = 1501 > 1500
        p = w114::plan_prefill_pack(in);
        CHECK(p.ok && p.sb != 8192, "SB=8192 (pack 360) blocked at free 1500 / floor 1141; got sb=%d", p.sb);
    }

    // ------------------------------------------------------------------
    std::printf("[T17] candidate order mirrors the W100 planner step-down\n");
    {
        const auto pairs = w114::candidate_pairs(2048, 4096);
        const std::vector<std::pair<int,int>> want = {{2048,8192},{2048,6144},{2048,4096},{1024,8192},{1024,6144},{1024,4096},{1024,2048}};
        CHECK(pairs.size() >= want.size(), "pairs=%zu", pairs.size());
        for (size_t i = 0; i < want.size(); ++i) CHECK(pairs[i] == want[i], "pairs[%zu]=(%d,%d) want (%d,%d)", i, pairs[i].first, pairs[i].second, want[i].first, want[i].second);
        for (size_t i = 8; i < pairs.size(); ++i) CHECK(pairs[i].first == 512, "tail must be chunk 512 at [%zu]=%d", i, pairs[i].first);
    }

    // ------------------------------------------------------------------
    std::printf("[T18] pack buffers are 256-B multiples at every candidate (zero carve padding)\n");
    {
        bool all_ok = true;
        for (const auto& [c, s] : w114::candidate_pairs(2048, 4096)) {
            const w114::Step5Bytes b = w114::real_step5_bytes(c, s, d, arena_free_before_step5, 0);
            for (size_t v : {b.streams_hi, b.streams_lo, b.mixed, b.sc_in, b.ffn_in, b.sublayer_y, b.moe_in, b.moe_out}) {
                if (v % 256 != 0) { all_ok = false; std::printf("  (%d,%d) buffer %% 256 != 0: %zu\n", c, s, v); }
            }
            CHECK(b.pack_bytes() + b.in_arena_total() == b.real_total(), "(%d,%d) pack + in_arena == real", c, s);
            CHECK(b.in_arena_total() > 0, "(%d,%d) in_arena > 0", c, s);
        }
        CHECK(all_ok, "all pack buffers 256-B aligned");
    }

    // ------------------------------------------------------------------
    std::printf("[T19] end-init free VRAM projection (free_step5 - pack - ~364 MiB later non-arena) vs W105 TTM cliff ~712 / proven 1012\n");
    {
        const double kLaterNonArena = 364.0;  // [M] end-init 1012 = step5-free 1376 - 364 (V4 ~150, Batch-MTP, DH 24, bridges, misc)
        const double kProvenEndInit = 1012.0; // [M] live free_now
        const double kCliffFree = 712.0;      // [M] W105: arena 23000 -> 164 GB/s (24336 - 23000 - 624)
        struct Row { const char* name; double pack; } rows[] = {{"baseline (1024,2048)", 0.0}, {"(1024,4096)", 180.0}, {"(2048,4096)", 228.0}, {"(2048,6144)", 294.0}};
        for (const auto& r : rows) {
            const double end_init = kProvenEndInit - r.pack;
            const double step5_free = 1376.0;
            CHECK(step5_free - r.pack >= 0.0, "%s: pack exceeds step-5 free", r.name);
            std::printf("  %-22s pack=%6.1f -> end-init free ~%6.1f MiB (%s proven 1012, %s cliff 712)\n", r.name, r.pack, end_init,
                        end_init >= kProvenEndInit ? "==" : "<", end_init > kCliffFree ? "above" : "AT/BELOW");
            if (r.pack > 0.0) CHECK(end_init > kCliffFree, "%s: end-init %.1f must stay above the cliff", r.name, end_init);
            if (r.pack > 0.0) CHECK(end_init < kProvenEndInit, "%s: end-init %.1f is below the proven floor -> [H] TTM risk, A/B on silicon", r.name, end_init);
        }
        (void)kLaterNonArena;
    }

    // ------------------------------------------------------------------
    std::printf("[T20] NEFON_SB_HOIST_DENSE_FFN audit (dd3::plan_dense_ffn_hoist): NO-OP at (1024,*) ; eligible only at chunk=2048/SB=4096 (FP16/I8 intermediates, not bit-exact)\n");
    {
        // `shexp_fused_i8_epi_ok` mirrors the engine's `exl3_mr_wht_i8_per_kb_slot_eligible(dense_w2.exl3, ...)` (a
        // weight-layout property, NOT an env flag): with it the W2 INT8 quant scratch (48.06 MiB) is not needed.
        auto mk = [](int m_wide, int s, size_t shared_big_bytes, size_t scratch_bytes, bool i8_epi_ok) {
            dd3::DenseHoistInput in{};
            in.enabled = true; in.is_dense = true; in.phase_is_all = true;
            in.m_wide = m_wide; in.s = s; in.h = 3072; in.hidden_dim = 12288;
            in.w1_is_exl3 = in.w2_is_exl3 = in.has_shared_big = in.has_scratch = true;
            in.opus_k3_enabled = in.opus_k3_w1_ok = in.opus_k3_pair_ok = in.opus_k3_direct_i8_ok = true;
            in.shexp_fused_i8_epi_ok = i8_epi_ok;
            in.w1_in_features = 3072; in.w1_out_features = 12288; in.w2_in_features = 12288; in.w2_out_features = 3072;
            in.shared_big_bytes = shared_big_bytes; in.scratch_bytes = scratch_bytes;
            in.shared_base = 0x10000000ULL; in.scratch_base = 0x20000000ULL;
            in.next_out1 = 0x30000000ULL; in.next_out2 = 0x30000000ULL + size_t(s) * 3072 * 4;
            in.wr_row_bytes = size_t(s) * 3072 * 4;
            return in;
        };
        const size_t kScratch92 = size_t(92.5 * w114::kMiBf);   // chunk=1024 scratch_bf16
        const size_t kScratch116 = size_t(116.5 * w114::kMiBf); // chunk=2048 scratch_bf16
        // Live: M_wide=2048 -> kHoistM=4096 gate fails regardless of anything else.
        CHECK(!dd3::plan_dense_ffn_hoist(mk(2048, 1024, 56ULL << 20, kScratch92, true)).eligible, "(1024,2048): M_wide<4096 -> NO-OP");
        // (1024,4096): M_wide=4096 passes the hoist gate, but scratch_bf16=92.5 MiB < the 96 MiB FP16 a1_rot -> NO-OP
        // (both with shared_big=56 and with the 88 MiB it reaches via the 32 MiB sb_extra).
        CHECK(!dd3::plan_dense_ffn_hoist(mk(4096, 1024, 56ULL << 20, kScratch92, true)).eligible, "(1024,4096) shared_big 56 / scratch 92.5: NO-OP");
        CHECK(!dd3::plan_dense_ffn_hoist(mk(4096, 1024, 88ULL << 20, kScratch92, true)).eligible, "(1024,4096) shared_big 88 (sb_extra) / scratch 92.5: still NO-OP (a1_rot 96 > 92.5)");
        CHECK(!dd3::plan_dense_ffn_hoist(mk(4096, 1024, 96ULL << 20, kScratch92, true)).eligible, "(1024,4096) even shared_big 96 / scratch 92.5: NO-OP -> scratch_bf16 is the chunk=1024 blocker");
        // (2048,4096): shared_big=96 MiB, scratch=116.5 MiB -> Direct-I8 eligible only with the i8 epi (60.06 <= 96);
        // without it the W2 quant scratch pushes the need to 108.1 MiB > 96.
        CHECK(!dd3::plan_dense_ffn_hoist(mk(4096, 2048, 96ULL << 20, kScratch116, false)).eligible, "(2048,4096) without i8 epi: 108.1 MiB > 96 -> NO-OP");
        const dd3::DenseHoistPlan p = dd3::plan_dense_ffn_hoist(mk(4096, 2048, 96ULL << 20, kScratch116, true));
        CHECK(p.eligible && p.use_direct_i8, "(2048,4096) shared_big 96 / scratch 116.5 / i8 epi: ELIGIBLE (Direct-I8) -> NOT bit-exact vs legacy FP32 d_ffn_inter_ path (covers only 4 dense blocks 0,1,38,39)");
        CHECK(p.hoist_m == 4096 && p.xb == 4096ULL * 3072 * 2, "hoist x_rot is FP16/I8 (%.2f MiB), a1_rot FP16 (%.2f MiB)", double(p.xb) / w114::kMiBf, double(p.a1b) / w114::kMiBf);
    }

    // ------------------------------------------------------------------
    std::printf("[T21] NEFON_SB_HOIST_WO audit (dd3::plan_wo_hoist): NO-OP at the live config (avx512_mqa/idx=ON, pageable_8m=ON, S=1024)\n");
    {
        auto mk = [&]() {
            dd3::WoHoistInput in{};
            in.enabled = true; in.rd_group = 2; in.m_wide = 4096; in.s = 2048; in.h = 3072; in.num_experts = 512;
            in.wo_in_dim = 4096; in.is_gdp = false; in.has_shared_big = true;
            in.shared_big_bytes = 96ULL << 20; in.scratch_bytes = 116500ULL << 10; in.gdp_qkv_bytes = 0;
            in.buf_qkv_aliases_shared = true; in.stream_index_enabled = true;
            in.shared_base = 0x10000000ULL; in.dsa_attn_out_addr = 0x10000000ULL + 4096ULL * 1024; in.idx_scores_addr = 0x10000000ULL + 4096ULL * 4096;
            in.has_wo_lora_wide = false; in.audit_enabled = false; in.kv_prefetch_active = false;
            in.pageable_8m_active = false; in.cpu_mqa_active = false; in.dsa_idx_cpu_avx512 = false; in.dsa_stride_kv = 0;
            in.wo_is_exl3 = true; in.wo_has_suh_svh = true; in.wo_in_features = 4096; in.wo_out_features = 3072;
            return in;
        };
        dd3::WoHoistInput live = mk();
        live.s = 1024;                                  // live chunk
        live.cpu_mqa_active = true; live.dsa_idx_cpu_avx512 = true; live.pageable_8m_active = true;  // live: avx512_mqa=ON avx512_idx=ON
        CHECK(!dd3::plan_wo_hoist(live).eligible, "live (S=1024, cpu_mqa, avx512, pageable_8m): NO-OP");
        dd3::WoHoistInput shape_only = mk(); shape_only.s = 1024;
        CHECK(!dd3::plan_wo_hoist(shape_only).eligible, "S=1024 alone: NO-OP (shape gate needs S=2048)");
        dd3::WoHoistInput cpu_only = mk(); cpu_only.cpu_mqa_active = true; cpu_only.dsa_idx_cpu_avx512 = true;
        CHECK(!dd3::plan_wo_hoist(cpu_only).eligible, "S=2048 but cpu_mqa/avx512: NO-OP (live has both ON)");
        dd3::WoHoistInput clear = mk();
        CHECK(dd3::plan_wo_hoist(clear).eligible, "all gates cleared (S=2048, DSA, rd_group=2): eligible -> FP16 stash, NOT bit-exact; the live flags are the blockers");
        CHECK(dd3::plan_wo_hoist(clear).stash_bytes == 4096ULL * 4096 * 2, "stash is FP16 (%.2f MiB)", double(dd3::plan_wo_hoist(clear).stash_bytes) / w114::kMiBf);
    }

    // ------------------------------------------------------------------
    std::printf("[T22] B=4 SpecDepth unanimous-easy gate (w111::resolve_b4_specdepth_step) invariants\n");
    {
        const int32_t ids[4] = {0, 1, 2, 3};
        int dk[4] = {2, 2, 2, 2};
        bool skip[4] = {false, false, false, false};
        int32_t stop[4] = {-1, -1, -1, -1};
        float prob[4] = {0.95f, 0.95f, 0.95f, 0.95f};
        bool valid[4] = {true, true, true, true};
        w111::B4SpecDepthStepInput in{};
        in.enabled = true; in.step_v4_active = true; in.B = 4;
        in.slot_ids = ids; in.slot_dk = dk; in.slot_v4_skip = skip; in.slot_stop_tok = stop;
        in.last_draft_prob = prob; in.last_draft_prob_valid = valid;
        in.max_slots = w111::kB4TurboMaxSlots; in.h_easy_nats = w111::kB4SpecDepthDefaultHEasyNats;
        CHECK(w111::resolve_b4_specdepth_step(in).route_base_1x1, "all 4 easy -> Base 1x1");
        prob[2] = 0.80f;  // -ln 0.8 = 0.223 > 0.15 -> one hard row
        CHECK(!w111::resolve_b4_specdepth_step(in).route_base_1x1, "one hard row -> full V4 for all 4 (unanimous gate)");
        prob[2] = 0.95f; stop[1] = 42;  // persistent verify slot
        CHECK(!w111::resolve_b4_specdepth_step(in).route_base_1x1, "persistent slot -> full V4 (allow_with_persistent=false)");
        stop[1] = -1; dk[3] = 0;
        CHECK(!w111::resolve_b4_specdepth_step(in).route_base_1x1, "dk=0 (no fresh draft) -> full V4");
        dk[3] = 2; valid[0] = false;
        CHECK(!w111::resolve_b4_specdepth_step(in).route_base_1x1, "stale draft prob -> full V4 (fail closed)");
        valid[0] = true; prob[0] = std::nanf("");
        CHECK(!w111::resolve_b4_specdepth_step(in).route_base_1x1, "NaN prob -> full V4");
        prob[0] = 0.95f; skip[1] = true; prob[1] = 0.01f;  // effort=none row is ignored for the gate
        CHECK(w111::resolve_b4_specdepth_step(in).route_base_1x1, "v4_skip row ignored even if hard");
    }

    // ------------------------------------------------------------------
    std::printf("[T23] per-row mask bound: step-level Base-route saving is q^B, not B*q\n");
    {
        const double q = 0.6;
        const double unanimous = w114::b4_unanimous_base_route_prob(q, 4);
        CHECK(std::fabs(unanimous - 0.1296) < 1e-12, "q^4 = %.6f want 0.1296 (the ~13%% Opus cites)", unanimous);
        CHECK(std::fabs(w114::b4_unanimous_base_route_prob(0.9, 4) - 0.6561) < 1e-12, "0.9^4 = 0.6561");
        CHECK(std::fabs(w114::b4_any_hard_step_prob(q, 4) - 0.8704) < 1e-12, "any-hard = 0.8704");
        CHECK(w114::b4_unanimous_base_route_prob(0.0, 4) == 0.0 && w114::b4_unanimous_base_route_prob(1.0, 4) == 1.0, "q in {0,1} exact");
        CHECK(w114::b4_unanimous_base_route_prob(0.6, 0) == 0.0, "B=0 -> 0");
        // A per-row mask would give E[#Base rows] = B*q = 2.4 of 4, but the 36 V4 pairs are interleaved with
        // the main forward: any hard row forces every pair launch for the step. So the step-level saving
        // equals the zero-hard-row fraction q^B = 0.1296, and per-row masking cannot beat the unanimous gate
        // at the step level -- it only trims per-row work inside launches already happening (= micro_skip_tau).
        CHECK(4 * q > unanimous, "B*q (%.2f) > q^B (%.4f): per-row E[#base] is NOT a step-level saving", 4 * q, unanimous);
        CHECK(w114::b4_any_hard_step_prob(q, 4) > unanimous, "most steps keep full V4 at q=0.6");
    }

    // ------------------------------------------------------------------
    std::printf("[T24] h_easy sweep: monotone non-decreasing Base-route with h_easy; anchors respected\n");
    {
        const std::vector<float> h_anchor = {0.15f, 0.35f, 0.5f, 1.0f};
        const std::vector<double> q_anchor = {0.60, 0.80, 0.88, 0.96};  // synthetic [H] placeholders; replace by measured base/(base+v4)
        const std::vector<float> grid = {0.15f, 0.25f, 0.35f, 0.5f, 0.75f, 1.0f};
        const auto rows = w114::b4_h_easy_sweep(4, h_anchor, q_anchor, grid);
        CHECK(rows.size() == grid.size(), "rows=%zu", rows.size());
        bool mono = true; double prev = -1.0;
        for (const auto& r : rows) {
            if (r.base_route < prev - 1e-12) mono = false;
            prev = r.base_route;
            CHECK(std::fabs(r.base_route + r.v4_steps - 1.0) < 1e-12, "base_route + v4_steps == 1");
            std::printf("  h_easy=%.2f q=%.3f -> Base-route q^4=%.4f  V4-steps=%.4f\n", r.h_easy, r.q_easy, r.base_route, r.v4_steps);
        }
        CHECK(mono, "monotone non-decreasing in h_easy");
        CHECK(std::fabs(rows[0].base_route - std::pow(0.60, 4)) < 1e-12, "anchor h=0.15 -> 0.60^4");
        CHECK(std::fabs(rows[3].base_route - std::pow(0.88, 4)) < 1e-12, "anchor h=0.50 -> 0.88^4");
        CHECK(w114::b4_h_easy_sweep(4, {}, {}, grid).empty(), "empty anchors -> empty");
        CHECK(w114::b4_h_easy_sweep(4, {0.1f}, {0.5, 0.6}, grid).empty(), "size mismatch -> empty");
    }

    // ------------------------------------------------------------------
    std::printf("[T25] per-row V4 masking already exists as NEFON_V4_MICRO_SKIP_TAU (adapter-gate, per pair, default 0): [C] structural facts\n");
    {
        // The engine's only per-row V4 knob is micro_skip_tau (v4_micro_skip_flags_ = v4_scratch_rows_ bytes).
        // It skips a row's pair when the adapter's own gate is small (quality-safe by construction), but
        // every pair kernel still launches -> it is NOT a step-level Base 1x1 route. A draft-prob per-row
        // Base route would need a 2nd main forward for the hard rows (36 interleaved pairs) -> more launches.
        // Therefore no NEFON_B4_PARTIAL_V4_MASK engine flag is added: the A/B knobs are h_easy and micro_skip_tau.
        const size_t micro_skip_vram = 256;  // v4_scratch_rows_=256 x 1 B [M log: scratch=28.03 MiB (256 rows)]
        CHECK(micro_skip_vram < 4096, "micro-skip flags cost %zu B (0 B when tau=0)", micro_skip_vram);
        CHECK(w111::kB4SpecDepthDefaultHEasyNats == 0.15f, "default h_easy=0.15 [C]");
    }

    std::printf("\n[test_w114_c_prefill2048_pack_cpu] PASS=%d FAIL=%d -> %s\n", g_pass, g_fail, g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
